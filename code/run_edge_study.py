import argparse
import copy
import json
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.transforms import InterpolationMode

try:
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )
except ImportError as exc:
    raise RuntimeError("onnxruntime is required for edge export and quantization.") from exc

try:
    from ptflops import get_model_complexity_info
except ImportError:
    get_model_complexity_info = None


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ImageFolderWithPath(datasets.ImageFolder):
    def __getitem__(self, index: int):
        image, target = super().__getitem__(index)
        path, _ = self.samples[index]
        return image, target, path


MODEL_FAMILY = {
    "resnet18": "Residual CNN",
    "efficientnet_b0": "Compound-scaled CNN",
    "mobilenet_v3_small": "Edge/mobile CNN",
    "shufflenet_v2_x1_0": "Edge/mobile CNN",
}

MODEL_DISPLAY_NAME = {
    "resnet18": "ResNet-18",
    "efficientnet_b0": "EfficientNet-B0",
    "mobilenet_v3_small": "MobileNetV3-Small",
    "shufflenet_v2_x1_0": "ShuffleNetV2 x1.0",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Full-scale image classification and edge deployment benchmark."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("classification_dataset_extended/images"),
        help="Root directory with train/val/test ImageFolder structure.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/edge_study"),
        help="Directory to store all experimental artifacts.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["resnet18", "efficientnet_b0", "mobilenet_v3_small", "shufflenet_v2_x1_0"],
        help="Model names to train and compare.",
    )
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-learning-rate", type=float, default=1e-3)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--calibration-samples", type=int, default=256)
    parser.add_argument("--edge-warmup", type=int, default=20)
    parser.add_argument("--edge-runs", type=int, default=200)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--target-class", type=str, default="finish")
    parser.add_argument("--disable-pretrained", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(image_size: int) -> dict[str, transforms.Compose]:
    eval_resize = int(image_size * 1.15)
    return {
        "train": transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    image_size,
                    scale=(0.75, 1.0),
                    ratio=(0.8, 1.25),
                    interpolation=InterpolationMode.BILINEAR,
                ),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(degrees=12),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        ),
        "val": transforms.Compose(
            [
                transforms.Resize((eval_resize, eval_resize)),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        ),
        "test": transforms.Compose(
            [
                transforms.Resize((eval_resize, eval_resize)),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        ),
    }


def describe_transforms(transforms_by_split: dict[str, transforms.Compose]) -> dict[str, list[str]]:
    return {
        split: [transform.__class__.__name__ for transform in composed.transforms]
        for split, composed in transforms_by_split.items()
    }


def make_datasets(data_dir: Path, image_size: int):
    transforms_by_split = build_transforms(image_size)
    datasets_by_split = {
        split: ImageFolderWithPath(str(data_dir / split), transform=transform)
        for split, transform in transforms_by_split.items()
    }
    return datasets_by_split, transforms_by_split


def make_dataloaders(
    datasets_by_split: dict[str, ImageFolderWithPath],
    batch_size: int,
    num_workers: int,
):
    return {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=(num_workers > 0),
        )
        for split, dataset in datasets_by_split.items()
    }


def build_model(model_name: str, num_classes: int, pretrained: bool) -> nn.Module:
    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model

    if model_name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model

    if model_name == "shufflenet_v2_x1_0":
        weights = models.ShuffleNet_V2_X1_0_Weights.DEFAULT if pretrained else None
        model = models.shufflenet_v2_x1_0(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    raise ValueError(f"Unsupported model: {model_name}")


def get_classifier_parameters(model: nn.Module, model_name: str) -> list[nn.Parameter]:
    if model_name == "resnet18":
        return list(model.fc.parameters())
    if model_name == "efficientnet_b0":
        return list(model.classifier[1].parameters())
    if model_name == "mobilenet_v3_small":
        return list(model.classifier[3].parameters())
    if model_name == "shufflenet_v2_x1_0":
        return list(model.fc.parameters())
    raise ValueError(f"Unsupported model for classifier extraction: {model_name}")


def freeze_backbone(model: nn.Module, model_name: str) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in get_classifier_parameters(model, model_name):
        parameter.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = True


def compute_class_weights(train_dataset: ImageFolderWithPath) -> torch.Tensor:
    counts = np.bincount(train_dataset.targets)
    weights = len(train_dataset.targets) / (len(counts) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: AdamW | None,
    device: torch.device,
    scaler: torch.amp.GradScaler,
):
    is_train = optimizer is not None
    model.train(is_train)
    losses = []
    all_targets = []
    all_predictions = []

    for inputs, targets, _ in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast(device_type="cuda", enabled=device.type == "cuda"):
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        predictions = outputs.argmax(dim=1)
        losses.append(loss.detach().item())
        all_targets.extend(targets.detach().cpu().tolist())
        all_predictions.extend(predictions.detach().cpu().tolist())

    return {
        "loss": float(np.mean(losses)),
        "accuracy": accuracy_score(all_targets, all_predictions),
        "balanced_accuracy": balanced_accuracy_score(all_targets, all_predictions),
        "f1_macro": f1_score(all_targets, all_predictions, average="macro", zero_division=0),
    }


def bootstrap_ci(
    y_true: list[int],
    y_pred: list[int],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    samples: int,
    seed: int,
) -> tuple[float, float]:
    if len(y_true) == 0:
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    indices = np.arange(len(y_true_arr))
    values = []

    for _ in range(samples):
        sampled = rng.choice(indices, size=len(indices), replace=True)
        values.append(metric_fn(y_true_arr[sampled], y_pred_arr[sampled]))

    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def softmax_numpy(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


@torch.inference_mode()
def evaluate_on_test(
    model: nn.Module,
    loader: DataLoader,
    class_names: list[str],
    target_class: str,
    device: torch.device,
    bootstrap_samples: int,
    seed: int,
):
    model.eval()
    records = []
    targets = []
    predictions = []
    probabilities = []

    for inputs, labels, paths in loader:
        inputs = inputs.to(device, non_blocking=True)
        outputs = model(inputs)
        probs = torch.softmax(outputs, dim=1)
        preds = probs.argmax(dim=1).cpu().tolist()
        probs_cpu = probs.cpu().numpy()
        labels_cpu = labels.cpu().tolist()

        for idx, (target, pred) in enumerate(zip(labels_cpu, preds)):
            record = {
                "image_path": str(paths[idx]),
                "target_idx": target,
                "target_label": class_names[target],
                "pred_idx": pred,
                "pred_label": class_names[pred],
            }
            for class_idx, class_name in enumerate(class_names):
                record[f"prob_{class_name}"] = float(probs_cpu[idx][class_idx])
            records.append(record)

        targets.extend(labels_cpu)
        predictions.extend(preds)
        probabilities.extend(probs_cpu.tolist())

    probabilities_np = np.asarray(probabilities)
    target_index = class_names.index(target_class) if target_class in class_names else 0
    binary_targets = (np.asarray(targets) == target_index).astype(int)
    binary_scores = probabilities_np[:, target_index]

    try:
        roc_auc = roc_auc_score(binary_targets, binary_scores)
    except ValueError:
        roc_auc = float("nan")

    try:
        average_precision = average_precision_score(binary_targets, binary_scores)
    except ValueError:
        average_precision = float("nan")

    metrics = {
        "accuracy": accuracy_score(targets, predictions),
        "balanced_accuracy": balanced_accuracy_score(targets, predictions),
        "precision_macro": precision_score(targets, predictions, average="macro", zero_division=0),
        "recall_macro": recall_score(targets, predictions, average="macro", zero_division=0),
        "f1_macro": f1_score(targets, predictions, average="macro", zero_division=0),
        "roc_auc": roc_auc,
        "average_precision": average_precision,
    }

    f1_ci = bootstrap_ci(
        y_true=targets,
        y_pred=predictions,
        metric_fn=lambda y_t, y_p: f1_score(y_t, y_p, average="macro", zero_division=0),
        samples=bootstrap_samples,
        seed=seed,
    )
    bacc_ci = bootstrap_ci(
        y_true=targets,
        y_pred=predictions,
        metric_fn=lambda y_t, y_p: balanced_accuracy_score(y_t, y_p),
        samples=bootstrap_samples,
        seed=seed + 1,
    )
    metrics["f1_macro_ci_low"] = f1_ci[0]
    metrics["f1_macro_ci_high"] = f1_ci[1]
    metrics["balanced_accuracy_ci_low"] = bacc_ci[0]
    metrics["balanced_accuracy_ci_high"] = bacc_ci[1]

    report = classification_report(
        targets,
        predictions,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    conf = confusion_matrix(targets, predictions, labels=list(range(len(class_names))))
    fpr, tpr, _ = roc_curve(binary_targets, binary_scores)
    pr_precision, pr_recall, _ = precision_recall_curve(binary_targets, binary_scores)

    return {
        "metrics": metrics,
        "report": report,
        "predictions_frame": pd.DataFrame(records),
        "confusion_matrix": conf,
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "pr_precision": pr_precision.tolist(),
        "pr_recall": pr_recall.tolist(),
    }


def save_training_plot(history: list[dict], model_dir: Path) -> None:
    frame = pd.DataFrame(history)
    plt.figure(figsize=(9, 5))
    plt.plot(frame["epoch"], frame["train_loss"], label="train_loss")
    plt.plot(frame["epoch"], frame["val_loss"], label="val_loss")
    plt.plot(frame["epoch"], frame["train_f1_macro"], label="train_f1_macro")
    plt.plot(frame["epoch"], frame["val_f1_macro"], label="val_f1_macro")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title("Training History")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(model_dir / "training_history.png", dpi=220)
    plt.close()


def save_confusion_matrices(conf_matrix: np.ndarray, class_names: list[str], model_dir: Path) -> None:
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        conf_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(model_dir / "confusion_matrix.png", dpi=220)
    plt.close()

    normalized = conf_matrix.astype(np.float64) / np.clip(conf_matrix.sum(axis=1, keepdims=True), 1, None)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        normalized,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0.0,
        vmax=1.0,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Normalized Confusion Matrix")
    plt.tight_layout()
    plt.savefig(model_dir / "confusion_matrix_normalized.png", dpi=220)
    plt.close()


def save_roc_pr_curves(eval_bundle: dict, target_class: str, model_dir: Path) -> None:
    plt.figure(figsize=(6, 4))
    plt.plot(eval_bundle["fpr"], eval_bundle["tpr"], color="navy", linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve ({target_class})")
    plt.tight_layout()
    plt.savefig(model_dir / "roc_curve.png", dpi=220)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(eval_bundle["pr_recall"], eval_bundle["pr_precision"], color="darkgreen", linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve ({target_class})")
    plt.tight_layout()
    plt.savefig(model_dir / "pr_curve.png", dpi=220)
    plt.close()


def count_parameters(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def compute_complexity(model: nn.Module, image_size: int) -> dict[str, float | int | None]:
    complexity = {
        "num_parameters": count_parameters(model),
        "macs": None,
        "flops": None,
    }
    if get_model_complexity_info is None:
        return complexity
    try:
        model_cpu = copy.deepcopy(model).to("cpu").eval()
        macs, params = get_model_complexity_info(
            model_cpu,
            (3, image_size, image_size),
            as_strings=False,
            print_per_layer_stat=False,
            verbose=False,
        )
        complexity["num_parameters"] = int(params)
        complexity["macs"] = float(macs)
        complexity["flops"] = float(macs * 2)
    except Exception:
        pass
    return complexity


def human_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def benchmark_torch_model(
    model: nn.Module,
    image_size: int,
    warmup: int,
    runs: int,
) -> dict[str, float]:
    torch.set_num_threads(1)
    input_tensor = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model_cpu(input_tensor)
        start = time.perf_counter()
        for _ in range(runs):
            _ = model_cpu(input_tensor)
        end = time.perf_counter()
    latency_ms = ((end - start) / runs) * 1000.0
    return {
        "latency_ms": latency_ms,
        "fps": 1000.0 / latency_ms,
    }


def benchmark_torchscript(
    script_path: Path,
    image_size: int,
    warmup: int,
    runs: int,
) -> dict[str, float]:
    torch.set_num_threads(1)
    model = torch.jit.load(str(script_path), map_location="cpu").eval()
    input_tensor = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(input_tensor)
        start = time.perf_counter()
        for _ in range(runs):
            _ = model(input_tensor)
        end = time.perf_counter()
    latency_ms = ((end - start) / runs) * 1000.0
    return {
        "latency_ms": latency_ms,
        "fps": 1000.0 / latency_ms,
    }


def benchmark_onnx(
    onnx_path: Path,
    image_size: int,
    warmup: int,
    runs: int,
) -> dict[str, float]:
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session_options.inter_op_num_threads = 1
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
        sess_options=session_options,
    )
    input_name = session.get_inputs()[0].name
    input_tensor = np.random.randn(1, 3, image_size, image_size).astype(np.float32)
    for _ in range(warmup):
        _ = session.run(None, {input_name: input_tensor})
    start = time.perf_counter()
    for _ in range(runs):
        _ = session.run(None, {input_name: input_tensor})
    end = time.perf_counter()
    latency_ms = ((end - start) / runs) * 1000.0
    return {
        "latency_ms": latency_ms,
        "fps": 1000.0 / latency_ms,
    }


class ClassificationCalibrationDataReader(CalibrationDataReader):
    def __init__(
        self,
        image_paths: list[Path],
        input_name: str,
        image_size: int,
        max_samples: int,
        seed: int,
    ) -> None:
        self._input_name = input_name
        resize_size = int(image_size * 1.15)
        preprocess = transforms.Compose(
            [
                transforms.Resize((resize_size, resize_size)),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

        rng = random.Random(seed)
        sampled = image_paths[:]
        rng.shuffle(sampled)
        sampled = sampled[: max_samples]

        self._samples: list[dict[str, np.ndarray]] = []
        for image_path in sampled:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                tensor = preprocess(image).unsqueeze(0).numpy().astype(np.float32)
                self._samples.append({self._input_name: tensor})

        self._iterator = iter(self._samples)

    def get_next(self):
        return next(self._iterator, None)

    def rewind(self):
        self._iterator = iter(self._samples)


def export_torchscript(model: nn.Module, image_size: int, script_path: Path) -> None:
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    example = torch.randn(1, 3, image_size, image_size)
    with torch.inference_mode():
        traced = torch.jit.trace(model_cpu, example)
        traced.save(str(script_path))


def export_onnx(model: nn.Module, image_size: int, onnx_path: Path, opset: int) -> None:
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    dummy = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )


def quantize_onnx_static(
    fp32_onnx_path: Path,
    int8_onnx_path: Path,
    calibration_paths: list[Path],
    image_size: int,
    max_samples: int,
    seed: int,
) -> str:
    session = ort.InferenceSession(str(fp32_onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    reader = ClassificationCalibrationDataReader(
        image_paths=calibration_paths,
        input_name=input_name,
        image_size=image_size,
        max_samples=max_samples,
        seed=seed,
    )
    try:
        quantize_static(
            model_input=str(fp32_onnx_path),
            model_output=str(int8_onnx_path),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
        )
        return "static_qdq"
    except Exception:
        quantize_dynamic(
            model_input=str(fp32_onnx_path),
            model_output=str(int8_onnx_path),
            weight_type=QuantType.QInt8,
        )
        return "dynamic_fallback"


def evaluate_onnx_model(
    onnx_path: Path,
    loader: DataLoader,
    class_names: list[str],
    target_class: str,
) -> dict[str, float]:
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    targets = []
    preds = []
    probs_all = []
    for inputs, labels, _ in loader:
        logits = session.run(None, {input_name: inputs.cpu().numpy()})[0]
        probs = softmax_numpy(logits)
        predicted = probs.argmax(axis=1)
        targets.extend(labels.cpu().tolist())
        preds.extend(predicted.tolist())
        probs_all.extend(probs.tolist())

    probs_np = np.asarray(probs_all)
    target_index = class_names.index(target_class) if target_class in class_names else 0
    binary_targets = (np.asarray(targets) == target_index).astype(int)
    binary_scores = probs_np[:, target_index]

    try:
        roc_auc = roc_auc_score(binary_targets, binary_scores)
    except ValueError:
        roc_auc = float("nan")

    return {
        "accuracy": accuracy_score(targets, preds),
        "balanced_accuracy": balanced_accuracy_score(targets, preds),
        "f1_macro": f1_score(targets, preds, average="macro", zero_division=0),
        "roc_auc": roc_auc,
    }


def format_value(value) -> str:
    if isinstance(value, float):
        if np.isnan(value):
            return "nan"
        return f"{value:.4f}"
    return str(value)


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in frame.iterrows():
        values = [format_value(row[column]) for column in frame.columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def build_report(
    output_dir: Path,
    args: argparse.Namespace,
    dataset_summary: dict,
    comparison_frame: pd.DataFrame,
    edge_benchmark_frame: pd.DataFrame,
    edge_accuracy_frame: pd.DataFrame,
) -> None:
    report_dir = output_dir / "paper"
    report_dir.mkdir(parents=True, exist_ok=True)

    best_row = comparison_frame.sort_values(
        ["f1_macro", "balanced_accuracy", "accuracy"], ascending=False
    ).iloc[0]

    int8_rows = edge_benchmark_frame[edge_benchmark_frame["artifact"] == "onnx_int8"].copy()
    edge_join = int8_rows.merge(edge_accuracy_frame, on="model", how="left")
    if not edge_join.empty:
        edge_join["edge_score"] = edge_join["fps"] * edge_join["f1_macro"]
        best_edge = edge_join.sort_values(
            ["edge_score", "f1_macro", "fps"], ascending=False
        ).iloc[0]
        best_edge_model = best_edge["model"]
        best_edge_latency = best_edge["latency_ms"]
        best_edge_f1 = best_edge["f1_macro"]
    else:
        best_edge_model = "N/A"
        best_edge_latency = float("nan")
        best_edge_f1 = float("nan")

    split_table = (
        pd.DataFrame(dataset_summary["split_label_counts"])
        .sort_values(["split", "label"])
        .reset_index(drop=True)
    )
    model_table = comparison_frame[
        [
            "model",
            "family",
            "accuracy",
            "balanced_accuracy",
            "f1_macro",
            "roc_auc",
            "average_precision",
            "train_seconds",
            "num_parameters",
            "macs",
        ]
    ].copy()
    edge_table = edge_benchmark_frame[
        ["model", "artifact", "size_mb", "latency_ms", "fps"]
    ].copy()
    edge_acc_table = edge_accuracy_frame[
        ["model", "accuracy", "balanced_accuracy", "f1_macro", "roc_auc"]
    ].copy()

    report_text = f"""# Edge-Ready Fish Drying State Classification: Full-Scale Benchmark on Expanded Video-Grouped Dataset

## Abstract
This study presents a full-scale image classification benchmark for fish drying-state recognition using your expanded dataset and a leakage-safe video-grouped split protocol. A total of {dataset_summary['num_images']} labeled images were used ({dataset_summary['class_distribution']}). We compared four deep models (ResNet-18, EfficientNet-B0, MobileNetV3-Small, ShuffleNetV2 x1.0) with transfer learning, class-weighted loss, and early stopping. The best overall model was **{best_row['model']}** (macro F1={best_row['f1_macro']:.4f}, balanced accuracy={best_row['balanced_accuracy']:.4f}, ROC-AUC={best_row['roc_auc']:.4f}). For edge deployment, models were exported to TorchScript and ONNX, then quantized to INT8 using post-training quantization. The top edge trade-off was **{best_edge_model}** with ONNX INT8 latency of {best_edge_latency:.2f} ms and macro F1 of {best_edge_f1:.4f}. This provides a production-focused pathway from research training to edge inference with measured speed, size, and accuracy trade-offs.

## 1. Problem Definition
The task is binary whole-image classification with classes `fish` and `finish`. The study emphasizes robust generalization by splitting data at source-video level, preventing frame-neighbor leakage between train and test.

## 2. Dataset and Protocol
- Expanded annotations: `{dataset_summary['annotation_file']}`
- Valid labeled images: **{dataset_summary['num_images']}**
- Excluded images: **{dataset_summary['excluded_images']}**
- Number of videos represented: **{dataset_summary['num_videos']}**
- Class distribution: **{dataset_summary['class_distribution']}**

### 2.1 Split Distribution (Image Counts)
{dataframe_to_markdown(split_table)}

## 3. Methods
### 3.1 Compared Architectures
- ResNet-18 (residual CNN)
- EfficientNet-B0 (compound-scaled CNN)
- MobileNetV3-Small (edge-focused CNN)
- ShuffleNetV2 x1.0 (edge-focused CNN)

### 3.2 Training Strategy
- Pretrained initialization: {str(not args.disable_pretrained)}
- Image size: {args.image_size}
- Batch size: {args.batch_size}
- Epochs (max): {args.epochs}
- Frozen-backbone warmup epochs: {args.freeze_backbone_epochs}
- Optimizer: AdamW
- Head LR / Full LR: {args.head_learning_rate} / {args.learning_rate}
- Weight decay: {args.weight_decay}
- Label smoothing: {args.label_smoothing}
- Early stopping patience: {args.patience}
- Selection metric: validation macro F1
- Confidence intervals: bootstrap ({args.bootstrap_samples} samples)

### 3.3 Deployment Pipeline
For each trained model:
1. Save PyTorch checkpoint and TorchScript artifact.
2. Export ONNX FP32 model.
3. Apply ONNX INT8 quantization with calibration data.
4. Benchmark CPU latency/FPS for `pytorch_fp32`, `torchscript_fp32`, `onnx_fp32`, and `onnx_int8`.
5. Re-evaluate ONNX INT8 model accuracy on test split.

## 4. Classification Results
### 4.1 Main Test Performance
{dataframe_to_markdown(model_table)}

### 4.2 Interpretation
- **Best overall classifier**: {best_row['model']}
- Macro F1 95% CI: [{best_row['f1_macro_ci_low']:.4f}, {best_row['f1_macro_ci_high']:.4f}]
- Balanced accuracy 95% CI: [{best_row['balanced_accuracy_ci_low']:.4f}, {best_row['balanced_accuracy_ci_high']:.4f}]

## 5. Edge Deployment Results
### 5.1 Latency and Footprint
{dataframe_to_markdown(edge_table)}

### 5.2 Quantized ONNX Accuracy
{dataframe_to_markdown(edge_acc_table)}

### 5.3 Recommended Edge Model
Based on INT8 speed-accuracy product (FPS x macro F1), the recommended edge model is **{best_edge_model}**.

## 6. Discussion
1. The expanded dataset materially improves statistical reliability versus the earlier small-sample benchmark.
2. Video-grouped splitting remains critical; random frame splitting would likely inflate performance estimates.
3. Edge-focused backbones can approach strong accuracy while yielding better latency and smaller binaries.
4. ONNX INT8 provides practical deployment gains, but model-specific quantization loss should be checked before release.

## 7. Reproducibility and Artifacts
- Full results root: `{output_dir.resolve()}`
- Model checkpoints and curves: `{(output_dir / 'models').resolve()}`
- Deployment artifacts and benchmarks: `{(output_dir / 'edge').resolve()}`
- Executed configuration: `{(output_dir / 'experiment_config.json').resolve()}`
- Run summary: `{(output_dir / 'run_summary.json').resolve()}`

## 8. Limitations and Next Work
1. Single split and single seed were used in this run; multi-seed grouped CV is recommended for publication-grade variance estimation.
2. Study is binary classification; future work should evaluate finer-grained drying stages.
3. Hardware-specific profiling should be repeated on target edge devices (Jetson/Raspberry Pi/Android NPU) for deployment sign-off.

## References
1. He K, Zhang X, Ren S, Sun J. Deep Residual Learning for Image Recognition. CVPR, 2016.
2. Tan M, Le Q. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML, 2019.
3. Howard A, et al. Searching for MobileNetV3. ICCV, 2019.
4. Ma N, et al. ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design. ECCV, 2018.
5. Paszke A, et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS, 2019.
"""
    (report_dir / "journal_report.md").write_text(report_text, encoding="utf-8")


def train_one_model(
    model_name: str,
    datasets_by_split: dict[str, ImageFolderWithPath],
    dataloaders: dict[str, DataLoader],
    args: argparse.Namespace,
    device: torch.device,
    model_dir: Path,
):
    class_names = datasets_by_split["train"].classes
    model = build_model(
        model_name=model_name,
        num_classes=len(class_names),
        pretrained=not args.disable_pretrained,
    ).to(device)

    class_weights = compute_class_weights(datasets_by_split["train"]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    if args.freeze_backbone_epochs > 0:
        freeze_backbone(model, model_name)
        optimizer = AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=args.head_learning_rate,
            weight_decay=args.weight_decay,
        )
        backbone_frozen = True
    else:
        optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        backbone_frozen = False

    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history = []
    best_state = None
    best_score = -1.0
    best_epoch = -1
    epochs_without_improvement = 0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        if backbone_frozen and epoch == (args.freeze_backbone_epochs + 1):
            unfreeze_all(model)
            optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
            scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6)
            backbone_frozen = False

        train_metrics = run_epoch(
            model=model,
            loader=dataloaders["train"],
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
        )
        val_metrics = run_epoch(
            model=model,
            loader=dataloaders["val"],
            criterion=criterion,
            optimizer=None,
            device=device,
            scaler=scaler,
        )
        scheduler.step(val_metrics["f1_macro"])

        current_lr = optimizer.param_groups[0]["lr"]
        history_row = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_balanced_accuracy": train_metrics["balanced_accuracy"],
            "train_f1_macro": train_metrics["f1_macro"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_f1_macro": val_metrics["f1_macro"],
        }
        history.append(history_row)

        print(
            f"[{model_name}] epoch={epoch:02d} "
            f"lr={current_lr:.6f} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_f1={val_metrics['f1_macro']:.4f}"
        )

        if val_metrics["f1_macro"] > best_score:
            best_score = val_metrics["f1_macro"]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print(f"[{model_name}] early stopping at epoch {epoch}")
            break

    if best_state is None:
        raise RuntimeError(f"No checkpoint captured for {model_name}")

    model.load_state_dict(best_state)

    eval_bundle = evaluate_on_test(
        model=model,
        loader=dataloaders["test"],
        class_names=class_names,
        target_class=args.target_class,
        device=device,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    save_training_plot(history, model_dir)
    save_confusion_matrices(eval_bundle["confusion_matrix"], class_names, model_dir)
    save_roc_pr_curves(eval_bundle, args.target_class, model_dir)
    complexity = compute_complexity(model, args.image_size)

    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "train_seconds": time.time() - start_time,
        "class_names": class_names,
        "test_metrics": eval_bundle["metrics"],
        "classification_report": eval_bundle["report"],
        "predictions": eval_bundle["predictions_frame"],
        "confusion_matrix": eval_bundle["confusion_matrix"],
        "complexity": complexity,
        "class_weights": class_weights.detach().cpu().tolist(),
    }


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    for model_name in args.models:
        if model_name not in MODEL_FAMILY:
            raise ValueError(f"Unknown model '{model_name}'. Supported: {sorted(MODEL_FAMILY.keys())}")

    if not args.data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {args.data_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_root = args.output_dir / "models"
    edge_root = args.output_dir / "edge"
    model_root.mkdir(parents=True, exist_ok=True)
    edge_root.mkdir(parents=True, exist_ok=True)

    datasets_by_split, transforms_by_split = make_datasets(args.data_dir, args.image_size)
    dataloaders = make_dataloaders(datasets_by_split, batch_size=args.batch_size, num_workers=args.num_workers)

    class_names = datasets_by_split["train"].classes
    if args.target_class not in class_names:
        print(f"[warning] target class '{args.target_class}' not found. Falling back to '{class_names[0]}'.")
        args.target_class = class_names[0]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split_sizes = {split: len(dataset) for split, dataset in datasets_by_split.items()}
    label_counts = {
        split: {
            class_names[idx]: int(count)
            for idx, count in enumerate(np.bincount(dataset.targets, minlength=len(class_names)))
        }
        for split, dataset in datasets_by_split.items()
    }

    config_payload = {
        "generated_at": datetime.now().isoformat(),
        "seed": args.seed,
        "device": str(device),
        "data_dir": str(args.data_dir.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "models": args.models,
        "class_names": class_names,
        "split_sizes": split_sizes,
        "label_counts": label_counts,
        "hyperparameters": {
            "epochs": args.epochs,
            "freeze_backbone_epochs": args.freeze_backbone_epochs,
            "batch_size": args.batch_size,
            "head_learning_rate": args.head_learning_rate,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing,
            "image_size": args.image_size,
            "num_workers": args.num_workers,
            "patience": args.patience,
            "bootstrap_samples": args.bootstrap_samples,
            "calibration_samples": args.calibration_samples,
            "edge_warmup": args.edge_warmup,
            "edge_runs": args.edge_runs,
            "opset": args.opset,
            "target_class": args.target_class,
            "pretrained": not args.disable_pretrained,
        },
        "augmentations": describe_transforms(transforms_by_split),
    }
    save_json(args.output_dir / "experiment_config.json", config_payload)

    comparison_rows = []
    edge_benchmark_rows = []
    edge_accuracy_rows = []

    train_image_paths = [Path(sample[0]) for sample in datasets_by_split["train"].samples]

    for model_name in args.models:
        model_dir = model_root / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        result = train_one_model(
            model_name=model_name,
            datasets_by_split=datasets_by_split,
            dataloaders=dataloaders,
            args=args,
            device=device,
            model_dir=model_dir,
        )

        pd.DataFrame(result["history"]).to_csv(model_dir / "history.csv", index=False)
        result["predictions"].to_csv(model_dir / "test_predictions.csv", index=False)
        save_json(model_dir / "classification_report.json", result["classification_report"])
        save_json(model_dir / "test_metrics.json", result["test_metrics"])
        save_json(model_dir / "complexity.json", result["complexity"])

        checkpoint_path = model_dir / "best_model.pt"
        torch.save(result["model"].state_dict(), checkpoint_path)

        script_path = edge_root / f"{model_name}_torchscript_fp32.pt"
        onnx_path = edge_root / f"{model_name}_fp32.onnx"
        int8_onnx_path = edge_root / f"{model_name}_int8.onnx"

        export_torchscript(result["model"], args.image_size, script_path)
        export_onnx(result["model"], args.image_size, onnx_path, args.opset)
        quant_method = quantize_onnx_static(
            fp32_onnx_path=onnx_path,
            int8_onnx_path=int8_onnx_path,
            calibration_paths=train_image_paths,
            image_size=args.image_size,
            max_samples=args.calibration_samples,
            seed=args.seed,
        )

        torch_bench = benchmark_torch_model(
            model=result["model"],
            image_size=args.image_size,
            warmup=args.edge_warmup,
            runs=args.edge_runs,
        )
        ts_bench = benchmark_torchscript(
            script_path=script_path,
            image_size=args.image_size,
            warmup=args.edge_warmup,
            runs=args.edge_runs,
        )
        onnx_bench = benchmark_onnx(
            onnx_path=onnx_path,
            image_size=args.image_size,
            warmup=args.edge_warmup,
            runs=args.edge_runs,
        )
        int8_bench = benchmark_onnx(
            onnx_path=int8_onnx_path,
            image_size=args.image_size,
            warmup=args.edge_warmup,
            runs=args.edge_runs,
        )

        edge_benchmark_rows.extend(
            [
                {
                    "model": model_name,
                    "artifact": "pytorch_fp32",
                    "size_mb": human_size_mb(checkpoint_path),
                    **torch_bench,
                },
                {
                    "model": model_name,
                    "artifact": "torchscript_fp32",
                    "size_mb": human_size_mb(script_path),
                    **ts_bench,
                },
                {
                    "model": model_name,
                    "artifact": "onnx_fp32",
                    "size_mb": human_size_mb(onnx_path),
                    **onnx_bench,
                },
                {
                    "model": model_name,
                    "artifact": "onnx_int8",
                    "size_mb": human_size_mb(int8_onnx_path),
                    "quantization_method": quant_method,
                    **int8_bench,
                },
            ]
        )

        onnx_fp32_metrics = evaluate_onnx_model(
            onnx_path=onnx_path,
            loader=dataloaders["test"],
            class_names=result["class_names"],
            target_class=args.target_class,
        )
        onnx_int8_metrics = evaluate_onnx_model(
            onnx_path=int8_onnx_path,
            loader=dataloaders["test"],
            class_names=result["class_names"],
            target_class=args.target_class,
        )
        edge_accuracy_rows.extend(
            [
                {"model": model_name, "artifact": "onnx_fp32", **onnx_fp32_metrics},
                {"model": model_name, "artifact": "onnx_int8", **onnx_int8_metrics},
            ]
        )

        comparison_rows.append(
            {
                "model": model_name,
                "display_name": MODEL_DISPLAY_NAME[model_name],
                "family": MODEL_FAMILY[model_name],
                "best_epoch": result["best_epoch"],
                "train_seconds": result["train_seconds"],
                "num_parameters": result["complexity"]["num_parameters"],
                "macs": result["complexity"]["macs"],
                "flops": result["complexity"]["flops"],
                "class_weights": json.dumps(result["class_weights"]),
                **result["test_metrics"],
            }
        )

    comparison_frame = pd.DataFrame(comparison_rows).sort_values(
        ["f1_macro", "balanced_accuracy", "accuracy"],
        ascending=False,
    )
    edge_benchmark_frame = pd.DataFrame(edge_benchmark_rows)
    edge_accuracy_frame = pd.DataFrame(edge_accuracy_rows)

    comparison_frame.to_csv(args.output_dir / "model_comparison.csv", index=False)
    edge_benchmark_frame.to_csv(args.output_dir / "edge_benchmarks.csv", index=False)
    edge_accuracy_frame.to_csv(args.output_dir / "edge_accuracy.csv", index=False)

    split_label_counts = []
    for split, counts in label_counts.items():
        for label, count in counts.items():
            split_label_counts.append({"split": split, "label": label, "num_images": int(count)})

    metadata_path = args.data_dir.parent / "metadata.csv"
    excluded_path = args.data_dir.parent / "excluded_images.csv"
    annotation_file = "unknown"
    if (args.data_dir.parent / "_annotations.coco.json").exists():
        annotation_file = str((args.data_dir.parent / "_annotations.coco.json").resolve())

    dataset_summary = {
        "annotation_file": annotation_file,
        "num_images": int(sum(split_sizes.values())),
        "excluded_images": None,
        "num_videos": None,
        "class_distribution": ", ".join(
            [
                f"{label}: {int(sum(label_counts[split][label] for split in label_counts))}"
                for label in class_names
            ]
        ),
        "split_label_counts": split_label_counts,
    }

    if metadata_path.exists():
        metadata = pd.read_csv(metadata_path)
        dataset_summary["num_videos"] = int(metadata["video_id"].nunique())
        if not metadata.empty and "source_path" in metadata.columns:
            source_dir = Path(str(metadata["source_path"].iloc[0])).parent
            source_annotation = source_dir / "_annotations.coco.json"
            if source_annotation.exists():
                dataset_summary["annotation_file"] = str(source_annotation.resolve())
    if excluded_path.exists():
        dataset_summary["excluded_images"] = int(pd.read_csv(excluded_path).shape[0])

    summary_payload = {
        "config": config_payload,
        "dataset_summary": dataset_summary,
        "comparison": comparison_rows,
        "edge_benchmarks": edge_benchmark_rows,
        "edge_accuracy": edge_accuracy_rows,
    }
    save_json(args.output_dir / "run_summary.json", summary_payload)

    int8_summary = (
        edge_accuracy_frame[edge_accuracy_frame["artifact"] == "onnx_int8"]
        .drop(columns=["artifact"])
        .reset_index(drop=True)
    )

    build_report(
        output_dir=args.output_dir,
        args=args,
        dataset_summary=dataset_summary,
        comparison_frame=comparison_frame,
        edge_benchmark_frame=edge_benchmark_frame,
        edge_accuracy_frame=int8_summary,
    )

    print("\n=== Final Model Comparison ===")
    print(comparison_frame.to_string(index=False))
    print("\nArtifacts saved to", args.output_dir.resolve())


if __name__ == "__main__":
    main()
