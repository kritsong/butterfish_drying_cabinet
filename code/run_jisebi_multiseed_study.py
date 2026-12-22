import copy
import json
import math
import os
import random
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from PIL import Image
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import datasets, models, transforms
from torchvision.transforms import InterpolationMode

OUT_DIR = Path(r"d:\new_fish\results\jisebi_revision\multiseed_study")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_ROOT = Path(r"d:\new_fish\classification_dataset_extended_strict_simtest_v2\images")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SEEDS = [42, 100, 2024, 2025, 2026]
MODEL_NAMES = ["resnet18", "efficientnet_b0", "mobilenet_v3_small", "shufflenet_v2_x1_0"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def softmax_np(z: np.ndarray) -> np.ndarray:
    s = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(s)
    return e / np.sum(e, axis=1, keepdims=True)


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
    raise ValueError(model_name)


def freeze_backbone(model: nn.Module, model_name: str) -> None:
    for p in model.parameters():
        p.requires_grad = False
    head = (
        model.fc
        if model_name in {"resnet18", "shufflenet_v2_x1_0"}
        else (model.classifier[1] if model_name == "efficientnet_b0" else model.classifier[3])
    )
    for p in head.parameters():
        p.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = True


def rgb_to_hsv_torch(rgb: torch.Tensor) -> torch.Tensor:
    # rgb: [B, 3, H, W] in [0, 1]
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    maxc, max_idx = rgb.max(dim=1)
    minc = rgb.min(dim=1).values
    v = maxc
    deltac = maxc - minc
    s = torch.where(maxc > 0, deltac / maxc.clamp(min=1e-7), torch.zeros_like(maxc))
    h = torch.zeros_like(maxc)
    mask = deltac > 1e-7
    rc = torch.where(mask, (maxc - r) / deltac.clamp(min=1e-7), torch.zeros_like(r))
    gc = torch.where(mask, (maxc - g) / deltac.clamp(min=1e-7), torch.zeros_like(g))
    bc = torch.where(mask, (maxc - b) / deltac.clamp(min=1e-7), torch.zeros_like(b))
    h = torch.where(mask & (max_idx == 0), bc - gc, h)
    h = torch.where(mask & (max_idx == 1), 2.0 + rc - bc, h)
    h = torch.where(mask & (max_idx == 2), 4.0 + gc - rc, h)
    h = (h / 6.0) % 1.0
    return torch.stack([h, s, v], dim=1)


def hsv_to_rgb_torch(hsv: torch.Tensor) -> torch.Tensor:
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    h6 = h * 6.0
    i = torch.floor(h6).long() % 6
    f = h6 - torch.floor(h6)
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    r = torch.select(torch.stack([v, q, p, p, t, v], dim=1), 1, 0)
    # Gather per-pixel from 6 cases
    r = torch.stack([v, q, p, p, t, v], dim=1).gather(1, i.unsqueeze(1)).squeeze(1)
    g = torch.stack([t, v, v, q, p, p], dim=1).gather(1, i.unsqueeze(1)).squeeze(1)
    b = torch.stack([p, p, t, v, v, q], dim=1).gather(1, i.unsqueeze(1)).squeeze(1)
    return torch.stack([r, g, b], dim=1).clamp(0.0, 1.0)


def gpu_train_augment(
    xb_u8: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    """Exact GPU equivalent of RandomHorizontalFlip + RandomRotation(12) + ColorJitter(0.2,0.2,0.2,0.04) + Normalize
    on exact RandomResizedCrop(224, scale=(0.75,1.0), ratio=(0.8,1.25)) pre-cropped 224x224 uint8 images."""
    B, C, H, W = xb_u8.shape
    device = xb_u8.device
    x = xb_u8.float().div_(255.0)

    # Independent per-sample hflip (p=0.5) + rotation [-12, +12] deg
    hflip = torch.where(torch.rand(B, device=device) < 0.5, -1.0, 1.0)
    angle = torch.empty(B, device=device).uniform_(-12.0, 12.0) * (math.pi / 180.0)
    ca, sa = torch.cos(angle), torch.sin(angle)
    theta = torch.zeros(B, 2, 3, device=device)
    theta[:, 0, 0] = hflip * ca
    theta[:, 0, 1] = -sa
    theta[:, 1, 0] = hflip * sa
    theta[:, 1, 1] = ca
    grid = F.affine_grid(theta, size=(B, C, H, W), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    # Independent per-sample ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04)
    bf = torch.empty(B, 1, 1, 1, device=device).uniform_(0.8, 1.2)
    cf = torch.empty(B, 1, 1, 1, device=device).uniform_(0.8, 1.2)
    sf = torch.empty(B, 1, 1, 1, device=device).uniform_(0.8, 1.2)
    hf = torch.empty(B, 1, 1, device=device).uniform_(-0.04, 0.04)

    x = (x * bf).clamp(0.0, 1.0)
    gray_c = (0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]).mean(dim=(2, 3), keepdim=True)
    x = ((x - gray_c) * cf + gray_c).clamp(0.0, 1.0)
    gray_s = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
    x = ((x - gray_s) * sf + gray_s).clamp(0.0, 1.0)
    hsv = rgb_to_hsv_torch(x)
    hsv[:, 0] = (hsv[:, 0] + hf) % 1.0
    x = hsv_to_rgb_torch(hsv)

    return (x - mean) / std


def preload_splits():
    """Preload train (exact RRC 224x224 uint8), val/test (exact eval float32), and train-eval for ONNX calibration."""
    eval_resize = int(224 * 1.15)
    eval_tf = transforms.Compose(
        [
            transforms.Resize((eval_resize, eval_resize)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    def load_train_pair(item):
        path, label = item
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            # Exact torchvision RandomResizedCrop(224, scale=(0.75,1.0), ratio=(0.8,1.25)) on 1920x1080 -> (0,285,1080,1350)
            w, h = rgb.size
            crop_w = int(round(h * 1.25))
            left = (w - crop_w) // 2
            cropped = rgb.crop((left, 0, left + crop_w, h)).resize((224, 224), Image.Resampling.BILINEAR)
            u8 = np.transpose(np.asarray(cropped, dtype=np.uint8), (2, 0, 1))
            cal_f32 = eval_tf(rgb).numpy().astype(np.float32)
        return u8, cal_f32, label

    def load_eval_item(item):
        path, label = item
        with Image.open(path) as im:
            t = eval_tf(im.convert("RGB")).numpy().astype(np.float32)
        return t, label

    train_ds = datasets.ImageFolder(DATA_ROOT / "train")
    val_ds = datasets.ImageFolder(DATA_ROOT / "val")
    test_ds = datasets.ImageFolder(DATA_ROOT / "test")
    print(f"Preloading splits (train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)})...", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as ex:
        train_res = list(ex.map(load_train_pair, train_ds.samples))
        val_res = list(ex.map(load_eval_item, val_ds.samples))
        test_res = list(ex.map(load_eval_item, test_ds.samples))

    train_u8 = torch.from_numpy(np.stack([r[0] for r in train_res], axis=0))
    train_cal_f32 = np.stack([r[1] for r in train_res], axis=0)
    train_y = torch.tensor([r[2] for r in train_res], dtype=torch.long)

    val_x = torch.from_numpy(np.stack([r[0] for r in val_res], axis=0))
    val_y = torch.tensor([r[1] for r in val_res], dtype=torch.long)

    test_x = torch.from_numpy(np.stack([r[0] for r in test_res], axis=0))
    test_y = torch.tensor([r[1] for r in test_res], dtype=torch.long)
    print(f"Preloaded all splits in {time.time() - t0:.1f}s.", flush=True)
    return train_u8, train_cal_f32, train_y, val_x, val_y, test_x, test_y, train_ds.classes


class CachedCalReader(CalibrationDataReader):
    def __init__(self, input_name: str, samples: np.ndarray):
        self._samples = [{input_name: samples[i : i + 1]} for i in range(len(samples))]
        self._it = iter(self._samples)

    def get_next(self):
        return next(self._it, None)

    def rewind(self):
        self._it = iter(self._samples)


def eval_onnx_np(onnx_path: str, X_np: np.ndarray, y_np: np.ndarray) -> dict:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    logits = np.concatenate(
        [sess.run(None, {inp: X_np[i : i + 64]})[0] for i in range(0, len(X_np), 64)], axis=0
    )
    probs = softmax_np(logits)
    preds = probs.argmax(axis=1)
    y_dried = (y_np == 0).astype(int)
    return {
        "acc": float(accuracy_score(y_np, preds)),
        "bal_acc": float(balanced_accuracy_score(y_np, preds)),
        "f1_macro": float(f1_score(y_np, preds, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_dried, probs[:, 0])),
        "ap": float(average_precision_score(y_dried, probs[:, 0])),
        "pred_dried_pct": float(100.0 * (preds == 0).mean()),
    }


def train_and_eval_one(
    model_name: str,
    pretrained: bool,
    seed: int,
    train_u8_gpu: torch.Tensor,
    train_y_gpu: torch.Tensor,
    train_cal_f32: np.ndarray,
    train_y_np: np.ndarray,
    val_x_gpu: torch.Tensor,
    val_y_gpu: torch.Tensor,
    test_x_gpu: torch.Tensor,
    test_x_np: np.ndarray,
    test_y_np: np.ndarray,
    class_weights_gpu: torch.Tensor,
    mean_gpu: torch.Tensor,
    std_gpu: torch.Tensor,
) -> dict:
    set_seed(seed)
    device = train_u8_gpu.device
    model = build_model(model_name, num_classes=2, pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_gpu, label_smoothing=0.05)

    freeze_backbone(model, model_name)
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    backbone_frozen = True

    n_train = len(train_u8_gpu)
    n_val = len(val_x_gpu)
    batch_size = 32

    best_score = -1.0
    best_epoch = -1
    best_state = None
    t0 = time.time()

    for epoch in range(1, 51):
        if backbone_frozen and epoch == 3:
            unfreeze_all(model)
            optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
            scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6)
            backbone_frozen = False

        model.train()
        perm = torch.randperm(n_train, device=device)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            xb = gpu_train_augment(train_u8_gpu[idx], mean_gpu, std_gpu)
            yb = train_y_gpu[idx]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=True):
                out = model(xb)
                loss = criterion(out, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        model.eval()
        val_preds = []
        with torch.inference_mode():
            for i in range(0, n_val, 64):
                with torch.amp.autocast(device_type="cuda", enabled=True):
                    out = model(val_x_gpu[i : i + 64])
                val_preds.append(out.argmax(dim=1).cpu().numpy())
        val_preds_np = np.concatenate(val_preds, axis=0)
        val_f1 = float(f1_score(val_y_gpu.cpu().numpy(), val_preds_np, average="macro", zero_division=0))
        scheduler.step(val_f1)

        if val_f1 > best_score:
            best_score = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    train_sec = time.time() - t0
    model.load_state_dict(best_state)
    model.eval()

    # FP32 PyTorch evaluation on test
    logits_list = []
    with torch.inference_mode():
        for i in range(0, len(test_x_gpu), 64):
            logits_list.append(model(test_x_gpu[i : i + 64]).cpu().numpy())
    fp32_logits = np.concatenate(logits_list, axis=0)
    fp32_probs = softmax_np(fp32_logits)
    fp32_preds = fp32_probs.argmax(axis=1)
    y_dried = (test_y_np == 0).astype(int)

    # Export ONNX FP32 and evaluate both baseline static INT8 (QInt8 MinMax Rand256) and mitigated INT8 (QUInt8 MinMax Bal256)
    with tempfile.TemporaryDirectory() as td:
        fp32_onnx = os.path.join(td, "m_fp32.onnx")
        int8_base_onnx = os.path.join(td, "m_int8_base.onnx")
        int8_mit_onnx = os.path.join(td, "m_int8_mit.onnx")

        model_cpu = copy.deepcopy(model).to("cpu").eval()
        dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
        torch.onnx.export(
            model_cpu,
            dummy,
            fp32_onnx,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        )

        # Calibration indices: random 256 (matching original protocol) and balanced 128+128
        rng = np.random.default_rng(seed)
        rand_idx = rng.choice(len(train_cal_f32), size=256, replace=False)
        cal_rand = train_cal_f32[rand_idx]

        fin_idx = np.where(train_y_np == 0)[0]
        fish_idx = np.where(train_y_np == 1)[0]
        bal_idx = np.concatenate([rng.choice(fin_idx, size=128, replace=False), rng.choice(fish_idx, size=128, replace=False)])
        rng.shuffle(bal_idx)
        cal_bal = train_cal_f32[bal_idx]

        quantize_static(
            model_input=fp32_onnx,
            model_output=int8_base_onnx,
            calibration_data_reader=CachedCalReader("input", cal_rand),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.MinMax,
        )
        m_int8_base = eval_onnx_np(int8_base_onnx, test_x_np, test_y_np)

        quantize_static(
            model_input=fp32_onnx,
            model_output=int8_mit_onnx,
            calibration_data_reader=CachedCalReader("input", cal_bal),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.MinMax,
        )
        m_int8_mit = eval_onnx_np(int8_mit_onnx, test_x_np, test_y_np)

    fp32_f1 = float(f1_score(test_y_np, fp32_preds, average="macro", zero_division=0))
    return {
        "seed": seed,
        "regime": "ImageNet" if pretrained else "Scratch",
        "model": model_name,
        "best_epoch": best_epoch,
        "best_val_f1": round(best_score, 4),
        "train_sec": round(train_sec, 1),
        "fp32_acc": round(float(accuracy_score(test_y_np, fp32_preds)), 4),
        "fp32_bal_acc": round(float(balanced_accuracy_score(test_y_np, fp32_preds)), 4),
        "fp32_f1": round(fp32_f1, 4),
        "fp32_auc": round(float(roc_auc_score(y_dried, fp32_probs[:, 0])), 4),
        "fp32_ap": round(float(average_precision_score(y_dried, fp32_probs[:, 0])), 4),
        "int8_base_acc": round(m_int8_base["acc"], 4),
        "int8_base_bal_acc": round(m_int8_base["bal_acc"], 4),
        "int8_base_f1": round(m_int8_base["f1_macro"], 4),
        "int8_base_auc": round(m_int8_base["roc_auc"], 4),
        "int8_base_delta_f1": round(m_int8_base["f1_macro"] - fp32_f1, 4),
        "int8_base_pred_dried_pct": round(m_int8_base["pred_dried_pct"], 1),
        "int8_mit_acc": round(m_int8_mit["acc"], 4),
        "int8_mit_bal_acc": round(m_int8_mit["bal_acc"], 4),
        "int8_mit_f1": round(m_int8_mit["f1_macro"], 4),
        "int8_mit_auc": round(m_int8_mit["roc_auc"], 4),
        "int8_mit_delta_f1": round(m_int8_mit["f1_macro"] - fp32_f1, 4),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running 5-seed study on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    train_u8, train_cal_f32, train_y, val_x, val_y, test_x, test_y, classes = preload_splits()
    counts = np.bincount(train_y.numpy())
    cw = len(train_y) / (len(counts) * counts)
    class_weights_gpu = torch.tensor(cw, dtype=torch.float32, device=device)

    train_u8_gpu = train_u8.to(device)
    train_y_gpu = train_y.to(device)
    val_x_gpu = val_x.to(device)
    val_y_gpu = val_y.to(device)
    test_x_gpu = test_x.to(device)
    test_x_np = test_x.numpy()
    test_y_np = test_y.numpy()
    train_y_np = train_y.numpy()

    mean_gpu = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std_gpu = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    rows = []
    total = len(SEEDS) * 2 * len(MODEL_NAMES)
    done = 0
    for seed in SEEDS:
        for pretrained in [True, False]:
            for model_name in MODEL_NAMES:
                done += 1
                row = train_and_eval_one(
                    model_name=model_name,
                    pretrained=pretrained,
                    seed=seed,
                    train_u8_gpu=train_u8_gpu,
                    train_y_gpu=train_y_gpu,
                    train_cal_f32=train_cal_f32,
                    train_y_np=train_y_np,
                    val_x_gpu=val_x_gpu,
                    val_y_gpu=val_y_gpu,
                    test_x_gpu=test_x_gpu,
                    test_x_np=test_x_np,
                    test_y_np=test_y_np,
                    class_weights_gpu=class_weights_gpu,
                    mean_gpu=mean_gpu,
                    std_gpu=std_gpu,
                )
                rows.append(row)
                print(
                    f"[{done:02d}/{total}] seed={seed} {row['regime']:8s} {model_name:18s} "
                    f"ep={row['best_epoch']:02d} ({row['train_sec']:4.1f}s) | "
                    f"FP32 F1={row['fp32_f1']:.4f} | INT8(QInt8)={row['int8_base_f1']:.4f} (d={row['int8_base_delta_f1']:+.4f}) | "
                    f"INT8(QUInt8-Bal)={row['int8_mit_f1']:.4f}",
                    flush=True,
                )
                # Checkpoint save after every run
                pd.DataFrame(rows).to_csv(OUT_DIR / "multiseed_all_runs.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "multiseed_all_runs.csv", index=False)

    # Aggregate mean ± SD across the 5 seeds
    metrics = [
        "fp32_acc",
        "fp32_bal_acc",
        "fp32_f1",
        "fp32_auc",
        "int8_base_acc",
        "int8_base_bal_acc",
        "int8_base_f1",
        "int8_base_auc",
        "int8_base_delta_f1",
        "int8_mit_f1",
        "int8_mit_delta_f1",
        "best_epoch",
    ]
    agg_rows = []
    for (regime, model_name), g in df.groupby(["regime", "model"], sort=False):
        rec = {"regime": regime, "model": model_name, "n_seeds": len(g)}
        for m in metrics:
            rec[f"{m}_mean"] = round(float(g[m].mean()), 4)
            rec[f"{m}_sd"] = round(float(g[m].std(ddof=1)), 4)
        agg_rows.append(rec)
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(OUT_DIR / "multiseed_summary_mean_sd.csv", index=False)

    # Paired statistical tests (ImageNet vs Scratch within each architecture on FP32 F1 and INT8 F1)
    stat_rows = []
    for model_name in MODEL_NAMES:
        g_in = df[(df["model"] == model_name) & (df["regime"] == "ImageNet")].sort_values("seed")
        g_sc = df[(df["model"] == model_name) & (df["regime"] == "Scratch")].sort_values("seed")
        for col in ["fp32_f1", "int8_base_f1", "int8_mit_f1"]:
            t_stat, p_val = stats.ttest_rel(g_in[col].values, g_sc[col].values)
            stat_rows.append(
                {
                    "model": model_name,
                    "metric": col,
                    "imagenet_mean": round(float(g_in[col].mean()), 4),
                    "scratch_mean": round(float(g_sc[col].mean()), 4),
                    "mean_diff_in_minus_sc": round(float((g_in[col].values - g_sc[col].values).mean()), 4),
                    "paired_t": round(float(t_stat), 4),
                    "p_value": round(float(p_val), 4),
                }
            )
    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(OUT_DIR / "multiseed_paired_tests.csv", index=False)

    print("\n=== 5-SEED SUMMARY (MEAN ± SD) ===", flush=True)
    for _, r in agg_df.iterrows():
        print(
            f"{r['regime']:8s} | {r['model']:18s} | "
            f"FP32 F1={r['fp32_f1_mean']:.4f}±{r['fp32_f1_sd']:.4f} | "
            f"INT8(Base) F1={r['int8_base_f1_mean']:.4f}±{r['int8_base_f1_sd']:.4f} (d={r['int8_base_delta_f1_mean']:+.4f}) | "
            f"INT8(QUInt8-Bal) F1={r['int8_mit_f1_mean']:.4f}±{r['int8_mit_f1_sd']:.4f}",
            flush=True,
        )
    print("\n=== PAIRED T-TESTS (ImageNet vs Scratch, n=5) ===", flush=True)
    print(stat_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
