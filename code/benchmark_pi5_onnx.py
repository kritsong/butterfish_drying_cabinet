import argparse
import csv
import json
import platform
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark exported ONNX models on Raspberry Pi 5 and optionally evaluate accuracy."
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Directory searched recursively for .onnx models.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / datetime.now().strftime("%Y%m%d_%H%M%S"),
        help="Directory for CSV, JSON, and optional prediction outputs.",
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=None,
        help="Optional ImageFolder-style directory with class subfolders for accuracy evaluation.",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--runs", type=int, default=300)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--artifact-filter",
        nargs="*",
        default=None,
        help="Optional artifact names to keep, e.g. onnx_int8 onnx_fp32.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Evaluation batch size. Keep 1 for the most conservative Pi measurement path.",
    )
    return parser.parse_args()


def run_command(command: list[str]) -> str | None:
    try:
        result = subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except Exception:
        return None
    return result.stdout.strip()


def collect_device_info() -> dict:
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "onnxruntime_version": ort.__version__,
        "lscpu": run_command(["lscpu"]),
        "cpuinfo": Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        if Path("/proc/cpuinfo").exists()
        else None,
        "os_release": Path("/etc/os-release").read_text(encoding="utf-8", errors="ignore")
        if Path("/etc/os-release").exists()
        else None,
        "vcgencmd_measure_temp": run_command(["vcgencmd", "measure_temp"]),
        "vcgencmd_measure_clock_arm": run_command(["vcgencmd", "measure_clock", "arm"]),
        "vcgencmd_get_throttled": run_command(["vcgencmd", "get_throttled"]),
    }
    return info


def parse_model_entry(path: Path) -> dict:
    stem = path.stem
    artifact = "unknown"
    model_name = stem
    quantization_method = ""
    if stem.endswith("_int8"):
        artifact = "onnx_int8"
        model_name = stem[: -len("_int8")]
        quantization_method = "static_qdq"
    elif stem.endswith("_fp32"):
        artifact = "onnx_fp32"
        model_name = stem[: -len("_fp32")]
    regime = path.parent.name
    return {
        "path": path,
        "model": model_name,
        "artifact": artifact,
        "regime": regime,
        "size_mb": path.stat().st_size / (1024 * 1024),
        "quantization_method": quantization_method,
    }


def discover_models(models_dir: Path, artifact_filter: set[str] | None) -> list[dict]:
    entries = []
    for path in sorted(models_dir.rglob("*.onnx")):
        entry = parse_model_entry(path)
        if artifact_filter and entry["artifact"] not in artifact_filter:
            continue
        entries.append(entry)
    if not entries:
        raise FileNotFoundError(f"No ONNX models found under {models_dir}")
    return entries


def build_session(model_path: Path, threads: int) -> ort.InferenceSession:
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session_options.intra_op_num_threads = threads
    session_options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(model_path),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    return session


def resolve_input_shape(session: ort.InferenceSession, image_size: int) -> tuple[str, list[int]]:
    input_meta = session.get_inputs()[0]
    resolved = []
    default_shape = [1, 3, image_size, image_size]
    for idx, dim in enumerate(input_meta.shape):
        if isinstance(dim, int) and dim > 0:
            resolved.append(dim)
        else:
            resolved.append(default_shape[idx] if idx < len(default_shape) else 1)
    return input_meta.name, resolved


def benchmark_session(session: ort.InferenceSession, image_size: int, warmup: int, runs: int) -> dict:
    input_name, shape = resolve_input_shape(session, image_size)
    dummy = np.zeros(shape, dtype=np.float32)
    for _ in range(warmup):
        session.run(None, {input_name: dummy})
    timings_ms = []
    for _ in range(runs):
        start = time.perf_counter()
        session.run(None, {input_name: dummy})
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        timings_ms.append(elapsed_ms)
    timings = np.array(timings_ms, dtype=np.float64)
    return {
        "latency_ms_mean": float(np.mean(timings)),
        "latency_ms_median": float(np.median(timings)),
        "latency_ms_std": float(np.std(timings)),
        "latency_ms_p95": float(np.percentile(timings, 95)),
        "fps_from_median": float(1000.0 / np.median(timings)),
    }


def center_crop_rgb(image: Image.Image, image_size: int) -> Image.Image:
    eval_resize = int(image_size * 1.15)
    image = image.convert("RGB").resize((eval_resize, eval_resize), Image.BILINEAR)
    left = (eval_resize - image_size) // 2
    top = (eval_resize - image_size) // 2
    right = left + image_size
    bottom = top + image_size
    return image.crop((left, top, right, bottom))


def preprocess_image(path: Path, image_size: int) -> np.ndarray:
    image = Image.open(path)
    image = center_crop_rgb(image, image_size)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    array = np.transpose(array, (2, 0, 1))
    return array


def load_eval_samples(eval_dir: Path) -> tuple[list[Path], list[int], list[str]]:
    valid_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    class_dirs = sorted(
        [
            path
            for path in eval_dir.iterdir()
            if path.is_dir() and not path.name.startswith(".") and not path.name.startswith("__")
        ],
        key=lambda path: path.name,
    )
    if not class_dirs:
        raise FileNotFoundError(f"No class directories found in {eval_dir}")

    class_names = []
    image_paths = []
    labels = []
    for class_dir in class_dirs:
        class_images = []
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in valid_suffixes:
                class_images.append(path)
        if not class_images:
            continue
        class_index = len(class_names)
        class_names.append(class_dir.name)
        image_paths.extend(class_images)
        labels.extend([class_index] * len(class_images))

    if not class_names:
        raise FileNotFoundError(f"No image files found in class directories under {eval_dir}")
    if not image_paths:
        raise FileNotFoundError(f"No images found in {eval_dir}")
    return image_paths, labels, class_names


def batched(items: list, batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def evaluate_session(
    session: ort.InferenceSession,
    eval_dir: Path,
    image_size: int,
    batch_size: int,
    predictions_path: Path,
    confusion_path: Path,
) -> dict:
    image_paths, labels, class_names = load_eval_samples(eval_dir)
    input_name, _ = resolve_input_shape(session, image_size)
    all_probs = []
    all_preds = []
    rows = []

    label_array = np.array(labels, dtype=np.int64)
    for batch_paths in batched(image_paths, batch_size):
        batch = np.stack([preprocess_image(path, image_size) for path in batch_paths]).astype(np.float32)
        logits = session.run(None, {input_name: batch})[0]
        if logits.ndim == 1:
            logits = logits[:, None]
        probs = softmax(logits)
        preds = np.argmax(probs, axis=1)
        all_probs.append(probs)
        all_preds.append(preds)
        for path, pred, prob in zip(batch_paths, preds, probs):
            rows.append(
                {
                    "path": str(path),
                    "pred_index": int(pred),
                    "pred_label": class_names[int(pred)],
                    "probabilities": json.dumps(prob.tolist()),
                }
            )

    probabilities = np.concatenate(all_probs, axis=0)
    predictions = np.concatenate(all_preds, axis=0)

    accuracy = accuracy_score(label_array, predictions)
    balanced_accuracy = balanced_accuracy_score(label_array, predictions)
    macro_f1 = f1_score(label_array, predictions, average="macro")

    roc_auc = None
    unique_labels = np.unique(label_array)
    if len(unique_labels) == 2:
        positive_index = 1 if probabilities.shape[1] > 1 else 0
        positive_scores = probabilities[:, positive_index]
        try:
            roc_auc = roc_auc_score(label_array, positive_scores)
        except ValueError:
            roc_auc = None
    elif len(unique_labels) > 2:
        try:
            roc_auc = roc_auc_score(label_array, probabilities, multi_class="ovr", average="macro")
        except ValueError:
            roc_auc = None

    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    confusion_path.parent.mkdir(parents=True, exist_ok=True)
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "pred_index", "pred_label", "probabilities"])
        writer.writeheader()
        writer.writerows(rows)

    cm = confusion_matrix(label_array, predictions, labels=list(range(len(class_names))))
    cm_frame = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_frame.to_csv(confusion_path, index=True)

    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "f1_macro": float(macro_f1),
        "roc_auc": None if roc_auc is None else float(roc_auc),
        "num_samples": int(len(label_array)),
        "class_names": class_names,
    }


def main() -> None:
    args = parse_args()
    artifact_filter = set(args.artifact_filter) if args.artifact_filter else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir = args.output_dir / "predictions"
    confusion_dir = args.output_dir / "confusion_matrices"

    device_info = collect_device_info()
    (args.output_dir / "device_info.json").write_text(
        json.dumps(device_info, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "models_dir": str(args.models_dir.resolve()),
                "eval_dir": None if args.eval_dir is None else str(args.eval_dir.resolve()),
                "output_dir": str(args.output_dir.resolve()),
                "image_size": args.image_size,
                "warmup": args.warmup,
                "runs": args.runs,
                "threads": args.threads,
                "artifact_filter": sorted(artifact_filter) if artifact_filter else None,
                "batch_size": args.batch_size,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    benchmark_rows = []
    accuracy_rows = []

    for entry in discover_models(args.models_dir, artifact_filter):
        print(f"Benchmarking {entry['regime']}/{entry['model']} [{entry['artifact']}]")
        session = build_session(entry["path"], args.threads)
        benchmark = benchmark_session(session, args.image_size, args.warmup, args.runs)
        benchmark_rows.append(
            {
                "regime": entry["regime"],
                "model": entry["model"],
                "artifact": entry["artifact"],
                "size_mb": entry["size_mb"],
                "latency_ms_mean": benchmark["latency_ms_mean"],
                "latency_ms_median": benchmark["latency_ms_median"],
                "latency_ms_std": benchmark["latency_ms_std"],
                "latency_ms_p95": benchmark["latency_ms_p95"],
                "fps_from_median": benchmark["fps_from_median"],
                "quantization_method": entry["quantization_method"],
                "threads": args.threads,
                "warmup": args.warmup,
                "runs": args.runs,
                "provider": "CPUExecutionProvider",
                "model_path": str(entry["path"]),
            }
        )

        if args.eval_dir is not None:
            safe_name = f"{entry['regime']}__{entry['model']}__{entry['artifact']}"
            predictions_path = predictions_dir / f"{safe_name}_predictions.csv"
            confusion_path = confusion_dir / f"{safe_name}_confusion.csv"
            accuracy = evaluate_session(
                session=session,
                eval_dir=args.eval_dir,
                image_size=args.image_size,
                batch_size=args.batch_size,
                predictions_path=predictions_path,
                confusion_path=confusion_path,
            )
            accuracy_rows.append(
                {
                    "regime": entry["regime"],
                    "model": entry["model"],
                    "artifact": entry["artifact"],
                    "accuracy": accuracy["accuracy"],
                    "balanced_accuracy": accuracy["balanced_accuracy"],
                    "f1_macro": accuracy["f1_macro"],
                    "roc_auc": accuracy["roc_auc"],
                    "num_samples": accuracy["num_samples"],
                    "class_names": json.dumps(accuracy["class_names"]),
                }
            )

    benchmark_frame = pd.DataFrame(benchmark_rows).sort_values(["regime", "model", "artifact"])
    benchmark_frame.to_csv(args.output_dir / "pi_edge_benchmarks.csv", index=False)

    if accuracy_rows:
        accuracy_frame = pd.DataFrame(accuracy_rows).sort_values(["regime", "model", "artifact"])
        accuracy_frame.to_csv(args.output_dir / "pi_edge_accuracy.csv", index=False)

    summary = {
        "num_models": int(len(benchmark_rows)),
        "benchmarks_csv": str((args.output_dir / "pi_edge_benchmarks.csv").resolve()),
        "accuracy_csv": None if not accuracy_rows else str((args.output_dir / "pi_edge_accuracy.csv").resolve()),
        "device_info_json": str((args.output_dir / "device_info.json").resolve()),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
