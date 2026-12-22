import os
import random
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from scipy.stats import entropy
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    create_calibrator,
    quantize_static,
)
from onnxruntime.quantization.calibrate import HistogramCollector, smooth_distribution
from onnxruntime.quantization.qdq_quantizer import QDQQuantizer
from onnxruntime.quantization.quant_utils import load_model_with_shape_infer
from onnxruntime.quantization.registry import QDQRegistry


def fast_get_entropy_threshold(self, histogram, num_quantized_bins):
    """Exact bit-for-bit NumPy vectorization of ONNX Runtime HistogramCollector.get_entropy_threshold."""
    hist = np.asarray(histogram[0])
    hist_edges = histogram[1]
    num_bins = hist.size
    zero_bin_index = num_bins // 2
    num_half_quantized_bin = num_quantized_bins // 2
    dtype = hist_edges.dtype

    csum = np.concatenate(([0], np.cumsum(hist)))
    total_sum = csum[-1]

    n_iters = zero_bin_index - num_half_quantized_bin + 1
    kl_divergence = np.full(n_iters, np.inf, dtype=np.float64)
    thresholds = [None] * n_iters

    for idx_k, i in enumerate(range(num_half_quantized_bin, zero_bin_index + 1, 1)):
        start_index = zero_bin_index - i
        end_index = min(zero_bin_index + i + 1, num_bins)
        thresholds[idx_k] = (hist_edges[start_index], hist_edges[end_index])

        sliced = hist[start_index:end_index]
        p = sliced.copy()
        p[0] += csum[start_index]
        p[-1] += total_sum - csum[end_index]

        nonzeros = (p != 0).astype(np.int64)
        num_merged = sliced.size // num_quantized_bins
        main_len = num_quantized_bins * num_merged

        # Merge bins into quantized_bins identically to ORT loop
        q_bins = sliced[:main_len].reshape(num_quantized_bins, num_merged).sum(axis=1).astype(np.int64)
        if main_len < sliced.size:
            q_bins[-1] += int(sliced[main_len:].sum())

        # Expand quantized bins into q (matching ORT integer floor/truncation into int64 array!)
        norms = nonzeros[:main_len].reshape(num_quantized_bins, num_merged).sum(axis=1)
        q = np.zeros(p.size, dtype=np.int64)
        vals = np.zeros(num_quantized_bins, dtype=np.int64)
        nz_mask = norms != 0
        vals[nz_mask] = (q_bins[nz_mask] / norms[nz_mask]).astype(np.int64)
        q[:main_len] = np.repeat(vals, num_merged)

        p_s = smooth_distribution(p)
        q_s = smooth_distribution(q)
        if p_s is not None and q_s is not None:
            kl_divergence[idx_k] = float(np.array(entropy(p_s, q_s), dtype=dtype))

    min_idx = int(np.argmin(kl_divergence))
    optimal_threshold = thresholds[min_idx]
    min_value = histogram[2]
    max_value = histogram[3]
    if optimal_threshold[0] < min_value:
        optimal_threshold = (min_value, optimal_threshold[1])
    if optimal_threshold[1] > max_value:
        optimal_threshold = (optimal_threshold[0], max_value)
    return optimal_threshold


# Verify bit-for-bit mathematical equivalence against ORT's original function!
_orig_fn = HistogramCollector.get_entropy_threshold
_rng_test = np.random.default_rng(123)
_h_counts = _rng_test.integers(0, 500, size=256, dtype=np.int64)
_h_edges = np.linspace(-5.0, 5.0, 257, dtype=np.float32)
_test_hist = (_h_counts, _h_edges, np.float32(-4.8), np.float32(4.9))
_dummy = object.__new__(HistogramCollector)
_t_orig = _orig_fn(_dummy, _test_hist, 128)
_t_fast = fast_get_entropy_threshold(_dummy, _test_hist, 128)
assert _t_orig == _t_fast, f"Mismatch! orig={_t_orig} vs fast={_t_fast}"
print(f"Verified exact equivalence of vectorized Entropy calibrator: {_t_orig} == {_t_fast}", flush=True)
HistogramCollector.get_entropy_threshold = fast_get_entropy_threshold


DATA_ROOT = Path(r"d:\new_fish\classification_dataset_extended_strict_simtest_v2\images")
TEST_DIR = DATA_ROOT / "test"
TRAIN_DIR = DATA_ROOT / "train"
MODELS_ROOT = Path(r"d:\new_fish\pi5_benchmark_bundle\models")
OUT_CSV = Path(
    r"d:\new_fish\results\jisebi_revision\quantization_diagnostics\quantization_calibration_ablation.csv"
)

RESIZE_SIZE = int(224 * 1.15)
EVAL_TF = transforms.Compose(
    [
        transforms.Resize((RESIZE_SIZE, RESIZE_SIZE)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def softmax(z):
    s = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(s)
    return e / np.sum(e, axis=1, keepdims=True)


class CachedCalReader(CalibrationDataReader):
    def __init__(self, input_name, tensors):
        self._samples = [{input_name: t} for t in tensors]
        self._it = iter(self._samples)

    def get_next(self):
        return next(self._it, None)

    def rewind(self):
        self._it = iter(self._samples)


def main():
    ds = datasets.ImageFolder(TEST_DIR, transform=EVAL_TF)
    xs, ys = [], []
    for x, y in DataLoader(ds, batch_size=64, shuffle=False, num_workers=0):
        xs.append(x.numpy())
        ys.append(y.numpy())
    X_test, y_test = np.concatenate(xs, 0), np.concatenate(ys, 0)

    train_finish = sorted((TRAIN_DIR / "finish").glob("*.jpg"))
    train_fish = sorted((TRAIN_DIR / "fish").glob("*.jpg"))
    rng_bal = random.Random(42)
    fin_c, fish_c = train_finish[:], train_fish[:]
    rng_bal.shuffle(fin_c)
    rng_bal.shuffle(fish_c)
    cal_bal_paths = fin_c[:128] + fish_c[:128]
    rng_bal.shuffle(cal_bal_paths)
    cal_bal_tensors = []
    for p in cal_bal_paths:
        with Image.open(p) as im:
            cal_bal_tensors.append(
                EVAL_TF(im.convert("RGB")).unsqueeze(0).numpy().astype(np.float32)
            )

    def eval_onnx(path):
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0].name
        logits = np.concatenate(
            [sess.run(None, {inp: X_test[i : i + 64]})[0] for i in range(0, len(X_test), 64)],
            axis=0,
        )
        probs = softmax(logits)
        preds = probs.argmax(1)
        margin = logits[:, 0] - logits[:, 1]
        cm = confusion_matrix(y_test, preds, labels=[0, 1])
        return {
            "acc": float(accuracy_score(y_test, preds)),
            "bal": float(balanced_accuracy_score(y_test, preds)),
            "f1": float(f1_score(y_test, preds, average="macro")),
            "auc": float(roc_auc_score((y_test == 0).astype(int), probs[:, 0])),
            "margin": margin,
            "cm": cm.tolist(),
        }

    df = pd.read_csv(OUT_CSV)
    op_types = list(QDQRegistry.keys())

    print("=== RERUNNING QUInt8_Entropy_Bal256 WITH num_bins=2048 ===", flush=True)
    for regime_dir, reg_name in [("pretrain50", "ImageNet"), ("nopretrain50", "Scratch")]:
        for model in ["resnet18", "efficientnet_b0", "mobilenet_v3_small", "shufflenet_v2_x1_0"]:
            fp32_p = MODELS_ROOT / regime_dir / f"{model}_fp32.onnx"
            r32 = eval_onnx(fp32_p)
            sess = ort.InferenceSession(str(fp32_p), providers=["CPUExecutionProvider"])
            inp_name = sess.get_inputs()[0].name
            with tempfile.TemporaryDirectory() as td:
                aug_p = os.path.join(td, "aug.onnx")
                q_p = os.path.join(td, "q.onnx")
                cal = create_calibrator(
                    fp32_p,
                    op_types_to_calibrate=op_types,
                    augmented_model_path=aug_p,
                    calibrate_method=CalibrationMethod.Entropy,
                    extra_options={"num_bins": 2048, "num_quantized_bins": 128, "symmetric": False},
                )
                cal.collect_data(CachedCalReader(inp_name, cal_bal_tensors))
                tensors_range = cal.compute_data()
                del cal
                m_proto = load_model_with_shape_infer(fp32_p)
                quantizer = QDQQuantizer(
                    m_proto,
                    per_channel=True,
                    reduce_range=False,
                    weight_qType=QuantType.QInt8,
                    activation_qType=QuantType.QUInt8,
                    tensors_range=tensors_range,
                    nodes_to_quantize=[],
                    nodes_to_exclude=[],
                    op_types_to_quantize=op_types,
                    extra_options={},
                )
                quantizer.quantize_model()
                quantizer.model.save_model_to_file(q_p, False)
                qm = eval_onnx(q_p)

            mask = (
                (df["regime"] == reg_name)
                & (df["model"] == model)
                & (df["config"] == "QUInt8_Entropy_Bal256")
            )
            old_f1 = df.loc[mask, "int8_f1"].values[0]
            df.loc[mask, "int8_f1"] = round(qm["f1"], 4)
            df.loc[mask, "int8_bal_acc"] = round(qm["bal"], 4)
            df.loc[mask, "int8_auc"] = round(qm["auc"], 4)
            df.loc[mask, "delta_f1"] = round(qm["f1"] - r32["f1"], 4)
            print(
                f"{reg_name:8s} {model:18s}: old(128)={old_f1:.4f} -> new(2048)={qm['f1']:.4f} "
                f"(bal={qm['bal']:.4f}, auc={qm['auc']:.4f}, cm={qm['cm']})",
                flush=True,
            )

    df.to_csv(OUT_CSV, index=False)
    print("\nUpdated:", OUT_CSV, flush=True)

    print("\n=== CHECK SCRATCH MOBILENETV3-SMALL BALANCED CALIBRATION LOGIT MARGINS ===", flush=True)
    fp32_p = MODELS_ROOT / "nopretrain50" / "mobilenet_v3_small_fp32.onnx"
    r32 = eval_onnx(fp32_p)
    print(
        f"FP32: f1={r32['f1']:.4f}, bal={r32['bal']:.4f}, auc={r32['auc']:.4f}, "
        f"mean_margin={r32['margin'].mean():+.4f}, cm={r32['cm']}",
        flush=True,
    )
    sess = ort.InferenceSession(str(fp32_p), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    for label, act_t in [
        ("QInt8_MinMax_Bal256", QuantType.QInt8),
        ("QUInt8_MinMax_Bal256", QuantType.QUInt8),
    ]:
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tf:
            qp = tf.name
        quantize_static(
            str(fp32_p),
            qp,
            CachedCalReader(inp_name, cal_bal_tensors),
            quant_format=QuantFormat.QDQ,
            activation_type=act_t,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.MinMax,
        )
        qm = eval_onnx(qp)
        os.remove(qp)
        diff = qm["margin"] - r32["margin"]
        corr = float(np.corrcoef(r32["margin"], qm["margin"])[0, 1])
        print(
            f"{label:22s}: f1={qm['f1']:.4f}, bal={qm['bal']:.4f}, auc={qm['auc']:.4f}, "
            f"margin_shift={diff.mean():+.4f}, corr={corr:.4f}, cm={qm['cm']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
