import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    create_calibrator,
    quantize_static,
)
from onnxruntime.quantization.qdq_quantizer import QDQQuantizer
from onnxruntime.quantization.quant_utils import load_model_with_shape_infer
from onnxruntime.quantization.registry import QDQRegistry
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

OUT_DIR = Path(r"d:\new_fish\results\jisebi_revision\quantization_diagnostics")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_ROOT = Path(r"d:\new_fish\classification_dataset_extended_strict_simtest_v2\images")
TEST_DIR = DATA_ROOT / "test"
TRAIN_DIR = DATA_ROOT / "train"
CLEAN_TEST_DIR = Path(r"d:\new_fish\classification_dataset_extended_strict\images\test")
MODELS_ROOT = Path(r"d:\new_fish\pi5_benchmark_bundle\models")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
RESIZE_SIZE = int(224 * 1.15)
EVAL_TF = transforms.Compose(
    [
        transforms.Resize((RESIZE_SIZE, RESIZE_SIZE)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


def softmax(z: np.ndarray) -> np.ndarray:
    s = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(s)
    return e / np.sum(e, axis=1, keepdims=True)


def load_folder_tensors(folder: Path):
    ds = datasets.ImageFolder(folder, transform=EVAL_TF)
    xs, ys = [], []
    for x, y in DataLoader(ds, batch_size=64, shuffle=False, num_workers=0):
        xs.append(x.numpy())
        ys.append(y.numpy())
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), ds.classes


def load_paths_tensors(paths: list[Path]) -> list[np.ndarray]:
    out = []
    for p in paths:
        with Image.open(p) as im:
            t = EVAL_TF(im.convert("RGB")).unsqueeze(0).numpy().astype(np.float32)
            out.append(t)
    return out


class CachedCalReader(CalibrationDataReader):
    def __init__(self, input_name: str, tensors: list[np.ndarray]):
        self._samples = [{input_name: t} for t in tensors]
        self._it = iter(self._samples)

    def get_next(self):
        return next(self._it, None)

    def rewind(self):
        self._it = iter(self._samples)


def eval_onnx_tensors(onnx_path: Path | str, X: np.ndarray, y: np.ndarray) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    logits = np.concatenate(
        [sess.run(None, {inp: X[i : i + 64]})[0] for i in range(0, len(X), 64)], axis=0
    )
    probs = softmax(logits)
    preds = probs.argmax(axis=1)
    y_dried = (y == 0).astype(int)
    cm = confusion_matrix(y, preds, labels=[0, 1])
    margin = logits[:, 0] - logits[:, 1]
    return {
        "accuracy": float(accuracy_score(y, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y, preds)),
        "f1_macro": float(f1_score(y, preds, average="macro")),
        "roc_auc": float(roc_auc_score(y_dried, probs[:, 0])),
        "avg_precision": float(average_precision_score(y_dried, probs[:, 0])),
        "pred_dried_pct": float(100.0 * (preds == 0).mean()),
        "recall_dried": float(cm[0, 0] / max(1, cm[0, 0] + cm[0, 1])),
        "recall_inproc": float(cm[1, 1] / max(1, cm[1, 0] + cm[1, 1])),
        "cm": cm.tolist(),
        "logits": logits,
        "preds": preds,
        "margin": margin,
    }


def main():
    print("Loading stress-test and clean-test tensors...")
    X_test, y_test, classes = load_folder_tensors(TEST_DIR)
    print(f"Stress test: {X_test.shape}, classes={classes}")

    X_clean, y_clean = None, None
    if CLEAN_TEST_DIR.exists():
        X_clean, y_clean, _ = load_folder_tensors(CLEAN_TEST_DIR)
        print(f"Clean grouped holdout: {X_clean.shape}")

    # Calibration sets
    train_finish = sorted((TRAIN_DIR / "finish").glob("*.jpg"))
    train_fish = sorted((TRAIN_DIR / "fish").glob("*.jpg"))
    all_train = sorted(train_finish + train_fish)

    rng = random.Random(42)
    shuffled_all = all_train[:]
    rng.shuffle(shuffled_all)
    cal_random_paths = shuffled_all[:256]
    n_rand_finish = sum(1 for p in cal_random_paths if p.parent.name == "finish")
    n_rand_fish = sum(1 for p in cal_random_paths if p.parent.name == "fish")
    print(f"Random-256 calibration: finish={n_rand_finish} ({100*n_rand_finish/256:.1f}%), fish={n_rand_fish} ({100*n_rand_fish/256:.1f}%)")

    rng_bal = random.Random(42)
    fin_c = train_finish[:]
    fish_c = train_fish[:]
    rng_bal.shuffle(fin_c)
    rng_bal.shuffle(fish_c)
    cal_bal_paths = fin_c[:128] + fish_c[:128]
    rng_bal.shuffle(cal_bal_paths)

    cal_random_tensors = load_paths_tensors(cal_random_paths)
    cal_bal_tensors = load_paths_tensors(cal_bal_paths)

    # 1. FP32 vs INT8 detailed diagnostic table (on stress test + clean holdout)
    diag_rows = []
    for regime in ["pretrain50", "nopretrain50"]:
        for model in ["resnet18", "efficientnet_b0", "mobilenet_v3_small", "shufflenet_v2_x1_0"]:
            fp32_p = MODELS_ROOT / regime / f"{model}_fp32.onnx"
            int8_p = MODELS_ROOT / regime / f"{model}_int8.onnx"
            r32 = eval_onnx_tensors(fp32_p, X_test, y_test)
            r8 = eval_onnx_tensors(int8_p, X_test, y_test)

            # Optimal threshold check on INT8 margin
            best_f1_opt, best_thr = 0.0, 0.0
            for thr in np.linspace(r8["margin"].min(), r8["margin"].max(), 500):
                pr = np.where(r8["margin"] > thr, 0, 1)
                f1v = f1_score(y_test, pr, average="macro")
                if f1v > best_f1_opt:
                    best_f1_opt, best_thr = float(f1v), float(thr)

            row = {
                "regime": "ImageNet" if regime == "pretrain50" else "Scratch",
                "model": model,
                "fp32_acc": round(r32["accuracy"], 4),
                "int8_acc": round(r8["accuracy"], 4),
                "fp32_bal_acc": round(r32["balanced_accuracy"], 4),
                "int8_bal_acc": round(r8["balanced_accuracy"], 4),
                "fp32_f1": round(r32["f1_macro"], 4),
                "int8_f1": round(r8["f1_macro"], 4),
                "delta_f1": round(r8["f1_macro"] - r32["f1_macro"], 4),
                "fp32_auc": round(r32["roc_auc"], 4),
                "int8_auc": round(r8["roc_auc"], 4),
                "delta_auc": round(r8["roc_auc"] - r32["roc_auc"], 4),
                "int8_opt_thr_f1": round(best_f1_opt, 4),
                "opt_margin_thr": round(best_thr, 3),
                "fp32_pred_dried_pct": round(r32["pred_dried_pct"], 1),
                "int8_pred_dried_pct": round(r8["pred_dried_pct"], 1),
                "int8_rec_dried": round(r8["recall_dried"], 4),
                "int8_rec_inproc": round(r8["recall_inproc"], 4),
                "flip_rate_pct": round(100.0 * float((r32["preds"] != r8["preds"]).mean()), 2),
                "margin_shift": round(float((r8["margin"] - r32["margin"]).mean()), 4),
                "margin_mae": round(float(np.abs(r8["margin"] - r32["margin"]).mean()), 4),
                "margin_corr": round(float(np.corrcoef(r32["margin"], r8["margin"])[0, 1]), 4),
            }
            if X_clean is not None:
                c32 = eval_onnx_tensors(fp32_p, X_clean, y_clean)
                c8 = eval_onnx_tensors(int8_p, X_clean, y_clean)
                row["clean_fp32_f1"] = round(c32["f1_macro"], 4)
                row["clean_int8_f1"] = round(c8["f1_macro"], 4)
                row["clean_delta_f1"] = round(c8["f1_macro"] - c32["f1_macro"], 4)
            diag_rows.append(row)

    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(OUT_DIR / "fp32_to_int8_diagnostics.csv", index=False)
    print("\n=== FP32 -> INT8 DIAGNOSTICS ===")
    print(diag_df.to_string(index=False))

    # 2. Layer-wise activation distribution audit using shape inference (FLOAT tensors only)
    act_rows = []
    probe_X = X_test[::12][:64]
    for regime in ["pretrain50", "nopretrain50"]:
        for model in ["resnet18", "efficientnet_b0", "mobilenet_v3_small", "shufflenet_v2_x1_0"]:
            fp32_p = MODELS_ROOT / regime / f"{model}_fp32.onnx"
            m = onnx.shape_inference.infer_shapes(onnx.load(str(fp32_p)))
            float_tensors = set()
            for vi in list(m.graph.value_info) + list(m.graph.output):
                if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type == onnx.TensorProto.FLOAT:
                    float_tensors.add(vi.name)

            inter_names = []
            for node in m.graph.node:
                if node.op_type in {"Conv", "Relu", "Clip", "Sigmoid", "Mul", "HardSigmoid", "HardSwish", "GlobalAveragePool"}:
                    if node.output and node.output[0] in float_tensors:
                        inter_names.append((node.op_type, node.output[0]))

            existing_out = {o.name for o in m.graph.output}
            for _, name in inter_names:
                if name not in existing_out:
                    m.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
                    existing_out.add(name)

            with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tf:
                tmp_path = tf.name
            onnx.save(m, tmp_path)
            sess = ort.InferenceSession(tmp_path, providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0].name
            out_names = [name for _, name in inter_names]
            outs = sess.run(out_names, {inp: probe_X})
            os.remove(tmp_path)

            max_abs_list, outlier_ratios, neg_fracs, asym_ratios, nonrelu_count = [], [], [], [], 0
            for (op, name), arr in zip(inter_names, outs):
                if op in {"Sigmoid", "HardSigmoid", "HardSwish"}:
                    nonrelu_count += 1
                flat = arr.ravel().astype(np.float64)
                if flat.size == 0:
                    continue
                amax = float(np.max(np.abs(flat)))
                p999 = float(np.percentile(np.abs(flat), 99.9))
                if p999 > 1e-6:
                    outlier_ratios.append(amax / p999)
                max_abs_list.append(amax)
                vmin, vmax = float(np.min(flat)), float(np.max(flat))
                neg_fracs.append(float((flat < -1e-6).mean()))
                if vmax - vmin > 1e-6:
                    asym_ratios.append(abs(vmax + vmin) / (vmax - vmin))

            act_rows.append(
                {
                    "regime": "ImageNet" if regime == "pretrain50" else "Scratch",
                    "model": model,
                    "probed_float_tensors": len(outs),
                    "gating_sigmoid_ops": nonrelu_count,
                    "peak_abs_act": round(float(np.max(max_abs_list)), 2),
                    "p90_layer_max_abs": round(float(np.percentile(max_abs_list, 90)), 2),
                    "median_layer_max_abs": round(float(np.median(max_abs_list)), 2),
                    "max_outlier_ratio": round(float(np.max(outlier_ratios)), 2),
                    "mean_outlier_ratio": round(float(np.mean(outlier_ratios)), 2),
                    "mean_asymmetry": round(float(np.mean(asym_ratios)), 3),
                    "pct_tensors_with_neg": round(100.0 * float(np.mean([nf > 0.01 for nf in neg_fracs])), 1),
                }
            )

    act_df = pd.DataFrame(act_rows)
    act_df.to_csv(OUT_DIR / "activation_distribution_audit.csv", index=False)
    print("\n=== ACTIVATION DISTRIBUTION AUDIT ===")
    print(act_df.to_string(index=False))

    # 3. Calibration & Quantization Format Ablation
    configs = [
        ("QInt8_MinMax_Rand256", QuantType.QInt8, CalibrationMethod.MinMax, cal_random_tensors),
        ("QInt8_MinMax_Bal256", QuantType.QInt8, CalibrationMethod.MinMax, cal_bal_tensors),
        ("QUInt8_MinMax_Rand256", QuantType.QUInt8, CalibrationMethod.MinMax, cal_random_tensors),
        ("QUInt8_MinMax_Bal256", QuantType.QUInt8, CalibrationMethod.MinMax, cal_bal_tensors),
        ("QInt8_Percentile_Rand256", QuantType.QInt8, CalibrationMethod.Percentile, cal_random_tensors),
        ("QUInt8_Percentile_Bal256", QuantType.QUInt8, CalibrationMethod.Percentile, cal_bal_tensors),
        ("QUInt8_Entropy_Bal256", QuantType.QUInt8, CalibrationMethod.Entropy, cal_bal_tensors),
    ]

    ab_rows = []
    for regime in ["pretrain50", "nopretrain50"]:
        for model in ["resnet18", "efficientnet_b0", "mobilenet_v3_small", "shufflenet_v2_x1_0"]:
            fp32_p = MODELS_ROOT / regime / f"{model}_fp32.onnx"
            fp32_m = eval_onnx_tensors(fp32_p, X_test, y_test)
            sess = ort.InferenceSession(str(fp32_p), providers=["CPUExecutionProvider"])
            inp_name = sess.get_inputs()[0].name
            for cfg_name, act_type, cal_method, cal_tensors in configs:
                with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tf:
                    q_path = tf.name
                try:
                    reader = CachedCalReader(inp_name, cal_tensors)
                    if cal_method == CalibrationMethod.Entropy:
                        # Use 2048 histogram bins explicitly (ORT 1.24.4 defaults to 128 bins = MinMax)
                        op_types = list(QDQRegistry.keys())
                        with tempfile.TemporaryDirectory() as td:
                            cal = create_calibrator(
                                fp32_p,
                                op_types_to_calibrate=op_types,
                                augmented_model_path=os.path.join(td, "aug.onnx"),
                                calibrate_method=CalibrationMethod.Entropy,
                                extra_options={"num_bins": 2048, "num_quantized_bins": 128, "symmetric": False},
                            )
                            cal.collect_data(reader)
                            tensors_range = cal.compute_data()
                            del cal
                        m_proto = load_model_with_shape_infer(fp32_p)
                        quantizer = QDQQuantizer(
                            m_proto,
                            per_channel=True,
                            reduce_range=False,
                            weight_qType=QuantType.QInt8,
                            activation_qType=act_type,
                            tensors_range=tensors_range,
                            nodes_to_quantize=[],
                            nodes_to_exclude=[],
                            op_types_to_quantize=op_types,
                            extra_options={},
                        )
                        quantizer.quantize_model()
                        quantizer.model.save_model_to_file(q_path, False)
                    else:
                        quantize_static(
                            model_input=str(fp32_p),
                            model_output=q_path,
                            calibration_data_reader=reader,
                            quant_format=QuantFormat.QDQ,
                            activation_type=act_type,
                            weight_type=QuantType.QInt8,
                            per_channel=True,
                            calibrate_method=cal_method,
                        )
                    qm = eval_onnx_tensors(q_path, X_test, y_test)
                    ab_rows.append(
                        {
                            "regime": "ImageNet" if regime == "pretrain50" else "Scratch",
                            "model": model,
                            "config": cfg_name,
                            "fp32_f1": round(fp32_m["f1_macro"], 4),
                            "int8_f1": round(qm["f1_macro"], 4),
                            "delta_f1": round(qm["f1_macro"] - fp32_m["f1_macro"], 4),
                            "int8_bal_acc": round(qm["balanced_accuracy"], 4),
                            "int8_auc": round(qm["roc_auc"], 4),
                            "pred_dried_pct": round(qm["pred_dried_pct"], 1),
                        }
                    )
                except Exception as e:
                    print(f"ERR {regime} {model} {cfg_name}: {e}")
                    ab_rows.append(
                        {
                            "regime": "ImageNet" if regime == "pretrain50" else "Scratch",
                            "model": model,
                            "config": cfg_name,
                            "fp32_f1": round(fp32_m["f1_macro"], 4),
                            "int8_f1": float("nan"),
                            "delta_f1": float("nan"),
                            "int8_bal_acc": float("nan"),
                            "int8_auc": float("nan"),
                            "pred_dried_pct": float("nan"),
                        }
                    )
                finally:
                    if os.path.exists(q_path):
                        os.remove(q_path)

    ab_df = pd.DataFrame(ab_rows)
    ab_df.to_csv(OUT_DIR / "quantization_calibration_ablation.csv", index=False)
    print("\n=== QUANTIZATION CALIBRATION ABLATION (INT8 MACRO-F1) ===")
    piv = ab_df.pivot(index=["regime", "model", "fp32_f1"], columns="config", values="int8_f1")
    print(piv.to_string())

    # 4. Photometric & Environmental Perturbation Diagnostic (synthetic illumination, glare, blur, occlusion)
    # Applied deterministically to the clean grouped holdout (815 images) to diagnose non-geometric deployment sensitivity
    if CLEAN_TEST_DIR.exists():
        print("\nRunning synthetic photometric/environmental stress diagnostic on clean holdout...")
        import cv2

        clean_ds = datasets.ImageFolder(CLEAN_TEST_DIR)
        clean_imgs_rgb = []
        clean_labels = []
        for path, lab in clean_ds.samples:
            with Image.open(path) as im:
                clean_imgs_rgb.append(np.array(im.convert("RGB")))
            clean_labels.append(lab)
        clean_labels = np.array(clean_labels)

        def make_perturbed_tensors(mode: str):
            rng_p = np.random.default_rng(42)
            xs = []
            for img in clean_imgs_rgb:
                arr = img.astype(np.float32)
                if mode == "illumination_shift":
                    alpha = rng_p.uniform(0.65, 1.35)
                    beta = rng_p.uniform(-30, 30)
                    arr = np.clip(arr * alpha + beta, 0, 255)
                elif mode == "moisture_glare_blur":
                    # Gaussian blur (steam/condensation haze) + soft specular highlight blob
                    k = int(rng_p.choice([3, 5, 7]))
                    arr = cv2.GaussianBlur(arr, (k, k), 0)
                    h, w = arr.shape[:2]
                    cx, cy = rng_p.uniform(0.2 * w, 0.8 * w), rng_p.uniform(0.2 * h, 0.8 * h)
                    rad = rng_p.uniform(0.15 * h, 0.35 * h)
                    yy, xx = np.ogrid[:h, :w]
                    spot = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad * rad))
                    intensity = rng_p.uniform(45.0, 90.0)
                    arr = np.clip(arr + spot[..., None] * intensity, 0, 255)
                elif mode == "partial_occlusion":
                    h, w = arr.shape[:2]
                    oh = int(rng_p.uniform(0.15, 0.30) * h)
                    ow = int(rng_p.uniform(0.15, 0.30) * w)
                    y0 = int(rng_p.integers(0, h - oh))
                    x0 = int(rng_p.integers(0, w - ow))
                    arr[y0 : y0 + oh, x0 : x0 + ow] = rng_p.uniform(10, 40)
                elif mode == "combined_env":
                    alpha = rng_p.uniform(0.75, 1.25)
                    beta = rng_p.uniform(-20, 20)
                    arr = np.clip(arr * alpha + beta, 0, 255)
                    arr = cv2.GaussianBlur(arr, (5, 5), 0)
                    h, w = arr.shape[:2]
                    oh, ow = int(0.18 * h), int(0.18 * w)
                    y0, x0 = int(rng_p.integers(0, h - oh)), int(rng_p.integers(0, w - ow))
                    arr[y0 : y0 + oh, x0 : x0 + ow] = 25.0
                pil_im = Image.fromarray(arr.astype(np.uint8))
                xs.append(EVAL_TF(pil_im).numpy())
            return np.stack(xs, axis=0)

        env_modes = ["illumination_shift", "moisture_glare_blur", "partial_occlusion", "combined_env"]
        env_tensors = {m: make_perturbed_tensors(m) for m in env_modes}
        env_rows = []
        for regime in ["pretrain50", "nopretrain50"]:
            for model in ["resnet18", "efficientnet_b0", "mobilenet_v3_small", "shufflenet_v2_x1_0"]:
                int8_p = MODELS_ROOT / regime / f"{model}_int8.onnx"
                c_res = eval_onnx_tensors(int8_p, X_clean, y_clean)
                g_res = eval_onnx_tensors(int8_p, X_test, y_test)
                row = {
                    "regime": "ImageNet" if regime == "pretrain50" else "Scratch",
                    "model": model,
                    "clean_int8_f1": round(c_res["f1_macro"], 4),
                    "geom_stress_int8_f1": round(g_res["f1_macro"], 4),
                }
                for em in env_modes:
                    em_res = eval_onnx_tensors(int8_p, env_tensors[em], clean_labels)
                    row[f"{em}_f1"] = round(em_res["f1_macro"], 4)
                env_rows.append(row)
        env_df = pd.DataFrame(env_rows)
        env_df.to_csv(OUT_DIR / "synthetic_environmental_stress_int8.csv", index=False)
        print("\n=== SYNTHETIC NON-GEOMETRIC ENVIRONMENTAL STRESS (INT8 MACRO-F1) ===")
        print(env_df.to_string(index=False))

    print("\nSaved all quantization diagnostic outputs to:", OUT_DIR)


if __name__ == "__main__":
    main()
