import argparse
import sys
from pathlib import Path
import pandas as pd
from scipy import stats
import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_jisebi_multiseed_study as ms

OUT_DIR = ms.OUT_DIR


def run_seed(seed: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[seed={seed}] Running on {device}", flush=True)
    train_u8, train_cal_f32, train_y, val_x, val_y, test_x, test_y, _ = ms.preload_splits()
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
    mean_gpu = torch.tensor(ms.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std_gpu = torch.tensor(ms.IMAGENET_STD, device=device).view(1, 3, 1, 1)

    rows = []
    out_csv = OUT_DIR / f"multiseed_seed_{seed}.csv"
    done = 0
    for pretrained in [True, False]:
        for model_name in ms.MODEL_NAMES:
            done += 1
            row = ms.train_and_eval_one(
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
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(
                f"[seed={seed} {done}/8] {row['regime']:8s} {model_name:18s} ep={row['best_epoch']:02d} "
                f"({row['train_sec']:4.1f}s) | FP32={row['fp32_f1']:.4f} | "
                f"INT8(QInt8)={row['int8_base_f1']:.4f} (d={row['int8_base_delta_f1']:+.4f}) | "
                f"INT8(QUInt8-Bal)={row['int8_mit_f1']:.4f}",
                flush=True,
            )
    print(f"[seed={seed}] DONE -> {out_csv}", flush=True)


def merge_all():
    dfs = []
    base_csv = OUT_DIR / "multiseed_all_runs.csv"
    if base_csv.exists():
        dfs.append(pd.read_csv(base_csv))
    for p in sorted(OUT_DIR.glob("multiseed_seed_*.csv")):
        dfs.append(pd.read_csv(p))
    df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["seed", "regime", "model"], keep="last")
    df = df.sort_values(["seed", "regime", "model"]).reset_index(drop=True)
    df.to_csv(OUT_DIR / "multiseed_all_runs.csv", index=False)

    metrics = [
        "fp32_acc", "fp32_bal_acc", "fp32_f1", "fp32_auc",
        "int8_base_acc", "int8_base_bal_acc", "int8_base_f1", "int8_base_auc",
        "int8_base_delta_f1", "int8_mit_f1", "int8_mit_delta_f1", "best_epoch",
    ]
    agg_rows = []
    for regime in ["ImageNet", "Scratch"]:
        for model_name in ms.MODEL_NAMES:
            g = df[(df["regime"] == regime) & (df["model"] == model_name)]
            rec = {"regime": regime, "model": model_name, "n_seeds": len(g)}
            for m in metrics:
                rec[f"{m}_mean"] = round(float(g[m].mean()), 4)
                rec[f"{m}_sd"] = round(float(g[m].std(ddof=1)), 4) if len(g) > 1 else 0.0
            agg_rows.append(rec)
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(OUT_DIR / "multiseed_summary_mean_sd.csv", index=False)

    stat_rows = []
    for model_name in ms.MODEL_NAMES:
        g_in = df[(df["model"] == model_name) & (df["regime"] == "ImageNet")].sort_values("seed")
        g_sc = df[(df["model"] == model_name) & (df["regime"] == "Scratch")].sort_values("seed")
        common = sorted(set(g_in["seed"]).intersection(set(g_sc["seed"])))
        g_in = g_in[g_in["seed"].isin(common)].sort_values("seed")
        g_sc = g_sc[g_sc["seed"].isin(common)].sort_values("seed")
        for col in ["fp32_f1", "int8_base_f1", "int8_mit_f1"]:
            t_stat, p_val = stats.ttest_rel(g_in[col].values, g_sc[col].values)
            stat_rows.append(
                {
                    "model": model_name,
                    "metric": col,
                    "n_seeds": len(common),
                    "imagenet_mean": round(float(g_in[col].mean()), 4),
                    "scratch_mean": round(float(g_sc[col].mean()), 4),
                    "mean_diff_in_minus_sc": round(float((g_in[col].values - g_sc[col].values).mean()), 4),
                    "paired_t": round(float(t_stat), 4),
                    "p_value": round(float(p_val), 4),
                }
            )
    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(OUT_DIR / "multiseed_paired_tests.csv", index=False)

    print(f"Merged {len(df)} runs across seeds={sorted(df['seed'].unique().tolist())}")
    for _, r in agg_df.iterrows():
        print(
            f"{r['regime']:8s} | {r['model']:18s} (n={int(r['n_seeds'])}) | "
            f"FP32 F1={r['fp32_f1_mean']:.4f}±{r['fp32_f1_sd']:.4f} | "
            f"INT8(Base)={r['int8_base_f1_mean']:.4f}±{r['int8_base_f1_sd']:.4f} (d={r['int8_base_delta_f1_mean']:+.4f}) | "
            f"INT8(QUInt8-Bal)={r['int8_mit_f1_mean']:.4f}±{r['int8_mit_f1_sd']:.4f}"
        )
    print("\nPaired t-tests (ImageNet vs Scratch):")
    print(stat_df.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.seed is not None:
        run_seed(args.seed)
    if args.merge:
        merge_all()
