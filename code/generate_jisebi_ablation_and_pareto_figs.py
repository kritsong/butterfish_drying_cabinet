from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT_DIR = Path(r"d:\new_fish\results\jisebi_revision\figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DIAG_DIR = Path(r"d:\new_fish\results\jisebi_revision\quantization_diagnostics")

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["svg.fonttype"] = "none"

C_IMAGENET = "#2B5B84"
C_SCRATCH = "#C86D2D"

PI5_ROWS = [
    ("ImageNet", "resnet18", 10.77, 12.14, 27.98, 82.39, 0.6301),
    ("ImageNet", "efficientnet_b0", 4.66, 17.21, 17.32, 58.12, 0.4253),
    ("ImageNet", "mobilenet_v3_small", 1.77, 4.74, 4.80, 210.96, 0.4261),
    ("ImageNet", "shufflenet_v2_x1_0", 1.61, 6.24, 6.28, 160.32, 0.8527),
    ("Scratch", "resnet18", 10.77, 12.15, 27.54, 82.33, 0.6361),
    ("Scratch", "efficientnet_b0", 4.66, 16.61, 32.69, 60.19, 0.7889),
    ("Scratch", "mobilenet_v3_small", 1.77, 4.92, 6.49, 203.14, 0.8238),
    ("Scratch", "shufflenet_v2_x1_0", 1.61, 6.11, 6.15, 163.74, 0.8720),
]


def generate_fig8_calibration_ablation():
    """Heatmap of INT8 Macro-F1 across FP32 baseline and 7 PTQ calibration configs — NO embedded title."""
    ab = pd.read_csv(DIAG_DIR / "quantization_calibration_ablation.csv")
    row_order = [
        ("ImageNet", "shufflenet_v2_x1_0", "ShuffleNetV2 x1.0 (ImageNet)"),
        ("Scratch", "shufflenet_v2_x1_0", "ShuffleNetV2 x1.0 (Scratch)"),
        ("ImageNet", "efficientnet_b0", "EfficientNet-B0 (ImageNet)"),
        ("Scratch", "efficientnet_b0", "EfficientNet-B0 (Scratch)"),
        ("ImageNet", "mobilenet_v3_small", "MobileNetV3-Small (ImageNet)"),
        ("Scratch", "mobilenet_v3_small", "MobileNetV3-Small (Scratch)"),
        ("ImageNet", "resnet18", "ResNet-18 (ImageNet)"),
        ("Scratch", "resnet18", "ResNet-18 (Scratch)"),
    ]
    cfg_order = [
        ("FP32", "FP32\n(Baseline)"),
        ("QInt8_MinMax_Rand256", "QInt8\nMinMax\nRand-256"),
        ("QInt8_MinMax_Bal256", "QInt8\nMinMax\nBal-256"),
        ("QUInt8_MinMax_Rand256", "QUInt8\nMinMax\nRand-256"),
        ("QUInt8_MinMax_Bal256", "QUInt8\nMinMax\nBal-256"),
        ("QInt8_Percentile_Rand256", "QInt8\nPercentile\nRand-256"),
        ("QUInt8_Percentile_Bal256", "QUInt8\nPercentile\nBal-256"),
        ("QUInt8_Entropy_Bal256", "QUInt8\nEntropy\nBal-256"),
    ]

    mat = np.zeros((len(row_order), len(cfg_order)))
    for i, (reg, mod, _) in enumerate(row_order):
        sub = ab[(ab["regime"] == reg) & (ab["model"] == mod)]
        mat[i, 0] = float(sub["fp32_f1"].iloc[0])
        for j, (cfg_key, _) in enumerate(cfg_order[1:], start=1):
            mat[i, j] = float(sub[sub["config"] == cfg_key]["int8_f1"].iloc[0])

    fig, ax = plt.subplots(figsize=(9.6, 4.5), dpi=600)
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0.30, vmax=0.95, aspect="auto")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Official stress-test Macro-F1", fontsize=9.5, labelpad=6)
    cbar.ax.tick_params(labelsize=8.5)

    ax.set_xticks(np.arange(len(cfg_order)))
    ax.set_xticklabels([lbl for _, lbl in cfg_order], fontsize=8.3)
    ax.set_yticks(np.arange(len(row_order)))
    ax.set_yticklabels([lbl for _, _, lbl in row_order], fontsize=8.8)

    # Separator line between FP32 column and INT8 configs
    ax.axvline(0.5, color="#0F172A", linewidth=2.0)
    # Subtle separators between architecture pairs
    for sep_y in [1.5, 3.5, 5.5]:
        ax.axhline(sep_y, color="#334155", linewidth=1.1, linestyle="-")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            color = "#FFFFFF" if (v < 0.45 or v > 0.87) else "#0F172A"
            weight = "bold" if (i == 1 or j == 0) else "normal"
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.4, fontweight=weight, color=color)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig8_calibration_ablation.svg", format="svg", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig8_calibration_ablation.png", format="png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig8_calibration_ablation (no title)")


def generate_fig9_combined_pi5_tradeoffs():
    """Side-by-side 2-panel Raspberry Pi 5 INT8 deployment trade-offs (Latency & Size vs Macro-F1) — NO embedded title."""
    df = pd.DataFrame(PI5_ROWS, columns=["regime", "model", "size_mb", "median_ms", "p95_ms", "fps", "f1"])
    markers = {
        "resnet18": "o",
        "efficientnet_b0": "s",
        "mobilenet_v3_small": "^",
        "shufflenet_v2_x1_0": "D",
    }
    colors = {"ImageNet": C_IMAGENET, "Scratch": C_SCRATCH}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3), dpi=600, sharey=True)

    for ax, xcol, xlabel, xlim, panel_lbl, show_pareto in [
        (ax1, "median_ms", "Measured Raspberry Pi 5 median latency (ms)", (0, 18.8), "(a)", True),
        (ax2, "size_mb", "ONNX INT8 model size (MB)", (0, 11.8), "(b)", False),
    ]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="-", alpha=0.28, color="#94A3B8", zorder=0)
        ax.set_axisbelow(True)

        ax.axhline(0.80, linestyle=":", color="#64748B", linewidth=1.2, zorder=1)
        ax.text(xlim[1] - 0.3, 0.806, "Feasibility threshold (F1 ≥ 0.80)",
                ha="right", va="bottom", fontsize=7.6, color="#475569", style="italic")

        if show_pareto:
            feas = df[df["f1"] >= 0.80].sort_values(xcol)
            pareto = []
            best_f1 = -1.0
            for _, r in feas.iterrows():
                if r["f1"] > best_f1 + 1e-6:
                    pareto.append((r[xcol], r["f1"]))
                    best_f1 = r["f1"]
            if len(pareto) >= 2 and pareto[-1][0] > pareto[0][0] + 1e-3:
                px, py = zip(*pareto)
                ax.plot(px, py, linestyle="--", color="#15803D", linewidth=1.5, alpha=0.9, zorder=2)

        for _, r in df.iterrows():
            is_sel = (r["regime"] == "Scratch" and r["model"] == "shufflenet_v2_x1_0")
            ax.scatter(
                r[xcol], r["f1"],
                marker=markers[r["model"]],
                s=130 if is_sel else 98,
                c=colors[r["regime"]],
                edgecolors="#14532D" if is_sel else "#0F172A",
                linewidths=2.0 if is_sel else 1.0,
                zorder=5 if is_sel else 4,
            )

        sel = df[(df["regime"] == "Scratch") & (df["model"] == "shufflenet_v2_x1_0")].iloc[0]
        if show_pareto:
            ax.annotate(
                "Selected: ShuffleNetV2 x1.0 (Scratch)\n6.11 ms, 163.74 FPS, F1 = 0.8720",
                xy=(sel[xcol], sel["f1"]),
                xytext=(sel[xcol] + 2.0, sel["f1"] + 0.025),
                fontsize=7.8, fontweight="bold", color="#14532D",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDF4", edgecolor="#86EFAC", lw=1.0),
                arrowprops=dict(arrowstyle="->", color="#14532D", lw=1.2),
                zorder=6,
            )
        else:
            ax.annotate(
                "Selected: ShuffleNetV2 x1.0 (Scratch)\n1.61 MB (dominates size & F1)",
                xy=(sel[xcol], sel["f1"]),
                xytext=(sel[xcol] + 1.6, sel["f1"] + 0.025),
                fontsize=7.8, fontweight="bold", color="#14532D",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDF4", edgecolor="#86EFAC", lw=1.0),
                arrowprops=dict(arrowstyle="->", color="#14532D", lw=1.2),
                zorder=6,
            )

        ax.set_xlim(*xlim)
        ax.set_ylim(0.36, 0.96)
        ax.set_xlabel(xlabel, fontsize=9.8, labelpad=6)
        ax.tick_params(labelsize=9.0)
        ax.text(0.02, 0.97, panel_lbl, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")

    ax1.set_ylabel("Measured Raspberry Pi 5 ONNX INT8 Macro-F1", fontsize=9.8, labelpad=6)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="ImageNet-initialized",
               markerfacecolor=C_IMAGENET, markeredgecolor="#0F172A", markersize=7.5),
        Line2D([0], [0], marker="o", color="w", label="Scratch-trained",
               markerfacecolor=C_SCRATCH, markeredgecolor="#0F172A", markersize=7.5),
        Line2D([0], [0], marker="o", color="w", label="ResNet-18",
               markerfacecolor="#FFFFFF", markeredgecolor="#0F172A", markeredgewidth=1.2, markersize=7.5),
        Line2D([0], [0], marker="s", color="w", label="EfficientNet-B0",
               markerfacecolor="#FFFFFF", markeredgecolor="#0F172A", markeredgewidth=1.2, markersize=7.5),
        Line2D([0], [0], marker="^", color="w", label="MobileNetV3-Small",
               markerfacecolor="#FFFFFF", markeredgecolor="#0F172A", markeredgewidth=1.2, markersize=7.5),
        Line2D([0], [0], marker="D", color="w", label="ShuffleNetV2 x1.0",
               markerfacecolor="#FFFFFF", markeredgecolor="#0F172A", markeredgewidth=1.2, markersize=7.5),
        Line2D([0], [0], linestyle=":", color="#64748B", lw=1.2, label="Feasibility threshold"),
        Line2D([0], [0], linestyle="--", color="#15803D", lw=1.5, label="Feasible Pareto front"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.10),
               ncol=4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.4)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT_DIR / "fig9_pi5_tradeoffs_combined.svg", format="svg", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig9_pi5_tradeoffs_combined.png", format="png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig9_pi5_tradeoffs_combined (no title, clean 2-panel Pareto)")


if __name__ == "__main__":
    generate_fig8_calibration_ablation()
    generate_fig9_combined_pi5_tradeoffs()
