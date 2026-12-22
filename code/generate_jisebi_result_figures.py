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
MS_DIR = Path(r"d:\new_fish\results\jisebi_revision\multiseed_study")

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["svg.fonttype"] = "none"

MODEL_ORDER = ["efficientnet_b0", "mobilenet_v3_small", "resnet18", "shufflenet_v2_x1_0"]
MODEL_LABELS = {
    "efficientnet_b0": "EfficientNet-B0",
    "mobilenet_v3_small": "MobileNetV3-Small",
    "resnet18": "ResNet-18",
    "shufflenet_v2_x1_0": "ShuffleNetV2 x1.0",
}

C_IMAGENET = "#2B5B84"
C_SCRATCH = "#C86D2D"
C_IMAGENET_LIGHT = "#5B8FB9"
C_SCRATCH_DARK = "#1E4363"

# Exact measured Raspberry Pi 5 ONNX INT8 table (Table 5 in submitted manuscript)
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

# Seed-42 FP32 official stress test (Table 3)
SEED42_FP32 = {
    ("ImageNet", "resnet18"): (0.6370, 0.7567),
    ("Scratch", "resnet18"): (0.6394, 0.7466),
    ("ImageNet", "efficientnet_b0"): (0.7481, 0.8383),
    ("Scratch", "efficientnet_b0"): (0.8420, 0.8815),
    ("ImageNet", "mobilenet_v3_small"): (0.8597, 0.9137),
    ("Scratch", "mobilenet_v3_small"): (0.7934, 0.7512),
    ("ImageNet", "shufflenet_v2_x1_0"): (0.8742, 0.9258),
    ("Scratch", "shufflenet_v2_x1_0"): (0.8736, 0.9162),
}


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="-", alpha=0.28, color="#94A3B8", zorder=0)
    ax.set_axisbelow(True)


def generate_fig6_confusion_matrix():
    """Normalized confusion matrix for deployed scratch ShuffleNetV2 x1.0 INT8 (Pi 5) — NO embedded title, fixed margins."""
    counts = np.array([[207, 8], [81, 519]], dtype=int)
    norm = counts / counts.sum(axis=1, keepdims=True)
    labels = ["Dried", "In-Process"]

    fig, ax = plt.subplots(figsize=(5.0, 4.2), dpi=600)
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-normalized recall", fontsize=10, labelpad=8)
    cbar.ax.tick_params(labelsize=9)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_yticklabels(labels, fontsize=10.5)
    ax.set_xlabel("Predicted class", fontsize=11, labelpad=8)
    ax.set_ylabel("True class", fontsize=11, labelpad=10)

    for i in range(2):
        for j in range(2):
            val = norm[i, j]
            cnt = counts[i, j]
            tot = counts[i].sum()
            color = "#FFFFFF" if val >= 0.55 else "#1E293B"
            weight = "bold" if i == j else "normal"
            ax.text(
                j, i - 0.06, f"{val:.3f}",
                ha="center", va="center", fontsize=13.5, fontweight=weight, color=color
            )
            ax.text(
                j, i + 0.14, f"({cnt}/{tot})",
                ha="center", va="center", fontsize=9.2, color=color
            )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=1.0)
    fig.savefig(OUT_DIR / "fig6_confusion_matrix.svg", format="svg", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig6_confusion_matrix.png", format="png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig6_confusion_matrix (no title, fixed margins)")


def generate_fig8_fig9_pi5_tradeoffs():
    """Fig. 8 (Median Latency vs Macro-F1) and Fig. 9 (Model Size vs Macro-F1) — NO embedded title, Pareto frontier."""
    df = pd.DataFrame(PI5_ROWS, columns=["regime", "model", "size_mb", "median_ms", "p95_ms", "fps", "f1"])
    markers = {
        "resnet18": "o",
        "efficientnet_b0": "s",
        "mobilenet_v3_small": "^",
        "shufflenet_v2_x1_0": "D",
    }
    colors = {"ImageNet": C_IMAGENET, "Scratch": C_SCRATCH}

    for fig_id, xcol, xlabel, xlim, fname in [
        ("fig8", "median_ms", "Measured Raspberry Pi 5 median latency (ms)", (0, 18.8), "fig8_pi5_latency_vs_f1"),
        ("fig9", "size_mb", "ONNX INT8 model size (MB)", (0, 11.8), "fig9_pi5_size_vs_f1"),
    ]:
        fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=600)
        style_axes(ax)

        # Deployment feasibility threshold line (Macro-F1 >= 0.80)
        ax.axhline(0.80, linestyle=":", color="#64748B", linewidth=1.2, zorder=1)
        ax.text(xlim[1] - 0.3, 0.806, "Feasibility threshold (Macro-F1 ≥ 0.80)",
                ha="right", va="bottom", fontsize=7.8, color="#475569", style="italic")

        # Compute feasible Pareto frontier (minimize xcol, maximize f1 among feasible models F1 >= 0.80)
        feas = df[df["f1"] >= 0.80].sort_values(xcol)
        pareto = []
        best_f1 = -1.0
        for _, r in feas.iterrows():
            if r["f1"] > best_f1 + 1e-6:
                pareto.append((r[xcol], r["f1"]))
                best_f1 = r["f1"]
        has_pareto_line = len(pareto) >= 2
        if has_pareto_line:
            px, py = zip(*pareto)
            ax.plot(px, py, linestyle="--", color="#15803D", linewidth=1.5, alpha=0.9, zorder=2)

        for _, r in df.iterrows():
            is_sel = (r["regime"] == "Scratch" and r["model"] == "shufflenet_v2_x1_0")
            ax.scatter(
                r[xcol], r["f1"],
                marker=markers[r["model"]],
                s=135 if is_sel else 105,
                c=colors[r["regime"]],
                edgecolors="#14532D" if is_sel else "#0F172A",
                linewidths=2.0 if is_sel else 1.0,
                zorder=5 if is_sel else 4,
            )

        # Crisp callout for selected operating point
        sel = df[(df["regime"] == "Scratch") & (df["model"] == "shufflenet_v2_x1_0")].iloc[0]
        if fig_id == "fig8":
            ax.annotate(
                "Selected: ShuffleNetV2 x1.0 (Scratch)\n6.11 ms, 163.74 FPS, F1 = 0.8720",
                xy=(sel[xcol], sel["f1"]),
                xytext=(sel[xcol] + 2.1, sel["f1"] + 0.02),
                fontsize=8.5, fontweight="bold", color="#14532D",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FDF4", edgecolor="#86EFAC", lw=1.0),
                arrowprops=dict(arrowstyle="->", color="#14532D", lw=1.2),
                zorder=6,
            )
        else:
            ax.annotate(
                "Selected: ShuffleNetV2 x1.0 (Scratch)\n1.61 MB, F1 = 0.8720",
                xy=(sel[xcol], sel["f1"]),
                xytext=(sel[xcol] + 1.8, sel["f1"] + 0.02),
                fontsize=8.5, fontweight="bold", color="#14532D",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FDF4", edgecolor="#86EFAC", lw=1.0),
                arrowprops=dict(arrowstyle="->", color="#14532D", lw=1.2),
                zorder=6,
            )

        ax.set_xlim(*xlim)
        ax.set_ylim(0.36, 0.96)
        ax.set_xlabel(xlabel, fontsize=10.5, labelpad=6)
        ax.set_ylabel("ONNX INT8 Macro-F1", fontsize=10.5, labelpad=6)
        ax.tick_params(labelsize=9.5)

        # Custom clean legend outside right
        legend_handles = [
            Line2D([0], [0], marker="o", color="w", label="ImageNet-initialized",
                   markerfacecolor=C_IMAGENET, markeredgecolor="#0F172A", markersize=8),
            Line2D([0], [0], marker="o", color="w", label="Scratch-trained",
                   markerfacecolor=C_SCRATCH, markeredgecolor="#0F172A", markersize=8),
            Line2D([0], [0], color="w", label=""),
            Line2D([0], [0], marker="o", color="w", label="ResNet-18",
                   markerfacecolor="#FFFFFF", markeredgecolor="#0F172A", markeredgewidth=1.2, markersize=8),
            Line2D([0], [0], marker="s", color="w", label="EfficientNet-B0",
                   markerfacecolor="#FFFFFF", markeredgecolor="#0F172A", markeredgewidth=1.2, markersize=8),
            Line2D([0], [0], marker="^", color="w", label="MobileNetV3-Small",
                   markerfacecolor="#FFFFFF", markeredgecolor="#0F172A", markeredgewidth=1.2, markersize=8),
            Line2D([0], [0], marker="D", color="w", label="ShuffleNetV2 x1.0",
                   markerfacecolor="#FFFFFF", markeredgecolor="#0F172A", markeredgewidth=1.2, markersize=8),
            Line2D([0], [0], color="w", label=""),
            Line2D([0], [0], linestyle=":", color="#64748B", lw=1.2, label="Feasibility threshold"),
        ]
        if has_pareto_line:
            legend_handles.append(Line2D([0], [0], linestyle="--", color="#15803D", lw=1.5, label="Feasible Pareto front"))
        ax.legend(handles=legend_handles, loc="center left", bbox_to_anchor=(1.02, 0.5),
                  frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.8)

        fig.tight_layout()
        fig.savefig(OUT_DIR / f"{fname}.svg", format="svg", bbox_inches="tight")
        fig.savefig(OUT_DIR / f"{fname}.png", format="png", dpi=600, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {fname} (no title, Pareto frontier)")


def generate_fig4_fig5_fig7_from_results():
    """Generate Figs 4, 5, and 7 without embedded titles. Uses 5-seed mean±SD when available, plus FP32->INT8 diagnostics."""
    ms_summary_path = MS_DIR / "multiseed_summary_mean_sd.csv"
    diag_path = DIAG_DIR / "fp32_to_int8_diagnostics.csv"
    ablation_path = DIAG_DIR / "quantization_calibration_ablation.csv"

    x = np.arange(len(MODEL_ORDER))
    width = 0.36
    xlabels = [MODEL_LABELS[m] for m in MODEL_ORDER]

    if ms_summary_path.exists():
        ms = pd.read_csv(ms_summary_path)
        def get_vals(regime, mean_col, sd_col):
            means, sds = [], []
            for m in MODEL_ORDER:
                r = ms[(ms["regime"] == regime) & (ms["model"] == m)].iloc[0]
                means.append(float(r[mean_col]))
                sds.append(float(r[sd_col]))
            return np.array(means), np.array(sds)

        # Fig 4: FP32 Macro-F1 (5-seed mean ± SD)
        m_in, s_in = get_vals("ImageNet", "fp32_f1_mean", "fp32_f1_sd")
        m_sc, s_sc = get_vals("Scratch", "fp32_f1_mean", "fp32_f1_sd")
        fig, ax = plt.subplots(figsize=(7.2, 4.1), dpi=600)
        style_axes(ax)
        b1 = ax.bar(x - width / 2, m_in, width, yerr=s_in, capsize=4, color=C_IMAGENET,
                    edgecolor="#0F172A", linewidth=0.7, error_kw={"elinewidth": 1.1, "ecolor": "#1E293B"},
                    label="ImageNet-initialized (5-seed mean ± SD)", zorder=3)
        b2 = ax.bar(x + width / 2, m_sc, width, yerr=s_sc, capsize=4, color=C_SCRATCH,
                    edgecolor="#0F172A", linewidth=0.7, error_kw={"elinewidth": 1.1, "ecolor": "#1E293B"},
                    label="Scratch-trained (5-seed mean ± SD)", zorder=3)
        for bars, sds in [(b1, s_in), (b2, s_sc)]:
            for bar, sd in zip(bars, sds):
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + sd + 0.015, f"{h:.3f}",
                        ha="center", va="bottom", fontsize=8.0, color="#1E293B")
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=9.8)
        ax.set_ylabel("FP32 Macro-F1", fontsize=10.5)
        ax.set_ylim(0.30, 1.12)
        ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.8, loc="upper left")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "fig4_fp32_macro_f1.svg", format="svg", bbox_inches="tight")
        fig.savefig(OUT_DIR / "fig4_fp32_macro_f1.png", format="png", dpi=600, bbox_inches="tight")
        plt.close(fig)

        # Fig 5: FP32 Balanced Accuracy (5-seed mean ± SD) — UNIFIED color scheme matching Fig 4(a)
        m_in, s_in = get_vals("ImageNet", "fp32_bal_acc_mean", "fp32_bal_acc_sd")
        m_sc, s_sc = get_vals("Scratch", "fp32_bal_acc_mean", "fp32_bal_acc_sd")
        fig, ax = plt.subplots(figsize=(7.2, 4.1), dpi=600)
        style_axes(ax)
        b1 = ax.bar(x - width / 2, m_in, width, yerr=s_in, capsize=4, color=C_IMAGENET,
                    edgecolor="#0F172A", linewidth=0.7, error_kw={"elinewidth": 1.1, "ecolor": "#1E293B"},
                    label="ImageNet-initialized (5-seed mean ± SD)", zorder=3)
        b2 = ax.bar(x + width / 2, m_sc, width, yerr=s_sc, capsize=4, color=C_SCRATCH,
                    edgecolor="#0F172A", linewidth=0.7, error_kw={"elinewidth": 1.1, "ecolor": "#1E293B"},
                    label="Scratch-trained (5-seed mean ± SD)", zorder=3)
        for bars, sds in [(b1, s_in), (b2, s_sc)]:
            for bar, sd in zip(bars, sds):
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + sd + 0.012, f"{h:.3f}",
                        ha="center", va="bottom", fontsize=8.0, color="#1E293B")
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=9.8)
        ax.set_ylabel("FP32 Balanced Accuracy", fontsize=10.5)
        ax.set_ylim(0.50, 1.10)
        ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.8, loc="upper left")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "fig5_fp32_balanced_accuracy.svg", format="svg", bbox_inches="tight")
        fig.savefig(OUT_DIR / "fig5_fp32_balanced_accuracy.png", format="png", dpi=600, bbox_inches="tight")
        plt.close(fig)

        # Fig 7: Two-panel INT8 Deployment & FP32->INT8 Degradation Analysis (NO overall embedded title, shared bottom legend)
        m_in8, s_in8 = get_vals("ImageNet", "int8_base_f1_mean", "int8_base_f1_sd")
        m_sc8, s_sc8 = get_vals("Scratch", "int8_base_f1_mean", "int8_base_f1_sd")
        d_in, ds_in = get_vals("ImageNet", "int8_base_delta_f1_mean", "int8_base_delta_f1_sd")
        d_sc, ds_sc = get_vals("Scratch", "int8_base_delta_f1_mean", "int8_base_delta_f1_sd")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=600)
        style_axes(ax1)
        style_axes(ax2)

        b1 = ax1.bar(x - width / 2, m_in8, width, yerr=s_in8, capsize=3.5, color=C_IMAGENET,
                     edgecolor="#0F172A", linewidth=0.7, error_kw={"elinewidth": 1.1, "ecolor": "#1E293B"},
                     label="ImageNet-initialized (5-seed mean ± SD)", zorder=3)
        b2 = ax1.bar(x + width / 2, m_sc8, width, yerr=s_sc8, capsize=3.5, color=C_SCRATCH,
                     edgecolor="#0F172A", linewidth=0.7, error_kw={"elinewidth": 1.1, "ecolor": "#1E293B"},
                     label="Scratch-trained (5-seed mean ± SD)", zorder=3)
        ax1.set_xticks(x)
        ax1.set_xticklabels(xlabels, fontsize=8.9, rotation=12, ha="right")
        ax1.set_ylabel("Static QDQ INT8 Macro-F1", fontsize=9.8)
        ax1.set_ylim(0.18, 1.08)
        ax1.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax1.text(0.02, 0.96, "(a)", transform=ax1.transAxes, fontsize=10.5, fontweight="bold", va="top")

        ax2.axhline(0.0, color="#0F172A", linewidth=1.0, zorder=2)
        ax2.bar(x - width / 2, d_in, width, yerr=ds_in, capsize=3.5, color=C_IMAGENET,
                edgecolor="#0F172A", linewidth=0.7, error_kw={"elinewidth": 1.1, "ecolor": "#1E293B"}, zorder=3)
        ax2.bar(x + width / 2, d_sc, width, yerr=ds_sc, capsize=3.5, color=C_SCRATCH,
                edgecolor="#0F172A", linewidth=0.7, error_kw={"elinewidth": 1.1, "ecolor": "#1E293B"}, zorder=3)
        ax2.set_xticks(x)
        ax2.set_xticklabels(xlabels, fontsize=8.9, rotation=12, ha="right")
        ax2.set_ylabel("FP32 → INT8 Shift (Δ Macro-F1)", fontsize=9.8)
        ax2.set_ylim(-0.50, 0.14)
        ax2.text(0.02, 0.96, "(b)", transform=ax2.transAxes, fontsize=10.5, fontweight="bold", va="top")

        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06),
                   ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.0)

        fig.tight_layout(w_pad=2.0)
        fig.savefig(OUT_DIR / "fig7_int8_performance_and_degradation.svg", format="svg", bbox_inches="tight")
        fig.savefig(OUT_DIR / "fig7_int8_performance_and_degradation.png", format="png", dpi=600, bbox_inches="tight")
        plt.close(fig)
        print("Saved fig4, fig5, fig7 using 5-seed mean ± SD results!")
    else:
        print("Multi-seed summary not yet available; skipping fig4/fig5/fig7 until multiseed finishes.")


if __name__ == "__main__":
    generate_fig6_confusion_matrix()
    generate_fig8_fig9_pi5_tradeoffs()
    generate_fig4_fig5_fig7_from_results()
