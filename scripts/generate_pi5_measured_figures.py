import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate paper figures from measured Raspberry Pi 5 INT8 results.")
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path(r"D:\new_fish\results\final_paper_simtest_v2\tables\pi5_measured_int8_results.csv"),
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path(r"D:\new_fish\results\final_paper_simtest_v2\figures"),
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=Path(r"D:\new_fish\results\final_paper_simtest_v2\tables"),
    )
    return parser.parse_args()


def apply_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 170,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "axes.edgecolor": "#2f2f2f",
            "grid.color": "#d7d7d7",
            "grid.linewidth": 0.7,
        }
    )


def main() -> None:
    args = parse_args()
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    apply_style()

    frame = pd.read_csv(args.input_csv)
    frame["regime_label"] = frame["regime"].map({"pretrain50": "ImageNet-initialized", "nopretrain50": "Scratch"})
    frame["model_label"] = frame["model"].map(
        {
            "resnet18": "ResNet-18",
            "efficientnet_b0": "EfficientNet-B0",
            "mobilenet_v3_small": "MobileNetV3-Small",
            "shufflenet_v2_x1_0": "ShuffleNetV2 x1.0",
        }
    )
    wide = (
        frame.pivot_table(index="model_label", columns="regime_label", values="f1_macro")
        .reset_index()
        .rename_axis(None, axis=1)
    )
    wide = wide[["model_label", "ImageNet-initialized", "Scratch"]].sort_values("model_label")
    wide.to_csv(args.tables_dir / "pretrain_vs_nopretrain_int8_metrics.csv", index=False)

    x = range(len(wide))
    bar_w = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(
        [i - bar_w / 2 for i in x],
        wide["ImageNet-initialized"],
        width=bar_w,
        color="#355C7D",
        label="ImageNet-initialized",
    )
    ax.bar([i + bar_w / 2 for i in x], wide["Scratch"], width=bar_w, color="#C06C3E", label="Scratch")
    ax.set_xticks(list(x))
    ax.set_xticklabels(wide["model_label"], rotation=18, ha="right")
    ax.set_ylabel("Macro-F1")
    ax.set_xlabel("Model")
    ax.set_title("Measured Raspberry Pi 5 ONNX INT8 Macro-F1")
    ax.set_ylim(0.35, 0.95)
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.figures_dir / "fig_pretrain_vs_nopretrain_int8_f1.png")
    plt.close(fig)

    latency_fig, latency_ax = plt.subplots(figsize=(8.4, 4.4))
    color_map = {"ImageNet-initialized": "#355C7D", "Scratch": "#C06C3E"}
    marker_map = {
        "ResNet-18": "o",
        "EfficientNet-B0": "s",
        "MobileNetV3-Small": "^",
        "ShuffleNetV2 x1.0": "D",
    }
    for _, row in frame.iterrows():
        latency_ax.scatter(
            row["latency_ms_median"],
            row["f1_macro"],
            s=110,
            color=color_map[row["regime_label"]],
            marker=marker_map[row["model_label"]],
            edgecolor="black",
            linewidth=0.6,
        )
    latency_ax.set_xlabel("Median latency (ms)")
    latency_ax.set_ylabel("Macro-F1")
    latency_ax.set_title("Measured Raspberry Pi 5 ONNX INT8 Latency vs Macro-F1")
    latency_ax.set_ylim(0.35, 0.95)
    latency_ax.set_xlim(left=0)
    latency_ax.spines[["top", "right"]].set_visible(False)
    regime_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            label=label,
            markerfacecolor=color,
            markeredgecolor="black",
            markersize=8,
        )
        for label, color in color_map.items()
    ]
    model_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            linestyle="None",
            label=label,
            markerfacecolor="#f4f4f4",
            markeredgecolor="black",
            markersize=8,
        )
        for label, marker in marker_map.items()
    ]
    first_legend = latency_ax.legend(
        handles=regime_handles,
        title="Initialization",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.00),
        borderaxespad=0,
    )
    latency_ax.add_artist(first_legend)
    latency_ax.legend(
        handles=model_handles,
        title="Architecture",
        loc="upper left",
        bbox_to_anchor=(1.02, 0.58),
        borderaxespad=0,
    )
    latency_fig.tight_layout(rect=[0, 0, 0.78, 1])
    latency_fig.savefig(args.figures_dir / "fig_pi5_latency_vs_f1_int8.png")
    plt.close(latency_fig)

    size_fig, size_ax = plt.subplots(figsize=(8.4, 4.4))
    for _, row in frame.iterrows():
        size_ax.scatter(
            row["size_mb"],
            row["f1_macro"],
            s=110,
            color=color_map[row["regime_label"]],
            marker=marker_map[row["model_label"]],
            edgecolor="black",
            linewidth=0.6,
        )
    size_ax.set_xlabel("Model size (MB)")
    size_ax.set_ylabel("Macro-F1")
    size_ax.set_title("Measured Raspberry Pi 5 ONNX INT8 Size vs Macro-F1")
    size_ax.set_ylim(0.35, 0.95)
    size_ax.set_xlim(left=0)
    size_ax.spines[["top", "right"]].set_visible(False)
    first_legend = size_ax.legend(
        handles=regime_handles,
        title="Initialization",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.00),
        borderaxespad=0,
    )
    size_ax.add_artist(first_legend)
    size_ax.legend(
        handles=model_handles,
        title="Architecture",
        loc="upper left",
        bbox_to_anchor=(1.02, 0.58),
        borderaxespad=0,
    )
    size_fig.tight_layout(rect=[0, 0, 0.78, 1])
    size_fig.savefig(args.figures_dir / "fig_edge_size_vs_f1_int8.png")
    plt.close(size_fig)


if __name__ == "__main__":
    main()
