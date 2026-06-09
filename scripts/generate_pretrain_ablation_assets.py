import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate combined pretrained vs no-pretrained assets.")
    parser.add_argument(
        "--pretrained-root",
        type=Path,
        default=Path("results/edge_study_simtest_v2_pretrain50"),
    )
    parser.add_argument(
        "--nopretrain-root",
        type=Path,
        default=Path("results/edge_study_simtest_v2_nopretrain50"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/final_paper_simtest_v2"),
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=20,
        help="Maximum number of epochs to show in training-dynamics plots. Use 0 or a negative value for all epochs.",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def style() -> None:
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


def load_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "model" in frame.columns:
        frame = frame[frame["model"].notna()].copy()
    return frame


def grouped_bar_plot(
    frame: pd.DataFrame,
    value_column: str,
    ylabel: str,
    title: str,
    output_path: Path,
    colors: tuple[str, str],
    y_limit: tuple[float, float] | None = None,
) -> None:
    ordered = frame.sort_values("model").reset_index(drop=True)
    label_map = {
        "resnet18": "ResNet-18",
        "efficientnet_b0": "EfficientNet-B0",
        "mobilenet_v3_small": "MobileNetV3-Small",
        "shufflenet_v2_x1_0": "ShuffleNetV2 x1.0",
    }
    models = [label_map.get(model, model) for model in ordered["model"].tolist()]
    x_positions = list(range(len(models)))
    bar_width = 0.36

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(
        [x - bar_width / 2 for x in x_positions],
        ordered[f"{value_column}_pretrained"],
        width=bar_width,
        label="ImageNet-initialized",
        color=colors[0],
    )
    ax.bar(
        [x + bar_width / 2 for x in x_positions],
        ordered[f"{value_column}_nopretrain"],
        width=bar_width,
        label="Scratch",
        color=colors[1],
    )
    ax.set_xticks(x_positions)
    ax.set_xticklabels(models, rotation=18, ha="right")
    ax.set_xlabel("Model")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if y_limit is not None:
        ax.set_ylim(*y_limit)
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def filter_history(frame: pd.DataFrame, max_epochs: int) -> pd.DataFrame:
    if max_epochs > 0:
        return frame[frame["epoch"] <= max_epochs].copy()
    return frame.copy()


def main() -> None:
    args = parse_args()
    figures_dir = ensure_dir(args.output_dir / "figures")
    tables_dir = ensure_dir(args.output_dir / "tables")
    style()

    pre = load_frame(args.pretrained_root / "model_comparison.csv")
    no = load_frame(args.nopretrain_root / "model_comparison.csv")
    pre_edge = load_frame(args.pretrained_root / "edge_accuracy.csv")
    no_edge = load_frame(args.nopretrain_root / "edge_accuracy.csv")

    main_metrics = ["accuracy", "balanced_accuracy", "f1_macro", "roc_auc", "average_precision"]
    pre_main = pre[["model", "best_epoch", *main_metrics]].rename(
        columns={**{m: f"{m}_pretrained" for m in main_metrics}, "best_epoch": "best_epoch_pretrained"}
    )
    no_main = no[["model", "best_epoch", *main_metrics]].rename(
        columns={**{m: f"{m}_nopretrain" for m in main_metrics}, "best_epoch": "best_epoch_nopretrain"}
    )
    merged_main = pre_main.merge(no_main, on="model", how="outer")
    merged_main.to_csv(tables_dir / "pretrain_vs_nopretrain_main_metrics.csv", index=False)

    pre_int8 = pre_edge[pre_edge["artifact"] == "onnx_int8"][["model", "f1_macro", "accuracy", "balanced_accuracy"]].rename(
        columns={
            "f1_macro": "f1_macro_int8_pretrained",
            "accuracy": "accuracy_int8_pretrained",
            "balanced_accuracy": "balanced_accuracy_int8_pretrained",
        }
    )
    no_int8 = no_edge[no_edge["artifact"] == "onnx_int8"][["model", "f1_macro", "accuracy", "balanced_accuracy"]].rename(
        columns={
            "f1_macro": "f1_macro_int8_nopretrain",
            "accuracy": "accuracy_int8_nopretrain",
            "balanced_accuracy": "balanced_accuracy_int8_nopretrain",
        }
    )
    merged_int8 = pre_int8.merge(no_int8, on="model", how="outer")
    merged_int8.to_csv(tables_dir / "pretrain_vs_nopretrain_int8_metrics.csv", index=False)

    # Choose the architecture with the best average macro-F1 across both regimes.
    selector = merged_main.copy()
    selector["mean_f1"] = (
        selector["f1_macro_pretrained"].fillna(0.0) + selector["f1_macro_nopretrain"].fillna(0.0)
    ) / 2.0
    best_model = str(selector.sort_values("mean_f1", ascending=False).iloc[0]["model"])
    best_model_label = {
        "resnet18": "ResNet-18",
        "efficientnet_b0": "EfficientNet-B0",
        "mobilenet_v3_small": "MobileNetV3-Small",
        "shufflenet_v2_x1_0": "ShuffleNetV2 x1.0",
    }.get(best_model, best_model)

    grouped_bar_plot(
        merged_main,
        "f1_macro",
        "Macro-F1",
        "Best-Checkpoint Performance on the Synthetic Geometric Stress Test",
        figures_dir / "fig_pretrain_vs_nopretrain_f1.png",
        ("#355C7D", "#C06C3E"),
        (0.40, 0.95),
    )

    grouped_bar_plot(
        merged_main,
        "balanced_accuracy",
        "Balanced Accuracy",
        "Balanced Accuracy on the Synthetic Geometric Stress Test",
        figures_dir / "fig_pretrain_vs_nopretrain_balacc.png",
        ("#5C88A8", "#1E4E6A"),
        (0.60, 1.0),
    )

    grouped_bar_plot(
        merged_int8,
        "f1_macro_int8",
        "ONNX INT8 Macro-F1",
        "Post-Quantization Macro-F1 on the Synthetic Geometric Stress Test",
        figures_dir / "fig_pretrain_vs_nopretrain_int8_f1.png",
        ("#2F6F4E", "#9EBC75"),
        (0.0, 1.0),
    )

    epoch_frame = merged_main.rename(
        columns={
            "best_epoch_pretrained": "best_epoch_pretrained",
            "best_epoch_nopretrain": "best_epoch_nopretrain",
        }
    )
    grouped_bar_plot(
        epoch_frame,
        "best_epoch",
        "Best Validation Epoch",
        "Epoch of Best Checkpoint Selection",
        figures_dir / "fig_pretrain_vs_nopretrain_best_epoch.png",
        ("#6C5B7B", "#B9A7C8"),
    )

    pre_hist_path = args.pretrained_root / "models" / best_model / "history.csv"
    no_hist_path = args.nopretrain_root / "models" / best_model / "history.csv"
    if pre_hist_path.exists() and no_hist_path.exists():
        pre_hist = filter_history(pd.read_csv(pre_hist_path), args.max_epochs)
        no_hist = filter_history(pd.read_csv(no_hist_path), args.max_epochs)
        epoch_suffix = f" (First {args.max_epochs} Epochs)" if args.max_epochs > 0 else ""

        plt.figure(figsize=(7.2, 4.0))
        plt.plot(
            pre_hist["epoch"],
            pre_hist["val_accuracy"],
            marker="o",
            linewidth=1.6,
            color="#2C7FB8",
            label="ImageNet-initialized",
        )
        plt.plot(
            no_hist["epoch"],
            no_hist["val_accuracy"],
            marker="o",
            linewidth=1.6,
            color="#D95F0E",
            label="Scratch",
        )
        plt.xlabel("Epoch")
        plt.ylabel("Validation Accuracy")
        plt.title(f"{best_model_label} Validation Accuracy{epoch_suffix}")
        plt.ylim(
            max(
                0.0,
                min(pre_hist["val_accuracy"].min(), no_hist["val_accuracy"].min()) - 0.08,
            ),
            1.02,
        )
        plt.legend()
        plt.tight_layout()
        plt.savefig(figures_dir / "fig_best_model_val_accuracy_pretrain_vs_nopretrain.png")
        plt.close()

        if "val_f1_macro" in pre_hist.columns and "val_f1_macro" in no_hist.columns:
            plt.figure(figsize=(7.2, 4.0))
            plt.plot(
                pre_hist["epoch"],
                pre_hist["val_f1_macro"],
                marker="o",
                linewidth=1.6,
                color="#2C7FB8",
                label="ImageNet-initialized",
            )
            plt.plot(
                no_hist["epoch"],
                no_hist["val_f1_macro"],
                marker="o",
                linewidth=1.6,
                color="#D95F0E",
                label="Scratch",
            )
            plt.xlabel("Epoch")
            plt.ylabel("Validation Macro-F1")
            plt.title(f"{best_model_label} Validation Macro-F1{epoch_suffix}")
            plt.ylim(
                max(
                    0.0,
                    min(pre_hist["val_f1_macro"].min(), no_hist["val_f1_macro"].min()) - 0.08,
                ),
                1.02,
            )
            plt.legend()
            plt.tight_layout()
            plt.savefig(figures_dir / "fig_best_model_val_f1_pretrain_vs_nopretrain.png")
            plt.close()

        if (
            "train_loss" in pre_hist.columns
            and "val_loss" in pre_hist.columns
            and "train_loss" in no_hist.columns
            and "val_loss" in no_hist.columns
        ):
            plt.figure(figsize=(7.2, 4.2))
            plt.plot(
                pre_hist["epoch"],
                pre_hist["train_loss"],
                marker="o",
                linewidth=1.4,
                color="#1F78B4",
                label=f"{best_model} train loss (pretrained)",
            )
            plt.plot(
                pre_hist["epoch"],
                pre_hist["val_loss"],
                marker="o",
                linewidth=1.4,
                linestyle="--",
                color="#1F78B4",
                label=f"{best_model} val loss (pretrained)",
            )
            plt.plot(
                no_hist["epoch"],
                no_hist["train_loss"],
                marker="o",
                linewidth=1.4,
                color="#E31A1C",
                label=f"{best_model} train loss (no-pretrained)",
            )
            plt.plot(
                no_hist["epoch"],
                no_hist["val_loss"],
                marker="o",
                linewidth=1.4,
                linestyle="--",
                color="#E31A1C",
                label=f"{best_model} val loss (no-pretrained)",
            )
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title(f"Training and Validation Loss for {best_model_label}{epoch_suffix}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(figures_dir / "fig_best_model_loss_pretrain_vs_nopretrain.png")
            plt.close()

    manifest = {
        "pretrained_root": str(args.pretrained_root.resolve()),
        "nopretrain_root": str(args.nopretrain_root.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "best_model_for_curve_comparison": best_model,
        "figures": sorted([path.name for path in figures_dir.glob("*.png")]),
        "tables": sorted([path.name for path in tables_dir.glob("*.csv")]),
    }
    (args.output_dir / "ablation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Saved ablation assets to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
