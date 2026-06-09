import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_OUTPUT_DIR = Path(r"D:\new_fish\results\final_paper_simtest_v2\figures")
DEFAULT_PREDICTIONS = (
    Path(r"D:\new_fish")
    / "results"
    / "edge_study_simtest_v2_nopretrain50"
    / "models"
    / "shufflenet_v2_x1_0"
    / "test_predictions.csv"
)
CLASS_ORDER = ["finish", "fish"]
DISPLAY_LABELS = ["Dried", "In-Process"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate final confusion-matrix figures from predictions.")
    parser.add_argument("--predictions-csv", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def confusion_from_predictions(predictions_csv: Path) -> np.ndarray:
    frame = pd.read_csv(predictions_csv)
    matrix = np.zeros((len(CLASS_ORDER), len(CLASS_ORDER)), dtype=int)
    label_to_idx = {label: idx for idx, label in enumerate(CLASS_ORDER)}
    for _, row in frame.iterrows():
        true_label = str(row["target_label"])
        pred_label = str(row["pred_label"])
        if true_label in label_to_idx and pred_label in label_to_idx:
            matrix[label_to_idx[true_label], label_to_idx[pred_label]] += 1
    return matrix


def save_matrix(matrix: np.ndarray, labels: list[str], output_path: Path, normalized: bool) -> None:
    values = matrix.astype(float)
    if normalized:
        values = values / values.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    image = ax.imshow(values, cmap="Blues", vmin=0, vmax=1 if normalized else None)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Recommended Model Confusion Matrix")

    threshold = values.max() / 2.0
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            text = f"{values[i, j]:.3f}" if normalized else str(int(values[i, j]))
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if values[i, j] > threshold else "#222222",
                fontsize=11,
                fontweight="bold" if i == j else "normal",
            )

    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-normalized recall" if normalized else "Number of images")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    matrix = confusion_from_predictions(args.predictions_csv)
    save_matrix(matrix, DISPLAY_LABELS, args.output_dir / "fig_final_model_confusion_matrix_raw.png", normalized=False)
    save_matrix(
        matrix,
        DISPLAY_LABELS,
        args.output_dir / "fig_final_model_confusion_matrix_normalized.png",
        normalized=True,
    )


if __name__ == "__main__":
    main()
