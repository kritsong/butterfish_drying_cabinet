import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(r"D:\new_fish")
DEFAULT_MANIFEST = ROOT / "classification_dataset_extended_strict" / "realworld_simulation_v2_manifest.csv"
DEFAULT_OUTPUT = (
    ROOT
    / "results"
    / "final_paper_simtest_v2"
    / "figures"
    / "fig_realworld_simulation_examples.jpg"
)

LABELS = {
    "finish": "Dried",
    "fish": "In-Process",
}

PAIR_COUNT = 2
MIN_WITHIN_LABEL_SOURCE_DISTANCE = 0.002


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate compact stress-test example figure.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def read_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def original_similarity_feature(path: str) -> np.ndarray:
    image = read_image(path).resize((96, 54), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    gray = np.mean(array, axis=2).reshape(-1)
    color = array.mean(axis=(0, 1))
    feature = np.concatenate([gray, color * 2.0])
    norm = np.linalg.norm(feature)
    return feature / norm if norm else feature


def select_similar_original_pairs(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    finish = frame[frame["label"] == "finish"].copy().reset_index(drop=True)
    fish = frame[frame["label"] == "fish"].copy().reset_index(drop=True)
    finish_features = np.vstack([original_similarity_feature(path) for path in finish["source_path"]])
    fish_features = np.vstack([original_similarity_feature(path) for path in fish["source_path"]])
    distances = ((finish_features[:, None, :] - fish_features[None, :, :]) ** 2).sum(axis=2)

    candidates: list[tuple[float, int, int, float, float]] = []
    for finish_idx in range(distances.shape[0]):
        nearest_fish = np.argsort(distances[finish_idx])[:25]
        for fish_idx in nearest_fish:
            candidates.append((float(distances[finish_idx, fish_idx]), finish_idx, int(fish_idx), 0.0, 0.0))
    candidates.sort(key=lambda item: item[0])

    selected_finish: list[int] = []
    selected_fish: list[int] = []
    selected_finish_paths: set[str] = set()
    selected_fish_paths: set[str] = set()
    selected_scores: list[float] = []

    for score, finish_idx, fish_idx, _, _ in candidates:
        finish_path = str(finish.iloc[finish_idx]["source_path"])
        fish_path = str(fish.iloc[fish_idx]["source_path"])
        if finish_path in selected_finish_paths or fish_path in selected_fish_paths:
            continue
        if selected_finish:
            finish_distance = min(
                float(((finish_features[finish_idx] - finish_features[chosen_idx]) ** 2).sum())
                for chosen_idx in selected_finish
            )
            fish_distance = min(
                float(((fish_features[fish_idx] - fish_features[chosen_idx]) ** 2).sum())
                for chosen_idx in selected_fish
            )
            if (
                finish_distance < MIN_WITHIN_LABEL_SOURCE_DISTANCE
                or fish_distance < MIN_WITHIN_LABEL_SOURCE_DISTANCE
            ):
                continue
        if finish_idx in selected_finish or fish_idx in selected_fish:
            continue
        selected_finish.append(finish_idx)
        selected_fish.append(fish_idx)
        selected_finish_paths.add(finish_path)
        selected_fish_paths.add(fish_path)
        selected_scores.append(score)
        if len(selected_finish) == PAIR_COUNT:
            break

    if len(selected_finish) < PAIR_COUNT:
        for score, finish_idx, fish_idx, _, _ in candidates:
            finish_path = str(finish.iloc[finish_idx]["source_path"])
            fish_path = str(fish.iloc[fish_idx]["source_path"])
            if finish_path in selected_finish_paths or fish_path in selected_fish_paths:
                continue
            selected_finish.append(finish_idx)
            selected_fish.append(fish_idx)
            selected_finish_paths.add(finish_path)
            selected_fish_paths.add(fish_path)
            selected_scores.append(score)
            if len(selected_finish) == PAIR_COUNT:
                break

    print("Figure 2 original-image similarity selections:")
    for pair_number, (finish_idx, fish_idx, score) in enumerate(
        zip(selected_finish, selected_fish, selected_scores), start=1
    ):
        print(
            f"  pair {pair_number}: score={score:.6f}, "
            f"Dried={Path(finish.iloc[finish_idx]['source_path']).name}, "
            f"In-Process={Path(fish.iloc[fish_idx]['source_path']).name}"
        )

    return {
        "finish": finish.iloc[selected_finish].reset_index(drop=True),
        "fish": fish.iloc[selected_fish].reset_index(drop=True),
    }


def format_params(row: pd.Series) -> str:
    return (
        f"flip={int(row['hflip'])}, rot={row['rotation_deg']:.1f} deg, "
        f"shear={row['shear_deg']:.1f} deg, zoom={row['zoom_scale']:.2f}"
    )


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.manifest)

    selected = select_similar_original_pairs(frame)

    plt.style.use("seaborn-v0_8-white")
    fig, axes = plt.subplots(2, 4, figsize=(11.2, 4.4))
    column_titles = ["Original A", "Stress-test A", "Original B", "Stress-test B"]

    for col, title in enumerate(column_titles):
        axes[0, col].set_title(title, fontsize=11, pad=8)

    for row_index, raw_label in enumerate(["finish", "fish"]):
        rows = selected[raw_label]
        axes[row_index, 0].set_ylabel(LABELS[raw_label], fontsize=12, fontweight="bold")
        for example_index in range(2):
            record = rows.iloc[example_index]
            original_axis = axes[row_index, example_index * 2]
            stress_axis = axes[row_index, example_index * 2 + 1]
            original_axis.imshow(read_image(record["source_path"]))
            stress_axis.imshow(read_image(record["target_path"]))
            stress_axis.text(
                0.5,
                -0.10,
                format_params(record),
                transform=stress_axis.transAxes,
                ha="center",
                va="top",
                fontsize=8,
            )
        for axis in axes[row_index, :]:
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_linewidth(0.8)
                spine.set_edgecolor("#3a3a3a")

    fig.tight_layout(pad=0.8)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
