# Edge-Based Visual Classification of Ompok bimaculatus Drying States in a Hybrid Solar-Grid Cabinet

This repository contains the code and evaluation scripts used to reproduce the machine learning experiments for our paper on *Ompok bimaculatus* (butterfish) drying state classification. The study introduces a whole-image deep learning approach deployed on a Raspberry Pi 5 edge device using INT8 quantization to autonomously monitor fish drying status inside a hybrid solar-grid cabinet.

## Repository Contents

- `code/`: Contains the Python scripts used to run the edge hardware simulation study, generate plots, and evaluate the classification models. Key scripts include:
  - `run_edge_study.py`: Main evaluation script.
  - `generate_pretrain_ablation_assets.py`: Evaluates the impact of ImageNet pretraining.
  - `generate_pi5_measured_figures.py`: Plots measured on-device runtime performance for Raspberry Pi 5.
  - `generate_final_confusion_matrix_figure.py`: Produces final visual confusion matrices.
  - `generate_compact_stress_test_examples.py`: Generates visual evaluation artifacts.
- `results/`: Contains the pre-calculated evaluation metrics, ablation data, and tabular results in CSV format located in the `main_evaluation` directory.

## Dataset

Due to size constraints, the image dataset is hosted externally. 

1. Download the full dataset from [Google Drive](https://drive.google.com/drive/folders/1kxDakNPiEuIBpiTRN-HUQ1iblW-kJMmv?usp=sharing).
2. Extract the contents into a `dataset/` directory at the root of this repository.

The dataset includes the geometric stress test split and stratified folds using video-grouped splitting (`vid_xxxx`) to prevent frame leakage.

## How to Reproduce

### 1. Environment Setup

Ensure you have Python 3.9+ installed and install the required dependencies. You will need standard scientific libraries:

```bash
pip install torch torchvision pandas matplotlib seaborn pillow scikit-learn
```

### 2. Running the Evaluation

To reproduce the exact metrics and figures reported in the paper, ensure the `dataset/` folder is populated, then execute the evaluation scripts provided in the `code/` directory.

```bash
# Evaluate models and compile metrics
python code/run_edge_study.py

# Generate paper figures
python code/generate_pi5_measured_figures.py
python code/generate_final_confusion_matrix_figure.py
```

The output plots and updated metrics will be saved directly to the `results/main_evaluation/` folder.
