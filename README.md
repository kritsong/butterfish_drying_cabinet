# Edge-Based Visual Classification of *Ompok bimaculatus* Drying States in a Hybrid Solar-Grid Cabinet

This repository provides the reproducible code, strict video-grouped split manifests, five-seed replication results, static INT8 quantization diagnostics, Raspberry Pi 5 benchmark scripts, and synchronized IEEE/Mendeley bibliography for our *Journal of Information Systems Engineering and Business Intelligence (JISEBI)* manuscript on edge-based visual classification of *Ompok bimaculatus* (butter catfish) drying states inside an IoT-enabled hybrid solar-grid drying cabinet.

## Key Summary Results (Strict Video-Grouped Protocol)

- **Physical Drying Cabinet:** Hybrid solar-grid chamber with Raspberry Pi 5 control, BME280 sensing, eight E27 lamps, and two rear exhaust fans (`60.44 °C` mean temperature under `60 °C` target; `21.53%` average grid-energy reduction).
- **Cleaned Corpus (Strict Video-Grouped Split):** `4,885` MD5-deduplicated full-HD (`1920 × 1080`) images across `25` sequential videos (`vid_0000`–`vid_0024`), with **zero video overlap** across partitions:
  - **Train:** `3,260` images (`17` videos: `222` *Dried* across `vid_0022`, `vid_0024`; `3,038` *In-Process* across 15 videos; `6.81%` *Dried* share)
  - **Validation:** `810` images (`4` videos: `216` *Dried* in `vid_0021`; `594` *In-Process* across 3 videos; `26.67%` *Dried* share)
  - **Official Synthetic Geometric Stress Test:** `815` images (`4` videos: `215` *Dried* in `vid_0023`; `600` *In-Process* across `vid_0006`, `vid_0012`, `vid_0014`; `26.38%` *Dried* share)
- **Selected Edge Deployment Artifact (Raspberry Pi 5, ONNX Runtime 1.24.4, static QDQ QInt8):**
  - **Model:** Scratch-trained `ShuffleNetV2 x1.0` (`1.61 MB`)
  - **Official 815-image synthetic geometric stress test:** `0.8908` accuracy, `0.9139` balanced accuracy, `0.8720` Macro-F1 (`207/215` *Dried*, `519/600` *In-Process*)
  - **Unthrottled Raspberry Pi 5 runtime (inference only, 4 threads, `49.9 °C`, status `0x0`):** `6.11 ms` median latency, `6.15 ms` P95 latency, `163.74 FPS`
  - **Five-seed replication (RTX 4090, seeds 42/100/2024/2025/2026):** ImageNet `0.8751 ± 0.0404` (`Δ = −0.0127`), Scratch `0.8347 ± 0.0556` (`Δ = +0.0023`, paired *p* = `0.1774`)
  - **Seven-configuration PTQ calibration ablation (seed 42, including 2,048-bin Entropy):** `0.8720–0.9261` Macro-F1 for deployed scratch-trained `ShuffleNetV2 x1.0` (`0.8502–0.9030` ImageNet)

## Repository Contents

- `code/` — Training, benchmarking, quantization diagnostics, and 600 DPI figure scripts:
  - `run_edge_study.py`: Main strict clip-level training and ONNX FP32/INT8 export script.
  - `benchmark_pi5_onnx.py`: On-device Raspberry Pi 5 ONNX Runtime timing (`session.run` inference latency, 30 warmup + 300 timed runs) and accuracy evaluation script.
  - `run_jisebi_multiseed_study.py` & `run_jisebi_single_seed.py`: Five-seed replication pipeline (`40` full 50-epoch training + static INT8 evaluation runs across seeds `42, 100, 2024, 2025, 2026`).
  - `run_jisebi_quant_diagnostics.py` & `rerun_entropy_2048_and_margins.py`: Layer-wise activation audit, FP32-to-INT8 logit margin analysis, seven-configuration PTQ calibration ablation (with `num_bins=2048` KL-divergence Entropy), and synthetic non-geometric environmental stress diagnostics.
  - `generate_compact_stress_test_examples.py`: Generates 600 DPI stress-test figure (Fig. 3) from the strict clip-level manifest (`vid_0023` *Dried* and `vid_0014` *In-Process*).
  - `generate_jisebi_result_figures.py` & `generate_jisebi_ablation_and_pareto_figs.py`: Generates 600 DPI publication plots (Figs. 4–8).
- `results/` — Synchronized experimental outputs matching Tables 2–8 of the manuscript:
  - `strict_clip_split/`: `split_manifest_summary.csv`, `split_details.json`, `split_summary.csv`, `video_summary.csv`, `realworld_simulation_v2_manifest.csv`, `seed42_fp32_and_pi5_int8_summary.csv`, and full 50-epoch training histories.
  - `multiseed_study/`: `multiseed_all_runs.csv`, `multiseed_summary_mean_sd.csv`, and `multiseed_paired_tests.csv`.
  - `quantization_diagnostics/`: `fp32_to_int8_diagnostics.csv`, `activation_distribution_audit.csv`, `quantization_calibration_ablation.csv`, and `synthetic_environmental_stress_int8.csv`.
- `references/` — Synchronized CrossRef-verified bibliography exports for Mendeley/Zotero:
  - `jisebi_manuscript_ordered.bib`
  - `jisebi_manuscript_ordered.ris`

## Dataset

Due to file size (~1.7 GB), the full-HD image archive (`classification_dataset_extended_strict`, containing clean video-grouped `train/`, `val/`, `test/`, and the `realworld_simulation_v2/` geometric stress-test frames plus metadata manifests) is hosted externally on Google Drive:

1. Download the strict video-grouped dataset archive from [Google Drive](https://drive.google.com/drive/folders/1kxDakNPiEuIBpiTRN-HUQ1iblW-kJMmv?usp=sharing).
2. Verify that `split_details.json` matches `results/strict_clip_split/split_details.json` in this repository (`653` *Dried* images across `vid_0021`–`vid_0024` and `4,232` *In-Process* images across 21 videos, zero clip overlap).

## Reproduction Quickstart

```bash
pip install -r requirements.txt

# 1. Five-seed replication (4 architectures x 2 regimes x 5 seeds)
python code/run_jisebi_multiseed_study.py

# 2. Layer-wise activation audit, 7-config PTQ ablation (2,048-bin Entropy), and environmental stress diagnostic
python code/run_jisebi_quant_diagnostics.py

# 3. Direct Raspberry Pi 5 ONNX INT8 benchmark
python code/benchmark_pi5_onnx.py --models-dir models --eval-dir dataset/images/realworld_simulation_v2 --threads 4 --warmup 30 --runs 300

# 4. Regenerate 600 DPI manuscript figures
python code/generate_compact_stress_test_examples.py
python code/generate_jisebi_result_figures.py
python code/generate_jisebi_ablation_and_pareto_figs.py
```
