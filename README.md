# Tomato early blight classification

**Muhammad Hamza Zahoor · Registration No. 624433 · SEECS, NUST**

Reproduction of Appati et al., [Scientific Reports](https://doi.org/10.1038/s41598-025-24101-9), with a fixed-split, three-training-seed stability study and additional error, overlap and architecture analyses.

**Experiment status:** seeds 42, 43 and 44 completed. This repository stores the genuine cluster outputs, source scripts, combined statistics, report evidence and verification code. No model training is necessary to regenerate the reported numerical evidence from the saved results.

## 1. Main findings

All three training seeds use the same 1,982-image PlantVillage binary dataset (1,585 training, 397 validation) and the same split manifest. Main CNN training: 100 epochs (5 warm-up + 95 fine-tuning); baseline: 10 epochs. Positive class in reported precision, recall and F1: early blight. Accuracy is expressed in percent; sample standard deviation (SD) in percentage points.

| Model | Seed 42 | Seed 43 | Seed 44 | Mean ± SD (%) |
|---|---:|---:|---:|---:|
| Baseline MobileNetV2 | 98.24 | 98.49 | 98.49 | 98.407 ± 0.144 |
| Custom CNN | 100.00 | 100.00 | 100.00 | 100.000 ± 0.000 |
| Random Forest | 99.75 | 99.50 | 99.75 | 99.667 ± 0.144 |
| SVM | 99.75 | 99.75 | 99.50 | 99.667 ± 0.144 |
| Gradient Boosting | 98.99 | 99.50 | 99.50 | 99.330 ± 0.294 |
| Weighted ensemble | 99.50 | 99.75 | 99.75 | 99.667 ± 0.144 |

The CNN was best on this validation set. The ensemble did not improve on the CNN, and its mean accuracy equaled RF and SVM. These are **validation** results, not proof of perfect field or independent-test performance. The original external evaluation and overlap screening apply to **seed 42 only**. The SD measures training-seed variation on a fixed split, not variation across new splits. Summary statistics use the archived two-decimal per-run metrics.

![Three-seed validation accuracy](three_seed_results/graphs/Accuracy_three_seeds.png)

## 2. Repository navigation

| Location | What it contains |
|---|---|
| [docs/](docs/) | Research report PDF; reproduction notes |
| [tomato_full_cpu.py](tomato_full_cpu.py) | Archived seed-42 experiment source |
| [seed42_outputs/](seed42_outputs/) | Original seed-42 raw tables, predictions, training history, figures and configuration |
| [seed_extension/](seed_extension/) | Actual seed-43/44 Python and SLURM scripts; original statistics/graph scripts |
| [seed43/](seed43/outputs/) | Seed-43 raw CSVs, curves and completion record |
| [seed44/](seed44/outputs/) | Seed-44 raw CSVs, curves and completion record |
| [three_seed_results/](three_seed_results/) | Combined **18-row** table, mean/SD, formatted table and ten cluster graphs |
| [manuscript_table_values/](manuscript_table_values/) | Reference CSVs for the eight tables in the submitted report |
| [logs/](logs/) | Original seed-43/44, statistics and graph job logs |
| [regenerate_final.py](regenerate_final.py) | Portable verification and report regeneration entry point |
| [report_mapping.json](report_mapping.json) | Report labels mapped to the exact cluster figure files |
| [published_reference_values.csv](published_reference_values.csv) | Published comparison data, kept separate from reproduced results |
| [SHA256SUMS.txt](SHA256SUMS.txt), [NEW_SHA256SUMS.txt](NEW_SHA256SUMS.txt) | Checksums for archived files |
| [new_slurm_session_records.csv](new_slurm_session_records.csv) | Recorded cluster job timings |

Run names and log paths have been standardized for this repository. Numerical results are unchanged. Individual seed files are not replaced by a merged file.

## 3. Quick reproduction (no GPU, no cluster, no dataset download)

Use Python 3.12. In the repository root:

```bash
python -m pip install -r requirements.txt
python regenerate_final.py --verify-only
python regenerate_final.py
python regenerate_final.py --redraw
```

The first verification checks SHA-256 hashes, training history, identical manifests, available image-level predictions, the 18-row combined CSV, all five means/sample SDs, and the eight manuscript tables. It checks the external CNN/ensemble metrics against image-level predictions, including the four overlap-screening scopes.

The main regeneration command writes:
- `regenerated/individual_seed_results.csv` and `regenerated/mean_standard_deviation.csv`
- `regenerated/tables/`: all eight manuscript tables derived from cluster CSVs and published reference values
- `regenerated/figures/`: exact original report PNGs grouped by report label

The optional `--redraw` also produces all ten three-seed plots, six loss/accuracy curves, validation and external confusion matrices, and the ablation accuracy plot in `regenerated/redrawn/`. These are fresh plots of the archived data, not new training. The redrawn layouts may differ from the original PNGs.

## 4. Required table regeneration commands

Run these from the root. All table output CSVs appear under `regenerated/tables/`. The combined command in Section 3 performs all rows below in one run.

| Report item | Command | Evidence |
|---|---|---|
| Table 1 — Seed 42 comparison | `python regenerate_final.py --table 1` | Seed-42 validation metrics and baseline |
| Table 2 — Three-seed accuracy | `python regenerate_final.py --table 2` | All three runs, mean and sample SD |
| Table 2a — Five metrics | `python regenerate_final.py --table 2a` | All five metrics, three seeds |
| Table 3 — External evaluation | `python regenerate_final.py --table 3` | Seed-42 external metrics and overlap flags |
| Table 4 — Ablation | `python regenerate_final.py --table 4` | Seed-42 ablation CSV |
| Supplementary Table S1 — Costs | `python regenerate_final.py --table S1` | Efficiency CSV and scheduler timing records |
| Supplementary Table S2 — Literature | `python regenerate_final.py --table S2` | Published references, three-seed summaries and external metrics |
| Supplementary Table S3 — Error analysis | `python regenerate_final.py --table S3` | Seed-42 confidence threshold experiment |

## 5. Required figure reproduction commands

The default figure commands recover the original archived PNGs **byte-for-byte**, rather than retraining or fabricating them. The optional redraw command in Section 3 generates data-backed figures when the necessary numerical records exist.

| Report item | Command | Archived input |
|---|---|---|
| Figure 1 — Seed-42 curves | `python regenerate_final.py --figure 1` | fig03_loss.png; fig04_accuracy.png |
| Figure 2 — Three-seed accuracy | `python regenerate_final.py --figure 2` | Accuracy_three_seeds.png |
| Figure 3 — Mean and SD | `python regenerate_final.py --figure 3` | Accuracy_mean_sd.png |
| Figure 4 — Validation confusion matrices | `python regenerate_final.py --figure 4` | confusion_matrices_validation.png |
| Figure 5 — External confusion matrix | `python regenerate_final.py --figure 5` | independent_cm.png |
| Figure 6 — Ablation | `python regenerate_final.py --figure 6` | ablation_study.png |
| Supplementary Figure S1 — Example leaves | `python regenerate_final.py --figure S1` | fig05_misclassified.png; fig06_correct_healthy.png |
| Supplementary Figure S2 — ROC | `python regenerate_final.py --figure S2` | roc.png |
| Supplementary Figure S3 — t-SNE | `python regenerate_final.py --figure S3` | tsne_controlled_comparison.png |
| Supplementary Figure S4 — Grad-CAM | `python regenerate_final.py --figure S4` | fig11_gradcam.png |
| Supplementary Figure S5 — Seed-43 curves | `python regenerate_final.py --figure S5` | Seed-43 fig03_loss.png; fig04_accuracy.png |
| Supplementary Figure S6 — Seed-44 curves | `python regenerate_final.py --figure S6` | Seed-44 fig03_loss.png; fig04_accuracy.png |

Paths and labels are in [report_mapping.json](report_mapping.json). Statistical plots for all five metrics, not only accuracy, are in the combined results directory.

For ROC, controlled t-SNE and image-based Grad-CAM/examples, raw artifacts needed for a new calculation (complete class probabilities, embeddings, leaf-image pixels, and/or model weights) are not fully archived here. The original full experiment script contains their generation code. A fresh model-based regeneration requires the original authorized inputs and environment; see Section 6. The baseline and ablation aggregate results are archived; not all their individual predictions are available. External RF/SVM/GB values are saved aggregate counts/metrics.

## 6. Full training reproduction on HPC (optional; separate from report regeneration)

See [docs/TRAINING.md](docs/TRAINING.md) for dataset layout, archived source, safe rerun instructions and cluster environment versions. Raw image collections, environment binaries, pretrained/learned weights and checkpoint directories are not distributed in this repository. They must be supplied from authorized storage. The lightweight commands above do not need them.

## 7. Cluster execution evidence

| Job | Task | State | Elapsed |
|---|---|---|---:|
| 21563 | Original CPU run, seed 42 (completed session) | COMPLETED | 05:19:50 |
| 23854 | Seed 43, 4 CPUs | COMPLETED | 07:36:02 |
| 23855 | Seed 44, 4 CPUs | COMPLETED | 07:18:50 |
| 23862 | Combined statistics, 1 CPU | COMPLETED | 00:00:06 |
| 23863 | Final graphs, 1 CPU | COMPLETED | 00:00:19 |

An earlier seed-42 CPU session (21538) timed out at 06:00:01. The completed-session elapsed time is not necessarily the total end-to-end training cost. The final seed-43/44 job times include the main run and baseline stages. No peak RAM, FLOPs or Raspberry Pi latency was measured. Archived latency device provenance is uncertain and is not claimed as a verified CPU benchmark.

## 8. References

Original paper and comparative literature are listed in [published_reference_values.csv](published_reference_values.csv). Results from differently defined multiclass benchmarks are contextual comparisons, not direct rankings. See the report for qualifications, limitations and discussion.

