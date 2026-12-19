# Full training reproduction notes

## Archived experiment
- Seed 42: `tomato_full_cpu.py`; original run name `full_replication_100epochs_cpu`.
- Seeds 43 and 44: `seed_extension/train_seed43.py` and `seed_extension/train_seed44.py`; original run names `seed43` and `seed44`. The two scripts differ only in training seed and run ID.
- All three: 224 × 224 input, batch 32, fixed dataset/split selection seed 42, 100 CNN epochs, 10 MobileNet baseline epochs. The original manifest (a8970beb902978cb) and label definitions (0 early blight, 1 healthy) are preserved in the CSVs.
- The full experiment used TensorFlow 2.10.1 with Python 3.8.20, pandas 1.5.3, scikit-learn 1.1.3, joblib 1.3.2. The original cluster environment also includes NumPy, Matplotlib, Pillow, IPython and SHAP. The lightweight report environment is separate.

## Inputs
The original scripts hard-code the authorized NUST HPC paths. Adapt **copies** of the scripts for a new machine:
- DATA: extracted PlantVillage binary subset folder containing `Tomato_Early_blight/` and `Tomato_healthy/` with original filenames/pixels. Use the manifest to confirm exact image identities and split.
- ARCHIVE: the original external ZIP, used only for the full seed-42 experiments. Its image-level records and overlap screening flags are provided, but the image archive is not.
- ROOT: an **isolated** new results folder. Never point a new run to the old output/checkpoint directory.
- ImageNet pretrained weights as required by TensorFlow. Exact learned checkpoints were not included in the supplied repository.

To reproduce from scratch, use the original Python environment and datasets, copy the scripts into a new workspace, change the DATA, ARCHIVE, ROOT and run IDs in those copies, and check the configured paths and experiment flags. The extension scripts expect a copy of the original seed-42 manifest at `ROOT/full_replication_100epochs_cpu/outputs/tables/dataset_manifest.csv`. This source can be copied from `seed42_outputs/tables/dataset_manifest.csv`. Do not reuse a seed-42 learned checkpoint for seeds 43/44.

Run only on a scheduler-authorized compute allocation. Within the allocated CPU job the script invocation is:

```bash
export CUDA_VISIBLE_DEVICES=""
export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export TF_NUM_INTRAOP_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export TF_NUM_INTEROP_THREADS=2
/path/to/tomato_env/bin/python -u /path/to/isolated/tomato_full_cpu.py
# In separate authorized jobs with their own isolated run directories:
/path/to/tomato_env/bin/python -u /path/to/isolated/train_seed43.py
/path/to/tomato_env/bin/python -u /path/to/isolated/train_seed44.py
```

The original SLURM job script `seed_extension/run_seed_cpu.sh` and original graph/statistics scripts are included with updated run paths. Adapt the SLURM script's working directory, authorized allocation and Python path before use. They were written for the cluster layout, not the portable ZIP layout. Run the portable verification from the repository root, not the cluster script on your login node.

## Verification boundary
The archive contains genuine exported metrics, predictions, training curves and selected analysis figures. Report regeneration was tested independently using those files. A full retraining run was not performed during packaging; exact training results can vary with hardware, library version and nondeterministic operations.

The seed-42 script contains old Colab comments and configuration metadata inconsistencies concerning normalization/cropping and latency device provenance. The archived configuration, saved outputs and completion logs are treated as the evidence; no new timing or dataset access is asserted. The training logic is preserved, and the limitations are in the report.
