# AI×NR-Pathfinder

**Constraint-aware neural corrections for numerical-relativity data**

AI×NR-Pathfinder learns small, structured corrections to existing numerical-relativity states. Rather than treating the evolved variables as independent data channels, it takes account of their algebraic relations and evaluates the Hamiltonian and momentum constraints on the corrected fields.

The code is built around PyTorch and GRChombo HDF5 data. It is intended as a correction and diagnostic tool, **not** as a replacement for a numerical-relativity evolution code or an elliptic initial-data solver.

## Method

The current pipeline combines:

- **Restricted residual corrections:** a 3D convolutional network proposes changes to a selected subset of evolved variables, leaving the others unchanged at the learned-update stage.
- **Algebraic restoration:** the conformal metric is projected to unit determinant and the conformal trace-free extrinsic curvature is made trace-free.
- **Constraint-aware training:** data fidelity is balanced against relative and absolute Hamiltonian and momentum constraint residuals.
- **Neighbour-supported derivatives:** neighbouring patches provide ghost cells for fourth-order finite-difference constraint evaluation.
- **Export and independent diagnostics:** corrected fields can be written back to a copy of a GRChombo HDF5 checkpoint and assessed on the reconstructed state.

For the supplied boson-star V3 configuration, the full state has **29 channels**. The network sees **18 selected input channels** and predicts corrections to **13 channels**. This is a configuration choice, not a fixed requirement of the framework.

## Results and scope

In our binary mini-boson-star initial-data experiments:

- An instance-adapted model reduced four independently recomputed Hamiltonian and momentum constraint diagnostics by **82.1–93.0%**.
- A single population-trained model reduced all four diagnostics for **16 previously unseen configurations**, without configuration-specific fine-tuning.
- Short-time evolution tests and a Noether-charge diagnostic provided additional checks on the corrected states.

These findings concern the tested configurations and evolution interval. The released V3 workflow operates at fixed resolution; **full multi-level adaptive mesh refinement (AMR) integration and production-scale merger validation remain future work**.

For the formulation, numerical tests and limitations, see the accompanying manuscript, *Learning Physically Structured Corrections for Numerical Relativity*.

## Repository layout

```text
NumRelSR/
  models/                     # 3D networks, attention modules and model I/O
  losses/                     # data, relative and absolute constraint losses
  train/                      # training, validation, checkpoints and logging
  utils/                      # HDF5, channels, constraints and visualisation

gr_core/GeneralRelativity_IC/ # tensor algebra and finite-difference GR routines
configs/                      # additional and historical configurations
factor_0_optimized_all.yaml   # V3 boson-star training configuration
factor_0.yaml                 # alternative training configuration
apply_model_to_hdf5_native_valstyle.py
                               # single-checkpoint HDF5 correction/diagnostics
run_3gpu.sh                   # example three-GPU torchrun launcher
jobscript.pbs                 # site-specific scheduler example (not for Tursa)
```

## Requirements

- Linux and **Python 3.10** are recommended for the current research code.
- **PyTorch** with a CUDA build suitable for the installed NVIDIA driver; **NCCL** is used for GPU distributed training.
- Python packages: `numpy`, `h5py`, `PyYAML`, `matplotlib`, `pandas`, `plotly`, `wandb`, `tensorboard` and `tqdm`.
- GRChombo-format HDF5 input data with the expected field ordering and level metadata.

The repository does not currently provide a pinned environment file. Install the PyTorch build appropriate to your system using the [official PyTorch instructions](https://pytorch.org/get-started/locally/), then install the remaining Python dependencies, for example:

```bash
python -m pip install numpy h5py pyyaml matplotlib pandas plotly wandb tensorboard tqdm
```

`wandb` can be used in offline mode; training does not require a live W&B connection. `pyinterpx` is only needed for certain `factor > 1` paths, and `transformers` is an optional learning-rate-scheduler dependency. Neither is required for the supplied `factor: 1` baseline.

## Getting started

Clone the repository and work from its root:

```bash
git clone https://github.com/boxuange/AIxNR-Pathfinder_V3.git
cd AIxNR-Pathfinder_V3
```

### 1. Prepare the input data

The supplied example uses a GRChombo checkpoint named `ScalarField_000000.3d.hdf5`. Set the path in `factor_0_optimized_all.yaml` to a checkpoint available on your machine:

```yaml
filenamesX: "/path/to/ScalarField_000000.3d.hdf5"
variable_set: bosonstar
num_channels: 29
factor: 1
```

Check the other configuration entries, particularly the HDF5 level, spatial selection, channel mapping, precision, batch sizes and output run name. The paths in the example configurations refer to the original development environment and **must be changed** for a new installation. Input datasets and trained checkpoints are not included in this source archive.

### 2. Train

For one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 \
  torchrun --standalone --nnodes=1 --nproc_per_node=1 \
  -m NumRelSR.train.main factor_0_optimized_all.yaml
```

For four GPUs on a single node:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
  torchrun --standalone --nnodes=1 --nproc_per_node=4 \
  -m NumRelSR.train.main factor_0_optimized_all.yaml
```

The repository also includes `run_3gpu.sh`, an example launcher for three visible GPUs. Multi-GPU training uses PyTorch DistributedDataParallel with the NCCL backend. **Multi-GPU support does not imply linear speed-up**; batch sizing, communication and constraint evaluation should be benchmarked on each system.

The supplied V3 configuration requests double precision (`model_dtype: float64`) and 20,000 outer training steps. Adjust these settings, especially GPU memory-intensive batch sizes, to suit the available hardware. Submit GPU work through the relevant HPC scheduler rather than running long jobs on a login node. The included `jobscript.pbs` contains settings for a different site and must not be used unchanged on DiRAC Tursa.

### 3. Find the outputs

Training outputs are written under:

```text
models/<run_name>/
```

The supplied V3 configuration uses `run_name: v3_v2loss_18to13`. Outputs include model checkpoints, loss histories and constraint diagnostics. In particular:

- `model_best.pth`: model selected using the configured constraint-based validation score; intended for inference, **not** a full optimiser-resume checkpoint.
- `model_best_valloss.pth`: optional checkpoint selected by validation loss.
- `ham_mom_stats_train.csv` and `ham_mom_stats_val.csv`: constraint diagnostics.
- `final_inference_best/`: automatic best-model HDF5 export and diagnostics when `enable_final_best_inference: true` is enabled and the export succeeds.

### 4. Apply a trained model to HDF5

The script `apply_model_to_hdf5_native_valstyle.py` provides a separate single-file correction workflow. Before running it, edit the user configuration at the top of the script, in particular:

```python
MODEL_PTH = "/path/to/model_best.pth"
CONFIG_PATH = "/path/to/factor_0_optimized_all.yaml"
INPUT_HDF5 = "/path/to/ScalarField_000000.3d.hdf5"
LEVELS = [0]
DIAGNOSTICS_DIR = "./output_sr_diagnostics_single"
```

Then run:

```bash
python apply_model_to_hdf5_native_valstyle.py
```

The script supports `exact_valloop_write`, `boxwise` and `full_volume` inference paths. The default is `exact_valloop_write`, which is designed to match the native validation-loop workflow; review its settings and accompanying diagnostic inputs before using it on unrelated checkpoints. With the default output settings, the source HDF5 is copied and the repaired result is written to the diagnostics directory. **Keep an untouched copy of every original checkpoint.**

## Current development

The next stage is to improve GPU efficiency and extend the correction method beyond fixed-resolution data, including multi-resolution training, refinement-interface handling and compatibility with GRChombo's AMR hierarchy. These are **development objectives**, not features claimed to be complete in V3.

## Citation

If you use this code or its results, please cite:

Bo-Xuan Ge, Ming-Zhang Hu, He Wang and Yi-Bo Yang, *Learning Physically Structured Corrections for Numerical Relativity*.

Publication identifiers and a BibTeX entry will be added when available.

## Licence

**No software licence is included in this V3 archive.** Please check the repository's licensing terms before reuse or redistribution. A `LICENSE` file should be added before public release if external use is intended.
