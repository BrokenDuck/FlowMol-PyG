# QM9 training with PyTorch Geometric

`configs/qm9_ctmc.yaml` adapts the [upstream FlowMol v2.0 QM9 recipe](https://github.com/Dunni3/FlowMol/blob/v2.0/configs/qm9_ctmc.yaml)
to this repository's current PyG model. It uses one GPU, fixed batches of 128,
1,000 epochs, and the original widths, eight molecule updates, loss weights,
and learning rate. This is a working QM9 configuration for the current port,
not a claim of numerical equivalence to the historical FlowMol2 implementation
or reproduction of its published generation metrics.

The upstream v2 loader ignored `max_num_edges`; this config sets it to `null`
to preserve fixed batches instead of activating the current GEOM adaptive sampler.
Validation uses the held-out validation split (the historical v2 loader incorrectly
used the training split). Logging is local W&B offline by default.

## Download and preprocess

From the repository root, using the installed environment:

```bash
mkdir -p data/qm9_raw
curl -fL https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/molnet_publish/qm9.zip -o data/qm9_raw/qm9.zip
unzip -o data/qm9_raw/qm9.zip -d data/qm9_raw
curl -fL https://ndownloader.figshare.com/files/3195404 -o data/qm9_raw/uncharacterized.txt
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python process_qm9.py --config configs/qm9_ctmc.yaml --n_cpus 1
```

Use one preprocessing worker: it is fast for these small molecules and avoids
multiprocessing tensor/file-descriptor pressure. The existing `--n_cpus` option
is retained, but eight workers failed on this host with a shared-tensor IPC error.

The script retains the original seeded split, excludes uncharacterized molecules,
and rejects molecules that fail featurization. With the installed RDKit version,
this produces 96,334 training and 19,775 validation molecules. Raw files including
the ZIP occupy about 295 MiB; all processed splits occupy about 94 MiB.
Generated data goes into `data/qm9_pyg`, leaving the bundled `data/qm9` statistics
untouched. Preprocessing and dataset loading agree on four kekulized bond classes
(or five when `mol_fm.explicit_aromaticity: true`). Failed molecules are also
removed from the saved SMILES lists.

## Train or benchmark

```bash
# Short benchmark: 10 warmup steps, 50 timed steps, validation, and one sampling check.
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python scripts/benchmark_qm9.py

# Full 1,000-epoch run.
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python train.py --config configs/qm9_ctmc.yaml --seed 2026
```

The benchmark writes `runs/qm9_benchmark.json`. It uses the actual PyG dataloader,
FP32 Lightning optimizer updates and gradient clipping, then times validation and
128 sampled molecules with 250 integration steps. Step timing includes data loading
and device transfer after warmup. No full training job is launched by the benchmark.
`--steps`, `--warmup`, `--batch-size`, and `--output` can override benchmark settings.

Sampling and validation occur approximately five times per epoch. QM9 sampling
reports validity, connectivity, and atom/molecule stability. Functional validity
and PoseBusters are disabled in this config: the current functional-validity code
compares against GEOM-specific reference statistics. Energy reference data is loaded
only if energy divergence is requested. These evaluation choices do not change the
training objective. Early-run validity scores alone do not demonstrate useful
molecule generation: disconnected atoms can still pass RDKit sanitization.

## RTX 5080 measurement (2026-11-30)

Hardware: RTX 5080 16 GB, Ryzen 9 9950X3D, approximately 30 GiB RAM available in WSL.
Software: PyTorch 2.12.1+cu130, FP32, no compilation or mixed precision.
The configured model has 6,754,175 parameters.

| Measurement | Result |
|---|---:|
| Training batch size | 128 |
| Training batches per epoch | 753 |
| Mean training step (50 measured, after 10 warmup) | 0.1259 s |
| Median training step | 0.1275 s |
| Peak allocated training tensor memory | 6.81 GiB |
| Peak reserved PyTorch training memory | 10.12 GiB |
| Validation check (7 batches of up to 256) | 0.79 s |
| Sampling and analysis (128 molecules, 250 steps) | 10.10 s |
| Estimated training only, per epoch | 94.81 s |
| Estimated epoch including validation and sampling | 149.27 s |
| Estimated 1,000 epochs | 41.46 hours |

A separate full epoch through `train.py` completed in **151.43 seconds** wall time,
including process startup, sanity validation, offline W&B logging, scheduled
validation/sampling, and checkpoint writes. It used the same recipe with only
`max_epochs: 1`, two sanity-validation batches, and progress/model-summary output
disabled. The first epoch has four sampling checks; later epochs average about five.
The final saved validation checkpoint (step 750 of 753 training batches) reloaded
successfully, with finite parameters and validation loss 1.0822. This confirms the
training path runs; one epoch does not establish convergence or generation quality.
The complete regression suite passed: **40 tests**, including CUDA cases.

The extrapolation is `753 × step_time + 5 × validation_time + 5 × sampling_time`
per epoch. It excludes preprocessing, checkpoint writes, and startup. Sampling
analysis cost and hardware load may change during training; budget roughly two
days (roughly 40–45 hours) rather than treating this short measurement as a runtime guarantee.

Regression coverage in `tests/test_qm9.py` exercises preprocessing, rejection/SMILES
alignment, fixed PyG batching, a finite optimizer update, sampling, and validity
analysis for both aromatic and kekulized features without an energy-reference file.

## Run the pretrained FlowMol2 Gaussian model

The upstream [QM9 Gaussian checkpoint](https://bits.csb.pitt.edu/files/FlowMol/trained_models_v02/qm9_gaussian/checkpoints/last.ckpt)
can now be sampled with the PyG backend. After the preprocessing above:

```bash
mkdir -p runs/pretrained/qm9_gaussian/checkpoints
curl -fL https://bits.csb.pitt.edu/files/FlowMol/trained_models_v02/qm9_gaussian/checkpoints/last.ckpt -o runs/pretrained/qm9_gaussian/checkpoints/last.ckpt
curl -fL https://bits.csb.pitt.edu/files/FlowMol/trained_models_v02/qm9_gaussian/config.yaml -o runs/pretrained/qm9_gaussian/config.yaml
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python scripts/sample_qm9_gaussian.py
```

The sampling script reads the original checkpoint hyperparameters, enables Gaussian
endpoint priors, preserves its **five bond classes (including aromatic bonds)**,
and reorders the scalar-embedding weight columns from `[atoms, time, charges]` to
this port's `[atoms, charges, time]`. All 612 state entries load strictly; no model
parameters are randomly substituted. The original file is left unchanged. The
checkpoint is an upstream pickle file, so use only a trusted checkpoint source.
This dedicated loader is needed; directly loading the original checkpoint into
`FlowMol` does not perform the input-order conversion.

The original bundled `data/qm9/train_data_n_atoms_histogram.pt` controls sampled
molecule sizes. Local `data/qm9_pyg` statistics allow initialization, but Gaussian
sampling does not use categorical marginals, and this script does not report
stability metrics based on the local kekulized valency table.

On the RTX 5080, seed 2026 and 250 integration timepoints produced 100 candidates
in **8.65 seconds**: **95 sanitized, connected molecules**. The checkpoint has
6,704,640 parameters and was saved at epoch 981, step 1,482,593. This is a small
PyG sampling check, not an independent numerical-parity comparison with DGL or a
reproduction of the paper's metrics.

Outputs are in `runs/qm9_gaussian_samples/`:

- `molecules.sdf`: 95 valid molecules with 3D coordinates and original sample indices.
- `molecules.tsv`: validity, connectivity, and SMILES for all 100 candidates.
- `raw_samples.pt`: tensors for all 100 candidates, including rejected molecules.
- `report.json`: timings, counts, checkpoint SHA-256, and conversion details.

Use `--n-mols`, `--timesteps`, `--seed`, and `--output-dir` to change the sampling run.
The original checkpoint SHA-256 for this run is
`3242431f88a34df562f625d85ff06f51fb9fd30ba15f1bb0f6f367f5e236ad25`.
