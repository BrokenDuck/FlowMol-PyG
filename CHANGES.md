# DGL to PyTorch Geometric migration

This repository ports FlowMol3's graph handling from DGL to PyTorch Geometric
(PyG). The original model already uses PyTorch for its neural network; the main
change is the graph representation and the implementation of graph operations.
The GVP architecture, parameter names, and parameter shapes are preserved for the
tested FlowMol3 checkpoint.

## Graph representation and batching

DGL graphs become `torch_geometric.data.Data` objects, and `dgl.batch` becomes
`Batch.from_data_list`. Dataset loaders use `torch_geometric.loader.DataLoader`.

| DGL | PyG equivalent in this port |
| --- | --- |
| `g.ndata['x_t']`, `g.edata['e_t']` | `batch.x_t`, `batch.e_t` |
| `g.edges()` | Source and destination rows of `batch.edge_index` |
| `g.num_nodes()`, `g.num_edges()` | `batch.num_nodes`, `batch.num_edges` |
| `g.batch_size` | `batch.num_graphs` |
| Per-node graph membership | `batch.batch` |
| Per-graph node boundaries | `batch.ptr` |
| `g.device` | `batch.edge_index.device` |

`data_processing/dataset.py` now returns `Data` objects containing positions,
atom/charge features, bond features, ground-truth endpoints, and priors.
`data_processing/utils.py` derives node and edge batch indices from the PyG batch.

The edge ordering is deliberately unchanged: each molecule's upper-triangle
edges come first, followed by the reversed edges in the same order. Molecule
edge blocks are concatenated when batching. The upper-edge mask, symmetric bond
predictions, priors, and CTMC updates rely on this convention. Graphs are complete,
directed, and exclude self-loops; code deriving edge counts as `n * (n - 1)` is
not a general sparse-graph implementation.

## GVP message passing and readouts

In `models/gvp.py`, DGL edge callbacks and `update_all` are replaced with explicit
PyTorch indexing and scatter reductions:

- Gather source/destination node features with `edge_index`.
- Compute displacement vectors and radial distance features from node positions.
- Apply the existing GVP message network to the gathered edge features.
- Aggregate messages at destination nodes with `torch_scatter.scatter`, retaining
  sum/mean aggregation and numeric message normalization.
- Replace DGL's edge softmax with `torch_geometric.utils.softmax`, grouped by
  destination node for attention.

DGL graph-local temporary features become local tensors. Residual connections,
normalization, dropout, cross products, message compression/expansion, and the
trainable GVP layers retain their roles.

DGL mean node readouts become `global_mean_pool`. This is used for per-molecule
centering of position priors and predicted coordinates. Batch membership must be
used here: centering the entire batch would couple unrelated molecules.

## Vector fields, self-conditioning, and training

`models/vector_field.py`, `models/ctmc_vector_field.py`, and
`models/self_conditioning.py` accept PyG batches or edge-index tensors instead of
DGL graphs. Graph feature reads/writes use tensor attributes. Distance computation,
edge updates, and self-conditioning pass edge indices directly to their helpers.

The endpoint derivative helper is renamed from `vector_field` to
`compute_vector_field`; its mathematical expression is unchanged. Conditional
path sampling and CTMC integration use PyG node/edge batch indices while preserving
paired bond updates. Some intermediate categorical tensors are now explicitly
converted to floating point or allocated using the sampled tensor's dtype.

`models/flowmol.py` adapts training/validation batch sizes, device selection, loss
inputs, prior construction, and sampling to the new representation. The intended
flow-matching losses and optimizer behavior are unchanged. This is a graph-backend
migration, not a new model objective.

## Sampling and molecule conversion

Sampling creates one `Data` graph per molecule and batches them. Predicted tensors
are added during integration. Because attributes added after PyG batching do not
automatically receive unbatching slice metadata, the sampling code explicitly
splits them using `ptr` and complete-graph edge counts. Trajectory collection uses
the same node/edge boundaries.

`analysis/molecule_builder.py` accepts `Data`, uses tensor attributes and
`edge_index` to extract molecules, clones graphs with `Data.clone()`, and implements
fake-node filtering/reindexing explicitly in place of DGL node removal.

## Packaging and dependencies

The package lives under `src/flowmol`. The project declares PyG and its extensions
instead of DGL. Runtime comparisons still require DGL for the upstream reference,
but the pytest suite below does not import DGL or require an upstream checkout.

The validation environment created during the assessment is separate from the
project's declared Python 3.13 dependency set: it uses Python 3.11, PyTorch
2.7.1/CUDA 12.8, PyG 2.6.1, and torch-scatter 2.1.2. DGL 1.1.3 was built with CUDA
13.1 for reference GPU tests. See the
[environment setup script](tests/setup_environment.sh) to recreate that environment.

## Weight compatibility and known behavioral differences

The supplied pretrained FlowMol3 checkpoint loads with `strict=True`: all 475
state entries and 5,854,185 parameters match without conversion. Parameter order
and optimizer moment shapes also match. CPU and GPU comparisons support numerical
parity of the tested network and training objective, with accumulated CUDA
roundoff differences in iterative calculations. This does not certify every
pretrained variant or reproduce full GEOM training.

The assessment also found changes that are **not required by PyG** and remain
unfixed by this documentation/test update:

1. Molecule construction now calls `Chem.SanitizeMol` and returns `None` on
   exceptions. Upstream returns unsanitized molecules. This changes conversion
   behavior and can discard trajectory frames.
2. `filter_nodes` classifies attributes by their first dimension. With two nodes,
   it mistakes `edge_index` for a node feature and passes it twice to `Data`,
   causing a `TypeError`.
3. Some repository-root calculations retain the old directory-depth assumption.
   With the `src` layout, pretrained loading outside the repository can look under
   `src/data` instead of `data`. Explicit absolute statistics paths work around
   this when testing weight compatibility.

These issues were reproduced during the migration assessment. They should not
be mistaken for necessary graph-library implementation differences.

## Running the pytest suite

From the repository root, with the runtime dependencies and pytest installed:

```bash
python -m pytest -q
```

To use the assessment environment already created on this machine:

```bash
source tests/activate.sh
python -m pytest -q
```

The `[tool.pytest.ini_options]` section in `pyproject.toml` adds `src` to the import path and restricts discovery to `tests`, so
the root-level sampling CLI `test.py` is not collected as a test module.

`tests/test_pyg_migration.py` replaces the previous import-time smoke script with
collected pytest tests covering:

- Graph membership, complete-graph edge ordering, and reverse-edge pairing.
- Per-molecule centering and masked, symmetric edge priors.
- GVP rotation equivariance and finite input/parameter gradients across attention
  and aggregation options.
- Endpoint/CTMC predictions, self-conditioning, normalized probabilities, and
  batched-versus-individual inference consistency.
- Conditional-path endpoints and symmetric bond features.
- A finite CTMC optimizer update and Campbell/GAT sampling with trajectories.
- Strict loading of the local pretrained checkpoint, when present.

CPU cases always run; CUDA cases skip when CUDA is unavailable. The checkpoint
case skips if the checkpoint is absent or is only a Git LFS pointer. Tests use
small generated tensors, require no downloads or training corpus, and do not
replace the separate upstream numerical comparisons or full training evaluation.
Passing this suite does not imply the known conversion/path regressions are fixed.
