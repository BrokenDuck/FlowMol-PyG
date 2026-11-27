"""PyG regression tests; no DGL checkout, network, or training dataset required.

Run ``python -m pytest -q`` from the repository root. CPU always runs; CUDA
cases run when a usable CUDA device is available. The checkpoint test skips if
the optional local pretrained checkpoint is absent or is a Git LFS pointer.
"""
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

from flowmol.data_processing.priors import centered_normal_prior_batched_graph, edge_prior
from flowmol.data_processing.utils import build_edge_idxs, get_batch_idxs, get_upper_edge_mask
from flowmol.models.ctmc_vector_field import CTMCVectorField
from flowmol.models.gvp import GVPConv
from flowmol.models.interpolant_scheduler import InterpolantScheduler
from flowmol.models.vector_field import EndpointVectorField


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return torch.device(request.param)


@pytest.fixture(autouse=True)
def reproducible_rng():
    # Keep these small-graph tests quick on machines with many CPU cores.
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    with torch.random.fork_rng():
        torch.manual_seed(2026)
        yield
    torch.set_num_threads(previous_threads)


def make_batch(device, masked=False, sizes=(3, 5)):
    graphs = []
    for n in sizes:
        graph = Data(edge_index=build_edge_idxs(n), num_nodes=n)
        for feat, classes in (("x", 3), ("a", 5), ("c", 6), ("e", 4)):
            count = n * (n - 1) // 2 if feat == "e" else n
            if feat == "x":
                target, prior = torch.randn(n, 3), torch.randn(n, 3)
                target -= target.mean(0)
                prior -= prior.mean(0)
                current = .4 * target + .6 * prior
            else:
                target = F.one_hot(torch.randint(classes, (count,)), classes).float()
                if masked:
                    prior = F.one_hot(torch.full((count,), classes), classes + 1).float()
                    current = prior.clone()
                else:
                    prior = torch.full_like(target, 1 / classes)
                    current = .4 * target + .6 * prior
                if feat == "e":
                    target, prior, current = [torch.cat([v, v]) for v in (target, prior, current)]
            for suffix, value in (("1_true", target), ("0", prior), ("t", current)):
                setattr(graph, f"{feat}_{suffix}", value)
        graphs.append(graph)
    return Batch.from_data_list(graphs).to(device)


def make_vector_field(device, masked=False, self_conditioning=False):
    cls = CTMCVectorField if masked else EndpointVectorField
    return cls(
        n_atom_types=5, n_charges=6, n_bond_types=4,
        canonical_feat_order=["x", "a", "c", "e"],
        interpolant_scheduler=InterpolantScheduler(
            canonical_feat_order=["x", "a", "c", "e"], schedule_type="linear"),
        n_hidden_scalars=32, n_hidden_edge_feats=16, n_vec_channels=8,
        n_molecule_updates=2, convs_per_update=1, n_message_gvps=2,
        n_update_gvps=2, n_cp_feats=2, rbf_dim=8, message_norm="sum",
        self_conditioning=self_conditioning,
        a_token_dim=8 if masked else 0,
        c_token_dim=8 if masked else 0,
        e_token_dim=8 if masked else 0,
    ).to(device)


def test_batch_indices_and_reverse_edges(device):
    batch = make_batch(device, sizes=(1, 2, 5))
    nodes, edges = get_batch_idxs(batch)
    upper = get_upper_edge_mask(batch)
    assert batch.num_nodes == 8
    assert batch.num_edges == 22
    torch.testing.assert_close(batch.ptr, torch.tensor([0, 1, 3, 8], device=device))
    torch.testing.assert_close(nodes, torch.tensor([0, 1, 1, 2, 2, 2, 2, 2], device=device))
    torch.testing.assert_close(edges, nodes[batch.edge_index[0]])
    assert torch.equal(edges, nodes[batch.edge_index[1]])  # No inter-molecule edges.
    assert upper.dtype == torch.bool
    assert upper.sum().item() == 11
    assert torch.equal(upper, batch.edge_index[0] < batch.edge_index[1])
    assert torch.equal(batch.edge_index[:, upper].flip(0), batch.edge_index[:, ~upper])


def test_centered_prior_is_centered_per_molecule(device):
    batch = make_batch(device)
    nodes, _ = get_batch_idxs(batch)
    prior = centered_normal_prior_batched_graph(batch.num_nodes, nodes)
    assert prior.device == nodes.device
    assert torch.isfinite(prior).all()
    for i in range(batch.num_graphs):
        torch.testing.assert_close(prior[nodes == i].mean(0), torch.zeros(3, device=device), atol=1e-6, rtol=0)


@pytest.mark.parametrize("aromatic", [False, True])
def test_ctmc_edge_prior_is_symmetric_and_masked(aromatic):
    # edge_prior constructs CPU tensors; callers move them to the graph device.
    batch = make_batch(torch.device("cpu"))
    upper = get_upper_edge_mask(batch)
    prior = edge_prior(upper, {"type": "ctmc", "kwargs": {}}, explicit_aromaticity=aromatic)
    assert prior.shape == (batch.num_edges, 6 if aromatic else 5)
    torch.testing.assert_close(prior[upper], prior[~upper])
    assert torch.equal(prior[:, -1], torch.ones(batch.num_edges))
    assert torch.count_nonzero(prior[:, :-1]) == 0


@pytest.mark.parametrize("normalization", ["sum", "mean", 10])
@pytest.mark.parametrize("attention", [False, True])
def test_gvp_equivariance_and_backward(device, normalization, attention):
    batch = make_batch(device)
    conv = GVPConv(
        scalar_size=16, vector_size=8, edge_feat_size=8,
        n_cp_feats=2, message_norm=normalization, attention=attention,
        n_heads=2, s_message_dim=8, v_message_dim=4, use_dst_feats=True,
    ).to(device)
    scalars = torch.randn(batch.num_nodes, 16, device=device, requires_grad=True)
    positions = batch.x_t.detach().clone().requires_grad_()
    vectors = torch.randn(batch.num_nodes, 8, 3, device=device, requires_grad=True)
    edge_features = torch.randn(batch.num_edges, 8, device=device, requires_grad=True)
    s, v = conv(batch.edge_index, scalars, positions, vectors, edge_feats=edge_features)
    # A proper rotation preserves scalars and rotates vector outputs.
    rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], device=device)
    sr, vr = conv(batch.edge_index, scalars, positions @ rotation, vectors @ rotation, edge_feats=edge_features)
    torch.testing.assert_close(sr, s, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(vr, v @ rotation, atol=2e-5, rtol=1e-4)
    loss = (s * torch.randn_like(s)).mean() + (v * torch.randn_like(v)).mean()
    loss.backward()
    for value in (scalars, positions, vectors, edge_features):
        assert value.grad is not None and torch.isfinite(value.grad).all()
    grads = [p.grad for p in conv.parameters() if p.requires_grad and p.numel()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(torch.count_nonzero(g) for g in grads)


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("self_conditioning", [False, True])
def test_vector_field_batch_independence(device, masked, self_conditioning):
    model = make_vector_field(device, masked, self_conditioning).eval()
    batch = make_batch(device, masked)
    snapshot = batch.clone()
    nodes, _ = get_batch_idxs(batch)
    times = torch.tensor([.2, .7], device=device)
    with torch.no_grad():
        outputs = model(batch, times, nodes, get_upper_edge_mask(batch), apply_softmax=True, remove_com=True)
        singles = []
        for i, graph in enumerate(batch.to_data_list()):
            single = Batch.from_data_list([graph])
            singles.append(model(single, times[i:i+1], single.batch, get_upper_edge_mask(single), apply_softmax=True, remove_com=True))
    for feat, width in (("x", 3), ("a", 5), ("c", 6), ("e", 4)):
        expected_rows = batch.num_edges // 2 if feat == "e" else batch.num_nodes
        assert outputs[feat].shape == (expected_rows, width)
        assert torch.isfinite(outputs[feat]).all()
        torch.testing.assert_close(outputs[feat], torch.cat([v[feat] for v in singles]), atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(getattr(batch, f"{feat}_t"), getattr(snapshot, f"{feat}_t"))
        if feat != "x":
            assert (outputs[feat] >= 0).all()
            torch.testing.assert_close(outputs[feat].sum(-1), torch.ones(expected_rows, device=device))
    for i in range(batch.num_graphs):
        torch.testing.assert_close(outputs["x"][nodes == i].mean(0), torch.zeros(3, device=device), atol=1e-6, rtol=0)


@pytest.mark.parametrize("masked", [False, True])
def test_conditional_path_endpoints(device, masked):
    model = make_vector_field(device, masked)
    batch = make_batch(device, masked)
    nodes, edges = get_batch_idxs(batch)
    upper = get_upper_edge_mask(batch)
    model.sample_conditional_path(batch, torch.tensor([0., 1.], device=device), nodes, edges, upper)
    for feat in "xace":
        index = edges if feat == "e" else nodes
        current = getattr(batch, f"{feat}_t")
        target = getattr(batch, f"{feat}_1_true")
        if masked and feat != "x":
            target = F.pad(target, (0, 1))
        torch.testing.assert_close(current[index == 0], getattr(batch, f"{feat}_0")[index == 0])
        torch.testing.assert_close(current[index == 1], target[index == 1])
    torch.testing.assert_close(batch.e_t[upper], batch.e_t[~upper])


def test_ctmc_optimizer_step(device):
    model = make_vector_field(device, masked=True, self_conditioning=True).train()
    batch = make_batch(device, masked=True)
    nodes, _ = get_batch_idxs(batch)
    upper = get_upper_edge_mask(batch)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    outputs = model(batch, torch.full((2,), .4, device=device), nodes, upper)
    loss = F.mse_loss(outputs["x"], batch.x_1_true)
    for feat in "ace":
        target = getattr(batch, f"{feat}_1_true")
        if feat == "e":
            target = target[upper]
        loss = loss + F.cross_entropy(outputs[feat], target.argmax(-1))
    assert torch.isfinite(loss)
    optimizer.zero_grad()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert any(not torch.equal(before[name], p) for name, p in model.named_parameters())


@pytest.mark.parametrize("sampler", ["campbell", "gat"])
def test_ctmc_sampling_and_trajectories(device, sampler):
    model = make_vector_field(device, masked=True, self_conditioning=True).eval()
    batch = make_batch(device, masked=True)
    nodes, _ = get_batch_idxs(batch)
    upper = get_upper_edge_mask(batch)
    with torch.no_grad():
        result, trajectories = model.integrate(batch, nodes, upper, n_timesteps=6, visualize=True, dfm_type=sampler)
    assert len(trajectories) == batch.num_graphs
    for feat in "xace":
        value = getattr(result, f"{feat}_1")
        assert torch.isfinite(value).all()
        if feat != "x":
            assert torch.all((value == 0) | (value == 1))
            assert torch.all(value.sum(-1) == 1)
        for i, n in enumerate((3, 5)):
            rows = n * (n - 1) if feat == "e" else n
            assert trajectories[i][feat].shape[:2] == (6, rows)
            assert trajectories[i][f"{feat}_1_pred"].shape[:2] == (5, rows)
    torch.testing.assert_close(result.e_1[upper], result.e_1[~upper])


def test_local_pretrained_checkpoint_loads_strictly():
    from flowmol.models.flowmol import FlowMol

    root = Path(__file__).resolve().parents[1]
    checkpoint = root / "src/flowmol/trained_models/flowmol3/checkpoints/last.ckpt"
    if not checkpoint.exists():
        pytest.skip("Optional pretrained checkpoint is not installed")
    with checkpoint.open("rb") as stream:
        if stream.read(42).startswith(b"version https://git-lfs.github.com/spec/"):
            pytest.skip("Fetch the Git LFS checkpoint to run compatibility validation")
    stats = root / "data/geom_full_kekulized"
    # Explicit paths isolate weight compatibility from the known cwd fallback bug.
    model = FlowMol.load_from_checkpoint(
        checkpoint, map_location="cpu", weights_only=False, strict=True,
        marginal_dists_file=stats / "train_data_marginal_dists.pt",
        n_atoms_hist_file=stats / "train_data_n_atoms_histogram.pt",
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    assert model.state_dict().keys() == state.keys()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, state[name], atol=0, rtol=0)
