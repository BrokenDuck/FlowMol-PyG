"""Smoke test for the DGL-to-PyG migration."""
import torch
from torch_geometric.data import Data, Batch

print("=== Test 1: data_processing/utils ===")
from flowmol.data_processing.utils import build_edge_idxs, get_upper_edge_mask, get_batch_idxs

# Build two small fully-connected graphs (3 and 4 atoms)
edge_idxs_3 = build_edge_idxs(3)
edge_idxs_4 = build_edge_idxs(4)
d3 = Data(edge_index=edge_idxs_3, num_nodes=3)
d4 = Data(edge_index=edge_idxs_4, num_nodes=4)
batch = Batch.from_data_list([d3, d4])

ue_mask = get_upper_edge_mask(batch)
node_batch_idx, edge_batch_idx = get_batch_idxs(batch)

assert batch.num_graphs == 2
assert batch.num_nodes == 7  # 3 + 4
assert batch.num_edges == 3*2 + 4*3  # 6 + 12 = 18
assert ue_mask.shape[0] == 18
assert ue_mask.sum() == 3 + 6  # upper-tri edges: C(3,2)=3 + C(4,2)=6
assert node_batch_idx.shape[0] == 7
print(f"  edges: {batch.num_edges}, upper_edge_mask sum: {ue_mask.sum().item()}, OK")


print("=== Test 2: data_processing/priors ===")
from flowmol.data_processing.priors import centered_normal_prior_batched_graph, ctmc_masked_prior, edge_prior

prior = centered_normal_prior_batched_graph(7, node_batch_idx)
assert prior.shape == (7, 3)
# COM should be near zero for each graph
com_g0 = prior[node_batch_idx == 0].mean(0)
com_g1 = prior[node_batch_idx == 1].mean(0)
assert com_g0.abs().max() < 1e-5, f"COM not zeroed: {com_g0}"
assert com_g1.abs().max() < 1e-5, f"COM not zeroed: {com_g1}"
print(f"  centered_normal_prior OK, COMs near zero")

# edge prior
upper_edge_mask_3 = torch.zeros(6, dtype=torch.bool); upper_edge_mask_3[:3] = True
e0 = edge_prior(upper_edge_mask_3, {'type': 'ctmc', 'kwargs': {}}, explicit_aromaticity=False)
assert e0.shape == (6, 5)  # CTMC adds mask token: 4 bond types + 1 mask = 5
print(f"  edge_prior shape: {e0.shape}, OK")


print("=== Test 3: models/gvp — GVPConv forward ===")
from flowmol.models.gvp import GVPConv

n_nodes = 7
n_edges = 18
scalar_size = 32
vec_size = 8
edge_feat_size = 16

conv = GVPConv(
    scalar_size=scalar_size,
    vector_size=vec_size,
    edge_feat_size=edge_feat_size,
    n_message_gvps=2,
    n_update_gvps=2,
    message_norm=10,
    rbf_dim=8,
)

scalar_feats = torch.randn(n_nodes, scalar_size)
coord_feats = torch.randn(n_nodes, 3)
vec_feats = torch.randn(n_nodes, vec_size, 3)
edge_feats = torch.randn(n_edges, edge_feat_size)

s_out, v_out = conv(batch.edge_index, scalar_feats, coord_feats, vec_feats, edge_feats=edge_feats)
assert s_out.shape == (n_nodes, scalar_size)
assert v_out.shape == (n_nodes, vec_size, 3)
print(f"  GVPConv output shapes: s={s_out.shape}, v={v_out.shape}, OK")


print("=== Test 4: EndpointVectorField forward ===")
from flowmol.models.vector_field import EndpointVectorField
from flowmol.models.interpolant_scheduler import InterpolantScheduler

sched = InterpolantScheduler(
    canonical_feat_order=['x', 'a', 'c', 'e'],
    schedule_type='linear',
)
n_atom_types = 5
n_charges = 6
n_bond_types = 4
n_hidden = 32
n_vec = 8

vf = EndpointVectorField(
    n_atom_types=n_atom_types,
    canonical_feat_order=['x', 'a', 'c', 'e'],
    interpolant_scheduler=sched,
    n_charges=n_charges,
    n_bond_types=n_bond_types,
    n_hidden_scalars=n_hidden,
    n_hidden_edge_feats=n_hidden,
    n_vec_channels=n_vec,
    n_molecule_updates=1,
    convs_per_update=2,
    n_message_gvps=2,
    n_update_gvps=2,
    n_expansion_gvps=2,
    rbf_dim=8,
    message_norm=10,
)

# Build a batch with the needed attributes
n_nodes = 7
n_edges = 18

# EndpointVectorField with has_mask=False: no extra mask dimension
batch2 = Batch.from_data_list([d3, d4])
batch2.a_t = torch.randn(n_nodes, n_atom_types)
batch2.c_t = torch.randn(n_nodes, n_charges)
batch2.x_t = torch.randn(n_nodes, 3)
batch2.e_t = torch.randn(n_edges, n_bond_types)

node_batch_idx2, edge_batch_idx2 = get_batch_idxs(batch2)
ue_mask2 = get_upper_edge_mask(batch2)
t = torch.rand(2)

dst = vf(batch2, t, node_batch_idx=node_batch_idx2, upper_edge_mask=ue_mask2, apply_softmax=True, remove_com=True)
assert dst['x'].shape == (n_nodes, 3)
assert dst['a'].shape == (n_nodes, n_atom_types)
assert dst['c'].shape == (n_nodes, n_charges)
assert dst['e'].shape == (ue_mask2.sum().item(), n_bond_types)
print(f"  EndpointVectorField output shapes: x={dst['x'].shape}, a={dst['a'].shape}, e={dst['e'].shape}, OK")


print("=== Test 5: sample_conditional_path ===")
batch3 = Batch.from_data_list([d3, d4])
batch3.x_1_true = torch.randn(n_nodes, 3)
batch3.a_1_true = torch.randn(n_nodes, n_atom_types + 1)
batch3.c_1_true = torch.randn(n_nodes, n_charges + 1)
batch3.e_1_true = torch.randn(n_edges, n_bond_types + 1)
batch3.x_0 = torch.randn(n_nodes, 3)
batch3.a_0 = torch.randn(n_nodes, n_atom_types + 1)
batch3.c_0 = torch.randn(n_nodes, n_charges + 1)
batch3.e_0 = torch.randn(n_edges, n_bond_types + 1)

node_batch_idx3, edge_batch_idx3 = get_batch_idxs(batch3)
ue_mask3 = get_upper_edge_mask(batch3)
t3 = torch.rand(2)

batch3 = vf.sample_conditional_path(batch3, t3, node_batch_idx3, edge_batch_idx3, ue_mask3)
assert hasattr(batch3, 'x_t')
assert batch3.x_t.shape == (n_nodes, 3)
assert batch3.e_t.shape == (n_edges, n_bond_types + 1)
print(f"  sample_conditional_path OK: x_t={batch3.x_t.shape}, e_t={batch3.e_t.shape}")


print("\n=== All tests passed! ===")
