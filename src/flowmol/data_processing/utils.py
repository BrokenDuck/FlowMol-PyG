import torch
from torch_geometric.data import Batch

def build_edge_idxs(n_atoms: int):
    """Builds an array of edge indices for a molecule with n_atoms.

    The edge indicies are constructed such that the upper-triangle of the adjacency matrix is traversed before the lower triangle.
    Much of our infrastructure relies on this particular ordering of edge indicies within our graph objects.
    """
    # get upper triangle of adjacency matrix
    upper_edge_idxs = torch.triu_indices(n_atoms, n_atoms, offset=1)

    # get lower triangle edges by swapping source and destination of upper_edge_idxs
    lower_edge_idxs = torch.stack((upper_edge_idxs[1], upper_edge_idxs[0]))

    edges = torch.cat((upper_edge_idxs, lower_edge_idxs), dim=1)
    return edges

def get_upper_edge_mask(batch: Batch):
        """Returns a boolean mask for the edges that lie in the upper triangle of the adjacency matrix for each molecule in the batch."""
        # this algorithm assumes that the edges are ordered such that the upper triangle edges come first, followed by the lower triangle edges for each graph in the batch
        # and then those graph-wise edges are concatenated together
        device = batch.edge_index.device
        nodes_per_graph = batch.ptr[1:] - batch.ptr[:-1]
        edges_per_mol = nodes_per_graph * (nodes_per_graph - 1)
        ul_pattern = torch.tensor([1, 0], device=device).repeat(batch.num_graphs)
        n_edges_pattern = (edges_per_mol // 2).repeat_interleave(2)
        upper_edge_mask = ul_pattern.repeat_interleave(n_edges_pattern).bool()
        return upper_edge_mask

def get_node_batch_idxs(batch: Batch):
    """Returns a tensor of integers indicating which molecule each node belongs to."""
    return batch.batch

def get_edge_batch_idxs(batch: Batch):
    """Returns a tensor of integers indicating which molecule each edge belongs to."""
    return batch.batch[batch.edge_index[0]]

def get_batch_idxs(batch: Batch):
    """Returns two tensors of integers indicating which molecule each node and edge belongs to."""
    node_batch_idx = get_node_batch_idxs(batch)
    edge_batch_idx = get_edge_batch_idxs(batch)
    return node_batch_idx, edge_batch_idx
