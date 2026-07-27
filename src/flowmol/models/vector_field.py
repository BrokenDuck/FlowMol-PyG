import torch
import torch.nn as nn
from typing import Union, Callable
from torch_geometric.data import Batch
from torch_geometric.nn import global_mean_pool

from flowmol.models.gvp import GVPConv, GVP, _norm_no_nan
from flowmol.models.interpolant_scheduler import InterpolantScheduler
from flowmol.models.self_conditioning import SelfConditioningResidualLayer
from flowmol.utils.dirflow import DirichletConditionalFlow, simplex_proj
from flowmol.utils.embedding import get_time_embedding, _rbf

class EndpointVectorField(nn.Module):

    def __init__(self, n_atom_types: int,
                    canonical_feat_order: list,
                    interpolant_scheduler: InterpolantScheduler,
                    n_charges: int = 6,
                    n_bond_types: int = 4,
                    n_vec_channels: int = 16,
                    n_cp_feats: int = 0,
                    n_hidden_scalars: int = 64,
                    n_hidden_edge_feats: int = 64,
                    n_recycles: int = 1,
                    n_molecule_updates: int = 2,
                    convs_per_update: int = 2,
                    n_message_gvps: int = 3,
                    n_update_gvps: int = 3,
                    n_expansion_gvps: int = 3,
                    separate_mol_updaters: bool = False,
                    message_norm: Union[float, str] = 100,
                    update_edge_w_distance: bool = False,
                    rbf_dmax = 20,
                    rbf_dim = 16,
                    exclude_charges: bool = False,
                    continuous_inv_temp_schedule = None,
                    continuous_inv_temp_max: float = 10.0,
                    time_embedding_dim: int = 1,
                    a_token_dim: int = 0,
                    c_token_dim: int = 0,
                    e_token_dim: int = 0,
                    attention: bool = False,
                    n_heads: int = 1,
                    s_message_dim: int = None,
                    v_message_dim: int = None,
                    dropout: float = 0.0,
                    has_mask: bool = False,
                    self_conditioning: bool = False,
                    use_dst_feats: bool = False,
                    dst_feat_msg_reduction_factor: float = 4,
                    scprop: float = 0.5,
                    **kwargs
    ):
        super().__init__()

        self.n_atom_types = n_atom_types
        self.n_charges = n_charges
        self.n_bond_types = n_bond_types
        self.n_hidden_scalars = n_hidden_scalars
        self.n_hidden_edge_feats = n_hidden_edge_feats
        self.n_vec_channels = n_vec_channels
        self.message_norm = message_norm
        self.n_recycles = n_recycles
        self.separate_mol_updaters: bool = separate_mol_updaters
        self.exclude_charges = exclude_charges
        self.interpolant_scheduler = interpolant_scheduler
        self.canonical_feat_order = canonical_feat_order
        self.time_embedding_dim = time_embedding_dim
        self.self_conditioning = self_conditioning
        self.has_mask = has_mask
        self.scprop = scprop

        if self.exclude_charges:
            raise ValueError("exclude_charges is deprecated")

        self.convs_per_update = convs_per_update
        self.n_molecule_updates = n_molecule_updates

        self.rbf_dmax = rbf_dmax
        self.rbf_dim = rbf_dim

        assert n_vec_channels >= 3, 'n_vec_channels must be >= 3'

        self.continuous_inv_temp_schedule = continuous_inv_temp_schedule
        self.continouts_inv_temp_max = continuous_inv_temp_max
        self.continuous_inv_temp_func = self.build_continuous_inv_temp_func(self.continuous_inv_temp_schedule, self.continouts_inv_temp_max)

        self.n_cat_feats = {
            'a': n_atom_types,
            'c': n_charges,
            'e': n_bond_types
        }

        n_mask_feats = int(has_mask)

        self.token_dims = {
            'a': a_token_dim,
            'c': c_token_dim,
            'e': e_token_dim
        }
        self.token_embeddings = nn.ModuleDict()
        for feat, token_dim in self.token_dims.items():
            if token_dim == 0:
                self.token_embeddings[feat] = None
            else:
                self.token_embeddings[feat] = nn.Embedding(self.n_cat_feats[feat] + n_mask_feats, token_dim)

        # fix 0 token dims to the number of categories
        for modality, token_dim in self.token_dims.items():
            if token_dim == 0:
                self.token_dims[modality] = self.n_cat_feats[modality] + n_mask_feats


        self.scalar_embedding = nn.Sequential(
            nn.Linear(self.token_dims['a'] + self.token_dims['c'] + self.time_embedding_dim, n_hidden_scalars),
            nn.SiLU(),
            nn.Linear(n_hidden_scalars, n_hidden_scalars),
            nn.SiLU(),
            nn.LayerNorm(n_hidden_scalars)
        )

        self.edge_embedding = nn.Sequential(
            nn.Linear(self.token_dims['e'], n_hidden_edge_feats),
            nn.SiLU(),
            nn.Linear(n_hidden_edge_feats, n_hidden_edge_feats),
            nn.SiLU(),
            nn.LayerNorm(n_hidden_edge_feats)
        )

        self.conv_layers = []
        for conv_idx in range(convs_per_update*n_molecule_updates):
            self.conv_layers.append(GVPConv(
                scalar_size=n_hidden_scalars,
                vector_size=n_vec_channels,
                n_cp_feats=n_cp_feats,
                edge_feat_size=n_hidden_edge_feats,
                n_message_gvps=n_message_gvps,
                n_update_gvps=n_update_gvps,
                n_expansion_gvps=n_expansion_gvps,
                message_norm=message_norm,
                rbf_dmax=rbf_dmax,
                rbf_dim=rbf_dim,
                attention=attention,
                n_heads=n_heads,
                s_message_dim=s_message_dim,
                v_message_dim=v_message_dim,
                dropout=dropout,
                use_dst_feats=use_dst_feats,
                dst_feat_msg_reduction_factor=dst_feat_msg_reduction_factor
            )
            )
        self.conv_layers = nn.ModuleList(self.conv_layers)

        # create molecule update layers
        self.node_position_updaters = nn.ModuleList([])
        self.edge_updaters = nn.ModuleList([])
        if self.separate_mol_updaters:
            n_updaters = n_molecule_updates
        else:
            n_updaters = 1
        for _ in range(n_updaters):
            self.node_position_updaters.append(NodePositionUpdate(n_hidden_scalars, n_vec_channels, n_gvps=3, n_cp_feats=n_cp_feats))
            self.edge_updaters.append(EdgeUpdate(n_hidden_scalars, n_hidden_edge_feats, update_edge_w_distance=update_edge_w_distance, rbf_dim=rbf_dim))


        self.node_output_head = nn.Sequential(
            nn.Linear(n_hidden_scalars, n_hidden_scalars),
            nn.SiLU(),
            nn.Linear(n_hidden_scalars, n_atom_types + n_charges)
        )

        self.to_edge_logits = nn.Sequential(
            nn.Linear(n_hidden_edge_feats, n_hidden_edge_feats),
            nn.SiLU(),
            nn.Linear(n_hidden_edge_feats, n_bond_types)
        )

        if self.self_conditioning:
            self.self_conditioning_residual_layer = SelfConditioningResidualLayer(
                n_atom_types=n_atom_types,
                n_charges=n_charges,
                n_bond_types=n_bond_types,
                node_embedding_dim=n_hidden_scalars,
                edge_embedding_dim=n_hidden_edge_feats,
                rbf_dim=rbf_dim,
                rbf_dmax=rbf_dmax
            )

    def build_continuous_inv_temp_func(self, schedule, max_inv_temp=None):

        if schedule is None:
            inv_temp_func = lambda t: 1.0
        elif schedule == 'linear':
            inv_temp_func = lambda t: max_inv_temp*(1 - t)
        elif callable(schedule):
            inv_temp_func = schedule
        else:
            raise ValueError(f'Invalid continuous_inv_temp_schedule: {schedule}')
        return inv_temp_func


    def forward(self,
                batch: Batch,
                t: torch.Tensor,
                node_batch_idx: torch.Tensor,
                upper_edge_mask: torch.Tensor,
                apply_softmax=False,
                remove_com=False,
                prev_dst_dict=None):
        """Predict x_1 (trajectory destination) given x_t, and, optionally, previous destination features."""
        device = batch.edge_index.device
        edge_index = batch.edge_index

        # gather node and edge features for input to convolutions

        # atom and charge type embeddings to be used as node scalar features
        node_scalar_features = []
        if self.token_embeddings['a'] is None:
            node_scalar_features.append(batch.a_t)
            node_scalar_features.append(batch.c_t)
        else:
            node_scalar_features.append(self.token_embeddings['a'](batch.a_t.argmax(dim=-1)))
            node_scalar_features.append(self.token_embeddings['c'](batch.c_t.argmax(dim=-1)))

        # include time embeddings in the node scalar features
        if self.time_embedding_dim == 1:
            node_scalar_features.append(t[node_batch_idx].unsqueeze(-1))
        else:
            t_emb = get_time_embedding(t, embedding_dim=self.time_embedding_dim)
            t_emb = t_emb[node_batch_idx]
            node_scalar_features.append(t_emb)

        node_scalar_features = torch.cat(node_scalar_features, dim=-1)
        node_scalar_features = self.scalar_embedding(node_scalar_features)

        node_positions = batch.x_t

        num_nodes = node_scalar_features.shape[0]

        # initialize the vector features for every node to be zeros
        node_vec_features = torch.zeros((num_nodes, self.n_vec_channels, 3), device=device)

        # embed edge features
        if self.token_embeddings['e'] is None:
            edge_features = batch.e_t
        else:
            edge_features = self.token_embeddings['e'](batch.e_t.argmax(dim=-1))
        edge_features = self.edge_embedding(edge_features)

        # self-conditioning logic
        if self.self_conditioning and prev_dst_dict is None:

            train_self_condition = self.training and (torch.rand(1) > self.scprop).item()
            inference_first_step = not self.training and (t == 0).all().item()

            if train_self_condition or inference_first_step:
                with torch.no_grad():
                    prev_dst_dict = self.denoise_graph(
                        edge_index,
                        node_scalar_features.clone(),
                        node_vec_features.clone(),
                        node_positions.clone(),
                        edge_features.clone(),
                        node_batch_idx, upper_edge_mask, apply_softmax=True, remove_com=False)

        if self.self_conditioning and prev_dst_dict is not None:
            node_scalar_features, node_positions, node_vec_features, edge_features = self.self_conditioning_residual_layer(
                edge_index, node_scalar_features, node_positions, node_vec_features, edge_features,
                prev_dst_dict, node_batch_idx, upper_edge_mask
            )

        # now, pass through denoising graph
        dst_dict = self.denoise_graph(edge_index, node_scalar_features, node_vec_features, node_positions, edge_features, node_batch_idx, upper_edge_mask, apply_softmax, remove_com)
        return dst_dict


    def denoise_graph(self, edge_index: torch.Tensor,
                      node_scalar_features: torch.Tensor,
                      node_vec_features: torch.Tensor,
                      node_positions: torch.Tensor,
                      edge_features: torch.Tensor,
                      node_batch_idx: torch.Tensor,
                      upper_edge_mask: torch.Tensor,
                      apply_softmax: bool = False,
                      remove_com: bool = False):

        x_diff, d = self.precompute_distances(edge_index, node_positions)
        for recycle_idx in range(self.n_recycles):
            for conv_idx, conv in enumerate(self.conv_layers):

                # perform a single convolution which updates node scalar and vector features (but not positions)
                node_scalar_features, node_vec_features = conv(
                        edge_index,
                        scalar_feats=node_scalar_features,
                        coord_feats=node_positions,
                        vec_feats=node_vec_features,
                        edge_feats=edge_features,
                        x_diff=x_diff,
                        d=d
                )

                # every convs_per_update convolutions, update the node positions and edge features
                if conv_idx != 0 and (conv_idx + 1) % self.convs_per_update == 0:

                    if self.separate_mol_updaters:
                        updater_idx = conv_idx // self.convs_per_update
                    else:
                        updater_idx = 0

                    node_positions = self.node_position_updaters[updater_idx](node_scalar_features, node_positions, node_vec_features)

                    x_diff, d = self.precompute_distances(edge_index, node_positions)

                    edge_features = self.edge_updaters[updater_idx](edge_index, node_scalar_features, edge_features, d=d)


        # predict final charges and atom type logits
        node_scalar_features = self.node_output_head(node_scalar_features)
        atom_type_logits = node_scalar_features[:, :self.n_atom_types]
        if not self.exclude_charges:
            atom_charge_logits = node_scalar_features[:, self.n_atom_types:]

        # predict the final edge logits
        ue_feats = edge_features[upper_edge_mask]
        le_feats = edge_features[~upper_edge_mask]
        edge_logits = self.to_edge_logits(ue_feats + le_feats)

        # project node positions back into zero-COM subspace
        if remove_com:
            com = global_mean_pool(node_positions, node_batch_idx)
            node_positions = node_positions - com[node_batch_idx]

        # build a dictionary of predicted features
        dst_dict = {
            'x': node_positions,
            'a': atom_type_logits,
            'e': edge_logits
        }
        if not self.exclude_charges:
            dst_dict['c'] = atom_charge_logits

        # apply softmax to categorical features, if requested
        if apply_softmax:
            for feat in dst_dict.keys():
                if feat in ['a', 'c', 'e']:
                    dst_dict[feat] = torch.softmax(dst_dict[feat], dim=-1)

        return dst_dict

    def precompute_distances(self, edge_index: torch.Tensor, node_positions: torch.Tensor):
        """Precompute the pairwise distances between all nodes in the graph."""
        src, dst = edge_index
        x_diff_raw = node_positions[src] - node_positions[dst]
        dij = _norm_no_nan(x_diff_raw, keepdims=True) + 1e-8
        x_diff = x_diff_raw / dij
        d = _rbf(dij.squeeze(1), D_max=self.rbf_dmax, D_count=self.rbf_dim)
        return x_diff, d

    def integrate(self, batch: Batch,
        node_batch_idx: torch.Tensor,
        upper_edge_mask: torch.Tensor,
        n_timesteps: int,
        visualize=False, **kwargs):
        """Integrate the trajectories of molecules along the vector field."""

        device = batch.edge_index.device

        # get the timepoint for integration
        t = torch.linspace(0, 1, n_timesteps, device=device)

        # get the corresponding alpha values for each timepoint
        alpha_t = self.interpolant_scheduler.alpha_t(t)
        alpha_t_prime = self.interpolant_scheduler.alpha_t_prime(t)

        # set x_t = x_0
        for feat in self.canonical_feat_order:
            if feat == 'e':
                batch.e_t = batch.e_0.clone()
            else:
                setattr(batch, f'{feat}_t', getattr(batch, f'{feat}_0').clone())


        # if visualizing the trajectory, create a datastructure to store the trajectory
        if visualize:
            nodes_per_graph = (batch.ptr[1:] - batch.ptr[:-1]).tolist()
            edges_per_graph = [n * (n - 1) for n in nodes_per_graph]
            traj_frames = {}
            for feat in self.canonical_feat_order:
                if feat == "e":
                    split_sizes = edges_per_graph
                    init_frame = batch.e_0.detach().cpu()
                else:
                    split_sizes = nodes_per_graph
                    init_frame = getattr(batch, f'{feat}_0').detach().cpu()

                init_frame = torch.split(init_frame, split_sizes)
                traj_frames[feat] = [ init_frame ]
                traj_frames[f'{feat}_1_pred'] = []

        dst_dict = None
        for s_idx in range(1,t.shape[0]):

            # get the next timepoint (s) and the current timepoint (t)
            s_i = t[s_idx]
            t_i = t[s_idx - 1]
            alpha_t_i = alpha_t[s_idx - 1]
            alpha_s_i = alpha_t[s_idx]
            alpha_t_prime_i = alpha_t_prime[s_idx - 1]

            # compute next step and set x_t = x_s
            batch, dst_dict = self.step(batch,
                s_i, t_i, alpha_t_i, alpha_s_i, alpha_t_prime_i,
                node_batch_idx, upper_edge_mask, prev_dst_dict=dst_dict, **kwargs)

            if visualize:
                for feat in self.canonical_feat_order:

                    if feat == 'e':
                        split_sizes = edges_per_graph
                        frame = batch.e_t.detach().cpu()
                    else:
                        split_sizes = nodes_per_graph
                        frame = getattr(batch, f'{feat}_t').detach().cpu()

                    frame = torch.split(frame, split_sizes)
                    traj_frames[feat].append(frame)

                    # record endpoint frame for visualization
                    ep_key = f'{feat}_1_pred'
                    ep_val = getattr(batch, ep_key, None)
                    if ep_val is None:
                        continue
                    ep_frame = ep_val.detach().cpu()
                    ep_frame = torch.split(ep_frame, split_sizes)
                    traj_frames[ep_key].append(ep_frame)

        # set x_1 = x_t
        for feat in self.canonical_feat_order:
            if feat == "e":
                batch.e_1 = batch.e_t
            else:
                setattr(batch, f'{feat}_1', getattr(batch, f'{feat}_t'))

        if visualize:
            reshaped_traj_frames = []
            for mol_idx in range(batch.num_graphs):
                molecule_dict = {}
                for feat in traj_frames.keys():
                    feat_traj = []
                    n_frames = len(traj_frames[feat])
                    for frame_idx in range(n_frames):
                        feat_traj.append(traj_frames[feat][frame_idx][mol_idx])
                    molecule_dict[feat] = torch.stack(feat_traj)
                reshaped_traj_frames.append(molecule_dict)

            return batch, reshaped_traj_frames

        return batch

    def step(self, batch: Batch, s_i: torch.Tensor, t_i: torch.Tensor,
             alpha_t_i: torch.Tensor, alpha_s_i: torch.Tensor, alpha_t_prime_i: torch.Tensor,
             node_batch_idx: torch.Tensor, upper_edge_mask: torch.Tensor,
             prev_dst_dict: dict, inv_temp_func=None, **kwargs):

        if inv_temp_func is None:
            inv_temp_func = self.continuous_inv_temp_func

        device = batch.edge_index.device

        # predict the destination of the trajectory given the current timepoint
        dst_dict = self(
            batch,
            t=torch.full((batch.num_graphs,), t_i, device=device),
            node_batch_idx=node_batch_idx,
            upper_edge_mask=upper_edge_mask,
            apply_softmax=True,
            remove_com=True,
            prev_dst_dict=prev_dst_dict
        )

        # compute x_s for each feature and set x_t = x_s
        for feat_idx, feat in enumerate(self.canonical_feat_order):

            if feat == "e":
                x_t = batch.e_t[upper_edge_mask]
            else:
                x_t = getattr(batch, f'{feat}_t')

            x_1 = dst_dict[feat]

            # evaluate the vector field at the current timepoint
            vf = self.compute_vector_field(x_t, x_1, alpha_t_i[feat_idx], alpha_t_prime_i[feat_idx])

            # apply temperature scaling
            vf = vf*inv_temp_func(t_i)

            # apply euler integration step
            x_s = x_t + vf*(s_i - t_i)

            if feat == "e":
                # set the edge features so that corresponding upper and lower triangle edges have the same value
                e_s = torch.zeros_like(batch.e_0)
                e_s[upper_edge_mask] = x_s
                e_s[~upper_edge_mask] = x_s
                x_s = e_s

                e_1 = torch.zeros_like(batch.e_0)
                e_1[upper_edge_mask] = dst_dict[feat]
                e_1[~upper_edge_mask] = dst_dict[feat]
                x_1 = e_1

            # record predicted endpoint, for visualization purposes
            if feat == "e":
                batch.e_1_pred = x_1.detach().clone()
            else:
                setattr(batch, f'{feat}_1_pred', x_1.detach().clone())

            # record updated feature in the graph
            if feat == "e":
                batch.e_t = x_s
            else:
                setattr(batch, f'{feat}_t', x_s)

        return batch, dst_dict


    def compute_vector_field(self, x_t, x_1, alpha_t, alpha_t_prime):
        vf = alpha_t_prime/(1 - alpha_t) * (x_1 - x_t)
        return vf


    def sample_conditional_path(self, batch, t, node_batch_idx, edge_batch_idx, upper_edge_mask):
        """Interpolate between the prior and true terminal state of the ligand."""
        src_weights, dst_weights = self.interpolant_scheduler.interpolant_weights(t)

        for feat_idx, feat in enumerate(self.canonical_feat_order):

            if feat == 'e':
                continue

            src_weight = src_weights[:, feat_idx][node_batch_idx].unsqueeze(-1)
            dst_weight = dst_weights[:, feat_idx][node_batch_idx].unsqueeze(-1)
            feat_t = src_weight * getattr(batch, f'{feat}_0') + dst_weight * getattr(batch, f'{feat}_1_true')
            setattr(batch, f'{feat}_t', feat_t)

        e_idx = self.canonical_feat_order.index('e')
        src_weight = src_weights[:, e_idx][edge_batch_idx].unsqueeze(-1)
        dst_weight = dst_weights[:, e_idx][edge_batch_idx].unsqueeze(-1)
        batch.e_t = src_weight * batch.e_0 + dst_weight * batch.e_1_true

        return batch


class VectorField(EndpointVectorField):

    def __init__(self, *args, **kwargs):
        if 'self_conditioning' in kwargs and kwargs['self_conditioning']:
            raise ValueError("self_conditioning is not supported for vector field parameterization")
        super().__init__(*args, **kwargs)

    def forward(self, batch: Batch, t: torch.Tensor,
                 node_batch_idx: torch.Tensor, upper_edge_mask: torch.Tensor, apply_softmax=False, remove_com=False, **kwargs):

        dst_dict = super().forward(batch, t, node_batch_idx, upper_edge_mask, apply_softmax, remove_com)
        dst_dict['x'] = dst_dict['x'] - batch.x_t
        return dst_dict

    def step(self, batch: Batch, s_i: torch.Tensor, t_i: torch.Tensor,
             alpha_t_i: torch.Tensor, alpha_s_i: torch.Tensor, alpha_t_prime_i: torch.Tensor,
             node_batch_idx: torch.Tensor, upper_edge_mask: torch.Tensor, **kwargs):

        device = batch.edge_index.device

        # predict the destination of the trajectory given the current timepoint
        vec_field = self(
            batch,
            t=torch.full((batch.num_graphs,), t_i, device=device),
            node_batch_idx=node_batch_idx,
            upper_edge_mask=upper_edge_mask,
            apply_softmax=False,
            remove_com=False
        )

        # compute x_s for each feature and set x_t = x_s
        for feat_idx, feat in enumerate(self.canonical_feat_order):

            if feat == "e":
                x_t = batch.e_t[upper_edge_mask]
            else:
                x_t = getattr(batch, f'{feat}_t')

            # x_s = x_t + vec_field*(s - t)
            x_s = x_t + vec_field[feat]*(s_i - t_i)

            # set x_t = x_s
            if feat == "e":
                e_new = torch.zeros_like(batch.e_0)
                e_new[upper_edge_mask] = x_s
                e_new[~upper_edge_mask] = x_s
                batch.e_t = e_new
            else:
                setattr(batch, f'{feat}_t', x_s)

        # remove COM from x_t
        com = global_mean_pool(batch.x_t, node_batch_idx)
        batch.x_t = batch.x_t - com[node_batch_idx]

        return batch, None


class DirichletVectorField(EndpointVectorField):

    def __init__(self, *args, w_max=32, **kwargs):
        super().__init__(*args, **kwargs)
        self.w_max = w_max
        self.categorical_condflows = {}
        self.categorical_condflows['a'] = DirichletConditionalFlow(K=self.n_atom_types, alpha_min=0, alpha_max=w_max+2, alpha_spacing=0.01)
        self.categorical_condflows['c'] = DirichletConditionalFlow(K=self.n_charges, alpha_min=0, alpha_max=w_max+2, alpha_spacing=0.01)
        self.categorical_condflows['e'] = DirichletConditionalFlow(K=self.n_bond_types, alpha_min=0, alpha_max=w_max+2, alpha_spacing=0.01)


        self.n_cat_dict = {
            'a': self.n_atom_types,
            'c': self.n_charges,
            'e': self.n_bond_types
        }

    def alpha_to_w(self, alpha_t):
        return alpha_t*self.w_max + 1

    def sample_conditional_path(self, batch, t, node_batch_idx, edge_batch_idx, upper_edge_mask):
        """Interpolate between the prior and true terminal state of the ligand."""
        alpha_t = self.interpolant_scheduler.alpha_t(t)
        for feat_idx, feat in enumerate(self.canonical_feat_order):

            if feat == 'e':
                continue

            if feat == 'x':
                src_weights, dst_weights = 1 - alpha_t, alpha_t
                src_weight = src_weights[:, feat_idx][node_batch_idx].unsqueeze(-1)
                dst_weight = dst_weights[:, feat_idx][node_batch_idx].unsqueeze(-1)
                batch.x_t = src_weight * batch.x_0 + dst_weight * batch.x_1_true
            else:
                alpha_expanded = alpha_t[:, feat_idx][node_batch_idx].unsqueeze(-1)
                w_t = self.alpha_to_w(alpha_expanded)
                dirichlet_params = torch.ones_like(getattr(batch, f'{feat}_1_true')) + w_t * getattr(batch, f'{feat}_1_true')
                setattr(batch, f'{feat}_t', torch.distributions.Dirichlet(dirichlet_params).sample())

        # sample conditional path for edge features
        e_idx = self.canonical_feat_order.index('e')
        alpha_expanded = alpha_t[:, e_idx][edge_batch_idx][upper_edge_mask].unsqueeze(-1)
        w_t = self.alpha_to_w(alpha_expanded)
        dirichlet_params = torch.ones_like(batch.e_1_true[upper_edge_mask]) + w_t * batch.e_1_true[upper_edge_mask]
        ue_samples = torch.distributions.Dirichlet(dirichlet_params).sample()
        batch.e_t = torch.zeros_like(batch.e_1_true)
        batch.e_t[upper_edge_mask] = ue_samples
        batch.e_t[~upper_edge_mask] = ue_samples

        return batch

    def step(self, batch: Batch, s_i: torch.Tensor, t_i: torch.Tensor,
             alpha_t_i: torch.Tensor, alpha_s_i: torch.Tensor, alpha_t_prime_i: torch.Tensor,
             node_batch_idx: torch.Tensor, upper_edge_mask: torch.Tensor, prev_dst_dict: dict, **kwargs):

        device = batch.edge_index.device

        # predict the destination of the trajectory given the current timepoint
        dst_dict = self(
            batch,
            t=torch.full((batch.num_graphs,), t_i, device=device),
            node_batch_idx=node_batch_idx,
            upper_edge_mask=upper_edge_mask,
            apply_softmax=True,
            remove_com=True,
            prev_dst_dict=prev_dst_dict
        )

        # take integration step for positions
        x_1 = dst_dict['x']
        x_t = batch.x_t
        vf = self.compute_vector_field(x_t, x_1, alpha_t_i[0], alpha_t_prime_i[0])
        batch.x_t = x_t + (s_i - t_i)*vf

        # record predicted endpoint, for visualization purposes
        batch.x_1_pred = x_1.detach().clone()

        # convert alpha values to w
        w_t = self.alpha_to_w(alpha_t_i)
        w_s = self.alpha_to_w(alpha_s_i)

        # take integration step for node categorical features
        for feat_idx, feat in enumerate(self.canonical_feat_order):
            if feat not in ['a', 'c']:
                continue
            w_t_feat = w_t[feat_idx]
            w_s_feat = w_s[feat_idx]
            x_t = getattr(batch, f'{feat}_t')

            c_factor = self.categorical_condflows[feat].c_factor(
                x_t.cpu().numpy(),
                w_t_feat.item()
            )
            c_factor = torch.from_numpy(c_factor).to(device).float()
            if torch.isnan(c_factor).any():
                print('NAN c_factor')
                c_factor = torch.nan_to_num(c_factor)

            # get possible endpoints as one-hot vectors
            eps = torch.eye(self.n_cat_dict[feat], device=device)

            # compute conditional vector fields for each possible endpoint
            cond_vec_fields = (eps[:, None, :] - x_t[None, :, :]) * c_factor.unsqueeze(0)
            endpoint_probs = dst_dict[feat]
            endpoint_probs = endpoint_probs.transpose(0, 1).unsqueeze(-1)
            marginal_vec_field = ( endpoint_probs * cond_vec_fields ).sum(dim=0)

            # take integration step
            x_s = x_t + marginal_vec_field*(w_s_feat - w_t_feat)

            # project onto simplex if necessary
            x_s = self.project_simplex(x_s)

            # set x_t = x_s
            setattr(batch, f'{feat}_t', x_s)

            # record predicted endpoint, for visualization purposes
            setattr(batch, f'{feat}_1_pred', dst_dict[feat].detach().clone())

        # now we compute marginal vector field and take a step for edge features
        e_idx = self.canonical_feat_order.index('e')
        w_t_e = w_t[e_idx]
        w_s_e = w_s[e_idx]
        x_t = batch.e_t[upper_edge_mask]
        c_factor = self.categorical_condflows['e'].c_factor(
            x_t.cpu().numpy(),
            w_t_e.item()
        )
        c_factor = torch.from_numpy(c_factor).to(device).float()
        if torch.isnan(c_factor).any():
            print('NAN c_factor')
            c_factor = torch.nan_to_num(c_factor)
        eps = torch.eye(self.n_cat_dict['e'], device=device)

        cond_vec_fields = (eps[:, None, :] - x_t[None, :, :]) * c_factor.unsqueeze(0)
        endpoint_probs = dst_dict['e']
        endpoint_probs = endpoint_probs.transpose(0, 1).unsqueeze(-1)
        marginal_vec_field = ( endpoint_probs * cond_vec_fields ).sum(dim=0)
        x_s = x_t + marginal_vec_field*(w_s_e - w_t_e)
        batch.e_t[upper_edge_mask] = x_s
        batch.e_t[~upper_edge_mask] = x_s

        # record predicted endpoint for bond orders
        e_1_pred = torch.zeros_like(batch.e_0)
        e_1_pred[upper_edge_mask] = dst_dict['e']
        e_1_pred[~upper_edge_mask] = dst_dict['e']
        batch.e_1_pred = e_1_pred

        return batch, dst_dict

    def project_simplex(self, x_s: torch.Tensor):
        n, c = x_s.shape
        ref_sum = torch.ones(n, dtype=x_s.dtype, device=x_s.device)
        if not torch.allclose(x_s.sum(dim=-1), ref_sum, atol=1e-4) or not (x_s >= 0).all():
            x_s = simplex_proj(x_s)
        return x_s

class NodePositionUpdate(nn.Module):

    def __init__(self, n_scalars, n_vec_channels, n_gvps: int = 3, n_cp_feats: int = 0):
        super().__init__()

        self.gvps = []
        for i in range(n_gvps):

            if i == n_gvps - 1:
                vectors_out = 1
                vectors_activation = nn.Identity()
            else:
                vectors_out = n_vec_channels
                vectors_activation = nn.Sigmoid()

            self.gvps.append(
                GVP(
                    dim_feats_in=n_scalars,
                    dim_feats_out=n_scalars,
                    dim_vectors_in=n_vec_channels,
                    dim_vectors_out=vectors_out,
                    n_cp_feats=n_cp_feats,
                    vectors_activation=vectors_activation,
                )
            )
        self.gvps = nn.Sequential(*self.gvps)

    def forward(self, scalars: torch.Tensor, positions: torch.Tensor, vectors: torch.Tensor):
        _, vector_updates = self.gvps((scalars, vectors))
        return positions + vector_updates.squeeze(1)

class EdgeUpdate(nn.Module):

    def __init__(self, n_node_scalars, n_edge_feats, update_edge_w_distance=False, rbf_dim=16):
        super().__init__()

        self.update_edge_w_distance = update_edge_w_distance

        input_dim = n_node_scalars*2 + n_edge_feats
        if update_edge_w_distance:
            input_dim += rbf_dim

        self.edge_update_fn = nn.Sequential(
            nn.Linear(input_dim, n_edge_feats),
            nn.SiLU(),
            nn.Linear(n_edge_feats, n_edge_feats),
            nn.SiLU(),
        )

        self.edge_norm = nn.LayerNorm(n_edge_feats)

    def forward(self, edge_index: torch.Tensor, node_scalars, edge_feats, d):

        src, dst = edge_index

        mlp_inputs = [
            node_scalars[src],
            node_scalars[dst],
            edge_feats,
        ]

        if self.update_edge_w_distance:
            mlp_inputs.append(d)

        edge_feats = self.edge_norm(edge_feats + self.edge_update_fn(torch.cat(mlp_inputs, dim=-1)))
        return edge_feats
