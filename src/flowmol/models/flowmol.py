from typing import Dict, List
import torch
import torch.optim as optim
import torch.nn as nn
import pytorch_lightning as pl
import torch.nn.functional as fn
from torch.distributions import Exponential
from pathlib import Path

from torch_geometric.data import Data, Batch

from flowmol.models.lr_scheduler import LRScheduler
from flowmol.models.interpolant_scheduler import InterpolantScheduler
from flowmol.models.vector_field import EndpointVectorField, VectorField, DirichletVectorField
from flowmol.models.ctmc_vector_field import CTMCVectorField

from flowmol.data_processing.utils import build_edge_idxs, get_upper_edge_mask, get_batch_idxs
from flowmol.data_processing.priors import uniform_simplex_prior, biased_simplex_prior, batched_rigid_alignment, rigid_alignment
from flowmol.data_processing.priors import inference_prior_register, edge_prior
from flowmol.analysis.molecule_builder import SampledMolecule
from flowmol.analysis.metrics import SampleAnalyzer
from einops import rearrange

class FlowMol(pl.LightningModule):

    canonical_feat_order = ['x', 'a', 'c', 'e']
    node_feats = ['x', 'a', 'c']
    edge_feats = ['e']

    def __init__(self,
                 atom_type_map: List[str],
                 n_atoms_hist_file: str,
                 marginal_dists_file: str,
                 n_atom_charges: int = 6,
                 sample_interval: float = 1.0,
                 n_mols_to_sample: int = 64,
                 time_scaled_loss: bool = True,
                 exclude_charges: bool = False,
                 weight_ae: bool = False,
                 target_blur: float = 0.0,
                 parameterization: str = 'endpoint',
                 total_loss_weights: Dict[str, float] = {},
                 lr_scheduler_config: dict = {},
                 interpolant_scheduler_config: dict = {},
                 vector_field_config: dict = {},
                 prior_config: dict = {},
                 default_n_timesteps: int = 250,
                 ema_weight: float = 0.999,
                 fake_atom_p: float = 0.0,
                 fake_atom_std: float = 1.0,
                 distort_p: float = 0.0,
                 distort_t: float = 0.5,
                 explicit_aromaticity: bool = False,
                 sample_analysis_config: dict = None,
                 ):
        super().__init__()

        self.lr_scheduler_config = lr_scheduler_config
        self.atom_type_map = atom_type_map
        self.n_atom_types = len(atom_type_map)
        self.n_atom_charges = n_atom_charges
        self.n_bond_types = 5 if explicit_aromaticity else 4
        self.total_loss_weights = total_loss_weights
        self.time_scaled_loss = time_scaled_loss
        self.prior_config = prior_config
        self.exclude_charges = exclude_charges
        self.marginal_dists_file = marginal_dists_file
        self.parameterization = parameterization
        self.weight_ae = weight_ae
        self.target_blur = target_blur
        self.n_atoms_hist_file = n_atoms_hist_file
        self.default_n_timesteps = default_n_timesteps
        self.distort_p = distort_p
        self.distort_t = distort_t
        self.explicit_aromaticity = explicit_aromaticity
        self.sample_analysis_config = {
            'energy_div': False, 'functional_validity': True, 'posebusters': True,
        }
        if sample_analysis_config is not None:
            self.sample_analysis_config.update(sample_analysis_config)

        # fake atoms settings
        self.fake_atom_p = fake_atom_p
        self.fake_atom_std = fake_atom_std
        self.fake_atoms = fake_atom_p > 0
        if self.fake_atoms:
            self.n_atom_types += 1

        if self.weight_ae and parameterization == 'vector-field':
            raise NotImplementedError('weighting the atom and edge losses is not yet implemented for the vector-field parameterization')

        if self.target_blur != 0.0 and parameterization == 'vector-field':
            raise NotImplementedError('blurring the target distribution is not yet implemented for the vector-field parameterization')

        if self.target_blur < 0.0:
            raise ValueError('target_blur must be non-negative')

        # if provided filepath to data dir does not exist, assume it is relative to the repo root
        processed_data_dir = Path(self.marginal_dists_file).parent
        if not processed_data_dir.exists():
            repo_root = Path(__file__).parent.parent.parent
            processed_data_dir = repo_root / processed_data_dir
            self.marginal_dists_file = processed_data_dir / self.marginal_dists_file.name
            self.n_atoms_hist_file = processed_data_dir / self.n_atoms_hist_file.name

            if not self.n_atoms_hist_file.exists():
                raise FileNotFoundError(f"Could not find n_atoms_hist_file at {self.n_atoms_hist_file}. Please provide a valid path.")

        # do some boring stuff regarding the prior distribution
        self.configure_prior()

        if self.exclude_charges:
            self.node_feats.remove('c')
            self.canonical_feat_order.remove('c')
            self.total_loss_weights.pop('c')

        # create a dictionary mapping feature -> number of categories
        self.n_cat_dict = {
            'a': self.n_atom_types,
            'c': n_atom_charges,
            'e': self.n_bond_types,
        }

        for feat in self.canonical_feat_order:
            if feat not in total_loss_weights:
                self.total_loss_weights[feat] = 1.0
                print(f'WARNING: no loss weight specified for feature {feat}, using default of 1.0')

        self.exp_dist = Exponential(1.0)

        # construct histogram of number of atoms in each ligand
        self.build_n_atoms_dist(n_atoms_hist_file=self.n_atoms_hist_file)

        # create interpolant scheduler and vector field
        self.interpolant_scheduler = InterpolantScheduler(canonical_feat_order=self.canonical_feat_order,
                                                          **interpolant_scheduler_config)

        # check that a valid parameterization was specified
        if self.parameterization not in ['endpoint', 'vector-field', 'dirichlet', 'ctmc']:
            raise ValueError(f'parameterization must be one of "endpoint", "vector-field", or "dirichlet", "ctmc", got {self.parameterization}')

        if self.parameterization == 'endpoint':
            vector_field_class = EndpointVectorField
        elif self.parameterization == 'vector-field':
            vector_field_class = VectorField
        elif self.parameterization == 'dirichlet':
            vector_field_class = DirichletVectorField
        elif self.parameterization == 'ctmc':
            vector_field_class = CTMCVectorField

        self.vector_field = vector_field_class(n_atom_types=self.n_atom_types,
                                           canonical_feat_order=self.canonical_feat_order,
                                           interpolant_scheduler=self.interpolant_scheduler,
                                           n_charges=n_atom_charges,
                                           n_bond_types=self.n_bond_types,
                                           exclude_charges=self.exclude_charges,
                                           fake_atoms=self.fake_atoms,
                                           **vector_field_config)

        # remove charge loss function if necessary
        if self.exclude_charges:
            self.loss_fn_dict.pop('c')

        self.sample_interval = sample_interval
        self.n_mols_to_sample = n_mols_to_sample
        self.last_sample_marker = 0
        self.sample_analyzer = SampleAnalyzer(processed_data_dir=processed_data_dir)

        self.last_epoch_exact = 0

        self.save_hyperparameters()

    def configure_prior(self):
        # FlowMol2's QM9 Gaussian checkpoint uses endpoint prediction with
        # continuous Gaussian categorical priors, not CTMC mask tokens.
        if self.parameterization == 'endpoint' and all(
            self.prior_config[feat]['type'] == 'gaussian'
            for feat in ['a', 'c', 'e']
        ):
            if self.weight_ae:
                raise NotImplementedError('Weighted Gaussian endpoint losses are not supported')
            return
        for modality in ['a', 'c', 'e']:
            prior_type = self.prior_config[modality]['type']
            if prior_type != 'ctmc':
                raise NotImplementedError(
                    'Supported categorical priors are CTMC masks or Gaussian priors with endpoint prediction.'
                )

    def configure_loss_fns(self, device):
        # instantiate loss functions
        if self.time_scaled_loss:
            reduction = 'none'
        else:
            reduction = 'mean'

        if self.parameterization in  ['endpoint', 'dirichlet', 'ctmc']:
            categorical_loss_fn = nn.CrossEntropyLoss
        elif self.parameterization == 'vector-field':
            categorical_loss_fn = nn.MSELoss


        if self.weight_ae:
            a_kwargs = {'weight': (1 - self.p_a).to(device)}
            e_kwargs = {'weight': (1 - self.p_e).to(device)}
        else:
            a_kwargs = {}
            e_kwargs = {}

        if self.parameterization == 'ctmc':
            cat_kwargs = {'ignore_index': -100}
        else:
            cat_kwargs = {}

        self.loss_fn_dict = {
            'x': nn.MSELoss(reduction=reduction),
            'a': categorical_loss_fn(reduction=reduction, **a_kwargs, **cat_kwargs),
            'c': categorical_loss_fn(reduction=reduction, **cat_kwargs),
            'e': categorical_loss_fn(reduction=reduction, **e_kwargs, **cat_kwargs),
        }

    def training_step(self, batch, batch_idx: int):

        # check if self has the attribute batches_per_epoch
        if not hasattr(self, 'batches_per_epoch'):
            self.batches_per_epoch = len(self.trainer.train_dataloader)

        # compute epoch as a float
        epoch_exact = self.current_epoch + batch_idx/self.batches_per_epoch
        self.last_epoch_exact = epoch_exact

        # update the learning rate
        self.lr_scheduler.step_lr(epoch_exact)

        # sample and evaluate molecules if necessary
        if epoch_exact - self.last_sample_marker >= self.sample_interval:
            self.last_sample_marker = epoch_exact
            self.eval()
            device = batch.edge_index.device
            with torch.no_grad():
                sampled_molecules = self.sample_random_sizes(n_molecules=self.n_mols_to_sample, device=device)
            self.train()
            sampled_mols_metrics = self.sample_analyzer.analyze(
                sampled_molecules,
                **self.sample_analysis_config,
            )
            self.log_dict(sampled_mols_metrics)

        # compute losses
        losses = self(batch)

        # create a dictionary of values to log
        train_log_dict = {}
        train_log_dict['epoch_exact'] = epoch_exact

        for key in losses:
            train_log_dict[f'{key}_train_loss'] = losses[key]

        device = batch.edge_index.device
        total_loss = torch.zeros(1, device=device, requires_grad=True)
        for feat in self.canonical_feat_order:
            total_loss = total_loss + self.total_loss_weights[feat]*losses[feat]

        self.log_dict(train_log_dict, sync_dist=True)
        self.log('train_total_loss', total_loss, prog_bar=True, on_step=True, sync_dist=True)

        return total_loss

    def validation_step(self, batch, batch_idx: int):
        # compute losses
        losses = self(batch)

        # create dictionary of values to log
        val_log_dict = {
            'epoch_exact': self.last_epoch_exact
        }

        for key in losses:
            val_log_dict[f'{key}_val_loss'] = losses[key]

        batch_size = batch.num_graphs
        self.log_dict(val_log_dict, batch_size=batch_size, sync_dist=True)

        # combine individual losses into a total loss
        device = batch.edge_index.device
        total_loss = torch.zeros(1, device=device, requires_grad=False)
        for feat in self.canonical_feat_order:
            total_loss = total_loss + self.total_loss_weights[feat]*losses[feat]

        self.log('val_total_loss', total_loss, prog_bar=True, batch_size=batch_size, on_step=True, sync_dist=True)

        return total_loss

    def forward(self, batch):

        batch_size = batch.num_graphs
        device = batch.edge_index.device

        # check if the attribute loss_fn_dict exists
        if not hasattr(self, 'loss_fn_dict'):
            self.configure_loss_fns(device=device)

        # get batch indicies of every atom and edge
        node_batch_idx, edge_batch_idx = get_batch_idxs(batch)

        # create a mask which selects all of the upper triangle edges from the batched graph
        upper_edge_mask = get_upper_edge_mask(batch)

        # sample timepoints for each molecule in the batch
        t = torch.rand(batch_size, device=device).float()

        # construct interpolated molecules
        batch = self.vector_field.sample_conditional_path(batch, t, node_batch_idx, edge_batch_idx, upper_edge_mask)

        if self.distort_p > 0.0:
            t_mask = (t > self.distort_t)[node_batch_idx]
            distort_mask = torch.rand(batch.num_nodes, 1, device=device) < self.distort_p
            distort_mask = distort_mask & t_mask.unsqueeze(-1)
            batch.x_t = batch.x_t + torch.randn_like(batch.x_t)*distort_mask*0.5

        # forward pass for the vector field
        vf_output = self.vector_field(batch, t, node_batch_idx=node_batch_idx, upper_edge_mask=upper_edge_mask)

        # get the target (label) for each feature
        targets = {}
        alpha_t_prime = self.interpolant_scheduler.alpha_t_prime(t)
        for feat_idx, feat in enumerate(self.canonical_feat_order):

            # compute the target for endpoint parameterization
            if self.parameterization in ['endpoint', 'dirichlet', 'ctmc']:
                if feat == 'e':
                    target = batch.e_1_true
                    target = target[upper_edge_mask]
                else:
                    target = getattr(batch, f'{feat}_1_true')
                if feat in ['a', 'c', 'e']:
                    if self.target_blur == 0.0:
                        target = target.argmax(dim=-1)
                    else:
                        target = target + torch.randn_like(target)*self.target_blur
                        target = fn.softmax(target, dim=-1)
            #  compute the target for vector-field parameterization
            elif self.parameterization == 'vector-field':
                alpha_t_prime_i = alpha_t_prime[:, feat_idx]
                if feat == 'e':
                    x_1 = batch.e_1_true
                    x_0 = batch.e_0
                    alpha_t_prime_i = alpha_t_prime_i[edge_batch_idx][upper_edge_mask].unsqueeze(-1)
                    x_1 = x_1[upper_edge_mask]
                    x_0 = x_0[upper_edge_mask]
                else:
                    x_1 = getattr(batch, f'{feat}_1_true')
                    x_0 = getattr(batch, f'{feat}_0')
                    alpha_t_prime_i = alpha_t_prime_i[node_batch_idx].unsqueeze(-1)

                target = alpha_t_prime_i*(x_1 - x_0)

            # for CTMC parameterization, we do not apply loss on already unmasked features
            if self.parameterization == 'ctmc' and feat in ['a', 'c', 'e']:
                if feat == 'e':
                    xt_idxs = batch.e_t[upper_edge_mask].argmax(-1)
                else:
                    xt_idxs = getattr(batch, f'{feat}_t').argmax(-1)
                target[xt_idxs != self.n_cat_dict[feat]] = -100

            targets[feat] = target

        # get the time-dependent loss weights if necessary
        if self.time_scaled_loss:
            time_weights = self.interpolant_scheduler.loss_weights(t)

        # compute losses
        losses = {}
        for feat_idx, feat in enumerate(self.canonical_feat_order):

            if self.time_scaled_loss:
                weight = time_weights[:, feat_idx]
                if feat == 'e':
                    weight = weight[edge_batch_idx][upper_edge_mask]
                else:
                    weight = weight[node_batch_idx]
                weight = weight.unsqueeze(-1)
            else:
                weight = 1.0

            # compute the losses
            target = targets[feat]
            losses[feat] = self.loss_fn_dict[feat](vf_output[feat], target)*weight

            if self.time_scaled_loss:
                losses[feat] = losses[feat].mean()

        return losses

    def sample_prior(self, batch, node_batch_idx: torch.Tensor, upper_edge_mask: torch.Tensor):
        """Sample from the prior distribution of the ligand."""
        num_nodes = batch.num_nodes
        device = batch.edge_index.device

        # sample the prior for node features
        for feat in self.node_feats:
            prior_type = self.prior_config[feat]['type']
            prior_fn = inference_prior_register[prior_type]
            if feat == 'x':
                args = [num_nodes, node_batch_idx]
            else:
                args = [num_nodes, self.n_cat_dict[feat]]

            if feat == 'c' and self.prior_config[feat]['type'] == 'c-given-a':
                args.append(batch.a_0)

            kwargs = self.prior_config[feat]['kwargs']
            setattr(batch, f'{feat}_0', prior_fn(*args, **kwargs).to(device))

        # sample the prior for edge features
        batch.e_0 = edge_prior(upper_edge_mask,
                               self.prior_config['e'],
                               explicit_aromaticity=self.explicit_aromaticity).to(device)

        return batch


    def configure_optimizers(self):
        try:
            weight_decay = self.lr_scheduler_config['weight_decay']
        except KeyError:
            weight_decay = 0

        optimizer = optim.Adam(self.parameters(), lr=self.lr_scheduler_config['base_lr'], weight_decay=weight_decay)
        self.lr_scheduler = LRScheduler(model=self, optimizer=optimizer, **self.lr_scheduler_config)
        return optimizer

    def build_n_atoms_dist(self, n_atoms_hist_file: str):
        """Builds the distribution of the number of atoms in a ligand."""
        n_atoms, n_atom_counts = torch.load(n_atoms_hist_file)
        n_atoms_prob = n_atom_counts / n_atom_counts.sum()
        self.n_atoms_dist = torch.distributions.Categorical(probs=n_atoms_prob)
        self.n_atoms_map = n_atoms

    def sample_n_atoms(self, n_molecules: int, **kwargs):
        """Draw samples from the distribution of the number of atoms in a ligand."""
        n_atoms = self.n_atoms_dist.sample((n_molecules,), **kwargs)
        return self.n_atoms_map[n_atoms]

    def sample_random_sizes(self, n_molecules: int, device="cuda:0",
    stochasticity=None, high_confidence_threshold=None,
    xt_traj=False, ep_traj=False, **kwargs):
        """Sample n_molecules with the number of atoms sampled from the distribution of the training set."""
        atoms_per_molecule = self.sample_n_atoms(n_molecules).to(device)

        return self.sample(atoms_per_molecule,
            device=device,
            stochasticity=stochasticity,
            high_confidence_threshold=high_confidence_threshold,
            xt_traj=xt_traj,
            ep_traj=ep_traj, **kwargs)


    @torch.no_grad()
    def sample(self, n_atoms: torch.Tensor, n_timesteps: int = None, device="cuda:0",
        stochasticity=None, high_confidence_threshold=None, xt_traj=False, ep_traj=False,
        prior=None,
        **kwargs):
        """Sample molecules with the given number of atoms.

        Args:
            n_atoms (torch.Tensor): Tensor of shape (batch_size,) containing the number of atoms in each molecule.
        """
        if n_timesteps is None:
            n_timesteps = self.default_n_timesteps

        visualize = xt_traj or ep_traj

        batch_size = n_atoms.shape[0]

        # get the edge indicies for each unique number of atoms
        edge_idxs_dict = {}
        for n_atoms_i in torch.unique(n_atoms):
            edge_idxs_dict[int(n_atoms_i)] = build_edge_idxs(n_atoms_i)

        # construct a Data object for each molecule
        data_list = []
        for n_atoms_i in n_atoms:
            edge_idxs = edge_idxs_dict[int(n_atoms_i)]
            data_i = Data(
                edge_index=edge_idxs.to(device),
                num_nodes=int(n_atoms_i),
            )
            data_list.append(data_i)

        # batch the graphs
        batch = Batch.from_data_list(data_list)

        # get upper edge mask
        upper_edge_mask = get_upper_edge_mask(batch)

        # compute node_batch_idx
        node_batch_idx, edge_batch_idx = get_batch_idxs(batch)

        # sample molecules from prior
        if prior is None:
            batch = self.sample_prior(batch, node_batch_idx, upper_edge_mask)
        else:
            batch.x_0 = prior['x_0'].to(device)
            batch.a_0 = prior['a_0'].to(device)
            batch.c_0 = prior['c_0'].to(device)
            batch.e_0 = prior['e_0'].to(device)

            if prior['fake_atoms'] and not self.fake_atom_p > 0:
                batch.a_0 = batch.a_0[:, 1:]  # drop fake atom type
            elif not prior['fake_atoms'] and self.fake_atom_p > 0:
                batch.a_0 = torch.cat([torch.zeros(batch.a_0.shape[0], 1, device=device), batch.a_0], dim=-1)

        # integrate trajectories
        integrate_kwargs = {
            'upper_edge_mask': upper_edge_mask,
            'n_timesteps': n_timesteps,
            'visualize': visualize
        }
        if self.parameterization == 'ctmc':
            integrate_kwargs['stochasticity'] = stochasticity
            integrate_kwargs['high_confidence_threshold'] = high_confidence_threshold

        itg_result = self.vector_field.integrate(batch, node_batch_idx, **integrate_kwargs, **kwargs)

        if visualize:
            batch, traj_frames = itg_result
        else:
            batch = itg_result

        # store the upper edge mask on the batch for molecule building
        batch.upper_edge_mask = upper_edge_mask
        batch = batch.cpu()

        ctmc_mol = (self.parameterization == 'ctmc')

        # manually unbatch using ptr (robust to dynamically-added attributes)
        nodes_per_graph = (batch.ptr[1:] - batch.ptr[:-1]).tolist()
        edges_per_graph = [n * (n - 1) for n in nodes_per_graph]

        molecules = []
        edge_offset = 0
        for mol_idx in range(batch_size):
            n = int(nodes_per_graph[mol_idx])
            m = int(edges_per_graph[mol_idx])
            node_start = int(batch.ptr[mol_idx])
            node_end = int(batch.ptr[mol_idx + 1])

            # slice local edge_index (re-indexed to start from 0)
            local_edge_index = batch.edge_index[:, edge_offset:edge_offset + m] - node_start

            data_i = Data(
                edge_index=local_edge_index,
                num_nodes=n,
                x_1=batch.x_1[node_start:node_end],
                a_1=batch.a_1[node_start:node_end],
                c_1=batch.c_1[node_start:node_end],
                e_1=batch.e_1[edge_offset:edge_offset + m],
                upper_edge_mask=batch.upper_edge_mask[edge_offset:edge_offset + m],
            )

            args = [data_i, self.atom_type_map]
            if visualize:
                args.append(traj_frames[mol_idx])

            molecules.append(SampledMolecule(*args,
                ctmc_mol=ctmc_mol,
                fake_atoms=self.fake_atoms,
                build_xt_traj=xt_traj,
                build_ep_traj=ep_traj,
                exclude_charges=self.exclude_charges,
                explicit_aromaticity=self.explicit_aromaticity,
            ))

            edge_offset += m

        return molecules
