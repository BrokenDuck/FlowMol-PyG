import torch
from rdkit import Chem, RDLogger
from rdkit.Geometry import Point3D
from typing import List, Dict
from torch_geometric.data import Data
from flowmol.data_processing.priors import rigid_alignment
from flowmol.data_processing.utils import get_upper_edge_mask
from torch.nn.functional import one_hot

bond_type_map = [None, Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE, Chem.rdchem.BondType.TRIPLE,
             Chem.rdchem.BondType.AROMATIC, None] # last bond type is for masked bonds

bond_type_to_idx = { bond_type:idx for idx, bond_type in enumerate(bond_type_map)}
bond_type_to_idx[None] = 0


class SampledMolecule:

    def __init__(self, data: Data,
        atom_type_map: List[str],
        traj_frames: Dict[str, torch.Tensor] = None,
        ctmc_mol: bool = True,
        fake_atoms: bool = False,
        exclude_charges: bool = False,
        align_traj: bool = True,
        build_xt_traj=True,
        build_ep_traj=True,
        explicit_aromaticity: bool = False,
    ):
        """Represents a molecule sampled from a model. Converts the PyG Data object to an rdkit molecule."""

        atom_type_map = list(atom_type_map)  # shallow copy so we don't modify the original

        self.exclude_charges = exclude_charges
        self.align_traj = align_traj
        self.ctmc_mol = ctmc_mol
        self.fake_atoms = fake_atoms
        self.explicit_aromaticity = explicit_aromaticity

        if fake_atoms:
            atom_type_map.append('Sn')  # fake atoms will show up as tin

        if ctmc_mol:
            atom_type_map.append('Se')  # masked molecules will show up as selenium

        # save the data object
        self.g = data

        self.positions, self.atom_types, self.atom_charges, self.bond_types, self.bond_src_idxs, self.bond_dst_idxs = extract_moldata_from_graph(
            copy_graph(data),
            atom_type_map,
            exclude_charges=exclude_charges,
            ctmc_mol=self.ctmc_mol,
            fake_atoms=self.fake_atoms,
            show_fake_atoms=False,
            explicit_aromaticity=self.explicit_aromaticity
            )

        self.atom_type_map = atom_type_map
        self.num_atom_types = len(atom_type_map)

        self.num_atoms = data.num_nodes
        if self.fake_atoms:
            fake_atom_token_idx = len(atom_type_map) - 2
            fake_atom_mask = data.a_1.argmax(dim=1) == fake_atom_token_idx
            n_fake_atoms = fake_atom_mask.sum().item()
            self.num_atoms -= n_fake_atoms

        # build rdkit molecule
        self.rdkit_mol = self.build_molecule()

        # compute valencies on every atom
        self.valencies = self.compute_valencies(arom_dependent=explicit_aromaticity)

        # build trajectory molecules
        self.traj_frames = traj_frames
        if traj_frames is not None:

            if build_xt_traj:
                self.traj_mols = self.process_traj_frames(traj_frames)

            if 'x_1_pred' in traj_frames and build_ep_traj:
                self.ep_traj_mols = self.process_traj_frames(traj_frames, ep_traj=True)

    @classmethod
    def from_rdkit_mol(cls, mol: Chem.Mol, atom_type_map: List[str] = None, **kwargs):
        """Creates a SampledMolecule from an rdkit molecule."""

        if atom_type_map is None:
            atom_types = [ atom.GetSymbol() for atom in mol.GetAtoms() ]
            atom_type_map = list(set(atom_types))

        atom_type_to_idx = {atom_type: i for i, atom_type in enumerate(atom_type_map)}

        # get positions
        positions = mol.GetConformer().GetPositions()
        positions = torch.from_numpy(positions)

        atom_types_idx = torch.zeros(mol.GetNumAtoms()).long()
        atom_charges = torch.zeros_like(atom_types_idx)
        for i, atom in enumerate(mol.GetAtoms()):
            atom_types_idx[i] = atom_type_to_idx[atom.GetSymbol()]
            atom_charges[i] = atom.GetFormalCharge()

        # get one-hot encoded of existing bonds only (no non-existing bonds)
        adj = torch.from_numpy(Chem.rdmolops.GetAdjacencyMatrix(mol, useBO=True))
        edge_index = adj.triu().nonzero().contiguous()  # upper triangular portion

        bond_types = adj[edge_index[:, 0], edge_index[:, 1]]
        bond_src_idxs = edge_index[:, 0]
        bond_dst_idxs = edge_index[:, 1]
        bond_types[bond_types == 1.5] = 4
        edge_attr = bond_types.type(torch.int32)

        # create PyG Data object
        data = Data(
            edge_index=torch.stack([bond_src_idxs, bond_dst_idxs], dim=0),
            num_nodes=mol.GetNumAtoms(),
            x_1=positions,
            a_1=one_hot(atom_types_idx.long(), num_classes=len(atom_type_map)).float(),
            c_1=one_hot(atom_charges.long() + 2, num_classes=6).float(),
            e_1=one_hot(edge_attr.long(), num_classes=5).float(),
            upper_edge_mask=torch.ones(bond_src_idxs.shape[0]).bool(),
        )

        return cls(data, atom_type_map=atom_type_map, **kwargs)

    # this code is adapted from MiDi: https://github.com/cvignac/MiDi/blob/ba07fc5b1313855c047ba0b90e7aceae47e34e38/midi/analysis/rdkit_functions.py
    def build_molecule(self):
        mol = build_molecule(self.positions, self.atom_types, self.atom_charges, self.bond_src_idxs, self.bond_dst_idxs, self.bond_types)
        return mol

    def compute_valencies(self, arom_dependent: bool = False):
        """Compute the valencies of every atom in the molecule. Returns a tensor of shape (num_atoms,)."""

        adj = torch.zeros((self.num_atoms, self.num_atoms)).float()
        adjusted_bond_types = self.bond_types.clone().float().float()
        adjusted_bond_types[adjusted_bond_types == 4] = 1.5
        adjusted_bond_types = adjusted_bond_types.float()
        adj[self.bond_src_idxs, self.bond_dst_idxs] = adjusted_bond_types
        adj[self.bond_dst_idxs, self.bond_src_idxs] = adjusted_bond_types

        valencies = torch.sum(adj, dim=-1)

        if arom_dependent:
            n_arom = (adj == 1.5).sum(dim=-1)
            non_arom_valence = (valencies - n_arom*1.5).long()
            valencies = torch.stack([n_arom, non_arom_valence], dim=1)

        return valencies

    def process_traj_frames(self, traj_frames: Dict[str, torch.Tensor], ep_traj: bool = False):
        """Converts the trajectory frames to a list of rdkit molecules."""
        data_dummy = copy_graph(self.g)

        if ep_traj:
            n_frames = traj_frames['x_1_pred'].shape[0]
            x_final = traj_frames['x_1_pred'][-1]
        else:
            n_frames = traj_frames['x'].shape[0]
            x_final = traj_frames['x'][-1]

        traj_mols = []
        for frame_idx in range(n_frames):

            # put current frame data into the dummy data object
            for feat in traj_frames.keys():

                if '1_pred' in feat:
                    continue

                if ep_traj:
                    traj_key = f'{feat}_1_pred'
                else:
                    traj_key = feat

                setattr(data_dummy, f'{feat}_1', traj_frames[traj_key][frame_idx].clone())

            # extract mol data from data object
            positions, atom_types, atom_charges, bond_types, bond_src_idxs, bond_dst_idxs = extract_moldata_from_graph(
                data_dummy,
                self.atom_type_map,
                ctmc_mol=self.ctmc_mol,
                fake_atoms=self.fake_atoms,
                show_fake_atoms=True,  # for trajectories, we want to show fake atoms
                explicit_aromaticity=self.explicit_aromaticity
                )

            # align positions to final frame
            if self.align_traj:
                positions = rigid_alignment(positions, x_final)

            # build rdkit molecule
            mol = build_molecule(positions, atom_types, atom_charges, bond_src_idxs, bond_dst_idxs, bond_types)

            traj_mols.append(mol)

        traj_mols = [mol for mol in traj_mols if mol is not None]

        if len(traj_mols) < len(traj_frames):
            print(f'WARNING: {len(traj_frames) - len(traj_mols)} frames were not converted to rdkit molecules')

        return traj_mols


def extract_moldata_from_graph(data: Data,
                               atom_type_map: List[str],
                               exclude_charges: bool = False,
                               ctmc_mol: bool = False,
                               fake_atoms: bool = False,
                               show_fake_atoms: bool = False,
                               explicit_aromaticity: bool = False
                               ):

    # if fake atoms are present, remove them from the graph
    if fake_atoms and not show_fake_atoms:
        fake_atom_token_idx = len(atom_type_map) - 2
        fake_atom_mask = data.a_1.argmax(dim=1) == fake_atom_token_idx
        keep_mask = ~fake_atom_mask
        data = filter_nodes(data, keep_mask)

    # extract node-level features
    positions = data.x_1
    atom_types = data.a_1.argmax(dim=1)
    atom_types = [atom_type_map[int(atom)] for atom in atom_types]

    if exclude_charges:
        atom_charges = None
    else:
        atom_charges = data.c_1.argmax(dim=1) - 2

    # get bond types and atom indices for every edge
    bond_types = data.e_1.argmax(dim=1)
    mask_idx = 5 if explicit_aromaticity else 4
    bond_types[bond_types == mask_idx] = 0  # set masked bonds to 0
    bond_src_idxs = data.edge_index[0]
    bond_dst_idxs = data.edge_index[1]

    # get just the upper triangle of the adjacency matrix
    upper_edge_mask = data.upper_edge_mask
    bond_types = bond_types[upper_edge_mask]
    bond_src_idxs = bond_src_idxs[upper_edge_mask]
    bond_dst_idxs = bond_dst_idxs[upper_edge_mask]

    # get only non-zero bond types
    bond_mask = bond_types != 0
    bond_types = bond_types[bond_mask]
    bond_src_idxs = bond_src_idxs[bond_mask]
    bond_dst_idxs = bond_dst_idxs[bond_mask]

    return positions, atom_types, atom_charges, bond_types, bond_src_idxs, bond_dst_idxs


def filter_nodes(data: Data, keep_mask: torch.Tensor) -> Data:
    """Create a new Data object with only the kept nodes, re-indexing edges accordingly."""
    new_indices = torch.full((data.num_nodes,), -1, dtype=torch.long)
    new_indices[keep_mask] = torch.arange(keep_mask.sum().item())

    # filter edges: keep only edges where both endpoints are kept
    src, dst = data.edge_index
    edge_keep = keep_mask[src] & keep_mask[dst]
    new_edge_index = torch.stack([new_indices[src[edge_keep]], new_indices[dst[edge_keep]]], dim=0)

    # get all attributes to copy
    node_attrs = {}
    for key in data.keys():
        val = getattr(data, key, None)
        if val is None or not isinstance(val, torch.Tensor):
            continue
        if val.shape[0] == data.num_nodes:
            node_attrs[key] = val[keep_mask]

    edge_attrs = {}
    for key in data.keys():
        val = getattr(data, key, None)
        if val is None or not isinstance(val, torch.Tensor):
            continue
        if val.shape[0] == data.num_edges and key != 'edge_index':
            edge_attrs[key] = val[edge_keep]

    new_data = Data(
        edge_index=new_edge_index,
        num_nodes=keep_mask.sum().item(),
        **node_attrs,
        **edge_attrs,
    )
    return new_data


def build_molecule(positions, atom_types, atom_charges, bond_src_idxs, bond_dst_idxs, bond_types):
    """Builds a rdkit molecule from the given atom and bond information."""
    mol = Chem.RWMol()
    for atom_type, charge in zip(atom_types, atom_charges):
        a = Chem.Atom(atom_type)
        if charge != 0:
            a.SetFormalCharge(int(charge))
        mol.AddAtom(a)

    for bond_type, src_idx, dst_idx in zip(bond_types, bond_src_idxs, bond_dst_idxs):
        src_idx = int(src_idx)
        dst_idx = int(dst_idx)
        mol.AddBond(src_idx, dst_idx, bond_type_map[bond_type])

    try:
        mol = mol.GetMol()
        Chem.SanitizeMol(mol)
    except (Chem.KekulizeException, Exception):
        return None

    # Set coordinates
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        x, y, z = positions[i]
        x, y, z = float(x), float(y), float(z)
        conf.SetAtomPosition(i, Point3D(x,y,z))
    mol.AddConformer(conf)

    return mol


def copy_graph(data: Data) -> Data:
    return data.clone()


def dataset_mol_to_sampled_mol(data, atom_type_map, state='1_true', **kwargs) -> SampledMolecule:
    data = data.clone()
    for feat in 'xace':
        src_key = f'{feat}_{state}'
        val = getattr(data, src_key, None)
        if val is not None:
            setattr(data, f'{feat}_1', val)

    if not hasattr(data, 'upper_edge_mask') or data.upper_edge_mask is None:
        from torch_geometric.data import Batch
        # compute upper_edge_mask for a single graph
        # nodes per graph is just num_nodes, edges per graph is num_nodes*(num_nodes-1)
        n = data.num_nodes
        n_upper = n * (n - 1) // 2
        ue_mask = torch.zeros(data.num_edges, dtype=torch.bool)
        ue_mask[:n_upper] = True
        data.upper_edge_mask = ue_mask

    return SampledMolecule(data, atom_type_map, **kwargs)

def dataset_mol_to_rdmol(data, atom_type_map, **kwargs):
    return dataset_mol_to_sampled_mol(data, atom_type_map, **kwargs).rdkit_mol
