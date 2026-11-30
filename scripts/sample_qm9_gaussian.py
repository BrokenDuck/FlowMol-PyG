"""Sample the original FlowMol2 QM9 Gaussian checkpoint with the PyG backend.

Download the original last.ckpt from trained_models_v02/qm9_gaussian/checkpoints/
into runs/pretrained/qm9_gaussian/checkpoints/ before running this script.
The checkpoint is trusted upstream pickle data; do not use untrusted checkpoints.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import torch
from rdkit import Chem

from flowmol.models.flowmol import FlowMol


def convert_scalar_embedding(state, n_atom_types, n_charges):
    """Change input order [atoms, time, charges] to [atoms, charges, time]."""
    state = dict(state)
    key = 'vector_field.scalar_embedding.0.weight'
    weight = state[key]
    if weight.shape[1] != n_atom_types + n_charges + 1:
        raise ValueError('Unexpected FlowMol2 scalar embedding width')
    columns = list(range(n_atom_types)) + list(range(n_atom_types + 1, weight.shape[1])) + [n_atom_types]
    state[key] = weight[:, columns].clone()
    return state


def load_gaussian_checkpoint(checkpoint, histogram, statistics_dir):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    h = deepcopy(saved['hyper_parameters'])
    if h['parameterization'] != 'endpoint' or any(h['prior_config'][f]['type'] != 'gaussian' for f in ('a', 'c', 'e')):
        raise ValueError('Expected a FlowMol2 Gaussian endpoint checkpoint')
    # Old checkpoints used five bond classes, including aromatic bonds.
    bonds = h.pop('n_bond_types')
    if bonds not in (4, 5) or h.get('exclude_charges', False):
        raise ValueError('Unsupported legacy checkpoint configuration')
    h['explicit_aromaticity'] = bonds == 5
    h['n_atoms_hist_file'] = histogram.resolve()
    h['marginal_dists_file'] = statistics_dir.resolve() / 'train_data_marginal_dists.pt'
    h['sample_analysis_config'] = {'functional_validity': False, 'posebusters': False}
    # Legacy hparams contain already-tensorized schedule constants.
    schedule = h['interpolant_scheduler_config']
    schedule['cosine_params'] = {k: float(v) for k, v in schedule.get('cosine_params', {}).items()}
    model = FlowMol(**h)
    state = convert_scalar_embedding(saved['state_dict'], model.n_atom_types, model.n_atom_charges)
    model.load_state_dict(state, strict=True)
    return model, {'checkpoint_epoch': saved['epoch'], 'checkpoint_global_step': saved['global_step'],
                   'state_entries': len(state), 'parameters': sum(p.numel() for p in model.parameters()),
                   'explicit_aromaticity': model.explicit_aromaticity}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path('runs/pretrained/qm9_gaussian/checkpoints/last.ckpt'))
    p.add_argument('--histogram', type=Path, default=Path('data/qm9/train_data_n_atoms_histogram.pt'))
    p.add_argument('--statistics-dir', type=Path, default=Path('data/qm9_pyg'))
    p.add_argument('--output-dir', type=Path, default=Path('runs/qm9_gaussian_samples'))
    p.add_argument('--n-mols', type=int, default=100)
    p.add_argument('--timesteps', type=int, default=250)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.n_mols < 1 or args.timesteps < 2:
        p.error('Need positive --n-mols and at least two --timesteps')
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    model, metadata = load_gaussian_checkpoint(args.checkpoint, args.histogram, args.statistics_dir)
    model.to(args.device).eval()
    cuda = torch.device(args.device).type == 'cuda'
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.no_grad():
        samples = model.sample_random_sizes(args.n_mols, n_timesteps=args.timesteps, device=args.device)
    if cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw = []
    valid, connected = 0, 0
    rows = ['sample_index\tvalid\tconnected\tsmiles']
    with Chem.SDWriter(str(args.output_dir / 'molecules.sdf')) as writer:
        for i, sample in enumerate(samples):
            data = {k: getattr(sample.g, k).cpu() for k in ('edge_index', 'x_1', 'a_1', 'c_1', 'e_1')}
            if not all(torch.isfinite(t).all() for t in data.values()):
                raise RuntimeError(f'Non-finite generated tensor in sample {i}')
            raw.append(data)
            mol = sample.rdkit_mol
            is_connected, smiles = False, ''
            if mol is not None:
                Chem.SanitizeMol(mol)
                valid += 1
                is_connected = len(Chem.GetMolFrags(mol)) == 1
                connected += int(is_connected)
                smiles = Chem.MolToSmiles(Chem.RemoveHs(mol))
                mol.SetProp('_Name', f'qm9_gaussian_{i:04d}')
                mol.SetIntProp('sample_index', i)
                mol.SetBoolProp('connected', is_connected)
                writer.write(mol)
            rows.append(f'{i}\t{mol is not None}\t{is_connected}\t{smiles}')
    torch.save(raw, args.output_dir / 'raw_samples.pt')
    (args.output_dir / 'molecules.tsv').write_text('\n'.join(rows) + '\n')
    report = dict(metadata, seed=args.seed, n_molecules=len(samples), timesteps=args.timesteps,
                  valid_molecules=valid, valid_connected_molecules=connected,
                  sampling_seconds=seconds, device=str(args.device),
                  gpu=torch.cuda.get_device_name() if cuda else None,
                  peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
                  checkpoint=str(args.checkpoint), checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  histogram=str(args.histogram),
                  conversion='Reordered scalar embedding columns from atoms/time/charges to atoms/charges/time; strict state loading.',
                  note='PyG sampling smoke test, not an independent DGL numerical-parity or paper-metric reproduction. No valency/stability metrics use the local kekulized statistics.')
    (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
