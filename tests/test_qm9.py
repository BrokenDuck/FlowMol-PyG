"""QM9 preprocessing -> PyG loading -> loss/sampling regression coverage."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.data import Batch

from flowmol.model_utils.load import read_config_file, model_from_config, data_module_from_config
from flowmol.analysis.metrics import SampleAnalyzer

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('process_qm9', ROOT / 'process_qm9.py')
preprocess = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preprocess)


@pytest.mark.parametrize('aromatic', [False, True])
@pytest.mark.parametrize('categorical_prior', ['ctmc', 'gaussian'])
def test_qm9_preprocessing_and_pyg_training(tmp_path, aromatic, categorical_prior):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(2026)
        raw = tmp_path / 'raw'
        raw.mkdir()
        # An unsupported atom between valid molecules checks SMILES alignment.
        smiles = ['C', '[SiH4]', 'c1ccccc1', 'N', 'O']
        with Chem.SDWriter(str(raw / 'gdb9.sdf')) as writer:
            for smi in smiles:
                mol = Chem.AddHs(Chem.MolFromSmiles(smi))
                assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
                writer.write(mol)
        (raw / 'uncharacterized.txt').write_text('header\n' * 9 + 'footer\n')
        config = read_config_file(ROOT / 'configs/qm9_ctmc.yaml')
        config['dataset'].update(raw_data_dir=str(raw), processed_data_dir=str(tmp_path / 'processed'),
                                 dataset_size=4, explicit_aromaticity=aromatic)
        config['mol_fm']['explicit_aromaticity'] = aromatic
        if categorical_prior == 'gaussian':
            config['mol_fm']['parameterization'] = 'endpoint'
            for feat in ('a', 'c', 'e'):
                config['mol_fm']['prior_config'][feat]['type'] = 'gaussian'
        config['training'].update(batch_size=2, num_workers=0)
        config['vector_field'].update(n_hidden_scalars=32, n_hidden_edge_feats=16,
                                     n_vec_channels=8, n_molecule_updates=1)
        args = SimpleNamespace(n_cpus=1, chunk_size=2)
        df = pd.DataFrame(index=range(len(smiles)))
        for split in ('train', 'val'):
            preprocess.process_split(df, f'{split}_data', args, config['dataset'])
        processed = Path(config['dataset']['processed_data_dir'])
        data = torch.load(processed / 'train_data_processed.pt')
        assert len(data['node_idx_array']) == len(data['smiles']) == 3
        assert all('Si' not in smi for smi in data['smiles'])
        assert 'N' in data['smiles'][-1]
        marginals = torch.load(processed / 'train_data_marginal_dists.pt')
        assert len(marginals[2]) == (5 if aromatic else 4)
        dm = data_module_from_config(config)
        dm.setup('fit')
        batch = next(iter(dm.train_dataloader()))
        assert isinstance(batch, Batch)
        assert batch.num_graphs == 2
        assert batch.e_1_true.shape[1] == (5 if aromatic else 4)
        model = model_from_config(config)
        optimizer = model.configure_optimizers()
        losses = model(batch)
        loss = sum(model.total_loss_weights[k] * v for k, v in losses.items())
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        optimizer.step()
        model.eval()
        samples = model.sample(torch.tensor([5, 8]), n_timesteps=3, device='cpu')
        metrics = model.sample_analyzer.analyze(samples, **model.sample_analysis_config)
        assert 0 <= metrics['frac_valid_mols'] <= 1
        # Energy reference data must not be necessary for regular QM9 training.
        assert model.sample_analyzer.energy_div_calculator is None
    finally:
        torch.set_num_threads(previous_threads)


def test_validity_handles_all_invalid_samples():
    analyzer = SampleAnalyzer.__new__(SampleAnalyzer)
    invalid = SimpleNamespace(num_atoms=5, build_molecule=lambda: None)
    metrics = analyzer.compute_validity([invalid, invalid])
    assert metrics['frac_valid_mols'] == 0
    assert metrics['avg_frag_frac'] == 0
    assert metrics['avg_num_components'] == 0


def test_flowmol2_embedding_conversion_preserves_predictions():
    spec = importlib.util.spec_from_file_location('sample_qm9_gaussian', ROOT / 'scripts/sample_qm9_gaussian.py')
    sampling = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sampling)
    generator = torch.Generator().manual_seed(2026)
    weight = torch.randn(32, 12, generator=generator)
    atoms = torch.randn(9, 5, generator=generator)
    charges = torch.randn(9, 6, generator=generator)
    time = torch.rand(9, 1, generator=generator)
    key = 'vector_field.scalar_embedding.0.weight'
    converted = sampling.convert_scalar_embedding({key: weight}, 5, 6)[key]
    expected = torch.nn.functional.linear(torch.cat([atoms, time, charges], dim=1), weight)
    actual = torch.nn.functional.linear(torch.cat([atoms, charges, time], dim=1), converted)
    torch.testing.assert_close(actual, expected)
    assert not torch.allclose(torch.nn.functional.linear(torch.cat([atoms, charges, time], dim=1), weight), expected)
