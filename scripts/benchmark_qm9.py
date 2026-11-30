"""Benchmark real QM9 training, held-out validation, and periodic sampling.

Run after process_qm9.py; writes measurements and an extrapolation as JSON.
No W&B connection or full training run is started.
"""
import argparse
import json
from pathlib import Path
import statistics
import time

import pytorch_lightning as pl
import torch

from flowmol.model_utils.load import read_config_file, model_from_config, data_module_from_config


class Timing(pl.Callback):
    def __init__(self, warmup):
        self.warmup = warmup
        self.step_times = []
        self.losses = []
        self.previous_end = None

    def on_train_batch_start(self, trainer, model, batch, batch_idx):
        torch.cuda.synchronize()
        if batch_idx == self.warmup:
            torch.cuda.reset_peak_memory_stats()
        self.start = self.previous_end or time.perf_counter()

    def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
        torch.cuda.synchronize()
        end = time.perf_counter()
        loss = float(outputs['loss'])
        if not torch.isfinite(torch.tensor(loss)):
            raise RuntimeError(f'Non-finite loss at batch {batch_idx}: {loss}')
        if batch_idx >= self.warmup:
            self.step_times.append(end - self.start)
            self.losses.append(loss)
        self.previous_end = end


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('configs/qm9_ctmc.yaml'))
    p.add_argument('--steps', type=int, default=60)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--output', type=Path, default=Path('runs/qm9_benchmark.json'))
    p.add_argument('--skip-sampling', action='store_true')
    args = p.parse_args()
    if not 0 < args.warmup < args.steps:
        p.error('Require 0 < warmup < steps')
    torch.set_num_threads(4)
    pl.seed_everything(2026, workers=True)
    config = read_config_file(args.config)
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    dm = data_module_from_config(config)
    dm.setup('fit')
    model = model_from_config(config)
    original_sample_interval = model.sample_interval
    model.sample_interval = float('inf')  # Time sampling separately, at full size.
    timer = Timing(args.warmup)
    trainer_args = dict(config['training']['trainer_args'])
    trainer_args.update(max_epochs=1, max_steps=args.steps, devices=1, strategy='auto',
                        num_sanity_val_steps=0, limit_val_batches=0,
                        enable_checkpointing=False, enable_progress_bar=False,
                        enable_model_summary=False, logger=False,
                        use_distributed_sampler=False)
    trainer = pl.Trainer(callbacks=[timer], **trainer_args)
    start = time.perf_counter()
    trainer.fit(model, datamodule=dm)
    train_wall = time.perf_counter() - start
    peak_allocated = torch.cuda.max_memory_allocated() / 2**30
    peak_reserved = torch.cuda.max_memory_reserved() / 2**30
    # Lightning tears down the accelerator after fit. Restore CUDA for inference.
    model.to('cuda').eval()
    val_loader = dm.val_dataloader()
    val_batches_per_check = max(1, int(len(val_loader) * config['training']['trainer_args']['limit_val_batches']))
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= val_batches_per_check:
                break
            losses = model(batch.to('cuda'))
            if not all(torch.isfinite(v).all() for v in losses.values()):
                raise RuntimeError('Non-finite validation loss')
    torch.cuda.synchronize()
    val_seconds = time.perf_counter() - start
    sample_seconds = None
    sample_metrics = None
    if not args.skip_sampling:
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            samples = model.sample_random_sizes(model.n_mols_to_sample, device='cuda')
        torch.cuda.synchronize()
        sample_metrics = model.sample_analyzer.analyze(samples, **model.sample_analysis_config)
        sample_seconds = time.perf_counter() - start
    batches_per_epoch = len(dm.train_dataloader())
    epoch_train = statistics.mean(timer.step_times) * batches_per_epoch
    checks_per_epoch = round(1 / config['training']['evaluation']['val_loss_interval'])
    samples_per_epoch = 1 / original_sample_interval
    epoch_seconds = epoch_train + checks_per_epoch * val_seconds
    if sample_seconds is not None:
        epoch_seconds += samples_per_epoch * sample_seconds
    result = {
        'gpu': torch.cuda.get_device_name(), 'torch_version': torch.__version__,
        'precision': trainer_args.get('precision', '32-true'),
        'config': str(args.config), 'seed': 2026,
        'train_molecules': len(dm.train_dataset), 'val_molecules': len(dm.val_dataset),
        'batch_size': config['training']['batch_size'], 'batches_per_epoch': batches_per_epoch,
        'parameters': sum(p.numel() for p in model.parameters()),
        'warmup_steps': args.warmup, 'measured_steps': len(timer.step_times),
        'step_seconds_mean': statistics.mean(timer.step_times),
        'step_seconds_median': statistics.median(timer.step_times),
        'step_seconds_min': min(timer.step_times), 'step_seconds_max': max(timer.step_times),
        'train_wall_seconds': train_wall,
        'peak_train_allocated_gib': peak_allocated, 'peak_train_reserved_gib': peak_reserved,
        'first_measured_loss': timer.losses[0], 'last_measured_loss': timer.losses[-1],
        'validation_batches_per_check': val_batches_per_check,
        'validation_seconds_per_check': val_seconds,
        'sample_molecules': model.n_mols_to_sample, 'sample_timesteps': model.default_n_timesteps,
        'sampling_and_analysis_seconds': sample_seconds, 'sample_metrics': sample_metrics,
        'estimated_train_seconds_per_epoch': epoch_train,
        'estimated_total_seconds_per_epoch': epoch_seconds,
        'estimated_full_run_hours': epoch_seconds * config['training']['trainer_args']['max_epochs'] / 3600,
        'excludes': 'Preprocessing, checkpoint I/O; sampling too if --skip-sampling is used.',
        'step_seconds': timer.step_times,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
