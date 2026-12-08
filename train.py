"""Train the GNN on frozen features; select checkpoints by validation OA."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data import BudgetSampler, FeatureDataset, collate, keep_scenes, microbatches
from model import MultiscaleGNN
from utils import (amp_context, atomic_json, atomic_save, capture_rng, load_config,
                   resolve, restore_rng, seed_all, sha256)


def metrics(cm):
    cm = cm.double()
    tp = cm.diag()
    denominator = cm.sum(0) + cm.sum(1)
    f1 = torch.where(denominator > 0, 2 * tp / denominator.clamp_min(1), 0)
    return {'oa': float(tp.sum() / cm.sum()), 'macro_f1': float(f1.mean())}


@torch.inference_mode()
def evaluate(model, loader, device, cfg):
    model.eval()
    cm = torch.zeros(62, 62, dtype=torch.long)
    loss_sum = 0.0
    for scenes in loader:
        for micro in microbatches(scenes, cfg['max_padding_ratio']):
            batch, labels = collate(micro, device)
            with amp_context(device, cfg['amp']):
                logits = model(batch)
                loss = F.cross_entropy(logits, labels, reduction='sum')
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite validation output')
            loss_sum += float(loss)
            codes = (labels * 62 + logits.argmax(1)).cpu()
            cm += torch.bincount(codes, minlength=62 * 62).reshape(62, 62)
    if int(cm.sum()) != len(loader.dataset):
        raise RuntimeError('Validation did not cover every sample exactly once')
    return dict(metrics(cm), loss=loss_sum / int(cm.sum()), samples=int(cm.sum()))


def train_epoch(model, loader, optimizer, weights, device, cfg):
    model.train()
    numerator = denominator_sum = 0.0
    seen = correct = 0
    for number, scenes in enumerate(loader, 1):
        optimizer.zero_grad(set_to_none=True)
        targets = torch.tensor([s['label'] for s in scenes], device=device)
        denominator = weights[targets].sum() if weights is not None else len(scenes)
        for micro in microbatches(scenes, cfg['max_padding_ratio']):
            batch, labels = collate(micro, device)
            with amp_context(device, cfg['amp']):
                logits = model(batch)
                total = F.cross_entropy(logits, labels, weight=weights,
                                        label_smoothing=cfg['label_smoothing'], reduction='sum')
                loss = total / denominator
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            numerator += float(total.detach())
            correct += int((logits.argmax(1) == labels).sum())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        seen += len(scenes)
        denominator_sum += float(denominator)
        if number % 100 == 0:
            print(f'  batch {number}/{len(loader)} train OA={correct / seen:.4%}', flush=True)
    if seen != len(loader.dataset):
        raise RuntimeError('Training sampler missed or duplicated samples')
    return {'loss': numerator / denominator_sum, 'oa': correct / seen}


def make_loader(dataset, cfg, train):
    sampler = BudgetSampler(dataset.records, cfg['max_scenes'], cfg['max_padded_nodes'],
                            shuffle=train, seed=cfg['seed'])
    generator = torch.Generator().manual_seed(cfg['seed'] + (0 if train else 1))
    options = dict(dataset=dataset, batch_sampler=sampler, collate_fn=keep_scenes,
                   num_workers=cfg['workers'], generator=generator)
    if cfg['workers']:
        options['prefetch_factor'] = 1
    return DataLoader(**options), generator


def write_history(output, history):
    temporary = output / 'history.csv.tmp'
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(output / 'history.csv')


def export_best(output, state):
    atomic_save(output / 'best_val.pt', {'model': state['best_model'],
                'epoch': state['best_epoch'], 'val_oa': state['best_oa'],
                'val_macro_f1': state['history'][state['best_epoch'] - 1]['val_macro_f1'],
                'identity': state['identity']})


def run(config_path, resume=False, evaluate_only=False):
    config, base = load_config(config_path)
    cfg = config['training']
    if cfg['epochs'] < 1 or cfg['learning_rate'] <= 0 or cfg['weight_decay'] < 0:
        raise ValueError('Invalid epochs, learning rate or weight decay')
    if not 0 <= cfg['label_smoothing'] < 1 or cfg['workers'] < 0:
        raise ValueError('Invalid label smoothing or workers')
    if cfg['class_weight'] not in ('sqrt_inv', 'none'):
        raise ValueError('class_weight must be sqrt_inv or none')
    torch.set_num_threads(2)
    seed_all(cfg['seed'])
    device = torch.device(cfg['device'])
    with amp_context(device, cfg['amp']):
        pass
    index = resolve(base, config['data']['features'])
    output = resolve(base, config['data']['output_dir'])
    datasets = {split: FeatureDataset(index, split) for split in ('train', 'val')}
    code_root = Path(__file__).resolve().parent
    identity = {'training': cfg, 'index_sha256': sha256(index),
                'cache_sha256': sha256(index.parent / 'cache.json'),
                'code_sha256': {name: sha256(code_root / name) for name in
                               ('model.py', 'data.py', 'train.py', 'utils.py')},
                'selection': 'validation_oa', 'synthetic': datasets['train'].metadata['synthetic']}
    loaders = {split: make_loader(dataset, cfg, split == 'train') for split, dataset in datasets.items()}
    model = MultiscaleGNN().to(device)
    if evaluate_only:
        state = torch.load(output / 'best_val.pt', map_location='cpu', weights_only=True)
        if state['identity'] != identity:
            raise ValueError('Evaluation config/data/code differs from checkpoint')
        model.load_state_dict(state['model'])
        result = evaluate(model, loaders['val'][0], device, cfg)
        print(json.dumps(dict(result, split='val', synthetic=identity['synthetic']), indent=2))
        return result
    output.mkdir(parents=True, exist_ok=True)
    if not resume and any(output.iterdir()):
        raise ValueError('Output is nonempty; use --resume or a fresh output_dir')
    counts = np.bincount([r['label'] for r in datasets['train'].records], minlength=62)
    weights = None
    if cfg['class_weight'] == 'sqrt_inv':
        if (counts == 0).any():
            raise ValueError('sqrt_inv requires every class in train; use none for a small subset')
        w = np.sqrt(counts.sum() / (62 * counts.astype(float)))
        weights = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'],
                                  weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'])
    history, start, best_oa, best_epoch, best_model = [], 0, -1., 0, None
    if resume:
        # last.pt is our own local checkpoint (contains Python/NumPy RNG states).
        state = torch.load(output / 'last.pt', map_location='cpu', weights_only=False)
        if state['identity'] != identity:
            raise ValueError('Resume config/data/code differs from checkpoint')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        for split, (_, generator) in loaders.items():
            generator.set_state(state['loader_rng'][split])
        restore_rng(state['rng'])
        history, start = state['history'], state['epoch']
        best_oa, best_epoch, best_model = state['best_oa'], state['best_epoch'], state['best_model']
        write_history(output, history)
        export_best(output, state)
    atomic_json(output / 'run.json', dict(identity, train_class_counts=counts.tolist(),
                split_counts={s: len(d) for s, d in datasets.items()}))
    print(f"Frozen cached encoder; GNN parameters={sum(p.numel() for p in model.parameters())}; "
          f"synthetic={identity['synthetic']}", flush=True)
    for epoch in range(start + 1, cfg['epochs'] + 1):
        loaders['train'][0].batch_sampler.epoch = epoch
        lr = optimizer.param_groups[0]['lr']
        train = train_epoch(model, loaders['train'][0], optimizer, weights, device, cfg)
        val = evaluate(model, loaders['val'][0], device, cfg)
        history.append({'epoch': epoch, 'lr': lr, 'train_loss': train['loss'],
                        'train_oa': train['oa'], 'val_loss': val['loss'],
                        'val_oa': val['oa'], 'val_macro_f1': val['macro_f1']})
        cpu_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if val['oa'] > best_oa:
            best_oa, best_epoch, best_model = val['oa'], epoch, cpu_model
        scheduler.step()
        state = dict(model=cpu_model, optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), rng=capture_rng(),
                     loader_rng={s: g.get_state() for s, (_, g) in loaders.items()},
                     history=history, epoch=epoch, identity=identity,
                     best_oa=best_oa, best_epoch=best_epoch, best_model=best_model)
        atomic_save(output / 'last.pt', state)
        export_best(output, state)
        write_history(output, history)
        print(f"Epoch {epoch}/{cfg['epochs']}: val OA={val['oa']:.4%}, "
              f"Macro-F1={val['macro_f1']:.4%}; best epoch={best_epoch} OA={best_oa:.4%}", flush=True)
    if start >= cfg['epochs']:
        print('All configured epochs are already complete.', flush=True)
    return history


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config.example.json')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--resume', action='store_true')
    mode.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    run(args.config, args.resume, args.evaluate)
