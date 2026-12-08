"""Portable per-scene NPZ features and batches of variable-sized scene grids."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from utils import local_file, read_index

SCALES = (16, 32, 64)


class FeatureDataset(Dataset):
    def __init__(self, index, split):
        self.index = Path(index)
        self.records = [r for r in read_index(index, 'file') if r['split'] == split]
        self.metadata = json.loads((self.index.parent / 'cache.json').read_text())
        if self.metadata['node_spacing_m'] != list(SCALES) or self.metadata['feature_dim'] != 1024:
            raise ValueError('Expected 1024D features on 16/32/64 m grids')
        if not self.metadata.get('complete'):
            raise ValueError('Feature extraction is incomplete')
        for record in self.records:
            shapes = record['shapes']
            if len(shapes) != 3 or any(len(s) != 2 or any(type(x) is not int or x < 1 for x in s) for s in shapes):
                raise ValueError('Every scene must declare three positive grid shapes')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        grids = []
        with np.load(local_file(self.index.parent, record['file']), allow_pickle=False) as stored:
            if str(stored['id'].item()) != record['id']:
                raise ValueError('Feature id differs from index')
            for scale, shape in zip(SCALES, record['shapes']):
                features = stored[f'x{scale}']
                fraction = stored[f'valid{scale}']
                if features.shape != (*shape, 1024) or fraction.shape != tuple(shape):
                    raise ValueError('Feature/mask/index shape mismatch')
                if features.dtype != np.float16 or not np.isfinite(features).all():
                    raise ValueError('Expected finite FP16 cached features')
                if not np.isfinite(fraction).all() or not ((fraction > 0) & (fraction <= 1)).all():
                    raise ValueError('Stored grids must contain only positive-support cells')
                grids.append(torch.from_numpy(features.copy()))
        return {'grids': grids, 'label': record['label']}


def padded_nodes(shapes):
    return len(shapes) * sum(max(s[k][0] for s in shapes) * max(s[k][1] for s in shapes)
                             for k in range(3))


class BudgetSampler(Sampler):
    """Limit scenes and the sum of padded grid cells across ALL three scales."""
    def __init__(self, records, max_scenes, max_padded_nodes, shuffle, seed):
        self.shapes = [r['shapes'] for r in records]
        self.max_scenes, self.budget = max_scenes, max_padded_nodes
        self.shuffle, self.seed, self.epoch = shuffle, seed, 0
        if not 1 <= max_scenes <= 64 or max_padded_nodes <= 0:
            raise ValueError('Require 1..64 scenes and a positive padded-node budget')
        if any(padded_nodes([s]) > self.budget for s in self.shapes):
            raise ValueError('A single scene exceeds max_padded_nodes; increase the explicit budget')

    def batches(self):
        indices = sorted(range(len(self.shapes)), key=lambda i: (
            math.prod(self.shapes[i][0]), self.shapes[i][0][0] / self.shapes[i][0][1]))
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self.epoch)
            buckets = [indices[i:i + 512] for i in range(0, len(indices), 512)]
            for bucket in buckets:
                rng.shuffle(bucket)
            rng.shuffle(buckets)
            indices = [i for bucket in buckets for i in bucket]
        batches, current = [], []
        for index in indices:
            candidate = current + [index]
            if current and (len(candidate) > self.max_scenes or
                            padded_nodes([self.shapes[i] for i in candidate]) > self.budget):
                batches.append(current)
                current = []
            current.append(index)
        if current:
            batches.append(current)
        if self.shuffle:
            np.random.default_rng(self.seed + self.epoch + 1000003).shuffle(batches)
        return batches

    def __iter__(self):
        yield from self.batches()

    def __len__(self):
        return len(self.batches())


def keep_scenes(scenes):
    return scenes


def microbatches(scenes, max_padding_ratio):
    if max_padding_ratio < 1:
        raise ValueError('max_padding_ratio must be at least 1')
    current = []
    for scene in scenes:
        candidate = current + [scene]
        shapes = [[list(x.shape[:2]) for x in s['grids']] for s in candidate]
        actual = sum(math.prod(shape) for row in shapes for shape in row)
        if current and padded_nodes(shapes) > actual * max_padding_ratio:
            yield current
            current = []
        current.append(scene)
    if current:
        yield current


def collate(scenes, device):
    batch = []
    for k in range(3):
        shapes = [list(s['grids'][k].shape[:2]) for s in scenes]
        height, width = max(s[0] for s in shapes), max(s[1] for s in shapes)
        x = torch.zeros(len(scenes), height, width, 1024, dtype=torch.float16)
        mask = torch.zeros(len(scenes), height, width, dtype=torch.bool)
        for i, (scene, (h, w)) in enumerate(zip(scenes, shapes)):
            x[i, :h, :w] = scene['grids'][k]
            mask[i, :h, :w] = True
        batch.append({'features': x.to(device), 'mask': mask.to(device),
                      'grid_shapes': torch.tensor(shapes, device=device)})
    return batch, torch.tensor([s['label'] for s in scenes], device=device)
