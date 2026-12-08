"""Generate synthetic cached features and run two CPU epochs without DINOv3."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from data import collate
from model import MultiscaleGNN, diffuse
from train import run
from utils import atomic_json, sha256


def check_model():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = MultiscaleGNN()
    assert all(len(branch.blocks) == 2 for branch in (model.fine, *model.coarse))
    shapes = [(3, 5), (2, 3), (1, 2)]
    scene = {'grids': [torch.randn(h, w, 1024).half() for h, w in shapes], 'label': 0}
    other = {'grids': [torch.randn(h + 2, w + 2, 1024).half() for h, w in shapes], 'label': 1}
    single, _ = collate([scene], 'cpu')
    together, labels = collate([scene, other], 'cpu')
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(single)[0], model(together)[0], atol=2e-6, rtol=2e-5)
    model.train()
    torch.nn.functional.cross_entropy(model(together), labels).backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    # Diffusion must preserve constants, including an isolated node.
    for h, w in ((1, 1), (3, 4)):
        x = torch.ones(1, h, w, 5)
        mask = torch.ones(1, h, w, dtype=torch.bool)
        torch.testing.assert_close(diffuse(x, mask, 8), x, atol=0, rtol=0)
    print('Synthetic structure, gradients, padding and diffusion checks passed.')


def main(output):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Choose an empty demo output directory')
    features = output / 'features'
    features.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    records = []
    for number in range(70):
        sid = f'synthetic_{number:03d}'
        # Shared physical extent with different patch spacing.
        height, width = ((1, 1), (33, 67), (65, 49), (17, 129))[number % 4]
        arrays, shapes = {'id': np.asarray(sid)}, []
        for scale in (16, 32, 64):
            h, w = math.ceil(height / scale), math.ceil(width / scale)
            shapes.append([h, w])
            arrays[f'x{scale}'] = rng.normal(size=(h, w, 1024)).astype(np.float16)
            vh = np.clip(height - np.arange(h) * scale, 0, scale) / scale
            vw = np.clip(width - np.arange(w) * scale, 0, scale) / scale
            arrays[f'valid{scale}'] = np.outer(vh, vw).astype(np.float16)
        file = f'{sid}.npz'
        np.savez(features / file, **arrays)
        records.append({'id': sid, 'file': file, 'label': number % 62,
                        'split': 'train' if number < 62 else 'val', 'shapes': shapes})
    (features / 'index.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    atomic_json(features / 'cache.json', {'schema_version': 1, 'synthetic': True,
                'complete': True, 'feature_dim': 1024, 'node_spacing_m': [16, 32, 64],
                'encoder': 'none; random synthetic features'})
    template = Path(__file__).with_name('config.example.json')
    config = json.loads(template.read_text())
    config['data'].update(features='features/index.jsonl', cache_dir='features', output_dir='run')
    config['training'].update(device='cpu', amp='float32', workers=0, epochs=2,
                              max_scenes=8, max_padded_nodes=4096)
    path = output / 'config.json'
    atomic_json(path, config)
    check_model()
    run(path)
    digest = sha256(output / 'run/last.pt')
    run(path, resume=True)
    assert sha256(output / 'run/last.pt') == digest
    run(path, evaluate_only=True)
    print('Synthetic demo completed. These random-data metrics have no experimental meaning.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='demo_output')
    main(parser.parse_args().output)
