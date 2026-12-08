"""Extract all three frozen representations; restart safely skips finished scenes."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from encoder import build_encoder, encoder_identity, extract_scale
from utils import atomic_json, load_config, local_file, read_index, resolve, sha256


def run(config_path):
    config, base = load_config(config_path)
    enc = config['encoder']
    manifest = resolve(base, config['data']['images'])
    records = read_index(manifest, 'image')
    output = resolve(base, config['data']['cache_dir'])
    if resolve(base, config['data']['features']) != output / 'index.jsonl':
        raise ValueError('data.features must name cache_dir/index.jsonl')
    identity = dict(encoder_identity(enc, base), schema_version=1, synthetic=False,
                    input_manifest_sha256=sha256(manifest),
                    code_sha256={name: sha256(Path(__file__).with_name(name))
                                 for name in ('encoder.py', 'extract.py', 'utils.py')})
    output.mkdir(parents=True, exist_ok=True)
    metadata = output / 'cache.json'
    if metadata.exists():
        previous = json.loads(metadata.read_text())
        previous.pop('complete', None)
        if previous != identity:
            raise ValueError('Cache identity changed; use a fresh cache_dir')
    elif any(output.iterdir()):
        raise ValueError('Cache directory is nonempty without cache.json')
    # Exclusive local lock prevents two writers from changing the same cache.
    import fcntl
    with (output / '.extract.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(metadata, dict(identity, complete=False))
        device = torch.device(enc['device'])
        model = None
        with (output / 'index.jsonl.tmp').open('w', encoding='utf-8') as index:
            for number, record in enumerate(records):
                image_path = local_file(manifest.parent, record['image'])
                image_hash = sha256(image_path)
                file = output / f'{number:07d}.npz'
                if file.exists():
                    with np.load(file, allow_pickle=False) as saved:
                        if str(saved['id'].item()) != record['id'] or str(saved['image_sha256'].item()) != image_hash:
                            raise ValueError('Existing features differ from input image/id')
                        shapes = [list(saved[f'x{s}'].shape[:2]) for s in (16, 32, 64)]
                else:
                    if model is None:
                        model = build_encoder(enc, base)
                    arrays = {'id': np.asarray(record['id']), 'image_sha256': np.asarray(image_hash)}
                    with Image.open(image_path) as source:
                        image = source.convert('RGB')
                    shapes = []
                    for spacing, gsd in ((16, 1.0), (32, 2.0), (64, 4.0)):
                        x, valid = extract_scale(image, float(record['gsd']), gsd, model,
                                                 enc['tile_batch_size'], device, enc['amp'])
                        arrays[f'x{spacing}'], arrays[f'valid{spacing}'] = x, valid
                        shapes.append(list(x.shape[:2]))
                    with file.with_suffix('.npz.tmp').open('wb') as handle:
                        np.savez(handle, **arrays)
                    os.replace(file.with_suffix('.npz.tmp'), file)
                entry = {key: record[key] for key in ('id', 'label', 'split')}
                entry.update(file=file.name, shapes=shapes)
                index.write(json.dumps(entry) + '\n')
                if (number + 1) % 100 == 0 or number + 1 == len(records):
                    print(f'Extracted {number + 1}/{len(records)} scenes', flush=True)
        os.replace(output / 'index.jsonl.tmp', output / 'index.jsonl')
        atomic_json(metadata, dict(identity, complete=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config.example.json')
    run(parser.parse_args().config)
