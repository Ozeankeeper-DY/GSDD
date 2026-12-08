"""Small shared helpers; paths in configuration are relative to the config file."""
from __future__ import annotations

import hashlib
import json
import os
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path):
    path = Path(path).resolve()
    return json.loads(path.read_text(encoding='utf-8')), path.parent


def resolve(base, path):
    return (Path(base) / Path(path).expanduser()).resolve()


def local_file(base, relative):
    """Index entries must stay inside their own dataset directory."""
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Index paths must be relative, without parent traversal')
    result = (Path(base) / path).resolve()
    if not result.is_relative_to(Path(base).resolve()):
        raise ValueError('Index path escapes the dataset directory')
    return result


def read_index(path, file_key):
    path = Path(path)
    records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
               if line.strip()]
    seen_ids, seen_files = set(), set()
    for record in records:
        if not isinstance(record['id'], str) or not record['id']:
            raise ValueError('Every sample needs a nonempty string id')
        if record['split'] not in ('train', 'val'):
            raise ValueError('Only explicit train/val splits are accepted')
        if type(record['label']) is not int or not 0 <= record['label'] < 62:
            raise ValueError('Labels must be integers in [0, 61]')
        file = local_file(path.parent, record[file_key])
        if record['id'] in seen_ids or file in seen_files:
            raise ValueError('Duplicate sample id or file, including across train/val')
        seen_ids.add(record['id'])
        seen_files.add(file)
    if {r['split'] for r in records} != {'train', 'val'}:
        raise ValueError('Both train and val must be nonempty')
    return records


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def atomic_save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def capture_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def amp_context(device, amp):
    if amp == 'float32':
        return nullcontext()
    if amp != 'bfloat16' or device.type != 'cuda' or not torch.cuda.is_bf16_supported():
        raise ValueError('bfloat16 requires a supported CUDA device; use float32 for CPU')
    return torch.autocast('cuda', dtype=torch.bfloat16)
