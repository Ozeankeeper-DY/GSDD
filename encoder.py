"""Frozen local DINOv3 ViT-L/16 and halo-tile extraction from an RGB crop."""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from utils import amp_context, resolve, sha256


def load_hf_safetensors_into_official_vit(model: torch.nn.Module, path: Path) -> None:
    """Convert the audited HF DINOv3 checkpoint into the official implementation."""
    hf_state = load_file(str(path), device="cpu")
    converted: dict[str, torch.Tensor] = {
        "cls_token": hf_state["embeddings.cls_token"],
        "storage_tokens": hf_state["embeddings.register_tokens"],
        "mask_token": hf_state["embeddings.mask_token"].squeeze(1),
        "patch_embed.proj.weight": hf_state["embeddings.patch_embeddings.weight"],
        "patch_embed.proj.bias": hf_state["embeddings.patch_embeddings.bias"],
        "norm.weight": hf_state["norm.weight"],
        "norm.bias": hf_state["norm.bias"],
    }
    layer_indices = sorted(
        {
            int(key.split(".")[1])
            for key in hf_state
            if key.startswith("layer.") and key.split(".")[1].isdigit()
        }
    )
    for layer_index in layer_indices:
        src = f"layer.{layer_index}"
        dst = f"blocks.{layer_index}"
        converted[f"{dst}.norm1.weight"] = hf_state[f"{src}.norm1.weight"]
        converted[f"{dst}.norm1.bias"] = hf_state[f"{src}.norm1.bias"]
        converted[f"{dst}.norm2.weight"] = hf_state[f"{src}.norm2.weight"]
        converted[f"{dst}.norm2.bias"] = hf_state[f"{src}.norm2.bias"]
        converted[f"{dst}.attn.qkv.weight"] = torch.cat(
            [
                hf_state[f"{src}.attention.q_proj.weight"],
                hf_state[f"{src}.attention.k_proj.weight"],
                hf_state[f"{src}.attention.v_proj.weight"],
            ],
            dim=0,
        )
        q_bias = hf_state[f"{src}.attention.q_proj.bias"]
        converted[f"{dst}.attn.qkv.bias"] = torch.cat(
            [q_bias, torch.zeros_like(q_bias), hf_state[f"{src}.attention.v_proj.bias"]],
            dim=0,
        )
        converted[f"{dst}.attn.proj.weight"] = hf_state[f"{src}.attention.o_proj.weight"]
        converted[f"{dst}.attn.proj.bias"] = hf_state[f"{src}.attention.o_proj.bias"]
        converted[f"{dst}.ls1.gamma"] = hf_state[f"{src}.layer_scale1.lambda1"]
        converted[f"{dst}.ls2.gamma"] = hf_state[f"{src}.layer_scale2.lambda1"]
        converted[f"{dst}.mlp.fc1.weight"] = hf_state[f"{src}.mlp.up_proj.weight"]
        converted[f"{dst}.mlp.fc1.bias"] = hf_state[f"{src}.mlp.up_proj.bias"]
        converted[f"{dst}.mlp.fc2.weight"] = hf_state[f"{src}.mlp.down_proj.weight"]
        converted[f"{dst}.mlp.fc2.bias"] = hf_state[f"{src}.mlp.down_proj.bias"]
    incompatible = model.load_state_dict(converted, strict=False)
    allowed_missing = {"rope_embed.periods"}
    allowed_missing.update(f"blocks.{index}.attn.qkv.bias_mask" for index in layer_indices)
    unexpected = set(incompatible.unexpected_keys)
    missing = set(incompatible.missing_keys) - allowed_missing
    if unexpected or missing:
        raise RuntimeError(
            "HF-to-official DINOv3 conversion mismatch: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )


def encoder_identity(config, base):
    repository = resolve(base, config['repository'])
    weights = resolve(base, config['weights'])
    commit = subprocess.check_output(['git', '-C', str(repository), 'rev-parse', 'HEAD'],
                                     text=True).strip()
    if commit != config['expected_repository_commit']:
        raise ValueError('DINOv3 repository commit differs from configuration')
    subprocess.run(['git', '-C', str(repository), 'diff', '--quiet', 'HEAD', '--', 'dinov3'],
                   check=True)
    digest = sha256(weights)
    if digest != config['expected_weights_sha256']:
        raise ValueError('DINOv3 weight SHA256 differs from configuration')
    return {'encoder': 'DINOv3 ViT-L/16 LVD1689M', 'repository_commit': commit,
            'weights_sha256': digest, 'amp': config['amp'],
            'node_spacing_m': [16, 32, 64], 'feature_dim': 1024,
            'tile_core': 224, 'tile_halo': 32, 'feature_dtype': 'float16'}


def build_encoder(config, base):
    sys.path.insert(0, str(resolve(base, config['repository'])))
    from dinov3.hub.backbones import dinov3_vitl16

    model = dinov3_vitl16(pretrained=False)
    load_hf_safetensors_into_official_vit(model, resolve(base, config['weights']))
    if len(model.blocks) != 24 or model.embed_dim != 1024:
        raise ValueError('Expected DINOv3 ViT-L/16')
    return model.requires_grad_(False).eval().to(torch.device(config['device']))


def prepare_crop(image, source_gsd, target_gsd):
    if not math.isfinite(source_gsd) or source_gsd <= 0:
        raise ValueError('GSD must be a positive finite value in metres/pixel')
    width = max(1, math.floor(image.width * source_gsd / target_gsd + .5))
    height = max(1, math.floor(image.height * source_gsd / target_gsd + .5))
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.BICUBIC, reducing_gap=3.0)
    pixels = np.asarray(image, dtype=np.uint8)
    ny, nx = math.ceil(height / 224), math.ceil(width / 224)
    mode = 'reflect' if min(height, width) > 1 else 'edge'
    padded = np.pad(pixels, ((32, 32 + ny * 224 - height),
                             (32, 32 + nx * 224 - width), (0, 0)), mode=mode)
    return padded, height, width, ny, nx


@torch.inference_mode()
def extract_scale(image, source_gsd, target_gsd, model, tile_batch_size, device, amp):
    if tile_batch_size < 1:
        raise ValueError('tile_batch_size must be positive')
    padded, height, width, ny, nx = prepare_crop(image, source_gsd, target_gsd)
    grid = np.empty((ny * 14, nx * 14, 1024), dtype=np.float16)
    positions = [(y, x) for y in range(ny) for x in range(nx)]
    mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
    for start in range(0, len(positions), tile_batch_size):
        part = positions[start:start + tile_batch_size]
        pixels = np.stack([padded[y * 224:y * 224 + 288, x * 224:x * 224 + 288]
                           for y, x in part])
        inputs = torch.from_numpy(pixels).permute(0, 3, 1, 2).float().div_(255)
        inputs = ((inputs - mean) / std).to(device)
        with amp_context(device, amp):
            tokens = model.forward_features(inputs)['x_norm_patchtokens']
        if tokens.shape != (len(part), 18 * 18, 1024):
            raise ValueError('A 288px tile must produce 18x18 patch tokens')
        cores = tokens.reshape(-1, 18, 18, 1024)[:, 2:16, 2:16].to(torch.float16).cpu().numpy()
        for core, (y, x) in zip(cores, part):
            grid[y * 14:(y + 1) * 14, x * 14:(x + 1) * 14] = core
    gh, gw = math.ceil(height / 16), math.ceil(width / 16)
    grid = np.ascontiguousarray(grid[:gh, :gw])
    if not np.isfinite(grid).all():
        raise FloatingPointError('Nonfinite extracted features')
    vh = np.clip(height - np.arange(gh) * 16, 0, 16).astype(np.float32) / 16
    vw = np.clip(width - np.arange(gw) * 16, 0, 16).astype(np.float32) / 16
    fraction = np.outer(vh, vw).astype(np.float16)
    return grid, fraction
