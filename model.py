"""Two MP blocks per scale, physical alignment, 2/8 diffusion and mean pooling."""
from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def masked_mean(features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(features.dtype)
    denominator = weights.sum(dim=(1, 2)).clamp_min_(1.0)
    return (features * weights).sum(dim=(1, 2)) / denominator


class LocalEightNeighbourAttention(nn.Module):
    """Single-head 16D Q/K scoring only on valid existing neighbours, no self edge."""
    def __init__(self, hidden_dim: int, attention_dim: int = 16):
        super().__init__()
        self.query = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.key = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.scale = attention_dim ** -0.5

    def forward(self, features, mask, return_weights=False):
        with torch.autocast(device_type=features.device.type, enabled=False):
            x = features.float()
            q, k = self.query(x), self.key(x)
            h, w = mask.shape[1:]
            kp = F.pad(k.permute(0,3,1,2), (1,1,1,1))
            xp = F.pad(x.permute(0,3,1,2), (1,1,1,1))
            mp = F.pad(mask, (1,1,1,1), value=False)
            offsets = [(dy,dx) for dy in range(3) for dx in range(3) if (dy,dx)!=(1,1)]
            logits, valid = [], []
            for dy,dx in offsets:
                neighbour = kp[:,:,dy:dy+h,dx:dx+w].permute(0,2,3,1)
                logits.append((q*neighbour).sum(-1)*self.scale)
                valid.append(mask & mp[:,dy:dy+h,dx:dx+w])
            valid = torch.stack(valid,dim=-1)
            scores = torch.stack(logits,dim=-1).masked_fill(~valid, -1e9)
            weights = scores.softmax(dim=-1)*valid
            weights = weights/weights.sum(-1,keepdim=True).clamp_min(1e-12)
            context = torch.zeros_like(x)
            for i,(dy,dx) in enumerate(offsets):
                neighbour = xp[:,:,dy:dy+h,dx:dx+w].permute(0,2,3,1)
                context = context + neighbour*weights[...,i,None]
            context = context*mask[...,None]
            return (context,weights) if return_weights else context


class ParameterMatchedBlock(nn.Module):
    def __init__(self, hidden_dim: int, ffn_multiplier: int, dropout: float) -> None:
        super().__init__()
        self.local_attention = LocalEightNeighbourAttention(hidden_dim, 16)
        self.message_norm = nn.LayerNorm(hidden_dim)
        self.self_projection = nn.Linear(hidden_dim, hidden_dim)
        self.context_projection = nn.Linear(hidden_dim, hidden_dim)
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * ffn_multiplier),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * ffn_multiplier, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        spatial_mode: Literal["independent", "local"],
    ) -> torch.Tensor:
        normalized = self.message_norm(features)
        if spatial_mode == "independent":
            context = normalized
        else:
            context = self.local_attention(normalized, mask)
        message = F.gelu(
            self.self_projection(normalized) + self.context_projection(context)
        )
        features = features + self.dropout(message)
        features = features + self.dropout(self.ffn(self.ffn_norm(features)))
        return features * mask.unsqueeze(-1).to(features.dtype)


def laplacian(z, mask):
    """Symmetric W=1/distance^2 on the verified 16m grid; no degree normalization."""
    z = z.float() * mask[..., None]
    h, w = mask.shape[1:]
    zp = F.pad(z.permute(0, 3, 1, 2), (1, 1, 1, 1))
    mp = F.pad(mask[:, None].float(), (1, 1, 1, 1))
    result = torch.zeros_like(z)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == dx == 0:
                continue
            m = mp[:, :, 1+dy:1+dy+h, 1+dx:1+dx+w].permute(0, 2, 3, 1)
            neighbour = zp[:, :, 1+dy:1+dy+h, 1+dx:1+dx+w].permute(0, 2, 3, 1)
            result = result + (z - neighbour) * m / (16.0**2 * (dx*dx+dy*dy))
    return result * mask[..., None]


def diffuse(z, mask, steps):
    with torch.autocast(device_type=z.device.type, enabled=False):
        z = z.float() * mask[..., None]
        for _ in range(steps):
            z = z - (16.0**2 / 12) * laplacian(z, mask)
        return z


def align_metric(z, mask, shapes, fine_mask, spacing):
    """Bilinear interpolation at meter-valued centers, clamped to valid border centers.

    Clamp only at the physical grid boundary; invalid contributors are removed and
    weights renormalized. No feature normalization and no cross-scene operations.
    """
    with torch.autocast(device_type=z.device.type, enabled=False):
        b, h, w = fine_mask.shape
        hc, wc = mask.shape[1:]
        y = (torch.arange(h, device=z.device, dtype=torch.float32) + .5) * 16 / spacing - .5
        x = (torch.arange(w, device=z.device, dtype=torch.float32) + .5) * 16 / spacing - .5
        y = y[None].expand(b, h).clamp_min(0).minimum((shapes[:, 0]-1)[:, None])
        x = x[None].expand(b, w).clamp_min(0).minimum((shapes[:, 1]-1)[:, None])
        grid = torch.stack((2*(x[:, None, :].expand(b,h,w)+.5)/wc-1,
                            2*(y[:, :, None].expand(b,h,w)+.5)/hc-1), dim=-1)
        weights = F.grid_sample(mask[:, None].float(), grid, align_corners=False)
        if not torch.all(weights[:, 0][fine_mask] > 0):
            raise RuntimeError('No valid local coarse contributor for fine node')
        values = F.grid_sample((z.float()*mask[..., None]).permute(0,3,1,2),
                               grid, align_corners=False)
        return (values / weights.clamp_min(1e-12)).permute(0,2,3,1)*fine_mask[..., None]


def constrain_message(message, fine, mask):
    with torch.autocast(device_type=fine.device.type, enabled=False):
        m = message.float() * mask[..., None]
        reference = torch.linalg.vector_norm(fine.float().detach().flatten(1), dim=1)
        norm = torch.linalg.vector_norm(m.flatten(1), dim=1)
        scale = (reference / norm.clamp_min(1e-12)).clamp(max=1)
        return m * scale[:, None, None, None]


class Branch(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_projection = nn.Linear(1024, 128)
        self.input_norm = nn.LayerNorm(128)
        self.blocks = nn.ModuleList([ParameterMatchedBlock(128, 2, .2)])

    def forward(self, x, mask):
        h = self.input_norm(self.input_projection(x.float())) * mask[..., None]
        for block in self.blocks:
            if self.training:
                h = checkpoint(block, h, mask, 'local', use_reentrant=False)
            else:
                h = block(h, mask, 'local')
        return h


class MultiscaleGNN(nn.Module):
    """Input: three padded grids ordered by 16, 32 and 64 m node spacing."""

    def __init__(self):
        super().__init__()
        self.steps = (2, 8)
        self.fine = Branch()
        self.node_mlp = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Dropout(.2))
        self.classifier = nn.Linear(128, 62)
        self.coarse = nn.ModuleList([Branch(), Branch()])
        self.maps = nn.ModuleList([nn.Linear(128, 128), nn.Linear(128, 128)])
        self.gamma_logits = nn.Parameter(torch.full((2,), math.log(2 / 3)))
        # Keep the established seed initialization order: append block 2 last.
        for branch in (self.fine, *self.coarse):
            branch.blocks.append(ParameterMatchedBlock(128, 2, .2))

    def forward(self, batch):
        if len(batch) != 3:
            raise ValueError("Expected three scales ordered as 16, 32, 64 m")
        for scale in batch:
            x, mask = scale['features'], scale['mask']
            if x.ndim != 4 or x.shape[-1] != 1024 or mask.shape != x.shape[:3]:
                raise ValueError("Expected features [B,H,W,1024] and mask [B,H,W]")
            if mask.dtype != torch.bool or not mask.flatten(1).any(1).all():
                raise ValueError("Every scene must contain at least one valid node")
        fine_mask = batch[0]['mask']
        h1 = self.fine(batch[0]['features'], fine_mask)
        h = h1.float()
        gamma = .25 * self.gamma_logits.sigmoid()
        for i, steps in enumerate(self.steps):
            coarse = batch[i + 1]
            message = self.maps[i](self.coarse[i](coarse['features'], coarse['mask']))
            message = align_metric(message, coarse['mask'], coarse['grid_shapes'],
                                   fine_mask, (32, 64)[i])
            message = constrain_message(message, h1, fine_mask)
            if self.training:
                filtered = checkpoint(diffuse, message, fine_mask, steps, use_reentrant=False)
            else:
                filtered = diffuse(message, fine_mask, steps)
            h = h + gamma[i] * filtered
        return self.classifier(masked_mean(self.node_mlp(h), fine_mask))
