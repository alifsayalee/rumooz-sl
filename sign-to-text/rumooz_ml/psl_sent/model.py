"""Plan section 5: small Transformer encoder with a CTC head (and a reconstruction head for arm SM).

Input (B, T, 191) -> Conv1d(kernel 5, stride 2) halves the time steps -> sinusoidal positions -> 6 pre-norm
Transformer encoder layers (width 256, 4 heads, feed-forward 1024, dropout 0.1) -> LayerNorm ->
  CTC head:            Linear(256, vocab + 1), index 0 = blank ("nothing")
  reconstruction head: Linear(256, 2 * 191), the two input frames behind each output step (pre-training only)
About 5.3 million numbers for 775 signs. Only standard ops (Conv1d, Linear, LayerNorm, attention), so it can
be exported to ONNX; padding is passed as a key padding mask.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .ctc import collapse
from .features import FEAT_DIM

KERNEL, STRIDE, PAD = 5, 2, 2


def out_lengths(lengths: torch.Tensor) -> torch.Tensor:
    return torch.div(lengths + 2 * PAD - KERNEL, STRIDE, rounding_mode="floor") + 1


class SignEncoder(nn.Module):
    def __init__(self, in_dim: int = FEAT_DIM, d_model: int = 256, n_layers: int = 6, n_heads: int = 4,
                 ff: int = 1024, dropout: float = 0.1, max_steps: int = 8192):
        super().__init__()
        self.inp = nn.Conv1d(in_dim, d_model, KERNEL, stride=STRIDE, padding=PAD)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.layers = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        pe = torch.zeros(max_steps, d_model)
        pos = torch.arange(max_steps).float()[:, None]
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x (B, T, F), lengths (B,) -> hidden (B, T', d), out_lengths (B,)."""
        h = self.inp(x.transpose(1, 2)).transpose(1, 2)
        t = h.shape[1]
        h = self.drop(h + self.pe[:t][None])
        ol = out_lengths(lengths)
        pad = torch.arange(t, device=x.device)[None, :] >= ol[:, None]
        h = self.layers(h, src_key_padding_mask=pad)
        return self.norm(h), ol


class SignCTC(nn.Module):
    def __init__(self, n_signs: int, in_dim: int = FEAT_DIM, **kw):
        super().__init__()
        self.in_dim = in_dim
        self.encoder = SignEncoder(in_dim, **kw)
        d = self.encoder.norm.normalized_shape[0]
        self.ctc_head = nn.Linear(d, n_signs + 1)
        self.recon_head = nn.Linear(d, 2 * in_dim)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """-> logits (B, T', n_signs + 1), out_lengths (B,)."""
        h, ol = self.encoder(x, lengths)
        return self.ctc_head(h), ol

    def reconstruct(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """-> (B, 2 T', F): rebuilt input frames (the first T are compared with the input)."""
        h, _ = self.encoder(x, lengths)
        r = self.recon_head(h)
        b, t2, _ = r.shape
        return r.reshape(b, t2 * 2, self.in_dim)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def greedy_decode(logits: torch.Tensor, lengths: torch.Tensor, blank: int = 0) -> list[list[int]]:
    """Best output per step, repeats merged, blanks removed."""
    best = logits.argmax(-1).cpu().numpy()
    ls = lengths.cpu().numpy()
    return [collapse(best[i, :int(ls[i])], blank) for i in range(best.shape[0])]
