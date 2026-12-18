"""Mini residual network with a factorized from/to policy head and WDL value head.

Matches PLAN.md sections 5.3-5.4 and docs/encoding.md:

* Input: (B, 56, 8, 8) bit planes from the C++ encoder.
* Trunk: stem conv + ``blocks`` pre-activation residual blocks with GroupNorm
  and ReLU (GroupNorm behaves identically in train/eval and with batch size 1).
* Policy head: per-square from/to embeddings whose inner product yields 4096
  from-to logits, plus 4 global promotion biases. The logit for canonical
  policy index ``(promoClass << 12) | (from << 6) | to`` is
  ``base_logits[from * 64 + to] + promo_bias[promoClass - 1]`` (0 for
  non-promotions).
* Value head: 3 logits for loss / draw / win from the side-to-move perspective.
  Search uses Q = P(win) - P(loss).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from .constants import INPUT_PLANES, POLICY_BASE_LOGITS, POLICY_PROMO_CLASSES


@dataclass(frozen=True)
class ModelConfig:
    channels: int = 64
    blocks: int = 4
    embedding: int = 16
    value_channels: int = 16
    value_hidden: int = 64
    groups: int = 8

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        known = {field: data[field] for field in cls.__dataclass_fields__ if field in data}
        return cls(**known)


class ModelOutput(NamedTuple):
    base_logits: torch.Tensor  # (B, 4096) logits for each oriented (from, to) pair
    promo_bias: torch.Tensor  # (4,) or (B, 4) global promotion-class biases
    wdl_logits: torch.Tensor  # (B, 3): loss, draw, win for the side to move


def _group_norm(channels: int, groups: int) -> nn.GroupNorm:
    divisor = max(1, min(groups, channels))
    while channels % divisor != 0:
        divisor -= 1
    return nn.GroupNorm(divisor, channels)


class ResidualBlock(nn.Module):
    """Pre-activation residual block: x + conv(relu(norm(conv(relu(norm(x))))))."""

    def __init__(self, channels: int, groups: int) -> None:
        super().__init__()
        self.norm1 = _group_norm(channels, groups)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = _group_norm(channels, groups)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.norm1(x))
        h = self.conv1(h)
        h = F.relu(self.norm2(h))
        h = self.conv2(h)
        return x + h


class ChessNet(nn.Module):
    """Compact AlphaZero-style network (Mini = 4 blocks x 64 channels)."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        cfg = self.config
        if cfg.channels <= 0 or cfg.blocks < 0 or cfg.embedding <= 0:
            raise ValueError(f"invalid model config: {cfg}")

        self.stem = nn.Conv2d(INPUT_PLANES, cfg.channels, kernel_size=3, padding=1, bias=False)
        self.blocks = nn.ModuleList([ResidualBlock(cfg.channels, cfg.groups) for _ in range(cfg.blocks)])
        self.trunk_norm = _group_norm(cfg.channels, cfg.groups)

        self.from_conv = nn.Conv2d(cfg.channels, cfg.embedding, kernel_size=1)
        self.to_conv = nn.Conv2d(cfg.channels, cfg.embedding, kernel_size=1)
        self.embedding_scale = cfg.embedding**-0.5
        # Global promotion biases (queen, rook, bishop, knight). They start at
        # zero so an untrained network has no promotion preference; unlike
        # zero-initialized embedding projections these receive gradient directly.
        self.promo_bias = nn.Parameter(torch.zeros(POLICY_PROMO_CLASSES))

        self.value_conv = nn.Conv2d(cfg.channels, cfg.value_channels, kernel_size=1)
        self.value_fc1 = nn.Linear(cfg.value_channels * 64, cfg.value_hidden)
        self.value_fc2 = nn.Linear(cfg.value_hidden, 3)

        # Start with low-confidence value logits so the untrained network's
        # search value is near zero rather than an arbitrary random sign.
        nn.init.zeros_(self.value_fc2.weight)
        nn.init.zeros_(self.value_fc2.bias)

    def forward(self, x: torch.Tensor) -> ModelOutput:
        if x.ndim != 4 or x.shape[1] != INPUT_PLANES or x.shape[2:] != (8, 8):
            raise ValueError(f"expected input shape (B, {INPUT_PLANES}, 8, 8), got {tuple(x.shape)}")
        x = x.float()
        h = self.stem(x)
        for block in self.blocks:
            h = block(h)
        h = F.relu(self.trunk_norm(h))

        from_emb = self.from_conv(h).flatten(2)  # (B, K, 64): embedding, square
        to_emb = self.to_conv(h).flatten(2)  # (B, K, 64)
        # Dot product over the embedding dimension: (B, 64 from, K) @ (B, K, 64 to)
        # -> (B, 64 from, 64 to) -> (B, 4096) where column = from * 64 + to.
        base_logits = torch.matmul(from_emb.transpose(1, 2), to_emb).reshape(x.shape[0], POLICY_BASE_LOGITS)
        base_logits = base_logits * self.embedding_scale

        value = F.relu(self.value_conv(h)).flatten(1)
        value = F.relu(self.value_fc1(value))
        wdl_logits = self.value_fc2(value)
        return ModelOutput(base_logits, self.promo_bias, wdl_logits)

    @torch.no_grad()
    def evaluate_indices(
        self, planes: torch.Tensor, legal_indices: torch.Tensor, legal_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (values (B,), probabilities (B, max_legal)) for legal moves."""
        output = self.forward(planes)
        base = output.base_logits.float()
        promo = output.promo_bias.float()
        wdl = output.wdl_logits.float()
        logits = gather_action_logits(base, promo, legal_indices)
        logits = logits.masked_fill(~legal_mask, float("-inf"))
        probabilities = torch.softmax(logits, dim=-1)
        probabilities = torch.nan_to_num(probabilities, nan=0.0)
        values = wdl_to_value(wdl)
        return values, probabilities


def build_model(config: ModelConfig | None = None) -> ChessNet:
    return ChessNet(config or ModelConfig())


def gather_action_logits(
    base_logits: torch.Tensor, promo_bias: torch.Tensor, policy_index: torch.Tensor
) -> torch.Tensor:
    """Gather policy logits for canonical 16-bit policy indices.

    ``policy_index`` holds values in ``[0, 20479]`` (or ``0xFFFF`` padding,
    which callers mask afterwards). Invalid padding maps to in-range dummy
    indices so gathering never fails.
    """
    idx = policy_index.long()
    base_index = idx & 0xFFF
    promo_class = (idx >> 12) & 0x7
    logits = base_logits.float().gather(-1, base_index)
    bias = promo_bias.float()
    if bias.dim() == 1:
        bias = bias.unsqueeze(0)
    bias = bias.expand(base_logits.shape[0], -1)
    promo_index = (promo_class - 1).clamp(min=0, max=POLICY_PROMO_CLASSES - 1)
    gathered_bias = torch.gather(bias, 1, promo_index.reshape(base_logits.shape[0], -1)).reshape(
        promo_index.shape
    )
    return logits + gathered_bias * (promo_class > 0)


def wdl_to_value(wdl_logits: torch.Tensor) -> torch.Tensor:
    """Expected value from WDL logits: P(win) - P(loss) in [-1, 1]."""
    probabilities = torch.softmax(wdl_logits.float(), dim=-1)
    return probabilities[..., 2] - probabilities[..., 0]


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
