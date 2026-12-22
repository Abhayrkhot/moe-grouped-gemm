"""A drop-in MoE feed-forward module on the grouped GEMM kernels."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from . import moe as _moe


class MoEBlock(nn.Module):
    """Top-k routed SwiGLU experts: router -> softmax -> top-k -> grouped experts -> weighted sum.

    Parameters live in the layouts the kernels read directly (no repacking in forward):
      router  [num_experts, hidden]            (nn.Linear weight)
      w_up    [num_experts, 2 * intermediate, hidden]   gate rows first, then up rows
      w_down  [num_experts, hidden, intermediate]
    """

    def __init__(
        self,
        hidden: int,
        intermediate: int,
        num_experts: int,
        topk: int,
        *,
        norm_topk_prob: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device | str] = None,
    ):
        super().__init__()
        if hidden % 8 or intermediate % 8:
            raise ValueError("hidden and intermediate must be multiples of 8")
        if not 1 <= topk <= num_experts <= 1024:
            raise ValueError("need 1 <= topk <= num_experts <= 1024")
        self.hidden, self.intermediate, self.num_experts, self.topk = hidden, intermediate, num_experts, topk
        self.norm_topk_prob = norm_topk_prob
        self.router = nn.Linear(hidden, num_experts, bias=False, dtype=dtype, device=device)
        self.w_up = nn.Parameter(torch.empty(num_experts, 2 * intermediate, hidden, dtype=dtype, device=device))
        self.w_down = nn.Parameter(torch.empty(num_experts, hidden, intermediate, dtype=dtype, device=device))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for p in (self.router.weight, self.w_up, self.w_down):
            nn.init.normal_(p, std=0.02)

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(topk_ids int32 [T, k], topk_weights float32 [T, k], router probabilities float32 [T, E])."""
        probs = torch.softmax(self.router(x).float(), dim=-1)
        weights, ids = probs.topk(self.topk, dim=-1)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return ids.to(torch.int32), weights, probs

    def forward(self, x: torch.Tensor, return_aux_loss: bool = False):
        shape = x.shape
        flat = x.reshape(-1, self.hidden).contiguous()
        ids, weights, probs = self.route(flat)
        y = _moe.moe(flat, ids, weights, self.w_up, self.w_down).reshape(shape)
        if not return_aux_loss:
            return y
        return y, load_balance_loss(probs, ids, self.num_experts)


def load_balance_loss(probs: torch.Tensor, ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Switch-Transformer auxiliary loss: E * sum_e (fraction of assignments to e) * (mean router prob of e)."""
    counts = torch.zeros(num_experts, device=probs.device, dtype=torch.float32)
    counts.scatter_add_(0, ids.reshape(-1).long(), torch.ones(ids.numel(), device=probs.device))
    frac = counts / ids.numel()
    return num_experts * (frac * probs.mean(dim=0)).sum()
