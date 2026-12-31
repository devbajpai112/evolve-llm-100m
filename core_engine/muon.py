"""Pure-PyTorch Muon + AdamW Hybrid Optimizer for Evolve-LLM v2.

Applies Newton-Schulz orthogonalized momentum (Muon) to 2D hidden Transformer
weight matrices (attention & FFN projections) and AdamW to embeddings, lm_head,
biases, and RMSNorm/QK-Norm parameters.

Reference: Keller Jordan (modded-nanogpt, 2024–2025).
"""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Tuple

import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compute approximate matrix orthogonalization via 5-step quintic Newton-Schulz."""
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    # Run in float32 on CPU / bf16 or fp32 on CUDA for full numerical stability
    orig_dtype = G.dtype
    X = G.float()
    transposed = False
    if X.size(-2) > X.size(-1):
        X = X.mT
        transposed = True

    # Spectral norm upper bound
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.mT
    return X.to(orig_dtype)


class Muon(Optimizer):
    """Muon optimizer for 2D Transformer hidden matrices (single momentum buffer)."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                if nesterov:
                    g = g.add(buf, alpha=momentum)
                else:
                    g = buf

                if g.ndim >= 2:
                    update = zeropower_via_newtonschulz5(g, steps=ns_steps)
                    # Shape-aware RMS scaling matching standard AdamW update magnitude
                    scale = max(1.0, p.size(-2) / max(1, p.size(-1))) ** 0.5
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr * scale)
                else:
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(g, alpha=-lr)

        return loss


def build_muon_adamw_optimizers(
    model: torch.nn.Module,
    muon_lr: float = 0.02,
    adam_lr: float = 6e-4,
    weight_decay: float = 0.1,
    betas: Tuple[float, float] = (0.9, 0.95),
    device_type: str = "cpu",
) -> Tuple[Muon, torch.optim.AdamW]:
    """Split model parameters cleanly into (Muon optimizer, AdamW optimizer)."""
    muon_params: List[torch.nn.Parameter] = []
    adam_decay: List[torch.nn.Parameter] = []
    adam_nodecay: List[torch.nn.Parameter] = []
    seen = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_emb_or_head = ("embeddings" in name) or ("lm_head" in name)
        if p.ndim == 2 and not is_emb_or_head:
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    muon_opt = Muon(muon_params, lr=muon_lr, weight_decay=weight_decay * 0.1, momentum=0.95, nesterov=True, ns_steps=5)
    adam_groups = [
        {"params": adam_decay, "weight_decay": weight_decay},
        {"params": adam_nodecay, "weight_decay": 0.0},
    ]
    try:
        adam_opt = torch.optim.AdamW(adam_groups, lr=adam_lr, betas=betas, eps=1e-8, fused=(device_type == "cuda"))
    except TypeError:
        adam_opt = torch.optim.AdamW(adam_groups, lr=adam_lr, betas=betas, eps=1e-8)

    return muon_opt, adam_opt
