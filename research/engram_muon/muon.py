"""Muon optimizer (MomentUm Orthogonalized by Newton-Schulz).

Adapted from the reference implementation used by Moonshot AI's Moonlight
(https://github.com/MoonshotAI/Moonlight/blob/master/examples/muon.py), which is
itself derived from Keller Jordan's Muon (https://github.com/KellerJordan/Muon).

Muon applies orthogonalized SGD-momentum updates to 2D hidden-layer weights.
Embedding tables, the LM head, and all scalar/vector parameters must stay on a
standard optimizer (AdamW); see `build_optimizers` in train.py.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional

import torch


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Newton-Schulz iteration to (approximately) orthogonalize a 2D matrix.

    Uses a quintic iteration whose coefficients maximize the slope at zero.
    The result is not exactly U V^T from the SVD but US'V^T with
    S'_ii ~ Uniform(0.5, 1.5), which is empirically fine for training.
    """
    assert G.ndim == 2, G.ndim
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    if G.size(0) > G.size(1):
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    """Muon over `muon_params`, AdamW over `adamw_params` (single optimizer).

    Args:
        lr: base learning rate; effective update scale is
            ``lr * 0.2 * sqrt(max(n, m))`` for an (n, m) parameter (Moonlight-style
            shape-aware scaling).
        wd: weight decay applied to both branches.
        momentum: SGD momentum for the Muon branch (0.95 recommended).
        nesterov: Nesterov-style momentum (recommended).
        ns_steps: Newton-Schulz iterations (5 is the reference default).
        adamw_betas / adamw_eps: AdamW branch settings.
    """

    def __init__(
        self,
        lr: float = 0.02,
        wd: float = 0.1,
        muon_params: Optional[Iterable[torch.Tensor]] = None,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        adamw_params: Optional[Iterable[torch.Tensor]] = None,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
    ):
        defaults = dict(
            lr=lr,
            wd=wd,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
        )
        params = list(muon_params or [])
        adamw_params = list(adamw_params or [])
        params.extend(adamw_params)
        super().__init__(params, defaults)
        for p in params:
            assert p.ndim == 2, f"Muon/AdamW split got non-2D param {tuple(p.shape)}"
        for p in (muon_params or []):
            self.state[p]["use_muon"] = True
        for p in adamw_params:
            self.state[p]["use_muon"] = False

    @staticmethod
    def adjust_lr_for_muon(lr: float, param_shape: torch.Size) -> float:
        A, B = param_shape[:2]
        return lr * 0.2 * math.sqrt(max(A, B))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["wd"]
            momentum = group["momentum"]

            # ---- Muon branch -------------------------------------------------
            for p in group["params"]:
                if not self.state[p]["use_muon"]:
                    continue
                g = p.grad
                if g is None:
                    continue
                if g.ndim > 2:
                    g = g.view(g.size(0), -1)
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                g = g.add(buf, alpha=momentum) if group["nesterov"] else buf
                u = zeropower_via_newtonschulz5(g, steps=group["ns_steps"])
                adjusted_lr = self.adjust_lr_for_muon(lr, p.shape)
                p.data.mul_(1 - lr * wd)
                p.data.add_(u, alpha=-adjusted_lr)

            # ---- AdamW branch ------------------------------------------------
            beta1, beta2 = group["adamw_betas"]
            eps = group["adamw_eps"]
            for p in group["params"]:
                if self.state[p]["use_muon"]:
                    continue
                g = p.grad
                if g is None:
                    continue
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                    state["moment1"] = torch.zeros_like(g)
                    state["moment2"] = torch.zeros_like(g)
                state["step"] += 1
                step = state["step"]
                buf1 = state["moment1"]
                buf2 = state["moment2"]
                buf1.lerp_(g, 1 - beta1)
                buf2.lerp_(g.square(), 1 - beta2)
                g = buf1 / (eps + buf2.sqrt())
                bias_correction1 = 1 - beta1**step
                bias_correction2 = 1 - beta2**step
                scale = bias_correction1 / bias_correction2**0.5
                p.data.mul_(1 - lr * wd)
                p.data.add_(g, alpha=-lr / scale)

        return loss


def muon_param_names(model: torch.nn.Module) -> tuple[list[str], list[str]]:
    """Split parameter names into Muon (2D hidden) and AdamW (rest) sets.

    Convention (Keller Jordan + Moonlight): Muon for 2D weights of hidden
    layers; AdamW for embeddings, the LM head, and all 1D parameters.
    """
    muon, adamw = [], []
    for name, p in model.named_parameters():
        # Lookup tables (token embedding + Engram hash tables) always use AdamW.
        is_table = any(k in name for k in ("tok_emb", "lm_head", "multi_head_embedding"))
        if p.ndim == 2 and not is_table:
            muon.append(name)
        else:
            adamw.append(name)
    return muon, adamw
