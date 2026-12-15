"""Unsupervised test-time adaptation (AdaBN, Li et al. 2016) for the torch nets.

BatchNorm layers keep the mean and variance of the training sessions. A new session on another
surface (desk, lap, towel) shifts those statistics, so the layers normalise with the wrong numbers.
AdaBN re-estimates them on the unlabelled windows of the session being read and changes nothing
else. It needs no label, so an attacker can do the same on a victim's recording.

Measured on the 7 gyro sessions, leave one session out, rescnn+aug, 3 seeds: top-1 67.8% → 70.2%.
The gain sits on the sessions whose surface differs from most of the training (towel +6 points),
and is about zero or slightly negative on the others.
"""

from __future__ import annotations

import copy

import torch
from torch import nn

BATCH = 256


@torch.no_grad()
def adapted(net: nn.Module, xt: torch.Tensor) -> nn.Module:
    """Copy of net whose BatchNorm statistics are the cumulative mean/variance over xt (n, C, L)."""
    out = copy.deepcopy(net)
    for mod in out.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.reset_running_stats()
            mod.momentum = None  # cumulative average: every window weighs the same
    out.train()  # BatchNorm updates its running stats only in train mode; no gradient is taken
    for i in range(0, len(xt), BATCH):
        if len(xt[i:i + BATCH]) > 1:
            out(xt[i:i + BATCH])
    return out.eval()
