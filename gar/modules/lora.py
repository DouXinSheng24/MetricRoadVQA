#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Minimal dependency-free LoRA: wrap target nn.Linear modules with a low-rank adapter.
Adapters are kept in fp32 (frozen base may be fp16) so the optimizer stays stable."""
import math
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        self.A = nn.Linear(base.in_features, r, bias=False).to(base.weight.device, torch.float32)
        self.B = nn.Linear(r, base.out_features, bias=False).to(base.weight.device, torch.float32)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        base_out = self.base(x)
        lora = self.B(self.A(self.drop(x).float()))
        return base_out + (self.scale * lora).to(base_out.dtype)


def _wrap_lora(model, names, r, alpha, dropout):
    for n in names:
        parts = n.split("."); parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], LoRALinear(getattr(parent, parts[-1]), r, alpha, dropout))


def add_lora(model, r=16, alpha=32, dropout=0.05, vit=False,
             suffixes=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
    """Wrap LLM linears; optionally also ViT block linears (not visual.merger)."""
    names = [n for n, m in model.named_modules()
             if isinstance(m, nn.Linear) and n.startswith("model.layers") and n.split(".")[-1] in suffixes]
    _wrap_lora(model, names, r, alpha, dropout)
    if not vit:
        return len(names)
    vit_suffixes = {"qkv", "proj", "gate_proj", "up_proj", "down_proj"}
    vit_names = [n for n, m in model.named_modules()
                 if isinstance(m, nn.Linear) and n.startswith("visual.blocks.") and n.split(".")[-1] in vit_suffixes]
    _wrap_lora(model, vit_names, r, alpha, dropout)
    return len(names), len(vit_names)


def add_lora_matching(model, prefixes, r=16, alpha=32, dropout=0.05,
                      suffixes=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
    """Attach LoRA to Linear modules below one of ``prefixes``.

    Qwen-VL stores decoder blocks below ``model.layers`` whereas InternVL and
    LLaVA-OneVision expose them below ``language_model.model.layers``.  Keeping
    the path selection explicit prevents accidentally adapting a vision tower.
    """
    prefixes = tuple(prefixes)
    names = [n for n, m in model.named_modules()
             if isinstance(m, nn.Linear) and n.startswith(prefixes)
             and n.split(".")[-1] in suffixes]
    _wrap_lora(model, names, r, alpha, dropout)
    return len(names)
