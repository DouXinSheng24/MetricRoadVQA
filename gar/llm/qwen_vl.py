#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Base MLLM (Qwen2.5-VL) loader. The prompt lives in gar.qa_prompt (single source of truth)."""


def load_model(model_path, device, attn_implementation="sdpa"):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if str(device).startswith("cuda") else torch.float32,
        attn_implementation=attn_implementation,
        trust_remote_code=True,
    )
    model.to(device)
    model.eval()
    return model, processor
