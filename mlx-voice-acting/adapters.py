"""Weight-only, reversible LoRA for SFT3's linear projections."""

import json
import math
from collections import defaultdict
from pathlib import Path

import mlx.core as mx


def load_adapters(specs, weights, heads):
    """Group the low-rank updates by projection without modifying tied embeddings."""
    targets = {f"audio_lm_heads.{i}": w for i, w in enumerate(heads)}
    for key, w in weights.items():
        if (
            key.startswith(("transformer.layers.", "local_transformer.h."))
            and key.endswith(".weight")
            and w.ndim == 2
        ):
            targets[key.removesuffix(".weight")] = w
    layers = defaultdict(list)
    for directory, strength in specs:
        path = Path(directory)
        cfg = json.loads((path / "adapter_config.json").read_text())
        rank = cfg.get("r", 0)
        unsupported = (
            "use_dora",
            "use_rslora",
            "rank_pattern",
            "alpha_pattern",
            "fan_in_fan_out",
            "modules_to_save",
            "lora_bias",
            "alora_invocation_tokens",
        )
        if (
            cfg.get("peft_type") != "LORA"
            or cfg.get("bias") != "none"
            or any(cfg.get(key) for key in unsupported)
            or not isinstance(rank, int)
            or rank < 1
        ):
            raise ValueError(f"Expected a plain SFT3 linear LoRA in {path}")
        scale = float(strength) * float(cfg["lora_alpha"]) / rank
        if not math.isfinite(scale):
            raise ValueError("Invalid adapter strength")
        tensors = mx.load(str(path / "adapter_model.safetensors"))
        if not tensors:
            raise ValueError(f"Empty LoRA in {path}")
        pending = set(tensors)
        while pending:
            key = min(pending)
            suffix = ".lora_A.weight"
            if not key.endswith(suffix):
                raise ValueError(f"Unexpected adapter tensor: {key}")
            prefix = key.removesuffix(suffix)
            other = prefix + ".lora_B.weight"
            name = prefix.removeprefix("base_model.model.")
            if name not in targets or other not in pending:
                raise ValueError(f"Unknown or incomplete LoRA target: {name}")
            a, b = tensors[key], tensors[other]
            out_dim, in_dim = targets[name].shape
            if a.shape != (rank, in_dim) or b.shape != (out_dim, rank):
                raise ValueError(f"Incompatible LoRA shape: {name}")
            if scale:
                layers[name].append((a.astype(mx.float32), b.astype(mx.float32), scale))
            pending.difference_update([key, other])
    return dict(layers)


def apply_deltas(updates, x, y):
    if not updates:
        return y
    value = y.astype(mx.float32)
    for a, b, scale in updates:
        value = value + ((x.astype(mx.float32) @ a.T) @ b.T) * scale
    return value.astype(y.dtype)
