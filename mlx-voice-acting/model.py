"""LAION MOSS Local Voice Acting v2 and SFT3. Native MLX, single stream."""

import math
import re
import warnings
from dataclasses import dataclass

import mlx.core as mx
from mlx import nn
from tokenizers import Tokenizer

from adapters import apply_deltas, load_adapters

PAD = 1024
NQ = 12


@dataclass(frozen=True)
class Take:
    text: str
    instruction: str
    frames: int | None
    alias: str | None = None
    language: str = "en"
    seed: int = 777

    def __post_init__(self):
        if not self.text.strip():
            raise ValueError("A transcript is required")
        if self.alias is not None and (
            not self.alias.strip()
            or len(self.alias.splitlines()) != 1
            or "\n" in self.alias
            or "\r" in self.alias
        ):
            raise ValueError("Expected one speaker alias")
        if self.language not in ("en", "de") or (
            self.frames is not None and not 2 <= self.frames <= 500
        ):
            raise ValueError("Expected en/de and 2–500 frames")

        if not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be an unsigned 32-bit integer")


def decoding_options(
    variant,
    frames,
    reference,
    temperature=None,
    top_k=None,
    penalty=None,
    max_frames=None,
):
    is_v2 = variant == "v2"
    if temperature is None:
        temperature = 0.8 if is_v2 and not reference else 1.0
    if top_k is None:
        top_k = 25 if is_v2 else 50
    if penalty is None:
        penalty = 1.1 if is_v2 else 1.0
    if max_frames is None:
        max_frames = frames + 45 if frames is not None else (1200 if is_v2 else 340)
    return temperature, top_k, penalty, max_frames


class TooShort(ValueError):
    """The model stopped before two audio frames."""


def packed_prompt(block, tok):
    """SFT3's single user-turn chat template with a generation prefix."""
    content = block.strip()
    if not (content.startswith("<user_inst>") and content.endswith("</user_inst>")):
        raise ValueError("Expected a complete <user_inst> block")
    if "<|" in content:
        raise ValueError(
            "Use structured fields for reference audio, not special tokens"
        )
    chat = f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"
    return mx.array([tok.encode(chat, add_special_tokens=False).ids + [151669]])


class Embeddings:
    """MLX matrices use PyTorch [out, in] storage. Audio heads share embeddings."""

    def __init__(self, weights):
        def require(name, shape):
            tensor = weights[name + ".weight"]
            if tuple(tensor.shape) != shape:
                raise ValueError(f"{name}: {tensor.shape} != {shape}")
            return tensor

        self.text = require("transformer.embed_tokens", (151936, 2560))
        self.audio = [require(f"audio_embeddings.{i}", (1024, 2560)) for i in range(NQ)]
        self.stop = require("local_text_lm_head", (2, 2560))

    def embed(self, rows):
        if rows.ndim != 3 or rows.shape[-1] != NQ + 1:
            raise ValueError("Expected [batch, time, 13]")
        text = self.text[rows[..., 0]]

        for i, table in enumerate(self.audio, 1):
            ids = rows[..., i]
            valid = ids != PAD
            vectors = table[mx.where(valid, ids, 0)] * valid[..., None]
            text = text + vectors
        return text

    def stop_logits(self, hidden):
        return hidden @ self.stop.T

    def code_logits(self, hidden, index):
        if not 0 <= index < NQ:
            raise IndexError(index)
        # Avoid collapsing neighboring logits into BF16 ties before sampling.
        table = self.heads[index]
        y = hidden.astype(table.dtype) @ table.T
        return apply_deltas(self.adapters.get(f"audio_lm_heads.{index}"), hidden, y)


def text_field(t, variant):
    if variant == "v2":
        return t.text
    if variant != "sft3":
        raise ValueError(variant)
    parts = t.instruction.split("SCRIPT:", 1)
    if len(parts) == 1:
        return t.text
    script = parts[1].strip()
    spoken = re.sub(r"\([^()]*\)|\[[^\[\]]*\]", " ", script)
    if " ".join(spoken.split()) != " ".join(t.text.split()):
        raise ValueError(
            "SFT3 SCRIPT and plain transcript differ. Check the spoken words."
        )
    return script


def prompt(t: Take, tok: Tokenizer, variant, reference=None):

    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    lang = {"en": "English", "de": "German"}[t.language]
    fields = [
        ("Instruction", t.instruction.strip() or "None"),
        ("Tokens", t.frames),
        ("Quality", "None"),
        ("Sound Event", "None"),
        ("Ambient Sound", "None"),
        ("Language", lang),
    ]
    suffix = "".join(f"\n- {k}:\n{v}" for k, v in fields) + "\n- Text:\n"
    prefix = [151644] + enc("user\n") + enc("<user_inst>\n- Reference(s):\n")
    suffix_ids = (
        enc(suffix)
        + enc(text_field(t, variant))
        + enc("\n</user_inst>")
        + [151645]
        + enc("\n")
        + [151644]
        + enc("assistant\n")
        + [151669]
    )

    if reference is None:
        return mx.array(
            [
                prefix
                + enc("None" if t.alias is None else f"Speaker: {t.alias}")
                + suffix_ids
            ]
        )
    if t.alias or reference.ndim != 2 or reference.shape[1] != NQ:
        raise ValueError("Expected a reference with 12 codebooks and no alias")

    def rows(ids):
        return mx.concatenate(
            [mx.array(ids)[:, None], mx.full((len(ids), NQ), PAD, dtype=mx.int32)],
            axis=1,
        )

    audio = mx.concatenate(
        [mx.full((len(reference), 1), 151654, dtype=mx.int32), reference], axis=1
    )
    return mx.concatenate(
        [rows(prefix + [151669]), audio, rows([151670] + suffix_ids)], axis=0
    )[None]


def filtered_logits(logits, top_k=50, top_p=0.95):
    """Keep ties at the kth score and the first code crossing the nucleus."""
    order = mx.argsort(-logits)
    sorted_scores = logits[order]
    cutoff = sorted_scores[min(top_k, logits.size) - 1]
    scores = mx.where(sorted_scores >= cutoff, sorted_scores, -mx.inf)
    cumulative = mx.cumsum(mx.softmax(scores))
    remove = mx.concatenate([mx.array([False]), cumulative[:-1] > top_p])
    return order, mx.where(remove, -mx.inf, scores)


def attend(q, k, v, cache, i, dim, local=False):
    # Qwen rotates split halves. The local Talker rotates adjacent pairs.
    n = q.shape[1]
    q, k, v = [x.reshape(1, n, -1, dim).transpose(0, 2, 1, 3) for x in (q, k, v)]
    old = cache.get(i)
    off = old[0].shape[2] if old else 0

    def rope(x):
        return mx.fast.rope(x, dim, traditional=local, base=1e6, scale=1.0, offset=off)

    q, k = rope(q), rope(k)
    if old:
        k, v = [mx.concatenate([a, b], axis=2) for a, b in zip(old, (k, v))]
    cache[i] = k, v
    z = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=dim**-0.5, mask="causal" if n > 1 else None
    )
    return z.transpose(0, 2, 1, 3).reshape(1, n, -1)


class Model(Embeddings):
    def __init__(self, root, variant, bf16_heads=False, adapters=()):
        self.variant = variant
        self.w = mx.load(str(root / f"{variant}.safetensors"))
        if len(self.w) != 425 or any(v.dtype != mx.bfloat16 for v in self.w.values()):
            raise ValueError("Expected the pinned full BF16 checkpoint")
        for layer in range(36):
            prefix = f"transformer.layers.{layer}."
            for key, shape in (
                ("self_attn.q_proj", (4096, 2560)),
                ("self_attn.k_proj", (1024, 2560)),
                ("mlp.up_proj", (9728, 2560)),
            ):
                if self.w[prefix + key + ".weight"].shape != shape:
                    raise ValueError(f"Unexpected shape for {prefix}{key}")
        mx.eval(self.w)
        super().__init__(self.w)
        self.heads = (
            self.audio if bf16_heads else [w.astype(mx.float32) for w in self.audio]
        )
        mx.eval(self.heads)
        self.set_adapters(adapters)

    def set_adapters(self, specs):
        if specs and self.variant != "sft3":
            raise ValueError("Adapters require SFT3")
        self.adapters = load_adapters(specs, self.w, self.heads)

    def linear(self, name, x):
        y = x @ self.w[name + ".weight"].T
        return apply_deltas(self.adapters.get(name), x, y)

    def backbone(self, x, cache):
        w = self.w

        def rms(a, key):
            return mx.fast.rms_norm(a, w[key + ".weight"], 1e-6)

        for i in range(36):
            p = f"transformer.layers.{i}."
            a = p + "self_attn."
            y = rms(x, p + "input_layernorm")
            q, k, v = [self.linear(a + s + "_proj", y) for s in "qkv"]

            q = rms(q.reshape(1, y.shape[1], -1, 128), a + "q_norm")
            k = rms(k.reshape(1, y.shape[1], -1, 128), a + "k_norm")
            z = attend(q, k, v, cache, i, 128)
            x = x + self.linear(a + "o_proj", z)
            y = rms(x, p + "post_attention_layernorm")
            gate = self.linear(p + "mlp.gate_proj", y)
            up = self.linear(p + "mlp.up_proj", y)
            x = x + self.linear(p + "mlp.down_proj", nn.silu(gate) * up)
        return rms(x[:, -1:, :], "transformer.norm")

    def talk(self, x, cache):
        def op(key, z, norm=False):
            p = "local_transformer." + key
            w, b = self.w[p + ".weight"], self.w[p + ".bias"]
            if norm:
                return mx.fast.layer_norm(z, w, b, 1e-6)
            return apply_deltas(self.adapters.get(p), z, mx.addmm(b, z, w.T))

        y = op("h.0.ln_1", x, True)
        q, k, v = mx.split(op("h.0.attn.c_attn", y), 3, axis=-1)
        x = x + op("h.0.attn.c_proj", attend(q, k, v, cache, 0, 80, True))
        y = op("h.0.ln_2", x, True)
        x = x + op("h.0.mlp.fc_out", nn.silu(op("h.0.mlp.fc_in", y)))
        return op("ln_f", x, True)

    def generate(
        self,
        ids,
        t,
        greedy=False,
        temperature=None,
        *,
        top_k=None,
        top_p=0.95,
        penalty=None,
        max_frames=None,
    ):
        mx.random.seed(t.seed)
        temperature, top_k, penalty, max_frames = decoding_options(
            self.variant,
            t.frames,
            ids.ndim == 3,
            temperature,
            top_k,
            penalty,
            max_frames,
        )
        if not (
            1 <= top_k <= 1024
            and 0 < top_p <= 1
            and 0 < temperature <= 3
            and math.isfinite(penalty)
            and penalty > 0
            and 2 <= max_frames <= 4096
        ):
            raise ValueError("Invalid sampling parameters or frame limit")
        x = self.text[ids] if ids.ndim == 2 else self.embed(ids)
        seen = mx.zeros((NQ, 1024), dtype=mx.bool_)
        cache, frames = {}, []
        for _ in range(max_frames):
            # Reset the 12-codebook Talker at every frame. Keep the Qwen cache.
            local = {}
            h = self.talk(self.backbone(x, cache), local)
            stop = self.stop_logits(h).astype(mx.float32)
            # Class 0 emits an audio row, class 1 ends the utterance.
            if (mx.argmax(stop) if greedy else mx.random.categorical(stop)).item():
                break
            codes = []
            for j in range(NQ):
                logits = self.code_logits(h, j).reshape(-1).astype(mx.float32)
                if penalty != 1:
                    logits = mx.where(
                        seen[j],
                        mx.where(logits < 0, logits * penalty, logits / penalty),
                        logits,
                    )
                if greedy:
                    code = mx.argmax(logits)
                else:
                    order, scores = filtered_logits(logits / temperature, top_k, top_p)
                    code = order[mx.random.categorical(scores)]
                codes.append(code)
                if j + 1 < NQ:
                    h = self.talk(self.audio[j][code].reshape(1, 1, -1), local)
            frame = mx.stack(codes).astype(mx.int32)
            if penalty != 1:
                seen = seen | (mx.arange(1024)[None, :] == frame[:, None])
            mx.eval(frame, seen)
            frames.append(frame)
            x = self.embed(
                mx.concatenate([mx.array([151656]), frame]).reshape(1, 1, NQ + 1)
            )
        else:
            warnings.warn("Frame limit reached before the model stopped", stacklevel=2)
        if len(frames) < 2:
            raise TooShort("Stopped before producing two frames")
        return mx.stack(frames)
