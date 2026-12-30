"""Offline MLX inference for LAION MOSS Voice Acting v2 and SFT3."""

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
from tokenizers import Tokenizer

from assets import CODEC_REVISION, DEFAULT_ROOT, REVISIONS, files
from model import (
    Model,
    Take,
    TooShort,
    decoding_options,
    packed_prompt,
    prompt,
    text_field,
)

RATE = 48000


def reference_audio(path, normalize):
    with sf.SoundFile(path) as src:
        if src.channels not in (1, 2) or not 1 <= src.frames / src.samplerate <= 15:
            raise ValueError("Use a 1–15 second mono or stereo recording")
        samples = src.read(dtype="float32", always_2d=True)
        rate = src.samplerate
    if not np.isfinite(samples).all() or np.max(abs(samples)) < 1e-5:
        raise ValueError("Invalid or silent reference")
    if rate != RATE:
        from scipy.signal import resample_poly

        common = math.gcd(RATE, rate)
        samples = resample_poly(samples, RATE // common, rate // common, axis=0)
    if normalize:
        db = 10 * np.log10(np.mean(samples**2) + 1e-9)
        samples *= 10 ** (np.clip(-20 - db, -3, 3) / 20)
    return samples


def ranked_candidates(model, ids, take, candidates, **sampling):
    """Rank compact code sequences by length, keeping seed order for ties."""
    if candidates < 1 or take.seed + candidates > 2**32:
        raise ValueError("Invalid candidate count or seed range")
    ranked = []
    for seed in range(take.seed, take.seed + candidates):
        try:
            codes = model.generate(ids, replace(take, seed=seed), **sampling)
        except TooShort:
            continue
        ranked.append((seed, codes))
    if not ranked:
        raise TooShort("All takes stopped before two audio frames")
    return sorted(ranked, key=lambda item: len(item[1]), reverse=True)


class SilentOutput(ValueError):
    """The decoded take is silent in the requested channel layout."""


def decode_best(codec, ranked, keep_stereo):
    """Decode only as many takes as needed. Propagate genuine codec errors."""
    for seed, codes in ranked:
        stereo = codec.decode_audio_codes(codes, num_quantizers=12)
        try:
            wave, gain = waveform(stereo, len(codes), keep_stereo)
        except SilentOutput:
            continue
        return seed, codes, wave, gain
    raise SilentOutput(
        "All decoded takes were silent. Try sampling or a different seed."
    )


def waveform(stereo, frames, keep_stereo):
    wave = np.asarray(stereo.astype(mx.float32))
    if wave.shape != (frames * 3840, 2) or not np.isfinite(wave).all():
        raise ValueError(f"Invalid codec output {wave.shape}")
    if not keep_stereo:
        wave = wave.mean(axis=1)
    peak = float(np.max(np.abs(wave)))
    if peak < 1e-5:
        raise SilentOutput(
            "Silent output. Try sampling without --greedy or change the seed."
        )
    gain = 0.99 / peak if peak > 1 else 1.0
    return wave * gain, gain


def render(args, take):
    from mlx_audio.codec.models.moss_audio_tokenizer import MossAudioTokenizer

    root = args.weights.resolve()
    for name in files(args.model):
        if not (root / name).is_file():
            raise FileNotFoundError(
                f"Missing {name}. Run assets.py for {args.model} first."
            )
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    codec = ref = None
    if args.reference_wav:
        samples = reference_audio(args.reference_wav, not args.raw_reference)
        codec = MossAudioTokenizer.from_pretrained(root / "codec")
        ref = codec.encode_audio(samples, sample_rate=RATE, num_quantizers=12)
        mx.eval(ref)
    ids = (
        packed_prompt(take.text, tok)
        if args.prompt_file
        else prompt(take, tok, args.model, ref)
    )
    model = Model(root, args.model, args.bf16_heads, args.adapter)
    start = time.perf_counter()
    sampling = {
        "greedy": args.greedy,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "penalty": args.repetition_penalty,
        "max_frames": args.max_frames,
    }
    ranked = ranked_candidates(model, ids, take, args.candidates, **sampling)
    mx.eval([codes for _, codes in ranked])
    elapsed = time.perf_counter() - start
    del model
    mx.clear_cache()
    if codec is None:
        codec = MossAudioTokenizer.from_pretrained(root / "codec")
    seed, codes, wave, gain = decode_best(codec, ranked, args.stereo)
    return wave, {
        "variant": args.model,
        "revision": REVISIONS[args.model],
        "codec": CODEC_REVISION,
        "code_head_dtype": "bf16" if args.bf16_heads else "fp32",
        "take": asdict(take),
        "packed_text": take.text if args.prompt_file else text_field(take, args.model),
        "reference_sha256": hashlib.sha256(args.reference_wav.read_bytes()).hexdigest()
        if args.reference_wav
        else None,
        "raw_reference": args.raw_reference,
        "stereo": args.stereo,
        "adapters": [(Path(path).name, float(scale)) for path, scale in args.adapter],
        "selected_seed": seed,
        "candidates": args.candidates,
        **sampling,
        "tokens": ids.shape[1],
        "codes": codes.tolist(),
        "gain": gain,
        "generation_seconds": elapsed,
        "peak_mlx_gib": mx.get_peak_memory() / 2**30,
    }


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--model", choices=REVISIONS, required=True)
    for name in ("text", "instruction"):
        group = p.add_mutually_exclusive_group()
        group.add_argument("--" + name)
        group.add_argument("--" + name + "-file", type=Path)
    p.add_argument(
        "--prompt-file",
        type=Path,
        help="Complete SFT3 <user_inst> block without reference audio",
    )
    voice = p.add_mutually_exclusive_group()
    voice.add_argument("--alias")
    voice.add_argument("--reference-wav", type=Path)
    p.add_argument(
        "--raw-reference",
        action="store_true",
        help="Skip reference loudness adjustment",
    )
    p.add_argument(
        "--adapter",
        nargs=2,
        action="append",
        default=[],
        metavar=("DIR", "SCALE"),
        help="Local SFT3 LoRA. Repeat for multiple adapters.",
    )
    p.add_argument("--language", choices=("en", "de"))
    p.add_argument(
        "--frames", type=int, help="Prompt duration at 12.5 frames per second"
    )
    p.add_argument("--max-frames", type=int, help="Hard generation limit")
    p.add_argument("--seed", type=int, default=777)
    p.add_argument(
        "--candidates",
        type=int,
        default=1,
        help="Keep the longest non-silent sampled take",
    )
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--bf16-heads", action="store_true")
    p.add_argument("--temperature", type=float)
    p.add_argument("--top-k", type=int)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float)
    p.add_argument("--stereo", action="store_true")
    p.add_argument(
        "--metadata",
        action="store_true",
        help="Write a JSON sidecar including transcript, prompt and codes",
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if (
        a.output.suffix.lower() not in (".wav", ".flac")
        or a.output.exists()
        or (a.metadata and a.output.with_suffix(".json").exists())
    ):
        p.error("Choose a fresh WAV or FLAC path")
    if a.greedy and a.candidates != 1:
        p.error("Greedy decoding produces just one take")
    if a.raw_reference and not a.reference_wav:
        p.error("--raw-reference requires --reference-wav")
    if a.adapter and a.model != "sft3":
        p.error("Adapters require SFT3")

    def read(key):
        path = getattr(a, key + "_file")
        return (
            path.read_text(encoding="utf-8").rstrip("\n") if path else getattr(a, key)
        )

    if a.prompt_file:
        if a.model != "sft3" or any(
            v is not None
            for v in (
                a.text,
                a.text_file,
                a.instruction,
                a.instruction_file,
                a.alias,
                a.reference_wav,
                a.frames,
                a.language,
            )
        ):
            p.error("Use --prompt-file alone in place of structured SFT3 fields")
        text = a.prompt_file.read_text(encoding="utf-8")
        instruction = ""
    else:
        text = read("text")
        instruction = read("instruction")
        if (
            not text
            or instruction is None
            or (not instruction.strip() and not a.reference_wav)
        ):
            p.error(
                "Provide a transcript and directions. Empty directions require reference audio."
            )
        instruction = instruction.replace("\\n", "\n")
    t = Take(text, instruction, a.frames, a.alias, a.language or "en", a.seed)
    if not a.prompt_file:
        text_field(t, a.model)
    a.temperature, a.top_k, a.repetition_penalty, a.max_frames = decoding_options(
        a.model,
        t.frames,
        bool(a.reference_wav),
        a.temperature,
        a.top_k,
        a.repetition_penalty,
        a.max_frames,
    )
    return a, t


def main():
    a, t = arguments()
    start = time.perf_counter()
    wave, meta = render(a, t)
    out = a.output
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        sf.write(stream, wave, RATE, format=out.suffix[1:].upper(), subtype="PCM_24")
    meta["total_seconds"] = time.perf_counter() - start
    if a.metadata:
        with out.with_suffix(".json").open("x", encoding="utf-8") as stream:
            json.dump(meta, stream, indent=2, ensure_ascii=False)
    print(
        f"{out} | seed {meta['selected_seed']} | {len(wave) / RATE:.2f}s audio | {meta['total_seconds']:.2f}s elapsed | {meta['peak_mlx_gib']:.2f} GiB MLX peak"
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, sf.LibsndfileError) as exc:
        raise SystemExit(str(exc)) from exc
