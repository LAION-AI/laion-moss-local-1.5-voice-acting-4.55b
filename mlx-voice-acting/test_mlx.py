"""Run with python -m unittest -v test_mlx from this directory."""

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import mlx.core as mx
except ImportError as exc:
    raise unittest.SkipTest("Requires the Apple Silicon example environment") from exc

import numpy as np
import soundfile as sf
from tokenizers import Tokenizer

import assets
from adapters import apply_deltas, load_adapters
from generate import (
    SilentOutput,
    decode_best,
    ranked_candidates,
    reference_audio,
    waveform,
)
from model import (
    Model,
    Take,
    TooShort,
    decoding_options,
    filtered_logits,
    packed_prompt,
    prompt,
    text_field,
)

TAKE = Take(
    "Go now.", "GENERAL: worried\nSCRIPT:\n(anxious) [1.6 seconds duration] Go now.", 20
)


class Recorder:
    def __init__(self):
        self.parts = []

    def encode(self, text, add_special_tokens=False):
        self.parts.append(text)
        return SimpleNamespace(ids=[len(self.parts)])


class Inputs(unittest.TestCase):
    def test_prompt_formats(self):
        for variant in ("v2", "sft3"):
            tok = Recorder()
            ids = prompt(replace(TAKE, alias="Ada", language="de"), tok, variant)
            segments = [tok.parts[i - 1] if i < 100 else i for i in ids.tolist()[0]]
            self.assertEqual(
                segments[:4],
                [151644, "user\n", "<user_inst>\n- Reference(s):\n", "Speaker: Ada"],
            )
            self.assertEqual(
                segments[6:],
                ["\n</user_inst>", 151645, "\n", 151644, "assistant\n", 151669],
            )
            self.assertIn("German", segments[4])
            self.assertIn(TAKE.instruction, segments[4])
            self.assertEqual(
                segments[5],
                TAKE.text
                if variant == "v2"
                else TAKE.instruction.split("SCRIPT:\n")[1],
            )
        with self.assertRaises(ValueError):
            text_field(replace(TAKE, text="Stay."), "sft3")

    def test_full_prompt(self):
        tok = Recorder()
        block = "<user_inst>\n- Text:\nGo now.\n</user_inst>"
        ids = packed_prompt(block, tok)
        self.assertEqual(
            tok.parts,
            ["<|im_start|>user\n" + block + "<|im_end|>\n<|im_start|>assistant\n"],
        )
        self.assertEqual(ids.tolist(), [[1, 151669]])
        with self.assertRaises(ValueError):
            packed_prompt("no template", tok)

    def test_reference_layout(self):
        ref = mx.arange(24).reshape(2, 12)
        rows = prompt(TAKE, Recorder(), "v2", ref)[0].tolist()
        start = next(i for i, r in enumerate(rows) if r[0] == 151669)
        self.assertEqual(
            rows[start + 1 : start + 3], [[151654] + r for r in ref.tolist()]
        )
        self.assertEqual(rows[start + 3], [151670] + [1024] * 12)
        with self.assertRaises(ValueError):
            prompt(replace(TAKE, alias="A"), Recorder(), "v2", ref)

    def test_resample_and_gain(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ref.wav"
            sf.write(path, np.full(24000, 0.01), 24000, subtype="FLOAT")
            raw = reference_audio(path, False)
            adjusted = reference_audio(path, True)
            self.assertEqual(raw.shape, (48000, 1))
            np.testing.assert_allclose(adjusted, raw * 10 ** (3 / 20), rtol=1e-5)
            sf.write(path, np.zeros(24000), 24000)
            with self.assertRaises(ValueError):
                reference_audio(path, True)

    def test_invalid_controls(self):
        for change in (
            {"frames": 501},
            {"frames": 1},
            {"seed": -1},
            {"alias": "a\nb"},
            {"text": " "},
            {"language": "zz"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(TAKE, **change)

    def test_offline_integrity(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("assets.subprocess.run") as run,
        ):
            path = Path(directory)
            with self.assertRaises(FileNotFoundError):
                assets.prepare("v2", path, True)
            (path / "tokenizer.json").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                assets.prepare("sft3", path)
            run.assert_not_called()


class Generation(unittest.TestCase):
    def test_candidates(self):
        def fake(ids, t, **kw):
            if t.seed == 777:
                raise TooShort("short")
            return range({778: 3, 779: 4, 780: 4}[t.seed])

        ranked = ranked_candidates(SimpleNamespace(generate=fake), None, TAKE, 4)
        self.assertEqual([seed for seed, _ in ranked], [779, 780, 778])
        with self.assertRaises(TooShort):
            ranked_candidates(SimpleNamespace(generate=fake), None, TAKE, 1)

    def test_silent_winner_falls_back(self):
        calls = []

        def decode(codes, num_quantizers):
            calls.append(len(codes))
            return mx.full((len(codes) * 3840, 2), 0.0 if len(codes) == 4 else 0.2)

        codec = SimpleNamespace(decode_audio_codes=decode)
        ranked = [(779, range(4)), (778, range(3)), (777, range(2))]
        seed, codes, audio, gain = decode_best(codec, ranked, False)
        self.assertEqual((seed, codes, gain), (778, range(3), 1.0))
        self.assertEqual(calls, [4, 3])
        self.assertEqual(audio.shape, (3 * 3840,))
        np.testing.assert_allclose(audio, 0.2)

    def test_silence_after_downmix_and_stereo(self):
        def decode(codes, num_quantizers):
            return mx.broadcast_to(mx.array([0.5, -0.5]), (len(codes) * 3840, 2))

        codec = SimpleNamespace(decode_audio_codes=decode)
        ranked = [(777, range(3)), (778, range(3))]
        with self.assertRaisesRegex(SilentOutput, "All decoded takes"):
            decode_best(codec, ranked, False)
        self.assertEqual(decode_best(codec, ranked, True)[0], 777)

    def test_malformed_codec_output_is_not_silence(self):
        codec = SimpleNamespace(decode_audio_codes=lambda *a, **kw: mx.zeros((1, 2)))
        with self.assertRaisesRegex(ValueError, "Invalid codec output"):
            decode_best(codec, [(777, range(3)), (778, range(2))], False)

    def test_sampling_defaults(self):
        self.assertEqual(decoding_options("v2", None, False), (0.8, 25, 1.1, 1200))
        self.assertEqual(decoding_options("v2", 35, True), (1.0, 25, 1.1, 80))
        self.assertEqual(decoding_options("sft3", None, False), (1.0, 50, 1.0, 340))

    def test_logits(self):
        _, scores = filtered_logits(mx.array([1.0, 3.0, 2.0, 2.0]), top_k=2, top_p=1.0)
        self.assertEqual(scores.tolist(), [3.0, 2.0, 2.0, -np.inf])
        _, scores = filtered_logits(mx.zeros(4), top_p=0.5)
        self.assertEqual(scores.tolist(), [0.0, 0.0, 0.0, -np.inf])

    def test_stop(self):
        model = object.__new__(Model)
        model.variant = "v2"
        model.text = mx.zeros((1, 2))
        model.backbone = model.talk = lambda x, c: x
        model.stop_logits = lambda h: mx.array([0.0, 1.0])
        with self.assertRaises(TooShort):
            model.generate(mx.array([[0]]), TAKE, greedy=True)

    def test_codec_layout(self):
        stereo = mx.broadcast_to(mx.array([0.0, 0.5]), (7680, 2))
        mono, _ = waveform(stereo, 2, False)
        self.assertEqual(mono.shape, (7680,))
        np.testing.assert_allclose(mono, 0.25)
        self.assertEqual(waveform(stereo, 2, True)[0].shape, (7680, 2))
        with self.assertRaises(ValueError):
            waveform(stereo.T, 2, False)
        with self.assertRaisesRegex(ValueError, "Silent output"):
            waveform(mx.zeros_like(stereo), 2, False)

    def test_mixed_rank_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            specs = []
            for rank in (1, 2):
                path = Path(directory) / str(rank)
                path.mkdir()
                cfg = {
                    "r": rank,
                    "lora_alpha": 2 * rank,
                    "bias": "none",
                    "peft_type": "LORA",
                }
                (path / "adapter_config.json").write_text(json.dumps(cfg))
                base = "base_model.model.audio_lm_heads.0.lora_"
                mx.save_safetensors(
                    str(path / "adapter_model.safetensors"),
                    {
                        base + "A.weight": mx.ones((rank, 2)),
                        base + "B.weight": mx.ones((3, rank)),
                    },
                )
                specs.append((path, 0.5))
            table = mx.ones((3, 2))
            updates = load_adapters(specs, {}, [table])
            x = mx.ones((1, 2))
            base = x @ table.T
            np.testing.assert_allclose(
                np.asarray(apply_deltas(updates["audio_lm_heads.0"], x, base)), 8
            )
            np.testing.assert_allclose(np.asarray(base), 2)
            self.assertEqual(load_adapters([(specs[0][0], 0)], {}, [table]), {})
            with self.assertRaises(ValueError):
                load_adapters(specs, {}, [mx.ones((3, 1))])


@unittest.skipUnless(os.getenv("MOSS_WEIGHTS"), "Set MOSS_WEIGHTS for checkpoint tests")
class Checkpoints(unittest.TestCase):
    def test_both(self):
        root = Path(os.environ["MOSS_WEIGHTS"])
        tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        for name in ("v2", "sft3"):
            with self.subTest(model=name):
                ids = prompt(TAKE, tok, name)
                model = Model(root, name)
                first = model.generate(ids, TAKE)
                second = model.generate(ids, TAKE)
                self.assertEqual(first.tolist(), second.tolist())
                self.assertEqual(first.shape[1], 12)
                self.assertTrue(mx.all((first >= 0) & (first < 1024)).item())
                del model
                mx.clear_cache()
