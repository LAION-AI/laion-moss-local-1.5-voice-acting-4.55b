# MOSS Voice Acting v2 and SFT3 on Apple Silicon

Generate a local 48 kHz WAV or FLAC from the 4.55B Local Transformer checkpoints. This independent MLX implementation runs one utterance at a time. It uses the original BF16 weights, scores audio codes in FP32 by default to reduce ties, and uses MLX-Audio for the original FP32 MOSS Audio Tokenizer v2.

## Quick start

Use a separate environment in this directory on an Apple Silicon Mac. Tested with Python 3.12 on an M5 Max with 64 GiB. Allow about 16 GiB for one checkpoint and its codec, or 24 GiB for both, plus package space. Setup uses curl and checks pinned SHA-256 digests. It fetches only JSON and safetensors files. Model repositories supply no executable code to the runner.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python assets.py v2
python generate.py --model v2 --text 'We finally made it home.' \
  --instruction 'GENERAL: A warm adult feminine voice, relieved and natural, close mic, pristine studio quality.\nSCRIPT:\n(relieved, exhaling) [2.8 seconds duration] We finally made it home.' \
  --frames 35 --seed 777 --output v2.wav
```

For SFT3, run `python assets.py sft3`. It shares the codec and tokenizer. Use either checkpoint alone. All commands accept `--weights DIR` to replace the default `weights/`. After asset setup, generation runs offline.

```sh
python generate.py --model sft3 --text 'Wir sind endlich zu Hause.' \
  --instruction 'GENERAL: relieved.\nSCRIPT:\n(erleichtert) [2.8 seconds duration] Wir sind endlich zu Hause.' \
  --language de --frames 35 --output sft3.wav
```

## Prompting

- Use `--text` for the words to speak and `--instruction` for the performance. File equivalents are `--text-file` and `--instruction-file` (UTF-8). Directions accept literal `\n` or newlines. English is the default.
- v2 keeps the transcript plain. For SFT3, when a `SCRIPT:` block is present, the annotated script is repeated in the model's text field. The structured interface checks that the spoken words and punctuation match the transcript after removing simple parenthesized and bracketed cues. Durations are prompt cues, not enforced timing.
- For an existing SFT3 prompt, use `--prompt-file prompt.txt` instead of structured fields. Supply a single complete `<user_inst>…</user_inst>` block without special tokens or reference audio. This mode encodes the whole chat turn. It can tokenize differently from the structured interface.
- `--reference-wav clip.wav` accepts one mono or stereo clip of 1–15 seconds. Use audio you have permission to use. References are resampled to 48 kHz using SciPy and adjusted toward −20 dBFS with at most 3 dB gain or attenuation. `--raw-reference` skips the level change. Empty directions (`--instruction ''`) are allowed with a reference. Alternatively, `--alias NAME` inserts a speaker name. Neither method guarantees consistent identity.

## Decoding

| Option | v2 | SFT3 |
| --- | --- | --- |
| `--temperature` | 0.8 without a recording, 1.0 with one | 1.0 |
| `--top-k` | 25 | 50 |
| `--top-p` | 0.95 | 0.95 |
| `--repetition-penalty` | 1.1 | 1.0 |
| Default limit without structured `--frames` | 1200 | 340 |

`--frames` requests 2–500 frames at 12.5 frames per second. When set, the default limit is the target plus 45 frames. `--max-frames` overrides the limit (2–4096). A stop head can end the take earlier. Use `--candidates N` to sample consecutive seeds starting at `--seed` (777 by default). The runner decodes the longest take first, breaking ties in seed order. If it is silent in the requested channel layout, the runner tries the next take. If all takes are silent or too short, it reports an error without writing audio. Length does not measure acting quality.

`--greedy` takes argmax for one take and can collapse to silence. Silent output is rejected. `--bf16-heads` scores audio codes in BF16. Precision changes can alter the waveform. Output defaults to mono PCM24. Use `--stereo` to retain both channels or choose a `.flac` extension for FLAC. Peaks over full scale are attenuated. Choose fresh output names. The optional `--metadata` JSON contains transcript, directions, selected seed, audio codes, checkpoint revisions and timing. Treat it as sensitive.

## SFT3 adapters

Pass a local directory with `adapter_config.json` and `adapter_model.safetensors` for each standard SFT3 linear LoRA. No adapter is loaded by default.

```sh
python generate.py --model sft3 --prompt-file prompt.txt \
  --adapter ./adapters/dpo 1.0 --adapter ./adapters/voice 1.0 \
  --adapter ./adapters/emotion 1.5 --output take.flac
```

Each projection adds the scaled low-rank updates at inference time. Different ranks can be combined. Audio output adjustments leave the tied input embeddings unchanged. `model.set_adapters([])` removes the updates. Use compatible SFT3 adapters only. Shape checks cannot establish training provenance. DoRA, per-layer rank patterns and general PEFT support are outside this example.

## Verification

```sh
python -m unittest -v test_mlx
python assets.py v2 --check-only
python assets.py sft3 --check-only
MOSS_WEIGHTS="$PWD/weights" python -m unittest -v test_mlx
python checks.py v2
python checks.py sft3
```

The first suite skips the two-checkpoint test. The numerical checks run a separate FP32 NumPy forward pass on a fixed prompt and forced code history, then compare cached decoding with a full prefix. They share tokenization with MLX and do not establish parity with the official CUDA implementation. Inspect speech for repetition, missing words and changes in speaker or delivery. This is an offline example. It does not implement a streaming server, continuous batching or training.

## Sources and attribution

- [LAION Voice Acting v2](https://huggingface.co/laion/moss-tts-local-transformer-4.55b-voice-acting-v2/tree/1aff170de525ea80ad916f89ce19b61fb2c1d25e) (Apache 2.0) and [LAION SFT3](https://huggingface.co/laion/moss-tts-local-transformer-4.55b-voice-acting-v2-sft3/tree/9e372160fda2ca90aa6e407849fd82914d0cfe73) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The SFT3 card links the adapter families. Check each adapter's terms.
- [OpenMOSS Audio Tokenizer v2](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-v2/tree/f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169) (Apache 2.0) through [MLX-Audio](https://github.com/Neywa-Labs/mlx-audio/tree/v0.6.13) (MIT).
- The prompt packing and generation logic adapt LAION's published conventions, including [Small Acting](https://huggingface.co/laion/Humaneness-Voice-Small-Acting) (CC BY 4.0), to the full-width local architecture. No model or adapter weights are distributed here.
