"""Fetch only the pinned data files used by the 4.55B MLX runtime."""

import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

DEFAULT_ROOT = Path("weights")
BASE = "laion/moss-tts-local-transformer-4.55b-voice-acting-v2"
REVISIONS = {
    "v2": "1aff170de525ea80ad916f89ce19b61fb2c1d25e",
    "sft3": "9e372160fda2ca90aa6e407849fd82914d0cfe73",
}
HASHES = {
    "v2": "dec264542f015f59475c40f13f01ca6c25627eb518d52f7089a4d89874c5d3a4",
    "sft3": "f22ebff9360adb06672c22e7f45a34b8abec75fdc43c7f77423912edb57b4808",
}
CODEC = "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2"
CODEC_REVISION = "f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169"
SPEECH_URL = f"https://huggingface.co/{BASE}/resolve/{REVISIONS['v2']}"
CODEC_URL = f"https://huggingface.co/{CODEC}/resolve/{CODEC_REVISION}"

FILES = {
    "tokenizer.json": (
        f"{SPEECH_URL}/tokenizer.json",
        "06902d1fb775216338802205886a24bc715ccc606bd872a892e3d3c83ca1b9e2",
    ),
}
for name, digest in {
    "config.json": "aeb9a0e9d88c74bf9fbaa81ee54443d463e09b5f335b3306bb798e282a10e564",
    "model.safetensors.index.json": "912f52f053e04ff7e9abc8f05aa75dfbb40b31c86a0f4ad5c5a36e4aa28a624f",
    "model-00001-of-00003.safetensors": "2d9f9182f17b143a23937feb87c63c08221bd28e685e4bc2fa55dcdce17fcde7",
    "model-00002-of-00003.safetensors": "d4e48106d0254fe3b00ea0707e88fc6aee076993825e108dd9cef847f9db236e",
    "model-00003-of-00003.safetensors": "d0449fe1b0ef1f6045946867148d8166b9a91a58d0feca4a18b641494d0b22da",
}.items():
    FILES[f"codec/{name}"] = (f"{CODEC_URL}/{name}", digest)


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(
                f"SHA-256 mismatch: {path}. Move the file aside before retrying."
            )


def files(variant):
    suffix = "-sft3" if variant == "sft3" else ""
    url = f"https://huggingface.co/{BASE}{suffix}/resolve/{REVISIONS[variant]}/model.safetensors"
    return {**FILES, f"{variant}.safetensors": (url, HASHES[variant])}


def prepare(variant, root, check_only=False):
    for name, (url, digest) in files(variant).items():
        target = root / name
        if target.exists() or check_only:
            verify(target, digest)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                part = Path(tmp) / "data"
                subprocess.run(
                    [
                        "curl",
                        "--fail",
                        "--location",
                        "--proto",
                        "=https",
                        "--retry",
                        "3",
                        "--output",
                        str(part),
                        url,
                    ],
                    check=True,
                )
                verify(part, digest)
                part.rename(target)
        print("Verified", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=REVISIONS)
    parser.add_argument("--weights", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify existing files without downloading",
    )
    args = parser.parse_args()
    prepare(args.variant, args.weights, args.check_only)
