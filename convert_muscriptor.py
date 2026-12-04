#!/usr/bin/env python3
"""Convert MuScriptor safetensors (+ config.json) to a single GGUF file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    from safetensors.numpy import load_file
except ImportError:
    print("pip install safetensors", file=sys.stderr)
    raise

try:
    from gguf import GGUFWriter, GGMLQuantizationType
except ImportError:
    print("pip install gguf", file=sys.stderr)
    raise


# Short aliases for names that exceed ggml's default 64-char tensor name limit.
# Runtime also builds with GGML_MAX_NAME=128 and accepts either form.
_SHORT_NAMES = {
    "condition_provider.conditioners.self_wav.mel_spec_transform.spectrogram.window":
        "conditioners.self_wav.mel.window",
    "condition_provider.conditioners.self_wav.mel_spec_transform.mel_scale.fb":
        "conditioners.self_wav.mel.fb",
    "condition_provider.conditioners.self_wav.output_proj.weight":
        "conditioners.self_wav.output_proj.weight",
    "condition_provider.conditioners.self_wav.output_proj.bias":
        "conditioners.self_wav.output_proj.bias",
    "condition_provider.conditioners.instrument_group.embed.weight":
        "conditioners.instrument_group.embed.weight",
    "condition_provider.conditioners.dataset_name.embed.weight":
        "conditioners.dataset_name.embed.weight",
}


def remap_key(key: str) -> str | None:
    """Apply the same single-codebook remaps as the Python loader."""
    if key.startswith("emb.0."):
        return "emb." + key[len("emb.0.") :]
    if key.startswith("linears.0."):
        return "linear." + key[len("linears.0.") :]
    if key.startswith("emb.1.") or key.startswith("linears.1."):
        raise ValueError(f"multi-codebook weight not supported: {key}")
    return _SHORT_NAMES.get(key, key)


def to_f32(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.float32:
        return arr
    return arr.astype(np.float32)

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("weights", type=Path, help="model.safetensors or directory containing it")
    ap.add_argument("-o", "--output", type=Path, required=True, help="output .gguf path")
    ap.add_argument("--dtype", choices=("f16", "f32"), default="f16",
                    help="transformer weight dtype (conditioners always f32)")
    ap.add_argument("--config", type=Path, default=None, help="config.json (default: beside weights)")
    args = ap.parse_args()

    weights_path = args.weights
    if weights_path.is_dir():
        candidates = list(weights_path.glob("*.safetensors"))
        if not candidates:
            print(f"no safetensors in {weights_path}", file=sys.stderr)
            return 1
        weights_path = candidates[0]

    config_path = args.config
    if config_path is None:
        config_path = weights_path.parent / "config.json"

    cfg = {"dim": 1024, "num_heads": 16, "num_layers": 24, "card": 1395}
    if config_path.exists():
        with open(config_path) as f:
            loaded = json.load(f)
        for k in ("dim", "num_heads", "num_layers", "card"):
            if k in loaded:
                cfg[k] = int(loaded[k])
    else:
        print(f"warning: no config.json at {config_path}, using defaults {cfg}", file=sys.stderr)

    print(f"loading {weights_path} …")
    state = load_file(str(weights_path))
    remapped = {}
    for k, v in state.items():
        nk = remap_key(k)
        if nk is None:
            continue
        remapped[nk] = v

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(str(args.output), "muscriptor")

    writer.add_string("general.architecture", "muscriptor")
    writer.add_string("general.name", weights_path.stem)
    writer.add_int32("muscriptor.dim", cfg["dim"])
    writer.add_int32("muscriptor.num_heads", cfg["num_heads"])
    writer.add_int32("muscriptor.num_layers", cfg["num_layers"])
    writer.add_int32("muscriptor.card", cfg["card"])
    writer.add_int32("muscriptor.hidden_scale", 4)
    writer.add_float32("muscriptor.max_period", 10000.0)
    writer.add_int32("muscriptor.sample_rate", 16000)
    writer.add_float32("muscriptor.segment_seconds", 5.0)
    writer.add_int32("muscriptor.n_fft", 2048)
    writer.add_int32("muscriptor.hop", 160)
    writer.add_int32("muscriptor.n_mels", 512)
    writer.add_int32("muscriptor.frame_rate", 100)
    writer.add_int32("muscriptor.max_gen_tokens", 2000)
    writer.add_string("muscriptor.vocab", "mt3_full_plus_1001")

    conditioner_prefixes = (
        "condition_provider.",
    )

    n_tensors = 0
    for name, tensor in sorted(remapped.items()):
        arr = to_f32(np.asarray(tensor))
        is_conditioner = name.startswith(conditioner_prefixes)
        use_f16 = (args.dtype == "f16") and not is_conditioner and arr.dtype == np.float32
        # Keep 1-D norms / biases in f32
        if arr.ndim == 1:
            use_f16 = False

        if use_f16:
            arr_f16 = arr.astype(np.float16)
            writer.add_tensor(name, arr_f16, raw_dtype=GGMLQuantizationType.F16)
        else:
            writer.add_tensor(name, arr.astype(np.float32), raw_dtype=GGMLQuantizationType.F32)
        n_tensors += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.output} ({n_tensors} tensors, cfg={cfg})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
