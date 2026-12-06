"""Streaming low-RAM FP8-E4M3 quantizer for Qwen4-35B-A3B's 128-shard PLE table.

After ModelOpt exports NVFP4 routed experts, Qwen4's 20B Per-Layer N-gram
Embedding table (`model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0..127.weight`)
remains in BF16 (~41 GB). This script quantizes all 128 shards in-place to
FP8-E4M3 with a single scalar FP32 `weight_scale` (~20 GB total) — matching the
layout expected by vLLM (`--quantization modelopt_mixed`) and SGLang — while
streaming one safetensors shard at a time so host RAM usage stays low.

Optionally, `--from-fp8-dir` can transplant pre-quantized FP8 PLE shards from a
local checkout of `Qwen/Qwen4-35B-A3B-FP8`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from common import PLE_EXPECTED_SHARDS, PLE_PREFIX

FP8_E4M3_MAX = 448.0
PLE_SHARD_RE = re.compile(rf"^{re.escape(PLE_PREFIX)}\.shard_(\d+)\.weight$")
PLE_SCALE_KEY = f"{PLE_PREFIX}.weight_scale"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _find_ple_keys(weight_map: dict[str, str]) -> dict[str, list[str]]:
    """Return mapping of safetensors filename -> sorted list of PLE shard keys."""
    by_shard: dict[str, list[str]] = {}
    matched = 0
    for key, filename in weight_map.items():
        if PLE_SHARD_RE.match(key):
            by_shard.setdefault(filename, []).append(key)
            matched += 1
    if matched == 0:
        raise ValueError(f"No PLE n-gram embedding shards found under prefix {PLE_PREFIX!r}")
    for keys in by_shard.values():
        keys.sort()
    return by_shard


def _update_quant_metadata(export_dir: Path, scale_shard: str) -> None:
    """Update model.safetensors.index.json, hf_quant_config.json, and config.json."""
    index_path = export_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = _load_json(index_path)
        index_data.setdefault("weight_map", {})[PLE_SCALE_KEY] = scale_shard
        _write_json(index_path, index_data)

    hf_quant_path = export_dir / "hf_quant_config.json"
    if hf_quant_path.is_file():
        hq = _load_json(hf_quant_path)
        q = hq.setdefault("quantization", {})
        q["quant_algo"] = "MIXED_PRECISION"
        q.setdefault("quantized_layers", {})[PLE_PREFIX] = {"quant_algo": "FP8"}
        _write_json(hf_quant_path, hq)

    config_path = export_dir / "config.json"
    if config_path.is_file():
        cfg = _load_json(config_path)
        qc = cfg.setdefault("quantization_config", {})
        qc.setdefault("quant_method", "modelopt")
        qc["quant_algo"] = "MIXED_PRECISION"
        qc.setdefault("quantized_layers", {})[PLE_PREFIX] = {"quant_algo": "FP8"}

        groups = qc.setdefault("config_groups", {})
        already_present = any(
            PLE_PREFIX in grp.get("targets", [])
            for grp in groups.values()
            if isinstance(grp, dict)
        )
        if not already_present:
            next_idx = len(groups)
            while f"group_{next_idx}" in groups:
                next_idx += 1
            groups[f"group_{next_idx}"] = {
                "targets": [PLE_PREFIX],
                "weights": {"dynamic": False, "num_bits": 8, "type": "float"},
                "input_activations": {"dynamic": False, "num_bits": 8, "type": "float"},
            }

        ignore = qc.get("ignore")
        if isinstance(ignore, list):
            qc["ignore"] = [
                item for item in ignore if not str(item).startswith(PLE_PREFIX)
            ]
        _write_json(config_path, cfg)


def quantize_ple_in_place(
    export_dir: Path,
    *,
    expected_shards: int = PLE_EXPECTED_SHARDS,
) -> dict:
    """Quantize BF16 PLE shards to FP8-E4M3 with a global scalar weight_scale."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError(
            f"PyTorch >= 2.1 with float8_e4m3fn support is required (found {torch.__version__})"
        )

    index_path = export_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = _load_json(index_path)["weight_map"]
    else:
        shards = sorted(export_dir.glob("*.safetensors"))
        if len(shards) != 1:
            raise ValueError("Multiple shards require model.safetensors.index.json")
        with safe_open(str(shards[0]), framework="pt", device="cpu") as f:
            weight_map = {k: shards[0].name for k in f.keys()}

    if PLE_SCALE_KEY in weight_map:
        return {
            "status": "already_quantized",
            "scale_key": PLE_SCALE_KEY,
            "scale_shard": weight_map[PLE_SCALE_KEY],
        }

    by_shard = _find_ple_keys(weight_map)
    total_ple_tensors = sum(len(v) for v in by_shard.values())
    if expected_shards and total_ple_tensors != expected_shards:
        raise ValueError(
            f"Expected {expected_shards} PLE shard tensors, found {total_ple_tensors}"
        )

    # Pass 1: streaming global absmax across all 128 PLE shard weights.
    global_amax = 0.0
    for shard_name, ple_keys in sorted(by_shard.items()):
        shard_path = export_dir / shard_name
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            for key in ple_keys:
                tensor = handle.get_tensor(key)
                if tensor.dtype == torch.float8_e4m3fn:
                    raise ValueError(f"PLE tensor {key} is already float8_e4m3fn without weight_scale")
                local_max = float(tensor.abs().max().item())
                if local_max > global_amax:
                    global_amax = local_max

    scale_val = max(global_amax / FP8_E4M3_MAX, 1e-12)
    scale_tensor = torch.tensor(scale_val, dtype=torch.float32)

    # Pass 2: rewrite each affected shard atomically, one shard in RAM at a time.
    scale_shard = sorted(by_shard.keys())[0]
    for shard_name, ple_keys in sorted(by_shard.items()):
        ple_set = set(ple_keys)
        shard_path = export_dir / shard_name
        tmp_path = export_dir / f".{shard_name}.fp8tmp"
        new_tensors = {}
        metadata = None
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata()
            for key in handle.keys():
                tensor = handle.get_tensor(key)
                if key in ple_set:
                    scaled = (tensor.to(torch.float32) / scale_val).clamp(
                        -FP8_E4M3_MAX, FP8_E4M3_MAX
                    )
                    new_tensors[key] = scaled.to(torch.float8_e4m3fn)
                else:
                    new_tensors[key] = tensor
        if shard_name == scale_shard:
            new_tensors[PLE_SCALE_KEY] = scale_tensor
        save_file(new_tensors, str(tmp_path), metadata=metadata)
        del new_tensors
        os.replace(tmp_path, shard_path)

    _update_quant_metadata(export_dir, scale_shard)
    return {
        "status": "quantized_ple_fp8",
        "ple_tensors_quantized": total_ple_tensors,
        "global_amax": global_amax,
        "weight_scale": scale_val,
        "scale_shard": scale_shard,
        "shards_rewritten": sorted(by_shard.keys()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_dir", type=Path, help="ModelOpt export directory")
    parser.add_argument(
        "--expected-shards",
        type=int,
        default=PLE_EXPECTED_SHARDS,
        help="Expected count of PLE ngram_embedding.shard_*.weight tensors (0 to skip check)",
    )
    args = parser.parse_args()
    result = quantize_ple_in_place(
        args.export_dir.resolve(),
        expected_shards=args.expected_shards,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
