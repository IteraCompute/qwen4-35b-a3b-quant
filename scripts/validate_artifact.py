"""Structural preflight validator for IteraCompute NVFP4 and MXFP4 artifacts.

Supports both:
- `qwen4` profile: Qwen4-35B-A3B custom tiktoken/processor files, 30,720 MoE expert
  projections, and 128-shard PLE n-gram table checks.
- `generic` profile: Any dense, hybrid-attention (e.g. Qwen3.5 / Lumine2), VLM,
  Gemma 4, or MoE Transformers safetensors checkpoint exported in vLLM
  `compressed-tensors` (`nvfp4-pack-quantized` or `mxfp4-pack-quantized`).

Checks safetensors headers, tensor offset & scale shape consistency, shard index parity,
co-fused sibling `weight_global_scale` bit-identity, protected BF16 layers, and writes
`SHA256SUMS`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

from common import (
    PLE_PREFIX,
    PROTECTED_TENSOR_PREFIXES,
    QWEN4_REQUIRED_EXPORT_FILES,
)

QUANTIZED_DTYPES = {"U8", "I8", "F8_E4M3", "F8_E5M2"}
FLOAT_UNQUANTIZED_DTYPES = {"BF16", "F16", "F32"}

GENERIC_REQUIRED_FILES = (
    "config.json",
    "quantization-run.json",
    "tokenizer_config.json",
)
GENERIC_TOKENIZER_CANDIDATES = (
    "tokenizer.json",
    "tiktoken.model",
    "tokenizer.model",
    "vocab.json",
)
FUSED_SIBLING_GROUPS: tuple[tuple[str, ...], ...] = (
    ("gate_proj", "up_proj"),
    ("q_proj", "k_proj", "v_proj"),
    ("in_proj_qkv", "in_proj_z"),
)


def read_tensor_header(path: Path) -> dict[str, dict]:
    with path.open("rb") as handle:
        length_bytes = handle.read(8)
        if len(length_bytes) != 8:
            raise ValueError(f"Invalid safetensors header: {path.name}")
        length = struct.unpack("<Q", length_bytes)[0]
        if length > 200_000_000 or length + 8 > path.stat().st_size:
            raise ValueError(f"Invalid safetensors header size: {path.name}")
        header = json.loads(handle.read(length))
    data_size = path.stat().st_size - length - 8
    tensors = {key: value for key, value in header.items() if key != "__metadata__"}
    if not tensors:
        raise ValueError(f"No tensors in {path.name}")
    for name, tensor in tensors.items():
        start, end = tensor["data_offsets"]
        if not 0 <= start < end <= data_size:
            raise ValueError(f"Invalid tensor data range: {name}")
    return tensors


def _read_raw_tensor_bytes(shard_path: Path, tensor_meta: dict) -> bytes:
    with shard_path.open("rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        start, end = tensor_meta["data_offsets"]
        handle.seek(8 + header_len + start)
        return handle.read(end - start)


def detect_format(config: dict) -> str:
    quant = config.get("quantization_config", {})
    method = quant.get("quant_method")
    if method == "modelopt":
        return "nvfp4"
    if method == "compressed-tensors":
        groups = quant.get("config_groups", {})
        if quant.get("format") == "nvfp4-pack-quantized" or any(
            isinstance(g, dict) and g.get("format") == "nvfp4-pack-quantized"
            for g in groups.values()
        ):
            return "nvfp4_ct"
        return "mxfp4"
    raise ValueError(
        f"Unsupported or missing quantization_config.quant_method: {method!r}"
    )


def detect_profile(config: dict, requested_profile: str) -> str:
    if requested_profile != "auto":
        return requested_profile
    model_type = str(config.get("model_type") or "")
    text_model_type = str((config.get("text_config") or {}).get("model_type") or "")
    if model_type.startswith("qwen4") or text_model_type.startswith("qwen4") or not model_type:
        # Empty model_type in synthetic Qwen4 unit tests defaults to qwen4 when Qwen4 companion files exist
        return "qwen4" if (model_type.startswith("qwen4") or text_model_type.startswith("qwen4")) else "auto_files"
    return "generic"


def _check_protected_layers(tensors: dict[str, tuple[str, dict]]) -> list[str]:
    violations = []
    for name, (_, info) in tensors.items():
        if any(name.startswith(prefix) for prefix in PROTECTED_TENSOR_PREFIXES):
            dtype = info.get("dtype")
            if dtype in QUANTIZED_DTYPES or name.endswith(".weight_packed"):
                violations.append(f"{name} ({dtype})")
    return violations


def _check_fused_global_scales(
    directory: Path, tensors: dict[str, tuple[str, dict]], packed_names: list[str]
) -> None:
    """Verify co-fused vLLM sibling projections share bit-identical F32 weight_global_scale."""
    bases = {n.removesuffix(".weight_packed") for n in packed_names}
    checked_groups: set[tuple[str, tuple[str, ...]]] = set()
    for base in sorted(bases):
        if "." not in base:
            continue
        parent, leaf = base.rsplit(".", 1)
        for group in FUSED_SIBLING_GROUPS:
            if leaf in group and (parent, group) not in checked_groups:
                checked_groups.add((parent, group))
                present = [f"{parent}.{m}" for m in group if f"{parent}.{m}" in bases]
                if len(present) > 1:
                    raw_scales = set()
                    for mod in present:
                        gkey = f"{mod}.weight_global_scale"
                        shard_name, meta = tensors[gkey]
                        raw = _read_raw_tensor_bytes(directory / shard_name, meta)
                        raw_scales.add(raw)
                    if len(raw_scales) != 1:
                        raise ValueError(
                            f"Mismatched NVFP4 weight_global_scale across fused vLLM group {parent}.{group}"
                        )


def validate_artifact(
    directory: Path,
    *,
    expected_format: str = "auto",
    require_ple_quantized: bool = True,
    profile: str = "auto",
) -> dict:
    if not (directory / "config.json").is_file():
        if profile in ("auto", "qwen4"):
            raise ValueError("Missing required Qwen4 export file: config.json")
        raise ValueError("Missing required export file: config.json")

    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    resolved_profile = detect_profile(config, profile)
    if resolved_profile == "auto_files":
        resolved_profile = (
            "qwen4"
            if (directory / "encoding_qwen4.py").is_file()
            or not any((directory / c).is_file() for c in ("tokenizer.json", "tokenizer.model", "vocab.json"))
            else "generic"
        )

    if resolved_profile == "qwen4":
        for req_file in QWEN4_REQUIRED_EXPORT_FILES:
            path = directory / req_file
            if not path.is_file():
                raise ValueError(f"Missing required Qwen4 export file: {req_file}")
    else:
        for req_file in GENERIC_REQUIRED_FILES:
            if not (directory / req_file).is_file():
                raise ValueError(f"Missing required export file: {req_file}")
        if not any((directory / cand).is_file() for cand in GENERIC_TOKENIZER_CANDIDATES):
            raise ValueError(
                f"Missing tokenizer payload file (expected one of {GENERIC_TOKENIZER_CANDIDATES})"
            )

    json.loads((directory / "tokenizer_config.json").read_text(encoding="utf-8"))
    json.loads((directory / "quantization-run.json").read_text(encoding="utf-8"))

    detected = detect_format(config)
    if expected_format != "auto":
        if expected_format == "nvfp4" and detected in ("nvfp4", "nvfp4_ct"):
            pass
        elif detected != expected_format:
            raise ValueError(
                f"Expected format {expected_format!r}, detected {detected!r}"
            )

    shards = sorted(directory.glob("*.safetensors"))
    if not shards:
        raise ValueError("No safetensors weight shards found")

    tensors: dict[str, tuple[str, dict]] = {}
    for shard in shards:
        for name, tensor in read_tensor_header(shard).items():
            if name in tensors:
                raise ValueError(f"Duplicate tensor across shards: {name}")
            tensors[name] = (shard.name, tensor)

    index_path = directory / "model.safetensors.index.json"
    if len(shards) > 1 and not index_path.is_file():
        raise ValueError("Multiple safetensors shards require model.safetensors.index.json")
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map")
        if not weight_map or set(weight_map) != set(tensors):
            raise ValueError("Shard index weight_map does not match exported tensors")
        if any(tensors[name][0] != shard for name, shard in weight_map.items()):
            raise ValueError("Shard index references the wrong or missing shard file")

    protected_violations = _check_protected_layers(tensors)
    if protected_violations:
        raise ValueError(
            f"Protected layers were unexpectedly quantized: {protected_violations[:5]}"
        )

    ple_prefix_dot = f"{PLE_PREFIX}.shard_"
    ple_tensors = {
        name: info
        for name, (_, info) in tensors.items()
        if name.startswith(ple_prefix_dot) and name.endswith(".weight")
    }

    if detected == "nvfp4":
        quant = config["quantization_config"]
        if quant.get("quant_algo") not in ("MIXED_PRECISION", "NVFP4"):
            raise ValueError(
                f"Expected NVFP4 or MIXED_PRECISION quant_algo, got {quant.get('quant_algo')!r}"
            )
        hf_quant_path = directory / "hf_quant_config.json"
        if not hf_quant_path.is_file():
            raise ValueError("NVFP4 ModelOpt export requires hf_quant_config.json")
        json.loads(hf_quant_path.read_text(encoding="utf-8"))

        packed = [
            name
            for name, (_, info) in tensors.items()
            if (".mlp.experts." in name if resolved_profile == "qwen4" else True)
            and name.endswith(".weight")
            and info.get("dtype") == "U8"
        ]
        if not packed:
            raise ValueError(
                "No packed uint8 expert weights found; metadata alone does not establish NVFP4 export"
            )
        for name in packed:
            base = name.removesuffix(".weight")
            for suffix in (".weight_scale", ".weight_scale_2"):
                if f"{base}{suffix}" not in tensors:
                    raise ValueError(f"Missing NVFP4 scale tensor: {base}{suffix}")

        if require_ple_quantized and ple_tensors:
            non_fp8 = [
                k for k, info in ple_tensors.items() if info.get("dtype") != "F8_E4M3"
            ]
            if non_fp8:
                raise ValueError(
                    f"Expected FP8-E4M3 PLE shards, found non-FP8 tensors: {non_fp8[:3]}"
                )
            if f"{PLE_PREFIX}.weight_scale" not in tensors:
                raise ValueError(f"Missing scalar PLE scale: {PLE_PREFIX}.weight_scale")

    elif detected == "nvfp4_ct":
        packed = [
            name
            for name, (_, info) in tensors.items()
            if (".mlp.experts." in name if resolved_profile == "qwen4" else True)
            and name.endswith(".weight_packed")
            and info.get("dtype") == "U8"
        ]
        if not packed:
            raise ValueError(
                "No packed uint8 NVFP4 weights (*.weight_packed) found"
            )
        for name in packed:
            base = name.removesuffix(".weight_packed")
            scale_key = f"{base}.weight_scale"
            gscale_key = f"{base}.weight_global_scale"
            if scale_key not in tensors:
                raise ValueError(f"Missing NVFP4-CT scale tensor: {scale_key}")
            if tensors[scale_key][1].get("dtype") != "F8_E4M3":
                raise ValueError(
                    f"Expected F8_E4M3 weight_scale for {scale_key}, got {tensors[scale_key][1].get('dtype')}"
                )
            if gscale_key not in tensors:
                raise ValueError(f"Missing NVFP4-CT global scale tensor: {gscale_key}")
            if resolved_profile == "generic":
                p_shape = tensors[name][1]["shape"]
                s_shape = tensors[scale_key][1]["shape"]
                if len(p_shape) != 2 or len(s_shape) != 2 or p_shape[0] != s_shape[0] or p_shape[1] * 2 != s_shape[1] * 16:
                    raise ValueError(
                        f"NVFP4 shape mismatch for {base}: packed={p_shape}, scale={s_shape}"
                    )

        if resolved_profile == "generic":
            _check_fused_global_scales(directory, tensors, packed)

        if require_ple_quantized and ple_tensors:
            non_fp8 = [
                k for k, info in ple_tensors.items() if info.get("dtype") != "F8_E4M3"
            ]
            if non_fp8:
                raise ValueError(
                    f"Expected FP8-E4M3 PLE shards, found non-FP8 tensors: {non_fp8[:3]}"
                )
            if f"{PLE_PREFIX}.weight_scale" not in tensors:
                raise ValueError(f"Missing scalar PLE scale: {PLE_PREFIX}.weight_scale")
            if config.get("text_config", {}).get("ple_embedding_dtype") != "float8_e4m3fn":
                raise ValueError(
                    "Expected text_config.ple_embedding_dtype == 'float8_e4m3fn' for FP8 PLE"
                )

    else:  # mxfp4 (compressed-tensors)
        packed = [
            name
            for name, (_, info) in tensors.items()
            if (".mlp.experts." in name if resolved_profile == "qwen4" else True)
            and name.endswith(".weight_packed")
            and info.get("dtype") == "U8"
        ]
        if not packed:
            raise ValueError(
                "No packed uint8 MXFP4 weights (*.weight_packed) found"
            )
        for name in packed:
            base = name.removesuffix(".weight_packed")
            scale_key = f"{base}.weight_scale"
            if scale_key not in tensors:
                raise ValueError(f"Missing MXFP4 scale tensor: {scale_key}")
            if resolved_profile == "generic":
                if tensors[scale_key][1].get("dtype") != "U8":
                    raise ValueError(
                        f"Expected U8 E8M0 weight_scale for {scale_key}, got {tensors[scale_key][1].get('dtype')}"
                    )
                p_shape = tensors[name][1]["shape"]
                s_shape = tensors[scale_key][1]["shape"]
                if len(p_shape) != 2 or len(s_shape) != 2 or p_shape[0] != s_shape[0] or p_shape[1] * 2 != s_shape[1] * 32:
                    raise ValueError(
                        f"MXFP4 shape mismatch for {base}: packed={p_shape}, scale={s_shape}"
                    )

        if require_ple_quantized and ple_tensors:
            has_global_ple_scale = f"{PLE_PREFIX}.weight_scale" in tensors
            for k, info in ple_tensors.items():
                if info.get("dtype") not in ("F8_E4M3", "U8"):
                    raise ValueError(
                        f"Expected quantized MXFP8/FP8 PLE shard for {k}, got {info.get('dtype')}"
                    )
                per_shard_scale = k.removesuffix(".weight") + ".weight_scale"
                if not has_global_ple_scale and per_shard_scale not in tensors:
                    raise ValueError(
                        f"Missing PLE scale tensor ({per_shard_scale} or {PLE_PREFIX}.weight_scale)"
                    )
            if has_global_ple_scale and config.get("text_config", {}).get("ple_embedding_dtype") != "float8_e4m3fn":
                raise ValueError(
                    "Expected text_config.ple_embedding_dtype == 'float8_e4m3fn' when using global FP8 PLE scale"
                )

    result = {
        "status": "structural_preflight_passed",
        "profile": resolved_profile,
        "format": detected,
        "weight_shards": len(shards),
        "total_tensors": len(tensors),
        "packed_expert_weights": len(packed),
        "packed_linear_weights": len(packed),
        "ple_shard_tensors": len(ple_tensors),
        "gpu_and_quality_validation": "still_required",
    }
    return result


def write_checksums(directory: Path) -> Path:
    lines = []
    for path in sorted(directory.rglob("*")):
        rel_parts = path.relative_to(directory).parts
        if path.is_file() and path.name != "SHA256SUMS" and not any(p.startswith(".") for p in rel_parts):
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            lines.append(
                f"{digest.hexdigest()}  {path.relative_to(directory).as_posix()}"
            )
    checksum_path = directory / "SHA256SUMS"
    checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checksum_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--format",
        choices=("auto", "nvfp4", "nvfp4_ct", "mxfp4"),
        default="auto",
    )
    parser.add_argument(
        "--profile",
        choices=("auto", "qwen4", "generic"),
        default="auto",
        help="Validation profile (`qwen4` enforces Qwen4-35B-A3B custom files; `generic` validates standard HF models)",
    )
    parser.add_argument(
        "--allow-bf16-ple",
        action="store_true",
        help="Do not fail if PLE n-gram shards are still BF16",
    )
    parser.add_argument(
        "--skip-checksums",
        action="store_true",
        help="Run structural validation without writing SHA256SUMS",
    )
    args = parser.parse_args()
    try:
        result = validate_artifact(
            args.directory.resolve(),
            expected_format=args.format,
            require_ple_quantized=not args.allow_bf16_ple,
            profile=args.profile,
        )
        if not args.skip_checksums:
            write_checksums(args.directory.resolve())
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Artifact preflight failed: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
