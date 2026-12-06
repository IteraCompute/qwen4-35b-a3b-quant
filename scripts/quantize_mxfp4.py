"""Reproducible AutoRound MXFP4 PTQ runner for Qwen/Qwen4-35B-A3B.

Exports a `compressed-tensors` (`--format llm_compressor`) checkpoint compatible
with vLLM across NVIDIA Blackwell (native FP4), NVIDIA Hopper/Ampere (Marlin W4A16),
and AMD MI350X/MI355X (ROCm MXFP4):
- 40 MoE layers' routed experts -> MXFP4 (group_size=32, E2M1 + uint8 E8M0 scale)
- 128-shard 20B PLE n-gram table -> MXFP8 (group_size=32)
- Sensitive layers (MTP, attention, linear_attn, shared_expert, routers,
  hyper-connections, PLE projections/norms, vision encoder, embeddings, lm_head) -> BF16
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from common import (
    AUTOROUND_MIN_VERSION,
    SOURCE_MODEL_ID,
    SOURCE_MODEL_REVISION,
    installed_package_versions,
    sync_companion_files,
    validate_model_id_and_revision,
)

# Verified ignore list matching Qwen4-35B-A3B sensitive non-expert modules.
DEFAULT_IGNORE_LAYERS = ",".join(
    (
        "mtp",
        "self_attn",
        "linear_attn",
        "shared_expert",
        "mlp.gate",
        "shared_expert_gate",
        "hyper_connection",
        "ple.conv1d",
        "ple.key_proj",
        "ple.value_proj",
        "ple.norm_",
        "visual",
        "embed_tokens",
        "lm_head",
    )
)

DEFAULT_LAYER_CONFIG = json.dumps(
    {"ngram_embedding.shard_": {"bits": 8, "data_type": "mx_fp"}},
    separators=(",", ":"),
)


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def resolve_autoround_cli() -> list[str]:
    exe = shutil.which("auto-round")
    if exe:
        return [exe]
    return [sys.executable, "-m", "auto_round"]


def validate_inputs(args: argparse.Namespace) -> None:
    validate_model_id_and_revision(args.model_id, args.revision)
    if args.output_dir.exists() and (
        not args.output_dir.is_dir() or any(args.output_dir.iterdir())
    ):
        raise ValueError(f"Output directory must be absent or empty: {args.output_dir}")
    # Validate layer_config is valid JSON
    json.loads(args.layer_config)


def build_command(args: argparse.Namespace, source_path: Path | str) -> list[str]:
    cmd = resolve_autoround_cli() + [
        "--model_name",
        str(source_path),
        "--scheme",
        "MXFP4",
        "--ignore_layers",
        args.ignore_layers,
        "--layer_config",
        args.layer_config,
        "--format",
        "llm_compressor",
        "--output_dir",
        str(args.output_dir),
        "--disable_torch_compile",
    ]
    if args.mode == "model_free":
        cmd.append("--model_free")
    else:
        cmd.extend(
            [
                "--iters",
                str(args.iters),
                "--nsamples",
                str(args.nsamples),
                "--seqlen",
                str(args.seqlen),
                "--dataset",
                args.dataset,
            ]
        )
    if args.device_map:
        cmd.extend(["--device_map", args.device_map])
    return cmd


def _resolve_default_device_map(explicit: str | None) -> str | None:
    if explicit is not None:
        return explicit
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
    except Exception:
        return "cpu"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=SOURCE_MODEL_ID)
    parser.add_argument("--revision", default=SOURCE_MODEL_REVISION)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Optional pre-downloaded BF16 snapshot directory to avoid duplicate downloads",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("model_free", "tuned"),
        default="model_free",
        help="model_free: streaming zero-calibration RTN MXFP4 (fast, low VRAM, ~99.25% recovery); tuned: gradient-tuned AutoRound",
    )
    parser.add_argument("--ignore-layers", default=DEFAULT_IGNORE_LAYERS)
    parser.add_argument("--layer-config", default=DEFAULT_LAYER_CONFIG)
    parser.add_argument("--iters", type=positive_int, default=50)
    parser.add_argument("--nsamples", type=positive_int, default=128)
    parser.add_argument("--seqlen", type=positive_int, default=2048)
    parser.add_argument("--dataset", default="NeelNanda/pile-10k")
    parser.add_argument("--device-map", default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments and print execution plan without downloads or GPU use",
    )
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.source_dir is not None:
        args.source_dir = args.source_dir.resolve()

    try:
        validate_inputs(args)
        if args.dry_run:
            source_ref = str(args.source_dir) if args.source_dir else "<pinned-HF-snapshot>"
            cmd = build_command(args, source_ref)
            plan = {
                "format": "mxfp4",
                "status": "plan_only",
                "source_model": args.model_id,
                "source_revision": args.revision,
                "autoround_min_version": AUTOROUND_MIN_VERSION,
                "mode": args.mode,
                "ignore_layers": args.ignore_layers,
                "layer_config": json.loads(args.layer_config),
                "command": shlex.join(cmd),
            }
            print(json.dumps(plan, indent=2))
            return

        import torch
        from huggingface_hub import snapshot_download

        if args.source_dir is not None:
            source_path = args.source_dir
            if not (source_path / "config.json").is_file():
                raise ValueError(f"--source-dir is missing config.json: {source_path}")
        else:
            source_path = Path(
                snapshot_download(repo_id=args.model_id, revision=args.revision)
            )

        config_path = source_path / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("quantization_config"):
            raise ValueError("Start from the original unquantized BF16 checkpoint")

        args.device_map = _resolve_default_device_map(args.device_map)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        command = build_command(args, source_path)
        subprocess.run(command, check=True)

        copied_files = sync_companion_files(source_path, args.output_dir)

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        gpu_cap = (
            list(torch.cuda.get_device_capability(0))
            if torch.cuda.is_available()
            else None
        )
        report = {
            "status": "exported_unvalidated",
            "format": "mxfp4",
            "source_model": args.model_id,
            "source_revision": args.revision,
            "source_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "model_type": config.get("model_type"),
            "architectures": config.get("architectures"),
            "mode": args.mode,
            "ignore_layers": args.ignore_layers,
            "layer_config": json.loads(args.layer_config),
            "command": command,
            "copied_companion_files": copied_files,
            "gpu": gpu_name,
            "gpu_capability": gpu_cap,
            "cuda_version": torch.version.cuda,
            "python": sys.version,
            "packages": installed_package_versions(
                ("torch", "transformers", "auto-round", "compressed-tensors", "huggingface-hub", "safetensors")
            ),
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        (args.output_dir / "quantization-run.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print("MXFP4 export complete. Run validate_artifact.py and vLLM inference checks next.")
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"MXFP4 quantization stopped: {error}\n")


if __name__ == "__main__":
    main()
