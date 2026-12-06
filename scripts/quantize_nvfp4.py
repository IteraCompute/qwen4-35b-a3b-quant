"""Reproducible NVIDIA Model Optimizer NVFP4 PTQ runner for Qwen/Qwen4-35B-A3B.

Workflow:
1. Validates pinned Qwen4 source ID/SHA, Model Optimizer commit, and recipe YAML.
2. Downloads (or reuses `--source-dir`) the unquantized BF16 Qwen4-35B-A3B snapshot.
3. Invokes `examples/hf_ptq/hf_ptq.py` with a Qwen4-specific experts-only NVFP4 W4A4
   recipe (`recipes/nvfp4_experts_local_hessian.yaml` or resumable layerwise export).
4. Streams through exported shards to quantize the 128-shard 20B PLE n-gram table
   to FP8-E4M3 (`scripts/quantize_ple_fp8.py`) so GPU weights fit comfortably on
   a single 32 GB RTX 5090 when PLE is kept in host RAM / disk offload.
5. Ensures all Qwen4 custom tokenizer/processor/license files are present and records
   full provenance in `quantization-run.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from common import (
    MODELOPT_COMMIT,
    PLE_EXPECTED_SHARDS,
    SOURCE_MODEL_ID,
    SOURCE_MODEL_REVISION,
    installed_package_versions,
    sync_companion_files,
    validate_model_id_and_revision,
)
from quantize_ple_fp8 import quantize_ple_in_place

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RECIPE = REPO_ROOT / "recipes" / "nvfp4_experts_local_hessian.yaml"


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def validate_inputs(args: argparse.Namespace) -> tuple[Path, str]:
    validate_model_id_and_revision(args.model_id, args.revision)
    if not args.recipe.is_file():
        raise ValueError(f"Recipe YAML not found: {args.recipe}")

    script = args.modelopt_dir / "examples" / "hf_ptq" / "hf_ptq.py"
    if not script.is_file():
        raise ValueError(
            f"Model Optimizer checkout must contain examples/hf_ptq/hf_ptq.py: {args.modelopt_dir}"
        )

    commit = subprocess.check_output(
        ["git", "-C", str(args.modelopt_dir), "rev-parse", "HEAD"], text=True
    ).strip()
    if not args.allow_any_modelopt_commit and commit != MODELOPT_COMMIT:
        raise ValueError(
            f"Expected Model Optimizer commit {MODELOPT_COMMIT}; got {commit}. "
            "Pass --allow-any-modelopt-commit to override intentionally."
        )

    dirty = subprocess.check_output(
        ["git", "-C", str(args.modelopt_dir), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    ).strip()
    if dirty and not args.allow_any_modelopt_commit:
        raise ValueError("Model Optimizer checkout has tracked modifications")

    if args.offload_folder is not None and args.use_seq_device_map:
        raise ValueError(
            "--offload-folder cannot be combined with --use-seq-device-map in hf_ptq.py"
        )

    if (
        not args.resume
        and args.output_dir.exists()
        and (not args.output_dir.is_dir() or any(args.output_dir.iterdir()))
    ):
        raise ValueError(
            f"Output directory must be absent or empty unless --resume is set: {args.output_dir}"
        )
    return script, commit


def build_command(args: argparse.Namespace, script: Path, source_path: Path | str) -> list[str]:
    cmd = [
        sys.executable,
        str(script),
        "--pyt_ckpt_path",
        str(source_path),
        "--recipe",
        str(args.recipe),
        "--export_path",
        str(args.output_dir),
        "--dataset",
        args.dataset,
        "--calib_size",
        str(args.calib_size),
        "--calib_seq",
        str(args.calib_seq),
        "--batch_size",
        str(args.batch_size),
        "--trust_remote_code",
        "--experts_implementation",
        "eager",
        "--skip_generate",
    ]
    if args.moe_calib_experts_ratio is not None:
        cmd.extend(["--moe_calib_experts_ratio", str(args.moe_calib_experts_ratio)])
    if args.offload_folder is not None:
        cmd.extend(
            [
                "--offload_folder",
                str(args.offload_folder),
                "--max_gpu_memory_gb",
                str(args.max_gpu_memory_gb),
                "--max_cpu_memory_gb",
                str(args.max_cpu_memory_gb),
            ]
        )
    elif args.use_seq_device_map:
        cmd.append("--use_seq_device_map")
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=SOURCE_MODEL_ID)
    parser.add_argument("--revision", default=SOURCE_MODEL_REVISION)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Optional pre-downloaded BF16 snapshot directory to avoid duplicate HF cache copies",
    )
    parser.add_argument("--modelopt-dir", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        default="nemotron-post-training-v3",
        help="ModelOpt supported dataset name (e.g. nemotron-post-training-v3, cnn_dailymail) or local .jsonl path",
    )
    parser.add_argument("--calib-size", type=positive_int, default=512)
    parser.add_argument("--calib-seq", type=positive_int, default=2048)
    parser.add_argument("--batch-size", type=positive_int, default=1)
    parser.add_argument(
        "--moe-calib-experts-ratio",
        type=float,
        default=None,
        help="Optional ModelOpt MoE routing calibration coverage ratio (0..1)",
    )
    parser.add_argument(
        "--offload-folder",
        type=Path,
        default=None,
        help="Accelerate disk-offload folder for single-GPU Colab H100 (e.g. /content/offload)",
    )
    parser.add_argument("--max-gpu-memory-gb", type=positive_int, default=68)
    parser.add_argument("--max-cpu-memory-gb", type=positive_int, default=130)
    parser.add_argument(
        "--use-seq-device-map",
        action="store_true",
        help="Use ModelOpt sequential device map (mutually exclusive with --offload-folder)",
    )
    parser.add_argument(
        "--skip-ple-fp8",
        action="store_true",
        help="Skip post-export FP8-E4M3 quantization of the 128-shard PLE table",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Allow non-empty --output-dir when resuming a layerwise_export recipe",
    )
    parser.add_argument(
        "--allow-any-modelopt-commit",
        action="store_true",
        help="Bypass strict pinned Model Optimizer commit check",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments and print execution plan without downloads or GPU use",
    )
    args = parser.parse_args()
    args.modelopt_dir = args.modelopt_dir.resolve()
    args.recipe = args.recipe.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.source_dir is not None:
        args.source_dir = args.source_dir.resolve()
    if args.offload_folder is not None:
        args.offload_folder = args.offload_folder.resolve()

    try:
        script, modelopt_commit = validate_inputs(args)
        if args.dry_run:
            source_ref = str(args.source_dir) if args.source_dir else "<pinned-HF-snapshot>"
            cmd = build_command(args, script, source_ref)
            plan = {
                "format": "nvfp4",
                "status": "plan_only",
                "source_model": args.model_id,
                "source_revision": args.revision,
                "modelopt_commit": modelopt_commit,
                "recipe": str(args.recipe),
                "dataset": args.dataset,
                "calib_size": args.calib_size,
                "calib_seq": args.calib_seq,
                "quantize_ple_fp8": not args.skip_ple_fp8,
                "command": shlex.join(cmd),
            }
            print(json.dumps(plan, indent=2))
            return

        import torch
        from huggingface_hub import snapshot_download

        if not torch.cuda.is_available():
            raise ValueError("CUDA GPU is required for NVFP4 calibration and export")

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

        if args.offload_folder is not None:
            args.offload_folder.mkdir(parents=True, exist_ok=True)
        args.output_dir.mkdir(parents=True, exist_ok=True)

        command = build_command(args, script, source_path)
        subprocess.run(command, cwd=script.parent, check=True)

        ple_report = None
        if not args.skip_ple_fp8:
            ple_report = quantize_ple_in_place(
                args.output_dir, expected_shards=PLE_EXPECTED_SHARDS
            )

        copied_files = sync_companion_files(source_path, args.output_dir)

        report = {
            "status": "exported_unvalidated",
            "format": "nvfp4",
            "source_model": args.model_id,
            "source_revision": args.revision,
            "source_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "model_type": config.get("model_type"),
            "architectures": config.get("architectures"),
            "modelopt_commit": modelopt_commit,
            "recipe_file": args.recipe.name,
            "recipe_sha256": hashlib.sha256(args.recipe.read_bytes()).hexdigest(),
            "command": command,
            "calibration_dataset": args.dataset,
            "calib_size": args.calib_size,
            "calib_seq": args.calib_seq,
            "ple_fp8_quantization": ple_report,
            "copied_companion_files": copied_files,
            "gpu": torch.cuda.get_device_name(0),
            "gpu_capability": list(torch.cuda.get_device_capability(0)),
            "cuda_version": torch.version.cuda,
            "python": sys.version,
            "packages": installed_package_versions(
                ("torch", "transformers", "nvidia-modelopt", "huggingface-hub", "accelerate", "safetensors")
            ),
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        (args.output_dir / "quantization-run.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print("NVFP4 export complete. Run validate_artifact.py and Blackwell GPU inference checks next.")
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"NVFP4 quantization stopped: {error}\n")


if __name__ == "__main__":
    main()
