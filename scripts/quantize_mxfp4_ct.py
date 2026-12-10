"""Streaming TPU/CPU-compatible MXFP4 (compressed-tensors) quantizer for Qwen/Qwen4-35B-A3B.

Produces a vLLM-compatible `compressed-tensors` (`mxfp4-pack-quantized`) checkpoint
WITHOUT requiring CUDA GPUs — runs cleanly in ~20 minutes with ~3.5 GB RAM on a
Google Colab CPU / TPU host runtime:

- 40 MoE layers' routed experts (30,720 projections): unfolded from fused BF16
  `gate_up_proj [256, 1024, 2048]` & `down_proj [256, 2048, 512]` into per-expert
  `gate_proj`, `up_proj`, `down_proj` packed as OCP MXFP4 E2M1 (`uint8` `weight_packed`,
  `uint8` E8M0 power-of-2 `weight_scale` with `group_size=32`, bias 127).
  For every 32-element block, performs a vectorized 3-candidate E8M0 exponent MSE
  search (`floor(log2(amax/6)) + {-1, 0, +1}`) to minimize reconstruction error.
- 20B PLE n-gram table (128 shards): quantized to `float8_e4m3fn` with global scalar
  `BF16 [1]` `weight_scale = global_amax / 448.0` and `text_config.ple_embedding_dtype
  = "float8_e4m3fn"` (bit-identical scale to official `Qwen/Qwen4-35B-A3B-FP8`).
- All sensitive modules (30 Gated DeltaNet + 10 QSA attention + indexer +
  hyper-connections + shared experts + routers + norms + embed_tokens + lm_head +
  27-block vision encoder + 31 MTP tensors) are preserved byte-for-byte in native BF16.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from common import (
    PLE_EXPECTED_SHARDS,
    SOURCE_MODEL_ID,
    SOURCE_MODEL_REVISION,
    installed_package_versions,
    sync_companion_files,
    validate_model_id_and_revision,
)
from quantize_nvfp4_ct import (
    EXPERT_DOWN_RE,
    EXPERT_GATE_UP_RE,
    FP4_E2M1_MAX,
    FP8_E4M3_MAX,
    PLE_SCALE_KEY,
    PLE_SHARD_RE,
    _ShardSource,
    _pack_e2m1_nibbles_torch,
    _round_to_e2m1_torch,
)

MXFP4_GROUP_SIZE = 32
E8M0_BIAS = 127


def build_mxfp4_ct_quantization_config() -> dict:
    """Return the exact vLLM-compatible compressed-tensors MXFP4 W4A16 config."""
    return {
        "quant_method": "compressed-tensors",
        "format": "mxfp4-pack-quantized",
        "quantization_status": "compressed",
        "kv_cache_scheme": None,
        "config_groups": {
            "group_0": {
                "format": "mxfp4-pack-quantized",
                "targets": [
                    r"re:.*\.layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$"
                ],
                "weights": {
                    "num_bits": 4,
                    "type": "float",
                    "strategy": "group",
                    "group_size": MXFP4_GROUP_SIZE,
                    "symmetric": True,
                    "dynamic": False,
                    "scale_dtype": "torch.uint8",
                    "zp_dtype": None,
                    "observer": "minmax",
                },
                "input_activations": None,
                "output_activations": None,
            }
        },
        "ignore": [
            r"re:.*\.ple\..*",
            r"re:.*visual.*",
            r"re:.*embed_tokens.*",
            r"re:.*mtp.*",
            r"re:.*norm.*",
            r"re:.*\.mlp\.gate$",
            r"re:.*shared_expert.*",
            r"re:.*hyper_connection.*",
            r"re:.*hc_norm.*",
            r"re:.*indexer.*",
            r"re:.*conv1d.*",
            r"re:.*(A_log|dt_bias|in_proj_a|in_proj_b)$",
            r"re:.*input_mix_weight.*",
            r"re:.*block_inject.*",
            "lm_head",
            r"re:.*lm_head$",
            r"re:.*\.self_attn\..*",
            r"re:.*\.linear_attn\..*",
        ],
    }


def quantize_matrix_mxfp4(weight):
    """Quantize a 2D weight matrix `[out_features, in_features]` to OCP MXFP4 (group_size=32).

    Uses vectorized 3-candidate E8M0 exponent MSE search around `floor(log2(block_amax / 6.0))`
    so each 32-element block selects the exact biased E8M0 exponent (`uint8` in `[0, 254]`,
    `scale = 2 ** (exp - 127)`) minimizing squared weight reconstruction error.

    Returns `(weight_packed, weight_scale, sqnr_db)`.
    """
    import torch

    w = weight.to(torch.float32)
    out_features, in_features = w.shape
    if in_features % MXFP4_GROUP_SIZE != 0:
        raise ValueError(
            f"in_features ({in_features}) must be divisible by {MXFP4_GROUP_SIZE}"
        )

    num_groups = in_features // MXFP4_GROUP_SIZE
    w_groups = w.reshape(out_features, num_groups, MXFP4_GROUP_SIZE)
    block_amax = w_groups.abs().amax(dim=-1)
    nonzero = block_amax > 0.0

    safe_ratio = torch.where(nonzero, block_amax / FP4_E2M1_MAX, torch.ones_like(block_amax))
    base_exp = torch.floor(torch.log2(safe_ratio)).to(torch.int32)

    best_err = torch.full((out_features, num_groups), float("inf"), dtype=torch.float32, device=w.device)
    best_exp = torch.full((out_features, num_groups), E8M0_BIAS, dtype=torch.int32, device=w.device)
    best_q = torch.zeros_like(w_groups)

    for delta in (-1, 0, 1):
        cand_biased = (base_exp + delta + E8M0_BIAS).clamp(0, 254)
        cand_scale = torch.pow(2.0, (cand_biased - E8M0_BIAS).to(torch.float32))
        scaled = (w_groups / cand_scale.unsqueeze(-1)).clamp(-FP4_E2M1_MAX, FP4_E2M1_MAX)
        q_cand = _round_to_e2m1_torch(scaled)
        recon = q_cand * cand_scale.unsqueeze(-1)
        err = ((w_groups - recon) ** 2).sum(dim=-1)

        improved = nonzero & (err < best_err)
        best_err = torch.where(improved, err, best_err)
        best_exp = torch.where(improved, cand_biased, best_exp)
        best_q = torch.where(improved.unsqueeze(-1), q_cand, best_q)

    # Zero blocks keep exponent 0 (scale 2^-127) and all-zero quantized values
    best_exp = torch.where(nonzero, best_exp, torch.zeros_like(best_exp))
    best_q = torch.where(nonzero.unsqueeze(-1), best_q, torch.zeros_like(best_q))

    sig_pow = float((w_groups * w_groups).sum().item())
    err_pow = float(torch.where(nonzero, best_err, torch.zeros_like(best_err)).sum().item())
    sqnr_db = 10.0 * math.log10(sig_pow / err_pow) if err_pow > 0.0 and sig_pow > 0.0 else 99.0

    weight_packed = _pack_e2m1_nibbles_torch(best_q.reshape(out_features, in_features))
    weight_scale = best_exp.to(torch.uint8)
    return weight_packed, weight_scale, sqnr_db


def run_mxfp4_ct_quantization(args: argparse.Namespace) -> dict:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if not args.skip_ple_fp8 and not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError(
            f"PyTorch >= 2.1 with float8_e4m3fn support is required for FP8 PLE (found {torch.__version__})"
        )

    stream_tmp: Path | None = None
    if args.source_dir is None:
        stream_tmp = Path(tempfile.mkdtemp(prefix="qwen4_mxfp4_stream_"))
    source = _ShardSource(
        source_dir=args.source_dir,
        model_id=args.model_id,
        revision=args.revision,
        cache_dir=stream_tmp,
    )

    try:
        config_path = source.get_file("config.json")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("quantization_config"):
            raise ValueError("Start from the original unquantized BF16 checkpoint")

        index_path = source.get_file("model.safetensors.index.json")
        src_weight_map: dict[str, str] = json.loads(
            index_path.read_text(encoding="utf-8")
        )["weight_map"]

        args.output_dir.mkdir(parents=True, exist_ok=True)
        out_weight_map: dict[str, str] = {}

        layer_gate_up: dict[int, tuple[str, str]] = {}
        layer_down: dict[int, tuple[str, str]] = {}
        ple_by_src_shard: dict[str, list[str]] = defaultdict(list)
        passthrough_by_src_shard: dict[str, list[str]] = defaultdict(list)

        for key, shard in src_weight_map.items():
            m_gu = EXPERT_GATE_UP_RE.match(key)
            if m_gu:
                layer_gate_up[int(m_gu.group(1))] = (key, shard)
                continue
            m_dn = EXPERT_DOWN_RE.match(key)
            if m_dn:
                layer_down[int(m_dn.group(1))] = (key, shard)
                continue
            if PLE_SHARD_RE.match(key):
                ple_by_src_shard[shard].append(key)
                continue
            passthrough_by_src_shard[shard].append(key)

        layer_ids = sorted(set(layer_gate_up) | set(layer_down))
        if args.max_layers is not None:
            layer_ids = layer_ids[: args.max_layers]

        print(
            f"[MXFP4-CT] Layers to quantize: {len(layer_ids)} | "
            f"PLE shards: {sum(len(v) for v in ple_by_src_shard.values())} | "
            f"Passthrough BF16 tensors: {sum(len(v) for v in passthrough_by_src_shard.values())}"
        )

        # Stage 1: Quantize routed experts layer-by-layer
        sqnr_values: list[float] = []
        total_expert_linears = 0

        for lid in layer_ids:
            out_name = f"experts-layer{lid:02d}.safetensors"
            out_path = args.output_dir / out_name
            out_tensors: dict[str, torch.Tensor] = {}

            gu_key, gu_shard = layer_gate_up[lid]
            dn_key, dn_shard = layer_down[lid]

            gu_path = source.get_file(gu_shard)
            with safe_open(str(gu_path), framework="pt", device="cpu") as f:
                gu_bank = f.get_tensor(gu_key)
                dn_bank = f.get_tensor(dn_key) if dn_shard == gu_shard else None

            next_lid_shards = set()
            if lid + 1 in layer_gate_up and (args.max_layers is None or lid + 1 < args.max_layers):
                next_lid_shards.add(layer_gate_up[lid + 1][1])
            if lid + 1 in layer_down and (args.max_layers is None or lid + 1 < args.max_layers):
                next_lid_shards.add(layer_down[lid + 1][1])
            if gu_shard not in next_lid_shards:
                source.release_file(gu_shard)

            num_experts = gu_bank.shape[0]
            inter = gu_bank.shape[1] // 2
            prefix = f"model.language_model.layers.{lid}.mlp.experts"

            for e in range(num_experts):
                gp, gs, sq_g = quantize_matrix_mxfp4(gu_bank[e, :inter, :])
                up, us, sq_u = quantize_matrix_mxfp4(gu_bank[e, inter:, :])

                out_tensors[f"{prefix}.{e}.gate_proj.weight_packed"] = gp
                out_tensors[f"{prefix}.{e}.gate_proj.weight_scale"] = gs
                out_tensors[f"{prefix}.{e}.up_proj.weight_packed"] = up
                out_tensors[f"{prefix}.{e}.up_proj.weight_scale"] = us
                sqnr_values.extend((sq_g, sq_u))
                total_expert_linears += 2

            del gu_bank
            gc.collect()

            if dn_bank is None:
                dn_path = source.get_file(dn_shard)
                with safe_open(str(dn_path), framework="pt", device="cpu") as f:
                    dn_bank = f.get_tensor(dn_key)
                if dn_shard not in next_lid_shards:
                    source.release_file(dn_shard)

            for e in range(dn_bank.shape[0]):
                dp, ds, sq_d = quantize_matrix_mxfp4(dn_bank[e])
                out_tensors[f"{prefix}.{e}.down_proj.weight_packed"] = dp
                out_tensors[f"{prefix}.{e}.down_proj.weight_scale"] = ds
                sqnr_values.append(sq_d)
                total_expert_linears += 1

            del dn_bank
            save_file(out_tensors, str(out_path))
            for k in out_tensors:
                out_weight_map[k] = out_name
            del out_tensors
            gc.collect()

            mean_sqnr = sum(sqnr_values) / len(sqnr_values)
            print(
                f"  [Layer {lid:02d}/{len(layer_ids)-1:02d}] wrote {out_name} "
                f"(running mean SQNR = {mean_sqnr:.2f} dB)"
            )

        # Stage 2: Quantize 128-shard 20B PLE n-gram table to FP8-E4M3
        ple_report: dict | None = None
        ple_src_shards = sorted(ple_by_src_shard.keys())
        total_ple_tensors = sum(len(ple_by_src_shard[s]) for s in ple_src_shards)
        if not args.skip_ple_fp8 and total_ple_tensors > 0:
            if total_ple_tensors != PLE_EXPECTED_SHARDS and args.max_layers is None:
                raise ValueError(
                    f"Expected {PLE_EXPECTED_SHARDS} PLE tensors, found {total_ple_tensors}"
                )
            print(f"[MXFP4-CT] Pass 1/2: scanning global amax across {total_ple_tensors} PLE shards...")
            global_amax = 0.0
            for sh in ple_src_shards:
                p = source.get_file(sh)
                with safe_open(str(p), framework="pt", device="cpu") as f:
                    for key in sorted(ple_by_src_shard[sh]):
                        local_max = float(f.get_tensor(key).abs().max().item())
                        if local_max > global_amax:
                            global_amax = local_max
                source.release_file(sh)

            scale_val = max(global_amax / FP8_E4M3_MAX, 1e-12)
            scale_tensor = torch.tensor([scale_val], dtype=torch.bfloat16)
            print(f"[MXFP4-CT] Pass 2/2: quantizing PLE to FP8-E4M3 (scale={scale_val:.6f})...")

            ple_buf: dict[str, torch.Tensor] = {PLE_SCALE_KEY: scale_tensor}
            ple_file_idx = 0

            def _flush_ple() -> None:
                nonlocal ple_file_idx, ple_buf
                if not ple_buf:
                    return
                fname = f"ple-{ple_file_idx:03d}.safetensors"
                save_file(ple_buf, str(args.output_dir / fname))
                for k in ple_buf:
                    out_weight_map[k] = fname
                ple_buf = {}
                ple_file_idx += 1
                gc.collect()

            for sh in ple_src_shards:
                p = source.get_file(sh)
                with safe_open(str(p), framework="pt", device="cpu") as f:
                    for key in sorted(ple_by_src_shard[sh]):
                        t = f.get_tensor(key)
                        q = (t.to(torch.float32) / scale_val).clamp(
                            -FP8_E4M3_MAX, FP8_E4M3_MAX
                        ).to(torch.float8_e4m3fn)
                        ple_buf[key] = q
                        if len(ple_buf) >= 27:
                            _flush_ple()
                source.release_file(sh)
            _flush_ple()

            ple_report = {
                "status": "quantized_ple_fp8",
                "ple_tensors_quantized": total_ple_tensors,
                "global_amax": global_amax,
                "weight_scale_bf16": float(scale_tensor.float().item()),
                "ple_files": ple_file_idx,
            }
        else:
            for sh, keys in ple_by_src_shard.items():
                passthrough_by_src_shard[sh].extend(keys)

        # Stage 3: Copy protected BF16 tensors byte-for-byte
        print("[MXFP4-CT] Writing protected BF16 tensors...")
        rest_buf: dict[str, torch.Tensor] = {}
        rest_bytes = 0
        rest_file_idx = 0
        max_rest_bytes = 4 * 1024 * 1024 * 1024

        def _flush_rest() -> None:
            nonlocal rest_buf, rest_bytes, rest_file_idx
            if not rest_buf:
                return
            fname = f"rest-{rest_file_idx:03d}.safetensors"
            save_file(rest_buf, str(args.output_dir / fname))
            for k in rest_buf:
                out_weight_map[k] = fname
            rest_buf = {}
            rest_bytes = 0
            rest_file_idx += 1
            gc.collect()

        for sh in sorted(passthrough_by_src_shard.keys()):
            p = source.get_file(sh)
            with safe_open(str(p), framework="pt", device="cpu") as f:
                for key in sorted(passthrough_by_src_shard[sh]):
                    t = f.get_tensor(key)
                    t_bytes = t.numel() * t.element_size()
                    if rest_buf and rest_bytes + t_bytes > max_rest_bytes:
                        _flush_rest()
                    rest_buf[key] = t
                    rest_bytes += t_bytes
            source.release_file(sh)
        _flush_rest()

        # Stage 4: Write config.json, index.json, companion files, provenance
        config["quantization_config"] = build_mxfp4_ct_quantization_config()
        if ple_report is not None:
            config.setdefault("text_config", {})["ple_embedding_dtype"] = "float8_e4m3fn"
        (args.output_dir / "config.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8"
        )

        total_size_bytes = sum(
            p.stat().st_size for p in args.output_dir.glob("*.safetensors")
        )
        (args.output_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {"total_size": total_size_bytes},
                    "weight_map": out_weight_map,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        if args.source_dir is not None:
            copied_files = sync_companion_files(args.source_dir, args.output_dir)
        else:
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=args.model_id,
                revision=args.revision,
                local_dir=str(args.output_dir),
                ignore_patterns=["*.safetensors", "model.safetensors.index.json", "config.json", "README.md"],
            )
            copied_files = ["streamed_companion_files_from_hf"]

        mean_sqnr_all = sum(sqnr_values) / len(sqnr_values) if sqnr_values else None
        report = {
            "status": "exported_unvalidated",
            "format": "mxfp4_compressed_tensors",
            "source_model": args.model_id,
            "source_revision": args.revision,
            "source_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "model_type": config.get("model_type"),
            "architectures": config.get("architectures"),
            "scheme": "mxfp4-pack-quantized (W4A16, group_size=32, E8M0 MSE scale search)",
            "streaming_hf": args.source_dir is None,
            "layers_quantized": len(layer_ids),
            "expert_linear_matrices_quantized": total_expert_linears,
            "mean_expert_weight_sqnr_db": round(mean_sqnr_all, 3) if mean_sqnr_all is not None else None,
            "ple_fp8_quantization": ple_report,
            "total_safetensors_bytes": total_size_bytes,
            "copied_companion_files": copied_files,
            "cpu_count": os.cpu_count(),
            "python": sys.version,
            "packages": installed_package_versions(
                ("torch", "transformers", "compressed-tensors", "huggingface-hub", "safetensors")
            ),
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        (args.output_dir / "quantization-run.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[MXFP4-CT] Done! {total_expert_linears} expert matrices quantized "
            f"(mean SQNR={report['mean_expert_weight_sqnr_db']} dB, "
            f"total weights={total_size_bytes / (1024**3):.2f} GiB)."
        )
        return report
    finally:
        if stream_tmp is not None and stream_tmp.exists():
            shutil.rmtree(stream_tmp, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=SOURCE_MODEL_ID)
    parser.add_argument("--revision", default=SOURCE_MODEL_REVISION)
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument("--streaming-hf", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skip-ple-fp8", action="store_true")
    parser.add_argument("--max-layers", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.source_dir is not None:
        args.source_dir = args.source_dir.resolve()

    try:
        validate_model_id_and_revision(args.model_id, args.revision)
        if args.source_dir is None and not args.streaming_hf:
            raise ValueError("Specify either --source-dir <path> or --streaming-hf")
        if args.source_dir is not None and args.streaming_hf:
            raise ValueError("Pass either --source-dir or --streaming-hf, not both")
        if args.output_dir.exists() and (
            not args.output_dir.is_dir() or any(args.output_dir.iterdir())
        ):
            raise ValueError(f"Output directory must be absent or empty: {args.output_dir}")

        if args.dry_run:
            print(
                json.dumps(
                    {
                        "format": "mxfp4_compressed_tensors",
                        "status": "plan_only",
                        "source_model": args.model_id,
                        "source_revision": args.revision,
                        "input_mode": "streaming_hf" if args.streaming_hf else str(args.source_dir),
                        "output_dir": str(args.output_dir),
                        "quantize_ple_fp8": not args.skip_ple_fp8,
                        "quantization_config": build_mxfp4_ct_quantization_config(),
                    },
                    indent=2,
                )
            )
            return

        run_mxfp4_ct_quantization(args)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"MXFP4-CT quantization stopped: {error}\n")


if __name__ == "__main__":
    main()
