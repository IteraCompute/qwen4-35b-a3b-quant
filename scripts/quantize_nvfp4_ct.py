"""Streaming TPU/CPU-compatible NVFP4 (compressed-tensors) quantizer for Qwen/Qwen4-35B-A3B.

Produces a vLLM-compatible `compressed-tensors` (`nvfp4-pack-quantized`) checkpoint
WITHOUT requiring CUDA GPUs — runs cleanly on Google Colab `v6e-1 TPU` / `v5e-1 TPU`
host CPUs (or any Linux CPU/GPU machine):

- 40 MoE layers' routed experts (30,720 projections): unfolded from fused BF16
  `gate_up_proj [256, 1024, 2048]` & `down_proj [256, 2048, 512]` into per-expert
  `gate_proj`, `up_proj`, `down_proj` packed as NVFP4 E2M1 (`uint8` `weight_packed`,
  `float8_e4m3fn` per-16 `weight_scale`, `float32 [1]` `weight_global_scale`).
  `gate_proj` and `up_proj` of each expert share one identical `weight_global_scale`
  as required by vLLM's fused MoE gate+up kernels.
- 20B PLE n-gram table (128 shards): quantized to `float8_e4m3fn` with global scalar
  `BF16 [1]` `weight_scale = global_amax / 448.0` and `text_config.ple_embedding_dtype
  = "float8_e4m3fn"` (matching official `Qwen/Qwen4-35B-A3B-FP8` & vLLM host/SSD offload).
- All sensitive modules (30 Gated DeltaNet + 10 QSA attention + indexer +
  hyper-connections + shared experts + routers + norms + embed_tokens + lm_head +
  27-block vision encoder + 31 MTP tensors) are preserved byte-for-byte in native BF16.

Supports two input modes:
1. `--source-dir <local_bf16_dir>`: reads from an already-downloaded snapshot.
2. `--streaming-hf`: downloads only the 1-2 source shards needed at a time from
   Hugging Face Hub and immediately deletes each temporary shard after processing,
   keeping peak disk usage around ~48 GB (safe even on 100 GB Colab disks).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from common import (
    PLE_EXPECTED_SHARDS,
    PLE_PREFIX,
    SOURCE_MODEL_ID,
    SOURCE_MODEL_REVISION,
    installed_package_versions,
    sync_companion_files,
    validate_model_id_and_revision,
)

FP8_E4M3_MAX = 448.0
FP4_E2M1_MAX = 6.0
NVFP4_GROUP_SIZE = 16

EXPERT_GATE_UP_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.gate_up_proj$"
)
EXPERT_DOWN_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.down_proj$"
)
PLE_SHARD_RE = re.compile(rf"^{re.escape(PLE_PREFIX)}\.shard_(\d+)\.weight$")
PLE_SCALE_KEY = f"{PLE_PREFIX}.weight_scale"


def build_nvfp4_ct_quantization_config() -> dict:
    """Return the exact vLLM-compatible compressed-tensors NVFP4 W4A16 config."""
    return {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "quantization_status": "compressed",
        "kv_cache_scheme": None,
        "config_groups": {
            "group_0": {
                "targets": [
                    r"re:.*\.layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$"
                ],
                "weights": {
                    "num_bits": 4,
                    "type": "float",
                    "strategy": "tensor_group",
                    "group_size": NVFP4_GROUP_SIZE,
                    "symmetric": True,
                    "dynamic": False,
                    "observer": "minmax",
                },
                "input_activations": None,
                "output_activations": None,
                "format": "nvfp4-pack-quantized",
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


def _pack_e2m1_nibbles_torch(q_vals):
    """Pack float32 E2M1 values in {-6,-4,-3,-2,-1.5,-1,-0.5,0,0.5,1,1.5,2,3,4,6} to uint8.

    Matches `compressed_tensors.compressors.nvfp4.helpers._pack_fp4_kernel`:
    even column -> low nibble (bits 0..3), odd column -> high nibble (bits 4..7),
    sign bit in bit 3 (`| 8`).
    """
    import torch

    orig_shape = q_vals.shape
    if orig_shape[-1] % 2 != 0:
        raise ValueError(f"Last dimension must be even for FP4 packing, got {orig_shape}")

    signs = (q_vals < 0).to(torch.uint8) << 3
    abs2 = (q_vals.abs() * 2.0).round().to(torch.int16)
    mag = (
        (abs2 >= 1).to(torch.uint8)
        + (abs2 >= 2).to(torch.uint8)
        + (abs2 >= 3).to(torch.uint8)
        + (abs2 >= 4).to(torch.uint8)
        + (abs2 >= 6).to(torch.uint8)
        + (abs2 >= 8).to(torch.uint8)
        + (abs2 >= 12).to(torch.uint8)
    )
    codes = (mag | signs).reshape(*orig_shape[:-1], orig_shape[-1] // 2, 2)
    return codes[..., 0] | (codes[..., 1] << 4)


def _round_to_e2m1_torch(x):
    """Round float32 tensor to nearest FP4 E2M1 value (exact compressed-tensors thresholds)."""
    import torch

    sign = torch.where(x < 0, -1.0, 1.0)
    ax = x.abs()
    out = torch.zeros_like(ax)
    out = torch.where((ax > 0.25) & (ax < 0.75), 0.5, out)
    out = torch.where((ax >= 0.75) & (ax <= 1.25), 1.0, out)
    out = torch.where((ax > 1.25) & (ax < 1.75), 1.5, out)
    out = torch.where((ax >= 1.75) & (ax <= 2.5), 2.0, out)
    out = torch.where((ax > 2.5) & (ax < 3.5), 3.0, out)
    out = torch.where((ax >= 3.5) & (ax <= 5.0), 4.0, out)
    out = torch.where(ax > 5.0, 6.0, out)
    return out * sign


def quantize_matrix_nvfp4(weight, *, global_scale_val: float | None = None):
    """Quantize a 2D weight matrix `[out_features, in_features]` to compressed-tensors NVFP4.

    Follows `vllm-project/compressed-tensors` exact math:
    - `global_scale = (448.0 * 6.0) / amax` (shape `[1]`, float32)
    - `local_scale_fp8 = clamp((block_amax / 6.0) * global_scale, 0, 448.0).to(float8_e4m3fn)`
    - `effective_scale = local_scale_fp8.float() / global_scale`
    - `q = round_to_e2m1(clamp(w / effective_scale, -6.0, 6.0))`
    - `packed = pack_e2m1(q)` (`uint8`, `[out_features, in_features // 2]`)

    Returns `(weight_packed, weight_scale, weight_global_scale, sqnr_db)`.
    """
    import torch

    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError(
            f"PyTorch >= 2.1 with float8_e4m3fn support is required (found {torch.__version__})"
        )

    w = weight.to(torch.float32)
    out_features, in_features = w.shape
    if in_features % NVFP4_GROUP_SIZE != 0:
        raise ValueError(
            f"in_features ({in_features}) must be divisible by {NVFP4_GROUP_SIZE}"
        )

    if global_scale_val is None:
        amax = float(w.abs().max().item())
        global_scale_val = (FP8_E4M3_MAX * FP4_E2M1_MAX / amax) if amax > 0.0 else 1.0
    if not math.isfinite(global_scale_val) or global_scale_val <= 0.0:
        global_scale_val = 1.0

    w_groups = w.reshape(out_features, in_features // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE)
    block_amax = w_groups.abs().amax(dim=-1)
    raw_scale = (block_amax / FP4_E2M1_MAX) * global_scale_val
    weight_scale = raw_scale.clamp(0.0, FP8_E4M3_MAX).to(torch.float8_e4m3fn)

    eff_scale = weight_scale.to(torch.float32) / global_scale_val
    safe_eff = torch.where(eff_scale > 0.0, eff_scale, torch.ones_like(eff_scale))
    scaled = torch.where(
        eff_scale.unsqueeze(-1) > 0.0,
        w_groups / safe_eff.unsqueeze(-1),
        torch.zeros_like(w_groups),
    )
    q_vals = _round_to_e2m1_torch(scaled.clamp(-FP4_E2M1_MAX, FP4_E2M1_MAX))

    # Measure weight reconstruction SQNR (dB)
    recon = q_vals * eff_scale.unsqueeze(-1)
    sig_pow = float((w_groups * w_groups).sum().item())
    err_pow = float(((w_groups - recon) ** 2).sum().item())
    sqnr_db = 10.0 * math.log10(sig_pow / err_pow) if err_pow > 0.0 and sig_pow > 0.0 else 99.0

    weight_packed = _pack_e2m1_nibbles_torch(q_vals.reshape(out_features, in_features))
    weight_global_scale = torch.tensor([global_scale_val], dtype=torch.float32)
    return weight_packed, weight_scale, weight_global_scale, sqnr_db


def compute_shared_global_scale(gate_w, up_w) -> float:
    """Compute a single NVFP4 global scale shared between an expert's gate_proj and up_proj."""
    amax = max(float(gate_w.abs().max().item()), float(up_w.abs().max().item()))
    if amax <= 0.0:
        return 1.0
    gs = (FP8_E4M3_MAX * FP4_E2M1_MAX) / amax
    return gs if math.isfinite(gs) and gs > 0.0 else 1.0


class _ShardSource:
    """Transparent shard reader for either local snapshot dir or streaming HF Hub downloads."""

    def __init__(
        self,
        *,
        source_dir: Path | None,
        model_id: str,
        revision: str,
        cache_dir: Path | None,
    ) -> None:
        self.source_dir = source_dir
        self.model_id = model_id
        self.revision = revision
        self.cache_dir = cache_dir
        self._downloaded_temp: set[Path] = set()

    def get_file(self, filename: str) -> Path:
        if self.source_dir is not None:
            path = self.source_dir / filename
            if not path.is_file():
                raise FileNotFoundError(f"Missing {filename} in {self.source_dir}")
            return path
        from huggingface_hub import hf_hub_download

        local = Path(
            hf_hub_download(
                repo_id=self.model_id,
                revision=self.revision,
                filename=filename,
                local_dir=str(self.cache_dir),
            )
        )
        self._downloaded_temp.add(local)
        return local

    def release_file(self, filename: str) -> None:
        """Delete a temporary streamed shard immediately to keep Colab disk bounded."""
        if self.source_dir is not None or self.cache_dir is None:
            return
        target = self.cache_dir / filename
        if target.exists():
            try:
                target.unlink()
            except OSError:
                pass
        # Also remove any `.cache/huggingface/download` blobs if created inside cache_dir
        hf_sub = self.cache_dir / ".cache"
        if hf_sub.exists():
            shutil.rmtree(hf_sub, ignore_errors=True)


def run_nvfp4_ct_quantization(args: argparse.Namespace) -> dict:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError(
            f"PyTorch >= 2.1 with float8_e4m3fn support is required (found {torch.__version__})"
        )

    stream_tmp: Path | None = None
    if args.source_dir is None:
        stream_tmp = Path(tempfile.mkdtemp(prefix="qwen4_stream_"))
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

        # Categorize all source tensors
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
            f"[NVFP4-CT] Layers to quantize: {len(layer_ids)} | "
            f"PLE shards: {sum(len(v) for v in ple_by_src_shard.values())} | "
            f"Passthrough BF16 tensors: {sum(len(v) for v in passthrough_by_src_shard.values())}"
        )

        # ------------------------------------------------------------------
        # Stage 1: Quantize routed experts layer-by-layer (1 file per layer)
        # In --streaming-hf mode, each temporary source shard is deleted right
        # after its tensors are read so peak disk stays bounded (~48 GB).
        # ------------------------------------------------------------------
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
                gu_bank = f.get_tensor(gu_key)  # [num_experts, 2*inter, hidden]
                dn_bank = f.get_tensor(dn_key) if dn_shard == gu_shard else None
            # Release gu_shard if no later layer needs it, or always in streaming mode
            # when not immediately reused by the next layer in this loop.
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
                gate_w = gu_bank[e, :inter, :]
                up_w = gu_bank[e, inter:, :]
                shared_gs = compute_shared_global_scale(gate_w, up_w)

                gp, gs, ggs, sq_g = quantize_matrix_nvfp4(gate_w, global_scale_val=shared_gs)
                up, us, ugs, sq_u = quantize_matrix_nvfp4(up_w, global_scale_val=shared_gs)

                out_tensors[f"{prefix}.{e}.gate_proj.weight_packed"] = gp
                out_tensors[f"{prefix}.{e}.gate_proj.weight_scale"] = gs
                out_tensors[f"{prefix}.{e}.gate_proj.weight_global_scale"] = ggs

                out_tensors[f"{prefix}.{e}.up_proj.weight_packed"] = up
                out_tensors[f"{prefix}.{e}.up_proj.weight_scale"] = us
                out_tensors[f"{prefix}.{e}.up_proj.weight_global_scale"] = ugs

                sqnr_values.extend((sq_g, sq_u))
                total_expert_linears += 2

            del gu_bank
            gc.collect()

            if dn_bank is None:
                dn_path = source.get_file(dn_shard)
                with safe_open(str(dn_path), framework="pt", device="cpu") as f:
                    dn_bank = f.get_tensor(dn_key)  # [num_experts, hidden, inter]
                if dn_shard not in next_lid_shards:
                    source.release_file(dn_shard)

            for e in range(dn_bank.shape[0]):
                dp, ds, dgs, sq_d = quantize_matrix_nvfp4(dn_bank[e])
                out_tensors[f"{prefix}.{e}.down_proj.weight_packed"] = dp
                out_tensors[f"{prefix}.{e}.down_proj.weight_scale"] = ds
                out_tensors[f"{prefix}.{e}.down_proj.weight_global_scale"] = dgs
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

        # ------------------------------------------------------------------
        # Stage 2: Quantize 128-shard 20B PLE n-gram table to FP8-E4M3
        # ------------------------------------------------------------------
        ple_report: dict | None = None
        ple_src_shards = sorted(ple_by_src_shard.keys())
        total_ple_tensors = sum(len(ple_by_src_shard[s]) for s in ple_src_shards)
        if not args.skip_ple_fp8 and total_ple_tensors > 0:
            if total_ple_tensors != PLE_EXPECTED_SHARDS and args.max_layers is None:
                raise ValueError(
                    f"Expected {PLE_EXPECTED_SHARDS} PLE tensors, found {total_ple_tensors}"
                )
            print(f"[NVFP4-CT] Pass 1/2: scanning global amax across {total_ple_tensors} PLE shards...")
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
            print(f"[NVFP4-CT] Pass 2/2: quantizing PLE to FP8-E4M3 (scale={scale_val:.6f})...")

            # Pack PLE into ~4.3 GB shards (27 PLE tensors per file -> 5 files)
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
            # Keep PLE tensors verbatim in passthrough
            for sh, keys in ple_by_src_shard.items():
                passthrough_by_src_shard[sh].extend(keys)

        # ------------------------------------------------------------------
        # Stage 3: Copy all protected BF16 tensors byte-for-byte into ~4 GB shards
        # ------------------------------------------------------------------
        print("[NVFP4-CT] Writing protected BF16 tensors (attention, vision, MTP, embeddings, lm_head)...")
        rest_buf: dict[str, torch.Tensor] = {}
        rest_bytes = 0
        rest_file_idx = 0
        max_rest_bytes = 4 * 1024 * 1024 * 1024  # 4 GiB per shard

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

        # ------------------------------------------------------------------
        # Stage 4: Write config.json, index.json, companion files, provenance
        # ------------------------------------------------------------------
        config["quantization_config"] = build_nvfp4_ct_quantization_config()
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
            "format": "nvfp4_compressed_tensors",
            "source_model": args.model_id,
            "source_revision": args.revision,
            "source_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "model_type": config.get("model_type"),
            "architectures": config.get("architectures"),
            "scheme": "nvfp4-pack-quantized (W4A16, group_size=16, shared gate/up global scale)",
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
            f"[NVFP4-CT] Done! {total_expert_linears} expert matrices quantized "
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
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Local BF16 snapshot directory; omit and pass --streaming-hf to stream shards with ~48 GB peak disk",
    )
    parser.add_argument(
        "--streaming-hf",
        action="store_true",
        help="Stream source shards directly from HF Hub and delete each temporary shard after processing",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--skip-ple-fp8",
        action="store_true",
        help="Keep 128-shard PLE table in BF16 instead of FP8-E4M3",
    )
    parser.add_argument(
        "--max-layers",
        type=int,
        default=None,
        help="Optional cap on number of MoE layers for quick smoke tests",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print execution plan without downloading or quantizing",
    )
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
                        "format": "nvfp4_compressed_tensors",
                        "status": "plan_only",
                        "source_model": args.model_id,
                        "source_revision": args.revision,
                        "input_mode": "streaming_hf" if args.streaming_hf else str(args.source_dir),
                        "output_dir": str(args.output_dir),
                        "quantize_ple_fp8": not args.skip_ple_fp8,
                        "quantization_config": build_nvfp4_ct_quantization_config(),
                    },
                    indent=2,
                )
            )
            return

        run_nvfp4_ct_quantization(args)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"NVFP4-CT quantization stopped: {error}\n")


if __name__ == "__main__":
    main()
