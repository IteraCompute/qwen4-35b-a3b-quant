"""Universal streaming CPU/TPU/GPU NVFP4 & MXFP4 (compressed-tensors) quantizer.

Supports dense, hybrid-attention (e.g. Qwen3.5 / Lumine2 Gated DeltaNet + Full Attention),
multimodal VLM, Gemma 4, and unfolded-MoE Transformers safetensors checkpoints without
requiring CUDA GPUs or calibration datasets:

- NVFP4 (`--format nvfp4`): `compressed-tensors` `nvfp4-pack-quantized` (W4A16,
  `group_size=16`, `uint8` `weight_packed`, `float8_e4m3fn` `weight_scale`, `float32 [1]`
  `weight_global_scale`, `input_activations=None`). Automatically shares a single
  `weight_global_scale` across vLLM co-fused sibling projections (`gate_proj`+`up_proj`,
  `q_proj`+`k_proj`+`v_proj`, `in_proj_qkv`+`in_proj_z`) so vLLM fused linear kernels
  load with zero scale-mismatch warnings.
- MXFP4 (`--format mxfp4`): `compressed-tensors` `mxfp4-pack-quantized` (`group_size=32`,
  `uint8` `weight_packed`, `uint8` E8M0 `weight_scale` via 3-candidate per-block MSE search).
  Runs native W4A4 on Blackwell (SM100+ FlashInfer), W4A16 Marlin on Ampere/Hopper (SM80+),
  and AMD ROCm.
- Automatically preserves sensitive modules byte-for-byte in native BF16/FP16/FP32:
  embeddings, `lm_head`, vision/audio encoders (`visual`, `vision_tower`, `audio_tower`),
  MTP speculative decoding heads (`mtp.*`), MoE routers & shared experts, Gemma 4
  per-layer tiny gates/projections, Gated DeltaNet state gates (`in_proj_a`, `in_proj_b`,
  `conv1d`, `A_log`, `dt_bias`), norms, and biases.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from common import installed_package_versions
from quantize_mxfp4_ct import MXFP4_GROUP_SIZE, quantize_matrix_mxfp4
from quantize_nvfp4_ct import FP4_E2M1_MAX, FP8_E4M3_MAX, NVFP4_GROUP_SIZE, quantize_matrix_nvfp4

# Sibling linear projections fused at load time by vLLM (`MergedColumnParallelLinear` / `QKVParallelLinear`).
FUSED_SIBLING_GROUPS: tuple[tuple[str, ...], ...] = (
    ("gate_proj", "up_proj"),
    ("q_proj", "k_proj", "v_proj"),
    ("in_proj_qkv", "in_proj_z"),
)

# Module path patterns (without `.weight`) that must remain in native BF16/FP16/FP32.
PROTECTED_MODULE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|\.)lm_head$"),
    re.compile(r"(^|\.)embed_tokens$"),
    re.compile(r"(^|\.)embed_tokens_per_layer$"),
    re.compile(r"(^|\.)embed_table$"),
    re.compile(r"(^|\.)token_embedding$"),
    re.compile(r"(^|\.)wte$"),
    re.compile(r"(^|\.)output_head(\.|$)"),
    re.compile(r"(^|\.)flow_velocity_head(\.|$)"),
    re.compile(r"(^|\.)(ref_)?time_embed(\.|$)"),
    re.compile(r"(^|\.)self_cond_proj(\.|$)"),
    re.compile(r"(^|\.)visual(\.|$)"),
    re.compile(r"(^|\.)vision_model(\.|$)"),
    re.compile(r"(^|\.)vision_tower(\.|$)"),
    re.compile(r"(^|\.)vit(\.|$)"),
    re.compile(r"(^|\.)connector(\.|$)"),
    re.compile(r"(^|\.)(subpatch_|build_location_embeddings|build_subpatch_embeddings|loc_q|mask_affinity|mask_q|patch_k|patch_q)"),
    re.compile(r"(^|\.)sam_model(\.|$)"),
    re.compile(r"(^|\.)projector(\.|$)"),
    re.compile(r"(^|\.)audio_tower(\.|$)"),
    re.compile(r"(^|\.)aux_ctc(\.|$)"),
    re.compile(r"(^|\.)pre_encode(\.|$)"),
    re.compile(r"(^|\.)encoder_bridge(\.|$)"),
    re.compile(r"(^|\.)multi_modal_projector(\.|$)"),
    re.compile(r"(^|\.)mlp_AR(\.|$)"),
    re.compile(r"^vpm(\.|$)"),
    re.compile(r"^apm(\.|$)"),
    re.compile(r"^tts(\.|$)"),
    re.compile(r"(^|\.)resampler(\.|$)"),
    re.compile(r"(^|\.)audio_projection_layer(\.|$)"),
    re.compile(r"^mtp(\.|$)"),
    re.compile(r"(^|\.)ple(\.|$)"),
    re.compile(r"norm", re.IGNORECASE),
    re.compile(r"\.mlp\.gate$"),
    re.compile(r"\.mlp\.shared_expert_gate$"),
    re.compile(r"(^|\.)router(\.|$)"),
    re.compile(r"hyper_connection"),
    re.compile(r"indexer"),
    re.compile(r"conv1d"),
    re.compile(r"\.linear_attn\.(in_proj_a|in_proj_b|A_log|dt_bias)$"),
    re.compile(r"per_layer_(input_gate|projection|model_projection)$"),
)

SKIP_SYNC_FILENAMES = {
    ".gitattributes",
    "README.md",
    "SHA256SUMS",
    "fp8_scales.safetensors",
    "model.safetensors",
    "model.safetensors.index.json",
    "quantization-run.json",
}


def validate_repo_and_revision(model_id: str, revision: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", model_id):
        raise ValueError(f"Expected valid Hugging Face repo ID (<org>/<repo>), got {model_id!r}")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"Source revision must be a full 40-character commit SHA, got {revision!r}")


def should_quantize_weight(
    tensor_name: str,
    shape: tuple[int, ...],
    dtype_str: str,
    group_size: int,
    *,
    keep_shared_experts_bf16: bool = True,
    protect_attention: bool = False,
) -> bool:
    """Return True if `tensor_name` is an eligible 2D backbone Linear `.weight` matrix."""
    if not tensor_name.endswith(".weight"):
        return False
    if len(shape) != 2:
        return False
    if dtype_str not in ("BF16", "F16", "F32", "torch.bfloat16", "torch.float16", "torch.float32"):
        return False
    out_features, in_features = shape
    if min(out_features, in_features) < 64:
        return False
    if in_features % group_size != 0 or in_features % 2 != 0:
        return False

    module_name = tensor_name[: -len(".weight")]
    if protect_attention and (".self_attn." in module_name or ".linear_attn." in module_name):
        return False
    if keep_shared_experts_bf16 and ("shared_expert" in module_name or "shared_experts" in module_name):
        return False
    for pat in PROTECTED_MODULE_PATTERNS:
        if pat.search(module_name):
            return False
    return True


def fused_group_key(tensor_name: str) -> tuple[str, tuple[str, ...]] | None:
    """If `tensor_name` belongs to a vLLM fused linear group, return `(parent_prefix, group_tuple)`."""
    if not tensor_name.endswith(".weight"):
        return None
    module_name = tensor_name[: -len(".weight")]
    if "." not in module_name:
        return None
    parent, leaf = module_name.rsplit(".", 1)
    for group in FUSED_SIBLING_GROUPS:
        if leaf in group:
            return parent, group
    return None


def build_universal_quantization_config(fmt: str, ignored_modules: list[str]) -> dict:
    """Build vLLM-verified compressed-tensors quantization_config for NVFP4A16 or MXFP4."""
    base_ignores = [
        "lm_head",
        "re:^mtp.*",
        "re:.*visual.*",
        "re:.*embed_tokens.*",
    ]
    merged_ignores = list(dict.fromkeys(base_ignores + sorted(ignored_modules)))

    if fmt == "nvfp4":
        return {
            "config_groups": {
                "group_0": {
                    "format": "nvfp4-pack-quantized",
                    "input_activations": None,
                    "output_activations": None,
                    "targets": ["Linear"],
                    "weights": {
                        "actorder": "static",
                        "dynamic": False,
                        "group_size": NVFP4_GROUP_SIZE,
                        "num_bits": 4,
                        "observer": "minmax",
                        "scale_dtype": "torch.float8_e4m3fn",
                        "strategy": "tensor_group",
                        "symmetric": True,
                        "type": "float",
                    },
                }
            },
            "format": "nvfp4-pack-quantized",
            "global_compression_ratio": None,
            "ignore": merged_ignores,
            "kv_cache_scheme": None,
            "moe_sparsity_config": None,
            "quant_method": "compressed-tensors",
            "quantization_status": "compressed",
            "sparsity_config": {},
            "transform_config": {},
        }
    if fmt == "mxfp4":
        return {
            "config_groups": {
                "group_0": {
                    "format": "mxfp4-pack-quantized",
                    "input_activations": None,
                    "output_activations": None,
                    "targets": ["Linear"],
                    "weights": {
                        "dynamic": False,
                        "group_size": MXFP4_GROUP_SIZE,
                        "num_bits": 4,
                        "observer": "minmax",
                        "scale_dtype": "torch.uint8",
                        "strategy": "group",
                        "symmetric": True,
                        "type": "float",
                        "zp_dtype": None,
                    },
                }
            },
            "format": "mxfp4-pack-quantized",
            "global_compression_ratio": None,
            "ignore": merged_ignores,
            "kv_cache_scheme": None,
            "moe_sparsity_config": None,
            "quant_method": "compressed-tensors",
            "quantization_status": "compressed",
            "sparsity_config": {},
            "transform_config": {},
        }
    raise ValueError(f"Unsupported format: {fmt!r}")


class _UniversalShardSource:
    """Provides local or streaming Hugging Face access to root model safetensors & companion files."""

    def __init__(
        self,
        *,
        source_dir: Path | None,
        streaming_hf: bool,
        model_id: str,
        revision: str,
        work_dir: Path,
    ) -> None:
        self.source_dir = source_dir
        self.streaming_hf = streaming_hf
        self.model_id = model_id
        self.revision = revision
        self.tmp_dir = work_dir / "_tmp_universal_src"
        self._cached_shards: dict[str, Path] = {}
        self._remote_files: list[tuple[str, int]] = []
        if streaming_hf:
            self.tmp_dir.mkdir(parents=True, exist_ok=True)
            from huggingface_hub import HfApi

            info = HfApi().model_info(model_id, revision=revision, files_metadata=True)
            self._remote_files = [
                (s.rfilename, int(s.size or 0)) for s in (info.siblings or [])
            ]

    def _download_one(self, filename: str, dest_root: Path) -> Path:
        from huggingface_hub import hf_hub_download

        dl_cache = self.tmp_dir / "_hf_cache"
        dl_cache.mkdir(parents=True, exist_ok=True)
        path_str = hf_hub_download(
            repo_id=self.model_id,
            revision=self.revision,
            filename=filename,
            local_dir=str(dest_root),
            cache_dir=str(dl_cache),
        )
        shutil.rmtree(dl_cache, ignore_errors=True)
        return Path(path_str)

    def source_safetensors_bytes(self, shard_names: list[str]) -> int:
        if not self.streaming_hf:
            assert self.source_dir is not None
            return sum((self.source_dir / s).stat().st_size for s in shard_names)
        size_map = dict(self._remote_files)
        return sum(size_map.get(s, 0) for s in shard_names)

    def prepare_metadata_and_companions(self, export_dir: Path) -> tuple[dict, dict[str, str], list[str]]:
        """Copy companion assets (including nested dirs like assets/ or decoders/) and return `(config, weight_map, copied)`."""
        copied: list[str] = []
        if not self.streaming_hf:
            assert self.source_dir is not None
            config = json.loads((self.source_dir / "config.json").read_text(encoding="utf-8"))
            idx_file = self.source_dir / "model.safetensors.index.json"
            if idx_file.is_file():
                weight_map = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
            elif (self.source_dir / "model.safetensors").is_file():
                from safetensors import safe_open

                with safe_open(str(self.source_dir / "model.safetensors"), framework="pt", device="cpu") as fh:
                    weight_map = {k: "model.safetensors" for k in fh.keys()}
            else:
                shards = sorted(p.name for p in self.source_dir.glob("*.safetensors"))
                if len(shards) != 1:
                    raise FileNotFoundError("Expected model.safetensors.index.json or single *.safetensors in source_dir")
                from safetensors import safe_open

                with safe_open(str(self.source_dir / shards[0]), framework="pt", device="cpu") as fh:
                    weight_map = {k: shards[0] for k in fh.keys()}

            root_weight_shards = set(weight_map.values())
            for item in sorted(self.source_dir.rglob("*")):
                if not item.is_file():
                    continue
                rel_parts = item.relative_to(self.source_dir).parts
                rel = item.relative_to(self.source_dir).as_posix()
                if any(p.startswith(".") for p in rel_parts) or rel in SKIP_SYNC_FILENAMES or rel in root_weight_shards:
                    continue
                if "/" not in rel and rel.endswith(".safetensors") and rel in root_weight_shards:
                    continue
                dst = export_dir / rel
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, dst)
                    copied.append(rel)
            return config, weight_map, copied

        # Streaming HF mode
        cfg_path = self._download_one("config.json", self.tmp_dir)
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
        remote_names = {fn for fn, _ in self._remote_files}

        if "model.safetensors.index.json" in remote_names:
            idx_path = self._download_one("model.safetensors.index.json", self.tmp_dir)
            weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        elif "model.safetensors" in remote_names:
            shard_path = self.get_shard("model.safetensors")
            from safetensors import safe_open

            with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
                weight_map = {k: "model.safetensors" for k in fh.keys()}
        else:
            root_st = sorted(fn for fn in remote_names if "/" not in fn and fn.endswith(".safetensors"))
            if len(root_st) != 1:
                raise FileNotFoundError(f"Could not determine root safetensors index in {self.model_id}")
            shard_path = self.get_shard(root_st[0])
            from safetensors import safe_open

            with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
                weight_map = {k: root_st[0] for k in fh.keys()}

        root_weight_shards = set(weight_map.values())
        for fn, _ in sorted(self._remote_files):
            if fn in SKIP_SYNC_FILENAMES or fn in root_weight_shards or fn == "config.json":
                continue
            if fn.startswith("."):
                continue
            dst = export_dir / fn
            if not dst.exists():
                self._download_one(fn, export_dir)
                copied.append(fn)
        return config, weight_map, copied

    def get_shard(self, shard_name: str) -> Path:
        if not self.streaming_hf:
            assert self.source_dir is not None
            return self.source_dir / shard_name
        if shard_name not in self._cached_shards or not self._cached_shards[shard_name].is_file():
            print(f"[stream-hf] Downloading source shard {shard_name} ...", flush=True)
            self._cached_shards[shard_name] = self._download_one(shard_name, self.tmp_dir)
        return self._cached_shards[shard_name]

    def release_unused(self, still_needed: set[str]) -> None:
        if not self.streaming_hf:
            return
        for s_name in list(self._cached_shards.keys()):
            if s_name not in still_needed:
                p = self._cached_shards.pop(s_name)
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass

    def cleanup(self) -> None:
        if self.streaming_hf:
            shutil.rmtree(self.tmp_dir, ignore_errors=True)


def render_model_card(template_path: Path, output_readme: Path, stats: dict) -> None:
    text = template_path.read_text(encoding="utf-8")
    replacements = {
        "{{SOURCE_MODEL_ID}}": str(stats["source_model_id"]),
        "{{SOURCE_REVISION}}": str(stats["source_revision"]),
        "{{SOURCE_REVISION_SHORT}}": str(stats["source_revision"])[:8],
        "{{FORMAT_UPPER}}": str(stats["format"]).upper(),
        "{{MEAN_SQNR_DB}}": f"{stats['mean_sqnr_db']:.3f}",
        "{{MEAN_SQNR_DB_2}}": f"{stats['mean_sqnr_db']:.2f}",
        "{{MIN_SQNR_DB}}": f"{stats['min_sqnr_db']:.2f}",
        "{{RMSE_PCT}}": f"{stats['equivalent_rmse_pct']:.2f}",
        "{{SOURCE_GIB}}": f"{stats['source_safetensors_gib']:.2f}",
        "{{SOURCE_GB}}": f"{stats['source_safetensors_gb']:.2f}",
        "{{TOTAL_GIB}}": f"{stats['export_safetensors_gib']:.2f}",
        "{{TOTAL_GB}}": f"{stats['export_safetensors_gb']:.2f}",
        "{{QUANT_SHARDS_GIB}}": f"{stats['quantized_tensors_gib']:.2f}",
        "{{PROTECTED_BF16_GIB}}": f"{stats['protected_tensors_gib']:.2f}",
        "{{VRAM_SAVINGS_PCT}}": f"{stats['vram_savings_pct']:.1f}",
        "{{QUANTIZED_MATRICES}}": f"{stats['quantized_linear_matrices']:,}",
        "{{TOTAL_OUTPUT_TENSORS}}": f"{stats['total_output_tensors']:,}",
        "{{OUTPUT_SHARDS}}": str(stats["output_shards"]),
    }
    for key, val in replacements.items():
        text = text.replace(key, val)
    output_readme.write_text(text, encoding="utf-8")


def run_universal_quantization(args: argparse.Namespace) -> dict:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    validate_repo_and_revision(args.model_id, args.revision)
    export_dir = args.output_dir.resolve()
    export_dir.mkdir(parents=True, exist_ok=True)

    source_dir = args.source_dir.resolve() if args.source_dir else None
    if not args.streaming_hf:
        if source_dir is None or not (source_dir / "config.json").is_file():
            raise FileNotFoundError("Provide --source-dir with config.json or pass --streaming-hf")

    group_size = NVFP4_GROUP_SIZE if args.format == "nvfp4" else MXFP4_GROUP_SIZE
    quant_device = torch.device("cpu")
    if torch.cuda.is_available():
        try:
            _probe = torch.zeros((32, 32), device="cuda", dtype=torch.float32)
            if args.format == "nvfp4":
                _ = _probe.to(torch.float8_e4m3fn)
            quant_device = torch.device("cuda")
            print(
                f"[{args.format}] CUDA GPU quantization acceleration enabled ({torch.cuda.get_device_name(0)})",
                flush=True,
            )
            del _probe
        except Exception:
            quant_device = torch.device("cpu")

    shard_source = _UniversalShardSource(
        source_dir=source_dir,
        streaming_hf=bool(args.streaming_hf),
        model_id=args.model_id,
        revision=args.revision,
        work_dir=export_dir,
    )

    try:
        src_config, src_weight_map, copied_companions = shard_source.prepare_metadata_and_companions(
            export_dir
        )

        # Group tensors by source shard in deterministic shard order so each source shard is opened once
        shard_to_keys: dict[str, list[str]] = defaultdict(list)
        for t_name, s_name in sorted(src_weight_map.items()):
            shard_to_keys[s_name].append(t_name)
        ordered_src_shards = sorted(shard_to_keys.keys())
        source_st_bytes = shard_source.source_safetensors_bytes(ordered_src_shards)

        # Build fused sibling groups across shards so NVFP4 co-fused siblings always land together
        fused_siblings_by_group: dict[tuple[str, tuple[str, ...]], list[str]] = defaultdict(list)
        for t_name in src_weight_map:
            gk = fused_group_key(t_name)
            if gk is not None:
                fused_siblings_by_group[gk].append(t_name)

        max_shard_bytes = int(args.max_shard_size_gb * (1024**3))
        out_weight_map: dict[str, str] = {}
        staged_shards: list[Path] = []
        current_tensors: dict[str, torch.Tensor] = {}
        current_bytes = 0

        processed_keys: set[str] = set()
        ignored_2d_modules: list[str] = []
        sqnr_values: list[float] = []
        quantized_count = 0
        quantized_bytes_total = 0
        protected_bytes_total = 0

        staging_dir = Path(tempfile.mkdtemp(prefix="_shards_", dir=str(export_dir)))

        def flush_current_shard() -> None:
            nonlocal current_tensors, current_bytes
            if not current_tensors:
                return
            idx = len(staged_shards) + 1
            tmp_shard = staging_dir / f"part-{idx:05d}.safetensors"
            save_file(current_tensors, str(tmp_shard))
            staged_shards.append(tmp_shard)
            for k in current_tensors:
                out_weight_map[k] = tmp_shard.name
            current_tensors = {}
            current_bytes = 0
            gc.collect()

        def emit_tensors(new_items: dict[str, torch.Tensor], *, is_quantized: bool) -> None:
            nonlocal current_bytes, quantized_bytes_total, protected_bytes_total
            item_bytes = sum(t.numel() * t.element_size() for t in new_items.values())
            if is_quantized:
                quantized_bytes_total += item_bytes
            else:
                protected_bytes_total += item_bytes
            if current_tensors and (current_bytes + item_bytes > max_shard_bytes):
                flush_current_shard()
            current_tensors.update(new_items)
            current_bytes += item_bytes

        for shard_idx, src_shard_name in enumerate(ordered_src_shards):
            remaining_keys = set()
            for later_s in ordered_src_shards[shard_idx:]:
                for k in shard_to_keys[later_s]:
                    if k not in processed_keys:
                        remaining_keys.add(k)

            # Determine which source shards might be needed during this iteration (for cross-shard fused siblings)
            needed_shards = {src_shard_name}
            for k in shard_to_keys[src_shard_name]:
                if k in processed_keys:
                    continue
                gk = fused_group_key(k)
                if gk is not None:
                    for sib in fused_siblings_by_group[gk]:
                        needed_shards.add(src_weight_map[sib])

            open_paths = {s: shard_source.get_shard(s) for s in sorted(needed_shards)}
            print(
                f"[{args.format}] Processing source shard {shard_idx + 1}/{len(ordered_src_shards)}: {src_shard_name}",
                flush=True,
            )

            handles = {
                s: safe_open(str(p), framework="pt", device="cpu")
                for s, p in open_paths.items()
            }
            try:
                for key in shard_to_keys[src_shard_name]:
                    if key in processed_keys:
                        continue

                    gk = fused_group_key(key)
                    if gk is not None and len(fused_siblings_by_group[gk]) > 1:
                        sib_keys = sorted(fused_siblings_by_group[gk])
                        sib_tensors = {
                            sk: handles[src_weight_map[sk]].get_tensor(sk) for sk in sib_keys
                        }
                        all_eligible = all(
                            should_quantize_weight(
                                sk,
                                tuple(t.shape),
                                str(t.dtype),
                                group_size,
                                keep_shared_experts_bf16=not args.quantize_shared_experts,
                                protect_attention=bool(args.protect_attention),
                            )
                            for sk, t in sib_tensors.items()
                        )
                        if all_eligible:
                            if args.format == "nvfp4":
                                max_amax = max(
                                    float(t.to(device=quant_device, dtype=torch.float32).abs().max().item())
                                    for t in sib_tensors.values()
                                )
                                shared_gscale = (
                                    (FP8_E4M3_MAX * FP4_E2M1_MAX) / max_amax
                                    if max_amax > 0.0
                                    else 1.0
                                )
                                batch_out: dict[str, torch.Tensor] = {}
                                for sk, t in sib_tensors.items():
                                    base = sk[: -len(".weight")]
                                    wp, ws, wgs, sqnr = quantize_matrix_nvfp4(
                                        t.to(quant_device), global_scale_val=shared_gscale
                                    )
                                    batch_out[f"{base}.weight_packed"] = wp.cpu()
                                    batch_out[f"{base}.weight_scale"] = ws.cpu()
                                    batch_out[f"{base}.weight_global_scale"] = wgs.cpu()
                                    sqnr_values.append(sqnr)
                                    quantized_count += 1
                                emit_tensors(batch_out, is_quantized=True)
                            else:
                                batch_out = {}
                                for sk, t in sib_tensors.items():
                                    base = sk[: -len(".weight")]
                                    wp, ws, sqnr = quantize_matrix_mxfp4(t.to(quant_device))
                                    batch_out[f"{base}.weight_packed"] = wp.cpu()
                                    batch_out[f"{base}.weight_scale"] = ws.cpu()
                                    sqnr_values.append(sqnr)
                                    quantized_count += 1
                                emit_tensors(batch_out, is_quantized=True)
                        else:
                            for sk, t in sib_tensors.items():
                                if sk.endswith(".weight") and t.ndim >= 2:
                                    ignored_2d_modules.append(sk[: -len(".weight")])
                                emit_tensors({sk: t}, is_quantized=False)
                        processed_keys.update(sib_keys)
                        del sib_tensors
                        continue

                    tensor = handles[src_shard_name].get_tensor(key)
                    if should_quantize_weight(
                        key,
                        tuple(tensor.shape),
                        str(tensor.dtype),
                        group_size,
                        keep_shared_experts_bf16=not args.quantize_shared_experts,
                        protect_attention=bool(args.protect_attention),
                    ):
                        base = key[: -len(".weight")]
                        if args.format == "nvfp4":
                            wp, ws, wgs, sqnr = quantize_matrix_nvfp4(tensor.to(quant_device))
                            emit_tensors(
                                {
                                    f"{base}.weight_packed": wp.cpu(),
                                    f"{base}.weight_scale": ws.cpu(),
                                    f"{base}.weight_global_scale": wgs.cpu(),
                                },
                                is_quantized=True,
                            )
                        else:
                            wp, ws, sqnr = quantize_matrix_mxfp4(tensor.to(quant_device))
                            emit_tensors(
                                {
                                    f"{base}.weight_packed": wp.cpu(),
                                    f"{base}.weight_scale": ws.cpu(),
                                },
                                is_quantized=True,
                            )
                        sqnr_values.append(sqnr)
                        quantized_count += 1
                    else:
                        if key.endswith(".weight") and tensor.ndim >= 2:
                            ignored_2d_modules.append(key[: -len(".weight")])
                        emit_tensors({key: tensor}, is_quantized=False)

                    processed_keys.add(key)
                    del tensor
            finally:
                handles.clear()
                gc.collect()
                if quant_device.type == "cuda":
                    torch.cuda.empty_cache()

            future_shards = {
                src_weight_map[k]
                for s in ordered_src_shards[shard_idx + 1 :]
                for k in shard_to_keys[s]
                if k not in processed_keys
            }
            shard_source.release_unused(future_shards)

        flush_current_shard()
        if quantized_count == 0:
            raise RuntimeError(f"Zero Linear matrices matched quantization rules in {args.model_id}")

        # Rename staged shards to standard Hugging Face `model-00001-of-0000N.safetensors`
        total_out_shards = len(staged_shards)
        rename_map: dict[str, str] = {}
        total_export_st_bytes = 0
        for i, tmp_path in enumerate(staged_shards, start=1):
            final_name = (
                "model.safetensors"
                if total_out_shards == 1
                else f"model-{i:05d}-of-{total_out_shards:05d}.safetensors"
            )
            final_path = export_dir / final_name
            if final_path.exists():
                final_path.unlink()
            tmp_path.replace(final_path)
            rename_map[tmp_path.name] = final_name
            total_export_st_bytes += final_path.stat().st_size
        shutil.rmtree(staging_dir, ignore_errors=True)

        final_weight_map = {
            k: rename_map[v] for k, v in sorted(out_weight_map.items())
        }
        if total_out_shards > 1:
            index_payload = {
                "metadata": {"total_size": total_export_st_bytes},
                "weight_map": final_weight_map,
            }
            (export_dir / "model.safetensors.index.json").write_text(
                json.dumps(index_payload, indent=2) + "\n", encoding="utf-8"
            )

        out_config = dict(src_config)
        out_config["quantization_config"] = build_universal_quantization_config(
            args.format, ignored_2d_modules
        )
        (export_dir / "config.json").write_text(
            json.dumps(out_config, indent=2) + "\n", encoding="utf-8"
        )

        mean_sqnr = sum(sqnr_values) / len(sqnr_values)
        min_sqnr = min(sqnr_values)
        max_sqnr = max(sqnr_values)
        equiv_rmse_pct = 100.0 * (10.0 ** (-mean_sqnr / 20.0))
        vram_savings_pct = (
            100.0 * (1.0 - (total_export_st_bytes / source_st_bytes))
            if source_st_bytes > 0
            else 0.0
        )

        provenance = {
            "format": (
                "nvfp4_compressed_tensors_w4a16"
                if args.format == "nvfp4"
                else "mxfp4_compressed_tensors_w4a16_e8m0_mse"
            ),
            "short_format": args.format,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "source_model_id": args.model_id,
            "source_revision": args.revision,
            "streaming_hf": bool(args.streaming_hf),
            "group_size": group_size,
            "quantized_linear_matrices": quantized_count,
            "ignored_2d_modules_count": len(set(ignored_2d_modules)),
            "mean_sqnr_db": round(mean_sqnr, 4),
            "min_sqnr_db": round(min_sqnr, 4),
            "max_sqnr_db": round(max_sqnr, 4),
            "equivalent_rmse_pct": round(equiv_rmse_pct, 3),
            "source_safetensors_bytes": source_st_bytes,
            "source_safetensors_gib": round(source_st_bytes / (1024**3), 3),
            "source_safetensors_gb": round(source_st_bytes / (1000**3), 3),
            "export_safetensors_bytes": total_export_st_bytes,
            "export_safetensors_gib": round(total_export_st_bytes / (1024**3), 3),
            "export_safetensors_gb": round(total_export_st_bytes / (1000**3), 3),
            "quantized_tensors_gib": round(quantized_bytes_total / (1024**3), 3),
            "protected_tensors_gib": round(protected_bytes_total / (1024**3), 3),
            "vram_savings_pct": round(vram_savings_pct, 2),
            "output_shards": total_out_shards,
            "total_output_tensors": len(final_weight_map),
            "copied_companion_files": copied_companions,
            "packages": installed_package_versions(
                ("torch", "transformers", "compressed-tensors", "safetensors", "huggingface-hub")
            ),
        }
        (export_dir / "quantization-run.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )

        if args.model_card_template:
            render_model_card(args.model_card_template.resolve(), export_dir / "README.md", provenance)

        # Auto-generate quantization effect chart & branded cover into assets/
        try:
            import render_hf_visuals as _rhv

            repo_root = Path(__file__).resolve().parent.parent
            short_name = args.model_id.split("/")[-1]
            fmt_upper = args.format.upper()
            title = f"{short_name}-{fmt_upper}"
            assets_dir = export_dir / "assets"
            assets_dir.mkdir(parents=True, exist_ok=True)
            _rhv.render_quant_chart(
                title=title,
                stats=provenance,
                output_path=assets_dir / "iteracompute-quant-chart.png",
            )
            theme = _rhv.pick_art_theme(title)
            art_path = repo_root / "assets" / "hf_art" / _rhv.THEME_ART_MAP[theme]
            _rhv.render_fallback_cover(
                title=short_name,
                format_tag=f"{fmt_upper} · W4A16" if args.format == "nvfp4" else "OCP MXFP4 · E8M0",
                subtitle=f"Verified {fmt_upper} compressed-tensors build of {args.model_id}",
                kpis=[
                    ("WEIGHTS", f"{provenance['export_safetensors_gib']:.2f} GiB"),
                    ("VRAM SAVED", f"-{provenance['vram_savings_pct']:.1f}%"),
                    ("MEAN SQNR", f"{provenance['mean_sqnr_db']:.2f} dB"),
                ],
                art_path=art_path,
                output_path=assets_dir / "iteracompute-cover.png",
            )
        except Exception as _vis_err:
            print(f"[warn] skipped auto visual generation: {_vis_err}")

        return provenance
    finally:
        shard_source.cleanup()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True, help="Upstream Hugging Face repo ID (<org>/<repo>)")
    parser.add_argument("--revision", required=True, help="Pinned 40-character upstream git commit SHA")
    parser.add_argument("--format", choices=("nvfp4", "mxfp4"), required=True)
    parser.add_argument("--source-dir", type=Path, default=None, help="Local upstream BF16 snapshot directory")
    parser.add_argument("--streaming-hf", action="store_true", help="Stream 1-2 source shards at a time from Hugging Face")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination quantized checkpoint directory")
    parser.add_argument("--max-shard-size-gb", type=float, default=4.5, help="Target max output shard size in GiB")
    parser.add_argument("--quantize-shared-experts", action="store_true", help="Also quantize MoE shared_expert layers")
    parser.add_argument("--protect-attention", action="store_true", help="Preserve all self_attn / linear_attn projections in native BF16 (ideal for sparse MoE / gated-attention models)")
    parser.add_argument("--model-card-template", type=Path, default=None, help="Optional Model Card template to render as README.md")
    parser.add_argument("--dry-run", action="store_true", help="Validate arguments and print planned run JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    validate_repo_and_revision(args.model_id, args.revision)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": f"universal_{args.format}_compressed_tensors",
                    "model_id": args.model_id,
                    "revision": args.revision,
                    "streaming_hf": bool(args.streaming_hf),
                    "source_dir": str(args.source_dir) if args.source_dir else None,
                    "output_dir": str(args.output_dir),
                    "group_size": NVFP4_GROUP_SIZE if args.format == "nvfp4" else MXFP4_GROUP_SIZE,
                },
                indent=2,
            )
        )
        return
    result = run_universal_quantization(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
