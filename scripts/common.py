"""Shared pinned constants and filesystem helpers for Qwen4-35B-A3B quantization."""

from __future__ import annotations

import importlib.metadata
import re
import shutil
from pathlib import Path

SOURCE_MODEL_ID = "Qwen/Qwen4-35B-A3B"
SOURCE_MODEL_REVISION = "849378c8db0d4537b7c6731738147378729d8920"

OFFICIAL_FP8_MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
OFFICIAL_FP8_REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"

# Verified NVIDIA/Model-Optimizer commit used to quantize Qwen4-35B-A3B to NVFP4.
MODELOPT_COMMIT = "56e8d564db99ef02b7a8caf672c13e026a59ee4b"

# Verified AutoRound release for Qwen4-35B-A3B MXFP4 compressed-tensors export.
AUTOROUND_MIN_VERSION = "0.17.0"
TRANSFORMERS_MIN_VERSION = "5.26.0"

TARGET_HF_ORG = "IteraCompute"
TARGET_NVFP4_REPO = f"{TARGET_HF_ORG}/Qwen4-35B-A3B-NVFP4"
TARGET_MXFP4_REPO = f"{TARGET_HF_ORG}/Qwen4-35B-A3B-MXFP4"

PLE_PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
PLE_EXPECTED_SHARDS = 128

# Custom tokenizer, processor, multimodal config, and license files shipped with Qwen4-35B-A3B.
QWEN4_COMPANION_FILES = (
    "LICENSE",
    "README-tokenizer.md",
    "configuration.json",
    "encoding_qwen4.py",
    "generation_config.json",
    "preprocessor_config.json",
    "processing_qwen4.py",
    "processor_config.json",
    "qwen4_detector.py",
    "tiktoken.model",
    "tokenization_qwen4.py",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
)

QWEN4_COMPANION_DIRS = ("tokenizer-compat",)

# Required files that must be present in every validated Qwen4 export directory.
QWEN4_REQUIRED_EXPORT_FILES = (
    "LICENSE",
    "config.json",
    "encoding_qwen4.py",
    "processing_qwen4.py",
    "quantization-run.json",
    "tiktoken.model",
    "tokenization_qwen4.py",
    "tokenizer_config.json",
)

# Layers that must remain unquantized (BF16/FP16/FP32) in both NVFP4 and MXFP4 builds.
PROTECTED_TENSOR_PREFIXES = (
    "lm_head.",
    "model.embed_tokens.",
    "model.embed_tokens_per_layer.",
    "model.language_model.embed_tokens.",
    "model.text_model.embed_tokens.",
    "language_model.model.embed_tokens.",
    "llm.lm_head.",
    "llm.model.embed_tokens.",
    "transf_decoder._decoder.embedding.",
    "vpm.",
    "apm.",
    "tts.",
    "audio_tower.",
    "aux_ctc.",
    "encoder.pre_encode.",
    "multi_modal_projector.",
    "model.visual.",
    "model.vision_model.",
    "model.sam_model.",
    "model.projector.",
    "mtp.",
)


def validate_model_id_and_revision(model_id: str, revision: str) -> None:
    if not re.fullmatch(r"Qwen/[A-Za-z0-9][A-Za-z0-9._-]*", model_id):
        raise ValueError(
            f"Expected an official Qwen model ID (Qwen/...), got {model_id!r}"
        )
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(
            f"Source revision must be a full 40-character commit SHA, got {revision!r}"
        )


def sync_companion_files(source_dir: Path, export_dir: Path) -> list[str]:
    """Copy Qwen4 custom tokenizer/processor/license assets missing from export_dir."""
    copied: list[str] = []
    for filename in QWEN4_COMPANION_FILES:
        src = source_dir / filename
        dst = export_dir / filename
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)
            copied.append(filename)
    for dirname in QWEN4_COMPANION_DIRS:
        src = source_dir / dirname
        dst = export_dir / dirname
        if src.is_dir() and not dst.exists():
            shutil.copytree(src, dst)
            copied.append(f"{dirname}/")
    return copied


def installed_package_versions(names: tuple[str, ...]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions
