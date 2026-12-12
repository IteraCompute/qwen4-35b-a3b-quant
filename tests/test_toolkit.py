"""Offline unit tests for Qwen4-35B-A3B NVFP4 & MXFP4 quantization toolkit."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from common import (  # noqa: E402
    MODELOPT_COMMIT,
    PLE_PREFIX,
    QWEN4_REQUIRED_EXPORT_FILES,
    SOURCE_MODEL_ID,
    SOURCE_MODEL_REVISION,
)
from validate_artifact import validate_artifact, write_checksums  # noqa: E402


def _write_synthetic_safetensors(path: Path, specs: dict[str, tuple[str, list[int], bytes]]) -> None:
    """Write a structurally valid safetensors file without requiring torch/safetensors."""
    header = {}
    chunks = []
    offset = 0
    for name, (dtype, shape, raw) in specs.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for chunk in chunks:
            handle.write(chunk)


def _populate_qwen4_companion_files(export_dir: Path) -> None:
    for fname in QWEN4_REQUIRED_EXPORT_FILES:
        path = export_dir / fname
        if fname.endswith(".json"):
            if not path.exists():
                path.write_text("{}", encoding="utf-8")
        else:
            path.write_text("placeholder", encoding="utf-8")


def _make_fake_modelopt_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "Model-Optimizer"
    script = repo / "examples" / "hf_ptq" / "hf_ptq.py"
    script.parent.mkdir(parents=True)
    script.write_text("print('stub')\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "ci@iteracompute.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "stub"], cwd=repo, check=True, capture_output=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    return repo, sha


def test_recipes_are_valid_self_contained_yaml():
    for name in ("nvfp4_experts_local_hessian.yaml", "nvfp4_experts_layerwise_export.yaml"):
        path = REPO_ROOT / "recipes" / name
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert "imports" not in data, f"{name} must be self-contained without relative imports"
        assert "quantize" in data
        qcfg = data["quantize"]["quant_cfg"]
        names = [entry.get("quantizer_name") for entry in qcfg]
        assert "*" in names
        assert "model.language_model.layers.*.mlp.experts.*weight_quantizer" in names
        assert "*mtp.*" in names
        assert "*visual*" in names


def test_notebooks_are_valid_nbformat_json():
    import re

    notebooks = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebooks) >= 4
    for nb_path in notebooks:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 5
        full_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        assert re.search(r"[0-9a-f]{40}", full_src), f"{nb_path.name} missing pinned 40-char commit SHA"
        assert "validate_artifact.py" in full_src


def test_nvfp4_dry_run_enforces_commit_and_prints_plan(tmp_path: Path):
    fake_mo, fake_sha = _make_fake_modelopt_repo(tmp_path)
    out_dir = tmp_path / "nvfp4_out"

    # Without --allow-any-modelopt-commit, mismatched commit must fail.
    bad = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "quantize_nvfp4.py"),
            "--modelopt-dir",
            str(fake_mo),
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
    assert MODELOPT_COMMIT in bad.stderr

    # With --allow-any-modelopt-commit, dry-run succeeds and emits structured JSON plan.
    good = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "quantize_nvfp4.py"),
            "--modelopt-dir",
            str(fake_mo),
            "--output-dir",
            str(out_dir),
            "--offload-folder",
            str(tmp_path / "offload"),
            "--allow-any-modelopt-commit",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(good.stdout)
    assert plan["format"] == "nvfp4"
    assert plan["source_model"] == SOURCE_MODEL_ID
    assert plan["source_revision"] == SOURCE_MODEL_REVISION
    assert plan["modelopt_commit"] == fake_sha
    assert "--trust_remote_code" in plan["command"]
    assert "--offload_folder" in plan["command"]
    assert "--use_seq_device_map" not in plan["command"]


def test_nvfp4_rejects_conflicting_offload_flags(tmp_path: Path):
    fake_mo, _ = _make_fake_modelopt_repo(tmp_path)
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "quantize_nvfp4.py"),
            "--modelopt-dir",
            str(fake_mo),
            "--output-dir",
            str(tmp_path / "out"),
            "--offload-folder",
            str(tmp_path / "offload"),
            "--use-seq-device-map",
            "--allow-any-modelopt-commit",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "cannot be combined" in res.stderr


def test_mxfp4_dry_run_plan(tmp_path: Path):
    out_dir = tmp_path / "mxfp4_out"
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "quantize_mxfp4.py"),
            "--output-dir",
            str(out_dir),
            "--mode",
            "model_free",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(res.stdout)
    assert plan["format"] == "mxfp4"
    assert plan["mode"] == "model_free"
    assert plan["layer_config"]["ngram_embedding.shard_"]["data_type"] == "mx_fp"
    assert "--scheme MXFP4" in plan["command"]
    assert "--model_free" in plan["command"]
    assert "--format llm_compressor" in plan["command"]


def test_validate_nvfp4_artifact_passes_and_detects_violations(tmp_path: Path):
    export_dir = tmp_path / "nvfp4_export"
    export_dir.mkdir()
    _populate_qwen4_companion_files(export_dir)
    (export_dir / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}}),
        encoding="utf-8",
    )
    (export_dir / "hf_quant_config.json").write_text(
        json.dumps({"quantization": {"quant_algo": "MIXED_PRECISION"}}),
        encoding="utf-8",
    )
    specs = {
        "lm_head.weight": ("BF16", [4, 4], b"\x00" * 32),
        "mtp.fc_hidden.weight": ("BF16", [4, 4], b"\x00" * 32),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": ("U8", [4, 8], b"\x11" * 32),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale": ("F8_E4M3", [4, 1], b"\x38" * 4),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2": ("F32", [], b"\x00\x00\x80\x3f"),
        f"{PLE_PREFIX}.shard_0.weight": ("F8_E4M3", [4, 4], b"\x38" * 16),
        f"{PLE_PREFIX}.weight_scale": ("F32", [], b"\x00\x00\x80\x3f"),
    }
    _write_synthetic_safetensors(export_dir / "model-00001-of-00001.safetensors", specs)
    (export_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in specs}}),
        encoding="utf-8",
    )

    result = validate_artifact(export_dir, expected_format="nvfp4")
    assert result["status"] == "structural_preflight_passed"
    assert result["packed_expert_weights"] == 1
    assert result["ple_shard_tensors"] == 1

    checksums = write_checksums(export_dir)
    assert "config.json" in checksums.read_text(encoding="utf-8")

    # Mutating a protected layer to U8 must fail validation.
    bad_specs = dict(specs)
    bad_specs["lm_head.weight"] = ("U8", [4, 4], b"\x00" * 16)
    _write_synthetic_safetensors(export_dir / "model-00001-of-00001.safetensors", bad_specs)
    with pytest.raises(ValueError, match="Protected layers"):
        validate_artifact(export_dir, expected_format="nvfp4")


def test_validate_mxfp4_artifact_passes(tmp_path: Path):
    export_dir = tmp_path / "mxfp4_export"
    export_dir.mkdir()
    _populate_qwen4_companion_files(export_dir)
    (export_dir / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "compressed-tensors", "format": "mixed-precision"}}),
        encoding="utf-8",
    )
    specs = {
        "lm_head.weight": ("BF16", [4, 4], b"\x00" * 32),
        "model.visual.pos_embed.weight": ("BF16", [4, 4], b"\x00" * 32),
        "model.language_model.layers.0.mlp.experts.0.down_proj.weight_packed": ("U8", [4, 8], b"\x22" * 32),
        "model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale": ("U8", [4, 1], b"\x7f" * 4),
        f"{PLE_PREFIX}.shard_0.weight": ("F8_E4M3", [4, 4], b"\x38" * 16),
        f"{PLE_PREFIX}.shard_0.weight_scale": ("U8", [4, 1], b"\x7f" * 4),
    }
    _write_synthetic_safetensors(export_dir / "model.safetensors", specs)

    result = validate_artifact(export_dir, expected_format="mxfp4")
    assert result["status"] == "structural_preflight_passed"
    assert result["format"] == "mxfp4"
    assert result["packed_expert_weights"] == 1
    assert result["ple_shard_tensors"] == 1


def test_sync_companion_files_copies_qwen4_assets(tmp_path: Path):
    from common import sync_companion_files

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / "tiktoken.model").write_text("bpe", encoding="utf-8")
    (src / "encoding_qwen4.py").write_text("# qwen4", encoding="utf-8")
    (src / "tokenizer-compat").mkdir()
    (src / "tokenizer-compat" / "README.md").write_text("compat", encoding="utf-8")
    (dst / "tiktoken.model").write_text("existing", encoding="utf-8")

    copied = sync_companion_files(src, dst)
    assert "encoding_qwen4.py" in copied
    assert "tokenizer-compat/" in copied
    assert "tiktoken.model" not in copied
    assert (dst / "tiktoken.model").read_text(encoding="utf-8") == "existing"
    assert (dst / "tokenizer-compat" / "README.md").is_file()


def test_ple_metadata_update_and_key_discovery(tmp_path: Path):
    from quantize_ple_fp8 import PLE_SCALE_KEY, _find_ple_keys, _update_quant_metadata

    weight_map = {
        f"{PLE_PREFIX}.shard_0.weight": "model-00001-of-00002.safetensors",
        f"{PLE_PREFIX}.shard_1.weight": "model-00002-of-00002.safetensors",
        "lm_head.weight": "model-00002-of-00002.safetensors",
    }
    by_shard = _find_ple_keys(weight_map)
    assert set(by_shard.keys()) == {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }

    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    (tmp_path / "hf_quant_config.json").write_text(
        json.dumps({"quantization": {"quant_algo": "NVFP4", "quantized_layers": {}}}),
        encoding="utf-8",
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "modelopt",
                    "quant_algo": "NVFP4",
                    "config_groups": {"group_0": {"targets": ["model.language_model.layers.0.mlp.experts"]}},
                    "quantized_layers": {},
                    "ignore": ["lm_head", f"{PLE_PREFIX}.shard_0"],
                }
            }
        ),
        encoding="utf-8",
    )

    _update_quant_metadata(tmp_path, "model-00001-of-00002.safetensors")

    idx = json.loads((tmp_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert idx["weight_map"][PLE_SCALE_KEY] == "model-00001-of-00002.safetensors"

    hq = json.loads((tmp_path / "hf_quant_config.json").read_text(encoding="utf-8"))
    assert hq["quantization"]["quant_algo"] == "MIXED_PRECISION"
    assert hq["quantization"]["quantized_layers"][PLE_PREFIX] == {"quant_algo": "FP8"}

    cfg = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    qc = cfg["quantization_config"]
    assert qc["quant_algo"] == "MIXED_PRECISION"
    assert PLE_PREFIX in qc["config_groups"]["group_1"]["targets"]
    assert all(not x.startswith(PLE_PREFIX) for x in qc["ignore"])


def test_nvfp4_ct_dry_run_and_nibble_packing(tmp_path: Path):
    out_dir = tmp_path / "nvfp4_ct_out"
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "quantize_nvfp4_ct.py"),
            "--streaming-hf",
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(res.stdout)
    assert plan["format"] == "nvfp4_compressed_tensors"
    assert plan["input_mode"] == "streaming_hf"
    assert plan["quantization_config"]["config_groups"]["group_0"]["format"] == "nvfp4-pack-quantized"

    # Verify E2M1 rounding and nibble packing math (works on all PyTorch versions)
    torch = pytest.importorskip("torch")
    from quantize_nvfp4_ct import (
        _pack_e2m1_nibbles_torch,
        _round_to_e2m1_torch,
        compute_shared_global_scale,
    )

    vals = torch.tensor([[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -6.0]], dtype=torch.float32)
    rounded = _round_to_e2m1_torch(vals)
    assert torch.equal(rounded, vals)

    packed = _pack_e2m1_nibbles_torch(vals)
    # Pair (0.0 -> 0, 0.5 -> 1): low=0, high=1 -> 0x10
    # Pair (4.0 -> 6, 6.0 -> 7): low=6, high=7 -> 0x76
    # Pair (-0.5 -> 9, -6.0 -> 15): low=9, high=15 -> 0xF9
    assert packed.tolist() == [[0x10, 0x32, 0x54, 0x76, 0xF9]]

    gs = compute_shared_global_scale(torch.tensor([[2.0]]), torch.tensor([[4.0]]))
    assert abs(gs - (448.0 * 6.0 / 4.0)) < 1e-4


def test_validate_nvfp4_ct_artifact_passes_and_requires_global_scale(tmp_path: Path):
    from quantize_nvfp4_ct import build_nvfp4_ct_quantization_config

    export_dir = tmp_path / "nvfp4_ct_export"
    export_dir.mkdir()
    _populate_qwen4_companion_files(export_dir)
    (export_dir / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": build_nvfp4_ct_quantization_config(),
                "text_config": {"ple_embedding_dtype": "float8_e4m3fn"},
            }
        ),
        encoding="utf-8",
    )
    specs = {
        "lm_head.weight": ("BF16", [4, 4], b"\x00" * 32),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_packed": ("U8", [4, 8], b"\x11" * 32),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale": ("F8_E4M3", [4, 1], b"\x38" * 4),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_global_scale": ("F32", [1], b"\x00\x00\x80\x3f"),
        f"{PLE_PREFIX}.shard_0.weight": ("F8_E4M3", [4, 4], b"\x38" * 16),
        f"{PLE_PREFIX}.weight_scale": ("BF16", [1], b"\xa8\x3b"),
    }
    _write_synthetic_safetensors(export_dir / "model.safetensors", specs)

    result = validate_artifact(export_dir, expected_format="nvfp4")
    assert result["status"] == "structural_preflight_passed"
    assert result["format"] == "nvfp4_ct"
    assert result["packed_expert_weights"] == 1

    # Missing weight_global_scale must fail
    bad_specs = {k: v for k, v in specs.items() if not k.endswith(".weight_global_scale")}
    _write_synthetic_safetensors(export_dir / "model.safetensors", bad_specs)
    with pytest.raises(ValueError, match="weight_global_scale"):
        validate_artifact(export_dir, expected_format="nvfp4_ct")


def test_mxfp4_ct_dry_run_quantization_and_validator(tmp_path: Path):
    out_dir = tmp_path / "mxfp4_ct_out"
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "quantize_mxfp4_ct.py"),
            "--streaming-hf",
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(res.stdout)
    assert plan["format"] == "mxfp4_compressed_tensors"
    assert plan["quantization_config"]["format"] == "mxfp4-pack-quantized"

    torch = pytest.importorskip("torch")
    from quantize_mxfp4_ct import build_mxfp4_ct_quantization_config, quantize_matrix_mxfp4

    # Quantize a synthetic [4, 64] matrix (2 MXFP4 blocks per row) and verify shapes/SQNR
    torch.manual_seed(42)
    w = torch.randn(4, 64, dtype=torch.float32) * 0.25
    packed, scale, sqnr = quantize_matrix_mxfp4(w)
    assert packed.dtype == torch.uint8 and list(packed.shape) == [4, 32]
    assert scale.dtype == torch.uint8 and list(scale.shape) == [4, 2]
    assert sqnr > 16.0

    # Validator accepts MXFP4-CT with official global FP8 PLE scale
    val_dir = tmp_path / "mxfp4_ct_val"
    val_dir.mkdir()
    _populate_qwen4_companion_files(val_dir)
    (val_dir / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": build_mxfp4_ct_quantization_config(),
                "text_config": {"ple_embedding_dtype": "float8_e4m3fn"},
            }
        ),
        encoding="utf-8",
    )
    specs = {
        "lm_head.weight": ("BF16", [4, 4], b"\x00" * 32),
        "model.language_model.layers.0.mlp.experts.0.down_proj.weight_packed": ("U8", [4, 32], b"\x22" * 128),
        "model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale": ("U8", [4, 2], b"\x7d" * 8),
        f"{PLE_PREFIX}.shard_0.weight": ("F8_E4M3", [4, 4], b"\x38" * 16),
        f"{PLE_PREFIX}.weight_scale": ("BF16", [1], b"\xa8\x3b"),
    }
    _write_synthetic_safetensors(val_dir / "model.safetensors", specs)
    v = validate_artifact(val_dir, expected_format="mxfp4")
    assert v["status"] == "structural_preflight_passed"
    assert v["format"] == "mxfp4"


def test_universal_mxfp4_end_to_end_lumine2_layout(tmp_path: Path):
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")

    src_dir = tmp_path / "lumine2_src"
    src_dir.mkdir()
    (src_dir / ".cache" / "huggingface").mkdir(parents=True)
    (src_dir / ".cache" / "huggingface" / "stale.lock").write_text("ignore_me", encoding="utf-8")
    (src_dir / "assets").mkdir()
    (src_dir / "assets" / "teaser.jpg").write_bytes(b"fakejpeg")
    (src_dir / "decoders" / "k562").mkdir(parents=True)
    (src_dir / "decoders" / "k562" / "model.safetensors").write_bytes(b"companion_submodel")
    (src_dir / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
    (src_dir / "tokenizer_config.json").write_text('{"tokenizer_class": "Qwen2Tokenizer"}', encoding="utf-8")
    (src_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "text_config": {"model_type": "qwen3_5_text"},
            }
        ),
        encoding="utf-8",
    )

    torch.manual_seed(7)
    # Split fused gate_proj and up_proj across two source shards to test cross-shard sibling fusion
    s1 = {
        "model.language_model.embed_tokens.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.gate_proj.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.in_proj_a.weight": torch.randn(32, 64, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.conv1d.weight": torch.randn(128, 1, 4, dtype=torch.bfloat16),
    }
    s2 = {
        "model.language_model.layers.0.mlp.up_proj.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.down_proj.weight": torch.randn(64, 128, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.in_proj_z.weight": torch.randn(64, 64, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.in_proj_b.weight": torch.randn(32, 64, dtype=torch.bfloat16),
        "model.visual.blocks.0.attn.qkv.weight": torch.randn(96, 64, dtype=torch.bfloat16),
        "mtp.layers.0.mlp.gate_proj.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(128, 64, dtype=torch.bfloat16),
    }
    safetensors_torch.save_file(s1, str(src_dir / "model-00001-of-00002.safetensors"))
    safetensors_torch.save_file(s2, str(src_dir / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in s1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in s2})
    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )

    out_dir = tmp_path / "lumine2_mxfp4_out"
    rev = "64536d015fde3c5b519b05b314ada4c64beb646f"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "quantize_universal_ct.py"),
            "--model-id",
            "LumineResearch/Lumine2",
            "--revision",
            rev,
            "--format",
            "mxfp4",
            "--source-dir",
            str(src_dir),
            "--output-dir",
            str(out_dir),
            "--model-card-template",
            str(REPO_ROOT / "templates" / "MODEL_CARD_LUMINE2_MXFP4.md"),
        ],
        check=True,
    )

    v = validate_artifact(out_dir, expected_format="mxfp4")
    assert v["status"] == "structural_preflight_passed"
    assert v["profile"] == "generic"
    # 5 heavy linear matrices quantized: gate_proj, up_proj, down_proj, in_proj_qkv, in_proj_z
    assert v["packed_linear_weights"] == 5
    write_checksums(out_dir)
    assert (out_dir / "SHA256SUMS").is_file()
    assert not (out_dir / ".cache").exists()
    assert ".cache" not in (out_dir / "SHA256SUMS").read_text(encoding="utf-8")
    assert (out_dir / "assets" / "teaser.jpg").is_file()
    assert (out_dir / "decoders" / "k562" / "model.safetensors").is_file()

    rendered_card = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "{{" not in rendered_card, "Unreplaced placeholder remained in rendered Model Card"
    assert rev in rendered_card


def test_generic_nvfp4_ct_validator_enforces_shared_fused_global_scale(tmp_path: Path):
    from quantize_universal_ct import build_universal_quantization_config

    val_dir = tmp_path / "generic_nvfp4_val"
    val_dir.mkdir()
    (val_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (val_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (val_dir / "quantization-run.json").write_text("{}", encoding="utf-8")
    (val_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "quantization_config": build_universal_quantization_config("nvfp4", ["lm_head"]),
            }
        ),
        encoding="utf-8",
    )

    shared_scale = b"\x00\x00\x80\x3f"  # 1.0f
    specs = {
        "lm_head.weight": ("BF16", [64, 64], b"\x00" * (64 * 64 * 2)),
        "model.language_model.layers.0.mlp.gate_proj.weight_packed": ("U8", [64, 32], b"\x11" * (64 * 32)),
        "model.language_model.layers.0.mlp.gate_proj.weight_scale": ("F8_E4M3", [64, 4], b"\x38" * (64 * 4)),
        "model.language_model.layers.0.mlp.gate_proj.weight_global_scale": ("F32", [1], shared_scale),
        "model.language_model.layers.0.mlp.up_proj.weight_packed": ("U8", [64, 32], b"\x22" * (64 * 32)),
        "model.language_model.layers.0.mlp.up_proj.weight_scale": ("F8_E4M3", [64, 4], b"\x38" * (64 * 4)),
        "model.language_model.layers.0.mlp.up_proj.weight_global_scale": ("F32", [1], shared_scale),
    }
    _write_synthetic_safetensors(val_dir / "model.safetensors", specs)
    res = validate_artifact(val_dir, expected_format="nvfp4_ct")
    assert res["status"] == "structural_preflight_passed"
    assert res["profile"] == "generic"
    assert res["packed_linear_weights"] == 2

    # Different weight_global_scale across gate_proj and up_proj must fail validation
    specs["model.language_model.layers.0.mlp.up_proj.weight_global_scale"] = ("F32", [1], b"\x00\x00\x00\x40")
    _write_synthetic_safetensors(val_dir / "model.safetensors", specs)
    with pytest.raises(ValueError, match="Mismatched NVFP4 weight_global_scale"):
        validate_artifact(val_dir, expected_format="nvfp4_ct")


def test_universal_protects_deepencoder_sam_and_projector_and_quantizes_unlimited_svg_moe(tmp_path: Path):
    from quantize_universal_ct import build_universal_quantization_config, should_quantize_weight

    for gs in (16, 32):
        # DeepEncoder vision components + MoE shared experts + routers + attention (when protected) stay BF16
        assert not should_quantize_weight("model.vision_model.transformer.layers.0.mlp.fc1.weight", (4096, 1024), "BF16", gs, protect_attention=True)
        assert not should_quantize_weight("model.sam_model.blocks.0.attn.qkv.weight", (2304, 768), "BF16", gs, protect_attention=True)
        assert not should_quantize_weight("model.sam_model.blocks.0.mlp.lin1.weight", (3072, 768), "BF16", gs, protect_attention=True)
        assert not should_quantize_weight("model.projector.layers.weight", (1280, 2048), "BF16", gs, protect_attention=True)
        assert not should_quantize_weight("model.layers.1.mlp.shared_experts.gate_proj.weight", (1792, 1280), "BF16", gs, protect_attention=True)
        assert not should_quantize_weight("model.layers.1.mlp.gate.weight", (64, 1280), "BF16", gs, protect_attention=True)
        assert not should_quantize_weight("model.layers.0.self_attn.q_proj.weight", (1280, 1280), "BF16", gs, protect_attention=True)
        # Layer 0 dense MLP and Layers 1..11 routed experts are divisible by 16 and 32
        assert should_quantize_weight("model.layers.0.mlp.gate_proj.weight", (6848, 1280), "BF16", gs, protect_attention=True)
        assert should_quantize_weight("model.layers.0.mlp.down_proj.weight", (1280, 6848), "BF16", gs, protect_attention=True)
        assert should_quantize_weight("model.layers.1.mlp.experts.0.gate_proj.weight", (896, 1280), "BF16", gs, protect_attention=True)
        assert should_quantize_weight("model.layers.1.mlp.experts.0.down_proj.weight", (1280, 896), "BF16", gs, protect_attention=True)

    # validate_artifact rejects quantized model.sam_model or model.projector tensors
    val_dir = tmp_path / "sam_violation"
    val_dir.mkdir()
    (val_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (val_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (val_dir / "quantization-run.json").write_text("{}", encoding="utf-8")
    (val_dir / "config.json").write_text(
        json.dumps({"model_type": "deepseek_vl_v2", "quantization_config": build_universal_quantization_config("mxfp4", ["lm_head"])}),
        encoding="utf-8",
    )
    bad_specs = {
        "model.sam_model.blocks.0.mlp.lin1.weight_packed": ("U8", [64, 32], b"\x11" * (64 * 32)),
        "model.sam_model.blocks.0.mlp.lin1.weight_scale": ("U8", [64, 2], b"\x7d" * (64 * 2)),
    }
    _write_synthetic_safetensors(val_dir / "model.safetensors", bad_specs)
    with pytest.raises(ValueError, match="Protected layers"):
        validate_artifact(val_dir, expected_format="mxfp4")


def test_universal_protects_ultravox_audio_and_shares_k_eq_v_fused_scales(tmp_path: Path):
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from quantize_universal_ct import should_quantize_weight

    for gs in (16, 32):
        assert not should_quantize_weight("audio_tower.layers.0.self_attn.q_proj.weight", (1280, 1280), "BF16", gs)
        assert not should_quantize_weight("audio_tower.layers.0.fc1.weight", (5120, 1280), "BF16", gs)
        assert not should_quantize_weight("multi_modal_projector.linear_1.weight", (4096, 10240), "BF16", gs)
        assert not should_quantize_weight("multi_modal_projector.linear_2.weight", (5376, 2048), "BF16", gs)
        assert not should_quantize_weight("language_model.model.embed_tokens.weight", (262144, 5376), "BF16", gs)
        assert should_quantize_weight("language_model.model.layers.5.self_attn.q_proj.weight", (4096, 5376), "BF16", gs)
        assert should_quantize_weight("language_model.model.layers.5.self_attn.k_proj.weight", (2048, 5376), "BF16", gs)
        assert should_quantize_weight("language_model.model.layers.5.mlp.gate_proj.weight", (21504, 5376), "BF16", gs)

    # End-to-end MXFP4 with Ultravox audio_tower, multi_modal_projector, router/head.safetensors, and k_eq_v full_attention
    src_dir = tmp_path / "sov_src"
    src_dir.mkdir()
    (src_dir / "router").mkdir()
    (src_dir / "router" / "head.safetensors").write_bytes(b"router_head")
    (src_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (src_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "ultravox", "architectures": ["UltravoxModel"]}),
        encoding="utf-8",
    )

    torch.manual_seed(11)
    s1 = {
        "audio_tower.layers.0.fc1.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "multi_modal_projector.linear_1.weight": torch.randn(64, 128, dtype=torch.bfloat16),
        "language_model.model.embed_tokens.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "language_model.model.layers.5.self_attn.q_proj.weight": torch.randn(128, 64, dtype=torch.bfloat16),
    }
    s2 = {
        "language_model.model.layers.5.self_attn.k_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16),
        "language_model.model.layers.5.self_attn.o_proj.weight": torch.randn(64, 128, dtype=torch.bfloat16),
        "language_model.model.layers.5.mlp.gate_proj.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "language_model.model.layers.5.mlp.up_proj.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "language_model.model.layers.5.mlp.down_proj.weight": torch.randn(64, 128, dtype=torch.bfloat16),
    }
    safetensors_torch.save_file(s1, str(src_dir / "model-00001-of-00002.safetensors"))
    safetensors_torch.save_file(s2, str(src_dir / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in s1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in s2})
    (src_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")

    out_dir = tmp_path / "sov_mxfp4_out"
    rev = "7afe5258479f60e3a1f00d44070fd8ced82f3bb4"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "quantize_universal_ct.py"),
            "--model-id",
            "salesforce-sovereign-intelligence/SOV-Omni-1-Mini",
            "--revision",
            rev,
            "--format",
            "mxfp4",
            "--source-dir",
            str(src_dir),
            "--output-dir",
            str(out_dir),
            "--model-card-template",
            str(REPO_ROOT / "templates" / "MODEL_CARD_SOV_OMNI_1_MINI_MXFP4.md"),
        ],
        check=True,
    )
    res = validate_artifact(out_dir, expected_format="mxfp4", profile="generic")
    assert res["status"] == "structural_preflight_passed"
    assert res["packed_linear_weights"] == 6
    assert (out_dir / "router" / "head.safetensors").is_file()
    rendered = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "{{" not in rendered
    assert rev in rendered

    # Also verify k_eq_v (q_proj + k_proj without v_proj) shared global scale validation in NVFP4
    from quantize_universal_ct import build_universal_quantization_config

    nv_val = tmp_path / "sov_nv_val"
    nv_val.mkdir()
    (nv_val / "tokenizer.json").write_text("{}", encoding="utf-8")
    (nv_val / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (nv_val / "quantization-run.json").write_text("{}", encoding="utf-8")
    (nv_val / "config.json").write_text(
        json.dumps({"model_type": "ultravox", "quantization_config": build_universal_quantization_config("nvfp4", [])}),
        encoding="utf-8",
    )
    shared = b"\x00\x00\x80\x3f"
    nv_specs = {
        "audio_tower.layers.0.fc1.weight": ("BF16", [64, 64], b"\x00" * (64 * 64 * 2)),
        "multi_modal_projector.linear_1.weight": ("BF16", [64, 64], b"\x00" * (64 * 64 * 2)),
        "language_model.model.layers.5.self_attn.q_proj.weight_packed": ("U8", [64, 32], b"\x11" * (64 * 32)),
        "language_model.model.layers.5.self_attn.q_proj.weight_scale": ("F8_E4M3", [64, 4], b"\x38" * (64 * 4)),
        "language_model.model.layers.5.self_attn.q_proj.weight_global_scale": ("F32", [1], shared),
        "language_model.model.layers.5.self_attn.k_proj.weight_packed": ("U8", [64, 32], b"\x22" * (64 * 32)),
        "language_model.model.layers.5.self_attn.k_proj.weight_scale": ("F8_E4M3", [64, 4], b"\x38" * (64 * 4)),
        "language_model.model.layers.5.self_attn.k_proj.weight_global_scale": ("F32", [1], shared),
    }
    _write_synthetic_safetensors(nv_val / "model.safetensors", nv_specs)
    nv_res = validate_artifact(nv_val, expected_format="nvfp4_ct", profile="generic")
    assert nv_res["status"] == "structural_preflight_passed"
    assert nv_res["packed_linear_weights"] == 2


def test_universal_protects_granite_docling_vision_mtp_and_attention(tmp_path: Path):
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from quantize_universal_ct import should_quantize_weight

    for gs in (16, 32):
        # Vision encoder (including 4304 non-divisible fc2), deepstack_mergers, MTP, embed_tokens, lm_head, and protected self_attn stay BF16
        assert not should_quantize_weight("model.vision_model.encoder.layers.0.mlp.fc2.weight", (1152, 4304), "BF16", gs, protect_attention=True)
        assert not should_quantize_weight("model.vision_model.connector.coarse.deepstack_mergers.0.linear_1.weight", (2048, 4608), "BF16", gs, protect_attention=True)
        assert not should_quantize_weight("mtp.layers.0.eh_proj.weight", (2048, 4096), "BF16", gs, protect_attention=True)
        assert not should_quantize_weight("model.text_model.embed_tokens.weight", (133800, 2048), "BF16", gs, protect_attention=True)
        assert not should_quantize_weight("lm_head.weight", (133800, 2048), "BF16", gs, protect_attention=True)
        assert not should_quantize_weight("model.text_model.layers.0.self_attn.q_proj.weight", (2048, 2048), "BF16", gs, protect_attention=True)
        assert should_quantize_weight("model.text_model.layers.0.mlp.gate_proj.weight", (8192, 2048), "BF16", gs, protect_attention=True)
        assert should_quantize_weight("model.text_model.layers.0.mlp.down_proj.weight", (2048, 8192), "BF16", gs, protect_attention=True)

    src_dir = tmp_path / "docling_src"
    src_dir.mkdir()
    (src_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (src_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "granite_docling", "architectures": ["GraniteDoclingForConditionalGeneration"]}),
        encoding="utf-8",
    )

    torch.manual_seed(17)
    tensors = {
        "model.vision_model.encoder.layers.0.mlp.fc2.weight": torch.randn(64, 96, dtype=torch.bfloat16),
        "model.vision_model.connector.coarse.deepstack_mergers.0.linear_1.weight": torch.randn(64, 128, dtype=torch.bfloat16),
        "mtp.layers.0.eh_proj.weight": torch.randn(64, 128, dtype=torch.bfloat16),
        "model.text_model.embed_tokens.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "model.text_model.layers.0.self_attn.q_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16),
        "model.text_model.layers.0.mlp.gate_proj.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "model.text_model.layers.0.mlp.up_proj.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "model.text_model.layers.0.mlp.down_proj.weight": torch.randn(64, 128, dtype=torch.bfloat16),
    }
    safetensors_torch.save_file(tensors, str(src_dir / "model.safetensors"))

    out_dir = tmp_path / "docling_mxfp4_out"
    rev = "1188de9c73d1944d15bbd03ea8691fffe9d1ac09"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "quantize_universal_ct.py"),
            "--model-id",
            "ibm-granite/granite-docling-v2-2b",
            "--revision",
            rev,
            "--format",
            "mxfp4",
            "--protect-attention",
            "--source-dir",
            str(src_dir),
            "--output-dir",
            str(out_dir),
            "--model-card-template",
            str(REPO_ROOT / "templates" / "MODEL_CARD_GRANITE_DOCLING_V2_2B_MXFP4.md"),
        ],
        check=True,
    )
    res = validate_artifact(out_dir, expected_format="mxfp4", profile="generic")
    assert res["status"] == "structural_preflight_passed"
    assert res["packed_linear_weights"] == 3
    rendered = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "{{" not in rendered
    assert rev in rendered


def test_universal_protects_cohere_asr_v2_and_skips_fp8_scales(tmp_path: Path):
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from quantize_universal_ct import should_quantize_weight

    for gs in (16, 32):
        assert not should_quantize_weight("transf_decoder._decoder.embedding.token_embedding.weight", (16384, 1024), "BF16", gs)
        assert not should_quantize_weight("aux_ctc.boundary_head.enc_proj.weight", (256, 1280), "BF16", gs)
        assert not should_quantize_weight("aux_ctc.heads.8.net.1.weight", (14965, 1280), "BF16", gs)
        assert not should_quantize_weight("encoder.pre_encode.out.weight", (1280, 4096), "BF16", gs)
        assert not should_quantize_weight("transf_decoder._decoder.encoder_bridge.weight", (1024, 1280), "BF16", gs)
        assert should_quantize_weight("encoder.layers.0.feed_forward1.gate_proj.weight", (3840, 1280), "BF16", gs)
        assert should_quantize_weight("encoder.layers.0.self_attn.linear_q.weight", (1280, 1280), "BF16", gs)

    src_dir = tmp_path / "cohere_src"
    src_dir.mkdir()
    (src_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (src_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "cohere_asr_v2", "architectures": ["CohereAsrV2ForConditionalGeneration"]}),
        encoding="utf-8",
    )
    # Auxiliary fp8_scales.safetensors must NOT be copied into NVFP4/MXFP4 export root
    safetensors_torch.save_file({"0.self_attn.o_proj": torch.tensor(1.0)}, str(src_dir / "fp8_scales.safetensors"))

    torch.manual_seed(23)
    tensors = {
        "transf_decoder._decoder.embedding.token_embedding.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "aux_ctc.boundary_head.enc_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16),
        "encoder.pre_encode.out.weight": torch.randn(64, 64, dtype=torch.bfloat16),
        "transf_decoder._decoder.encoder_bridge.weight": torch.randn(64, 64, dtype=torch.bfloat16),
        "encoder.layers.0.feed_forward1.gate_proj.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "encoder.layers.0.feed_forward1.up_proj.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "encoder.layers.0.feed_forward1.down_proj.weight": torch.randn(64, 128, dtype=torch.bfloat16),
    }
    safetensors_torch.save_file(tensors, str(src_dir / "model.safetensors"))

    out_dir = tmp_path / "cohere_mxfp4_out"
    rev = "48365bd792a8542f8a833ee468c261106a9dc80d"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "quantize_universal_ct.py"),
            "--model-id",
            "CohereLabs/cohere-transcribe-2.0",
            "--revision",
            rev,
            "--format",
            "mxfp4",
            "--source-dir",
            str(src_dir),
            "--output-dir",
            str(out_dir),
            "--model-card-template",
            str(REPO_ROOT / "templates" / "MODEL_CARD_COHERE_TRANSCRIBE_2_0_MXFP4.md"),
        ],
        check=True,
    )
    assert not (out_dir / "fp8_scales.safetensors").exists()
    res = validate_artifact(out_dir, expected_format="mxfp4", profile="generic")
    assert res["status"] == "structural_preflight_passed"
    assert res["packed_linear_weights"] == 3
    rendered = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "{{" not in rendered
    assert rev in rendered
    assert (out_dir / "assets" / "iteracompute-quant-chart.png").is_file()
    assert (out_dir / "assets" / "iteracompute-cover.png").is_file()


def test_hf_visuals_and_readme_upgrader_are_idempotent(tmp_path: Path):
    import render_hf_visuals as rhv
    import upgrade_hf_readmes as up

    eval_sample = {
        "benchmark_suite": "IteraCoder-36-Deterministic-Eval-v1",
        "num_tasks": 36,
        "base_model": {
            "label": "Qwen3.5-4B-Base",
            "overall_accuracy_pct": 41.67,
            "think_closure_rate_pct": 58.33,
            "mean_think_tokens": 347.5,
            "tier_mean_think_tokens": {"fast": 262.5, "deep": 401.6},
            "category_accuracy_pct": {"tool_use": 100.0, "python_swe": 8.33, "algo_reasoning": 16.67},
        },
        "finetuned_model": {
            "label": "IteraCoder-4B-Adaptive",
            "overall_accuracy_pct": 52.78,
            "think_closure_rate_pct": 69.44,
            "mean_think_tokens": 293.3,
            "tier_mean_think_tokens": {"fast": 176.8, "deep": 367.4},
            "category_accuracy_pct": {"tool_use": 100.0, "python_swe": 16.67, "algo_reasoning": 41.67},
        },
        "comparison_summary": {
            "overall_accuracy_delta_pp": 11.11,
            "fast_tier_think_token_reduction_pct": 32.65,
            "think_token_reduction_pct": 15.59,
            "mean_latency_speedup_x": 1.12,
        },
    }
    eval_png = rhv.render_eval_chart(
        title="IteraCoder-4B-Adaptive",
        eval_data=eval_sample,
        output_path=tmp_path / "eval.png",
    )
    assert eval_png.is_file() and eval_png.stat().st_size > 20_000

    raw_card = """---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
---

<div align="center">

# SampleModel

[![Weights](https://img.shields.io/badge/Weights-4.0_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/SampleModel-NVFP4)

</div>

---

## Memory & Deployment Comparison

Table goes here.
"""
    once = up.upgrade_readme_text(raw_card, repo_id="IteraCompute/SampleModel-NVFP4", has_quant_chart=True)
    twice = up.upgrade_readme_text(once, repo_id="IteraCompute/SampleModel-NVFP4", has_quant_chart=True)
    assert once == twice
    assert "thumbnail: https://huggingface.co/IteraCompute/SampleModel-NVFP4/resolve/main/assets/iteracompute-cover.png" in once
    assert "<!-- ITERACOMPUTE_HERO_END -->\n\n# SampleModel" in once
    assert "assets/iteracompute-quant-chart.png" in once
    assert "https://iteracompute.com/harness/" in once
    assert "https://iteracompute.com/models/" in once
    assert "IteraBot" in once


def test_universal_protects_lumine2_en_and_minicpmo_subsystems(tmp_path: Path):
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from quantize_universal_ct import should_quantize_weight

    for gs in (16, 32):
        # Lumine2-EN (Qwen3.5 VLM + DeltaNet + MTP)
        assert not should_quantize_weight("model.visual.blocks.0.attn.qkv.weight", (3456, 1152), "BF16", gs)
        assert not should_quantize_weight("model.language_model.layers.0.linear_attn.in_proj_a.weight", (32, 4096), "BF16", gs)
        assert not should_quantize_weight("mtp.layers.0.mlp.gate_proj.weight", (12288, 4096), "BF16", gs)
        assert not should_quantize_weight("model.language_model.embed_tokens.weight", (248320, 4096), "BF16", gs)
        assert should_quantize_weight("model.language_model.layers.0.mlp.gate_proj.weight", (12288, 4096), "BF16", gs)
        assert should_quantize_weight("model.language_model.layers.3.self_attn.q_proj.weight", (4096, 4096), "BF16", gs)

        # MiniCPMO defensive vision/audio/tts/resampler protection
        assert not should_quantize_weight("vpm.encoder.layers.0.mlp.fc2.weight", (1152, 4304), "BF16", gs)
        assert not should_quantize_weight("apm.layers.0.fc1.weight", (5120, 1280), "BF16", gs)
        assert not should_quantize_weight("tts.model.layers.0.mlp.gate_proj.weight", (2048, 768), "BF16", gs)
        assert not should_quantize_weight("resampler.kv_proj.weight", (4096, 1152), "BF16", gs)
        assert not should_quantize_weight("audio_projection_layer.linear1.weight", (4096, 1280), "BF16", gs)

    # Check zero AI arrows in new Lumine2-EN templates & notebook 13
    for rel in (
        "templates/MODEL_CARD_LUMINE2_EN_NVFP4.md",
        "templates/MODEL_CARD_LUMINE2_EN_MXFP4.md",
        "notebooks/13_colab_lumine2_en_nvfp4_mxfp4.ipynb",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for arrow in ("\u2192", "\u2190", "\u2191", "\u2193", "\u21d2"):
            assert arrow not in txt, f"Disallowed arrow {arrow!r} found in {rel}"

    src_dir = tmp_path / "lumine2_en_src"
    src_dir.mkdir()
    (src_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (src_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"]}),
        encoding="utf-8",
    )

    torch.manual_seed(31)
    tensors = {
        "model.visual.blocks.0.attn.qkv.weight": torch.randn(64, 64, dtype=torch.bfloat16),
        "model.language_model.embed_tokens.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "mtp.layers.0.mlp.gate_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.in_proj_a.weight": torch.randn(32, 64, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.gate_proj.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.up_proj.weight": torch.randn(128, 64, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.down_proj.weight": torch.randn(64, 128, dtype=torch.bfloat16),
    }
    safetensors_torch.save_file(tensors, str(src_dir / "model.safetensors"))

    out_dir = tmp_path / "lumine2_en_mxfp4_out"
    rev = "6bad6ea536dd9464fdc27b0953f494fe3b519bbb"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "quantize_universal_ct.py"),
            "--model-id",
            "LumineResearch/Lumine2-EN",
            "--revision",
            rev,
            "--format",
            "mxfp4",
            "--source-dir",
            str(src_dir),
            "--output-dir",
            str(out_dir),
            "--model-card-template",
            str(REPO_ROOT / "templates" / "MODEL_CARD_LUMINE2_EN_MXFP4.md"),
        ],
        check=True,
    )
    res = validate_artifact(out_dir, expected_format="mxfp4", profile="generic")
    assert res["status"] == "structural_preflight_passed"
    assert res["packed_linear_weights"] == 3
    rendered = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "{{" not in rendered
    assert rev in rendered
    assert "thumbnail: https://huggingface.co/IteraCompute/Lumine2-EN-MXFP4/resolve/main/assets/iteracompute-cover.png" in rendered
    assert (out_dir / "assets" / "iteracompute-quant-chart.png").is_file()
    assert (out_dir / "assets" / "iteracompute-cover.png").is_file()









