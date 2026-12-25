# Copyright (C) 2026 InVRAM Labs / Christopher J. H. Christensen.
# Non-Converting Free Local / Commercial Binary License — Patent Pending (no Apache/MIT patent grant; see LICENSE).
"""Unit tests for the hardware-aware 3-model `invram-run setup` wizard catalog."""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys
import tempfile
from typing import Dict
from unittest import mock

from invram_run import cli as run_cli


def test_recommend_model_repo_and_aliases() -> None:
    assert run_cli.recommend_model_repo(8.0) == run_cli.QWEN4_8GB_HF_REPO
    assert run_cli.recommend_model_repo(10.0) == run_cli.QWEN4_8GB_HF_REPO
    assert run_cli.recommend_model_repo(12.0) == run_cli.DEFAULT_HF_REPO
    assert run_cli.recommend_model_repo(24.0) == run_cli.DEFAULT_HF_REPO
    assert run_cli.recommend_model_repo(96.0) == run_cli.DEEPSEEK_V4_HF_REPO
    assert run_cli.recommend_model_repo(0.0) == run_cli.DEFAULT_HF_REPO

    assert run_cli.resolve_model_repo_alias("qwen4-8gb") == run_cli.QWEN4_8GB_HF_REPO
    assert run_cli.resolve_model_repo_alias("qwen4-12gb") == run_cli.DEFAULT_HF_REPO
    assert run_cli.resolve_model_repo_alias("deepseek-v4.1") == run_cli.DEEPSEEK_V4_HF_REPO
    assert run_cli.resolve_model_repo_alias("1214") == run_cli.DEEPSEEK_V4_HF_REPO
    assert run_cli.resolve_model_repo_alias("org/custom-repo") == "org/custom-repo"
    assert run_cli.resolve_model_repo_alias(None) is None


def test_select_repo_files_includes_encoding_and_ed25519_sig() -> None:
    dsv4_tree = [
        {"type": "file", "path": "SHA256SUMS", "size": 512},
        {"type": "file", "path": "SHA256SUMS.sig", "size": 64},
        {"type": "file", "path": "INVRAM_RELEASE_SIGNING_KEY.pub", "size": 113},
        {"type": "file", "path": "codebooks_vq1.safetensors", "size": 12},
        {"type": "file", "path": "v41_maxcrush_layers_00_03.safetensors", "size": 16},
        {"type": "file", "path": "encoding/encoding.py", "size": 32},
        {"type": "file", "path": "inference/model.py", "size": 18},
        {"type": "file", "path": "tokenizer.json", "size": 2},
        {"type": "file", "path": "engram_L01_g8d_256.mmap.bin", "size": 128},
    ]
    sel_none = {x["path"] for x in run_cli._select_repo_files(dsv4_tree, "none", repo_id=run_cli.DEEPSEEK_V4_HF_REPO)}
    assert "encoding/encoding.py" in sel_none
    assert "inference/model.py" in sel_none
    assert "SHA256SUMS.sig" in sel_none
    assert "INVRAM_RELEASE_SIGNING_KEY.pub" in sel_none
    assert "engram_L01_g8d_256.mmap.bin" not in sel_none

    sel_ram = {x["path"] for x in run_cli._select_repo_files(dsv4_tree, "ram", repo_id=run_cli.DEEPSEEK_V4_HF_REPO)}
    assert "engram_L01_g8d_256.mmap.bin" in sel_ram

    qwen8_tree = [
        {"type": "file", "path": "SHA256SUMS", "size": 256},
        {"type": "file", "path": "SHA256SUMS.sig", "size": 64},
        {"type": "file", "path": "INVRAM_RELEASE_SIGNING_KEY.pub", "size": 113},
        {"type": "file", "path": "Qwen4-35B-A3B-8GB-v1.2.g8d", "size": 9259372544},
        {"type": "file", "path": "config.json", "size": 3819},
        {"type": "file", "path": "tokenizer_config.json", "size": 7334},
        {"type": "file", "path": "README.md", "size": 7000},
    ]
    sel_q8 = {x["path"] for x in run_cli._select_repo_files(qwen8_tree, "none", repo_id=run_cli.QWEN4_8GB_HF_REPO)}
    assert "Qwen4-35B-A3B-8GB-v1.2.g8d" in sel_q8
    assert "SHA256SUMS.sig" in sel_q8
    assert "INVRAM_RELEASE_SIGNING_KEY.pub" in sel_q8
    assert "README.md" not in sel_q8
    assert run_cli.is_single_edition_qwen4_hf_repo(run_cli.QWEN4_8GB_HF_REPO, qwen8_tree) is True


def test_download_handles_binary_sha256sums_sig() -> None:
    with tempfile.TemporaryDirectory() as td:
        model_dir = pathlib.Path(td) / "q8"
        g8d_bytes = b"G8D\x00test-payload"
        payloads: Dict[str, bytes] = {
            "Qwen4-35B-A3B-8GB-v1.2.g8d": g8d_bytes,
            "config.json": b"{}",
            "SHA256SUMS.sig": bytes(range(64)),
            "INVRAM_RELEASE_SIGNING_KEY.pub": b"-----BEGIN PUBLIC KEY-----\nTEST\n-----END PUBLIC KEY-----\n",
        }
        sha_lines = [
            f"{hashlib.sha256(payloads[k]).hexdigest()}  {k}"
            for k in ("Qwen4-35B-A3B-8GB-v1.2.g8d", "config.json")
        ]
        payloads["SHA256SUMS"] = ("\n".join(sha_lines) + "\n").encode("utf-8")
        tree = [{"type": "file", "path": k, "size": len(v)} for k, v in payloads.items()]

        def _fake_urllib(url: str, dst: pathlib.Path, *, as_json: bool = False) -> None:
            rel = url.split("/resolve/main/", 1)[1]
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(payloads[rel])

        with mock.patch.object(run_cli, "_fetch_hf_tree", return_value=tree), \
             mock.patch.object(run_cli, "_download_file_urllib", side_effect=_fake_urllib), \
             mock.patch.dict(sys.modules, {"huggingface_hub": None}):
            res = run_cli._download_and_verify_pack(run_cli.QWEN4_8GB_HF_REPO, model_dir, "none")
            files = {f["file"] for f in res["files"]}
            assert "Qwen4-35B-A3B-8GB-v1.2.g8d" in files
            assert "SHA256SUMS.sig" in files
            assert "INVRAM_RELEASE_SIGNING_KEY.pub" in files


def test_setup_wizard_auto_recommends_by_vram() -> None:
    def _make_args(yes: bool = True, repo=None) -> argparse.Namespace:
        return argparse.Namespace(
            yes=yes,
            engram=None,
            engram_device="cpu",
            client="claude-code",
            repo=repo,
            model_dir=None,
            model_name=run_cli.DEFAULT_MODEL_NAME,
            loop_escape="rollback",
            park="ram",
            ram_budget="auto",
            host="127.0.0.1",
            port=8088,
            no_download=True,
            launch=False,
            no_launch=True,
            json=True,
        )

    # 8 GB GPU -> Qwen4-35B-A3B-8GB-v1.2 (engram=none)
    rc, s8 = run_cli.run_setup_wizard(
        _make_args(yes=True, repo=None),
        doctor_fn=lambda: {"host_ram_gb": 32.0, "vram_gb": 8.0, "gpus": [{"name": "RTX 4060 8GB"}]},
    )
    assert rc == 0
    assert s8["config"]["repo"] == run_cli.QWEN4_8GB_HF_REPO
    assert s8["config"]["engram"] == "none"

    # 12 GB GPU -> Qwen4-35B-A3B-Gauss8D-12GB-1M (32 GB RAM -> full size, ram storage)
    rc, s12 = run_cli.run_setup_wizard(
        _make_args(yes=True, repo=None),
        doctor_fn=lambda: {"host_ram_gb": 32.0, "vram_gb": 12.0, "gpus": [{"name": "RTX 3060 12GB"}]},
    )
    assert rc == 0
    assert s12["config"]["repo"] == run_cli.DEFAULT_HF_REPO
    assert s12["config"]["engram_size"] == "full"
    assert s12["config"]["engram"] == "ram"
    assert s12["config"]["engram_storage"] == "ram"

    # 96 GB GPU -> DeepSeek-V4.1-Flash-1214-MaxCrush-96GB (128 GB RAM -> full + ram)
    rc, s96 = run_cli.run_setup_wizard(
        _make_args(yes=True, repo=None),
        doctor_fn=lambda: {"host_ram_gb": 128.0, "vram_gb": 96.0, "gpus": [{"name": "RTX PRO 6000 96GB"}]},
    )
    assert rc == 0
    assert s96["config"]["repo"] == run_cli.DEEPSEEK_V4_HF_REPO
    assert s96["config"]["is_deepseek_v4"] is True
    assert s96["config"]["engram_size"] in ("full", "none")

    # Interactive picker: 12 GB user chooses [1] Qwen4 8 GB v1.2 -> skips Engram prompt cleanly
    answers = iter(["1", "", "", ""])  # model=1, quick-start=Enter
    rc, si = run_cli.run_setup_wizard(
        _make_args(yes=False, repo=None),
        input_fn=lambda _p: next(answers),
        doctor_fn=lambda: {"host_ram_gb": 32.0, "vram_gb": 12.0, "gpus": [{"name": "RTX 3060 12GB"}]},
    )
    assert rc == 0
    assert si["config"]["repo"] == run_cli.QWEN4_8GB_HF_REPO
    assert si["config"]["engram"] == "none"
    assert si["config"]["engram_size"] == "none"


def test_universal_engram_catalog_unreleased_schema_and_coding_engram_files() -> None:
    """Verify qwen4-8gb readiness, unreleased Qwen4-27B Coding schema, and Coding Engram file selection."""
    # Unreleased schema exists and is NOT leaked into public MODEL_CATALOG
    assert "qwen4-27b-coding-devedition" in run_cli.UNRELEASED_MODEL_SCHEMAS
    coding_schema = run_cli.UNRELEASED_MODEL_SCHEMAS["qwen4-27b-coding-devedition"]
    assert coding_schema["published"] is False
    assert coding_schema["repo"] is None
    assert coding_schema["engram_sizes"] == ("none", "compact")
    assert all(m["id"] != "qwen4-27b-coding-devedition" for m in run_cli.MODEL_CATALOG)

    # qwen4-8gb has ready_engram_sizes so flipping single_edition_no_engram=False works cleanly
    q8_spec = run_cli.get_catalog_spec("qwen4-8gb")
    assert q8_spec is not None
    assert q8_spec["ready_engram_sizes"] == ("none", "compact", "full")

    # Compact Coding Engram sidecars (`engram_coding_1.9g.bin` + meta) detected and selected cleanly
    coding_tree = [
        {"type": "file", "path": "config.json", "size": 2048},
        {"type": "file", "path": "Qwen4-27B-Coding.g8d", "size": 12000000000},
        {"type": "file", "path": "engram_coding_1.9g.bin", "size": 1900000000},
        {"type": "file", "path": "engram_coding_1.9g_meta.json", "size": 4096},
    ]
    assert run_cli.detect_repo_tree_engram_sizes(coding_tree) == ["compact"]
    sel_compact = {x["path"] for x in run_cli._select_repo_files(coding_tree, "ram", engram_size="compact")}
    assert "engram_coding_1.9g.bin" in sel_compact
    assert "engram_coding_1.9g_meta.json" in sel_compact
    sel_none = {x["path"] for x in run_cli._select_repo_files(coding_tree, "none", engram_size="none")}
    assert "engram_coding_1.9g.bin" not in sel_none


def main() -> None:
    test_recommend_model_repo_and_aliases()
    test_select_repo_files_includes_encoding_and_ed25519_sig()
    test_download_handles_binary_sha256sums_sig()
    test_setup_wizard_auto_recommends_by_vram()
    test_universal_engram_catalog_unreleased_schema_and_coding_engram_files()
    print("ALL 5 SETUP WIZARD CATALOG TESTS PASSED!")


if __name__ == "__main__":
    main()
