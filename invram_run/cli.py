# Copyright (C) 2026 InVRAM Labs / Christopher J. H. Christensen.
# Non-Converting Free Local / Commercial Binary License — Patent Pending (no Apache/MIT patent grant; see LICENSE).
"""`invram-run` CLI entrypoint (`setup`, `launch`, `doctor`, `serve`, `inspect`, `update`)."""
from __future__ import annotations

import os

# Prevent CUDA allocator fragmentation OOMs on physical 12 GB GPUs (must be set before `import torch`).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import hashlib
import json
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import threading
import urllib.request
import webbrowser
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from invram_run import __version__ as INVRAM_RUN_VERSION
from invram_run.doctor import doctor_main, run_doctor
from invram_run.launcher import get_profile_path, install_desktop_launcher, run_launch_command
from invram_run.setup_wizard import (
    prompt_quickstart_or_customize,
    render_compact_setup_header,
    select_model_interactive,
)
from invram_run.tui import (
    HAS_RICH,
    get_console,
    render_brand_header,
    render_code_card,
    render_inspect_panel,
    render_ready_card,
    render_serve_panel,
    render_update_card,
    render_update_notice_line,
    sha256_file_with_progress,
    tui_confirm,
    tui_select,
    tui_text,
)

PYPI_PACKAGE_JSON_URL = "https://pypi.org/pypi/invram-run/json"

DEFAULT_HF_REPO = "InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M"
QWEN4_8GB_HF_REPO = "InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-8GB-1M"
QWEN4_27B_12GB_HF_REPO = "InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M"
MUSE_GLIMMER_12GB_HF_REPO = "InVRAM-Labs/Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M"
DEEPSEEK_V4_HF_REPO = "InVRAM-Labs/DeepSeek-V4.1-Flash-1214-MaxCrush-96GB"
DEFAULT_MODEL_NAME = "invram-g8d-local"
DEFAULT_MAX_SEQ_LEN = 8192
DEEPSEEK_V4_DEFAULT_MAX_SEQ_LEN = 1048576

MODEL_CATALOG: Tuple[Dict[str, Any], ...] = (
    {
        "id": "qwen4-8gb",
        "repo": QWEN4_8GB_HF_REPO,
        "short_name": "Qwen4-35B-A3B (8 GB)",
        "vram_short": "8.0 GB",
        "download_short": "9.3 GB",
        "context_short": "1M ctx",
        "label": "Qwen4-35B-A3B Gauss8D 8 GB 1M (7.98 GiB VRAM, 9.26 GB download)",
        "vram_band": "8-12 GB GPUs",
        "min_vram_gb": 7.5,
        "needs_tag": "Needs 8 GB+",
        "summary": "Fast coding & JSON (108 tok/s on RTX 3060), single file, 1M context via host RAM KV",
        "base_disk_gb": 9.5,
        "single_edition_no_engram": True,
    },
    {
        "id": "qwen4-12gb",
        "repo": DEFAULT_HF_REPO,
        "short_name": "Qwen4-35B-A3B (12 GB)",
        "vram_short": "10.8 GB",
        "download_short": "12.0 GB",
        "context_short": "1M ctx",
        "label": "Qwen4-35B-A3B Gauss8D 12 GB 1M (10.76 GiB VRAM, 12.0 GB + optional 10.6 GB Engram)",
        "vram_band": "12-80 GB GPUs",
        "min_vram_gb": 11.2,
        "needs_tag": "Needs 12 GB+",
        "summary": "50/50 strict coding agent, 58.1% GPQA-Diamond, 1M context + optional CPU knowledge pack",
        "base_disk_gb": 12.2,
        "single_edition_no_engram": False,
    },
    {
        "id": "qwen4-27b-12gb",
        "repo": QWEN4_27B_12GB_HF_REPO,
        "short_name": "Qwen4-27B Dense (12 GB)",
        "vram_short": "11.2 GB",
        "download_short": "13.9 GB",
        "context_short": "1M ctx",
        "label": "Qwen4-27B-Dense Gauss8D 12 GB 1M (11.15 GiB VRAM, 13.9 GB single .g8d)",
        "vram_band": "12-80 GB GPUs",
        "min_vram_gb": 11.2,
        "needs_tag": "Needs 12 GB+",
        "summary": "Dense 27B coding & reasoning + 1M context + lossless MTP, 100% HumanEval-32",
        "base_disk_gb": 14.2,
        "single_edition_no_engram": True,
    },
    {
        "id": "muse-glimmer-12gb",
        "repo": MUSE_GLIMMER_12GB_HF_REPO,
        "short_name": "Muse-Glimmer 30B (12 GB)",
        "vram_short": "9.2 GB",
        "download_short": "12.0 GB",
        "context_short": "1M ctx",
        "label": "Muse-Glimmer-1.5-30B Gauss8D 12 GB 1M (9.17 GiB weights w/ DFlash-2, optional Vision/Video)",
        "vram_band": "12-80 GB GPUs",
        "min_vram_gb": 11.2,
        "needs_tag": "Needs 12 GB+",
        "summary": "Dense 30B + 1M context + on-demand Image & Video vision (0 MiB idle vision VRAM)",
        "base_disk_gb": 12.0,
        "single_edition_no_engram": True,
    },
    {
        "id": "deepseek-v4.1",
        "repo": DEEPSEEK_V4_HF_REPO,
        "short_name": "DeepSeek-V4.1 748B (96 GB)",
        "vram_short": "91.5 GB",
        "download_short": "91.0 GB",
        "context_short": "1M ctx",
        "label": "DeepSeek-V4.1-Flash-1214 Max Crush 748B (91.5-94.0 GiB VRAM, ~91 GB + optional 24.3 GB Engram)",
        "vram_band": "96 GB+ GPUs (e.g. RTX PRO 6000)",
        "min_vram_gb": 90.0,
        "needs_tag": "Needs 96 GB+",
        "summary": "748B MoE frontier + full 1M context + 3x MTP (84-99 tok/s, 85.98% HumanEval)",
        "base_disk_gb": 92.0,
        "single_edition_no_engram": False,
    },
)

MODEL_ALIASES: Dict[str, str] = {
    "qwen4-8gb": QWEN4_8GB_HF_REPO,
    "qwen4-8gb-v1.2": QWEN4_8GB_HF_REPO,
    "8gb": QWEN4_8GB_HF_REPO,
    "qwen4-12gb": DEFAULT_HF_REPO,
    "qwen4-12gb-v1.1.5": DEFAULT_HF_REPO,
    "12gb": DEFAULT_HF_REPO,
    "qwen4-27b-12gb": QWEN4_27B_12GB_HF_REPO,
    "qwen4-27b": QWEN4_27B_12GB_HF_REPO,
    "27b": QWEN4_27B_12GB_HF_REPO,
    "muse-glimmer-12gb": MUSE_GLIMMER_12GB_HF_REPO,
    "glimmer-12gb": MUSE_GLIMMER_12GB_HF_REPO,
    "glimmer": MUSE_GLIMMER_12GB_HF_REPO,
    "muse-glimmer": MUSE_GLIMMER_12GB_HF_REPO,
    "deepseek-v4.1": DEEPSEEK_V4_HF_REPO,
    "deepseek-v4": DEEPSEEK_V4_HF_REPO,
    "1214": DEEPSEEK_V4_HF_REPO,
    "96gb": DEEPSEEK_V4_HF_REPO,
}

ENGRAM_TIER_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "none",
        "size_label": "0 MB",
        "extra_gb": 0.0,
        "summary": "Zero-Engram Flagship (single 12.0 GB coding & reasoning file, 0 VRAM)",
        "ram_band": "4-32 GB RAM PCs",
    },
    {
        "id": "full",
        "size_label": "+10.6 GB",
        "extra_gb": 10.8,
        "summary": "Full-Engram Knowledge Pack (CPU-pinned INT4 knowledge table, 58% TriviaQA, 50/50 AgentSmoke-50, 58.1% GPQA, 0 VRAM)",
        "ram_band": "32-64+ GB RAM PCs",
    },
)

DEEPSEEK_V4_ENGRAM_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "ram",
        "size_label": "+24.3 GB",
        "extra_gb": 24.3,
        "summary": "RAM-Pinned Engram (mmap + MADV_WILLNEED, 0 MiB VRAM, fastest 0.04 tok/s overhead)",
        "ram_band": "64+ GB RAM hosts",
    },
    {
        "id": "nvme",
        "size_label": "+24.3 GB",
        "extra_gb": 24.3,
        "summary": "Direct NVMe Engram (mmap + MADV_RANDOM, 0 MiB VRAM, minimal host RAM)",
        "ram_band": "16-48 GB RAM hosts with fast NVMe",
    },
    {
        "id": "none",
        "size_label": "0 MB",
        "extra_gb": 0.0,
        "summary": "Zero-Engram Bypass (skips 24.3 GB engram_*.mmap.bin download, 0 MiB VRAM, 0 GB RAM)",
        "ram_band": "Minimal download / fast boot",
    },
)

CLIENT_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("claude-code", "Claude Code (Anthropic /v1/messages)"),
    ("hermes", "Hermes Agent (OpenAI /v1)"),
    ("cline", "Cline / Roo Code (OpenAI Compatible)"),
    ("open-webui", "Open WebUI (OpenAI /v1)"),
    ("aider", "Aider (OpenAI /v1)"),
    ("cursor", "Cursor (Custom OpenAI Base URL)"),
    ("none", "Skip client snippet"),
)


def resolve_model_repo_alias(raw_repo: Optional[str]) -> Optional[str]:
    """Expand short catalog aliases (`qwen4-8gb`, `qwen4-12gb`, `deepseek-v4.1`, `1214`) to HF repo IDs."""
    if raw_repo is None:
        return None
    s = str(raw_repo).strip()
    if not s:
        return None
    return MODEL_ALIASES.get(s.lower(), s)


def recommend_model_repo(vram_gb: float, host_ram_gb: float = 0.0) -> str:
    """Dynamically recommend the best InVRAM Labs public HF release for the detected GPU VRAM."""
    if vram_gb >= 90.0:
        return DEEPSEEK_V4_HF_REPO
    if 0.0 < vram_gb < 11.2:
        return QWEN4_8GB_HF_REPO
    return DEFAULT_HF_REPO


def is_single_edition_qwen4_hf_repo(
    repo_id: str,
    repo_files: Optional[Sequence[Dict[str, Any]]] = None,
) -> bool:
    """Return True if a Qwen4 repo ships a single self-contained Zero-Engram `.g8d` (e.g. `Qwen4-35B-A3B-8GB-v1.2`)."""
    low = str(repo_id or "").lower().rstrip("/")
    if low == QWEN4_8GB_HF_REPO.lower() or "8gb-v1.2" in low:
        return True
    if repo_files and not is_deepseek_v4_hf_repo(repo_id, repo_files):
        has_engram = any(
            item.get("type") == "file" and pathlib.Path(str(item.get("path", ""))).name.lower().startswith("engram_")
            for item in repo_files
        )
        g8ds = [
            item for item in repo_files
            if item.get("type") == "file" and str(item.get("path", "")).lower().endswith(".g8d")
        ]
        if len(g8ds) == 1 and not has_engram:
            return True
    return False


def is_deepseek_v4_hf_repo(
    repo_id: str,
    repo_files: Optional[Sequence[Dict[str, Any]]] = None,
) -> bool:
    """Return True if `repo_id` or its file tree corresponds to a DeepSeek-V4.1 Max Crush pack."""
    low = str(repo_id or "").lower()
    if any(tok in low for tok in ("deepseek_v4", "deepseek-v4", "deepseekv4", "1214")):
        return True
    if repo_files:
        for item in repo_files:
            if item.get("type") != "file":
                continue
            rpath = str(item.get("path", ""))
            base = pathlib.Path(rpath).name.lower()
            if (base.startswith("v41_maxcrush_layers_") and base.endswith(".safetensors")) or base in (
                "codebooks_vq1.safetensors",
                "deepseek_v4_manifest.json",
            ):
                return True
    return False


def recommend_engram_tier(host_ram_gb: float) -> str:
    """Dynamically recommend Zero-Engram Flagship (`none`) vs Full-Engram Knowledge Pack (`full`, 0 MiB VRAM)."""
    if host_ram_gb >= 31.0:
        return "full"
    return "none"


def recommend_deepseek_v4_engram_mode(host_ram_gb: float, free_disk_gb: float = 0.0) -> str:
    """Dynamically recommend `ram`, `nvme`, or `none` (0 MiB VRAM) for DeepSeek-V4.1 Max Crush."""
    if host_ram_gb >= 60.0 and (free_disk_gb <= 0.0 or free_disk_gb >= 115.0):
        return "ram"
    if free_disk_gb <= 0.0 or free_disk_gb >= 115.0:
        return "nvme"
    return "none"


def _free_disk_gb(path: pathlib.Path) -> float:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        return round(shutil.disk_usage(probe).free / 1e9, 1)
    except Exception:
        return 0.0


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _parse_sha256sums(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 2 and len(parts[0]) == 64:
            fname = parts[-1].lstrip("*")
            if fname.startswith("./"):
                fname = fname[2:]
            out[fname] = parts[0].lower()
    return out


def _is_deepseek_v4_engram_file(rpath: str) -> bool:
    low = rpath.lower().replace("\\", "/")
    base = pathlib.Path(low).name
    if low.startswith(("engram/", "engram_vq1/")):
        return True
    if base.startswith("engram_") and base.endswith((".mmap.bin", ".bin", ".meta.json", ".safetensors")):
        return True
    return False


def _select_repo_files(
    repo_files: Sequence[Dict[str, Any]],
    engram_tier: str,
    repo_id: str = "",
) -> List[Dict[str, Any]]:
    """Select tier-matched model pack + tokenizer/config files PLUS matching Engram sidecar files."""
    core_exact = {
        "config.json",
        "configuration.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "tiktoken.model",
        "tokenization_qwen4.py",
        "encoding_qwen4.py",
        "processing_qwen4.py",
        "preprocessor_config.json",
        "processor_config.json",
        "video_preprocessor_config.json",
        "qwen4_detector.py",
        "deepseek_v4_manifest.json",
        "sharded_manifest.json",
        "LICENSE",
        "SHA256SUMS",
        "SHA256SUMS.txt",
        "SHA256SUMS.sig",
        "INVRAM_RELEASE_SIGNING_KEY.pub",
    }

    if is_deepseek_v4_hf_repo(repo_id, repo_files):
        eff_eng = str(engram_tier or "ram").strip().lower()
        selected_ds: List[Dict[str, Any]] = []
        for item in repo_files:
            if item.get("type") != "file":
                continue
            rpath = str(item.get("path", "")).replace("\\", "/")
            low = rpath.lower()
            base = pathlib.Path(rpath).name
            base_low = base.lower()

            if _is_deepseek_v4_engram_file(rpath):
                if eff_eng != "none":
                    selected_ds.append(item)
                continue

            if low.startswith(("inference/", "encoding/")):
                selected_ds.append(item)
                continue

            if "/" in rpath:
                continue

            if base in core_exact:
                selected_ds.append(item)
                continue
            if base_low.endswith(".g8d"):
                selected_ds.append(item)
                continue
            if base_low.endswith(".safetensors") and (
                base_low.startswith("v41_")
                or base_low == "codebooks_vq1.safetensors"
            ):
                selected_ds.append(item)
                continue
        return selected_ds

    tier_prefixes = {
        "full": ("engram_full", "engram_int4", "engram_int8", "engram_"),
    }
    selected: List[Dict[str, Any]] = []
    g8d_candidates: List[Dict[str, Any]] = []
    for item in repo_files:
        if item.get("type") != "file":
            continue
        rpath = str(item.get("path", ""))
        if "/" in rpath:
            continue
        low = rpath.lower()
        if rpath in core_exact:
            selected.append(item)
            continue
        if low.endswith(".g8d"):
            g8d_candidates.append(item)
            continue
        if engram_tier in tier_prefixes:
            prefs = tier_prefixes[engram_tier]
            if engram_tier == "full":
                if (
                    low.startswith(("engram_full", "engram_int4", "engram_int8"))
                    or low in ("engram_int4.bin", "engram_int8.bin", "engram_scales.bin", "engram_meta.json")
                ):
                    selected.append(item)
            elif any(low.startswith(p) for p in prefs):
                selected.append(item)

    if g8d_candidates:
        preferred_suffix = "-full-engram.g8d" if engram_tier == "full" else "-zero-engram.g8d"
        picked = next(
            (it for it in g8d_candidates if str(it.get("path", "")).lower().endswith(preferred_suffix)),
            g8d_candidates[0],
        )
        selected.append(picked)
    return selected


def _fetch_hf_tree(repo_id: str) -> List[Dict[str, Any]]:
    url = f"https://huggingface.co/api/models/{repo_id}/tree/main?recursive=true"
    req = urllib.request.Request(url, headers={"User-Agent": f"invram-run/{INVRAM_RUN_VERSION}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file_urllib(url: str, dst: pathlib.Path, *, as_json: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": f"invram-run/{INVRAM_RUN_VERSION}"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        if HAS_RICH and not as_json and total > 0 and not os.environ.get("NO_COLOR") and os.environ.get("INVRAM_PLAIN_CLI") != "1":
            from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TimeRemainingColumn, TransferSpeedColumn

            console = get_console()
            with Progress(
                TextColumn("[bold cyan]Download[/bold cyan] [white]{task.description}[/white]"),
                BarColumn(bar_width=28, complete_style="bright_cyan", finished_style="bold green"),
                DownloadColumn(),
                TransferSpeedColumn(),
                TimeRemainingColumn(),
                console=console,
            ) as prog:
                tid = prog.add_task(dst.name, total=total)
                while True:
                    buf = resp.read(1024 * 1024)
                    if not buf:
                        break
                    fh.write(buf)
                    prog.update(tid, advance=len(buf))
        else:
            done = 0
            last_pct = -5
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                fh.write(buf)
                done += len(buf)
                if total > 0 and not as_json:
                    pct = int((done * 100) // total)
                    if pct >= last_pct + 5 or done == total:
                        last_pct = pct
                        print(
                            f"\r  downloading {dst.name}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB ({pct:3d}%)",
                            end="",
                            flush=True,
                        )
            if total > 0 and not as_json:
                print("", flush=True)
    tmp.replace(dst)


def _download_and_verify_pack(
    repo_id: str,
    model_dir: pathlib.Path,
    engram_tier: str,
    *,
    prefetched_tree: Optional[Sequence[Dict[str, Any]]] = None,
    as_json: bool = False,
) -> Dict[str, Any]:
    """Download model pack + selected Engram tier sidecar from HuggingFace and verify SHA-256."""
    # Auto-enable fast multi-stream HF Xet downloads when `hf_xet` is available
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    try:
        import importlib.util

        if importlib.util.find_spec("hf_xet") is not None:
            os.environ.setdefault("HF_HUB_DISABLE_XET", "0")
    except Exception:
        pass

    model_dir.mkdir(parents=True, exist_ok=True)
    tree = list(prefetched_tree) if prefetched_tree is not None else _fetch_hf_tree(repo_id)
    files = _select_repo_files(tree, engram_tier, repo_id=repo_id)
    if not files:
        raise RuntimeError(f"No downloadable model files found in HF repo {repo_id!r}")

    try:
        from huggingface_hub import hf_hub_download  # type: ignore
    except Exception:
        hf_hub_download = None

    sha_map: Dict[str, str] = {}
    verified: List[Dict[str, Any]] = []
    console = get_console() if (HAS_RICH and not as_json and not os.environ.get("NO_COLOR") and os.environ.get("INVRAM_PLAIN_CLI") != "1") else None

    # Download SHA256SUMS first if present so we can verify every artifact against it too
    ordered = sorted(files, key=lambda x: (0 if "SHA256" in str(x.get("path", "")).upper() else 1, str(x.get("path", ""))))
    for item in ordered:
        fname = str(item["path"]).replace("\\", "/")
        dst = model_dir / fname
        lfs_sha = str((item.get("lfs") or {}).get("oid") or "").lower()
        exp_sha = sha_map.get(fname) or sha_map.get(pathlib.Path(fname).name) or (lfs_sha if len(lfs_sha) == 64 else "")
        exp_size = int(item.get("size") or 0)

        need_dl = not dst.is_file()
        if not need_dl and exp_size > 0 and dst.stat().st_size != exp_size:
            need_dl = True
        if not need_dl and exp_sha and (fname in sha_map or fname.endswith((".g8d", ".bin", ".safetensors"))):
            if sha256_file_with_progress(dst, label=fname, as_json=as_json) != exp_sha:
                need_dl = True

        if need_dl:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if hf_hub_download is not None:
                if console is not None:
                    console.print(f"  [bold cyan]↓ Fetch[/bold cyan] [white]{fname}[/white] [dim]({exp_size / 1e6:.1f} MB via huggingface_hub)[/dim]")
                elif not as_json:
                    print(f"  [fetch] {fname} ({exp_size / 1e6:.1f} MB) via huggingface_hub ...", flush=True)
                hf_hub_download(
                    repo_id=repo_id,
                    filename=fname,
                    local_dir=str(model_dir),
                )
            else:
                url = f"https://huggingface.co/{repo_id}/resolve/main/{fname}"
                _download_file_urllib(url, dst, as_json=as_json)
        else:
            if console is not None:
                console.print(f"  [green]✓ Cached[/green] [dim]{fname}[/dim]")
            elif not as_json:
                print(f"  [cached] {fname} (already present)", flush=True)

        if (
            "SHA256" in pathlib.Path(fname).name.upper()
            and not fname.lower().endswith(".sig")
            and dst.is_file()
        ):
            sha_map.update(_parse_sha256sums(dst.read_text(encoding="utf-8", errors="ignore")))

        exp_sha = sha_map.get(fname) or sha_map.get(pathlib.Path(fname).name) or (lfs_sha if len(lfs_sha) == 64 else "")
        got_sha = ""
        if exp_sha or fname.endswith((".g8d", ".bin", ".safetensors")):
            if console is None and not as_json:
                print(f"  [sha256] verifying {fname} ...", end=" ", flush=True)
            got_sha = sha256_file_with_progress(dst, label=fname, as_json=as_json)
            if exp_sha and got_sha != exp_sha:
                if console is not None:
                    console.print(f"  [bold red]✗ SHA-256 MISMATCH[/bold red] for {fname}")
                elif not as_json:
                    print("MISMATCH!", flush=True)
                raise ValueError(
                    f"SHA-256 verification FAILED for {fname}: got {got_sha}, expected {exp_sha}"
                )
            if console is not None:
                console.print(f"  [bold green]✓ Verified[/bold green] [white]{fname}[/white] [dim]({got_sha[:12]}...)[/dim]")
            elif not as_json:
                print(f"OK ({got_sha[:12]}...)", flush=True)
        verified.append({"file": fname, "bytes": int(dst.stat().st_size), "sha256": got_sha or None})

    return {"repo": repo_id, "model_dir": str(model_dir), "files": verified}


def format_client_snippet(client: str, host: str, port: int, model_name: str = DEFAULT_MODEL_NAME) -> str:
    """Return copy-paste configuration snippet for the user's chosen coding/chat client."""
    base = f"http://{host}:{port}"
    c = str(client).strip().lower()
    if c == "claude-code":
        return (
            f"ANTHROPIC_BASE_URL={base} \\\n"
            f"ANTHROPIC_API_KEY=invram-local \\\n"
            f"claude --model {model_name}"
        )
    if c == "hermes":
        return (
            f"# Add to ~/.hermes/config.yaml (or export env):\n"
            f"OPENAI_BASE_URL={base}/v1\n"
            f"OPENAI_API_KEY=invram-local\n"
            f"HERMES_MODEL={model_name}"
        )
    if c == "cline":
        return (
            f"# Cline / Roo Code -> API Provider: OpenAI Compatible\n"
            f"Base URL : {base}/v1\n"
            f"API Key  : invram-local\n"
            f"Model ID : {model_name}"
        )
    if c == "open-webui":
        return (
            f"# Open WebUI -> Settings -> Connections -> OpenAI API\n"
            f"OPENAI_API_BASE_URL={base}/v1\n"
            f"OPENAI_API_KEY=invram-local\n"
            f"Model: {model_name}"
        )
    if c == "aider":
        return (
            f"OPENAI_API_BASE={base}/v1 \\\n"
            f"OPENAI_API_KEY=invram-local \\\n"
            f"aider --model openai/{model_name}"
        )
    if c == "cursor":
        return (
            f"# Cursor -> Settings -> Models -> Override OpenAI Base URL\n"
            f"Base URL : {base}/v1\n"
            f"API Key  : invram-local\n"
            f"Model    : {model_name}"
        )
    return f"# OpenAI Base URL: {base}/v1 | Anthropic Base URL: {base} | Model: {model_name}"


def build_serve_command(
    *,
    model_dir: pathlib.Path,
    engram_tier: str,
    engram_device: str,
    loop_escape: str,
    park_mode: str,
    ram_budget: str,
    host: str,
    port: int,
    model_name: str = DEFAULT_MODEL_NAME,
    is_deepseek_v4: bool = False,
    max_seq_len: Optional[int] = None,
) -> List[str]:
    if is_deepseek_v4:
        cmd = [
            "invram-run",
            "serve",
            "--model",
            str(model_dir),
            "--engram",
            str(engram_tier),
        ]
        if model_name != DEFAULT_MODEL_NAME:
            cmd.extend(["--model-name", str(model_name)])
        if max_seq_len is not None and int(max_seq_len) != DEEPSEEK_V4_DEFAULT_MAX_SEQ_LEN:
            cmd.extend(["--max-seq-len", str(int(max_seq_len))])
        if host != "127.0.0.1":
            cmd.extend(["--host", str(host)])
        if int(port) != 8088:
            cmd.extend(["--port", str(int(port))])
        return cmd

    cmd = [
        "invram-run",
        "serve",
        "--model",
        str(model_dir),
        "--model-name",
        str(model_name),
        "--engram",
        str(engram_tier),
    ]
    if engram_device != "cpu":
        cmd.extend(["--engram-device", str(engram_device)])
    cmd.extend(
        [
            "--loop-escape",
            str(loop_escape),
            "--park",
            str(park_mode),
            "--ram-budget",
            str(ram_budget),
            "--host",
            str(host),
            "--port",
            str(int(port)),
        ]
    )
    return cmd


def _parse_version_tuple(version_str: str) -> Tuple[int, ...]:
    """Parse a PEP-440-like dotted numeric version string into a comparable int tuple."""
    nums = [int(x) for x in re.findall(r"\d+", str(version_str or ""))]
    return tuple(nums) if nums else (0,)


def _is_newer_version(latest: str, installed: str) -> bool:
    """Return True if `latest` is strictly newer than `installed`."""
    l_tup = _parse_version_tuple(latest)
    i_tup = _parse_version_tuple(installed)
    n = max(len(l_tup), len(i_tup))
    l_pad = l_tup + (0,) * (n - len(l_tup))
    i_pad = i_tup + (0,) * (n - len(i_tup))
    return l_pad > i_pad


def check_pypi_update(
    *,
    timeout: float = 3.0,
    installed_version: str = INVRAM_RUN_VERSION,
) -> Dict[str, Any]:
    """Query PyPI JSON metadata with zero telemetry headers and compare versions."""
    upgrade_cmd = "pip install -U invram-run"
    pypi_url = "https://pypi.org/project/invram-run/"
    try:
        req = urllib.request.Request(
            PYPI_PACKAGE_JSON_URL,
            headers={"Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        info = payload.get("info") if isinstance(payload, dict) else {}
        latest = str((info or {}).get("version") or "").strip()
        if not latest:
            raise ValueError("Empty version field from PyPI")
        return {
            "ok": True,
            "installed_version": str(installed_version),
            "latest_version": latest,
            "update_available": _is_newer_version(latest, installed_version),
            "upgrade_command": upgrade_cmd,
            "pypi_url": pypi_url,
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "installed_version": str(installed_version),
            "latest_version": None,
            "update_available": False,
            "upgrade_command": upgrade_cmd,
            "pypi_url": pypi_url,
            "error": str(exc),
        }


def run_update_command(
    args: argparse.Namespace,
    *,
    check_fn: Callable[..., Dict[str, Any]] = check_pypi_update,
    input_fn: Callable[[str], str] = input,
) -> int:
    """User-triggered `invram-run update [--check] [--json]` command."""
    as_json = bool(getattr(args, "json", False))
    check_only = bool(getattr(args, "check", False))
    auto_yes = bool(getattr(args, "yes", False))

    info = check_fn(timeout=3.0, installed_version=INVRAM_RUN_VERSION)
    if as_json:
        print(json.dumps(info, indent=2), flush=True)
        return 0

    render_update_card(info, as_json=False)
    if not info.get("ok") or not info.get("update_available") or check_only:
        return 0

    non_interactive = auto_yes or (not sys.stdin.isatty() and input_fn is input)
    should_upgrade = auto_yes or (
        not non_interactive
        and tui_confirm(
            "Install update now (`pip install -U invram-run`)?",
            default=True,
            input_fn=input_fn,
            non_interactive=False,
            as_json=False,
        )
    )
    if not should_upgrade:
        return 0

    cmd = [sys.executable, "-m", "pip", "install", "-U", "invram-run"]
    proc = subprocess.run(cmd)
    return int(proc.returncode)


def run_setup_wizard(
    args: argparse.Namespace,
    *,
    input_fn: Callable[[str], str] = input,
    doctor_fn: Callable[[], Dict[str, Any]] = run_doctor,
    download_fn: Callable[[str, pathlib.Path, str], Dict[str, Any]] = _download_and_verify_pack,
    tree_fn: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
    launcher_fn: Callable[..., Dict[str, Any]] = install_desktop_launcher,
    profile_path: Optional[pathlib.Path] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Interactive + non-interactive (`--yes` / `--non-interactive`) terminal setup wizard for `invram-run`."""
    non_interactive = (
        bool(args.yes)
        or bool(getattr(args, "non_interactive", False))
        or (not sys.stdin.isatty() and input_fn is input)
    )
    explicit_repo = resolve_model_repo_alias(getattr(args, "repo", None))
    raw_model_dir = getattr(args, "model_dir", None)

    # Silent, non-blocking 1.5s PyPI update check (interactive `setup` ONLY; skipped offline/--json/--yes/env opt-out)
    update_box: Dict[str, Any] = {}
    update_thread: Optional[threading.Thread] = None
    if (
        not args.json
        and not non_interactive
        and os.environ.get("INVRAM_NO_UPDATE_CHECK") != "1"
    ):
        def _bg_update_probe() -> None:
            try:
                update_box.update(check_pypi_update(timeout=1.5, installed_version=INVRAM_RUN_VERSION))
            except Exception:
                pass

        update_thread = threading.Thread(target=_bg_update_probe, name="invram-update-probe", daemon=True)
        update_thread.start()

    try:
        doc = doctor_fn()
    except Exception as exc:
        doc = {"host_ram_gb": 0.0, "vram_gb": 0.0, "gpus": [], "error": str(exc)}

    host_ram_gb = float(doc.get("host_ram_gb") or 0.0)
    gpus = doc.get("gpus") or []
    vram_gb = float(
        doc.get("vram_gb")
        or (gpus[0].get("vram_gb") if gpus else 0.0)
        or (gpus[0].get("total_memory_gb") if gpus else 0.0)
        or 0.0
    )
    gpu_name = str(gpus[0]["name"]) if gpus else "No CUDA GPU detected"
    probe_dir = pathlib.Path(raw_model_dir).expanduser().resolve() if raw_model_dir else (pathlib.Path.home() / ".cache" / "invram" / "models").resolve()
    disk_gb = _free_disk_gb(probe_dir)
    ram_disp = f"{int(round(host_ram_gb))} GB" if host_ram_gb > 0 else "your"
    rec_repo = recommend_model_repo(vram_gb, host_ram_gb)

    def _p(msg: str = "") -> None:
        if not args.json:
            print(msg, flush=True)

    render_compact_setup_header(
        version=INVRAM_RUN_VERSION,
        subtitle="Setup Wizard",
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        host_ram_gb=host_ram_gb,
        disk_gb=disk_gb,
        as_json=bool(args.json),
    )
    if update_thread is not None:
        update_thread.join(timeout=1.5)
        if update_box.get("ok") and update_box.get("update_available") and update_box.get("latest_version"):
            render_update_notice_line(
                INVRAM_RUN_VERSION,
                str(update_box["latest_version"]),
                as_json=bool(args.json),
            )
    if doc.get("engine", {}).get("errors"):
        for err in doc["engine"]["errors"]:
            _p(f"  [!] {err}")

    # Step 1 — 80-Column-Safe Interactive Model Picker with Live Details Card
    if explicit_repo is not None:
        repo_id = explicit_repo
    elif non_interactive:
        repo_id = rec_repo
    else:
        picked = select_model_interactive(
            MODEL_CATALOG,
            vram_gb=vram_gb,
            rec_repo=rec_repo,
            input_fn=input_fn,
            non_interactive=non_interactive,
            as_json=bool(args.json),
        )
        repo_id = resolve_model_repo_alias(picked) or rec_repo

    if raw_model_dir:
        model_dir = pathlib.Path(raw_model_dir).expanduser().resolve()
    else:
        repo_leaf = repo_id.rstrip("/").split("/")[-1] or "Qwen4-35B-A3B-Gauss8D-12GB-1M"
        model_dir = (pathlib.Path.home() / ".cache" / "invram" / "models" / repo_leaf).resolve()
    disk_gb = _free_disk_gb(model_dir)

    prefetched_tree: Optional[List[Dict[str, Any]]] = None
    is_dsv4 = is_deepseek_v4_hf_repo(repo_id)
    is_single_qwen8 = is_single_edition_qwen4_hf_repo(repo_id) or (
        repo_id in (MUSE_GLIMMER_12GB_HF_REPO, QWEN4_27B_12GB_HF_REPO)
    )
    if not is_dsv4 and not is_single_qwen8 and tree_fn is not None:
        try:
            prefetched_tree = tree_fn(repo_id)
            is_dsv4 = is_deepseek_v4_hf_repo(repo_id, prefetched_tree)
            is_single_qwen8 = is_single_edition_qwen4_hf_repo(repo_id, prefetched_tree)
        except Exception:
            prefetched_tree = None
    elif (
        not is_dsv4
        and not is_single_qwen8
        and not args.no_download
        and download_fn is _download_and_verify_pack
        and repo_id != DEFAULT_HF_REPO
    ):
        try:
            prefetched_tree = _fetch_hf_tree(repo_id)
            is_dsv4 = is_deepseek_v4_hf_repo(repo_id, prefetched_tree)
            is_single_qwen8 = is_single_edition_qwen4_hf_repo(repo_id, prefetched_tree)
        except Exception:
            prefetched_tree = None

    if is_dsv4:
        rec_tier = recommend_deepseek_v4_engram_mode(host_ram_gb, disk_gb)
    elif is_single_qwen8:
        rec_tier = "none"
    else:
        rec_tier = recommend_engram_tier(host_ram_gb)

    cat_spec = next((m for m in MODEL_CATALOG if m["repo"] == repo_id), None)
    model_short = str((cat_spec or {}).get("short_name") or repo_id.split("/")[-1])

    # Default smart runtime settings
    loop_escape = str(args.loop_escape or "rollback")
    park_mode = str(args.park or "ram")
    ram_budget = str(args.ram_budget or "auto")
    engram_device = str(args.engram_device or "cpu")
    host = str(args.host or "127.0.0.1")
    port = int(args.port)
    model_name = str(args.model_name or DEFAULT_MODEL_NAME)
    req_engram = args.engram
    req_client = args.client
    req_desktop_icon = getattr(args, "desktop_icon", None)

    def _resolve_default_engram() -> str:
        if is_dsv4:
            if req_engram in ("ram", "nvme", "none"):
                return str(req_engram)
            if req_engram == "full":
                return "ram"
            return rec_tier
        if is_single_qwen8:
            return "none"
        if req_engram in ("none", "full"):
            return str(req_engram)
        if req_engram in ("ram", "nvme"):
            return "full"
        return rec_tier

    default_engram = _resolve_default_engram()
    if is_single_qwen8:
        engram_preview: Optional[str] = "Self-contained single file (0 MB extra RAM)"
    elif is_dsv4:
        engram_preview = f"{default_engram.upper()} mode (0 MiB VRAM)"
    else:
        engram_preview = "Full CPU knowledge pack (+10.6 GB, 0 VRAM)" if default_engram == "full" else "Single-file compact mode (0 MB extra)"

    # Step 2 — 1-Keypress Quick Start vs Plain-English Customize
    setup_mode = "quick"
    if not non_interactive:
        setup_mode = prompt_quickstart_or_customize(
            model_short=model_short,
            engram_summary=engram_preview,
            port=port,
            include_thinking_controls=not is_dsv4,
            input_fn=input_fn,
            non_interactive=non_interactive,
            as_json=bool(args.json),
        )

    chosen_engram = default_engram
    chosen_client = req_client if req_client is not None else "claude-code"
    if req_desktop_icon is not None:
        create_desktop_icon = bool(req_desktop_icon)
    elif args.no_download:
        # Dry-run (--no-download) avoids writing to real ~/Desktop unless explicitly requested
        create_desktop_icon = False
    else:
        create_desktop_icon = True

    if setup_mode == "customize" and not non_interactive:
        # Knowledge pack picker (only for multi-edition packs)
        if is_dsv4 and req_engram not in ("ram", "nvme", "none"):
            e_choices = [
                {
                    "value": spec["id"],
                    "label": f"{spec['id'].upper():<4} ({spec['size_label']})",
                    "detail": spec["summary"],
                    "badge": "Recommended" if spec["id"] == rec_tier else spec["ram_band"],
                    "dim": False,
                }
                for spec in DEEPSEEK_V4_ENGRAM_SPECS
            ]
            picked_e = tui_select(
                "Knowledge pack mode (0 MiB GPU VRAM):",
                e_choices,
                default_value=rec_tier,
                input_fn=input_fn,
                non_interactive=non_interactive,
                as_json=bool(args.json),
            )
            chosen_engram = picked_e if picked_e in ("ram", "nvme", "none") else rec_tier
        elif not is_single_qwen8 and req_engram not in ("none", "full"):
            e_choices = [
                {
                    "value": spec["id"],
                    "label": f"{spec['id'].upper():<4} ({spec['size_label']})",
                    "detail": spec["summary"],
                    "badge": f"Recommended ({ram_disp} RAM)" if spec["id"] == rec_tier else spec["ram_band"],
                    "dim": False,
                }
                for spec in ENGRAM_TIER_SPECS
            ]
            picked_e = tui_select(
                "Optional CPU knowledge pack (0 MiB GPU VRAM):",
                e_choices,
                default_value=rec_tier,
                input_fn=input_fn,
                non_interactive=non_interactive,
                as_json=bool(args.json),
            )
            chosen_engram = picked_e if picked_e in ("none", "full") else rec_tier

        if not is_dsv4:
            if not tui_confirm(
                "Enable anti-loop thinking guard? (Recommended: Yes)",
                default=(loop_escape != "off"),
                input_fn=input_fn,
                non_interactive=non_interactive,
                as_json=bool(args.json),
            ):
                loop_escape = "off"
            if not tui_confirm(
                "Free GPU memory automatically when idle? (Recommended: Yes)",
                default=(park_mode != "none"),
                input_fn=input_fn,
                non_interactive=non_interactive,
                as_json=bool(args.json),
            ):
                park_mode = "none"

        ans_port = tui_text(
            f"Local server port (default: {port})",
            default=str(port),
            input_fn=input_fn,
            non_interactive=non_interactive,
            as_json=bool(args.json),
        )
        if ans_port.isdigit() and 1 <= int(ans_port) <= 65535:
            port = int(ans_port)

        if req_desktop_icon is None:
            create_desktop_icon = tui_confirm(
                "Create Desktop Icon & App Launcher for 1-click launch? (Recommended: Yes)",
                default=True,
                input_fn=input_fn,
                non_interactive=non_interactive,
                as_json=bool(args.json),
            )

        if req_client is None:
            c_choices = [
                {
                    "value": cid,
                    "label": label,
                    "detail": "",
                    "badge": "Recommended" if cid == "claude-code" else "",
                    "dim": cid == "none",
                }
                for cid, label in CLIENT_CHOICES
            ]
            picked_c = tui_select(
                "Choose your AI coding or chat app for setup instructions:",
                c_choices,
                default_value="claude-code",
                input_fn=input_fn,
                non_interactive=non_interactive,
                as_json=bool(args.json),
            )
            chosen_client = picked_c if any(picked_c == cid for cid, _ in CLIENT_CHOICES) else "claude-code"

    # Download & SHA-256 verification
    base_gb = float(cat_spec["base_disk_gb"]) if cat_spec else 12.2
    if is_dsv4:
        tier_extra_gb = next((s["extra_gb"] for s in DEEPSEEK_V4_ENGRAM_SPECS if s["id"] == chosen_engram), 0.0)
        est_need_gb = round(92.0 + tier_extra_gb, 1)
    elif is_single_qwen8:
        est_need_gb = base_gb
    else:
        tier_extra_gb = next((s["extra_gb"] for s in ENGRAM_TIER_SPECS if s["id"] == chosen_engram), 0.0)
        est_need_gb = round(base_gb + tier_extra_gb, 1)
    download_info: Dict[str, Any] = {"skipped": bool(args.no_download), "files": []}
    if not args.no_download:
        if disk_gb > 0.0 and disk_gb < est_need_gb:
            _p(f"\n[!] Warning: ~{est_need_gb:.1f} GB needed, {disk_gb:.1f} GB free at {model_dir}.")
        _p(f"\nDownloading & SHA-256 verifying {repo_id} -> {model_dir} ...")
        if download_fn is _download_and_verify_pack:
            download_info = _download_and_verify_pack(
                repo_id,
                model_dir,
                chosen_engram,
                prefetched_tree=prefetched_tree,
                as_json=bool(args.json),
            )
        else:
            download_info = download_fn(repo_id, model_dir, chosen_engram)

    raw_max_seq_len = getattr(args, "max_seq_len", None)
    eff_setup_max_seq_len = (
        int(raw_max_seq_len)
        if raw_max_seq_len is not None
        else (DEEPSEEK_V4_DEFAULT_MAX_SEQ_LEN if is_dsv4 else DEFAULT_MAX_SEQ_LEN)
    )
    serve_cmd = build_serve_command(
        model_dir=model_dir,
        engram_tier=chosen_engram,
        engram_device=engram_device,
        loop_escape=loop_escape,
        park_mode=park_mode,
        ram_budget=ram_budget,
        host=host,
        port=port,
        model_name=model_name,
        is_deepseek_v4=is_dsv4,
        max_seq_len=eff_setup_max_seq_len,
    )
    serve_cmd_str = " ".join(shlex.quote(c) for c in serve_cmd)
    client_snippet = format_client_snippet(chosen_client, host, port, model_name=model_name)

    # Save profile cleanly under ~/.config/invram-run/profile.json
    eff_profile_path = pathlib.Path(profile_path).expanduser().resolve() if profile_path is not None else get_profile_path()
    launcher_info: Dict[str, Any] = {"ok": False, "skipped": not create_desktop_icon, "created": []}
    summary: Dict[str, Any] = {
        "version": INVRAM_RUN_VERSION,
        "setup_mode": setup_mode,
        "hardware": {
            "gpu": gpu_name,
            "vram_gb": vram_gb,
            "host_ram_gb": host_ram_gb,
            "free_disk_gb": disk_gb,
            "recommended_repo": rec_repo,
            "recommended_engram": rec_tier,
        },
        "config": {
            "repo": repo_id,
            "model_dir": str(model_dir),
            "model_name": model_name,
            "is_deepseek_v4": is_dsv4,
            "max_seq_len": eff_setup_max_seq_len,
            "engram": chosen_engram,
            "engram_device": engram_device,
            "loop_escape": loop_escape,
            "park": park_mode,
            "ram_budget": ram_budget,
            "host": host,
            "port": port,
            "client": chosen_client,
            "desktop_icon": create_desktop_icon,
        },
        "download": download_info,
        "desktop_launcher": launcher_info,
        "serve_command": serve_cmd_str,
        "launch_command": "invram-run launch",
        "client_snippet": client_snippet,
        "profile_path": str(eff_profile_path),
    }
    try:
        eff_profile_path.parent.mkdir(parents=True, exist_ok=True)
        eff_profile_path.write_text(json.dumps(summary["config"], indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass

    if create_desktop_icon:
        launcher_info = launcher_fn()
        summary["desktop_launcher"] = launcher_info

    # Ready Summary Card + Launch Confirmation
    if args.json:
        print(json.dumps(summary, indent=2), flush=True)
    else:
        render_ready_card(
            model_name=model_name,
            repo_id=repo_id,
            model_dir=str(model_dir),
            engram_tier=chosen_engram,
            host=host,
            port=port,
            max_seq_len=eff_setup_max_seq_len,
            serve_cmd_str="invram-run launch   # or: " + serve_cmd_str,
            client_label=chosen_client,
            client_snippet=client_snippet,
            as_json=False,
        )
        if create_desktop_icon and launcher_info.get("ok"):
            desk = launcher_info.get("desktop_entry") or "App Launcher"
            _p(f"  ✓ Desktop Icon created ({desk}) — double-click InVRAM or run `invram-run launch` anytime.")

    should_launch = False
    if getattr(args, "launch", False):
        should_launch = True
    elif not non_interactive and not getattr(args, "no_launch", False) and not args.no_download:
        should_launch = tui_confirm(
            "Start InVRAM now and open the local Web Dashboard? (Recommended: Yes)",
            default=True,
            input_fn=input_fn,
            non_interactive=non_interactive,
            as_json=bool(args.json),
        )

    if should_launch:
        launch_argv = list(serve_cmd[1:])
        if "--open" not in launch_argv:
            launch_argv.append("--open")
        return cli_main(launch_argv), summary
    return 0, summary


def _emit_inspect(summary: Dict[str, Any], as_json: bool) -> int:
    if as_json or not render_inspect_panel(summary, INVRAM_RUN_VERSION):
        print(json.dumps(summary, indent=2))
    return 0


def _collect_g8d_config_warnings(
    pack_dir: pathlib.Path,
    info: Dict[str, Any],
    meta: Dict[str, Any],
    specs: Dict[str, Any],
) -> List[str]:
    """Read-only advisory parity check between `config.json` and `.g8d`/Engram/vision files."""
    warnings: List[str] = []
    if not info.get("has_tokenizer"):
        warnings.append(
            "No tokenizer files found in model pack directory; serving requires tokenizer.json or tokenizer_config.json."
        )

    cfg_path = pack_dir / "config.json"
    if not info.get("has_config") or not cfg_path.is_file():
        warnings.append("Missing config.json in model pack directory; runtime cannot resolve model architecture.")
        return warnings

    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            warnings.append("config.json does not contain a valid JSON object.")
            return warnings
    except Exception as exc:
        warnings.append(f"config.json could not be parsed as valid JSON ({type(exc).__name__}).")
        return warnings

    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    is_tablefree = bool(info.get("tablefree") or meta.get("tablefree"))
    engram_tiers = list(info.get("engram_tiers") or [])
    has_engram_files = bool(info.get("has_engram_int4") or engram_tiers)
    has_ple_weights = any("ple" in k.lower() or "engram" in k.lower() for k in specs.keys())

    ple_key_present = isinstance(text_cfg, dict) and (
        "ple_layer_ids" in text_cfg or "ple_layer_indices" in text_cfg
    )
    ple_ids = text_cfg.get("ple_layer_ids") if isinstance(text_cfg, dict) else None
    if ple_ids is None and isinstance(text_cfg, dict):
        ple_ids = text_cfg.get("ple_layer_indices")
    ple_list = list(ple_ids) if isinstance(ple_ids, list) else []

    if not is_tablefree and (has_engram_files or has_ple_weights) and ple_key_present and len(ple_list) == 0:
        warnings.append(
            "config.json has empty ple_layer_ids on a knowledge-enabled pack; "
            "invram-run will auto-heal layers at load time (or re-download config.json)."
        )

    num_conv = text_cfg.get("number_of_conv_states") if isinstance(text_cfg, dict) else None
    if len(ple_list) > 0 and isinstance(num_conv, int) and num_conv < 3:
        warnings.append(
            f"config.json sets number_of_conv_states={num_conv} (< 3) with active ple_layer_ids; "
            "invram-run will auto-adjust conv states at load time."
        )

    if is_tablefree and not has_engram_files and len(ple_list) > 0:
        warnings.append(
            "config.json declares ple_layer_ids on a Zero-Engram pack; "
            "invram-run will disable unused knowledge layers automatically."
        )
    elif not is_tablefree and not has_engram_files and len(ple_list) > 0:
        warnings.append(
            "config.json enables knowledge layers (ple_layer_ids) but no local Engram pack files were found; "
            "pass --engram none or download the companion Engram pack."
        )

    has_vision_cfg = isinstance(cfg.get("vision_config"), dict) and bool(cfg.get("vision_config"))
    has_vision_local = bool(info.get("has_vision")) or any(
        pack_dir.glob("*vision*.safetensors")
    ) or any(pack_dir.glob("*vision*.g8d"))
    if has_vision_cfg and not has_vision_local:
        warnings.append(
            "config.json declares vision_config but no local vision shard was found; "
            "text serving still works, or download the vision shard for image/video input."
        )
    elif has_vision_local and not has_vision_cfg:
        archs = " ".join(str(a) for a in (cfg.get("architectures") or []))
        if "vl" not in archs.lower() and "vision" not in archs.lower() and "glimmer" not in archs.lower():
            warnings.append(
                "Local vision shard detected, but config.json does not declare vision_config."
            )

    meta_layers = meta.get("num_hidden_layers")
    cfg_layers = text_cfg.get("num_hidden_layers") if isinstance(text_cfg, dict) else None
    if isinstance(meta_layers, int) and isinstance(cfg_layers, int) and meta_layers != cfg_layers:
        warnings.append(
            f"Layer count mismatch: checkpoint header has {meta_layers} layers vs config.json {cfg_layers}."
        )

    return warnings


def _inspect_g8d(path: str, as_json: bool = False) -> int:
    from invram_run._engine.serving.deepseek_v4_loader import (  # type: ignore
        is_deepseek_v4_pack_path,
        summarize_deepseek_v4_pack,
    )

    if is_deepseek_v4_pack_path(path):
        return _emit_inspect(summarize_deepseek_v4_pack(path), as_json)

    from invram_run._engine.format.g8d import (  # type: ignore
        has_experts_slab_header,
        has_mixed_experts_header,
        read_g8d_header,
    )
    from invram_run._engine.serving.qwen4_loader import resolve_model_pack_paths  # type: ignore

    info = resolve_model_pack_paths(path)
    meta, specs, data_off = read_g8d_header(info["g8d_path"])
    pack_dir = pathlib.Path(info["pack_dir"])
    config_warnings = _collect_g8d_config_warnings(pack_dir, info, meta, specs)
    summary = {
        "pack_dir": str(pack_dir),
        "file": str(info["g8d_path"]),
        "pack_format": "g8d",
        "format_version": meta.get("format_version", "g8d-v1"),
        "publisher": meta.get("publisher"),
        "data_offset": data_off,
        "codebook_sha256": meta.get("codebook_sha256"),
        "has_codebook_bank": "__codebook__/cb_bank" in specs,
        "has_vq1_codebooks": any(k.startswith("__codebook__/vq1_") for k in specs),
        "has_experts_slab": has_experts_slab_header(meta, specs),
        "has_mixed_experts": has_mixed_experts_header(meta, specs),
        "engram_tiers": info.get("engram_tiers", []),
        "has_engram_int4": info["has_engram_int4"],
        "tablefree": info.get("tablefree", False),
        "has_vision": info.get("has_vision", False),
        "has_config": info["has_config"],
        "has_tokenizer": info["has_tokenizer"],
        "num_tensors": len(specs),
        "total_payload_bytes": sum(s.nbytes for s in specs.values()),
        "config_warnings": config_warnings,
    }
    return _emit_inspect(summary, as_json)


def cli_main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="invram-run",
        description="Free local single-GPU .g8d inference runner (Patent Pending — https://invram.ai)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect GPU, VRAM, DDR4, THP HugePages, and compiled engine status")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON output")

    p_ins = sub.add_parser("inspect", help="Validate and inspect a .g8d v1/v1.1/v1.1.5 checkpoint header (zero pickle)")
    p_ins.add_argument("path", type=str, help="Path to .g8d checkpoint file")
    p_ins.add_argument("--json", action="store_true", default=False, help="Emit raw JSON output")

    p_set = sub.add_parser("setup", help="Interactive hardware-aware setup wizard (also supports --yes for agents)")
    p_set.add_argument(
        "-y",
        "--yes",
        "--non-interactive",
        dest="yes",
        action="store_true",
        default=False,
        help="Non-interactive mode using smart hardware defaults",
    )
    p_set.add_argument(
        "--engram",
        type=str,
        choices=("auto", "none", "full", "ram", "nvme"),
        default=None,
        help="0 MiB VRAM Engram mode (Qwen4: none|full; DeepSeek-V4.1: ram|nvme|none)",
    )
    p_set.add_argument("--engram-device", type=str, choices=("cpu", "cuda"), default="cpu", help="Engram placement (default: cpu-pinned RAM; cuda optional on 16+ GB)")
    p_set.add_argument("--client", type=str, choices=tuple(c for c, _ in CLIENT_CHOICES), default=None, help="Client config snippet to print")
    p_set.add_argument(
        "--repo",
        "--model",
        dest="repo",
        type=str,
        default=None,
        help="HuggingFace model repo ID or alias (qwen4-8gb, qwen4-12gb, qwen4-27b-12gb, muse-glimmer-12gb, deepseek-v4.1; omit for GPU-aware auto-recommendation)",
    )
    p_set.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Target local directory for downloaded model pack (defaults to ~/.cache/invram/models/<repo-name>)",
    )
    p_set.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME, help="Served model ID")
    p_set.add_argument("--loop-escape", type=str, choices=("off", "soft", "rollback"), default="rollback", help="Loop-escape default (default: rollback)")
    p_set.add_argument("--park", type=str, choices=("none", "ram"), default="ram", help="Idle GPU park mode (default: ram)")
    p_set.add_argument("--ram-budget", type=str, default="auto", help="Host RAM budget (default: auto)")
    p_set.add_argument(
        "--max-seq-len",
        type=int,
        default=None,
        help=(
            f"Maximum sequence length / KV cache budget "
            f"(default: {DEEPSEEK_V4_DEFAULT_MAX_SEQ_LEN} for DeepSeek-V4.1, {DEFAULT_MAX_SEQ_LEN} otherwise)"
        ),
    )
    p_set.add_argument("--host", type=str, default="127.0.0.1")
    p_set.add_argument("--port", type=int, default=8088)
    p_set.add_argument("--no-download", action="store_true", default=False, help="Skip downloading files (print plan & config only)")
    p_set.add_argument("--launch", action="store_true", default=False, help="Launch `invram-run serve` immediately after setup")
    p_set.add_argument("--no-launch", action="store_true", default=False, help="Do not prompt to launch server after setup")
    p_set.add_argument("--desktop-icon", dest="desktop_icon", action="store_true", default=None, help="Create a Desktop Icon & App Launcher for 1-click launch")
    p_set.add_argument("--no-desktop-icon", dest="desktop_icon", action="store_false", help="Skip creating a Desktop Icon & App Launcher")
    p_set.add_argument("--json", action="store_true", default=False, help="Emit JSON summary")

    p_lch = sub.add_parser("launch", help="Start your saved model (if not already running) and open the local Web Dashboard")
    p_lch.add_argument("--no-open", action="store_true", default=False, help="Do not open the browser automatically")
    p_lch.add_argument("--host", type=str, default=None, help="Override saved server host")
    p_lch.add_argument("--port", type=int, default=None, help="Override saved server port")
    p_lch.add_argument("--profile", type=str, default=None, help="Path to custom saved profile.json")

    p_srv = sub.add_parser("serve", help="Start local OpenAI + Anthropic /v1/messages SSE inference server")
    p_srv.add_argument("--model", type=str, default=None, help="Path to model pack directory OR model.g8d file")
    p_srv.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME, help="Served model ID")
    p_srv.add_argument("--upstream-url", type=str, default=None, help="Optional upstream OpenAI base URL to proxy")
    p_srv.add_argument(
        "--gear",
        type=str,
        choices=("fast", "auto", "deep"),
        default="fast",
        help=argparse.SUPPRESS,
    )
    p_srv.add_argument(
        "--ram-budget",
        type=str,
        default="auto",
        help="Host RAM budget for Engram hot-pin (auto: smart DDR4 pin + NVMe pread on 16-32 GB, full on 64 GB+)",
    )
    p_srv.add_argument(
        "--engram",
        type=str,
        choices=("auto", "none", "full", "ram", "nvme"),
        default="auto",
        help="0 MiB VRAM Engram mode (Qwen4: auto|none|full; DeepSeek-V4.1: ram|nvme|none)",
    )
    p_srv.add_argument(
        "--engram-device",
        type=str,
        choices=("cpu", "cuda"),
        default="cpu",
        help="Engram placement: 'cpu' (default, 0 MiB VRAM for 12 GB GPUs) or 'cuda' (optional VRAM pin on 16+ GB cards)",
    )
    p_srv.add_argument(
        "--prefill-keep",
        type=float,
        default=None,
        help="MoE prefill routed-token keep ratio in (0, 1] (default: 1.0 for 100%% exact full-MoE prefill; pass e.g. 0.40 for fast sparse MoE prefill)",
    )
    p_srv.add_argument(
        "--presence-penalty",
        type=float,
        default=0.0,
        help="Default OpenAI presence_penalty in [-2.0, 2.0] when not specified per request (default: 0.0; e.g. 1.5 for Qwen4 anti-loop)",
    )
    p_srv.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="Default repetition_penalty > 0.0 when not specified per request (default: 1.0; e.g. 1.05-1.15)",
    )
    p_srv.add_argument(
        "--no-think",
        action="store_true",
        default=False,
        help="Disable thinking by default (appends empty <think>\\n\\n</think>\\n unless overridden per request)",
    )
    p_srv.add_argument(
        "--loop-escape",
        type=str,
        choices=("off", "soft", "rollback"),
        default=None,
        help="Track-2 Loop-Escape controller for stalled <think> blocks ('off' when --no-think is set; default 'rollback' otherwise; overridable per request)",
    )
    p_srv.add_argument(
        "--loop-cliff-tokens",
        type=int,
        default=4500,
        help="Token cliff inside unclosed <think> before Loop-Escape triggers (default: 4500; auto-scaled to 0.75*max_tokens when max_tokens < 6000)",
    )
    p_srv.add_argument(
        "--no-engram",
        action="store_true",
        default=False,
        help="Alias for --engram none (force TableFree Zero-Engram mode)",
    )
    p_srv.add_argument(
        "--park",
        type=str,
        choices=("none", "ram"),
        default="none",
        help="Idle GPU parking mode ('ram': offload weights to host RAM when idle / via POST /v1/invram/park and auto-wake on next request)",
    )
    p_srv.add_argument(
        "--park-idle-seconds",
        type=float,
        default=300.0,
        help="Auto-park to RAM after N idle seconds when --park ram is set (0 = manual /v1/invram/park only)",
    )
    p_srv.add_argument(
        "--max-seq-len",
        type=int,
        default=None,
        help=(
            f"Maximum sequence length / KV cache budget "
            f"(default: {DEEPSEEK_V4_DEFAULT_MAX_SEQ_LEN} for DeepSeek-V4.1, {DEFAULT_MAX_SEQ_LEN} otherwise)"
        ),
    )
    p_srv.add_argument(
        "--kv-cache",
        type=str,
        choices=("fp4", "fp8", "bf16"),
        default="fp4",
        help="MLA KV cache dtype for DeepSeek-V4.1 ('fp4': packed bit-exact ~0.87 GiB @ 1M default; 'fp8': ~1.65 GiB @ 1M; 'bf16': ~3.13 GiB @ 1M)",
    )
    p_srv.add_argument("--host", type=str, default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8088)
    p_srv.add_argument(
        "--open",
        action="store_true",
        default=False,
        help="Open the local Web Dashboard in your default browser after startup",
    )

    p_upd = sub.add_parser("update", help="Check PyPI for a newer invram-run release and optionally upgrade")
    p_upd.add_argument("--check", action="store_true", default=False, help="Check for updates only without prompting to install")
    p_upd.add_argument("-y", "--yes", action="store_true", default=False, help="Install available update without interactive confirmation")
    p_upd.add_argument("--json", action="store_true", default=False, help="Emit JSON output")

    args = parser.parse_args(argv)
    if args.cmd == "doctor":
        return doctor_main(as_json=bool(args.json))
    if args.cmd == "inspect":
        return _inspect_g8d(args.path, as_json=bool(args.json))
    if args.cmd == "update":
        return run_update_command(args)
    if args.cmd == "launch":
        return run_launch_command(
            profile_path=pathlib.Path(args.profile) if args.profile else None,
            no_open=bool(args.no_open),
            host_override=args.host,
            port_override=args.port,
            serve_dispatch_fn=cli_main,
        )
    if args.cmd == "setup":
        if args.max_seq_len is not None and int(args.max_seq_len) < 256:
            parser.error(f"--max-seq-len must be >= 256, got {args.max_seq_len}")
        rc, _ = run_setup_wizard(args)
        return rc
    if args.cmd == "serve":
        from invram_run.server import LocalInferenceState, make_invram_run_server

        if args.prefill_keep is not None and not (0.0 < float(args.prefill_keep) <= 1.0):
            parser.error(f"--prefill-keep must be in (0.0, 1.0], got {args.prefill_keep}")
        if not (-2.0 <= float(args.presence_penalty) <= 2.0):
            parser.error(f"--presence-penalty must be in [-2.0, 2.0], got {args.presence_penalty}")
        if float(args.repetition_penalty) <= 0.0:
            parser.error(f"--repetition-penalty must be > 0.0, got {args.repetition_penalty}")
        if int(args.loop_cliff_tokens) < 32:
            parser.error(f"--loop-cliff-tokens must be >= 32, got {args.loop_cliff_tokens}")
        if args.max_seq_len is not None and int(args.max_seq_len) < 256:
            parser.error(f"--max-seq-len must be >= 256, got {args.max_seq_len}")
        eff_engram = "none" if bool(args.no_engram) else str(args.engram)
        is_dsv4_serve = False
        if args.model:
            try:
                from invram_run._engine.serving.deepseek_v4_loader import is_deepseek_v4_pack_path  # type: ignore

                is_dsv4_serve = bool(is_deepseek_v4_pack_path(args.model))
            except Exception:
                is_dsv4_serve = False
        if is_dsv4_serve and eff_engram == "auto" and sys.stdin.isatty():
            eff_engram = tui_select(
                "DeepSeek-V4.1 Engram Mode (0 MiB VRAM):",
                [
                    {
                        "value": "ram",
                        "label": "RAM — CPU-pinned host memory (~24.3 GB)",
                        "detail": "Fastest knowledge lookups via pre-warmed memory map (recommended on 64 GB+ RAM).",
                        "badge": "★ FASTEST",
                        "dim": False,
                    },
                    {
                        "value": "nvme",
                        "label": "NVMe — Direct SSD memory map (minimal RAM)",
                        "detail": "Streams knowledge blocks directly from NVMe SSD for lower host RAM systems.",
                        "badge": "LOW RAM",
                        "dim": False,
                    },
                    {
                        "value": "none",
                        "label": "None — Zero-Engram fast bypass (0 GB RAM/NVMe)",
                        "detail": "Skip external knowledge table completely (0 ms lookup overhead).",
                        "badge": "0 GB",
                        "dim": False,
                    },
                ],
                default_value="ram",
            )
        eff_max_seq_len = int(args.max_seq_len) if args.max_seq_len is not None else None
        state = LocalInferenceState(
            model_path=args.model,
            model_name=args.model_name,
            upstream_url=args.upstream_url,
            gear=args.gear,
            ram_budget=args.ram_budget,
            prefill_keep_ratio=args.prefill_keep,
            presence_penalty=args.presence_penalty,
            repetition_penalty=args.repetition_penalty,
            enable_thinking=not bool(args.no_think),
            loop_escape=args.loop_escape,
            loop_cliff_tokens=int(args.loop_cliff_tokens),
            disable_engram=bool(args.no_engram or eff_engram == "none"),
            engram_tier=eff_engram,
            engram_device=str(args.engram_device),
            park_mode=args.park,
            park_idle_seconds=float(args.park_idle_seconds),
            max_seq_len=eff_max_seq_len,
            kv_cache_dtype=str(args.kv_cache),
        )
        srv = make_invram_run_server(args.host, args.port, state)
        pub = state.g8d_meta.get("publisher") or "InVRAM Labs"
        vram_alloc_gib: Optional[float] = None
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                vram_alloc_gib = float(torch.cuda.memory_allocated()) / float(1024**3)
        except Exception:
            vram_alloc_gib = None
        has_vis = bool(
            getattr(state, "has_vision", False)
            or (isinstance(getattr(state, "pack_info", None), dict) and state.pack_info.get("has_vision"))
            or (isinstance(getattr(state, "g8d_meta", None), dict) and state.g8d_meta.get("has_vision"))
        )
        if not render_serve_panel(
            version=INVRAM_RUN_VERSION,
            model_name=state.model_name,
            pack_format=state.pack_format,
            publisher=pub,
            host=args.host,
            port=int(args.port),
            max_seq_len=int(state.max_seq_len),
            kv_cache_dtype=str(state.kv_cache_dtype),
            engram_tier=str(state.engram_tier),
            engram_device=str(state.engram_device),
            park_mode=str(state.park_mode),
            enable_thinking=bool(state.enable_thinking),
            loop_escape_mode=str(state.loop_escape_mode),
            has_vision=has_vis,
            vram_alloc_gib=vram_alloc_gib,
        ):
            print(
                f"=== InVRAM Labs | invram-run v{INVRAM_RUN_VERSION} (Free Local Binary, Patent Pending — https://invram.ai) ===\n"
                f"[invram-run] Serving {state.model_name} (format={state.pack_format}, publisher={pub}) on http://{args.host}:{args.port}\n"
                f"[invram-run] Dashboard: http://{args.host}:{args.port}/\n"
                f"[invram-run] gear={state.gear} ram_budget={state.ram_budget} max_seq_len={state.max_seq_len} kv_cache={state.kv_cache_dtype} "
                f"prefill_keep={state.prefill_keep_ratio:.2f} "
                f"thinking={'on' if state.enable_thinking else 'off'} loop_escape={state.loop_escape_mode}(cliff={state.loop_cliff_tokens}) "
                f"engram={state.engram_tier}({state.engram_device}) tablefree={state.tablefree} park={state.park_mode} "
                f"presence_penalty={state.presence_penalty:.2f} repetition_penalty={state.repetition_penalty:.2f} | "
                f"OpenAI /v1/chat/completions + Anthropic /v1/messages SSE + PrefixHashRing",
                flush=True,
            )
        if bool(getattr(args, "open", False)):
            browser_host = "127.0.0.1" if str(args.host) in ("0.0.0.0", "::", "") else str(args.host)
            dash_url = f"http://{browser_host}:{int(args.port)}/"
            t_open = threading.Timer(0.35, lambda: webbrowser.open(dash_url))
            t_open.daemon = True
            t_open.start()
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
            state.close()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(cli_main())
