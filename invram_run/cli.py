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
from invram_run.catalog import (
    DEEPSEEK_V4_ENGRAM_SPECS,
    DEEPSEEK_V4_HF_REPO,
    DEFAULT_HF_REPO,
    ENGRAM_STORAGE_SPECS,
    ENGRAM_TIER_SPECS,
    MODEL_ALIASES,
    MODEL_CATALOG,
    MUSE_GLIMMER_12GB_HF_REPO,
    QWEN4_8GB_HF_REPO,
    QWEN4_27B_12GB_HF_REPO,
    UNIVERSAL_ENGRAM_SIZE_SPECS,
    UNRELEASED_MODEL_SCHEMAS,
    build_engram_size_options,
    detect_local_pack_engram_sizes,
    detect_repo_tree_engram_sizes,
    get_catalog_spec,
    normalize_engram_flags,
    recommend_universal_engram,
)
from invram_run.doctor import doctor_main, run_doctor
from invram_run.launcher import get_profile_path, install_desktop_launcher, run_launch_command
from invram_run.setup_wizard import (
    prompt_engram_size_and_storage,
    prompt_quickstart_or_customize,
    render_compact_setup_header,
    render_step_indicator,
    select_model_interactive,
)
from invram_run.tui import (
    HAS_RICH,
    boot_spinner,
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

DEFAULT_MODEL_NAME = "invram-g8d-local"
DEFAULT_MAX_SEQ_LEN = 8192
DEEPSEEK_V4_DEFAULT_MAX_SEQ_LEN = 1048576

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
    engram_size: Optional[str] = None,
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
        "tekken.json",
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

    eff_storage, eff_size = normalize_engram_flags(engram_tier, engram_size)
    if eff_size is None:
        eff_size = "none" if eff_storage in (None, "none") else "full"

    if is_deepseek_v4_hf_repo(repo_id, repo_files):
        include_dsv4_engram = eff_storage != "none" and eff_size != "none"
        selected_ds: List[Dict[str, Any]] = []
        for item in repo_files:
            if item.get("type") != "file":
                continue
            rpath = str(item.get("path", "")).replace("\\", "/")
            low = rpath.lower()
            base = pathlib.Path(rpath).name
            base_low = base.lower()

            if _is_deepseek_v4_engram_file(rpath):
                if include_dsv4_engram:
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
        if eff_size == "compact":
            if (
                low.startswith(("engram_compact", "engram_512m", "engram_1.9g", "engram_coding"))
                or low in ("engram_scales.bin", "engram_meta.json")
            ):
                selected.append(item)
        elif eff_size == "full":
            if (
                low.startswith(("engram_full", "engram_int4", "engram_int8"))
                or low in ("engram_int4.bin", "engram_int8.bin", "engram_scales.bin", "engram_meta.json")
            ):
                selected.append(item)

    if g8d_candidates:
        if eff_size == "full":
            preferred_suffix = "-full-engram.g8d"
        elif eff_size == "compact":
            preferred_suffix = "-compact-engram.g8d"
        else:
            preferred_suffix = "-zero-engram.g8d"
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
    engram_size: Optional[str] = None,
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
    files = _select_repo_files(tree, engram_tier, repo_id=repo_id, engram_size=engram_size)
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
    engram_size: Optional[str] = None,
) -> List[str]:
    eff_storage, eff_size = normalize_engram_flags(engram_tier, engram_size)
    engram_arg = eff_storage or str(engram_tier)
    size_arg = eff_size or ("none" if engram_arg == "none" else "full")

    if is_deepseek_v4:
        cmd = [
            "invram-run",
            "serve",
            "--model",
            str(model_dir),
            "--engram",
            str(engram_arg),
            "--engram-size",
            str(size_arg),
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
        str(engram_arg),
        "--engram-size",
        str(size_arg),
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
            gpu_name=gpu_name,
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

    cat_spec = get_catalog_spec(repo_id)
    model_short = str((cat_spec or {}).get("short_name") or repo_id.split("/")[-1])
    base_gb = float(cat_spec["base_disk_gb"]) if cat_spec else 12.2

    detected_tree_sizes = detect_repo_tree_engram_sizes(prefetched_tree)
    engram_size_options = build_engram_size_options(
        spec=cat_spec,
        detected_sizes=detected_tree_sizes,
        is_deepseek_v4=is_dsv4,
    )
    has_optional_engram = len(engram_size_options) > 1
    if is_single_qwen8 and not detected_tree_sizes and (cat_spec is None or bool(cat_spec.get("single_edition_no_engram", False))):
        engram_size_options = [dict(UNIVERSAL_ENGRAM_SIZE_SPECS["none"])]
        has_optional_engram = False

    rec_size, rec_storage = recommend_universal_engram(
        size_options=engram_size_options,
        host_ram_gb=host_ram_gb,
        free_disk_gb=disk_gb,
        base_disk_gb=base_gb,
    )
    rec_tier = rec_storage if is_dsv4 else rec_size

    # Default smart runtime settings
    loop_escape = str(args.loop_escape or "rollback")
    park_mode = str(args.park or "ram")
    ram_budget = str(args.ram_budget or "auto")
    engram_device = str(args.engram_device or "cpu")
    host = str(args.host or "127.0.0.1")
    port = int(args.port)
    model_name = str(args.model_name or DEFAULT_MODEL_NAME)
    req_engram = getattr(args, "engram", None)
    req_engram_size = getattr(args, "engram_size", None)
    req_client = args.client
    req_desktop_icon = getattr(args, "desktop_icon", None)

    norm_req_storage, norm_req_size = normalize_engram_flags(req_engram, req_engram_size)
    valid_size_ids = [str(o["id"]) for o in engram_size_options]

    def _resolve_default_engram_pair() -> Tuple[str, str]:
        if not has_optional_engram:
            return "none", "none"
        if norm_req_size in ("none",) or norm_req_storage in ("none",):
            return "none", "none"
        sz = norm_req_size if norm_req_size in valid_size_ids else (
            rec_size if norm_req_storage in (None, "auto") else (rec_size if rec_size != "none" else valid_size_ids[-1])
        )
        if sz == "none":
            return "none", "none"
        st = norm_req_storage if norm_req_storage in ("ram", "nvme") else (rec_storage if rec_storage in ("ram", "nvme") else "ram")
        return sz, st

    default_engram_size, default_engram_storage = _resolve_default_engram_pair()

    def _format_engram_preview(sz: str, st: str) -> str:
        if sz == "none" or not has_optional_engram:
            return "Self-contained single file (0 MB extra RAM)"
        opt = next((o for o in engram_size_options if str(o["id"]) == sz), None)
        lbl = str(opt["label"]) if opt else sz.title()
        st_lbl = "RAM pinned" if st == "ram" else "NVMe mmap"
        return f"{lbl} · {st_lbl} (0 MiB GPU VRAM)"

    engram_preview: Optional[str] = _format_engram_preview(default_engram_size, default_engram_storage)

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

    chosen_engram_size = default_engram_size
    chosen_engram_storage = default_engram_storage
    chosen_client = req_client if req_client is not None else "claude-code"
    if req_desktop_icon is not None:
        create_desktop_icon = bool(req_desktop_icon)
    elif args.no_download:
        # Dry-run (--no-download) avoids writing to real ~/Desktop unless explicitly requested
        create_desktop_icon = False
    else:
        create_desktop_icon = True

    if setup_mode == "customize" and not non_interactive:
        render_step_indicator(3, 5, "Customize Settings", as_json=bool(args.json))
        # Universal Knowledge Pack Size + Storage picker (for ALL Engram-capable models)
        if has_optional_engram:
            prompt_sz = norm_req_size not in ("none", "compact", "full") and norm_req_storage != "none"
            prompt_st = norm_req_storage not in ("ram", "nvme", "none")
            chosen_engram_size, chosen_engram_storage = prompt_engram_size_and_storage(
                size_options=engram_size_options,
                storage_options=ENGRAM_STORAGE_SPECS,
                default_size=default_engram_size,
                default_storage=(default_engram_storage if default_engram_storage in ("ram", "nvme") else "ram"),
                prompt_size=prompt_sz,
                prompt_storage=prompt_st,
                input_fn=input_fn,
                non_interactive=non_interactive,
                as_json=bool(args.json),
            )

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

    chosen_engram = chosen_engram_storage if chosen_engram_size != "none" else "none"

    # Download & SHA-256 verification
    chosen_opt = next((o for o in engram_size_options if str(o["id"]) == chosen_engram_size), None)
    tier_extra_gb = float((chosen_opt or {}).get("extra_gb") or 0.0)
    est_need_gb = round((92.0 if is_dsv4 else base_gb) + tier_extra_gb, 1)
    download_info: Dict[str, Any] = {"skipped": bool(args.no_download), "files": []}
    if not args.no_download:
        render_step_indicator(4, 5, "Download & Verify", as_json=bool(args.json))
        if disk_gb > 0.0 and disk_gb < est_need_gb:
            _p(f"\n[!] Warning: ~{est_need_gb:.1f} GB needed, {disk_gb:.1f} GB free at {model_dir}.")
        _p(f"Downloading & SHA-256 verifying {repo_id} -> {model_dir} ...")
        if download_fn is _download_and_verify_pack:
            download_info = _download_and_verify_pack(
                repo_id,
                model_dir,
                chosen_engram,
                engram_size=chosen_engram_size,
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
        engram_size=chosen_engram_size,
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
            "recommended_engram_size": rec_size,
            "recommended_engram_storage": rec_storage,
        },
        "config": {
            "repo": repo_id,
            "model_dir": str(model_dir),
            "model_name": model_name,
            "is_deepseek_v4": is_dsv4,
            "max_seq_len": eff_setup_max_seq_len,
            "engram": chosen_engram,
            "engram_size": chosen_engram_size,
            "engram_storage": chosen_engram,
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
    ready_engram_disp = (
        f"{chosen_engram_size} ({chosen_engram})" if chosen_engram_size != "none" else "none"
    )
    if args.json:
        print(json.dumps(summary, indent=2), flush=True)
    else:
        render_step_indicator(5, 5, "Ready to Launch", as_json=False)
        render_ready_card(
            model_name=model_name,
            repo_id=repo_id,
            model_dir=str(model_dir),
            engram_tier=ready_engram_disp,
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


def resolve_serve_engram_options(
    model_path: Optional[str],
    *,
    raw_engram: str = "auto",
    raw_engram_size: str = "auto",
    no_engram: bool = False,
    interactive: Optional[bool] = None,
    input_fn: Callable[[str], str] = input,
    host_ram_gb: Optional[float] = None,
) -> Tuple[str, str]:
    """
    Universal Engram Size + Storage resolver for `invram-run serve` across ALL Engram-capable packs
    (DeepSeek-V4.1, Qwen4-35B-A3B 8GB/12GB, Qwen4-27B Coding Engram, etc.).
    Returns `(engram_storage, engram_size)` (`ram|nvme|none|auto`, `none|compact|full|auto`).
    """
    norm_storage, norm_size = normalize_engram_flags(
        raw_engram,
        raw_engram_size,
        disable_engram=no_engram,
    )
    eff_storage = norm_storage or "auto"
    eff_size = norm_size or "auto"
    if eff_storage == "none" or eff_size == "none":
        return "none", "none"
    if not model_path:
        return eff_storage, eff_size

    is_dsv4_serve = False
    try:
        from invram_run._engine.serving.deepseek_v4_loader import is_deepseek_v4_pack_path  # type: ignore

        is_dsv4_serve = bool(is_deepseek_v4_pack_path(model_path))
    except Exception:
        is_dsv4_serve = False

    detected_sizes = detect_local_pack_engram_sizes(model_path)
    if not detected_sizes and not is_dsv4_serve:
        return eff_storage, eff_size

    size_options = build_engram_size_options(
        detected_sizes=detected_sizes,
        is_deepseek_v4=is_dsv4_serve,
    )
    if len(size_options) <= 1:
        return eff_storage, eff_size

    is_tty = bool(sys.stdin.isatty()) if interactive is None else bool(interactive)
    needs_size_prompt = eff_size == "auto"
    needs_storage_prompt = eff_storage == "auto"
    if not is_tty or (not needs_size_prompt and not needs_storage_prompt):
        return eff_storage, eff_size

    ram_gb = float(host_ram_gb) if host_ram_gb is not None else 0.0
    if ram_gb <= 0.0:
        try:
            doc = run_doctor()
            ram_gb = float(doc.get("host_ram_gb") or 0.0)
        except Exception:
            ram_gb = 32.0
    rec_sz, rec_st = recommend_universal_engram(
        size_options=size_options,
        host_ram_gb=ram_gb,
        free_disk_gb=0.0,
    )
    chosen_sz, chosen_st = prompt_engram_size_and_storage(
        size_options=size_options,
        storage_options=ENGRAM_STORAGE_SPECS,
        default_size=(eff_size if eff_size in ("none", "compact", "full") else (rec_sz if rec_sz != "none" else str(size_options[-1]["id"]))),
        default_storage=(eff_storage if eff_storage in ("ram", "nvme") else (rec_st if rec_st in ("ram", "nvme") else "ram")),
        prompt_size=needs_size_prompt,
        prompt_storage=needs_storage_prompt,
        input_fn=input_fn,
        non_interactive=False,
        as_json=False,
    )
    return chosen_st, chosen_sz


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
        choices=("auto", "none", "ram", "nvme", "full", "compact", "1.9g", "512m"),
        default=None,
        help="0 MiB GPU VRAM Engram storage mode (auto|ram|nvme|none; legacy full/compact aliases accepted)",
    )
    p_set.add_argument(
        "--engram-size",
        type=str,
        choices=("auto", "none", "compact", "full"),
        default=None,
        help="Engram knowledge pack size (auto|none|compact|full; 0 MiB GPU VRAM)",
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
        choices=("auto", "none", "ram", "nvme", "full", "compact", "1.9g", "512m"),
        default="auto",
        help="0 MiB GPU VRAM Engram storage mode (auto|ram|nvme|none; legacy full/compact aliases accepted)",
    )
    p_srv.add_argument(
        "--engram-size",
        type=str,
        choices=("auto", "none", "compact", "full"),
        default="auto",
        help="Engram knowledge pack size (auto|none|compact|full; 0 MiB GPU VRAM)",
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
        eff_engram_storage, eff_engram_size = resolve_serve_engram_options(
            args.model,
            raw_engram=str(args.engram),
            raw_engram_size=str(args.engram_size),
            no_engram=bool(args.no_engram),
        )
        eff_engram_disabled = bool(args.no_engram or eff_engram_storage == "none" or eff_engram_size == "none")
        eff_engram = "none" if eff_engram_disabled else eff_engram_storage
        eff_max_seq_len = int(args.max_seq_len) if args.max_seq_len is not None else None
        boot_label = pathlib.Path(str(args.model)).name if args.model else str(args.model_name)
        with boot_spinner(f"Loading {boot_label} into GPU VRAM & starting local server..."):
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
                disable_engram=eff_engram_disabled,
                engram_tier=eff_engram,
                engram_size=("none" if eff_engram_disabled else eff_engram_size),
                engram_storage=eff_engram,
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
