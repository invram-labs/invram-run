# Copyright (C) 2026 InVRAM Labs / Christopher J. H. Christensen.
# Non-Converting Free Local / Commercial Binary License — Patent Pending (no Apache/MIT patent grant; see LICENSE).
"""Model catalog, unreleased model schemas, and Universal Engram Size + Storage metadata."""
from __future__ import annotations

import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_HF_REPO = "InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-12GB-1M"
QWEN4_8GB_HF_REPO = "InVRAM-Labs/Qwen4-35B-A3B-Gauss8D-8GB-1M"
QWEN4_27B_12GB_HF_REPO = "InVRAM-Labs/Qwen4-27B-Dense-Gauss8D-12GB-1M"
MUSE_GLIMMER_12GB_HF_REPO = "InVRAM-Labs/Muse-Glimmer-1.5-30B-Gauss8D-12GB-1M"
DEEPSEEK_V4_HF_REPO = "InVRAM-Labs/DeepSeek-V4.1-Flash-1214-MaxCrush-96GB"

ENGRAM_STORAGE_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "ram",
        "label": "RAM — fastest pinned host memory",
        "size_label": "0 MiB VRAM",
        "summary": "Pins knowledge table in host RAM (mmap + MADV_WILLNEED) for fastest lookups",
        "ram_band": "Recommended when host RAM fits",
    },
    {
        "id": "nvme",
        "label": "NVMe / SSD mmap — minimal host RAM",
        "size_label": "0 MiB VRAM",
        "summary": "Streams knowledge blocks directly from NVMe/SSD with minimal host RAM footprint",
        "ram_band": "Low-RAM hosts with fast SSD",
    },
)

UNIVERSAL_ENGRAM_SIZE_SPECS: Dict[str, Dict[str, Any]] = {
    "none": {
        "id": "none",
        "label": "None (0 MB)",
        "size_label": "0 MB",
        "extra_gb": 0.0,
        "min_ram_for_pin_gb": 0.0,
        "summary": "Zero-Engram single-file mode (0 MB extra disk, 0 GB RAM, 0 MiB VRAM)",
        "ram_band": "Any PC / fastest download",
    },
    "compact": {
        "id": "compact",
        "label": "Compact (~512 MB / 1.9 GB)",
        "size_label": "~512 MB–1.9 GB",
        "extra_gb": 1.9,
        "min_ram_for_pin_gb": 16.0,
        "summary": "Compact knowledge pack (0 MiB GPU VRAM; fits easily in 16 GB+ host RAM or NVMe)",
        "ram_band": "16+ GB RAM PCs",
    },
    "full": {
        "id": "full",
        "label": "Full (+10.6 GB)",
        "size_label": "+10.6 GB",
        "extra_gb": 10.8,
        "min_ram_for_pin_gb": 31.0,
        "summary": "Full knowledge pack (0 MiB GPU VRAM; 58% TriviaQA, 50/50 AgentSmoke-50, 58.1% GPQA)",
        "ram_band": "32+ GB RAM PCs",
    },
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
        "id": "compact",
        "size_label": "~512 MB–1.9 GB",
        "extra_gb": 1.9,
        "summary": "Compact Knowledge Pack (CPU RAM or NVMe mmap, 0 MiB VRAM)",
        "ram_band": "16-32 GB RAM PCs",
    },
    {
        "id": "full",
        "size_label": "+10.6 GB",
        "extra_gb": 10.8,
        "summary": "Full-Engram Knowledge Pack (CPU RAM or NVMe mmap, 58% TriviaQA, 50/50 AgentSmoke-50, 58.1% GPQA, 0 VRAM)",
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
        # Flip to False once the 8 GB Full-Engram edition publishes; HF/local auto-detect also activates Engram sizes.
        "single_edition_no_engram": True,
        "engram_sizes": ("none",),
        "ready_engram_sizes": ("none", "compact", "full"),
        "engram_size_labels": {
            "none": ("None (0 MB)", "0 MB", 0.0),
            "compact": ("Compact (~512 MB / 1.9 GB)", "+1.9 GB", 1.9),
            "full": ("Full (+10.6 GB)", "+10.6 GB", 10.8),
        },
        "engram_storage_modes": ("ram", "nvme"),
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
        "summary": "50/50 strict coding agent, 58.1% GPQA-Diamond, 1M context + optional CPU/NVMe knowledge pack",
        "base_disk_gb": 12.2,
        "single_edition_no_engram": False,
        "engram_sizes": ("none", "full"),
        "ready_engram_sizes": ("none", "compact", "full"),
        "engram_size_labels": {
            "none": ("None (0 MB)", "0 MB", 0.0),
            "compact": ("Compact (~512 MB / 1.9 GB)", "+1.9 GB", 1.9),
            "full": ("Full (+10.6 GB)", "+10.6 GB", 10.8),
        },
        "engram_storage_modes": ("ram", "nvme"),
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
        "engram_sizes": ("none",),
        "ready_engram_sizes": ("none", "compact"),
        "engram_size_labels": {
            "none": ("None (0 MB)", "0 MB", 0.0),
            "compact": ("Compact (+1.9 GB Coding Engram)", "+1.9 GB", 1.9),
        },
        "engram_storage_modes": ("ram", "nvme"),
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
        "engram_sizes": ("none",),
        "engram_storage_modes": (),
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
        "engram_sizes": ("none", "full"),
        "engram_size_labels": {
            "none": ("None (0 MB)", "0 MB", 0.0),
            "full": ("Full (+24.3 GB)", "+24.3 GB", 24.3),
        },
        "engram_storage_modes": ("ram", "nvme"),
    },
)

# Ready-to-activate catalog schemas for upcoming packs (strictly hidden from public MODEL_CATALOG until published).
UNRELEASED_MODEL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "qwen4-27b-coding-devedition": {
        "id": "qwen4-27b-coding-devedition",
        "published": False,
        "repo": None,
        "short_name": "Qwen4-27B Coding DevEdition (12 GB)",
        "vram_short": "11.2 GB",
        "download_short": "13.9 GB",
        "context_short": "1M ctx",
        "vram_band": "12-80 GB GPUs",
        "min_vram_gb": 11.2,
        "needs_tag": "Needs 12 GB+",
        "summary": "Dense 27B coding specialist + 1M context + lossless MTP + optional 1.9 GB Coding Engram (0 MiB GPU VRAM)",
        "base_disk_gb": 14.2,
        "single_edition_no_engram": False,
        "engram_sizes": ("none", "compact"),
        "engram_size_labels": {
            "none": ("None (0 MB)", "0 MB", 0.0),
            "compact": ("Compact (+1.9 GB Coding Engram)", "+1.9 GB", 1.9),
        },
        "engram_storage_modes": ("ram", "nvme"),
    },
}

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


def get_catalog_spec(repo_id: str) -> Optional[Dict[str, Any]]:
    low = str(repo_id or "").strip().lower().rstrip("/")
    for spec in MODEL_CATALOG:
        if str(spec["repo"]).lower().rstrip("/") == low or str(spec["id"]).lower() == low:
            return spec
    return None


def detect_repo_tree_engram_sizes(repo_files: Optional[Sequence[Dict[str, Any]]]) -> List[str]:
    """Inspect an HF repo file listing and return detected Engram sizes (`compact`, `full`)."""
    if not repo_files:
        return []
    has_compact = False
    has_full = False
    for item in repo_files:
        if item.get("type") != "file":
            continue
        rpath = str(item.get("path", "")).replace("\\", "/").lower()
        base = pathlib.Path(rpath).name
        if not (rpath.startswith(("engram/", "engram_vq1/")) or base.startswith("engram_")):
            continue
        if any(tok in base for tok in ("compact", "512m", "1.9g", "1900m", "coding")):
            has_compact = True
        elif base.endswith((".mmap.bin", ".bin", ".safetensors")):
            has_full = True
    out: List[str] = []
    if has_compact:
        out.append("compact")
    if has_full:
        out.append("full")
    return out


def detect_local_pack_engram_sizes(pack_path: Optional[str | pathlib.Path]) -> List[str]:
    """Inspect a local model pack directory and return available Engram sizes (`compact`, `full`)."""
    if not pack_path:
        return []
    p = pathlib.Path(pack_path).expanduser()
    pack_dir = p if p.is_dir() else p.parent
    if not pack_dir.is_dir():
        return []

    has_compact = False
    has_full = False
    candidates: List[pathlib.Path] = []
    for child in pack_dir.iterdir():
        if child.is_file():
            candidates.append(child)
        elif child.is_dir() and child.name.lower() in ("engram", "engram_vq1", "engram_compact", "engram_full"):
            for sub in child.iterdir():
                if sub.is_file():
                    candidates.append(sub)

    for fp in candidates:
        name = fp.name.lower()
        parent_name = fp.parent.name.lower()
        if not (name.startswith("engram") or parent_name.startswith("engram")):
            continue
        if not name.endswith((".bin", ".mmap.bin", ".safetensors")):
            continue
        if any(tok in name or tok in parent_name for tok in ("compact", "512m", "1.9g", "1900m", "coding")):
            has_compact = True
        else:
            has_full = True

    out: List[str] = []
    if has_compact:
        out.append("compact")
    if has_full:
        out.append("full")
    return out


def build_engram_size_options(
    *,
    spec: Optional[Dict[str, Any]] = None,
    detected_sizes: Optional[Sequence[str]] = None,
    is_deepseek_v4: bool = False,
) -> List[Dict[str, Any]]:
    """Build ordered, model-appropriate Engram Size option dicts (`none`, `compact`, `full`)."""
    ordered_ids: List[str] = ["none"]
    base_sizes: Sequence[str] = ()
    if spec is not None and not bool(spec.get("single_edition_no_engram", False)):
        base_sizes = tuple(spec.get("engram_sizes") or ())
    elif is_deepseek_v4:
        base_sizes = ("none", "full")

    for sid in base_sizes:
        if sid in ("compact", "full") and sid not in ordered_ids:
            ordered_ids.append(sid)
    for sid in (detected_sizes or ()):
        if sid in ("compact", "full") and sid not in ordered_ids:
            ordered_ids.append(sid)

    custom_labels: Dict[str, Tuple[str, str, float]] = dict((spec or {}).get("engram_size_labels") or {})
    if is_deepseek_v4 and "full" not in custom_labels:
        custom_labels["full"] = ("Full (+24.3 GB)", "+24.3 GB", 24.3)

    options: List[Dict[str, Any]] = []
    for sid in ordered_ids:
        base = dict(UNIVERSAL_ENGRAM_SIZE_SPECS[sid])
        if sid in custom_labels:
            lbl, sz_lbl, extra_gb = custom_labels[sid]
            base["label"] = lbl
            base["size_label"] = sz_lbl
            base["extra_gb"] = float(extra_gb)
            if sid == "full" and float(extra_gb) >= 20.0:
                base["min_ram_for_pin_gb"] = 60.0
                base["ram_band"] = "64+ GB RAM (or NVMe)"
                base["summary"] = "Full 24.3 GB Engram (0 MiB GPU VRAM; RAM-pinned or NVMe mmap)"
            elif sid == "compact" and "Coding" in lbl:
                base["summary"] = "Coding-Focused Engram (+1.9 GB, 0 MiB GPU VRAM; stdlibs, APIs & CLI flags)"
        options.append(base)
    return options


def recommend_universal_engram(
    *,
    size_options: Sequence[Dict[str, Any]],
    host_ram_gb: float,
    free_disk_gb: float = 0.0,
    base_disk_gb: float = 12.0,
) -> Tuple[str, str]:
    """Recommend `(engram_size, engram_storage)` from available model sizes + host RAM/disk."""
    by_id = {str(o["id"]): o for o in size_options}
    non_none = [sid for sid in ("full", "compact") if sid in by_id]
    if not non_none:
        return "none", "none"

    def _disk_fits(extra_gb: float) -> bool:
        return free_disk_gb <= 0.0 or free_disk_gb >= (base_disk_gb + extra_gb)

    # Prefer full when disk allows and either RAM fits or NVMe mmap is viable; else compact; else none.
    if "full" in by_id:
        full_opt = by_id["full"]
        extra_gb = float(full_opt.get("extra_gb") or 10.8)
        pin_ram = float(full_opt.get("min_ram_for_pin_gb") or 31.0)
        if _disk_fits(extra_gb):
            if host_ram_gb >= pin_ram:
                return "full", "ram"
            # Large 24.3 GB DeepSeek pack defaults to nvme when RAM < 60 GB and disk fits
            if extra_gb >= 20.0:
                return "full", "nvme"
            # For standard 10.6 GB pack on <31 GB RAM, prefer compact if available, else none
            if "compact" in by_id and _disk_fits(float(by_id["compact"].get("extra_gb") or 1.9)):
                c_ram = float(by_id["compact"].get("min_ram_for_pin_gb") or 16.0)
                return "compact", ("ram" if host_ram_gb >= c_ram else "nvme")
            return "none", "none"

    if "compact" in by_id:
        c_opt = by_id["compact"]
        extra_gb = float(c_opt.get("extra_gb") or 1.9)
        pin_ram = float(c_opt.get("min_ram_for_pin_gb") or 16.0)
        if _disk_fits(extra_gb):
            return "compact", ("ram" if host_ram_gb >= pin_ram else "nvme")

    return "none", "none"


def normalize_engram_flags(
    raw_engram: Optional[str],
    raw_engram_size: Optional[str] = None,
    *,
    disable_engram: bool = False,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Normalize CLI/profile `--engram` (storage: auto|ram|nvme|none + legacy 'full')
    and `--engram-size` (auto|none|compact|full) into `(storage, size)`.
    """
    if disable_engram:
        return "none", "none"

    st = str(raw_engram).strip().lower() if raw_engram is not None else None
    sz = str(raw_engram_size).strip().lower() if raw_engram_size is not None else None

    if st in ("none", "off") or sz in ("none", "off"):
        return "none", "none"
    if st == "full":
        # Legacy `--engram full` -> Full size pinned in RAM
        return "ram", (sz if sz in ("compact", "full") else "full")
    if st in ("compact", "1.9g", "512m"):
        return "ram", "compact"
    if st in ("ram", "nvme"):
        return st, (sz if sz in ("compact", "full", "auto") else None)
    if st == "auto":
        return "auto", (sz if sz in ("compact", "full", "auto") else "auto")
    return st, sz
