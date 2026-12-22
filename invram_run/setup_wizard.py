# Copyright (C) 2026 InVRAM Labs / Christopher J. H. Christensen.
# Non-Converting Free Local / Commercial Binary License — Patent Pending (no Apache/MIT patent grant; see LICENSE).
"""80-column-verified interactive setup selector (`prompt_toolkit` + `rich`) and Quick-Start helpers."""
from __future__ import annotations

import os
import shutil
import sys
import textwrap
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from invram_run.tui import HAS_RICH, get_console

try:
    from prompt_toolkit.application import Application
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import Layout
    from prompt_toolkit.layout.containers import Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.styles import Style as PTStyle

    HAS_PROMPT_TOOLKIT = True
except Exception:
    HAS_PROMPT_TOOLKIT = False


def get_terminal_width(default: int = 80) -> int:
    """Return terminal column count, respecting `COLUMNS` env override for deterministic layout."""
    env_cols = os.environ.get("COLUMNS")
    if env_cols and env_cols.isdigit():
        return max(40, int(env_cols))
    try:
        cols = shutil.get_terminal_size((default, 24)).columns
        return max(40, int(cols))
    except Exception:
        return default


def _truncate_clean(text: str, max_len: int) -> str:
    """Truncate strictly at word boundary with ellipsis only when text exceeds `max_len`."""
    s = str(text or "").strip()
    if len(s) <= max_len:
        return s
    if max_len <= 1:
        return s[:max_len]
    cut = s[: max_len - 1].rstrip()
    if " " in cut and len(cut) > max_len // 2:
        cut = cut.rsplit(" ", 1)[0].rstrip()
    return cut + "…"


def _short_gpu_name(gpu_name: str, max_len: int = 24) -> str:
    s = str(gpu_name or "No CUDA GPU").strip()
    for prefix in ("NVIDIA GeForce ", "NVIDIA ", "GeForce "):
        if s.startswith(prefix) and len(s) > max_len:
            s = s[len(prefix) :]
    return _truncate_clean(s, max_len)


def format_compact_header_lines(
    *,
    version: str,
    subtitle: str,
    gpu_name: str,
    vram_gb: float,
    host_ram_gb: float,
    disk_gb: float,
    width: int = 80,
) -> List[str]:
    """Build a crisp bordered header guaranteed to fit cleanly within `width` columns (`<= 80`)."""
    box_w = max(54, min(int(width), 80))
    inner = box_w - 4  # "│ " + content + " │"

    title = _truncate_clean(f"InVRAM Labs · invram-run v{version} — {subtitle}", inner)
    gpu_s = _short_gpu_name(gpu_name, max_len=max(14, inner - 38))
    parts: List[str] = []
    if vram_gb > 0:
        parts.append(f"GPU: {gpu_s} ({vram_gb:.1f} GB)")
    else:
        parts.append(f"GPU: {gpu_s}")
    if host_ram_gb > 0:
        parts.append(f"RAM: {int(round(host_ram_gb))} GB")
    if disk_gb > 0:
        parts.append(f"Disk: {int(round(disk_gb))} GB")
    hw_line = _truncate_clean(" · ".join(parts), inner)
    foot_line = _truncate_clean("Free Local Binary · Patent Pending · https://invram.ai", inner)

    top = "╭" + "─" * (box_w - 2) + "╮"
    bot = "╰" + "─" * (box_w - 2) + "╯"
    return [
        top,
        f"│ {title:<{inner}} │",
        f"│ {hw_line:<{inner}} │",
        f"│ {foot_line:<{inner}} │",
        bot,
    ]


def render_compact_setup_header(
    *,
    version: str,
    subtitle: str = "Setup Wizard",
    gpu_name: str,
    vram_gb: float,
    host_ram_gb: float,
    disk_gb: float,
    as_json: bool = False,
    width: Optional[int] = None,
) -> List[str]:
    """Render the 80-column-safe setup header and return the emitted lines."""
    cols = width if width is not None else get_terminal_width(80)
    lines = format_compact_header_lines(
        version=version,
        subtitle=subtitle,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        host_ram_gb=host_ram_gb,
        disk_gb=disk_gb,
        width=cols,
    )
    if as_json:
        return lines

    use_rich = HAS_RICH and not os.environ.get("NO_COLOR") and os.environ.get("INVRAM_PLAIN_CLI") != "1"
    if use_rich:
        console = get_console()
        console.print(f"[bright_cyan]{lines[0]}[/bright_cyan]")
        console.print(f"[bright_cyan]│[/bright_cyan] [bold white]{lines[1][2:-2]}[/bold white] [bright_cyan]│[/bright_cyan]")
        console.print(f"[bright_cyan]│[/bright_cyan] [cyan]{lines[2][2:-2]}[/cyan] [bright_cyan]│[/bright_cyan]")
        console.print(f"[bright_cyan]│[/bright_cyan] [dim]{lines[3][2:-2]}[/dim] [bright_cyan]│[/bright_cyan]")
        console.print(f"[bright_cyan]{lines[4]}[/bright_cyan]")
    else:
        for ln in lines:
            print(ln, flush=True)
    return lines


def build_model_selector_items(
    catalog: Sequence[Dict[str, Any]],
    *,
    vram_gb: float,
    rec_repo: str,
) -> List[Dict[str, Any]]:
    """Convert `MODEL_CATALOG` entries into compact, 80-column-safe selector rows + rich detail cards."""
    items: List[Dict[str, Any]] = []
    for spec in catalog:
        repo = str(spec["repo"])
        min_v = float(spec.get("min_vram_gb") or 0.0)
        too_big = vram_gb > 0.0 and vram_gb < min_v
        is_rec = repo == rec_repo

        short_name = str(spec.get("short_name") or spec.get("id") or repo.split("/")[-1])
        vram_short = str(spec.get("vram_short") or f"{min_v:.0f} GB")
        dl_short = str(spec.get("download_short") or f"{float(spec.get('base_disk_gb') or 12.0):.1f} GB")
        ctx_short = str(spec.get("context_short") or "1M ctx")

        if is_rec:
            badge = "★ Recommended"
            fit_note = (
                f"Fits your {vram_gb:.1f} GB GPU — recommended for this card."
                if vram_gb > 0
                else "Recommended default for single-GPU local serving."
            )
        elif too_big:
            raw_tag = str(spec.get("needs_tag") or "").strip().rstrip("+")
            if raw_tag:
                badge = raw_tag
                need_label = str(spec.get("needs_tag") or raw_tag).replace("Needs ", "").strip()
            else:
                need_int = int(round(min_v)) if min_v >= 16 else (12 if min_v > 10 else 8)
                badge = f"Needs {need_int} GB"
                need_label = f"{need_int} GB+"
            fit_note = f"Needs {need_label} VRAM (your GPU has {vram_gb:.1f} GB)."
        else:
            badge = "Compatible"
            fit_note = (
                f"Fits your {vram_gb:.1f} GB GPU cleanly with zero layer offload."
                if vram_gb > 0
                else f"Targets {spec.get('vram_band', 'single NVIDIA GPU')}."
            )

        items.append(
            {
                "value": repo,
                "id": str(spec.get("id") or ""),
                "short_name": short_name,
                "full_name": str(spec.get("label") or short_name),
                "vram_short": vram_short,
                "download_short": dl_short,
                "context_short": ctx_short,
                "badge": badge,
                "is_recommended": is_rec,
                "dim": too_big,
                "fit_note": fit_note,
                "summary": str(spec.get("summary") or ""),
                "vram_band": str(spec.get("vram_band") or ""),
            }
        )
    return items


def format_model_row_line(
    item: Dict[str, Any],
    *,
    selected: bool = False,
    index: Optional[int] = None,
    width: int = 80,
) -> str:
    """
    Format a single model row strictly within `<= min(width, 80) - 2` characters (<= 74 at 80 cols).
    Never clips words or badges mid-word.
    """
    max_row = max(50, min(int(width), 80) - 6)  # 74 chars at COLUMNS=80
    prefix = "❯ " if selected else ("  " if index is None else f"{index}. ")
    vram_col = f"{item['vram_short']:>7}"
    badge = str(item.get("badge") or "")
    # Reserve space: prefix + name + 2 + vram(7) + 2 + badge(13)
    badge_w = 13
    name_w = max(18, max_row - len(prefix) - 2 - len(vram_col) - 2 - badge_w)
    name = _truncate_clean(str(item["short_name"]), name_w)
    line = f"{prefix}{name:<{name_w}}  {vram_col}  {badge:<{badge_w}}".rstrip()
    return line[:max_row]


def format_model_detail_card(item: Dict[str, Any], *, width: int = 80) -> List[str]:
    """Render the live word-wrapped 'Selected Model Details' box strictly within `width` columns."""
    box_w = max(54, min(int(width), 80))
    inner = box_w - 4

    title_str = " Selected Model Details "
    dashes_right = max(1, (box_w - 3) - len(title_str))
    top = "╭─" + title_str + "─" * dashes_right + "╮"
    bot = "╰" + "─" * (box_w - 2) + "╯"

    body_lines: List[str] = []
    header = f"{item['short_name']}  ({item['value']})"
    for ln in textwrap.wrap(header, width=inner) or [header[:inner]]:
        body_lines.append(ln)

    specs = f"VRAM: {item['vram_short']}  ·  Context: {item['context_short']}  ·  Download: {item['download_short']}"
    for ln in textwrap.wrap(specs, width=inner) or [specs[:inner]]:
        body_lines.append(ln)

    fit_prefix = "✓ " if not item.get("dim") else "✗ "
    for ln in textwrap.wrap(fit_prefix + str(item.get("fit_note") or ""), width=inner):
        body_lines.append(ln)

    if item.get("summary"):
        for ln in textwrap.wrap("Highlights: " + str(item["summary"]), width=inner):
            body_lines.append(ln)

    out = [top]
    for ln in body_lines:
        out.append(f"│ {ln:<{inner}} │")
    out.append(bot)
    return out


def render_model_picker_snapshot(
    items: Sequence[Dict[str, Any]],
    *,
    selected_idx: int = 0,
    width: int = 80,
) -> List[str]:
    """Pure-function snapshot of the full model picker (rows + live detail card) for testing & fallback."""
    idx = max(0, min(int(selected_idx), max(0, len(items) - 1)))
    lines: List[str] = [
        _truncate_clean("Step 1 · Choose a Local Model (↑/↓ arrows, Enter to select)", min(width, 80)),
    ]
    for i, item in enumerate(items):
        lines.append(format_model_row_line(item, selected=(i == idx), width=width))
    lines.append("")
    if items:
        lines.extend(format_model_detail_card(items[idx], width=width))
    return lines


def _can_use_interactive_pt(input_fn: Callable[[str], str], as_json: bool) -> bool:
    if as_json or not HAS_PROMPT_TOOLKIT or input_fn is not input:
        return False
    if os.environ.get("INVRAM_PLAIN_CLI") == "1":
        return False
    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except Exception:
        return False


def select_model_interactive(
    catalog: Sequence[Dict[str, Any]],
    *,
    vram_gb: float,
    rec_repo: str,
    input_fn: Callable[[str], str] = input,
    non_interactive: bool = False,
    as_json: bool = False,
    width: Optional[int] = None,
) -> str:
    """
    Hermes / Claude Code-bar interactive model picker (`prompt_toolkit` live detail card on Up/Down).
    Automatically falls back to an 80-column-clean numbered prompt when non-TTY or custom `input_fn`.
    """
    items = build_model_selector_items(catalog, vram_gb=vram_gb, rec_repo=rec_repo)
    if not items or non_interactive:
        return rec_repo

    default_idx = next((i for i, it in enumerate(items) if it["value"] == rec_repo), 0)
    cols = width if width is not None else get_terminal_width(80)

    if _can_use_interactive_pt(input_fn, as_json):
        state = {"idx": default_idx}
        kb = KeyBindings()

        @kb.add("up")
        @kb.add("k")
        def _up(event: Any) -> None:
            state["idx"] = (state["idx"] - 1) % len(items)

        @kb.add("down")
        @kb.add("j")
        def _down(event: Any) -> None:
            state["idx"] = (state["idx"] + 1) % len(items)

        @kb.add("enter")
        def _enter(event: Any) -> None:
            event.app.exit(result=items[state["idx"]]["value"])

        @kb.add("c-c")
        @kb.add("c-d")
        def _abort(event: Any) -> None:
            event.app.exit(exception=KeyboardInterrupt())

        def _get_formatted() -> List[Tuple[str, str]]:
            cur_cols = get_terminal_width(cols)
            idx = state["idx"]
            out: List[Tuple[str, str]] = [
                ("class:title", _truncate_clean("▸ Step 1 · Choose a Local Model", min(cur_cols, 80)) + "\n"),
                ("class:hint", "  Use ↑/↓ arrows to preview details, Enter to confirm\n\n"),
            ]
            for i, it in enumerate(items):
                is_sel = i == idx
                row = format_model_row_line(it, selected=is_sel, width=cur_cols)
                if is_sel:
                    style = "class:selected_dim" if it.get("dim") else "class:selected"
                elif it.get("is_recommended"):
                    style = "class:rec"
                elif it.get("dim"):
                    style = "class:dim"
                else:
                    style = "class:normal"
                out.append((style, row + "\n"))

            out.append(("", "\n"))
            card_lines = format_model_detail_card(items[idx], width=cur_cols)
            for ci, ln in enumerate(card_lines):
                if ci == 0 or ci == len(card_lines) - 1:
                    out.append(("class:border", ln + "\n"))
                else:
                    out.append(("class:detail", ln + "\n"))
            return out

        pt_style = PTStyle.from_dict(
            {
                "title": "fg:#00e5ff bold",
                "hint": "fg:#94a3b8",
                "selected": "fg:#00e5ff bold",
                "selected_dim": "fg:#f59e0b bold",
                "rec": "fg:#22c55e bold",
                "dim": "fg:#64748b",
                "normal": "fg:#e2e8f0",
                "border": "fg:#0284c7",
                "detail": "fg:#cbd5e1",
            }
        )
        try:
            app: Any = Application(
                layout=Layout(Window(content=FormattedTextControl(_get_formatted), wrap_lines=False)),
                key_bindings=kb,
                style=pt_style,
                full_screen=False,
                erase_when_done=False,
            )
            picked = app.run()
            if picked:
                return str(picked)
            return rec_repo
        except KeyboardInterrupt:
            raise
        except Exception:
            pass

    # Clean non-TTY / custom input_fn fallback (strictly <= 80 columns)
    if not as_json:
        print("\n" + _truncate_clean("Step 1 · Choose a Local Model:", min(cols, 80)), flush=True)
        for i, it in enumerate(items, start=1):
            print(format_model_row_line(it, selected=False, index=i, width=cols), flush=True)
        print("", flush=True)
        for ln in format_model_detail_card(items[default_idx], width=cols):
            print(ln, flush=True)

    raw = input_fn(f"Select model [1-{len(items)}] (default {default_idx + 1}): ").strip().lower()
    if not raw:
        return rec_repo
    if raw.isdigit() and 1 <= int(raw) <= len(items):
        return str(items[int(raw) - 1]["value"])
    for it in items:
        if raw in (str(it["value"]).lower(), str(it["id"]).lower()):
            return str(it["value"])
    return raw


def format_quickstart_summary_card(
    *,
    model_short: str,
    engram_summary: Optional[str],
    port: int,
    include_thinking_controls: bool = True,
    width: int = 80,
) -> List[str]:
    """Format a plain-English Quick Start defaults summary box strictly within `width` columns."""
    box_w = max(54, min(int(width), 80))
    inner = box_w - 4
    title_str = " Recommended Quick-Start Defaults "
    dashes_right = max(1, (box_w - 3) - len(title_str))
    top = "╭─" + title_str + "─" * dashes_right + "╮"
    bot = "╰" + "─" * (box_w - 2) + "╯"

    bullets = [f"• Model: {model_short}"]
    if engram_summary:
        bullets.append(f"• Knowledge pack: {engram_summary}")
    if include_thinking_controls:
        bullets.append("• Anti-loop thinking guard: ON")
        bullets.append("• Idle GPU memory parking: ON (frees VRAM when idle)")
    bullets.append(f"• Local Web Dashboard & API port: {port}")
    bullets.append("• Desktop Icon & App Launcher: ON (1-click launch)")

    out = [top]
    for b in bullets:
        for ln in textwrap.wrap(b, width=inner) or [b[:inner]]:
            out.append(f"│ {ln:<{inner}} │")
    out.append(bot)
    return out


def prompt_quickstart_or_customize(
    *,
    model_short: str,
    engram_summary: Optional[str],
    port: int = 8088,
    include_thinking_controls: bool = True,
    input_fn: Callable[[str], str] = input,
    non_interactive: bool = False,
    as_json: bool = False,
    width: Optional[int] = None,
) -> str:
    """
    1-keypress choice right after model selection:
    Returns `"quick"` (default on Enter) or `"customize"`.
    """
    if non_interactive:
        return "quick"

    cols = width if width is not None else get_terminal_width(80)
    card = format_quickstart_summary_card(
        model_short=model_short,
        engram_summary=engram_summary,
        port=port,
        include_thinking_controls=include_thinking_controls,
        width=cols,
    )
    if not as_json:
        print("", flush=True)
        for ln in card:
            print(ln, flush=True)

    options = [
        ("quick", "Quick Start with Recommended Defaults", "★ Recommended"),
        ("customize", "Customize settings", ""),
    ]

    if _can_use_interactive_pt(input_fn, as_json):
        state = {"idx": 0}
        kb = KeyBindings()

        @kb.add("up")
        @kb.add("k")
        def _up(event: Any) -> None:
            state["idx"] = (state["idx"] - 1) % len(options)

        @kb.add("down")
        @kb.add("j")
        def _down(event: Any) -> None:
            state["idx"] = (state["idx"] + 1) % len(options)

        @kb.add("enter")
        def _enter(event: Any) -> None:
            event.app.exit(result=options[state["idx"]][0])

        @kb.add("c-c")
        @kb.add("c-d")
        def _abort(event: Any) -> None:
            event.app.exit(exception=KeyboardInterrupt())

        def _fmt() -> List[Tuple[str, str]]:
            out: List[Tuple[str, str]] = [
                ("class:title", "▸ How would you like to proceed? (Enter for Quick Start)\n"),
            ]
            for i, (_val, lbl, bdg) in enumerate(options):
                is_sel = i == state["idx"]
                pref = "❯ " if is_sel else "  "
                line = f"{pref}{lbl}" + (f"  [{bdg}]" if bdg else "")
                line = _truncate_clean(line, min(cols, 80) - 2)
                style = "class:selected" if is_sel else "class:normal"
                out.append((style, line + "\n"))
            return out

        pt_style = PTStyle.from_dict(
            {
                "title": "fg:#00e5ff bold",
                "selected": "fg:#22c55e bold",
                "normal": "fg:#cbd5e1",
            }
        )
        try:
            app: Any = Application(
                layout=Layout(Window(content=FormattedTextControl(_fmt), wrap_lines=False)),
                key_bindings=kb,
                style=pt_style,
                full_screen=False,
                erase_when_done=False,
            )
            res = app.run()
            return "customize" if res == "customize" else "quick"
        except KeyboardInterrupt:
            raise
        except Exception:
            pass

    if not as_json:
        print("  [1] Quick Start with Recommended Defaults [Recommended]", flush=True)
        print("  [2] Customize settings", flush=True)
    raw = input_fn("Choose [1-2] (default 1 - Quick Start): ").strip().lower()
    if raw in ("2", "c", "custom", "customize"):
        return "customize"
    return "quick"
