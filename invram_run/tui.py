# Copyright (C) 2026 InVRAM Labs / Christopher J. H. Christensen.
# Non-Converting Free Local / Commercial Binary License — Patent Pending (no Apache/MIT patent grant; see LICENSE).
"""Unified InVRAM Labs CLI/TUI theme (`rich` + `questionary` with automatic plain-text fallback)."""
from __future__ import annotations

import contextlib
import hashlib
import os
import pathlib
import sys
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

try:
    from rich.console import Console
    from rich.markup import escape as rich_escape
    from rich.panel import Panel
    from rich.progress import (
        BarColumn,
        DownloadColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeRemainingColumn,
        TransferSpeedColumn,
    )
    from rich.syntax import Syntax
    from rich.table import Table
    from rich.text import Text
    from rich import box

    HAS_RICH = True
except Exception:
    HAS_RICH = False

try:
    import questionary
    from questionary import Choice as QChoice
    from questionary import Style as QStyle

    HAS_QUESTIONARY = True
except Exception:
    HAS_QUESTIONARY = False


def _is_tty() -> bool:
    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except Exception:
        return False


def _use_rich(as_json: bool = False) -> bool:
    if as_json or not HAS_RICH:
        return False
    if os.environ.get("NO_COLOR") or os.environ.get("INVRAM_PLAIN_CLI") == "1":
        return False
    return True


def get_console() -> Any:
    if not HAS_RICH:
        return None
    return Console(highlight=False)


@contextlib.contextmanager
def boot_spinner(message: str, *, as_json: bool = False) -> Iterator[None]:
    """Show a Rich boot spinner while loading model weights into VRAM, with clean plain fallback."""
    if as_json:
        yield
        return
    if _use_rich(as_json) and _is_tty():
        console = get_console()
        with console.status(f"[bold cyan]{rich_escape(message)}[/bold cyan]", spinner="dots"):
            yield
        return
    print(f"[invram-run] {message}", flush=True)
    yield


def _q_style() -> Any:
    if not HAS_QUESTIONARY:
        return None
    return QStyle(
        [
            ("qmark", "fg:#00e5ff bold"),
            ("question", "bold"),
            ("answer", "fg:#00e5ff bold"),
            ("pointer", "fg:#ffbe0b bold"),
            ("highlighted", "fg:#00e5ff bold"),
            ("selected", "fg:#22c55e bold"),
            ("separator", "fg:#64748b"),
            ("instruction", "fg:#94a3b8"),
            ("disabled", "fg:#64748b italic"),
        ]
    )


def render_brand_header(
    version: str,
    *,
    subtitle: str = "Local Single-GPU Runner",
    gpu_name: Optional[str] = None,
    vram_gb: Optional[float] = None,
    host_ram_gb: Optional[float] = None,
    disk_gb: Optional[float] = None,
    cuda_ok: Optional[bool] = None,
    as_json: bool = False,
) -> None:
    """Render the unified InVRAM Labs bordered header panel."""
    if as_json:
        return
    if not _use_rich(as_json):
        print(f"=== InVRAM Labs | invram-run v{version} — {subtitle} ===", flush=True)
        if gpu_name:
            parts = [f"GPU: {gpu_name}"]
            if vram_gb is not None:
                parts.append(f"{vram_gb:.1f} GB VRAM")
            if host_ram_gb is not None:
                parts.append(f"{host_ram_gb:.1f} GB RAM")
            if disk_gb is not None:
                parts.append(f"{disk_gb:.1f} GB free disk")
            print("  " + " | ".join(parts), flush=True)
        return

    console = get_console()
    body = Text()
    body.append("InVRAM Labs", style="bold bright_cyan")
    body.append(f"  invram-run v{version}", style="bold white")
    body.append(f"  ·  {subtitle}", style="amber" if False else "bold yellow")
    body.append("\n")

    if gpu_name is not None:
        if cuda_ok is False or "No CUDA" in gpu_name:
            body.append("✗ CUDA: ", style="bold red")
            body.append(gpu_name, style="red")
        else:
            body.append("✓ GPU: ", style="bold green")
            body.append(gpu_name, style="bold white")
            if vram_gb is not None and vram_gb > 0:
                body.append(f" ({vram_gb:.1f} GB VRAM)", style="cyan")
        if host_ram_gb is not None and host_ram_gb > 0:
            body.append(f"  │  RAM: {host_ram_gb:.1f} GB", style="white")
        if disk_gb is not None and disk_gb > 0:
            body.append(f"  │  Free Disk: {disk_gb:.1f} GB", style="white")

    console.print(
        Panel(
            body,
            border_style="bright_cyan",
            box=box.ROUNDED,
            subtitle="[dim]Free Local Binary · Patent Pending · https://invram.ai[/dim]",
            subtitle_align="right",
            padding=(0, 2),
        )
    )


def tui_select(
    title: str,
    choices: Sequence[Dict[str, Any]],
    *,
    default_value: str,
    input_fn: Callable[[str], str] = input,
    non_interactive: bool = False,
    as_json: bool = False,
) -> str:
    """
    Arrow-key selector via `questionary` when in a live TTY with default `input_fn`.
    Each choice dict: {"value": str, "label": str, "detail": str, "badge": str, "dim": bool}.
    Automatically falls back to clean 1-N numbered prompt when non-TTY or custom `input_fn`.
    """
    if non_interactive or not choices:
        return default_value

    can_use_q = HAS_QUESTIONARY and _is_tty() and (input_fn is input) and not as_json and os.environ.get("INVRAM_PLAIN_CLI") != "1"
    if can_use_q:
        q_choices: List[Any] = []
        default_choice_obj = None
        for ch in choices:
            val = str(ch["value"])
            lbl = str(ch["label"])
            badge = str(ch.get("badge") or "")
            detail = str(ch.get("detail") or "")
            is_dim = bool(ch.get("dim", False))

            tokens: List[Tuple[str, str]] = []
            if is_dim:
                tokens.append(("fg:#64748b", lbl))
            else:
                tokens.append(("bold", lbl))
            if badge:
                b_style = "fg:#22c55e bold" if "RECOMMENDED" in badge.upper() else ("fg:#64748b" if is_dim else "fg:#ffbe0b bold")
                tokens.append((b_style, f"  [{badge}]"))
            if detail:
                tokens.append(("fg:#94a3b8", f"\n      {detail}"))

            qc = QChoice(title=tokens, value=val)
            q_choices.append(qc)
            if val == default_value:
                default_choice_obj = qc

        try:
            ans = questionary.select(
                title,
                choices=q_choices,
                default=default_choice_obj,
                style=_q_style(),
                qmark="▸",
                pointer="❯",
                use_shortcuts=False,
                instruction="(Use ↑/↓ arrows, Enter to select)",
            ).ask()
            if ans is not None:
                return str(ans)
            return default_value
        except (KeyboardInterrupt, EOFError):
            raise
        except Exception:
            pass

    # Fallback: rich or plain numbered list
    if not as_json:
        if _use_rich(as_json):
            console = get_console()
            console.print(f"\n[bold cyan]{title}[/bold cyan]")
            default_idx = 1
            for i, ch in enumerate(choices, start=1):
                val = str(ch["value"])
                if val == default_value:
                    default_idx = i
                is_dim = bool(ch.get("dim", False))
                badge = str(ch.get("badge") or "")
                detail = str(ch.get("detail") or "")
                b_txt = ""
                if badge:
                    b_col = "bold green" if "RECOMMENDED" in badge.upper() else ("dim" if is_dim else "bold yellow")
                    b_txt = f" [{b_col}][{badge}][/{b_col}]"
                style_open = "[dim]" if is_dim else "[bold]"
                style_close = "[/dim]" if is_dim else "[/bold]"
                console.print(f"  [cyan][{i}][/cyan] {style_open}{ch['label']}{style_close}{b_txt}")
                if detail:
                    console.print(f"      [dim]{detail}[/dim]")
        else:
            print(f"\n{title}", flush=True)
            default_idx = 1
            for i, ch in enumerate(choices, start=1):
                if str(ch["value"]) == default_value:
                    default_idx = i
                badge = f" ({ch['badge']})" if ch.get("badge") else ""
                print(f"  [{i}] {ch['label']}{badge}", flush=True)
                if ch.get("detail"):
                    print(f"      {ch['detail']}", flush=True)
    else:
        default_idx = 1
        for i, ch in enumerate(choices, start=1):
            if str(ch["value"]) == default_value:
                default_idx = i

    raw = input_fn(f"Select [1-{len(choices)}] (default {default_idx}): ").strip().lower()
    if not raw:
        return default_value
    if raw.isdigit() and 1 <= int(raw) <= len(choices):
        return str(choices[int(raw) - 1]["value"])
    for ch in choices:
        if raw == str(ch["value"]).lower():
            return str(ch["value"])
    return raw


def tui_confirm(
    prompt: str,
    *,
    default: bool = True,
    input_fn: Callable[[str], str] = input,
    non_interactive: bool = False,
    as_json: bool = False,
) -> bool:
    if non_interactive:
        return default
    if HAS_QUESTIONARY and _is_tty() and (input_fn is input) and not as_json and os.environ.get("INVRAM_PLAIN_CLI") != "1":
        try:
            ans = questionary.confirm(prompt, default=default, style=_q_style(), qmark="▸").ask()
            return default if ans is None else bool(ans)
        except (KeyboardInterrupt, EOFError):
            raise
        except Exception:
            pass
    hint = "[Y/n]" if default else "[y/N]"
    raw = input_fn(f"{prompt} {hint}: ").strip().lower()
    if not raw:
        return default
    return raw in ("y", "yes", "1", "true")


def tui_text(
    prompt: str,
    *,
    default: str = "",
    input_fn: Callable[[str], str] = input,
    non_interactive: bool = False,
    as_json: bool = False,
) -> str:
    if non_interactive:
        return default
    if HAS_QUESTIONARY and _is_tty() and (input_fn is input) and not as_json and os.environ.get("INVRAM_PLAIN_CLI") != "1":
        try:
            ans = questionary.text(prompt, default=default, style=_q_style(), qmark="▸").ask()
            return default if ans is None or not str(ans).strip() else str(ans).strip()
        except (KeyboardInterrupt, EOFError):
            raise
        except Exception:
            pass
    raw = input_fn(f"{prompt} [{default}]: ").strip()
    return raw if raw else default


def sha256_file_with_progress(path: pathlib.Path, *, label: Optional[str] = None, as_json: bool = False) -> str:
    """Compute SHA-256 of a potentially huge `.g8d`/`.bin` file with a live Rich progress bar."""
    total = int(path.stat().st_size) if path.is_file() else 0
    h = hashlib.sha256()
    disp = label or path.name

    # Show progress bar for files >= 64 MB in rich interactive terminals
    if _use_rich(as_json) and total >= 64 * 1024 * 1024:
        console = get_console()
        with Progress(
            SpinnerColumn(style="cyan"),
            TextColumn("[bold cyan]SHA-256[/bold cyan] [white]{task.description}[/white]"),
            BarColumn(bar_width=28, complete_style="green", finished_style="bold green"),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
            console=console,
            transient=False,
        ) as prog:
            tid = prog.add_task(disp, total=total)
            with path.open("rb") as fh:
                while True:
                    chunk = fh.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    h.update(chunk)
                    prog.update(tid, advance=len(chunk))
        return h.hexdigest()

    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def render_code_card(title: str, code: str, *, language: str = "bash", as_json: bool = False) -> None:
    if as_json:
        return
    if not _use_rich(as_json):
        print(f"\n{title}:\n{code}\n", flush=True)
        return
    console = get_console()
    syn = Syntax(code, language, theme="monokai", word_wrap=True, background_color="default")
    console.print(Panel(syn, title=f"[bold cyan]{title}[/bold cyan]", border_style="cyan", box=box.ROUNDED, padding=(0, 1)))


def render_ready_card(
    *,
    model_name: str,
    repo_id: str,
    model_dir: str,
    engram_tier: str,
    host: str,
    port: int,
    max_seq_len: int,
    serve_cmd_str: str,
    client_label: str,
    client_snippet: str,
    as_json: bool = False,
) -> None:
    if as_json:
        return
    if not _use_rich(as_json):
        print("\n=== Ready! ===", flush=True)
        print(f"Start server:\n  {serve_cmd_str}\n", flush=True)
        print(f"Client config ({client_label}):\n{client_snippet}\n", flush=True)
        return

    console = get_console()
    tbl = Table(box=None, show_header=False, pad_edge=False, padding=(0, 1))
    tbl.add_column("Key", style="bold cyan", no_wrap=True)
    tbl.add_column("Val", style="white")
    tbl.add_row("Model", f"[bold]{repo_id}[/bold]  ([dim]{model_name}[/dim])")
    tbl.add_row("Local Path", model_dir)
    tbl.add_row("Context / Engram", f"[green]{max_seq_len:,} tokens[/green]  ·  engram=[yellow]{engram_tier}[/yellow]")
    tbl.add_row("Dashboard", f"[bold green]http://{host}:{port}/[/bold green]  [dim](Local Web UI · Zero Telemetry)[/dim]")
    tbl.add_row("OpenAI API", f"[bright_cyan]http://{host}:{port}/v1/chat/completions[/bright_cyan]")
    tbl.add_row("Anthropic API", f"[bright_cyan]http://{host}:{port}/v1/messages[/bright_cyan]")
    tbl.add_row("Health", f"[dim]http://{host}:{port}/health[/dim]")

    console.print()
    console.print(
        Panel(
            tbl,
            title="[bold green]✓ Setup Complete — Ready to Serve[/bold green]",
            border_style="green",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )
    render_code_card("Start Server", serve_cmd_str, language="bash", as_json=as_json)
    render_code_card(f"Client Config ({client_label})", client_snippet, language="bash", as_json=as_json)


def render_doctor_panel(report: Dict[str, Any]) -> bool:
    """Render `invram-run doctor` as a bordered Rich status table. Returns True if rendered."""
    if not _use_rich(False):
        return False
    console = get_console()
    gpus = report.get("gpus") or []
    gpu_name = str(gpus[0]["name"]) if gpus else "No CUDA GPU detected"
    vram_gb = float(gpus[0]["vram_gb"]) if gpus else 0.0
    render_brand_header(
        str(report.get("invram_run_version", "")),
        subtitle="System Doctor (100% Local · Zero Telemetry)",
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        host_ram_gb=float(report.get("host_ram_gb") or 0.0),
        cuda_ok=bool(report.get("cuda_available")),
    )

    tbl = Table(box=box.ROUNDED, border_style="cyan", show_header=True, header_style="bold cyan")
    tbl.add_column("Check", style="bold white", no_wrap=True)
    tbl.add_column("Status", no_wrap=True)
    tbl.add_column("Details", style="white")

    cuda_ok = bool(report.get("cuda_available"))
    tbl.add_row(
        "CUDA / PyTorch",
        "[bold green]✓ OK[/bold green]" if cuda_ok else "[bold red]✗ OFF[/bold red]",
        f"Python {report.get('python')} · PyTorch {report.get('torch')} ({report.get('platform')})",
    )
    if gpus:
        for g in gpus:
            tbl.add_row(
                f"GPU[{g['index']}]",
                "[bold green]✓ READY[/bold green]",
                f"{g['name']} · [cyan]{g['sm']}[/cyan] · [bold]{g['vram_gb']} GB VRAM[/bold] · {g['multi_processors']} SMs",
            )
    else:
        tbl.add_row("GPU", "[bold red]✗ NONE[/bold red]", "No NVIDIA CUDA GPU detected")

    tbl.add_row(
        "Host RAM / THP",
        "[bold green]✓ OK[/bold green]",
        f"{report.get('host_ram_gb')} GB RAM · Transparent HugePages: [cyan]{rich_escape(str(report.get('transparent_hugepage')))}[/cyan]",
    )
    tbl.add_row(
        "Memory Profile",
        "[bold yellow]★ AUTO[/bold yellow]",
        f"[cyan]{rich_escape(str(report.get('recommended_memory_tier')))}[/cyan] → {rich_escape(str(report.get('recommended_qwen4_35b_context')))}",
    )

    eng = report.get("engine") or {}
    eng_ok = bool(eng.get("compiled_engine_present"))
    tbl.add_row(
        "Compiled Engine",
        "[bold green]✓ OK[/bold green]" if eng_ok else "[bold red]✗ MISSING[/bold red]",
        f"modules=[bold]{len(eng.get('modules_ok') or [])}[/bold] · kernels=[bold]{eng.get('ecubin_count', 0)}[/bold] .ecubin · prefill={str(report.get('recommended_prefill_precision', 'fp16')).upper()}",
    )
    tf_ver = eng.get("transformers_version") or "missing"
    tf_ok = bool(eng.get("transformers_qwen4_ok"))
    tbl.add_row(
        "Transformers",
        "[bold green]✓ OK[/bold green]" if tf_ok else "[bold yellow]! CHECK[/bold yellow]",
        f"transformers=={rich_escape(str(tf_ver))} (qwen4_ready={tf_ok})",
    )
    if eng.get("errors"):
        tbl.add_row("Warnings", "[bold red]! WARN[/bold red]", rich_escape("; ".join(str(e) for e in eng["errors"])))

    console.print(tbl)
    return True


def render_inspect_panel(summary: Dict[str, Any], version: str) -> bool:
    """Render `invram-run inspect` as a clean bordered Rich spec table."""
    if not _use_rich(False):
        return False
    console = get_console()
    render_brand_header(version, subtitle="Checkpoint Inspector (Zero-Pickle Header Verify)")

    tbl = Table(box=box.ROUNDED, border_style="cyan", show_header=True, header_style="bold cyan")
    tbl.add_column("Field", style="bold white", no_wrap=True)
    tbl.add_column("Value", style="white")

    for k, v in summary.items():
        if isinstance(v, bool):
            val_s = "[bold green]✓ True[/bold green]" if v else "[dim]False[/dim]"
        elif k.endswith("_bytes") and isinstance(v, int):
            val_s = f"[cyan]{v / (1024 ** 3):.3f} GiB[/cyan] [dim]({v:,} B)[/dim]"
        elif isinstance(v, (list, dict)):
            val_s = rich_escape(str(v))
        else:
            val_s = rich_escape(str(v))
        tbl.add_row(rich_escape(str(k)), val_s)

    console.print(tbl)
    return True


def render_serve_panel(
    *,
    version: str,
    model_name: str,
    pack_format: str,
    publisher: str,
    host: str,
    port: int,
    max_seq_len: int,
    kv_cache_dtype: str,
    engram_tier: str,
    engram_device: str,
    park_mode: str,
    enable_thinking: bool,
    loop_escape_mode: str,
    has_vision: bool = False,
    vram_alloc_gib: Optional[float] = None,
) -> bool:
    """Render `invram-run serve` startup status card."""
    if not _use_rich(False):
        return False
    console = get_console()
    tbl = Table(box=None, show_header=False, pad_edge=False, padding=(0, 1))
    tbl.add_column("Key", style="bold cyan", no_wrap=True)
    tbl.add_column("Val", style="white")

    tbl.add_row("Model", f"[bold white]{model_name}[/bold white]  [dim](format={pack_format}, publisher={publisher})[/dim]")
    if vram_alloc_gib is not None and vram_alloc_gib > 0:
        tbl.add_row("GPU VRAM", f"[bold green]{vram_alloc_gib:.2f} GiB[/bold green] active")
    vis_badge = "  ·  [bold green]✓ Vision/Video Ready (0 MiB idle)[/bold green]" if has_vision else ""
    tbl.add_row(
        "Context / KV",
        f"[bold cyan]{max_seq_len:,} tokens[/bold cyan]  ·  kv=[yellow]{kv_cache_dtype}[/yellow]{vis_badge}",
    )
    tbl.add_row(
        "Runtime",
        f"engram=[cyan]{engram_tier}({engram_device})[/cyan]  ·  park=[cyan]{park_mode}[/cyan]  ·  "
        f"thinking=[cyan]{'on' if enable_thinking else 'off'}[/cyan]  ·  loop_escape=[cyan]{loop_escape_mode}[/cyan]",
    )
    tbl.add_row("Dashboard", f"[bold green]http://{host}:{port}/[/bold green]  [dim](Interactive Web UI · Zero Telemetry)[/dim]")
    tbl.add_row("OpenAI API", f"[bold bright_cyan]http://{host}:{port}/v1/chat/completions[/bold bright_cyan]")
    tbl.add_row("Anthropic API", f"[bold bright_cyan]http://{host}:{port}/v1/messages[/bold bright_cyan]")
    tbl.add_row("Health Check", f"[dim]http://{host}:{port}/health[/dim]")

    console.print(
        Panel(
            tbl,
            title=f"[bold green]● InVRAM Labs · invram-run v{version} Serving Live[/bold green]",
            subtitle="[dim]Free Local Binary · Patent Pending · https://invram.ai[/dim]",
            subtitle_align="right",
            border_style="bright_cyan",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )
    return True


def render_update_card(info: Dict[str, Any], *, as_json: bool = False) -> None:
    """Render `invram-run update` version comparison card with automatic plain-text fallback."""
    if as_json:
        return
    installed = str(info.get("installed_version") or "")
    latest = info.get("latest_version")
    ok = bool(info.get("ok"))
    avail = bool(info.get("update_available"))
    cmd = str(info.get("upgrade_command") or "pip install -U invram-run")
    err = info.get("error")

    if not _use_rich(as_json):
        print(f"=== InVRAM Labs | invram-run Update Check ===", flush=True)
        print(f"  Installed : v{installed}", flush=True)
        if ok and latest:
            print(f"  Latest    : v{latest}", flush=True)
            if avail:
                print(f"  Status    : Update available ({cmd})", flush=True)
            else:
                print("  Status    : Up to date", flush=True)
        else:
            print(f"  Status    : Unable to reach PyPI ({err or 'offline'})", flush=True)
        return

    console = get_console()
    tbl = Table(box=None, show_header=False, pad_edge=False, padding=(0, 1))
    tbl.add_column("Key", style="bold cyan", no_wrap=True)
    tbl.add_column("Val", style="white")
    tbl.add_row("Installed", f"[bold white]v{rich_escape(installed)}[/bold white]")
    if ok and latest:
        tbl.add_row("Latest PyPI", f"[bold bright_cyan]v{rich_escape(str(latest))}[/bold bright_cyan]")
        if avail:
            tbl.add_row("Status", "[bold yellow]↑ Update available[/bold yellow]")
            tbl.add_row("Upgrade", f"[bold green]{rich_escape(cmd)}[/bold green]")
            border = "yellow"
            title = "[bold yellow]↑ invram-run Update Available[/bold yellow]"
        else:
            tbl.add_row("Status", "[bold green]✓ Up to date[/bold green]")
            border = "green"
            title = "[bold green]✓ invram-run Up to Date[/bold green]"
    else:
        tbl.add_row("Status", f"[bold yellow]! Unable to reach PyPI[/bold yellow] [dim]({rich_escape(str(err or 'offline'))})[/dim]")
        border = "yellow"
        title = "[bold cyan]invram-run Update Check[/bold cyan]"

    console.print(
        Panel(
            tbl,
            title=title,
            subtitle="[dim]Zero Telemetry · https://invram.ai[/dim]",
            subtitle_align="right",
            border_style=border,
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )


def render_update_notice_line(installed: str, latest: str, *, as_json: bool = False) -> None:
    """Render a single polite amber notice line during interactive `invram-run setup`."""
    if as_json:
        return
    if not _use_rich(as_json):
        print(
            f"  [update] invram-run v{latest} available (v{installed}) — run `invram-run update`",
            flush=True,
        )
        return
    console = get_console()
    console.print(
        f"  [bold yellow]↑ Update:[/bold yellow] invram-run [bold white]v{rich_escape(str(latest))}[/bold white] "
        f"[dim](v{rich_escape(str(installed))}) · run[/dim] [bold cyan]invram-run update[/bold cyan]",
        soft_wrap=True,
    )
