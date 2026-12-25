# Copyright (C) 2026 InVRAM Labs / Christopher J. H. Christensen.
# Non-Converting Free Local / Commercial Binary License — Patent Pending (no Apache/MIT patent grant; see LICENSE).
"""Cross-platform Desktop Icon / App Launcher installer and `invram-run launch` runner."""
from __future__ import annotations

import json
import os
import pathlib
import shlex
import shutil
import stat
import subprocess
import sys
import urllib.request
import webbrowser
from typing import Any, Callable, Dict, List, Optional, Sequence

PROFILE_RELATIVE_PATH = pathlib.Path(".config") / "invram-run" / "profile.json"

FALLBACK_ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256" role="img" aria-label="InVRAM Labs Local AI Launcher">
  <defs>
    <linearGradient id="invramBg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#070C15"/>
      <stop offset="100%" stop-color="#0F1C2E"/>
    </linearGradient>
    <linearGradient id="invramAccent" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#00E5FF"/>
      <stop offset="100%" stop-color="#10B981"/>
    </linearGradient>
  </defs>
  <rect x="8" y="8" width="240" height="240" rx="52" fill="url(#invramBg)" stroke="#1E293B" stroke-width="6"/>
  <rect x="34" y="34" width="188" height="188" rx="34" fill="none" stroke="url(#invramAccent)" stroke-width="4" stroke-opacity="0.35"/>
  <rect x="60" y="68" width="26" height="120" rx="8" fill="url(#invramAccent)"/>
  <path d="M108 68 L136 68 L156 144 L176 68 L202 68 L168 188 L142 188 Z" fill="#F8FAFC"/>
  <rect x="60" y="198" width="142" height="10" rx="5" fill="url(#invramAccent)" fill-opacity="0.85"/>
</svg>
"""


def get_icon_svg_text() -> str:
    """Read bundled SVG icon asset, falling back to inline vector markup if unpackaged."""
    asset = pathlib.Path(__file__).resolve().parent / "assets" / "invram-icon.svg"
    try:
        if asset.is_file():
            return asset.read_text(encoding="utf-8")
    except Exception:
        pass
    return FALLBACK_ICON_SVG


def get_profile_path(home_dir: Optional[pathlib.Path] = None) -> pathlib.Path:
    base = pathlib.Path(home_dir).expanduser().resolve() if home_dir is not None else pathlib.Path.home().resolve()
    return base / PROFILE_RELATIVE_PATH


def load_saved_profile(profile_path: Optional[pathlib.Path] = None) -> Optional[Dict[str, Any]]:
    path = pathlib.Path(profile_path).expanduser().resolve() if profile_path is not None else get_profile_path()
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def resolve_invram_executable(platform_name: Optional[str] = None) -> str:
    """Resolve the active virtual environment's `invram-run` binary path cleanly."""
    plat = (platform_name or sys.platform).lower()
    is_win = plat.startswith("win")
    exe_name = "invram-run.exe" if is_win else "invram-run"

    py_dir = pathlib.Path(sys.executable).resolve().parent
    candidate = py_dir / exe_name
    if candidate.is_file():
        return str(candidate)

    found = shutil.which(exe_name) or shutil.which("invram-run")
    if found:
        return str(pathlib.Path(found).resolve())

    return str(candidate)


def _chmod_executable(path: pathlib.Path) -> None:
    try:
        mode = path.stat().st_mode
        path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except Exception:
        pass


def _install_linux_launcher(
    *,
    home: pathlib.Path,
    executable: str,
    run_gio: bool,
    subprocess_run: Callable[..., Any],
) -> Dict[str, Any]:
    created: List[str] = []
    warnings: List[str] = []

    icon_path = home / ".local" / "share" / "icons" / "hicolor" / "scalable" / "apps" / "invram-run.svg"
    icon_path.parent.mkdir(parents=True, exist_ok=True)
    icon_path.write_text(get_icon_svg_text(), encoding="utf-8")
    created.append(str(icon_path))

    exec_quoted = shlex.quote(executable) if " " in executable else executable
    desktop_body = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Version=1.0\n"
        "Name=InVRAM\n"
        "GenericName=Local Single-GPU AI Runner\n"
        "Comment=Launch your local InVRAM AI model and offline Web Dashboard\n"
        f"Exec={exec_quoted} launch\n"
        f"Icon={icon_path}\n"
        "Terminal=true\n"
        "Categories=Development;Utility;Science;\n"
        "StartupNotify=true\n"
    )

    app_desktop = home / ".local" / "share" / "applications" / "invram-run.desktop"
    app_desktop.parent.mkdir(parents=True, exist_ok=True)
    app_desktop.write_text(desktop_body, encoding="utf-8")
    _chmod_executable(app_desktop)
    created.append(str(app_desktop))

    desktop_dir = home / "Desktop"
    desktop_dir.mkdir(parents=True, exist_ok=True)
    desk_file = desktop_dir / "InVRAM.desktop"
    desk_file.write_text(desktop_body, encoding="utf-8")
    _chmod_executable(desk_file)
    created.append(str(desk_file))

    if run_gio and shutil.which("gio"):
        for target in (desk_file, app_desktop):
            try:
                subprocess_run(
                    ["gio", "set", str(target), "metadata::trusted", "true"],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception as exc:
                warnings.append(f"gio metadata::trusted skipped for {target.name}: {exc}")

    return {
        "ok": True,
        "platform": "linux",
        "icon": str(icon_path),
        "created": created,
        "desktop_entry": str(desk_file),
        "app_entry": str(app_desktop),
        "warnings": warnings,
    }


def _ps_escape(val: str) -> str:
    return val.replace("'", "''")


def _install_windows_launcher(
    *,
    home: pathlib.Path,
    executable: str,
    subprocess_run: Callable[..., Any],
) -> Dict[str, Any]:
    created: List[str] = []
    warnings: List[str] = []

    desktop_dir = home / "Desktop"
    start_menu_dir = home / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs"
    desktop_dir.mkdir(parents=True, exist_ok=True)
    start_menu_dir.mkdir(parents=True, exist_ok=True)

    lnk_targets = [desktop_dir / "InVRAM.lnk", start_menu_dir / "InVRAM.lnk"]
    ps_bin = shutil.which("powershell") or shutil.which("pwsh")
    lnk_ok = False

    if ps_bin:
        ps_lines = ["$ws = New-Object -ComObject WScript.Shell"]
        for lnk in lnk_targets:
            ps_lines.append(f"$s = $ws.CreateShortcut('{_ps_escape(str(lnk))}')")
            ps_lines.append(f"$s.TargetPath = '{_ps_escape(executable)}'")
            ps_lines.append("$s.Arguments = 'launch'")
            ps_lines.append("$s.Description = 'Launch InVRAM Local AI Dashboard'")
            ps_lines.append("$s.Save()")
        try:
            proc = subprocess_run(
                [ps_bin, "-NoProfile", "-NonInteractive", "-Command", "; ".join(ps_lines)],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if getattr(proc, "returncode", 1) == 0 and all(p.is_file() for p in lnk_targets):
                created.extend(str(p) for p in lnk_targets)
                lnk_ok = True
        except Exception as exc:
            warnings.append(f"PowerShell shortcut creation failed ({exc}); using .bat fallback")

    if not lnk_ok:
        bat_body = f'@echo off\r\n"{executable}" launch\r\n'
        for folder in (desktop_dir, start_menu_dir):
            bat_path = folder / "InVRAM.bat"
            bat_path.write_text(bat_body, encoding="utf-8")
            created.append(str(bat_path))

    return {
        "ok": True,
        "platform": "windows",
        "icon": None,
        "created": created,
        "desktop_entry": created[0] if created else None,
        "warnings": warnings,
    }


def _install_macos_launcher(
    *,
    home: pathlib.Path,
    executable: str,
) -> Dict[str, Any]:
    created: List[str] = []
    app_root = home / "Applications" / "InVRAM.app" / "Contents"
    macos_dir = app_root / "MacOS"
    resources_dir = app_root / "Resources"
    macos_dir.mkdir(parents=True, exist_ok=True)
    resources_dir.mkdir(parents=True, exist_ok=True)

    icon_path = resources_dir / "invram-icon.svg"
    icon_path.write_text(get_icon_svg_text(), encoding="utf-8")
    created.append(str(icon_path))

    plist_path = app_root / "Info.plist"
    plist_body = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0">\n'
        "<dict>\n"
        "  <key>CFBundleName</key>\n"
        "  <string>InVRAM</string>\n"
        "  <key>CFBundleDisplayName</key>\n"
        "  <string>InVRAM</string>\n"
        "  <key>CFBundleIdentifier</key>\n"
        "  <string>ai.invram.launcher</string>\n"
        "  <key>CFBundleVersion</key>\n"
        "  <string>1.0</string>\n"
        "  <key>CFBundlePackageType</key>\n"
        "  <string>APPL</string>\n"
        "  <key>CFBundleExecutable</key>\n"
        "  <string>InVRAM</string>\n"
        "</dict>\n"
        "</plist>\n"
    )
    plist_path.write_text(plist_body, encoding="utf-8")
    created.append(str(plist_path))

    exec_bin = macos_dir / "InVRAM"
    script_body = (
        "#!/usr/bin/env bash\n"
        "set -e\n"
        f"exec {shlex.quote(executable)} launch\n"
    )
    exec_bin.write_text(script_body, encoding="utf-8")
    _chmod_executable(exec_bin)
    created.append(str(exec_bin))

    return {
        "ok": True,
        "platform": "macos",
        "icon": str(icon_path),
        "created": created,
        "desktop_entry": str(home / "Applications" / "InVRAM.app"),
        "warnings": [],
    }


def install_desktop_launcher(
    *,
    home_dir: Optional[pathlib.Path] = None,
    platform_name: Optional[str] = None,
    executable: Optional[str] = None,
    run_gio: bool = True,
    subprocess_run: Callable[..., Any] = subprocess.run,
) -> Dict[str, Any]:
    """Install an OS-native Desktop Icon / App Launcher that invokes `invram-run launch`."""
    home = pathlib.Path(home_dir).expanduser().resolve() if home_dir is not None else pathlib.Path.home().resolve()
    plat = (platform_name or sys.platform).lower()
    exe = executable or resolve_invram_executable(plat)

    try:
        if plat.startswith("linux"):
            return _install_linux_launcher(home=home, executable=exe, run_gio=run_gio, subprocess_run=subprocess_run)
        if plat.startswith("win"):
            return _install_windows_launcher(home=home, executable=exe, subprocess_run=subprocess_run)
        if plat == "darwin":
            return _install_macos_launcher(home=home, executable=exe)
        return {
            "ok": False,
            "platform": plat,
            "icon": None,
            "created": [],
            "desktop_entry": None,
            "warnings": [f"Desktop launcher is not supported on platform {plat!r}"],
        }
    except Exception as exc:
        return {
            "ok": False,
            "platform": plat,
            "icon": None,
            "created": [],
            "desktop_entry": None,
            "warnings": [f"Desktop launcher install failed: {exc}"],
        }


def _connect_host(host: str) -> str:
    h = str(host or "127.0.0.1").strip()
    if h in ("0.0.0.0", "::", ""):
        return "127.0.0.1"
    return h


def is_server_healthy(host: str, port: int, *, timeout: float = 1.5) -> bool:
    """Return True if an `invram-run` server is already responding healthy on host:port."""
    url = f"http://{_connect_host(host)}:{int(port)}/health"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            return int(getattr(resp, "status", 0)) == 200
    except Exception:
        return False


def build_serve_argv_from_profile(cfg: Dict[str, Any], *, open_browser: bool = True) -> List[str]:
    """Reconstruct `invram-run serve` CLI argv from a saved `~/.config/invram-run/profile.json`."""
    model_dir = str(cfg.get("model_dir") or "").strip()
    if not model_dir:
        raise ValueError("Saved profile is missing 'model_dir'.")

    is_dsv4 = bool(cfg.get("is_deepseek_v4", False))
    raw_engram = str(cfg.get("engram") or ("ram" if is_dsv4 else "none")).strip().lower()
    raw_size = str(cfg.get("engram_size") or "").strip().lower()

    # Backwards compatibility with pre-v0.2.20 profiles storing engram="full" without engram_size
    if raw_engram == "full":
        engram_storage = "ram"
        engram_size = raw_size or "full"
    elif raw_engram == "compact":
        engram_storage = "ram"
        engram_size = raw_size or "compact"
    elif raw_engram in ("none", "off") or raw_size in ("none", "off"):
        engram_storage = "none"
        engram_size = "none"
    else:
        engram_storage = raw_engram
        engram_size = raw_size or ("full" if engram_storage in ("ram", "nvme") else "none")

    engram_device = str(cfg.get("engram_device") or "cpu")
    loop_escape = str(cfg.get("loop_escape") or "rollback")
    park_mode = str(cfg.get("park") or "ram")
    ram_budget = str(cfg.get("ram_budget") or "auto")
    host = str(cfg.get("host") or "127.0.0.1")
    port = int(cfg.get("port") or 8088)
    model_name = str(cfg.get("model_name") or "invram-g8d-local")
    max_seq_len = cfg.get("max_seq_len")

    argv: List[str] = [
        "serve",
        "--model",
        model_dir,
        "--model-name",
        model_name,
        "--engram",
        engram_storage,
        "--engram-size",
        engram_size,
    ]
    if not is_dsv4:
        if engram_device != "cpu":
            argv.extend(["--engram-device", engram_device])
        argv.extend(
            [
                "--loop-escape",
                loop_escape,
                "--park",
                park_mode,
                "--ram-budget",
                ram_budget,
            ]
        )
    if max_seq_len is not None:
        argv.extend(["--max-seq-len", str(int(max_seq_len))])
    argv.extend(["--host", host, "--port", str(port)])
    if open_browser:
        argv.append("--open")
    return argv


def run_launch_command(
    *,
    profile_path: Optional[pathlib.Path] = None,
    no_open: bool = False,
    host_override: Optional[str] = None,
    port_override: Optional[int] = None,
    health_fn: Callable[[str, int], bool] = is_server_healthy,
    open_browser_fn: Callable[[str], Any] = webbrowser.open,
    serve_dispatch_fn: Optional[Callable[[Sequence[str]], int]] = None,
) -> int:
    """
    One-click launcher for `invram-run launch`:
    - Reads saved `~/.config/invram-run/profile.json`.
    - If server is already healthy on saved port, opens the Web Dashboard immediately.
    - Otherwise launches `invram-run serve` with saved config and opens the dashboard once ready.
    """
    cfg = load_saved_profile(profile_path=profile_path)
    if not cfg or not cfg.get("model_dir"):
        p_disp = str(profile_path or get_profile_path())
        print(
            f"[invram-run] No saved setup profile found at {p_disp}.\n"
            "  Run `invram-run setup` first to pick a model and save your configuration.",
            flush=True,
        )
        return 1

    eff_cfg = dict(cfg)
    if host_override:
        eff_cfg["host"] = str(host_override)
    if port_override is not None:
        eff_cfg["port"] = int(port_override)

    host = str(eff_cfg.get("host") or "127.0.0.1")
    port = int(eff_cfg.get("port") or 8088)
    dash_url = f"http://{_connect_host(host)}:{port}/"

    if health_fn(host, port):
        print(f"[invram-run] Server is already running at {dash_url}", flush=True)
        if not no_open:
            print(f"[invram-run] Opening Web Dashboard: {dash_url}", flush=True)
            try:
                open_browser_fn(dash_url)
            except Exception:
                pass
        return 0

    serve_argv = build_serve_argv_from_profile(eff_cfg, open_browser=not no_open)
    print(f"[invram-run] Starting saved model ({eff_cfg.get('repo') or eff_cfg.get('model_dir')}) on {dash_url} ...", flush=True)
    if serve_dispatch_fn is None:
        from invram_run.cli import cli_main

        return int(cli_main(list(serve_argv)))
    return int(serve_dispatch_fn(serve_argv))
