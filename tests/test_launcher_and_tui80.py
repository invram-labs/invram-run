# Copyright (C) 2026 InVRAM Labs / Christopher J. H. Christensen.
# Non-Converting Free Local / Commercial Binary License — Patent Pending (no Apache/MIT patent grant; see LICENSE).
"""Tests for 80-column TUI layout, Quick-Start/Customize wizard flow, Desktop Launcher, and `invram-run launch`."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import stat
import tempfile
from typing import Any, Dict, List
from unittest import mock

from invram_run import cli as run_cli
from invram_run import launcher as run_launcher
from invram_run import setup_wizard as sw
from invram_run import tui as run_tui


def _make_setup_args(**overrides: Any) -> argparse.Namespace:
    base: Dict[str, Any] = {
        "yes": False,
        "non_interactive": False,
        "engram": None,
        "engram_device": "cpu",
        "client": None,
        "repo": None,
        "model_dir": None,
        "model_name": run_cli.DEFAULT_MODEL_NAME,
        "loop_escape": "rollback",
        "park": "ram",
        "ram_budget": "auto",
        "max_seq_len": None,
        "host": "127.0.0.1",
        "port": 8088,
        "no_download": True,
        "launch": False,
        "no_launch": True,
        "desktop_icon": None,
        "json": False,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def test_80_column_header_rows_and_detail_cards_never_clip() -> None:
    """Verify every rendered line at COLUMNS=80 stays strictly <= 80 cols with zero mid-word badge clips."""
    header_lines = sw.format_compact_header_lines(
        version="0.2.19",
        subtitle="Setup Wizard",
        gpu_name="NVIDIA GeForce RTX 4060 Laptop GPU",
        vram_gb=8.0,
        host_ram_gb=32.0,
        disk_gb=145.2,
        width=80,
    )
    assert len(header_lines) == 5
    for ln in header_lines:
        assert len(ln) <= 80, f"Header line exceeded 80 cols ({len(ln)}): {ln!r}"

    for vram_gb in (8.0, 12.0, 96.0):
        rec_repo = run_cli.recommend_model_repo(vram_gb, 32.0)
        items = sw.build_model_selector_items(run_cli.MODEL_CATALOG, vram_gb=vram_gb, rec_repo=rec_repo)
        assert len(items) == len(run_cli.MODEL_CATALOG)

        for idx in range(len(items)):
            snap = sw.render_model_picker_snapshot(items, selected_idx=idx, width=80)
            joined = "\n".join(snap)
            for ln in snap:
                assert len(ln) <= 80, f"Picker line exceeded 80 cols ({len(ln)}): {ln!r}"
            # Verify no broken half-words from legacy questionary clipping
            for bad_frag in ("[RECOMMEND", "[Need", "AgentSmoke-5", "Image/Video sid"):
                assert bad_frag not in joined, f"Clipped fragment detected: {bad_frag!r}"

            row_sel = sw.format_model_row_line(items[idx], selected=True, width=80)
            assert len(row_sel) <= 74, f"Model row exceeded 74 chars ({len(row_sel)}): {row_sel!r}"

        # Incompatible models must be dimmed on 8 GB GPUs
        if vram_gb == 8.0:
            by_id = {it["id"]: it for it in items}
            assert by_id["qwen4-8gb"]["is_recommended"] is True
            assert by_id["qwen4-8gb"]["dim"] is False
            assert by_id["qwen4-12gb"]["dim"] is True
            assert by_id["qwen4-12gb"]["badge"] == "Needs 12 GB"
            assert by_id["deepseek-v4.1"]["dim"] is True
            assert by_id["deepseek-v4.1"]["badge"] == "Needs 96 GB"

    qs_card = sw.format_quickstart_summary_card(
        model_short="Qwen4-35B-A3B (8 GB)",
        engram_summary="Self-contained single file (0 MB extra RAM)",
        port=8088,
        width=80,
    )
    for ln in qs_card:
        assert len(ln) <= 80, f"Quick-Start line exceeded 80 cols ({len(ln)}): {ln!r}"


def test_quickstart_and_customize_wizard_flows_plain_english() -> None:
    """Verify 1-keypress Quick Start AND plain-English Customize prompts (zero raw CLI flags)."""
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        prof_path = tmp / "profile.json"
        launcher_calls: List[int] = []

        def _fake_launcher() -> Dict[str, Any]:
            launcher_calls.append(1)
            return {"ok": True, "platform": "linux", "desktop_entry": str(tmp / "InVRAM.desktop"), "created": []}

        # 1) Quick Start: pick default model ("") + 1 Enter ("") -> finishes immediately!
        prompts_qs: List[str] = []
        answers_qs = iter(["", ""])

        def _in_qs(p: str) -> str:
            prompts_qs.append(p)
            return next(answers_qs)

        rc, summary_qs = run_cli.run_setup_wizard(
            _make_setup_args(desktop_icon=True),
            input_fn=_in_qs,
            doctor_fn=lambda: {"host_ram_gb": 32.0, "vram_gb": 8.0, "gpus": [{"name": "RTX 4060 8GB"}]},
            launcher_fn=_fake_launcher,
            profile_path=prof_path,
        )
        assert rc == 0
        assert summary_qs["setup_mode"] == "quick"
        assert len(prompts_qs) == 2
        assert summary_qs["config"]["repo"] == run_cli.QWEN4_8GB_HF_REPO
        assert summary_qs["config"]["loop_escape"] == "rollback"
        assert summary_qs["config"]["park"] == "ram"
        assert summary_qs["config"]["port"] == 8088
        assert summary_qs["config"]["desktop_icon"] is True
        assert len(launcher_calls) == 1
        assert prof_path.is_file()

        # 2) Customize flow: pick model 1, choose "2" (Customize), disable loop guard ("n"),
        #    keep GPU park ("y"), port 9099, desktop icon ("n"), client "2" (hermes)
        prompts_cust: List[str] = []
        answers_cust = iter(["1", "2", "n", "y", "9099", "n", "2"])

        def _in_cust(p: str) -> str:
            prompts_cust.append(p)
            return next(answers_cust)

        rc2, summary_cust = run_cli.run_setup_wizard(
            _make_setup_args(desktop_icon=None),
            input_fn=_in_cust,
            doctor_fn=lambda: {"host_ram_gb": 32.0, "vram_gb": 8.0, "gpus": [{"name": "RTX 4060 8GB"}]},
            launcher_fn=_fake_launcher,
            profile_path=prof_path,
        )
        assert rc2 == 0
        assert summary_cust["setup_mode"] == "customize"
        assert summary_cust["config"]["loop_escape"] == "off"
        assert summary_cust["config"]["park"] == "ram"
        assert summary_cust["config"]["port"] == 9099
        assert summary_cust["config"]["desktop_icon"] is False
        assert summary_cust["config"]["client"] == "hermes"
        # Ensure launcher was NOT called again when user answered "n"
        assert len(launcher_calls) == 1

        # Verify plain-English prompts: NO raw CLI flags (--loop-escape / --park) and explicit Recommended/default hints
        joined_prompts = "\n".join(prompts_cust)
        assert "--loop-escape" not in joined_prompts
        assert "--park" not in joined_prompts
        assert "(Recommended: Yes)" in joined_prompts
        assert "(default: 8088)" in joined_prompts


def test_desktop_launcher_sandbox_linux_windows_macos() -> None:
    """Verify Linux, Windows, and macOS Desktop Icon generation strictly inside a sandboxed temp dir."""
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)

        # Linux sandbox
        linux_home = root / "linux_home"
        gio_cmds: List[List[str]] = []

        def _fake_gio(cmd: List[str], **_kw: Any) -> Any:
            gio_cmds.append(list(cmd))
            return mock.MagicMock(returncode=0)

        with mock.patch.object(run_launcher.shutil, "which", side_effect=lambda name: "/usr/bin/gio" if name == "gio" else None):
            res_lin = run_launcher.install_desktop_launcher(
                home_dir=linux_home,
                platform_name="linux",
                executable="/opt/venv/bin/invram-run",
                run_gio=True,
                subprocess_run=_fake_gio,
            )
        assert res_lin["ok"] is True
        icon_f = linux_home / ".local" / "share" / "icons" / "hicolor" / "scalable" / "apps" / "invram-run.svg"
        app_f = linux_home / ".local" / "share" / "applications" / "invram-run.desktop"
        desk_f = linux_home / "Desktop" / "InVRAM.desktop"
        assert icon_f.is_file() and "<svg" in icon_f.read_text(encoding="utf-8")
        assert app_f.is_file() and desk_f.is_file()
        assert bool(desk_f.stat().st_mode & stat.S_IXUSR)
        desk_txt = desk_f.read_text(encoding="utf-8")
        assert "Exec=/opt/venv/bin/invram-run launch" in desk_txt
        assert f"Icon={icon_f}" in desk_txt
        assert any("metadata::trusted" in c for c in gio_cmds)

        # Windows sandbox (.bat fallback when PowerShell unavailable)
        win_home = root / "win_home"
        with mock.patch.object(run_launcher.shutil, "which", return_value=None):
            res_win = run_launcher.install_desktop_launcher(
                home_dir=win_home,
                platform_name="win32",
                executable=r"C:\venv\Scripts\invram-run.exe",
            )
        assert res_win["ok"] is True
        win_desk = win_home / "Desktop" / "InVRAM.bat"
        win_start = win_home / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "InVRAM.bat"
        assert win_desk.is_file() and win_start.is_file()
        assert '"C:\\venv\\Scripts\\invram-run.exe" launch' in win_desk.read_text(encoding="utf-8")

        # macOS sandbox
        mac_home = root / "mac_home"
        res_mac = run_launcher.install_desktop_launcher(
            home_dir=mac_home,
            platform_name="darwin",
            executable="/Users/dev/venv/bin/invram-run",
        )
        assert res_mac["ok"] is True
        plist_f = mac_home / "Applications" / "InVRAM.app" / "Contents" / "Info.plist"
        mac_bin = mac_home / "Applications" / "InVRAM.app" / "Contents" / "MacOS" / "InVRAM"
        assert plist_f.is_file() and "<string>InVRAM</string>" in plist_f.read_text(encoding="utf-8")
        assert mac_bin.is_file() and bool(mac_bin.stat().st_mode & stat.S_IXUSR)
        assert "launch" in mac_bin.read_text(encoding="utf-8")


def test_invram_launch_already_running_vs_cold_start_and_missing_profile() -> None:
    """Verify `invram-run launch` opens browser when healthy, starts `serve --open` when cold, and handles missing profile."""
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        missing_prof = tmp / "nonexistent.json"
        rc_miss = run_launcher.run_launch_command(profile_path=missing_prof)
        assert rc_miss == 1

        prof = tmp / "profile.json"
        prof.write_text(
            json.dumps(
                {
                    "repo": run_cli.QWEN4_8GB_HF_REPO,
                    "model_dir": str(tmp / "models" / "qwen4-8gb"),
                    "model_name": "invram-g8d-local",
                    "is_deepseek_v4": False,
                    "max_seq_len": 8192,
                    "engram": "none",
                    "engram_device": "cpu",
                    "loop_escape": "rollback",
                    "park": "ram",
                    "ram_budget": "auto",
                    "host": "127.0.0.1",
                    "port": 8099,
                }
            ),
            encoding="utf-8",
        )

        # Case A: server is already healthy -> opens browser immediately, does NOT invoke serve
        opened_urls: List[str] = []
        dispatched: List[List[str]] = []
        rc_warm = run_launcher.run_launch_command(
            profile_path=prof,
            health_fn=lambda h, p: h == "127.0.0.1" and p == 8099,
            open_browser_fn=lambda u: opened_urls.append(u),
            serve_dispatch_fn=lambda argv: (dispatched.append(list(argv)) or 0),
        )
        assert rc_warm == 0
        assert opened_urls == ["http://127.0.0.1:8099/"]
        assert dispatched == []

        # Case B: server is NOT running -> starts `invram-run serve` with saved config + `--open`
        rc_cold = run_launcher.run_launch_command(
            profile_path=prof,
            health_fn=lambda _h, _p: False,
            open_browser_fn=lambda u: opened_urls.append(u),
            serve_dispatch_fn=lambda argv: (dispatched.append(list(argv)) or 0),
        )
        assert rc_cold == 0
        assert len(dispatched) == 1
        argv = dispatched[0]
        assert argv[0] == "serve"
        assert "--model" in argv and str(tmp / "models" / "qwen4-8gb") in argv
        assert "--port" in argv and "8099" in argv
        assert "--loop-escape" in argv and "rollback" in argv
        assert "--park" in argv and "ram" in argv
        assert "--open" in argv


def test_svg_icon_is_self_contained_zero_cdn() -> None:
    svg = run_launcher.get_icon_svg_text()
    assert "<svg" in svg and "</svg>" in svg
    stripped = svg.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert "http://" not in stripped and "https://" not in stripped
    assert "<script" not in svg.lower()


def test_tui_polish_step_dots_gpu_fit_badge_c_hotkey_and_boot_spinner() -> None:
    """Verify v0.2.20 TUI polish: step dots, [Fits your 4060] badge, direct [c] hotkey, and Rich boot spinner."""
    # 1) Step dots across Steps 1..5 strictly <= 80 cols
    s1 = sw.format_step_indicator(1, 5, "Choose a Local Model", width=80)
    s2 = sw.format_step_indicator(2, 5, "Quick Start or Customize", width=80)
    s5 = sw.format_step_indicator(5, 5, "Ready to Launch", width=80)
    assert s1.startswith("● ○ ○ ○ ○  Step 1/5")
    assert s2.startswith("● ● ○ ○ ○  Step 2/5")
    assert s5.startswith("● ● ● ● ●  Step 5/5")
    for s in (s1, s2, s5):
        assert len(s) <= 80

    # 2) [Fits your 4060] GPU-name badge + 80-col row discipline
    assert sw._short_gpu_chip_label("NVIDIA GeForce RTX 4060 Laptop GPU") == "4060"
    assert sw._short_gpu_chip_label("NVIDIA RTX PRO 6000 Blackwell") == "PRO 6000"
    assert sw._short_gpu_chip_label("Tesla V100-PCIE-32GB") == "V100"
    assert sw._short_gpu_chip_label("No CUDA GPU detected") == ""

    rec_repo = run_cli.recommend_model_repo(8.0, 32.0)
    items_4060 = sw.build_model_selector_items(
        run_cli.MODEL_CATALOG,
        vram_gb=8.0,
        rec_repo=rec_repo,
        gpu_name="NVIDIA GeForce RTX 4060 Laptop GPU",
    )
    by_id = {it["id"]: it for it in items_4060}
    assert "[Fits your 4060]" in by_id["qwen4-8gb"]["badge"]
    assert by_id["qwen4-12gb"]["badge"] == "Needs 12 GB"
    for idx in range(len(items_4060)):
        row = sw.format_model_row_line(items_4060[idx], selected=(idx == 0), width=80)
        assert len(row) <= 74, f"4060 row exceeded 74 chars ({len(row)}): {row!r}"
    snap = sw.render_model_picker_snapshot(items_4060, selected_idx=0, width=80)
    assert snap[0].startswith("● ○ ○ ○ ○")
    assert any("[Fits your 4060]" in ln for ln in snap)
    for ln in snap:
        assert len(ln) <= 80, f"4060 snapshot line exceeded 80 cols ({len(ln)}): {ln!r}"

    # 3) Direct [c] Quick-Start hotkey (interactive keybindings AND non-TTY fallback)
    if sw.HAS_PROMPT_TOOLKIT:
        state = {"idx": 0}
        opts = [("quick", "Quick Start", "★ Recommended"), ("customize", "[c] Customize settings", "")]
        kb = sw.build_quickstart_key_bindings(state, opts)
        c_bindings = kb.get_bindings_for_keys(("c",))
        assert c_bindings, "Expected direct 'c' hotkey binding in Quick-Start key bindings"
        exited: List[Any] = []
        fake_event = mock.MagicMock()
        fake_event.app.exit.side_effect = lambda result=None, exception=None: exited.append(result)
        c_bindings[0].handler(fake_event)
        assert exited == ["customize"]

    mode_c = sw.prompt_quickstart_or_customize(
        model_short="Qwen4-35B-A3B (8 GB)",
        engram_summary="Self-contained single file",
        input_fn=lambda _p: "c",
        as_json=True,
    )
    assert mode_c == "customize"

    # 4) Rich boot spinner: uses console.status in Rich TTY, plain fallback otherwise, silent in JSON
    ran = []
    fake_console = mock.MagicMock()
    fake_status_cm = mock.MagicMock()
    fake_console.status.return_value = fake_status_cm
    with mock.patch.object(run_tui, "_use_rich", return_value=True), \
         mock.patch.object(run_tui, "_is_tty", return_value=True), \
         mock.patch.object(run_tui, "get_console", return_value=fake_console):
        with run_tui.boot_spinner("Loading test model..."):
            ran.append("tty")
    assert ran == ["tty"]
    fake_console.status.assert_called_once()
    assert fake_console.status.call_args.kwargs.get("spinner") == "dots"

    with run_tui.boot_spinner("Loading silent...", as_json=True):
        ran.append("json")
    assert ran == ["tty", "json"]


def test_universal_engram_size_and_storage_switch_setup_serve_and_launcher() -> None:
    """Verify Universal Engram Size + Storage cards (<= 80 cols), serve prompt (non-DeepSeek), & launcher persistence."""
    # 1) 80-col TUI card widths for both Size and Storage
    q12_opts = run_cli.build_engram_size_options(spec=run_cli.get_catalog_spec("qwen4-12gb"), detected_sizes=["compact"])
    assert [o["id"] for o in q12_opts] == ["none", "full", "compact"]
    for ln in sw.format_engram_options_card("Engram Knowledge Pack Size (0 MiB GPU VRAM)", q12_opts, selected_idx=1, recommended_id="full", width=80):
        assert len(ln) <= 80, f"Engram size card exceeded 80 cols ({len(ln)}): {ln!r}"
    for ln in sw.format_engram_options_card("Engram Storage Mode (0 MiB GPU VRAM)", run_cli.ENGRAM_STORAGE_SPECS, selected_idx=0, recommended_id="ram", width=80):
        assert len(ln) <= 80, f"Engram storage card exceeded 80 cols ({len(ln)}): {ln!r}"

    # 2) Setup Customize picks Full + NVMe mmap -> persisted into profile.json & reconstructed by launcher.py
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        prof_path = tmp / "profile.json"
        # Model 2 (qwen4-12gb), 'c' (Customize), Engram Size '2' (Full), Engram Storage '2' (NVMe),
        # loop 'y', park 'y', port '8088', desktop_icon 'n', client '1'
        answers = iter(["2", "c", "2", "2", "y", "y", "8088", "n", "1"])
        rc, summary = run_cli.run_setup_wizard(
            _make_setup_args(desktop_icon=None),
            input_fn=lambda _p: next(answers),
            doctor_fn=lambda: {"host_ram_gb": 32.0, "vram_gb": 12.0, "gpus": [{"name": "RTX 3060 12GB"}]},
            profile_path=prof_path,
        )
        assert rc == 0
        assert summary["config"]["engram_size"] == "full"
        assert summary["config"]["engram"] == "nvme"
        assert summary["config"]["engram_storage"] == "nvme"
        assert "--engram nvme --engram-size full" in summary["serve_command"]

        saved = json.loads(prof_path.read_text(encoding="utf-8"))
        assert saved["engram"] == "nvme"
        assert saved["engram_size"] == "full"
        argv = run_launcher.build_serve_argv_from_profile(saved, open_browser=True)
        assert "--engram" in argv and argv[argv.index("--engram") + 1] == "nvme"
        assert "--engram-size" in argv and argv[argv.index("--engram-size") + 1] == "full"

        # Legacy pre-v0.2.20 profile with engram="full" still normalizes cleanly to --engram ram --engram-size full
        legacy_argv = run_launcher.build_serve_argv_from_profile(
            {"model_dir": str(tmp / "q12"), "engram": "full"},
            open_browser=False,
        )
        assert legacy_argv[legacy_argv.index("--engram") + 1] == "ram"
        assert legacy_argv[legacy_argv.index("--engram-size") + 1] == "full"

        # 3) Universal `serve` prompt works on NON-DeepSeek packs (e.g. Qwen4-27B Coding Engram dir!)
        coding_pack = tmp / "qwen4_27b_coding"
        coding_pack.mkdir()
        (coding_pack / "engram_coding_1.9g.bin").write_bytes(b"ENG")
        (coding_pack / "engram_coding_1.9g_meta.json").write_text("{}", encoding="utf-8")
        serve_answers = iter(["2", "2"])  # Size=2 (compact), Storage=2 (nvme)
        st, sz = run_cli.resolve_serve_engram_options(
            str(coding_pack),
            raw_engram="auto",
            raw_engram_size="auto",
            interactive=True,
            input_fn=lambda _p: next(serve_answers),
            host_ram_gb=32.0,
        )
        assert (st, sz) == ("nvme", "compact")

        # Selecting Size=1 (None) skips the Storage prompt cleanly
        serve_none = iter(["1"])
        st2, sz2 = run_cli.resolve_serve_engram_options(
            str(coding_pack),
            raw_engram="auto",
            raw_engram_size="auto",
            interactive=True,
            input_fn=lambda _p: next(serve_none),
            host_ram_gb=32.0,
        )
        assert (st2, sz2) == ("none", "none")


def main() -> None:
    test_80_column_header_rows_and_detail_cards_never_clip()
    test_quickstart_and_customize_wizard_flows_plain_english()
    test_desktop_launcher_sandbox_linux_windows_macos()
    test_invram_launch_already_running_vs_cold_start_and_missing_profile()
    test_svg_icon_is_self_contained_zero_cdn()
    test_tui_polish_step_dots_gpu_fit_badge_c_hotkey_and_boot_spinner()
    test_universal_engram_size_and_storage_switch_setup_serve_and_launcher()
    print("ALL 7 LAUNCHER AND 80-COL TUI TESTS PASSED!")


if __name__ == "__main__":
    main()
