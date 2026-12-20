# Copyright (C) 2026 InVRAM Labs / Christopher J. H. Christensen.
# Non-Converting Free Local / Commercial Binary License — Patent Pending (no Apache/MIT patent grant; see LICENSE).
"""Zero-dependency, 100% offline local Web Dashboard for `invram-run serve` (`GET /`).

Strictly self-contained HTML/CSS/JS — zero external CDNs, zero Google Fonts,
zero external scripts or stylesheets, and zero outbound telemetry.
"""
from __future__ import annotations

import html as _html
import json as _json


_DASHBOARD_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>InVRAM Labs — Local Dashboard · __MODEL_HTML__</title>
  <style>
    :root {
      --bg: #06090F;
      --bg-elev: #090E17;
      --surface: #0C121D;
      --surface-2: #111A29;
      --surface-3: #172337;
      --border: #1E293B;
      --border-hi: #334155;
      --text: #F8FAFC;
      --text-2: #CBD5E1;
      --muted: #94A3B8;
      --subtle: #64748B;
      --emerald: #10B981;
      --emerald-hi: #34D399;
      --emerald-dim: rgba(16, 185, 129, 0.14);
      --cyan: #38BDF8;
      --cyan-dim: rgba(56, 189, 248, 0.13);
      --amber: #F59E0B;
      --amber-hi: #FCD34D;
      --amber-dim: rgba(245, 158, 11, 0.14);
      --rose: #F43F5E;
      --rose-dim: rgba(244, 63, 94, 0.14);
      --violet: #A78BFA;
      --mono: ui-monospace, 'SFMono-Regular', 'JetBrains Mono', 'DejaVu Sans Mono', Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
      --radius: 14px;
      --radius-sm: 9px;
    }

    * { box-sizing: border-box; }
    html, body { height: 100%; margin: 0; padding: 0; }
    body {
      background:
        radial-gradient(900px 440px at 10% -6%, rgba(16, 185, 129, 0.11), transparent 62%),
        radial-gradient(840px 400px at 90% -8%, rgba(56, 189, 248, 0.10), transparent 62%),
        var(--bg);
      color: var(--text);
      font-family: var(--sans);
      font-size: 14px;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
      display: flex;
      flex-direction: column;
      min-height: 100vh;
    }
    a { color: var(--cyan); text-decoration: none; }
    a:hover { text-decoration: underline; }
    code, pre { font-family: var(--mono); }
    button { font-family: inherit; }

    /* Top Navigation & Status Bar */
    .topbar {
      position: sticky;
      top: 0;
      z-index: 40;
      background: rgba(6, 9, 15, 0.88);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      border-bottom: 1px solid var(--border);
    }
    .topbar-inner {
      max-width: 1440px;
      margin: 0 auto;
      padding: 10px 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      flex-wrap: wrap;
    }
    .brand-group {
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
    }
    .brand {
      display: inline-flex;
      align-items: center;
      gap: 9px;
      font-weight: 800;
      letter-spacing: 0.08em;
      font-size: 0.86rem;
      color: var(--text);
      white-space: nowrap;
    }
    .brand-dot {
      width: 9px;
      height: 9px;
      border-radius: 3px;
      background: var(--emerald);
      box-shadow: 0 0 12px rgba(16, 185, 129, 0.85);
      flex-shrink: 0;
    }
    .sep {
      width: 1px;
      height: 18px;
      background: var(--border-hi);
      flex-shrink: 0;
    }
    .ver-pill {
      font-family: var(--mono);
      font-size: 0.72rem;
      font-weight: 600;
      color: var(--cyan);
      background: var(--cyan-dim);
      border: 1px solid rgba(56, 189, 248, 0.30);
      padding: 2px 8px;
      border-radius: 999px;
      white-space: nowrap;
    }
    .model-badge {
      font-family: var(--mono);
      font-size: 0.78rem;
      font-weight: 600;
      color: var(--text);
      background: var(--surface-2);
      border: 1px solid var(--border-hi);
      padding: 3px 10px;
      border-radius: 8px;
      max-width: 340px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .top-actions {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    .status-badge {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 5px 11px;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 700;
      border: 1px solid rgba(16, 185, 129, 0.38);
      background: rgba(16, 185, 129, 0.12);
      color: var(--emerald-hi);
      white-space: nowrap;
      transition: all 0.15s ease;
    }
    .status-badge.parked {
      border-color: rgba(245, 158, 11, 0.40);
      background: var(--amber-dim);
      color: var(--amber-hi);
    }
    .status-badge.offline {
      border-color: rgba(244, 63, 94, 0.40);
      background: var(--rose-dim);
      color: #FDA4AF;
    }
    .status-badge.generating {
      border-color: rgba(56, 189, 248, 0.45);
      background: var(--cyan-dim);
      color: var(--cyan);
    }
    .status-dot {
      width: 7px;
      height: 7px;
      border-radius: 999px;
      background: currentColor;
      box-shadow: 0 0 8px currentColor;
    }
    .status-badge.generating .status-dot {
      animation: pulse 1s ease-in-out infinite;
    }
    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.45; transform: scale(0.8); }
    }

    .local-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 10px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--muted);
      font-size: 0.72rem;
      font-weight: 600;
      white-space: nowrap;
    }
    .local-pill svg { width: 12px; height: 12px; color: var(--emerald-hi); flex-shrink: 0; }

    /* Buttons */
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      padding: 6px 12px;
      border-radius: 8px;
      font-size: 0.78rem;
      font-weight: 600;
      border: 1px solid var(--border-hi);
      background: var(--surface-2);
      color: var(--text);
      cursor: pointer;
      transition: background 0.14s ease, border-color 0.14s ease, transform 0.1s ease, opacity 0.14s ease;
      white-space: nowrap;
    }
    .btn:hover:not(:disabled) {
      border-color: var(--cyan);
      background: var(--surface-3);
    }
    .btn:active:not(:disabled) { transform: translateY(1px); }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-primary {
      background: linear-gradient(135deg, #059669, #10B981);
      border-color: #34D399;
      color: #03150E;
      font-weight: 700;
    }
    .btn-primary:hover:not(:disabled) {
      background: linear-gradient(135deg, #10B981, #34D399);
      border-color: #6EE7B7;
      color: #02120C;
    }
    .btn-cyan {
      background: linear-gradient(135deg, #0284C7, #38BDF8);
      border-color: #7DD3FC;
      color: #03131E;
      font-weight: 700;
    }
    .btn-cyan:hover:not(:disabled) {
      background: linear-gradient(135deg, #0EA5E9, #7DD3FC);
      border-color: #BAE6FD;
      color: #020E17;
    }
    .btn-amber {
      background: rgba(245, 158, 11, 0.14);
      border-color: rgba(245, 158, 11, 0.45);
      color: var(--amber-hi);
    }
    .btn-amber:hover:not(:disabled) {
      background: rgba(245, 158, 11, 0.24);
      border-color: var(--amber);
    }
    .btn-danger {
      background: rgba(244, 63, 94, 0.16);
      border-color: rgba(244, 63, 94, 0.48);
      color: #FDA4AF;
    }
    .btn-danger:hover:not(:disabled) {
      background: rgba(244, 63, 94, 0.28);
      border-color: var(--rose);
    }
    .btn-ghost {
      background: transparent;
      border-color: var(--border);
      color: var(--muted);
    }
    .btn-ghost:hover:not(:disabled) {
      color: var(--text);
      border-color: var(--border-hi);
      background: var(--surface-2);
    }
    .btn-xs { padding: 4px 9px; font-size: 0.72rem; border-radius: 6px; }

    /* Shell Container */
    .shell {
      max-width: 1440px;
      width: 100%;
      margin: 0 auto;
      padding: 14px 20px 18px;
      flex: 1;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }

    /* Live Telemetry Strip */
    .telemetry-grid {
      display: grid;
      grid-template-columns: 1.55fr 1fr 1.15fr 1.25fr 0.85fr;
      gap: 10px;
    }
    .tcard {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 11px 14px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 6px;
      min-width: 0;
    }
    .tcard-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .tcard-k {
      font-size: 0.67rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--subtle);
      white-space: nowrap;
    }
    .tcard-chip {
      font-family: var(--mono);
      font-size: 0.67rem;
      font-weight: 600;
      padding: 1px 6px;
      border-radius: 999px;
      border: 1px solid var(--border-hi);
      background: var(--surface-2);
      color: var(--muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      max-width: 185px;
    }
    .tcard-chip.emerald { border-color: rgba(16, 185, 129, 0.35); background: var(--emerald-dim); color: var(--emerald-hi); }
    .tcard-chip.cyan { border-color: rgba(56, 189, 248, 0.35); background: var(--cyan-dim); color: var(--cyan); }
    .tcard-chip.amber { border-color: rgba(245, 158, 11, 0.35); background: var(--amber-dim); color: var(--amber-hi); }
    .tcard-val-row {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 8px;
    }
    .tcard-val {
      font-family: var(--mono);
      font-size: 1.15rem;
      font-weight: 800;
      letter-spacing: -0.02em;
      font-variant-numeric: tabular-nums;
      color: var(--text);
      white-space: nowrap;
    }
    .tcard-val.emerald { color: var(--emerald-hi); }
    .tcard-val.cyan { color: var(--cyan); }
    .tcard-sub {
      font-size: 0.72rem;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    /* Progress Gauge Bar */
    .gauge {
      width: 100%;
      height: 6px;
      border-radius: 999px;
      background: rgba(148, 163, 184, 0.14);
      overflow: hidden;
    }
    .gauge-fill {
      height: 100%;
      width: 0%;
      border-radius: 999px;
      background: linear-gradient(90deg, var(--emerald), var(--cyan));
      transition: width 0.35s ease, background 0.3s ease;
    }
    .gauge-fill.warn { background: linear-gradient(90deg, var(--amber), #FB923C); }
    .gauge-fill.high { background: linear-gradient(90deg, #F97316, var(--rose)); }

    .chip-wrap {
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
      align-items: center;
    }

    /* Main Workspace Grid */
    .workspace {
      display: grid;
      grid-template-columns: minmax(0, 1.55fr) minmax(370px, 1fr);
      gap: 14px;
      flex: 1;
      min-height: 540px;
    }
    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      display: flex;
      flex-direction: column;
      min-height: 0;
      overflow: hidden;
    }
    .panel-head {
      padding: 11px 15px;
      border-bottom: 1px solid var(--border);
      background: rgba(17, 26, 41, 0.55);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
    }
    .panel-title {
      display: flex;
      align-items: center;
      gap: 8px;
      font-weight: 700;
      font-size: 0.88rem;
      color: var(--text);
    }
    .panel-dot {
      width: 7px;
      height: 7px;
      border-radius: 999px;
      background: var(--cyan);
    }
    .panel-dot.emerald { background: var(--emerald-hi); }

    /* Playground Controls */
    .pg-controls {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    .toggle-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 9px;
      border-radius: 999px;
      border: 1px solid var(--border-hi);
      background: var(--surface-2);
      color: var(--muted);
      font-size: 0.73rem;
      font-weight: 600;
      cursor: pointer;
      user-select: none;
      transition: all 0.14s ease;
    }
    .toggle-pill input { display: none; }
    .toggle-track {
      width: 24px;
      height: 13px;
      border-radius: 999px;
      background: var(--border-hi);
      position: relative;
      transition: background 0.16s ease;
    }
    .toggle-thumb {
      position: absolute;
      top: 2px;
      left: 2px;
      width: 9px;
      height: 9px;
      border-radius: 999px;
      background: var(--text);
      transition: transform 0.16s ease;
    }
    .toggle-pill.active {
      border-color: rgba(16, 185, 129, 0.45);
      background: var(--emerald-dim);
      color: var(--emerald-hi);
    }
    .toggle-pill.active .toggle-track { background: var(--emerald); }
    .toggle-pill.active .toggle-thumb { transform: translateX(11px); }

    .slider-ctrl {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 0.72rem;
      color: var(--muted);
      background: var(--bg-elev);
      border: 1px solid var(--border);
      padding: 3px 8px;
      border-radius: 7px;
    }
    .slider-ctrl input[type="range"] {
      width: 68px;
      accent-color: var(--cyan);
      cursor: pointer;
      height: 4px;
    }
    .slider-val {
      font-family: var(--mono);
      font-weight: 700;
      color: var(--text);
      min-width: 28px;
      text-align: right;
      font-variant-numeric: tabular-nums;
    }

    /* Chat Message Feed */
    .chat-feed {
      flex: 1;
      overflow-y: auto;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 14px;
      min-height: 360px;
      max-height: calc(100vh - 340px);
    }
    .chat-feed::-webkit-scrollbar { width: 7px; }
    .chat-feed::-webkit-scrollbar-thumb { background: var(--border-hi); border-radius: 999px; }

    .empty-state {
      margin: auto;
      text-align: center;
      max-width: 480px;
      padding: 26px 14px;
    }
    .empty-icon {
      width: 42px;
      height: 42px;
      margin: 0 auto 12px;
      border-radius: 12px;
      border: 1px solid rgba(56, 189, 248, 0.35);
      background: linear-gradient(135deg, rgba(16, 185, 129, 0.14), rgba(56, 189, 248, 0.14));
      display: flex;
      align-items: center;
      justify-content: center;
      color: var(--emerald-hi);
      font-weight: 800;
      font-family: var(--mono);
      font-size: 0.95rem;
    }
    .empty-state h3 { margin: 0 0 6px; font-size: 1.02rem; font-weight: 700; }
    .empty-state p { margin: 0 0 16px; color: var(--muted); font-size: 0.83rem; }
    .prompt-chips {
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      gap: 7px;
    }
    .prompt-chip {
      padding: 6px 11px;
      border-radius: 9px;
      border: 1px solid var(--border-hi);
      background: var(--surface-2);
      color: var(--text-2);
      font-size: 0.77rem;
      cursor: pointer;
      transition: all 0.14s ease;
    }
    .prompt-chip:hover {
      border-color: var(--cyan);
      color: var(--text);
      background: var(--surface-3);
    }

    .msg {
      display: flex;
      flex-direction: column;
      gap: 6px;
      max-width: 92%;
    }
    .msg.user { align-self: flex-end; align-items: flex-end; }
    .msg.assistant { align-self: flex-start; align-items: flex-start; width: 100%; max-width: 100%; }

    .msg-meta {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 0.71rem;
      color: var(--subtle);
      font-family: var(--mono);
    }
    .msg-role { font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .msg.assistant .msg-role { color: var(--emerald-hi); }
    .msg.user .msg-role { color: var(--cyan); }
    .msg-speed {
      padding: 1px 6px;
      border-radius: 999px;
      background: var(--emerald-dim);
      color: var(--emerald-hi);
      font-weight: 700;
    }

    .msg-bubble {
      padding: 11px 14px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      font-size: 0.88rem;
      line-height: 1.58;
      word-break: break-word;
    }
    .msg.user .msg-bubble {
      background: linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(16, 185, 129, 0.09));
      border-color: rgba(56, 189, 248, 0.30);
    }
    .msg.assistant .msg-bubble {
      width: 100%;
      background: rgba(11, 17, 28, 0.85);
      border-color: var(--border);
    }
    .msg-bubble p { margin: 0 0 8px; }
    .msg-bubble p:last-child { margin-bottom: 0; }
    .msg-bubble h1, .msg-bubble h2, .msg-bubble h3 {
      margin: 10px 0 6px;
      font-size: 0.96rem;
      color: var(--text);
    }
    .msg-bubble ul, .msg-bubble ol { margin: 6px 0 8px; padding-left: 20px; }
    .msg-bubble li { margin-bottom: 3px; }
    .msg-bubble blockquote {
      margin: 8px 0;
      padding: 4px 10px;
      border-left: 3px solid var(--cyan);
      color: var(--muted);
      background: rgba(56, 189, 248, 0.05);
      border-radius: 0 6px 6px 0;
    }
    .msg-bubble code.inline-code {
      font-size: 0.82em;
      padding: 1px 5px;
      border-radius: 5px;
      background: rgba(148, 163, 184, 0.14);
      color: var(--cyan);
    }

    /* Code blocks inside chat */
    .md-code {
      margin: 9px 0;
      border: 1px solid var(--border-hi);
      border-radius: 9px;
      background: #070B13;
      overflow: hidden;
    }
    .md-code-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 5px 10px;
      background: rgba(23, 35, 55, 0.72);
      border-bottom: 1px solid var(--border);
      font-family: var(--mono);
      font-size: 0.7rem;
      color: var(--muted);
    }
    .md-code pre {
      margin: 0;
      padding: 10px 12px;
      overflow-x: auto;
      font-size: 0.8rem;
      line-height: 1.5;
      color: #E2E8F0;
    }

    /* Collapsible <think> block */
    .think-box {
      margin-bottom: 10px;
      border: 1px solid rgba(167, 139, 250, 0.28);
      background: rgba(167, 139, 250, 0.06);
      border-radius: 9px;
      overflow: hidden;
    }
    .think-box summary {
      cursor: pointer;
      padding: 6px 10px;
      font-size: 0.75rem;
      font-weight: 600;
      color: var(--violet);
      list-style: none;
      display: flex;
      align-items: center;
      gap: 7px;
      user-select: none;
    }
    .think-box summary::-webkit-scrollbar,
    .think-box summary::-webkit-details-marker { display: none; }
    .think-caret { font-family: var(--mono); font-size: 0.7rem; transition: transform 0.15s ease; }
    .think-box[open] .think-caret { transform: rotate(90deg); }
    .think-body {
      padding: 8px 11px 10px;
      border-top: 1px solid rgba(167, 139, 250, 0.18);
      font-family: var(--mono);
      font-size: 0.76rem;
      line-height: 1.5;
      color: var(--muted);
      white-space: pre-wrap;
      max-height: 240px;
      overflow-y: auto;
    }

    /* Attached Media Previews */
    .media-thumbs {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 6px;
    }
    .media-thumb {
      position: relative;
      border: 1px solid var(--border-hi);
      border-radius: 8px;
      overflow: hidden;
      background: var(--bg-elev);
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 4px 8px 4px 4px;
      font-size: 0.73rem;
      color: var(--text-2);
    }
    .media-thumb img, .media-thumb video {
      width: 34px;
      height: 34px;
      object-fit: cover;
      border-radius: 5px;
    }
    .media-remove {
      border: none;
      background: rgba(244, 63, 94, 0.2);
      color: #FDA4AF;
      border-radius: 999px;
      width: 18px;
      height: 18px;
      cursor: pointer;
      font-size: 0.72rem;
      line-height: 1;
      display: inline-flex;
      align-items: center;
      justify-content: center;
    }

    /* Composer */
    .composer-wrap {
      border-top: 1px solid var(--border);
      padding: 11px 14px;
      background: rgba(9, 14, 23, 0.9);
      transition: border-color 0.15s ease, background 0.15s ease;
    }
    .composer-wrap.drag-over {
      border-top-color: var(--emerald);
      background: rgba(16, 185, 129, 0.08);
    }
    .composer-row {
      display: flex;
      align-items: flex-end;
      gap: 8px;
    }
    .composer-row .btn {
      height: 40px;
      padding: 0 14px;
      border-radius: 10px;
    }
    .composer-input {
      flex: 1;
      resize: none;
      min-height: 40px;
      max-height: 150px;
      padding: 9px 12px;
      border-radius: 10px;
      border: 1px solid var(--border-hi);
      background: var(--surface);
      color: var(--text);
      font-family: var(--sans);
      font-size: 0.88rem;
      line-height: 1.45;
      outline: none;
    }
    .composer-input:focus { border-color: var(--cyan); }
    .composer-input::placeholder { color: var(--subtle); }
    .composer-hint {
      margin-top: 5px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 0.7rem;
      color: var(--subtle);
    }

    /* Right Panel — 1-Click Client Integration */
    .side-body {
      padding: 14px;
      display: flex;
      flex-direction: column;
      gap: 13px;
      overflow-y: auto;
      flex: 1;
    }
    .endpoint-card {
      background: var(--bg-elev);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .ep-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      font-size: 0.76rem;
    }
    .ep-k { color: var(--subtle); font-weight: 700; text-transform: uppercase; font-size: 0.66rem; letter-spacing: 0.05em; }
    .ep-v {
      font-family: var(--mono);
      color: var(--cyan);
      font-size: 0.75rem;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    /* Smoke Test Box */
    .smoke-box {
      background: var(--bg-elev);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 11px 12px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .smoke-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .smoke-title { font-size: 0.8rem; font-weight: 700; color: var(--text); }
    .smoke-sub { font-size: 0.72rem; color: var(--muted); }
    .smoke-out {
      display: none;
      font-family: var(--mono);
      font-size: 0.73rem;
      line-height: 1.5;
      padding: 8px 10px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #070B13;
      color: var(--text-2);
      white-space: pre-wrap;
    }
    .smoke-out.show { display: block; }
    .smoke-out.ok { border-color: rgba(16, 185, 129, 0.40); color: var(--emerald-hi); }
    .smoke-out.err { border-color: rgba(244, 63, 94, 0.42); color: #FDA4AF; }

    /* Client Tabs */
    .tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
    }
    .tab-btn {
      padding: 5px 7.5px;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: var(--bg-elev);
      color: var(--muted);
      font-size: 0.715rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.12s ease;
    }
    .tab-btn:hover { border-color: var(--border-hi); color: var(--text); }
    .tab-btn.active {
      border-color: var(--cyan);
      background: var(--cyan-dim);
      color: var(--cyan);
    }

    .snippet-box {
      border: 1px solid var(--border-hi);
      border-radius: 10px;
      background: #070B13;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
    .snippet-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 7px 11px;
      background: rgba(17, 26, 41, 0.82);
      border-bottom: 1px solid var(--border);
    }
    .snippet-label {
      font-family: var(--mono);
      font-size: 0.72rem;
      color: var(--muted);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .snippet-actions { display: flex; align-items: center; gap: 6px; flex-shrink: 0; }
    .snippet-pre {
      margin: 0;
      padding: 12px;
      font-family: var(--mono);
      font-size: 0.76rem;
      line-height: 1.55;
      color: #E2E8F0;
      overflow-x: auto;
      white-space: pre;
    }
    .snippet-note {
      padding: 8px 11px;
      border-top: 1px solid var(--border);
      background: rgba(12, 18, 29, 0.7);
      font-size: 0.73rem;
      color: var(--muted);
    }

    /* Footer */
    .footer {
      border-top: 1px solid var(--border);
      padding: 10px 20px;
      background: rgba(6, 9, 15, 0.75);
    }
    .footer-inner {
      max-width: 1440px;
      margin: 0 auto;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      font-size: 0.74rem;
      color: var(--subtle);
    }
    .footer-inner strong { color: var(--text-2); }

    /* Toast */
    .toast {
      position: fixed;
      right: 18px;
      bottom: 46px;
      z-index: 60;
      padding: 9px 13px;
      border-radius: 10px;
      border: 1px solid var(--border-hi);
      background: var(--surface-2);
      color: var(--text);
      font-size: 0.78rem;
      font-weight: 600;
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.45);
      opacity: 0;
      transform: translateY(8px);
      pointer-events: none;
      transition: opacity 0.18s ease, transform 0.18s ease;
    }
    .toast.show { opacity: 1; transform: translateY(0); }
    .toast.ok { border-color: rgba(16, 185, 129, 0.45); color: var(--emerald-hi); }
    .toast.warn { border-color: rgba(245, 158, 11, 0.45); color: var(--amber-hi); }
    .toast.err { border-color: rgba(244, 63, 94, 0.45); color: #FDA4AF; }

    .hidden { display: none !important; }

    @media (max-width: 1120px) {
      .telemetry-grid { grid-template-columns: repeat(3, 1fr); }
      .workspace { grid-template-columns: 1fr; }
      .chat-feed { max-height: 480px; }
    }
    @media (max-width: 680px) {
      .telemetry-grid { grid-template-columns: repeat(2, 1fr); }
      .telemetry-grid .tcard:last-child { grid-column: 1 / -1; }
      .topbar-inner { padding: 9px 14px; flex-wrap: wrap; gap: 8px; }
      .shell { padding: 12px 14px; }
      .local-pill { display: none; }
      .panel-head { flex-wrap: wrap; gap: 8px; }
      .pg-controls { flex-wrap: wrap; gap: 6px; }
    }
    @media (max-width: 520px) {
      body { overflow-x: clip; }
      .telemetry-grid { grid-template-columns: 1fr; }
      .tcard { min-width: 0; overflow: hidden; }
      .tcard-head { flex-wrap: wrap; gap: 6px; }
      .brand-group { flex-wrap: wrap; gap: 6px; }
      .model-badge { max-width: 180px; }
      .top-actions { width: 100%; justify-content: space-between; }
      .composer-hint { flex-wrap: wrap; gap: 4px; }
      .tcard-val { font-size: 1.08rem; }
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand-group">
        <span class="brand"><span class="brand-dot"></span>INVRAM LABS</span>
        <span class="sep"></span>
        <span class="ver-pill" id="ui-version">invram-run v__VERSION_HTML__</span>
        <span class="model-badge" id="ui-model-name" title="__MODEL_HTML__">__MODEL_HTML__</span>
      </div>
      <div class="top-actions">
        <span class="status-badge" id="status-badge">
          <span class="status-dot"></span>
          <span id="status-text">Serving Live</span>
        </span>
        <button class="btn btn-amber" id="btn-park-toggle" type="button" onclick="togglePark()">Park GPU</button>
        <span class="local-pill" title="Zero outbound requests, zero analytics, 100% localhost">
          <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true">
            <path d="M8 1.5L13 3.5V7.7C13 11 10.9 13.6 8 14.5C5.1 13.6 3 11 3 7.7V3.5L8 1.5Z"/>
            <path d="M5.7 8.1L7.3 9.7L10.5 6.4"/>
          </svg>
          100% Local · Zero Telemetry
        </span>
      </div>
    </div>
  </header>

  <main class="shell">
    <!-- Live Running Telemetry Bar -->
    <section class="telemetry-grid" aria-label="Live Runtime Telemetry">
      <div class="tcard">
        <div class="tcard-head">
          <span class="tcard-k">GPU VRAM</span>
          <span class="tcard-chip" id="t-gpu-name">Detecting GPU...</span>
        </div>
        <div class="tcard-val-row">
          <span class="tcard-val emerald" id="t-vram-val">0.00 / 0.0 GiB</span>
          <span class="tcard-sub" id="t-vram-pct">0%</span>
        </div>
        <div class="gauge" aria-label="VRAM utilization"><div class="gauge-fill" id="t-vram-bar"></div></div>
      </div>

      <div class="tcard">
        <div class="tcard-head">
          <span class="tcard-k">Throughput</span>
          <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;justify-content:flex-end;">
            <span class="tcard-chip emerald hidden" id="t-spec-tau" title="Average accepted tokens per speculative decode step"></span>
            <span class="tcard-chip cyan" id="t-ttft">TTFT -- ms</span>
          </div>
        </div>
        <div class="tcard-val-row">
          <span class="tcard-val cyan" id="t-toks">0.0 tok/s</span>
          <span class="tcard-sub" id="t-gen-state">Idle</span>
        </div>
        <div class="tcard-sub" id="t-tok-totals">0 tokens generated</div>
      </div>

      <div class="tcard">
        <div class="tcard-head">
          <span class="tcard-k">Context Window</span>
          <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;justify-content:flex-end;">
            <span class="tcard-chip hidden" id="t-kv-mib" title="Active KV cache memory"></span>
            <span class="tcard-chip" id="t-kv-dtype">KV FP4</span>
          </div>
        </div>
        <div class="tcard-val-row">
          <span class="tcard-val" id="t-ctx-val">0 / 8K</span>
          <span class="tcard-sub" id="t-ctx-pct">0.0%</span>
        </div>
        <div class="gauge" aria-label="Context utilization"><div class="gauge-fill" id="t-ctx-bar"></div></div>
      </div>

      <div class="tcard">
        <div class="tcard-head">
          <span class="tcard-k">Runtime Profile</span>
          <span class="tcard-chip emerald hidden" id="t-vision-chip">Vision Ready</span>
        </div>
        <div class="chip-wrap" id="t-runtime-chips">
          <span class="tcard-chip" id="t-engram">engram: auto</span>
          <span class="tcard-chip" id="t-loop">loop: rollback</span>
          <span class="tcard-chip" id="t-prefix">prefix: 0</span>
          <span class="tcard-chip cyan hidden" id="t-prefix-hit" title="Prefix-cache tokens reused on latest turn"></span>
        </div>
        <div class="tcard-sub" id="t-pack-sub">Local single-GPU server</div>
      </div>

      <div class="tcard">
        <div class="tcard-head">
          <span class="tcard-k">Uptime</span>
          <span class="tcard-chip" id="t-reqs">0 req</span>
        </div>
        <div class="tcard-val-row">
          <span class="tcard-val" id="t-uptime">00:00:00</span>
        </div>
        <div class="tcard-sub" id="t-poll-sub">Polling localhost</div>
      </div>
    </section>

    <!-- Main Split Workspace -->
    <section class="workspace">
      <!-- Left: Interactive Streaming Chat & Multimodal Playground -->
      <div class="panel">
        <div class="panel-head">
          <div class="panel-title">
            <span class="panel-dot emerald"></span>
            <span>Interactive Playground</span>
          </div>
          <div class="pg-controls">
            <label class="toggle-pill active" id="think-toggle-pill" title="Toggle model reasoning (<think> block)">
              <input type="checkbox" id="opt-thinking" checked onchange="syncThinkToggle()" />
              <span class="toggle-track"><span class="toggle-thumb"></span></span>
              <span>Thinking</span>
            </label>
            <label class="slider-ctrl" title="Sampling temperature">
              <span>Temp</span>
              <input type="range" id="opt-temp" min="0" max="1.5" step="0.05" value="0.6" oninput="document.getElementById('opt-temp-val').textContent = Number(this.value).toFixed(2)" />
              <span class="slider-val" id="opt-temp-val">0.60</span>
            </label>
            <label class="slider-ctrl" title="Maximum generated tokens">
              <span>Max</span>
              <input type="range" id="opt-maxtok" min="64" max="8192" step="64" value="2048" oninput="document.getElementById('opt-maxtok-val').textContent = this.value" />
              <span class="slider-val" id="opt-maxtok-val">2048</span>
            </label>
            <button class="btn btn-ghost btn-xs" id="btn-export-md" type="button" onclick="exportChat('md')" title="Download conversation as Markdown">Export MD</button>
            <button class="btn btn-ghost btn-xs" id="btn-export-json" type="button" onclick="exportChat('json')" title="Download conversation as JSON">Export JSON</button>
            <button class="btn btn-ghost btn-xs" type="button" onclick="clearChat()">Clear</button>
          </div>
        </div>

        <div class="chat-feed" id="chat-feed" aria-live="polite">
          <div class="empty-state" id="empty-state">
            <div class="empty-icon">8D</div>
            <h3>Ready on Localhost</h3>
            <p>Stream directly from <code>/v1/chat/completions</code> with live token throughput and collapsible reasoning blocks. Nothing ever leaves this machine.</p>
            <div class="prompt-chips">
              <button class="prompt-chip" type="button" onclick="useSamplePrompt('Write a clean, well-typed Python function for binary search with edge-case tests.')">Python binary search + tests</button>
              <button class="prompt-chip" type="button" onclick="useSamplePrompt('Explain why keeping model weights 100% in-VRAM avoids PCIe offload stalls.')">Why 100% in-VRAM matters</button>
              <button class="prompt-chip" type="button" onclick="useSamplePrompt('Return a concise JSON object with keys status, gpu_mode, and context_tokens.')">Strict JSON test</button>
            </div>
          </div>
        </div>

        <div class="composer-wrap" id="composer-wrap">
          <div class="media-thumbs hidden" id="media-thumbs"></div>
          <div class="composer-row">
            <input type="file" id="media-file-input" class="hidden" accept="image/*,video/*" multiple onchange="handleMediaFiles(this.files)" />
            <button class="btn btn-ghost hidden" id="btn-attach-media" type="button" onclick="document.getElementById('media-file-input').click()" title="Attach image or video (drag & drop supported)">+ Media</button>
            <textarea
              id="chat-input"
              class="composer-input"
              rows="1"
              placeholder="Message local model... (Enter to send, Shift+Enter for newline)"
              onkeydown="handleComposerKey(event)"
              oninput="autoResizeTextarea(this)"
            ></textarea>
            <button class="btn btn-primary" id="btn-send" type="button" onclick="sendMessage()">Send</button>
            <button class="btn btn-danger hidden" id="btn-stop" type="button" onclick="stopGeneration()">Stop</button>
          </div>
          <div class="composer-hint">
            <span id="composer-vision-hint">OpenAI SSE · <code>/v1/chat/completions</code></span>
            <span>Enter ↵ send · Shift+Enter newline</span>
          </div>
        </div>
      </div>

      <!-- Right: 1-Click Client Integration & API Smoke Test -->
      <aside class="panel">
        <div class="panel-head">
          <div class="panel-title">
            <span class="panel-dot"></span>
            <span>1-Click Client Integration</span>
          </div>
          <button class="btn btn-cyan btn-xs" id="btn-smoke" type="button" onclick="runSmokeTest()">Run API Smoke Test</button>
        </div>

        <div class="side-body">
          <div class="endpoint-card">
            <div class="ep-row">
              <span class="ep-k">Base URL</span>
              <span class="ep-v" id="ep-base">http://127.0.0.1:8088</span>
            </div>
            <div class="ep-row">
              <span class="ep-k">OpenAI API</span>
              <span class="ep-v" id="ep-oai">http://127.0.0.1:8088/v1</span>
            </div>
            <div class="ep-row">
              <span class="ep-k">Anthropic API</span>
              <span class="ep-v" id="ep-anth">http://127.0.0.1:8088/v1/messages</span>
            </div>
            <div class="ep-row">
              <span class="ep-k">Model ID</span>
              <span class="ep-v" id="ep-model">__MODEL_HTML__</span>
            </div>
          </div>

          <div class="smoke-box">
            <div class="smoke-head">
              <div>
                <div class="smoke-title">Live Endpoint Verification</div>
                <div class="smoke-sub">Pings <code>/health</code> + <code>/v1/chat/completions</code> locally</div>
              </div>
              <span class="tcard-chip" id="smoke-badge">Ready</span>
            </div>
            <div class="smoke-out" id="smoke-out"></div>
          </div>

          <div>
            <div class="tabs" id="client-tabs" role="tablist">
              <button class="tab-btn active" type="button" data-client="claude-code" onclick="selectClientTab('claude-code')">Claude Code</button>
              <button class="tab-btn" type="button" data-client="cursor" onclick="selectClientTab('cursor')">Cursor</button>
              <button class="tab-btn" type="button" data-client="cline" onclick="selectClientTab('cline')">Cline / Roo</button>
              <button class="tab-btn" type="button" data-client="aider" onclick="selectClientTab('aider')">Aider</button>
              <button class="tab-btn" type="button" data-client="hermes" onclick="selectClientTab('hermes')">Hermes</button>
              <button class="tab-btn" type="button" data-client="open-webui" onclick="selectClientTab('open-webui')">Open WebUI</button>
              <button class="tab-btn" type="button" data-client="python" onclick="selectClientTab('python')">Python SDK</button>
            </div>
          </div>

          <div class="snippet-box">
            <div class="snippet-head">
              <span class="snippet-label" id="snippet-label">Claude Code · Anthropic /v1/messages</span>
              <div class="snippet-actions">
                <button class="btn btn-ghost btn-xs" type="button" onclick="downloadClientSnippet()">Download</button>
                <button class="btn btn-primary btn-xs" id="btn-copy-snippet" type="button" onclick="copyClientSnippet()">Copy</button>
              </div>
            </div>
            <pre class="snippet-pre" id="snippet-code"></pre>
            <div class="snippet-note" id="snippet-note"></div>
          </div>
        </div>
      </aside>
    </section>
  </main>

  <footer class="footer">
    <div class="footer-inner">
      <div><strong>InVRAM Labs</strong> · 100% Local · Zero Telemetry · Patent Pending · <a href="https://invram.ai" target="_blank" rel="noopener">invram.ai</a></div>
      <div>Free Local Binary · OpenAI &amp; Anthropic SSE · <code>invram-run</code></div>
    </div>
  </footer>

  <div class="toast" id="toast" role="status"></div>

  <script>
    const BOOT_CONFIG = __BOOT_JSON__;
    const STATE = {
      origin: (window.location.origin && window.location.origin !== "null") ? window.location.origin : "http://127.0.0.1:8088",
      model: BOOT_CONFIG.model || "invram-g8d-local",
      version: BOOT_CONFIG.version || "",
      hasVision: false,
      parked: false,
      parkMode: "none",
      nativeRuntimeLoaded: false,
      activeClient: "claude-code",
      messages: [],
      attachments: [],
      abortController: null,
      isGenerating: false,
      lastPrefixHit: 0,
      toastTimer: null,
    };

    function showToast(msg, kind) {
      const el = document.getElementById("toast");
      el.textContent = msg;
      el.className = "toast show" + (kind ? " " + kind : "");
      if (STATE.toastTimer) clearTimeout(STATE.toastTimer);
      STATE.toastTimer = setTimeout(() => { el.classList.remove("show"); }, 3200);
    }

    function escapeHtml(s) {
      return String(s == null ? "" : s)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }

    function formatTokensCompact(n) {
      const v = Number(n || 0);
      if (v >= 1000000) return (v / 1048576 >= 0.99 ? Math.round(v / 1048576) : (v / 1000000).toFixed(1)) + "M";
      if (v >= 1000) return (v / 1000 >= 100 ? Math.round(v / 1000) : (v / 1000).toFixed(1)).replace(/\.0$/, "") + "K";
      return v.toLocaleString();
    }

    function formatUptime(sec) {
      const s = Math.max(0, Math.floor(Number(sec || 0)));
      const h = Math.floor(s / 3600);
      const m = Math.floor((s % 3600) / 60);
      const r = s % 60;
      return String(h).padStart(2, "0") + ":" + String(m).padStart(2, "0") + ":" + String(r).padStart(2, "0");
    }

    async function copyText(text, btnEl) {
      let ok = false;
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(text);
          ok = true;
        }
      } catch (_e) {}
      if (!ok) {
        try {
          const ta = document.createElement("textarea");
          ta.value = text;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          ok = document.execCommand("copy");
          document.body.removeChild(ta);
        } catch (_e) {}
      }
      if (btnEl) {
        const orig = btnEl.textContent;
        btnEl.textContent = ok ? "Copied ✓" : "Copy failed";
        setTimeout(() => { btnEl.textContent = orig; }, 1600);
      }
      if (ok) showToast("Copied to clipboard", "ok");
    }

    /* Offline Vanilla Markdown Renderer (safe HTML escaping + fenced code blocks w/ copy button) */
    function renderInlineMd(raw) {
      let s = escapeHtml(raw);
      s = s.replace(/`([^`\n]+)`/g, '<code class="inline-code">$1</code>');
      s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
      s = s.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
      return s;
    }

    function renderMarkdown(md) {
      const src = String(md || "").replace(/\r\n/g, "\n");
      if (!src) return "";
      const parts = src.split(/(```[a-zA-Z0-9_+-]*\n[\s\S]*?```|```[a-zA-Z0-9_+-]*\n[\s\S]*$)/g);
      let html = "";
      for (const part of parts) {
        if (!part) continue;
        if (part.startsWith("```")) {
          const firstNl = part.indexOf("\n");
          const lang = firstNl > 3 ? part.slice(3, firstNl).trim() : "code";
          let body = firstNl >= 0 ? part.slice(firstNl + 1) : part.slice(3);
          if (body.endsWith("```")) body = body.slice(0, -3);
          const safeBody = escapeHtml(body.replace(/\n$/, ""));
          const safeLang = escapeHtml(lang || "code");
          html += '<div class="md-code">' +
            '<div class="md-code-head"><span>' + safeLang + '</span>' +
            '<button class="btn btn-ghost btn-xs" type="button" onclick="copyCodeBlock(this)">Copy</button></div>' +
            '<pre><code>' + safeBody + '</code></pre></div>';
          continue;
        }
        const lines = part.split("\n");
        let inUl = false;
        let inOl = false;
        let para = [];
        const flushPara = () => {
          if (para.length) {
            html += "<p>" + para.map(renderInlineMd).join("<br/>") + "</p>";
            para = [];
          }
        };
        const closeLists = () => {
          if (inUl) { html += "</ul>"; inUl = false; }
          if (inOl) { html += "</ol>"; inOl = false; }
        };
        for (const line of lines) {
          const t = line.trim();
          if (!t) {
            flushPara();
            closeLists();
            continue;
          }
          const hMatch = line.match(/^(#{1,3})\s+(.+)$/);
          if (hMatch) {
            flushPara();
            closeLists();
            const lvl = hMatch[1].length;
            html += "<h" + lvl + ">" + renderInlineMd(hMatch[2]) + "</h" + lvl + ">";
            continue;
          }
          if (line.startsWith("> ")) {
            flushPara();
            closeLists();
            html += "<blockquote>" + renderInlineMd(line.slice(2)) + "</blockquote>";
            continue;
          }
          const ulMatch = line.match(/^\s*[-*]\s+(.+)$/);
          if (ulMatch) {
            flushPara();
            if (inOl) { html += "</ol>"; inOl = false; }
            if (!inUl) { html += "<ul>"; inUl = true; }
            html += "<li>" + renderInlineMd(ulMatch[1]) + "</li>";
            continue;
          }
          const olMatch = line.match(/^\s*\d+\.\s+(.+)$/);
          if (olMatch) {
            flushPara();
            if (inUl) { html += "</ul>"; inUl = false; }
            if (!inOl) { html += "<ol>"; inOl = true; }
            html += "<li>" + renderInlineMd(olMatch[1]) + "</li>";
            continue;
          }
          closeLists();
          para.push(line);
        }
        flushPara();
        closeLists();
      }
      return html;
    }

    function copyCodeBlock(btn) {
      const pre = btn.closest(".md-code").querySelector("pre");
      if (pre) copyText(pre.textContent || "", btn);
    }

    /* Client Integration Snippets */
    function buildClientConfig(clientId) {
      const base = STATE.origin;
      const m = STATE.model;
      switch (clientId) {
        case "claude-code":
          return {
            label: "Claude Code · Anthropic /v1/messages",
            filename: "invram-claude-code.sh",
            code:
              "export ANTHROPIC_BASE_URL=\"" + base + "\"\n" +
              "export ANTHROPIC_API_KEY=\"invram-local\"\n" +
              "export ANTHROPIC_AUTH_TOKEN=\"invram-local\"\n" +
              "claude --model " + m,
            note: "Uses native Anthropic /v1/messages SSE with prompt caching & tool calling."
          };
        case "cursor":
          return {
            label: "Cursor · Custom OpenAI Base URL",
            filename: "invram-cursor-config.json",
            code: JSON.stringify({
              "cursor.openaiBaseUrl": base + "/v1",
              "cursor.apiKey": "invram-local",
              "cursor.model": m
            }, null, 2),
            note: "Cursor → Settings → Models → Override OpenAI Base URL to " + base + "/v1."
          };
        case "cline":
          return {
            label: "Cline / Roo Code · OpenAI Compatible",
            filename: "invram-cline-config.json",
            code: JSON.stringify({
              "apiProvider": "openai",
              "openAiBaseUrl": base + "/v1",
              "openAiApiKey": "invram-local",
              "openAiModelId": m
            }, null, 2),
            note: "Select API Provider: OpenAI Compatible and paste Base URL, Key, and Model ID."
          };
        case "aider":
          return {
            label: "Aider · Local OpenAI Endpoint",
            filename: "invram-aider.sh",
            code:
              "export OPENAI_API_BASE=\"" + base + "/v1\"\n" +
              "export OPENAI_API_KEY=\"invram-local\"\n" +
              "aider --model openai/" + m,
            note: "Runs Aider completely offline against your local GPU with zero API cost."
          };
        case "hermes":
          return {
            label: "Hermes Agent · ~/.hermes/config.yaml",
            filename: "invram-hermes.env",
            code:
              "OPENAI_BASE_URL=" + base + "/v1\n" +
              "OPENAI_API_KEY=invram-local\n" +
              "HERMES_MODEL=" + m,
            note: "Export these env vars or place under your Hermes OpenAI-compatible provider."
          };
        case "open-webui":
          return {
            label: "Open WebUI · Connections → OpenAI API",
            filename: "invram-open-webui.env",
            code:
              "OPENAI_API_BASE_URL=" + base + "/v1\n" +
              "OPENAI_API_KEY=invram-local\n" +
              "# Model ID: " + m,
            note: "Open WebUI → Admin Panel → Connections → add " + base + "/v1."
          };
        case "python":
          return {
            label: "Python · Official openai SDK",
            filename: "invram_client.py",
            code:
              "from openai import OpenAI\n\n" +
              "client = OpenAI(\n" +
              "    base_url=\"" + base + "/v1\",\n" +
              "    api_key=\"invram-local\",\n" +
              ")\n\n" +
              "stream = client.chat.completions.create(\n" +
              "    model=\"" + m + "\",\n" +
              "    messages=[{\"role\": \"user\", \"content\": \"Hello from localhost!\"}],\n" +
              "    stream=True,\n" +
              ")\n" +
              "for chunk in stream:\n" +
              "    delta = chunk.choices[0].delta.content if chunk.choices else None\n" +
              "    if delta:\n" +
              "        print(delta, end=\"\", flush=True)\n",
            note: "Drop-in replacement for OpenAI Python SDK (`pip install openai`)."
          };
        default:
          return buildClientConfig("claude-code");
      }
    }

    function renderClientPanel() {
      document.getElementById("ep-base").textContent = STATE.origin;
      document.getElementById("ep-oai").textContent = STATE.origin + "/v1";
      document.getElementById("ep-anth").textContent = STATE.origin + "/v1/messages";
      document.getElementById("ep-model").textContent = STATE.model;

      const cfg = buildClientConfig(STATE.activeClient);
      document.getElementById("snippet-label").textContent = cfg.label;
      document.getElementById("snippet-code").textContent = cfg.code;
      document.getElementById("snippet-note").textContent = cfg.note;

      document.querySelectorAll("#client-tabs .tab-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.client === STATE.activeClient);
      });
    }

    function selectClientTab(clientId) {
      STATE.activeClient = clientId;
      renderClientPanel();
    }

    function copyClientSnippet() {
      const cfg = buildClientConfig(STATE.activeClient);
      copyText(cfg.code, document.getElementById("btn-copy-snippet"));
    }

    function downloadClientSnippet() {
      const cfg = buildClientConfig(STATE.activeClient);
      const blob = new Blob([cfg.code + "\n"], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = cfg.filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      showToast("Downloaded " + cfg.filename, "ok");
    }

    /* Live API Smoke Test */
    async function runSmokeTest() {
      const btn = document.getElementById("btn-smoke");
      const badge = document.getElementById("smoke-badge");
      const out = document.getElementById("smoke-out");
      btn.disabled = true;
      badge.textContent = "Testing...";
      badge.className = "tcard-chip cyan";
      out.className = "smoke-out show";
      out.textContent = "Running local /health and /v1/chat/completions check...";

      try {
        const t0 = performance.now();
        const hResp = await fetch("/health", { cache: "no-store" });
        const hMs = Math.round(performance.now() - t0);
        if (!hResp.ok) throw new Error("/health returned HTTP " + hResp.status);
        const hJson = await hResp.json();

        const t1 = performance.now();
        const cResp = await fetch("/v1/chat/completions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model: STATE.model,
            messages: [{ role: "user", content: "Reply with OK." }],
            max_tokens: 16,
            temperature: 0.0,
            stream: false,
            enable_thinking: false
          })
        });
        const cMs = Math.round(performance.now() - t1);
        if (!cResp.ok) throw new Error("/v1/chat/completions returned HTTP " + cResp.status);
        const cJson = await cResp.json();
        const reply = ((cJson.choices && cJson.choices[0] && cJson.choices[0].message && cJson.choices[0].message.content) || "").trim();

        badge.textContent = "PASS · " + cMs + " ms";
        badge.className = "tcard-chip emerald";
        out.className = "smoke-out show ok";
        out.textContent =
          "✓ GET /health              200 OK (" + hMs + " ms · status=" + (hJson.status || "ok") + ")\n" +
          "✓ POST /v1/chat/completions 200 OK (" + cMs + " ms)\n" +
          "  Reply: " + (reply ? reply.slice(0, 96) : "(empty)");
        showToast("API Smoke Test passed (" + cMs + " ms)", "ok");
        pollTelemetry();
      } catch (err) {
        badge.textContent = "FAILED";
        badge.className = "tcard-chip amber";
        out.className = "smoke-out show err";
        out.textContent = "✕ Smoke test failed: " + (err && err.message ? err.message : String(err));
        showToast("API Smoke Test failed", "err");
      } finally {
        btn.disabled = false;
      }
    }

    /* Park / Wake GPU Toggle */
    async function togglePark() {
      const btn = document.getElementById("btn-park-toggle");
      const endpoint = STATE.parked ? "/v1/invram/wake" : "/v1/invram/park";
      btn.disabled = true;
      btn.textContent = STATE.parked ? "Waking..." : "Parking...";
      try {
        const resp = await fetch(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: "{}"
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || ("HTTP " + resp.status));
        if (data.native_runtime_loaded === false) {
          showToast("No GPU weights loaded (start serve with --model ... --park ram)", "warn");
        } else {
          STATE.parked = Boolean(data.parked);
          showToast(STATE.parked ? "GPU parked in host RAM (VRAM freed)" : "GPU weights restored to VRAM", "ok");
        }
        await pollTelemetry();
      } catch (err) {
        showToast("Park/Wake error: " + (err.message || err), "err");
      } finally {
        btn.disabled = false;
        syncParkButton();
      }
    }

    function syncParkButton() {
      const btn = document.getElementById("btn-park-toggle");
      if (STATE.parked) {
        btn.textContent = "Wake GPU";
        btn.className = "btn btn-primary";
      } else {
        btn.textContent = "Park GPU";
        btn.className = "btn btn-amber";
      }
    }

    /* Telemetry Polling (/health + /v1/invram/stats) */
    function updateTelemetryUI(stats, health) {
      const modelName = (stats && stats.model) || (health && health.model) || STATE.model;
      if (modelName && modelName !== STATE.model) {
        STATE.model = modelName;
        document.getElementById("ui-model-name").textContent = modelName;
        document.getElementById("ui-model-name").title = modelName;
        renderClientPanel();
      }
      if (stats && stats.version) {
        document.getElementById("ui-version").textContent = "invram-run v" + stats.version;
      }

      const parked = Boolean((stats && stats.parked) || (health && health.parked));
      const generating = Boolean(STATE.isGenerating || (stats && stats.generating));
      STATE.parked = parked;
      STATE.parkMode = (stats && stats.park_mode) || (health && health.park_mode) || "none";
      STATE.nativeRuntimeLoaded = Boolean((stats && stats.native_runtime_loaded) || (health && health.native_runtime_loaded));
      syncParkButton();

      const sBadge = document.getElementById("status-badge");
      const sText = document.getElementById("status-text");
      if (parked) {
        sBadge.className = "status-badge parked";
        sText.textContent = "Parked in RAM";
      } else if (generating) {
        sBadge.className = "status-badge generating";
        sText.textContent = "Generating";
      } else {
        sBadge.className = "status-badge";
        sText.textContent = "Serving Live";
      }

      // GPU & VRAM
      const gpuName = (stats && stats.gpu_name) || "Local CPU / Mock Mode";
      const vAlloc = Number((stats && stats.vram_allocated_gib) || 0);
      const vTotal = Number((stats && stats.vram_total_gib) || 0);
      const vPct = vTotal > 0 ? Math.min(100, Math.round((vAlloc / vTotal) * 100)) : 0;
      document.getElementById("t-gpu-name").textContent = gpuName;
      document.getElementById("t-gpu-name").title = gpuName;
      document.getElementById("t-vram-val").textContent = vTotal > 0
        ? (vAlloc.toFixed(2) + " / " + vTotal.toFixed(1) + " GiB")
        : (vAlloc.toFixed(2) + " GiB (No CUDA)");
      document.getElementById("t-vram-pct").textContent = vTotal > 0 ? (vPct + "%") : "CPU";
      const vBar = document.getElementById("t-vram-bar");
      vBar.style.width = vPct + "%";
      vBar.className = "gauge-fill" + (vPct >= 92 ? " high" : (vPct >= 80 ? " warn" : ""));

      // Throughput
      const tokS = Number((stats && stats.tok_s) || 0);
      const ttft = stats && stats.last_ttft_ms != null ? Number(stats.last_ttft_ms) : null;
      document.getElementById("t-toks").textContent = tokS.toFixed(1) + " tok/s";
      document.getElementById("t-ttft").textContent = ttft != null ? ("TTFT " + Math.round(ttft) + " ms") : "TTFT -- ms";
      document.getElementById("t-gen-state").textContent = generating ? "Streaming" : (tokS > 0 ? "Last run" : "Idle");
      const totTok = Number((stats && stats.total_tokens_generated) || 0);
      document.getElementById("t-tok-totals").textContent = totTok.toLocaleString() + " tokens generated";

      const specTauRaw = stats && stats.speculative_avg_tau != null ? Number(stats.speculative_avg_tau) : null;
      const specEl = document.getElementById("t-spec-tau");
      if (specTauRaw != null && Number.isFinite(specTauRaw) && specTauRaw > 0) {
        specEl.textContent = specTauRaw.toFixed(2) + "× spec";
        specEl.classList.remove("hidden");
      } else {
        specEl.textContent = "";
        specEl.classList.add("hidden");
      }

      // Context Window
      const ctxUsed = Number((stats && stats.context_tokens) || 0);
      const maxSeq = Number((stats && stats.max_seq_len) || (health && health.max_seq_len) || 8192);
      const ctxPct = maxSeq > 0 ? Math.min(100, (ctxUsed / maxSeq) * 100) : 0;
      const kvDtype = String((stats && stats.kv_cache_dtype) || (health && health.kv_cache_dtype) || "fp4").toUpperCase();
      document.getElementById("t-kv-dtype").textContent = "KV " + kvDtype;
      const kvMibRaw = stats && stats.kv_cache_mib != null ? Number(stats.kv_cache_mib) : null;
      const kvMibEl = document.getElementById("t-kv-mib");
      if (kvMibRaw != null && Number.isFinite(kvMibRaw) && kvMibRaw >= 0) {
        kvMibEl.textContent = kvMibRaw >= 1024
          ? ((kvMibRaw / 1024).toFixed(2) + " GiB KV")
          : (kvMibRaw.toFixed(1) + " MiB KV");
        kvMibEl.classList.remove("hidden");
      } else {
        kvMibEl.textContent = "";
        kvMibEl.classList.add("hidden");
      }
      document.getElementById("t-ctx-val").textContent = formatTokensCompact(ctxUsed) + " / " + formatTokensCompact(maxSeq);
      document.getElementById("t-ctx-pct").textContent = ctxPct.toFixed(1) + "%";
      document.getElementById("t-ctx-bar").style.width = Math.max(ctxUsed > 0 ? 1.5 : 0, ctxPct) + "%";

      // Runtime Profile & Vision
      const hasVision = Boolean((stats && stats.has_vision) || (health && health.vision_available));
      if (hasVision !== STATE.hasVision) {
        STATE.hasVision = hasVision;
        syncVisionUI();
      }
      const engram = (stats && stats.engram_tier) || (health && health.engram_tier) || "none";
      const loopEsc = (stats && stats.loop_escape_mode) || (health && health.loop_escape_mode) || "rollback";
      const prefSess = Number((stats && stats.prefix_ring_sessions) || (health && health.prefix_ring_sessions) || 0);
      document.getElementById("t-engram").textContent = "engram: " + engram;
      document.getElementById("t-loop").textContent = "loop: " + loopEsc;
      document.getElementById("t-prefix").textContent = "prefix: " + prefSess;
      const prefHitRaw = stats && stats.prefix_hit_tokens != null ? Number(stats.prefix_hit_tokens) : (STATE.lastPrefixHit || 0);
      const prefHitEl = document.getElementById("t-prefix-hit");
      if (Number.isFinite(prefHitRaw) && prefHitRaw > 0) {
        prefHitEl.textContent = "cache hit: " + formatTokensCompact(prefHitRaw) + " tok";
        prefHitEl.classList.remove("hidden");
      } else {
        prefHitEl.textContent = "";
        prefHitEl.classList.add("hidden");
      }
      const fmt = (stats && stats.pack_format) || (health && health.pack_format) || "local";
      document.getElementById("t-pack-sub").textContent = STATE.nativeRuntimeLoaded
        ? ("Native GPU runtime · format=" + fmt)
        : "Echo / local server mode";

      // Uptime & Requests
      document.getElementById("t-uptime").textContent = formatUptime(stats && stats.uptime_seconds);
      const reqs = Number((stats && stats.total_requests) || 0);
      document.getElementById("t-reqs").textContent = reqs + (reqs === 1 ? " req" : " reqs");
      document.getElementById("t-poll-sub").textContent = "Synced · localhost";
    }

    function syncVisionUI() {
      const visChip = document.getElementById("t-vision-chip");
      const attachBtn = document.getElementById("btn-attach-media");
      const hint = document.getElementById("composer-vision-hint");
      visChip.classList.toggle("hidden", !STATE.hasVision);
      attachBtn.classList.toggle("hidden", !STATE.hasVision);
      hint.innerHTML = STATE.hasVision
        ? 'Vision / Video enabled · drag &amp; drop images or video onto composer'
        : 'OpenAI SSE · <code>/v1/chat/completions</code>';
    }

    async function pollTelemetry() {
      try {
        const [sRes, hRes] = await Promise.all([
          fetch("/v1/invram/stats", { cache: "no-store" }),
          fetch("/health", { cache: "no-store" })
        ]);
        if (!sRes.ok) throw new Error("stats HTTP " + sRes.status);
        const stats = await sRes.json();
        const health = hRes.ok ? await hRes.json() : null;
        updateTelemetryUI(stats, health);
      } catch (_err) {
        const sBadge = document.getElementById("status-badge");
        sBadge.className = "status-badge offline";
        document.getElementById("status-text").textContent = "Disconnected";
        document.getElementById("t-poll-sub").textContent = "Reconnecting...";
      }
    }

    /* Thinking Toggle & Textarea */
    function syncThinkToggle() {
      const cb = document.getElementById("opt-thinking");
      document.getElementById("think-toggle-pill").classList.toggle("active", cb.checked);
    }

    function autoResizeTextarea(el) {
      el.style.height = "auto";
      el.style.height = Math.min(150, Math.max(40, el.scrollHeight)) + "px";
    }

    function handleComposerKey(ev) {
      if (ev.key === "Enter" && !ev.shiftKey) {
        ev.preventDefault();
        sendMessage();
      }
    }

    function useSamplePrompt(text) {
      const inp = document.getElementById("chat-input");
      inp.value = text;
      autoResizeTextarea(inp);
      inp.focus();
    }

    /* Vision / Video Attachments (Drag-and-Drop + File Picker) */
    function handleMediaFiles(fileList) {
      if (!fileList || !fileList.length) return;
      Array.from(fileList).forEach((file) => {
        if (!file.type.startsWith("image/") && !file.type.startsWith("video/")) {
          showToast("Unsupported file type: " + file.name, "warn");
          return;
        }
        const reader = new FileReader();
        reader.onload = () => {
          STATE.attachments.push({
            id: Math.random().toString(36).slice(2, 10),
            name: file.name,
            mime: file.type,
            dataUrl: String(reader.result || "")
          });
          renderAttachments();
        };
        reader.readAsDataURL(file);
      });
      document.getElementById("media-file-input").value = "";
    }

    function removeAttachment(id) {
      STATE.attachments = STATE.attachments.filter((a) => a.id !== id);
      renderAttachments();
    }

    function renderAttachments() {
      const wrap = document.getElementById("media-thumbs");
      if (!STATE.attachments.length) {
        wrap.innerHTML = "";
        wrap.classList.add("hidden");
        return;
      }
      wrap.classList.remove("hidden");
      wrap.innerHTML = STATE.attachments.map((a) => {
        const preview = a.mime.startsWith("video/")
          ? '<video src="' + a.dataUrl + '" muted></video>'
          : '<img src="' + a.dataUrl + '" alt="' + escapeHtml(a.name) + '" />';
        return '<div class="media-thumb">' + preview +
          '<span>' + escapeHtml(a.name.slice(0, 24)) + '</span>' +
          '<button class="media-remove" type="button" onclick="removeAttachment(\'' + a.id + '\')" aria-label="Remove">×</button>' +
          '</div>';
      }).join("");
    }

    function setupDragAndDrop() {
      const zone = document.getElementById("composer-wrap");
      ["dragenter", "dragover"].forEach((evName) => {
        zone.addEventListener(evName, (e) => {
          if (!STATE.hasVision) return;
          e.preventDefault();
          zone.classList.add("drag-over");
        });
      });
      ["dragleave", "drop"].forEach((evName) => {
        zone.addEventListener(evName, (e) => {
          e.preventDefault();
          zone.classList.remove("drag-over");
        });
      });
      zone.addEventListener("drop", (e) => {
        if (!STATE.hasVision) return;
        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
          handleMediaFiles(e.dataTransfer.files);
        }
      });
    }

    /* Streaming Chat Playground */
    function flattenContentForExport(content) {
      if (typeof content === "string") return content;
      if (Array.isArray(content)) {
        return content.map((part) => {
          if (typeof part === "string") return part;
          if (part && part.type === "text") return String(part.text || "");
          if (part && part.type === "image_url") return "[attached media]";
          return "";
        }).filter(Boolean).join("\n");
      }
      return String(content || "");
    }

    function exportChat(format) {
      if (!STATE.messages.length) {
        showToast("No messages to export yet", "warn");
        return;
      }
      const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
      let body = "";
      let mime = "text/plain;charset=utf-8";
      let filename = "invram-chat-" + stamp + ".txt";
      if (format === "json") {
        const payload = {
          model: STATE.model,
          exported_at: new Date().toISOString(),
          messages: STATE.messages.map((m) => ({
            role: m.role,
            content: flattenContentForExport(m.content)
          }))
        };
        body = JSON.stringify(payload, null, 2) + "\n";
        mime = "application/json;charset=utf-8";
        filename = "invram-chat-" + stamp + ".json";
      } else {
        const lines = [
          "# InVRAM Local Chat Export",
          "",
          "- **Model:** `" + STATE.model + "`",
          "- **Exported:** `" + new Date().toISOString() + "`",
          ""
        ];
        STATE.messages.forEach((m) => {
          const roleLabel = m.role === "user" ? "User" : (m.role === "assistant" ? STATE.model : m.role);
          lines.push("## " + roleLabel);
          lines.push("");
          lines.push(flattenContentForExport(m.content));
          lines.push("");
        });
        body = lines.join("\n");
        mime = "text/markdown;charset=utf-8";
        filename = "invram-chat-" + stamp + ".md";
      }
      const blob = new Blob([body], { type: mime });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      showToast("Exported " + filename, "ok");
    }

    function clearChat() {
      if (STATE.isGenerating) stopGeneration();
      STATE.messages = [];
      STATE.attachments = [];
      renderAttachments();
      const feed = document.getElementById("chat-feed");
      feed.innerHTML =
        '<div class="empty-state" id="empty-state">' +
          '<div class="empty-icon">8D</div>' +
          '<h3>Ready on Localhost</h3>' +
          '<p>Stream directly from <code>/v1/chat/completions</code> with live token throughput and collapsible reasoning blocks. Nothing ever leaves this machine.</p>' +
          '<div class="prompt-chips">' +
            '<button class="prompt-chip" type="button" onclick="useSamplePrompt(\'Write a clean, well-typed Python function for binary search with edge-case tests.\')">Python binary search + tests</button>' +
            '<button class="prompt-chip" type="button" onclick="useSamplePrompt(\'Explain why keeping model weights 100% in-VRAM avoids PCIe offload stalls.\')">Why 100% in-VRAM matters</button>' +
            '<button class="prompt-chip" type="button" onclick="useSamplePrompt(\'Return a concise JSON object with keys status, gpu_mode, and context_tokens.\')">Strict JSON test</button>' +
          '</div>' +
        '</div>';
    }

    function appendUserBubble(text, attachments) {
      const empty = document.getElementById("empty-state");
      if (empty) empty.remove();
      const feed = document.getElementById("chat-feed");
      const wrap = document.createElement("div");
      wrap.className = "msg user";

      let mediaHtml = "";
      if (attachments && attachments.length) {
        mediaHtml = '<div class="media-thumbs">' + attachments.map((a) => {
          const el = a.mime.startsWith("video/")
            ? '<video src="' + a.dataUrl + '" muted></video>'
            : '<img src="' + a.dataUrl + '" alt="' + escapeHtml(a.name) + '" />';
          return '<div class="media-thumb">' + el + '<span>' + escapeHtml(a.name.slice(0, 22)) + '</span></div>';
        }).join("") + '</div>';
      }
      wrap.innerHTML =
        '<div class="msg-meta"><span class="msg-role">You</span></div>' +
        '<div class="msg-bubble">' + mediaHtml + (text ? renderMarkdown(text) : "") + '</div>';
      feed.appendChild(wrap);
      feed.scrollTop = feed.scrollHeight;
    }

    function createAssistantBubble() {
      const empty = document.getElementById("empty-state");
      if (empty) empty.remove();
      const feed = document.getElementById("chat-feed");
      const wrap = document.createElement("div");
      wrap.className = "msg assistant";
      wrap.innerHTML =
        '<div class="msg-meta">' +
          '<span class="msg-role">' + escapeHtml(STATE.model) + '</span>' +
          '<span class="msg-speed" data-el="speed">Starting...</span>' +
        '</div>' +
        '<div class="msg-bubble">' +
          '<details class="think-box hidden" data-el="think-box">' +
            '<summary><span class="think-caret">▸</span><span data-el="think-label">Reasoning</span></summary>' +
            '<div class="think-body" data-el="think-body"></div>' +
          '</details>' +
          '<div data-el="content"><span style="color:var(--subtle)">Generating...</span></div>' +
        '</div>';
      feed.appendChild(wrap);
      feed.scrollTop = feed.scrollHeight;
      return {
        root: wrap,
        speedEl: wrap.querySelector('[data-el="speed"]'),
        thinkBox: wrap.querySelector('[data-el="think-box"]'),
        thinkLabel: wrap.querySelector('[data-el="think-label"]'),
        thinkBody: wrap.querySelector('[data-el="think-body"]'),
        contentEl: wrap.querySelector('[data-el="content"]'),
      };
    }

    function splitInlineThink(text) {
      let think = "";
      let main = text;
      const openIdx = main.indexOf("<think>");
      if (openIdx !== -1) {
        const before = main.slice(0, openIdx);
        const rest = main.slice(openIdx + 7);
        const closeIdx = rest.indexOf("</think>");
        if (closeIdx !== -1) {
          think = rest.slice(0, closeIdx);
          main = (before + rest.slice(closeIdx + 8)).trimStart();
        } else {
          think = rest;
          main = before;
        }
      }
      return { think, main };
    }

    function setGeneratingUI(active) {
      STATE.isGenerating = active;
      document.getElementById("btn-send").classList.toggle("hidden", active);
      document.getElementById("btn-stop").classList.toggle("hidden", !active);
    }

    function stopGeneration() {
      if (STATE.abortController) {
        STATE.abortController.abort();
        STATE.abortController = null;
      }
      setGeneratingUI(false);
    }

    async function sendMessage() {
      if (STATE.isGenerating) return;
      const inp = document.getElementById("chat-input");
      const text = inp.value.trim();
      const attachments = STATE.attachments.slice();
      if (!text && !attachments.length) return;

      inp.value = "";
      autoResizeTextarea(inp);
      STATE.attachments = [];
      renderAttachments();

      let userContent;
      if (attachments.length) {
        userContent = [];
        if (text) userContent.push({ type: "text", text: text });
        attachments.forEach((a) => {
          userContent.push({ type: "image_url", image_url: { url: a.dataUrl } });
        });
      } else {
        userContent = text;
      }
      STATE.messages.push({ role: "user", content: userContent });
      appendUserBubble(text, attachments);

      const ui = createAssistantBubble();
      const feed = document.getElementById("chat-feed");
      const enableThinking = document.getElementById("opt-thinking").checked;
      const temperature = Number(document.getElementById("opt-temp").value);
      const maxTokens = Number(document.getElementById("opt-maxtok").value);

      const ctrl = new AbortController();
      STATE.abortController = ctrl;
      setGeneratingUI(true);

      let reasoningAcc = "";
      let contentAcc = "";
      let chunkCount = 0;
      const tStart = performance.now();
      let tFirst = null;
      let usageObj = null;

      const updateBubble = (done) => {
        let showThink = reasoningAcc;
        let showMain = contentAcc;
        if (!showThink && showMain.includes("<think>")) {
          const sp = splitInlineThink(showMain);
          showThink = sp.think;
          showMain = sp.main;
        }
        if (showThink) {
          ui.thinkBox.classList.remove("hidden");
          ui.thinkBody.textContent = showThink;
          ui.thinkLabel.textContent = done ? "Reasoning (click to inspect)" : "Reasoning...";
          if (!done && !showMain) ui.thinkBox.open = true;
        }
        if (showMain) {
          ui.contentEl.innerHTML = renderMarkdown(showMain);
        } else if (done && !showThink) {
          ui.contentEl.innerHTML = '<span style="color:var(--subtle)">(empty response)</span>';
        }
        const elapsedSec = tFirst ? Math.max(0.001, (performance.now() - tFirst) / 1000) : Math.max(0.001, (performance.now() - tStart) / 1000);
        const toks = (usageObj && usageObj.completion_tokens) ? Number(usageObj.completion_tokens) : chunkCount;
        const tokS = toks > 0 ? (toks / elapsedSec) : 0;
        const ttftMs = tFirst ? Math.round(tFirst - tStart) : 0;
        if (done) {
          ui.speedEl.textContent = toks + " tok · " + tokS.toFixed(1) + " tok/s · " + ttftMs + " ms TTFT";
        } else {
          ui.speedEl.textContent = "● " + tokS.toFixed(1) + " tok/s (" + toks + " tok)";
          document.getElementById("t-toks").textContent = tokS.toFixed(1) + " tok/s";
        }
        feed.scrollTop = feed.scrollHeight;
      };

      try {
        const resp = await fetch("/v1/chat/completions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: ctrl.signal,
          body: JSON.stringify({
            model: STATE.model,
            messages: STATE.messages,
            temperature: temperature,
            max_tokens: maxTokens,
            enable_thinking: enableThinking,
            stream: true,
            stream_options: { include_usage: true }
          })
        });
        if (!resp.ok || !resp.body) {
          const errText = await resp.text();
          throw new Error("HTTP " + resp.status + ": " + errText.slice(0, 180));
        }
        const prefHdr = Number(resp.headers.get("X-InVRAM-Prefix-Matched") || 0);
        if (Number.isFinite(prefHdr) && prefHdr > 0) {
          STATE.lastPrefixHit = prefHdr;
          const prefHitEl = document.getElementById("t-prefix-hit");
          prefHitEl.textContent = "cache hit: " + formatTokensCompact(prefHdr) + " tok";
          prefHitEl.classList.remove("hidden");
        }
        const reader = resp.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buf = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const lines = buf.split("\n");
          buf = lines.pop() || "";

          for (const rawLine of lines) {
            const line = rawLine.trim();
            if (!line.startsWith("data:")) continue;
            const payload = line.slice(5).trim();
            if (!payload || payload === "[DONE]") continue;
            let ev;
            try { ev = JSON.parse(payload); } catch (_e) { continue; }
            if (ev.error) {
              throw new Error(ev.error.message || JSON.stringify(ev.error));
            }
            if (ev.usage) usageObj = ev.usage;
            const choice = ev.choices && ev.choices[0];
            const delta = choice && choice.delta;
            if (!delta) continue;
            let gotPiece = false;
            if (delta.reasoning_content) {
              reasoningAcc += delta.reasoning_content;
              gotPiece = true;
            }
            if (delta.content) {
              contentAcc += delta.content;
              gotPiece = true;
            }
            if (gotPiece) {
              if (tFirst === null) tFirst = performance.now();
              chunkCount += 1;
              updateBubble(false);
            }
          }
        }
        if (reasoningAcc && contentAcc) ui.thinkBox.open = false;
        updateBubble(true);
        STATE.messages.push({ role: "assistant", content: contentAcc || "" });
      } catch (err) {
        if (err && err.name === "AbortError") {
          ui.speedEl.textContent = "Stopped";
          if (contentAcc) STATE.messages.push({ role: "assistant", content: contentAcc });
        } else {
          ui.speedEl.textContent = "Error";
          ui.contentEl.innerHTML = '<span style="color:#FDA4AF">' + escapeHtml(err && err.message ? err.message : String(err)) + '</span>';
        }
      } finally {
        STATE.abortController = null;
        setGeneratingUI(false);
        pollTelemetry();
      }
    }

    /* Boot */
    renderClientPanel();
    setupDragAndDrop();
    syncThinkToggle();
    pollTelemetry();
    setInterval(pollTelemetry, 2000);
  </script>
</body>
</html>
"""


def render_dashboard_html(*, model_name: str = "invram-g8d-local", version: str = "") -> str:
    """Render the self-contained, zero-dependency offline HTML dashboard."""
    safe_model = _html.escape(str(model_name or "invram-g8d-local"), quote=True)
    safe_ver = _html.escape(str(version or ""), quote=True)
    boot_json = _json.dumps({"model": str(model_name or "invram-g8d-local"), "version": str(version or "")}).replace(
        "</", "<\\/"
    )
    return (
        _DASHBOARD_TEMPLATE.replace("__MODEL_HTML__", safe_model)
        .replace("__VERSION_HTML__", safe_ver)
        .replace("__BOOT_JSON__", boot_json)
    )
