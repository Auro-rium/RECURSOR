"""Shared dark-moss + electric-lime report theme and safe HTML helpers for RECURSOR."""

from __future__ import annotations

import html
import json
from typing import Any

THEME_TOKENS: dict[str, str] = {
    "bg": "#111611",
    "panel": "#191f19",
    "panel2": "#1f271f",
    "line": "#303e30",
    "green": "#b6f56e",
    "teal": "#6be5c4",
    "amber": "#efbc79",
    "red": "#f1a092",
    "muted": "#a0afa0",
    "text": "#eef3ea",
}


def theme_css_variables() -> str:
    """Return canonical CSS custom properties shared across Day 1-5 reports."""
    lines = [":root {"]
    for key, val in THEME_TOKENS.items():
        lines.append(f"  --{key}: {val};")
    lines.append('  --sans: "Inter", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;')
    lines.append('  --mono: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, Menlo, monospace;')
    lines.append("}")
    return "\n".join(lines)


def esc(value: Any) -> str:
    """Escape arbitrary values for safe HTML interpolation."""
    return html.escape("" if value is None else str(value), quote=True)


def safe_json_for_script(payload: Any) -> str:
    """Serialize JSON safely for inline ``<script>`` tags."""
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    return raw.replace("</", "<\\/").replace("<!--", "<\\!--")


def fmt_ms(value: float | int | None, digits: int = 4) -> str:
    if value is None or isinstance(value, bool):
        return "—"
    return f"{float(value):.{digits}f} ms"


def fmt_speedup(value: float | int | None, digits: int = 3) -> str:
    if value is None or isinstance(value, bool):
        return "—"
    return f"{float(value):.{digits}f}×"


def fmt_pct(value: float | int | None, digits: int = 1) -> str:
    if value is None or isinstance(value, bool):
        return "—"
    return f"{float(value):.{digits}f}%"


def fmt_usd(value: float | int | None, digits: int = 4) -> str:
    if value is None or isinstance(value, bool):
        return "—"
    return f"${float(value):.{digits}f}"
