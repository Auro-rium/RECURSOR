"""Standalone Day 5 sealed 3-way ablation HTML report (showpiece final artifact)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from recursor.ablation.prompts import ARM_LABELS, ARMS
from recursor.reporting_theme import (
    esc,
    fmt_ms,
    fmt_pct,
    fmt_speedup,
    fmt_usd,
    safe_json_for_script,
    theme_css_variables,
)


def _badge(ok: bool, yes_label: str = "PASS", no_label: str = "MISS") -> str:
    cls = "badge ok" if ok else "badge miss"
    return f'<span class="{cls}">{esc(yes_label if ok else no_label)}</span>'


def _status_pills(status_counts: dict[str, int]) -> str:
    order = ("correct", "compile_error", "incorrect", "timeout", "error")
    parts = []
    for k in order:
        cnt = status_counts.get(k, 0)
        if cnt:
            cls = "pill ok" if k == "correct" else "pill warn"
            parts.append(f'<span class="{cls}">{esc(k)}: {cnt}</span>')
    for k, cnt in sorted(status_counts.items()):
        if k not in order and cnt:
            parts.append(f'<span class="pill">{esc(k)}: {cnt}</span>')
    return " ".join(parts) if parts else '<span class="pill">—</span>'


def _family_summary_rows(tasks: list[dict[str, Any]]) -> str:
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        by_fam.setdefault(t.get("family") or "other", []).append(t)

    rows = []
    for fam in sorted(by_fam.keys()):
        items = by_fam[fam]
        n = len(items)
        solved = {}
        skills_hit = sum(1 for t in items if t["arms"]["arm_c_recursor"]["skill_ids_used"])
        for arm in ARMS:
            solved[arm] = sum(1 for t in items if t["arms"][arm]["solved"])
        ratios_cb = []
        ratios_ca = []
        for t in items:
            a_ms = t["arms"]["arm_a_vanilla"]["best_ms"]
            b_ms = t["arms"]["arm_b_hardened"]["best_ms"]
            c_ms = t["arms"]["arm_c_recursor"]["best_ms"]
            if b_ms and c_ms:
                ratios_cb.append(b_ms / c_ms)
            if a_ms and c_ms:
                ratios_ca.append(a_ms / c_ms)

        def _gmean(vs: list[float]) -> float | None:
            import math
            pos = [v for v in vs if v > 0]
            return math.exp(sum(math.log(v) for v in pos) / len(pos)) if pos else None

        rows.append(
            f"""
            <tr>
              <td><strong>{esc(fam)}</strong><div class="mini">{n} held-out tasks</div></td>
              <td>{solved['arm_a_vanilla']}/{n}</td>
              <td>{solved['arm_b_hardened']}/{n}</td>
              <td><strong>{solved['arm_c_recursor']}/{n}</strong></td>
              <td>{esc(fmt_speedup(_gmean(ratios_cb), 3))}</td>
              <td>{esc(fmt_speedup(_gmean(ratios_ca), 3))}</td>
              <td><span class="pill">{skills_hit}/{n} tasks</span></td>
            </tr>
            """
        )
    return "".join(rows)


def render_day5_report(
    metrics: dict[str, Any],
    leakage: dict[str, Any],
    *,
    frozen_manifest: dict[str, Any] | None = None,
    billing_usd: float | None = None,
    out_path: Path,
) -> Path:
    """Render standalone dark-moss + electric-lime Day 5 showpiece HTML report."""
    arms = metrics["arms"]
    paired = metrics["paired"]
    scoreboard = metrics["scoreboard"]
    tasks = metrics["tasks"]
    arm_c = arms["arm_c_recursor"]
    frozen_sha = (frozen_manifest or {}).get("snapshot_sha256", "—")
    gen_metrics = (frozen_manifest or {}).get("metrics", [])

    # Build arm summary cards
    arm_cards_html = []
    for arm in ARMS:
        s = arms[arm]
        accent = "#b6f56e" if arm == "arm_c_recursor" else ("#6be5c4" if arm == "arm_b_hardened" else "#a0afa0")
        arm_cards_html.append(
            f"""
            <div class="card" style="border-top:3px solid {accent}">
              <div class="label">{esc(ARM_LABELS[arm])}</div>
              <div class="big">{s['solved']}/{s['total_tasks']}</div>
              <div class="sub">Solved @ 3 ({esc(fmt_pct(s['solve_rate_at_3'] * 100.0, 1))}) &middot; Geomean vs Ref: <strong>{esc(fmt_speedup(s['geomean_vs_ref']))}</strong></div>
              <div class="meta-row">
                <span>1st-cand (direct): <strong>{s['first_candidate_correct']}/{s['total_tasks']}</strong></span>
                <span>Beats ref: <strong>{s['beats_ref']}/{s['solved'] or 1}</strong></span>
                <span>Regressions vs A: <strong>{s['regressions_vs_arm_a']}</strong></span>
              </div>
              <div class="pill-row">{_status_pills(s.get('status_counts', {}))}</div>
            </div>
            """
        )

    # Build task comparison rows
    task_rows_html = []
    for t in tasks:
        a = t["arms"]["arm_a_vanilla"]
        b = t["arms"]["arm_b_hardened"]
        c = t["arms"]["arm_c_recursor"]
        c_vs_b = (b["best_ms"] / c["best_ms"]) if (b["best_ms"] and c["best_ms"]) else None
        c_vs_a = (a["best_ms"] / c["best_ms"]) if (a["best_ms"] and c["best_ms"]) else None
        skill_tag = "Yes" if c["skill_ids_used"] else "No"

        def _cell(arm_d: dict[str, Any]) -> str:
            if not arm_d["solved"]:
                return f'<span class="fail">unsolved</span><div class="mini">{esc(arm_d["correct_count"])}/3 ok</div>'
            return (
                f'<strong>{esc(fmt_ms(arm_d["best_ms"]))}</strong>'
                f'<div class="mini">{esc(fmt_speedup(arm_d["speedup_vs_ref"]))} vs ref &middot; {esc(arm_d["best_strategy"])}</div>'
            )

        task_rows_html.append(
            f"""
            <tr>
              <td><strong>{esc(t['task_id'])}</strong><div class="mini">{esc(t['title'])}</div></td>
              <td>{esc(t['family'])}<div class="mini">{esc(t['difficulty'])}</div></td>
              <td>{esc(fmt_ms(t['ref_ms']))}<div class="mini">noise {esc(fmt_pct(t['ref_noise_pct']))} &middot; {esc(t.get('batch_id') or '')}</div></td>
              <td>{_cell(a)}</td>
              <td>{_cell(b)}</td>
              <td>{_cell(c)}</td>
              <td>{esc(fmt_speedup(c_vs_b, 2))}</td>
              <td>{esc(fmt_speedup(c_vs_a, 2))}</td>
              <td><span class="pill">{esc(skill_tag)}</span></td>
            </tr>
            """
        )

    scoreboard_rows = [
        ("Held-out solved (Arm C)", f"{arm_c['solved']}/{arm_c['total_tasks']}", "≥ 7/8", scoreboard["heldout_solved_ge_7_of_8"]),
        ("Correctness regressions vs. Arm A", f"{arm_c['regressions_vs_arm_a']}", "0", scoreboard["heldout_regressions_eq_0"]),
        ("Paired speedup C vs. A (jointly solved)", fmt_speedup(paired["c_vs_a"]["geomean_speedup"], 2), "≥ 1.20×", scoreboard["paired_c_vs_a_ge_1_20x"]),
        ("Paired speedup C vs. B (jointly solved)", fmt_speedup(paired["c_vs_b"]["geomean_speedup"], 2), "≥ 1.20×", scoreboard["paired_c_vs_b_ge_1_20x"]),
        ("Aggregate geomean vs. NVIDIA ref", fmt_speedup(arm_c["geomean_vs_ref"], 3), "≥ 1.00×", scoreboard["geomean_vs_ref_ge_1_00x"]),
        ("Held-out leakage audit", f"{len(leakage['findings'])} findings", "0 findings", bool(leakage["ok"])),
    ]
    sb_html = "\n".join(
        f"<tr><td>{esc(name)}</td><td><strong>{esc(val)}</strong></td><td class='muted'>{esc(target)}</td><td>{_badge(ok)}</td></tr>"
        for name, val, target, ok in scoreboard_rows
    )

    chart_data = safe_json_for_script(
        {
            "tasks": [
                {
                    "task_id": t["task_id"],
                    "family": t["family"],
                    "a": t["arms"]["arm_a_vanilla"]["speedup_vs_ref"],
                    "b": t["arms"]["arm_b_hardened"]["speedup_vs_ref"],
                    "c": t["arms"]["arm_c_recursor"]["speedup_vs_ref"],
                }
                for t in tasks
            ],
            "dev_curve": [
                {
                    "gen": f"G{m['generation']}",
                    "solved": m["solved"],
                    "single": m["single_gen_geomean"],
                    "floor": m["incumbent_floor_geomean"],
                }
                for m in gen_metrics
            ],
        }
    )

    inf_errors = len(metrics.get("inference_errors") or [])

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RECURSOR Day 5 — Sealed 8-Task 3-Way Held-Out Ablation</title>
<style>
{theme_css_variables()}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; background: var(--bg); color: var(--text);
  font-family: var(--sans); line-height: 1.5; padding: 32px 24px 64px;
}}
.wrap {{ max-width: 1220px; margin: 0 auto; }}
.topnav {{
  display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 24px;
  font-family: var(--mono); font-size: 12px;
}}
.topnav a {{
  color: var(--muted); text-decoration: none; padding: 6px 12px;
  border: 1px solid var(--line); border-radius: 999px; background: var(--panel);
}}
.topnav a.active, .topnav a:hover {{ color: var(--green); border-color: var(--green); }}
.eyebrow {{ color: var(--green); font-family: var(--mono); font-size: 12px; letter-spacing: 0.12em; text-transform: uppercase; }}
h1 {{ margin: 8px 0 6px; font-size: 34px; letter-spacing: -0.02em; }}
.subtitle {{ color: var(--muted); max-width: 860px; margin: 0 0 22px; }}
.banner {{
  background: var(--panel); border: 1px solid var(--line); border-left: 4px solid var(--green);
  border-radius: 10px; padding: 14px 18px; margin-bottom: 24px;
  font-family: var(--mono); font-size: 12px; color: var(--muted);
  display: flex; flex-wrap: wrap; gap: 18px; justify-content: space-between;
}}
.banner strong {{ color: var(--text); }}
.grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; margin-bottom: 20px; }}
.grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; margin-bottom: 20px; }}
.card {{
  background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 18px 20px;
}}
.card .label {{ font-size: 12px; font-family: var(--mono); color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }}
.card .big {{ font-size: 38px; font-weight: 700; margin: 6px 0 4px; color: var(--text); }}
.card .sub {{ color: var(--muted); font-size: 14px; }}
.card .meta-row {{ display: flex; flex-wrap: wrap; gap: 14px; margin-top: 12px; font-size: 12px; color: var(--muted); font-family: var(--mono); }}
.pill-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }}
section {{ margin-top: 28px; }}
h2 {{ font-size: 19px; margin: 0 0 12px; letter-spacing: -0.01em; }}
.panel {{ background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 18px; overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ padding: 10px 10px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }}
th {{ color: var(--muted); font-family: var(--mono); font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; }}
tr:last-child td {{ border-bottom: none; }}
.mini {{ color: var(--muted); font-size: 11px; font-family: var(--mono); margin-top: 2px; }}
.fail {{ color: var(--red); font-family: var(--mono); font-size: 12px; }}
.muted {{ color: var(--muted); }}
.pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; border: 1px solid var(--line); font-family: var(--mono); font-size: 11px; color: var(--teal); }}
.pill.ok {{ color: var(--green); border-color: rgba(182, 245, 110, 0.35); }}
.pill.warn {{ color: var(--amber); border-color: rgba(239, 188, 121, 0.35); }}
.badge {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-family: var(--mono); font-size: 11px; font-weight: 600; }}
.badge.ok {{ background: rgba(182, 245, 110, 0.14); color: var(--green); border: 1px solid rgba(182, 245, 110, 0.4); }}
.badge.miss {{ background: rgba(241, 160, 146, 0.14); color: var(--red); border: 1px solid rgba(241, 160, 146, 0.4); }}
svg text {{ font-family: var(--mono); fill: var(--muted); font-size: 11px; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 18px; font-family: var(--mono); font-size: 12px; color: var(--muted); margin-bottom: 10px; }}
.dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }}
footer {{ margin-top: 32px; color: var(--muted); font-size: 12px; font-family: var(--mono); border-top: 1px solid var(--line); padding-top: 16px; }}
</style>
</head>
<body>
<div class="wrap">
  <nav class="topnav">
    <a href="day1-report.html">Day 1</a>
    <a href="day2-report.html">Day 2</a>
    <a href="day3-report.html">Day 3</a>
    <a href="day4-report.html">Day 4</a>
    <a href="day5-report.html" class="active">Day 5</a>
    <a href="usage-report.html">Usage</a>
    <a href="explainer.html">Explainer</a>
  </nav>

  <div class="eyebrow">RECURSOR &middot; Day 5 &middot; The Unseen Exam &middot; Final Report</div>
  <h1>Sealed 8-Task 3-Way Held-Out Ablation</h1>
  <p class="subtitle">
    Matched, blinded, interleaved Tesla T4 (SM 7.5, CUDA 13.0) evaluation across all 8 previously unseen held-out tasks
    (3 candidates per task per arm = {metrics['total_candidates']} evaluated candidates + matched fresh NVIDIA references in the same batch).
  </p>

  <div class="banner">
    <span>Frozen Gen 5 SHA-256: <strong>{esc(frozen_sha[:16])}…</strong></span>
    <span>GPU Time: <strong>{esc(f"{metrics['gpu_seconds_total']/60.0:.2f} min")} ({metrics['gpu_batches']} batches)</strong></span>
    <span>Day 5 Inference Spend: <strong>{esc(fmt_usd(billing_usd))}</strong></span>
    <span>Inference Errors: <strong>{inf_errors}</strong></span>
    <span>Leakage Audit: <strong>{'CLEAN (0 findings)' if leakage['ok'] else f"{len(leakage['findings'])} FINDINGS"}</strong></span>
  </div>

  <div class="grid-3">
    {''.join(arm_cards_html)}
  </div>

  <section>
    <h2>Sunday Scoreboard (Locked Targets)</h2>
    <div class="panel">
      <table>
        <thead><tr><th>Criterion</th><th>Measured</th><th>Target</th><th>Status</th></tr></thead>
        <tbody>{sb_html}</tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>Paired Speedup Matrix (Jointly Solved Tasks)</h2>
    <div class="grid-3">
      <div class="card">
        <div class="label">C vs. A (Total RECURSOR Gain)</div>
        <div class="big">{esc(fmt_speedup(paired['c_vs_a']['geomean_speedup'], 3))}</div>
        <div class="sub">{paired['c_vs_a']['jointly_solved']} joint tasks &middot; W/T/L: {paired['c_vs_a']['wins']}/{paired['c_vs_a']['ties']}/{paired['c_vs_a']['losses']}</div>
        <div class="mini">median: {esc(fmt_speedup(paired['c_vs_a']['median_speedup'], 3))}</div>
      </div>
      <div class="card">
        <div class="label">B vs. A (Harness Rules Only)</div>
        <div class="big">{esc(fmt_speedup(paired['b_vs_a']['geomean_speedup'], 3))}</div>
        <div class="sub">{paired['b_vs_a']['jointly_solved']} joint tasks &middot; W/T/L: {paired['b_vs_a']['wins']}/{paired['b_vs_a']['ties']}/{paired['b_vs_a']['losses']}</div>
        <div class="mini">median: {esc(fmt_speedup(paired['b_vs_a']['median_speedup'], 3))}</div>
      </div>
      <div class="card">
        <div class="label">C vs. B (Isolated Skill Transfer)</div>
        <div class="big">{esc(fmt_speedup(paired['c_vs_b']['geomean_speedup'], 3))}</div>
        <div class="sub">{paired['c_vs_b']['jointly_solved']} joint tasks &middot; W/T/L: {paired['c_vs_b']['wins']}/{paired['c_vs_b']['ties']}/{paired['c_vs_b']['losses']}</div>
        <div class="mini">median: {esc(fmt_speedup(paired['c_vs_b']['median_speedup'], 3))}</div>
      </div>
    </div>
  </section>

  <section>
    <h2>Speedup vs. Matched NVIDIA Reference (Per Held-Out Task)</h2>
    <div class="panel">
      <div class="legend">
        <span><span class="dot" style="background:#a0afa0"></span>A — Vanilla Haiku</span>
        <span><span class="dot" style="background:#6be5c4"></span>B — Hardened Harness</span>
        <span><span class="dot" style="background:#b6f56e"></span>C — RECURSOR (Frozen G5)</span>
        <span>Dashed line = 1.00× reference parity</span>
      </div>
      <svg id="barChart" viewBox="0 0 1140 310" width="100%" height="310" role="img" aria-label="Per-task speedup vs matched NVIDIA reference"></svg>
    </div>
  </section>

  <section class="grid-2">
    <div>
      <h2>Family-Level Breakdown (Skill Transfer Check)</h2>
      <div class="panel">
        <table>
          <thead><tr><th>Family</th><th>A</th><th>B</th><th>C</th><th>C/B</th><th>C/A</th><th>Skill Applied</th></tr></thead>
          <tbody>{_family_summary_rows(tasks)}</tbody>
        </table>
      </div>
    </div>
    <div>
      <h2>Dev Evolution Curve (G0 → Frozen G5)</h2>
      <div class="panel">
        <div class="legend">
          <span><span class="dot" style="background:#6be5c4"></span>Single-Gen Geomean</span>
          <span><span class="dot" style="background:#b6f56e"></span>Incumbent Floor Geomean</span>
        </div>
        <svg id="devChart" viewBox="0 0 520 220" width="100%" height="220" role="img" aria-label="Dev evolution curve G0 to G5"></svg>
      </div>
    </div>
  </section>

  <section>
    <h2>Per-Task Breakdown (8 Sealed Held-Out Tasks)</h2>
    <div class="panel">
      <table>
        <thead>
          <tr>
            <th>Task</th><th>Family</th><th>Matched Ref</th>
            <th>Arm A (Vanilla)</th><th>Arm B (Hardened)</th><th>Arm C (RECURSOR)</th>
            <th>C / B</th><th>C / A</th><th>Skill</th>
          </tr>
        </thead>
        <tbody>{''.join(task_rows_html)}</tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>Audit &amp; Reproducibility</h2>
    <div class="panel">
      <div class="meta-row" style="display:flex;flex-wrap:wrap;gap:24px;font-family:var(--mono);font-size:12px;color:var(--muted);">
        <span>Frozen Gen 5 hash: <strong style="color:var(--text)">{esc(frozen_sha)}</strong></span>
        <span>Leakage scan files: <strong style="color:var(--text)">{leakage.get('files_scanned', 0)}</strong></span>
        <span>Leakage findings: <strong style="color:var(--green)">{len(leakage['findings'])}</strong></span>
        <span>Sanitized replay: <strong style="color:var(--text)">runs/day5/replay.json</strong></span>
      </div>
    </div>
  </section>

  <footer>
    Model: anthropic/claude-haiku-5-5 (fresh stateless threads, memory off, web_search off). Hardware: NVIDIA Tesla T4 (SM 7.5, CUDA 13.0).
    Blinded interleaved batches; zero raw held-out prompts persisted in reports, replay bundles, or SQLite.
  </footer>
</div>

<script>
const DATA = {chart_data};
(function renderBars() {{
  const svg = document.getElementById("barChart");
  const W = 1140, H = 310, padL = 54, padR = 20, padT = 18, padB = 48;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const tasks = DATA.tasks;
  let maxV = 1.5;
  tasks.forEach(t => [t.a, t.b, t.c].forEach(v => {{ if (v && v > maxV) maxV = v; }}));
  maxV = Math.ceil(maxV * 4) / 4;
  const ns = "http://www.w3.org/2000/svg";
  const el = (tag, attrs) => {{
    const n = document.createElementNS(ns, tag);
    Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v));
    return n;
  }};
  const y = v => padT + plotH - (v / maxV) * plotH;
  [0, 0.5, 1.0, maxV].forEach(tick => {{
    if (tick > maxV) return;
    const yy = y(tick);
    svg.appendChild(el("line", {{ x1: padL, x2: W - padR, y1: yy, y2: yy, stroke: tick === 1.0 ? "#b6f56e" : "#303e30", "stroke-dasharray": tick === 1.0 ? "5 4" : "none", "stroke-opacity": tick === 1.0 ? 0.7 : 1 }}));
    const tx = el("text", {{ x: padL - 8, y: yy + 4, "text-anchor": "end" }});
    tx.textContent = tick.toFixed(2) + "×";
    svg.appendChild(tx);
  }});
  const gw = plotW / tasks.length;
  const bw = Math.min(26, (gw - 24) / 3);
  const colors = {{ a: "#a0afa0", b: "#6be5c4", c: "#b6f56e" }};
  tasks.forEach((t, i) => {{
    const cx = padL + i * gw + gw / 2;
    const startX = cx - (bw * 3 + 6) / 2;
    ["a", "b", "c"].forEach((k, j) => {{
      const v = t[k];
      if (!v) return;
      const h = Math.max(2, (v / maxV) * plotH);
      const rect = el("rect", {{ x: startX + j * (bw + 3), y: y(v), width: bw, height: h, fill: colors[k], rx: 3 }});
      const title = el("title", {{}});
      title.textContent = `${{t.task_id}} (${{k.toUpperCase()}}): ${{v.toFixed(3)}}× vs ref`;
      rect.appendChild(title);
      svg.appendChild(rect);
    }});
    const lbl = el("text", {{ x: cx, y: H - 24, "text-anchor": "middle", fill: "#eef3ea" }});
    lbl.textContent = t.task_id.replace("CUDA/", "#");
    svg.appendChild(lbl);
    const fl = el("text", {{ x: cx, y: H - 8, "text-anchor": "middle", "font-size": "9" }});
    fl.textContent = t.family.split("_")[0];
    svg.appendChild(fl);
  }});
}})();

(function renderDevCurve() {{
  const svg = document.getElementById("devChart");
  const pts = DATA.dev_curve || [];
  if (!pts.length) return;
  const W = 520, H = 220, padL = 44, padR = 16, padT = 16, padB = 34;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const ns = "http://www.w3.org/2000/svg";
  const el = (tag, attrs) => {{
    const n = document.createElementNS(ns, tag);
    Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v));
    return n;
  }};
  const x = i => padL + (i / Math.max(1, pts.length - 1)) * plotW;
  const y = v => padT + plotH - ((v - 0.4) / 1.0) * plotH;
  [0.5, 1.0, 1.25].forEach(t => {{
    const yy = y(t);
    svg.appendChild(el("line", {{ x1: padL, x2: W - padR, y1: yy, y2: yy, stroke: t === 1.0 ? "#b6f56e" : "#303e30", "stroke-dasharray": t === 1.0 ? "4 4" : "none", "stroke-opacity": t === 1.0 ? 0.55 : 1 }}));
    const tx = el("text", {{ x: padL - 6, y: yy + 4, "text-anchor": "end" }});
    tx.textContent = t.toFixed(2) + "×";
    svg.appendChild(tx);
  }});
  const drawLine = (key, color) => {{
    const d = pts.map((p, i) => `${{i === 0 ? "M" : "L"}} ${{x(i).toFixed(1)}} ${{y(p[key]).toFixed(1)}}`).join(" ");
    svg.appendChild(el("path", {{ d, fill: "none", stroke: color, "stroke-width": 2.4 }}));
    pts.forEach((p, i) => {{
      const c = el("circle", {{ cx: x(i), cy: y(p[key]), r: 3.5, fill: color }});
      const ti = el("title", {{}});
      ti.textContent = `${{p.gen}} (${{key}}): ${{p[key].toFixed(3)}}× (${{p.solved}}/12)`;
      c.appendChild(ti);
      svg.appendChild(c);
    }});
  }};
  drawLine("single", "#6be5c4");
  drawLine("floor", "#b6f56e");
  pts.forEach((p, i) => {{
    const tx = el("text", {{ x: x(i), y: H - 10, "text-anchor": "middle" }});
    tx.textContent = p.gen;
    svg.appendChild(tx);
  }});
}})();
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    out_path.chmod(0o644)
    return out_path
