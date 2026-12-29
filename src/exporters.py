"""Exporters for CliffNet AI: Speedscope 0.1.0 JSON, Standalone HTML Repo Report, PR Markdown & Badges."""

from __future__ import annotations

import html
import json
import urllib.parse
from typing import Any, Dict, List, Optional

CLASS_COLORS = {
    "O(1)": "#34d399",
    "O(log n)": "#22d3ee",
    "O(n)": "#a3e635",
    "O(n log n)": "#38bdf8",
    "O(n^2)": "#f59e0b",
    "O(n**2)": "#f59e0b",
    "O(n^3)": "#fb7185",
    "O(n**3)": "#fb7185",
    "O(2^n)": "#ef4444",
    "O(2**n)": "#ef4444",
    "O(n!)": "#dc2626",
}


def contract_to_speedscope(contract: Dict[str, Any], *, profile_name: str = "cliffnet-blame", unit: str = "none") -> Dict[str, Any]:
    """Converts a strict v4 JSON contract (with line blame shares) into a Speedscope 0.1.0 sampled profile.

    Can be drag-and-dropped straight into https://www.speedscope.app/ for interactive flamegraph inspection.
    """
    blame = contract.get("blame") or []
    tc = (contract.get("time") or {}).get("class", "O(n)")
    sc = (contract.get("space") or {}).get("class", "O(n)")
    frames: List[Dict[str, Any]] = [
        {"name": f"root [{tc} time / {sc} space]"},
    ]
    samples: List[List[int]] = []
    weights: List[float] = []

    if not blame:
        samples.append([0])
        weights.append(1.0)
    else:
        for item in blame:
            ln = int(item.get("line", 1))
            role = item.get("role", "contributing")
            cls = item.get("class", tc)
            share = max(0.001, float(item.get("share", 0.0)))
            res = item.get("resource", "time")
            idx = len(frames)
            frames.append({
                "name": f"L{ln} ({role}, {res}, {cls})",
                "line": ln,
            })
            samples.append([0, idx])
            weights.append(round(share * 1000.0, 2))

    total = round(sum(weights), 2) or 1.0
    return {
        "$schema": "https://www.speedscope.app/file-format-schema.json",
        "version": "0.1.0",
        "exporter": "cliffnet-ai@4.2.0",
        "name": profile_name,
        "activeProfileIndex": 0,
        "shared": {"frames": frames},
        "profiles": [{
            "type": "sampled",
            "name": f"{profile_name} ({tc})",
            "unit": unit,
            "startValue": 0,
            "endValue": total,
            "samples": samples,
            "weights": weights,
        }],
    }


def scan_results_to_speedscope(results: List[Dict[str, Any]], *, profile_name: str = "cliffnet-repo-scan") -> Dict[str, Any]:
    """Converts multi-file repository scan rows into a Speedscope 0.1.0 flamegraph ranked by scaling weight."""
    frames: List[Dict[str, Any]] = [{"name": "repository"}]
    samples: List[List[int]] = []
    weights: List[float] = []
    for row in results:
        if "error" in row:
            continue
        f_rel = str(row.get("file", "unknown")).replace("\\", "/")
        big_o = str(row.get("big_o", "O(n)"))
        alpha = float(row.get("alpha", 1.0))
        # Projected relative cost weight at N=1,000 (log-clamped so O(2^n) does not hide O(n^2))
        w = max(1.0, min(1e6, 10.0 ** (min(alpha, 3.0) * 1.5)))
        idx = len(frames)
        frames.append({"name": f"{f_rel} [{big_o}, α={alpha:.2f}]", "file": f_rel, "line": 1})
        samples.append([0, idx])
        weights.append(round(w, 2))
    if not samples:
        samples.append([0])
        weights.append(1.0)
    return {
        "$schema": "https://www.speedscope.app/file-format-schema.json",
        "version": "0.1.0",
        "exporter": "cliffnet-ai@4.2.0",
        "name": profile_name,
        "activeProfileIndex": 0,
        "shared": {"frames": frames},
        "profiles": [{
            "type": "sampled",
            "name": profile_name,
            "unit": "none",
            "startValue": 0,
            "endValue": round(sum(weights), 2),
            "samples": samples,
            "weights": weights,
        }],
    }


def make_shields_badge(worst_big_o: str, *, passing: bool = True) -> Dict[str, str]:
    """Generates Shields.io badge URL and Markdown snippet for a repository README."""
    status_label = worst_big_o if passing else f"{worst_big_o} FAIL"
    color = "a3e635" if passing and worst_big_o in {"O(1)", "O(log n)", "O(n)"} else (
        "22d3ee" if passing and worst_big_o == "O(n log n)" else (
            "f59e0b" if passing else "fb7185"
        )
    )
    msg = urllib.parse.quote(status_label.replace("-", "--").replace(" ", "_"))
    url = f"https://img.shields.io/badge/CliffNet_Complexity-{msg}-{color}.svg"
    md = f"[![CliffNet Complexity]({url})](https://tarang18.github.io/cliffnet-ai/)"
    return {"url": url, "markdown": md}


def build_pr_comment_markdown(
    scan_results: List[Dict[str, Any]],
    failed: List[Dict[str, Any]],
    *,
    fail_above: Optional[str] = None,
    diff_report: Optional[Dict[str, Any]] = None,
) -> str:
    """Renders a clean sticky GitHub PR comment Markdown report with `<!-- cliffnet-ai-bot -->` marker."""
    valid = [r for r in scan_results if "error" not in r]
    status = "FAILED" if failed or (diff_report and diff_report.get("regressions")) else "PASSED"
    emoji = "🚨" if status == "FAILED" else "✅"
    lines = [
        "<!-- cliffnet-ai-bot -->",
        f"## {emoji} CliffNet AI Complexity Report — `{status}`",
        "",
        f"Scanned **{len(valid)}** Python files"
        + (f" · gate threshold: `{fail_above}`" if fail_above else "")
        + f" · threshold breaches: **{len(failed)}**",
        "",
    ]
    if diff_report:
        regs = diff_report.get("regressions", [])
        imps = diff_report.get("improvements", [])
        lines.append(f"**Baseline comparison:** {len(regs)} regression(s) · {len(imps)} improvement(s)")
        lines.append("")
        if regs:
            lines.append("### Regressions vs Baseline")
            lines.append("| File | Baseline | Current | Δα |")
            lines.append("|---|---|---|---|")
            for rg in regs[:15]:
                lines.append(f"| `{rg['file']}` | `{rg['before']}` | **`{rg['after']}`** | `{rg['delta_alpha']:+.2f}` |")
            lines.append("")

    worst = sorted(valid, key=lambda r: (-float(r.get("alpha", 0.0)), str(r.get("file", ""))))[:12]
    lines.append("### Top Hotspots")
    lines.append("| File | Big-O | α | β | CC | MI | Status |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    fail_set = {r["file"] for r in failed}
    for r in worst:
        st = "FAIL" if r["file"] in fail_set else "PASS"
        lines.append(
            f"| `{r['file'].replace(chr(92), '/')}` | `{r['big_o']}` | {r['alpha']:.2f} | {r['beta']:.2f} | "
            f"{r['cc']} | {r['mi']} | {st} |"
        )
    lines.append("")
    lines.append("_Powered by [CliffNet AI](https://tarang18.github.io/cliffnet-ai/) — offline scaling-law analysis._")
    return "\n".join(lines)


def render_html_repo_report(
    results: List[Dict[str, Any]],
    *,
    title: str = "CliffNet AI — Repository Complexity Report",
    history: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Generates a self-contained dark-mode HTML complexity explorer report (zero external CDN deps)."""
    valid = [r for r in results if "error" not in r]
    counts: Dict[str, int] = {}
    for r in valid:
        counts[r["big_o"]] = counts.get(r["big_o"], 0) + 1
    max_cnt = max(1, max(counts.values(), default=1))
    order = ["O(1)", "O(log n)", "O(n)", "O(n log n)", "O(n^2)", "O(n^3)", "O(2^n)"]

    bars_html = []
    for cls in order:
        c = counts.get(cls, 0)
        if c == 0 and cls in {"O(n^3)", "O(2^n)"}:
            continue
        pct = (c / max_cnt) * 100.0
        col = CLASS_COLORS.get(cls, "#a3e635")
        bars_html.append(
            f'<div class="bar-row"><span class="mono">{html.escape(cls)}</span>'
            f'<div class="track"><div class="fill" style="width:{pct:.1f}%;background:{col}"></div></div>'
            f'<span class="mono" style="text-align:right">{c}</span></div>'
        )

    rows_html = []
    for r in sorted(valid, key=lambda x: (-float(x.get("alpha", 0.0)), str(x.get("file", "")))):
        col = CLASS_COLORS.get(r["big_o"], "#eef3f8")
        fp = html.escape(str(r["file"]).replace("\\", "/"))
        rows_html.append(
            f'<tr><td class="mono">{fp}</td>'
            f'<td class="mono" style="color:{col};font-weight:700">{html.escape(r["big_o"])}</td>'
            f'<td class="mono">{float(r["alpha"]):.2f}</td>'
            f'<td class="mono">{float(r["beta"]):.2f}</td>'
            f'<td class="mono">{int(r["cc"])}</td>'
            f'<td class="mono">{float(r["mi"]):.1f}</td>'
            f'<td>{html.escape(str(r["risk"]).upper())}</td></tr>'
        )

    # Trend SVG from history snapshots if supplied
    trend_svg = ""
    if history and len(history) >= 1:
        W, H, pL, pR, pT, pB = 640, 150, 42, 18, 18, 28
        vals = [float(h.get("avg_alpha", 0.0)) for h in history]
        y_hi = max(2.2, max(vals) + 0.3)
        x_step = (W - pL - pR) / max(1, len(vals) - 1)
        pts = [
            f"{(pL + i * x_step):.1f},{(H - pB - (v / y_hi) * (H - pT - pB)):.1f}"
            for i, v in enumerate(vals)
        ]
        dots = "".join(
            f'<circle cx="{(pL + i * x_step):.1f}" cy="{(H - pB - (v / y_hi) * (H - pT - pB)):.1f}" r="4" fill="#a3e635"/>'
            for i, v in enumerate(vals)
        )
        trend_svg = (
            f'<section class="card"><h2>Longitudinal Trend (Average α Across Commits)</h2>'
            f'<svg viewBox="0 0 {W} {H}" style="width:100%;max-width:720px;background:#06090e;border-radius:10px;border:1px solid #233043">'
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="#a3e635" stroke-width="2.5"/>{dots}'
            f'<text x="{pL}" y="{pT}" fill="#22d3ee" font-size="10" font-family="monospace">Avg α (n={len(history)} snapshots)</text>'
            f'<text x="{pL}" y="{H - 8}" fill="#8ea1b7" font-size="9" font-family="monospace">{html.escape(str(history[0].get("commit", ""))[:7])}</text>'
            f'<text x="{W - pR}" y="{H - 8}" text-anchor="end" fill="#8ea1b7" font-size="9" font-family="monospace">{html.escape(str(history[-1].get("commit", ""))[:7])}</text>'
            f'</svg></section>'
        )

    payload_json = html.escape(json.dumps(counts))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{html.escape(title)}</title>
<style>
body{{margin:0;background:#080c12;color:#eef3f8;font-family:system-ui,-apple-system,sans-serif;line-height:1.5}}
.wrap{{max-width:1080px;margin:0 auto;padding:28px 18px 56px}}
h1{{margin:0 0 6px;font-size:24px}} h2{{margin:0 0 10px;font-size:13px;letter-spacing:.07em;text-transform:uppercase;color:#8ea1b7}}
.sub{{color:#8ea1b7;margin:0 0 22px;font-size:13px}}
.card{{background:#0f1620;border:1px solid #233043;border-radius:16px;padding:18px;margin-bottom:16px}}
.mono{{font-family:ui-monospace,Consolas,monospace;font-size:12px}}
.bar-row{{display:grid;grid-template-columns:86px 1fr 44px;gap:10px;align-items:center;margin-bottom:7px}}
.track{{height:10px;background:#06090e;border-radius:999px;overflow:hidden}}
.fill{{height:100%;border-radius:999px}}
table{{width:100%;border-collapse:collapse;font-size:12.5px}} th,td{{padding:8px 10px;border-bottom:1px solid #233043;text-align:left}}
th{{font-size:10.5px;text-transform:uppercase;color:#8ea1b7}} .tw{{overflow-x:auto}}
input#q{{background:#06090e;color:#eef3f8;border:1px solid #233043;border-radius:10px;padding:8px 12px;width:280px;max-width:100%;margin-bottom:10px}}
</style></head><body><div class="wrap">
<h1>{html.escape(title)}</h1>
<p class="sub">Scanned <strong>{len(valid)}</strong> files · Generated offline by CliffNet AI (counts: <span class="mono">{payload_json}</span>)</p>
<section class="card"><h2>Big-O Distribution</h2>{''.join(bars_html)}</section>
{trend_svg}
<section class="card"><h2>All Files (Sortable by Hotspot α)</h2>
<input id="q" placeholder="Filter file path or Big-O..." oninput="for(const r of document.querySelectorAll('#tb tr'))r.style.display=r.innerText.toLowerCase().includes(this.value.toLowerCase())?'':'none'"/>
<div class="tw"><table><thead><tr><th>File</th><th>Big-O</th><th>α</th><th>β</th><th>CC</th><th>MI</th><th>Risk</th></tr></thead>
<tbody id="tb">{''.join(rows_html)}</tbody></table></div></section>
</div></body></html>"""
