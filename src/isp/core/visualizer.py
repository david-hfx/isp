"""Pipeline stage visualizer.

Generates a self-contained HTML page showing how each ISP stage transforms
the image, with per-stage thumbnails, before/after comparisons, and inline
resource/power/temperature charts.

Zero new dependencies — uses only cv2 (already a project dependency) for
PNG encoding, and Python stdlib for HTML generation.
"""

import base64
import html
import json


def _array_to_thumbnail(arr, max_width=300):
    """Convert a numpy array to a base64 PNG thumbnail.

    For 2D Bayer arrays: renders as uint8 grayscale.
    For 3D RGB arrays: renders as uint8 color.
    """
    import numpy as np

    if arr is None or not hasattr(arr, "shape"):
        return None

    arr = arr.copy()
    if arr.dtype == np.uint16:
        arr = (arr.astype(np.float32) / arr.max() * 255).astype(np.uint8)
    elif arr.dtype == np.float32 or arr.dtype == np.float64:
        if arr.max() > 1.0:
            arr = arr / arr.max()
        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)

    if len(arr.shape) == 3 and arr.shape[2] == 3:
        arr = arr[:, :, ::-1]

    h, w = arr.shape[:2]
    if w > max_width:
        scale = max_width / w
        new_w = max_width
        new_h = int(h * scale)
        import cv2
        arr = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    import cv2
    _, buf = cv2.imencode(".png", arr)
    return base64.b64encode(buf).decode("ascii")


def _bayer_to_preview(raw, pattern="RGGB", max_width=300):
    """Generate a simple debayered preview of a Bayer RAW array for display."""
    import numpy as np

    if raw is None or not hasattr(raw, "shape") or len(raw.shape) != 2:
        return None

    raw_f = raw.astype(np.float32)
    if raw_f.max() > 0:
        raw_f = raw_f / raw_f.max()

    H, W = raw_f.shape

    offsets = {
        "RGGB": ((0, 0), (0, 1), (1, 0), (1, 1)),
        "GRBG": ((0, 1), (0, 0), (1, 1), (1, 0)),
        "GBRG": ((1, 0), (1, 1), (0, 0), (0, 1)),
        "BGGR": ((1, 1), (1, 0), (0, 1), (0, 0)),
    }
    r_off, g1_off, g2_off, b_off = offsets.get(pattern, offsets["RGGB"])

    R = np.zeros((H, W), np.float32)
    G = np.zeros((H, W), np.float32)
    B = np.zeros((H, W), np.float32)

    R[r_off[0]::2, r_off[1]::2] = raw_f[r_off[0]::2, r_off[1]::2]
    G[g1_off[0]::2, g1_off[1]::2] = raw_f[g1_off[0]::2, g1_off[1]::2]
    G[g2_off[0]::2, g2_off[1]::2] = raw_f[g2_off[0]::2, g2_off[1]::2]
    B[b_off[0]::2, b_off[1]::2] = raw_f[b_off[0]::2, b_off[1]::2]

    from scipy.ndimage import uniform_filter
    R = uniform_filter(R, size=2)
    G = uniform_filter(G, size=2)
    B = uniform_filter(B, size=2)

    rgb = np.clip(np.stack([R, G, B], axis=-1), 0, 1)
    return _array_to_thumbnail((rgb * 255).astype(np.uint8), max_width)


def _safe_div(a, b):
    return a / b if b else 0


class PipelineVisualizer:
    """Generate a self-contained HTML page visualizing ISP pipeline stages."""

    def __init__(self):
        pass

    def generate_html(self, intermediates, trace, output_path,
                      title="ISP Pipeline Visualization",
                      resolution=None, bit_depth=None, bayer_pattern=None):
        """Generate HTML and write to output_path."""
        html_content = self._build_html(
            intermediates, trace, title, resolution, bit_depth, bayer_pattern
        )
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        return output_path

    def _build_html(self, intermediates, trace, title, resolution, bit_depth, bayer_pattern):
        stage_cards = self._build_stage_cards(intermediates, trace)
        resource_charts = self._build_resource_charts(trace)
        summary = self._build_summary(trace)

        return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{html.escape(title)}</title>
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0d1117; color: #c9d1d9; line-height: 1.6; }}
.header {{ background: #161b22; border-bottom: 1px solid #30363d; padding: 24px 32px; }}
.header h1 {{ font-size: 24px; color: #58a6ff; }}
.header .meta {{ font-size: 13px; color: #8b949e; margin-top: 8px; display: flex; gap: 24px; flex-wrap: wrap; }}
.container {{ max-width: 1400px; margin: 0 auto; padding: 24px 16px; }}
.section-title {{ font-size: 18px; color: #f0f6fc; margin: 32px 0 16px; padding-bottom: 8px; border-bottom: 1px solid #21262d; }}
.pipeline-flow {{ display: flex; gap: 16px; overflow-x: auto; padding: 16px 0; scroll-behavior: smooth; }}
.pipeline-flow::-webkit-scrollbar {{ height: 6px; }}
.pipeline-flow::-webkit-scrollbar-thumb {{ background: #30363d; border-radius: 3px; }}
.stage-card {{ flex: 0 0 320px; background: #161b22; border: 1px solid #30363d; border-radius: 8px; overflow: hidden; }}
.stage-card.fe {{ border-left: 3px solid #58a6ff; }}
.stage-card.be {{ border-left: 3px solid #3fb950; }}
.stage-card.raw {{ border-left: 3px solid #d2a8ff; }}
.card-header {{ padding: 12px 16px; display: flex; justify-content: space-between; align-items: center; }}
.card-header .name {{ font-weight: 600; font-size: 15px; }}
.card-header .badge {{ font-size: 11px; padding: 2px 8px; border-radius: 12px; font-weight: 500; }}
.badge-fe {{ background: rgba(88,166,255,0.15); color: #58a6ff; }}
.badge-be {{ background: rgba(63,185,80,0.15); color: #3fb950; }}
.badge-raw {{ background: rgba(210,168,255,0.15); color: #d2a8ff; }}
.arrow {{ display: flex; align-items: center; font-size: 24px; color: #484f58; flex-shrink: 0; }}
.card-images {{ padding: 0 16px 12px; }}
.card-images .label {{ font-size: 11px; color: #8b949e; margin-bottom: 4px; text-transform: uppercase; letter-spacing: 0.5px; }}
.card-images img {{ width: 100%; border-radius: 4px; border: 1px solid #21262d; display: block; }}
.card-images .bayer-badge {{ font-size: 10px; color: #d2a8ff; background: rgba(210,168,255,0.1); padding: 1px 6px; border-radius: 8px; display: inline-block; margin-bottom: 6px; }}
.card-detail {{ padding: 8px 16px 12px; font-size: 12px; color: #8b949e; }}
.card-detail summary {{ cursor: pointer; color: #58a6ff; font-size: 12px; }}
.card-detail table {{ width: 100%; margin-top: 8px; border-collapse: collapse; }}
.card-detail td {{ padding: 2px 8px 2px 0; font-size: 11px; }}
.card-detail td:first-child {{ color: #6e7681; white-space: nowrap; }}
.card-skipped {{ opacity: 0.5; }}
.card-skipped .skip-tag {{ color: #f0883e; font-size: 11px; }}

.charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 24px; }}
.chart-box {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 20px; }}
.chart-box h3 {{ font-size: 14px; color: #f0f6fc; margin-bottom: 16px; }}

.summary-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 24px; }}
.summary-item {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; text-align: center; }}
.summary-item .value {{ font-size: 22px; font-weight: 700; color: #f0f6fc; }}
.summary-item .label {{ font-size: 11px; color: #8b949e; margin-top: 4px; }}

.footer {{ text-align: center; padding: 32px; font-size: 12px; color: #484f58; }}
</style>
</head>
<body>
<div class="header">
  <h1>{html.escape(title)}</h1>
  <div class="meta">
    {self._meta_items(resolution, bit_depth, bayer_pattern, len(trace))}
  </div>
</div>
<div class="container">
  <div class="summary-grid">{summary}</div>
  <h2 class="section-title">Pipeline Flow</h2>
  <div class="pipeline-flow">{stage_cards}</div>
  <h2 class="section-title">Resource Charts</h2>
  <div class="charts">{resource_charts}</div>
</div>
<div class="footer">ISP Pipeline Simulator &mdash; Generated visualization</div>
</body>
</html>"""

    def _meta_items(self, resolution, bit_depth, bayer_pattern, trace_count):
        items = []
        if resolution:
            items.append(f'<span>Resolution: {resolution[0]}x{resolution[1]}</span>')
        if bit_depth:
            items.append(f'<span>Bit depth: {bit_depth}</span>')
        if bayer_pattern:
            items.append(f'<span>Bayer: {bayer_pattern}</span>')
        items.append(f'<span>Stages: {trace_count}</span>')
        return "\n    ".join(items)

    def _build_stage_cards(self, intermediates, trace):
        trace_by_name = {}
        for e in trace:
            trace_by_name[e.name] = e

        prev_name = None
        cards = []

        module_names = ["input"] + [
            name for name in self._module_order()
            if name in intermediates
        ]

        for i, name in enumerate(module_names):
            info = intermediates.get(name)
            if info is None:
                continue
            event = trace_by_name.get(name)

            cards.append(self._render_card(name, info, event, prev_name, intermediates))
            prev_name = name

            if i < len(module_names) - 1:
                cards.append('<div class="arrow">→</div>')

        return "\n".join(cards)

    def _module_order(self):
        return [
            "blc", "dpc", "lsc", "raw_awb", "rawnr",
            "demosaic", "false_color", "awb", "ccm", "dg",
            "gamma", "chroma_denoise", "sharpen", "tone_mapping",
        ]

    def _render_card(self, name, info, event, prev_name, intermediates):
        is_input = name == "input"
        stage = "raw" if is_input else info.get("stage", "FE").lower()
        css_class = "fe" if stage == "fe" else ("be" if stage == "be" else "raw")
        badge_class = "badge-fe" if stage == "fe" else ("badge-be" if stage == "be" else "badge-raw")

        skipped = event is not None and event.skipped
        card_class = f"stage-card {css_class}"
        if skipped:
            card_class += " card-skipped"

        display_name = name.upper() if not is_input else "RAW INPUT"
        stage_label = "RAW" if stage == "raw" else stage.upper()

        html = f'<div class="{card_class}">'
        html += f'<div class="card-header"><span class="name">{display_name}</span>'
        html += f'<span class="badge {badge_class}">{stage_label}</span></div>'

        if skipped:
            html += '<div class="card-images"><span class="skip-tag">Skipped (thermal)</span></div>'

        if is_input:
            preview_b64 = self._raw_preview(info)
            if preview_b64:
                html += '<div class="card-images">'
                html += '<div class="label">Input RAW (Bayer grayscale)</div>'
                html += f'<img src="data:image/png;base64,{preview_b64}" alt="RAW input">'
                html += '</div>'
        elif info.get("is_bayer"):
            preview_b64 = self._raw_preview(info)
            if preview_b64:
                html += '<div class="card-images">'
                html += '<span class="bayer-badge">Bayer RAW</span>'
                html += '<div class="label">Output</div>'
                html += f'<img src="data:image/png;base64,{preview_b64}" alt="{name} output">'
                html += '</div>'
        else:
            thumb_b64 = _array_to_thumbnail(info["data"])
            if thumb_b64:
                html += '<div class="card-images">'
                html += '<div class="label">Output</div>'
                html += f'<img src="data:image/png;base64,{thumb_b64}" alt="{name} output">'
                html += '</div>'

        html += '<div class="card-detail">'
        html += '<details>'
        html += f'<summary>Details</summary><table>'
        html += f'<tr><td>Shape</td><td>{info.get("shape", "-")}</td></tr>'
        html += f'<tr><td>Dtype</td><td>{info.get("dtype", "-")}</td></tr>'
        rng = info.get("range")
        if rng and rng[0] is not None:
            html += f'<tr><td>Range</td><td>[{rng[0]:.4f}, {rng[1]:.4f}]</td></tr>'
        if event is not None:
            html += f'<tr><td>Time</td><td>{event.elapsed_ms:.2f} ms</td></tr>'
            ops = getattr(event, "ops_per_frame", None) or getattr(event, "ops", 0) or 0
            bw = getattr(event, "bytes_per_frame", None) or getattr(event, "bandwidth_bytes", 0) or 0
            pwr = getattr(event, "avg_power_mw", None) or getattr(event, "power_mw", 0) or 0
            html += f'<tr><td>Ops</td><td>{ops:,}</td></tr>'
            html += f'<tr><td>Bandwidth</td><td>{bw:,} bytes</td></tr>'
            html += f'<tr><td>Power</td><td>{pwr:.2f} mW</td></tr>'
            temp = getattr(event, "temperature_c", None)
            if temp is not None:
                html += f'<tr><td>Temp</td><td>{temp:.2f} °C</td></tr>'
            dvfs = getattr(event, "dvfs", None)
            if dvfs:
                html += f'<tr><td>DVFS</td><td>{dvfs}</td></tr>'
        html += '</table></details>'
        html += '</div>'

        html += '</div>'
        return html

    def _raw_preview(self, info):
        data = info.get("data")
        if data is None:
            return None
        import numpy as np
        raw = data.astype(np.float32)
        if raw.max() > 0:
            raw = raw / raw.max()
        return _array_to_thumbnail((raw * 255).astype(np.uint8))

    def _build_summary(self, trace):
        if not trace:
            return ""

        total_ops = sum(getattr(e, "ops_per_frame", None) or e.ops or 0 for e in trace)
        total_bytes = sum(getattr(e, "bytes_per_frame", None) or e.bandwidth_bytes or 0 for e in trace)
        total_power = sum(getattr(e, "avg_power_mw", None) or e.power_mw or 0 for e in trace)
        total_time = sum(e.elapsed_ms for e in trace)
        last_temp = None
        last_dvfs = "-"
        for e in reversed(trace):
            t = getattr(e, "temperature_c", None)
            if t is not None:
                last_temp = t
                break
        for e in reversed(trace):
            d = getattr(e, "dvfs", None)
            if d:
                last_dvfs = d
                break

        items = [
            ("Modules", str(len([e for e in trace if not e.skipped]))),
            ("Total Ops", f"{total_ops:,}"),
            ("Bandwidth", f"{total_bytes:,} bytes"),
            ("Avg Power", f"{total_power:.2f} mW"),
            ("Total Time", f"{total_time:.2f} ms"),
            ("Temperature", f"{last_temp:.2f} °C" if last_temp else "-"),
            ("DVFS", last_dvfs),
            ("Skipped", str(len([e for e in trace if e.skipped]))),
        ]
        return "\n".join(
            f'<div class="summary-item"><div class="value">{val}</div><div class="label">{label}</div></div>'
            for label, val in items
        )

    def _build_resource_charts(self, trace):
        if not trace:
            return '<div class="chart-box"><h3>No trace data</h3></div>'

        names = [e.name.upper() for e in trace]
        ops_vals = [getattr(e, "ops_per_frame", None) or e.ops or 0 for e in trace]
        bw_vals = [getattr(e, "bytes_per_frame", None) or e.bandwidth_bytes or 0 for e in trace]
        pwr_vals = [getattr(e, "avg_power_mw", None) or e.power_mw or 0 for e in trace]

        charts = []
        charts.append(self._bar_chart_svg("Operations per Frame", names, ops_vals, "#58a6ff", "ops"))
        charts.append(self._bar_chart_svg("Bandwidth per Frame (bytes)", names, bw_vals, "#3fb950", "bytes"))
        charts.append(self._bar_chart_svg("Power per Module (mW)", names, pwr_vals, "#f0883e", "mW"))

        return "\n".join(charts)

    def _bar_chart_svg(self, title, names, values, color, unit):
        if not values or max(values) == 0:
            return f'<div class="chart-box"><h3>{html.escape(title)}</h3><p style="color:#8b949e">No data</p></div>'

        import math
        max_val = max(values) or 1
        bar_h = 20
        gap = 4
        chart_w = 600
        label_w = 130
        val_w = 100
        bars_x = label_w + 10
        bars_area_w = chart_w - bars_x - val_w - 10
        total_h = len(names) * (bar_h + gap) + 40
        chart_h = max(total_h, 200)

        h = 10
        scale = bars_area_w / max_val

        bars_svg = []
        for i, (name, val) in enumerate(zip(names, values)):
            y = 30 + i * (bar_h + gap)
            bw = max(val * scale, 1)

            if val > max_val * 0.1:
                val_text = f"{val:,.0f} {unit}"
                text_x = bars_x + bw + 6
                text_anchor = "start"
            else:
                val_text = f"{val:,.0f} {unit}"
                text_x = bars_x + bw - 6
                text_anchor = "end"

            bars_svg.append(
                f'<text x="{label_w}" y="{y + 14}" text-anchor="end" '
                f'fill="#8b949e" font-size="11">{html.escape(name)}</text>'
            )
            bars_svg.append(
                f'<rect x="{bars_x}" y="{y}" width="{bw:.1f}" height="{bar_h}" '
                f'fill="{color}" rx="3" opacity="0.85"/>'
            )
            bars_svg.append(
                f'<text x="{text_x}" y="{y + 14}" text-anchor="{text_anchor}" '
                f'fill="#c9d1d9" font-size="10">{val_text}</text>'
            )

        return f"""<div class="chart-box">
<h3>{html.escape(title)}</h3>
<svg viewBox="0 0 {chart_w} {chart_h}" width="100%" style="max-height:{chart_h}px">
{"".join(bars_svg)}
</svg>
</div>"""
