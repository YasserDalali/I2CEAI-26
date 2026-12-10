#!/usr/bin/env python3
"""Build the paper README sheets: light/dark SVG+PNG in docs/readme, plus README.md.

Anatomy (one sheet per band, in the order a reviewer reads):
  header -> 01 the claim -> 02 the method -> 03 the result -> 04 the limits -> footer
Every number comes from readme.json, which is transcribed from the paper itself.
A value that has not been measured is drawn as PENDING, never as a number.
"""
import base64, html, io, json, math, re, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W, PAD = 1000, 32
FONTS = {"m": ("YD Mono", "GeistMono-Regular.ttf", "GeistMono-Bold.ttf"),
         "s": ("YD Sans", "InstrumentSans-Regular.ttf", "InstrumentSans-Regular.ttf"),
         "d": ("YD Display", "BricolageGrotesque-Bold.ttf", "BricolageGrotesque-Bold.ttf")}
THEMES = {
 "light": dict(bg="#ffffff", ink="#111827", soft="#4b5563", faint="#6b7280", rule="#d1d5db", accent="#dc2626"),
 "dark":  dict(bg="#0d1117", ink="#e6edf3", soft="#9ca3af", faint="#8b949e", rule="#30363d", accent="#f87171"),
}
CHARW = {"m": 0.60, "s": 0.50, "d": 0.54}
USED = {}


def esc(s): return html.escape(str(s), quote=False)


def tw(s, size, font="m", bold=False, ls=0.0):
    return len(str(s)) * size * CHARW[font] * (1.06 if bold else 1.0) + len(str(s)) * ls


def wrap(s, size, maxw, font="s", bold=False):
    words, lines, cur = str(s).split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if tw(t, size, font, bold) <= maxw or not cur:
            cur = t
        else:
            lines.append(cur); cur = w
    if cur:
        lines.append(cur)
    return lines


def fit(s, size, maxw, font="s", bold=False):
    if tw(s, size, font, bold) <= maxw:
        return s
    out = str(s)
    while out and tw(out + "…", size, font, bold) > maxw:
        out = out[:-1]
    return out.rstrip() + "…"


def T(x, y, s, size=13, cls="ink", font="m", weight=None, anchor=None, ls=None):
    bold = weight in ("600", "700")
    USED.setdefault((font, "700" if bold else "400"), set()).update(str(s))
    a = f'x="{x:.1f}" y="{y:.1f}" font-size="{size}" class="{font} {cls}"'
    if weight:
        a += f' font-weight="{weight}"'
    if anchor:
        a += f' text-anchor="{anchor}"'
    if ls:
        a += f' letter-spacing="{ls}"'
    return f"<text {a}>{esc(s)}</text>"


def subset_woff(path, chars):
    from fontTools import subset as ft_subset
    from fontTools.ttLib import TTFont
    font = TTFont(str(path))
    opts = ft_subset.Options()
    opts.flavor = "woff"
    opts.notdef_outline = True
    sub = ft_subset.Subsetter(options=opts)
    sub.populate(text="".join(sorted(chars)))
    sub.subset(font)
    font.flavor = "woff"
    buf = io.BytesIO()
    font.save(buf)
    return base64.b64encode(buf.getvalue()).decode()


def font_faces():
    out = []
    for key, (fam, reg, bold) in FONTS.items():
        for fname, wght in ((reg, 400), (bold, 700)):
            p = ROOT / "fonts" / fname
            chars = USED.get((key, "700" if wght == 700 else "400"), set())
            if not p.exists() or not chars:
                continue
            b64 = subset_woff(p, chars)
            out.append(f'@font-face{{font-family:"{fam}";font-weight:{wght};src:url(data:font/woff;base64,{b64}) format("woff")}}')
    return "\n".join(out)


def css(t):
    return f"""<style>/*FONTS*/
.m{{font-family:"YD Mono",monospace}} .s{{font-family:"YD Sans",sans-serif}} .d{{font-family:"YD Display",sans-serif}}
.ink{{fill:{t['ink']}}} .soft{{fill:{t['soft']}}} .faint{{fill:{t['faint']}}} .acc{{fill:{t['accent']}}}
</style>"""


def svg_open(t, h, label, w=W):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" fill="none" role="img" aria-label="{esc(label)}">',
            css(t), f'<rect width="{w}" height="{h}" fill="{t["bg"]}"/>']


def rule(t, x1, y, x2, op=1):
    return f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y:.1f}" stroke="{t["rule"]}" opacity="{op}"/>'


def section(t, num, title, path):
    h = 84
    o = svg_open(t, h, f"{num:02d} {title}")
    n = f"{num:02d}"
    o.append(T(PAD, 60, n, 44, "ink", font="s", weight="700"))
    x = PAD + tw(n, 44, "s", True) + 20
    o.append(T(x, 52, title.upper(), 13, "ink", ls=4))
    x2 = x + tw(title.upper(), 13, "m", False, 4) + 24
    p = f"~/{num:02d}-{path}"
    o.append(rule(t, x2, 47, W - PAD - tw(p, 11, "m", False, 1.5) - 24))
    o.append(T(W - PAD, 52, p, 11, "faint", anchor="end", ls=1.5))
    o.append("</svg>")
    return "\n".join(o)


# ---------------------------------------------------------------- header
def header(t, D):
    lede = wrap(D["lede"], 17, W - 2 * PAD, "s")
    tsize = next((s for s in (50, 46, 42, 38, 34) if tw(D["title"], s, "s", True) <= W - 2 * PAD), 32)
    tlines = wrap(D["title"], tsize, W - 2 * PAD, "s", True)
    y = 108
    h = y + (len(tlines) - 1) * (tsize + 6) + 42 + len(lede) * 26 + 22 + 26 + len(D["rows"]) * 24 + 14
    o = svg_open(t, h, "Paper: " + D["title"])
    o.append(T(PAD, 34, D["kicker"], 11, "faint", ls=2.5))
    o.append(T(W - PAD, 34, D["right"], 11, "faint", anchor="end", ls=2.5))
    for line in tlines:
        o.append(T(PAD, y, line, tsize, "ink", font="s", weight="700")); y += tsize + 6
    y = y - (tsize + 6) + 42
    for line in lede:
        o.append(T(PAD, y, line, 17, "soft", font="s")); y += 26
    y += 22
    o.append(rule(t, PAD, y, W - PAD)); y += 26
    for label, val in D["rows"]:
        o.append(T(PAD, y, label.upper(), 10, "faint", ls=2))
        o.append(T(PAD + 150, y, fit(val, 12.5, W - 2 * PAD - 150, "m"), 12.5, "ink"))
        y += 24
    o.append("</svg>")
    return "\n".join(o)


# ---------------------------------------------------------------- 01 claim
def claim(t, D):
    C = D["claim"]
    qlines = wrap(C["question"], 27, W - 2 * PAD, "s", True)
    cells = C["cells"]
    colw = (W - 2 * PAD - 2 * 26) / 3
    cell_lines = [(k, wrap(v, 13.5, colw, "s")) for k, v in cells]
    cellh = max(len(l) for _, l in cell_lines) * 20
    notel = wrap(C.get("note", ""), 11.5, W - 2 * PAD, "m")
    y0 = 24 + len(qlines) * 34 + 18
    yc = y0 + 30
    ynote = yc + 24 + cellh + 26
    h = int(ynote + len(notel) * 16 + 10)
    o = svg_open(t, h, "Claim: " + C["question"])
    y = 24
    for line in qlines:
        o.append(T(PAD, y + 22, line, 27, "ink", font="s", weight="700")); y += 34
    o.append(rule(t, PAD, y0, W - PAD))
    for i, (k, lines) in enumerate(cell_lines):
        x = PAD + i * (colw + 26)
        o.append(T(x, yc, k.upper(), 9.5, "faint", ls=1.8))
        for j, ln in enumerate(lines):
            o.append(T(x, yc + 24 + j * 20, ln, 13.5, "soft", font="s"))
    for j, ln in enumerate(notel):
        o.append(T(PAD, ynote + j * 16, ln, 11.5, "faint"))
    o.append("</svg>")
    return "\n".join(o)


# ---------------------------------------------------------------- 02 method
def method(t, D):
    M = D["method"]
    stages = M["stages"]
    n = len(stages)
    gap = 30
    bw = (W - 2 * PAD - gap * (n - 1)) / n
    bh = 108
    cells = M["cells"]
    cw = (W - 2 * PAD - 3 * 24) / 4
    cell_lines = [(k, wrap(v, 12.5, cw, "s")) for k, v in cells]
    cellh = max(len(l) for _, l in cell_lines) * 19
    y0 = 40
    ymid = y0 + bh + 34
    ylab = ymid + 28
    ynote = ylab + 22 + cellh + 30
    h = int(ynote + 18)
    o = svg_open(t, h, "Method: " + M["title"])
    o.append(T(PAD, 20, M["title"].upper(), 10.5, "faint", ls=2))
    for i, (num, name, sub) in enumerate(stages):
        x = PAD + i * (bw + gap)
        acc = i == M.get("decisive", -1)
        stroke = t["accent"] if acc else t["rule"]
        o.append(f'<rect x="{x:.1f}" y="{y0:.1f}" width="{bw:.1f}" height="{bh}" rx="3" fill="none" stroke="{stroke}" stroke-width="{1.4 if acc else 1}"/>')
        o.append(T(x + 14, y0 + 26, num, 11, "acc" if acc else "faint", weight="700", ls=1.5))
        o.append(T(x + 14, y0 + 50, fit(name, 14.5, bw - 28, "s", True), 14.5, "ink", font="s", weight="700"))
        for j, ln in enumerate(wrap(sub, 11, bw - 26, "m")[:3]):
            o.append(T(x + 14, y0 + 72 + j * 15, ln, 11, "soft"))
        if i < n - 1:
            ax = x + bw + 7
            o.append(f'<line x1="{ax:.1f}" y1="{y0 + bh/2:.1f}" x2="{x + bw + gap - 11:.1f}" y2="{y0 + bh/2:.1f}" stroke="{t["rule"]}"/>')
            o.append(f'<path d="M{x + bw + gap - 11:.1f} {y0 + bh/2 - 3.5:.1f} L{x + bw + gap - 4:.1f} {y0 + bh/2:.1f} L{x + bw + gap - 11:.1f} {y0 + bh/2 + 3.5:.1f}" stroke="{t["rule"]}" fill="none"/>')
    o.append(rule(t, PAD, ymid, W - PAD)); 
    for i, (k, lines) in enumerate(cell_lines):
        x = PAD + i * (cw + 24)
        o.append(T(x, ylab, k.upper(), 9.5, "faint", ls=1.8))
        for j, ln in enumerate(lines):
            o.append(T(x, ylab + 24 + j * 19, ln, 12.5, "soft", font="s"))
    if M.get("note"):
        o.append(T(PAD, ynote, fit(M["note"], 11.5, W - 2 * PAD, "m"), 11.5, "faint"))
    o.append("</svg>")
    return "\n".join(o)


# ---------------------------------------------------------------- 03 result
def result(t, D):
    R = D["result"]
    bars = R["bars"]
    rowh = 46
    barmax = W - PAD - 96 - 300
    vmax = R.get("scale_max") or max([b.get("value") or 0 for b in bars] + [0.0001])
    head = 26
    barsy = head + 26
    mat = R.get("matrix") or {"cols": [], "rows": []}
    math = 26 + len(mat["rows"]) * 24 + 10 if mat["rows"] else 0
    delta = 34 + 22 + 18 if R.get("delta") else 0
    notel = len(wrap(R.get("note", ""), 11, W - 2 * PAD, "m"))
    h = barsy + len(bars) * rowh + 26 + delta + (20 + math if math else 0) + 24 + notel * 16 + 8
    o = svg_open(t, h, "Result: " + R["title"])
    o.append(T(PAD, 20, R["title"].upper(), 10.5, "faint", ls=2))
    o.append(T(W - PAD, 20, fit(R.get("metric", ""), 11, 420, "m"), 11, "faint", anchor="end", ls=1))
    # axis
    o.append(rule(t, 300, barsy - 12, 300 + barmax, 0.7))
    o.append(T(300, barsy - 18, "0", 9.5, "faint"))
    o.append(T(300 + barmax, barsy - 18, R.get("axis_max", ""), 9.5, "faint", anchor="end"))
    y = barsy
    for i, b in enumerate(bars):
        o.append(T(PAD, y + 15, b["label"], 13.5, "ink", font="s", weight="700"))
        if b.get("sub"):
            o.append(T(PAD, y + 31, fit(b["sub"], 10.5, 250, "m"), 10.5, "faint"))
        acc = i == R.get("highlight", -1)
        if b.get("value") is None:
            o.append(f'<rect x="300" y="{y + 4:.1f}" width="{barmax}" height="16" rx="2" fill="none" stroke="{t["rule"]}" stroke-dasharray="4 4"/>')
            o.append(T(300 + 10, y + 16, "PENDING — NOT YET MEASURED", 10, "faint", ls=1.2))
        else:
            w = max(2.0, barmax * (b["value"] / vmax))
            fill = t["accent"] if acc else t["rule"]
            o.append(f'<rect x="300" y="{y + 4:.1f}" width="{w:.1f}" height="16" rx="2" fill="{fill}"/>')
            o.append(T(300 + barmax + 12, y + 17, b.get("display") or f"{b['value']:.4f}", 12.5,
                       "acc" if acc else "ink", weight="700" if acc else None))
        y += rowh
    y += 4
    if R.get("delta"):
        o.append(rule(t, PAD, y, W - PAD, 0.6)); y += 26
        o.append(T(PAD, y + 24, R["delta"], 32, "acc", font="d", weight="700"))
        o.append(T(PAD + tw(R["delta"], 32, "d", True) + 24, y + 22, fit(R.get("delta_sub", ""), 12, 520, "m"), 12, "soft"))
        y += 34 + 22
    if math:
        y += 14
        o.append(rule(t, PAD, y, W - PAD, 0.6)); y += 26
        colx = [PAD + 300] + [PAD + 300 + 150 * i for i in range(1, len(mat["cols"]) + 1)]
        for i, c in enumerate(mat["cols"]):
            o.append(T(colx[i], y, c.upper(), 9.5, "faint", ls=1.5))
        y += 22
        for row in mat["rows"]:
            o.append(T(PAD, y, row[0], 11.5, "ink"))
            for i, v in enumerate(row[1:]):
                o.append(T(colx[i], y, v, 11.5, "faint" if v.upper().startswith("PENDING") else "soft"))
            y += 24
        y += 6
    if R.get("note"):
        for j, ln in enumerate(wrap(R["note"], 11, W - 2 * PAD, "m")):
            o.append(T(PAD, y + 20 + j * 16, ln, 11, "faint"))
    o.append("</svg>")
    return "\n".join(o)


# ---------------------------------------------------------------- 04 limits
def limits(t, D):
    L = D["limits"]
    items = L["items"]
    rows = []
    for i, (k, v) in enumerate(items, 1):
        rows.append((i, k, wrap(v, 13, W - 2 * PAD - 40, "s")))
    y = 52
    body = []
    for i, k, lines in rows:
        body.append(T(PAD, y, f"{i:02d}", 11, "faint", weight="700", ls=1))
        body.append(T(PAD + 40, y, k, 13.5, "ink", font="s", weight="700"))
        for j, ln in enumerate(lines):
            body.append(T(PAD + 40, y + 22 + j * 20, ln, 13, "soft", font="s"))
        y += 22 + len(lines) * 20 + 20
    status_lines = wrap(L.get("status", ""), 11.5, W - 2 * PAD, "m")
    ystatus = y + 6
    h = int(ystatus + 22 + len(status_lines) * 16 + 10)
    o = svg_open(t, h, "Limits: " + "; ".join(k for _, k, _ in rows))
    o.append(T(PAD, 20, L["title"].upper(), 10.5, "faint", ls=2))
    o += body
    o.append(rule(t, PAD, ystatus, W - PAD, 0.6))
    for j, ln in enumerate(status_lines):
        o.append(T(PAD, ystatus + 22 + j * 16, ln, 11.5, "faint"))
    o.append("</svg>")
    return "\n".join(o)


# ---------------------------------------------------------------- footer
def footer(t, D):
    F = D["footer"]
    links = F.get("links") or []
    h = 84
    o = svg_open(t, h, "Status: " + F["status"])
    o.append(rule(t, PAD, 12, W - PAD))
    o.append(f'<circle cx="{PAD+4}" cy="38" r="4" fill="{t["accent"]}"/>')
    o.append(T(PAD + 18, 42, "STATUS — " + F["status"].upper(), 11, "ink", ls=2.5))
    o.append(T(W - PAD, 42, fit(F["note"], 11, 520, "m"), 11, "faint", anchor="end"))
    if links:
        x = PAD
        for label, path in links:
            s = f"{label} {path}"
            o.append(T(x, 70, s, 10.5, "faint"))
            x += tw(s, 10.5, "m") + 22
    o.append("</svg>")
    return "\n".join(o)


# ---------------------------------------------------------------- diagrams
def diagram(t, D):
    """Draw one architecture diagram from the spec in readme.json["diagrams"]."""
    G = D["diagram"]
    nodes = {n["id"]: n for n in G["nodes"]}
    rl, ac = t["rule"], t["accent"]
    h = int(G.get("height", 320))
    o = svg_open(t, h, "Diagram: " + G["title"])
    o.append(T(PAD, 20, G["title"].upper(), 10.5, "faint", ls=2))
    if G.get("right"):
        o.append(T(W - PAD, 20, fit(G["right"], 11, 460, "m"), 11, "faint", anchor="end", ls=1))
    for n in G["nodes"]:
        x, y, w, bh = n["x"], n["y"], n["w"], n["h"]
        kind = n.get("kind", "")
        acc = kind == "accent"
        stroke = ac if acc else rl
        dash = ' stroke-dasharray="4 4"' if kind == "ghost" else ""
        sw = 1.4 if acc else 1
        o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{bh}" rx="3" fill="none" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        if n.get("tag"):
            o.append(T(x + 12, y + 17, n["tag"].upper(), 9, "acc" if acc else "faint", ls=1.6))
        ly = y + (31 if n.get("tag") else 24)
        o.append(T(x + 12, ly, fit(n["label"], 13.5, w - 24, "s", True), 13.5, "ink", font="s", weight="700"))
        for j, ln in enumerate(wrap(n.get("sub", ""), 10.5, w - 24, "m")[:3]):
            o.append(T(x + 12, ly + 18 + j * 14, ln, 10.5, "soft"))
    for a in G.get("arrows", []):
        pn, qn = nodes[a["from"]], nodes[a["to"]]

        def anc(n, side):
            x, y, w, bh = n["x"], n["y"], n["w"], n["h"]
            return {"r": (x + w, y + bh / 2), "l": (x, y + bh / 2),
                    "t": (x + w / 2, y), "b": (x + w / 2, y + bh)}[side]

        x1, y1 = anc(pn, a.get("from_side", "r"))
        x2, y2 = anc(qn, a.get("to_side", "l"))
        dash = ' stroke-dasharray="4 4"' if a.get("style") == "dashed" else ""
        o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{rl}"{dash}/>')
        ang = math.atan2(y2 - y1, x2 - x1)
        ln_, wd = 7.5, 3.4
        bx, by = x2 - ln_ * math.cos(ang), y2 - ln_ * math.sin(ang)
        px, py = -math.sin(ang) * wd, math.cos(ang) * wd
        o.append(f'<path d="M{x2:.1f} {y2:.1f} L{bx + px:.1f} {by + py:.1f} L{bx - px:.1f} {by - py:.1f} Z" fill="{rl}"/>')
        if a.get("label"):
            o.append(T((x1 + x2) / 2, (y1 + y2) / 2 - 7, a["label"], a.get("label_size", 9.5),
                       a.get("label_cls", "faint"), anchor="middle"))
    notes = G.get("notes") or []
    if notes:
        ny = h - 12 - (len(notes) - 1) * 16
        o.append(rule(t, PAD, ny - 20, W - PAD, 0.6))
        for j, ln in enumerate(notes):
            o.append(T(PAD, ny + j * 16, fit(ln, 11, W - 2 * PAD, "m"), 11, "faint"))
    o.append("</svg>")
    return "\n".join(o)


# ---------------------------------------------------------------- assembly
def pic(name, alt, ext="png"):
    return (f'<picture><source media="(prefers-color-scheme: dark)" srcset="docs/readme/dark/{name}.{ext}"/>'
            f'<img src="docs/readme/light/{name}.{ext}" width="100%" alt="{esc(alt)}"/></picture>')


def render_pngs(sheets):
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        print("no chrome, PNGs skipped")
        return
    for theme in THEMES:
        for name, _ in sheets:
            src = ROOT / "docs" / "readme" / theme / f"{name}.svg"
            svg = src.read_text()
            w, h = map(int, re.search(r'viewBox="0 0 (\d+) (\d+)"', svg).groups())
            tmp = Path(tempfile.mkdtemp())
            page = tmp / "p.html"
            page.write_text(f'<!doctype html><meta charset="utf-8"><body style="margin:0">{svg}</body>')
            png = tmp / "p.png"
            subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
                            f"--user-data-dir={tmp}/prof", "--virtual-time-budget=400",
                            "--force-device-scale-factor=2", f"--window-size={w},{h}",
                            f"--screenshot={png}", page.as_uri()], check=True, capture_output=True)
            shutil.copy(png, src.with_suffix(".png"))
    print("rendered PNGs")


def main():
    D = json.loads((ROOT / "readme.json").read_text())
    sheets = [("header", lambda t: header(t, D)),
              ("s01", lambda t: section(t, 1, "the claim", "the-claim")),
              ("claim", lambda t: claim(t, D)),
              ("s02", lambda t: section(t, 2, "the method", "the-method")),
              ("method", lambda t: method(t, D)),
              ("d0", lambda t: diagram(t, {"diagram": D["diagrams"][0]})),
              ("d1", lambda t: diagram(t, {"diagram": D["diagrams"][1]})),
              ("d2", lambda t: diagram(t, {"diagram": D["diagrams"][2]})),
              ("s03", lambda t: section(t, 3, "the result", "the-result")),
              ("result", lambda t: result(t, D)),
              ("s04", lambda t: section(t, 4, "the limits", "the-limits")),
              ("limits", lambda t: limits(t, D)),
              ("footer", lambda t: footer(t, D))]
    for theme, t in THEMES.items():
        out = ROOT / "docs" / "readme" / theme
        out.mkdir(parents=True, exist_ok=True)
        for name, job in sheets:
            USED.clear()
            body = job(t).replace("/*FONTS*/", font_faces(), 1)
            (out / f"{name}.svg").write_text(body + "\n")
    md = [f'<div align="center">\n\n{pic("header", D["title"])}\n\n</div>']
    md += [pic("s01", "01 the claim"), pic("claim", "The claim"),
           pic("s02", "02 the method"), pic("method", D["method"]["title"]),
           pic("d0", D["diagrams"][0]["title"]),
           pic("d1", D["diagrams"][1]["title"]),
           pic("d2", D["diagrams"][2]["title"]),
           pic("s03", "03 the result"), pic("result", D["result"]["title"]),
           pic("s04", "04 the limits"), pic("limits", D["limits"]["title"]),
           pic("footer", "Status: " + D["footer"]["status"])]
    md.append("\n<!-- generated by scripts/build.py from readme.json. Edit the JSON, then run: python3 scripts/build.py -->")
    (ROOT / "README.md").write_text("\n\n".join(md) + "\n")
    if "--no-png" not in sys.argv:
        render_pngs(sheets)
    print("built", len(sheets), "sheets per theme and README.md")


if __name__ == "__main__":
    main()
