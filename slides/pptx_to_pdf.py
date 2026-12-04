"""Render final_presentation_v2.pptx to a vector PDF without an office suite.

Reads text, tables, pictures, shapes and chart data from the pptx itself. Covers only the
features this deck uses. usage: pptx_to_pdf.py deck.pptx out.pdf regular.otf bold.otf
"""
import io
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import pymupdf
from lxml import etree
from pptx import Presentation

SRC, OUT, REG, BLD = sys.argv[1:5]
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
Cn = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"
P = Presentation(SRC)
theme_part = next(r.target_part for r in P.slide_masters[0].part.rels.values() if r.reltype.endswith("/theme"))
th = etree.fromstring(theme_part.blob).find(f".//{A}clrScheme")
SCH = {c.tag.replace(A, ""): (c[0].get("val") if c[0].tag.endswith("srgbClr") else c[0].get("lastClr")) for c in th}
SCH.update(tx1=SCH["dk1"], bg1=SCH["lt1"], tx2=SCH["dk2"], bg2=SCH["lt2"])
FONTS = {False: pymupdf.Font(fontfile=REG), True: pymupdf.Font(fontfile=BLD)}
FALL = pymupdf.Font(fontfile=fm.findfont("DejaVu Sans"))
for f in (REG, BLD):
    fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": fm.FontProperties(fname=REG).get_name(), "pdf.fonttype": 42, "svg.fonttype": "path"})


def rgb(h):
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def color(el, default=None):
    """First solid colour below `el` as hex."""
    if el is None:
        return default
    c = el.find(f".//{A}srgbClr")
    if c is not None:
        return c.get("val")
    c = el.find(f".//{A}schemeClr")
    return SCH[c.get("val")] if c is not None else default


def layout_style(sh):
    """Size, bold, colour, alignment and anchor that a placeholder inherits."""
    lay = next((p for p in sh.part.slide_layout.placeholders
                if p.placeholder_format.idx == sh.placeholder_format.idx), None) if sh.is_placeholder else None
    if lay is None:
        return {}
    r = next((e for e in lay._element.iter(A + "lvl1pPr")), None)
    d = r.find(A + "defRPr") if r is not None else None
    b = lay._element.find(".//" + A + "bodyPr")
    return dict(size=int(d.get("sz")) / 100 if d is not None and d.get("sz") else None,
                bold=d is not None and d.get("b") == "1", color=color(d), algn=r.get("algn") if r is not None else None,
                anchor=b.get("anchor") if b is not None else None, lay=lay)


def glyph_runs(text, bold):
    out = []
    for ch in text:
        f = FONTS[bold] if FONTS[bold].has_glyph(ord(ch)) else FALL
        if out and out[-1][1] is f:
            out[-1][0] += ch
        else:
            out.append([ch, f])
    return out


def width(t, size, bold):
    return sum(f.text_length(s, size) for s, f in glyph_runs(t, bold))


def lay_par(par, w, st):
    """Wrap one paragraph: list of lines of (x, text, size, bold, hex)."""
    toks = []
    for r in par.runs:
        size = r.font.size.pt if r.font.size else st.get("size") or 18
        bold = r.font.bold if r.font.bold is not None else st.get("bold", False)
        col = color(r._r.find(A + "rPr/" + A + "solidFill") if r._r.find(A + "rPr") is not None else None, st.get("color") or SCH["tx1"])
        toks += [(t, size, bool(bold), col) for t in re.findall(r"\S+\s*|\s+", r.text)]
    lines, x = [[]], 0
    for t, size, bold, col in toks:
        if lines[-1] and x + width(t.rstrip(), size, bold) > w + 0.5:
            lines.append([]); x = 0
        lines[-1].append((x, t, size, bold, col)); x += width(t, size, bold)
    return lines


def draw_text(pg, tf, x, y, w, h, st, anchor):
    blocks, total = [], 0
    for p in tf.paragraphs:
        pPr = p._p.pPr
        bullet = pPr is not None and pPr.find(A + "buChar") is not None
        ind = int(pPr.get("marL", "0")) / 12700 if bullet else 0
        al = (pPr.get("algn") if pPr is not None else None) or st.get("algn") or "l"
        L = lay_par(p, w - ind, st)
        hs = [max((t[2] for t in l), default=st.get("size") or 18) * 1.2 for l in L]
        after = p.space_after.pt if p.space_after is not None else 0
        blocks.append((L, hs, after, bullet, ind, al)); total += sum(hs) + after
    if blocks:
        total -= blocks[-1][2]
    yy = y + {"ctr": (h - total) / 2, "b": h - total}.get(anchor, 0)
    for L, hs, after, bullet, ind, al in blocks:
        for i, (l, lh) in enumerate(zip(L, hs)):
            if not l:
                yy += lh; continue
            lw = l[-1][0] + width(l[-1][1].rstrip(), l[-1][2], l[-1][3])
            off = ind + {"ctr": (w - ind - lw) / 2, "r": w - ind - lw}.get(al, 0)
            base = yy + lh * 0.8
            if bullet and i == 0:
                put(pg, x + 1, base, "•", l[0][2], False, SCH["tx1"])
            for tx, t, size, bold, col in l:
                put(pg, x + off + tx, base, t, size, bold, col)
            yy += lh
        yy += after
    return total


def put(pg, x, y, t, size, bold, col):
    for s, f in glyph_runs(t, bold):
        tw = pymupdf.TextWriter(pg.rect, color=rgb(col))
        if s.strip():
            tw.append((x, y), s, font=f, fontsize=size)
            tw.write_text(pg)
        x += f.text_length(s, size)


def draw_chart(pg, sh, rect):
    ch = sh.chart
    root = ch._chartSpace
    val, cat = root.find(f".//{Cn}valAx"), root.find(f".//{Cn}catAx")
    txt = lambda ax: "".join(t.text for t in ax.findall(f"{Cn}title//{A}t")) if ax is not None else ""
    g = lambda ax, tag: (lambda e: float(e.get("val")) if e is not None else None)(ax.find(f".//{Cn}{tag}"))
    fig, ax = plt.subplots(figsize=(rect.width / 72, rect.height / 72), layout="constrained")
    cats = list(ch.plots[0].categories)
    is_bar = root.find(f".//{Cn}barChart") is not None
    n = len(ch.plots[0].series)
    for i, s in enumerate(ch.plots[0].series):
        col = "#" + color(s._element.find(Cn + "spPr"), "000000")
        if is_bar:
            gap = g(root, "gapWidth") / 100; bw = 1 / (n + gap)
            xs = [k + (i - (n - 1) / 2) * bw for k in range(len(cats))]
            ax.bar(xs, s.values, bw, color=col, label=s.name, zorder=3)
            f = "{:,.1f}" if n == 1 else "{:.2f}"
            for a, v in zip(xs, s.values):
                ax.annotate(f.format(v), (a, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=12)
        else:
            sym = s._element.find(f"{Cn}marker/{Cn}symbol")
            mk = None if sym is not None and sym.get("val") == "none" else "o"
            ax.plot(range(len(cats)), s.values, color=col, lw=2.25, marker=mk, ms=6, label=s.name, zorder=3 + i)
    skip = int(g(cat, "tickLblSkip") or 1)
    ax.set_xticks(range(0, len(cats), skip), [str(c) for c in cats][::skip])
    if not is_bar:
        ax.set_xlim(-0.3 if len(cats) < 20 else 0, len(cats) - (0.7 if len(cats) < 20 else 1))
    log = g(val, "logBase")
    if log:
        ax.set_yscale("log", base=log)
    ax.set_ylim(g(val, "min"), g(val, "max"))
    if not log and g(val, "majorUnit"):
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(g(val, "majorUnit")))
    if log:
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel(txt(cat), fontsize=14); ax.set_ylabel(txt(val), fontsize=14)
    ax.tick_params(labelsize=12 if is_bar else 13)
    ax.grid(axis="y", color="#DDDFE3", lw=0.75); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if ch.has_legend:
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=min(n, 3), frameon=False, fontsize=13)
    b = io.BytesIO(); fig.savefig(b, format="pdf"); plt.close(fig)
    pg.show_pdf_page(rect, pymupdf.open("pdf", b.getvalue()), 0)


def draw_table(pg, sh, x, y):
    t, yy = sh.table, y
    for row in t.rows:
        rh, xx = row.height / 12700, x
        cells = []
        for c, gc in zip(row.cells, t.columns):
            cw = gc.width / 12700
            if not c.is_spanned:
                sw = sum(t.columns[k].width for k in range(len(cells), len(cells) + (c.span_width if c.is_merge_origin else 1))) / 12700
                need = sum(max(z[2] for z in l) * 1.2 for p in c.text_frame.paragraphs for l in lay_par(p, sw - 14.4, {}) if l)
                rh = max(rh, need + 7.2)
            else:
                sw = 0
            cells.append((c, xx, sw)); xx += cw
        for c, cx, sw in cells:
            if sw == 0:
                continue
            draw_text(pg, c.text_frame, cx + 7.2, yy, sw - 14.4, rh, {"size": 16}, "ctr")
            for tag, ly in (("lnT", yy), ("lnB", yy + rh)):
                ln = c._tc.find(f"{A}tcPr/{A}{tag}")
                if ln is not None and ln.find(A + "noFill") is None and ln.find(A + "solidFill") is not None and int(ln.get("w", "0")) > 0:
                    pg.draw_line((cx, ly), (cx + sw, ly), color=rgb(color(ln)), width=int(ln.get("w")) / 12700)
        yy += rh


doc = pymupdf.open()
for k, s in enumerate(P.slides, 1):
    pg = doc.new_page(width=P.slide_width / 12700, height=P.slide_height / 12700)
    pg.draw_rect(pg.rect, color=None, fill=(1, 1, 1))
    for sh in s.shapes:
        st = layout_style(sh)
        x, y, w, h = (v / 12700 for v in (sh.left, sh.top, sh.width, sh.height))
        r = pymupdf.Rect(x, y, x + w, y + h)
        if sh.shape_type == 13:
            pg.insert_image(r, stream=sh.image.blob, keep_proportion=False)
        elif sh.has_chart:
            draw_chart(pg, sh, r)
        elif sh.has_table:
            draw_table(pg, sh, x, y)
        elif sh.has_text_frame:
            spPr = sh._element.spPr
            fill = spPr.find(A + "solidFill"); ln = spPr.find(A + "ln")
            if fill is not None and spPr.find(A + "prstGeom") is not None and sh.name.startswith("Slot"):
                pg.draw_rect(r, color=rgb(color(ln, "6B7280")), fill=rgb(color(fill)), width=1)
            bp = sh._element.find(".//" + A + "bodyPr")
            draw_text(pg, sh.text_frame, x, y, w, h, st, (bp.get("anchor") if bp is not None else None) or st.get("anchor") or "t")
    if s.slide_layout.name == "CONTENT":
        put(pg, 890, 516, str(k), 12, False, SCH["accent6"])
doc.set_metadata({"title": P.core_properties.title, "author": P.core_properties.author})
doc.save(OUT, garbage=4, deflate=True)
print(len(doc), "pages")
