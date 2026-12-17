"""
render_deck.py - export a .pptx to a PDF placed next to it.

    python scripts/render_deck.py presentation/Team12_CUDA_MRI_Enhancement_Presentation.pptx

1. If Microsoft PowerPoint (Windows, via COM) or LibreOffice (`soffice`) is installed,
   the PDF is exported by that application (exact rendering).
2. Otherwise a built-in renderer draws every slide with Pillow (shapes, text, tables,
   pictures) and Matplotlib (native charts redrawn from their embedded data) and
   assembles the PDF. This is a faithful *preview* of the deck, not PowerPoint's own
   rendering: fonts are Calibri/Cambria/Courier New if installed, otherwise a fallback.
   For a pixel-exact PDF use PowerPoint: File > Export > PDF.
"""
import io
import os
import shutil
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

DPI = 150
PX = float(DPI)
_WIN = "C:/Windows/Fonts/"
_FONTS = {("Calibri", False): "calibri.ttf", ("Calibri", True): "calibrib.ttf",
          ("Cambria", False): "cambria.ttc", ("Cambria", True): "cambriab.ttf",
          ("Courier New", False): "cour.ttf", ("Courier New", True): "courbd.ttf"}
_cache = {}


def _fallback_font_path(bold):
    import matplotlib
    d = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    return os.path.join(d, "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")


def font(name, size_pt, bold):
    key = (name or "Calibri", bool(bold), round(size_pt * PX / 72))
    if key not in _cache:
        fn = _FONTS.get((key[0], key[1]), _FONTS[("Calibri", key[1])])
        path = _WIN + fn
        if not os.path.exists(path):
            path = _fallback_font_path(key[1])
        _cache[key] = ImageFont.truetype(path, max(6, key[2]))
    return _cache[key]


def px(emu):
    return emu / 914400 * PX


def rgb(c):
    try:
        return tuple(int(str(c)[i:i + 2], 16) for i in (0, 2, 4))
    except Exception:
        return None


def _fill(sh):
    try:
        if sh.fill.type == 1:
            return rgb(sh.fill.fore_color.rgb)
    except Exception:
        pass
    return None


def _line(sh):
    try:
        if sh.line.fill.type == 1:
            return rgb(sh.line.color.rgb), max(1, int((sh.line.width or 12700) / 12700 * PX / 72))
    except Exception:
        pass
    return None, 0


def draw_text(d, tf, x, y, w, h):
    ml, mr = px(tf.margin_left or 0), px(tf.margin_right or 0)
    mt, mb = px(tf.margin_top or 0), px(tf.margin_bottom or 0)
    x0, wid = x + ml, w - ml - mr
    lines = []
    for p in tf.paragraphs:
        toks = []
        for r in p.runs:
            sz = r.font.size.pt if r.font.size else 18
            f = font(r.font.name, sz, r.font.bold)
            col = rgb(r.font.color.rgb) if r.font.color and r.font.color.type is not None else (0, 0, 0)
            txt = r.text.replace("\xa0", " ")
            parts = [txt] if r.font.name == "Courier New" else txt.split(" ")
            for i, wd in enumerate(parts):
                toks.append((wd + (" " if i < len(parts) - 1 and r.font.name != "Courier New" else ""), f, col, sz))
        pPr = p._p.pPr
        bullet = pPr is not None and pPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}buChar") is not None
        indent = px(int(pPr.get("marL"))) if pPr is not None and pPr.get("marL") else 0
        sa = (p.space_after.pt if p.space_after else 0) * PX / 72
        if not toks:
            lines.append(([], p.alignment, 0, False, 14 * PX / 72 * 1.2))
            continue
        rows, cur, curw = [], [], 0
        for t in toks:
            tw = t[1].getlength(t[0])
            if cur and curw + tw > wid - indent + 1 and t[0].strip():
                rows.append(cur)
                cur, curw = [], 0
            cur.append(t)
            curw += tw
        rows.append(cur)
        for k, row in enumerate(rows):
            mx = max(t[3] for t in row)
            lines.append((row, p.alignment, indent, bullet and k == 0, mx * PX / 72 * 1.2 + (sa if k == len(rows) - 1 else 0)))
    total = sum(l[4] for l in lines)
    if tf.vertical_anchor == MSO_ANCHOR.MIDDLE:
        yy = y + mt + (h - mt - mb - total) / 2
    elif tf.vertical_anchor == MSO_ANCHOR.BOTTOM:
        yy = y + h - mb - total
    else:
        yy = y + mt
    for row, al, indent, bullet, lh in lines:
        rw = sum(t[1].getlength(t[0].rstrip() if i == len(row) - 1 else t[0]) for i, t in enumerate(row))
        if al == PP_ALIGN.CENTER:
            xx = x0 + indent + (wid - indent - rw) / 2
        elif al == PP_ALIGN.RIGHT:
            xx = x0 + wid - rw
        else:
            xx = x0 + indent
        if bullet and row:
            d.text((x0 + 2, yy), "•", font=row[0][1], fill=row[0][2])
        for t in row:
            d.text((xx, yy), t[0], font=t[1], fill=t[2])
            xx += t[1].getlength(t[0])
        yy += lh
    return total, h - mt - mb


# ------------------------------------------------------------------ charts
def draw_chart(sh, w_px, h_px):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pptx.enum.chart import XL_CHART_TYPE as T
    ch = sh.chart
    plt.rcParams["font.family"] = "DejaVu Sans"   # always shipped with Matplotlib
    fig, ax = plt.subplots(figsize=(w_px / DPI, h_px / DPI), dpi=DPI)
    fig.patch.set_facecolor("white")
    plot = ch.plots[0]
    cats = [str(c) for c in plot.categories]
    series = list(plot.series)
    ct = ch.chart_type
    ink = "#5B6870"
    cols = []
    for ser in series:
        c = None
        try:
            c = rgb(ser.format.line.color.rgb) if ct in (T.LINE_MARKERS, T.LINE) else None
            if c is None and ser.format.fill.type == 1:
                c = rgb(ser.format.fill.fore_color.rgb)
            if c is None:
                c = rgb(ser.format.line.color.rgb)
        except Exception:
            pass
        cols.append("#%02x%02x%02x" % (c or (27, 140, 166)))
    xs = range(len(cats))
    is_line = ct in (T.LINE_MARKERS, T.LINE)
    stacked100 = ct in (T.COLUMN_STACKED_100, T.BAR_STACKED_100)
    stacked = stacked100 or ct in (T.COLUMN_STACKED, T.BAR_STACKED)
    if is_line:
        for ser, c in zip(series, cols):
            ax.plot(list(xs), list(ser.values), marker="o", lw=2.4, ms=6, color=c, label=ser.name)
    elif stacked:
        bottom = [0.0] * len(cats)
        for ser, c in zip(series, cols):
            v = list(ser.values)
            ax.bar(list(xs), v, bottom=bottom, color=c, label=ser.name, width=0.62)
            bottom = [b + x for b, x in zip(bottom, v)]
    else:
        n = len(series)
        bw = 0.8 / n
        for k, (ser, c) in enumerate(zip(series, cols)):
            v = list(ser.values)
            bars = ax.bar([i - 0.4 + bw * (k + 0.5) for i in xs], v, width=bw * 0.92, color=c, label=ser.name)
            try:
                if plot.has_data_labels:
                    nf = plot.data_labels.number_format
                    dec = len(nf.split(".")[1].replace('"', "").rstrip("×")) if "." in nf else 0
                    suf = "×" if "×" in nf else ""
                    ax.bar_label(bars, labels=[f"{x:.{dec}f}{suf}" for x in v], fontsize=8, color="#12303F", padding=2)
            except Exception:
                pass
    ax.set_xticks(list(xs))
    ax.set_xticklabels(cats, fontsize=9, color=ink)
    log = ch.value_axis._element.xpath(".//c:scaling/c:logBase")
    if log:
        ax.set_yscale("log")
    va = ch.value_axis
    try:
        if va.has_title:
            ax.set_ylabel(va.axis_title.text_frame.text, fontsize=9, color=ink)
        ca = ch.category_axis
        if ca.has_title:
            ax.set_xlabel(ca.axis_title.text_frame.text, fontsize=9, color=ink)
    except Exception:
        pass
    if stacked100:
        ax.set_ylim(0, 1.0 if max(sum(s.values[i] for s in series) for i in range(len(cats))) <= 1.01 else None)
    ax.grid(axis="y", color="#E2D8C6", lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#E2D8C6")
    ax.tick_params(axis="y", labelsize=9, colors=ink)
    if ch.has_title:
        try:
            ax.set_title(ch.chart_title.text_frame.text, fontsize=11, color="#12303F", loc="left", fontweight="bold")
        except Exception:
            pass
    if ch.has_legend:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=min(len(series), 3), frameon=False, fontsize=9)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ------------------------------------------------------------------ slides
def render_slides(pptx_path):
    prs = Presentation(pptx_path)
    pages = []
    for si, s in enumerate(prs.slides, 1):
        img = Image.new("RGB", (int(px(prs.slide_width)), int(px(prs.slide_height))), (255, 255, 255))
        d = ImageDraw.Draw(img)
        try:
            bg = rgb(s.background.fill.fore_color.rgb)
            if bg:
                d.rectangle([0, 0, img.width, img.height], fill=bg)
        except Exception:
            pass
        for sh in s.shapes:
            x, y, w, h = px(sh.left or 0), px(sh.top or 0), px(sh.width or 0), px(sh.height or 0)
            if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
                im = Image.open(io.BytesIO(sh.image.blob)).convert("RGB").resize((max(1, int(w)), max(1, int(h))), Image.LANCZOS)
                img.paste(im, (int(x), int(y)))
            elif sh.shape_type == MSO_SHAPE_TYPE.TABLE:
                tb, yy = sh.table, y
                for r in tb.rows:
                    xx = x
                    for ci, c in enumerate(r.cells):
                        cw = px(tb.columns[ci].width)
                        fc = rgb(c.fill.fore_color.rgb) if c.fill.type == 1 else (255, 255, 255)
                        d.rectangle([xx, yy, xx + cw, yy + px(r.height)], fill=fc, outline=(226, 216, 198))
                        draw_text(d, c.text_frame, xx, yy, cw, px(r.height))
                        xx += cw
                    yy += px(r.height)
            elif getattr(sh, "has_chart", False) and sh.has_chart:
                img.paste(draw_chart(sh, int(w), int(h)), (int(x), int(y)))
            elif sh.__class__.__name__ == "Connector":
                col, lw = _line(sh)
                d.line([x, y, x + w, y + h], fill=col or (90, 90, 90), width=max(1, lw))
            else:
                fc, (lc, lw) = _fill(sh), _line(sh)
                try:
                    ast = sh.auto_shape_type
                except Exception:
                    ast = None
                box = [x, y, x + w, y + h]
                if ast == MSO_SHAPE.OVAL:
                    d.ellipse(box, fill=fc, outline=lc, width=lw)
                elif ast == MSO_SHAPE.ROUNDED_RECTANGLE:
                    rad = (sh.adjustments[0] if len(sh.adjustments) else 0.1) * min(w, h)
                    d.rounded_rectangle(box, radius=rad, fill=fc, outline=lc, width=lw)
                elif ast is not None:
                    d.rectangle(box, fill=fc, outline=lc, width=lw)
                if sh.has_text_frame and sh.text_frame.text.strip():
                    total, avail = draw_text(d, sh.text_frame, x, y, w, h)
                    if total > avail * 1.05 + 2:
                        print(f"warning: slide {si}: text may overflow in {sh.name!r}")
        pages.append(img)
    return pages


def _soffice():
    for c in (shutil.which("soffice"), shutil.which("libreoffice"),
              r"C:\Program Files\LibreOffice\program\soffice.exe",
              r"C:\Program Files (x86)\LibreOffice\program\soffice.exe"):
        if c and os.path.exists(c):
            return c
    return None


def _powerpoint(pptx, pdf):
    if os.name != "nt":
        return False
    try:
        import win32com.client  # type: ignore
        app = win32com.client.Dispatch("PowerPoint.Application")
        pres = app.Presentations.Open(os.path.abspath(pptx), WithWindow=False)
        pres.SaveAs(os.path.abspath(pdf), 32)  # ppSaveAsPDF
        pres.Close()
        return True
    except Exception:
        return False


def pptx_to_pdf(pptx, pdf=None):
    """Export `pptx` to a PDF next to it. Returns (pdf_path, method)."""
    pdf = pdf or os.path.splitext(pptx)[0] + ".pdf"
    if _powerpoint(pptx, pdf) and os.path.exists(pdf):
        return pdf, "PowerPoint"
    so = _soffice()
    if so:
        r = subprocess.run([so, "--headless", "--convert-to", "pdf", "--outdir", os.path.dirname(os.path.abspath(pdf)),
                            os.path.abspath(pptx)], capture_output=True, text=True, timeout=300)
        if r.returncode == 0 and os.path.exists(pdf):
            return pdf, "LibreOffice"
    pages = render_slides(pptx)
    pages[0].save(pdf, "PDF", save_all=True, append_images=pages[1:], resolution=DPI)
    return pdf, "built-in renderer (preview quality; use PowerPoint > Export > PDF for exact output)"


if __name__ == "__main__":
    out, how = pptx_to_pdf(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(f"wrote {out} via {how}")
