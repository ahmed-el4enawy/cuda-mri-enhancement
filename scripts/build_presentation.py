"""
build_presentation.py - generate the Team 12 10-minute presentation (.pptx)
from MEASURED benchmark results.

    python scripts/build_presentation.py                       # uses benchmarks/results/rtx4060_local
    python scripts/build_presentation.py --results results_dir # e.g. results downloaded from Colab

Every number on the slides is read from the CSV/JSON files of the chosen
results directory (written by benchmarks/run_benchmarks.py or by the
notebook), and the test count comes from running the pytest suite. Charts
are native PowerPoint charts, so they stay editable.
"""
import argparse
import json
import os
import re
import subprocess
import sys

import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt, Emu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from mri_enhance.config import TEAM_MEMBERS, PROJECT_TITLE, COURSE, INSTITUTION  # noqa: E402

# ----------------------------------------------------------------- palette
INK = RGBColor(0x12, 0x30, 0x3F)       # deep teal-navy (dark slides, text)
INK2 = RGBColor(0x5B, 0x68, 0x70)      # secondary text
TEAL = RGBColor(0x1B, 0x8C, 0xA6)      # primary accent (GPU)
AMBER = RGBColor(0xD4, 0x62, 0x2F)     # sharp accent (end-to-end / highlights)
SLATE = RGBColor(0x8B, 0x97, 0x9C)     # CPU series
CREAM = RGBColor(0xF7, 0xF1, 0xE6)     # slide background
CREAM2 = RGBColor(0xEE, 0xE6, 0xD6)    # table stripes
CARD_LINE = RGBColor(0xE2, 0xD8, 0xC6)  # card border
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TINT = WHITE                            # card background (white cards on cream)
GRID = RGBColor(0xE2, 0xD8, 0xC6)
MINT = RGBColor(0x9F, 0xD6, 0xE3)      # light teal for dark slides
HEAD, BODY = "Calibri", "Calibri"
W, H = 13.333, 7.5
M = 0.6                                 # outer margin (in)


def rgb_hex(c):
    return str(c)


# ----------------------------------------------------------------- helpers
def text(slide, x, y, w, h, runs, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None, margin=0.0, spacing=4, spc=0):
    """Add a text box. `runs` = str | list of paragraphs; a paragraph is a
    str or a list of (text, {opts}) runs. Leading '• ' makes a bullet."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(margin))
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(spacing)
        items = para if isinstance(para, list) else [(para, {"spc": spc} if spc else {})]
        bullet = isinstance(items[0][0], str) and items[0][0].startswith("• ")
        if bullet:
            items = [(items[0][0][2:], items[0][1])] + items[1:]
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Emu(Inches(0.22))))
            pPr.set("indent", str(-Emu(Inches(0.22))))
            bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
            pPr.append(bu)
        for t, o in items:
            r = p.add_run()
            r.text = t
            f = r.font
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.name = o.get("font", font)
            f.color.rgb = o.get("color", color)
            if o.get("spc"):
                r._r.get_or_add_rPr().set("spc", str(o["spc"]))
    return tb


def rect(slide, x, y, w, h, fill=TINT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=None, radius=0.08):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None and fill == WHITE:
        s.line.color.rgb = CARD_LINE
        s.line.width = Pt(1)
    elif line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.shadow.inherit = False
    return s


def badge(slide, x, y, label, fill=TEAL, d=0.42, size=14):
    c = rect(slide, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL)
    tf = c.text_frame
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.name = BODY
    r.font.color.rgb = WHITE
    return c


def arrow(slide, x1, y1, x2, y2, color=INK2, width=2.0):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
    ln.append(tail)
    return c


SECTION_TAGS = {
    "What we will show": "AGENDA",
    "Why accelerate MRI enhancement?": "IDEA",
    "Data: IXI brain MRI dataset (T2-weighted)": "DATA",
    "Integrated enhancement pipeline": "OVERVIEW",
    "Algorithms": "ALGORITHMS",
    "Sequential CPU implementation": "SEQUENTIAL METHOD",
    "CUDA implementation: one thread per pixel": "CUDA METHOD",
    "Kernel configuration and memory model": "KERNEL CONFIGURATION",
    "Optimization techniques": "CUDA METHOD  ·  OPTIMISATION",
    "Experimental setup and correctness": "EXPERIMENTS",
    "Visual results on a real MRI slice": "RESULTS",
    "Results: CPU vs GPU execution time": "RESULTS",
    "Speed-up, scalability and where the GPU time goes": "ANALYSIS",
    "Optimization results: what helped most": "ANALYSIS",
    "Bottlenecks and technical discussion": "ANALYSIS",
    "Conclusion": "CONCLUSION",
}


def title(slide, t, sub=None, dark=False):
    # small pill + section label above the title (like a breadcrumb)
    pill = rect(slide, M, 0.27, 0.92, 0.26, fill=TEAL if dark else INK, radius=0.5, name="Team chip")
    tf = pill.text_frame
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "TEAM 12"
    r.font.size, r.font.bold, r.font.name = Pt(9), True, BODY
    r.font.color.rgb = WHITE
    r._r.get_or_add_rPr().set("spc", "100")
    tag = SECTION_TAGS.get(t, "")
    if tag:
        text(slide, M + 1.05, 0.27, 6.0, 0.26, tag, size=9, bold=True, color=MINT if dark else TEAL,
             anchor=MSO_ANCHOR.MIDDLE, name="Section tag", spc=120)
    text(slide, M, 0.55, W - 2 * M, 0.62, t, size=30, bold=True, font=HEAD,
         color=WHITE if dark else INK, name="Title", anchor=MSO_ANCHOR.BOTTOM)
    if sub:
        text(slide, M, 1.2, W - 2 * M, 0.45, sub, size=15, color=MINT if dark else INK2, name="Subtitle")


def footer(slide, n, dark=False):
    text(slide, M, H - 0.42, 8, 0.3, "TEAM 12   |   CUDA-ACCELERATED MRI IMAGE ENHANCEMENT PIPELINE",
         size=9, bold=True, color=MINT if dark else INK2, name="Footer", spc=80)
    text(slide, W - M - 1.0, H - 0.42, 1.0, 0.3, str(n), size=10, bold=True, color=MINT if dark else INK2,
         align=PP_ALIGN.RIGHT, name="Slide number")


def background(slide, color):
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = color


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


def table(slide, x, y, w, df, col_w=None, size=12, header_fill=INK, row_h=0.32, name=None, bold_first=False):
    rows, cols = len(df) + 1, len(df.columns)
    gt = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(row_h * rows))
    if name:
        gt.name = name
    t = gt.table
    if col_w:
        for i, cw in enumerate(col_w):
            t.columns[i].width = Inches(cw)
    for r in range(rows):
        t.rows[r].height = Inches(row_h)
        for c in range(cols):
            cell = t.cell(r, c)
            val = df.columns[c] if r == 0 else df.iloc[r - 1, c]
            cell.text = str(val)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if r == 0 else (CREAM2 if r % 2 == 0 else WHITE)
            for p in cell.text_frame.paragraphs:
                sv = str(df.iloc[:, c].iloc[0]) if len(df) else ""
                numeric = bool(re.fullmatch(r"[\d.,×²x /%()\-]+", sv.replace(" tile", "")))
                p.alignment = PP_ALIGN.RIGHT if (c > 0 and numeric) else PP_ALIGN.LEFT
                for run in p.runs:
                    run.font.size = Pt(size)
                    run.font.name = BODY
                    run.font.bold = (r == 0) or (bold_first and c == 0)
                    run.font.color.rgb = WHITE if r == 0 else INK
    return gt


def chart_card(ch):
    """White chart area with a thin border, so charts read as cards on the cream background."""
    c_ns = "http://schemas.openxmlformats.org/drawingml/2006/chart"
    a_ns = "http://schemas.openxmlformats.org/drawingml/2006/main"
    cs = ch._chartSpace
    for old in cs.findall("{%s}spPr" % c_ns):
        cs.remove(old)
    sp = cs.makeelement("{%s}spPr" % c_ns, {})
    fill = sp.makeelement("{%s}solidFill" % a_ns, {})
    fill.append(fill.makeelement("{%s}srgbClr" % a_ns, {"val": str(WHITE)}))
    ln = sp.makeelement("{%s}ln" % a_ns, {"w": "12700"})
    lf = ln.makeelement("{%s}solidFill" % a_ns, {})
    lf.append(lf.makeelement("{%s}srgbClr" % a_ns, {"val": str(CARD_LINE)}))
    ln.append(lf)
    sp.append(fill)
    sp.append(ln)
    cs.find("{%s}chart" % c_ns).addnext(sp)


def style_chart(ch, legend=True, size=12):
    chart_card(ch)
    ch.font.size = Pt(size)
    ch.font.name = BODY
    ch.font.color.rgb = INK2
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(size)
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = GRID
    va.major_gridlines.format.line.width = Pt(0.75)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size - 1)
    ca = ch.category_axis
    ca.format.line.color.rgb = GRID
    ca.tick_labels.font.size = Pt(size - 1)
    ca.has_major_gridlines = False


def log_axis(ch):
    scaling = ch.value_axis._element.find(qn("c:scaling"))
    lb = scaling.makeelement(qn("c:logBase"), {"val": "10"})
    scaling.insert(0, lb)


def axis_title(axis, t, size=11):
    axis.has_title = True
    tf = axis.axis_title.text_frame
    tf.text = t
    r = tf.paragraphs[0].runs[0]
    r.font.size = Pt(size)
    r.font.bold = False
    r.font.name = BODY
    r.font.color.rgb = INK2


def color_series(ch, colors, line=False):
    for s, c in zip(ch.plots[0].series, colors):
        if line:
            s.format.line.color.rgb = c
            s.format.line.width = Pt(2.25)
            s.smooth = False
            s.marker.style = XL_MARKER_STYLE.CIRCLE
            s.marker.size = 8
            s.marker.format.fill.solid()
            s.marker.format.fill.fore_color.rgb = c
            s.marker.format.line.color.rgb = WHITE
        else:
            s.format.fill.solid()
            s.format.fill.fore_color.rgb = c
            s.invert_if_negative = False


def data_labels(plot, fmt="0.0", size=11, pos=XL_LABEL_POSITION.OUTSIDE_END, color=INK):
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.font.size = Pt(size)
    dl.font.color.rgb = color
    if pos is not None:
        dl.position = pos


def takeaway(slide, y, msg, h=0.72):
    """Key-message bar: light panel with a teal edge (bottom of a slide)."""
    rect(slide, M, y, W - 2 * M, h, fill=RGBColor(0xE2, 0xF0, 0xF4), shape=MSO_SHAPE.RECTANGLE, name="Takeaway bar")
    rect(slide, M, y, 0.07, h, fill=TEAL, shape=MSO_SHAPE.RECTANGLE, name="Takeaway edge")
    text(slide, M + 0.3, y, W - 2 * M - 0.5, h, msg, size=14, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE,
         name="Takeaway")


def picture(slide, path, x, y, w=None, h=None, name=None):
    pic = slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if name:
        pic.name = name
    return pic


def count_tests():
    try:
        out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                              os.path.join(ROOT, "tests")], capture_output=True, text=True, timeout=900,
                             cwd=ROOT).stdout
        m = re.search(r"(\d+) passed", out)
        failed = re.search(r"(\d+) failed", out)
        return int(m.group(1)) if m else 0, int(failed.group(1)) if failed else 0
    except Exception:
        return 0, 0


# ================================================================= build
def build(results, out_path, tests=None):
    rd = lambda n: pd.read_csv(os.path.join(results, n + ".csv"))
    meta = json.load(open(os.path.join(results, "metadata.json")))
    info = meta["device"]
    pipe = rd("pipeline").sort_values("size")
    ops, blocks, hc, tr = rd("operations"), rd("block_sizes"), rd("histogram_contention"), rd("transfers")
    corr = rd("correctness")
    figs = os.path.join(results, "figures")
    P = pipe.set_index("size")
    sizes = list(P.index)
    big = sizes[-1]
    mid = 2048 if 2048 in sizes else big
    n_pass, n_fail = (tests, 0) if tests else count_tests()
    if n_pass <= 0 or n_fail:
        raise SystemExit("Could not run the test suite (%d passed, %d failed). Install the test "
                         "dependencies or pass the verified count with --tests N." % (n_pass, n_fail))
    gpu, cpu = info["gpu_name"].replace("NVIDIA ", ""), info["cpu_name"]
    hw_line = f"{gpu} ({info['multiprocessors']} SMs, {info['total_memory_gb']:.0f} GB)  vs  {cpu}, 1 thread"
    sample_dir = os.path.join(ROOT, "data", "samples")
    sample_pngs = sorted(os.path.join(sample_dir, f) for f in os.listdir(sample_dir) if f.endswith(".png"))

    def g(size, impl, op="gaussian"):
        d = ops[(ops["size"] == size) & (ops["operation"] == op) & (ops["implementation"] == impl)]
        return float(d["median_ms"].iloc[0])

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    blank = prs.slide_layouts[6]
    prs.core_properties.title = "TEAM 12 – CUDA-Accelerated MRI Image Enhancement Pipeline"
    prs.core_properties.author = "Team 12"
    prs.core_properties.subject = COURSE
    n = 0

    def new(dark=False):
        nonlocal n
        n += 1
        s = prs.slides.add_slide(blank)
        background(s, INK if dark else CREAM)
        return s

    # ---------------------------------------------------------- 1. title
    s = new(dark=True)
    rect(s, 10.75, 5.35, 1.95, 1.95, fill=TEAL, shape=MSO_SHAPE.OVAL, name="Decor circle")
    rect(s, 10.35, 6.7, 0.26, 0.26, fill=AMBER, shape=MSO_SHAPE.OVAL, name="Decor dot")
    text(s, M, 0.82, 8.2, 0.55, [INSTITUTION.upper(), COURSE.upper()], size=11, bold=True, color=MINT, spc=100,
         spacing=2)
    text(s, M, 1.45, 8.3, 1.9, "TEAM 12 – CUDA-Accelerated MRI Image Enhancement Pipeline",
         size=38, bold=True, font=HEAD, color=WHITE, name="Title")
    rect(s, M, 3.0, 1.1, 0.06, fill=AMBER, shape=MSO_SHAPE.RECTANGLE, name="Title rule")
    text(s, M, 3.4, 8.0, 0.9, "Histogram Equalization, Gaussian Denoising and Sobel Edge Detection: "
         "sequential CPU vs CUDA-parallel implementation", size=17, color=WHITE)
    text(s, M, 4.6, 8.0, 2.0, ["Team members"] + [f"• {m}" for m in TEAM_MEMBERS], size=14, color=MINT,
         spacing=2)
    picture(s, sample_pngs[0], 9.0, 1.0, w=3.7, name="MRI slice")
    text(s, 9.0, 4.75, 3.7, 0.5, "Axial T2 brain MRI, IXI dataset", size=11, color=MINT, align=PP_ALIGN.CENTER)
    notes(s, "Good morning. We are Team 12. Our project accelerates a brain-MRI enhancement pipeline with CUDA: "
             "histogram equalization for contrast, a 5x5 Gaussian filter for denoising and Sobel edge detection. "
             "We wrote each algorithm twice, once as a sequential CPU program and once as our own CUDA kernels, "
             "checked that both give identical images, and measured where the speed-up comes from and where it is lost.")

    # ---------------------------------------------------------- 2. agenda
    s = new()
    title(s, "What we will show", "Follows the nine points of the project statement")
    plan = [("1", "Idea", "Why enhance MRI slices on a GPU", "slide 3"),
            ("2", "Data", "IXI brain MRI, T2-weighted", "slide 4"),
            ("3", "Pipeline and algorithms", "Equalization, Gaussian, Sobel", "slides 5–6"),
            ("4", "Sequential CPU method", "One thread, compiled loops", "slide 7"),
            ("5", "CUDA method and kernel configuration", "Grid, block, memory model", "slides 8–10"),
            ("6", "Experiments and correctness", "Setup, tests, visual results", "slides 11–12"),
            ("7", "Results", "CPU vs GPU timing", "slide 13"),
            ("8", "Analysis", "Speed-up, scalability, bottlenecks", "slides 14–16"),
            ("9", "Conclusion", "What we learned, what is next", "slide 17")]
    cw, chh, gx, gy = 3.9, 1.38, 0.2, 0.17
    for i, (b_, h1, body, ref) in enumerate(plan):
        x_ = M + (i % 3) * (cw + gx)
        y_ = 1.95 + (i // 3) * (chh + gy)
        rect(s, x_, y_, cw, chh)
        badge(s, x_ + 0.2, y_ + 0.2, b_, fill=AMBER if i == 6 else TEAL, d=0.4, size=13)
        text(s, x_ + 0.75, y_ + 0.14, cw - 0.9, 0.55, h1, size=15, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        text(s, x_ + 0.25, y_ + 0.78, cw - 0.5, 0.3, body, size=12, color=INK2)
        text(s, x_ + 0.25, y_ + 1.04, cw - 0.5, 0.26, ref.upper(), size=9, bold=True, color=TEAL, spc=100)
    footer(s, n)
    notes(s, "Here is the plan. It follows the points of the project statement: the idea and the data, the sequential and the "
             "CUDA methods with the kernel configuration, the algorithms, the experiments and results, the analysis of speed-up and "
             "bottlenecks, and the conclusion.")

    # ---------------------------------------------------------- 3. motivation
    s = new()
    title(s, "Why accelerate MRI enhancement?", "A per-pixel workload repeated over thousands of slices")
    cards = [("1", "Low contrast", "Most brain voxels occupy a narrow band of gray levels next to a large black background."),
             ("2", "Acquisition noise", "Thermal / Rician noise hides fine structure and creates false edges."),
             ("3", "Boundaries matter", "Edge maps support registration, segmentation and lesion inspection."),
             ("4", "Volume of data", "A study has 100–200 slices and a hospital archives thousands of studies, so the per-slice work must be fast.")]
    for i, (b, h1, body) in enumerate(cards):
        y = 1.95 + i * 1.18
        rect(s, M, y, 7.4, 1.0)
        badge(s, M + 0.22, y + 0.29, b)
        text(s, M + 0.85, y + 0.1, 6.4, 0.35, h1, size=17, bold=True)
        text(s, M + 0.85, y + 0.45, 6.4, 0.55, body, size=14, color=INK2)
    rect(s, 8.45, 1.95, 4.28, 4.55, fill=INK)
    text(s, 8.75, 2.15, 3.7, 0.4, "Objectives", size=18, bold=True, color=WHITE)
    text(s, 8.75, 2.65, 3.75, 3.8, [
        "• Sequential CPU reference for all three algorithms",
        "• Our own CUDA kernels for every stage",
        "• Optimize: shared memory, separable filter, block tuning",
        "• Prove CPU = GPU, then time it properly",
        "• Explain the speed-up and the bottlenecks"], size=14, color=WHITE, spacing=6)
    footer(s, n)
    notes(s, "MRI slices have low global contrast, noise, and their boundaries carry the clinical information. "
             "Every operation we apply touches each pixel with a small fixed amount of work, and it is repeated for every "
             "slice of every study. That is the classic data-parallel workload a GPU is built for. Our objectives were to "
             "build a correct sequential reference, our own CUDA kernels, optimize them, and explain the measured results.")

    # ---------------------------------------------------------- 3. data
    s = new()
    title(s, "Data: IXI brain MRI dataset (T2-weighted)", "Real scans from healthy subjects, CC BY-SA 3.0, brain-development.org")
    for i, pth in enumerate(sample_pngs[:3]):
        x = M + i * 2.55
        picture(s, pth, x, 1.95, w=2.35, name=f"IXI slice {i + 1}")
        nm = os.path.basename(pth).split("-T2")[0]
        text(s, x, 4.36, 2.35, 0.3, nm, size=11, color=INK2, align=PP_ALIGN.CENTER)
    metas = [json.load(open(p_[:-4] + ".json")) for p_ in sample_pngs]
    m0 = metas[0]
    depths = sorted({m["volume_shape"][2] for m in metas})
    vox_xy = sorted({round(m["voxel_size_mm"][0], 2) for m in metas})
    vox_z = sorted({m["voxel_size_mm"][2] for m in metas})
    rng = lambda v, f="{}": f.format(v[0]) if len(v) == 1 else f.format(v[0]) + "–" + f.format(v[-1])
    dtab = pd.DataFrame([
        ["Format", "NIfTI-1 (.nii.gz), 3-D volume"],
        ["Volume", f"{m0['volume_shape'][0]}×{m0['volume_shape'][1]}×({rng(depths)}), {m0['volume_dtype']}"],
        ["Voxel size", f"{rng(vox_xy)} × {rng(vox_xy)} × {rng(vox_z)} mm"],
        ["Slice used", "axial, 55 % of volume height"],
        ["8-bit mapping", "[0, p99.5] → [0, 255], clip, round"],
        ["Pipeline input", f"{m0['slice_shape'][0]}×{m0['slice_shape'][1]} uint8, 256 levels"],
        ["Timing sizes", "256² native, up to 4096² resampled"]], columns=["Property", "Value"])
    table(s, 8.45, 1.95, 4.28, dtab, col_w=[1.45, 2.83], size=12, row_h=0.4)
    rect(s, M, 4.95, 7.5, 1.6)
    text(s, M + 0.25, 5.07, 7.0, 1.4, [
        [("Download only what is needed. ", {"bold": True}),
         ("The archive is 3.6 GiB; we stream it and stop after 3 volumes (~20 MB).", {})],
        [("Resampling for scalability ", {"bold": True}),
         ("changes the amount of work only. It adds no anatomical detail.", {})]], size=14, spacing=8)
    footer(s, n)
    notes(s, "We use the public IXI dataset, real T2-weighted scans of healthy subjects. Instead of downloading the "
             "3.6 gigabyte archive we stream it and keep only the first three volumes. From each volume we take an axial "
             "slice and map it to 8 bits with a documented percentile rule. For the scalability experiments we resample the "
             "same slice up to 4096 squared; that changes the workload, not the medical content.")

    # ---------------------------------------------------------- 4. pipeline
    s = new()
    title(s, "Integrated enhancement pipeline", "One upload, six kernel launches on device-resident data, one download")
    stages = [("Input slice", "uint8 H×W", SLATE), ("1. Histogram equalization", "histogram → CDF scan → LUT → map", TEAL),
              ("2. Gaussian 5×5", "denoise (σ = 1 px)", TEAL), ("3. Sobel 3×3", "Gx, Gy, |G|, max, normalize", TEAL),
              ("Edge map", "uint8 H×W", SLATE)]
    bw, gap, y0 = 2.05, 0.43, 2.35
    rect(s, M + bw + gap - 0.15, y0 - 0.4, 3 * bw + 2 * gap + 0.3, 2.1, fill=WHITE, line=TEAL, name="GPU frame")
    text(s, M + bw + gap, y0 - 0.36, 4.0, 0.3, "GPU device memory", size=12, bold=True, color=TEAL)
    for i, (h1, sub, col) in enumerate(stages):
        x = M + i * (bw + gap)
        rect(s, x, y0, bw, 1.35, fill=col)
        text(s, x + 0.12, y0 + 0.15, bw - 0.24, 0.6, h1, size=15, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        text(s, x + 0.12, y0 + 0.78, bw - 0.24, 0.5, sub, size=12, color=WHITE, align=PP_ALIGN.CENTER)
        if i < len(stages) - 1:
            arrow(s, x + bw + 0.04, y0 + 0.675, x + bw + gap - 0.04, y0 + 0.675)
    text(s, M, 4.45, 3.3, 0.3, "H2D copy (once)", size=13, bold=True, color=AMBER)
    text(s, W - M - 3.3, 4.45, 3.3, 0.3, "D2H copy (once)", size=13, bold=True, color=AMBER, align=PP_ALIGN.RIGHT)
    rect(s, M, 5.0, W - 2 * M, 1.5)
    text(s, M + 0.25, 5.12, W - 2 * M - 0.5, 1.3, [
        "• Every stage maps uint8 → uint8, so the order is configurable (we also test Gaussian → HE → Sobel)",
        "• Intermediates never leave the GPU: 2 PCIe transfers instead of 6",
        "• The same pipeline is implemented sequentially (CPU) and in parallel (10 CUDA kernels)"], size=15, spacing=5)
    footer(s, n)
    notes(s, "This is the pipeline. The 8-bit slice is uploaded to the GPU once. Histogram equalization stretches the contrast, "
             "the Gaussian removes noise and Sobel extracts the edges. All intermediates stay in device memory and only the "
             "final image comes back. Because each stage maps 8 bits to 8 bits, we can change the order and we do measure "
             "the alternative order later.")

    # ---------------------------------------------------------- 5. algorithms
    s = new()
    title(s, "Algorithms", "Exact integer arithmetic, so CPU and GPU can be compared bit for bit")
    algos = [("Histogram equalization",
              ["h(v) = #pixels with value v", "cdf(v) = Σ h(u), u ≤ v", "lut(v) = round((cdf − cdf_min)·255 / (N − cdf_min))",
               "out = lut[in]"], "Constant image → identity mapping"),
             ("Gaussian 5×5 (σ = 1)",
              ["g = [1 4 6 4 1] / 16", "G = gᵀg, weights sum to 256", "out = (Σ G·in + 128) >> 8",
               "Separable: row pass, then column pass"], "Borders: clamp-to-edge"),
             ("Sobel 3×3",
              ["Gx = [−1 0 1; −2 0 2; −1 0 1] * I", "Gy = Gxᵀ * I", "|G| = √(Gx² + Gy²)",
               "out = round(255·|G| / max|G|)"], "max|G| needs a global reduction")]
    cw = (W - 2 * M - 2 * 0.3) / 3
    for i, (h1, lines, foot) in enumerate(algos):
        x = M + i * (cw + 0.3)
        rect(s, x, 1.95, cw, 4.6)
        badge(s, x + 0.25, 2.15, str(i + 1))
        text(s, x + 0.85, 2.17, cw - 1.0, 0.45, h1, size=17, bold=True)
        text(s, x + 0.25, 2.9, cw - 0.5, 2.6, [f"• {l}" for l in lines], size=14, font=BODY, spacing=8)
        text(s, x + 0.25, 5.75, cw - 0.5, 0.6, foot, size=13, color=TEAL, bold=True)
    footer(s, n)
    notes(s, "Histogram equalization builds the histogram, its cumulative sum and a lookup table that spreads the gray levels. "
             "The Gaussian is the 5 by 5 binomial kernel, a sigma of one pixel, with integer weights that sum to 256, and it is "
             "separable into a row and a column pass. Sobel computes horizontal and vertical gradients and their magnitude, "
             "normalized by the global maximum. We chose integer weights on purpose: the CPU and the GPU then compute exactly "
             "the same numbers, so correctness can be tested with exact equality.")

    # ---------------------------------------------------------- 6. sequential
    s = new()
    title(s, "Sequential CPU implementation", "Explicit per-pixel loops compiled with Numba @njit, single thread, no fast-math")
    rect(s, M, 1.95, 6.4, 3.55, fill=INK)
    code = ("@njit\n"
            "def gaussian5x5(img, k2d):\n"
            "    for y in range(h):\n"
            "        for x in range(w):\n"
            "            acc = 0\n"
            "            for i in range(-2, 3):\n"
            "                yy = clamp(y + i, 0, h - 1)\n"
            "                for j in range(-2, 3):\n"
            "                    xx = clamp(x + j, 0, w - 1)\n"
            "                    acc += k2d[i+2, j+2] * img[yy, xx]\n"
            "            out[y, x] = (acc + 128) >> 8")
    code_lines = [ln.replace(" ", "\u00a0") for ln in code.split("\n")]   # keep indentation
    text(s, M + 0.25, 2.1, 6.0, 3.3, code_lines, size=12, color=WHITE, font="Courier New", spacing=0)
    text(s, M, 5.7, 6.4, 0.9, "Compiled loops give a fair baseline: an interpreted Python loop would be far slower "
                              "and exaggerate the GPU speed-up.", size=13, color=INK2)
    ctab = []
    for op_, impl, label in [("histogram", "CPU sequential", "Histogram"), ("equalization", "CPU sequential", "Histogram equalization"),
                             ("gaussian", "CPU sequential (direct 5x5)", "Gaussian, direct (25 MAC/px)"),
                             ("gaussian", "CPU sequential (separable)", "Gaussian, separable (10 MAC/px)"),
                             ("sobel", "CPU sequential", "Sobel")]:
        ctab.append([label, f"{g(mid, impl, op_):.2f}", f"{g(big, impl, op_):.1f}"])
    ctab.append(["Full pipeline", f"{P.loc[mid, 'cpu_ms']:.2f}", f"{P.loc[big, 'cpu_ms']:.1f}"])
    table(s, 7.35, 1.95, 5.38, pd.DataFrame(ctab, columns=["CPU stage (median ms)", f"{mid}²", f"{big}²"]),
          col_w=[3.18, 1.1, 1.1], size=13, row_h=0.45)
    text(s, 7.35, 5.25, 5.38, 1.3, [f"• Linear in pixels: {P.loc[sizes[0], 'cpu_ms']:.2f} ms at {sizes[0]}² → "
                                    f"{P.loc[big, 'cpu_ms']:.0f} ms at {big}²",
                                    f"• Separable is {g(big, 'CPU sequential (direct 5x5)') / g(big, 'CPU sequential (separable)'):.1f}× "
                                    "faster on the CPU (compute-bound)"], size=14, spacing=6)
    footer(s, n)
    notes(s, "The sequential version visits one pixel at a time with explicit loops, exactly as in C. We compile these loops "
             "with Numba in single-threaded mode, so the baseline is real machine code and the comparison is fair. The table "
             "shows the measured CPU times. Note that the separable Gaussian is about three times faster on the CPU, because a "
             "single core is limited by the amount of arithmetic. Keep that in mind: on the GPU the same trick behaves differently.")

    # ---------------------------------------------------------- 7. CUDA methodology
    s = new()
    title(s, "CUDA implementation: one thread per pixel", "Ten of our own kernels, five parallel patterns")
    # grid illustration
    gx0, gy0, cell = M, 2.0, 0.55
    for r in range(4):
        for c in range(5):
            rect(s, gx0 + c * cell, gy0 + r * cell, cell - 0.05, cell - 0.05,
                 fill=AMBER if (r, c) == (1, 2) else MINT, shape=MSO_SHAPE.RECTANGLE)
    text(s, gx0, gy0 + 4 * cell + 0.05, 5 * cell, 0.5, "image = grid of blocks", size=12, color=INK2, align=PP_ALIGN.CENTER)
    bx0, by0, tc = 3.75, 2.0, 0.27
    for r in range(8):
        for c in range(8):
            rect(s, bx0 + c * tc, by0 + r * tc, tc - 0.04, tc - 0.04, fill=AMBER if (r, c) == (3, 5) else TINT,
                 shape=MSO_SHAPE.RECTANGLE)
    arrow(s, gx0 + 3 * cell, gy0 + 1.5 * cell, bx0 - 0.08, by0 + 1.0, color=AMBER)
    text(s, bx0, by0 + 8 * tc + 0.05, 8 * tc, 0.5, "block = threads, 1 per pixel", size=12, color=INK2, align=PP_ALIGN.CENTER)
    text(s, M, 4.85, 6.0, 1.7, ["x = blockIdx.x*blockDim.x + threadIdx.x;", "y = blockIdx.y*blockDim.y + threadIdx.y;",
                                "grid = (ceil(W/bx), ceil(H/by));", "if (x >= W || y >= H) return;"],
         size=13, font="Courier New", spacing=3)
    ktab = pd.DataFrame([
        ["histogram_global_atomic", "scatter + global atomics"],
        ["histogram_shared_privatized", "per-block smem histogram"],
        ["equalization_build_lut", "parallel prefix sum (scan)"],
        ["apply_lut", "map, LUT in shared mem"],
        ["gaussian5x5_global / _shared", "stencil (global / tiled)"],
        ["gaussian_row_pass + col_pass", "separable stencil"],
        ["sobel_magnitude", "stencil + warp-shuffle max"],
        ["sobel_normalize", "map"]], columns=["Kernel", "Parallel pattern"])
    table(s, 6.75, 1.95, 5.98, ktab, col_w=[3.3, 2.68], size=12, row_h=0.42)
    text(s, 6.75, 5.85, 5.98, 0.7, "Host: compile once, allocate once, launch on one stream, time with CUDA events.",
         size=13, color=INK2)
    footer(s, n)
    notes(s, "In CUDA the image becomes a grid of blocks, and each block is a small tile of threads, one thread per output pixel. "
             "The thread computes its pixel coordinates from its block and thread indices, and the threads that fall outside the "
             "image simply return. We wrote ten kernels covering five parallel patterns: atomic scatter for the histogram, a "
             "parallel prefix sum for the CDF, maps, stencils for the filters, and a reduction for the Sobel maximum.")

    # ---------------------------------------------------------- 8. configuration & memory
    s = new()
    title(s, "Kernel configuration and memory model", f"Launch plan for a {mid} × {mid} image (from the compiled kernels)")
    res = meta["kernel_resources"]
    blk = (16, 16)
    g2 = f"{-(-mid // 16)} × {-(-mid // 16)}"
    g1 = f"{-(-mid * mid // 256)}"
    gh = min(-(-mid * mid // 256), info["multiprocessors"] * (info["max_threads_per_sm"] // 256))
    ltab = pd.DataFrame([
        ["histogram (privatized)", f"{gh}", "256", res["histogram_shared_privatized"]["num_regs"], "1024"],
        ["scan + LUT", "1", "256", res["equalization_build_lut"]["num_regs"], "2052"],
        ["apply_lut", g1, "256", res["apply_lut"]["num_regs"], "256"],
        ["gaussian global", g2, "16 × 16", res["gaussian5x5_global"]["num_regs"], "0"],
        ["gaussian shared", g2, "16 × 16", res["gaussian5x5_shared"]["num_regs"], "400 (20×20 tile)"],
        ["gaussian row / col", g2, "16 × 16", f"{res['gaussian_row_pass']['num_regs']} / {res['gaussian_col_pass']['num_regs']}", "0"],
        ["sobel magnitude", g2, "16 × 16", res["sobel_magnitude"]["num_regs"], "128"],
        ["sobel normalize", g1, "256", res["sobel_normalize"]["num_regs"], "0"]],
        columns=["Kernel", "Grid (blocks)", "Block", "Regs", "Shared B/block"])
    table(s, M, 1.95, 7.4, ltab, col_w=[2.2, 1.4, 1.1, 0.8, 1.9], size=12, row_h=0.42)
    mem = [("Global", "images, histogram, LUT, intermediates", SLATE),
           ("Shared", "tiles, private histograms, scan buffers, LUT", TEAL),
           ("Constant", "Gaussian weights (broadcast)", AMBER),
           ("Registers", "accumulators, gradients", INK)]
    for i, (h1, body, col) in enumerate(mem):
        y = 1.95 + i * 0.98
        rect(s, 8.35, y, 4.38, 0.82)
        rect(s, 8.5, y + 0.2, 0.42, 0.42, fill=col, shape=MSO_SHAPE.OVAL)
        text(s, 9.1, y + 0.08, 3.5, 0.32, h1, size=15, bold=True)
        text(s, 9.1, y + 0.4, 3.55, 0.4, body, size=12, color=INK2)
    text(s, 8.35, 5.95, 4.38, 0.6, "Sync: __syncthreads(), atomicAdd / atomicMax, __shfl_down_sync",
         size=12, color=INK2)
    footer(s, n)
    notes(s, f"This table is the exact launch configuration for a {mid} by {mid} image, with the register and shared-memory "
             "usage reported by the compiler. 2-D kernels use 16 by 16 blocks, so a 128 by 128 grid. The scan uses a single block "
             "of 256 threads, one per histogram bin. On the right is the memory model: global memory for the images, shared "
             "memory for tiles, private histograms and scan buffers, constant memory for the broadcast filter weights, and "
             "registers for accumulators.")

    # ---------------------------------------------------------- 9. optimizations
    s = new()
    title(s, "Optimization techniques", "What we changed, and why it should help")
    # tile diagram
    tx, ty, cs = M + 0.2, 2.15, 0.25
    for r in range(10):
        for c in range(10):
            inner = 2 <= r < 8 and 2 <= c < 8
            rect(s, tx + c * cs, ty + r * cs, cs - 0.03, cs - 0.03, fill=TEAL if inner else MINT, shape=MSO_SHAPE.RECTANGLE)
    text(s, M, ty + 10 * cs + 0.1, 3.0, 0.9, "Shared tile = block + 2-px halo, loaded once and reused 25×",
         size=12, color=INK2)
    opts = [("Shared-memory privatized histogram", "On-chip atomics per block, then ≤ 256 global atomics: removes contention on the background bin."),
            ("Shared-memory tiled Gaussian", "Cooperative coalesced tile load + __syncthreads(); 400 B per 16×16 block."),
            ("Separable Gaussian", "Row pass + column pass: 10 instead of 25 loads and MACs per pixel, uint16 intermediate."),
            ("Block tuning and occupancy", "8×8, 16×16, 32×8, 32×32 swept; registers and smem set how many blocks fit per SM."),
            ("Device-resident pipeline, pinned memory", "2 transfers instead of 6; page-locked buffers for faster DMA.")]
    for i, (h1, body) in enumerate(opts):
        y = 1.95 + i * 0.93
        rect(s, 3.85, y, 8.88, 0.8)
        badge(s, 4.0, y + 0.19, str(i + 1), d=0.42)
        text(s, 4.6, y + 0.06, 8.0, 0.32, h1, size=15, bold=True)
        text(s, 4.6, y + 0.39, 8.0, 0.4, body, size=13, color=INK2)
    footer(s, n)
    notes(s, "These are the optimizations we measured. One, privatize the histogram in shared memory, so the many updates to "
             "the same bin happen on chip. Two, tile the Gaussian input into shared memory with a two-pixel halo so every byte "
             "is loaded once per block. Three, the separable filter, which cuts the work from 25 to 10 per pixel. Four, block-size "
             "tuning and occupancy. And five, keeping the whole pipeline on the device and using pinned host memory.")

    # ---------------------------------------------------------- 10. setup
    s = new()
    title(s, "Experimental setup and correctness", "Timing with CUDA events; every timed GPU result checked against the CPU")
    _m = re.search(r"release ([\d.]+)", info["compiler"])
    compiler_short = f"NVCC {_m.group(1)}" if _m else info["compiler"]
    etab = pd.DataFrame([
        ["GPU", f"{gpu}, CC {info['compute_capability']}, {info['multiprocessors']} SMs"],
        ["GPU memory", f"{info['total_memory_gb']:.0f} GB, peak ≈ {info.get('peak_bandwidth_gbs', 0):.0f} GB/s, L2 {info['l2_cache_kb'] / 1024:.0f} MB"],
        ["CPU", f"{cpu} (1 thread)"],
        ["Software", f"{info['backend'].split(' (')[0]}, {compiler_short}, CUDA driver {info['driver_cuda_version']}"],
        ["Sizes", ", ".join(f"{s_}²" for s_ in sizes)],
        ["Repeats", f"GPU {meta['gpu_repeats']}, CPU {meta['cpu_repeats']} (median); warm-up ≥ 150 ms"],
        ["Kernel time", "CUDA events around launches only"],
        ["End-to-end", "CUDA events: H2D + kernels + D2H"]], columns=["Item", "Setting"])
    table(s, M, 1.95, 7.6, etab, col_w=[1.6, 6.0], size=12, row_h=0.41)
    if "comparisons" in corr:          # notebook / Colab schema: one row per image x operation
        total_cmp = int(corr["comparisons"].sum())
        exact = int(corr.loc[corr["all_exact"].astype(bool), "comparisons"].sum())
    else:                              # run_benchmarks.py schema: one row per comparison
        total_cmp, exact = len(corr), int(corr["exact"].sum())
    max_err = float(corr["max_abs_error"].max())
    max_err_txt = "0" if max_err == 0 else f"{max_err:g}"
    stat = [(f"{n_pass}", "automated tests passed (local run)" + (f" ({n_fail} failed)" if n_fail else "")),
            (f"{exact}/{total_cmp}", "CPU-vs-GPU comparisons identical"),
            (max_err_txt, "max |CPU − GPU| over all comparisons")]
    for i, (big_t, lab) in enumerate(stat):
        y = 1.95 + i * 1.5
        rect(s, 8.65, y, 4.08, 1.3, fill=INK)
        text(s, 8.85, y + 0.08, 3.7, 0.7, big_t, size=36, bold=True, color=MINT, font=HEAD)
        text(s, 8.85, y + 0.78, 3.7, 0.45, lab, size=13, color=WHITE)
    text(s, M, 5.95, 7.6, 0.8, "Tests: 1×1, non-square, sizes not divisible by the block, constant, low/high contrast, "
                               "noisy, sharp steps, all block shapes and all Gaussian variants.", size=13, color=INK2)
    footer(s, n)
    notes(s, "Here is the setup. Kernel time is measured with CUDA events by the GPU itself; end-to-end time adds the two PCIe "
             "copies. We warm up the GPU, repeat each measurement and report medians. On correctness: the automated test suite "
             "covers edge cases such as a one-pixel image, non-square images and sizes that are not multiples of the block, and "
             "every GPU output is bit-identical to the CPU output. The maximum error is zero.")

    # ---------------------------------------------------------- 11. visual
    s = new()
    title(s, "Visual results on a real MRI slice", "GPU output, identical to the CPU reference")
    vis = os.path.join(figs, "visual_results.png")
    if not os.path.exists(vis):        # notebook results: one figure per slice, first = base slice
        vis = sorted(os.path.join(figs, f) for f in os.listdir(figs) if f.startswith("visual_") and f.endswith(".png"))[0]
    pic = picture(s, vis, M, 1.8, h=3.85, name="Visual results")
    px_ = M + pic.width / 914400 + 0.3
    obs = [("1", "Equalization", "Spreads the gray levels over the full range (panel 2 → 4): anatomy becomes easier to see."),
           ("2", "Gaussian 5×5", "Smooths noise, including the noise that equalization amplified in the background."),
           ("3", "Sobel", "Marks tissue boundaries; the last panel is the final output of the whole pipeline.")]
    for i, (b_, h1, body) in enumerate(obs):
        y_ = 1.8 + i * 1.32
        rect(s, px_, y_, W - M - px_, 1.2)
        badge(s, px_ + 0.16, y_ + 0.14, b_, size=12, d=0.36)
        text(s, px_ + 0.65, y_ + 0.16, W - M - px_ - 0.8, 0.35, h1, size=15, bold=True)
        text(s, px_ + 0.18, y_ + 0.55, W - M - px_ - 0.36, 0.6, body, size=12, color=INK2)
    oe = rd("order_effect")
    a = oe[oe["order"].str.startswith("HE")]
    b = oe[oe["order"].str.startswith("Gaussian")]
    takeaway(s, 5.95, f"HE stretches contrast but also amplifies background noise. Background noise (std, lower is better): "
                      f"HE→Gauss {a['enhanced_background_std'].mean():.1f} vs Gauss→HE {b['enhanced_background_std'].mean():.1f} (mean of 3 slices).")
    footer(s, n)
    notes(s, "These are real outputs from the GPU: the original slice and its histogram, the equalized image and its flattened "
             "histogram, the Gaussian-denoised image, the Sobel edge map, and the final pipeline output. Equalization makes the "
             "anatomy much more visible but also amplifies the noise in the black background. We measured the stage order: "
             "denoising before equalization does not remove this effect, because the equalization re-stretches the residual noise. "
             "So no order is universally best.")

    # ---------------------------------------------------------- 12. results: time
    s = new()
    title(s, "Results: CPU vs GPU execution time", hw_line)
    cd = CategoryChartData()
    cd.categories = [f"{s_}²" for s_ in sizes]
    cd.add_series("CPU sequential", [round(v, 4) for v in pipe["cpu_ms"]])
    cd.add_series("GPU end-to-end (H2D + kernels + D2H)", [round(v, 4) for v in pipe["gpu_gpu_total_ms"]])
    cd.add_series("GPU kernels only", [round(v, 4) for v in pipe["gpu_kernels_ms"]])
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(M), Inches(1.85), Inches(7.3), Inches(4.75), cd)
    gf.name = "Pipeline time chart"
    ch = gf.chart
    style_chart(ch)
    color_series(ch, [SLATE, AMBER, TEAL], line=True)
    log_axis(ch)
    ch.value_axis.tick_labels.number_format = "0.###"
    ch.value_axis.tick_labels.number_format_is_linked = False
    axis_title(ch.value_axis, "Pipeline time, ms (log scale)")
    axis_title(ch.category_axis, "Image size")
    rtab = pd.DataFrame([[f"{s_}²", f"{P.loc[s_, 'cpu_ms']:.2f}", f"{P.loc[s_, 'gpu_kernels_ms']:.3f}",
                          f"{P.loc[s_, 'gpu_gpu_total_ms']:.3f}"] for s_ in sizes],
                        columns=["Size", "CPU ms", "GPU kernels", "GPU e2e"])
    table(s, 8.2, 1.95, 4.53, rtab, col_w=[0.9, 1.15, 1.24, 1.24], size=13, row_h=0.45)
    text(s, 8.2, 4.85, 4.53, 1.6, [f"• {P.loc[big, 'cpu_ms']:.0f} ms → {P.loc[big, 'gpu_kernels_ms']:.2f} ms of GPU kernels at {big}²",
                                   "• CPU grows linearly with pixels",
                                   "• GPU time is nearly flat until the GPU is full"], size=14, spacing=6)
    footer(s, n)
    notes(s, f"This is the main result, on a log scale. The CPU time grows linearly with the image. The GPU kernel time is almost "
             f"flat for small images, because there is not enough work to fill the GPU, and then grows linearly too. At {big} squared "
             f"the whole pipeline takes {P.loc[big, 'cpu_ms']:.0f} milliseconds on one CPU core and {P.loc[big, 'gpu_kernels_ms']:.2f} "
             f"milliseconds of GPU kernel time. The orange line includes the PCIe transfers, and that gap is the next point.")

    # ---------------------------------------------------------- 13. speedup & breakdown
    s = new()
    title(s, "Speed-up, scalability and where the GPU time goes",
          f"Kernels reach {P['speedup_kernels'].max():.0f}×, but PCIe copies hold the end-to-end speed-up to {P['speedup_end_to_end'].max():.0f}×  ·  speed-up = CPU time / GPU time")
    cd = CategoryChartData()
    cd.categories = [f"{s_}²" for s_ in sizes]
    cd.add_series("Kernels only", [round(v, 1) for v in pipe["speedup_kernels"]])
    cd.add_series("End-to-end", [round(v, 1) for v in pipe["speedup_end_to_end"]])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(M), Inches(1.85), Inches(6.0), Inches(4.75), cd)
    gf.name = "Speed-up chart"
    ch = gf.chart
    style_chart(ch)
    color_series(ch, [TEAL, AMBER])
    ch.plots[0].gap_width = 60
    ch.plots[0].overlap = -10
    data_labels(ch.plots[0], fmt='0"×"')
    axis_title(ch.value_axis, "Speed-up over CPU (×)")
    cd = CategoryChartData()
    cd.categories = [f"{s_}²" for s_ in sizes]
    parts = [("H2D copy", "gpu_h2d_ms"), ("Histogram eq.", "gpu_equalize_ms"), ("Gaussian", "gpu_gaussian_ms"),
             ("Sobel", "gpu_sobel_ms"), ("D2H copy", "gpu_d2h_ms")]
    tot = sum(pipe[c_] for _, c_ in parts)
    for lab, c_ in parts:
        cd.add_series(lab, [round(v, 4) for v in (pipe[c_] / tot)])
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_STACKED_100, Inches(6.9), Inches(1.85), Inches(5.83), Inches(4.75), cd)
    gf.name = "Time breakdown chart"
    ch = gf.chart
    style_chart(ch)
    color_series(ch, [AMBER, TEAL, RGBColor(0x5F, 0xB8, 0xAD), INK, RGBColor(0xF2, 0xC0, 0x6B)])
    ch.plots[0].gap_width = 45
    ch.value_axis.tick_labels.number_format = "0%"
    ch.value_axis.tick_labels.number_format_is_linked = False
    ch.category_axis.reverse_order = True
    for ser in ch.plots[0].series:
        ser.format.line.color.rgb = WHITE
        ser.format.line.width = Pt(1.5)
    axis_title(ch.value_axis, "Share of GPU end-to-end time")
    footer(s, n)
    tf_big = P.loc[big, "transfer_fraction"] * 100
    notes(s, f"On the left, the speed-up. Counting only kernels, it grows from {P.loc[sizes[0], 'speedup_kernels']:.0f} times at "
             f"{sizes[0]} squared to about {P['speedup_kernels'].max():.0f} times once the GPU is saturated. Including the transfers, "
             f"it is {P.loc[sizes[0], 'speedup_end_to_end']:.0f} to {P['speedup_end_to_end'].max():.0f} times. The right chart shows "
             f"why: for large images the two PCIe copies, in amber, take about {tf_big:.0f} percent of the GPU time. Moving the "
             "image costs more than processing it, which is why we keep the whole pipeline on the device.")

    # ---------------------------------------------------------- 14. optimization results
    s = new()
    title(s, "Optimization results: what helped most", f"Kernel times measured on the {gpu}")
    gs = [s_ for s_ in sizes if s_ >= 1024]
    cd = CategoryChartData()
    cd.categories = [f"{s_}²" for s_ in gs]
    for impl, lab in [("CUDA global", "Global (baseline)"), ("CUDA shared", "Shared tiles"), ("CUDA separable", "Separable")]:
        cd.add_series(lab, [round(g(s_, impl), 4) for s_ in gs])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(M), Inches(1.85), Inches(4.3), Inches(3.6), cd)
    gf.name = "Gaussian variants chart"
    ch = gf.chart
    style_chart(ch, size=11)
    color_series(ch, [SLATE, AMBER, TEAL])
    ch.has_title = True
    ch.chart_title.text_frame.text = "Gaussian 5×5 kernel (ms)"
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
    ch.plots[0].gap_width = 70
    hc_s = hc.copy()
    hc_s["short"] = hc_s["image"].str.split(" \\(").str[0]
    cd = CategoryChartData()
    hc_cats = list(dict.fromkeys(hc_s["short"]))
    cd.categories = hc_cats
    for v, lab in [("global_atomic", "Global atomics"), ("shared_privatized", "Shared privatized")]:
        cd.add_series(lab, [round(float(hc_s[(hc_s["short"] == im) & (hc_s["variant"] == v)]["median_ms"].iloc[0]), 4)
                            for im in hc_cats])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(M + 4.5), Inches(1.85), Inches(4.0), Inches(3.6), cd)
    gf.name = "Histogram contention chart"
    ch = gf.chart
    style_chart(ch, size=11)
    color_series(ch, [SLATE, TEAL])
    ch.has_title = True
    data_labels(ch.plots[0], fmt="0.000", size=9)
    ch.chart_title.text_frame.text = f"Histogram, {hc['size'].iloc[0]} (ms)"
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
    ch.plots[0].gap_width = 70
    kern = list(dict.fromkeys(blocks["kernel"]))
    cd = CategoryChartData()
    cd.categories = [k.replace("gaussian ", "G. ") for k in kern]
    for bl in dict.fromkeys(blocks["block"]):
        cd.add_series(bl, [round(float(blocks[(blocks["kernel"] == k) & (blocks["block"] == bl)]["median_ms"].iloc[0]), 4)
                           for k in kern])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(M + 8.7), Inches(1.85), Inches(3.43), Inches(3.6), cd)
    gf.name = "Block size chart"
    ch = gf.chart
    style_chart(ch, size=10)
    color_series(ch, [RGBColor(0xB9, 0xC4, 0xCA), TEAL, RGBColor(0x5F, 0xB8, 0xAD), AMBER])
    ch.has_title = True
    ch.chart_title.text_frame.text = f"Block size, {blocks['image'].iloc[0]} (ms)"
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
    ch.plots[0].gap_width = 50
    h = hc.set_index(["image", "variant"])["median_ms"]
    mri = [i for i in hc["image"] if i.startswith("MRI")][0]
    rel = g(mid, "CUDA shared") / g(mid, "CUDA global") - 1
    take = [("Privatized histogram", f"{h[(mri, 'global_atomic')] / h[(mri, 'shared_privatized')]:.0f}× faster", TEAL),
            ("Separable Gaussian", f"{g(mid, 'CUDA global') / g(mid, 'CUDA separable'):.2f}× vs global at {mid}²", TEAL),
            ("Shared-memory tiles", f"{abs(rel) * 100:.0f} % {'slower' if rel > 0 else 'faster'} than global", AMBER if rel > 0 else TEAL)]
    for i, (h1, v, col) in enumerate(take):
        x = M + i * 4.115
        rect(s, x, 5.65, 3.87, 0.95)
        rect(s, x + 0.18, 5.93, 0.38, 0.38, fill=col, shape=MSO_SHAPE.OVAL)
        text(s, x + 0.7, 5.72, 3.1, 0.35, h1, size=14, bold=True)
        text(s, x + 0.7, 6.08, 3.1, 0.4, v, size=14, color=INK2)
    footer(s, n)
    bw_glob = ops[(ops['size'] == big) & (ops['implementation'] == 'CUDA global')]['effective_bw_gbs'].iloc[0]
    if rel > 0.02:
        tile_txt = (f"the shared-memory tiled version is {rel * 100:.0f} percent slower than the plain global-memory version: "
                    "modern GPUs already cache those overlapping reads in L1 and L2, so the tile mostly adds halo loads and a barrier")
    elif rel < -0.02:
        tile_txt = (f"the shared-memory tiled version is {abs(rel) * 100:.0f} percent faster than the plain global-memory version, "
                    "a modest gain because the hardware cache already captures part of that reuse")
    else:
        tile_txt = "the shared-memory tiled version is about as fast as the plain global-memory version, because the cache already captures that reuse"
    bl_best = blocks.loc[blocks.groupby("kernel")["median_ms"].idxmin()]
    bl_worst = blocks.loc[blocks.groupby("kernel")["median_ms"].idxmax()]
    best_txt = ", ".join(sorted({f"{r['block']}" for _, r in bl_best.iterrows()}))
    worst_txt = ", ".join(sorted({f"{r['block']}" for _, r in bl_worst.iterrows()}))
    occ_min = blocks["theoretical_occupancy"].min()
    occ_txt = ("all configurations reach full theoretical occupancy on this GPU, so the differences come from memory access patterns"
               if occ_min >= 0.99 else f"the largest blocks lower theoretical occupancy to {occ_min:.2f}")
    notes(s, "Three findings. Left: for the Gaussian, the separable version is fastest for large images, and "
             f"{tile_txt}. The global kernel uses only about {bw_glob / info.get('peak_bandwidth_gbs', 1) * 100:.0f} percent of the DRAM bandwidth, "
             "so it is limited by the number of load instructions, which is exactly what the separable version reduces. Middle: privatizing the histogram removes "
             f"atomic contention and is about {h[(mri, 'global_atomic')] / h[(mri, 'shared_privatized')]:.0f} times faster on the MRI slice. "
             f"Right: the fastest block shapes were {best_txt} and the slowest {worst_txt}; {occ_txt}.")

    # ---------------------------------------------------------- 15. bottlenecks
    s = new()
    title(s, "Bottlenecks and technical discussion", "Measured, not assumed")
    bt = [("PCIe transfers", f"{P.loc[[x for x in sizes if x >= 1024], 'transfer_fraction'].min() * 100:.0f}–{P.loc[[x for x in sizes if x >= 1024], 'transfer_fraction'].max() * 100:.0f} % of GPU end-to-end time for ≥ 1024²; "
                             f"pinned memory: {tr[(tr['size'] == big) & (tr['host_memory'] == 'pageable') & (tr['direction'] == 'H2D')]['bandwidth_gbs'].iloc[0]:.1f} → "
                             f"{tr[(tr['size'] == big) & (tr['host_memory'] == 'pinned') & (tr['direction'] == 'H2D')]['bandwidth_gbs'].iloc[0]:.1f} GB/s"),
          ("Memory instructions, not FLOPs", f"Gaussian global uses {ops[(ops['size'] == big) & (ops['implementation'] == 'CUDA global')]['effective_bw_gbs'].iloc[0]:.0f} of "
                                              f"~{info.get('peak_bandwidth_gbs', 0):.0f} GB/s (load-issue bound); separable reaches "
                                              f"{ops[(ops['size'] == big) & (ops['implementation'] == 'CUDA separable')]['effective_bw_gbs'].iloc[0]:.0f} GB/s "
                                              f"({ops[(ops['size'] == big) & (ops['implementation'] == 'CUDA separable')]['effective_bw_gbs'].iloc[0] / info.get('peak_bandwidth_gbs', 1) * 100:.0f} % of peak; its "
                                              f"{big * big * 2 / 2 ** 20:.0f} MB buffer vs {info['l2_cache_kb'] / 1024:.0f} MB L2)"),
          ("Atomic contention", f"{float(hc[hc['image'] == mri]['largest_bin_fraction'].iloc[0]) * 100:.0f} % of MRI pixels are in one bin; "
                                "fixed by shared-memory privatization"),
          ("Small images", f"{sizes[0]}² = {sizes[0] ** 2:,} threads ≈ {sizes[0] ** 2 / (info['multiprocessors'] * info['max_threads_per_sm']):.1f}× resident capacity: "
                           "launch overhead dominates, speed-up only " f"{P.loc[sizes[0], 'speedup_end_to_end']:.0f}× end-to-end")]
    for i, (h1, body) in enumerate(bt):
        y = 1.95 + i * 1.15
        rect(s, M, y, W - 2 * M, 0.98)
        badge(s, M + 0.22, y + 0.28, str(i + 1), fill=AMBER if i == 0 else TEAL)
        text(s, M + 0.85, y + 0.1, 11.0, 0.36, h1, size=16, bold=True)
        text(s, M + 0.85, y + 0.48, 11.2, 0.45, body, size=14, color=INK2)
    footer(s, n)
    notes(s, "To summarise the bottlenecks, in order. First, PCIe transfers dominate end-to-end time for large images; pinned memory "
             "helps, and CUDA streams could overlap copies with computation. Second, the stencil kernels are limited by memory "
             "instructions rather than arithmetic, which is why cutting the number of loads (the separable filter) helped most. Third, atomic "
             "contention in the histogram, which privatization fixed. Fourth, small images do not have enough parallel work, so "
             "launch overhead dominates. In every size we tested, the GPU was still faster end-to-end.")

    # ---------------------------------------------------------- 16. conclusion
    s = new(dark=True)
    title(s, "Conclusion", dark=True)
    stats = [(f"{P['speedup_kernels'].max():.0f}×", "max kernel speed-up"),
             (f"{P['speedup_end_to_end'].max():.0f}×", "max end-to-end speed-up"),
             (max_err_txt, "max |CPU − GPU| error")]
    for i, (v, lab) in enumerate(stats):
        x = M + i * 4.13
        text(s, x, 1.55, 3.9, 0.95, v, size=48, bold=True, color=MINT, font=HEAD)
        text(s, x, 2.5, 3.9, 0.4, lab, size=14, color=WHITE)
    text(s, M, 3.3, W - 2 * M, 2.9, [
        "• A complete MRI enhancement pipeline: sequential CPU reference and 10 of our own CUDA kernels, bit-identical outputs",
        "• Speed-up grows with image size until the GPU is saturated; for large images data movement, not computation, is the bottleneck",
        "• Optimizations depend on the architecture: privatization and the separable filter helped most; " + (
            f"shared-memory tiling was {abs(rel) * 100:.0f} % faster than the cached global kernel" if rel < -0.02 else
            f"shared-memory tiling was {rel * 100:.0f} % slower than the cached global kernel" if rel > 0.02 else
            "shared-memory tiling made little difference"),
        "• Medically: equalization reveals anatomy but amplifies background noise, and stage order changes the edge map",
        "• Next: CUDA streams to overlap transfers across a volume, CLAHE, 3-D processing"], size=16, color=WHITE, spacing=8)
    text(s, M, 6.55, W - 2 * M, 0.4, "Thank you. Questions?  ·  TEAM 12",
         size=12, color=MINT)
    notes(s, "To conclude: we built the full pipeline twice and the outputs match exactly. The GPU gives large speed-ups once the "
             "image is big enough, and the remaining cost is mainly data movement. Not every textbook optimization pays off on a "
             "modern GPU, so measuring was essential. Medically, equalization improves visibility but amplifies noise. Thank you, "
             "we are happy to take questions.")

    assert n == 17, f'expected 17 slides, built {n}: update the agenda slide references'
    prs.save(out_path)
    # Speaker notes as a separate document for rehearsal.
    lines = ["# TEAM 12 – Speaker notes (10-minute presentation)\n",
             f"Generated from `{os.path.basename(out_path)}`; numbers come from `{os.path.relpath(results, ROOT).replace(os.sep, '/')}`.\n"]
    total = 0
    for i, sl in enumerate(prs.slides, 1):
        ttl = next((sh.text_frame.text for sh in sl.shapes if sh.name == "Title"), f"Slide {i}")
        note = sl.notes_slide.notes_text_frame.text
        words = len(note.split())
        total += words
        lines.append(f"## Slide {i}: {ttl}\n\n*~{words / 140 * 60:.0f} s*\n\n{note}\n")
    lines.insert(2, f"Total: {total} words, about {total / 140:.1f} minutes at 140 words per minute.\n")
    with open(os.path.join(os.path.dirname(out_path), "speaker_notes.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "benchmarks", "results", "rtx4060_local"))
    ap.add_argument("--out", default=os.path.join(ROOT, "presentation", "Team12_CUDA_MRI_Enhancement_Presentation.pptx"))
    ap.add_argument("--tests", type=int, default=None,
                    help="number of passing tests to show (default: run pytest and count)")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    k = build(a.results, a.out, tests=a.tests)
    print(f"wrote {a.out} ({k} slides) from {a.results}")
    # Always export the PDF next to the .pptx (PowerPoint/LibreOffice if present, else built-in renderer).
    from render_deck import pptx_to_pdf
    pdf, how = pptx_to_pdf(a.out)
    print(f"wrote {pdf} via {how}")
