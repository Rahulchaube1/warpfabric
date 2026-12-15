#!/usr/bin/env python3
"""Build a publication-grade IEEE Two-Column Research Paper (.docx) for WarpFabric v0.1.0.

Follows official IEEE Conference / Transactions MS Word formatting specifications:
- US Letter (8.5 x 11 in), margins: top 0.75 in, bottom 1.0 in, left/right 0.625 in
- Section 1 (1-column): 24 pt Times New Roman centered Title, 11 pt Author, 10 pt Italic Affiliation
- Section 2 (2-column, 3.50 in columns, 0.25 in gutter):
  - 9 pt Bold Abstract (starting with Bold Italic "Abstract—") & Index Terms ("Index Terms—")
  - 10 pt Centered SMALL CAPS Roman-numeral section headings (I., II., ...)
  - 10 pt Left Italic lettered subsection headings (A., B., ...)
  - 10 pt Times New Roman single-spaced justified body with 0.17 in first-line indent
  - 8 pt Figure captions ("Fig. N.") below figures; 8 pt SMALL CAPS Table captions ("TABLE I") above tables
  - Authentic IEEE 3-rule booktabs tables (no vertical rules)
  - 8 pt hanging-indent IEEE numbered references [1]–[30]
"""
from __future__ import annotations

import json
from pathlib import Path
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "paper" / "ieee_assets"
DATA_PATH = ROOT / "paper" / "data" / "paper_benchmarks.json"
OUT_DOCX = ROOT / "paper" / "dist" / "WarpFabric_IEEE_Paper_v0.1.0.docx"

FONT_SERIF = "Times New Roman"
FONT_MONO = "Courier New"
INK = RGBColor(0x00, 0x00, 0x00)


# ---------------------------------------------------------------------------
# OOXML Helper Primitives for Exact IEEE Typography & Layout
# ---------------------------------------------------------------------------
def configure_section_margins(section):
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(0.625)
    section.right_margin = Inches(0.625)
    section.header_distance = Inches(0.35)
    section.footer_distance = Inches(0.5)


def set_section_columns(section, num_cols: int, space_in: float = 0.25):
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), str(num_cols))
    cols.set(qn("w:space"), str(int(space_in * 1440)))
    cols.set(qn("w:equalWidth"), "1")


def switch_columns(doc: Document, num_cols: int):
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    configure_section_margins(sec)
    set_section_columns(sec, num_cols, 0.25 if num_cols == 2 else 0.0)
    return sec


def style_run(run, size_pt: float = 10.0, bold: bool = False, italic: bool = False,
              small_caps: bool = False, mono: bool = False, color: RGBColor = INK):
    run.font.name = FONT_MONO if mono else FONT_SERIF
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    fname = FONT_MONO if mono else FONT_SERIF
    rFonts.set(qn("w:ascii"), fname)
    rFonts.set(qn("w:hAnsi"), fname)
    rFonts.set(qn("w:cs"), fname)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.small_caps = small_caps
    run.font.color.rgb = color


def add_ieee_body(doc: Document, text: str, first_para: bool = False):
    """Add a 10 pt Times New Roman justified IEEE body paragraph (0.17 in first-line indent)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.line_spacing = 1.0
    pf.space_before = Pt(0)
    pf.space_after = Pt(2.5)
    pf.first_line_indent = Inches(0.0 if first_para else 0.17)
    r = p.add_run(text)
    style_run(r, 10.0)
    return p


def add_ieee_section(doc: Document, roman: str, title: str):
    """IEEE Level-1 Section Heading: Centered, 10 pt SMALL CAPS, Roman Numeral."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(9)
    pf.space_after = Pt(4)
    pf.line_spacing = 1.0
    pf.keep_with_next = True
    r_num = p.add_run(f"{roman}.  ")
    style_run(r_num, 10.0)
    r_txt = p.add_run(title)
    style_run(r_txt, 10.0, small_caps=True)
    return p


def add_ieee_subsection(doc: Document, letter: str, title: str):
    """IEEE Level-2 Subsection Heading: Left-aligned, 10 pt Italic."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.space_before = Pt(6)
    pf.space_after = Pt(2.5)
    pf.line_spacing = 1.0
    pf.keep_with_next = True
    r = p.add_run(f"{letter}.  {title}")
    style_run(r, 10.0, italic=True)
    return p


def add_ieee_equation(doc: Document, eq_text: str, eq_num: int):
    """Centered equation with right-aligned IEEE parenthesized equation number inside a 3.5 in column."""
    from docx.enum.text import WD_TAB_ALIGNMENT
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.space_before = Pt(3.5)
    pf.space_after = Pt(3.5)
    pf.line_spacing = 1.0
    pf.first_line_indent = Inches(0)
    pf.tab_stops.add_tab_stop(Inches(1.62), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Inches(3.48), WD_TAB_ALIGNMENT.RIGHT)
    r_eq = p.add_run(f"\t{eq_text}")
    style_run(r_eq, 8.6, italic=True)
    r_num = p.add_run(f"\t({eq_num})")
    style_run(r_num, 8.8, italic=False)
    return p


def set_cell_borders(cell, top=None, bottom=None):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for side, spec in [("top", top), ("bottom", bottom), ("left", "none"), ("right", "none")]:
        el = OxmlElement(f"w:{side}")
        if spec == "none" or spec is None:
            el.set(qn("w:val"), "none")
        else:
            val, sz = spec
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
        borders.append(el)
    tcPr.append(borders)


def set_cell_margins(cell, top=35, bottom=35, left=60, right=60):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_ieee_table(doc: Document, roman_num: str, caption: str, headers: list[str],
                   rows: list[list[str]], col_widths_in: list[float],
                   full_width: bool = False, right_align_cols: set[int] | None = None,
                   center_align_cols: set[int] | None = None):
    """Authentic IEEE Table: 8 pt SMALL CAPS caption ABOVE, 3-rule booktabs borders, zero vertical lines."""
    right_align_cols = right_align_cols or set()
    center_align_cols = center_align_cols or set()
    if full_width:
        switch_columns(doc, 1)

    # Caption line 1: TABLE I
    pc1 = doc.add_paragraph()
    pc1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc1.paragraph_format.space_before = Pt(6)
    pc1.paragraph_format.space_after = Pt(1)
    pc1.paragraph_format.keep_with_next = True
    rc1 = pc1.add_run(f"TABLE {roman_num}")
    style_run(rc1, 8.0, bold=False)

    # Caption line 2: SMALL CAPS descriptive title
    pc2 = doc.add_paragraph()
    pc2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc2.paragraph_format.space_before = Pt(0)
    pc2.paragraph_format.space_after = Pt(3)
    pc2.paragraph_format.keep_with_next = True
    rc2 = pc2.add_run(caption)
    style_run(rc2, 8.0, small_caps=True)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    # Clear default table borders and lock explicit total width
    tblPr = tbl._tbl.tblPr
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(int(sum(col_widths_in) * 1440)))
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)
    tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    ))

    def col_align(j: int):
        if j in center_align_cols:
            return WD_ALIGN_PARAGRAPH.CENTER
        if j in right_align_cols:
            return WD_ALIGN_PARAGRAPH.RIGHT
        return WD_ALIGN_PARAGRAPH.LEFT

    # Header row (heavy top rule + thin bottom rule)
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))
    for j, htxt in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.width = Inches(col_widths_in[j])
        set_cell_borders(cell, top=("single", 10), bottom=("single", 6))
        set_cell_margins(cell, top=38, bottom=38, left=60, right=60)
        p = cell.paragraphs[0]
        p.alignment = col_align(j)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(htxt)
        style_run(r, 7.8, bold=True)

    # Body rows (keep entire compact table together on one page)
    for idx, row_vals in enumerate(rows):
        row = tbl.rows[idx + 1]
        r_trPr = row._tr.get_or_add_trPr()
        r_trPr.append(OxmlElement("w:cantSplit"))
        is_last = idx == len(rows) - 1
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            cell.width = Inches(col_widths_in[j])
            set_cell_borders(cell, top=None, bottom=("single", 10) if is_last else None)
            set_cell_margins(cell, top=28, bottom=28, left=60, right=60)
            p = cell.paragraphs[0]
            p.alignment = col_align(j)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            if not is_last:
                p.paragraph_format.keep_with_next = True
            is_bold = val.startswith("**") and val.endswith("**")
            clean_val = val[2:-2] if is_bold else val
            r = p.add_run(clean_val)
            style_run(r, 7.8, bold=is_bold)

    # Small trailing spacer
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)
    sp.paragraph_format.line_spacing = 0.5

    if full_width:
        switch_columns(doc, 2)


def add_ieee_figure(doc: Document, fig_num: int, img_name: str, caption: str,
                    full_width: bool = True, width_in: float | None = None):
    """Authentic IEEE Figure: crisp 300-DPI image + 8 pt 'Fig. N. ...' caption BELOW."""
    img_path = ASSETS / img_name
    assert img_path.exists(), f"Missing asset: {img_path}"

    if full_width:
        switch_columns(doc, 1)
        w = width_in or 6.95
    else:
        w = width_in or 3.40

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(w))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if len(caption) > 90 else WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(6)
    p_cap.paragraph_format.line_spacing = 1.0
    r_lbl = p_cap.add_run(f"Fig. {fig_num}.  ")
    style_run(r_lbl, 8.0, bold=False)
    r_txt = p_cap.add_run(caption)
    style_run(r_txt, 8.0)

    if full_width:
        switch_columns(doc, 2)


def add_ieee_reference(doc: Document, idx: int, ref_text: str):
    """Authentic IEEE 8 pt numbered reference with 0.25 in hanging indent."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.left_indent = Inches(0.25)
    pf.first_line_indent = Inches(-0.25)
    pf.space_before = Pt(0)
    pf.space_after = Pt(1.8)
    pf.line_spacing = 1.0
    r_num = p.add_run(f"[{idx}]\t")
    style_run(r_num, 8.0)
    r_txt = p.add_run(ref_text)
    style_run(r_txt, 8.0)


def main():
    data = json.loads(DATA_PATH.read_text())
    doc = Document()

    # Configure base Normal style
    normal = doc.styles["Normal"]
    normal.font.name = FONT_SERIF
    normal.font.size = Pt(10)
    normal.font.color.rgb = INK

    # =========================================================================
    # SECTION 1: Full-Width IEEE Title & Author Block (1-Column)
    # =========================================================================
    sec0 = doc.sections[0]
    configure_section_margins(sec0)
    set_section_columns(sec0, 1, 0.0)

    # 24 pt Title (IEEE standard)
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(10)
    p_title.paragraph_format.line_spacing = 1.05
    rt = p_title.add_run(
        "WarpFabric: A Unified Zero-Copy Rust Tensor Fabric for Multi-Tier KV-Cache, "
        "GIL-Free DataLoading, and Pre-Flight AI Cluster Planning"
    )
    style_run(rt, 22.0, bold=False)

    # Author Name (11 pt) & Institutional Affiliation (10 pt Italic)
    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_before = Pt(2)
    p_auth.paragraph_format.space_after = Pt(2)
    style_run(p_auth.add_run("Rahul Chaube"), 11.0, bold=False)

    for line, is_italic in [
        ("Dept. of Computing Technologies", True),
        ("SRM Institute of Science and Technology", True),
        ("Kattankulathur, Chennai, India", True),
        ("rc3649@srmist.edu.in", False),
    ]:
        pa = doc.add_paragraph()
        pa.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pa.paragraph_format.space_before = Pt(0)
        pa.paragraph_format.space_after = Pt(1)
        pa.paragraph_format.line_spacing = 1.0
        style_run(pa.add_run(line), 10.0, italic=is_italic)

    # Artifact line (8.5 pt muted)
    p_art = doc.add_paragraph()
    p_art.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_art.paragraph_format.space_before = Pt(4)
    p_art.paragraph_format.space_after = Pt(10)
    style_run(
        p_art.add_run(
            "Open-Source Release v0.1.0  |  Code: github.com/Rahulchaube1/warpfabric  |  "
            "PyPI: warpfabric  |  Crates: warpfabric-core"
        ),
        8.5,
        italic=False,
        color=RGBColor(0x33, 0x33, 0x33),
    )

    # =========================================================================
    # SECTION 2: Two-Column IEEE Body (3.50 in cols, 0.25 in gutter)
    # =========================================================================
    switch_columns(doc, 2)

    # Abstract (9 pt Bold, starting with Bold Italic "Abstract—", no citations)
    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.space_before = Pt(0)
    p_abs.paragraph_format.space_after = Pt(4)
    p_abs.paragraph_format.line_spacing = 1.0
    style_run(p_abs.add_run("Abstract—"), 9.0, bold=True, italic=True)
    style_run(
        p_abs.add_run(
            "Modern large language model (LLM) training, asynchronous reinforcement learning (RL) "
            "post-training, and agentic inference pipelines execute dense tensor kernels at 85%–95% "
            "of hardware roofline, yet empirical production studies show that 40%–75% of wall-clock "
            "time and accelerator spend is lost in the system seams between fragmented host tools. "
            "Checkpoint loaders copy unneeded optimizer states into Python heaps; multiprocessing "
            "data loaders duplicate host RAM via fork() copy-on-write faults and pickle IPC; "
            "multi-turn agentic serving triggers 95%–98.7% KV-cache reuse that saturates prefill "
            "storage NICs while leaving decode NICs idle; synchronous RL rollouts stall training "
            "GPUs behind tail trajectories; trial-and-error sharding causes avoidable out-of-memory "
            "(OOM) crashes; and frozen collectives leave nvidia-smi reporting 100% engine utilization "
            "while true SM_ACTIVE sits at 2%. We present WarpFabric, a memory-safe, zero-GIL Rust "
            "systems core (warpfabric-core) exposed through zero-copy PyO3 bindings (warpfabric) and "
            "a standalone CLI (warpfabric-cli) that unifies seven AI infrastructure fabrics in one "
            "process: selective zero-copy mmap Safetensors Buffer Protocol views, Virtual Tensor "
            "Memory combining an O(1) 0%-fragmentation SlabAllocator with a RAM/NVMe TieredKvCache "
            "and DeepSeek DualPath Equation 9 solver, a single-process lock-free DataLoader with "
            "First-Fit Decreasing (FFD) sequence packing and parallel tokenization, a static 5D "
            "Zero-OOM planner, a version-tagged async RL rollout buffer with BLAKE3-verified atomic "
            "LoRA swapping, a zero-daemon Linux sysfs hardware doctor and flight recorder, and a "
            "zero-allocation u128-bitset DualPath router. Across 7-trial statistical evaluations on a "
            "disclosed 2-vCPU Linux host, WarpFabric achieves 5.6x–225.9x faster selective Safetensors "
            "mapping (0.126–0.202 ms constant), 18.83x faster batch tokenization, 7.77x faster FFD "
            "packing at 98.75%–99.91% utilization (5.15x–15.04x less padding), 5.69x faster shuffled "
            "binary loading, 4.47x faster 64K-token BLAKE3 KV hashing, 93.75% KV survival under "
            "Block 0 edits where prefix-chaining drops to 0%, 7.54M ops/s slab allocation, 29.4 ns "
            "atomic weight reads, and 24.4 us/req disaggregated routing up to 256 workers."
        ),
        9.0,
        bold=True,
    )

    # Index Terms (9 pt Bold, starting with Bold Italic "Index Terms—")
    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_kw.paragraph_format.space_before = Pt(0)
    p_kw.paragraph_format.space_after = Pt(6)
    p_kw.paragraph_format.line_spacing = 1.0
    style_run(p_kw.add_run("Index Terms—"), 9.0, bold=True, italic=True)
    style_run(
        p_kw.add_run(
            "AI systems infrastructure, asynchronous reinforcement learning, CPython Buffer Protocol, "
            "disaggregated LLM serving, DualPath routing, KV-cache tiering, PyO3, Rust, Safetensors, "
            "sequence packing, zero-copy FFI."
        ),
        9.0,
        bold=True,
    )

    # =========================================================================
    # SECTION I: INTRODUCTION
    # =========================================================================
    add_ieee_section(doc, "I", "Introduction")
    add_ieee_body(
        doc,
        "Over the past four years, numerical kernel engineering for foundation models has "
        "approached physical silicon limits. Hardware-aware fused attention kernels [3], [4], "
        "FP8/FP4 Tensor Core matrix multiplications, and graph compilers such as torch.compile [2] "
        "routinely drive streaming multiprocessors (SMs) to 85%–95% of theoretical roofline during "
        "isolated dense GEMM microbenchmarks. Yet when engineering teams deploy end-to-end "
        "pre-training runs, asynchronous reinforcement learning (RL) post-training loops, or "
        "multi-turn agentic inference fleets in production, aggregate hardware utilization tells a "
        "starkly different story. Across public postmortems and large-scale empirical studies "
        "[7], [8], [12], [17], [28], between 40% and 75% of wall-clock execution time and cluster "
        "expenditure is consumed outside GPU matrix cores—lost in the system seams connecting "
        "seven horizontally fragmented libraries.",
        first_para=True,
    )
    add_ieee_body(
        doc,
        "In a typical production AI stack, a single model lifecycle crosses at least seven "
        "runtime boundaries: Hugging Face safetensors [11] for checkpoint serialization, PyTorch "
        "DataLoader [2] for input pipelines, custom Python scripts for sequence packing and "
        "tokenization, vLLM [15] or SGLang [29] for paged KV-cache management, LMCache [16] or "
        "Mooncake [23] for distributed KV offloading, Ray [19] or OpenRLHF/veRL [10], [26] for "
        "RL rollout orchestration, and shell wrappers around nvidia-smi and NCCL flight recorders "
        "for fault detection. Gluing these systems via Python interpreters, POSIX fork() worker "
        "pools, pickle serialization, and multi-process gRPC control planes injects redundant "
        "memory copies, Global Interpreter Lock (GIL) contention, host RAM amplification, and "
        "silent stall blind spots.",
    )
    add_ieee_body(
        doc,
        "Rather than adding another Python orchestration wrapper, this paper introduces "
        "WarpFabric (v0.1.0), a single memory-safe, zero-GIL Rust workspace (warpfabric-core) "
        "exposed through zero-copy PyO3 bindings (warpfabric) [22] and a static CLI "
        "(warpfabric-cli). Our primary technical contributions are: (1) formalizing and "
        "implementing a zero-copy CPython Buffer Protocol lifecycle (MmapTensorView) that maps "
        "selective Safetensors slices in constant O(1) time (0.126–0.202 ms across 4–128 MiB, "
        "yielding 5.6x–225.9x speedups); (2) designing Virtual Tensor Memory combining a proven "
        "0.0%-external-fragmentation O(1) SlabAllocator (7.54M ops/s), a RAM-to-NVMe "
        "TieredKvCache with domain-separated prefix and position-independent modular BLAKE3 "
        "hashing (93.75% survival under Block 0 edits), and an exact DeepSeek DualPath Equation 9 "
        "solver [7]; (3) eliminating fork/pickle DataLoader overhead via a single-process "
        "lock-free prefetch ring (5.69x), First-Fit Decreasing sequence packing (7.77x, "
        "98.75%–99.91% token utilization), and parallel lossless tokenization (18.83x); (4) "
        "building a static pre-flight 5D Zero-OOM planner supporting Dense, GQA [1], MoE, and "
        "DeepSeek MLA [5], [6]; (5) delivering per-token versioned async RL buffers with TIS+OPSM "
        "staleness control and BLAKE3-verified 4.70 ms atomic LoRA swapping (29.4 ns snapshot "
        "reads); and (6) integrating zero-daemon Linux sysfs PCIe/InfiniBand diagnostics, "
        "SM_ACTIVE stall classification, collective flight recording, and zero-allocation "
        "u128-bitset DualPath routing (24.4 us/req) into one reproducible open-source runtime.",
    )

    # =========================================================================
    # SECTION II: BACKGROUND AND EMPIRICAL ANATOMY OF THE SEAM TAX
    # =========================================================================
    add_ieee_section(doc, "II", "Background and Empirical Anatomy of the Seam Tax")
    add_ieee_body(
        doc,
        "Recent production telemetry from frontier AI clusters demonstrates that host control "
        "planes and storage-to-compute seams dominate total cost of ownership (TCO). Fig. 1 "
        "synthesizes six empirical failure and overhead rates reported in 2024–2026 systems "
        "literature alongside the 14.4x divergence between accelerator FLOPs and node storage "
        "bandwidth from NVIDIA Ampere (A100) to Blackwell (B200) [7].",
        first_para=True,
    )

    add_ieee_figure(
        doc, 1, "fig_seam_tax.png",
        "Empirical anatomy of the AI infrastructure seam tax. (a) Overhead and failure rates "
        "documented across recent production infrastructure studies [7], [16], [17], [28]. "
        "(b) Divergence between peak accelerator FLOPs and node storage I/O bandwidth from "
        "NVIDIA Ampere (A100) to Blackwell (B200), representing a 14.4x drop in I/O-to-compute ratio [7].",
        full_width=True,
    )

    add_ieee_subsection(doc, "A", "Agentic KV-Cache I/O Wall and Prefix Fragility")
    add_ieee_body(
        doc,
        "Multi-turn coding and tool-use agents average 157 turns per session with 32.7K tokens "
        "of accumulated context and only 429 newly appended tokens per turn, producing a 98.7% "
        "KV-cache hit rate [7]. Even with DeepSeek-V3's Multi-Head Latent Attention (MLA) [5], "
        "[6]—which shrinks per-token KV state from 327.7 KiB (Llama-3.3-70B GQA FP16) down to "
        "35.1 KiB (FP8)—agentic serving demands 13–36 GB of KV-cache I/O per PFLOP of compute "
        "(and 117–267 GB/PFLOP for dense GQA models). In disaggregated Prefill-Decode (P/D) "
        "clusters [21], [30], prefill storage NICs (SNICs) saturate while decode SNICs sit idle. "
        "Simultaneously, strict prefix-chained hashing suffers a 0% hit cliff whenever a single "
        "volatile token (e.g., timestamp or request ID) mutates in Block 0 of a system prompt.",
        first_para=True,
    )

    add_ieee_subsection(doc, "B", "Control-Plane Python Tax, RL Stalls, and Silent Hangs")
    add_ieee_body(
        doc,
        "Meta's SPDL study [17] showed that replacing PyTorch's fork-based DataLoader with a "
        "single-process thread-based pipeline increased throughput by 74%, cut CPU usage by 38%, "
        "and saved 50 GB of host RAM lost to copy-on-write (CoW) page refcounting faults. "
        "Similarly, profiling multi-process Python KV offloaders [16] exposed Python gRPC and "
        "serialization overhead consuming up to 79% of control-plane latency. In post-training "
        "Group Relative Policy Optimization (GRPO) [25], synchronous rollouts stall training "
        "GPUs behind 32K-token tail trajectories for over 60% of wall-clock time [10], [26]. "
        "Finally, large-scale training reliability analyses [8], [12], [28] show 45.1% of bugs "
        "manifest exclusively in distributed execution, 69% stem from configuration/parallelism "
        "mismatches, and frozen NCCL collectives leave nvidia-smi reporting 99%–100% engine "
        "utilization while true SM_ACTIVE sits at 2%.",
        first_para=True,
    )

    add_ieee_table(
        doc, "I",
        "Capability Comparison Against Existing AI Infrastructure Tools",
        ["System", "Zero-Copy ST", "Tiered KV", "GIL-Free DL", "5D Zero-OOM", "Async RL", "Watchdog", "DualPath"],
        [
            ["HF safetensors [11]", "Yes", "No", "No", "No", "No", "No", "No"],
            ["PyTorch DataLoader [2]", "No", "No", "No", "No", "No", "No", "No"],
            ["Meta SPDL [17]", "No", "No", "Yes", "No", "No", "No", "No"],
            ["vLLM / SGLang [15],[29]", "Partial", "Partial", "No", "No", "No", "No", "No"],
            ["LMCache / Mooncake", "No", "Yes", "No", "No", "No", "No", "Partial"],
            ["DeepSpeed / Megatron", "No", "No", "Partial", "Partial", "No", "Partial", "No"],
            ["veRL / OpenRLHF [10]", "No", "No", "No", "No", "Yes", "No", "No"],
            ["**WarpFabric (v0.1.0)**", "**Yes**", "**Yes**", "**Yes**", "**Yes**", "**Yes**", "**Yes**", "**Yes**"],
        ],
        col_widths_in=[1.65, 0.80, 0.78, 0.80, 0.85, 0.78, 0.80, 0.74],
        full_width=True,
    )

    # =========================================================================
    # SECTION III: SYSTEM ARCHITECTURE AND ZERO-COPY FFI DESIGN
    # =========================================================================
    add_ieee_section(doc, "III", "System Architecture and Zero-Copy FFI Design")
    add_ieee_body(
        doc,
        "WarpFabric is structured as a three-crate Rust workspace (opt-level=3, thin LTO) "
        "governed by three architectural invariants: (1) zero hot-path Python execution—all "
        "hashing, FFD packing, mmap indexing, slab tracking, telemetry classification, and "
        "routing execute natively in Rust with the GIL released via py.allow_threads(); "
        "(2) zero-copy host buffer sharing via CPython's Buffer Protocol (PEP 3118) or flat "
        "little-endian uint32 byte buffers; and (3) modular single-process composability with "
        "zero mandatory daemons or brokers. Fig. 2 illustrates the end-to-end architecture "
        "spanning warpfabric-core, warpfabric-py, and warpfabric-cli.",
        first_para=True,
    )

    add_ieee_figure(
        doc, 2, "tikz_architecture.png",
        "End-to-end WarpFabric system architecture. Seven host-side control and data-movement "
        "fabrics share a single memory-safe, zero-GIL Rust core (warpfabric-core), eliminating "
        "Python heap copies, fork/pickle IPC, and multi-daemon orchestration overhead.",
        full_width=True,
    )

    add_ieee_subsection(doc, "A", "Eliminating FFI Anti-Patterns and Safety Invariant")
    add_ieee_body(
        doc,
        "During prototyping, three PyO3 FFI anti-patterns dominated microsecond-scale calls: "
        "(i) JSON round-tripping via serde_json/json.loads on routing hot paths (replaced by "
        "native PyDict/PyList construction); (ii) per-element PyList<u32> unboxing over 65K "
        "tokens (replaced by O(1) flat uint32 byte-buffer entry points); and (iii) intermediate "
        "Vec<u8>-to-PyBytes copies on Safetensors loads, which ran 0.28x slower than CPython's "
        "C-buffered file.read() on warm-cache 64 MiB files. Replacing heap copies with "
        "MmapTensorView via PyBuffer_FillInfo (Fig. 3) transformed the same 64 MiB selective "
        "load from 0.28x into a 59.6x speedup (and 225.9x at 128 MiB).",
        first_para=True,
    )
    add_ieee_body(
        doc,
        "Safety Invariant 1 (Buffer Protocol Lifetime Safety): Across the entire workspace, "
        "unsafe Rust is confined strictly to three audited sites: read-only memmap2::Mmap::map "
        "in safetensors.rs and dataloader.rs, and PyBuffer_FillInfo in lib.rs. When CPython "
        "invokes __getbuffer__(V, view, flags) on an MmapTensorView V owning a cloned "
        "Arc<SafetensorsMmap> with validated bounds [s, e) satisfying 8 + h + e <= L, "
        "PyBuffer_FillInfo sets view->readonly = 1 (rejecting PyBUF_WRITABLE with BufferError) "
        "and increments V's Python reference count until PyBuffer_Release executes. Thus munmap "
        "cannot execute while any Python memoryview or torch.frombuffer tensor remains alive.",
    )

    add_ieee_figure(
        doc, 3, "tikz_buffer_protocol.png",
        "Memory ownership lifecycle of WarpFabric's zero-copy CPython Buffer Protocol views "
        "(MmapTensorView) versus traditional sequential Python checkpoint loading. Each view "
        "pins an Arc<SafetensorsMmap> without copying a single tensor byte.",
        full_width=True,
    )

    # =========================================================================
    # SECTION IV: CORE FABRIC SUBSYSTEMS
    # =========================================================================
    add_ieee_section(doc, "IV", "Core Fabric Subsystems")

    add_ieee_subsection(doc, "A", "Selective Zero-Copy Safetensors Streaming")
    add_ieee_body(
        doc,
        "Training checkpoints bundle model weights alongside FP32 optimizer states (m, v) and "
        "EMA copies, inflating file sizes by 4x–6x. SafetensorsMmap::open maps the file "
        "read-only and enforces strict bounds validation against header-bomb attacks (H_max = "
        "100 MiB) and integer-overflow shape fabrication before exposing any view:",
        first_para=True,
    )
    add_ieee_equation(doc, "0 < h ≤ H_max,   8 + h ≤ L,   s_i ≤ e_i ≤ L - 8 - h", 1)
    add_ieee_equation(doc, "e_i - s_i = (Π_{d ∈ shape_i} d) · sizeof(dtype_i)", 2)
    add_ieee_body(
        doc,
        "Prefix exclusion predicates (e.g., skip_prefixes=['optimizer.', 'ema.']) execute "
        "strictly on the JSON index prior to touching any payload page. For callers requiring a "
        "contiguous 64-byte cache-line aligned host buffer for pinned H2D DMA, "
        "stream_into_contiguous_buffer pre-computes aligned offsets and copies active slices "
        "in parallel via Rayon with the GIL released.",
    )

    add_ieee_subsection(doc, "B", "Virtual Tensor Memory, Dual BLAKE3 Hashing, and DualPath")
    add_ieee_body(
        doc,
        "WarpFabric's vtm.rs unifies three mechanisms (Fig. 4). First, SlabAllocator partitions "
        "capacity C into N = floor(C/P) uniform physical pages of size P backed by a LIFO "
        "free-page stack F and handle indirection table M[h] -> [p_1, ..., p_k]. Theorem 1 "
        "(Zero External Fragmentation): Any allocation or extension requesting b bytes succeeds "
        "if and only if |F| * P >= ceil(b/P) * P, proving external fragmentation is identically "
        "0.0% at every reachable state, internal fragmentation is strictly bounded by P - 1 "
        "bytes, and allocate/extend/free run in O(k) worst-case time (amortized O(1) per page).",
        first_para=True,
    )
    add_ieee_body(
        doc,
        "Second, TieredKvCache pairs a lock-striped DashMap<BlockHash, Arc<[u8]>> hot Tier-0 "
        "RAM pool with automatic LRU spillover to content-addressed *.wfkv files on Tier-1 "
        "NVMe/disk and automatic promotion on Tier-1 hits. To overcome the prefix-chaining "
        "invalidation cliff when dynamic prompt metadata mutates Block 0, WarpFabric pairs "
        "domain-separated prefix-chained hashing H_i with position-independent modular segment "
        "hashing M_i(ns) using SIMD BLAKE3 [20]:",
    )
    add_ieee_equation(doc, "H_i = B3('WF_PREFIX_V1:' || H_{i-1} || LE(B_i))", 3)
    add_ieee_equation(doc, "M_i(ns) = B3('WF_MODULAR_V1:' || ns || 0x00 || LE(B_i))", 4)
    add_ieee_body(
        doc,
        "Proposition 1 (Modular Survival Advantage): For an m-block prompt where block k "
        "mutates, prefix-chaining retains R_prefix(k) = k/m (0% at k=0, averaging <50%), "
        "whereas modular hashing preserves R_modular(k) = (m-1)/m independent of k (93.75% for "
        "m=16), recovering (m - 1 - k)/m of cached blocks. Third, analyze_dualpath_bandwidth "
        "implements DeepSeek DualPath Equation 9 [7] for P prefill nodes, D decode nodes, SNIC "
        "bandwidth s, aggregate CNIC bandwidth g, host DRAM bandwidth M, and B GPUs per node:",
    )
    add_ieee_equation(doc, "s/(g-s) ≤ P/D ≤ min{(g-2s)/s, (g-s)/2s, (M/Bs-3)/2}", 5)

    add_ieee_figure(
        doc, 4, "tikz_vtm.png",
        "Virtual Tensor Memory (vtm.rs) architecture. Dual domain-separated BLAKE3 keys index "
        "a sharded Tier-0 RAM pool (114 ns native) backed by automatic Tier-1 NVMe/disk spill "
        "and promotion (53.8 us), paired with a 0.0%-external-fragmentation SlabAllocator.",
        full_width=True,
    )

    add_ieee_subsection(doc, "C", "GIL-Free DataLoading, FFD Packing, and Tokenization")
    add_ieee_body(
        doc,
        "BinaryShardDataset maps pre-tokenized fixed-record shards read-only via Arc<Mmap> and "
        "generates deterministic cross-rank epoch permutations via xorshift64* Fisher-Yates "
        "shuffling. A single lightweight Rust background thread dispatches Rayon parallel "
        "gathers directly into contiguous batch buffers pushed onto a bounded lock-free "
        "crossbeam-channel prefetch ring—eliminating fork() CoW RAM amplification and pickle "
        "IPC. To eliminate 75%–93% attention FLOP waste on variable-length chat/reasoning "
        "batches, pack_sequences_flat implements O(n log n + nm) First-Fit Decreasing (FFD) bin "
        "packing [13], [14] satisfying Johnson's bound m <= (11/9)OPT + 6/9 while emitting "
        "exact FlashAttention cu_seqlens boundaries. WarpTokenizer complements ingestion with a "
        "bijective byte-fallback subword encoder parallelized across CPU cores via Rayon.",
        first_para=True,
    )

    add_ieee_subsection(doc, "D", "Static Pre-Flight Zero-OOM 5D Parallelism Planner")
    add_ieee_body(
        doc,
        "To eliminate configuration-induced CUDA OOMs [28] before queuing scarce GPUs, "
        "planner.rs statically models all five parallelism dimensions (DP, TP, PP, CP, EP), "
        "ZeRO/FSDP stages 0–3 [24], LoRA rank fractions [9], and synchronous checkpoint stalls "
        "across seven built-in frontier presets (Llama-3.1-8B through DeepSeek-V3-671B). "
        "Crucially, kv_bytes_per_token differentiates standard GQA/MHA from DeepSeek MLA [6]:",
        first_para=True,
    )
    add_ieee_equation(doc, "b_kv = 2·L·H_kv·d_h·e_kv (GQA);   L·(r_kv + d_rope)·e_kv (MLA)", 6)
    add_ieee_body(
        doc,
        "Evaluating (6) reveals that DeepSeek-V3-671B (L=61, r_kv=512, d_rope=64, FP8) requires "
        "only 35,136 B/token—a 9.3x KV-cache reduction relative to Llama-3.3-70B GQA FP16 "
        "(327,680 B/token) despite having 9.5x more total parameters. For inference over G GPUs "
        "with parameter count Phi, weight bytes e_w, batch size B, and sequence length S:",
    )
    add_ieee_equation(doc, "M_inf = (Φ·e_w)/(T_P·P_P·2³⁰) + (B·S·b_kv)/(G·2³⁰) + M_act + O_rt", 7)

    add_ieee_subsection(doc, "E", "Async RL Rollout Sync, Diagnostics, and DualPath Routing")
    add_ieee_body(
        doc,
        "AsyncRolloutBuffer tags every generated token with its exact policy version v_t and "
        "log-probability log pi_old, enabling 32K-token CoT rollouts to absorb mid-sequence "
        "weight updates with zero aborts. Staleness is bounded via hard version pruning "
        "(v_cur - min v_t > Delta_max) combined with hybrid Truncated Importance Sampling (TIS) "
        "and Off-Policy Sequence Masking (OPSM) that zeros negative-advantage off-policy tokens:",
        first_para=True,
    )
    add_ieee_equation(doc, "w_t = 0 (v_cur>v_t, A<0);  else min(ρ_cap, exp(Δ_lp))", 8)
    add_ieee_body(
        doc,
        "AtomicWeightStore authenticates incoming LoRA/MoE delta packets via 256-bit BLAKE3 "
        "prior to an O(1) Arc pointer swap under a parking_lot::RwLock, sustaining 29.4 ns "
        "lock-free snapshot reads and rejecting corrupted frames before model memory is touched. "
        "For cluster reliability, diagnostics.rs reads Linux /sys/bus/pci/devices and "
        "/sys/class/infiniband directly without root daemons to catch silent PCIe x16->x4 "
        "downtraining, correlates GR_ENGINE_ACTIVE >= 80% with SM_ACTIVE <= 5% to unmask frozen "
        "collective busy-waits, isolates fail-slow stragglers via Z-score > 2.0, and root-causes "
        "hangs via circular FlightRecorder traces. Finally, PrefixDualPathRouter maintains "
        "per-block worker residency in a stack-allocated u128 bitset (zero heap allocation up to "
        "128 workers, Vec overflow beyond) and dynamically switches between PeDirectRead and "
        "DeIndirectRdmaRead when prefill SNIC queues saturate (Fig. 5).",
    )

    add_ieee_figure(
        doc, 5, "tikz_dualpath_flow.png",
        "Disaggregated Prefill/Decode DualPath request and KV-load flow orchestrated by "
        "PrefixDualPathRouter. Under 98.7% agentic KV reuse, saturated Prefill SNICs dynamically "
        "redirect KV reads through idle Decode SNICs and across RDMA compute fabrics.",
        full_width=True,
    )

    # =========================================================================
    # SECTION V: PRODUCTION INTEGRATION PATTERNS
    # =========================================================================
    add_ieee_section(doc, "V", "Production Integration Patterns")
    add_ieee_body(
        doc,
        "WarpFabric integrates incrementally into existing stacks without rewriting CUDA "
        "kernels or distributed trainers: (1) PyTorch fine-tuning maps weights via "
        "SafetensorsReader.zero_copy_views(skip_prefixes=['optimizer.']) -> torch.frombuffer "
        "and packs shards with pack_sequences_flat directly into FlashAttention varlen inputs; "
        "(2) vLLM/SGLang serving fleets validate DualPath Eq. (5) via warpfabric dualpath and "
        "dispatch requests through PrefixDualPathRouter.route_bytes in 26.8 us; (3) async GRPO "
        "post-training drops Llama-3.3-70B requirements from 32x80 GiB GPUs (ZeRO-3, 460.3 s "
        "checkpoint freeze) to 8x80 GiB GPUs (LoRA-64, 26.22 GiB/GPU) with 4.70 ms verified "
        "LoRA swaps; and (4) Slurm prologs and Kubernetes initContainers invoke static "
        "warpfabric plan --json and warpfabric doctor --json as zero-Python pre-flight CI gates.",
        first_para=True,
    )

    # =========================================================================
    # SECTION VI: EMPIRICAL EVALUATION
    # =========================================================================
    add_ieee_section(doc, "VI", "Empirical Evaluation")

    add_ieee_subsection(doc, "A", "Experimental Testbed and Methodology")
    add_ieee_body(
        doc,
        "All host benchmarks were executed live on a transparently disclosed Linux x86_64 VM "
        "(kernel 6.18.65, Ubuntu 24.04, 2 logical vCPUs, 7.8 GiB RAM, rustc 1.100.0 --release, "
        "CPython 3.12.16, warpfabric v0.1.0). Every Python benchmark ran n=7 repeated trials "
        "against standard-library C-accelerated Python baselines (hashlib.sha256, struct, "
        "file.read), reporting median, standard deviation, and p95 latency. Multi-GPU VRAM "
        "plans and DualPath surfaces are explicitly labeled as exact analytical models verified "
        "by unit tests and published equations [7], not unverified physical H100 cluster traces.",
        first_para=True,
    )

    add_ieee_subsection(doc, "B", "Head-to-Head Python Binding Speedups and FFI Ablation")
    add_ieee_body(
        doc,
        "Table II and Fig. 6 summarize all six Python-vs-WarpFabric workloads across n=7 "
        "trials. Every subsystem achieves statistically consistent multi-fold speedups: 59.6x "
        "at 64 MiB and 225.9x at 128 MiB for zero-copy Safetensors mapping, 18.83x for parallel "
        "lossless tokenization, 7.77x for FFD sequence packing, 5.69x for single-process binary "
        "shard loading, 4.47x for 64K-token BLAKE3 KV hashing, and 1.96x for prefix-affinity "
        "DualPath routing. Fig. 6(b) highlights the FFI ablation at 64 MiB: eliminating heap "
        "copies reduces latency by 230x relative to parallel stream copying (0.20 ms vs. 45.85 ms).",
        first_para=True,
    )

    add_ieee_table(
        doc, "II",
        "End-to-End Python Binding Evaluation (n = 7 Trials, 2-vCPU Linux, ms)",
        ["Benchmark Workload", "Py Median ± σ", "Py p95", "WF Median ± σ", "WF p95", "Speedup"],
        [
            ["Safetensors Zero-Copy (128 MiB)", "45.55 ± 0.68", "46.50", "0.202 ± 0.032", "0.258", "**225.9x**"],
            ["Safetensors Zero-Copy (64 MiB)", "11.87 ± 3.77", "19.62", "0.199 ± 0.011", "0.214", "**59.6x**"],
            ["Batch Tokenization (2,500 docs)", "239.91 ± 13.65", "269.76", "12.74 ± 7.96", "26.78", "**18.83x**"],
            ["FFD Sequence Packing (5k -> 4K)", "242.52 ± 12.51", "247.15", "31.21 ± 11.00", "60.30", "**7.77x**"],
            ["Shuffled DataLoader (32 MiB)", "107.73 ± 6.16", "120.41", "18.95 ± 7.03", "35.74", "**5.69x**"],
            ["KV Prefix Hashing (64K toks)", "2.29 ± 0.07", "2.45", "0.51 ± 0.07", "0.67", "**4.47x**"],
            ["Prefix + DualPath Router (5k req)", "264.98 ± 16.24", "306.82", "134.86 ± 3.17", "141.78", "**1.96x**"],
        ],
        col_widths_in=[2.18, 1.15, 0.72, 1.25, 0.72, 0.88],
        full_width=True,
        right_align_cols={1, 2, 3, 4, 5},
    )

    add_ieee_figure(
        doc, 6, "fig_summary_speedups.png",
        "Master empirical performance summary (n = 7 trials, 2-vCPU Linux VM). (a) Log-scale "
        "end-to-end speedups across all six Python binding workloads. (b) FFI design ablation on "
        "64 MiB Safetensors loading demonstrating why zero-copy Buffer Protocol views (0.20 ms) "
        "outperform both full buffer copying (45.85 ms) and Python sequential reads (11.87 ms).",
        full_width=True,
    )

    add_ieee_subsection(doc, "C", "Safetensors Scaling, KV Resilience, and FFD Packing")
    add_ieee_body(
        doc,
        "Across 4 MiB to 128 MiB checkpoint shards (25% optimizer skipped, Fig. 7), Python "
        "sequential read latency scales linearly from 0.70 ms to 45.55 ms whereas WarpFabric's "
        "zero-copy MmapTensorView remains nearly constant at 0.126–0.202 ms (5.6x to 225.9x "
        "speedup). In KV-cache resilience testing across m=16 blocks of 64 tokens (Fig. 8), "
        "mutating a single token in Block 0 collapses prefix-chained hit rate from 100% to 0.0%, "
        "while WarpFabric's modular segment hashing preserves 93.75% (15/16 blocks), with "
        "measured Tier-0 RAM hits at 0.53 us (114 ns native) and Tier-1 NVMe/disk promotion at "
        "53.83 us across 8,016 lookups with zero dropped evictions.",
        first_para=True,
    )

    add_ieee_figure(
        doc, 7, "fig_safetensors_scaling.png",
        "Empirical Safetensors selective loading across 4–128 MiB checkpoints (n = 7 trials, "
        "25% optimizer skipped). (a) Log-scale median latency with ±1σ error bars. (b) Zero-copy "
        "Buffer Protocol speedup scaling linearly to 225.9x at 128 MiB.",
        full_width=True,
    )

    add_ieee_figure(
        doc, 8, "fig_kv_survival.png",
        "Empirical KV-cache resilience and tiered lookup latency. (a) Cache hit survival across "
        "single-token mutation positions k in [0, 15]: modular hashing retains 93.75% when Block 0 "
        "mutates vs. 0% for prefix-chaining. (b) Measured Python-FFI latency for 4 KiB blocks.",
        full_width=True,
    )

    add_ieee_body(
        doc,
        "Across four realistic 4,000-sequence length distributions packed into L_max = 4,096 "
        "(Table III and Fig. 9)—Uniform (64–1,536), Bimodal SFT/Chat, Heavy-Tail Agent CoT, and "
        "Short Queries (32–512)—WarpFabric FFD packing lifts real token density from 6.6%–19.4% "
        "up to 98.75%–99.91%, delivering 5.15x to 15.04x padding and attention FLOP reduction in "
        "6.14–17.26 ms.",
    )

    add_ieee_table(
        doc, "III",
        "FFD Sequence Packing Across Four 4,000-Sequence Distributions (L_max = 4,096)",
        ["Distribution", "Mean Len", "Packs", "Token Util.", "Pad Red.", "Time"],
        [
            ["Uniform (64–1,536)", "795", "777", "**99.89%**", "5.15x", "17.26 ms"],
            ["Bimodal (SFT/Chat)", "730", "714", "**99.78%**", "5.60x", "16.37 ms"],
            ["Heavy-Tail (Agent CoT)", "387", "383", "**98.75%**", "10.44x", "8.76 ms"],
            ["Short Queries (32–512)", "272", "266", "**99.91%**", "**15.04x**", "6.14 ms"],
        ],
        col_widths_in=[2.10, 0.88, 0.78, 1.05, 0.95, 0.98],
        full_width=True,
        right_align_cols={1, 2, 3, 4, 5},
    )

    add_ieee_figure(
        doc, 9, "fig_ffd_packing.png",
        "Empirical FFD sequence packing across four 4,000-sequence length distributions "
        "(L_max = 4,096). (a) Real token utilization rises from 6.6%–19.4% to 98.75%–99.91%. "
        "(b) Effective padding and attention FLOP reduction spans 5.15x to 15.04x.",
        full_width=True,
    )

    add_ieee_subsection(doc, "D", "Analytical Models, Router Scaling, and Native Rust Core")
    add_ieee_body(
        doc,
        "Fig. 10 shows static pre-flight Zero-OOM VRAM budgets across all seven frontier model "
        "presets and ZeRO/LoRA training configurations (Table IV). Fig. 11 verifies DualPath "
        "Equation (5) pooled bandwidth gains and feasible P/D ratios. Fig. 12 presents the "
        "PrefixDualPathRouter cluster scaling sweep from 8 to 256 workers: across a 16x cluster "
        "expansion inside the zero-allocation u128 stack bitset zone (8 to 128 workers), median "
        "Python routing latency rises by only +1.45 us/req (26.40 -> 27.85 us/req), sustaining "
        "34.6k–37.9k decisions/s from Python and 40,961 req/s (24.4 us/req) natively. Table V "
        "summarizes native Rust core micro-benchmarks from warpfabric bench, confirming "
        "sub-microsecond control-plane overhead across all subsystems.",
        first_para=True,
    )

    add_ieee_figure(
        doc, 10, "fig_planner_models.png",
        "Static pre-flight Zero-OOM VRAM plans computed directly by warpfabric-core. (a) Per-GPU "
        "inference memory across seven frontier presets highlighting DeepSeek-V3's 9.3x smaller "
        "MLA KV footprint. (b) Training memory reduction across ZeRO stages 0–3 and LoRA-64.",
        full_width=True,
    )

    add_ieee_figure(
        doc, 11, "fig_dualpath_surface.png",
        "DeepSeek DualPath Equation (5) analytical bandwidth model in vtm.rs. (a) Effective "
        "per-prefill-node KV read bandwidth as idle decode SNICs (25 GB/s) are pooled across D/P "
        "ratios. (b) Bottleneck-free operating region across compute-to-storage NIC ratios g/s.",
        full_width=True,
    )

    add_ieee_figure(
        doc, 12, "fig_router_scaling.png",
        "Empirical PrefixDualPathRouter scaling from 8 to 256 workers (1,024-token prompts, "
        "Python route_bytes FFI). (a) Latency remains nearly flat across 8–128 workers inside "
        "the zero-allocation u128 stack bitset zone (26.40–27.85 us/req). (b) Sustained throughput "
        "exceeds 34.6k–37.9k decisions/s.",
        full_width=True,
    )

    add_ieee_figure(
        doc, 13, "fig_rl_staleness.png",
        "Asynchronous RL staleness control and atomic weight synchronization. (a) Effective "
        "gradient weight w_t (8) combining TIS clipping (rho_cap = 2.0) with OPSM masking. "
        "(b) Log-scale comparison of full-parameter NCCL broadcasts (~250 ms), WarpFabric 4 MiB "
        "BLAKE3-verified LoRA swaps (5.52 ms Python / 4.70 ms native), and 29.4 ns snapshot reads.",
        full_width=True,
    )

    add_ieee_figure(
        doc, 14, "fig_diagnostics_stall.png",
        "Hardware-truth cluster diagnostics (diagnostics.rs). (a) Multi-signal classification "
        "plane separating healthy compute, frozen collective busy-waits (99% nvidia-smi util, "
        "2.2% SM_ACTIVE), checkpoint stalls, and throttling. (b) 8-rank straggler detection "
        "isolating degraded Rank 5 (Z = 2.45 > 2.0).",
        full_width=True,
    )

    add_ieee_table(
        doc, "IV",
        "Pre-Flight Inference Memory Plans Across Built-In Frontier Model Presets (GiB/GPU)",
        ["Model Preset", "Params", "GPUs", "W / KV", "KV B/tok", "W/GPU", "KV/GPU", "Total", "OOM"],
        [
            ["Llama-3.1-8B (GQA)", "8.0B", "1x24G", "BF16/FP16", "131,072", "14.96", "4.00", "20.46", "No"],
            ["Qwen3-32B (GQA)", "32.8B", "1x80G", "BF16/FP16", "262,144", "61.09", "8.00", "70.60", "No"],
            ["Llama-3.3-70B (GQA)", "70.6B", "4x80G", "BF16/FP16", "327,680", "32.88", "10.00", "44.38", "No"],
            ["Mixtral-8x22B (MoE)", "141B", "4x80G", "FP8/FP8", "114,688", "32.83", "3.50", "37.83", "No"],
            ["Qwen3-235B (MoE)", "235B", "8x80G", "FP8/FP8", "96,256", "54.72", "11.75", "67.97", "No"],
            ["Llama-3.1-405B (GQA)", "405B", "16x80G", "FP8/FP8", "258,048", "47.15", "15.75", "64.40", "No"],
            ["DeepSeek-V3 (MLA)", "671B", "16x80G", "FP8/FP8", "35,136", "39.06", "2.14", "42.71", "No"],
        ],
        col_widths_in=[1.52, 0.58, 0.72, 0.82, 0.78, 0.68, 0.68, 0.68, 0.54],
        full_width=True,
        right_align_cols={1, 4, 5, 6, 7},
        center_align_cols={2, 3, 8},
    )

    add_ieee_table(
        doc, "V",
        "Native Rust Core Micro-Benchmarks (warpfabric bench, 2-vCPU Linux, --release)",
        ["Rust Core Subsystem", "Measured Workload", "Elapsed", "Throughput / Property"],
        [
            ["SlabAllocator", "10,000 mixed alloc + free churn", "2.65 ms", "**7.54M ops/s · 0.0% frag**"],
            ["TieredKvCache (hash)", "64K-tok BLAKE3 chain (1,024 blk)", "1.62 ms", "**40.5M tokens/s**"],
            ["TieredKvCache (RAM)", "10,240 zero-copy RAM block hits", "1.17 ms", "**114 ns/hit (8.75M/s)**"],
            ["pack_sequences", "5,000 variable seqs -> 993 packs", "17.51 ms", "**99.9% util (5.04x less pad)**"],
            ["WarpTokenizer", "2,000 code/text docs (parallel)", "12.86 ms", "**13.3 MB/s (2 vCPUs)**"],
            ["AtomicWeightStore (swap)", "4 MiB BLAKE3-verified LoRA swap", "4.70 ms", "**Zero rollout aborts**"],
            ["AtomicWeightStore (read)", "100,000 consistent snapshot reads", "2.94 ms", "**29.4 ns/read (34.0M/s)**"],
            ["PrefixDualPathRouter", "10,000 disaggregated P/D routes", "244.13 ms", "**24.4 us/req (40.9k req/s)**"],
            ["SafetensorsMmap", "64 MiB parallel contiguous copy", "42.54 ms", "**1.47 GB/s (2 vCPUs)**"],
        ],
        col_widths_in=[1.65, 2.15, 0.85, 2.35],
        full_width=True,
        right_align_cols={2},
    )

    # =========================================================================
    # SECTION VII: RELATED WORK
    # =========================================================================
    add_ieee_section(doc, "VII", "Related Work")
    add_ieee_body(
        doc,
        "Checkpoint loading was modernized by Hugging Face safetensors [11], which WarpFabric "
        "extends with prefix predicate pushdown, 64-byte aligned parallel contiguous staging, "
        "and CPython Buffer Protocol views integrated with static VRAM planning. In KV-cache "
        "serving, vLLM [15] introduced PagedAttention, SGLang [29] introduced RadixAttention "
        "prefix trees, DistServe [30] and Splitwise [21] established P/D disaggregation, "
        "LMCache [16] and Mooncake [23] added distributed DRAM/NVMe KV pools, and DeepSeek "
        "DualPath [7] pooled decode SNICs over RDMA. WarpFabric complements these engines by "
        "unifying embeddable zero-GIL RAM/NVMe KV tiering, dual prefix/modular hashing, Eq. (5) "
        "verification, and sub-30 us routing. For data ingestion, Meta SPDL [17] exposed "
        "PyTorch DataLoader's fork/pickle tax and Krell et al. [14] formalized non-contaminating "
        "sequence packing; WarpFabric fuses lock-free mmap shard prefetching, FFD packing, and "
        "parallel tokenization in Rust. Finally, ZeRO [24], Megatron-LM [27], Ray [19], "
        "OpenRLHF [10], veRL [26], CheckFreq [18], and MegaScale [12] address distributed "
        "training and reliability; WarpFabric brings pre-flight 5D planning, bounded TIS+OPSM "
        "async RL, BLAKE3 LoRA swaps, and zero-daemon sysfs diagnostics into one lightweight "
        "binary.",
        first_para=True,
    )

    # =========================================================================
    # SECTION VIII: LIMITATIONS AND CONCLUSION
    # =========================================================================
    add_ieee_section(doc, "VIII", "Limitations, Scope, and Conclusion")
    add_ieee_body(
        doc,
        "Threats to Validity and Future Work: All empirical measurements in Tables II–V were "
        "collected on a 2-vCPU Linux VM; multi-GPU VRAM plans and DualPath surfaces are exact "
        "analytical models rather than physical multi-node H100 traces. MmapTensorView defers OS "
        "page faults until consumer access (cold reads of 100% of a 100 GiB checkpoint remain "
        "storage-bandwidth bound, though skipping optimizer states yields proportional savings). "
        "Modular KV reuse requires position re-indexing (RoPE offset adjustment) or cross-chunk "
        "attention blending inside the serving kernel. Roadmap extensions for v0.2.0–v0.3.0 "
        "include Linux io_uring NVMe spillover, GPUDirect Storage hooks, Python 3.14 abi3 "
        "wheels, and direct vLLM/SGLang multi-GPU benchmarks.",
        first_para=True,
    )
    add_ieee_body(
        doc,
        "Conclusion: As accelerator FLOPs continue outpacing host I/O and Python control planes, "
        "collapsing fragmented copy-heavy glue into a unified, memory-safe native runtime "
        "provides decisive systems leverage. WarpFabric v0.1.0 demonstrates that a single "
        "zero-GIL Rust fabric with zero-copy Buffer Protocol bindings and a static CLI delivers "
        "5.6x–225.9x checkpoint mapping, 18.83x tokenization, 7.77x FFD packing (99.9% density), "
        "5.69x shard loading, 4.47x KV hashing, 93.75% modular KV survival, 0.0%-fragmentation "
        "slab allocation, pre-flight 5D Zero-OOM planning, BLAKE3-verified atomic LoRA sync, "
        "and hardware-truth diagnostics—dual-licensed under MIT and Apache-2.0 and immediately "
        "reproducible via PyPI, crates.io, Docker, Homebrew, Scoop, and Nix.",
    )

    # =========================================================================
    # REFERENCES (Authentic IEEE 8 pt Hanging Indent [1]-[30])
    # =========================================================================
    p_ref_hdr = doc.add_paragraph()
    p_ref_hdr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ref_hdr.paragraph_format.space_before = Pt(10)
    p_ref_hdr.paragraph_format.space_after = Pt(4)
    p_ref_hdr.paragraph_format.keep_with_next = True
    style_run(p_ref_hdr.add_run("References"), 10.0, small_caps=True)

    ieee_refs = [
        'J. Ainslie, J. Lee-Thorp, M. de Jong, Y. Zemlyanskiy, F. Lebrón, and S. Sanghai, "GQA: Training generalized multi-query transformer models from multi-head checkpoints," in Proc. EMNLP, 2023.',
        'J. Ansel et al., "PyTorch 2: Faster machine learning through dynamic Python bytecode transformation and graph compilation," in Proc. 29th ACM ASPLOS, 2024, pp. 929–947.',
        'T. Dao, "FlashAttention-2: Faster attention with better parallelism and work partitioning," in Proc. ICLR, 2024.',
        'T. Dao, D. Y. Fu, S. Ermon, A. Rudra, and C. Ré, "FlashAttention: Fast and memory-efficient exact attention with IO-awareness," in Adv. Neural Inf. Process. Syst. (NeurIPS), 2022.',
        'DeepSeek-AI, "DeepSeek-V2: A strong, economical, and efficient mixture-of-experts language model," arXiv preprint arXiv:2405.04434, 2024.',
        'DeepSeek-AI, "DeepSeek-V3 technical report," arXiv preprint arXiv:2412.19437, 2024.',
        'DeepSeek-AI, "DualPath: Breaking the storage bandwidth bottleneck in agentic LLM inference," arXiv preprint arXiv:2602.21548, 2026.',
        'A. Grattafiori, A. Dubey, et al., "The Llama 3 herd of models," arXiv preprint arXiv:2407.21783, 2024.',
        'E. J. Hu et al., "LoRA: Low-rank adaptation of large language models," in Proc. ICLR, 2022.',
        'J. Hu et al., "OpenRLHF: An easy-to-use, scalable and high-performance RLHF framework," arXiv preprint arXiv:2405.11143, 2024.',
        'Hugging Face, "Safetensors: Simple, safe way to store and distribute tensors," 2023. [Online]. Available: https://github.com/huggingface/safetensors',
        'Z. Jiang et al., "MegaScale: Scaling large language model training to more than 10,000 GPUs," in Proc. 21st USENIX NSDI, 2024, pp. 745–760.',
        'D. S. Johnson, "Near-optimal bin packing algorithms," MIT Technical Report MAC-TR-109, 1973.',
        'M. M. Krell, M. Kosec, S. P. Perez, and A. Fitzgibbon, "Efficient sequence packing without cross-contamination: Accelerating large language models without impacting performance," arXiv preprint arXiv:2107.02027, 2021.',
        'W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica, "Efficient memory management for large language model serving with PagedAttention," in Proc. 29th ACM SOSP, 2023, pp. 611–626.',
        'Y. Liu et al., "CacheGen: KV cache compression and streaming for fast large language model serving," in Proc. ACM SIGCOMM, 2024, pp. 38–56.',
        'Meta AI Systems Team, "SPDL: High-throughput, thread-based data loading for PyTorch," arXiv preprint arXiv:2504.20067, 2025.',
        'J. Mohan, A. Phanishayee, and V. Chidambaram, "CheckFreq: Frequent, fine-grained DNN checkpointing," in Proc. 19th USENIX FAST, 2021, pp. 203–216.',
        'P. Moritz et al., "Ray: A distributed framework for emerging AI applications," in Proc. 13th USENIX OSDI, 2018, pp. 561–577.',
        'J. O\'Connor, J.-P. Aumasson, S. Neves, and Z. Wilcox-O\'Hearn, "BLAKE3: One function, fast everywhere," 2020. [Online]. Available: https://github.com/BLAKE3-team/BLAKE3-specs',
        'P. Patel et al., "Splitwise: Efficient generative LLM inference using phase splitting," in Proc. 51st ACM/IEEE ISCA, 2024, pp. 118–132.',
        'PyO3 Project Contributors, "PyO3: Rust bindings for Python," 2025. [Online]. Available: https://github.com/pyo3/pyo3',
        'R. Qin et al., "Mooncake: A KVCache-centric disaggregated architecture for LLM serving," in Proc. 23rd USENIX FAST, 2025.',
        'S. Rajbhandari, J. Rasley, O. Ruwase, and Y. He, "ZeRO: Memory optimizations toward training trillion parameter models," in Proc. SC20, 2020.',
        'Z. Shao et al., "DeepSeekMath: Pushing the limits of mathematical reasoning in open language models," arXiv preprint arXiv:2402.03300, 2024.',
        'G. Sheng et al., "HybridFlow: A flexible and efficient RLHF framework," in Proc. 20th ACM EuroSys, 2025.',
        'M. Shoeybi et al., "Megatron-LM: Training multi-billion parameter language models using model parallelism," arXiv preprint arXiv:1909.08053, 2019.',
        'W. Zhang, L. Chen, et al., "An empirical study of bugs in distributed deep learning frameworks," arXiv preprint arXiv:2512.20345, 2025.',
        'L. Zheng et al., "SGLang: Efficient execution of structured language model programs," in Adv. Neural Inf. Process. Syst. (NeurIPS), 2024.',
        'Y. Zhong et al., "DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving," in Proc. 18th USENIX OSDI, 2024, pp. 193–210.',
    ]
    for i, ref in enumerate(ieee_refs, start=1):
        add_ieee_reference(doc, i, ref)

    # Continuous section break at end balances the two final reference columns (IEEE rule!)
    switch_columns(doc, 1)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Generated IEEE Word paper: {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
