"""Publication-grade native PDF 1.4 vector report & chart generator for SLURP.

Draws multi-page executive research reports with branded banners, KPI cards,
vector bar charts (feature scores, sentiment breakdown, adoption likelihood,
rating distribution, segment comparison), styled tables, and quote callouts
using pure PDF 1.4 operators (zero external PDF library dependencies).
"""

from __future__ import annotations

import textwrap

# Page geometry (US Letter: 612 x 792 pt)
PAGE_W = 612.0
PAGE_H = 792.0
MARGIN_L = 40.0
MARGIN_R = 40.0
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R  # 532 pt
TOP_Y = 742.0
BOTTOM_Y = 54.0

# Brand & semantic palette (RGB 0..1)
NAVY = (0.043, 0.098, 0.184)       # #0B192F
SLATE_DARK = (0.075, 0.125, 0.215) # #132037
INK = (0.086, 0.129, 0.196)        # #162132
MUTED = (0.376, 0.439, 0.525)      # #607086
MUTED_LIGHT = (0.612, 0.667, 0.745)
BORDER = (0.855, 0.886, 0.925)     # #DAE2EC
SURFACE = (0.965, 0.976, 0.992)    # #F6F9FD
SURFACE_ALT = (0.941, 0.961, 0.984)
WHITE = (1.0, 1.0, 1.0)

CYAN = (0.0, 0.72, 0.80)           # #00B8CC
CYAN_BRIGHT = (0.0, 0.90, 0.80)
TEAL_BG = (0.925, 0.988, 0.992)    # #ECFCFD
TEAL_BORDER = (0.031, 0.569, 0.698)
TEAL_INK = (0.055, 0.345, 0.420)

BLUE = (0.145, 0.478, 0.941)       # #257AF0
POSITIVE = (0.051, 0.580, 0.533)   # #0D9488
NEUTRAL = (0.055, 0.510, 0.788)    # #0E82C9
NEGATIVE = (0.867, 0.176, 0.322)   # #DD2D52
AMBER = (0.851, 0.467, 0.024)      # #D97706
AMBER_BG = (0.996, 0.969, 0.910)   # #FEF7E8


_UNICODE_REPLACEMENTS = str.maketrans(
    {
        "\u20b9": "Rs.",   # Indian Rupee sign -> clean ASCII WinAnsi
        "\u2014": "-",     # em dash
        "\u2013": "-",     # en dash
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",     # bullet
        "\u2192": "->",    # arrow
        "\u2265": ">=",
        "\u2264": "<=",
        "\u00b7": "|",     # middle dot
        "\u2026": "...",   # ellipsis
        "\u00a0": " ",
    }
)


def _clean_text(text: object) -> str:
    s = str(text if text is not None else "").translate(_UNICODE_REPLACEMENTS)
    s = s.replace("\r", " ").replace("\n", " ")
    # Keep printable Latin-1 characters cleanly
    return " ".join(s.split())


def _pdf_escape(text: str) -> str:
    cleaned = _clean_text(text)
    latin = cleaned.encode("latin-1", errors="replace").decode("latin-1")
    return latin.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _char_width_factor(ch: str) -> float:
    if ch in "ilIj.,:;|!'` ":
        return 0.28
    if ch in "frt()-[]/\\":
        return 0.36
    if ch in "MWmw@#%&":
        return 0.80
    if ch.isupper():
        return 0.64
    return 0.52


def _text_width(text: str, size: float, bold: bool = False) -> float:
    scale = 1.07 if bold else 1.0
    return sum(_char_width_factor(c) for c in text) * size * scale


def _wrap_to_width(text: str, max_pt: float, size: float, bold: bool = False) -> list[str]:
    cleaned = _clean_text(text)
    if not cleaned:
        return []
    avg_char = max(size * (0.56 if bold else 0.51), 2.5)
    approx_chars = max(int(max_pt / avg_char), 12)
    wrapped = textwrap.wrap(cleaned, width=approx_chars, break_long_words=True) or [cleaned]
    # Fine pass: split any line that still exceeds max_pt
    out: list[str] = []
    for line in wrapped:
        while _text_width(line, size, bold=bold) > max_pt and len(line) > 10:
            cut = max(int(len(line) * (max_pt / _text_width(line, size, bold=bold))) - 1, 8)
            sp = line.rfind(" ", 0, cut)
            split_at = sp if sp > 4 else cut
            out.append(line[:split_at].strip())
            line = line[split_at:].strip()
        if line:
            out.append(line)
    return out


def _truncate_to_width(text: str, max_pt: float, size: float, bold: bool = False) -> str:
    s = _clean_text(text)
    if _text_width(s, size, bold=bold) <= max_pt:
        return s
    ell = "..."
    while len(s) > 3 and _text_width(s + ell, size, bold=bold) > max_pt:
        s = s[:-1]
    return (s.rstrip() + ell) if s else ""


class _PDFCanvas:
    """Multi-page vector canvas outputting clean PDF 1.4 byte streams."""

    def __init__(self, running_title: str) -> None:
        self.running_title = _clean_text(running_title)
        self.pages: list[list[str]] = [[]]
        self.y: float = TOP_Y

    @property
    def cur(self) -> list[str]:
        return self.pages[-1]

    def new_page(self) -> None:
        self.pages.append([])
        self.y = TOP_Y
        # Subtle running header on continuation pages
        self.draw_text(
            MARGIN_L,
            PAGE_H - 28.0,
            _truncate_to_width(self.running_title, CONTENT_W - 80, 8.0),
            size=8.0,
            color=MUTED,
        )
        self.draw_line(MARGIN_L, PAGE_H - 34.0, PAGE_W - MARGIN_R, PAGE_H - 34.0, color=BORDER, width=0.6)

    def ensure_space(self, needed_pt: float) -> None:
        if self.y - needed_pt < BOTTOM_Y:
            self.new_page()

    def draw_rect(
        self,
        x: float,
        y_bottom: float,
        w: float,
        h: float,
        fill: tuple[float, float, float] | None = None,
        stroke: tuple[float, float, float] | None = None,
        line_width: float = 0.75,
    ) -> None:
        cmds = ["q"]
        if fill is not None:
            cmds.append(f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg")
        if stroke is not None:
            cmds.append(f"{stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG")
            cmds.append(f"{line_width:.2f} w")
        op = "B" if (fill is not None and stroke is not None) else ("f" if fill is not None else "S")
        cmds.append(f"{x:.2f} {y_bottom:.2f} {w:.2f} {h:.2f} re {op}")
        cmds.append("Q")
        self.cur.extend(cmds)

    def draw_line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: tuple[float, float, float] = BORDER,
        width: float = 0.75,
        dashed: bool = False,
    ) -> None:
        cmds = [
            "q",
            f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} RG",
            f"{width:.2f} w",
        ]
        if dashed:
            cmds.append("[2 2] 0 d")
        cmds.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")
        cmds.append("Q")
        self.cur.extend(cmds)

    def draw_text(
        self,
        x: float,
        y: float,
        text: str,
        size: float = 9.5,
        font: str = "F1",
        color: tuple[float, float, float] = INK,
    ) -> None:
        escaped = _pdf_escape(text)
        if not escaped:
            return
        self.cur.append(
            f"q {color[0]:.3f} {color[1]:.3f} {color[2]:.3f} rg "
            f"BT /{font} {size:.2f} Tf 1 0 0 1 {x:.2f} {y:.2f} Tm ({escaped}) Tj ET Q"
        )

    def draw_right_text(
        self,
        x_right: float,
        y: float,
        text: str,
        size: float = 9.0,
        font: str = "F1",
        color: tuple[float, float, float] = INK,
    ) -> None:
        bold = font == "F2"
        w = _text_width(_clean_text(text), size, bold=bold)
        self.draw_text(x_right - w, y, text, size=size, font=font, color=color)

    def section_heading(self, title: str, subtitle: str = "") -> None:
        need = 42.0 if subtitle else 28.0
        self.ensure_space(need)
        self.y -= 6.0
        # Left cyan accent bar
        self.draw_rect(MARGIN_L, self.y - 4.0, 4.0, 15.0, fill=CYAN)
        self.draw_text(MARGIN_L + 11.0, self.y, title, size=12.0, font="F2", color=NAVY)
        self.y -= 8.0
        self.draw_line(MARGIN_L, self.y, PAGE_W - MARGIN_R, self.y, color=BORDER, width=0.8)
        if subtitle:
            self.y -= 13.0
            for ln in _wrap_to_width(subtitle, CONTENT_W, 8.8):
                self.draw_text(MARGIN_L, self.y, ln, size=8.8, font="F3", color=MUTED)
                self.y -= 12.0
            self.y -= 2.0
        else:
            self.y -= 11.0

    def paragraph(
        self,
        text: str,
        size: float = 9.5,
        color: tuple[float, float, float] = INK,
        indent: float = 0.0,
        font: str = "F1",
        leading: float = 13.5,
    ) -> None:
        lines = _wrap_to_width(text, CONTENT_W - indent, size, bold=(font == "F2"))
        for ln in lines:
            self.ensure_space(leading + 4.0)
            self.draw_text(MARGIN_L + indent, self.y, ln, size=size, font=font, color=color)
            self.y -= leading

    def bullet(self, text: str, lead_bold: str = "", size: float = 9.2) -> None:
        prefix = f"{lead_bold}: " if lead_bold else ""
        full = f"- {prefix}{text}"
        lines = _wrap_to_width(full, CONTENT_W - 10.0, size)
        for idx, ln in enumerate(lines):
            self.ensure_space(14.0)
            if idx == 0 and lead_bold and ln.startswith(f"- {lead_bold}:"):
                self.draw_text(MARGIN_L + 4.0, self.y, f"- {lead_bold}:", size=size, font="F2", color=NAVY)
                bw = _text_width(f"- {lead_bold}: ", size, bold=True)
                rest = ln[len(f"- {lead_bold}:"):].strip()
                if rest:
                    self.draw_text(MARGIN_L + 4.0 + bw, self.y, rest, size=size, font="F1", color=INK)
            else:
                x = MARGIN_L + (4.0 if idx == 0 else 13.0)
                self.draw_text(x, self.y, ln, size=size, font="F1", color=INK)
            self.y -= 13.0

    def build_bytes(self) -> bytes:
        total_pages = len(self.pages)
        # Add footer on every page
        for idx, cmds in enumerate(self.pages):
            footer_cmds = [
                (
                    f"q {BORDER[0]:.3f} {BORDER[1]:.3f} {BORDER[2]:.3f} RG 0.6 w "
                    f"{MARGIN_L:.2f} 38.00 m {PAGE_W - MARGIN_R:.2f} 38.00 l S Q"
                ),
                (
                    f"q {MUTED[0]:.3f} {MUTED[1]:.3f} {MUTED[2]:.3f} rg "
                    f"BT /F1 8.0 Tf 1 0 0 1 {MARGIN_L:.2f} 26.00 Tm "
                    f"({_pdf_escape('SLURP | Synthetic Live User Research Platform - Directional Research Readout')}) Tj ET Q"
                ),
            ]
            pg_txt = f"Page {idx + 1} of {total_pages}"
            pw = _text_width(pg_txt, 8.0)
            footer_cmds.append(
                f"q {MUTED[0]:.3f} {MUTED[1]:.3f} {MUTED[2]:.3f} rg "
                f"BT /F1 8.0 Tf 1 0 0 1 {PAGE_W - MARGIN_R - pw:.2f} 26.00 Tm ({_pdf_escape(pg_txt)}) Tj ET Q"
            )
            cmds.extend(footer_cmds)

        # Objects:
        # 1=Catalog, 2=Pages, 3=Helvetica, 4=Helvetica-Bold, 5=Helvetica-Oblique
        page_ids = [6 + 2 * i for i in range(total_pages)]
        objects: dict[int, bytes] = {
            1: b"<< /Type /Catalog /Pages 2 0 R >>",
            2: (
                b"<< /Type /Pages /Kids ["
                + " ".join(f"{pid} 0 R" for pid in page_ids).encode("ascii")
                + f"] /Count {total_pages} >>".encode("ascii")
            ),
            3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
            4: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
            5: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>",
        }

        for p_idx, page_cmds in enumerate(self.pages):
            p_obj = 6 + 2 * p_idx
            c_obj = 7 + 2 * p_idx
            stream_bytes = "\n".join(page_cmds).encode("latin-1", errors="replace")
            objects[p_obj] = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {int(PAGE_W)} {int(PAGE_H)}] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >> >> "
                f"/Contents {c_obj} 0 R >>"
            ).encode("ascii")
            objects[c_obj] = (
                f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
                + stream_bytes
                + b"\nendstream"
            )

        out = bytearray(b"%PDF-1.4\n")
        offsets: dict[int, int] = {}
        for obj_id in sorted(objects.keys()):
            offsets[obj_id] = len(out)
            out.extend(f"{obj_id} 0 obj\n".encode("ascii"))
            out.extend(objects[obj_id])
            out.extend(b"\nendobj\n")

        xref_pos = len(out)
        total_objs = len(objects) + 1
        out.extend(f"xref\n0 {total_objs}\n".encode("ascii"))
        out.extend(b"0000000000 65535 f \n")
        for obj_id in range(1, total_objs):
            out.extend(f"{offsets[obj_id]:010d} 00000 n \n".encode("ascii"))
        out.extend(
            f"trailer\n<< /Size {total_objs} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
        )
        return bytes(out)


def _draw_cover_and_kpis(canvas: _PDFCanvas, report: dict, preset: str) -> None:
    meta = report.get("report_metadata") or {}
    kpis = report.get("kpis") or {}
    sent = report.get("sentiment_analysis") or {}
    product = str(report.get("product_name", "Product"))

    # Top Navy Banner across full page width
    banner_h = 92.0
    canvas.draw_rect(0.0, PAGE_H - banner_h, PAGE_W, banner_h, fill=NAVY)
    canvas.draw_rect(0.0, PAGE_H - banner_h, PAGE_W, 4.0, fill=CYAN_BRIGHT)

    canvas.draw_text(
        MARGIN_L,
        PAGE_H - 26.0,
        f"SLURP USER RESEARCH REPORT  |  {preset.upper()}",
        size=8.5,
        font="F2",
        color=CYAN_BRIGHT,
    )
    canvas.draw_text(
        MARGIN_L,
        PAGE_H - 49.0,
        _truncate_to_width(f"{product} - Research Insights & Validation", CONTENT_W, 17.5, bold=True),
        size=17.5,
        font="F2",
        color=WHITE,
    )
    subtitle = str(meta.get("report_subtitle") or "Concept, feature & customer sentiment study")
    canvas.draw_text(
        MARGIN_L,
        PAGE_H - 66.0,
        _truncate_to_width(subtitle, CONTENT_W, 9.5),
        size=9.5,
        font="F1",
        color=MUTED_LIGHT,
    )
    meta_line = (
        f"Prepared by {meta.get('author_name', 'Product Research Team')}  |  "
        f"Study {meta.get('study_id', 'active')}  |  {meta.get('generated_at', '')}"
    )
    canvas.draw_text(
        MARGIN_L,
        PAGE_H - 80.0,
        _truncate_to_width(meta_line, CONTENT_W, 8.2),
        size=8.2,
        font="F1",
        color=MUTED_LIGHT,
    )

    canvas.y = PAGE_H - banner_h - 14.0

    # Plain-English Synthetic Notice Box
    notice = (
        "About this study: Responses, ratings, and quotes below come from AI-simulated user personas "
        "calibrated to your target segments. Treat findings as fast directional signals to guide product design "
        "and follow-up real-user validation."
    )
    notice_lines = _wrap_to_width(notice, CONTENT_W - 22.0, 8.5)
    box_h = max(32.0, 12.0 + len(notice_lines) * 11.5)
    canvas.draw_rect(MARGIN_L, canvas.y - box_h, CONTENT_W, box_h, fill=TEAL_BG, stroke=TEAL_BORDER, line_width=0.6)
    canvas.draw_rect(MARGIN_L, canvas.y - box_h, 4.0, box_h, fill=TEAL_BORDER)
    ny = canvas.y - 13.0
    for ln in notice_lines:
        canvas.draw_text(MARGIN_L + 12.0, ny, ln, size=8.5, font="F1", color=TEAL_INK)
        ny -= 11.5
    canvas.y -= box_h + 14.0

    # 5 Headline KPI Cards
    mean_rating = kpis.get("overall_mean_rating")
    adoption = sent.get("mean_adoption_score")
    sb = kpis.get("sentiment_breakdown") or {}
    pos_c, neg_c = int(sb.get("positive", 0)), int(sb.get("negative", 0))
    if pos_c > neg_c:
        reaction_txt, reaction_col = "Mostly Positive", POSITIVE
    elif neg_c > pos_c:
        reaction_txt, reaction_col = "Skeptical", NEGATIVE
    else:
        reaction_txt, reaction_col = "Mixed", AMBER

    cards = [
        ("Participants", f"{kpis.get('panel_size', 0)} Users", "Synthetic panel", NAVY),
        (
            "Avg Feature Score",
            f"{mean_rating}/5" if mean_rating is not None else "N/A",
            f"{kpis.get('features_tested', 0)} feature(s)",
            BLUE,
        ),
        (
            "Likely Adoption",
            f"{adoption}%" if adoption is not None else "N/A",
            "Willingness to try",
            TEAL_BORDER,
        ),
        ("Overall Reaction", reaction_txt, f"{pos_c} pos / {neg_c} neg", reaction_col),
        (
            "Key Findings",
            f"{len(report.get('ranked_insights') or report.get('evidence_backed_insights') or [])} Insights",
            f"{kpis.get('contradiction_count', 0)} mixed topic(s)",
            SLATE_DARK,
        ),
    ]
    gap = 8.0
    card_w = (CONTENT_W - gap * (len(cards) - 1)) / len(cards)
    card_h = 54.0
    for i, (lbl, val, sub, accent) in enumerate(cards):
        cx = MARGIN_L + i * (card_w + gap)
        cy = canvas.y - card_h
        canvas.draw_rect(cx, cy, card_w, card_h, fill=SURFACE, stroke=BORDER, line_width=0.7)
        canvas.draw_rect(cx, cy + card_h - 3.0, card_w, 3.0, fill=accent)
        canvas.draw_text(cx + 8.0, cy + card_h - 14.0, lbl.upper(), size=7.0, font="F2", color=MUTED)
        canvas.draw_text(
            cx + 8.0,
            cy + card_h - 31.0,
            _truncate_to_width(val, card_w - 14.0, 12.0, bold=True),
            size=12.0,
            font="F2",
            color=NAVY,
        )
        canvas.draw_text(
            cx + 8.0,
            cy + 9.0,
            _truncate_to_width(sub, card_w - 14.0, 7.5),
            size=7.5,
            font="F1",
            color=MUTED,
        )
    canvas.y -= card_h + 16.0


def _draw_sentiment_and_adoption_charts(canvas: _PDFCanvas, report: dict) -> None:
    panel = report.get("panel_composition") or []
    kpis = report.get("kpis") or {}
    sb = kpis.get("sentiment_breakdown") or {}
    total_sent = int(sb.get("positive", 0)) + int(sb.get("neutral", 0)) + int(sb.get("negative", 0))

    if total_sent == 0 and not panel:
        return

    rows_shown = min(len(panel), 8)
    chart_h = 68.0 + (rows_shown * 16.0 + 26.0 if rows_shown else 0.0)
    canvas.ensure_space(chart_h + 14.0)

    top_y = canvas.y
    canvas.draw_rect(MARGIN_L, top_y - chart_h, CONTENT_W, chart_h, fill=SURFACE, stroke=BORDER, line_width=0.75)

    inner_x = MARGIN_L + 14.0
    inner_w = CONTENT_W - 28.0
    cur_y = top_y - 16.0

    # Stacked Sentiment Breakdown Bar
    canvas.draw_text(
        inner_x,
        cur_y,
        "How Participants Felt Overall (Sentiment Mix)",
        size=9.5,
        font="F2",
        color=NAVY,
    )
    cur_y -= 16.0
    bar_h = 16.0
    if total_sent > 0:
        segments = [
            ("Positive", int(sb.get("positive", 0)), POSITIVE),
            ("Neutral", int(sb.get("neutral", 0)), NEUTRAL),
            ("Negative / Skeptical", int(sb.get("negative", 0)), NEGATIVE),
        ]
        bx = inner_x
        for label, cnt, col in segments:
            if cnt <= 0:
                continue
            seg_w = inner_w * (cnt / total_sent)
            canvas.draw_rect(bx, cur_y - bar_h + 10.0, seg_w, bar_h, fill=col)
            pct = round(cnt / total_sent * 100)
            if seg_w > 34:
                canvas.draw_text(bx + 6.0, cur_y - 2.0, f"{pct}%", size=8.0, font="F2", color=WHITE)
            bx += seg_w
        cur_y -= 20.0

        # Legend row
        lx = inner_x
        for label, cnt, col in segments:
            pct = round(cnt / total_sent * 100)
            canvas.draw_rect(lx, cur_y - 1.0, 8.0, 8.0, fill=col)
            txt = f"{label}: {cnt} ({pct}%)"
            canvas.draw_text(lx + 12.0, cur_y, txt, size=8.0, font="F1", color=INK)
            lx += _text_width(txt, 8.0) + 28.0
    else:
        canvas.draw_text(inner_x, cur_y - 4.0, "No participant sentiment data recorded.", size=8.5, color=MUTED)
        cur_y -= 18.0

    # Per-persona Adoption Likelihood Bars
    if rows_shown > 0:
        cur_y -= 18.0
        canvas.draw_line(inner_x, cur_y + 10.0, inner_x + inner_w, cur_y + 10.0, color=BORDER, width=0.6)
        canvas.draw_text(
            inner_x,
            cur_y - 3.0,
            "Adoption Likelihood by Participant (0% - 100%)",
            size=9.5,
            font="F2",
            color=NAVY,
        )
        cur_y -= 18.0
        label_w = 175.0
        bar_max_w = inner_w - label_w - 42.0
        bar_x = inner_x + label_w

        for p in panel[:rows_shown]:
            name = str(p.get("name") or p.get("persona_id") or "User")
            seg = str(p.get("behavior") or "")
            label = f"{name} ({seg})" if seg else name
            score = max(0.0, min(100.0, float(p.get("adoption_score") or 0.0)))
            col = POSITIVE if score >= 70 else (NEUTRAL if score >= 50 else NEGATIVE)

            canvas.draw_text(
                inner_x,
                cur_y,
                _truncate_to_width(label, label_w - 8.0, 8.2),
                size=8.2,
                font="F1",
                color=INK,
            )
            # Track background
            canvas.draw_rect(bar_x, cur_y - 2.0, bar_max_w, 9.0, fill=WHITE, stroke=BORDER, line_width=0.5)
            # Filled bar
            fill_w = max(2.0, bar_max_w * (score / 100.0)) if score > 0 else 0.0
            if fill_w > 0:
                canvas.draw_rect(bar_x, cur_y - 2.0, fill_w, 9.0, fill=col)
            canvas.draw_right_text(
                inner_x + inner_w,
                cur_y,
                f"{round(score)}%",
                size=8.2,
                font="F2",
                color=NAVY,
            )
            cur_y -= 16.0

    canvas.y = top_y - chart_h - 14.0


def _draw_feature_score_chart(canvas: _PDFCanvas, fstats: list[dict]) -> None:
    if not fstats:
        return
    rows = fstats[:10]
    chart_h = 46.0 + len(rows) * 24.0
    canvas.ensure_space(chart_h + 12.0)

    top_y = canvas.y
    canvas.draw_rect(MARGIN_L, top_y - chart_h, CONTENT_W, chart_h, fill=SURFACE, stroke=BORDER, line_width=0.75)

    inner_x = MARGIN_L + 14.0
    inner_w = CONTENT_W - 28.0
    canvas.draw_text(
        inner_x,
        top_y - 16.0,
        "Feature Ratings Comparison (Average Score out of 5.0)",
        size=9.5,
        font="F2",
        color=NAVY,
    )

    label_w = 160.0
    right_lbl_w = 96.0
    bar_x = inner_x + label_w
    bar_max_w = inner_w - label_w - right_lbl_w

    # Scale grid lines 1..5
    grid_top = top_y - 28.0
    grid_bot = top_y - chart_h + 14.0
    for tick in range(1, 6):
        gx = bar_x + bar_max_w * (tick / 5.0)
        canvas.draw_line(gx, grid_bot, gx, grid_top, color=BORDER, width=0.5, dashed=True)
        canvas.draw_text(gx - 3.0, grid_bot - 9.0, str(tick), size=7.2, color=MUTED)

    cur_y = top_y - 40.0
    for fs in rows:
        fname = str(fs.get("feature_name") or "Feature")
        mean_r = max(0.0, min(5.0, float(fs.get("mean_rating") or 0.0)))
        pos_pct = round(float(fs.get("positive_percentage") or 0.0))
        bar_col = POSITIVE if mean_r >= 4.0 else (BLUE if mean_r >= 3.0 else NEGATIVE)

        canvas.draw_text(
            inner_x,
            cur_y,
            _truncate_to_width(fname, label_w - 8.0, 8.6, bold=True),
            size=8.6,
            font="F2",
            color=INK,
        )
        canvas.draw_rect(bar_x, cur_y - 2.0, bar_max_w, 11.0, fill=WHITE, stroke=BORDER, line_width=0.5)
        if mean_r > 0:
            canvas.draw_rect(bar_x, cur_y - 2.0, bar_max_w * (mean_r / 5.0), 11.0, fill=bar_col)
        canvas.draw_right_text(
            inner_x + inner_w,
            cur_y,
            f"{mean_r:.1f}/5 ({pos_pct}% pos)",
            size=8.0,
            font="F2",
            color=NAVY,
        )
        cur_y -= 24.0

    canvas.y = top_y - chart_h - 14.0


def _draw_distribution_and_segment_charts(canvas: _PDFCanvas, fstats: list[dict], seg_rows: list[dict]) -> None:
    # Aggregate rating histogram 1..5 from feature_statistics
    hist = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    for fs in fstats:
        rd = fs.get("rating_distribution") or {}
        for k, v in rd.items():
            try:
                ik = int(k)
                if 1 <= ik <= 5:
                    hist[ik] += int(v)
            except (TypeError, ValueError):
                pass
    has_hist = sum(hist.values()) > 0
    # Deduplicate segment averages across features
    seg_scores: dict[str, list[float]] = {}
    for sr in seg_rows:
        beh = str(sr.get("segment") or sr.get("behavior") or "").strip()
        if beh and sr.get("mean_rating") is not None:
            seg_scores.setdefault(beh, []).append(float(sr["mean_rating"]))
    seg_avgs = [
        (beh, round(sum(vals) / len(vals), 2))
        for beh, vals in list(seg_scores.items())[:5]
    ]
    has_segs = len(seg_avgs) > 0

    if not has_hist and not has_segs:
        return

    box_h = 128.0
    canvas.ensure_space(box_h + 12.0)
    top_y = canvas.y
    half_w = (CONTENT_W - 12.0) / 2.0 if (has_hist and has_segs) else CONTENT_W

    if has_hist:
        x0 = MARGIN_L
        canvas.draw_rect(x0, top_y - box_h, half_w, box_h, fill=SURFACE, stroke=BORDER, line_width=0.75)
        canvas.draw_text(x0 + 12.0, top_y - 16.0, "Score Spread (1 to 5 Stars)", size=9.2, font="F2", color=NAVY)
        max_c = max(hist.values()) or 1
        plot_x = x0 + 20.0
        plot_w = half_w - 40.0
        plot_base = top_y - box_h + 24.0
        plot_max_h = 68.0
        slot_w = plot_w / 5.0
        bar_w = min(28.0, slot_w * 0.58)
        for star in range(1, 6):
            cnt = hist[star]
            bx = plot_x + (star - 1) * slot_w + (slot_w - bar_w) / 2.0
            bh = (cnt / max_c) * plot_max_h if cnt > 0 else 0.0
            col = NEGATIVE if star <= 2 else (NEUTRAL if star == 3 else POSITIVE)
            if bh > 0:
                canvas.draw_rect(bx, plot_base, bar_w, bh, fill=col)
                canvas.draw_text(bx + bar_w * 0.30, plot_base + bh + 4.0, str(cnt), size=7.8, font="F2", color=NAVY)
            canvas.draw_text(bx + bar_w * 0.22, plot_base - 11.0, f"{star}*", size=8.0, font="F2", color=MUTED)
        canvas.draw_line(plot_x, plot_base, plot_x + plot_w, plot_base, color=MUTED_LIGHT, width=0.7)

    if has_segs:
        sx0 = MARGIN_L + half_w + 12.0 if has_hist else MARGIN_L
        canvas.draw_rect(sx0, top_y - box_h, half_w, box_h, fill=SURFACE, stroke=BORDER, line_width=0.75)
        canvas.draw_text(sx0 + 12.0, top_y - 16.0, "Average Score by User Group", size=9.2, font="F2", color=NAVY)
        sy = top_y - 36.0
        lbl_w = 104.0 if half_w < 300 else 180.0
        b_w = half_w - lbl_w - 50.0
        for beh, avg_v in seg_avgs:
            col = POSITIVE if avg_v >= 4.0 else (BLUE if avg_v >= 3.0 else NEGATIVE)
            canvas.draw_text(
                sx0 + 12.0,
                sy,
                _truncate_to_width(beh, lbl_w - 6.0, 8.0),
                size=8.0,
                font="F1",
                color=INK,
            )
            bx = sx0 + 12.0 + lbl_w
            canvas.draw_rect(bx, sy - 2.0, b_w, 9.0, fill=WHITE, stroke=BORDER, line_width=0.5)
            canvas.draw_rect(bx, sy - 2.0, b_w * min(max(avg_v / 5.0, 0.0), 1.0), 9.0, fill=col)
            canvas.draw_right_text(sx0 + half_w - 10.0, sy, f"{avg_v:.1f}/5", size=8.0, font="F2", color=NAVY)
            sy -= 18.0

    canvas.y = top_y - box_h - 14.0


def _draw_table(
    canvas: _PDFCanvas,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    empty_msg: str = "No records recorded.",
) -> None:
    if not rows:
        canvas.paragraph(empty_msg, color=MUTED)
        return

    header_h = 20.0

    def _draw_header() -> None:
        canvas.draw_rect(MARGIN_L, canvas.y - header_h, CONTENT_W, header_h, fill=SLATE_DARK)
        cx = MARGIN_L + 6.0
        for h_txt, w in zip(headers, col_widths, strict=False):
            canvas.draw_text(
                cx,
                canvas.y - 13.5,
                _truncate_to_width(h_txt, w - 10.0, 8.0, bold=True),
                size=8.0,
                font="F2",
                color=WHITE,
            )
            cx += w
        canvas.y -= header_h

    canvas.ensure_space(header_h + 22.0)
    _draw_header()

    for r_idx, row in enumerate(rows):
        wrapped_cells = [
            _wrap_to_width(str(cell), w - 10.0, 8.1) or ["-"]
            for cell, w in zip(row, col_widths, strict=False)
        ]
        max_lines = max(len(c) for c in wrapped_cells)
        row_h = max(18.0, 8.0 + max_lines * 11.0)
        if canvas.y - row_h < BOTTOM_Y:
            canvas.new_page()
            _draw_header()

        bg = WHITE if r_idx % 2 == 0 else SURFACE_ALT
        canvas.draw_rect(MARGIN_L, canvas.y - row_h, CONTENT_W, row_h, fill=bg, stroke=BORDER, line_width=0.45)
        cx = MARGIN_L + 6.0
        for c_idx, (cell_lines, w) in enumerate(zip(wrapped_cells, col_widths, strict=False)):
            ty = canvas.y - 12.0
            for ln in cell_lines:
                canvas.draw_text(
                    cx,
                    ty,
                    ln,
                    size=8.1,
                    font="F2" if c_idx == 0 else "F1",
                    color=INK,
                )
                ty -= 11.0
            cx += w
        canvas.y -= row_h

    canvas.y -= 10.0


def _draw_insight_card(canvas: _PDFCanvas, ins: dict, panel_size: int, include_quotes: bool) -> None:
    title = str(ins.get("title") or "Research Insight")
    rank = ins.get("rank", 1)
    reach_pct = ins.get("reach_pct")
    reach_count = ins.get("reach_count")
    reach_label = (
        f"Mentioned by {reach_count} of {panel_size} users ({round(float(reach_pct))}%)"
        if (reach_pct is not None and panel_size > 0)
        else f"Supported by {ins.get('evidence_count', 0)} signal(s)"
    )
    priority = str(ins.get("priority_tag") or "Insight")
    interp = str(ins.get("llm_interpretation") or ins.get("description") or "")
    rec = str(ins.get("recommended_action") or "")
    quotes = list(ins.get("supporting_evidence") or [])[:2] if include_quotes else []

    interp_lines = _wrap_to_width(interp, CONTENT_W - 26.0, 9.0)
    quote_blocks: list[tuple[list[str], str]] = []
    for ev in quotes:
        qlines = _wrap_to_width(f'"{ev.get("verbatim_quote", "")}"', CONTENT_W - 44.0, 8.4)
        qattr = (
            f"- {ev.get('persona_name') or ev.get('persona_id', 'User')} "
            f"({ev.get('sentiment', 'Neutral')} | Simulated user quote)"
        )
        quote_blocks.append((qlines, qattr))
    rec_lines = _wrap_to_width(f"Recommended next step: {rec}", CONTENT_W - 26.0, 8.6, bold=True) if rec else []

    card_h = 36.0 + len(interp_lines) * 12.5
    for ql, _ in quote_blocks:
        card_h += 18.0 + len(ql) * 11.0
    if rec_lines:
        card_h += 6.0 + len(rec_lines) * 12.0

    canvas.ensure_space(card_h + 10.0)
    top_y = canvas.y
    accent = POSITIVE if "High" in priority else BLUE
    canvas.draw_rect(MARGIN_L, top_y - card_h, CONTENT_W, card_h, fill=SURFACE, stroke=BORDER, line_width=0.7)
    canvas.draw_rect(MARGIN_L, top_y - card_h, 4.0, card_h, fill=accent)

    cy = top_y - 15.0
    canvas.draw_text(
        MARGIN_L + 12.0,
        cy,
        _truncate_to_width(f"Finding #{rank}: {title}", CONTENT_W - 140.0, 10.0, bold=True),
        size=10.0,
        font="F2",
        color=NAVY,
    )
    canvas.draw_right_text(PAGE_W - MARGIN_R - 10.0, cy, priority, size=8.0, font="F2", color=accent)
    cy -= 12.0
    canvas.draw_text(MARGIN_L + 12.0, cy, reach_label, size=8.0, font="F3", color=MUTED)
    cy -= 14.0

    for ln in interp_lines:
        canvas.draw_text(MARGIN_L + 12.0, cy, ln, size=9.0, font="F1", color=INK)
        cy -= 12.5

    for qlines, qattr in quote_blocks:
        qh = 14.0 + len(qlines) * 11.0
        canvas.draw_rect(MARGIN_L + 14.0, cy - qh + 6.0, CONTENT_W - 28.0, qh, fill=WHITE, stroke=BORDER, line_width=0.5)
        canvas.draw_rect(MARGIN_L + 14.0, cy - qh + 6.0, 2.5, qh, fill=CYAN)
        qy = cy - 4.0
        for qln in qlines:
            canvas.draw_text(MARGIN_L + 22.0, qy, qln, size=8.4, font="F3", color=INK)
            qy -= 11.0
        canvas.draw_text(MARGIN_L + 22.0, qy, _truncate_to_width(qattr, CONTENT_W - 42.0, 7.6), size=7.6, color=MUTED)
        cy -= qh + 6.0

    if rec_lines:
        cy -= 2.0
        for ln in rec_lines:
            canvas.draw_text(MARGIN_L + 12.0, cy, ln, size=8.6, font="F2", color=TEAL_INK)
            cy -= 12.0

    canvas.y = top_y - card_h - 10.0


def _draw_quote_callout(canvas: _PDFCanvas, quote: str, attribution: str) -> None:
    qlines = _wrap_to_width(f'"{quote}"', CONTENT_W - 30.0, 8.8)
    box_h = 20.0 + len(qlines) * 12.0
    canvas.ensure_space(box_h + 8.0)
    top_y = canvas.y
    canvas.draw_rect(MARGIN_L, top_y - box_h, CONTENT_W, box_h, fill=SURFACE, stroke=BORDER, line_width=0.6)
    canvas.draw_rect(MARGIN_L, top_y - box_h, 3.0, box_h, fill=CYAN)
    qy = top_y - 13.0
    for ln in qlines:
        canvas.draw_text(MARGIN_L + 12.0, qy, ln, size=8.8, font="F3", color=INK)
        qy -= 12.0
    canvas.draw_text(
        MARGIN_L + 12.0,
        qy,
        _truncate_to_width(attribution, CONTENT_W - 24.0, 7.8),
        size=7.8,
        font="F1",
        color=MUTED,
    )
    canvas.y = top_y - box_h - 8.0


def render_styled_research_pdf(
    report: dict,
    sections: dict[str, bool],
    preset: str = "Full Research Report",
) -> bytes:
    """Render a styled, chart-rich executive PDF research report using plain, readable language."""
    product = str(report.get("product_name", "Product"))
    canvas = _PDFCanvas(running_title=f"{product} - Synthetic User Research Report")

    meta = report.get("report_metadata") or {}
    kpis = report.get("kpis") or {}
    cfg = report.get("study_configuration") or {}
    sent = report.get("sentiment_analysis") or {}
    panel_size = int(kpis.get("panel_size", cfg.get("panel_size", 0)) or 0)

    # Cover banner, synthetic disclosure & headline KPI cards
    _draw_cover_and_kpis(canvas, report, preset=preset)

    # 1. Executive Summary
    canvas.section_heading("1. Executive Summary", "Key takeaways and overall product reaction at a glance")
    canvas.paragraph(str(report.get("executive_summary") or "No summary available."))
    if sent.get("feature_verdict"):
        canvas.y -= 2.0
        canvas.bullet(str(sent["feature_verdict"]), lead_bold="Top Feature Takeaway")
    canvas.y -= 4.0

    # 2. Research Objective
    canvas.section_heading("2. Research Objective", "Questions this study set out to answer")
    questions = report.get("research_questions") or []
    if questions:
        for q in questions:
            canvas.bullet(str(q))
    else:
        canvas.paragraph(str(report.get("research_objective") or "Evaluate product concepts and features."))
    canvas.y -= 4.0

    # Charts Page / Visual Overview: Sentiment Mix & Adoption Likelihood
    _draw_sentiment_and_adoption_charts(canvas, report)

    # 5 & 6 & 7. Features, Statistical Comparison Graphs & Scorecard
    if sections.get("feature_scorecard", True):
        canvas.section_heading(
            "5. Tested Features & Ratings Breakdown",
            "How well each feature scored across the participant panel",
        )
        fstats = report.get("feature_statistics") or []
        if fstats:
            _draw_feature_score_chart(canvas, fstats)
            _draw_distribution_and_segment_charts(
                canvas,
                fstats=fstats,
                seg_rows=report.get("segment_breakdown") or [] if sections.get("segment_breakdown", True) else [],
            )

        canvas.section_heading(
            "6. Feature-Level Statistical Analysis",
            "Detailed breakdown of scores, sentiment balance, and participant alignment",
        )
        feat_rows = []
        for fs in fstats:
            align = (
                "Mixed opinions"
                if fs.get("opposing_sentiment_records")
                else ("Wide spread" if fs.get("has_rating_disagreement") else "Strong agreement")
            )
            feat_rows.append(
                [
                    str(fs.get("feature_name", "")),
                    f"{fs.get('mean_rating', 0):.1f} / 5",
                    f"{fs.get('median_rating', 0):.1f}",
                    f"{fs.get('positive_percentage', 0):.0f}% pos / {fs.get('negative_percentage', 0):.0f}% neg",
                    f"{fs.get('sample_count', 0)} users",
                    align,
                ]
            )
        _draw_table(
            canvas,
            headers=["Feature", "Avg Score", "Median", "Sentiment Split", "Tested By", "Alignment"],
            rows=feat_rows,
            col_widths=[148.0, 62.0, 52.0, 118.0, 64.0, 88.0],
            empty_msg="No feature scores recorded in this study.",
        )

    # 7. Overall Sentiment Analysis
    canvas.section_heading("7. Sentiment Analysis", "Overall emotional tone across tested features and interviews")
    sb = kpis.get("sentiment_breakdown") or {}
    canvas.bullet(
        f"{sb.get('positive', 0)} positive, {sb.get('neutral', 0)} neutral, and {sb.get('negative', 0)} skeptical/negative participants.",
        lead_bold="Participant Tone",
    )
    if sent.get("mean_adoption_score") is not None:
        canvas.bullet(
            f"Average willingness to adopt stands at {sent['mean_adoption_score']}%.",
            lead_bold="Adoption Outlook",
        )
    canvas.y -= 4.0

    # 3 & 4. Study Setup & Participants
    if sections.get("methodology", True):
        canvas.section_heading("3. Study Configuration", "How the research panel was set up and grounded")
        rag_docs = meta.get("rag_sources") or []
        ground_txt = (
            f"Grounded in uploaded research brief(s): {', '.join(rag_docs)}"
            if rag_docs
            else "Guided by your study prompt and balanced consumer behavior profiles"
        )
        canvas.bullet(ground_txt, lead_bold="Context Grounding")
        canvas.bullet(
            f"{cfg.get('panel_size', 0)} simulated participants evaluating {cfg.get('features_count', 0)} feature(s) across {cfg.get('questions_count', 0)} question(s).",
            lead_bold="Study Scope",
        )
        models = ", ".join(cfg.get("models_used") or [])
        if models:
            canvas.bullet(models, lead_bold="AI Models Used")
        canvas.y -= 4.0

    if sections.get("personas", True):
        canvas.section_heading("4. Persona Panel Composition", "Profiles representing your target customer segments")
        panel_rows = []
        for p in (report.get("panel_composition") or [])[:10]:
            role_loc = ", ".join(x for x in (p.get("occupation"), p.get("city")) if x)
            seg_bud = str(p.get("behavior") or "")
            if p.get("budget"):
                seg_bud += f" ({p['budget']} budget)"
            panel_rows.append(
                [
                    f"{p.get('name', 'User')} ({p.get('age', '')})",
                    role_loc or "-",
                    seg_bud or "-",
                    str(p.get("primary_pain_point") or "-"),
                    f"{p.get('adoption_score', 0)}% ({p.get('customer_sentiment', 'Neutral')})",
                ]
            )
        _draw_table(
            canvas,
            headers=["Participant", "Role & Location", "Segment & Budget", "Key Frustration", "Adoption & Tone"],
            rows=panel_rows,
            col_widths=[98.0, 108.0, 108.0, 128.0, 90.0],
            empty_msg="No detailed participant profiles stored for this snapshot.",
        )

    # 9. Evidence-Backed Insights
    canvas.section_heading(
        "9. Evidence-Backed Insights",
        "Key patterns found across sessions, paired with supporting participant quotes",
    )
    ranked = report.get("ranked_insights") or report.get("evidence_backed_insights") or []
    if ranked:
        for ins in ranked:
            _draw_insight_card(canvas, ins, panel_size=panel_size, include_quotes=sections.get("verbatim_quotes", True))
    else:
        for opp in report.get("opportunities") or ["No key insights recorded yet."]:
            canvas.bullet(str(opp))
    canvas.y -= 4.0

    # 8. Verbatim Interview & Feedback Highlights
    if sections.get("verbatim_quotes", True):
        canvas.section_heading(
            "8. Interview Findings",
            "Direct participant answers and verbatim reactions (simulated user transcripts)",
        )
        ivs = (report.get("interview_findings") or [])[:10]
        if ivs:
            for iv in ivs:
                q_str = str(iv.get("question") or "Research Question")
                a_str = str(iv.get("answer") or "")
                attr = (
                    f"- {iv.get('name') or iv.get('persona_id', 'User')} | Topic: {q_str} | "
                    f"Tone: {iv.get('sentiment', 'Neutral')} (Simulated transcript)"
                )
                _draw_quote_callout(canvas, a_str, attr)
        else:
            canvas.paragraph("No interview transcripts stored for this study.", color=MUTED)
        canvas.y -= 4.0

    # 10. Contradictory Findings
    if sections.get("contradictions", True):
        canvas.section_heading(
            "10. Contradictory Findings",
            "Areas where different user groups strongly disagreed",
        )
        contras = report.get("contradictory_findings") or []
        if contras:
            for c in contras:
                canvas.bullet(str(c.get("note", "")), lead_bold=str(c.get("feature", "Feature")))
        else:
            canvas.paragraph("No sharp disagreements appeared across participant groups.", color=MUTED)
        canvas.y -= 4.0

    # User Journey & Friction Hotspots
    if sections.get("journey", True) and report.get("journey_friction"):
        canvas.section_heading(
            "User Journey & Friction Hotspots",
            "Step-by-step product experience and where participants encountered friction",
        )
        j_rows = []
        for jr in report["journey_friction"][:10]:
            fc = int(jr.get("friction_count", 0) or 0)
            status_txt = f"{fc} friction point(s)" if fc > 0 else "Smooth flow"
            j_rows.append(
                [
                    str(jr.get("name", "")),
                    str(jr.get("behavior", "")),
                    status_txt,
                    str(jr.get("journey", "")),
                ]
            )
        _draw_table(
            canvas,
            headers=["Participant", "Segment", "Experience", "Journey Flow"],
            rows=j_rows,
            col_widths=[90.0, 108.0, 96.0, 238.0],
        )

    # 11. Opportunities
    canvas.section_heading("11. Opportunities", "Promising areas to strengthen product value")
    for opp in report.get("opportunities") or ["Continue testing top value drivers with target segments."]:
        canvas.bullet(str(opp))
    canvas.y -= 4.0

    # 12. Limitations
    canvas.section_heading("12. Limitations", "Important boundaries to keep in mind before making decisions")
    clean_lims = [
        "Simulated participants provide directional insights and do not replace real customer interviews or live A/B tests.",
        f"Study panel size was {panel_size} participant(s), so scores indicate early patterns rather than market-wide statistics.",
    ]
    for extra in report.get("limitations") or []:
        s_ex = str(extra).strip()
        if s_ex and "sample size" not in s_ex.lower() and "simulated synthetic personas" not in s_ex.lower():
            clean_lims.append(s_ex)
    for lim in clean_lims:
        canvas.bullet(lim)
    canvas.y -= 4.0

    # 13. Validation Recommendations
    canvas.section_heading(
        "13. Validation Recommendations",
        "Suggested next steps for product, design, and real-world user testing",
    )
    recs = report.get("prioritized_recommendations") or []
    if recs:
        for pr in recs:
            prio = str(pr.get("priority") or "Next Step")
            canvas.bullet(str(pr.get("recommendation", "")), lead_bold=prio)
    else:
        for rec in report.get("validation_recommendations") or []:
            canvas.bullet(str(rec))

    return canvas.build_bytes()
