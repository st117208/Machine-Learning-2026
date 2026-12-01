"""Сборка отчёта по ГОСТ 7.32-2017: report.pdf и report.html.

Формат PDF:
  * Times New Roman 12 pt, полуторный интервал, выравнивание по ширине;
  * поля: левое 30 мм, правое 15 мм, верхнее и нижнее 20 мм;
  * абзацный отступ 1,25 см; нумерация страниц внизу по центру
    (титульный лист включается в нумерацию, номер не проставляется);
  * структурные элементы (РЕФЕРАТ, СОДЕРЖАНИЕ, ВВЕДЕНИЕ, ЗАКЛЮЧЕНИЕ,
    СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ, ПРИЛОЖЕНИЯ) — с новой страницы,
    прописными буквами по центру; разделы основной части — с новой страницы;
  * рисунки — по центру, под рисунком подпись «Рисунок N — Название»;
  * таблицы — над таблицей подпись «Таблица N — Название» слева;
  * формулы — по центру строки, номер формулы у правого края.

Запуск:  python src/make_report.py
"""

from __future__ import annotations

import base64
import re
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "report.md"
OUT_HTML = ROOT / "report.html"
OUT_PDF = ROOT / "report.pdf"

# ----------------------------------------------------------------------------
# Данные титульного листа
# ----------------------------------------------------------------------------
TITLE_MINISTRY = "МИНИСТЕРСТВО НАУКИ И ВЫСШЕГО ОБРАЗОВАНИЯ РОССИЙСКОЙ ФЕДЕРАЦИИ"
TITLE_UNIVERSITY = (
    "Федеральное государственное автономное образовательное учреждение\n"
    "высшего образования\n"
    "«Санкт-Петербургский государственный университет»"
)
TITLE_UDC = "УДК 004.8"
TITLE_DOC_KIND = "ОТЧЁТ"
TITLE_DOC_KIND_SUB = "заключительный"
TITLE_DOC_SUBJ = "по индивидуальному заданию курса «Машинное обучение 2026»"
TITLE_WORK = "Диагностика повреждений подшипника по вибросигналу с помощью ResNet1D"
TITLE_AUTHOR_LINES = [
    "Выполнила:",
    "студентка группы 23.С02-мм",
    "Агеева Екатерина Дмитриевна",
]
TITLE_CHECKER_LINES = [
    "Проверил:",
    "Павлов Семён Анатольевич",
]
TITLE_CITY = "Санкт-Петербург"
TITLE_YEAR = "2026"

MONO_FONT = (
    r"C:\Users\ekata\AppData\Roaming\Python\Python313\site-packages\matplotlib"
    r"\mpl-data\fonts\ttf\DejaVuSansMono.ttf"
)

IMAGE_PATTERN = re.compile(r"!\[([^\]]*)\]\(([^)]+\.png)\)")
FORMULA_PATTERN = re.compile(r"^<p class=\"formula\">(.*)</p>$", re.S)
FNUM_PATTERN = re.compile(r"<span class=\"fnum\">\((\d+)\)</span>")

# ----------------------------------------------------------------------------
# Чтение исходного текста и подсчёт объектов
# ----------------------------------------------------------------------------

def read_source() -> str:
    return MD.read_text(encoding="utf-8")


def count_objects(text: str) -> dict:
    figs = len(IMAGE_PATTERN.findall(text))
    tables = len(re.findall(r"^Таблица ", text, flags=re.M))
    m = re.search(r"# СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ\s*\n(.*?)(?=\n# )", text, flags=re.S)
    sources = len(re.findall(r"^\d+\. ", m.group(1), flags=re.M)) if m else 0
    apps = len(re.findall(r"^# ПРИЛОЖЕНИЕ", text, flags=re.M))
    return {"FIGS": figs, "TABLES": tables, "SOURCES": sources, "APPS": apps}


def ru_plural(n: int, one: str, few: str, many: str) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return one
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return few
    return many


def fill_tokens(text: str, counts: dict, total_pages: int) -> str:
    src_n = counts["SOURCES"]
    sources_phrase = f"{src_n} {ru_plural(src_n, 'источник', 'источника', 'источников')}"
    filled = text
    for key in ("PAGES", "FIGS", "TABLES", "SOURCES", "APPS"):
        if key == "PAGES":
            value = total_pages
        elif key == "SOURCES":
            value = sources_phrase
        else:
            value = counts[key]
        filled = filled.replace("{" + key + "}", str(value))
    return filled


# ----------------------------------------------------------------------------
# Сборка PDF
# ----------------------------------------------------------------------------

def build_pdf(text: str, counts: dict) -> int:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        BaseDocTemplate, Frame, Image, KeepTogether, PageBreak, PageTemplate,
        Paragraph, Spacer, Table, TableStyle,
    )
    from reportlab.platypus.tableofcontents import TableOfContents

    win_fonts = Path(r"C:\Windows\Fonts")
    pdfmetrics.registerFont(TTFont("TNR", str(win_fonts / "times.ttf")))
    pdfmetrics.registerFont(TTFont("TNR-Bold", str(win_fonts / "timesbd.ttf")))
    pdfmetrics.registerFont(TTFont("TNR-Italic", str(win_fonts / "timesi.ttf")))
    pdfmetrics.registerFont(TTFont("Mono", MONO_FONT))
    pdfmetrics.registerFontFamily(
        "TNR", normal="TNR", bold="TNR-Bold", italic="TNR-Italic", boldItalic="TNR-Bold"
    )

    indent = 12.5 * mm
    body_kw = dict(fontName="TNR", fontSize=12, leading=18, alignment=TA_JUSTIFY,
                   firstLineIndent=indent, spaceBefore=0, spaceAfter=0)
    styles = {
        "Body": ParagraphStyle("Body", **body_kw),
        "Struct": ParagraphStyle("Struct", fontName="TNR-Bold", fontSize=13, leading=19,
                                 alignment=TA_CENTER, spaceAfter=12, firstLineIndent=0),
        "SectionH": ParagraphStyle("SectionH", fontName="TNR-Bold", fontSize=13, leading=19,
                                   alignment=TA_LEFT, firstLineIndent=indent,
                                   spaceBefore=14, spaceAfter=6),
        "SubsectionH": ParagraphStyle("SubsectionH", fontName="TNR-Bold", fontSize=12, leading=18,
                                      alignment=TA_LEFT, firstLineIndent=indent,
                                      spaceBefore=10, spaceAfter=4),
        "FigCaption": ParagraphStyle("FigCaption", fontName="TNR", fontSize=12, leading=18,
                                     alignment=TA_CENTER, firstLineIndent=0,
                                     spaceBefore=4, spaceAfter=10),
        "TabCaption": ParagraphStyle("TabCaption", fontName="TNR", fontSize=12, leading=18,
                                     alignment=TA_LEFT, firstLineIndent=0,
                                     spaceBefore=8, spaceAfter=4),
        "AppTitle": ParagraphStyle("AppTitle", fontName="TNR-Bold", fontSize=12, leading=18,
                                   alignment=TA_CENTER, firstLineIndent=0,
                                   spaceBefore=2, spaceAfter=10),
        "ListItem": ParagraphStyle("ListItem", **{**body_kw, "spaceAfter": 2}),
        "RefItem": ParagraphStyle("RefItem", **body_kw),
        "Cell": ParagraphStyle("Cell", fontName="TNR", fontSize=10, leading=12,
                               alignment=TA_LEFT, firstLineIndent=0),
        "CellHead": ParagraphStyle("CellHead", fontName="TNR-Bold", fontSize=10, leading=12,
                                   alignment=TA_CENTER, firstLineIndent=0),
        "CellSmall": ParagraphStyle("CellSmall", fontName="TNR", fontSize=9, leading=11,
                                    alignment=TA_LEFT, firstLineIndent=0),
        "CellHeadSmall": ParagraphStyle("CellHeadSmall", fontName="TNR-Bold", fontSize=9,
                                        leading=11, alignment=TA_CENTER, firstLineIndent=0),
        "Formula": ParagraphStyle("Formula", fontName="TNR", fontSize=12, leading=18,
                                  alignment=TA_CENTER, firstLineIndent=0),
        "FormulaNum": ParagraphStyle("FormulaNum", fontName="TNR", fontSize=12, leading=18,
                                     alignment=2, firstLineIndent=0),  # TA_RIGHT
        "Abbrev": ParagraphStyle("Abbrev", fontName="TNR", fontSize=12, leading=18,
                                 alignment=TA_LEFT, firstLineIndent=0, spaceAfter=0),
        "Code": ParagraphStyle("Code", fontName="Mono", fontSize=8.5, leading=11,
                               alignment=TA_LEFT, firstLineIndent=0, leftIndent=indent,
                               spaceBefore=4, spaceAfter=6),
        "TitleCenter": ParagraphStyle("TitleCenter", fontName="TNR", fontSize=12, leading=18,
                                      alignment=TA_CENTER, firstLineIndent=0),
        "TitleLeft": ParagraphStyle("TitleLeft", fontName="TNR", fontSize=12, leading=18,
                                    alignment=TA_LEFT, firstLineIndent=0),
        "TitleRight": ParagraphStyle("TitleRight", fontName="TNR", fontSize=12, leading=18,
                                     alignment=2, firstLineIndent=0),
    }

    def esc(t: str) -> str:
        # разрешённые теги временно прячем, остальное — экранируем
        saved = []

        def keep(m):
            saved.append(m.group(0))
            return "\x00%d\x01" % (len(saved) - 1)

        t = re.sub(r"</?(?:sup|sub|b|i|br)\s*/?>", keep, t)
        t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        for idx, tag in enumerate(saved):
            t = t.replace("\x00%d\x01" % idx, tag)
        return t

    def inline(t: str) -> str:
        t = esc(t)
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        t = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", t)
        t = re.sub(r"`(.+?)`", r"<font face='Mono' size='9'>\1</font>", t)
        return t

    def is_table_separator(line: str) -> bool:
        s = line.strip()
        if not s.startswith("|"):
            return False
        inner = s.strip("|").strip()
        return inner != "" and all(c in "|-: " for c in inner)

    def build_image_group(img_path: Path, lines: list, i: int):
        """Изображение вместе со следующей за ним подписью «Рисунок …»
        объединяется в KeepTogether (подпись не отрывается от рисунка)."""
        group = []
        add_image(group, img_path)
        j = i + 1
        n = len(lines)
        while j < n and not lines[j].strip():
            j += 1
        if j < n and lines[j].strip().startswith("Рисунок "):
            group.append(Paragraph(inline(lines[j].strip()), styles["FigCaption"]))
            return group, j
        return group, i

    def add_image(dest, img_path: Path):
        max_w, max_h = 165 * mm, 190 * mm
        try:
            reader = ImageReader(str(img_path))
            w, h = reader.getSize()
            if w <= 0 or h <= 0:
                return
            aspect = h / w
            iw, ih = max_w, max_w * aspect
            if ih > max_h:
                ih = max_h
                iw = max_h / aspect
            img = Image(str(img_path), width=iw, height=ih)
            img.hAlign = "CENTER"
            dest.append(img)
            dest.append(Spacer(1, 4))
        except Exception as exc:
            print(f"[warn] image skipped: {img_path.name}: {exc}")

    def make_table(dest, rows: list):
        rows = [r for r in rows if not is_table_separator(r)]
        if not rows:
            return
        header = [c.strip() for c in rows[0].strip().strip("|").split("|")]
        small = len(header) > 8
        cell_style = styles["CellSmall" if small else "Cell"]
        head_style = styles["CellHeadSmall" if small else "CellHead"]
        data = [[Paragraph(inline(h), head_style) for h in header]]
        for r in rows[1:]:
            cells = [c.strip() for c in r.strip().strip("|").split("|")]
            data.append([Paragraph(inline(c), cell_style) for c in cells])
        ncols = len(header)
        avail = doc_width
        # первая колонка шире, но сумма ширин строго равна ширине полосы
        if ncols <= 7:
            factor = 1.6
        elif ncols <= 10:
            factor = 1.4
        else:
            factor = 2.0
        w = avail / (ncols - 1 + factor)
        widths = [factor * w] + [w] * (ncols - 1)
        tbl = Table(data, repeatRows=1, hAlign="CENTER", colWidths=widths)
        tbl.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]))
        dest.append(tbl)
        dest.append(Spacer(1, 8))

    def make_formula(dest, inner: str):
        m = FNUM_PATTERN.search(inner)
        num = f"({m.group(1)})" if m else ""
        body = FNUM_PATTERN.sub("", inner).strip()
        body = re.sub(r"<(?!/?sub\b|/?sup\b|/?i\b|/?b\b)[^>]+>", "", body)
        row = [["", Paragraph(body, styles["Formula"]), Paragraph(num, styles["FormulaNum"])]]
        tbl = Table(row, hAlign="CENTER", colWidths=[0.12 * doc_width, 0.76 * doc_width,
                                                     0.12 * doc_width])
        tbl.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        dest.append(tbl)

    def append_table(dest, caption, rows: list):
        """Таблица с подписью; для небольших таблиц подпись и таблица
        не разрываются между страницами."""
        rows = [r for r in rows if not is_table_separator(r)]
        if not rows:
            return
        tbl_group = []
        if caption is not None:
            tbl_group.append(caption)
        make_table(tbl_group, rows)
        if len(rows) <= 10:
            dest.append(KeepTogether(tbl_group))
        else:
            dest.extend(tbl_group)

    def title_page(flow):
        flow.append(Paragraph(esc(TITLE_UDC), styles["TitleLeft"]))
        for line in [TITLE_MINISTRY] + TITLE_UNIVERSITY.split("\n"):
            flow.append(Paragraph(line, styles["TitleCenter"]))
        flow.append(Spacer(1, 40 * mm))
        flow.append(Paragraph(TITLE_DOC_KIND, styles["TitleCenter"]))
        flow.append(Paragraph(TITLE_DOC_KIND_SUB, styles["TitleCenter"]))
        flow.append(Paragraph(esc(TITLE_DOC_SUBJ), styles["TitleCenter"]))
        flow.append(Spacer(1, 4))
        flow.append(Paragraph(f"«{esc(TITLE_WORK)}»", styles["TitleCenter"]))
        flow.append(Spacer(1, 40 * mm))
        for line in TITLE_AUTHOR_LINES:
            flow.append(Paragraph(line, styles["TitleRight"]))
        flow.append(Spacer(1, 8))
        for line in TITLE_CHECKER_LINES:
            flow.append(Paragraph(line, styles["TitleRight"]))
        flow.append(Spacer(1, 30 * mm))
        flow.append(Paragraph(TITLE_CITY, styles["TitleCenter"]))
        flow.append(Paragraph(TITLE_YEAR, styles["TitleCenter"]))
        flow.append(PageBreak())

    def md_to_flow(md_text: str) -> list:
        out = []
        lines = md_text.split("\n")
        i = 0
        table_buf = []
        pending_tab_caption = None
        while i < len(lines):
            line = lines[i]
            s = line.strip()
            if s.startswith("|"):
                table_buf.append(s)
                i += 1
                continue
            if table_buf:
                append_table(out, pending_tab_caption, table_buf)
                table_buf = []
                pending_tab_caption = None
            if not s:
                i += 1
                continue
            if s.startswith("<p class=\"formula\">"):
                make_formula(out, s)
            elif s.startswith("```"):
                i += 1
                code = []
                while i < len(lines) and not lines[i].strip().startswith("```"):
                    code.append(lines[i])
                    i += 1
                for cl in code:
                    out.append(Paragraph(esc(cl).replace(" ", "&nbsp;"), styles["Code"]))
                out.append(Spacer(1, 4))
            elif s.startswith("# "):
                title = s[2:].strip()
                if out:
                    out.append(PageBreak())
                if title.upper().startswith("ПРИЛОЖЕНИЕ") and ". " in title:
                    label, _, rest = title.partition(". ")
                    out.append(Paragraph(esc(label), styles["Struct"]))
                    out.append(Paragraph(esc(rest), styles["AppTitle"]))
                else:
                    out.append(Paragraph(esc(title), styles["Struct"]))
                    if title.upper() == "СОДЕРЖАНИЕ":
                        out.append(Spacer(1, 6))
                        out.append(toc)
            elif s.startswith("## "):
                out.append(Paragraph(inline(s[3:]), styles["SectionH"]))
            elif s.startswith("### "):
                out.append(Paragraph(inline(s[4:]), styles["SubsectionH"]))
            elif re.match(r"^\d+\.\s", s):
                num, rest = s.split(". ", 1)
                out.append(Paragraph(f"{num}.&nbsp;{inline(rest)}", styles["RefItem"]))
                out.append(Spacer(1, 4))
            elif s.startswith("- "):
                out.append(Paragraph(f"&mdash;&nbsp;{inline(s[2:])}", styles["ListItem"]))
            elif s.startswith("%% "):
                out.append(Paragraph(inline(s[3:]), styles["Abbrev"]))
            elif IMAGE_PATTERN.search(s):
                for kind, content in split_line_with_images(s):
                    if kind == "img":
                        img_path = (ROOT / content).resolve()
                        if img_path.exists():
                            group, i = build_image_group(img_path, lines, i)
                            out.append(KeepTogether(group))
                    elif kind == "text" and content.strip():
                        out.append(Paragraph(inline(content), styles["Body"]))
            elif s == "<!-- pagebreak -->":
                out.append(PageBreak())
            elif s.startswith("Рисунок "):
                j = i + 1
                while j < len(lines) and not lines[j].strip():
                    j += 1
                nxt = lines[j].strip() if j < len(lines) else ""
                if IMAGE_PATTERN.search(nxt):
                    group = [Paragraph(inline(s), styles["FigCaption"])]
                    img_path = (ROOT / IMAGE_PATTERN.search(nxt).group(2)).resolve()
                    if img_path.exists():
                        add_image(group, img_path)
                    out.append(KeepTogether(group))
                    i = j
                else:
                    out.append(Paragraph(inline(s), styles["FigCaption"]))
            elif s.startswith("Таблица "):
                pending_tab_caption = Paragraph(inline(s), styles["TabCaption"])
            else:
                out.append(Paragraph(inline(s), styles["Body"]))
            i += 1
        if table_buf:
            append_table(out, pending_tab_caption, table_buf)
        return out

    def split_line_with_images(line: str):
        parts = []
        pos = 0
        for m in IMAGE_PATTERN.finditer(line):
            if m.start() > pos:
                parts.append(("text", line[pos:m.start()]))
            parts.append(("img", m.group(2)))
            pos = m.end()
        if pos < len(line):
            parts.append(("text", line[pos:]))
        return parts

    class GostDoc(BaseDocTemplate):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._seq = 0

        def handle_documentBegin(self):
            # каждый проход multiBuild должен начинать нумерацию закладок заново
            self._seq = 0
            super().handle_documentBegin()

        def afterFlowable(self, fl):
            if isinstance(fl, Paragraph):
                st = fl.style.name
                if st in ("Struct", "SectionH"):
                    level = 0
                elif st == "SubsectionH":
                    level = 1
                else:
                    return
                txt = fl.getPlainText()
                if txt.strip().upper() in ("РЕФЕРАТ", "СОДЕРЖАНИЕ"):
                    return
                self._seq += 1
                key = f"h{self._seq}"
                self.canv.bookmarkPage(key)
                self.notify("TOCEntry", (level, txt, self.page, key))

    def on_page(canvas, doc):
        if canvas.getPageNumber() > 1:
            canvas.setFont("TNR", 12)
            canvas.drawCentredString(A4[0] / 2.0, 10 * mm, str(canvas.getPageNumber()))

    doc_width = A4[0] - 30 * mm - 15 * mm

    total_pages = 0
    for attempt in range(4):
        filled = fill_tokens(text, counts, total_pages)

        doc = GostDoc(
            str(OUT_PDF), pagesize=A4,
            leftMargin=30 * mm, rightMargin=15 * mm,
            topMargin=20 * mm, bottomMargin=20 * mm,
            title="Отчёт: диагностика повреждений подшипника (вариант 21)",
            author="Агеева Екатерина Дмитриевна, группа 23.С02-мм",
        )
        frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main")
        doc.addPageTemplates([PageTemplate(id="page", frames=[frame], onPage=on_page)])

        toc = TableOfContents()
        toc.levelStyles = [
            ParagraphStyle("TOC0", fontName="TNR", fontSize=12, leading=18,
                           firstLineIndent=0, leftIndent=0, spaceBefore=2),
            ParagraphStyle("TOC1", fontName="TNR", fontSize=12, leading=18,
                           firstLineIndent=0, leftIndent=10 * mm, spaceBefore=0),
        ]
        toc.dotsMinLevel = 0

        flow = []
        title_page(flow)
        flow.extend(md_to_flow(filled))
        doc.multiBuild(flow)
        if doc.page == total_pages:
            break
        total_pages = doc.page
    return total_pages


# ----------------------------------------------------------------------------
# Сборка HTML
# ----------------------------------------------------------------------------

def build_html(text: str, counts: dict, total_pages: int):
    filled = fill_tokens(text, counts, total_pages)

    body = markdown.markdown(filled, extensions=["tables", "fenced_code", "sane_lists"])

    def embed(match: re.Match) -> str:
        src = match.group(1)
        path = (ROOT / src).resolve()
        if not path.exists():
            return match.group(0)
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"src=\"data:image/png;base64,{data}\""

    body = re.sub(r"src=\"([^\"]+\.png)\"", embed, body)

    # подписи рисунков и таблиц
    body = re.sub(r"<p>(Рисунок .+?)</p>", r"<p class=\"fig-caption\">\1</p>", body)
    body = re.sub(r"<p>(Таблица .+?)</p>", r"<p class=\"tab-caption\">\1</p>", body)
    body = re.sub(r"<p>%%\s*(.*?)</p>", r"<p class=\"abbrev\">\1</p>", body)

    # сбор заголовков и содержание
    headings = re.findall(r"<h([123])>(.*?)</h\1>", body, flags=re.S)
    toc_items = []
    for level, raw in headings:
        clean = re.sub(r"<[^>]+>", "", raw).strip()
        if level == "1" and clean.upper() in ("РЕФЕРАТ", "СОДЕРЖАНИЕ"):
            continue
        toc_items.append((int(level), clean))
    toc_html = ["<ul class=\"toc\">"]
    open_li = None
    for level, title in toc_items:
        if level == 1:
            if open_li:
                toc_html.append("</li>")
            toc_html.append(f"<li>{title}")
            open_li = True
        else:
            toc_html.append(f"<li class=\"lvl2\">{title}</li>")
    if open_li:
        toc_html.append("</li>")
    toc_html.append("</ul>")
    toc_html = "\n".join(toc_html)

    body = body.replace("<h1>СОДЕРЖАНИЕ</h1>", "<h1>СОДЕРЖАНИЕ</h1>\n" + toc_html)

    title_lines = [TITLE_MINISTRY] + TITLE_UNIVERSITY.split("\n")
    title_html = "\n".join(f"<p class=\"tp-center\">{ln}</p>" for ln in title_lines)
    author_html = "\n".join(f"<p class=\"tp-right\">{ln}</p>" for ln in TITLE_AUTHOR_LINES)
    checker_html = "\n".join(f"<p class=\"tp-right\">{ln}</p>" for ln in TITLE_CHECKER_LINES)

    template = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Отчёт: диагностика повреждений подшипника (вариант 21)</title>
<style>
  :root {{ --fg:#111; --border:#444; }}
  body {{
    max-width: 165mm; margin: 0 auto; padding: 20mm 15mm 20mm 30mm;
    font-family: "Times New Roman", Times, serif; font-size: 12pt;
    line-height: 1.5; color: var(--fg); background: #fff;
    text-align: justify;
  }}
  p {{ margin: 0 0 0.2em; text-indent: 12.5mm; }}
  h1 {{
    font-size: 13pt; text-align: center; text-transform: none;
    page-break-before: always; margin: 0 0 0.6em; font-weight: bold;
  }}
  h2 {{ font-size: 13pt; text-align: left; text-indent: 12.5mm;
       page-break-before: always; margin: 0.4em 0; font-weight: bold; }}
  h3 {{ font-size: 12pt; text-indent: 12.5mm; margin: 0.5em 0 0.2em; font-weight: bold; }}
  p.fig-caption, p.tab-caption {{ text-indent: 0; margin: 0.3em 0 0.8em; }}
  p.fig-caption {{ text-align: center; }}
  p.tab-caption {{ text-align: left; }}
  p.abbrev {{ text-indent: 0; margin: 0.1em 0; }}
  p.formula {{
    display: flex; justify-content: center; position: relative;
    text-indent: 0; margin: 0.4em 0;
  }}
  p.formula .fnum {{ position: absolute; right: 0; }}
  table {{ border-collapse: collapse; width: 100%; margin: 0.4em 0 1em;
           font-size: 10pt; text-indent: 0; }}
  th, td {{ border: 1px solid var(--border); padding: 2px 5px; text-align: center;
            vertical-align: middle; }}
  th {{ font-weight: bold; }}
  td:first-child, th:first-child {{ text-align: left; }}
  img {{ max-width: 100%; height: auto; display: block; margin: 0.6em auto; }}
  code, pre {{ font-family: "DejaVu Sans Mono", Consolas, monospace; font-size: 8.5pt; }}
  pre {{ text-indent: 12.5mm; margin: 0.3em 0; line-height: 1.3; }}
  ul {{ list-style: none; padding-left: 12.5mm; }}
  ul li {{ text-indent: 0; margin: 0.1em 0; }}
  ul li::before {{ content: "\\2014\\00a0"; }}
  ol {{ padding-left: 12.5mm; text-indent: 0; }}
  .toc {{ text-indent: 0; padding-left: 0; list-style: none; }}
  .toc li {{ margin: 0.15em 0; }}
  .toc li::before {{ content: none; }}
  .toc li.lvl2 {{ padding-left: 10mm; }}
  .toc a {{ color: var(--fg); text-decoration: none; }}
  h1#реферат + p, h1#содержание + .toc, .tp-center, .tp-right, .tp-left {{ text-indent: 0; }}
  .tp-center {{ text-align: center; margin: 0; }}
  .tp-right {{ text-align: right; margin: 0; }}
  .tp-left {{ text-align: left; margin: 0 0 6mm; }}
  .titlepage {{ page-break-after: always; }}
  .titlepage .gap {{ height: 40mm; }}
  .titlepage .gap2 {{ height: 28mm; }}
</style>
</head>
<body>
<div class="titlepage">
<p class="tp-left">{udc}</p>
{title_html}
<div class="gap"></div>
<p class="tp-center">{doc_kind}</p>
<p class="tp-center">{doc_kind_sub}</p>
<p class="tp-center">{doc_subj}</p>
<p class="tp-center">&laquo;{work}&raquo;</p>
<div class="gap"></div>
{author_html}
{checker_html}
<div class="gap2"></div>
<p class="tp-center">{city}</p>
<p class="tp-center">{year}</p>
</div>
{body}
</body>
</html>
"""
    OUT_HTML.write_text(template.format(
        title_html=title_html, udc=TITLE_UDC, doc_kind=TITLE_DOC_KIND,
        doc_kind_sub=TITLE_DOC_KIND_SUB, doc_subj=TITLE_DOC_SUBJ,
        work=TITLE_WORK, author_html=author_html, checker_html=checker_html,
        city=TITLE_CITY, year=TITLE_YEAR, body=body), encoding="utf-8")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    text = read_source()
    counts = count_objects(text)
    total_pages = build_pdf(text, counts)
    print(f"[ok] {OUT_PDF.name}: {total_pages} pages")
    build_html(text, counts, total_pages)
    size_kb = OUT_HTML.stat().st_size / 1024
    print(f"[ok] {OUT_HTML.name}: {size_kb:.0f} KB")


if __name__ == "__main__":
    main()
