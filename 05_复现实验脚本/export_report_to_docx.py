import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parent
MD_PATH = ROOT / "实验报告.md"
OUT_DIR = ROOT / "word报告"
DOCX_PATH = OUT_DIR / "智能机器人实验报告.docx"


def set_run_font(run, size=None, bold=None):
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def set_cell_text(cell, text, bold=False):
    cell.text = ""
    paragraph = cell.paragraphs[0]
    run = paragraph.add_run(clean_inline(text))
    set_run_font(run, size=10.5, bold=bold)


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def clean_inline(text):
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = text.replace(r"\(", "").replace(r"\)", "")
    text = text.replace(r"\[", "").replace(r"\]", "")
    text = text.replace("\\", "")
    return text.strip()


def add_paragraph_with_inline_code(document, text, style=None):
    paragraph = document.add_paragraph(style=style)
    parts = re.split(r"(`[^`]*`)", text)
    for part in parts:
        if not part:
            continue
        is_code = part.startswith("`") and part.endswith("`")
        run = paragraph.add_run(part[1:-1] if is_code else clean_inline(part))
        set_run_font(run, size=10.5)
        if is_code:
            run.font.name = "Consolas"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
    return paragraph


def is_separator_row(line):
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c) for c in cells)


def parse_table(lines, start):
    table_lines = []
    i = start
    while i < len(lines) and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
        table_lines.append(lines[i])
        i += 1
    rows = []
    for line in table_lines:
        if is_separator_row(line):
            continue
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows, i


def add_table(document, rows):
    if not rows:
        return
    table = document.add_table(rows=len(rows), cols=max(len(r) for r in rows))
    table.style = "Table Grid"
    for r_idx, row in enumerate(rows):
        for c_idx, text in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            set_cell_text(cell, text, bold=(r_idx == 0))
            if r_idx == 0:
                set_cell_shading(cell, "D9EAF7")
    document.add_paragraph()


def add_image(document, alt, rel_path):
    path = (MD_PATH.parent / rel_path).resolve()
    if not path.exists():
        add_paragraph_with_inline_code(document, f"图像缺失：{rel_path}")
        return
    caption = document.add_paragraph()
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = caption.add_run(alt)
    set_run_font(run, size=10.5, bold=True)
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    try:
        paragraph.add_run().add_picture(str(path), width=Inches(5.8))
    except Exception:
        add_paragraph_with_inline_code(document, f"无法插入图像：{rel_path}")


def build_docx():
    OUT_DIR.mkdir(exist_ok=True)
    document = Document()

    section = document.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    styles = document.styles
    styles["Normal"].font.name = "宋体"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    styles["Normal"].font.size = Pt(10.5)

    lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    in_code = False
    code_buffer = []
    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()

        if line.startswith("```"):
            if in_code:
                paragraph = document.add_paragraph()
                run = paragraph.add_run("\n".join(code_buffer))
                run.font.name = "Consolas"
                run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
                run.font.size = Pt(9)
                code_buffer = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue

        if in_code:
            code_buffer.append(raw)
            i += 1
            continue

        if not line:
            i += 1
            continue

        if line.startswith("|") and line.endswith("|"):
            rows, i = parse_table(lines, i)
            add_table(document, rows)
            continue

        image_match = re.search(r"!\[([^\]]*)\]\(([^)]*)\)", line)
        if image_match:
            add_image(document, image_match.group(1), image_match.group(2))
            i += 1
            continue

        if line.startswith("# "):
            paragraph = document.add_heading(clean_inline(line[2:]), level=0)
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            i += 1
            continue
        if line.startswith("## "):
            document.add_heading(clean_inline(line[3:]), level=1)
            i += 1
            continue
        if line.startswith("### "):
            document.add_heading(clean_inline(line[4:]), level=2)
            i += 1
            continue

        if line.startswith("- "):
            add_paragraph_with_inline_code(document, line[2:], style="List Bullet")
            i += 1
            continue

        add_paragraph_with_inline_code(document, line)
        i += 1

    document.save(DOCX_PATH)
    return DOCX_PATH


if __name__ == "__main__":
    print(build_docx())
