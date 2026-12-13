"""Xuất báo cáo Markdown (report/bao_cao_do_an.md) sang PDF học thuật khổ A4 qua Chrome/Edge headless.

Không phụ thuộc Internet hay Pandoc/LaTeX: tự chuyển Markdown + công thức toán sang HTML/CSS
chuẩn in ấn (kèm biểu đồ 300 DPI) và xuất PDF bằng trình duyệt headless có sẵn trên Windows.
"""

import html
import os
import re
import subprocess
from pathlib import Path
from typing import List

from src.config import ROOT_DIR

REPORT_MD = ROOT_DIR / "report" / "bao_cao_do_an.md"
REPORT_HTML = ROOT_DIR / "report" / "bao_cao_do_an.html"
REPORT_PDF = ROOT_DIR / "report" / "bao_cao_do_an.pdf"

BROWSER_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def _extract_brace_arg(s: str, pos: int):
    """Trích xuất nội dung bên trong cặp ngoặc nhọn {...} hỗ trợ lồng nhau."""
    if pos >= len(s) or s[pos] != "{":
        return None, pos
    depth = 0
    start = pos + 1
    for i in range(pos, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
    return None, pos


def _replace_cmd1(s: str, cmd: str, tmpl: str) -> str:
    """Thay thế lệnh LaTeX 1 tham số (hỗ trợ ngoặc nhọn lồng nhau)."""
    out = []
    i = 0
    token = "\\" + cmd
    while i < len(s):
        idx = s.find(token, i)
        if idx == -1:
            out.append(s[i:])
            break
        out.append(s[i:idx])
        arg, end = _extract_brace_arg(s, idx + len(token))
        if arg is None:
            out.append(token)
            i = idx + len(token)
        else:
            out.append(tmpl.format(_render_math_expr(arg)))
            i = end
    return "".join(out)


def _replace_frac(s: str) -> str:
    """Thay thế \\frac{num}{den} hỗ trợ ngoặc nhọn lồng nhau."""
    out = []
    i = 0
    token = r"\frac"
    while i < len(s):
        idx = s.find(token, i)
        if idx == -1:
            out.append(s[i:])
            break
        out.append(s[i:idx])
        num, p1 = _extract_brace_arg(s, idx + len(token))
        den, p2 = _extract_brace_arg(s, p1) if num is not None else (None, p1)
        if num is None or den is None:
            out.append(token)
            i = idx + len(token)
        else:
            out.append(
                f'<span class="m-frac"><span class="m-num">{_render_math_expr(num)}</span>'
                f'<span class="m-den">{_render_math_expr(den)}</span></span>'
            )
            i = p2
    return "".join(out)


def _render_math_expr(expr: str) -> str:
    """Chuyển biểu thức LaTeX phổ biến trong báo cáo sang HTML/Unicode đẹp, hoạt động 100% offline."""
    s = expr.strip()

    # Xử lý ma trận \begin{pmatrix} ... \end{pmatrix}
    def _pmatrix_repl(match: re.Match) -> str:
        body = match.group(1).strip()
        rows = [r.strip() for r in body.split(r"\\") if r.strip()]
        row_html = []
        for r in rows:
            cells = [f"<td>{_render_math_expr(c)}</td>" for c in r.split("&")]
            row_html.append("<tr>" + "".join(cells) + "</tr>")
        return (
            '<span class="math-matrix"><span class="m-paren">(</span>'
            f'<table class="m-grid">{"".join(row_html)}</table>'
            '<span class="m-paren">)</span></span>'
        )

    s = re.sub(r"\\begin\{pmatrix\}(.*?)\\end\{pmatrix\}", _pmatrix_repl, s, flags=re.DOTALL)

    # Xử lý phân số và căn bậc hai có ngoặc lồng nhau
    s = _replace_frac(s)
    s = _replace_cmd1(s, "sqrt", '<span class="m-sqrt">√<span class="m-rad">{0}</span></span>')
    s = _replace_cmd1(s, "text", '<span class="m-text">{0}</span>')
    s = _replace_cmd1(s, "mathbf", "<strong>{0}</strong>")
    s = s.replace(r"\mathbb{R}", "ℝ")

    # Ký hiệu LaTeX -> Unicode (đặt lệnh dài hơn trước lệnh ngắn để không cắt nhầm \leftarrow thành \le)
    replacements = [
        (r"\leftarrow", "←"),
        (r"\log_2", "log<sub>2</sub>"),
        (r"\min", "min"),
        (r"\max", "max"),
        (r"\sum", "∑"),
        (r"\partial", "∂"),
        (r"\cdot", "·"),
        (r"\times", "×"),
        (r"\pm", "±"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\ne", "≠"),
        (r"\approx", "≈"),
        (r"\in", "∈"),
        (r"\to", "→"),
        (r"\dots", "…"),
        (r"\mid", "|"),
        (r"\quad", "&emsp;"),
        (r"\Theta", "Θ"),
        (r"\Delta", "Δ"),
        (r"\alpha", "α"),
        (r"\eta", "η"),
        (r"\sigma", "σ"),
        (r"\tau", "τ"),
        (r"\mu", "μ"),
        (r"\|", "‖"),
        (r"\{", "{"),
        (r"\}", "}"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)

    # Chỉ số trên/dưới có ngoặc nhọn: ^{...} và _{...}
    s = re.sub(r"\^\{([^{}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", s)
    # Chỉ số đơn không ngoặc: ^2, ^*, _i, _0, _α
    s = re.sub(r"\^([A-Za-z0-9*+\-])", r"<sup>\1</sup>", s)
    s = re.sub(r"_([A-Za-z0-9αβγ])", r"<sub>\1</sub>", s)

    return s


def _render_inline(text: str) -> str:
    """Chuyển định dạng inline Markdown (code, math, bold, italic, link) sang HTML."""
    # Tách tạm code spans và inline math để không escape/đè lẫn nhau
    tokens = []

    def _stash(html_snippet: str) -> str:
        idx = len(tokens)
        tokens.append(html_snippet)
        return f"@@TOKEN{idx}@@"

    # Inline code `...`
    text = re.sub(
        r"`([^`]+)`",
        lambda m: _stash(f"<code>{html.escape(m.group(1))}</code>"),
        text,
    )

    # Inline math $...$
    text = re.sub(
        r"\$([^\$]+)\$",
        lambda m: _stash(f'<span class="math-inline">{_render_math_expr(m.group(1))}</span>'),
        text,
    )

    # Escape HTML thường
    text = html.escape(text)

    # Links [label](url)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)

    # Bold + italic ***...***, Bold **...**, Italic *...*
    text = re.sub(r"\*\*\*([^*]+)\*\*\*", r"<strong><em>\1</em></strong>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)

    # Khôi phục token
    for idx, snippet in enumerate(tokens):
        text = text.replace(f"@@TOKEN{idx}@@", snippet)

    return text


def _slugify(title: str) -> str:
    s = title.lower().strip()
    s = re.sub(r"[^\w\s-]", "", s)
    return re.sub(r"\s+", "-", s)


def markdown_to_html(md_text: str, base_dir: Path) -> str:
    """Chuyển toàn bộ báo cáo Markdown sang tài liệu HTML5 hoàn chỉnh."""
    lines = md_text.splitlines()
    out: List[str] = []
    i = 0
    n = len(lines)
    first_h2 = True

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Dòng trống
        if not stripped:
            i += 1
            continue

        # Đường kẻ ngang ---
        if stripped == "---":
            out.append("<hr />")
            i += 1
            continue

        # Display math $$...$$
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                expr = stripped[2:-2]
                i += 1
            else:
                math_lines = [stripped[2:]]
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    math_lines.append(lines[i])
                    i += 1
                if i < n:
                    math_lines.append(lines[i].strip()[:-2])
                    i += 1
                expr = "\n".join(math_lines)
            out.append(f'<div class="math-block">{_render_math_expr(expr)}</div>')
            continue

        # Headings #..####
        m_head = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_head:
            level = len(m_head.group(1))
            title_raw = m_head.group(2).strip()
            slug = _slugify(title_raw)
            cls = ""
            if level == 2 and title_raw.startswith("Chương "):
                if not first_h2:
                    cls = ' class="chapter-break"'
                first_h2 = False
            out.append(f"<h{level} id=\"{slug}\"{cls}>{_render_inline(title_raw)}</h{level}>")
            i += 1
            continue

        # Hình ảnh + chú thích dòng kế tiếp *Hình ...*
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            alt = html.escape(m_img.group(1))
            rel_src = m_img.group(2)
            abs_src = (base_dir / rel_src).resolve().as_uri()
            caption = ""
            if i + 1 < n and lines[i + 1].strip().startswith("*") and lines[i + 1].strip().endswith("*"):
                caption = _render_inline(lines[i + 1].strip()[1:-1])
                i += 1
            out.append(
                f'<figure class="report-fig">'
                f'<img src="{abs_src}" alt="{alt}" />'
                f"{f'<figcaption>{caption}</figcaption>' if caption else ''}"
                f"</figure>"
            )
            i += 1
            continue

        # Bảng Markdown | ... |
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-\|]+\|$", lines[i + 1].strip()):
            header_cells = [c.strip() for c in stripped.strip("|").split("|")]
            align_cells = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            aligns = []
            for a in align_cells:
                if a.endswith(":") and a.startswith(":"):
                    aligns.append("center")
                elif a.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")

            i += 2
            body_rows = []
            while i < n and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                body_rows.append(cells)
                i += 1

            # Tự động thu nhỏ font bảng nhiều cột (như Bảng 4.1 15 cột) để vừa khít trang A4
            tbl_cls = "data-table compact-table" if len(header_cells) >= 10 else "data-table"
            th_html = "".join(
                f'<th style="text-align:{aligns[idx] if idx < len(aligns) else "left"}">{_render_inline(c)}</th>'
                for idx, c in enumerate(header_cells)
            )
            tr_html = []
            for row in body_rows:
                tds = "".join(
                    f'<td style="text-align:{aligns[idx] if idx < len(aligns) else "left"}">{_render_inline(c)}</td>'
                    for idx, c in enumerate(row)
                )
                tr_html.append(f"<tr>{tds}</tr>")
            out.append(
                f'<div class="table-wrap"><table class="{tbl_cls}">'
                f"<thead><tr>{th_html}</tr></thead>"
                f"<tbody>{''.join(tr_html)}</tbody>"
                f"</table></div>"
            )
            continue

        # Danh sách không thứ tự (- ...)
        if re.match(r"^-\s+", stripped):
            items = []
            while i < n and re.match(r"^\s*-\s+", lines[i]):
                item_text = re.sub(r"^\s*-\s+", "", lines[i])
                items.append(f"<li>{_render_inline(item_text)}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue

        # Danh sách có thứ tự (1. ...)
        m_ol = re.match(r"^(\d+)\.\s+", stripped)
        if m_ol:
            start_num = int(m_ol.group(1))
            items = []
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                item_text = re.sub(r"^\s*\d+\.\s+", "", lines[i])
                items.append(f"<li>{_render_inline(item_text)}</li>")
                i += 1
            start_attr = f' start="{start_num}"' if start_num != 1 else ""
            out.append(f"<ol{start_attr}>" + "".join(items) + "</ol>")
            continue

        # Đoạn văn thường (gom nhiều dòng liên tiếp)
        para_lines = []
        while (
            i < n
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "---", "$$", "|", "!["))
            and not re.match(r"^\s*(?:-|\d+\.)\s+", lines[i])
        ):
            para_lines.append(lines[i].rstrip())
            i += 1
        para_html = "<br />".join(_render_inline(l) for l in para_lines)
        out.append(f"<p>{para_html}</p>")

    body = "\n".join(out)

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<title>Báo cáo Đồ án Nhập môn Trí tuệ Nhân tạo — Chẩn đoán Viêm ruột thừa</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 18mm 16mm 18mm 20mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", "Cambria", Georgia, serif;
    font-size: 11.5pt;
    line-height: 1.5;
    color: #1a1a1a;
    max-width: 100%;
    margin: 0;
    padding: 0;
  }}
  h1 {{
    font-size: 18pt;
    text-align: center;
    color: #12355b;
    margin: 0 0 10px 0;
    text-transform: uppercase;
    letter-spacing: 0.4px;
  }}
  h2 {{
    font-size: 14.5pt;
    color: #12355b;
    border-bottom: 1.5px solid #12355b;
    padding-bottom: 4px;
    margin-top: 20px;
    margin-bottom: 10px;
    page-break-after: avoid;
  }}
  h2.chapter-break {{
    page-break-before: always;
    margin-top: 0;
  }}
  h3 {{
    font-size: 12.5pt;
    color: #1f4e79;
    margin-top: 14px;
    margin-bottom: 6px;
    page-break-after: avoid;
  }}
  h4 {{
    font-size: 11.5pt;
    color: #2b547e;
    margin-top: 12px;
    margin-bottom: 5px;
    page-break-after: avoid;
  }}
  p {{
    margin: 6px 0 8px 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 5px 0 10px 0;
    padding-left: 22px;
  }}
  li {{
    margin-bottom: 4px;
    text-align: justify;
  }}
  hr {{
    border: none;
    border-top: 1px solid #cbd5e1;
    margin: 14px 0;
  }}
  a {{
    color: #1f4e79;
    text-decoration: none;
  }}
  code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 9.5pt;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    color: #0f172a;
  }}
  .math-inline {{
    font-family: "Cambria Math", "Times New Roman", serif;
    font-style: italic;
  }}
  .math-block {{
    font-family: "Cambria Math", "Times New Roman", serif;
    font-style: italic;
    font-size: 11.5pt;
    text-align: center;
    margin: 10px 0;
    padding: 6px 10px;
    background: #f8fafc;
    border-left: 3px solid #1f4e79;
    break-inside: avoid;
  }}
  .m-text {{ font-style: normal; }}
  .m-frac {{
    display: inline-flex;
    flex-direction: column;
    vertical-align: middle;
    text-align: center;
    margin: 0 2px;
    font-size: 0.92em;
  }}
  .m-num {{ border-bottom: 1px solid #1a1a1a; padding: 0 3px; line-height: 1.15; }}
  .m-den {{ padding: 0 3px; line-height: 1.15; }}
  .m-sqrt {{ white-space: nowrap; }}
  .m-rad {{ border-top: 1px solid #1a1a1a; padding: 0 2px; }}
  .math-matrix {{
    display: inline-flex;
    align-items: center;
    vertical-align: middle;
    margin: 0 3px;
  }}
  .m-paren {{ font-size: 2.1em; font-style: normal; line-height: 0.9; font-weight: 300; }}
  .m-grid {{ border-collapse: collapse; margin: 0 3px; }}
  .m-grid td {{ padding: 1px 6px; text-align: center; border: none; }}
  .table-wrap {{
    margin: 10px 0 12px 0;
    break-inside: avoid;
  }}
  .data-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 9.2pt;
    line-height: 1.3;
  }}
  .compact-table {{
    font-size: 7.4pt;
    line-height: 1.25;
  }}
  .data-table th {{
    background: #1f4e79;
    color: #ffffff;
    font-weight: bold;
    padding: 5px 4px;
    border: 1px solid #1f4e79;
  }}
  .data-table td {{
    padding: 4px 4px;
    border: 1px solid #cbd5e1;
  }}
  .data-table tbody tr:nth-child(even) {{
    background: #f8fafc;
  }}
  .report-fig {{
    margin: 12px 0 14px 0;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .report-fig img {{
    max-width: 98%;
    max-height: 118mm;
    width: auto;
    height: auto;
    border: 1px solid #e2e8f0;
    border-radius: 3px;
    padding: 3px;
    background: #ffffff;
  }}
  .report-fig figcaption {{
    margin-top: 5px;
    font-size: 9.8pt;
    font-style: italic;
    color: #334155;
    text-align: center;
  }}
</style>
</head>
<body>
{body}
</body>
</html>
"""


def find_browser() -> str:
    for path in BROWSER_CANDIDATES:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("Không tìm thấy Google Chrome hoặc Microsoft Edge để xuất PDF.")


def export_report_pdf() -> Path:
    md_text = REPORT_MD.read_text(encoding="utf-8")
    html_doc = markdown_to_html(md_text, base_dir=REPORT_MD.parent)
    REPORT_HTML.write_text(html_doc, encoding="utf-8")

    browser = find_browser()
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--allow-file-access-from-files",
        "--no-pdf-header-footer",
        f"--print-to-pdf={REPORT_PDF}",
        REPORT_HTML.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not REPORT_PDF.exists():
        raise RuntimeError(
            f"Xuất PDF thất bại (code={res.returncode}):\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
        )

    size_kb = REPORT_PDF.stat().st_size / 1024.0
    print(f"[OK] Đã xuất PDF thành công: {REPORT_PDF} ({size_kb:.1f} KB)")
    return REPORT_PDF


if __name__ == "__main__":
    export_report_pdf()
