"""Generate a 14-slide academic PowerPoint presentation for the LEXMED project.

Output:
    report/thuyet_trinh_lexmed.pptx
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT_DIR / "results" / "figures"
OUT_PATH = ROOT_DIR / "report" / "thuyet_trinh_lexmed.pptx"

# Color palette — Academic Medical AI
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)       # #F8FAFC
NAVY = RGBColor(0x0F, 0x29, 0x42)           # #0F2942
NAVY_MID = RGBColor(0x1E, 0x3A, 0x5F)       # #1E3A5F
TEAL = RGBColor(0x0D, 0x94, 0x88)           # #0D9488
TEAL_SOFT = RGBColor(0xCC, 0xFB, 0xF1)      # #CCFBF1
TEAL_BG = RGBColor(0xF0, 0xFD, 0xFA)        # #F0FDFA
ORANGE = RGBColor(0xEA, 0x58, 0x0C)         # #EA580C
ORANGE_BG = RGBColor(0xFF, 0xF7, 0xED)      # #FFF7ED
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEXT_DARK = RGBColor(0x0F, 0x17, 0x2A)      # #0F172A
TEXT_MUTED = RGBColor(0x47, 0x55, 0x69)     # #475569
BORDER_LIGHT = RGBColor(0xCB, 0xD5, 0xE1)   # #CBD5E1
ROW_ALT = RGBColor(0xF1, 0xF5, 0xF9)        # #F1F5F9

FONT_MAIN = "Segoe UI"
TOTAL_SLIDES = 14


def set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text.strip()


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor | None = None,
    line_color: RGBColor | None = None,
    line_pt: float = 1.0,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(
        shape_type, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    if rounded:
        shape.adjustments[0] = 0.06
    if fill_color is not None:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_color
    else:
        shape.fill.background()
    if line_color is not None:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(line_pt)
    else:
        shape.line.fill.background()
    return shape


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    font_size: float = 15,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = TEXT_DARK,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT_MAIN
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    font_size: float = 14.5,
    space_after: float = 8,
    bullet_char: str = "▸ ",
    accent_color: RGBColor = TEAL,
):
    """Add formatted bullet items where each item is (bold_prefix, rest_text)."""
    tb = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)

    for idx, (prefix, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18

        r_bul = p.add_run()
        r_bul.text = bullet_char
        r_bul.font.name = FONT_MAIN
        r_bul.font.size = Pt(font_size)
        r_bul.font.bold = True
        r_bul.font.color.rgb = accent_color

        if prefix:
            r_pre = p.add_run()
            r_pre.text = prefix
            r_pre.font.name = FONT_MAIN
            r_pre.font.size = Pt(font_size)
            r_pre.font.bold = True
            r_pre.font.color.rgb = NAVY

        if body:
            r_body = p.add_run()
            r_body.text = body
            r_body.font.name = FONT_MAIN
            r_body.font.size = Pt(font_size)
            r_body.font.color.rgb = TEXT_DARK
    return tb


def add_kpi_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    label: str,
    value: str,
    subtext: str = "",
    accent: RGBColor = TEAL,
    bg_color: RGBColor = WHITE,
):
    add_rect(slide, left, top, width, height, fill_color=bg_color, line_color=BORDER_LIGHT, line_pt=1.0, rounded=True)
    # Left color accent bar
    add_rect(slide, left + 0.02, top + 0.08, 0.07, height - 0.16, fill_color=accent)
    add_textbox(slide, left + 0.16, top + 0.07, width - 0.22, 0.28, label, font_size=10.5, bold=True, color=TEXT_MUTED)
    add_textbox(slide, left + 0.16, top + 0.30, width - 0.22, 0.44, value, font_size=20, bold=True, color=accent)
    if subtext:
        add_textbox(slide, left + 0.16, top + 0.72, width - 0.22, height - 0.76, subtext, font_size=10.5, color=TEXT_DARK)


def add_picture_fit(
    slide,
    img_path: Path,
    box_left: float,
    box_top: float,
    box_w: float,
    box_h: float,
    with_card: bool = True,
    caption: str = "",
):
    """Place an image centered inside a bounding box without distorting aspect ratio."""
    pad = 0.08 if with_card else 0.0
    cap_h = 0.26 if caption else 0.0

    if with_card:
        add_rect(
            slide,
            box_left,
            box_top,
            box_w,
            box_h,
            fill_color=WHITE,
            line_color=BORDER_LIGHT,
            line_pt=1.0,
            rounded=True,
        )

    avail_w = box_w - 2 * pad
    avail_h = box_h - 2 * pad - cap_h

    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih

    if avail_w / avail_h > ratio:
        draw_h = avail_h
        draw_w = draw_h * ratio
    else:
        draw_w = avail_w
        draw_h = draw_w / ratio

    pic_left = box_left + pad + (avail_w - draw_w) / 2
    pic_top = box_top + pad + (avail_h - draw_h) / 2

    slide.shapes.add_picture(
        str(img_path),
        Inches(pic_left),
        Inches(pic_top),
        width=Inches(draw_w),
        height=Inches(draw_h),
    )

    if caption:
        add_textbox(
            slide,
            box_left + 0.08,
            box_top + box_h - cap_h - 0.02,
            box_w - 0.16,
            cap_h,
            caption,
            font_size=10,
            italic=True,
            color=TEXT_MUTED,
            align=PP_ALIGN.CENTER,
        )


def add_chrome(slide, section_label: str, title: str, slide_num: int) -> None:
    """Apply consistent header, top accent bar, and footer to content slides."""
    set_slide_bg(slide, BG_LIGHT)
    # Top accent bar
    add_rect(slide, 0, 0, 13.333, 0.09, fill_color=NAVY)
    add_rect(slide, 0, 0, 3.2, 0.09, fill_color=TEAL)

    # Section eyebrow
    add_textbox(
        slide, 0.55, 0.18, 8.0, 0.28,
        section_label.upper(),
        font_size=10.5, bold=True, color=TEAL,
    )
    # Main slide title
    add_textbox(
        slide, 0.55, 0.43, 12.2, 0.56,
        title,
        font_size=24, bold=True, color=NAVY,
    )
    # Subtle header divider
    add_rect(slide, 0.55, 1.04, 12.23, 0.015, fill_color=BORDER_LIGHT)

    # Footer divider & text
    add_rect(slide, 0.55, 7.06, 12.23, 0.012, fill_color=BORDER_LIGHT)
    add_textbox(
        slide, 0.55, 7.10, 9.8, 0.30,
        "Đồ án Nhập môn Trí tuệ Nhân tạo  •  Hỗ trợ chẩn đoán viêm ruột thừa (LEXMED)",
        font_size=9.5, color=TEXT_MUTED,
    )
    add_textbox(
        slide, 11.4, 7.10, 1.38, 0.30,
        f"{slide_num} / {TOTAL_SLIDES}",
        font_size=10, bold=True, color=NAVY, align=PP_ALIGN.RIGHT,
    )


def build_presentation() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: TRANG BÌA
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, NAVY)
    # Decorative right panel & accent bars
    add_rect(s1, 0, 0, 0.28, 7.5, fill_color=TEAL)
    add_rect(s1, 9.65, 0, 3.683, 7.5, fill_color=NAVY_MID)
    add_rect(s1, 9.65, 0, 0.06, 7.5, fill_color=TEAL)

    # Top badge
    badge = add_rect(s1, 0.85, 0.85, 4.7, 0.44, fill_color=TEAL, rounded=True)
    badge.adjustments[0] = 0.25
    add_textbox(
        s1, 0.95, 0.89, 4.5, 0.36,
        "ĐỒ ÁN MÔN NHẬP MÔN TRÍ TUỆ NHÂN TẠO",
        font_size=12.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )

    # Main title
    add_textbox(
        s1, 0.85, 1.65, 8.4, 2.3,
        "So sánh các thuật toán Học máy\ntrong bài toán hỗ trợ chẩn đoán\nviêm ruột thừa (LEXMED)",
        font_size=34, bold=True, color=WHITE,
    )
    # Subtitle
    add_textbox(
        s1, 0.85, 4.05, 8.3, 0.75,
        "Thực nghiệm & đánh giá 4 thuật toán Học máy\ntrên dữ liệu lâm sàng thực tế (Regensburg Pediatric Appendicitis)",
        font_size=15, italic=True, color=TEAL_SOFT,
    )

    # Divider
    add_rect(s1, 0.85, 5.05, 7.8, 0.02, fill_color=TEAL)

    # Student metadata box (2-column aligned)
    add_textbox(
        s1, 0.85, 5.28, 2.35, 1.35,
        "Sinh viên thực hiện:\nMã số sinh viên:\nNgày báo cáo:",
        font_size=14.5, bold=True, color=TEAL_SOFT,
    )
    add_textbox(
        s1, 3.20, 5.28, 5.6, 1.35,
        "Phạm Minh Phúc\n23001915\n12 / 2026",
        font_size=14.5, color=WHITE,
    )

    # Right summary highlights
    add_textbox(
        s1, 10.05, 1.25, 2.9, 0.4,
        "PHẠM VI THỰC NGHIỆM",
        font_size=12, bold=True, color=TEAL_SOFT,
    )
    highlights = [
        ("430 ca", "Dữ liệu lâm sàng thật\n(15 đặc trưng xét nghiệm)"),
        ("4 mô hình", "Least Squares, C4.5/J48,\nkNN, RProp MLP"),
        ("0,8065", "ROC-AUC cao nhất\n(RProp MLP, H = 2)"),
        ("-42,2%", "Giảm tổng chi phí rủi ro\nkhi áp dụng Cost Matrix"),
    ]
    for i, (num, desc) in enumerate(highlights):
        y = 1.85 + i * 1.25
        add_rect(s1, 10.05, y, 2.85, 1.05, fill_color=NAVY, line_color=TEAL, line_pt=1.0, rounded=True)
        add_textbox(s1, 10.22, y + 0.08, 2.5, 0.4, num, font_size=20, bold=True, color=TEAL_SOFT)
        add_textbox(s1, 10.22, y + 0.48, 2.5, 0.52, desc, font_size=10.5, color=WHITE)

    add_notes(
        s1,
        "Kính chào thầy/cô và các bạn. Hôm nay em xin trình bày đồ án môn Nhập môn Trí tuệ Nhân tạo với đề tài: "
        "'So sánh các thuật toán Học máy trong bài toán hỗ trợ chẩn đoán viêm ruột thừa (LEXMED)', "
        "thực nghiệm trực tiếp trên bộ dữ liệu lâm sàng thực tế gồm 430 ca bệnh.",
    )

    # =========================================================================
    # SLIDE 2: ĐẶT VẤN ĐỀ & MỤC TIÊU
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_chrome(s2, "Phần 1 • Đặt vấn đề", "Bối cảnh lâm sàng & Mục tiêu nghiên cứu", 2)

    # Left column: Clinical risks (2 cards)
    add_rect(s2, 0.55, 1.25, 6.0, 2.55, fill_color=WHITE, line_color=BORDER_LIGHT, rounded=True)
    add_rect(s2, 0.55, 1.25, 6.0, 0.44, fill_color=NAVY)
    add_textbox(s2, 0.72, 1.31, 5.6, 0.34, "Thách thức chẩn đoán viêm ruột thừa cấp", font_size=14, bold=True, color=WHITE)
    add_bullets(
        s2, 0.70, 1.80, 5.7, 1.9,
        [
            ("Dương tính giả (FP – Mổ nhầm): ", "Phẫu thuật cắt ruột thừa không có tổn thương bệnh lý, gây tốn chi phí & rủi ro hậu phẫu."),
            ("Âm tính giả (FN – Bỏ sót): ", "Chậm trễ điều trị gây vỡ ruột thừa, viêm phúc mạc, nguy cơ tử vong cao."),
            ("Rủi ro bất đối xứng: ", "Chi phí bỏ sót (FN) nặng hơn nhiều lần chi phí mổ nhầm (FP)."),
        ],
        font_size=13.5, space_after=8, accent_color=ORANGE,
    )

    add_rect(s2, 0.55, 4.02, 6.0, 2.82, fill_color=ORANGE_BG, line_color=ORANGE, line_pt=1.0, rounded=True)
    add_textbox(s2, 0.72, 4.14, 5.6, 0.36, "Hạn chế của thang điểm tuyến tính truyền thống", font_size=14.5, bold=True, color=ORANGE)
    add_bullets(
        s2, 0.72, 4.58, 5.6, 2.15,
        [
            ("Thang điểm Ohmann / Alvarado: ", "Cộng điểm tuyến tính từng triệu chứng rời rạc."),
            ("Giả định độc lập: ", "Bỏ qua tương tác phi tuyến giữa tuổi, bạch cầu, phản ứng thành bụng."),
            ("Thiếu linh hoạt: ", "Khó điều chỉnh ngưỡng theo chi phí rủi ro của từng khoa cấp cứu."),
        ],
        font_size=13.5, space_after=8, accent_color=ORANGE,
    )

    # Right column: Objectives & 4 models
    add_rect(s2, 6.82, 1.25, 5.96, 5.59, fill_color=WHITE, line_color=BORDER_LIGHT, rounded=True)
    add_rect(s2, 6.82, 1.25, 5.96, 0.44, fill_color=TEAL)
    add_textbox(s2, 7.0, 1.31, 5.6, 0.34, "Mục tiêu & 4 thuật toán Học máy so sánh", font_size=14, bold=True, color=WHITE)

    add_textbox(
        s2, 7.0, 1.82, 5.6, 0.72,
        "Xây dựng pipeline phân loại nhị phân (0: Âm tính, 1: Viêm ruột thừa) từ 15 đặc trưng lâm sàng, đánh giá toàn diện theo Accuracy, Sensitivity, Specificity, ROC-AUC và Ma trận chi phí.",
        font_size=13.5, color=TEXT_DARK,
    )

    models_info = [
        ("1. Least Squares", "Mô hình tuyến tính cơ sở — giải hệ phương trình chuẩn A·w = b"),
        ("2. Decision Tree (C4.5/J48)", "Cây phân nhánh Entropy + Cắt tỉa — minh bạch, dễ giải thích"),
        ("3. k-Nearest Neighbors (kNN)", "Học lười theo khoảng cách Euclidean & chuẩn hóa đặc trưng"),
        ("4. RProp MLP", "Mạng Neural lớp ẩn Sigmoid + thuật toán tối ưu iRProp-"),
    ]
    for i, (m_name, m_desc) in enumerate(models_info):
        y = 2.70 + i * 0.98
        add_rect(s2, 7.0, y, 5.6, 0.84, fill_color=TEAL_BG, line_color=TEAL, line_pt=0.8, rounded=True)
        add_textbox(s2, 7.18, y + 0.08, 5.25, 0.32, m_name, font_size=14, bold=True, color=NAVY)
        add_textbox(s2, 7.18, y + 0.42, 5.25, 0.34, m_desc, font_size=12.5, color=TEXT_MUTED)

    add_notes(
        s2,
        "Trong chẩn đoán viêm ruột thừa cấp, bác sĩ luôn đứng giữa hai rủi ro: mổ nhầm và bỏ sót ca bệnh dẫn đến biến chứng nguy hiểm. "
        "Các thang điểm cộng tuyến tính truyền thống như Ohmann giả định các triệu chứng độc lập. "
        "Do đó, đồ án này triển khai và so sánh 4 nhóm thuật toán học máy đại diện để đánh giá hiệu quả thực tế trên dữ liệu lâm sàng.",
    )

    # =========================================================================
    # SLIDE 3: BỘ DỮ LIỆU & EDA
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_chrome(s3, "Phần 2 • Dữ liệu & EDA", "Bộ dữ liệu lâm sàng & Phân bố lớp (EDA)", 3)

    # Top KPI cards (4 cards)
    add_kpi_card(s3, 0.55, 1.22, 2.9, 1.18, "QUY MÔ DỮ LIỆU", "430 ca", "Regensburg Pediatric (Đức)\n15 đặc trưng lâm sàng", accent=NAVY)
    add_kpi_card(s3, 3.66, 1.22, 2.9, 1.18, "TỶ LỆ DƯƠNG TÍNH", "57,21%", "246 Viêm ruột thừa\nvs 184 Âm tính (42,79%)", accent=TEAL)
    add_kpi_card(s3, 6.77, 1.22, 2.9, 1.18, "GIÁ TRỊ THIẾU (NaN)", "19,53%", "84/430 ca thiếu ≥1 biến\n(Neutrophil 10,5%, Psoas 8,6%)", accent=ORANGE)
    add_kpi_card(s3, 9.88, 1.22, 2.9, 1.18, "CHIA TẬP DỮ LIỆU", "2/3 – 1/3", "Stratified: 286 Train / 144 Test\n(Sạch: 232 Train / 114 Test)", accent=NAVY_MID)

    # Wide panoramic chart
    add_picture_fit(
        s3,
        FIG_DIR / "class_distribution.png",
        0.55, 2.58, 12.23, 4.36,
        with_card=True,
        caption="Hình 1: Phân bố nhãn lớp Appendicitis trên toàn bộ dữ liệu và sau khi chia Stratified Train / Test",
    )

    add_notes(
        s3,
        "Nhóm sử dụng bộ dữ liệu lâm sàng thực tế Regensburg Pediatric Appendicitis từ bệnh viện St. Hedwig (Đức) với 430 ca và 15 đặc trưng lâm sàng – xét nghiệm. "
        "Tỷ lệ dương tính là 57,21%, được giữ nguyên khi chia stratified 2/3 Train – 1/3 Test. Có 19,53% ca chứa giá trị thiếu, đặt ra yêu cầu xử lý cẩn thận ở bước tiền xử lý.",
    )

    # =========================================================================
    # SLIDE 4: PHÂN TÍCH TƯƠNG QUAN
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_chrome(s4, "Phần 2 • Dữ liệu & EDA", "Phân tích tương quan giữa các đặc trưng lâm sàng", 4)

    # Top compact summary (2 boxes side by side)
    add_rect(s4, 0.55, 1.20, 6.0, 1.38, fill_color=WHITE, line_color=BORDER_LIGHT, rounded=True)
    add_textbox(s4, 0.72, 1.26, 5.7, 0.30, "Top tương quan mạnh nhất với Appendicitis", font_size=13, bold=True, color=TEAL)
    add_bullets(
        s4, 0.72, 1.58, 5.7, 0.96,
        [
            ("Peritonitis (+0,5294) & NeutrophilPerc (+0,4278): ", "Dấu hiệu viêm phúc mạc và bạch cầu trung tính nổi bật nhất."),
            ("WBCCount (+0,4151): ", "Chỉ số bạch cầu tăng cao là dấu hiệu xét nghiệm đặc trưng của viêm ruột thừa."),
        ],
        font_size=12, space_after=4,
    )

    add_rect(s4, 6.78, 1.20, 6.0, 1.38, fill_color=WHITE, line_color=BORDER_LIGHT, rounded=True)
    add_textbox(s4, 6.95, 1.26, 5.7, 0.30, "Các cặp biến tương quan chéo nổi bật", font_size=13, bold=True, color=NAVY)
    add_bullets(
        s4, 6.95, 1.58, 5.7, 0.96,
        [
            ("WBCCount – NeutrophilPerc (+0,6244): ", "Cộng tuyến tự nhiên giữa tổng bạch cầu và tỷ lệ trung tính."),
            ("Age – BMI (+0,4580) & CRPEntry – Peritonitis (+0,4364): ", "Phản ánh tương quan sinh lý và mức độ viêm nặng."),
        ],
        font_size=12, space_after=4, accent_color=NAVY,
    )

    # Wide heatmap chart
    add_picture_fit(
        s4,
        FIG_DIR / "correlation_heatmap.png",
        0.55, 2.70, 12.23, 4.24,
        with_card=True,
        caption="Hình 2: Ma trận tương quan Pearson (trái: hệ số r có dấu; phải: độ lớn |r|)",
    )

    add_notes(
        s4,
        "Phân tích tương quan Pearson cho thấy Peritonitis, NeutrophilPerc và WBCCount là 3 yếu tố có tương quan mạnh nhất với nhãn viêm ruột thừa. "
        "Đặc biệt, chỉ số bạch cầu WBCCount đạt +0,4151 và NeutrophilPerc đạt +0,4278, phản ánh rõ bản chất viêm nhiễm cấp tính của bệnh lý.",
    )

    # =========================================================================
    # SLIDE 5: QUY TRÌNH TIỀN XỬ LÝ (FLOWCHART)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_chrome(s5, "Phần 2 • Tiền xử lý", "Quy trình tiền xử lý dữ liệu & Nguyên tắc chống Data Leakage", 5)

    # Flowchart step 1 -> step 2 -> branch
    # Box 1: Raw data
    add_rect(s5, 0.55, 2.55, 2.25, 1.55, fill_color=NAVY, rounded=True)
    add_textbox(s5, 0.65, 2.70, 2.05, 0.36, "1. DỮ LIỆU GỐC", font_size=12, bold=True, color=TEAL_SOFT, align=PP_ALIGN.CENTER)
    add_textbox(s5, 0.65, 3.08, 2.05, 0.90, "430 ca bệnh\n15 đặc trưng\n19,53% có NaN", font_size=12.5, color=WHITE, align=PP_ALIGN.CENTER)

    # Arrow 1->2
    arr1 = s5.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(2.90), Inches(3.15), Inches(0.45), Inches(0.35))
    arr1.fill.solid()
    arr1.fill.fore_color.rgb = TEAL
    arr1.line.fill.background()

    # Box 2: Stratified Split
    add_rect(s5, 3.45, 2.55, 2.55, 1.55, fill_color=TEAL, rounded=True)
    add_textbox(s5, 3.55, 2.70, 2.35, 0.36, "2. CHIA STRATIFIED", font_size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_textbox(s5, 3.55, 3.08, 2.35, 0.90, "Train: 286 ca (2/3)\nTest:  144 ca (1/3)\nSeed = 42 cố định", font_size=12.5, color=WHITE, align=PP_ALIGN.CENTER)

    # Arrows to 2 branches
    arr2 = s5.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(6.10), Inches(2.15), Inches(0.45), Inches(0.35))
    arr2.fill.solid()
    arr2.fill.fore_color.rgb = NAVY_MID
    arr2.line.fill.background()

    arr3 = s5.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(6.10), Inches(4.35), Inches(0.45), Inches(0.35))
    arr3.fill.solid()
    arr3.fill.fore_color.rgb = ORANGE
    arr3.line.fill.background()

    # Branch 1: Decision Tree
    add_rect(s5, 6.68, 1.35, 6.10, 2.05, fill_color=WHITE, line_color=NAVY_MID, line_pt=1.5, rounded=True)
    add_rect(s5, 6.68, 1.35, 6.10, 0.42, fill_color=NAVY_MID)
    add_textbox(s5, 6.85, 1.40, 5.75, 0.32, "Nhánh A: Cây quyết định (C4.5 / J48)", font_size=13.5, bold=True, color=WHITE)
    add_bullets(
        s5, 6.85, 1.88, 5.8, 1.45,
        [
            ("Giữ nguyên NaN: ", "Huấn luyện trên 286 ca, đánh giá đủ 144 ca Test (và đối chiếu 114 ca sạch)."),
            ("Không cần chuẩn hóa: ", "Cây phân nhánh theo ngưỡng thứ tự, bất biến với tỷ lệ đơn vị."),
            ("So sánh xử lý thiếu: ", "Native NaN (75,69%) = Median Impute > Drop NaN (71,05%)."),
        ],
        font_size=12.5, space_after=5, accent_color=NAVY_MID,
    )

    # Branch 2: LS, kNN, RProp
    add_rect(s5, 6.68, 3.65, 6.10, 2.25, fill_color=WHITE, line_color=ORANGE, line_pt=1.5, rounded=True)
    add_rect(s5, 6.68, 3.65, 6.10, 0.42, fill_color=ORANGE)
    add_textbox(s5, 6.85, 3.70, 5.75, 0.32, "Nhánh B: Least Squares, kNN & RProp MLP", font_size=13.5, bold=True, color=WHITE)
    add_bullets(
        s5, 6.85, 4.18, 5.8, 1.65,
        [
            ("Lọc bỏ dòng thiếu giá trị: ", "Còn 232 ca Train và 114 ca Test sạch cho các mô hình nhạy cảm với NaN."),
            ("Chuẩn hóa Min-Max [0, 1]: ", "Bắt buộc cho kNN và RProp MLP để tránh biến lớn (WBCCount) lấn át."),
            ("Đối chứng kNN: ", "Chạy song song kNN chưa chuẩn hóa để đo trực tiếp tác động của Min-Max Scaling."),
        ],
        font_size=12.5, space_after=5, accent_color=ORANGE,
    )

    # Bottom rule banner: No Data Leakage
    add_rect(s5, 0.55, 6.12, 12.23, 0.78, fill_color=TEAL_BG, line_color=TEAL, line_pt=1.2, rounded=True)
    add_textbox(
        s5, 0.75, 6.20, 11.85, 0.62,
        "NGUYÊN TẮC CHỐNG RÒ RỈ DỮ LIỆU (NO DATA LEAKAGE): Toàn bộ tham số chuẩn hóa (min, max) và giá trị điền khuyết (median) CHỈ ĐƯỢC FIT TRÊN TẬP TRAIN (và bên trong từng fold của Cross-Validation), sau đó mới transform sang Validation / Test.",
        font_size=12.5, bold=True, color=NAVY, valign=MSO_ANCHOR.MIDDLE,
    )

    add_notes(
        s5,
        "Để đảm bảo đánh giá khách quan, chúng em áp dụng chặt chẽ nguyên tắc chống rò rỉ dữ liệu: chia tập trước, mọi phép chuẩn hóa Min-Max đều chỉ fit trên tập Train hoặc bên trong từng fold CV. "
        "Cây quyết định xử lý trực tiếp giá trị thiếu trên đủ 144 ca Test, còn Least Squares, kNN và RProp MLP được lọc sạch còn 232 ca Train và 114 ca Test.",
    )

    # =========================================================================
    # SLIDE 6: MÔ HÌNH 1 — LEAST SQUARES
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_chrome(s6, "Phần 3 • Huấn luyện mô hình", "Mô hình 1: Bình phương tối thiểu (Least Squares)", 6)

    # Top KPI & bullet strip
    add_rect(s6, 0.55, 1.20, 7.65, 1.65, fill_color=WHITE, line_color=BORDER_LIGHT, rounded=True)
    add_bullets(
        s6, 0.72, 1.30, 7.35, 1.48,
        [
            ("Nguyên lý: ", "Giải hệ phương trình chuẩn A·w = b tạo hàm điểm tuyến tính AppScore, phân loại theo ngưỡng Θ."),
            ("Điểm mạnh: ", "Huấn luyện cực nhanh (0,26 ms), đọc trực tiếp trọng số dương/âm của từng triệu chứng."),
            ("Hạn chế: ", "Chỉ tạo siêu phẳng phân tách tuyến tính, chưa nắm bắt tương tác phi tuyến phức tạp."),
        ],
        font_size=13, space_after=6,
    )
    add_kpi_card(s6, 8.38, 1.20, 2.12, 1.65, "TEST ACC (Θ=0,5)", "73,68%", "Sens: 74,19%\nSpec: 73,08%", accent=NAVY)
    add_kpi_card(s6, 10.66, 1.20, 2.12, 1.65, "ROC-AUC", "0,8061", "Xếp hạng tốt thứ 2\n(FP=14, FN=16)", accent=TEAL)

    # Wide threshold figure
    add_picture_fit(
        s6,
        FIG_DIR / "least_squares_threshold.png",
        0.55, 2.98, 12.23, 3.96,
        with_card=True,
        caption="Hình 3: Biến thiên tỷ lệ sai số, Độ nhạy và Độ đặc hiệu theo ngưỡng quyết định Θ",
    )

    add_notes(
        s6,
        "Mô hình mốc tuyến tính Least Squares giải hệ phương trình chuẩn A·w = b để tạo hàm điểm AppScore. "
        "Tại ngưỡng mặc định Θ = 0,50, mô hình đạt độ chính xác 73,68% và ROC-AUC rất tốt là 0,8061 với thời gian chạy chỉ 0,26 mili-giây. "
        "Đồ thị quét ngưỡng cho thấy khi giảm Θ, độ nhạy tăng mạnh nhưng đánh đổi bằng việc tăng số ca mổ nhầm.",
    )

    # =========================================================================
    # SLIDE 7: MÔ HÌNH 2 — DECISION TREE (C4.5 / J48)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_chrome(s7, "Phần 3 • Huấn luyện mô hình", "Mô hình 2: Cây quyết định (C4.5 / J48) & Cắt tỉa", 7)

    # Top comparison bar (Before vs After pruning)
    add_rect(s7, 0.55, 1.18, 12.23, 1.52, fill_color=WHITE, line_color=BORDER_LIGHT, rounded=True)
    add_bullets(
        s7, 0.72, 1.26, 7.65, 1.38,
        [
            ("Tiêu chí phân nhánh: ", "Entropy & Information Gain; tối ưu hệ số cắt tỉa ccp_alpha bằng 10-fold CV."),
            ("Hiệu quả cắt tỉa (Occam's Razor): ", "Giảm từ 95 nút (sâu 11, Train 100%, Test 68,06%) xuống còn 13 nút (sâu 5) với α = 0,0276."),
            ("Khả năng giải thích: ", "Nút gốc Peritonitis <= 0,50; xuất trực tiếp luật if-then-else minh bạch cho bác sĩ."),
        ],
        font_size=12.5, space_after=5,
    )
    add_kpi_card(s7, 8.52, 1.26, 2.02, 1.36, "TEST ĐỦ (n=144)", "75,69%", "Tăng +7,63%\nsau cắt tỉa", accent=TEAL)
    add_kpi_card(s7, 10.66, 1.26, 2.02, 1.36, "TEST SẠCH (n=114)", "73,68%", "Spec cao nhất\n76,92% (FP=12)", accent=NAVY)

    # 2 side-by-side figures
    add_picture_fit(
        s7,
        FIG_DIR / "dt_pruning_curve.png",
        0.55, 2.82, 5.75, 4.12,
        with_card=True,
        caption="Hình 4a: Đường cong cắt tỉa theo ccp_alpha (10-fold CV)",
    )
    add_picture_fit(
        s7,
        FIG_DIR / "decision_tree_pruned.png",
        6.45, 2.82, 6.33, 4.12,
        with_card=True,
        caption="Hình 4b: Cây quyết định sau cắt tỉa (13 nút, độ sâu 5)",
    )

    add_notes(
        s7,
        "Cây quyết định C4.5/J48 minh họa rất rõ hiện tượng quá khớp: trước khi cắt tỉa, cây phình tới 95 nút, đạt 100% trên Train nhưng chỉ 68,06% trên Test. "
        "Sau khi cắt tỉa bằng 10-fold CV với alpha = 0,0276, cây rút gọn còn 13 nút gọn gàng, độ chính xác trên toàn bộ 144 ca Test nhảy vọt lên 75,69%, đồng thời sinh ra bộ luật if-then rất dễ hiểu cho bác sĩ.",
    )

    # =========================================================================
    # SLIDE 8: MÔ HÌNH 3 — kNN
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_chrome(s8, "Phần 3 • Huấn luyện mô hình", "Mô hình 3: k-Láng giềng gần nhất (kNN)", 8)

    add_rect(s8, 0.55, 1.20, 7.65, 1.65, fill_color=WHITE, line_color=BORDER_LIGHT, rounded=True)
    add_bullets(
        s8, 0.72, 1.30, 7.35, 1.48,
        [
            ("Cơ chế học lười: ", "Tối ưu k ∈ {1, 3, …, 51} bằng song song 10-fold CV và Leave-One-Out CV."),
            ("Vai trò chuẩn hóa [0, 1]: ", "Có chuẩn hóa (k* = 41) đạt Spec 55,77%, AUC 0,7395 — vượt trội bản chưa chuẩn hóa (Spec tụt còn 46,15%, AUC 0,7139)."),
            ("Đặc điểm lâm sàng: ", "Đạt độ nhạy cao nhất trong 4 mô hình (80,65%, chỉ bỏ sót 12 ca), nhưng tốc độ suy luận chậm nhất (3,98 ms)."),
        ],
        font_size=12.8, space_after=5,
    )
    add_kpi_card(s8, 8.38, 1.20, 2.12, 1.65, "SENSITIVITY", "80,65%", "Cao nhất 4 mô hình\n(FN = 12 ca)", accent=TEAL)
    add_kpi_card(s8, 10.66, 1.20, 2.12, 1.65, "TEST ACC / AUC", "69,30%", "AUC = 0,7395\n(k* = 41, scaled)", accent=NAVY)

    add_picture_fit(
        s8,
        FIG_DIR / "knn_cv_comparison.png",
        0.55, 2.98, 12.23, 3.96,
        with_card=True,
        caption="Hình 5: Sai số 10-fold CV & LOOCV của kNN theo k — So sánh Có chuẩn hóa [0, 1] và Chưa chuẩn hóa",
    )

    add_notes(
        s8,
        "Với thuật toán kNN, chúng em chạy song song 10-fold CV và Leave-One-Out CV trên lưới k từ 1 đến 51 cho cả hai phiên bản có và không chuẩn hóa. "
        "Kết quả khẳng định chuẩn hóa Min-Max là bắt buộc: nếu không chuẩn hóa, biến có thang đo lớn như WBCCount sẽ lấn át hoàn toàn các triệu chứng nhị phân, làm độ đặc hiệu giảm mạnh xuống 46,15%. "
        "Phiên bản chuẩn hóa với k = 41 đạt độ nhạy cao nhất trong cả 4 mô hình là 80,65%.",
    )

    # =========================================================================
    # SLIDE 9: MÔ HÌNH 4 — RPROP MLP
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_chrome(s9, "Phần 3 • Huấn luyện mô hình", "Mô hình 4: Mạng Neural nhiều lớp với RProp", 9)

    add_rect(s9, 0.55, 1.18, 12.23, 1.52, fill_color=WHITE, line_color=BORDER_LIGHT, rounded=True)
    add_bullets(
        s9, 0.72, 1.26, 7.65, 1.38,
        [
            ("Kiến trúc & Thuật toán: ", "15 input → H neuron ẩn Sigmoid → 1 output Sigmoid; tự cài đặt iRProp- thuần NumPy (L2 = 2×10⁻³, 150 epochs)."),
            ("Tối ưu số neuron ẩn H: ", "10-fold CV trên H ∈ {2, 5, 10, 15, 20, 30} chọn H* = 2 (CV Error = 24,18%), tránh quá khớp trên 232 mẫu Train."),
            ("Ưu thế nổi bật: ", "Xếp hạng xác suất tốt nhất (ROC-AUC = 0,8065), lý tưởng khi kết hợp điều chỉnh ngưỡng Bayes."),
        ],
        font_size=12.5, space_after=5,
    )
    add_kpi_card(s9, 8.52, 1.26, 2.02, 1.36, "ROC-AUC (CAO NHẤT)", "0,8065", "Dẫn đầu cả 4 mô hình\ntrên tập Test sạch", accent=TEAL)
    add_kpi_card(s9, 10.66, 1.26, 2.02, 1.36, "TEST ACC / SENS", "70,18%", "Sens: 77,42%\nSpec: 61,54% (H*=2)", accent=NAVY)

    # 2 side-by-side figures proportioned to their natural ratios (1.68 vs 2.64)
    add_picture_fit(
        s9,
        FIG_DIR / "rprop_hidden_cv.png",
        0.55, 2.82, 4.95, 4.12,
        with_card=True,
        caption="Hình 6a: Chọn số neuron ẩn H bằng 10-fold CV",
    )
    add_picture_fit(
        s9,
        FIG_DIR / "rprop_learning_curve.png",
        5.65, 2.82, 7.13, 4.12,
        with_card=True,
        caption="Hình 6b: Đường cong hội tụ BCE Loss & Accuracy của iRProp- (150 epochs)",
    )

    add_notes(
        s9,
        "Mô hình thứ tư là mạng Neural nhiều lớp sử dụng hàm kích hoạt Sigmoid và thuật toán iRProp- do nhóm tự cài đặt bằng NumPy. "
        "iRProp- chỉ dựa vào dấu của đạo hàm để tăng giảm bước nhảy nên hội tụ rất mượt và ổn định trong 150 epochs. "
        "Qua 10-fold CV, kiến trúc gọn nhất H = 2 neuron ẩn cho lỗi thấp nhất nhờ cân bằng tốt Bias–Variance, đạt ROC-AUC cao nhất toàn bài là 0,8065.",
    )

    # =========================================================================
    # SLIDE 10: BẢNG TỔNG HỢP SO SÁNH 4 MÔ HÌNH
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_chrome(s10, "Phần 4 • Kết quả thực nghiệm", "Bảng tổng hợp so sánh 4 mô hình trên tập kiểm thử", 10)

    headers = [
        "Mô hình", "Test N", "Accuracy", "Sensitivity\n(Độ nhạy)", "Specificity\n(Độ đặc hiệu)",
        "F1-Score", "ROC-AUC", "FP\n(Mổ nhầm)", "FN\n(Bỏ sót)", "Train / Pred\n(ms)"
    ]
    rows_data = [
        ["Least Squares (Θ=0,50)", "114", "73,68%", "74,19%", "73,08%", "75,41%", "0,8061", "14", "16", "0,26 / 0,03"],
        ["Decision Tree (C4.5/J48)", "114", "73,68%", "70,97%", "76,92%", "74,58%", "0,6988", "12", "18", "1,88 / 0,28"],
        ["Decision Tree [Full Test]*", "144", "75,69%", "75,61%", "75,81%", "77,99%", "0,7140", "15", "20", "1,88 / 0,28"],
        ["kNN (k=41, scaled)", "114", "69,30%", "80,65%", "55,77%", "74,07%", "0,7395", "23", "12", "0,68 / 3,98"],
        ["RProp MLP (H=2)", "114", "70,18%", "77,42%", "61,54%", "73,85%", "0,8065", "20", "14", "41,68 / 0,05"],
    ]
    # Best cells on n=114 comparison: (row_idx_1based, col_idx)
    best_cells = {
        (1, 2), (2, 2),  # Accuracy 73.68% on n=114
        (3, 2),          # Full test 75.69%
        (4, 3),          # Sensitivity 80.65%
        (2, 4),          # Specificity 76.92%
        (1, 5),          # F1 75.41% on n=114
        (5, 6),          # ROC-AUC 0.8065
        (2, 7),          # Lowest FP = 12
        (4, 8),          # Lowest FN = 12
    }

    table_shape = s10.shapes.add_table(len(rows_data) + 1, len(headers), Inches(0.55), Inches(1.28), Inches(12.23), Inches(3.55))
    tbl = table_shape.table
    col_widths = [2.45, 0.72, 1.05, 1.15, 1.25, 0.98, 1.02, 1.02, 0.98, 1.61]
    for c, w in enumerate(col_widths):
        tbl.columns[c].width = Inches(w)

    # Header row
    for c, h_text in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT_MAIN
        r.font.size = Pt(11)
        r.font.bold = True
        r.font.color.rgb = WHITE

    # Data rows
    for r_idx, row in enumerate(rows_data, start=1):
        bg = TEAL_BG if r_idx == 3 else (WHITE if r_idx % 2 == 1 else ROW_ALT)
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_MAIN
            r.font.size = Pt(11.5)
            is_best = (r_idx, c_idx) in best_cells
            r.font.bold = is_best or (c_idx == 0)
            r.font.color.rgb = TEAL if is_best else (NAVY if c_idx == 0 else TEXT_DARK)

    # Bottom takeaway cards (3 insights)
    insights = [
        ("Xếp hạng xác suất tốt nhất", "RProp MLP (AUC = 0,8065) và Least Squares (0,8061) vượt trội khi thay đổi ngưỡng quyết định.", TEAL),
        ("Cân bằng & ít mổ nhầm nhất", "Decision Tree đạt Acc 75,69% (144 ca), Spec cao nhất 76,92% (FP = 12) và minh bạch luật.", NAVY),
        ("Ít bỏ sót bệnh nhất", "kNN (đã chuẩn hóa) đạt Sensitivity cao nhất 80,65% (FN = 12), nhưng có FP cao nhất (23).", ORANGE),
    ]
    for i, (t, d, col) in enumerate(insights):
        x = 0.55 + i * 4.14
        add_rect(s10, x, 5.10, 3.95, 1.72, fill_color=WHITE, line_color=col, line_pt=1.2, rounded=True)
        add_rect(s10, x, 5.10, 3.95, 0.38, fill_color=col)
        add_textbox(s10, x + 0.14, 5.14, 3.68, 0.30, t, font_size=12.5, bold=True, color=WHITE)
        add_textbox(s10, x + 0.14, 5.56, 3.68, 1.15, d, font_size=12, color=TEXT_DARK)

    add_notes(
        s10,
        "Bảng tổng hợp trên cùng tập Test sạch 114 ca ở ngưỡng 0,50 cho thấy không có mô hình nào thắng tuyệt đối ở mọi tiêu chí. "
        "RProp MLP dẫn đầu về ROC-AUC (0,8065), Least Squares và Decision Tree đồng dẫn đầu Accuracy (73,68% trên 114 ca; riêng Decision Tree đạt 75,69% trên đủ 144 ca), "
        "trong khi kNN dẫn đầu về độ nhạy (80,65%). Việc chọn mô hình cần gắn với ưu tiên lâm sàng cụ thể.",
    )

    # =========================================================================
    # SLIDE 11: MA TRẬN NHẦM LẪN & ĐƯỜNG CONG ROC
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_chrome(s11, "Phần 4 • Phân tích lâm sàng", "Ma trận nhầm lẫn & Đường cong ROC", 11)

    add_rect(s11, 0.55, 1.18, 12.23, 0.96, fill_color=WHITE, line_color=BORDER_LIGHT, rounded=True)
    add_bullets(
        s11, 0.72, 1.24, 11.9, 0.86,
        [
            ("Đánh đổi FP vs FN: ", "Decision Tree hạn chế mổ nhầm tốt nhất (FP = 12) nhưng bỏ sót 18 ca; kNN ít bỏ sót nhất (FN = 12) nhưng mổ nhầm 23 ca."),
            ("Ý nghĩa đường cong ROC: ", "RProp MLP (AUC 0,8065) và Least Squares (0,8061) bao phủ vùng diện tích cao hơn rõ rệt, cho phép dịch ngưỡng linh hoạt theo rủi ro."),
        ],
        font_size=12.5, space_after=4,
    )

    add_picture_fit(
        s11,
        FIG_DIR / "confusion_matrices.png",
        0.55, 2.26, 6.02, 4.68,
        with_card=True,
        caption="Hình 7a: Ma trận nhầm lẫn 4 mô hình (n = 114, ngưỡng 0,50)",
    )
    add_picture_fit(
        s11,
        FIG_DIR / "roc_comparison.png",
        6.76, 2.26, 6.02, 4.68,
        with_card=True,
        caption="Hình 7b: Đường cong ROC và chỉ số AUC của 4 mô hình",
    )

    add_notes(
        s11,
        "Nhìn vào Ma trận nhầm lẫn bên trái, ta thấy rõ sự đánh đổi giữa dương tính giả và âm tính giả ở ngưỡng mặc định 0,50. "
        "Đường cong ROC bên phải giải thích vì sao RProp MLP tuy có Accuracy thấp hơn nhẹ ở ngưỡng 0,50 nhưng lại có năng lực phân tách tổng thể cao nhất (AUC = 0,8065).",
    )

    # =========================================================================
    # SLIDE 12: MA TRẬN CHI PHÍ (COST MATRIX)
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_chrome(s12, "Phần 4 • Tối ưu quyết định", "Ứng dụng Ma trận chi phí (Cost Matrix)", 12)

    # Top formula + 2 scenario KPI cards
    add_rect(s12, 0.55, 1.20, 5.45, 1.65, fill_color=NAVY, rounded=True)
    add_textbox(s12, 0.75, 1.30, 5.05, 0.32, "NGƯỠNG QUYẾT ĐỊNH BAYES TỐI ƯU", font_size=11.5, bold=True, color=TEAL_SOFT)
    add_textbox(s12, 0.75, 1.62, 5.05, 0.45, "τ* = k / (1 + k)   với  k = C_FP / C_FN", font_size=18, bold=True, color=WHITE)
    add_textbox(
        s12, 0.75, 2.12, 5.05, 0.65,
        "Ngưỡng mặc định 0,50 ngầm coi C_FP = C_FN. Khi bỏ sót bệnh (FN) nguy hiểm hơn mổ nhầm (FP), cần hạ ngưỡng τ* trên xác suất dự đoán của RProp MLP.",
        font_size=11.5, color=TEAL_SOFT,
    )

    add_kpi_card(
        s12, 6.20, 1.20, 3.20, 1.65,
        "FN NẶNG GẤP 2× FP (k = 0,5)", "FN: 14 → 1",
        "τ* = 0,333 | Sens = 98,39%\nGiảm 6,25% tổng chi phí rủi ro",
        accent=ORANGE, bg_color=ORANGE_BG,
    )
    add_kpi_card(
        s12, 9.58, 1.20, 3.20, 1.65,
        "FN NẶNG GẤP 5× FP (k = 0,2)", "FN: 14 → 0",
        "τ* = 0,167 | Sens = 100,0%\nGiảm 42,22% tổng chi phí rủi ro",
        accent=TEAL, bg_color=TEAL_BG,
    )

    add_picture_fit(
        s12,
        FIG_DIR / "cost_matrix_analysis.png",
        0.55, 2.98, 12.23, 3.96,
        with_card=True,
        caption="Hình 8: Giảm tổng chi phí rủi ro và số ca bỏ sót (FN) trên RProp MLP khi dịch ngưỡng Bayes theo tỷ lệ chi phí k",
    )

    add_notes(
        s12,
        "Đây là điểm nhấn quan trọng nhất về mặt ứng dụng y khoa của bài toán phân loại có rủi ro bất đối xứng. "
        "Thay vì giữ cứng ngưỡng 0,50, ta áp dụng công thức Bayes τ* = k / (1 + k). "
        "Khi chi phí bỏ sót cao gấp 2 lần mổ nhầm, số ca bỏ sót trên RProp MLP giảm từ 14 xuống chỉ còn 1 ca. "
        "Khi nặng gấp 5 lần, mô hình không bỏ sót ca nào (FN = 0) và giảm tới 42,22% tổng chi phí rủi ro.",
    )

    # =========================================================================
    # SLIDE 13: KẾT LUẬN & HƯỚNG PHÁT TRIỂN
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    add_chrome(s13, "Phần 5 • Tổng kết", "Kết luận & Hướng phát triển", 13)

    # Left: Model selection recommendations
    add_rect(s13, 0.55, 1.25, 6.25, 5.58, fill_color=WHITE, line_color=BORDER_LIGHT, rounded=True)
    add_rect(s13, 0.55, 1.25, 6.25, 0.46, fill_color=NAVY)
    add_textbox(s13, 0.72, 1.32, 5.9, 0.34, "Khuyến nghị lựa chọn mô hình theo bài toán thực tế", font_size=14, bold=True, color=WHITE)

    recs = [
        ("Cần giải thích cho bác sĩ / dữ liệu có NaN", "→ Decision Tree (C4.5/J48 đã cắt tỉa): 13 nút, luật if-then rõ ràng, Test Acc 75,69% trên đủ 144 ca.", NAVY),
        ("Cần phân tầng rủi ro & tích hợp Cost Matrix", "→ RProp MLP (AUC 0,8065) hoặc Least Squares (AUC 0,8061): xếp hạng xác suất ổn định, giảm mạnh FN.", TEAL),
        ("Sàng lọc ban đầu ưu tiên không bỏ sót", "→ kNN đã chuẩn hóa (Sens 80,65%) hoặc RProp MLP với ngưỡng Bayes thấp (τ* = 0,167–0,333).", ORANGE),
    ]
    for i, (r_title, r_desc, col) in enumerate(recs):
        y = 1.92 + i * 1.56
        add_rect(s13, 0.75, y, 5.85, 1.36, fill_color=BG_LIGHT, line_color=col, line_pt=1.0, rounded=True)
        add_rect(s13, 0.75, y, 0.10, 1.36, fill_color=col)
        add_textbox(s13, 0.98, y + 0.10, 5.48, 0.36, r_title, font_size=13.5, bold=True, color=col)
        add_textbox(s13, 0.98, y + 0.50, 5.48, 0.80, r_desc, font_size=12.5, color=TEXT_DARK)

    # Right: Future work
    add_rect(s13, 7.05, 1.25, 5.73, 5.58, fill_color=WHITE, line_color=BORDER_LIGHT, rounded=True)
    add_rect(s13, 7.05, 1.25, 5.73, 0.46, fill_color=TEAL)
    add_textbox(s13, 7.22, 1.32, 5.4, 0.34, "Hướng phát triển mở rộng", font_size=14, bold=True, color=WHITE)

    add_bullets(
        s13, 7.22, 1.92, 5.4, 4.7,
        [
            ("Mở rộng đặc trưng hình ảnh: ", "Kết hợp kết quả siêu âm ổ bụng (đường kính ruột thừa, dịch ổ bụng) để nâng AUC vượt mốc 0,90."),
            ("Mô hình tổ hợp (Ensemble): ", "Thử nghiệm Random Forest, Gradient Boosting / XGBoost để tăng độ ổn định trên dữ liệu y khoa."),
            ("Hiệu chỉnh xác suất (Calibration): ", "Áp dụng Platt Scaling / Isotonic Regression giúp xác suất đầu ra tin cậy hơn khi tính ngưỡng Bayes."),
            ("Triển khai thực tế: ", "Xây dựng ứng dụng web/API hỗ trợ bác sĩ trực cấp cứu nhập 15 chỉ số và nhận cảnh báo rủi ro tức thì."),
        ],
        font_size=13.5, space_after=14, accent_color=TEAL,
    )

    add_notes(
        s13,
        "Tóm lại, tùy vào mục tiêu triển khai mà ta chọn mô hình phù hợp: Decision Tree cho tính giải thích và xử lý missing tốt; RProp MLP và Least Squares cho phân tầng rủi ro và tối ưu chi phí; kNN cho sàng lọc độ nhạy cao. "
        "Trong tương lai, nhóm đề xuất tích hợp thêm dữ liệu siêu âm, thử nghiệm các mô hình Ensemble và hiệu chỉnh xác suất để hướng tới triển khai hỗ trợ bác sĩ cấp cứu.",
    )

    # =========================================================================
    # SLIDE 14: TÀI LIỆU THAM KHẢO & Q&A
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    set_slide_bg(s14, NAVY)
    add_rect(s14, 0, 0, 0.28, 7.5, fill_color=TEAL)

    add_textbox(s14, 0.85, 0.65, 11.5, 0.35, "TÀI LIỆU THAM KHẢO CHÍNH", font_size=12.5, bold=True, color=TEAL_SOFT)
    add_rect(s14, 0.85, 1.05, 11.6, 0.02, fill_color=TEAL)

    refs = [
        "[1] Ertel, W. (2017). Introduction to Artificial Intelligence (2nd Edition). Springer International Publishing.",
        "[2] Schramm, M., & Ertel, W. (2000). Reasoning with Probabilities and Maximum Entropy: The System PIT and its Application in LEXMED.",
        "[3] Riedmiller, M., & Braun, H. (1993). A direct adaptive method for faster backpropagation learning: The RPROP algorithm. IEEE ICNN.",
        "[4] Quinlan, J. R. (1993). C4.5: Programs for Machine Learning. Morgan Kaufmann Publishers.",
    ]
    tb_ref = s14.shapes.add_textbox(Inches(0.85), Inches(1.22), Inches(11.6), Inches(2.55))
    tf_ref = tb_ref.text_frame
    tf_ref.word_wrap = True
    for i, ref in enumerate(refs):
        p = tf_ref.paragraphs[0] if i == 0 else tf_ref.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = ref
        r.font.name = FONT_MAIN
        r.font.size = Pt(13.5)
        r.font.color.rgb = WHITE

    # Thank you banner
    add_rect(s14, 0.85, 4.35, 11.6, 2.15, fill_color=NAVY_MID, line_color=TEAL, line_pt=1.5, rounded=True)
    add_textbox(
        s14, 1.05, 4.35, 11.2, 2.15,
        "XIN CẢM ƠN THẦY/CÔ VÀ CÁC BẠN ĐÃ LẮNG NGHE!",
        font_size=28, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        s14, 11.4, 7.05, 1.38, 0.30,
        f"14 / {TOTAL_SLIDES}",
        font_size=10, bold=True, color=TEAL_SOFT, align=PP_ALIGN.RIGHT,
    )

    add_notes(
        s14,
        "Trên đây là toàn bộ nội dung báo cáo đồ án của em. Em xin chân thành cảm ơn thầy/cô và các bạn đã lắng nghe, và rất mong nhận được các câu hỏi cũng như góp ý từ thầy/cô.",
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    target_path = OUT_PATH
    try:
        prs.save(str(target_path))
    except PermissionError:
        target_path = OUT_PATH.with_name(OUT_PATH.stem + "_v2" + OUT_PATH.suffix)
        prs.save(str(target_path))
    print(f"Saved presentation successfully: {target_path} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_presentation()
