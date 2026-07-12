"""Generates a downloadable PDF report summarising a single prediction."""

import os
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

import config


def generate_pdf_report(report_path: str, original_image_path: str, overlay_image_path: str,
                         prediction: str, confidence: float, status: str, risk_level: str,
                         prediction_time: datetime = None) -> str:
    """
    Builds a PDF report containing the patient image, prediction, confidence,
    Grad-CAM overlay and a medical disclaimer. Returns the path written to.
    """
    prediction_time = prediction_time or datetime.now()
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "TitleStyle", parent=styles["Title"], fontSize=20, spaceAfter=6,
    )
    heading_style = ParagraphStyle(
        "HeadingStyle", parent=styles["Heading2"], textColor=colors.HexColor("#1b4965"),
    )
    normal_style = styles["Normal"]
    disclaimer_style = ParagraphStyle(
        "DisclaimerStyle", parent=styles["Italic"], fontSize=9,
        textColor=colors.HexColor("#555555"),
    )

    doc = SimpleDocTemplate(report_path, pagesize=A4,
                             topMargin=20 * mm, bottomMargin=20 * mm,
                             leftMargin=20 * mm, rightMargin=20 * mm)
    story = []

    story.append(Paragraph("Malaria Detection Report", title_style))
    story.append(Paragraph("AI-Assisted Blood Smear Analysis", normal_style))
    story.append(Spacer(1, 10))

    is_positive = prediction.lower() == "parasitized"
    result_color = colors.HexColor("#c0392b") if is_positive else colors.HexColor("#27ae60")

    info_table_data = [
        ["Prediction Time", prediction_time.strftime("%Y-%m-%d %H:%M:%S")],
        ["Prediction", prediction],
        ["Confidence", f"{confidence:.2f}%"],
        ["Status", status],
        ["Risk Level", risk_level],
    ]
    info_table = Table(info_table_data, colWidths=[50 * mm, 100 * mm])
    info_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef2f7")),
        ("TEXTCOLOR", (1, 1), (1, 1), result_color),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 1), (1, 1), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(info_table)
    story.append(Spacer(1, 16))

    story.append(Paragraph("Images", heading_style))
    story.append(Spacer(1, 6))

    image_row = []
    image_widths = 80 * mm
    if original_image_path and os.path.isfile(original_image_path):
        image_row.append(RLImage(original_image_path, width=image_widths, height=image_widths))
    if overlay_image_path and os.path.isfile(overlay_image_path):
        image_row.append(RLImage(overlay_image_path, width=image_widths, height=image_widths))

    if image_row:
        image_table = Table([image_row], colWidths=[image_widths] * len(image_row))
        image_table.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ]))
        story.append(image_table)
        caption_row = [Paragraph("Original Image", normal_style)]
        if len(image_row) > 1:
            caption_row.append(Paragraph("Grad-CAM Overlay", normal_style))
        caption_table = Table([caption_row], colWidths=[image_widths] * len(image_row))
        story.append(caption_table)

    story.append(Spacer(1, 20))
    story.append(Paragraph("Disclaimer", heading_style))
    story.append(Paragraph(config.DISCLAIMER, disclaimer_style))

    doc.build(story)
    return report_path
