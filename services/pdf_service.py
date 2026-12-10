"""Generate downloadable PDF diagnosis reports using ReportLab."""
from __future__ import annotations

from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _safe_text(value, default="Not available"):
    text = str(value or "").strip()
    return escape(text if text else default).replace("\n", "<br/>")


def generate_diagnosis_pdf(report_data: dict) -> bytes:
    """Build a multi-section PDF diagnosis report and return raw PDF bytes."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="Plant Health Diagnosis Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#104329"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#4f6658"),
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#155b35"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["Normal"],
        fontSize=9.8,
        leading=14,
        textColor=colors.HexColor("#183326"),
    )
    disclaimer_style = ParagraphStyle(
        "DisclaimerStyle",
        parent=styles["Normal"],
        fontSize=8.8,
        leading=12.5,
        textColor=colors.HexColor("#5c4714"),
        backColor=colors.HexColor("#fff8e1"),
        borderPadding=6,
    )

    story = [
        Paragraph("Smart Plant Health Assistant — Diagnosis Report", title_style),
        Paragraph(
            f"Report ID: #{report_data.get('record_id', 'N/A')}  |  Language: {_safe_text(report_data.get('language_name', 'English'))}",
            subtitle_style,
        ),
    ]

    summary_rows = [
        [Paragraph("<b>Farmer Name</b>", body_style), Paragraph(_safe_text(report_data.get("farmer_name")), body_style)],
        [Paragraph("<b>Date</b>", body_style), Paragraph(_safe_text(report_data.get("created_at")), body_style)],
        [Paragraph("<b>Crop</b>", body_style), Paragraph(_safe_text(report_data.get("crop")), body_style)],
        [Paragraph("<b>Disease</b>", body_style), Paragraph(_safe_text(report_data.get("disease")), body_style)],
        [Paragraph("<b>Confidence</b>", body_style), Paragraph(f"{report_data.get('confidence', 0)}%", body_style)],
        [Paragraph("<b>Severity Estimate</b>", body_style), Paragraph(_safe_text(report_data.get("severity_level")), body_style)],
    ]
    summary_table = Table(summary_rows, colWidths=[48 * mm, 126 * mm])
    summary_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e9f5ec")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cfe0d4")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(summary_table)
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            f"<b>Severity Note:</b> {_safe_text(report_data.get('severity_basis'))}<br/>"
            f"<i>{_safe_text(report_data.get('severity_disclaimer'))}</i>",
            disclaimer_style,
        )
    )

    sections = [
        ("Symptoms", report_data.get("symptoms")),
        ("Causes & Prevention", report_data.get("causes")),
        ("Pesticides (Reference Dataset)", report_data.get("pesticides")),
        ("Organic Alternatives", report_data.get("organic_alternatives")),
        ("Recovery Guidance", report_data.get("recovery_guidance")),
    ]
    for heading, content in sections:
        story.append(Paragraph(heading, section_style))
        story.append(Paragraph(_safe_text(content), body_style))

    story.append(Paragraph("Sources", section_style))
    sources = report_data.get("sources") or []
    if sources:
        for src in sources:
            if isinstance(src, dict):
                label = src.get("label") or src.get("source") or "Reference document"
            else:
                label = str(src)
            story.append(Paragraph(f"• {_safe_text(label)}", body_style))
    else:
        story.append(
            Paragraph(
                "• Local reference dataset (disease_info.csv / supplement_info.csv). "
                "No external FAISS document chunks were cited for this session.",
                body_style,
            )
        )

    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "Safety Notice: A photo-based prediction is a screening aid, not a laboratory diagnosis. "
            "Follow locally registered product labels for dosage, PHI, REI, and protective equipment, "
            "and confirm treatments with a local agricultural extension officer.",
            disclaimer_style,
        )
    )

    doc.build(story)
    return buffer.getvalue()
