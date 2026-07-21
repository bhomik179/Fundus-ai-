"""
PDF Report Generator Service for FundusAI.
Creates formal clinical PDF reports in reports/ using ReportLab.
"""

import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

from src.config import config

REPORTS_DIR = config.root_dir / "reports"


def generate_pdf_report(
    patient_id: str,
    patient_name: str,
    age: int,
    gender: str,
    eye_side: str,
    prediction_result: Dict[str, Any],
    clinical_summary: Dict[str, Any],
    notes: str = "",
) -> Path:
    """Generates a professional clinical PDF diagnostic summary report.

    Returns:
        Path to generated PDF file in reports/ directory.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_pid = patient_id.replace(" ", "_") if patient_id else "ANON"
    pdf_filename = f"report_{safe_pid}_{timestamp_str}.pdf"
    pdf_path = REPORTS_DIR / pdf_filename

    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib import colors
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

        doc = SimpleDocTemplate(str(pdf_path), pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
        styles = getSampleStyleSheet()
        story = []

        # Custom styles
        title_style = ParagraphStyle(
            'ReportTitle',
            parent=styles['Heading1'],
            fontSize=20,
            leading=24,
            textColor=colors.HexColor("#1e3799"),
            spaceAfter=6
        )
        subtitle_style = ParagraphStyle(
            'ReportSubtitle',
            parent=styles['Normal'],
            fontSize=10,
            leading=12,
            textColor=colors.HexColor("#4a69bd"),
            spaceAfter=15
        )
        section_heading = ParagraphStyle(
            'SectionHeading',
            parent=styles['Heading2'],
            fontSize=12,
            leading=14,
            textColor=colors.HexColor("#0c2461"),
            spaceBefore=10,
            spaceAfter=6
        )

        # Header
        story.append(Paragraph("👁️ FUNDUSAI CLINICAL OPHTHALMOLOGY SUITE", title_style))
        story.append(Paragraph(f"AI Decision-Support Diagnostic Report | Generated: {datetime.datetime.now().strftime('%B %d, %Y - %H:%M')}", subtitle_style))
        story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1e3799"), spaceAfter=15))

        # Patient Info Table
        patient_data = [
            [Paragraph("<b>Patient ID:</b>", styles['Normal']), Paragraph(patient_id or "Anonymous", styles['Normal']),
             Paragraph("<b>Date:</b>", styles['Normal']), Paragraph(datetime.datetime.now().strftime("%Y-%m-%d"), styles['Normal'])],
            [Paragraph("<b>Full Name:</b>", styles['Normal']), Paragraph(patient_name or "N/A", styles['Normal']),
             Paragraph("<b>Age / Gender:</b>", styles['Normal']), Paragraph(f"{age} / {gender}", styles['Normal'])],
            [Paragraph("<b>Eye Evaluated:</b>", styles['Normal']), Paragraph(eye_side, styles['Normal']),
             Paragraph("<b>Latency:</b>", styles['Normal']), Paragraph(f"{prediction_result.get('latency_ms', 0)} ms", styles['Normal'])],
        ]
        t_patient = Table(patient_data, colWidths=[100, 160, 100, 160])
        t_patient.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#f8f9fa")),
            ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#ced4da")),
            ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#e9ecef")),
            ('PADDING', (0,0), (-1,-1), 6),
        ]))
        story.append(t_patient)
        story.append(Spacer(1, 15))

        # Primary Diagnostic Finding
        story.append(Paragraph("PRIMARY AI-ASSISTED FINDING", section_heading))
        disease = prediction_result.get("predicted_disease", "N/A")
        conf = prediction_result.get("confidence", 0.0)
        status = clinical_summary.get("status_badge", "")

        finding_data = [
            [Paragraph("<b>Predicted Retinal Condition:</b>", styles['Normal']), Paragraph(f"<b>{disease}</b>", styles['Heading3'])],
            [Paragraph("<b>Model Confidence:</b>", styles['Normal']), Paragraph(f"{conf:.2f}% ({status})", styles['Normal'])],
            [Paragraph("<b>Certainty Level:</b>", styles['Normal']), Paragraph(clinical_summary.get("certainty_level", "N/A"), styles['Normal'])],
            [Paragraph("<b>Clinical Urgency:</b>", styles['Normal']), Paragraph(clinical_summary.get("urgency", "N/A"), styles['Normal'])],
        ]
        t_finding = Table(finding_data, colWidths=[160, 360])
        t_finding.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#eef5fc")),
            ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#4a69bd")),
            ('PADDING', (0,0), (-1,-1), 6),
        ]))
        story.append(t_finding)
        story.append(Spacer(1, 15))

        # Top-5 Differential Diagnosis Table
        story.append(Paragraph("TOP DIFFERENTIAL DIAGNOSES", section_heading))
        top5_list = prediction_result.get("top5_predictions", [])
        top5_table_data = [["Rank", "Disease Class", "Confidence (%)"]]
        for i, item in enumerate(top5_list, 1):
            top5_table_data.append([str(i), item.get("disease", ""), f"{item.get('confidence', 0.0):.2f}%"])

        t_top5 = Table(top5_table_data, colWidths=[50, 320, 150])
        t_top5.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#1e3799")),
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#ced4da")),
            ('PADDING', (0,0), (-1,-1), 5),
        ]))
        story.append(t_top5)
        story.append(Spacer(1, 15))

        # Clinical Recommendations & Disclaimer
        story.append(Paragraph("CLINICAL RECOMMENDATIONS & NOTES", section_heading))
        rec_text = clinical_summary.get("recommendation", "")
        if notes:
            rec_text += f"<br/><br/><b>Physician Observations:</b> {notes}"
        story.append(Paragraph(rec_text, styles['Normal']))
        story.append(Spacer(1, 15))

        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.gray, spaceAfter=10))
        disclaimer_style = ParagraphStyle(
            'Disclaimer',
            parent=styles['Normal'],
            fontSize=7,
            leading=9,
            textColor=colors.gray
        )
        story.append(Paragraph(clinical_summary.get("disclaimer", ""), disclaimer_style))

        doc.build(story)

    except ImportError:
        # Fallback if ReportLab is not available
        with open(pdf_path, "w", encoding="utf-8") as f:
            f.write(f"FUNDUSAI CLINICAL REPORT\n")
            f.write(f"Patient ID: {patient_id}\n")
            f.write(f"Predicted Disease: {prediction_result.get('predicted_disease')}\n")
            f.write(f"Confidence: {prediction_result.get('confidence')}%\n")
            f.write(f"Recommendation: {clinical_summary.get('recommendation')}\n")

    return pdf_path
