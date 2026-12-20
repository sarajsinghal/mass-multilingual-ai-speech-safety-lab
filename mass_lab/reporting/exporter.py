"""CSV and PDF report generation with automatic PII redaction."""

from __future__ import annotations

import csv
import io
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from mass_lab.db.database import utc_now_iso
from mass_lab.engines.privacy_engine import protect_pii


def _redact_value(val: Any) -> str:
    text = str(val if val is not None else "")
    res = protect_pii(text, mode="redact")
    return res["protected_text"]


def export_records_to_csv(records: list[dict[str, Any]], redact_pii: bool = True) -> bytes:
    """Export tabular records to UTF-8 CSV bytes with optional PII redaction."""
    buf = io.StringIO()
    if not records:
        buf.write("message\nNo records available for export\n")
        return buf.getvalue().encode("utf-8")

    headers = list(records[0].keys())
    writer = csv.DictWriter(buf, fieldnames=headers)
    writer.writeheader()
    for row in records:
        clean_row = {
            k: (_redact_value(v) if redact_pii and isinstance(v, str) else v)
            for k, v in row.items()
        }
        writer.writerow(clean_row)
    return buf.getvalue().encode("utf-8")


def export_evaluation_pdf(
    title: str,
    project_name: str,
    methodology: str,
    summary_metrics: list[tuple[str, str]],
    table_headers: list[str],
    table_rows: list[list[Any]],
    limitations: str,
    review_status: str = "Pending Human Sign-off",
    redact_pii: bool = True,
) -> bytes:
    """Generate a structured PDF report using ReportLab with automatic PII redaction."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    story: list[Any] = []

    story.append(Paragraph(f"<b>MASS Lab — {_redact_value(title) if redact_pii else title}</b>", styles["Title"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph(f"<b>Project:</b> {_redact_value(project_name)}", styles["Normal"]))
    story.append(Paragraph(f"<b>Generated (UTC):</b> {utc_now_iso()}", styles["Normal"]))
    story.append(Paragraph(f"<b>Review Status:</b> {review_status}", styles["Normal"]))
    story.append(Paragraph(f"<b>PII Redaction Applied:</b> {'Yes' if redact_pii else 'No'}", styles["Normal"]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("<b>Evaluation Methodology</b>", styles["Heading3"]))
    story.append(Paragraph(_redact_value(methodology) if redact_pii else methodology, styles["Normal"]))
    story.append(Spacer(1, 10))

    if summary_metrics:
        story.append(Paragraph("<b>Summary Metrics</b>", styles["Heading3"]))
        metric_data = [["Metric", "Value"]] + [
            [str(k), _redact_value(v) if redact_pii else str(v)] for k, v in summary_metrics
        ]
        t = Table(metric_data, colWidths=[220, 280])
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#6842C2")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E6E4EB")),
                    ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F7F8FA")),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(t)
        story.append(Spacer(1, 12))

    if table_headers and table_rows:
        story.append(Paragraph("<b>Detailed Results</b>", styles["Heading3"]))
        sanitized_rows = [
            [(_redact_value(cell) if redact_pii else str(cell))[:80] for cell in row]
            for row in table_rows[:25]
        ]
        data = [table_headers] + sanitized_rows
        col_w = max(60, int(500 / max(1, len(table_headers))))
        dt = Table(data, colWidths=[col_w] * len(table_headers))
        dt.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDE7FC")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#292638")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E6E4EB")),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(dt)
        story.append(Spacer(1, 12))

    story.append(Paragraph("<b>Known Limitations & Disclaimer</b>", styles["Heading3"]))
    story.append(Paragraph(_redact_value(limitations) if redact_pii else limitations, styles["Normal"]))

    doc.build(story)
    return buf.getvalue()
