from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
import tempfile
import os

def generate_pdf_report(output_path, mri_result, biopsy_result, fusion_result, burden, severity, region, heatmap_image=None):
    doc = SimpleDocTemplate(output_path, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Brain Tumor AI Diagnostic Assistant Report", styles["Title"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Educational / Research Use Only - Not for Clinical Diagnosis", styles["Normal"]))
    story.append(Spacer(1, 16))

    data = [
        ["Parameter", "Result"],
        ["MRI Tumor Type", mri_result["class"]],
        ["MRI Confidence", f"{mri_result['confidence']*100:.2f}%"],
        ["Tumor Burden", f"{burden:.2f}%"],
        ["Severity", severity],
        ["Dominant Region", region],
        ["Final Diagnosis", fusion_result["final_diagnosis"]],
        ["Risk Level", fusion_result["risk_level"]],
        ["Overall Confidence", f"{fusion_result['overall_confidence']:.2f}%"],
        ["Recommendation", fusion_result["recommendation"]],
    ]

    if biopsy_result:
        data.insert(3, ["Biopsy Result", biopsy_result["class"]])
        data.insert(4, ["Biopsy Confidence", f"{biopsy_result['confidence']*100:.2f}%"])

    table = Table(data, colWidths=[160, 330])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.lightblue),
        ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
    ]))
    story.append(table)
    story.append(Spacer(1, 16))

    if heatmap_image:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
        heatmap_image.save(tmp.name)
        story.append(Paragraph("MRI Heatmap Visualization", styles["Heading2"]))
        story.append(RLImage(tmp.name, width=260, height=260))
        tmp.close()

    doc.build(story)
    return output_path
