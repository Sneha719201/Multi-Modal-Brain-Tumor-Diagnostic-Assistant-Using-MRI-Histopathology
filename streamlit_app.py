import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from src.preprocessing import load_image_from_upload, image_stats
from src.predict import predict_mri, predict_biopsy
from src.explainability import generate_demo_heatmap, estimate_tumor_burden, severity_from_burden, quadrant_density_grid, dominant_region
from src.fusion import fuse_results
from src.report_generator import generate_pdf_report

st.set_page_config(page_title="Brain Tumor Multi-Modal AI Dashboard", layout="wide")

st.title("🧠 Multi-Modal Brain Tumor Diagnostic Assistant")
st.caption("MRI + Histopathology AI Dashboard with Auto Report Generation")
st.warning("Educational/research use only. Not for real medical diagnosis.")

with st.sidebar:
    st.header("Upload Inputs")
    mri_file = st.file_uploader("Upload MRI Brain Scan", type=["jpg", "jpeg", "png"])
    biopsy_file = st.file_uploader("Upload Biopsy / Histopathology Image", type=["jpg", "jpeg", "png"])
    st.markdown("---")
    st.write("Models expected in:")
    st.code("models/mri_model.keras\nmodels/biopsy_model.keras")

if not mri_file:
    st.info("Upload an MRI image to start.")
    st.stop()

mri_img = load_image_from_upload(mri_file)
biopsy_img = load_image_from_upload(biopsy_file) if biopsy_file else None

col1, col2 = st.columns(2)
with col1:
    st.subheader("MRI Input")
    st.image(mri_img, use_container_width=True)

with col2:
    st.subheader("Biopsy Input")
    if biopsy_img:
        st.image(biopsy_img, use_container_width=True)
    else:
        st.info("Biopsy image not uploaded. MRI-only analysis will be shown.")

mri_result = predict_mri(mri_img)
biopsy_result = predict_biopsy(biopsy_img) if biopsy_img else None

heatmap_img, heatmap = generate_demo_heatmap(mri_img)
burden = estimate_tumor_burden(heatmap)
severity = severity_from_burden(burden)
grid = quadrant_density_grid(heatmap)
region = dominant_region(grid)
fusion_result = fuse_results(mri_result, biopsy_result, burden)

st.markdown("---")
st.header("Diagnostic Outputs")

c1, c2, c3, c4 = st.columns(4)
c1.metric("MRI Prediction", mri_result["class"])
c2.metric("MRI Confidence", f"{mri_result['confidence']*100:.2f}%")
c3.metric("Tumor Burden", f"{burden:.2f}%")
c4.metric("Severity", severity)

if biopsy_result:
    b1, b2 = st.columns(2)
    b1.metric("Biopsy Prediction", biopsy_result["class"])
    b2.metric("Biopsy Confidence", f"{biopsy_result['confidence']*100:.2f}%")

st.subheader("Final Fused Result")
st.success(f"Diagnosis: {fusion_result['final_diagnosis']}")
st.write(f"Risk Level: **{fusion_result['risk_level']}**")
st.write(f"Overall Confidence: **{fusion_result['overall_confidence']:.2f}%**")
st.write(f"Recommendation: **{fusion_result['recommendation']}**")

st.markdown("---")
v1, v2 = st.columns(2)

with v1:
    st.subheader("Grad-CAM Style Heatmap")
    st.image(heatmap_img, use_container_width=True)

with v2:
    st.subheader("Tumor Density Grid 4x4")
    df_grid = pd.DataFrame(grid)
    st.dataframe(df_grid, use_container_width=True)
    st.write(f"Dominant Region: **{region}**")

st.subheader("Class Probability Chart")
prob_df = pd.DataFrame({
    "Class": list(mri_result["probabilities"].keys()),
    "Probability": list(mri_result["probabilities"].values())
})
st.bar_chart(prob_df.set_index("Class"))

with st.expander("Image Preprocessing Stats"):
    st.json(image_stats(mri_img))

st.markdown("---")
st.header("Auto PDF Report")

os.makedirs(ROOT / "reports", exist_ok=True)
pdf_path = ROOT / "reports" / "brain_tumor_ai_report.pdf"

generate_pdf_report(
    str(pdf_path),
    mri_result=mri_result,
    biopsy_result=biopsy_result,
    fusion_result=fusion_result,
    burden=burden,
    severity=severity,
    region=region,
    heatmap_image=heatmap_img
)

with open(pdf_path, "rb") as f:
    st.download_button(
        label="Download Diagnostic PDF Report",
        data=f,
        file_name="brain_tumor_ai_report.pdf",
        mime="application/pdf"
    )
