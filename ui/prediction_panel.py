"""
Diagnostic Prediction Panel UI Component (Ultra-Premium Theme).
Handles image upload, cached inference, latency timing, Top-5 chart, Grad-CAM, and report downloads.
"""

import json
import streamlit as st
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt

from services.inference import run_inference
from services.clinical_summary import generate_clinical_summary
from services.database import save_prediction_record
from services.report_generator import generate_pdf_report


def render_prediction_panel(patient_meta: dict, cam_method: str, blend_alpha: float):
    """Renders main interactive diagnostic workstation panel.

    Args:
        patient_meta: Patient details dictionary.
        cam_method: Grad-CAM algorithm selection.
        blend_alpha: Heatmap blend opacity.
    """
    st.markdown("<h3 style='color: #38bdf8; font-weight: 700;'>👁️ Retinal Diagnostic Workstation</h3>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload Retinal Fundus Photograph",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Upload high-resolution color fundus photograph"
    )

    if uploaded_file is None:
        st.info("👆 Please upload a fundus photograph above to initiate AI decision-support evaluation.")
        return

    raw_image = Image.open(uploaded_file).convert("RGB")

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("#### 📷 Uploaded Fundus Photograph")
        st.image(raw_image, use_column_width=True)

    with col_right:
        st.markdown("#### ⚡ AI Inference Control")
        predict_btn = st.button("🔬 Execute AI Diagnostic Scan", type="primary", use_container_width=True)

    if predict_btn or "last_prediction" in st.session_state:

        if predict_btn:
            with st.spinner("Analyzing retinal structure... Executing PyTorch forward pass..."):
                res = run_inference(raw_image, method=cam_method, blend_alpha=blend_alpha)
                st.session_state["last_prediction"] = res
                st.session_state["last_image"] = raw_image

                # Save record to SQLite
                if not res.get("error"):
                    save_prediction_record(
                        patient_id=patient_meta.get("patient_id", ""),
                        patient_name=patient_meta.get("patient_name", ""),
                        age=patient_meta.get("age", 0),
                        gender=patient_meta.get("gender", ""),
                        eye_side=patient_meta.get("eye_side", ""),
                        predicted_disease=res["predicted_disease"],
                        confidence=res["confidence"],
                        latency_ms=res["latency_ms"],
                        top5_predictions=res["top5_predictions"],
                        notes=patient_meta.get("notes", ""),
                    )
        else:
            res = st.session_state.get("last_prediction")

        if res.get("error"):
            st.error(res["error"])
            return

        # Quality Warnings
        if res.get("quality_warnings"):
            for warn in res["quality_warnings"]:
                st.warning(f"⚠️ Image Quality Alert: {warn}")

        # Summary Metrics
        st.markdown("---")
        st.markdown("<h3 style='color: #38bdf8; font-weight: 700;'>🔍 AI Decision-Support Findings</h3>", unsafe_allow_html=True)

        m_col1, m_col2, m_col3 = st.columns(3)

        clinical_info = generate_clinical_summary(res["predicted_disease"], res["confidence"])

        with m_col1:
            st.metric("Predicted Retinal Class", res["predicted_disease"])

        with m_col2:
            st.metric("Confidence Score", f"{res['confidence']:.2f}%")
            st.progress(min(max(res["confidence"] / 100.0, 0.0), 1.0))

        with m_col3:
            st.metric("Inference Speed", f"{res['latency_ms']} ms")
            st.markdown(f"**Certainty Level**: {clinical_info['status_badge']}")

        # Top-5 Bar Chart & Table
        st.markdown("<br/>", unsafe_allow_html=True)
        st.markdown("#### 📊 Top Differential Diagnoses Distribution")

        top5_list = res.get("top5_predictions", [])
        if top5_list:
            df_top5 = pd.DataFrame(top5_list)
            
            c_chart, c_table = st.columns([3, 2])
            with c_chart:
                df_sorted = df_top5.sort_values(by="confidence", ascending=True)
                
                # Dark Mode Plot
                plt.style.use("dark_background")
                fig, ax = plt.subplots(figsize=(6, 3))
                fig.patch.set_facecolor("#0f172a")
                ax.set_facecolor("#0f172a")
                
                bars = ax.barh(df_sorted["disease"], df_sorted["confidence"], color="#38bdf8", edgecolor="#0284c7")
                ax.set_xlabel("Confidence (%)", fontsize=9, color="#94a3b8")
                ax.set_xlim(0, 100)
                ax.tick_params(colors="#94a3b8", labelsize=8)
                ax.grid(True, linestyle="--", alpha=0.2, color="#334155")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            with c_table:
                st.dataframe(
                    df_top5[["disease", "confidence"]].rename(columns={"disease": "Disease Class", "confidence": "Confidence (%)"}),
                    use_container_width=True,
                    hide_index=True
                )

        # Grad-CAM Section
        st.markdown("---")
        st.markdown("<h3 style='color: #38bdf8; font-weight: 700;'>⚡ Visual Explainability (Grad-CAM Map)</h3>", unsafe_allow_html=True)

        if res.get("gradcam_available") and res.get("gradcam_overlay") is not None:
            g_col1, g_col2, g_col3 = st.columns(3)
            with g_col1:
                st.markdown("**Original Fundus Photograph**")
                st.image(raw_image, use_column_width=True)
            with g_col2:
                st.markdown(f"**Activation Heatmap ({cam_method.upper()})**")
                fig_hm, ax_hm = plt.subplots()
                fig_hm.patch.set_facecolor("#0f172a")
                ax_hm.imshow(res["gradcam_heatmap"], cmap="jet")
                ax_hm.axis("off")
                st.pyplot(fig_hm)
                plt.close()
            with g_col3:
                st.markdown("**Blended Diagnostic Overlay**")
                st.image(res["gradcam_overlay"], use_column_width=True)
        else:
            st.success("✅ Prediction completed successfully.")
            st.warning("⚠️ Grad-CAM visualization is currently unavailable for this layer.")

        # AI Interpretation Box
        st.markdown("---")
        st.markdown("<h3 style='color: #38bdf8; font-weight: 700;'>📋 Clinical Decision Support Summary</h3>", unsafe_allow_html=True)
        st.info(clinical_info["recommendation"])
        st.caption(clinical_info["disclaimer"])

        # Downloads Row
        st.markdown("---")
        st.markdown("#### 📥 Export Diagnostic Artifacts")

        d_col1, d_col2 = st.columns(2)

        with d_col1:
            json_data = json.dumps(
                {
                    "patient_metadata": patient_meta,
                    "prediction": res["predicted_disease"],
                    "confidence": res["confidence"],
                    "latency_ms": res["latency_ms"],
                    "top5_predictions": res["top5_predictions"],
                },
                indent=4,
            )
            st.download_button(
                label="📄 Download Prediction JSON Payload",
                data=json_data,
                file_name=f"fundusai_{patient_meta.get('patient_id', 'scan')}.json",
                mime="application/json",
                use_container_width=True,
            )

        with d_col2:
            pdf_path = generate_pdf_report(
                patient_id=patient_meta.get("patient_id", "P-ANON"),
                patient_name=patient_meta.get("patient_name", "Anonymous"),
                age=patient_meta.get("age", 0),
                gender=patient_meta.get("gender", "Unspecified"),
                eye_side=patient_meta.get("eye_side", "OD"),
                prediction_result=res,
                clinical_summary=clinical_info,
                notes=patient_meta.get("notes", ""),
            )

            if pdf_path.exists():
                with open(pdf_path, "rb") as f:
                    pdf_bytes = f.read()
                st.download_button(
                    label="📑 Download Clinical PDF Report",
                    data=pdf_bytes,
                    file_name=pdf_path.name,
                    mime="application/pdf",
                    use_container_width=True,
                )
