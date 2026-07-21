"""
FundusAI - Clinical Ophthalmology Diagnostic Workstation
Main Streamlit Entry Point with Ultra-Premium Glassmorphic Aesthetics.
"""

import streamlit as st
import torch

from services.inference import load_cached_model
from ui.patient_panel import render_patient_panel
from ui.prediction_panel import render_prediction_panel
from ui.history_panel import render_history_panel
from ui.dashboard import render_dashboard
from ui.report_panel import render_report_panel

# 1. Streamlit Page Config
st.set_page_config(
    page_title="FundusAI - Clinical Ophthalmology Suite",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Inject Google Fonts & Ultra-Premium Glassmorphism CSS
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at 50% 0%, #1e293b 0%, #090d16 80%);
        color: #f8fafc;
    }

    section[data-testid="stSidebar"] {
        background-color: #0f172a !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    }

    /* Glass Cards */
    .glass-card {
        background: rgba(15, 23, 42, 0.65);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
    }

    /* Header Styling */
    .brand-title {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 4px;
        letter-spacing: -0.02em;
    }

    .brand-subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        font-weight: 400;
        margin-bottom: 24px;
    }

    /* Pulsing Live Badge */
    .status-pulse {
        display: inline-flex;
        align-items: center;
        padding: 6px 14px;
        border-radius: 9999px;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.3);
        color: #34d399;
        font-size: 0.82rem;
        font-weight: 600;
    }

    .pulse-dot {
        width: 8px;
        height: 8px;
        background-color: #10b981;
        border-radius: 50%;
        margin-right: 8px;
        box-shadow: 0 0 10px #10b981;
        animation: pulse-anim 2s infinite;
    }

    @keyframes pulse-anim {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
        70% { transform: scale(1); box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }

    /* Custom Navigation Tabs */
    button[data-baseweb="tab"] {
        background-color: rgba(30, 41, 59, 0.5) !important;
        border-radius: 12px !important;
        color: #94a3b8 !important;
        padding: 10px 22px !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        margin-right: 8px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #0284c7 0%, #2563eb 100%) !important;
        color: #ffffff !important;
        border-color: #38bdf8 !important;
        box-shadow: 0 4px 16px rgba(37, 99, 235, 0.4) !important;
    }

    /* Streamlit Metric Badges Overrides */
    div[data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 16px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
    }

    div[data-testid="stMetricValue"] {
        color: #38bdf8 !important;
        font-weight: 700 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header Banner
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown("<div class='brand-title'>👁️ FundusAI Clinical Suite</div>", unsafe_allow_html=True)
    st.markdown("<div class='brand-subtitle'>State-of-the-Art Retinal Diagnostic Decision-Support Platform (39 Classes)</div>", unsafe_allow_html=True)

with col_h2:
    st.markdown(
        """
        <div style='text-align: right; padding-top: 10px;'>
            <div class='status-pulse'>
                <div class='pulse-dot'></div>SYSTEM ONLINE
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Load cached model once
model, class_names, prep_meta, device = load_cached_model()

# Sidebar Configuration
st.sidebar.markdown("## ⚙️ Diagnostic Diagnostics")

model_name = prep_meta.get("model_name", "efficientnet_b0")
device_str = f"CUDA GPU ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU"

if model is not None:
    st.sidebar.success(f"✅ **Model**: `{model_name}`\n\n**Classes**: `{len(class_names)}` | **Device**: `{device_str}`")
else:
    st.sidebar.error("❌ Model weights (`best_model.pth`) missing!")

st.sidebar.markdown("---")
st.sidebar.markdown("### 🔬 Grad-CAM Heatmap Options")
cam_method = st.sidebar.radio("Algorithm", ["gradcam", "gradcam++"])
blend_alpha = st.sidebar.slider("Heatmap Opacity", 0.1, 0.9, 0.5, 0.05)

st.sidebar.markdown("---")
st.sidebar.caption("🔒 **Clinical Decision-Support Aid**\nIntended for decision support only. Not a definitive clinical diagnosis.")

# Navigation Tabs
tab_workstation, tab_dashboard, tab_history, tab_reports = st.tabs(
    [
        "🔬 Diagnostic Workstation",
        "🏥 Hospital Analytics Dashboard",
        "📜 Scan History Log",
        "📑 PDF Reports Archive",
    ]
)

with tab_workstation:
    patient_meta = render_patient_panel()
    st.markdown("<br/>", unsafe_allow_html=True)
    render_prediction_panel(patient_meta, cam_method=cam_method, blend_alpha=blend_alpha)

with tab_dashboard:
    render_dashboard()

with tab_history:
    render_history_panel()

with tab_reports:
    render_report_panel()
