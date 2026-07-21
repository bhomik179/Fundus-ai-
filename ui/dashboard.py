"""
Ophthalmology Analytics Dashboard UI Component (Ultra-Premium Theme).
Displays hospital diagnostic statistics, throughput metrics, GPU acceleration, and disease distribution charts.
"""

import torch
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from services.database import fetch_analytics_summary


def render_dashboard():
    """Renders hospital analytics dashboard page."""
    st.markdown("<h3 style='color: #38bdf8; font-weight: 700;'>🏥 Clinical Ophthalmology Analytics Dashboard</h3>", unsafe_allow_html=True)

    summary = fetch_analytics_summary()

    # Hardware Status
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU Execution"
    cuda_status = f"CUDA GPU ({device_name})" if torch.cuda.is_available() else "CPU"

    # KPI Metric Cards
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    with kpi1:
        st.metric("Total Diagnostic Scans", summary["total_scans"])

    with kpi2:
        st.metric("Most Frequent Finding", summary["top_disease"])

    with kpi3:
        st.metric("Average Confidence", f"{summary['avg_confidence']}%")

    with kpi4:
        st.metric("Average Latency", f"{summary['avg_latency']} ms")

    st.markdown("---")

    # Hardware & System Info Box
    st.markdown("#### 💻 System & Inference Engine Diagnostics")
    s1, s2, s3 = st.columns(3)

    with s1:
        st.info(f"**Hardware Acceleration**: `{cuda_status}`")
    with s2:
        st.info(f"**PyTorch Version**: `{torch.__version__}`")
    with s3:
        st.info(f"**Database**: `SQLite Connected (database/history.db)`")

    st.markdown("---")

    # Analytics Charts
    c_left, c_right = st.columns(2)

    plt.style.use("dark_background")

    with c_left:
        st.markdown("#### 📈 Predicted Disease Frequency")
        disease_counts = summary.get("disease_counts", {})
        if disease_counts:
            df_dis = pd.DataFrame(list(disease_counts.items()), columns=["Disease", "Count"]).head(10)
            fig_dis, ax_dis = plt.subplots(figsize=(6, 4))
            fig_dis.patch.set_facecolor("#0f172a")
            ax_dis.set_facecolor("#0f172a")

            ax_dis.bar(df_dis["Disease"], df_dis["Count"], color="#38bdf8", edgecolor="#0284c7")
            ax_dis.set_ylabel("Scan Count", fontsize=9, color="#94a3b8")
            ax_dis.tick_params(colors="#94a3b8", labelsize=8)
            plt.xticks(rotation=45, ha="right")
            ax_dis.grid(True, linestyle="--", alpha=0.2, color="#334155")
            plt.tight_layout()
            st.pyplot(fig_dis)
            plt.close()
        else:
            st.info("No scan history records available for chart rendering.")

    with c_right:
        st.markdown("#### 📅 Daily Diagnostic Scans Trend")
        daily_counts = summary.get("daily_counts", {})
        if daily_counts:
            df_daily = pd.DataFrame(list(daily_counts.items()), columns=["Date", "Scans"])
            fig_trend, ax_trend = plt.subplots(figsize=(6, 4))
            fig_trend.patch.set_facecolor("#0f172a")
            ax_trend.set_facecolor("#0f172a")

            ax_trend.plot(df_daily["Date"], df_daily["Scans"], marker="o", color="#f43f5e", linewidth=2.5)
            ax_trend.set_ylabel("Daily Scans", fontsize=9, color="#94a3b8")
            ax_trend.tick_params(colors="#94a3b8", labelsize=8)
            plt.xticks(rotation=45, ha="right")
            ax_trend.grid(True, linestyle="--", alpha=0.2, color="#334155")
            plt.tight_layout()
            st.pyplot(fig_trend)
            plt.close()
        else:
            st.info("No daily scan trend data available yet.")
