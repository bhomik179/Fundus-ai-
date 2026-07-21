"""
Scan History Viewer UI Component.
Provides interactive view, filter, CSV export, and clear functionality for database/history.db records.
"""

import streamlit as st
import pandas as pd
from services.database import fetch_all_scans, clear_all_history


def render_history_panel():
    """Renders scan history database table with search & CSV export."""
    st.subheader("📜 Diagnostic Scan History Log")

    scans = fetch_all_scans()

    if not scans:
        st.info("No scan history records found in SQLite database yet. Perform a scan in the Workstation tab.")
        return

    df = pd.DataFrame(scans)

    # Search Filter
    col_search, col_clear = st.columns([4, 1])

    with col_search:
        search_query = st.text_input("🔍 Search History (by Patient ID, Name, or Disease)", value="")

    with col_clear:
        st.write("")
        st.write("")
        if st.button("🗑️ Clear History", type="secondary"):
            clear_all_history()
            st.success("Cleared scan history database!")
            st.rerun()

    if search_query:
        query_lower = search_query.lower()
        df = df[
            df["patient_id"].astype(str).str.lower().str.contains(query_lower)
            | df["patient_name"].astype(str).str.lower().str.contains(query_lower)
            | df["predicted_disease"].astype(str).str.lower().str.contains(query_lower)
        ]

    # Select display columns
    display_cols = ["id", "timestamp", "patient_id", "patient_name", "age", "gender", "eye_side", "predicted_disease", "confidence", "latency_ms", "notes"]
    df_display = df[display_cols].rename(
        columns={
            "id": "ID",
            "timestamp": "Timestamp",
            "patient_id": "Patient ID",
            "patient_name": "Patient Name",
            "age": "Age",
            "gender": "Gender",
            "eye_side": "Eye",
            "predicted_disease": "Predicted Disease",
            "confidence": "Confidence (%)",
            "latency_ms": "Latency (ms)",
            "notes": "Notes",
        }
    )

    st.dataframe(df_display, use_container_width=True, hide_index=True)

    # Download CSV
    csv_bytes = df_display.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Export Scan History to CSV",
        data=csv_bytes,
        file_name="fundusai_scan_history.csv",
        mime="text/csv",
    )
