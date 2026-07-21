"""
Clinical PDF Report Generator & Viewer UI Component.
"""

import streamlit as st
from pathlib import Path
from src.config import config

REPORTS_DIR = config.root_dir / "reports"


def render_report_panel():
    """Renders generated clinical PDF reports viewer."""
    st.subheader("📑 Clinical PDF Diagnostic Reports Archive")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pdf_files = list(REPORTS_DIR.glob("*.pdf"))

    if not pdf_files:
        st.info("No generated PDF clinical reports found in reports/ directory yet. Perform a scan in the Workstation tab to generate a report.")
        return

    st.write(f"Total Generated Reports: **{len(pdf_files)}**")

    for pdf_p in sorted(pdf_files, reverse=True):
        with st.expander(f"📄 {pdf_p.name} ({pdf_p.stat().st_size / 1024:.1f} KB)"):
            with open(pdf_p, "rb") as f:
                pdf_data = f.read()
            st.download_button(
                label=f"⬇️ Download {pdf_p.name}",
                data=pdf_data,
                file_name=pdf_p.name,
                mime="application/pdf",
                key=f"dl_{pdf_p.name}"
            )
