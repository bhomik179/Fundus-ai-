"""
Patient Demographics & Examination Panel UI Component (Glassmorphism Theme).
"""

import streamlit as st
from typing import Dict, Any


def render_patient_panel() -> Dict[str, Any]:
    """Renders patient metadata input fields inside a glassmorphic container.

    Returns:
        Dictionary with patient_id, patient_name, age, gender, eye_side, notes.
    """
    st.markdown("<h3 style='color: #38bdf8; font-weight: 700;'>📋 Patient & Examination Metadata</h3>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        patient_id = st.text_input("Patient ID / MRN", value="P-10042", help="Hospital Medical Record Number")
        patient_name = st.text_input("Patient Full Name", value="John Doe")

    with col2:
        age = st.number_input("Age (Years)", min_value=1, max_value=120, value=58)
        gender = st.selectbox("Gender", ["Male", "Female", "Other", "Unspecified"])

    with col3:
        eye_side = st.selectbox(
            "Eye Side Evaluated",
            ["OD (Right Eye)", "OS (Left Eye)", "OU (Both Eyes)"],
            index=0,
            help="OD: Oculus Dexter (Right), OS: Oculus Sinister (Left)"
        )

    notes = st.text_area(
        "Clinical Observations / Referral Reason",
        placeholder="Enter patient symptoms, referral observations, or systemic background (e.g. Type 2 Diabetes, Hypertension)...",
        height=72
    )

    return {
        "patient_id": patient_id,
        "patient_name": patient_name,
        "age": int(age),
        "gender": gender,
        "eye_side": eye_side,
        "notes": notes,
    }
