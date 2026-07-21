"""
Clinical AI Interpretation & Decision-Support Service.
Categorizes prediction confidence levels and formats decision-support clinical commentary.
"""

from typing import Dict, Any, Tuple

DISCLAIMER_TEXT = (
    "⚠️ MEDICAL AI DECISION-SUPPORT DISCLAIMER: This tool is intended solely to assist "
    "ophthalmologists and healthcare professionals as an AI decision-support aid. "
    "It is NOT a definitive clinical diagnosis or a replacement for professional medical judgment."
)


def categorize_confidence(confidence: float) -> Tuple[str, str, str]:
    """Classifies confidence into medical certainty thresholds.

    Args:
        confidence: Percentage score (0 - 100).

    Returns:
        Tuple of (status_badge_html, level_name, color_hex).
    """
    if confidence >= 85.0:
        return "🟢 High Confidence (>85%)", "High Certainty", "#2ecc71"
    elif confidence >= 50.0:
        return "🟡 Moderate Confidence (50–85%)", "Moderate Certainty", "#f1c40f"
    else:
        return "🔴 Low Confidence (<50%)", "Low Certainty / Inconclusive", "#e74c3c"


def generate_clinical_summary(predicted_disease: str, confidence: float) -> Dict[str, Any]:
    """Generates decision-support commentary based on prediction findings.

    Args:
        predicted_disease: Disease class string.
        confidence: Confidence percentage.

    Returns:
        Dictionary containing summary fields and recommendations.
    """
    badge, level, color = categorize_confidence(confidence)

    if confidence >= 85.0:
        recommendation = (
            f"The deep learning neural network detected features consistent with **{predicted_disease}** "
            "with high confidence. Priority ophthalmological evaluation is recommended to verify structural retinal changes."
        )
        urgency = "High Priority Review"
    elif confidence >= 50.0:
        recommendation = (
            f"Moderate visual evidence associated with **{predicted_disease}** was detected. "
            "Secondary review by a clinician and possible follow-up diagnostic imaging (e.g. OCT or Fluorescein Angiography) is advised."
        )
        urgency = "Routine Review"
    else:
        recommendation = (
            f"Low confidence prediction ({confidence:.1f}%). The visual features are inconclusive for **{predicted_disease}**. "
            "It is strongly recommended to acquire a higher-quality fundus scan or re-examine using alternative modalities."
        )
        urgency = "Re-examination Recommended"

    return {
        "status_badge": badge,
        "certainty_level": level,
        "color": color,
        "recommendation": recommendation,
        "urgency": urgency,
        "disclaimer": DISCLAIMER_TEXT,
    }
