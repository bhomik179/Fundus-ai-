"""
Database Manager Service for FundusAI.
Handles SQLite operations in database/history.db for diagnostic scan history and analytics.
"""

import json
import sqlite3
import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

from src.config import config

DB_PATH = config.root_dir / "database" / "history.db"


def get_db_connection() -> sqlite3.Connection:
    """Connects to SQLite database and ensures table exists."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row

    with conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                patient_id TEXT,
                patient_name TEXT,
                age INTEGER,
                gender TEXT,
                eye_side TEXT,
                predicted_disease TEXT NOT NULL,
                confidence REAL NOT NULL,
                latency_ms REAL NOT NULL,
                top5_json TEXT,
                notes TEXT
            )
            """
        )
    return conn


def save_prediction_record(
    patient_id: str,
    patient_name: str,
    age: int,
    gender: str,
    eye_side: str,
    predicted_disease: str,
    confidence: float,
    latency_ms: float,
    top5_predictions: List[Dict[str, Any]],
    notes: str = "",
) -> int:
    """Inserts a new diagnostic scan record into SQLite database.

    Returns:
        Row ID of inserted record.
    """
    conn = get_db_connection()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    top5_json = json.dumps(top5_predictions)

    with conn:
        cursor = conn.execute(
            """
            INSERT INTO scan_history (
                timestamp, patient_id, patient_name, age, gender, eye_side,
                predicted_disease, confidence, latency_ms, top5_json, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                patient_id or "P-ANON",
                patient_name or "Anonymous Patient",
                age or 0,
                gender or "Unspecified",
                eye_side or "OD",
                predicted_disease,
                confidence,
                latency_ms,
                top5_json,
                notes or "",
            ),
        )
        return cursor.lastrowid


def fetch_all_scans() -> List[Dict[str, Any]]:
    """Retrieves all diagnostic scan records sorted by timestamp descending."""
    conn = get_db_connection()
    cursor = conn.execute("SELECT * FROM scan_history ORDER BY id DESC")
    rows = cursor.fetchall()

    results = []
    for row in rows:
        item = dict(row)
        if item.get("top5_json"):
            try:
                item["top5_predictions"] = json.loads(item["top5_json"])
            except Exception:
                item["top5_predictions"] = []
        results.append(item)
    return results


def fetch_analytics_summary() -> Dict[str, Any]:
    """Computes aggregated metrics for the Analytics Dashboard."""
    conn = get_db_connection()
    
    total_scans = conn.execute("SELECT COUNT(*) FROM scan_history").fetchone()[0]
    
    if total_scans == 0:
        return {
            "total_scans": 0,
            "top_disease": "None",
            "avg_confidence": 0.0,
            "avg_latency": 0.0,
            "disease_counts": {},
            "daily_counts": {},
        }

    top_disease_row = conn.execute(
        "SELECT predicted_disease, COUNT(*) as cnt FROM scan_history GROUP BY predicted_disease ORDER BY cnt DESC LIMIT 1"
    ).fetchone()
    top_disease = top_disease_row[0] if top_disease_row else "N/A"

    avg_conf = conn.execute("SELECT AVG(confidence) FROM scan_history").fetchone()[0] or 0.0
    avg_lat = conn.execute("SELECT AVG(latency_ms) FROM scan_history").fetchone()[0] or 0.0

    # Disease frequency distribution
    disease_rows = conn.execute(
        "SELECT predicted_disease, COUNT(*) as cnt FROM scan_history GROUP BY predicted_disease ORDER BY cnt DESC"
    ).fetchall()
    disease_counts = {r[0]: r[1] for r in disease_rows}

    # Daily prediction trends
    daily_rows = conn.execute(
        "SELECT SUBSTR(timestamp, 1, 10) as date_str, COUNT(*) as cnt FROM scan_history GROUP BY date_str ORDER BY date_str ASC"
    ).fetchall()
    daily_counts = {r[0]: r[1] for r in daily_rows}

    return {
        "total_scans": total_scans,
        "top_disease": top_disease,
        "avg_confidence": round(float(avg_conf), 2),
        "avg_latency": round(float(avg_lat), 1),
        "disease_counts": disease_counts,
        "daily_counts": daily_counts,
    }


def clear_all_history() -> None:
    """Deletes all records from the scan history database."""
    conn = get_db_connection()
    with conn:
        conn.execute("DELETE FROM scan_history")
