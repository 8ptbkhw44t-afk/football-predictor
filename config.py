"""إعدادات المشروع."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
DB_PATH = DATA_DIR / "football.db"

MODEL_VERSION = "dc-1.0"

# الدوريات المدعومة في الخطة المجانية لـ football-data.org
COMPETITIONS: dict[str, str] = {
    "PL": "الدوري الإنجليزي الممتاز",
    "PD": "الدوري الإسباني",
    "SA": "الدوري الإيطالي",
    "BL1": "الدوري الألماني",
    "FL1": "الدوري الفرنسي",
    "DED": "الدوري الهولندي",
    "PPL": "الدوري البرتغالي",
    "ELC": "التشامبيونشيب الإنجليزي",
    "BSA": "الدوري البرازيلي",
}

DEFAULT_PARAMS = {"half_life_days": 180.0, "reg": 2.0}
MIN_TRAIN_MATCHES = 60


def get_secret(name: str, default: str | None = None) -> str | None:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.environ.get(name, default)


def _valid_tz(name: str) -> str:
    from zoneinfo import ZoneInfo
    try:
        ZoneInfo(name)
        return name
    except Exception:
        return "UTC"


TIMEZONE = _valid_tz(get_secret("TIMEZONE", "UTC") or "UTC")


def current_season_start_year() -> int:
    now = datetime.now(timezone.utc)
    return now.year if now.month >= 7 else now.year - 1
