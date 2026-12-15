"""استيراد ملفات CSV المجانية من football-data.co.uk (بيانات حقيقية، بدون مفتاح API)."""
from __future__ import annotations

import pandas as pd

REQUIRED = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]


def parse_football_data_csv(file, competition: str) -> pd.DataFrame:
    raw = pd.read_csv(file, encoding_errors="replace")
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError("أعمدة ناقصة في الملف: " + ", ".join(missing))
    raw = raw.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
    time_col = raw["Time"].fillna("12:00") if "Time" in raw.columns else "12:00"
    dt = pd.to_datetime(raw["Date"].astype(str) + " " + time_col.astype(str),
                        dayfirst=True, errors="coerce")
    raw = raw.assign(_dt=dt).dropna(subset=["_dt"])
    out = pd.DataFrame({
        "competition": competition,
        "utc_date": raw["_dt"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "FINISHED",
        "home": raw["HomeTeam"].astype(str).str.strip(),
        "away": raw["AwayTeam"].astype(str).str.strip(),
        "home_goals": raw["FTHG"].astype(int),
        "away_goals": raw["FTAG"].astype(int),
        "matchday": None,
        "source": "football-data.co.uk",
    })
    out["season"] = raw["_dt"].apply(lambda d: d.year if d.month >= 7 else d.year - 1).values
    out["uid"] = ("csv:" + competition + ":" + out["utc_date"].str[:10] + ":"
                  + out["home"] + ":" + out["away"])
    return out.drop_duplicates("uid").reset_index(drop=True)
