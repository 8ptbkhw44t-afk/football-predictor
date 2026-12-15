"""طبقة قاعدة البيانات (SQLite)."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

import pandas as pd

from .config import DB_PATH, DEFAULT_PARAMS

SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (
    uid TEXT PRIMARY KEY,
    competition TEXT NOT NULL,
    season INTEGER,
    utc_date TEXT NOT NULL,
    matchday INTEGER,
    status TEXT NOT NULL,
    home TEXT NOT NULL,
    away TEXT NOT NULL,
    home_goals INTEGER,
    away_goals INTEGER,
    source TEXT
);
CREATE INDEX IF NOT EXISTS idx_matches_comp ON matches(competition, utc_date);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    competition TEXT NOT NULL,
    home TEXT NOT NULL,
    away TEXT NOT NULL,
    kickoff TEXT NOT NULL,
    kickoff_date TEXT NOT NULL,
    created_at TEXT NOT NULL,
    model_version TEXT,
    params_json TEXT,
    lam_home REAL, lam_away REAL,
    p_home REAL, p_draw REAL, p_away REAL,
    p_o15 REAL, p_o25 REAL, p_o35 REAL,
    p_btts REAL,
    top_score TEXT,
    resolved INTEGER DEFAULT 0,
    actual_home INTEGER,
    actual_away INTEGER,
    UNIQUE(competition, home, away, kickoff_date)
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""


@contextmanager
def conn():
    c = sqlite3.connect(DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init_db() -> None:
    with conn() as c:
        c.executescript(SCHEMA)


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- المباريات
def upsert_matches(df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    cols = ["uid", "competition", "season", "utc_date", "matchday", "status",
            "home", "away", "home_goals", "away_goals", "source"]
    int_cols = {"season", "matchday", "home_goals", "away_goals"}
    rows = []
    for rec in df[cols].to_dict("records"):
        row = []
        for k in cols:
            v = rec[k]
            if v is None or (not isinstance(v, str) and pd.isna(v)):
                row.append(None)
            else:
                row.append(int(v) if k in int_cols else str(v) if k != "uid" else v)
        rows.append(tuple(row))
    with conn() as c:
        c.executemany(
            """INSERT INTO matches (uid, competition, season, utc_date, matchday, status,
                                    home, away, home_goals, away_goals, source)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(uid) DO UPDATE SET
                 utc_date=excluded.utc_date, matchday=excluded.matchday,
                 status=excluded.status, home_goals=excluded.home_goals,
                 away_goals=excluded.away_goals""",
            rows,
        )
    return len(rows)


def load_matches(competition: str | None = None) -> pd.DataFrame:
    q = "SELECT * FROM matches"
    args: tuple = ()
    if competition:
        q += " WHERE competition=?"
        args = (competition,)
    with conn() as c:
        df = pd.read_sql_query(q, c, params=args)
    if df.empty:
        df["date"] = pd.Series(dtype="datetime64[ns, UTC]")
        return df
    df["date"] = pd.to_datetime(df["utc_date"], utc=True)
    return df.sort_values("date").reset_index(drop=True)


def data_version(competition: str) -> tuple:
    """بصمة بسيطة تتغير عند تغيّر البيانات (لتجديد الكاش)."""
    with conn() as c:
        r = c.execute(
            """SELECT COUNT(*) n, COALESCE(MAX(utc_date),'') d FROM matches
               WHERE competition=? AND status='FINISHED' AND home_goals IS NOT NULL""",
            (competition,),
        ).fetchone()
    return (r["n"], r["d"])


def counts() -> dict:
    with conn() as c:
        m = c.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
        f = c.execute("SELECT COUNT(*) FROM matches WHERE status='FINISHED'").fetchone()[0]
        p = c.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        r = c.execute("SELECT COUNT(*) FROM predictions WHERE resolved=1").fetchone()[0]
    return {"matches": m, "finished": f, "predictions": p, "resolved": r}


# --------------------------------------------------------------- التوقعات
def save_prediction(p: dict) -> tuple[bool, str]:
    """يحفظ توقعاً. لا يسمح بالكتابة فوق توقع تم تقييمه."""
    with conn() as c:
        old = c.execute(
            """SELECT id, resolved FROM predictions
               WHERE competition=? AND home=? AND away=? AND kickoff_date=?""",
            (p["competition"], p["home"], p["away"], p["kickoff_date"]),
        ).fetchone()
        if old and old["resolved"]:
            return False, "هذا التوقع محسوم بالفعل ولا يمكن تعديله."
        if old:
            c.execute("DELETE FROM predictions WHERE id=?", (old["id"],))
        keys = ["competition", "home", "away", "kickoff", "kickoff_date", "created_at",
                "model_version", "params_json", "lam_home", "lam_away", "p_home", "p_draw",
                "p_away", "p_o15", "p_o25", "p_o35", "p_btts", "top_score"]
        c.execute(
            f"INSERT INTO predictions ({','.join(keys)}) VALUES ({','.join('?' * len(keys))})",
            [p[k] for k in keys],
        )
    return True, "تم تحديث التوقع." if old else "تم حفظ التوقع."


def load_predictions() -> pd.DataFrame:
    with conn() as c:
        df = pd.read_sql_query("SELECT * FROM predictions ORDER BY kickoff DESC", c)
    return df


def resolve_predictions() -> int:
    """يربط التوقعات غير المحسومة بالنتائج الحقيقية المتوفرة في جدول المباريات."""
    n = 0
    with conn() as c:
        pending = c.execute(
            "SELECT id, competition, home, away, kickoff_date FROM predictions WHERE resolved=0"
        ).fetchall()
        for r in pending:
            m = c.execute(
                """SELECT home_goals, away_goals FROM matches
                   WHERE competition=? AND home=? AND away=? AND status='FINISHED'
                     AND home_goals IS NOT NULL
                     AND substr(utc_date,1,10) BETWEEN date(?, '-1 day') AND date(?, '+2 day')
                   ORDER BY utc_date LIMIT 1""",
                (r["competition"], r["home"], r["away"], r["kickoff_date"], r["kickoff_date"]),
            ).fetchone()
            if m:
                c.execute(
                    "UPDATE predictions SET resolved=1, actual_home=?, actual_away=? WHERE id=?",
                    (m["home_goals"], m["away_goals"], r["id"]),
                )
                n += 1
    return n


# ---------------------------------------------------------------- الإعدادات
def get_setting(key: str, default=None):
    with conn() as c:
        r = c.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return json.loads(r["value"]) if r else default


def set_setting(key: str, value) -> None:
    with conn() as c:
        c.execute(
            "INSERT INTO settings(key,value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, json.dumps(value)),
        )


def get_params(competition: str) -> dict:
    p = dict(DEFAULT_PARAMS)
    p.update(get_setting(f"params:{competition}", {}) or {})
    return p


# ------------------------------------------------------------ نسخ احتياطي
def export_db_bytes() -> bytes:
    return DB_PATH.read_bytes() if DB_PATH.exists() else b""


def restore_db_bytes(data: bytes) -> None:
    if not data.startswith(b"SQLite format 3"):
        raise ValueError("الملف ليس قاعدة SQLite صالحة.")
    DB_PATH.write_bytes(data)
    init_db()
