"""إحصاءات الفرق والترتيب من المباريات المخزّنة."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _finished(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["status"] == "FINISHED") & df["home_goals"].notna()].copy()


def standings(df: pd.DataFrame) -> pd.DataFrame:
    """جدول الترتيب لأحدث موسم موجود في البيانات + مؤشرات الهجوم والدفاع."""
    f = _finished(df)
    if f.empty:
        return pd.DataFrame()
    f = f[f["season"] == f["season"].max()]
    h = pd.DataFrame({"team": f["home"], "gf": f["home_goals"], "ga": f["away_goals"]})
    a = pd.DataFrame({"team": f["away"], "gf": f["away_goals"], "ga": f["home_goals"]})
    g = pd.concat([h, a], ignore_index=True)
    g["w"] = (g["gf"] > g["ga"]).astype(int)
    g["d"] = (g["gf"] == g["ga"]).astype(int)
    g["l"] = (g["gf"] < g["ga"]).astype(int)
    t = g.groupby("team").agg(P=("gf", "size"), W=("w", "sum"), D=("d", "sum"), L=("l", "sum"),
                              GF=("gf", "sum"), GA=("ga", "sum")).reset_index()
    t["GD"] = t["GF"] - t["GA"]
    t["Pts"] = 3 * t["W"] + t["D"]
    league_gf = t["GF"].sum() / t["P"].sum()
    t["هجوم"] = (100 * (t["GF"] / t["P"]) / league_gf).round(0).astype(int)
    t["دفاع"] = (100 * league_gf / (t["GA"].clip(lower=0.5) / t["P"])).round(0).astype(int)
    t = t.sort_values(["Pts", "GD", "GF"], ascending=False).reset_index(drop=True)
    t.insert(0, "#", np.arange(1, len(t) + 1))
    return t.rename(columns={"team": "الفريق", "P": "لعب", "W": "فاز", "D": "تعادل", "L": "خسر",
                             "GF": "له", "GA": "عليه", "GD": "فارق", "Pts": "نقاط"})


def team_matches(df: pd.DataFrame, team: str, n: int = 10) -> pd.DataFrame:
    f = _finished(df)
    f = f[(f["home"] == team) | (f["away"] == team)].sort_values("date").tail(n)
    rows = []
    for r in f.itertuples():
        is_home = r.home == team
        gf, ga = (r.home_goals, r.away_goals) if is_home else (r.away_goals, r.home_goals)
        rows.append({
            "date": r.date, "venue": "H" if is_home else "A",
            "opponent": r.away if is_home else r.home,
            "gf": int(gf), "ga": int(ga),
            "res": "W" if gf > ga else ("D" if gf == ga else "L"),
        })
    return pd.DataFrame(rows)


def form_summary(tm: pd.DataFrame) -> dict:
    if tm.empty:
        return {}
    n = len(tm)
    pts = 3 * (tm["res"] == "W").sum() + (tm["res"] == "D").sum()
    tot = tm["gf"] + tm["ga"]
    return {
        "n": n,
        "W": int((tm["res"] == "W").sum()), "D": int((tm["res"] == "D").sum()),
        "L": int((tm["res"] == "L").sum()),
        "ppg": pts / n,
        "gf": tm["gf"].mean(), "ga": tm["ga"].mean(),
        "clean": float((tm["ga"] == 0).mean()),
        "failed": float((tm["gf"] == 0).mean()),
        "btts": float(((tm["gf"] > 0) & (tm["ga"] > 0)).mean()),
        "o25": float((tot > 2.5).mean()),
        "o15": float((tot > 1.5).mean()),
    }
