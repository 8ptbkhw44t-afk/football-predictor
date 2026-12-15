"""قياس جودة التوقعات، اختبار رجعي (Walk-forward)، وضبط معاملات النموذج."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .model import FittedModel, Params, fit_model

EPS = 1e-12


def outcome_index(hg: int, ag: int) -> int:
    return 0 if hg > ag else (1 if hg == ag else 2)


def _bin_logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def score_predictions(df: pd.DataFrame, baseline: tuple[float, float, float] | None = None) -> dict:
    """df يحتوي p_home,p_draw,p_away,p_o25,p_btts,actual_home,actual_away."""
    if df.empty:
        return {"n": 0}
    P = df[["p_home", "p_draw", "p_away"]].to_numpy(float)
    P = P / P.sum(axis=1, keepdims=True)
    hg, ag = df["actual_home"].to_numpy(int), df["actual_away"].to_numpy(int)
    y = np.array([outcome_index(a, b) for a, b in zip(hg, ag)])
    O = np.eye(3)[y]
    ou = ((hg + ag) > 2.5).astype(float)
    bt = ((hg > 0) & (ag > 0)).astype(float)

    ll = float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], EPS, 1))))
    brier = float(np.mean(np.sum((P - O) ** 2, axis=1)))
    cp, co = np.cumsum(P, axis=1)[:, :2], np.cumsum(O, axis=1)[:, :2]
    rps = float(np.mean(np.sum((cp - co) ** 2, axis=1) / 2))
    out = {
        "n": int(len(df)),
        "accuracy": float(np.mean(P.argmax(axis=1) == y)),
        "logloss_1x2": ll,
        "brier_1x2": brier,
        "rps": rps,
        "logloss_ou25": _bin_logloss(df["p_o25"].to_numpy(float), ou),
        "logloss_btts": _bin_logloss(df["p_btts"].to_numpy(float), bt),
        "avg_pred_goals": float((df["lam_home"] + df["lam_away"]).mean()) if "lam_home" in df else None,
        "avg_actual_goals": float((hg + ag).mean()),
        "pred_home": float(P[:, 0].mean()), "actual_home": float((y == 0).mean()),
        "pred_draw": float(P[:, 1].mean()), "actual_draw": float((y == 1).mean()),
        "pred_away": float(P[:, 2].mean()), "actual_away": float((y == 2).mean()),
        "pred_o25": float(df["p_o25"].mean()), "actual_o25": float(ou.mean()),
        "pred_btts": float(df["p_btts"].mean()), "actual_btts": float(bt.mean()),
    }
    if baseline:
        b = np.array(baseline) / sum(baseline)
        out["baseline_logloss_1x2"] = float(-np.mean(np.log(b[y])))
    out["objective"] = (out["logloss_1x2"] + out["logloss_ou25"] + out["logloss_btts"]) / 3
    return out


def baseline_frequencies(matches: pd.DataFrame) -> tuple[float, float, float] | None:
    f = matches[(matches["status"] == "FINISHED") & matches["home_goals"].notna()]
    if len(f) < 30:
        return None
    y = [outcome_index(int(a), int(b)) for a, b in zip(f["home_goals"], f["away_goals"])]
    c = np.bincount(y, minlength=3) / len(y)
    return float(c[0]), float(c[1]), float(c[2])


def backtest(matches: pd.DataFrame, params: Params, n_test: int = 80,
             cache: dict | None = None) -> pd.DataFrame:
    """لكل يوم مباريات: يدرّب النموذج بمباريات ما قبل اليوم فقط ثم يتوقع مباريات ذلك اليوم."""
    fin = matches[(matches["status"] == "FINISHED") & matches["home_goals"].notna()]
    fin = fin.sort_values("date")
    test = fin.tail(n_test)
    rows = []
    for day, grp in test.groupby(test["date"].dt.floor("D")):
        model: FittedModel | None = fit_model(fin, day, params)
        if model is None:
            continue
        for r in grp.itertuples():
            if not (model.has_team(r.home) and model.has_team(r.away)):
                continue
            p = model.predict(r.home, r.away)
            rows.append({
                "date": r.date, "home": r.home, "away": r.away,
                "lam_home": p["lam_home"], "lam_away": p["lam_away"],
                "p_home": p["p_home"], "p_draw": p["p_draw"], "p_away": p["p_away"],
                "p_o25": p["p_o25"], "p_btts": p["p_btts"],
                "actual_home": int(r.home_goals), "actual_away": int(r.away_goals),
            })
    return pd.DataFrame(rows)


def tune(matches: pd.DataFrame, n_test: int = 80, progress=None,
         half_lives=(90.0, 180.0, 365.0), regs=(0.5, 2.0, 6.0)) -> pd.DataFrame:
    """بحث شبكي: يجرّب مجموعات معاملات ويرتّبها حسب متوسط Log Loss للأسواق الثلاثة."""
    base = baseline_frequencies(matches)
    combos = list(itertools.product(half_lives, regs))
    results = []
    for k, (hl, rg) in enumerate(combos):
        bt = backtest(matches, Params(hl, rg), n_test)
        s = score_predictions(bt, base)
        if s.get("n", 0) > 0:
            results.append({
                "half_life_days": hl, "reg": rg, "n": s["n"],
                "logloss_1x2": s["logloss_1x2"], "logloss_ou25": s["logloss_ou25"],
                "logloss_btts": s["logloss_btts"], "rps": s["rps"],
                "objective": s["objective"],
            })
        if progress:
            progress((k + 1) / len(combos))
    return pd.DataFrame(results).sort_values("objective").reset_index(drop=True)
