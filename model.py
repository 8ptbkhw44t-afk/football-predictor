"""نموذج Dixon-Coles مبسّط: بواسون مع قوة هجوم/دفاع، أفضلية الأرض، وتقادم زمني للمباريات.

الفكرة:  log λ_home = μ + home + attack[h] - defense[a]
         log λ_away = μ + attack[a] - defense[h]
المباريات الأحدث تأخذ وزناً أكبر (نصف عمر بالأيام)، ومعامل reg يقلّص تقديرات الفرق
قليلة المباريات نحو المتوسط حتى لا نبالغ بقوة فريق لعب عدداً قليلاً من المباريات.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

from .config import MIN_TRAIN_MATCHES

MAX_GOALS = 10


@dataclass
class Params:
    half_life_days: float = 180.0
    reg: float = 2.0


@dataclass
class FittedModel:
    teams: list
    att: np.ndarray
    dfn: np.ndarray
    mu: float
    home: float
    rho: float
    n_matches: int
    ref_date: pd.Timestamp

    def has_team(self, team: str) -> bool:
        return team in self.teams

    def _i(self, team: str) -> int:
        return self.teams.index(team)

    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        h, a = self._i(home), self._i(away)
        lam = float(np.exp(self.mu + self.home + self.att[h] - self.dfn[a]))
        mu_ = float(np.exp(self.mu + self.att[a] - self.dfn[h]))
        return lam, mu_

    def predict(self, home: str, away: str) -> dict:
        lam, mu_ = self.expected_goals(home, away)
        return market_probabilities(lam, mu_, self.rho)

    def ratings(self) -> pd.DataFrame:
        """مؤشرات القوة (100 = متوسط الدوري). الدفاع الأعلى = أقوى."""
        a, d = np.exp(self.att), np.exp(self.dfn)
        return pd.DataFrame({
            "الفريق": self.teams,
            "الهجوم": np.round(100 * a / a.mean(), 0).astype(int),
            "الدفاع": np.round(100 * d / d.mean(), 0).astype(int),
        })


def fit_model(df: pd.DataFrame, ref_date: pd.Timestamp, params: Params) -> FittedModel | None:
    """يدرّب النموذج على المباريات المنتهية قبل ref_date فقط (لا تسريب للمستقبل)."""
    d = df[(df["status"] == "FINISHED") & df["home_goals"].notna()
           & df["away_goals"].notna() & (df["date"] < ref_date)]
    if len(d) < MIN_TRAIN_MATCHES:
        return None

    teams = sorted(set(d["home"]) | set(d["away"]))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    hi = d["home"].map(idx).to_numpy()
    ai = d["away"].map(idx).to_numpy()
    gh = d["home_goals"].to_numpy(float)
    ga = d["away_goals"].to_numpy(float)
    age_days = (ref_date - d["date"]).dt.total_seconds().to_numpy() / 86400.0
    w = 0.5 ** (age_days / params.half_life_days)
    reg = params.reg

    def fun(theta):
        att, dfn = theta[:n], theta[n:2 * n]
        mu, home = theta[2 * n], theta[2 * n + 1]
        lh = np.exp(mu + home + att[hi] - dfn[ai])
        la = np.exp(mu + att[ai] - dfn[hi])
        loss = np.sum(w * (lh - gh * np.log(lh) + la - ga * np.log(la)))
        loss += reg * (np.sum(att ** 2) + np.sum(dfn ** 2))
        rh, ra = w * (lh - gh), w * (la - ga)
        g_att = np.bincount(hi, rh, n) + np.bincount(ai, ra, n) + 2 * reg * att
        g_dfn = -np.bincount(ai, rh, n) - np.bincount(hi, ra, n) + 2 * reg * dfn
        grad = np.concatenate([g_att, g_dfn, [rh.sum() + ra.sum(), rh.sum()]])
        return loss, grad

    x0 = np.zeros(2 * n + 2)
    x0[2 * n] = np.log(max((gh.mean() + ga.mean()) / 2, 0.1))
    res = minimize(fun, x0, jac=True, method="L-BFGS-B")
    th = res.x
    att, dfn, mu, home = th[:n], th[n:2 * n], th[2 * n], th[2 * n + 1]

    # معامل الارتباط للنتائج المنخفضة (Dixon-Coles) يُقدَّر بعد تثبيت بقية المعاملات
    lh = np.exp(mu + home + att[hi] - dfn[ai])
    la = np.exp(mu + att[ai] - dfn[hi])
    m00 = (gh == 0) & (ga == 0)
    m01 = (gh == 0) & (ga == 1)
    m10 = (gh == 1) & (ga == 0)
    m11 = (gh == 1) & (ga == 1)

    def nll(rho):
        tau = np.ones_like(lh)
        tau[m00] = 1 - lh[m00] * la[m00] * rho
        tau[m01] = 1 + lh[m01] * rho
        tau[m10] = 1 + la[m10] * rho
        tau[m11] = 1 - rho
        return -np.sum(w * np.log(np.clip(tau, 1e-6, None)))

    rho = float(minimize_scalar(nll, bounds=(-0.25, 0.25), method="bounded").x)
    return FittedModel(teams, att, dfn, float(mu), float(home), rho, len(d), ref_date)


def score_matrix(lam: float, mu_: float, rho: float, max_goals: int = MAX_GOALS) -> np.ndarray:
    g = np.arange(max_goals + 1)
    m = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu_))
    m[0, 0] *= max(1 - lam * mu_ * rho, 1e-6)
    m[0, 1] *= max(1 + lam * rho, 1e-6)
    m[1, 0] *= max(1 + mu_ * rho, 1e-6)
    m[1, 1] *= max(1 - rho, 1e-6)
    return m / m.sum()


def market_probabilities(lam: float, mu_: float, rho: float) -> dict:
    m = score_matrix(lam, mu_, rho)
    g = np.arange(m.shape[0])
    totals = np.add.outer(g, g)
    p_home = float(np.tril(m, -1).sum())
    p_draw = float(np.trace(m))
    p_away = float(np.triu(m, 1).sum())

    order = np.dstack(np.unravel_index(np.argsort(-m, axis=None), m.shape))[0][:8]
    top = [(f"{i}-{j}", float(m[i, j])) for i, j in order]

    return {
        "lam_home": lam, "lam_away": mu_,
        "p_home": p_home, "p_draw": p_draw, "p_away": p_away,
        "p_1x": p_home + p_draw, "p_x2": p_draw + p_away, "p_12": p_home + p_away,
        "p_o15": float(m[totals > 1.5].sum()),
        "p_o25": float(m[totals > 2.5].sum()),
        "p_o35": float(m[totals > 3.5].sum()),
        "p_btts": float(m[1:, 1:].sum()),
        "top_scores": top,
    }


def fair_odds(p: float) -> float | None:
    return round(1.0 / p, 2) if p and p > 0 else None
