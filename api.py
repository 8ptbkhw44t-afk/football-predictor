"""جلب البيانات من football-data.org (الخطة المجانية: 10 طلبات في الدقيقة)."""
from __future__ import annotations

import time

import pandas as pd
import requests

BASE_URL = "https://api.football-data.org/v4"


class FootballAPIError(Exception):
    pass


def _get(path: str, token: str, params: dict | None = None, retries: int = 2) -> dict:
    headers = {"X-Auth-Token": token}
    for attempt in range(retries + 1):
        try:
            r = requests.get(f"{BASE_URL}{path}", headers=headers, params=params, timeout=30)
        except requests.RequestException as e:
            raise FootballAPIError(f"تعذر الاتصال بالخادم: {e}") from e
        if r.status_code == 429 and attempt < retries:
            wait = r.headers.get("Retry-After", "")
            time.sleep(int(wait) if wait.isdigit() else 62)
            continue
        if r.status_code == 429:
            raise FootballAPIError("تجاوزت حد الطلبات المسموح (10 في الدقيقة). حاول بعد دقيقة.")
        if r.status_code in (401, 403):
            msg = ""
            try:
                msg = r.json().get("message", "")
            except Exception:
                pass
            raise FootballAPIError(
                "غير مسموح بهذا الطلب (مفتاح خاطئ أو موسم/دوري خارج الخطة المجانية). " + msg
            )
        if r.status_code == 404:
            raise FootballAPIError("الدوري أو الموسم غير موجود.")
        if not r.ok:
            raise FootballAPIError(f"خطأ من الخادم ({r.status_code}).")
        return r.json()
    raise FootballAPIError("فشل الطلب.")


def fetch_competition_matches(code: str, season: int, token: str) -> pd.DataFrame:
    """كل مباريات دوري في موسم واحد (المنتهية والقادمة) بطلب واحد."""
    data = _get(f"/competitions/{code}/matches", token, {"season": season})
    rows = []
    for m in data.get("matches", []):
        status = m.get("status", "")
        ft = (m.get("score") or {}).get("fullTime") or {}
        hg, ag = ft.get("home"), ft.get("away")
        finished = status == "FINISHED" and hg is not None and ag is not None
        ht, at = m.get("homeTeam") or {}, m.get("awayTeam") or {}
        home = ht.get("shortName") or ht.get("name")
        away = at.get("shortName") or at.get("name")
        if not home or not away or not m.get("utcDate"):
            continue  # مباراة لم تُحدَّد أطرافها بعد
        rows.append({
            "uid": f"fd:{m['id']}",
            "competition": code,
            "season": season,
            "utc_date": m["utcDate"],
            "matchday": m.get("matchday"),
            "status": "FINISHED" if finished else status,
            "home": home,
            "away": away,
            "home_goals": hg if finished else None,
            "away_goals": ag if finished else None,
            "source": "football-data.org",
        })
    return pd.DataFrame(rows)
