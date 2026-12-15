"""عناصر الواجهة: تنسيق RTL مناسب للجوال (iPhone) ومكونات HTML صغيرة."""
from __future__ import annotations

import html

import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;800&display=swap');
:root{--bg:#0F1A15;--surface:#17261F;--line:#27392F;--mint:#3DDC97;--chalk:#E9F1EC;
      --muted:#8FA89B;--amber:#F2B84B;--red:#FF7A7A;}
html, body, .stApp, [class*="css"]{font-family:'Cairo',-apple-system,'Segoe UI',sans-serif;}
.stApp{direction:rtl;}
.block-container{padding:1rem .8rem calc(4rem + env(safe-area-inset-bottom));max-width:720px;}
h1,h2,h3,h4,h5{font-weight:800;letter-spacing:0;}
input, textarea, select, [data-baseweb="select"] *{font-size:16px !important;}
input[type=number]{direction:ltr;text-align:right;}
.stButton>button, .stDownloadButton>button{min-height:48px;width:100%;border-radius:12px;font-weight:600;}
div[data-baseweb="tab-list"]{overflow-x:auto;gap:2px;scrollbar-width:none;}
div[data-baseweb="tab-list"]::-webkit-scrollbar{display:none;}
button[data-baseweb="tab"]{padding:.6rem .8rem;white-space:nowrap;font-weight:600;}
[data-testid="stDataFrame"]{direction:ltr;}

.mh{background:var(--surface);border:1px solid var(--line);border-radius:16px;padding:14px 12px;margin:.4rem 0 1rem;}
.mh-teams{display:flex;align-items:center;justify-content:space-between;gap:8px;}
.mh-team{flex:1;text-align:center;font-weight:800;font-size:1.05rem;line-height:1.3;}
.mh-team small{display:block;color:var(--muted);font-weight:400;font-size:.75rem;}
.mh-vs{color:var(--muted);font-weight:600;}
.mh-xg{display:flex;justify-content:space-between;margin-top:10px;padding-top:10px;border-top:1px solid var(--line);
       color:var(--muted);font-size:.85rem;}
.mh-xg b{color:var(--chalk);font-size:1.1rem;}

.pb{margin:.55rem 0;}
.pb-top{display:flex;align-items:baseline;gap:8px;font-size:.95rem;}
.pb-l{flex:1;}
.pb-v{font-weight:800;font-size:1.05rem;min-width:3.6em;text-align:left;direction:ltr;}
.odds{color:var(--muted);font-size:.78rem;}
.pb-track{height:8px;background:var(--line);border-radius:6px;margin-top:4px;overflow:hidden;}
.pb-fill{height:100%;background:#4E7A66;border-radius:6px;}
.pb.strong .pb-fill{background:var(--mint);}
.pb.strong .pb-v{color:var(--mint);}

.chips{display:flex;flex-wrap:wrap;gap:8px;}
.chip{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:8px 12px;text-align:center;min-width:30%;flex:1;}
.chip b{display:block;font-size:1.15rem;direction:ltr;}
.chip span{color:var(--muted);font-size:.78rem;}

.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:.5rem 0;}
.kpi{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:8px 6px;text-align:center;}
.kpi b{display:block;font-size:1.1rem;}
.kpi span{color:var(--muted);font-size:.75rem;}

.form{display:flex;gap:5px;flex-wrap:wrap;margin:.3rem 0;}
.fb{width:28px;height:28px;border-radius:8px;display:inline-flex;align-items:center;justify-content:center;
    font-weight:800;font-size:.85rem;color:#0F1A15;}
.fb.W{background:var(--mint);} .fb.D{background:var(--amber);} .fb.L{background:var(--red);}
.note{color:var(--muted);font-size:.8rem;line-height:1.6;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def prob_bars(items: list[tuple[str, float, float | None]]) -> str:
    """items = [(label, prob, fair_odds)]؛ الأعلى احتمالاً يُبرز بلون مختلف."""
    best = max(p for _, p, _ in items)
    out = []
    for label, p, odds in items:
        cls = "pb strong" if p == best else "pb"
        o = f'<span class="odds">أودز عادل {odds:.2f}</span>' if odds else ""
        out.append(
            f'<div class="{cls}"><div class="pb-top"><span class="pb-l">{esc(label)}</span>{o}'
            f'<span class="pb-v">{p * 100:.1f}%</span></div>'
            f'<div class="pb-track"><div class="pb-fill" style="width:{p * 100:.1f}%"></div></div></div>'
        )
    return "".join(out)


def match_header(home: str, away: str, sub_home: str, sub_away: str, lam: float, mu: float) -> str:
    return (
        '<div class="mh"><div class="mh-teams">'
        f'<div class="mh-team">{esc(home)}<small>{esc(sub_home)}</small></div>'
        '<div class="mh-vs">ضد</div>'
        f'<div class="mh-team">{esc(away)}<small>{esc(sub_away)}</small></div></div>'
        f'<div class="mh-xg"><span>أهداف متوقعة <b>{lam:.2f}</b></span>'
        f'<span>أهداف متوقعة <b>{mu:.2f}</b></span></div></div>'
    )


def chips(items: list[tuple[str, str, str]]) -> str:
    """items = [(القيمة الكبيرة, نص صغير, نص صغير ثانٍ)]"""
    return '<div class="chips">' + "".join(
        f'<div class="chip"><b>{esc(a)}</b><span>{esc(b)}</span><br><span>{esc(c)}</span></div>'
        for a, b, c in items) + "</div>"


def kpis(items: list[tuple[str, str]]) -> str:
    return '<div class="kpis">' + "".join(
        f'<div class="kpi"><b>{esc(v)}</b><span>{esc(k)}</span></div>' for k, v in items) + "</div>"


def form_badges(results: list[str]) -> str:
    ar = {"W": "ف", "D": "ت", "L": "خ"}
    return '<div class="form">' + "".join(
        f'<span class="fb {r}">{ar[r]}</span>' for r in results) + "</div>"
