"""محلل مباريات كرة القدم — الواجهة الرئيسية (Streamlit)."""
from __future__ import annotations

import json
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

st.set_page_config(page_title="محلل المباريات", page_icon="⚽", layout="centered",
                   initial_sidebar_state="collapsed")

from fp import db, ui  # noqa: E402
from fp.api import FootballAPIError, fetch_competition_matches  # noqa: E402
from fp.config import (COMPETITIONS, MODEL_VERSION, TIMEZONE, current_season_start_year,  # noqa: E402
                       get_secret)
from fp.evaluation import (backtest, baseline_frequencies, score_predictions, tune)  # noqa: E402
from fp.importer import parse_football_data_csv  # noqa: E402
from fp.model import Params, fair_odds, fit_model  # noqa: E402
from fp.stats import form_summary, standings, team_matches  # noqa: E402

db.init_db()
ui.inject_css()
if "resolved_once" not in st.session_state:
    db.resolve_predictions()
    st.session_state["resolved_once"] = True


# ----------------------------------------------------------------- أدوات
def local_str(ts: pd.Timestamp, fmt: str = "%d/%m %H:%M") -> str:
    return ts.tz_convert(TIMEZONE).strftime(fmt)


@st.cache_data(show_spinner="جاري تدريب النموذج...", ttl=3600)
def cached_model(comp: str, half_life: float, reg: float, version: tuple):
    df = db.load_matches(comp)
    return fit_model(df, pd.Timestamp.now(tz="UTC"), Params(half_life, reg))


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


# ------------------------------------------------------------ الترويسة
st.markdown("## ⚽ محلل المباريات")
comp = st.selectbox("الدوري", list(COMPETITIONS), format_func=lambda c: COMPETITIONS[c],
                    label_visibility="collapsed")
params_d = db.get_params(comp)
matches = db.load_matches(comp)
model = cached_model(comp, params_d["half_life_days"], params_d["reg"], db.data_version(comp))

tab_pred, tab_table, tab_team, tab_eval, tab_data = st.tabs(
    ["🎯 التوقعات", "📊 الترتيب", "🔍 الفريق", "📈 التقييم", "⚙️ البيانات"])


# ================================================================ التوقعات
def form_block(team: str) -> None:
    tm = team_matches(matches, team, 10)
    fs = form_summary(tm)
    if not fs:
        st.caption(f"لا توجد مباريات مخزّنة لـ {team}.")
        return
    st.markdown(f"**{ui.esc(team)}** — آخر {fs['n']} مباريات", unsafe_allow_html=True)
    st.markdown(ui.form_badges(list(tm["res"])[::-1]), unsafe_allow_html=True)
    st.markdown(ui.kpis([
        ("نقاط/مباراة", f"{fs['ppg']:.2f}"), ("أهداف له", f"{fs['gf']:.2f}"),
        ("أهداف عليه", f"{fs['ga']:.2f}"), ("BTTS", pct(fs["btts"])),
        ("أكثر من 2.5", pct(fs["o25"])), ("نظافة الشباك", pct(fs["clean"])),
    ]), unsafe_allow_html=True)


with tab_pred:
    if model is None:
        st.info("لا توجد بيانات كافية لهذا الدوري بعد (يلزم 60 مباراة منتهية على الأقل). "
                "افتح تبويب ⚙️ البيانات لجلب المباريات من الـ API أو استيراد ملف CSV.")
    else:
        mode = st.radio("نوع المباراة", ["مباراة قادمة", "مباراة يدوية"], horizontal=True)
        home = away = None
        kickoff = None
        if mode == "مباراة قادمة":
            now = pd.Timestamp.now(tz="UTC")
            up = matches[matches["status"].isin(["SCHEDULED", "TIMED"]) & (matches["date"] > now)]
            up = up.sort_values("date").head(40)
            if up.empty:
                st.info("لا توجد مباريات قادمة مخزّنة. اجلب البيانات من الـ API أو استخدم «مباراة يدوية».")
            else:
                i = st.selectbox(
                    "المباراة", list(up.index),
                    format_func=lambda k: f"{up.at[k, 'home']} × {up.at[k, 'away']} — {local_str(up.at[k, 'date'])}")
                home, away, kickoff = up.at[i, "home"], up.at[i, "away"], up.at[i, "date"]
        else:
            c1, c2 = st.columns(2)
            home = c1.selectbox("المضيف", model.teams, index=0)
            away = c2.selectbox("الضيف", model.teams, index=min(1, len(model.teams) - 1))
            c3, c4 = st.columns(2)
            d = c3.date_input("التاريخ")
            t = c4.time_input("الوقت", value=datetime.strptime("20:00", "%H:%M").time())
            kickoff = pd.Timestamp(datetime.combine(d, t, tzinfo=ZoneInfo(TIMEZONE))).tz_convert("UTC")

        if home and away:
            if home == away:
                st.warning("اختر فريقين مختلفين.")
            elif not (model.has_team(home) and model.has_team(away)):
                missing = [t for t in (home, away) if not model.has_team(t)]
                st.warning("لا توجد بيانات كافية عن: " + "، ".join(missing)
                           + ". (فريق صاعد أو اختلاف في كتابة الاسم بين مصادر البيانات).")
            else:
                p = model.predict(home, away)
                st.markdown(ui.match_header(home, away, "المضيف", "الضيف",
                                            p["lam_home"], p["lam_away"]), unsafe_allow_html=True)

                st.markdown("##### الفوز / التعادل / الخسارة")
                st.markdown(ui.prob_bars([
                    (f"فوز {home}", p["p_home"], fair_odds(p["p_home"])),
                    ("تعادل", p["p_draw"], fair_odds(p["p_draw"])),
                    (f"فوز {away}", p["p_away"], fair_odds(p["p_away"])),
                ]), unsafe_allow_html=True)
                st.markdown(ui.chips([
                    ("1X", "المضيف أو تعادل", f"{fair_odds(p['p_1x'])} · {pct(p['p_1x'])}"),
                    ("12", "بدون تعادل", f"{fair_odds(p['p_12'])} · {pct(p['p_12'])}"),
                    ("X2", "الضيف أو تعادل", f"{fair_odds(p['p_x2'])} · {pct(p['p_x2'])}"),
                ]), unsafe_allow_html=True)

                st.markdown("##### مجموع الأهداف")
                for line, key in (("1.5", "p_o15"), ("2.5", "p_o25"), ("3.5", "p_o35")):
                    st.markdown(ui.prob_bars([
                        (f"أكثر من {line}", p[key], fair_odds(p[key])),
                        (f"أقل من {line}", 1 - p[key], fair_odds(1 - p[key])),
                    ]), unsafe_allow_html=True)

                st.markdown("##### تسجيل الفريقين (BTTS)")
                st.markdown(ui.prob_bars([
                    ("نعم", p["p_btts"], fair_odds(p["p_btts"])),
                    ("لا", 1 - p["p_btts"], fair_odds(1 - p["p_btts"])),
                ]), unsafe_allow_html=True)

                st.markdown("##### النتائج الدقيقة الأكثر احتمالاً")
                st.markdown(ui.chips([(s, f"{pr * 100:.1f}%", f"أودز عادل {fair_odds(pr)}")
                                      for s, pr in p["top_scores"][:6]]), unsafe_allow_html=True)
                st.caption(f"الصيغة: ({home} - {away}).  "
                           f"النموذج: Dixon-Coles، نصف عمر {params_d['half_life_days']:.0f} يوماً، "
                           f"تقليص {params_d['reg']}، مدرَّب على {model.n_matches} مباراة.")

                with st.expander("قارن مع أودز شركة مراهنات (اختياري)"):
                    st.caption("القيمة = احتمال النموذج × الأودز − 1. هي مقارنة إحصائية فقط وليست توصية.")
                    o1, o2, o3 = st.columns(3)
                    odds_in = [o1.number_input("فوز المضيف", 0.0, 100.0, 0.0, 0.05, key="o1"),
                               o2.number_input("تعادل", 0.0, 100.0, 0.0, 0.05, key="o2"),
                               o3.number_input("فوز الضيف", 0.0, 100.0, 0.0, 0.05, key="o3")]
                    for name, pr, od in zip(["فوز المضيف", "تعادل", "فوز الضيف"],
                                            [p["p_home"], p["p_draw"], p["p_away"]], odds_in):
                        if od > 1:
                            st.write(f"{name}: احتمال السوق الضمني {100 / od:.1f}% — "
                                     f"احتمال النموذج {pr * 100:.1f}% — القيمة {pr * od - 1:+.1%}")

                with st.expander("آخر 10 مباريات للفريقين", expanded=True):
                    form_block(home)
                    st.divider()
                    form_block(away)

                can_save = kickoff is not None and kickoff > pd.Timestamp.now(tz="UTC")
                if st.button("💾 حفظ هذا التوقع", disabled=not can_save):
                    rec = {
                        "competition": comp, "home": home, "away": away,
                        "kickoff": kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "kickoff_date": kickoff.strftime("%Y-%m-%d"),
                        "created_at": db.now_iso(), "model_version": MODEL_VERSION,
                        "params_json": json.dumps(params_d),
                        "top_score": p["top_scores"][0][0],
                        **{k: p[k] for k in ["lam_home", "lam_away", "p_home", "p_draw", "p_away",
                                             "p_o15", "p_o25", "p_o35", "p_btts"]},
                    }
                    ok, msg = db.save_prediction(rec)
                    (st.success if ok else st.warning)(msg)
                if not can_save:
                    st.caption("لا يمكن حفظ توقع لمباراة بدأت — حتى يبقى التقييم نزيهاً.")


# ================================================================== الترتيب
with tab_table:
    tbl = standings(matches)
    if tbl.empty:
        st.info("لا توجد مباريات منتهية لهذا الدوري. اجلب البيانات من تبويب ⚙️ البيانات.")
    else:
        if model is not None:
            r = model.ratings().rename(columns={"الهجوم": "هجوم النموذج", "الدفاع": "دفاع النموذج"})
            tbl = tbl.merge(r, on="الفريق", how="left")
        st.dataframe(tbl, hide_index=True, use_container_width=True, height=min(740, 40 + 35 * len(tbl)))
        st.markdown(
            '<div class="note">هجوم/دفاع = أداء الموسم الحالي مقارنةً بمتوسط الدوري (100 = المتوسط، '
            'الدفاع الأعلى أفضل). أما «النموذج» فهي تقديرات Dixon-Coles بعد وزن المباريات الأحدث '
            'وتعديل قوة الخصوم، وهي ما يستخدمه التوقع فعلاً.</div>', unsafe_allow_html=True)


# =================================================================== الفريق
with tab_team:
    fin = matches[(matches["status"] == "FINISHED") & matches["home_goals"].notna()]
    team_list = sorted(set(fin["home"]) | set(fin["away"]))
    if not team_list:
        st.info("لا توجد بيانات بعد.")
    else:
        team = st.selectbox("الفريق", team_list)
        tm = team_matches(matches, team, 10)
        fs = form_summary(tm)
        st.markdown(ui.form_badges(list(tm["res"])[::-1]), unsafe_allow_html=True)
        st.markdown(ui.kpis([
            ("فوز/تعادل/خسارة", f"{fs['W']}-{fs['D']}-{fs['L']}"), ("نقاط/مباراة", f"{fs['ppg']:.2f}"),
            ("أهداف له", f"{fs['gf']:.2f}"), ("أهداف عليه", f"{fs['ga']:.2f}"),
            ("نظافة الشباك", pct(fs["clean"])), ("لم يسجل", pct(fs["failed"])),
            ("BTTS", pct(fs["btts"])), ("أكثر من 1.5", pct(fs["o15"])), ("أكثر من 2.5", pct(fs["o25"])),
        ]), unsafe_allow_html=True)
        view = pd.DataFrame({
            "التاريخ": [local_str(d, "%d/%m/%y") for d in tm["date"]],
            "الملعب": tm["venue"].map({"H": "أرضه", "A": "خارجه"}),
            "الخصم": tm["opponent"],
            "النتيجة": [f"{a}-{b}" for a, b in zip(tm["gf"], tm["ga"])],
            "": tm["res"].map({"W": "✅ فوز", "D": "🟡 تعادل", "L": "❌ خسارة"}),
        }).iloc[::-1]
        st.dataframe(view, hide_index=True, use_container_width=True)
        st.caption("النتيجة تُعرض من منظور الفريق المختار (له - عليه).")


# ================================================================== التقييم
with tab_eval:
    c1, c2 = st.columns(2)
    if c1.button("🔄 ربط التوقعات بالنتائج"):
        n = db.resolve_predictions()
        st.success(f"تم حسم {n} توقع.")
    preds = db.load_predictions()
    preds = preds[preds["competition"] == comp] if not preds.empty else preds
    done = preds[preds["resolved"] == 1] if not preds.empty else preds
    base = baseline_frequencies(matches)

    st.markdown("##### أداء توقعاتك المحفوظة")
    if done.empty:
        st.info("لا توجد توقعات محسومة بعد. احفظ توقعات لمباريات قادمة، ثم اجلب النتائج بعد انتهائها "
                "وسيحسبها التطبيق تلقائياً.")
    else:
        s = score_predictions(done, base)
        if s["n"] < 30:
            st.warning(f"العينة صغيرة ({s['n']} مباراة)؛ لا تستنتج شيئاً قبل 100 مباراة على الأقل.")
        st.markdown(ui.kpis([
            ("المباريات", str(s["n"])), ("إصابة النتيجة", pct(s["accuracy"])),
            ("Log Loss 1X2", f"{s['logloss_1x2']:.3f}"),
            ("Log Loss للمرجع", f"{s.get('baseline_logloss_1x2', float('nan')):.3f}"),
            ("RPS", f"{s['rps']:.3f}"), ("Brier", f"{s['brier_1x2']:.3f}"),
        ]), unsafe_allow_html=True)
        st.caption("الأقل أفضل في Log Loss/RPS/Brier. المرجع = توقع النسب التاريخية العامة بدون أي نموذج؛ "
                   "إن لم يتفوق نموذجك عليه فلا قيمة تحليلية له بعد.")
        cal = pd.DataFrame({
            "السوق": ["فوز المضيف", "تعادل", "فوز الضيف", "أكثر من 2.5", "BTTS", "أهداف المباراة"],
            "متوسط التوقع": [pct(s["pred_home"]), pct(s["pred_draw"]), pct(s["pred_away"]),
                             pct(s["pred_o25"]), pct(s["pred_btts"]), f"{s['avg_pred_goals']:.2f}"],
            "الواقع": [pct(s["actual_home"]), pct(s["actual_draw"]), pct(s["actual_away"]),
                       pct(s["actual_o25"]), pct(s["actual_btts"]), f"{s['avg_actual_goals']:.2f}"],
        })
        st.markdown("**معايرة التوقعات** (هل تتطابق النسب المتوقعة مع الواقع؟)")
        st.dataframe(cal, hide_index=True, use_container_width=True)

    if not preds.empty:
        with st.expander(f"سجل التوقعات ({len(preds)})"):
            show = preds.copy()
            show["النتيجة"] = [f"{int(a)}-{int(b)}" if r == 1 else "—"
                               for a, b, r in zip(show["actual_home"].fillna(0), show["actual_away"].fillna(0),
                                                  show["resolved"])]
            show["المباراة"] = show["home"] + " × " + show["away"]
            show["الأرجح"] = show["top_score"]
            for k, n_ in (("p_home", "1"), ("p_draw", "X"), ("p_away", "2"), ("p_o25", "O2.5"), ("p_btts", "BTTS")):
                show[n_] = (show[k] * 100).round(0).astype(int).astype(str) + "%"
            st.dataframe(show[["kickoff_date", "المباراة", "1", "X", "2", "O2.5", "BTTS", "الأرجح", "النتيجة"]]
                         .rename(columns={"kickoff_date": "التاريخ"}), hide_index=True, use_container_width=True)

    st.divider()
    st.markdown("##### الاختبار الرجعي وتحسين النموذج")
    st.caption("لكل يوم مباريات يُدرَّب النموذج على ما قبله فقط ثم يتوقع، فلا يوجد تسريب للمستقبل. "
               "الضبط يجرّب 9 تركيبات (نصف العمر × التقليص) ويختار الأقل خطأ.")
    n_test = st.slider("عدد المباريات الأخيرة للاختبار", 40, 200, 80, 10)
    if model is None:
        st.info("يلزم بيانات كافية أولاً.")
    else:
        b1, b2 = st.columns(2)
        if b1.button("اختبار الإعدادات الحالية"):
            with st.spinner("جاري الاختبار..."):
                bt = backtest(matches, Params(params_d["half_life_days"], params_d["reg"]), n_test)
            if bt.empty:
                st.warning("لا توجد مباريات كافية للاختبار.")
            else:
                sb = score_predictions(bt, base)
                st.markdown(ui.kpis([
                    ("المباريات", str(sb["n"])), ("إصابة النتيجة", pct(sb["accuracy"])),
                    ("Log Loss 1X2", f"{sb['logloss_1x2']:.3f}"),
                    ("المرجع", f"{sb.get('baseline_logloss_1x2', float('nan')):.3f}"),
                    ("Log Loss O/U 2.5", f"{sb['logloss_ou25']:.3f}"),
                    ("Log Loss BTTS", f"{sb['logloss_btts']:.3f}"),
                ]), unsafe_allow_html=True)
        if b2.button("🧪 ضبط النموذج تلقائياً"):
            bar = st.progress(0.0, text="جاري تجربة التركيبات...")
            res = tune(matches, n_test, progress=lambda f: bar.progress(f, text="جاري تجربة التركيبات..."))
            bar.empty()
            st.session_state[f"tune_{comp}"] = res
        res = st.session_state.get(f"tune_{comp}")
        if res is not None and not res.empty:
            show = res.rename(columns={"half_life_days": "نصف العمر (يوم)", "reg": "التقليص", "n": "المباريات",
                                       "logloss_1x2": "LL 1X2", "logloss_ou25": "LL O/U", "logloss_btts": "LL BTTS",
                                       "rps": "RPS", "objective": "المعيار"}).round(3)
            st.dataframe(show, hide_index=True, use_container_width=True)
            best = res.iloc[0]
            st.caption("المعيار = متوسط Log Loss للأسواق الثلاثة (الأقل أفضل). تجنّب الاعتماد على فارق صغير "
                       "في عينة قليلة — قد يكون مجرد صدفة.")
            if st.button(f"اعتماد الأفضل: نصف عمر {best['half_life_days']:.0f} / تقليص {best['reg']}"):
                db.set_setting(f"params:{comp}", {"half_life_days": float(best["half_life_days"]),
                                                  "reg": float(best["reg"])})
                st.cache_data.clear()
                st.rerun()


# =================================================================== البيانات
with tab_data:
    cnt = db.counts()
    st.markdown(ui.kpis([("مباريات مخزّنة", str(cnt["matches"])), ("منتهية", str(cnt["finished"])),
                         ("توقعات", f"{cnt['resolved']}/{cnt['predictions']}")]), unsafe_allow_html=True)

    st.markdown("##### 1) الجلب من Football API")
    st.caption("المصدر: football-data.org (خطة مجانية، 10 طلبات/دقيقة). المفتاح يُقرأ من Secrets "
               "ويمكنك إدخاله هنا مؤقتاً.")
    key = get_secret("FOOTBALL_DATA_API_KEY") or st.text_input("مفتاح API", type="password")
    sel = st.multiselect("الدوريات", list(COMPETITIONS), default=[comp],
                         format_func=lambda c: COMPETITIONS[c])
    n_seasons = st.slider("عدد المواسم (الحالي + السابقة)", 1, 3, 2)
    if st.button("⬇️ جلب وتحديث البيانات"):
        if not key:
            st.error("أدخل مفتاح API أولاً.")
        elif not sel:
            st.error("اختر دورياً واحداً على الأقل.")
        else:
            cur = current_season_start_year()
            jobs = [(c, cur - k) for c in sel for k in range(n_seasons)]
            bar = st.progress(0.0)
            total, errors = 0, []
            for i, (c, season) in enumerate(jobs):
                bar.progress(i / len(jobs), text=f"{COMPETITIONS[c]} — موسم {season}/{season + 1}")
                try:
                    total += db.upsert_matches(fetch_competition_matches(c, season, key))
                except FootballAPIError as e:
                    errors.append(f"{c} {season}: {e}")
                if i < len(jobs) - 1:
                    time.sleep(6.5)  # احترام حد 10 طلبات/دقيقة
            bar.empty()
            resolved = db.resolve_predictions()
            st.cache_data.clear()
            st.success(f"تم تحديث {total} مباراة. حُسم {resolved} توقع.")
            for e in errors:
                st.warning(e)

    st.markdown("##### 2) استيراد CSV (بدون مفتاح)")
    st.caption("حمّل ملف الموسم من football-data.co.uk (أعمدة Date, HomeTeam, AwayTeam, FTHG, FTAG) "
               "واستورده للدوري المختار في الأعلى. تجنّب خلط CSV وAPI لنفس الدوري لأن أسماء الفرق تختلف.")
    files = st.file_uploader("ملفات CSV", type="csv", accept_multiple_files=True)
    if files and st.button("استيراد الملفات"):
        total = 0
        for f in files:
            try:
                total += db.upsert_matches(parse_football_data_csv(f, comp))
            except Exception as e:  # noqa: BLE001
                st.error(f"{f.name}: {e}")
        st.cache_data.clear()
        st.success(f"تم استيراد {total} مباراة إلى {COMPETITIONS[comp]}.")

    st.markdown("##### 3) نسخة احتياطية")
    st.caption("ملفات Streamlit Cloud المحلية تُمسح عند إعادة تشغيل التطبيق. نزّل نسخة من قاعدتك "
               "بعد حفظ توقعات جديدة، واستعدها عند الحاجة.")
    st.download_button("⬇️ تنزيل قاعدة البيانات", db.export_db_bytes(),
                       file_name="football.db", mime="application/octet-stream")
    up_db = st.file_uploader("استعادة نسخة (.db)", type=["db"], key="restore")
    if up_db and st.button("استعادة الآن"):
        try:
            db.restore_db_bytes(up_db.getvalue())
            st.cache_data.clear()
            st.success("تمت الاستعادة.")
            st.rerun()
        except ValueError as e:
            st.error(str(e))

st.markdown('<div class="note" style="margin-top:2rem">نموذج إحصائي للتحليل فقط؛ لا يضمن أي نتيجة، '
            'والاحتمالات تقدير وليست يقيناً.</div>', unsafe_allow_html=True)
