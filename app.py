import json, joblib, pandas as pd, altair as alt, streamlit as st

st.set_page_config(page_title="Heart Risk Screener", page_icon="❤️", layout="wide")

st.markdown("""<style>
.block-container{padding-top:1.5rem;max-width:1180px}
.hero{background:linear-gradient(120deg,#1e1b4b 0%,#7f1d1d 55%,#dc2626 100%);color:#fff;
  padding:1.6rem 2rem;border-radius:20px;margin-bottom:1.2rem;box-shadow:0 8px 24px rgba(127,29,29,.25)}
.hero h1{margin:0;font-size:2rem;color:#fff;letter-spacing:-.5px}
.hero p{margin:.4rem 0 0;opacity:.88;font-size:1rem}
.risk{border-radius:22px;padding:1.6rem 1.4rem 1.3rem;color:#fff;text-align:center;box-shadow:0 8px 22px rgba(0,0,0,.15)}
.risk .lbl{font-size:1rem;opacity:.95}.risk .big{font-size:4rem;font-weight:800;line-height:1.1}
.risk .band{display:inline-block;margin-top:.4rem;padding:.2rem .9rem;border-radius:999px;background:rgba(255,255,255,.22);font-weight:700;letter-spacing:1px}
.meter{position:relative;height:12px;border-radius:999px;margin:1.3rem 0 .3rem;
  background:linear-gradient(90deg,#22c55e 0 25%,#f59e0b 25% 50%,#ef4444 50% 100%)}
.mk{position:absolute;top:-5px;width:22px;height:22px;border-radius:50%;background:#fff;border:3px solid #111827;transform:translateX(-50%)}
.ticks{display:flex;justify-content:space-between;font-size:.75rem;opacity:.9;margin-bottom:.3rem}
.chip{background:#fff;color:#111827;border:1px solid #eceff4;border-radius:16px;padding:.9rem 1.1rem;margin-top:.8rem;box-shadow:0 3px 12px rgba(16,24,40,.06)}
.chip small{color:#6b7280}.chip b{font-size:1.5rem}
.sc{background:#fff;color:#111827;border:1px solid #eceff4;border-radius:18px;padding:1.2rem;text-align:center;box-shadow:0 3px 12px rgba(16,24,40,.06)}
.sc .t{font-weight:700;margin-bottom:.3rem}.sc .n{font-size:2.4rem;font-weight:800}.sc .d{color:#16a34a;font-weight:700}
.note{font-size:.85rem;color:#6b7280}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load():
    return joblib.load("model.joblib"), json.load(open("metrics.json"))
pipe, M = load()
FEATS = M["features"]
NICE = {"male": "Sex (male)", "age": "Age", "education": "Education", "currentSmoker": "Current smoker",
        "cigsPerDay": "Cigarettes / day", "BPMeds": "BP medication", "prevalentStroke": "Prior stroke",
        "prevalentHyp": "Hypertension", "diabetes": "Diabetes", "totChol": "Cholesterol",
        "sysBP": "Systolic BP", "diaBP": "Diastolic BP", "BMI": "BMI", "heartRate": "Heart rate", "glucose": "Glucose"}

st.markdown(f"""<div class="hero"><h1>❤️ 10-Year Heart Disease Risk Screener</h1>
<p>Logistic Regression on the Framingham Heart Study ({M['n']:,} patients). Educational demo, not a medical device.</p></div>""",
            unsafe_allow_html=True)

with st.sidebar:
    st.header("Patient details")
    st.caption("BASICS")
    sex = st.radio("Sex", ["Male", "Female"], horizontal=True)
    age = st.slider("Age", 30, 70, 55)
    st.caption("LIFESTYLE")
    smoker = st.toggle("Current smoker", False)
    cigs = st.slider("Cigarettes per day", 0, 60, 10, disabled=not smoker)
    bmi = st.slider("BMI", 15.0, 50.0, 25.5, 0.1)
    st.caption("VITALS & LAB")
    sys_bp = st.slider("Systolic BP (mmHg)", 85, 220, 130)
    dia_bp = st.slider("Diastolic BP (mmHg)", 50, 130, 82)
    chol = st.slider("Total cholesterol (mg/dL)", 110, 450, 235)
    glu = st.slider("Glucose (mg/dL)", 45, 300, 80)
    hr = st.slider("Heart rate (bpm)", 45, 130, 75)
    st.caption("MEDICAL HISTORY")
    c1, c2 = st.columns(2)
    bpm = c1.checkbox("BP medication"); hyp = c1.checkbox("Hypertension")
    dia = c2.checkbox("Diabetes"); stk = c2.checkbox("Prior stroke")

row = pd.DataFrame([{"male": int(sex == "Male"), "age": age, "education": M["medians"]["education"],
    "currentSmoker": int(smoker), "cigsPerDay": cigs if smoker else 0, "BPMeds": int(bpm),
    "prevalentStroke": int(stk), "prevalentHyp": int(hyp), "diabetes": int(dia), "totChol": chol,
    "sysBP": sys_bp, "diaBP": dia_bp, "BMI": bmi, "heartRate": hr, "glucose": glu}])[FEATS]

def risk_of(**kw):
    r = row.copy()
    for k, v in kw.items():
        r[k] = v
    return float(pipe.predict_proba(r[FEATS])[0, 1])

risk = risk_of()
band, color = (("LOW", "linear-gradient(135deg,#16a34a,#22c55e)") if risk < 0.10 else
               ("MODERATE", "linear-gradient(135deg,#d97706,#f59e0b)") if risk < 0.20 else
               ("HIGH", "linear-gradient(135deg,#b91c1c,#ef4444)"))
pos = min(risk / 0.40, 1) * 100

tab1, tab2, tab3, tab4 = st.tabs(["📊 Risk", "🔄 What-if", "📈 Model", "⚠️ Limitations"])

with tab1:
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        st.markdown(f"""<div class="risk" style="background:{color}"><div class="lbl">Estimated 10-year CHD risk</div>
        <div class="big">{risk:.1%}</div><span class="band">{band} RISK</span>
        <div class="meter"><div class="mk" style="left:{pos}%"></div></div>
        <div class="ticks"><span>0%</span><span>10%</span><span>20%</span><span>40%+</span></div></div>""", unsafe_allow_html=True)
        st.markdown(f"""<div class="chip"><small>Compared with the average patient</small><br>
        <b>{risk / M['base_rate']:.1f}x</b> <small>(average risk is {M['base_rate']:.1%})</small></div>""", unsafe_allow_html=True)
        st.markdown("<p class='note'>Bands (&lt;10% / 10-20% / &gt;20%) are illustrative, not clinical guidelines.</p>", unsafe_allow_html=True)
    with right:
        st.subheader("Why this score?")
        scaled = pipe[:-1].transform(row)[0]
        d = pd.DataFrame({"factor": [NICE[f] for f in FEATS], "impact": scaled * pipe[-1].coef_[0]})
        d = d.reindex(d.impact.abs().sort_values(ascending=False).index).head(7)
        d["direction"] = d.impact.map(lambda v: "Raises risk" if v > 0 else "Lowers risk")
        chart = alt.Chart(d).mark_bar(cornerRadiusEnd=5, size=22).encode(
            x=alt.X("impact:Q", title="Push on risk (log-odds)"), y=alt.Y("factor:N", sort=None, title=None),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=["#dc2626", "#16a34a"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["factor", alt.Tooltip("impact:Q", format=".2f")]).properties(height=320)
        st.altair_chart(chart, width="stretch")
        st.caption("Each bar = this patient's value (vs. average) x the model's learned weight.")

with tab2:
    st.subheader("What if this patient changed one thing?")
    s_smoke = risk_of(currentSmoker=0, cigsPerDay=0) if smoker else None
    s_bp = risk_of(sysBP=min(sys_bp, 120), diaBP=min(dia_bp, 80))
    s_both = risk_of(currentSmoker=0, cigsPerDay=0, sysBP=min(sys_bp, 120), diaBP=min(dia_bp, 80))
    items = [("🚭 Quit smoking", s_smoke), ("🩺 BP to 120/80", s_bp), ("✅ Both", s_both)]
    cols = st.columns(3, gap="medium")
    for col, (title, val) in zip(cols, items):
        if val is None:
            body = "<div class='n'>-</div><div class='note'>Patient is not a smoker</div>"
        else:
            drop = (risk - val) * 100
            body = f"<div class='n'>{val:.1%}</div><div class='d'>{'↓ %.1f pts' % drop if drop > 0.05 else 'no change'}</div>"
        col.markdown(f"<div class='sc'><div class='t'>{title}</div>{body}</div>", unsafe_allow_html=True)
    st.caption(f"Current risk: {risk:.1%}. This shows a pattern in the Framingham data, not a guarantee that changing a habit lowers risk by exactly this much.")

with tab3:
    a, b, c, d = st.columns(4)
    a.metric("CV ROC-AUC", f"{M['cv_auc_mean']}", f"± {M['cv_auc_std']} (5x5 folds)", delta_color="off")
    b.metric("Test ROC-AUC", M["test_auc"])
    c.metric("Recall at ≥20% risk", f"{M['high_recall']:.0%}")
    d.metric("Precision at ≥20% risk", f"{M['high_precision']:.0%}")
    st.caption("An always-'no disease' model scores ~85% accuracy but catches 0% of cases, so accuracy is not used here.")

with tab4:
    st.markdown(f"""- Only {M['n_pos']} positive cases in {M['n']:,} patients, so estimates are uncertain.
- Old, single-town cohort; may not transfer to other populations (e.g. India).
- Missing family history, exercise and diet; model signal plateaus at ROC-AUC ≈ 0.73.
- Screening illustration only. Not for diagnosis.""")
