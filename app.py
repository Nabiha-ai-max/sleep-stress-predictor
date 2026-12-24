import json
from pathlib import Path
import pandas as pd
import streamlit as st
from src.predictor import predict_stress

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "stress_model.pkl"
SCHEMA_PATH = BASE_DIR / "models" / "schema.json"
OUTPUT_DIR = BASE_DIR / "output"

st.set_page_config(
    page_title="Sleep Quality & Stress Level Predictor",
    page_icon="🌙",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp {
        background:
          radial-gradient(circle at 10% 6%, rgba(139, 92, 246, 0.22), transparent 38%),
          radial-gradient(circle at 90% 14%, rgba(56, 189, 248, 0.12), transparent 35%),
          #0b0f19;
      }
      .hero-card {
        padding: 1.35rem 1.6rem;
        border-radius: 18px;
        background: linear-gradient(125deg, rgba(139, 92, 246, 0.18), rgba(19, 26, 42, 0.92));
        border: 1px solid rgba(139, 92, 246, 0.35);
        box-shadow: 0 16px 36px rgba(0, 0, 0, 0.35);
        margin-bottom: 1rem;
      }
      .hero-card h1 {
        margin: 0;
        font-size: 1.95rem;
        color: #f8fafc;
        letter-spacing: -0.02em;
      }
      .hero-card p {
        margin: 0.4rem 0 0;
        color: #cbd5e1;
        font-size: 0.98rem;
      }
      .pill-row {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
        margin-top: 0.85rem;
      }
      .pill {
        font-size: 0.78rem;
        padding: 0.28rem 0.7rem;
        border-radius: 999px;
        background: rgba(11, 15, 25, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.25);
        color: #e2e8f0;
      }
      .mini-kpi {
        padding: 0.85rem 1rem;
        border-radius: 14px;
        background: rgba(19, 26, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.16);
      }
      .mini-kpi .lbl { font-size: 0.78rem; color: #94a3b8; }
      .mini-kpi .val { font-size: 1.2rem; font-weight: 700; color: #f8fafc; margin-top: 0.15rem; }
      .score-box {
        padding: 1.25rem 1.35rem;
        border-radius: 16px;
        background: linear-gradient(145deg, rgba(139, 92, 246, 0.16), rgba(15, 23, 42, 0.92));
        border: 1px solid rgba(139, 92, 246, 0.35);
      }
      .score-eyebrow {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #c4b5fd;
        font-weight: 600;
      }
      .score-value {
        font-size: 2.6rem;
        font-weight: 800;
        color: #f8fafc;
        line-height: 1.1;
        margin: 0.35rem 0;
      }
      .badge {
        display: inline-block;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        border: 1px solid rgba(255, 255, 255, 0.14);
      }
      .badge-low { background: rgba(16, 185, 129, 0.18); color: #6ee7b7; }
      .badge-mod { background: rgba(245, 158, 11, 0.18); color: #fcd34d; }
      .badge-high { background: rgba(239, 68, 68, 0.20); color: #fca5a5; }
      div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 16px;
        background: rgba(19, 26, 42, 0.76);
        border-color: rgba(148, 163, 184, 0.16);
      }
      .stButton > button {
        border-radius: 12px;
        font-weight: 600;
        padding: 0.72rem 1.1rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

PRESETS = {
    "Balanced": {
        "gender": "Male", "age": 31, "occupation": "Software Engineer",
        "sleep_disorder": "None", "sleep_duration": 6.1, "quality_of_sleep": 7,
        "physical_activity": 45, "bmi_category": "Normal", "heart_rate": 70,
        "daily_steps": 6000, "bp_systolic": 120, "bp_diastolic": 80,
    },
    "High Stress": {
        "gender": "Female", "age": 29, "occupation": "Nurse",
        "sleep_disorder": "Insomnia", "sleep_duration": 5.0, "quality_of_sleep": 4,
        "physical_activity": 15, "bmi_category": "Overweight", "heart_rate": 90,
        "daily_steps": 3000, "bp_systolic": 140, "bp_diastolic": 92,
    },
    "Well Rested": {
        "gender": "Female", "age": 25, "occupation": "Engineer",
        "sleep_disorder": "None", "sleep_duration": 8.0, "quality_of_sleep": 9,
        "physical_activity": 65, "bmi_category": "Normal", "heart_rate": 63,
        "daily_steps": 9500, "bp_systolic": 115, "bp_diastolic": 75,
    },
}

defaults = PRESETS["Balanced"]
for k, v in defaults.items():
    st.session_state.setdefault(k, v)

model_ready = MODEL_PATH.exists() and SCHEMA_PATH.exists()
feature_cols = []
if SCHEMA_PATH.exists():
    try:
        schema_data = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        if isinstance(schema_data, dict):
            feature_cols = schema_data.get("feature_columns") or schema_data.get("features") or []
    except Exception:
        feature_cols = []

pills_html = '<span class="pill">Model: Ready</span>' if model_ready else '<span class="pill">Model: Missing</span>'
if feature_cols:
    pills_html += f'<span class="pill">Features: {len(feature_cols)}</span>'
pills_html += '<span class="pill">Live Inference</span>'

st.markdown(
    f"""
    <div class="hero-card">
      <h1>🌙 Sleep Quality &amp; Stress Level Predictor</h1>
      <p>Interactive health-to-stress inference with scenario presets, risk telemetry, and dataset insights.</p>
      <div class="pill-row">{pills_html}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not model_ready:
    st.warning(
        "Model artifacts not found. Run the training and export cells in your notebook first."
    )

preset_cols = st.columns([1.25, 1, 1, 1, 2.75])
preset_cols[0].markdown("**Demo Presets:**")
for idx, name in enumerate(["Balanced", "High Stress", "Well Rested"], start=1):
    if preset_cols[idx].button(name, use_container_width=True):
        for k, v in PRESETS[name].items():
            st.session_state[k] = v
        st.rerun()

bp_sys = st.session_state["bp_systolic"]
bp_dia = st.session_state["bp_diastolic"]
sleep_h = st.session_state["sleep_duration"]
steps_v = st.session_state["daily_steps"]

bp_status = "Elevated" if (bp_sys >= 130 or bp_dia >= 85) else "Normal"
sleep_status = "Below 7h Target" if sleep_h < 7.0 else "Target Met"
step_status = "Active" if steps_v >= 7500 else ("Moderate" if steps_v >= 5000 else "Low")

k1, k2, k3 = st.columns(3)
k1.markdown(f'<div class="mini-kpi"><div class="lbl">Sleep Target</div><div class="val">{sleep_h:.1f}h · {sleep_status}</div></div>', unsafe_allow_html=True)
k2.markdown(f'<div class="mini-kpi"><div class="lbl">Blood Pressure</div><div class="val">{bp_sys}/{bp_dia} · {bp_status}</div></div>', unsafe_allow_html=True)
k3.markdown(f'<div class="mini-kpi"><div class="lbl">Movement</div><div class="val">{steps_v:,} steps · {step_status}</div></div>', unsafe_allow_html=True)

st.write("")

with st.container(border=True):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.caption("PROFILE & SLEEP CONTEXT")
        gender = st.selectbox("Gender", ["Male", "Female"], key="gender")
        age = st.slider("Age", 18, 65, key="age")
        occupation = st.selectbox(
            "Occupation",
            [
                "Software Engineer", "Doctor", "Engineer", "Lawyer",
                "Teacher", "Nurse", "Accountant", "Salesperson",
                "Scientist", "Manager",
            ],
            key="occupation",
        )
        sleep_disorder = st.selectbox("Sleep Disorder", ["None", "Insomnia", "Sleep Apnea"], key="sleep_disorder")

    with col2:
        st.caption("SLEEP & ACTIVITY")
        sleep_duration = st.slider("Sleep Duration (hours)", 4.0, 10.0, step=0.1, key="sleep_duration")
        quality_of_sleep = st.slider("Quality of Sleep (1-10)", 1, 10, key="quality_of_sleep")
        physical_activity = st.slider("Physical Activity (mins/day)", 0, 120, key="physical_activity")
        bmi_category = st.selectbox("BMI Category", ["Normal", "Normal Weight", "Overweight", "Obese"], key="bmi_category")

    with col3:
        st.caption("CARDIOVASCULAR TELEMETRY")
        heart_rate = st.slider("Heart Rate (bpm)", 50, 110, key="heart_rate")
        daily_steps = st.slider("Daily Steps", 1000, 15000, step=500, key="daily_steps")
        bp_systolic = st.slider("BP Systolic", 100, 160, key="bp_systolic")
        bp_diastolic = st.slider("BP Diastolic", 60, 105, key="bp_diastolic")

st.write("")


def unpack_prediction(raw):
    if isinstance(raw, (tuple, list)) and len(raw) >= 2:
        return raw[0], raw[1]
    if isinstance(raw, dict):
        return raw.get("prediction", raw), raw.get("probabilities")
    return raw, None


if st.button("Predict Stress Level", type="primary", use_container_width=True):
    payload = {
        "Gender": gender,
        "Age": age,
        "Occupation": occupation,
        "Sleep Disorder": sleep_disorder,
        "Sleep Duration": sleep_duration,
        "Quality of Sleep": quality_of_sleep,
        "Physical Activity Level": physical_activity,
        "BMI Category": bmi_category,
        "Heart Rate": heart_rate,
        "Daily Steps": daily_steps,
        "BP_Systolic": bp_systolic,
        "BP_Diastolic": bp_diastolic,
    }

    aliases = {
        "Systolic BP": bp_systolic,
        "Diastolic BP": bp_diastolic,
        "Physical Activity": physical_activity,
    }
    for col in feature_cols:
        if col not in payload and col in aliases:
            payload[col] = aliases[col]

    raw_result = predict_stress(payload)
    pred_val, probs = unpack_prediction(raw_result)

    try:
        pred_num = float(pred_val)
        ratio = max(0.0, min(1.0, pred_num / 10.0))
        if pred_num <= 4:
            band, badge_cls = "Low Stress", "badge-low"
        elif pred_num <= 6:
            band, badge_cls = "Moderate Stress", "badge-mod"
        else:
            band, badge_cls = "Elevated Stress", "badge-high"
        pred_label = f"{int(pred_num)} / 10" if pred_num.is_integer() else f"{pred_num:.1f} / 10"
    except Exception:
        ratio = 0.5
        band, badge_cls = "Predicted Class", "badge-mod"
        pred_label = str(pred_val)

    prob_df = None
    confidence_label = "N/A"
    if isinstance(probs, dict) and probs:
        prob_df = (
            pd.DataFrame(
                [{"Stress Level": f"Level {k}", "Probability (%)": float(v) * 100.0} for k, v in probs.items()]
            )
            .sort_values("Stress Level")
            .set_index("Stress Level")
        )
        confidence_label = f"{max(float(v) for v in probs.values()) * 100:.1f}%"

    with st.container(border=True):
        r_left, r_right = st.columns([1.15, 1.85])

        with r_left:
            st.markdown(
                f"""
                <div class="score-box">
                  <div class="score-eyebrow">Predicted Stress Level</div>
                  <div class="score-value">{pred_label}</div>
                  <span class="badge {badge_cls}">{band}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")
            m1, m2 = st.columns(2)
            m1.metric("Model Confidence", confidence_label)
            m2.metric("Scale Position", f"{int(ratio * 100)}%")
            st.progress(ratio)

            notes = []
            if sleep_duration < 7.0:
                notes.append("Sleep duration is below the 7-hour target.")
            if quality_of_sleep <= 5:
                notes.append("Sleep quality rating is on the lower end.")
            if bp_systolic >= 130 or bp_diastolic >= 85:
                notes.append("Blood pressure is in the elevated range.")
            if not notes:
                notes.append("Sleep duration, vitals, and activity are well balanced.")
            for n in notes[:2]:
                st.caption(f"• {n}")

        with r_right:
            st.markdown("**Class Probability Distribution**")
            if prob_df is not None:
                st.bar_chart(prob_df, height=270)
                top_classes = prob_df.sort_values("Probability (%)", ascending=False).head(3)
                cols = st.columns(len(top_classes))
                for c_box, (lvl, row_data) in zip(cols, top_classes.iterrows()):
                    c_box.metric(lvl, f"{row_data['Probability (%)']:.1f}%")
            else:
                st.info("Probability distribution is not available for this prediction.")

    st.caption("Educational prototype — not intended for medical diagnosis.")


def resolve_chart(preferred_names: list[str], fallback_index: int) -> Path | None:
    if not OUTPUT_DIR.exists():
        return None
    files = sorted(
        [p for p in OUTPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".png"]
    )
    by_lower = {p.name.lower(): p for p in files}
    for name in preferred_names:
        hit = by_lower.get(name.lower())
        if hit:
            return hit
    if 0 <= fallback_index < len(files):
        return files[fallback_index]
    return None


st.divider()
st.subheader("Dataset Insights")

dist_img = resolve_chart(["Stress Level Distribution.png", "stress_distribution.png"], 1)
sleep_img = resolve_chart(["Sleep Duration by Stress Level.png", "sleep_vs_stress.png"], 0)

img_col1, img_col2 = st.columns(2)
with img_col1:
    with st.container(border=True):
        if dist_img:
            st.image(str(dist_img), caption="Stress Level Distribution", use_container_width=True)
        else:
            st.info("Distribution chart not found in output/.")

with img_col2:
    with st.container(border=True):
        if sleep_img:
            st.image(str(sleep_img), caption="Sleep Duration by Stress Level", use_container_width=True)
        else:
            st.info("Sleep vs. stress chart not found in output/.")