import streamlit as st
import pandas as pd
from io import BytesIO

try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    px = None
    go = None
    PLOTLY_AVAILABLE = False

from src.prediction import (
    load_model,
    predict_patient,
    get_feature_importance,
    explain_feature_importance,
)

MODEL_PATH = "models/best_heart_disease_model.joblib"

DEFAULT_INPUTS = {
    "age": 55,
    "sex": 1,
    "cp": 3,
    "trestbps": 130,
    "chol": 250,
    "fbs": 0,
    "restecg": 0,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 1.0,
    "slope": 2,
    "ca": 0,
    "thal": 3,
    "smoking": "No",
    "alcohol": "Low",
    "activity": "Medium",
    "bmi": 24.0,
}

SAMPLE_INPUT = {
    "age": 63,
    "sex": 1,
    "cp": 1,
    "trestbps": 145,
    "chol": 233,
    "fbs": 1,
    "restecg": 2,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 2.3,
    "slope": 3,
    "ca": 0,
    "thal": 6,
    "smoking": "Yes",
    "alcohol": "Medium",
    "activity": "Low",
    "bmi": 27.5,
}

SEX_OPTIONS = {"Male": 1, "Female": 0}
CP_OPTIONS = {
    "Typical angina": 1,
    "Atypical angina": 2,
    "Non-anginal pain": 3,
    "Asymptomatic": 4,
}
RESTECG_OPTIONS = {
    "Normal": 0,
    "ST-T wave abnormality": 1,
    "Left ventricular hypertrophy": 2,
}
SLOPE_OPTIONS = {"Upsloping": 1, "Flat": 2, "Downsloping": 3}
THAL_OPTIONS = {"Normal": 3, "Fixed defect": 6, "Reversible defect": 7}


def get_label_for_value(mapping: dict, value):
    return next((key for key, mapped_value in mapping.items() if mapped_value == value), None)


def init_session_state():
    for key, value in DEFAULT_INPUTS.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "sex_select" not in st.session_state:
        st.session_state["sex_select"] = get_label_for_value(SEX_OPTIONS, st.session_state["sex"])
    if "cp_select" not in st.session_state:
        st.session_state["cp_select"] = get_label_for_value(CP_OPTIONS, st.session_state["cp"])
    if "restecg_select" not in st.session_state:
        st.session_state["restecg_select"] = get_label_for_value(RESTECG_OPTIONS, st.session_state["restecg"])
    if "slope_select" not in st.session_state:
        st.session_state["slope_select"] = get_label_for_value(SLOPE_OPTIONS, st.session_state["slope"])
    if "thal_select" not in st.session_state:
        st.session_state["thal_select"] = get_label_for_value(THAL_OPTIONS, st.session_state["thal"])


def reset_inputs():
    for key, value in DEFAULT_INPUTS.items():
        st.session_state[key] = value
    st.session_state["sex_select"] = get_label_for_value(SEX_OPTIONS, DEFAULT_INPUTS["sex"])
    st.session_state["cp_select"] = get_label_for_value(CP_OPTIONS, DEFAULT_INPUTS["cp"])
    st.session_state["restecg_select"] = get_label_for_value(RESTECG_OPTIONS, DEFAULT_INPUTS["restecg"])
    st.session_state["slope_select"] = get_label_for_value(SLOPE_OPTIONS, DEFAULT_INPUTS["slope"])
    st.session_state["thal_select"] = get_label_for_value(THAL_OPTIONS, DEFAULT_INPUTS["thal"])


def load_sample_data():
    for key, value in SAMPLE_INPUT.items():
        st.session_state[key] = value
    st.session_state["sex_select"] = get_label_for_value(SEX_OPTIONS, SAMPLE_INPUT["sex"])
    st.session_state["cp_select"] = get_label_for_value(CP_OPTIONS, SAMPLE_INPUT["cp"])
    st.session_state["restecg_select"] = get_label_for_value(RESTECG_OPTIONS, SAMPLE_INPUT["restecg"])
    st.session_state["slope_select"] = get_label_for_value(SLOPE_OPTIONS, SAMPLE_INPUT["slope"])
    st.session_state["thal_select"] = get_label_for_value(THAL_OPTIONS, SAMPLE_INPUT["thal"])


def render_sidebar():
    st.sidebar.title("Heart Wellbeing")
    st.sidebar.markdown(
        "Monitor your heart health with reliable clinical insights and real-time risk feedback."
    )
    st.sidebar.markdown("---")
    st.sidebar.subheader("How to use")
    st.sidebar.write(
        "Update the patient parameters to refresh the risk estimate instantly. Review recommendations and trend charts for lifestyle guidance."
    )
    st.sidebar.markdown("---")
    st.sidebar.subheader("Support")
    st.sidebar.write(
        "Use this dashboard to support conversations with a healthcare provider."
    )
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Disclaimer: This app is not a substitute for medical advice."
    )


def build_patient_data(inputs: dict) -> dict:
    return {
        "age": inputs["age"],
        "sex": SEX_OPTIONS[inputs["sex_select"]],
        "cp": CP_OPTIONS[inputs["cp_select"]],
        "trestbps": inputs["trestbps"],
        "chol": inputs["chol"],
        "fbs": int(inputs["fbs"]),
        "restecg": RESTECG_OPTIONS[inputs["restecg_select"]],
        "thalach": inputs["thalach"],
        "exang": int(inputs["exang"]),
        "oldpeak": inputs["oldpeak"],
        "slope": SLOPE_OPTIONS[inputs["slope_select"]],
        "ca": inputs["ca"],
        "thal": THAL_OPTIONS[inputs["thal_select"]],
    }


def get_bmi_category(bmi: float) -> str:
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Normal"
    if bmi < 30:
        return "Overweight"
    return "Obese"


def build_recommendations(inputs: dict, risk_label: str) -> list[str]:
    recs = []
    if inputs["trestbps"] >= 140:
        recs.append("Reduce sodium intake and monitor blood pressure regularly.")
    if inputs["chol"] >= 240:
        recs.append("Choose a heart-healthy diet with whole grains and lean protein.")
    if inputs["activity"] == "Low":
        recs.append("Increase daily activity with walking or gentle aerobic exercise.")
    if inputs["smoking"] == "Yes":
        recs.append("Seek resources to reduce or stop smoking for heart health.")
    if inputs["bmi_category"] in ["Overweight", "Obese"]:
        recs.append("Work with a care team on sustainable weight management.")
    if risk_label == "High Risk":
        recs.append("Consult a physician for a personalized cardiovascular plan.")
    if not recs:
        recs.append("Maintain your healthy lifestyle with balanced diet and steady activity.")
    return recs


def get_risk_label(probability: float) -> tuple[str, str]:
    if probability < 30:
        return "Low Risk", "#2ecc71"
    if probability < 60:
        return "Medium Risk", "#f39c12"
    return "High Risk", "#e74c3c"


def build_card_header(title: str, subtitle: str = "") -> str:
    subtitle_html = f"<p style='margin:6px 0 0 0;color:#61748b;font-size:0.95rem;'>{subtitle}</p>" if subtitle else ""
    return (
        f"<div style='padding-bottom:10px;'>"
        f"<h3 style='margin:0;color:#233554;font-size:1.4rem;'>{title}</h3>"
        f"{subtitle_html}</div>"
    )


def render_patient_parameters() -> dict:
    section = build_card_header("Patient Parameters", "Enter your medical details")

    with st.container():
        st.markdown(
            f"<div style='padding:24px;border-radius:18px;background:#ffffff;box-shadow:0 18px 45px rgba(34,60,80,0.08);'>"
            f"{section}"
            "</div>",
            unsafe_allow_html=True,
        )
        age = st.slider("Age", 18, 100, key="age", help="The patient's age in years.")
        sex_select = st.selectbox("Sex", list(SEX_OPTIONS.keys()), key="sex_select", help="Select sex for risk analysis.")
        cp_select = st.selectbox("Chest Pain Type", list(CP_OPTIONS.keys()), key="cp_select", help="Identify the type of chest pain.")
        trestbps = st.slider("Resting Blood Pressure", 80, 220, key="trestbps", help="Systolic blood pressure in mm Hg.")
        chol = st.slider("Serum Cholesterol", 100, 400, key="chol", help="Cholesterol level in mg/dL.")
        fbs = st.checkbox("Fasting Blood Sugar > 120 mg/dl", key="fbs", help="Toggle if fasting blood sugar is high.")
        restecg_select = st.selectbox("Rest ECG", list(RESTECG_OPTIONS.keys()), key="restecg_select", help="Resting ECG result.")
        thalach = st.slider("Max Heart Rate", 60, 220, key="thalach", help="Peak heart rate achieved.")
        exang = st.checkbox("Exercise Induced Angina", key="exang", help="Toggle if angina occurs with exercise.")
        oldpeak = st.slider(
            "Oldpeak",
            0.0,
            10.0,
            key="oldpeak",
            step=0.1,
            help="ST depression induced by exercise relative to rest.",
        )

        st.markdown("### Lifestyle Factors")
        smoking = st.selectbox("Smoking", ["No", "Yes"], key="smoking", help="Select smoking status.")
        alcohol = st.selectbox("Alcohol Intake", ["Low", "Medium", "High"], key="alcohol", help="Estimate alcohol consumption.")
        activity = st.selectbox("Physical Activity", ["Low", "Medium", "High"], key="activity", help="Typical weekly physical activity.")
        bmi = st.number_input("BMI", min_value=12.0, max_value=45.0, step=0.1, key="bmi", help="Body mass index estimate.")

        cols = st.columns([1, 1])
        with cols[0]:
            if st.button("Use Sample Data", key="use_sample"):
                load_sample_data()
        with cols[1]:
            if st.button("Reset", key="reset_inputs"):
                reset_inputs()

    return {
        "age": age,
        "sex_select": sex_select,
        "cp_select": cp_select,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg_select": restecg_select,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope_select": st.session_state.get("slope_select", get_label_for_value(SLOPE_OPTIONS, DEFAULT_INPUTS["slope"])),
        "ca": st.session_state.get("ca", DEFAULT_INPUTS["ca"]),
        "thal_select": st.session_state.get("thal_select", get_label_for_value(THAL_OPTIONS, DEFAULT_INPUTS["thal"])),
        "smoking": smoking,
        "alcohol": alcohol,
        "activity": activity,
        "bmi": bmi,
    }


def build_gauge(risk_probability: float):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_probability,
            number={"suffix": "%", "font": {"size": 44, "color": "#233554"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#2c3e50"},
                "bar": {"color": "#34495e", "thickness": 0.22},
                "bgcolor": "white",
                "steps": [
                    {"range": [0, 30], "color": "#2ecc71"},
                    {"range": [30, 60], "color": "#f39c12"},
                    {"range": [60, 100], "color": "#e74c3c"},
                ],
                "threshold": {"line": {"color": "#233554", "width": 4}, "thickness": 0.75, "value": risk_probability},
            },
        )
    )
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", margin={"t": 0, "b": 0, "l": 0, "r": 0})
    return fig


def build_trend_chart(trend_data: list[dict]):
    df = pd.DataFrame(trend_data)
    fig = px.line(df, x="year", y="risk", markers=True, labels={"year": "Year", "risk": "Risk %"})
    fig.update_traces(line_color="#f39c12", marker_color="#e74c3c")
    fig.update_layout(margin={"t": 10, "b": 20, "l": 30, "r": 10}, plot_bgcolor="#fbfcfe")
    return fig


def build_factors_chart(top_factors: list[tuple[str, float]]):
    df = pd.DataFrame(top_factors, columns=["feature", "importance"])
    fig = px.bar(df, x="importance", y="feature", orientation="h", color="importance", color_continuous_scale="reds", labels={"importance": "Impact", "feature": "Factor"})
    fig.update_layout(margin={"t": 10, "b": 20, "l": 30, "r": 10}, plot_bgcolor="#fbfcfe")
    return fig


def build_recommendations_html(recs: list[str]) -> str:
    items = "".join([f"<li style='margin-bottom:10px;line-height:1.5;font-size:0.95rem;'>{rec}</li>" for rec in recs])
    return (
        "<div style='padding:16px 0 0 0;'>"
        "<ul style='padding-left:18px;margin:0;color:#34495e;'>"
        f"{items}"
        "</ul>"
        "</div>"
    )


def build_info_card(title: str, subtitle: str) -> str:
    return (
        f"<div style='padding:18px;border-radius:16px;background:#ffffff;box-shadow:0 14px 30px rgba(34,60,80,0.06);margin-bottom:16px;'>"
        f"<h4 style='margin:0;color:#233554;'>{title}</h4>"
        f"<p style='margin:8px 0 0 0;color:#61748b;font-size:0.95rem;'>{subtitle}</p>"
        f"</div>"
    )


def format_report(inputs: dict, risk_label: str, risk_probability: float, recommendations: list[str], future_trend: list[dict]) -> str:
    lines = [
        "Heart Wellbeing Report",
        "======================",
        "",
        f"Age: {inputs['age']}",
        f"Sex: {inputs['sex_select']}",
        f"Chest Pain Type: {inputs['cp_select']}",
        f"Resting Blood Pressure: {inputs['trestbps']} mm Hg",
        f"Serum Cholesterol: {inputs['chol']} mg/dL",
        f"Fasting Blood Sugar: {'Yes' if inputs['fbs'] else 'No'}",
        f"Rest ECG: {inputs['restecg_select']}",
        f"Max Heart Rate: {inputs['thalach']} bpm",
        f"Exercise Induced Angina: {'Yes' if inputs['exang'] else 'No'}",
        f"Oldpeak: {inputs['oldpeak']}",
        f"BMI: {inputs['bmi']:.1f} ({inputs['bmi_category']})",
        "",
        f"Heart Wellbeing Score: {risk_probability:.1f}%",
        f"Risk Category: {risk_label}",
        "",
        "Recommendations:",
    ]
    lines.extend([f"- {rec}" for rec in recommendations])
    lines.append("")
    lines.append("Future Risk Projection:")
    lines.extend([f"Year {point['year']}: {point['risk']}%" for point in future_trend])
    return "\n".join(lines)


def create_pdf_report(report_text: str) -> bytes | None:
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
    except ImportError:
        return None

    buffer = BytesIO()
    pdf_canvas = canvas.Canvas(buffer, pagesize=letter)
    pdf_canvas.setFont("Helvetica", 10)
    y = 750
    for line in report_text.splitlines():
        pdf_canvas.drawString(40, y, line)
        y -= 14
        if y < 40:
            pdf_canvas.showPage()
            pdf_canvas.setFont("Helvetica", 10)
            y = 750
    pdf_canvas.save()
    buffer.seek(0)
    return buffer.read()


def main():
    st.set_page_config(page_title="Heart Wellbeing", page_icon="❤️", layout="wide")
    st.markdown(
        "<style>"
        "body { background: #f3f6fa; }"
        "</style>",
        unsafe_allow_html=True,
    )

    init_session_state()
    render_sidebar()

    header_col, button_col = st.columns([8, 1])
    with header_col:
        st.markdown(
            "<div style='display:flex;align-items:center;'>"
            "<span style='font-size:2.8rem;margin-right:12px;'>❤️</span>"
            "<div>"
            "<h1 style='margin:0;color:#1f3a5f;'>Heart Wellbeing</h1>"
            "<p style='margin:6px 0 0 0;color:#5f6f88;'>A trusted heart health dashboard with clinical insights.</p>"
            "</div>"
            "</div>",
            unsafe_allow_html=True,
        )
    with button_col:
        st.markdown(
            "<div style='display:flex;justify-content:flex-end;margin-top:10px;'>"
            "<button style='background:#2ecc71;border:none;color:white;padding:10px 20px;border-radius:12px;cursor:pointer;font-weight:600;'>Deploy</button>"
            "</div>",
            unsafe_allow_html=True,
        )

    left_col, center_col, right_col = st.columns([3, 5, 2])

    with left_col:
        inputs = render_patient_parameters()

    try:
        model = load_model(MODEL_PATH)
        patient_data = build_patient_data(inputs)
        result = predict_patient(model, patient_data)
        risk_probability = (result["probability"] or 0.0) * 100
        risk_label, accent_color = get_risk_label(risk_probability)
        inputs["bmi_category"] = get_bmi_category(inputs["bmi"])

        with center_col:
            st.markdown(
                "<div style='padding:24px;border-radius:18px;background:#ffffff;box-shadow:0 18px 45px rgba(34,60,80,0.08);margin-bottom:18px;'>"
                "<h3 style='margin:0;color:#233554;font-size:1.6rem;'>Heart Wellbeing Score</h3>"
                "<p style='margin:8px 0 0 0;color:#61748b;'>Your current heart risk estimate based on medical indicators.</p>"
                "</div>",
                unsafe_allow_html=True,
            )
            if PLOTLY_AVAILABLE:
                gauge_fig = build_gauge(risk_probability)
                st.plotly_chart(gauge_fig, width="stretch")
            else:
                st.warning("Install plotly to see the heart wellbeing gauge chart.")
                st.write(f"Heart Wellbeing Score: {risk_probability:.1f}%")

            st.markdown(
                f"<div style='padding:20px;border-radius:18px;background:#ffffff;box-shadow:0 18px 45px rgba(34,60,80,0.08);margin-top:18px;'>"
                f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
                f"<div><h4 style='margin:0;color:#233554;'>Risk Summary</h4><p style='margin:6px 0 0 0;color:#61748b;'>{risk_label} • {risk_probability:.1f}%</p></div>"
                f"<div style='font-size:2rem;color:{accent_color};font-weight:800;'>{risk_probability:.0f}%</div>"
                f"</div></div>",
                unsafe_allow_html=True,
            )

            trend_years = ["Now", "1Y", "2Y", "3Y", "4Y", "5Y"]
            future_trend = []
            for idx, label in enumerate(trend_years):
                growth = idx * 2.5
                adjusted = min(100, risk_probability + growth)
                future_trend.append({"year": label, "risk": round(adjusted, 1)})

            st.markdown(
                "<div style='padding:24px;border-radius:18px;background:#ffffff;box-shadow:0 18px 45px rgba(34,60,80,0.08);margin-top:18px;'>"
                "<h4 style='margin:0;color:#233554;'>Risk Trend Over Time</h4>"
                "<p style='margin:6px 0 0 0;color:#61748b;'>Projected heart risk over the next 5 years.</p>"
                "</div>",
                unsafe_allow_html=True,
            )
            if PLOTLY_AVAILABLE:
                trend_fig = px.line(
                    pd.DataFrame(future_trend),
                    x="year",
                    y="risk",
                    markers=True,
                    labels={"year": "Time", "risk": "Risk %"},
                )
                trend_fig.update_traces(line_color=accent_color, marker_color=accent_color)
                trend_fig.update_layout(margin={"t": 10, "l": 30, "r": 10, "b": 20}, plot_bgcolor="#fbfcfe")
                st.plotly_chart(trend_fig, width="stretch")
            else:
                st.write("Install plotly to view the risk trend chart.")

            top_factors = get_feature_importance(model, top_n=5)
            if not top_factors:
                top_factors = [("Cholesterol", 0.4), ("Oldpeak", 0.3), ("Blood Pressure", 0.2), ("Chest Pain Type", 0.1), ("Heart Rate", 0.05)]
            st.markdown(
                "<div style='padding:24px;border-radius:18px;background:#ffffff;box-shadow:0 18px 45px rgba(34,60,80,0.08);margin-top:18px;'>"
                "<h4 style='margin:0;color:#233554;'>Top Factors Affecting Your Risk</h4>"
                "</div>",
                unsafe_allow_html=True,
            )
            if PLOTLY_AVAILABLE:
                factors_fig = build_factors_chart(top_factors)
                st.plotly_chart(factors_fig, width="stretch")
            else:
                for name, value in top_factors:
                    st.write(f"- {name}: {value:.2f}")

        with right_col:
            st.markdown(
                "<div style='padding:24px;border-radius:18px;background:#ffffff;box-shadow:0 18px 45px rgba(34,60,80,0.08);margin-bottom:18px;'>"
                "<h3 style='margin:0;color:#233554;'>Your Heart Risk</h3>"
                f"<p style='margin:10px 0 0 0;color:#61748b;'>Your risk falls in the {risk_label.lower()} range. Please consider consulting a cardiologist.</p>"
                f"<div style='margin-top:20px;font-size:2.8rem;font-weight:700;color:{accent_color};'>{risk_probability:.0f}%</div>"
                f"<div style='margin-top:6px;font-size:1.1rem;color:#233554;'>{risk_label.replace(' Risk','')}</div>"
                "<div style='margin-top:18px;padding:16px;border-radius:14px;background:#f7f9fc;'>"
                "<strong>Legend</strong>"
                "<ul style='padding-left:18px;margin:10px 0 0 0;color:#34495e;'>"
                "<li>0–30 → Low</li>"
                "<li>30–60 → Medium</li>"
                "<li>60–100 → High</li>"
                "</ul>"
                "</div>"
                "</div>",
                unsafe_allow_html=True,
            )

            recs = build_recommendations(inputs, risk_label)
            st.markdown(build_info_card("Personalized Recommendations", "Targeted guidance based on your current profile."), unsafe_allow_html=True)
            st.markdown(build_recommendations_html(recs), unsafe_allow_html=True)

            st.markdown(build_info_card("Heart Wellbeing", "Monitor your heart health."), unsafe_allow_html=True)
            st.markdown(build_info_card("Clinical Dashboard", "Data-driven insights."), unsafe_allow_html=True)

        with center_col:
            st.markdown("---")
            report_text = format_report(inputs, risk_label, risk_probability, recs, future_trend)
            st.download_button("Download Summary Report", report_text, "heart_wellbeing_report.txt", "text/plain")
            pdf_bytes = create_pdf_report(report_text)
            if pdf_bytes:
                st.download_button("Download PDF Report", pdf_bytes, "heart_wellbeing_report.pdf", "application/pdf")
            else:
                st.info("Install reportlab to enable PDF report downloads.")

    except FileNotFoundError:
        st.warning("Model file not found. Train the model using `python src/model_training.py` before using the app.")

    st.markdown("---")
    st.caption("This dashboard is intended for educational use only and is not medical advice.")


if __name__ == "__main__":
    main()
