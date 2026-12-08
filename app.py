from pathlib import Path
from datetime import datetime
import html
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "phishing_final_model.joblib"
FALLBACK_MODEL_PATH = ROOT / "models" / "phishing_text_model.joblib"
THRESHOLD_REPORT = ROOT / "reports" / "trec5_threshold_analysis.csv"
DEFAULT_THRESHOLD = 0.50

st.set_page_config(
    page_title="PhishGuard | AI Email Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background: #0b1220; }
    [data-testid="stSidebar"] { background: #111b2e; }
    .hero { padding: 1.35rem 1.5rem; border: 1px solid #263751; border-radius: 16px;
            background: linear-gradient(120deg,#14243c,#102d36); margin-bottom: 1rem; }
    .hero h1 { margin: 0; color: #f2f7ff; font-size: 2rem; }
    .hero p { margin: .45rem 0 0; color: #b8c7dc; }
    .result { padding: 1.15rem; border-radius: 14px; border: 1px solid #334155; margin: .7rem 0; }
    .result-danger { background: #351b25; border-color: #a33c54; }
    .result-safe { background: #142d2b; border-color: #27796d; }
    .result-review { background: #332b19; border-color: #94732b; }
    .muted { color: #a9b8cc; font-size: .9rem; }
    div[data-testid="stMetric"] { background: #121e31; padding: .8rem; border: 1px solid #263751; border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading the phishing detection model...")
def load_model():
    path = MODEL_PATH if MODEL_PATH.exists() else FALLBACK_MODEL_PATH
    if not path.exists():
        return None, None
    # Only load model files that are part of this trusted project.
    return joblib.load(path), path.name


def build_email_text(subject: str, body: str) -> str:
    # Must match prepare_dataset.py's training-time representation.
    return f"Subject: {subject.strip()}\nBody: {body.strip()}".strip()


def explain_prediction(model, email_text: str, top_n: int = 6):
    """Return strongest signed TF-IDF * coefficient contributions."""
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    row = vectorizer.transform([email_text])
    feature_names = vectorizer.get_feature_names_out()
    contributions = row.multiply(classifier.coef_[0]).toarray().ravel()
    nonzero = contributions.nonzero()[0]
    ranked = sorted(nonzero, key=lambda i: contributions[i], reverse=True)
    positive = [(feature_names[i], float(contributions[i])) for i in ranked[:top_n] if contributions[i] > 0]
    negative_ids = sorted(nonzero, key=lambda i: contributions[i])
    negative = [(feature_names[i], float(contributions[i])) for i in negative_ids[:top_n] if contributions[i] < 0]
    return positive, negative


def get_phishing_score(model, email_text: str) -> float:
    classifier = model.named_steps["classifier"]
    probabilities = model.predict_proba([email_text])[0]
    phishing_index = list(classifier.classes_).index(1)
    return float(probabilities[phishing_index])


model, loaded_model_name = load_model()

with st.sidebar:
    st.title("🛡️ PhishGuard")
    st.caption("AI-powered email threat screening")
    page = st.radio("Navigation", ["Email Scanner", "Model Insights", "About & Limitations"])
    st.divider()
    st.caption("Local inference • Email text is not sent to an external analysis service")

st.markdown("""
<div class="hero">
  <h1>AI-Based Phishing Email Detection</h1>
  <p>Screen email content with a TF-IDF and Logistic Regression machine-learning pipeline.</p>
</div>
""", unsafe_allow_html=True)

if model is None:
    st.error("No trained model found. Run: python src/train_deployment_model.py")
    st.stop()

st.caption(f"Loaded model: `{loaded_model_name}`")

if page == "Email Scanner":
    st.subheader("Analyze an email")
    st.write("Paste the email subject and message body. The scanner evaluates text only; it does not open links or attachments.")
    with st.form("email_scan_form"):
        subject = st.text_input("Email subject", placeholder="e.g. Urgent: Verify your account")
        body = st.text_area("Email body", height=230, placeholder="Paste the email message here...")
        left, right = st.columns([2, 1])
        with left:
            threshold = st.slider("Phishing classification threshold", 0.10, 0.90, DEFAULT_THRESHOLD, 0.05,
                                  help="A higher threshold flags fewer emails but can miss more phishing emails.")
        with right:
            st.write("")
            st.write("")
            submitted = st.form_submit_button("🔍 Analyze email", use_container_width=True, type="primary")

    if submitted:
        email_text = build_email_text(subject, body)
        if not subject.strip() and not body.strip():
            st.warning("Enter an email subject or body before scanning.")
        elif len(email_text) < 12:
            st.warning("The email text is too short for a meaningful screening result.")
        else:
            score = get_phishing_score(model, email_text)
            flagged = score >= threshold
            if flagged:
                st.markdown(f'''<div class="result result-danger"><h3>⚠️ Potential phishing detected</h3>
                <p>The model score is <b>{score:.1%}</b>, at or above the selected threshold of {threshold:.0%}.</p>
                <p>Do not click links, open attachments, or provide credentials until you verify the message independently.</p></div>''', unsafe_allow_html=True)
                verdict = "Potential phishing"
            else:
                st.markdown(f'''<div class="result result-safe"><h3>✓ Not flagged by the model</h3>
                <p>The model score is <b>{score:.1%}</b>, below the selected threshold of {threshold:.0%}.</p>
                <p>This is not proof that the email is safe. Continue to verify unexpected requests and sender identity.</p></div>''', unsafe_allow_html=True)
                verdict = "Not flagged"

            c1, c2, c3 = st.columns(3)
            c1.metric("Model phishing score", f"{score:.1%}")
            c2.metric("Selected threshold", f"{threshold:.0%}")
            c3.metric("Screening result", verdict)

            positive, negative = explain_prediction(model, email_text)
            with st.expander("View text features influencing this prediction"):
                st.caption("These are model-associated TF-IDF feature contributions, not verified indicators of malicious activity.")
                e1, e2 = st.columns(2)
                with e1:
                    st.markdown("**Features pushing toward phishing**")
                    if positive:
                        st.dataframe(pd.DataFrame(positive, columns=["Feature", "Contribution"]), hide_index=True, use_container_width=True)
                    else:
                        st.write("No prominent positive feature contributions.")
                with e2:
                    st.markdown("**Features pushing toward benign**")
                    if negative:
                        st.dataframe(pd.DataFrame(negative, columns=["Feature", "Contribution"]), hide_index=True, use_container_width=True)
                    else:
                        st.write("No prominent negative feature contributions.")

            if "scan_history" not in st.session_state:
                st.session_state.scan_history = []
            st.session_state.scan_history.insert(0, {
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Subject": subject[:80] or "(No subject)",
                "Result": verdict,
                "Score": f"{score:.1%}",
                "Threshold": f"{threshold:.0%}",
            })

    if st.session_state.get("scan_history"):
        st.divider()
        st.subheader("This-session scan history")
        st.dataframe(pd.DataFrame(st.session_state.scan_history), hide_index=True, use_container_width=True)
        if st.button("Clear scan history"):
            st.session_state.scan_history = []
            st.rerun()

elif page == "Model Insights":
    st.subheader("Evaluation and model insights")
    st.info("The figures below are from the existing TREC5 held-out-source threshold experiment. They are evaluation results, not live application accuracy.")
    if THRESHOLD_REPORT.exists():
        metrics = pd.read_csv(THRESHOLD_REPORT)
        chosen = metrics.loc[(metrics["threshold"] - DEFAULT_THRESHOLD).abs().idxmin()]
        a, b, c = st.columns(3)
        a.metric("TREC5 accuracy at 0.50", f"{chosen['accuracy']:.1%}")
        b.metric("Phishing precision", f"{chosen['precision']:.1%}")
        c.metric("Phishing recall", f"{chosen['recall']:.1%}")
        st.markdown("**Threshold trade-off on TREC5**")
        chart_data = metrics.set_index("threshold")[["precision", "recall", "f1_score"]]
        st.line_chart(chart_data)
        st.dataframe(metrics, hide_index=True, use_container_width=True)
        st.caption("TREC5 was used for this threshold comparison. Do not treat the best threshold on this table as an unbiased final test result.")
    else:
        st.warning("Threshold report not found at reports/trec5_threshold_analysis.csv.")

    st.markdown("**Model design**")
    st.write("Text representation: TF-IDF with unigrams and bigrams, up to 100,000 features, sublinear term frequency, and minimum document frequency of 2.")
    st.write("Classifier: Logistic Regression with class_weight='balanced' and max_iter=1000.")
    st.write("The saved pipeline performs vectorization and classification together.")

else:
    st.subheader("About this project")
    st.write("This academic prototype uses a supervised machine-learning model to screen email subject and body text for patterns associated with phishing emails.")
    st.markdown("**Dataset and evaluation**")
    st.write("The model was developed using the prepared MeAJOR dataset containing TREC5, TREC6, and TREC7 sources. The project includes random-split, duplicate-aware, and held-out-source evaluations.")
    st.markdown("**Important limitations**")
    st.markdown("""
    - A text classifier cannot independently verify sender identity, URLs, domain reputation, or attachment behavior.
    - Performance can drop when emails come from a different source or distribution than the training data.
    - A low score does not guarantee that an email is safe; a high score does not prove malicious intent.
    - The score is a model output and has not been established as a calibrated real-world probability.
    - This prototype is a screening aid, not a replacement for email security controls or human investigation.
    """)
    st.markdown("**Privacy and safety**")
    st.write("The application performs local inference. Do not paste confidential or personally sensitive emails into a shared or publicly hosted demonstration.")

st.divider()
st.caption("PhishGuard • Academic prototype • Verify suspicious messages through trusted channels before taking action.")
