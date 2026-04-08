import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import pandas as pd
import plotly.graph_objects as go
import time

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SentimentIQ",
    page_icon="📊",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
    background-color: #0d0f14 !important;
    font-family: 'DM Sans', sans-serif !important;
    color: #e2e8f0 !important;
}
[data-testid="stHeader"]         { background: transparent !important; }
[data-testid="stSidebar"]        { display: none !important; }
[data-testid="collapsedControl"] { display: none !important; }
#MainMenu, footer, header        { visibility: hidden !important; }
[data-testid="stToolbar"]        { display: none !important; }

.main .block-container {
    max-width: 780px !important;
    padding: 3rem 2rem 5rem !important;
    margin: 0 auto !important;
}

/* Textarea */
.stTextArea textarea {
    background: #13161f !important;
    border: 1px solid #1e2330 !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.93rem !important;
    line-height: 1.75 !important;
    padding: 1rem 1.15rem !important;
    resize: none !important;
}
.stTextArea textarea:focus {
    border-color: #38bdf8 !important;
    box-shadow: 0 0 0 3px rgba(56,189,248,0.08) !important;
}
.stTextArea textarea::placeholder { color: #2d3650 !important; }
.stTextArea label { display: none !important; }

/* Button */
.stButton > button {
    width: 100% !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    background: #38bdf8 !important;
    color: #0a0c10 !important;
    border: none !important;
    border-radius: 7px !important;
    padding: 0.7rem 1.5rem !important;
    letter-spacing: 0.01em;
    transition: background 0.15s ease, transform 0.1s ease !important;
}
.stButton > button:hover {
    background: #7dd3fc !important;
    transform: translateY(-1px) !important;
}

/* Warning/info */
[data-testid="stAlert"] {
    background: #13161f !important;
    border: 1px solid #1e2330 !important;
    border-radius: 8px !important;
    color: #94a3b8 !important;
}
</style>
""", unsafe_allow_html=True)


# ── NLTK ───────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def init_nltk():
    nltk.download('stopwords', quiet=True)

init_nltk()


# ── Load model + vectorizer ────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_artifacts():
    with open('trained_model.sav', 'rb') as f:
        model = pickle.load(f)
    with open('vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_artifacts()


# ── Preprocessing + prediction ─────────────────────────────────────────────────
_stemmer = PorterStemmer()

def preprocess(text: str) -> str:
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower().split()
    text = [_stemmer.stem(w) for w in text if w not in stopwords.words('english')]
    return ' '.join(text)

def predict(text: str) -> dict:
    cleaned  = preprocess(text)
    vec      = vectorizer.transform([cleaned])
    pred     = model.predict(vec)[0]
    proba    = model.predict_proba(vec)[0]
    return {
        "sentiment":     int(pred),
        "confidence":    round(max(proba) * 100, 1),
        "positive_prob": round(proba[1] * 100, 1),
        "negative_prob": round(proba[0] * 100, 1),
        "cleaned":       cleaned,
    }


# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-bottom:2.5rem; padding-bottom:1.75rem; border-bottom:1px solid #1e2330;">
    <div style="display:inline-block; font-size:0.68rem; font-family:'DM Mono',monospace;
                color:#38bdf8; background:rgba(56,189,248,0.08); border:1px solid rgba(56,189,248,0.18);
                padding:0.2rem 0.6rem; border-radius:4px; margin-bottom:0.8rem;
                letter-spacing:0.07em; text-transform:uppercase;">
        NLP · LinearSVC · TF-IDF
    </div>
    <h1 style="font-size:1.7rem; font-weight:600; color:#f1f5f9;
               letter-spacing:-0.02em; margin-bottom:0.3rem; font-family:'DM Sans',sans-serif;">
        Twitter Sentiment Analysis
    </h1>
    <p style="font-size:0.85rem; color:#475569; font-family:'DM Sans',sans-serif;">
        Trained on 1.6 million tweets · Sentiment140 dataset · ~78% test accuracy
    </p>
</div>
""", unsafe_allow_html=True)


# ── Input ──────────────────────────────────────────────────────────────────────
st.markdown("""
<p style="font-size:0.72rem; font-family:'DM Mono',monospace; color:#475569;
          text-transform:uppercase; letter-spacing:0.09em; margin-bottom:0.6rem;">
    Input Text
</p>
""", unsafe_allow_html=True)

text_input = st.text_area(
    "text",
    placeholder="Paste any tweet or text here…",
    height=150,
    max_chars=1000,
    label_visibility="collapsed"
)

# Character counter
char_len   = len(text_input)
cnt_color  = "#f59e0b" if char_len > 900 else "#2d3650"
st.markdown(f"""
<p style="font-size:0.72rem; font-family:'DM Mono',monospace; color:{cnt_color};
          text-align:right; margin-top:0.35rem; margin-bottom:1rem;">
    {char_len} / 1000
</p>
""", unsafe_allow_html=True)

run_btn = st.button("Run Analysis")


# ── Results ────────────────────────────────────────────────────────────────────
if run_btn:
    if not text_input.strip():
        st.warning("Please enter some text to analyze.")
    else:
        with st.spinner("Analyzing…"):
            time.sleep(0.2)
            r = predict(text_input)

        is_pos     = r["sentiment"] == 1
        label      = "Positive" if is_pos else "Negative"
        icon       = "↑" if is_pos else "↓"
        accent     = "#22c55e" if is_pos else "#f43f5e"
        border_clr = "#22c55e" if is_pos else "#f43f5e"

        # ── Sentiment label + confidence ──
        st.markdown(f"""
        <div style="margin-top:2rem; margin-bottom:1.5rem;
                    padding:1.6rem 1.8rem;
                    background:#13161f;
                    border:1px solid #1e2330;
                    border-left:3px solid {border_clr};
                    border-radius:10px;">
            <div style="font-size:1.35rem; font-weight:600; color:{accent};
                        font-family:'DM Sans',sans-serif; margin-bottom:0.3rem;">
                {icon} {label} Sentiment
            </div>
            <div style="font-size:0.8rem; color:#475569; font-family:'DM Mono',monospace;">
                model confidence: {r['confidence']}%
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Three metric cards ──
        col1, col2, col3 = st.columns(3)

        def metric_card(col, label, value, color="#f1f5f9"):
            col.markdown(f"""
            <div style="background:#13161f; border:1px solid #1e2330; border-radius:8px;
                        padding:1.1rem 1.2rem; text-align:center;">
                <div style="font-size:0.68rem; font-family:'DM Mono',monospace; color:#475569;
                            text-transform:uppercase; letter-spacing:0.09em; margin-bottom:0.45rem;">
                    {label}
                </div>
                <div style="font-size:1.6rem; font-weight:600; font-family:'DM Mono',monospace;
                            color:{color};">
                    {value}%
                </div>
            </div>
            """, unsafe_allow_html=True)

        metric_card(col1, "Confidence",    r['confidence'],    "#f1f5f9")
        metric_card(col2, "Positive Score", r['positive_prob'], "#22c55e")
        metric_card(col3, "Negative Score", r['negative_prob'], "#f43f5e")

        # ── Plotly gauge chart ──
        st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

        fig = go.Figure(go.Indicator(
            mode  = "gauge+number",
            value = r["positive_prob"],
            number = {
                "suffix": "%",
                "font":   {"size": 28, "color": "#f1f5f9", "family": "DM Mono, monospace"},
            },
            title = {
                "text": "Positive Probability",
                "font": {"size": 13, "color": "#475569", "family": "DM Sans, sans-serif"},
            },
            gauge = {
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": "#1e2330",
                    "tickfont":  {"color": "#475569", "size": 10, "family": "DM Mono, monospace"},
                },
                "bar":             {"color": accent, "thickness": 0.22},
                "bgcolor":         "#0d0f14",
                "borderwidth":     0,
                "steps": [
                    {"range": [0,  50], "color": "#1a1e2a"},
                    {"range": [50, 100], "color": "#151822"},
                ],
                "threshold": {
                    "line":      {"color": accent, "width": 2},
                    "thickness": 0.7,
                    "value":     r["positive_prob"],
                },
            },
        ))

        fig.update_layout(
            paper_bgcolor = "#13161f",
            plot_bgcolor  = "#13161f",
            height        = 280,
            margin        = dict(t=60, b=20, l=40, r=40),
            font          = dict(family="DM Sans, sans-serif", color="#e2e8f0"),
        )

        st.plotly_chart(fig, use_container_width=True)

        # ── Horizontal bar ──
        st.markdown(f"""
        <div style="background:#13161f; border:1px solid #1e2330; border-radius:8px;
                    padding:1.3rem 1.5rem; margin-top:0.5rem;">
            <div style="display:flex; justify-content:space-between; align-items:center;
                        margin-bottom:0.6rem;">
                <span style="font-size:0.72rem; font-family:'DM Mono',monospace; color:#22c55e;">
                    Positive &nbsp; {r['positive_prob']}%
                </span>
                <span style="font-size:0.72rem; font-family:'DM Mono',monospace; color:#f43f5e;">
                    {r['negative_prob']}% &nbsp; Negative
                </span>
            </div>
            <div style="height:7px; background:#1e2330; border-radius:99px; overflow:hidden;">
                <div style="height:100%; width:{r['positive_prob']}%;
                            background: linear-gradient(90deg, #22c55e, #4ade80);
                            border-radius:99px;">
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Preprocessed tokens ──
        st.markdown(f"""
        <div style="background:#0d0f14; border:1px solid #1e2330; border-radius:7px;
                    padding:0.9rem 1.1rem; margin-top:1rem;">
            <div style="font-size:0.65rem; font-family:'DM Mono',monospace; color:#2d3650;
                        text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.5rem;">
                Preprocessed Token Stream
            </div>
            <div style="font-size:0.78rem; font-family:'DM Mono',monospace; color:#3d4d6a;
                        line-height:1.7; word-break:break-all;">
                {r['cleaned'] if r['cleaned'] else '<span style="color:#2d3650">— empty after preprocessing —</span>'}
            </div>
        </div>
        """, unsafe_allow_html=True)


# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-top:4rem; padding-top:1.5rem; border-top:1px solid #1e2330;
            display:flex; justify-content:space-between;">
    <span style="font-size:0.72rem; color:#1e2330; font-family:'DM Mono',monospace;">
        SentimentIQ · Logistic Regression + TF-IDF
    </span>
    <span style="font-size:0.72rem; color:#1e2330; font-family:'DM Mono',monospace;">
        Sentiment140 · 1.6M Tweets
    </span>
</div>
""", unsafe_allow_html=True)
