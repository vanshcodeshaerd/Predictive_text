"""
app.py — NeuralType 2.3 (Streamlit-native mode)
================================================
Runs PredictionEngine directly in-process for deployment-friendly behavior.
"""

import time

import streamlit as st

from engine import PredictionEngine

st.set_page_config(page_title="NeuralType 2.3", page_icon="⌨", layout="wide")


@st.cache_resource(show_spinner=True)
def load_engine() -> PredictionEngine:
    """Create one shared engine instance per Streamlit process."""
    return PredictionEngine()


def apply_suggestion(text: str, suggestion: str) -> str:
    """Replace current partial word with selected suggestion."""
    last_space = text.rfind(" ")
    return ("" if last_space == -1 else text[: last_space + 1]) + suggestion + " "


st.markdown(
    """
<style>
    .stApp { background-color: #0d1117; color: #f0f6fc; }
    .title-gradient {
        background: linear-gradient(135deg, #58a6ff 0%, #bc8cff 50%, #f778ba 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 5px;
    }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown('<div class="title-gradient">NeuralType 2.3</div>', unsafe_allow_html=True)
st.caption("Deployment-safe Streamlit app: no separate API process required.")

user_id = st.sidebar.selectbox("User Profile", [f"user_{i}" for i in range(1, 6)], index=0)

try:
    engine = load_engine()
    st.success("Engine status: READY")
except Exception as exc:  # pragma: no cover
    st.error(f"Engine initialization failed: {exc}")
    st.stop()

if "editor_text" not in st.session_state:
    st.session_state.editor_text = ""
if "last_latency_ms" not in st.session_state:
    st.session_state.last_latency_ms = 0.0
if "suggestions" not in st.session_state:
    st.session_state.suggestions = []

st.session_state.editor_text = st.text_area(
    "Type here",
    value=st.session_state.editor_text,
    height=220,
    placeholder="Type text to get top-5 predictions.",
)

current_text = st.session_state.editor_text
if current_text.strip():
    start = time.perf_counter()
    st.session_state.suggestions = engine.predict(current_text, user_id=user_id, k=5)
    st.session_state.last_latency_ms = (time.perf_counter() - start) * 1000
else:
    st.session_state.suggestions = []

stats = engine.get_stats()
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Latency (ms)", f"{st.session_state.last_latency_ms:.2f}")
with col2:
    st.metric("Cache Hit Rate", f"{stats['cache']['hit_rate_pct']:.2f}%")
with col3:
    st.metric("Vocabulary Size", f"{stats['vocab_size']:,}")

st.subheader("Suggestions")
if not st.session_state.suggestions:
    st.info("No suggestions yet. Start typing to trigger prediction.")
else:
    for idx, item in enumerate(st.session_state.suggestions):
        c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
        with c1:
            st.write(f"**{item.word}**")
        with c2:
            st.write(f"source: `{item.source}`")
        with c3:
            st.write(f"score: `{item.total_score:.4f}`")
        with c4:
            if st.button("Use", key=f"use_{idx}_{item.word}_{user_id}"):
                st.session_state.editor_text = apply_suggestion(st.session_state.editor_text, item.word)
                engine.learn(user_id=user_id, selected_word=item.word)
                st.rerun()
