import re
import joblib
import streamlit as st

st.set_page_config(page_title="IMDB Review Analyzer", page_icon="🎬", layout="centered")

# ---------- Custom CSS ----------
st.markdown("""
<style>
.hero {text-align:center; padding:1.5rem 0 0.5rem 0;}
.hero h1 {font-size:2.6rem; margin-bottom:0;}
.hero span {color:#F5C518;}
.hero p {color:#9aa0b4; font-size:1.05rem;}
.result-card {padding:1.5rem; border-radius:16px; text-align:center; margin-top:1rem; color:white;}
.positive {background:linear-gradient(135deg,#11998e,#38ef7d);}
.negative {background:linear-gradient(135deg,#cb2d3e,#ef473a);}
.result-card h2 {margin:0; font-size:2rem;}
.result-card p {margin:0.3rem 0 0 0; font-size:1.1rem;}
div.stButton > button {width:100%; border-radius:10px; font-weight:600;}
</style>
<div class="hero">
  <h1>🎬 <span>IMDB</span> Review Analyzer</h1>
  <p>Paste a movie review and the Naive Bayes model will tell you if it is positive or negative.</p>
</div>
""", unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("About")
    st.write("**Model:** Multinomial Naive Bayes")
    st.write("**Dataset:** IMDB Movie Reviews")
    st.write("**Task:** Binary sentiment classification")
    st.caption("AI Course Project")

# ---------- Load model ----------
@st.cache_resource
def load_artifacts():
    model = joblib.load("multinomial_nb.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")   # same one used in training
    return model, vectorizer

model, vectorizer = load_artifacts()

def clean_text(text):
    # REPLACE with the exact cleaning from your step1/step2 scripts
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

# ---------- Example buttons ----------
EXAMPLES = {
    "😊 Positive example": "This movie was absolutely wonderful. The acting was brilliant and the story kept me hooked till the end.",
    "😞 Negative example": "This was a terrible movie. The plot made no sense and I was bored the entire time. A complete waste of time.",
}

def set_example(text):
    st.session_state["review_text"] = text

st.write("**Try an example:**")
c1, c2 = st.columns(2)
for col, (label, text) in zip((c1, c2), EXAMPLES.items()):
    col.button(label, on_click=set_example, args=(text,))

# ---------- Input ----------
tab1, tab2 = st.tabs(["✍️ Type a review", "📁 Upload a file"])

with tab1:
    typed = st.text_area("Your review", key="review_text", height=180,
                         placeholder="Write or paste a movie review here...")

with tab2:
    uploaded = st.file_uploader("Upload a .txt file", type=["txt"])

review = typed
if uploaded is not None:
    review = uploaded.read().decode("utf-8")
    st.info("Using the uploaded file.")

# ---------- Prediction ----------
if st.button("🔍 Analyze Sentiment", type="primary"):
    if not review.strip():
        st.warning("Please enter or upload a review first.")
    else:
        features = vectorizer.transform([clean_text(review)])
        pred = model.predict(features)[0]
        probs = dict(zip(model.classes_, model.predict_proba(features)[0]))
        pos, neg = probs[1] * 100, probs[0] * 100   # assumes labels 1 = positive, 0 = negative

        if pred == 1:
            st.markdown(f'<div class="result-card positive"><h2>😊 Positive Review</h2><p>Confidence: {pos:.1f}%</p></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="result-card negative"><h2>😞 Negative Review</h2><p>Confidence: {neg:.1f}%</p></div>', unsafe_allow_html=True)

        st.write("")
        m1, m2 = st.columns(2)
        m1.metric("Positive probability", f"{pos:.1f}%")
        m2.metric("Negative probability", f"{neg:.1f}%")
        st.progress(int(pos), text="Positive vs Negative balance")