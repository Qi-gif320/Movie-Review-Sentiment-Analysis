import re
import joblib
import pandas as pd
import contractions
import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix

st.set_page_config(page_title="Movie Reviews Sentiment Analysis", page_icon="🎬", layout="centered")

MODEL_FILE = "multinomial_nb.pkl"
VECTORIZER_FILE = "tfidf_vectorizer.pkl"
RESULTS_FILE = "imdb_results_tuned.csv"
TEST_FILE = "imdb_test.csv"


def clean_text(text):
    """Stage 1: expand contractions, remove HTML tags, links, hashtags, punctuation, numbers."""
    text = text.replace("’", "'")                  # curly apostrophe ko normal karo
    text = contractions.fix(text)                  # couldn't -> could not
    text = text.replace("cannot", "can not")       # mam ka "can not" format
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"[^A-Za-z\s]", " ", text)
    return " ".join(text.split())  


# ---------- Styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {font-family:'Plus Jakarta Sans', sans-serif;}
.block-container {padding-top:2rem; max-width:860px;}
.hero {background:linear-gradient(135deg,#EEF0FF 0%,#E3F0FF 100%); border:1px solid #DDE3FA;
       border-radius:24px; padding:2.4rem 1.8rem; text-align:center; margin-bottom:1.2rem;}
.hero h1 {font-size:2.3rem; font-weight:800; color:#25285A; margin:0 0 .4rem 0; line-height:1.2;}
.hero p {color:#5B6188; font-size:1.05rem; margin:0 auto; max-width:560px;}
.card {background:#fff; border:1px solid #E6E9F5; border-radius:18px; padding:1.2rem 1.3rem;
       box-shadow:0 4px 18px rgba(79,70,229,.06); height:100%;}
.card h4 {margin:0 0 .3rem 0; color:#25285A; font-size:1.05rem;}
.card p {margin:0; color:#5B6188; font-size:.93rem;}
.result {border-radius:20px; padding:1.6rem; text-align:center; color:#fff; margin:1rem 0 .6rem 0;
         box-shadow:0 10px 26px rgba(0,0,0,.12);}
.result.pos {background:linear-gradient(135deg,#10B981,#34D399);}
.result.neg {background:linear-gradient(135deg,#EF4444,#F97316);}
.result h2 {margin:0; font-size:1.9rem; font-weight:800; color:#fff;}
.result p {margin:.3rem 0 0 0; font-size:1.05rem; color:#fff;}
div.stButton > button {border-radius:12px; font-weight:600; padding:.55rem 1rem;}
button[data-baseweb="tab"] {font-weight:600;}
</style>
""", unsafe_allow_html=True)


# ---------- Loaders ----------
@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_FILE), joblib.load(VECTORIZER_FILE)


@st.cache_data
def load_results():
    df = pd.read_csv(RESULTS_FILE)
    low = {c.lower().strip(): c for c in df.columns}

    def find(keys, pos):
        for name, original in low.items():
            if any(k in name for k in keys):
                return original
        return df.columns[pos]

    mapping = {
        "Vectorizer": find(["vector", "feature"], 0),
        "Model": find(["model", "variant", "classifier"], 1),
        "Accuracy": find(["acc"], 2),
        "Precision": find(["prec"], 3),
        "Recall": find(["rec"], 4),
        "F1": find(["f1"], 5),
    }
    out = df[list(mapping.values())].copy()
    out.columns = list(mapping.keys())
    return out, mapping


@st.cache_data
def compute_confusion():
    model, vec = load_artifacts()
    test = pd.read_csv(TEST_FILE)
    X = vec.transform(test["clean_review"].astype(str))
    y = test["label"]
    return confusion_matrix(y, model.predict(X), labels=[0, 1])


model, vectorizer = load_artifacts()

EXAMPLES = {
    "Try a positive review": "This movie was absolutely wonderful. The acting was brilliant, the story kept me hooked from start to finish, and the ending was beautiful.",
    "Try a negative review": "This was a terrible movie. The plot made no sense, the acting was awful, and I was bored the entire time. A complete waste of two hours.",
}


def set_text(value):
    st.session_state["review_text"] = value


def clear_text():
    st.session_state["review_text"] = ""


# ---------- Pages ----------
tab_home, tab_analyze, tab_perf, tab_about = st.tabs(["Home", "Analyze Review", "Model Performance", "About Project"])

with tab_home:
    st.markdown("""
    <div class="hero">
      <h1>Movie Reviews Sentiment Analysis</h1>
      <p>Paste any movie review and find out in a moment whether it sounds positive or negative.</p>
    </div>
    """, unsafe_allow_html=True)
    st.write("Sentiment analysis teaches a computer to read the feeling behind a piece of text. "
             "This app uses a Naive Bayes model trained on thousands of movie reviews. "
             "Open the **Analyze Review** tab to try it.")
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="card"><h4>Naive Bayes</h4><p>A fast, reliable classifier that works well on text.</p></div>', unsafe_allow_html=True)
    c2.markdown('<div class="card"><h4>TF-IDF</h4><p>Gives more weight to words that carry meaning.</p></div>', unsafe_allow_html=True)
    c3.markdown('<div class="card"><h4>Instant result</h4><p>Get the prediction and its confidence in one click.</p></div>', unsafe_allow_html=True)

with tab_analyze:
    st.subheader("Analyze a review")
    b1, b2 = st.columns(2)
    for col, (label, text) in zip((b1, b2), EXAMPLES.items()):
        col.button(label, on_click=set_text, args=(text,), use_container_width=True)

    review = st.text_area("Your review", key="review_text", height=190,
                          placeholder="Write or paste a movie review here...")
    st.caption(f"{len(review)} characters, {len(review.split())} words")

    a1, a2 = st.columns([3, 1])
    analyze = a1.button("Analyze Review", type="primary", use_container_width=True)
    a2.button("Clear", on_click=clear_text, use_container_width=True)

    if analyze:
        if not review.strip():
            st.warning("Write or paste a review first, then press Analyze Review.")
        else:
            with st.spinner("Analyzing..."):
                cleaned = clean_text(review)
                features = vectorizer.transform([cleaned])
                pred = model.predict(features)[0]
                probs = model.predict_proba(features)[0]
                classes = list(model.classes_)
                pos = probs[classes.index(1)] * 100
                neg = probs[classes.index(0)] * 100
            if pred == 1:
                st.markdown(f'<div class="result pos"><h2>😊 Positive review</h2><p>Confidence: {pos:.1f}%</p></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="result neg"><h2>😞 Negative review</h2><p>Confidence: {neg:.1f}%</p></div>', unsafe_allow_html=True)
            m1, m2 = st.columns(2)
            m1.metric("Positive probability", f"{pos:.1f}%")
            m2.metric("Negative probability", f"{neg:.1f}%")
            st.progress(int(round(pos)))
            with st.expander("See how the review was processed"):
                st.write(cleaned if cleaned else "(nothing left after cleaning)")

with tab_perf:
    st.subheader("Model performance")
    try:
        results, mapping = load_results()
        is_final = (results["Model"].astype(str).str.contains("multinomial", case=False)
                    & results["Vectorizer"].astype(str).str.contains("tf", case=False))
        if is_final.any():
            final = results[is_final].iloc[0]
            st.markdown("**Selected final model: Multinomial Naive Bayes with TF-IDF**")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Accuracy", f"{final['Accuracy']:.2f}")
            k2.metric("Precision", f"{final['Precision']:.2f}")
            k3.metric("Recall", f"{final['Recall']:.2f}")
            k4.metric("F1-score", f"{final['F1']:.2f}")

        st.markdown("**All tested models**")
        st.dataframe(results, use_container_width=True, hide_index=True)

        plot_df = results.copy()
        plot_df["Setup"] = plot_df["Model"].astype(str) + " + " + plot_df["Vectorizer"].astype(str)
        long = plot_df.melt(id_vars="Setup", value_vars=["Accuracy", "Precision", "Recall", "F1"],
                            var_name="Metric", value_name="Score")
        fig = px.bar(long, x="Setup", y="Score", color="Metric", barmode="group",
                     color_discrete_sequence=["#4F46E5", "#38BDF8", "#A78BFA", "#34D399"])
        fig.update_layout(template="plotly_white", xaxis_title=None, legend_title=None,
                          margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Columns read from the results file"):
            st.write(mapping)
    except Exception as e:
        st.error(f"Could not load the results file ({RESULTS_FILE}). Details: {e}")

    st.markdown("**Confusion matrix of the final model (test data)**")
    try:
        cm = compute_confusion()
        fig2 = px.imshow(cm, text_auto=True, color_continuous_scale=["#EEF0FF", "#4F46E5"],
                         x=["Predicted negative", "Predicted positive"],
                         y=["Actual negative", "Actual positive"])
        fig2.update_layout(template="plotly_white", coloraxis_showscale=False, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig2, use_container_width=True)
    except Exception as e:
        st.error(f"Could not compute the confusion matrix ({TEST_FILE}). Details: {e}")

with tab_about:
    st.subheader("About this project")
    st.markdown("""
**What is sentiment analysis?** It is the task of deciding whether a piece of text expresses a positive or a negative opinion.

**Data.** A movie review dataset where every review is labeled positive or negative.

**Text preprocessing.** Reviews are cleaned before training: lowercase text, removal of HTML tags and symbols, and tidy spacing. New reviews go through the same cleaning before prediction.

**TF-IDF.** Turns each review into numbers by weighing how important each word is in that review compared with all other reviews.

**Four Naive Bayes variants.** Multinomial, Bernoulli, Complement and Gaussian were trained and tuned, then compared on the same test data.

**Why Multinomial Naive Bayes?** With TF-IDF features it gave the best results in the experiments, so it powers this app (alpha = 5.0).

**Technologies.** Python, Pandas, NumPy, NLTK, Scikit-learn, Plotly and Streamlit.
    """)
    st.caption("Known limitation: Naive Bayes reads words independently, so sarcasm and negations such as 'not bad' can be misread.")