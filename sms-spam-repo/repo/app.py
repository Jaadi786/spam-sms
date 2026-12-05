"""Streamlit interface for SMS Spam Classification.

Run:  streamlit run app.py
"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from spam_classifier import DatasetLoader, SpamDetectionPipeline

st.set_page_config(page_title="SMS Spam Classification", page_icon="✉️", layout="wide")

PAGES = [
    "1. Load Dataset",
    "2. Pre-processing",
    "3. Train/Test Split",
    "4. Feature Selection",
    "5. Train & Test Classifiers",
    "6. Confusion Matrix & Accuracy",
    "7. Compare Algorithms",
    "8. Classify New SMS",
]


@st.cache_resource
def get_pipeline() -> SpamDetectionPipeline:
    """One pipeline, kept while the app is running. Each page runs its step the first time it is opened."""
    return SpamDetectionPipeline()


st.sidebar.title("SMS Spam Classification")
st.sidebar.caption("CS619 - Group S2102BEA88")
page = st.sidebar.radio("Module", PAGES)
p = get_pipeline()
st.title(page.split(". ", 1)[1])

try:  # run the step behind this page if it has not run yet (earlier steps run automatically)
    with st.spinner("Processing..."):
        if page == PAGES[0] and p.data is None:
            p.load_dataset()
        elif page == PAGES[1] and p.processed is None:
            p.preprocess()
        elif page == PAGES[2] and p.train_df is None:
            p.split_dataset()
        elif page == PAGES[3] and p.vectorizer is None:
            p.select_features()
        elif page in PAGES[4:] and not p.results:
            p.train_and_test()
except Exception as exc:  # missing file, missing columns, failed split/training
    st.error(f"Error: {exc}")
    st.stop()

if page == PAGES[0]:
    s = DatasetLoader.summary(p.data)
    c1, c2, c3 = st.columns(3)
    c1.metric("Messages (after removing duplicates)", s["rows"])
    c2.metric("Ham", s["ham"])
    c3.metric("Spam", s["spam"])
    st.subheader("Dataset preview")
    st.dataframe(p.data.head(15), width="stretch")

elif page == PAGES[1]:
    st.write("Steps: lower-case → remove punctuation → tokenize → remove stop words → lemmatize")
    st.metric("Messages after pre-processing", len(p.processed))
    st.dataframe(p.processed[["label", "text", "clean_text"]].head(15), width="stretch")

elif page == PAGES[2]:
    tr_spam = int((p.train_df["label"] == "spam").sum())
    te_spam = int((p.test_df["label"] == "spam").sum())
    c1, c2 = st.columns(2)
    c1.metric("Training set (75%)", len(p.train_df))
    c1.caption(f"Spam: {tr_spam} ({tr_spam / len(p.train_df) * 100:.1f}%)")
    c2.metric("Testing set (25%)", len(p.test_df))
    c2.caption(f"Spam: {te_spam} ({te_spam / len(p.test_df) * 100:.1f}%)")

elif page == PAGES[3]:
    sel = p.selector
    c1, c2, c3 = st.columns(3)
    c1.metric("Vocabulary size", sel.vocabulary_size_)
    c2.metric("Selected features (Best First)", len(sel.selected_features_))
    c3.metric("CFS merit", f"{sel.merit_:.3f}")
    st.write("Selected features:")
    st.write(", ".join(sel.selected_features_))

elif page == PAGES[4]:
    st.write(f"Training set: {len(p.train_df)} messages | Testing set: {len(p.test_df)} messages")
    st.subheader("Trained and tested algorithms")
    st.table(pd.DataFrame(
        [{"Algorithm": c.name, "Train time (s)": round(c.train_time_, 4),
          "Predict time (s)": round(c.predict_time_, 4)} for c in p.classifiers]
    ))

elif page == PAGES[5]:
    cols = st.columns(len(p.results))
    for col, r in zip(cols, p.results):
        with col:
            st.subheader(r.algorithm)
            st.metric("Accuracy", f"{r.accuracy * 100:.2f}%")
            st.caption(f"Error rate: {r.error_rate * 100:.2f}%  \n"
                       f"Train time: {r.train_time:.4f} s | Predict time: {r.predict_time:.4f} s")
            fig, ax = plt.subplots(figsize=(3.2, 3))
            ax.imshow(r.confusion, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    v = r.confusion[i][j]
                    ax.text(j, i, v, ha="center", va="center", fontsize=13,
                            color="white" if v > max(map(max, r.confusion)) / 2 else "black")
            ax.set_xticks([0, 1], ["ham", "spam"])
            ax.set_yticks([0, 1], ["ham", "spam"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig)

elif page == PAGES[6]:
    table = p.comparator.compare(p.results)
    st.table(table)
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh(table["Algorithm"], table["Accuracy (%)"], color="#2b6cb0")
    ax.set_xlim(90, 100)
    ax.set_xlabel("Accuracy (%)")
    for i, v in enumerate(table["Accuracy (%)"]):
        ax.text(v + 0.1, i, f"{v:.2f}%", va="center")
    ax.invert_yaxis()
    st.pyplot(fig)
    st.success(f"Best algorithm: {p.comparator.best(p.results).algorithm}")

else:
    algo = st.selectbox("Algorithm", [c.name for c in p.classifiers])
    msg = st.text_area("Enter SMS message", "WINNER!! You have won a free prize. Call 09061701461 to claim now")
    if st.button("Classify"):
        if not msg.strip():
            st.error("Please enter a message.")
        else:
            clf = next(c for c in p.classifiers if c.name == algo)
            try:
                label = p.classify_message(msg, clf)
                (st.error if label == "spam" else st.success)(f"Prediction: **{label.upper()}**")
            except ValueError as exc:
                st.error(str(exc))
