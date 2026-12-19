"""Demo: paste an essay, pick a topic, get a score and feedback.

Run with: streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st

from aes.config import SCORE_RANGE, TOPIC
from aes.data import clean_text, load_split, unscale
from aes.features import feature_frame, misspelled_words
from aes.predictors import LABELS, available, load

# feature -> (quality, what it measures, True if higher is better,
#             advice when the essay is in the weakest quarter of its topic)
FEEDBACK = {
    "log_words": ("Length", "Number of words", True,
                  "Develop your ideas further. Most essays on this topic are longer."),
    "misspelled_rate": ("Grammar", "Words spelled correctly", False,
                        "Check your spelling."),
    "lowercase_start_rate": ("Grammar", "Sentences starting with a capital", False,
                             "Start every sentence with a capital letter."),
    "root_ttr": ("Vocabulary", "Variety of words", True,
                 "You repeat the same words often. Try some alternatives."),
    "long_word_rate": ("Vocabulary", "Use of longer words", True,
                       "Use more precise words where they fit."),
    "connective_rate": ("Coherence", "Linking words", True,
                        "Link your ideas with words such as because, however or finally."),
    "argument_rate": ("Argument", "Reasons and evidence phrases", True,
                      "Support your points with reasons, examples or quotes."),
}


@st.cache_resource
def get_model(name):
    return load(name)


@st.cache_data
def reference():
    """Training essays are the comparison group; samples come from unseen test essays."""
    train, _, test = load_split()
    frame = feature_frame(train["text"])
    frame["essay_set"] = train["essay_set"]
    return frame, test


st.set_page_config(page_title="Essay Scoring", layout="wide")
st.title("Automated Essay Scoring")
st.caption("Predicts the score a human grader would give. It only knows the eight topics below, "
           "and it can be wrong, so it should support a teacher and never replace one.")

names = available()
if not names:
    st.error("No trained models found in models/. Run the training scripts first.")
    st.stop()
ref, unseen = reference()
left, right = st.columns([3, 2])
with left:
    topic = st.selectbox("Topic", list(TOPIC), format_func=lambda p: f"{p}. {TOPIC[p]}")
    order = ["transformer", "lstm", "gru", "rnn", "hmm", "features", "length"]
    name = st.selectbox("Model", [n for n in order if n in names], format_func=LABELS.get)
    if st.button("Load a sample student essay"):
        sample = unseen[unseen["essay_set"] == topic].sample(1).iloc[0]
        st.session_state["essay"] = sample["text"]
        st.session_state["sample"] = (sample["text"], int(sample["score"]))
    essay = st.text_area("Essay", key="essay", height=340)
    go = st.button("Score essay", type="primary")

if go:
    text = clean_text(essay)
    if len(text.split()) < 20:
        right.warning("Please enter at least 20 words.")
        st.stop()
    value = float(get_model(name).predict([text], [topic])[0])
    low, high = SCORE_RANGE[topic]
    with right:
        st.metric("Predicted score", f"{unscale(value, topic)} / {high}",
                  help=f"This topic is graded from {low} to {high}.")
        st.progress(value)
        known_text, known_score = st.session_state.get("sample", ("", None))
        if known_text == essay:
            st.write(f"The human graders gave this essay **{known_score}**. "
                     "The model did not see it during training.")
        st.subheader("Compared with other essays on this topic")
        same = ref[ref["essay_set"] == topic]
        mine = feature_frame([text]).iloc[0]
        rows, advice = [], []
        for feature, (quality, label, higher_is_better, tip) in FEEDBACK.items():
            others = same[feature].to_numpy()
            rank = np.mean(others < mine[feature]) + 0.5 * np.mean(others == mine[feature])
            rank = rank if higher_is_better else 1 - rank
            rows.append({"Quality": quality, "Measure": label, "Better than": rank * 100})
            if rank < 0.25:
                advice.append(tip)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            "Better than": st.column_config.ProgressColumn(
                format="%.0f%%", min_value=0, max_value=100)})
        st.subheader("Suggestions")
        for tip in advice or ["No weak spots on these measures."]:
            st.write("- " + tip)
        wrong = list(dict.fromkeys(misspelled_words(text)))[:15]
        if wrong:
            st.write("Possible misspellings: " + ", ".join(wrong))
        st.caption("The suggestions come from the handcrafted measures. They describe the essay and "
                   "do not explain how a neural model reached its score.")
