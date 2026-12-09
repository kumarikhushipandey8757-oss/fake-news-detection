import os
import re
import joblib
import streamlit as st

BASE = os.path.dirname(__file__)
tfidf = joblib.load(os.path.join(BASE, "tfidf.pkl"))
model = joblib.load(os.path.join(BASE, "model.pkl"))

def clean_text(t):
    t = t.lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

st.title("Fake News Detector")
st.write("Paste a news headline or article and the model will estimate whether it looks real or fake.")

text = st.text_area("News text", height=200)

if st.button("Predict"):
    if len(text.split()) < 5:
        st.warning("Please enter a longer text (at least a few words).")
    else:
        vec = tfidf.transform([clean_text(text)])
        proba = model.predict_proba(vec)[0]
        label = int(proba.argmax())
        confidence = proba[label] * 100
        if label == 1:
            st.error(f"Looks FAKE ({confidence:.1f}% confidence)")
        else:
            st.success(f"Looks REAL ({confidence:.1f}% confidence)")

st.caption("Predictions are estimates, not proof. The model learned writing style from one dataset and does not check facts.")
