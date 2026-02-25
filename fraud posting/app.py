import streamlit as st
import re
import string
import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Load model & tokenizer
# -----------------------------
model = load_model("models/bilstm_model.h5")

with open("models/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

MAX_LEN = 300

# -----------------------------
# Text cleaning (MUST match training)
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Fake Job Detector (Bi-LSTM)")
st.title("🧠 Fake Job Posting Detection (Bi-LSTM)")
st.write("Paste a job description to check if it is **fraudulent or legitimate**.")

job_text = st.text_area("Job Description", height=250)

if st.button("Predict"):
    if job_text.strip() == "":
        st.warning("Please enter a job description.")
    else:
        cleaned = clean_text(job_text)
        seq = tokenizer.texts_to_sequences([cleaned])
        padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post")

        prob = model.predict(padded)[0][0]
        prediction = 1 if prob >= 0.5 else 0

        st.write(f"Prediction confidence: **{prob:.2f}**")

        if prediction == 1:
            st.error("🚨 Fraudulent Job Posting")
        else:
            st.success("✅ Legitimate Job Posting")
