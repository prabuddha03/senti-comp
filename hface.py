# app.py
import streamlit as st
from transformers import pipeline

st.title("🧠 DistilBERT Sentiment Analyzer")

@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

analyzer = load_model()

text = st.text_area("Enter your text:", "I love working with Hugging Face models!")

if st.button("Analyze"):
    with st.spinner("Analyzing..."):
        result = analyzer(text)[0]
        st.write(f"**Label:** {result['label']}")
        st.write(f"**Confidence:** {result['score']:.2f}")
