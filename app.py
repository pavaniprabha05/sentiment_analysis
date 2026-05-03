import streamlit as st
import torch
import pandas as pd
import sqlite3
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from aspect_extractor import extract_aspects
from database import insert_result

# Load model
model = AutoModelForSequenceClassification.from_pretrained("model/")
tokenizer = AutoTokenizer.from_pretrained("model/")
model.eval()

st.set_page_config(layout="wide")
st.title("📊 Aspect-Based Sentiment Analysis Dashboard")

text = st.text_area("Enter Review")

if st.button("Analyze"):
    aspects = extract_aspects(text)

    results = []

    for aspect in aspects:
        combined = text + " [SEP] " + aspect

        inputs = tokenizer(combined, return_tensors="pt", truncation=True, padding=True)

        with torch.no_grad():
            outputs = model(**inputs)

        probs = torch.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs).item()
        confidence = probs[0][pred].item()

        sentiment_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
        sentiment = sentiment_map[pred]

        insert_result(text, aspect, sentiment, confidence)

        results.append((aspect, sentiment, confidence))

    df = pd.DataFrame(results, columns=["Aspect", "Sentiment", "Confidence"])
    st.dataframe(df)

# Analytics
st.subheader("📈 Past Results")

conn = sqlite3.connect("results.db")
data = pd.read_sql("SELECT * FROM results", conn)

if not data.empty:
    st.bar_chart(data["sentiment"].value_counts())
    st.dataframe(data.tail(10))