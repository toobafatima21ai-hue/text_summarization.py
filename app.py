import streamlit as st
from transformers import pipeline

# Page config
st.set_page_config(
    page_title="Text Summarization App",
    layout="centered"
)

st.title("📝 Text Summarization App")
st.write("Enter a long text and get a concise summary using a pretrained NLP model.")

# Load summarization pipeline (cached to avoid reloading)
@st.cache_resource
def load_model():
    return pipeline(
        "summarization",
        model="facebook/bart-large-cnn"
    )

summarizer = load_model()

# Text input
text = st.text_area(
    "Enter text to summarize",
    height=250,
    placeholder="Paste your article, paragraph, or document here..."
)

# Summary length controls
col1, col2 = st.columns(2)
with col1:
    max_len = st.slider("Max summary length", 50, 300, 150)
with col2:
    min_len = st.slider("Min summary length", 20, 100, 50)

# Summarize button
if st.button("Summarize"):
    if len(text.strip()) == 0:
        st.warning("Please enter some text.")
    else:
        with st.spinner("Summarizing..."):
            summary = summarizer(
                text,
                max_length=max_len,
                min_length=min_len,
                do_sample=False
            )

        st.subheader("📌 Summary")
        st.success(summary[0]["summary_text"])
