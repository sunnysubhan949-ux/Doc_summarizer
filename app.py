import streamlit as st
from PyPDF2 import PdfReader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from gtts import gTTS
import os

# Page Configuration
st.set_page_config(page_title="AI Smart Document Summarizer", page_icon="📄")
st.title("📄 AI-Powered Document Summarizer & Audio Assistant")
st.write("Upload any PDF document to get an instant AI summary and audio readout.")

# 1. Load Model and Tokenizer Directly (Sabse safe aur simple tarika)
@st.cache_resource
def load_model():
    model_name = "sshleifer/distilbart-cnn-12-6"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

tokenizer, model = load_model()

# 2. File Uploader Section
uploaded_file = st.file_uploader("Upload your PDF File", type=["pdf"])

if uploaded_file is not None:
    # Read PDF text
    pdf_reader = PdfReader(uploaded_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() or ""
    
    st.subheader("Original Document Preview")
    st.text_area("Extracted Text", text[:1000] + "...", height=150)
    
    # 3. Summarize Button
    if st.button("Generate AI Summary ✨"):
        if len(text.strip()) > 50:
            with st.spinner("AI is reading and summarizing your document..."):
                # Input process karein
                inputs = tokenizer([text[:2000]], max_length=1024, return_tensors="pt", truncation=True)
                
                # Summary generate karein
                summary_ids = model.generate(inputs["input_ids"], num_beams=2, min_length=30, max_length=150)
                summary_text = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
                
                # Display Summary
                st.success("Summary Generated Successfully!")
                st.subheader("📌 Key Insights / Executive Summary")
                st.write(summary_text)
                
                # 4. Text-to-Speech Conversion
                st.subheader("🔊 Audio Summary")
                tts = gTTS(text=summary_text, lang='en')
                tts.save("summary.mp3")
                st.audio("summary.mp3", format="audio/mp3")
        else: 
            st.error("The uploaded PDF doesn't contain enough text!")