import streamlit as st
from resume_parser import extract_text_from_pdf
from analyzer import analyze_resume
from embeddings import match_resume_job

st.title("📄 LLM Resume Analyzer")

resume_file = st.file_uploader("Upload Resume (PDF)")
job_desc = st.text_area("Paste Job Description")

if st.button("Analyze"):
    if resume_file and job_desc:
        resume_text = extract_text_from_pdf(resume_file)
        structured_info = analyze_resume(resume_text)
        match_score = match_resume_job(resume_text, job_desc)

        st.subheader("🔍 Extracted Information")
        st.json(structured_info)
        st.caption(f"Analyzer mode: {structured_info.get('mode', 'openai')}")


        st.subheader("📊 Match Score")
        st.metric("Resume–Job Match", f"{match_score}%")
