import os
import streamlit as st
from dotenv import load_dotenv

from main import run_research_agent

load_dotenv()

st.set_page_config(page_title="AI Research Agent", page_icon="🤖", layout="wide")

st.title("🤖 AI Research Agent")
st.write("Search, filter, summarize, and synthesize research from arXiv and the web. Now with memory.")

with st.sidebar:
    st.header("Settings")
    groq_key = st.text_input("GROQ_API_KEY", os.getenv("GROQ_API_KEY") or "", type="password")
    serp_key = st.text_input("SERPAPI_KEY", os.getenv("SERPAPI_KEY") or "", type="password")
    if st.button("Save Keys"):
        if groq_key:
            os.environ["GROQ_API_KEY"] = groq_key
        if serp_key:
            os.environ["SERPAPI_KEY"] = serp_key
        st.success("Keys saved for this session.")

query = st.text_area("Research question", placeholder="e.g., What are the latest findings on quantum computing noise reduction techniques?", height=100)

col1, col2 = st.columns([1, 3])

with col1:
    run_btn = st.button("Run Research")

with col2:
    st.info("The agent will recall similar past reports from memory, search arXiv and the web, filter and summarize sources, and synthesize a final report with citations.")

if run_btn:
    if not query.strip():
        st.warning("Please enter a research question.")
    elif not os.getenv("GROQ_API_KEY"):
        st.error("GROQ_API_KEY is required. Add it in the sidebar.")
    else:
        with st.spinner("Running research agent..."):
            report = run_research_agent(query.strip())
        st.subheader("📄 Final Report")
        st.markdown(report)
        st.download_button("Download Report", report, file_name="research_report.md")


