import streamlit as st
import os
from src.ingestion.processor import IngestionProcessor
from src.agent.core import AEDOAgent
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="AEDO Hybrid RAG", layout="wide")

st.title("📄 AEDO: Hybrid Knowledge Base & Agent")
st.markdown("---")

@st.cache_resource
def get_processor():
    return IngestionProcessor()

@st.cache_resource
def get_agent():
    return AEDOAgent()

# Initialize components
processor = get_processor()
agent = get_agent()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar for Ingestion
with st.sidebar:
    st.header("📥 Document Ingestion")
    pdf_files = [f for f in os.listdir(".") if f.endswith(".pdf")]
    
    if not pdf_files:
        st.warning("No PDF files found in root directory.")
    else:
        st.write(f"Found {len(pdf_files)} PDFs:")
        for pdf in pdf_files:
            st.text(f"• {pdf}")
            
        if st.button("Process All Documents"):
            with st.spinner("Processing Documents (OCR + Embedding + KG)..."):
                for pdf in pdf_files:
                    success = processor.process_document(pdf)
                    if success:
                        st.success(f"Ingested {pdf}")
                    else:
                        st.info(f"Skipped {pdf} (Already exists)")
            st.success("Ingestion pipeline finished!")

    st.markdown("---")
    st.header("⚙️ Configuration")
    if os.getenv("NVIDIA_API_KEY"):
        st.success("NVIDIA API Key: Found")
    else:
        st.error("NVIDIA API Key: Missing")
        
    if os.getenv("TAVILY_API_KEY"):
        st.success("Tavily API Key: Found")
    else:
        st.warning("Tavily API Key: Missing (Online search disabled)")

# Chat Interface
st.header("💬 AI Assistant")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about the documents..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = agent.ask(prompt)
                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
            except Exception as e:
                error_msg = f"An error occurred: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Footer
st.markdown("---")
st.caption("AEDO Hybrid RAG System - Built for AI Talent Evaluation Assignment")
