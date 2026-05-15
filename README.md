# AEDO: End-to-End Hybrid RAG System

AEDO (Advanced Extraction & Document Orchestration) is a production-grade RAG system built for an HR evaluation assignment. It ingests scanned and digital PDFs into a **Hybrid Knowledge Base (Vector + Graph)** and provides an agentic chat interface with online search fallback and full provenance.

## 🚀 Key Features
- **Hybrid Ingestion Strategy:**
    - **Fast Path:** Native text extraction via `PyMuPDF`.
    - **Robust Fallback:** Deep-learning based OCR via `EasyOCR` (supports English & Arabic).
- **Hybrid Knowledge Base:**
    - **Semantic Search:** ChromaDB with NVIDIA Nemotron embeddings.
    - **Relationship Reasoning:** Kuzu Graph DB for entity-link analysis.
- **Agentic Intelligence:** LangGraph-powered ReAct agent for tool-calling and multi-source reasoning.
- **Explainable AI:** Strict provenance with citations (Document, Page, Chunk) for Every internal answer.
- **Online Fallback:** Integrated Tavily search for real-time information retrieval.

## 🛠️ System Architecture
1. **Ingestion:** PDF -> Native/EasyOCR Extraction -> Recursive Character Chunking -> KG Triple Extraction (LLM) -> Storage.
2. **Retrieval:** Query -> Vector Similarity Search + Graph Neighbor Expansion -> Context Re-ranking.
3. **Agent:** Augmented Context -> LLM Answer Generation with Citations -> Streamlit UI.

## 📦 Deliverables & Setup

### 1. Prerequisites
- **NVIDIA API Key** (for LLM, Embeddings, and KG extraction).
- **Tavily API Key** (for online search fallback).

### 2. Local Setup
1. **Prepare Environment:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Configure API Keys:**
   Create a `.env` file in the root directory:
   ```bash
   NVIDIA_API_KEY=your_nvidia_key_here
   TAVILY_API_KEY=your_tavily_key_here
   ```
3. **Run Application:**
   ```bash
   streamlit run app.py
   ```

### 3. Docker Deployment (Recommended)
The system is fully containerized for easy evaluation.
1. **Build Image:**
   ```bash
   docker build -t aedo-rag .
   ```
2. **Run Container:**
   ```bash
   docker run -p 8501:8501 --env-file .env aedo-rag
   ```

## 🎥 Demo Walkthrough
1. **Dashboard:** Monitor ingestion status and process documents in batches.
2. **Natural Querying:** "Based on pdf_a, what are the primary revenue drivers?"
3. **Arabic Support:** "Summarize the Arabic document provided."
4. **Tool Use:** "Check online for the latest news on [Topic from PDF]."

## 🛡️ Robustness
- **Deduplication:** File hashing prevents redundant processing.
- **In-Memory OCR:** No temporary file artifacts; high-speed processing.
- **Singleton DB:** Safe concurrent access patterns for Streamlit.
