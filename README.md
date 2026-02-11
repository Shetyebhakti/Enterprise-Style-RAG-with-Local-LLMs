# Multi-Department RAG System

End-to-end Retrieval-Augmented Generation (RAG) application supporting multiple departments
(AI, Pre-Sales, Network) with customized prompt behavior and isolated vector databases.

## Features
- Department-specific personas
- Independent Chroma vector stores
- PDF / DOCX / TXT ingestion
- Strict context-grounded responses
- Local LLM inference (TensorRT-LLM)

## Tech Stack
Python, Streamlit, LangChain, ChromaDB, SentenceTransformers, TensorRT-LLM

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
