# Enterprise Document Q&A Assistant (RAG & LLM Pipeline)

Retrieval-Augmented Generation (RAG) application that ingests multi-page PDFs, indexes dense embeddings with **FAISS**, and serves source-attributed answers through a **Flask REST API**.

## Key Features
- **PDF Ingestion & Recursive Chunking:** Parses multi-page PDF documents into overlapping semantic chunks.
- **Dense Vector Indexing:** Embeds chunks using Sentence-Transformers and indexes them in FAISS for low-latency semantic retrieval.
- **Grounded Generation:** Uses context-grounded system prompts to reduce hallucinations and return source-attributed answers.
- **Flask REST API:** Clean API endpoints for document indexing and question answering.

## Tech Stack
Python | Flask | LangChain | FAISS | Sentence-Transformers | LLM APIs | Prompt Engineering

## Project Structure
- app.py — Flask REST API server
- rag_pipeline.py — Chunking, FAISS indexing & retrieval logic
- prompts.py — Grounded system prompt templates
- requirements.txt
- .env.example

## Setup
Install dependencies from requirements.txt, configure your LLM API key in .env, then run python app.py.
