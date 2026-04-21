Project Overview
.
├── data/
│   ├── raw/              # PDFs, CSVs, JSONs
│   └── processed/        # Persistent ChromaDB files
├── src/
│   ├── ingestion.py      # Logic for "Clean-Load" wrapper
│   ├── retriever.py      # Metadata filtering & search
│   └── main.py           # FastAPI/Streamlit integration
├── .cursorrules          # Strict local-only coding rules
└── project-overview.md   # This file

1. Vision
A high-performance, privacy-first Retrieval-Augmented Generation (RAG) system capable of synthesizing structured CRM data and unstructured documents. The system is engineered to run locally on resource-constrained hardware (8GB RAM) without compromising on response accuracy or groundedness.

2. Technical Strategy: 
"The Lean-RAG Approach"Due to the 8GB RAM constraint on the Intel Zenbook UX425EA, the system prioritizes memory efficiency over model size:

Model Tier: Primary use of Llama 3.2 (3B) or Phi-3.5 Mini. These models provide the best intelligence-to-RAM ratio (~2.2GB VRAM footprint).

Inference Engine: Ollama running on CPU with 4-bit quantization (q4_K_M).

Embeddings: bge-small-en-v1.5 via LlamaIndex (minimal memory footprint compared to larger HuggingFace models).

Database: ChromaDB with disk-based persistence to prevent data loss and reduce memory overhead.

3. Core Features
A. Hybrid Data ProcessingThe system handles two distinct data streams:

Unstructured (Docs/Emails): Recursive character splitting ($400$ token chunks, $10\%$ overlap).

Structured (CRM/Sales): Row-to-Text transformation. Each CRM record is treated as a discrete document with mandatory metadata (customer_id, record_type, status).

B. Grounded RetrievalSource Citations: Every answer must include a Sources: footer mapping back to the local file path.

Hallucination Guard: If the vector similarity score falls below a specific threshold (e.g., $0.4$), the system returns a standard: "I cannot find sufficient information in the local database to answer this."

C. Multi-Stage PipelineIngestion: Python-based "Clean-Load" wrapper (Regex-heavy, LLM-light).Retrieval: Metadata filtering followed by Semantic Search (Top-K = 3).

Generation: Context-injected prompt sent to the local 3B model.
