Phase 1: **Environment & Local Model Setup**
Goal: Ensure the Zenbook handles the LLM load without crashing.

- [] Ollama Configuration: Install Ollama and pull llama3.2:3b and nomic-embed-text.

- [] Resource Testing: Run a basic inference test to measure RAM usage and token-per-second speed.

- [] Conda/Venv Setup: Initialize a clean Python 3.10+ environment with llama-index, fastapi, and chromadb.

- [] Cursor Rules: Finalize .cursorrules to enforce CPU-only and memory-efficient coding patterns.

Phase 2: **The "Clean-Load" Ingestion Engine**
Goal: Convert 10+ data types into a unified, queryable format.

- [] Structured Loader: Create the CSV/JSON "Entity String" transformer (flattening records into text).

- [] Unstructured Loader: Implement RecursiveCharacterTextSplitter with 400-token limits.

- [] Metadata Mapping: Build the tagging logic (source_type, customer_id, timestamp).

- [] Dirty Data Defense: Implement try-except blocks and schema validation to handle malformed files.

- [] ChromaDB Persistence: Set up a local vector store directory that saves to disk (no re-indexing on restart).

Phase 3: **Hybrid Retrieval Logic**
Goal: Create a grounded, multi-stage search process.

- [] Basic Vector Search: Connect LlamaIndex to ChromaDB for semantic retrieval.

- [] Metadata Filtering: Add "Hard Filters" (e.g., search only in type: "email") to reduce CPU load.

- [] Source Tracking: Develop the utility to return file paths and line numbers alongside retrieved chunks.

- [] Groundedness Guard: Implement a similarity threshold filter (e.g., ignore results with score < 0.35).

Phase 4: **API & Frontend Development**
Goal: A functional UI for interacting with the local data.

- [] FastAPI Backend: Create /ingest and /query endpoints with Pydantic validation.

- [] Streamlit Chat UI: Build a simple chat interface with a sidebar for data upload.

- [] Async UI Updates: Implement a "Spinner" and streaming text output to keep the UI responsive during CPU-heavy tasks.

- [] Source Citation Rendering: Create expandable "Source" cards in the UI under every LLM response.

Phase 5: **Evaluation & Optimization**
Goal: Verify accuracy and stay within 8GB RAM limits.

- [] Memory Stress Test: Monitor system RAM while processing a large (50+ files) batch.

- [] Groundedness Audit: Test the "I don't know" fallback by asking questions outside the dataset.

- [] Latency Optimization: Fine-tune num_thread settings in Ollama to match the Zenbook's CPU cores.