# assist

**assist** is a **local hybrid RAG** workspace: ChromaDB + LlamaIndex for retrieval, **Ollama** for embeddings and chat, optional **CrewAI** agents that share the same vector store. Application code lives in this directory; repository-wide notes are under `Documentation/`.

Built with [AgentStack](https://github.com/agentstack-ai/agentstack) / CrewAI markers (`agentstack.json`).

---

## Prerequisites

| Requirement | Notes |
|-------------|--------|
| **Python** | `3.10`–`3.13` (see `pyproject.toml`). |
| **[Poetry](https://python-poetry.org/docs/#installation)** | Used for dependencies and scripts. |
| **[Ollama](https://ollama.com/)** | Must be running locally (default `http://localhost:11434`). |

Optional:

- **Git** — if you clone the parent repo rather than working from a copy.
- **AgentStack CLI** — only if you use `agentstack generate` workflows (see [AgentStack / Crew](#agentstack--crew)).

---

## 1. Install the Python environment

From the **`assist/`** directory (the folder that contains `pyproject.toml`):

```bash
poetry install
```

This creates a virtualenv and installs Chroma, LlamaIndex, Ollama clients, CrewAI, FastAPI, Uvicorn, and related libraries.

Activate the shell (optional but convenient):

```bash
poetry shell
```

---

## 2. Configure Ollama models

The stack expects Ollama to serve **two** kinds of models:

1. **Embeddings** — default **`nomic-embed-text`** (used by `src/database/vector_store.py` via LlamaIndex `OllamaEmbedding`).
2. **Chat** — default **`qwen3-coder:30b`** for the HTTP `/api/ask` path in `src/server.py` (`OLLAMA_MODEL` constant).

Pull the embedding model (required for ingestion and search):

```bash
ollama pull nomic-embed-text
```

Pull a chat model. The repo default is large; pick one that fits your GPU/RAM, then align `OLLAMA_MODEL` in `src/server.py` if you use something other than `qwen3-coder:30b`:

```bash
ollama pull qwen3-coder:30b
# or, for lighter machines, e.g.:
# ollama pull llama3.2
```

Start (or ensure) the Ollama daemon is listening on **`http://localhost:11434`**. The embedding and chat code use that host unless you change the constants in `vector_store.py` / `server.py`.

---

## 3. Environment variables (optional)

Copy the example file and edit values as needed:

```bash
cp .env.example .env
```

`.env.example` includes placeholders for **AgentOps** / **OpenAI** keys used by some CrewAI or observability paths. The **core RAG pipeline** (Chroma + Ollama embeddings + local chat in `server.py`) does not require cloud API keys for the paths wired in this package’s own modules.

**Chroma persist directory** — by default vectors are stored under:

`assist/data/processed/chroma/`

Override with:

```bash
set CHROMA_PERSIST_DIR=C:\path\to\your\chroma   # Windows PowerShell/cmd example
# export CHROMA_PERSIST_DIR=/path/to/your/chroma  # Unix
```

Implementation: `src/database/paths.py`.

---

## 4. Build the vector index (ingestion)

Ingest sample data under `assist/data/` (CRM CSVs, tickets, emails, sales notes, policy/FAQ `.txt` files, etc.) into the Chroma collection **`company_knowledge`**:

```bash
poetry run ingest-all
```

This resets the store at the configured persist path and reloads from disk. For a lighter check after Ollama is up:

```bash
poetry run vector-store-smoke
```

After ingestion, the FastAPI app can also trigger a full reindex via **`POST /api/reindex`** (see below).

---

## 5. Run the FastAPI RAG server + UI

From **`assist/`**:

```bash
poetry run python src/server.py
```

Then open **[http://localhost:8000](http://localhost:8000)** for the bundled static UI.

Useful endpoints:

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/` | HTML UI |
| `GET` | `/api/status` | Chunk count, indexing flag, persist path |
| `POST` | `/api/query` | Hybrid retrieval only (scores + text) |
| `POST` | `/api/ask` | Retrieval + Ollama chat with grounded prompt |
| `POST` | `/api/reindex` | Wipe persist dir and re-ingest |

The server binds **`0.0.0.0:8000`** (see `src/server.py`).

---

## 6. Run the CrewAI crew (optional)

Agents and tasks are defined in `src/config/agents.yaml` and `src/config/tasks.yaml`. The researcher can use **`RAGSearchTool`** against the same Chroma index as the API.

From **`assist/`** (recommended — Python puts `src/` on the module path when you run the script by path):

```bash
poetry run python src/main.py
```

Alternatively, from **`assist/`**:

```bash
poetry run crewai run
```

If you see `ModuleNotFoundError` for `crew` or `database`, ensure the working directory is **`assist/`** and you are using one of the commands above (not `python main.py` from the repo root without adjusting paths).

CrewAI extras (from upstream docs):

- Replay: `crewai replay <task_id>`
- Reset memory: `crewai reset-memory`

Configure provider keys in `.env` if your `agents.yaml` uses cloud LLMs.

---

## 7. Project layout (quick reference)

```text
assist/
├── pyproject.toml          # Poetry deps + scripts
├── poetry.lock
├── .env.example            # Copy to .env
├── agentstack.json         # framework: crewai
├── data/                   # Sample corpora (CSV, JSON, TXT)
│   └── processed/chroma/   # Default Chroma persist (created at runtime)
└── src/
    ├── main.py             # Crew entry
    ├── server.py           # FastAPI app
    ├── crew.py
    ├── config/             # agents.yaml, tasks.yaml
    ├── database/           # Chroma + LlamaIndex, schema, paths
    ├── ingestion/          # ingest_all, clean_load
    ├── tools/              # RAGSearchTool, etc.
    └── templates/          # index.html for `/`
```

Chunking and metadata details are summarized in `Documentation/project-overview.md`.

---

## 8. AgentStack / Crew

Add agents or tasks with the [AgentStack CLI](https://github.com/agentstack-ai/agentstack), for example:

```bash
agentstack generate agent <agent_name>
# shorthand
agentstack g a <agent_name>
agentstack g a <agent_name> --wizard
agentstack g a <agent_name> --role/-r <role> --goal/-g <goal> --backstory/-b <backstory> --model/-m <provider/model>
```

Tasks:

```bash
agentstack g t <task_name>
```

Tools:

```bash
agentstack tools add <tool_name>
agentstack tools list
```

---

## Troubleshooting

- **`ModuleNotFoundError` for `crew` / `database` when running Python** — Run from **`assist/`** with `poetry run python src/main.py`, or `cd assist/src` and `poetry run python main.py`.
- **Ollama connection errors** — Confirm `ollama serve` (or the Windows/macOS app) is running and `ollama list` shows your models.
- **Empty or weak retrieval** — Re-run `poetry run ingest-all` after changing embedding model or `CHROMA_PERSIST_DIR`. Similarity thresholds live in `src/database/constants.py`.
- **Out of memory on ingest or ask** — Use a smaller chat model, reduce batch sizes in `vector_store.py` if you customize them, or close other GPU/RAM-heavy apps.

---

## License

See `LICENSE.md`.
