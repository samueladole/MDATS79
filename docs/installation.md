# RAGScope — Installation

The [README's quick start](../README.md#quick-start) is the shortest path to a working dashboard. This document covers the two full installation paths, Docker and local, and the Docker reference.

## Contents

- [Prerequisites](#prerequisites)
- [Option A: Docker](#option-a-docker)
- [Option B: local with uv](#option-b-local-with-uv)
- [Docker reference](#docker-reference)

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | ≥ 0.4 | Required for the quick start and the local path (Option B) |
| [Ollama](https://ollama.com) | Latest | **Required for every path.** Ollama always runs on the host, never inside a container. Install it and pull the models first. |
| [Docker](https://docs.docker.com/get-docker/) | ≥ 26.0 | Optional: only for the Docker path (Option A) |
| [Docker Compose](https://docs.docker.com/compose/) | ≥ 2.27 | Optional: bundled with Docker Desktop |
| RAM | ≥ 8 GB (CPU defaults) | 16 GB for the research configuration; 32 GB recommended for running both 7–8B models |
| Disk | ≥ 6 GB free (CPU defaults) | Research configuration: ≥ 25 GB (models ~14 GB + corpus + embeddings + images) |

Install uv on macOS or Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

## Option A: Docker

Docker Compose orchestrates two services: the RAGScope app and ChromaDB (vector store). No manual setup of Python or ChromaDB is required. **Ollama is not containerised**, however: it always runs on the host machine (reached via `host.docker.internal`), so install it and pull its models *before* starting the stack.

**1. Clone the repository**

```bash
git clone https://github.com/samueladole/MDATS79.git ragscope
cd ragscope
```

**2. Install Ollama and pull the required models (on the host)**

```bash
# Install from https://ollama.com, then:
ollama serve &                # Start the Ollama daemon in the background, if not already running

# CPU defaults (.env.example)
ollama pull llama3.2:3b        # ~2.0 GB
ollama pull qwen2.5:1.5b       # ~1.0 GB (RAGAS judge model)

# Research configuration (.env.research.example)
ollama pull llama3             # ~4.7 GB
ollama pull mistral            # ~4.4 GB
ollama pull qwen2.5:7b         # ~4.7 GB (RAGAS judge model)
```

The container entrypoint polls this host Ollama instance on startup and fails fast with a diagnostic message if no model is available. It does **not** pull models itself.

**3. Configure environment variables**

```bash
cp .env.example .env              # CPU defaults, or: cp .env.research.example .env
```

Edit `.env` if you need to change defaults (see [configuration.md](configuration.md)). Inside Docker the app always talks to the `chromadb` service, whatever `CHROMA_MODE` says in `.env`.

**4. Build and start the services**

```bash
docker compose up --build        # add --watch to develop inside Docker (see Development mode)
```

The dashboard is available at **http://localhost:8501** once both services are healthy.

```
[+] Running 2/2
 ✔ chromadb     Started   → http://localhost:8000
 ✔ ragscope     Started   → http://localhost:8501
```

**5. Ingest the benchmark dataset**

Run this once to download and embed the BioASQ passages into ChromaDB:

```bash
docker compose exec ragscope python pipeline/ingestion.py \
  --corpus all \
  --chunk-size 512 \
  --chunk-overlap 64
```

This embeds the 30,850 BioASQ chunks with `all-MiniLM-L6-v2`. The build behind the published index took **159 s** on an Apple M5 laptop, embedding on its CPU at about 180 chunks per second; chunking and writing to ChromaDB take seconds. The first run also downloads the BioASQ dataset and the embedding model. In Docker on macOS, expect it to take longer: the container gets only part of the CPU and cannot use the Apple GPU. The vectors go to the `chroma_data` volume, and the BM25 corpus to `data/` on your machine, which Compose mounts into the container.

**6. Stop all services**

```bash
docker compose down          # Stops containers, preserves volumes
docker compose down -v       # Stops and removes all volumes (full reset)
```

## Option B: local with uv

Use this path for active development, or to run without Docker.

**1. Clone and enter the repository**

```bash
git clone https://github.com/samueladole/MDATS79.git ragscope
cd ragscope
```

**2. Install dependencies with uv**

uv reads `pyproject.toml` and creates an isolated virtual environment automatically; no separate `venv` activation step is needed.

```bash
uv sync                      # Installs all dependencies from uv.lock
uv sync --extra graph        # Also installs docling-graph, needed only to BUILD the knowledge graph
```

On Linux, PyTorch comes from PyTorch's CPU-only package index, so no CUDA libraries are downloaded. macOS and Windows use the standard wheels.

To add or update a dependency:

```bash
uv add <package>             # Add a new package (updates pyproject.toml + uv.lock)
uv add --dev pytest          # Add a dev-only dependency
uv lock --upgrade            # Upgrade all packages to latest compatible versions
```

**3. Install and start Ollama**

Install Ollama from [ollama.com](https://ollama.com), then:

```bash
ollama serve &               # Start the Ollama daemon in the background

ollama pull llama3.2:3b      # CPU defaults: generator
ollama pull qwen2.5:1.5b     # CPU defaults: RAGAS judge
# Research configuration instead: llama3, mistral, qwen2.5:7b
```

**4. Configure**

```bash
cp .env.example .env         # embedded ChromaDB: no database server to start
```

With `CHROMA_MODE=http` (as in `.env.research.example`), start a ChromaDB server first:

```bash
uv run chroma run --path ./data/chroma_store --port 8000
```

**5. Get the index: download it, or build it from source**

```bash
uv run python scripts/fetch_index.py                       # prebuilt, ~260 MB
# or
uv run python pipeline/ingestion.py --corpus all --chunk-size 512 --chunk-overlap 64   # ~3 min on an Apple M5 CPU
```

**6. Run the tests to verify the setup**

```bash
uv run pytest tests/ -v
```

## Docker reference

### Services

`docker-compose.yml` defines two services:

| Service | Image | Port | Role |
|---|---|:---:|---|
| `ragscope` | `./docker/app/Dockerfile` | 8501 | Main application (pipeline + dashboard) |
| `chromadb` | `chromadb/chroma:1.5.9` | 8000 | Persistent vector store |

Where data lives:

| Storage | Holds | Removed by `docker compose down -v` |
|---|---|:---:|
| `chroma_data` (named volume) | The BioASQ and documents collections | Yes |
| `telemetry_data` (named volume) | Query telemetry records | Yes |
| `./data` (host folder) | BM25 corpus, knowledge graph, your documents | No |
| `./experiments/results` (host folder) | Benchmark CSVs and reports | No |

Inside the container, run `python` directly: the app image carries the project's environment but not `uv`.

### Common commands

```bash
# Start all services (detached)
docker compose up -d

# View logs for a specific service
docker compose logs -f ragscope

# Open a shell in the app container
docker compose exec ragscope bash

# Run a one-off Python command inside the container
docker compose exec ragscope python -c "from config.settings import settings; print(settings.ollama_base_url)"

# Rebuild and restart after code or dependency changes (watch mode does this for you)
docker compose up -d --build

# Hard reset: removes all containers, networks, and volumes
docker compose down -v --remove-orphans
```

### Development mode (watch)

`docker-compose.yml` has a [Compose Watch](https://docs.docker.com/compose/how-tos/file-watch/) section. Start the stack with `--watch` to develop inside Docker without rebuilding by hand:

```bash
docker compose up --build --watch
```

- **Code edits** are copied into the running container within a couple of seconds, and Streamlit reloads the dashboard.
- **Changes to `pyproject.toml` or `uv.lock`** rebuild the image and restart the container, so new packages are always installed.

Without `--watch`, the container runs the code baked into its image. The test suite runs on the host (`uv run pytest`), since the image is built without development dependencies.

### Dockerfile

`docker/app/Dockerfile` (used by the `ragscope` service) is a two-stage build:

```dockerfile
# Stage 1 — builder: uv-managed dependency install (cached unless pyproject.toml / uv.lock change)
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder
RUN apt-get install -y build-essential gcc g++ zlib1g-dev   # native deps for some packages
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev           # deps only, no optional extras
COPY . .
RUN uv sync --frozen --no-dev                                 # then install the project itself

# Stage 2 — runtime: slim Python image, no uv/build tools carried over
FROM python:3.12-slim-bookworm AS app
COPY --from=builder /app /app
COPY docker/scripts/entrypoint.sh /entrypoint.sh
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8501
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1
ENTRYPOINT ["/entrypoint.sh"]   # waits for chromadb + host Ollama, then starts Streamlit
```

The `--frozen` flag makes Docker builds reproducible: the exact versions pinned in `uv.lock` are installed, and the build fails if the lockfile is out of sync with `pyproject.toml`. The image does not install the optional `graph` extra (docling-graph), which is needed only to build the knowledge graph, not to query it.
