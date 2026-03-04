# AGENTS.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## Project Overview

A RAG (Retrieval-Augmented Generation) pipeline that ingests PDF documents, splits them into chunks, stores embeddings in a ChromaDB vector database, and answers natural language queries using retrieved context.

## Architecture

The pipeline has three stages, each in its own module:

1. **`get_embedding_function.py`** — Returns the embedding model. Currently configured for AWS Bedrock (`BedrockEmbeddings` with `us-east-1`, `default` profile). An Ollama alternative (`nomic-embed-text`) is commented out.
2. **`populate_database.py`** — Loads PDFs from `data/`, splits them into 800-char chunks (80-char overlap) using `RecursiveCharacterTextSplitter`, and upserts into ChromaDB at `chroma/`. Chunk IDs follow the format `source:page:chunk_index`. Supports `--reset` flag to clear the database before populating.
3. **`query_data.py`** — Takes a query string, retrieves the top 5 similar chunks from ChromaDB, formats them into a prompt, and sends to Ollama (`mistral` model) for answer generation.

## Key Constants

- `CHROMA_PATH = "chroma"` — vector DB storage directory (in both `populate_database.py` and `query_data.py`)
- `DATA_PATH = "data"` — PDF source directory

## Prerequisites

- AWS credentials configured (`default` profile) for Bedrock embeddings
- Ollama running locally with the `mistral` model pulled

## Commands

### Install dependencies
```
pip install -r requirements.txt
```

### Populate / reset the vector database
```
python populate_database.py
python populate_database.py --reset
```

### Query the RAG pipeline
```
python query_data.py "Your question here"
```

### Run tests
```
pytest test_rag.py
```
Run a single test:
```
pytest test_rag.py::test_monopoly_rules
```

## Testing

Tests in `test_rag.py` use an LLM-as-judge pattern: each test queries the RAG pipeline, then asks the Ollama `mistral` model to evaluate whether the actual response matches the expected response. Tests require a populated ChromaDB and a running Ollama instance. Tests are non-deterministic due to LLM evaluation.
