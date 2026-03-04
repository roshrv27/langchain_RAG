# 🔗 LangChain RAG Pipeline

A **Retrieval-Augmented Generation (RAG)** pipeline built with [LangChain](https://www.langchain.com/), [ChromaDB](https://www.trychroma.com/), and [Ollama](https://ollama.com/). It ingests PDF documents, stores vector embeddings, and answers natural language queries using an advanced multi-stage retrieval system.

---

## 🏗️ Architecture Overview

```mermaid
flowchart LR
    subgraph Ingestion["📥 Ingestion Pipeline"]
        A["📄 PDF Documents"] --> B["📖 PyPDF Loader"]
        B --> C["✂️ Text Splitter\n1000 chars | 200 overlap"]
        C --> D["🧠 Embedding Model\nnomic-embed-text"]
        D --> E[("🗄️ ChromaDB\nVector Store")]
    end

    subgraph Query["🔍 Advanced Query Pipeline"]
        F["❓ User Query"] --> G["🔄 Multi-Query Expansion"]
        G --> H{"🔀 Hybrid Retrieval\nBM25 + Vector"}
        E --> H
        H --> I["📄 Context Expansion\nAdjacent Chunks"]
        I --> J["⚖️ Cross-Encoder Re-ranking"]
        J --> K["📝 Prompt Template"]
        K --> L["🤖 Ollama LLM\nmistral"]
        L --> M["💬 Response\n+ Sources"]
    end

    style Ingestion fill:#1a1a2e,stroke:#e94560,stroke-width:2px,color:#eee
    style Query fill:#16213e,stroke:#0f3460,stroke-width:2px,color:#eee
```

---

## 📂 Project Structure

```mermaid
flowchart TD
    Root["📁 lanchain-RAG"] --> Data["📁 data/"]
    Root --> Chroma["📁 chroma/"]
    Root --> Embed["📄 get_embedding_function.py"]
    Root --> Pop["📄 populate_database.py"]
    Root --> QD["📄 query_data.py"]
    Root --> Test["📄 test_rag.py"]
    Root --> Req["📄 requirements.txt"]

    Data --> PDF1["📕 monopoly.pdf"]
    Data --> PDF2["📗 ticket_to_ride.pdf"]
    Data --> PDF3["📘 icc.pdf"]

    Embed -. "provides embeddings" .-> Pop
    Embed -. "provides embeddings" .-> QD
    QD -. "called by" .-> Test

    style Root fill:#0d1117,stroke:#58a6ff,stroke-width:2px,color:#c9d1d9
    style Data fill:#161b22,stroke:#3fb950,stroke-width:1px,color:#c9d1d9
    style Chroma fill:#161b22,stroke:#d29922,stroke-width:1px,color:#c9d1d9
```

---

## 🔄 Advanced Retrieval Pipeline

The query pipeline uses a **5-stage retrieval strategy** for improved accuracy:

```mermaid
flowchart LR
    subgraph Stage1["Stage 1: Hybrid Retrieval"]
        A1["User Query"] --> B1["BM25 Keyword\nRetriever"]
        A1 --> C1["Vector Similarity\nRetriever"]
        B1 --> D1["Ensemble\n20 candidates"]
        C1 --> D1
    end

    subgraph Stage2["Stage 2: Multi-Query"]
        D1 --> E2["LLM generates\nquery variations"]
    end

    subgraph Stage3["Stage 3: Context Expansion"]
        E2 --> F3["Fetch adjacent\nchunks"]
    end

    subgraph Stage4["Stage 4: Re-ranking"]
        F3 --> G4["Cross-encoder\nms-marco-MiniLM"]
        G4 --> H4["Score & sort"]
    end

    subgraph Stage5["Stage 5: Generation"]
        H4 --> I5["Top 10 chunks"]
        I5 --> J5["Mistral LLM"]
        J5 --> K5["Final Answer"]
    end

    style Stage1 fill:#1a1a2e,stroke:#e94560,color:#eee
    style Stage2 fill:#16213e,stroke:#0f3460,color:#eee
    style Stage3 fill:#1a1a2e,stroke:#e94560,color:#eee
    style Stage4 fill:#16213e,stroke:#0f3460,color:#eee
    style Stage5 fill:#1a1a2e,stroke:#e94560,color:#eee
```

**Pipeline Details:**

1. **Hybrid Retrieval**: Combines BM25 (keyword matching) and vector similarity search with equal weights (50/50), retrieving 20 initial candidates
2. **Multi-Query Expansion**: Uses the LLM to generate multiple query variations for broader context coverage
3. **Context Expansion**: Implements parent-document retrieval by fetching adjacent chunks from the same source/page
4. **Cross-Encoder Re-ranking**: Scores all candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2` for precise relevance ranking
5. **Response Generation**: Uses the top 10 re-ranked chunks to generate the final answer

---

## ⚙️ How It Works

```mermaid
sequenceDiagram
    actor User
    participant CLI as 🖥️ CLI
    participant Embed as 🧠 Embeddings
    participant Chroma as 🗄️ ChromaDB
    participant Retriever as 🔀 Retriever
    participant LLM as 🤖 Ollama (Mistral)

    Note over User, LLM: 📥 Ingestion Phase
    User->>CLI: python populate_database.py
    CLI->>CLI: Load PDFs from data/
    CLI->>CLI: Split into 1000-char chunks
    CLI->>Embed: Generate embeddings
    Embed-->>Chroma: Store vectors + metadata

    Note over User, LLM: 🔍 Query Phase
    User->>CLI: python query_data.py "question"
    CLI->>Retriever: Multi-query + Hybrid search
    Retriever->>Chroma: Retrieve 20 candidates
    Chroma-->>Retriever: Return chunks
    Retriever->>Retriever: Expand context
    Retriever->>Retriever: Re-rank with cross-encoder
    Retriever-->>CLI: Top 10 chunks
    CLI->>LLM: Prompt with context + question
    LLM-->>User: 💬 Answer + Sources
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- **[Ollama](https://ollama.com/)** installed and running locally
- Pull the required models:
  ```bash
  ollama pull mistral
  ollama pull nomic-embed-text
  ```

### Installation

```bash
# Clone the repository
git clone https://github.com/roshrv27/langchain_RAG.git
cd langchain_RAG

# Install dependencies
pip install -r requirements.txt
```

### Usage

#### 1. Populate the Vector Database

```bash
# Load PDFs and create embeddings
python populate_database.py

# Reset the database and repopulate
python populate_database.py --reset
```

#### 2. Query Your Documents

```bash
python query_data.py "How much money does a player start with in Monopoly?"
```

**Example Output:**
```
🔍 Step 1: Hybrid retrieval (BM25 + Vector)...
🔄 Step 2: Multi-query expansion...
   Retrieved 71 unique candidates
📄 Step 3: Context expansion (adjacent chunks)...
   Expanded to 152 chunks
⚖️  Step 4: Re-ranking with cross-encoder...
   Top 10 chunks selected
🤖 Step 5: Generating response...
Response: Each player starts with $1,500 in Monopoly...
Sources: ['data/monopoly.pdf:6:2', 'data/monopoly.pdf:6:3', ...]
```

#### 3. Run Tests

```bash
# Run all tests
pytest test_rag.py

# Run a specific test
pytest test_rag.py::test_monopoly_rules
```

---

## 🧩 Modules

| Module | Description |
|---|---|
| `get_embedding_function.py` | Returns the embedding model (`nomic-embed-text` via Ollama). AWS Bedrock alternative available (commented out). |
| `populate_database.py` | Loads PDFs from `data/`, splits them into 1000-char chunks (200-char overlap), and upserts into ChromaDB. Chunk IDs use format `source:page:chunk_index`. Supports `--reset` flag. |
| `query_data.py` | Advanced 5-stage retrieval: (1) Hybrid BM25+Vector search, (2) Multi-query expansion, (3) Context expansion with adjacent chunks, (4) Cross-encoder re-ranking, (5) Answer generation using Ollama's `mistral` model. |
| `test_rag.py` | LLM-as-judge tests — queries the pipeline, then uses `mistral` to evaluate if the response matches expectations. |

---

## 🧪 Testing Strategy

```mermaid
flowchart LR
    A["🧪 Test Case"] --> B["❓ Query RAG Pipeline"]
    B --> C["💬 Actual Response"]
    C --> D["⚖️ LLM-as-Judge\nmistral evaluates"]
    E["✅ Expected Response"] --> D
    D --> F{"Match?"}
    F -- "true" --> G["🟢 PASS"]
    F -- "false" --> H["🔴 FAIL"]

    style A fill:#1a1a2e,stroke:#e94560,stroke-width:2px,color:#eee
    style G fill:#0d4b1e,stroke:#3fb950,stroke-width:2px,color:#eee
    style H fill:#4b0d0d,stroke:#f85149,stroke-width:2px,color:#eee
```

> **Note:** Tests are non-deterministic due to LLM evaluation. Ensure Ollama is running and the database is populated before running tests.

---

## 📌 Key Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Vector DB Path** | `chroma/` | ChromaDB storage directory |
| **PDF Source Directory** | `data/` | Source PDF documents |
| **Chunk Size** | 1000 characters | Text splitting size |
| **Chunk Overlap** | 200 characters | Overlap between chunks |
| **Initial Retrieval** | 20 candidates | Hybrid search results |
| **Final Results** | 10 chunks | After re-ranking |
| **Cross-Encoder Model** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Re-ranking model |
| **LLM Model** | `mistral` | Via Ollama |
| **Embedding Model** | `nomic-embed-text` | Via Ollama |

---

## 📦 Dependencies

Core packages (see `requirements.txt` for full list):

- `langchain` - LangChain framework
- `langchain-chroma` - ChromaDB integration
- `langchain-ollama` - Ollama LLM integration
- `langchain-community` - Community retrievers (BM25)
- `rank-bm25` - BM25 keyword retrieval for hybrid search
- `sentence-transformers` - Cross-encoder re-ranking
- `chromadb` - Vector storage
- `pypdf` - PDF loading
- `boto3` - AWS integration (for Bedrock embeddings)

---

## 📜 License

This project is for educational and personal use.
