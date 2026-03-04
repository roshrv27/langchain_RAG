# 🔗 LangChain RAG Pipeline

A **Retrieval-Augmented Generation (RAG)** pipeline built with [LangChain](https://www.langchain.com/), [ChromaDB](https://www.trychroma.com/), and [Ollama](https://ollama.com/). It ingests PDF documents, stores vector embeddings, and answers natural language queries grounded in your documents.

---

## 🏗️ Architecture Overview

```mermaid
flowchart LR
    subgraph Ingestion["📥 Ingestion Pipeline"]
        A["📄 PDF Documents"] --> B["📖 PyPDF Loader"]
        B --> C["✂️ Text Splitter\n800 chars | 80 overlap"]
        C --> D["🧠 Embedding Model\nnomic-embed-text"]
        D --> E[("🗄️ ChromaDB\nVector Store")]
    end

    subgraph Query["🔍 Query Pipeline"]
        F["❓ User Query"] --> G["🧠 Embedding Model"]
        G --> H{"📊 Similarity Search\nTop 5 Results"}
        E --> H
        H --> I["📝 Prompt Template"]
        I --> J["🤖 Ollama LLM\nmistral"]
        J --> K["💬 Response\n+ Sources"]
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

## ⚙️ How It Works

```mermaid
sequenceDiagram
    actor User
    participant CLI as 🖥️ CLI
    participant Embed as 🧠 Embeddings
    participant Chroma as 🗄️ ChromaDB
    participant LLM as 🤖 Ollama (Mistral)

    Note over User, LLM: 📥 Ingestion Phase
    User->>CLI: python populate_database.py
    CLI->>CLI: Load PDFs from data/
    CLI->>CLI: Split into 800-char chunks
    CLI->>Embed: Generate embeddings
    Embed-->>Chroma: Store vectors + metadata

    Note over User, LLM: 🔍 Query Phase
    User->>CLI: python query_data.py "question"
    CLI->>Embed: Embed the query
    Embed->>Chroma: Similarity search (top 5)
    Chroma-->>CLI: Return relevant chunks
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
| `get_embedding_function.py` | Returns the embedding model (`nomic-embed-text` via Ollama). An AWS Bedrock alternative is available (commented out). |
| `populate_database.py` | Loads PDFs from `data/`, splits them into chunks, and upserts into ChromaDB. Supports `--reset` flag. |
| `query_data.py` | Accepts a query string, retrieves the top 5 similar chunks, and generates an answer using Ollama's `mistral` model. |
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

- **Vector DB Path:** `chroma/`
- **PDF Source Directory:** `data/`
- **Chunk Size:** 800 characters
- **Chunk Overlap:** 80 characters
- **Retrieval Count:** Top 5 similar chunks
- **LLM Model:** `mistral` (via Ollama)
- **Embedding Model:** `nomic-embed-text` (via Ollama)

---

## 📜 License

This project is for educational and personal use.
