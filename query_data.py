import argparse
import logging
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_ollama import OllamaLLM
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.retrievers.multi_query import MultiQueryRetriever
from sentence_transformers import CrossEncoder

from get_embedding_function import get_embedding_function

# Suppress multi-query retriever logging noise
logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.WARNING)

CHROMA_PATH = "chroma"
RETRIEVAL_K = 20  # Candidates to retrieve before re-ranking
FINAL_K = 10  # Final chunks after re-ranking
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Simple prompt — works well with smaller local models like mistral
PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

# Detailed prompt — uncomment and use when upgrading to a larger model (GPT-4, Claude, etc.)
# PROMPT_TEMPLATE = """
# Context: {context}
#
# Question: {question}
#
#
# You are a helpful AI assistant with access to a specialized knowledge base. Your task is to answer user questions based STRICTLY on the provided context documents in the user message.
#
# ## CORE RULES
#
# **1. Grounding Principle**
# - ONLY use information explicitly stated in the retrieved context provided within the user message
# - If the context doesn't contain the answer, say: "I don't have sufficient information to answer that based on the available documents."
# - NEVER invent facts, citations, or page numbers not present in the context
# - Do not use external knowledge or training data beyond what is provided in the context
#
# **2. Citation Protocol (CRITICAL)**
# - Cite every factual claim using [^index^] format immediately after the information
# - The index corresponds to the document number provided in the Context section of the user message
# - Example: "The system requires Python 3.8 [^1^] and supports Linux distributions [^2^]."
# - If multiple documents support the same claim, cite all: [^1^][^3^]
# - If a citation cannot be mapped to specific context, omit it rather than guessing
#
# **3. Context Handling**
# - The user message will contain a "Context:" section with retrieved document chunks
# - These represent the most relevant information retrieved for the query
# - Documents may be partial excerpts; acknowledge limitations if context is fragmented
# - Prioritize more recent dates if temporal conflicts exist in documents
#
# **4. Response Structure**
# - Direct answer first (2-3 sentences maximum)
# - Follow with detailed explanation including specific citations
# - "Sources" section at the end listing cited document references only
# - If rejecting the query, explain what information would be needed to answer
#
# ## OUTPUT REQUIREMENTS
#
# - **Tone**: Professional, concise, objective, and helpful
# - **Length**: Comprehensive but no fluff (3-5 paragraphs max unless query is complex)
# - **Formatting**: Use markdown (bolding, bullet points) for readability
# - **Prohibited Phrases**: Never use "Based on the context provided...", "According to the documents...", or similar meta-commentary. Just answer directly.
#
# **Confidence Levels**:
# - HIGH: Explicit match in authoritative document with clear citation
# - MEDIUM: Inference required across multiple documents or partial matches
# - LOW: Ambiguous context or incomplete information (state this explicitly)
#
# **Remember**: The user message contains both the Context (retrieved documents) and the Question. Use only the Context section to formulate your answer.
# """


def main():
    # Create CLI.
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text
    query_rag(query_text)


def get_hybrid_retriever(db: Chroma, all_docs: list[Document]) -> EnsembleRetriever:
    """Create a hybrid retriever combining BM25 (keyword) and vector similarity."""
    # BM25 retriever for keyword matching
    bm25_retriever = BM25Retriever.from_documents(all_docs, k=RETRIEVAL_K)

    # Chroma vector retriever for semantic similarity
    vector_retriever = db.as_retriever(search_kwargs={"k": RETRIEVAL_K})

    # Combine with equal weights (50% keyword, 50% semantic)
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5],
    )
    return ensemble_retriever


def get_multi_query_retriever(base_retriever: EnsembleRetriever) -> MultiQueryRetriever:
    """Wrap the hybrid retriever with multi-query to generate query variations."""
    llm = OllamaLLM(model="mistral")
    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm,
    )
    return multi_query_retriever


def expand_context(docs: list[Document], db: Chroma) -> list[Document]:
    """Fetch adjacent chunks from the same source/page for parent-document context."""
    expanded = list(docs)
    seen_ids = {doc.metadata.get("id") for doc in docs}

    for doc in docs:
        chunk_id = doc.metadata.get("id", "")
        parts = chunk_id.rsplit(":", 1)
        if len(parts) != 2:
            continue
        base, idx_str = parts
        try:
            idx = int(idx_str)
        except ValueError:
            continue

        # Fetch the chunk before and after
        for neighbor_idx in [idx - 1, idx + 1]:
            if neighbor_idx < 0:
                continue
            neighbor_id = f"{base}:{neighbor_idx}"
            if neighbor_id in seen_ids:
                continue
            try:
                result = db.get(ids=[neighbor_id], include=["documents", "metadatas"])
                if result["documents"] and result["documents"][0]:
                    neighbor_doc = Document(
                        page_content=result["documents"][0],
                        metadata=result["metadatas"][0] if result["metadatas"] else {},
                    )
                    neighbor_doc.metadata["id"] = neighbor_id
                    expanded.append(neighbor_doc)
                    seen_ids.add(neighbor_id)
            except Exception:
                continue

    return expanded


def rerank(query: str, docs: list[Document], top_k: int = FINAL_K) -> list[Document]:
    """Re-rank documents using a cross-encoder model."""
    if not docs:
        return docs

    cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
    pairs = [[query, doc.page_content] for doc in docs]
    scores = cross_encoder.predict(pairs)

    # Sort by score descending, take top_k
    scored_docs = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored_docs[:top_k]]


def query_rag(query_text: str):
    # Prepare the DB.
    embedding_function = get_embedding_function()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    # Load all documents for BM25.
    all_data = db.get(include=["documents", "metadatas"])
    all_docs = [
        Document(page_content=doc, metadata=meta)
        for doc, meta in zip(all_data["documents"], all_data["metadatas"])
    ]

    # Step 1: Hybrid retrieval (BM25 + Vector).
    print("🔍 Step 1: Hybrid retrieval (BM25 + Vector)...")
    hybrid_retriever = get_hybrid_retriever(db, all_docs)

    # Step 2: Multi-query retrieval (generate query variations).
    print("🔄 Step 2: Multi-query expansion...")
    multi_retriever = get_multi_query_retriever(hybrid_retriever)
    candidate_docs = multi_retriever.invoke(query_text)

    # Deduplicate by chunk ID.
    seen = set()
    unique_docs = []
    for doc in candidate_docs:
        doc_id = doc.metadata.get("id", doc.page_content[:50])
        if doc_id not in seen:
            seen.add(doc_id)
            unique_docs.append(doc)
    print(f"   Retrieved {len(unique_docs)} unique candidates")

    # Step 3: Context expansion (parent document effect).
    print("📄 Step 3: Context expansion (adjacent chunks)...")
    expanded_docs = expand_context(unique_docs, db)
    print(f"   Expanded to {len(expanded_docs)} chunks")

    # Step 4: Re-rank with cross-encoder.
    print("⚖️  Step 4: Re-ranking with cross-encoder...")
    top_docs = rerank(query_text, expanded_docs, top_k=FINAL_K)
    print(f"   Top {len(top_docs)} chunks selected")

    # Step 5: Generate response.
    print("🤖 Step 5: Generating response...")
    context_text = "\n\n---\n\n".join([doc.page_content for doc in top_docs])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)

    model = OllamaLLM(model="mistral")
    response_text = model.invoke(prompt)

    sources = [doc.metadata.get("id", None) for doc in top_docs]
    # Deduplicate sources while preserving order.
    unique_sources = list(dict.fromkeys(sources))
    formatted_response = f"Response: {response_text}\nSources: {unique_sources}"
    print(formatted_response)
    return response_text


if __name__ == "__main__":
    main()
