import chromadb
from typing import Dict, List, Optional
from pathlib import Path
from utils.logger import logger
from openai import OpenAI
import os
from embedding_model_config import collection_embedding_model
from retrieval_strategies import (
    chroma_result,
    lexical_index_for,
    reciprocal_rank_fusion,
    rerank_candidates,
    result_rows,
    rewrite_query,
)

RETRIEVAL_STRATEGIES = ("semantic", "rewrite", "rerank", "hybrid")


def embedding_model_for_collection(collection) -> str:
    """Use the ingestion model recorded in collection metadata or Chroma config."""
    model = collection_embedding_model(collection)
    if not model:
        raise ValueError("Collection embedding model is unknown; select a collection with recorded model information")
    return model

def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""
    backends = {}
    current_dir = Path(".")

    folders = [
        folder.name
        for folder in current_dir.iterdir()
        if folder.is_dir()
        and (folder / "chroma.sqlite3").is_file()
    ]

    for folder in folders:
        try:
            path = os.path.join(current_dir, folder)
            client = chromadb.PersistentClient(path=path)
            collections = client.list_collections()

            for collection in collections:
                unique_idx = f"{folder}:{collection.name}"
                try:
                    count = collection.count()
                except Exception:
                    count = None

                info_dict = {
                    "path": path,
                    "collection": collection.name,
                    "name": f"{folder} - {collection.name}",
                    "count": count
                }

                backends[unique_idx] = info_dict
        except Exception as e:
            logger.error(e)
            continue

    return backends

def initialize_rag_system(chroma_dir: str, collection_name: str):
    """Initialize the RAG system with specified backend (cached for performance)"""

    if not Path(chroma_dir).exists():
        raise ValueError(f"Chroma directory does not exist: {chroma_dir}")

    client = chromadb.PersistentClient(path=chroma_dir)
    collection = client.get_collection(name=collection_name)

    return collection

def retrieve_documents(collection, query: str, n_results: int = 3,
                      mission_filter: Optional[str] = None,
                      api_key: Optional[str] = None,
                      conversation_history: Optional[List[Dict]] = None,
                      query_override: Optional[str] = None) -> Dict:
    """Retrieve relevant documents from ChromaDB with optional filtering"""
    if n_results < 1:
        raise ValueError("n_results must be positive")
    query_filter = None

    if mission_filter and mission_filter not in ["all", "any", "none"]:
        query_filter = {"mission": mission_filter}

    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("OpenAI API key is required for retrieval")
    embedding_model = embedding_model_for_collection(collection)
    base_url = os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    client = OpenAI(base_url=base_url, api_key=key)

    info = {"original_query": query, "query_used": query,
            "fallbacks": []}
    search_query = query_override or query
    if query_override is None:
        try:
            search_query = rewrite_query(client, query, conversation_history)
        except Exception as exc:
            logger.warning("Query rewriting failed (%s); using original query", type(exc).__name__)
            info["fallbacks"].append("query_rewrite")
    info["query_used"] = search_query

    embedding = client.embeddings.create(
        model=embedding_model,
        input=search_query,
    )
    logger.info(embedding.usage)
    embedding = embedding.data[0].embedding

    candidate_count = max(n_results, 12, min(20, n_results * 4))
    query_args = {"query_embeddings": embedding, "n_results": candidate_count}
    if query_filter:
        query_args["where"] = query_filter
    vector_result = collection.query(**query_args)
    candidates = result_rows(vector_result)
    try:
        lexical = lexical_index_for(collection).search(
            search_query, candidate_count,
            mission_filter if query_filter else None,
        )
        candidates = reciprocal_rank_fusion(candidates, lexical)
    except Exception as exc:
        logger.warning("Keyword retrieval failed (%s); using semantic candidates", type(exc).__name__)
        info["fallbacks"].append("keyword_search")

    try:
        candidates = rerank_candidates(client, query, candidates)
    except Exception as exc:
        logger.warning("Reranking failed (%s); retaining candidate order", type(exc).__name__)
        info["fallbacks"].append("rerank")
    return chroma_result(candidates[:n_results], info)


def unique_context_rows(documents: List[str], metadatas: List[Dict],
                        ids: Optional[List[str]] = None) -> List[tuple]:
    """Keep the highest-ranked copy of each nonempty passage."""
    rows, seen = [], set()
    for index, document in enumerate(documents):
        if not isinstance(document, str) or not document.strip():
            continue
        normalized = " ".join(document.split()).casefold()
        if normalized in seen:
            continue
        seen.add(normalized)
        metadata = metadatas[index] if index < len(metadatas) else {}
        identifier = ids[index] if ids and index < len(ids) else ""
        rows.append((identifier, document, metadata or {}))
    return rows


def format_context(documents: List[str], metadatas: List[Dict],
                   ids: Optional[List[str]] = None) -> str:
    """Format ranked, deduplicated passages with citation labels."""
    rows = unique_context_rows(documents, metadatas, ids)
    if not rows:
        return ""

    context = []
    for i, (identifier, document, metadata) in enumerate(rows, 1):
        mission = clean_data(metadata.get("mission", ""))
        source = metadata.get("file_path") or metadata.get("source", "")
        category = clean_data(metadata.get("document_category", ""))
        context.append(
            f"===== SOURCE [{i}] =====\nMISSION: {mission}\nSOURCE: {source}"
            f"\nCHUNK ID: {identifier or 'unavailable'}\nCATEGORY: {category}"
        )

        max_doc_len = 1000
        if len(document) > max_doc_len:
            logger.info(f"Document was truncated: {str(metadata)}")
            document = document[:max_doc_len]

        context.append(document)

    return "\n".join(context)


def format_source_attributions(documents: List[str], metadatas: List[Dict],
                               ids: Optional[List[str]] = None) -> List[str]:
    """Build the source legend shown beside numbered answer citations."""
    return [
        f"[{index}] {metadata.get('file_path') or metadata.get('source', 'Unknown source')} "
        f"(chunk {identifier or 'unavailable'})"
        for index, (identifier, _, metadata) in enumerate(
            unique_context_rows(documents, metadatas, ids), 1
        )
    ]

def clean_data(text: str):
    return text.replace("_", " ").capitalize()
