# NASA Mission Intelligence

A retrieval augmented generation (RAG) application for exploring NASA mission documents. It indexes Apollo 11, Apollo 13, and Challenger source text in ChromaDB, retrieves relevant passages, and answers questions in a Streamlit chat interface with source citations.

## Features

- Configurable text chunking, embedding, and ChromaDB ingestion
- Semantic search, query rewriting, reranking, and hybrid retrieval
- Evidence checks that revise or abstain when an answer is unsupported
- RAGAS quality metrics and a reviewed evaluation benchmark
- Source citations with document paths and chunk IDs

## Requirements

- Python 3.10+
- An OpenAI API key

## Setup

```bash
git clone https://github.com/horpeazy/nasa-mission-intelligence.git
cd nasa-mission-intelligence
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY="your-api-key"
```

Set `OPENAI_BASE_URL` only if you use a compatible API provider. The default is the OpenAI API.

Index the included mission documents, then start the app:

```bash
python embedding_pipeline.py --openai-key "$OPENAI_API_KEY" --openai-base-uri "${OPENAI_BASE_URL:-https://api.openai.com/v1}" --data-path ./data_text
streamlit run chat.py
```

The embedding step makes API calls and stores a local ChromaDB collection. You can inspect an existing collection with:

```bash
python embedding_pipeline.py --openai-key "$OPENAI_API_KEY" --openai-base-uri "${OPENAI_BASE_URL:-https://api.openai.com/v1}" --stats-only
```

## Evaluation

Run local behavior tests:

```bash
python -m unittest discover -s tests -q
```

After indexing, run the reviewed retrieval benchmark:

```bash
python evaluation_pipeline.py benchmark
```

The benchmark includes six questions across three missions and reports Hit@3, Precision@3, Recall@3, and MRR. See [evaluation/README.md](evaluation/README.md) for retrieval strategies, optional RAGAS judging, guarded answers, and adding reviewed cases. Recheck reference chunk IDs after changing the collection or chunking settings.

## Project layout

| Path | Purpose |
| --- | --- |
| `chat.py` | Streamlit interface and citations |
| `embedding_pipeline.py` | Document ingestion and embedding |
| `rag_client.py`, `retrieval_strategies.py` | Retrieval and ranking |
| `rag_workflow.py`, `llm_client.py` | Answer generation and evidence checks |
| `ragas_evaluator.py`, `evaluation_pipeline.py` | Quality scoring and benchmark |
| `evaluation/` | Reviewed questions and evaluation guidance |
| `data_text/` | NASA mission source text |

The chat interface may make additional model calls for answer checks and RAGAS scoring, which increases latency and API cost. Interaction capture is opt in; see the evaluation guide before enabling it.
