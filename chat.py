#!/usr/bin/env python3
"""
NASA RAG Chat with RAGAS Evaluation Integration

Enhanced version of the simple RAG chat that includes real-time evaluation
and feedback collection for continuous improvement.
"""

import streamlit as st
import os
import json
import pandas as pd

import ragas_evaluator
import rag_client
import llm_client
import evaluation_pipeline
import rag_workflow
from utils.logger import logger

from pathlib import Path
from typing import Dict, List, Optional, Union

RAGAS_AVAILABLE = ragas_evaluator.RAGAS_AVAILABLE
if not RAGAS_AVAILABLE:
    st.warning("RAGAS evaluation unavailable. Install the project requirements.")

# Page configuration
st.set_page_config(
    page_title="NASA RAG Chat with Evaluation",
    page_icon="🚀",
    layout="wide"
)

def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""

    return rag_client.discover_chroma_backends()

#@st.cache_resource
def initialize_rag_system(chroma_dir: str, collection_name: str):
    """Initialize the RAG system with specified backend (cached for performance)"""

    try:
       return rag_client.initialize_rag_system(chroma_dir, collection_name), True, None
    except Exception as e:
        return None, False, str(e)

def retrieve_documents(collection, query: str, n_results: int = 3,
                      mission_filter: Optional[str] = None,
                      openai_key: Optional[str] = None,
                      conversation_history: Optional[List[Dict]] = None) -> Optional[Dict]:
    """Retrieve relevant documents from ChromaDB with optional filtering"""
    try:
        return rag_client.retrieve_documents(
            collection, query, n_results, mission_filter, api_key=openai_key,
            conversation_history=conversation_history,
        )
    except Exception as e:
        st.error(f"Error retrieving documents: {e}")
        return None

def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """Format retrieved documents into context"""
    
    return rag_client.format_context(documents, metadatas)

def generate_response(openai_key, user_message: str, context: str, 
                     conversation_history: List[Dict], model: str = "gpt-4.1-mini") -> str:
    """Generate response using OpenAI with context"""
    try:
        return llm_client.generate_response(openai_key, user_message, context, conversation_history, model)
    except Exception as e:
        return f"Error generating response: {e}"

def evaluate_response_quality(question: str, answer: str, contexts: List[str],
                              openai_key: Optional[str] = None) -> Dict[str, Union[float, str]]:
    """Evaluate response quality using RAGAS metrics"""
    try:
        return ragas_evaluator.evaluate_response_quality(
            question, answer, contexts, api_key=openai_key
        )
    except Exception as e:
        return {"error": f"Evaluation failed: {str(e)}"}

def display_evaluation_metrics(scores: Dict[str, Union[float, str]]):
    """Display evaluation metrics in the sidebar"""
    if scores.get("status") == "not_applicable":
        st.sidebar.info("RAGAS not applicable: no factual answer was provided.")
        return
    if "error" in scores:
        st.sidebar.error(f"Evaluation Error: {scores['error']}")
        return
    
    st.sidebar.subheader("📊 Response Quality")
    
    for metric_name, score in scores.items():
        if isinstance(score, (int, float)):
            # Color code based on score
            if score >= 0.8:
                color = "green"
            elif score >= 0.6:
                color = "orange"
            else:
                color = "red"
            
            st.sidebar.metric(
                label=metric_name.replace('_', ' ').title(),
                value=f"{score:.3f}",
                delta=None
            )
            
            # Add progress bar
            st.sidebar.progress(score)

def main():
    st.title("🚀 NASA Space Mission Chat with Evaluation")
    st.markdown("Chat with AI about NASA space missions with real-time quality evaluation")
    
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_evaluation" not in st.session_state:
        st.session_state.last_evaluation = None
    if "last_contexts" not in st.session_state:
        st.session_state.last_contexts = []
    
    # Keep infrastructure and credentials in environment configuration.
    openai_key = os.getenv("OPENAI_API_KEY")
    if not openai_key:
        st.error("OPENAI_API_KEY is not configured. Add it to .env before starting the app.")
        st.stop()

    backends = discover_chroma_backends()
    configured_dir = os.getenv("CHROMA_DIR", "./chroma_db_openai")
    configured_collection = os.getenv("CHROMA_COLLECTION", "nasa_space_missions_text")
    backend = next((item for item in backends.values()
                    if os.path.abspath(item["path"]) == os.path.abspath(configured_dir)
                    and item["collection"] == configured_collection), None)
    if backend is None:
        st.error("Configured ChromaDB collection was not found. Check CHROMA_DIR and CHROMA_COLLECTION.")
        st.stop()
    selected_backend = backend
    model_choice = os.getenv("CHAT_MODEL", "gpt-4.1-mini")

    # Sidebar for user-facing retrieval controls
    with st.sidebar:
        st.header("Chat settings")
        # Retrieval settings
        st.subheader("🔍 Retrieval Settings")
        n_docs = st.slider("Documents to retrieve", 1, 10, 3)
        st.subheader("📊 Evaluation")
        st.caption("RAGAS scores factual answers automatically; abstentions are marked not applicable.")
        
    # Initialize RAG system
    with st.spinner("Initializing RAG system..."):

        collection, success, error = initialize_rag_system(
            selected_backend["path"],
            selected_backend["collection"]
        )
    
    if not success:
        st.error(f"Failed to initialize RAG system: {error}")
        st.stop()
    
    # Display evaluation metrics if available
    if st.session_state.last_evaluation:
        display_evaluation_metrics(st.session_state.last_evaluation)
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                st.caption("Sources: " + "; ".join(message["sources"]))
    
    # Chat input
    if prompt := st.chat_input("Ask about NASA space missions..."):
        st.session_state.last_evaluation = None
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    outcome = rag_workflow.answer_question(
                        collection, prompt, openai_key, n_results=n_docs,
                        conversation_history=st.session_state.messages[:-1],
                        model=model_choice,
                    )
                except Exception as exc:
                    logger.error("RAG workflow failed: %s", exc)
                    st.error("Could not verify an answer right now. Please try again.")
                    st.stop()

                docs_result = outcome["retrieval_result"]
                contexts_list = docs_result["documents"][0]
                retrieved_ids = outcome["retrieved_ids"]
                st.session_state.last_contexts = contexts_list
                response = outcome["answer"]
                st.markdown(response)
                sources = (
                    rag_client.format_source_attributions(
                        docs_result["documents"][0], docs_result["metadatas"][0],
                        docs_result["ids"][0],
                    ) if outcome["status"] == "answered" else []
                )
                if sources:
                    st.caption("Sources: " + "; ".join(sources))

                if os.getenv("RAG_EVAL_CAPTURE") == "1":
                    try:
                        evaluation_pipeline.record_interaction(
                            Path(os.getenv("RAG_EVAL_LOG", "evaluation/interactions.jsonl")),
                            question=prompt,
                            answer=response,
                            retrieved_ids=retrieved_ids,
                            retrieved_contexts=contexts_list,
                            collection=selected_backend["collection"],
                            model=model_choice,
                            workflow_status=outcome["status"],
                            retrieval_retries=outcome["retrieval_retries"],
                            generation_retries=outcome["generation_retries"],
                        )
                    except OSError as exc:
                        logger.error(f"Could not save evaluation interaction: {exc}")
                
                # Score every factual answer; abstentions have no answer quality to score.
                if outcome["status"] == "answered":
                    with st.spinner("Evaluating response quality..."):
                        evaluation_scores = evaluate_response_quality(
                            prompt, 
                            response, 
                            contexts_list,
                            openai_key=openai_key
                        )
                        st.session_state.last_evaluation = evaluation_scores
                else:
                    st.session_state.last_evaluation = {"status": "not_applicable"}
        
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response,
                                          "sources": sources})
        st.rerun()


if __name__ == "__main__":
    main()
