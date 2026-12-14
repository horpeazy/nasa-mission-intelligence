import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import chromadb

import rag_client
from embedding_pipeline import ChromaEmbeddingPipelineTextOnly


class RagClientIntegrationTest(unittest.TestCase):
    def test_context_deduplicates_text_and_maps_citations_to_source_ids(self):
        docs = ["Apollo 11 landed on the Moon.", "Apollo 11 landed on the Moon.",
                "The site was the Sea of Tranquility."]
        metadata = [
            {"source": "mission_report", "mission": "apollo_11", "file_path": "data_text/apollo11/mission_report.txt"},
            {"source": "copy", "mission": "apollo_11"},
            {"source": "landing_report", "mission": "apollo_11"},
        ]
        context = rag_client.format_context(docs, metadata, ["chunk-a", "chunk-b", "chunk-c"])
        sources = rag_client.format_source_attributions(docs, metadata, ["chunk-a", "chunk-b", "chunk-c"])
        self.assertEqual(context.count("Apollo 11 landed on the Moon."), 1)
        self.assertIn("SOURCE [1]", context)
        self.assertIn("chunk-a", context)
        self.assertIn("SOURCE [2]", context)
        self.assertIn("chunk-c", context)
        self.assertNotIn("chunk-b", context)
        self.assertEqual(len(sources), 2)
        self.assertIn("chunk-c", sources[1])

    def test_retrieval_uses_ui_key_and_returns_chroma_result(self):
        collection = Mock()
        collection.metadata = {"embedding_model": "text-embedding-3-small"}
        expected = {
            "documents": [["Apollo 11 landed on the Moon."]],
            "metadatas": [[{"mission": "apollo11"}]],
        }
        collection.query.return_value = expected
        embedding_response = Mock()
        embedding_response.data = [Mock(embedding=[0.1, 0.2])]

        with patch("rag_client.OpenAI") as openai, patch.dict(
            "rag_client.os.environ", {"OPENAI_API_KEY": "stale-key"}
        ):
            openai.return_value.embeddings.create.return_value = embedding_response
            result = rag_client.retrieve_documents(
                collection, "Moon landing", api_key="sidebar-key"
            )

        self.assertEqual(result, expected)
        self.assertEqual(openai.call_args.kwargs["api_key"], "sidebar-key")
        self.assertEqual(
            collection.query.call_args.kwargs["query_embeddings"], [0.1, 0.2]
        )
        self.assertEqual(
            openai.return_value.embeddings.create.call_args.kwargs["model"],
            "text-embedding-3-small",
        )

    def test_retrieval_uses_model_recorded_on_collection(self):
        collection = Mock()
        collection.metadata = {"embedding_model": "text-embedding-3-large"}
        collection.query.return_value = {"ids": [[]], "documents": [[]], "metadatas": [[]]}
        with patch("rag_client.OpenAI") as openai:
            openai.return_value.embeddings.create.return_value.data = [Mock(embedding=[0.1])]
            rag_client.retrieve_documents(collection, "Moon", api_key="key")
        self.assertEqual(
            openai.return_value.embeddings.create.call_args.kwargs["model"],
            "text-embedding-3-large",
        )

    def test_retrieval_uses_legacy_chroma_embedding_configuration(self):
        collection = Mock()
        collection.metadata = None
        collection.configuration_json = {
            "embedding_function": {"name": "openai", "config": {
                "model_name": "text-embedding-3-large"
            }}
        }
        collection.query.return_value = {"ids": [[]], "documents": [[]], "metadatas": [[]]}
        with patch("rag_client.OpenAI") as openai:
            openai.return_value.embeddings.create.return_value.data = [Mock(embedding=[0.1])]
            rag_client.retrieve_documents(collection, "Moon", api_key="key")
        self.assertEqual(
            openai.return_value.embeddings.create.call_args.kwargs["model"],
            "text-embedding-3-large",
        )

    def test_retrieval_rejects_collection_with_unknown_model(self):
        collection = Mock(metadata=None, configuration_json={})
        with patch("rag_client.OpenAI") as openai:
            with self.assertRaisesRegex(ValueError, "embedding model"):
                rag_client.retrieve_documents(collection, "Moon", api_key="key")
        openai.return_value.embeddings.create.assert_not_called()

    def test_retrieval_rejects_conflicting_model_records(self):
        collection = Mock(
            metadata={"embedding_model": "text-embedding-3-large"},
            configuration_json={"embedding_function": {"name": "openai", "config": {
                "model_name": "text-embedding-3-small"
            }}},
        )
        with patch("rag_client.OpenAI") as openai:
            with self.assertRaisesRegex(ValueError, "conflicts"):
                rag_client.retrieve_documents(collection, "Moon", api_key="key")
        openai.return_value.embeddings.create.assert_not_called()

    def test_retrieval_error_propagates(self):
        collection = Mock(metadata={"embedding_model": "text-embedding-3-small"})
        with patch("rag_client.OpenAI", side_effect=RuntimeError("API unavailable")):
            with self.assertRaisesRegex(RuntimeError, "API unavailable"):
                rag_client.retrieve_documents(collection, "Moon", api_key="key")

    def test_default_pipeline_directory_is_discovered(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "chroma_db_openai"
            collection = chromadb.PersistentClient(path=str(directory)).get_or_create_collection(
                "nasa_space_missions_text"
            )
            collection.add(ids=["one"], documents=["Moon"], embeddings=[[0.1, 0.2]])
            with patch("rag_client.Path", return_value=Path(root)):
                backends = rag_client.discover_chroma_backends()

        backend = backends["chroma_db_openai:nasa_space_missions_text"]
        self.assertEqual(backend["path"], str(directory))
        self.assertEqual(backend["collection"], "nasa_space_missions_text")
        self.assertEqual(backend["count"], 1)

    def test_collection_info_counts_ids(self):
        pipeline = ChromaEmbeddingPipelineTextOnly.__new__(
            ChromaEmbeddingPipelineTextOnly
        )
        pipeline.collection_name = "example"
        pipeline.collection = chromadb.Client().get_or_create_collection("collection_info_test")
        self.assertEqual(pipeline.get_collection_info()["document_count"], 0)
        pipeline.collection.add(ids=["one"], documents=["Moon"], embeddings=[[0.1, 0.2]])
        self.assertEqual(pipeline.get_collection_info()["document_count"], 1)
