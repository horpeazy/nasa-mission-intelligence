import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from embedding_pipeline import ChromaEmbeddingPipelineTextOnly


class ProcessTextFileTest(unittest.TestCase):
    def test_empty_collection_records_configured_embedding_model(self):
        collection = Mock(metadata=None)
        collection.count.return_value = 0
        with (
            patch("embedding_pipeline.OpenAI"),
            patch("embedding_pipeline.OpenAIEmbeddingFunction"),
            patch("embedding_pipeline.chromadb.PersistentClient") as chroma,
        ):
            chroma.return_value.get_or_create_collection.return_value = collection
            ChromaEmbeddingPipelineTextOnly(
                "key", "https://example.test/v1", embedding_model="text-embedding-3-large"
            )
        collection.modify.assert_called_once_with(
            metadata={"embedding_model": "text-embedding-3-large"}
        )

    def test_existing_collection_rejects_different_embedding_model(self):
        collection = Mock(metadata={"embedding_model": "text-embedding-3-small"})
        collection.count.return_value = 5
        with (
            patch("embedding_pipeline.OpenAI"),
            patch("embedding_pipeline.OpenAIEmbeddingFunction"),
            patch("embedding_pipeline.chromadb.PersistentClient") as chroma,
        ):
            chroma.return_value.get_or_create_collection.return_value = collection
            with self.assertRaisesRegex(ValueError, "embedding model"):
                ChromaEmbeddingPipelineTextOnly(
                    "key", "https://example.test/v1", embedding_model="text-embedding-3-large"
                )
        collection.modify.assert_not_called()

    def test_untagged_nonempty_collection_rejects_custom_model(self):
        collection = Mock(metadata=None)
        collection.count.return_value = 5
        with (
            patch("embedding_pipeline.OpenAI"),
            patch("embedding_pipeline.OpenAIEmbeddingFunction"),
            patch("embedding_pipeline.chromadb.PersistentClient") as chroma,
        ):
            chroma.return_value.get_or_create_collection.return_value = collection
            with self.assertRaisesRegex(ValueError, "unknown embedding model"):
                ChromaEmbeddingPipelineTextOnly(
                    "key", "https://example.test/v1", embedding_model="text-embedding-3-large"
                )

    def test_untagged_collection_uses_chroma_config_to_detect_model_mismatch(self):
        collection = Mock(metadata=None)
        collection.count.return_value = 5
        collection.configuration_json = {"embedding_function": {
            "name": "openai", "config": {"model_name": "text-embedding-3-small"}
        }}
        with (
            patch("embedding_pipeline.OpenAI"),
            patch("embedding_pipeline.OpenAIEmbeddingFunction"),
            patch("embedding_pipeline.chromadb.PersistentClient") as chroma,
        ):
            chroma.return_value.get_or_create_collection.return_value = collection
            with self.assertRaisesRegex(ValueError, "embedding model"):
                ChromaEmbeddingPipelineTextOnly(
                    "key", "https://example.test/v1", embedding_model="text-embedding-3-large"
                )

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.file_path = Path(self.temp_dir.name) / "apollo11" / "sample.txt"
        self.file_path.parent.mkdir()
        self.pipeline = ChromaEmbeddingPipelineTextOnly.__new__(
            ChromaEmbeddingPipelineTextOnly
        )

    def test_empty_file_returns_no_documents(self):
        self.file_path.write_text("  \n", encoding="utf-8")
        self.assertEqual(self.pipeline.process_text_file(self.file_path), [])

    def test_invalid_utf8_raises_instead_of_looking_empty(self):
        self.file_path.write_bytes(b"\xff")
        with self.assertRaises(UnicodeDecodeError):
            self.pipeline.process_text_file(self.file_path)

    def test_file_error_is_counted_without_attempting_ingestion(self):
        self.file_path.write_bytes(b"\xff")
        self.pipeline.scan_text_files_only = Mock(return_value=[self.file_path])
        self.pipeline.add_documents_to_collection = Mock()

        stats = self.pipeline.process_all_text_data(self.temp_dir.name)

        self.assertEqual(stats["errors"], 1)
        self.assertEqual(stats["files_processed"], 0)
        self.assertEqual(stats["total_chunks"], 0)
        self.pipeline.add_documents_to_collection.assert_not_called()

    def test_chunks_keep_exact_overlap_across_long_words_and_paragraphs(self):
        self.pipeline.chunk_size = 10
        self.pipeline.chunk_overlap = 3
        self.pipeline.separators = ["\n\n", "\n", ". ", " ", ""]
        for text in ("abcdefghijk lmno", "alpha beta gamma delta\n\nother words here"):
            chunks = [chunk for chunk, _ in self.pipeline.chunk_text(text, {"source": "sample"})]
            self.assertGreater(len(chunks), 1)
            self.assertTrue(all(0 < len(chunk) <= 10 for chunk in chunks))
            self.assertTrue(all(left[-3:] == right[:3] for left, right in zip(chunks, chunks[1:])))
            self.assertEqual(chunks[0] + "".join(chunk[3:] for chunk in chunks[1:]), text.strip())

    def test_chunk_parameters_reject_impossible_overlap(self):
        self.pipeline.chunk_size = 10
        self.pipeline.chunk_overlap = 10
        self.pipeline.separators = [" ", ""]
        with self.assertRaisesRegex(ValueError, "chunk_overlap"):
            self.pipeline.chunk_text("one two three four", {"source": "sample"})


if __name__ == "__main__":
    unittest.main()
