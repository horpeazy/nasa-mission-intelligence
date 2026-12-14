import unittest
import uuid
from pathlib import Path
from unittest.mock import Mock

import chromadb

from embedding_pipeline import ChromaEmbeddingPipelineTextOnly


class FailSecondAdd:
    def __init__(self, collection):
        self.collection = collection
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.collection, name)

    def add(self, **kwargs):
        self.calls += 1
        if self.calls == 2:
            raise RuntimeError("simulated add failure")
        return self.collection.add(**kwargs)


class FailFirstGet:
    def __init__(self, collection):
        self.collection = collection
        self.failed = False

    def __getattr__(self, name):
        return getattr(self.collection, name)

    def get(self, **kwargs):
        if not self.failed:
            self.failed = True
            raise RuntimeError("simulated read failure")
        return self.collection.get(**kwargs)


class FailSecondUpdate:
    def __init__(self, collection):
        self.collection = collection
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.collection, name)

    def update(self, **kwargs):
        self.calls += 1
        if self.calls == 2:
            raise RuntimeError("simulated update failure")
        return self.collection.update(**kwargs)


class ReplaceDocumentsTest(unittest.TestCase):
    def setUp(self):
        self.pipeline = ChromaEmbeddingPipelineTextOnly.__new__(
            ChromaEmbeddingPipelineTextOnly
        )
        self.pipeline.collection = chromadb.Client().get_or_create_collection(
            f"replace_test_{uuid.uuid4().hex}"
        )
        self.pipeline.get_embedding = lambda text: [float(len(text)), 1.0]
        self.file_path = Path("/tmp/apollo11/sample.txt")

    def metadata(self, index):
        return {"source": "sample", "mission": "apollo_11", "chunk_index": index}

    def seed(self):
        self.pipeline.collection.add(
            ids=["apollo_11_sample_chunk_0000", "apollo_11_sample_chunk_0001"],
            documents=["old first", "old second"],
            metadatas=[self.metadata(0), self.metadata(1)],
            embeddings=[[1.0, 1.0], [2.0, 1.0]],
        )

    def test_embedding_failure_keeps_old_chunks(self):
        self.seed()

        def fail_embedding(text):
            raise RuntimeError("embedding unavailable")

        self.pipeline.get_embedding = fail_embedding
        with self.assertRaisesRegex(RuntimeError, "embedding unavailable"):
            self.pipeline.add_documents_to_collection(
                [("new first", self.metadata(0))], self.file_path,
                update_mode="replace",
            )

        self.assertEqual(
            set(self.pipeline.collection.get()["documents"]),
            {"old first", "old second"},
        )

    def test_embedding_helper_propagates_api_failure(self):
        self.pipeline.openai_client = Mock()
        self.pipeline.openai_client.embeddings.create.side_effect = RuntimeError(
            "embedding unavailable"
        )
        self.pipeline.embedding_model = "test-model"

        with self.assertRaisesRegex(RuntimeError, "embedding unavailable"):
            ChromaEmbeddingPipelineTextOnly.get_embedding(self.pipeline, "new first")

    def test_partial_add_failure_restores_old_chunks(self):
        self.seed()
        self.pipeline.collection = FailSecondAdd(self.pipeline.collection)

        with self.assertRaisesRegex(RuntimeError, "simulated add failure"):
            self.pipeline.add_documents_to_collection(
                [("new first", self.metadata(0)), ("new second", self.metadata(1))],
                self.file_path, batch_size=1, update_mode="replace",
            )

        stored = self.pipeline.collection.get()
        self.assertEqual(set(stored["documents"]), {"old first", "old second"})
        self.assertEqual(len(stored["ids"]), 2)

    def test_read_failure_keeps_old_chunks(self):
        self.seed()
        self.pipeline.collection = FailFirstGet(self.pipeline.collection)

        with self.assertRaisesRegex(RuntimeError, "simulated read failure"):
            self.pipeline.add_documents_to_collection(
                [("new first", self.metadata(0))], self.file_path,
                update_mode="replace",
            )

        self.assertEqual(
            set(self.pipeline.collection.get()["documents"]),
            {"old first", "old second"},
        )

    def test_empty_replace_does_not_erase_old_chunks(self):
        self.seed()
        with self.assertRaises(ValueError):
            self.pipeline.add_documents_to_collection(
                [], self.file_path, update_mode="replace"
            )
        self.assertEqual(self.pipeline.collection.count(), 2)

    def test_successful_replace_removes_stale_chunks(self):
        self.seed()
        stats = self.pipeline.add_documents_to_collection(
            [("new first", self.metadata(0))], self.file_path,
            update_mode="replace",
        )
        self.assertEqual(stats, {"added": 1, "updated": 0, "skipped": 0})
        self.assertEqual(self.pipeline.collection.get()["documents"], ["new first"])

    def test_skip_does_not_request_an_embedding(self):
        self.seed()

        def fail_embedding(text):
            raise AssertionError("skipped document should not be embedded")

        self.pipeline.get_embedding = fail_embedding
        stats = self.pipeline.add_documents_to_collection(
            [("new first", self.metadata(0))], self.file_path,
            update_mode="skip",
        )
        self.assertEqual(stats["skipped"], 1)
        self.assertEqual(self.pipeline.collection.count(), 2)

    def test_update_removes_stale_chunks_after_file_shrinks(self):
        self.seed()
        stats = self.pipeline.add_documents_to_collection(
            [("new first", self.metadata(0))], self.file_path,
            update_mode="update",
        )
        self.assertEqual(stats["updated"], 1)
        self.assertEqual(self.pipeline.collection.get()["documents"], ["new first"])

    def test_update_failure_does_not_delete_stale_chunks(self):
        self.seed()
        self.pipeline.collection.add(
            ids=["apollo_11_sample_chunk_0002"],
            documents=["old third"], metadatas=[self.metadata(2)],
            embeddings=[[3.0, 1.0]],
        )
        self.pipeline.collection = FailSecondUpdate(self.pipeline.collection)
        with self.assertRaisesRegex(RuntimeError, "simulated update failure"):
            self.pipeline.add_documents_to_collection(
                [("new first", self.metadata(0)), ("new second", self.metadata(1))],
                self.file_path, batch_size=1, update_mode="update",
            )
        stored = self.pipeline.collection.get()
        self.assertIn("apollo_11_sample_chunk_0002", stored["ids"])
        self.assertEqual(self.pipeline.collection.count(), 3)


if __name__ == "__main__":
    unittest.main()
