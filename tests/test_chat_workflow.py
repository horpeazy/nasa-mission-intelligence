import unittest
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest


class ChatWorkflowTest(unittest.TestCase):
    def test_answer_keeps_source_legend_after_chat_rerun(self):
        outcome = {
            "status": "answered", "answer": "Apollo 11 landed on the Moon [1].",
            "retrieved_ids": ["chunk-1"], "retrieval_retries": 0,
            "generation_retries": 0,
            "retrieval_result": {
                "ids": [["chunk-1"]], "documents": [["Moon landing"]],
                "metadatas": [[{"source": "mission_report", "mission": "apollo_11"}]],
            },
        }
        backends = {"test": {"name": "test", "path": "/tmp", "collection": "nasa"}}
        with (
            patch.dict("os.environ", {"OPENAI_API_KEY": "test-key", "RAG_EVAL_CAPTURE": "0"}),
            patch("rag_client.discover_chroma_backends", return_value=backends),
            patch("rag_client.initialize_rag_system", return_value=Mock()),
            patch("rag_workflow.answer_question", return_value=outcome),
            patch("ragas_evaluator.evaluate_response_quality", return_value={
                "context_relevance": 0.9, "answer_relevancy": 0.8, "faithfulness": 1.0,
            }) as evaluate,
        ):
            app = AppTest.from_file("chat.py").run()
            app.chat_input[0].set_value("Where did Apollo 11 land?").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.checkbox), 0)
        evaluate.assert_called_once()
        self.assertTrue(any("chunk-1" in caption.value for caption in app.caption))
        self.assertTrue(any("[1]" in caption.value for caption in app.caption))

    def test_chat_shows_safe_result_and_records_retry_status(self):
        outcome = {
            "status": "insufficient_evidence",
            "answer": "I couldn't find enough information to answer reliably.",
            "retrieved_ids": [],
            "retrieval_retries": 1,
            "generation_retries": 0,
            "retrieval_result": {"ids": [[]], "documents": [[]], "metadatas": [[]]},
        }
        backends = {"test": {"name": "test", "path": "/tmp", "collection": "nasa"}}
        with (
            patch.dict("os.environ", {"OPENAI_API_KEY": "test-key", "RAG_EVAL_CAPTURE": "1"}),
            patch("rag_client.discover_chroma_backends", return_value=backends),
            patch("rag_client.initialize_rag_system", return_value=Mock()),
            patch("rag_workflow.answer_question", return_value=outcome) as workflow,
            patch("evaluation_pipeline.record_interaction") as record,
            patch("ragas_evaluator.evaluate_response_quality") as evaluate,
        ):
            app = AppTest.from_file("chat.py").run()
            app.chat_input[0].set_value("Where did it land?").run()

        self.assertFalse(app.exception)
        self.assertEqual(workflow.call_count, 1)
        self.assertEqual(workflow.call_args.args[1], "Where did it land?")
        self.assertIn(outcome["answer"], [item.value for item in app.markdown])
        self.assertEqual(record.call_args.kwargs["workflow_status"], "insufficient_evidence")
        self.assertEqual(record.call_args.kwargs["retrieval_retries"], 1)
        evaluate.assert_not_called()
        self.assertTrue(any("not applicable" in item.value.lower() for item in app.sidebar.info))


if __name__ == "__main__":
    unittest.main()
