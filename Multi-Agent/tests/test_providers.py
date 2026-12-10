import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from pydantic import BaseModel

from config import Settings
from core.embeddings import (
    IndexCompatibilityError,
    LocalEmbeddings,
    load_faiss_index,
    save_faiss_index,
    similarity_search_with_relevance_scores,
)
from core.llm import GeminiClient
from ingest import load_document_index
from memory import VectorMemory


class SampleOutput(BaseModel):
    answer: str


class GeminiClientTests(unittest.TestCase):
    def setUp(self):
        self.client = GeminiClient(
            Settings(gemini_api_key="test-key", gemini_max_retries=0)
        )

    def test_text_generation_uses_gemini_sdk(self):
        self.client.client.models.generate_content = Mock(
            return_value=SimpleNamespace(text="Gemini response", parsed=None)
        )
        result = self.client.generate_text("Prompt")
        self.assertEqual(result, "Gemini response")
        self.client.client.models.generate_content.assert_called_once()

    def test_structured_generation_validates_pydantic_output(self):
        self.client.client.models.generate_content = Mock(
            return_value=SimpleNamespace(
                text=json.dumps({"answer": "validated"}), parsed=None
            )
        )
        result = self.client.generate_structured("Prompt", SampleOutput)
        self.assertEqual(result, SampleOutput(answer="validated"))

    def test_empty_model_response_is_reported(self):
        self.client.client.models.generate_content = Mock(
            return_value=SimpleNamespace(text="", parsed=None)
        )
        with self.assertRaisesRegex(RuntimeError, "empty response"):
            self.client.generate_text("Prompt")

    def test_invalid_json_response_is_reported(self):
        self.client.client.models.generate_content = Mock(
            return_value=SimpleNamespace(text="not-json", parsed=None)
        )
        with self.assertRaisesRegex(RuntimeError, "invalid JSON"):
            self.client.generate_structured("Prompt", SampleOutput)

    def test_quota_errors_are_reported_without_api_key(self):
        class ApiFailure(Exception):
            code = 429

            def __init__(self):
                super().__init__("429 RESOURCE_EXHAUSTED")
                self.details = {
                    "error": {
                        "message": (
                            "You exceeded your current quota. Check your plan and billing."
                        ),
                        "details": [
                            {
                                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                                "violations": [
                                    {
                                        "quotaId": (
                                            "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
                                        )
                                    }
                                ],
                            }
                        ],
                    }
                }
                self.response = SimpleNamespace(
                    headers={"Retry-After": "120"}
                )

        self.client.max_retries = 5
        self.client.client.models.generate_content = Mock(
            side_effect=ApiFailure()
        )
        with patch("core.llm.time.sleep") as sleep, self.assertLogs(
            "core.llm", level="ERROR"
        ) as captured:
            with self.assertRaisesRegex(RuntimeError, "quota is exhausted") as error:
                self.client.generate_text("Prompt")
        self.assertNotIn("test-key", str(error.exception))
        self.client.client.models.generate_content.assert_called_once()
        sleep.assert_not_called()
        logs = "\n".join(captured.output)
        self.assertIn(self.client.model, logs)
        self.assertIn("429", logs)
        self.assertIn("after 0 retries", logs)
        self.assertNotIn("test-key", logs)

    def test_service_unavailable_retries_with_increasing_jittered_delays(self):
        class ApiFailure(Exception):
            def __init__(self, code):
                super().__init__(f"temporary failure {code}")
                self.code = code

        self.client.max_retries = 2
        self.client.client.models.generate_content = Mock(
            side_effect=[
                ApiFailure(503),
                ApiFailure(503),
                SimpleNamespace(text="Recovered", parsed=None),
            ]
        )
        with patch("core.llm.time.sleep") as sleep, patch(
            "core.llm.random.uniform", return_value=0.1
        ):
            self.assertEqual(self.client.generate_text("Prompt"), "Recovered")

        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list],
            [0.6, 1.1],
        )
        self.assertEqual(
            self.client.client.models.generate_content.call_count,
            3,
        )

    def test_rate_limit_retries_but_invalid_api_key_does_not(self):
        class ApiFailure(Exception):
            def __init__(self, code, message):
                super().__init__(message)
                self.code = code

        self.client.max_retries = 3
        self.client.client.models.generate_content = Mock(
            side_effect=ApiFailure(429, "rate limited")
        )
        with patch("core.llm.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "temporarily rate-limited"):
                self.client.generate_text("Prompt")
        self.assertEqual(
            self.client.client.models.generate_content.call_count,
            4,
        )

        for status in (401, 403):
            with self.subTest(status=status):
                self.client.client.models.generate_content.reset_mock(
                    side_effect=True
                )
                self.client.client.models.generate_content.side_effect = ApiFailure(
                    status, "invalid API key test-key"
                )
                with self.assertLogs("core.llm", level="ERROR") as captured:
                    with self.assertRaisesRegex(RuntimeError, "rejected the API key"):
                        self.client.generate_text("Prompt")
                self.assertEqual(
                    self.client.client.models.generate_content.call_count,
                    1,
                )
                self.assertNotIn("test-key", "\n".join(captured.output))
                self.assertIn(str(status), "\n".join(captured.output))

    def test_temporary_429_honors_retry_after_header(self):
        class ApiFailure(Exception):
            code = 429

            def __init__(self):
                super().__init__("rate limit, please retry")
                self.response = SimpleNamespace(
                    headers={"Retry-After": "7"}
                )

        self.client.max_retries = 1
        self.client.client.models.generate_content = Mock(
            side_effect=[
                ApiFailure(),
                SimpleNamespace(text="Recovered", parsed=None),
            ]
        )
        with patch("core.llm.random.uniform", return_value=0.1), patch(
            "core.llm.time.sleep"
        ) as sleep, self.assertLogs("core.llm", level="WARNING") as captured:
            self.assertEqual(self.client.generate_text("Prompt"), "Recovered")

        sleep.assert_called_once_with(7.0)
        logs = "\n".join(captured.output)
        self.assertIn(self.client.model, logs)
        self.assertIn("429", logs)
        self.assertIn("retry count 1/1", logs)

    def test_temporary_network_failure_is_retried(self):
        self.client.max_retries = 1
        self.client.client.models.generate_content = Mock(
            side_effect=[
                TimeoutError("connection timed out"),
                SimpleNamespace(text="Recovered", parsed=None),
            ]
        )
        with patch("core.llm.time.sleep"):
            self.assertEqual(self.client.generate_text("Prompt"), "Recovered")
        self.assertEqual(
            self.client.client.models.generate_content.call_count,
            2,
        )

    def test_gateway_timeout_is_retried(self):
        class ApiFailure(Exception):
            code = 504

        self.client.max_retries = 1
        self.client.client.models.generate_content = Mock(
            side_effect=[
                ApiFailure("gateway timeout"),
                SimpleNamespace(text="Recovered", parsed=None),
            ]
        )
        with patch("core.llm.time.sleep"):
            self.assertEqual(self.client.generate_text("Prompt"), "Recovered")
        self.assertEqual(
            self.client.client.models.generate_content.call_count,
            2,
        )

    def test_retry_limit_is_capped_at_five_and_returns_friendly_error(self):
        self.client = GeminiClient(
            Settings(gemini_api_key="test-key", gemini_max_retries=50)
        )
        self.client.client.models.generate_content = Mock(
            side_effect=RuntimeError("503 UNAVAILABLE")
        )
        with patch("core.llm.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "temporarily unavailable"):
                self.client.generate_text("Prompt")
        self.assertEqual(
            self.client.client.models.generate_content.call_count,
            6,
        )

    def test_configured_timeout_is_passed_to_gemini_sdk_in_milliseconds(self):
        with patch("core.llm.genai.Client") as sdk_client:
            GeminiClient(
                Settings(
                    gemini_api_key="test-key",
                    gemini_timeout_seconds=2.5,
                )
            )
        self.assertEqual(
            sdk_client.call_args.kwargs["http_options"].timeout,
            2500,
        )

    def test_missing_api_key_is_reported(self):
        with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY"):
            GeminiClient(Settings(gemini_api_key=""))


class LocalEmbeddingIndexTests(unittest.TestCase):
    def test_faiss_index_saves_loads_and_retrieves_with_same_model(self):
        embeddings = LocalEmbeddings()
        with tempfile.TemporaryDirectory() as temp_dir:
            store = FAISS.from_documents(
                [Document(page_content="Artificial intelligence learning roadmap.")],
                embeddings,
            )
            save_faiss_index(store, temp_dir, embeddings)
            loaded = load_faiss_index(temp_dir, embeddings)
            results = similarity_search_with_relevance_scores(
                loaded, "AI learning plan", k=1
            )
            self.assertEqual(len(results), 1)
            self.assertIn("Artificial intelligence", results[0][0].page_content)
            self.assertGreaterEqual(results[0][1], 0)
            self.assertLessEqual(results[0][1], 1)

    def test_faiss_index_rejects_another_embedding_model(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            other = LocalEmbeddings("another/model")
            Path(temp_dir, "embedding_model.json").write_text(
                json.dumps(
                    {"provider": "local", "model": "old/model", "dimension": 384}
                ),
                encoding="utf-8",
            )
            with self.assertRaises(IndexCompatibilityError):
                load_faiss_index(temp_dir, other)

    def test_existing_document_index_is_archived_and_rebuilt_if_incompatible(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temp_dir:
            index_dir = Path(temp_dir, "faiss")
            index_dir.mkdir()
            Path(index_dir, "index.faiss").touch()
            cfg = Settings(index_dir=str(index_dir), docs_dir=temp_dir)
            expected_store = object()
            with patch("ingest.LocalEmbeddings", return_value=object()):
                with patch(
                    "ingest.load_faiss_index",
                    side_effect=[IndexCompatibilityError("old model"), expected_store],
                ):
                    with patch("ingest.archive_incompatible_index") as archive:
                        with patch("ingest.build_index") as rebuild:
                            result = load_document_index(cfg)
            self.assertIs(result, expected_store)
            archive.assert_called_once_with(str(index_dir))
            rebuild.assert_called_once_with(cfg)

    def test_incompatible_memory_index_is_archived_without_deleting_it(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory_dir = Path(temp_dir, "memory_index")
            memory_dir.mkdir()
            index_file = Path(memory_dir, "index.faiss")
            index_file.write_text("old vectors", encoding="utf-8")
            Path(memory_dir, "embedding_model.json").write_text(
                json.dumps(
                    {"provider": "local", "model": "old/model", "dimension": 384}
                ),
                encoding="utf-8",
            )
            VectorMemory(LocalEmbeddings(), Settings(memory_dir=str(memory_dir)))
            backup = Path(temp_dir, "memory_index.incompatible-1", "index.faiss")
            self.assertTrue(backup.is_file())
            self.assertEqual(backup.read_text(encoding="utf-8"), "old vectors")


if __name__ == "__main__":
    unittest.main()