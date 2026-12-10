import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agents.executor import ExecutorAgent
from agents.planner import Plan, PlannerAgent
from agents.research import ResearchAgent
from agents.reviewer import Review, ReviewerAgent
from config import Settings
from coordinator.multi_agent import MultiAgentCoordinator
from core.llm import GeminiUnavailableError
from langchain_core.documents import Document


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Settings(gemini_api_key="test-key")

    @patch("agents.planner.generate_structured")
    def test_planner_returns_delegated_subtasks(self, generate):
        expected = Plan(subtasks=["Research AI", "Draft roadmap"], search_query="AI roadmap")
        generate.return_value = expected
        self.assertEqual(PlannerAgent(self.cfg).plan("Create a roadmap"), expected)

    @patch("agents.research.generate_text")
    def test_research_agent_retrieves_and_summarizes_evidence(self, generate):
        store = SimpleNamespace(
            similarity_search_with_score=lambda query, k, **kwargs: [
                (
                    Document(
                        page_content="AI is a field of computer science.",
                        metadata={"source": "ai.txt"},
                    ),
                    0.1,
                )
            ]
        )
        generate.return_value = "AI findings"
        plan = Plan(subtasks=["Research"], search_query="AI")
        findings, evidence = ResearchAgent(self.cfg).research(plan, store)
        self.assertEqual(findings, "AI findings")
        self.assertEqual(evidence[0]["source"], "ai.txt")

    @patch("agents.executor.generate_text")
    def test_executor_creates_requested_deliverable(self, generate):
        generate.return_value = "Roadmap draft"
        plan = Plan(subtasks=["Research"], search_query="AI")
        result = ExecutorAgent(self.cfg).execute("Create a roadmap", plan, "Research")
        self.assertEqual(result, "Roadmap draft")

    @patch("agents.reviewer.generate_structured")
    def test_reviewer_returns_validated_review(self, generate):
        expected = Review(approved=False, feedback="Add beginner prerequisites.")
        generate.return_value = expected
        self.assertEqual(ReviewerAgent(self.cfg).review("Create a roadmap", "Draft"), expected)


class CoordinatorTests(unittest.TestCase):
    def test_temporary_planner_failure_returns_a_friendly_workflow_error(self):
        coordinator = object.__new__(MultiAgentCoordinator)
        coordinator.planner = SimpleNamespace(
            plan=lambda task: (_ for _ in ()).throw(
                GeminiUnavailableError(
                    "Gemini is temporarily unavailable (HTTP 503). Please retry."
                )
            )
        )
        coordinator.store = object()

        result = coordinator.run("Create a roadmap")

        self.assertTrue(result["error"])
        self.assertIn("Planner Agent", result["answer"])
        self.assertIn("temporarily unavailable", result["answer"])

    def test_temporary_reviewer_failure_returns_unreviewed_draft(self):
        coordinator = object.__new__(MultiAgentCoordinator)
        coordinator.planner = SimpleNamespace(
            plan=lambda task: Plan(subtasks=["Research"], search_query="AI")
        )
        coordinator.researcher = SimpleNamespace(
            research=lambda plan, store: ("Findings", [])
        )
        coordinator.executor = SimpleNamespace(
            execute=lambda task, plan, research: "Draft"
        )
        coordinator.reviewer = SimpleNamespace(
            review=lambda task, draft: (_ for _ in ()).throw(
                GeminiUnavailableError("Gemini is temporarily unavailable.")
            )
        )
        coordinator.store = object()

        result = coordinator.run("Create a roadmap")

        self.assertEqual(result["answer"], "Draft")
        self.assertFalse(result["reviewed"])
        self.assertIn("without reviewer approval", result["warning"])

    def test_coordinates_all_agents_and_returns_final_answer_and_trace(self):
        coordinator = object.__new__(MultiAgentCoordinator)
        coordinator.planner = SimpleNamespace(
            plan=lambda task: Plan(subtasks=["Research AI", "Build roadmap"], search_query="AI roadmap")
        )
        coordinator.researcher = SimpleNamespace(
            research=lambda plan, store: ("Research findings", [{"source": "ai.txt"}])
        )
        coordinator.executor = SimpleNamespace(
            execute=lambda task, plan, research: "Final roadmap"
        )
        coordinator.reviewer = SimpleNamespace(
            review=lambda task, draft: Review(approved=True, feedback="Looks good.")
        )
        coordinator.store = object()

        logs = []
        result = coordinator.run("Create an AI roadmap", on_step=logs.append)

        self.assertEqual(result["answer"], "Final roadmap")
        self.assertEqual(len(result["evidence"]), 1)
        self.assertTrue(any("delegated 2 subtask(s)" in line for line in logs))
        self.assertTrue(any("Reviewer Agent approved" in line for line in logs))

    def test_reviewer_correction_is_checked_before_return(self):
        coordinator = object.__new__(MultiAgentCoordinator)
        coordinator.planner = SimpleNamespace(
            plan=lambda task: Plan(subtasks=["Research"], search_query="AI")
        )
        coordinator.researcher = SimpleNamespace(research=lambda plan, store: ("Findings", []))
        coordinator.executor = SimpleNamespace(
            execute=lambda task, plan, research: "Draft",
            revise=lambda task, draft, feedback: "Corrected draft",
        )
        review_calls = iter(
            [
                Review(approved=False, feedback="Add steps."),
                Review(approved=True, feedback="Approved."),
            ]
        )
        coordinator.reviewer = SimpleNamespace(
            review=lambda task, draft: next(review_calls)
        )
        coordinator.store = object()

        result = coordinator.run("Create a roadmap")
        self.assertEqual(result["answer"], "Corrected draft")
        self.assertTrue(any("checking the corrected" in line for line in result["trace"]))

    def test_rejected_corrected_output_fails_explicitly(self):
        coordinator = object.__new__(MultiAgentCoordinator)
        coordinator.planner = SimpleNamespace(
            plan=lambda task: Plan(subtasks=["Research"], search_query="AI")
        )
        coordinator.researcher = SimpleNamespace(research=lambda plan, store: ("Findings", []))
        coordinator.executor = SimpleNamespace(
            execute=lambda task, plan, research: "Draft",
            revise=lambda task, draft, feedback: "Still incorrect",
        )
        coordinator.reviewer = SimpleNamespace(
            review=lambda task, draft: Review(approved=False, feedback="Missing key steps.")
        )
        coordinator.store = object()

        with self.assertRaisesRegex(RuntimeError, "did not approve"):
            coordinator.run("Create a roadmap")


if __name__ == "__main__":
    unittest.main()
