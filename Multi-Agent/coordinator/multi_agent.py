"""Coordinates planner, researcher, executor, and reviewer agents."""
from typing import Callable

from agents.executor import ExecutorAgent
from agents.planner import PlannerAgent
from agents.research import ResearchAgent
from agents.reviewer import ReviewerAgent
from config import Settings, settings
from core.llm import GeminiUnavailableError
from ingest import load_document_index


class MultiAgentCoordinator:
    def __init__(self, cfg: Settings = settings):
        cfg.validate()
        self.cfg = cfg
        self.store = load_document_index(cfg)
        self.planner = PlannerAgent(cfg)
        self.researcher = ResearchAgent(cfg)
        self.executor = ExecutorAgent(cfg)
        self.reviewer = ReviewerAgent(cfg)

    def run(self, task: str, on_step: Callable[[str], None] | None = None) -> dict:
        if not task.strip():
            raise ValueError("Task must not be empty.")
        trace: list[str] = []

        def log(message: str) -> None:
            trace.append(message)
            if on_step:
                on_step(message)

        def unavailable(
            agent: str,
            error: GeminiUnavailableError,
            plan=None,
            research: str = "",
            evidence: list[dict] | None = None,
        ) -> dict:
            message = (
                f"{error} The workflow could not continue because the {agent} was unavailable."
            )
            log(message)
            return {
                "answer": message,
                "plan": plan,
                "research": research,
                "evidence": evidence or [],
                "trace": trace,
                "error": True,
            }

        log("Planner Agent: planning subtasks")
        try:
            plan = self.planner.plan(task.strip())
        except GeminiUnavailableError as exc:
            return unavailable("Planner Agent", exc)
        log(f"Planner Agent delegated {len(plan.subtasks)} subtask(s): " + "; ".join(plan.subtasks))

        log("Research Agent: retrieving documents and preparing findings")
        try:
            findings, evidence = self.researcher.research(plan, self.store)
        except GeminiUnavailableError as exc:
            return unavailable("Research Agent", exc, plan)
        log(f"Research Agent returned findings using {len(evidence)} retrieved passage(s)")

        log("Executor Agent: preparing the requested deliverable")
        try:
            answer = self.executor.execute(task.strip(), plan, findings)
        except GeminiUnavailableError as exc:
            return unavailable("Executor Agent", exc, plan, findings, evidence)

        log("Reviewer Agent: checking the deliverable")
        try:
            review = self.reviewer.review(task.strip(), answer)
        except GeminiUnavailableError as exc:
            warning = f"{exc} Returning the draft without reviewer approval."
            log(f"Reviewer Agent unavailable: {warning}")
            return {
                "answer": answer,
                "plan": plan,
                "research": findings,
                "evidence": evidence,
                "trace": trace,
                "reviewed": False,
                "warning": warning,
            }
        if not review.approved:
            log(f"Reviewer Agent requested corrections: {review.feedback}")
            log("Executor Agent: revising the deliverable")
            try:
                answer = self.executor.revise(task.strip(), answer, review.feedback)
            except GeminiUnavailableError as exc:
                return unavailable("Executor Agent", exc, plan, findings, evidence)
            log("Reviewer Agent: checking the corrected deliverable")
            try:
                review = self.reviewer.review(task.strip(), answer)
            except GeminiUnavailableError as exc:
                warning = f"{exc} Returning the corrected draft without reviewer approval."
                log(f"Reviewer Agent unavailable: {warning}")
                return {
                    "answer": answer,
                    "plan": plan,
                    "research": findings,
                    "evidence": evidence,
                    "trace": trace,
                    "reviewed": False,
                    "warning": warning,
                }
            if not review.approved:
                raise RuntimeError(
                    "Reviewer Agent did not approve the corrected deliverable: "
                    f"{review.feedback}"
                )
            log("Reviewer Agent approved the corrected deliverable")
        else:
            log("Reviewer Agent approved the deliverable")

        return {
            "answer": answer,
            "plan": plan,
            "research": findings,
            "evidence": evidence,
            "trace": trace,
            "reviewed": True,
        }
