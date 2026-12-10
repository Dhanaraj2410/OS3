"""Executor agent: produces the requested deliverable from the plan and research."""
from config import Settings, settings
from core.llm import generate_text
from agents.planner import Plan


class ExecutorAgent:
    def __init__(self, cfg: Settings = settings):
        self.cfg = cfg

    def execute(self, task: str, plan: Plan, research: str) -> str:
        return generate_text(
            f"User request:\n{task}\n\nSubtasks:\n{plan.subtasks}\n\nResearch:\n{research}",
            system_instruction=(
                "You are the Executor Agent. Complete the user's request using the plan and "
                "research. Make the result clear, practical, and appropriate for the audience."
            ),
            temperature=0.3,
            max_output_tokens=4096,
            cfg=self.cfg,
        )

    def revise(self, task: str, draft: str, feedback: str) -> str:
        return generate_text(
            f"User request:\n{task}\n\nDraft:\n{draft}\n\nReviewer feedback:\n{feedback}",
            system_instruction=(
                "You are the Executor Agent. Revise the draft to address the reviewer's "
                "feedback while preserving correct, useful content."
            ),
            temperature=0.2,
            max_output_tokens=4096,
            cfg=self.cfg,
        )
