"""Reviewer agent: checks deliverables and returns actionable corrections."""
from pydantic import BaseModel, Field

from config import Settings, settings
from core.llm import generate_structured


class Review(BaseModel):
    approved: bool
    feedback: str = Field(description="Specific issues to correct, or a short approval note")


class ReviewerAgent:
    def __init__(self, cfg: Settings = settings):
        self.cfg = cfg

    def review(self, task: str, draft: str) -> Review:
        return generate_structured(
            f"User request:\n{task}\n\nDraft:\n{draft}",
            Review,
            system_instruction=(
                "You are the Reviewer Agent. Check whether the draft answers the request, "
                "is coherent, beginner-appropriate when requested, and avoids unsupported "
                "claims. Approve only if it is fit to return; otherwise provide concise "
                "actionable corrections."
            ),
            temperature=0,
            response_schema=Review,
            cfg=self.cfg,
        )
