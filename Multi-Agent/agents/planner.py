"""Planner agent: breaks user requests into executable subtasks."""
from pydantic import BaseModel, Field

from config import Settings, settings
from core.llm import generate_structured


class Plan(BaseModel):
    subtasks: list[str] = Field(min_length=1)
    search_query: str = Field(min_length=1)


class PlannerAgent:
    def __init__(self, cfg: Settings = settings):
        self.cfg = cfg

    def plan(self, task: str) -> Plan:
        return generate_structured(
            task,
            Plan,
            system_instruction=(
                "You are the Planner Agent. Understand the user's complete request and divide "
                "it into concise, ordered subtasks. Provide one focused research query."
            ),
            temperature=0.1,
            response_schema=Plan,
            cfg=self.cfg,
        )
