from pydantic import BaseModel


class LLMResponseSchema:
    """
    Pydantic-схема для ответа LLM.
    """

    detectedMcIds: list[int]
    targetSplitMcIds: list[int]
    shouldSplit: bool
    drafts: list[dict]
