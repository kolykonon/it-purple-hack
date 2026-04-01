from pydantic import BaseModel


class LLMResponseSchema(BaseModel):
    """
    Pydantic-схема для ответа LLM.
    """

    detectedMcIds: list[int]
    targetSplitMcIds: list[int]
    shouldSplit: bool
    drafts: list[dict]


class LLMRequestSchema(BaseModel):
    itemId: int
    mcId: int
    mcTitle: str
    description: str
