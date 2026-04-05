from pydantic import BaseModel, Field


class LLMResponseSchema(BaseModel):
    """
    Pydantic-схема для ответа LLM.
    """

    detectedMcIds: list[int]
    targetSplitMcIds: list[int]
    shouldSplit: bool
    drafts: list[dict]

    model_config = {"populate_by_name": True}


class LLMRequestSchema(BaseModel):
    itemId: int
    mcId: int
    mcTitle: str
    description: str
