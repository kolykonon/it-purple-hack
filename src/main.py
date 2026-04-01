from fastapi import FastAPI
from src.schemas import LLMRequestSchema, LLMResponseSchema
from src.services.candidate_finder import CandidateFinderService
from src.services.llm_service import LLMRequestService

app = FastAPI(
    title="Генерация черновиков",
    description="API для генерации черновиков объявлений по микрокатегориям",
    version="1.0.0",
)


@app.post("/drafts", response_model=LLMResponseSchema)
def generate_drafts(data: LLMRequestSchema):
    candidates = CandidateFinderService.find(data.description)
    return LLMRequestService.analyze(
        description=data.description,
        candidates=candidates,
        original_mc_id=data.mcId,
        original_mc_title=data.mcTitle,
    )
