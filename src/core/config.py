import os

from pydantic_settings import BaseSettings
from dotenv import load_dotenv
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)

load_dotenv()

class Settings(BaseSettings):
    API_KEY: str = os.getenv("OPENROUTER_API_KEY")
    MODEL: str = os.getenv("MODEL", "google/gemini-2.0-flash-001")
    OPENROUTER_BASE_URL: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    SYSTEM_PROMPT: str = """Ты — система анализа объявлений на Авито в категории "Ремонт и отделка".
Определи какие услуги упоминаются и какие из них предлагаются как самостоятельные.
Отвечай СТРОГО в формате JSON. Никакого текста до или после JSON. Не используй markdown."""

settings = Settings()