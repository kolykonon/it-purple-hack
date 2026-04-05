import logging
import time
from json_repair import loads as json_repair_loads
from openai import OpenAI
from src.schemas import LLMResponseSchema
from src.core.config import settings
from src.utils import build_prompt
from src.services.loading_service import data_loader
from src.utils import llm_fallback

logger = logging.getLogger(__name__)


class LLMResponseParseError(Exception):
    pass


class LLMConnectionError(Exception):
    pass


class LLMService:
    """
    Сервис анализа объявлений.

    Разделение ответственности:
    - LLM решает: какие услуги самостоятельные + пишет черновики
    - Код формирует: detectedMcIds, targetSplitMcIds, shouldSplit
    """

    MAX_RETRIES = 3
    RETRY_BASE_DELAY = 5
    MAX_TOKENS = 2000

    def __init__(self):
        self._client = OpenAI(
            api_key=settings.API_KEY, base_url=settings.OPENROUTER_BASE_URL
        )
        logger.info(f"LLMService: модель {settings.MODEL}")

    def analyze(
        self,
        description: str,
        candidates: list[dict],
        original_mc_id: int,
        original_mc_title: str,
    ) -> dict:
        """
        Анализирует объявление.

        Args:
            description: Текст объявления.
            candidates: Кандидаты от эвристики.
            original_mc_id: ID исходной категории.
            original_mc_title: Название исходной категории.

        Returns:
            {
                "detectedMcIds": [101, 102, 201],
                "targetSplitMcIds": [102],
                "shouldSplit": True,
                "drafts": [{"mcId": 102, "mcTitle": "...", "text": "..."}]
            }
        """
        other_candidates = [c for c in candidates if c["mcId"] != original_mc_id]

        if not other_candidates:
            return self._build_result(
                candidates=candidates, standalone=[], original_mc_id=original_mc_id
            )

        prompt = build_prompt(
            description, original_mc_id, original_mc_title, candidates
        )

        raw_response = self._call_with_retry(prompt)
        standalone = self._parse_standalone(raw_response)

        standalone = self._filter_standalone_by_candidates(
            standalone=standalone,
            candidates=candidates,
            original_mc_id=original_mc_id,
        )

        return self._build_result(
            candidates=candidates, standalone=standalone, original_mc_id=original_mc_id
        )

    @staticmethod
    def _build_result(
        candidates: list[dict], standalone: list[dict], original_mc_id: int
    ) -> LLMResponseSchema:
        """
        Формирует финальный результат из данных эвристики и LLM.

        - detectedMcIds — все кандидаты от эвристики + исходная
        - targetSplitMcIds — только самостоятельные (от LLM)
        - shouldSplit — есть ли что сплитить
        - drafts — черновики от LLM
        """

        valid_standalone = []
        for s in standalone:
            if s.get("mcId") in data_loader.categories:
                valid_standalone.append(s)
            else:
                logger.warning(f"LLM returned unknown mcId: {s.get('mcId')} - dropped")

        detected = [c["mcId"] for c in candidates]
        if original_mc_id not in detected:
            detected.append(original_mc_id)

        split_ids = [s["mcId"] for s in valid_standalone if s.get("mcId") != original_mc_id]

        drafts = [s for s in valid_standalone if s.get("mcId") != original_mc_id]

        model = LLMResponseSchema(
            detectedMcIds=detected,
            targetSplitMcIds=split_ids,
            shouldSplit=len(split_ids) > 0,
            drafts=drafts,
        )
        return model.model_dump()

    def _call_with_retry(self, prompt: str) -> str:
        last_error = None

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                response = self._call(prompt)

                if not response:
                    raise LLMConnectionError("LLM вернул пустой ответ")

                return response

            except Exception as e:
                last_error = e
                self._handle_retry(attempt, e)

        raise LLMConnectionError(
            f"Не удалось получить ответ после {self.MAX_RETRIES} попыток: {last_error}"
        )

    def _call(self, prompt: str) -> str:
        if not settings.API_KEY:
            return llm_fallback(prompt)

        response = self._client.chat.completions.create(
            model=settings.MODEL,
            messages=[
                {"role": "system", "content": settings.SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            max_tokens=self.MAX_TOKENS,
            extra_headers={
                "HTTP-Referer": "https://git.itpurple.ru/it-purple-hack/RedWhale/avito",
                "X-Title": "IT Purple Hack Avito"
            }
        )

        content = response.choices[0].message.content
        if content is None:
            raise LLMConnectionError("message.content is None")

        return content

    def _handle_retry(self, attempt: int, error: Exception):
        error_msg = str(error).lower()

        if "429" in error_msg or "too many requests" in error_msg or "rate" in error_msg or "limit" in error_msg:
            delay = min(5 * attempt, 30)
            logger.warning(f"Rate limit / 429, attempt {attempt}/{self.MAX_RETRIES}, sleep {delay}s")
        else:
            delay = 2 * attempt
            logger.warning(f"LLM error, attempt {attempt}/{self.MAX_RETRIES}: {error}")

        if attempt < self.MAX_RETRIES:
            time.sleep(delay)

    def _parse_standalone(self, raw_text: str | None) -> list[dict]:
        """
        Парсит ответ LLM. Извлекает список самостоятельных услуг.
        LLM возвращает: {"standalone": [{mcId, mcTitle, text}, ...]}
        """
        try:
            if not raw_text:
                logger.error("LLM вернул пустой ответ")
                return []

            data = json_repair_loads(raw_text)

            if not isinstance(data, dict):
                raise LLMResponseParseError(
                    f"Ожидался dict, получили {type(data)}"
                )

            standalone = data.get("standalone") or data.get("drafts") or []

            valid = []
            for item in standalone:
                if isinstance(item, dict) and "mcId" in item:
                    try:
                        mc_id = int(item["mcId"])
                    except Exception:
                        continue

                    valid.append({
                        "mcId": mc_id,
                        "mcTitle": item.get("mcTitle", ""),
                        "text": item.get("text", "")
                    })

            return valid

        except Exception as e:
            logger.error(f"Ошибка парсинга: {e}")
            logger.debug(f"Ответ: {(raw_text or '')[:500]}")
            return []
        
    def _filter_standalone_by_candidates(
        self,
        standalone: list[dict],
        candidates: list[dict],
        original_mc_id: int,
    ) -> list[dict]:
        """
        Оставляет только те standalone-кандидаты, которые:
        - присутствуют среди эвристических кандидатов
        - не совпадают с исходной категорией
        """
        candidate_ids = {int(c["mcId"]) for c in candidates}
        filtered = []

        for item in standalone:
            try:
                mc_id = int(item["mcId"])
            except (KeyError, TypeError, ValueError):
                continue

            if mc_id not in candidate_ids:
                logger.warning(f"LLM returned unknown mcId: {mc_id} - dropped")
                continue

            if mc_id == int(original_mc_id):
                logger.warning(f"LLM returned original mcId: {mc_id} - dropped")
                continue

            filtered.append({
                "mcId": mc_id,
                "mcTitle": item.get("mcTitle", ""),
                "text": item.get("text", "")
            })

        return filtered


LLMRequestService = LLMService()
