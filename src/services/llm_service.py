import json
import re
import time
from openai import OpenAI
from src.core.config import settings
from src.utils import build_prompt

class LLMService:

    def __init__(self):
        self.client = OpenAI(
            api_key=settings.API_KEY,
            base_url=settings.OPENROUTER_BASE_URL
        )

    def analyze(self, description: str, candidates: list[dict],
                original_mc_id: int, original_mc_title: str,
                all_categories: list[dict]) -> dict:
        """
        Функция принимает текст объявления, найденных кандидатов, исходную категорию и все категории.
        Возвращает результат анализа от LLM, включая список обнаруженных mcId, флаг необходимости разделения и черновики для новых категорий.
        """
        prompt = self._build_prompt(
            description, candidates,
            original_mc_id, original_mc_title,
            all_categories
        )

        raw = self._call_llm(prompt)

        valid_ids = {c["mcId"] for c in all_categories}
        result = self._parse_response(raw, original_mc_id, valid_ids)

        return result
    
    def _build_prompt(self, description: str, candidates: list[dict],
                      original_mc_id: int, original_mc_title: str,
                      all_categories: list[dict]) -> str:
        """Написать промпт."""
        categories_text = "\n".join(
            f"  mcId={c['mcId']}: {c['mcTitle']}"
            for c in all_categories
        )

        if candidates:
            candidates_text = json.dumps(
                candidates, ensure_ascii=False, indent=2
            )
        else:
            candidates_text = "Ключевые фразы не найдены."

        return build_prompt(description, original_mc_id, original_mc_title, candidates_text, categories_text)
    
    def _call_llm(self, prompt: str, max_retries=3) -> str:
        """Вызов LLM с обработкой ошибок и повторными попытками."""
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=settings.MODEL,
                    messages=[
                        {"role": "system", "content": settings.SYSTEM_PROMPT},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0,
                    max_tokens=2000,
                    extra_headers={
                        "HTTP-Referer": "https://git.itpurple.ru/it-purple-hack/RedWhale/avito",
                        "X-Title": "IT Purple Hack Avito"
                    }
                )
                return response.choices[0].message.content
            
            except Exception as e:
                print(f"  ⚠ Попытка {attempt + 1}/{max_retries}: {e}")
                if "rate" in str(e).lower() or "limit" in str(e).lower():
                    wait = 5 * (attempt + 1)
                    print(f"    Жду {wait} секунд...")
                    time.sleep(wait)
                elif attempt < max_retries - 1:
                    time.sleep(2)
                else:
                    raise
                
        raise Exception("Не удалось получить ответ от LLM после нескольких попыток.")
    
    def _parse_response(self, raw_text: str, original_mc_id: int,
                        valid_mc_ids: set[int] | None = None) -> dict:
        """Парсит JSON из ответа LLM."""
        try:
            clean = raw_text.strip()
            clean = re.sub(r'^```json\s*', '', clean)
            clean = re.sub(r'^```\s*', '', clean)
            clean = re.sub(r'\s*```$', '', clean)
            clean = clean.strip()

            json_match = re.search(r'\{[\s\S]*\}', clean)
            if json_match:
                clean = json_match.group(0)

            clean = re.sub(r',\s*}', '}', clean)
            clean = re.sub(r',\s*]', ']', clean)

            result = json.loads(clean)

            result.setdefault("detectedMcIds", [original_mc_id])
            result.setdefault("shouldSplit", False)
            result.setdefault("drafts", [])

            result["detectedMcIds"] = [
                int(x) for x in result["detectedMcIds"]
                if str(x).isdigit()
            ]

            if valid_mc_ids:
                result["detectedMcIds"] = [
                    x for x in result["detectedMcIds"]
                    if x in valid_mc_ids
                ]
                result["drafts"] = [
                    d for d in result["drafts"]
                    if d.get("mcId") in valid_mc_ids
                ]

            result["drafts"] = [
                d for d in result["drafts"]
                if d.get("mcId") != original_mc_id
            ]

            if original_mc_id not in result["detectedMcIds"]:
                result["detectedMcIds"].append(original_mc_id)

            if len(result["drafts"]) == 0:
                result["shouldSplit"] = False

            return result

        except Exception as e:
            print(f"  ⚠ Ошибка парсинга: {e}")
            print(f"  Ответ: {raw_text[:300]}")
            return {
                "detectedMcIds": [original_mc_id],
                "shouldSplit": False,
                "drafts": []
            }
