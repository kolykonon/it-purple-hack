import re
from src.services.loading_service import data_loader

try:
    import pymorphy3
except ImportError:  # pragma: no cover - runtime fallback for local envs
    pymorphy3 = None


class CandidateFinder:
    """Поиск кандидатных микрокатегорий по ключевым фразам."""

    def __init__(self):
        self._normal_form_cache: dict[str, str] = {}
        self._morph = pymorphy3.MorphAnalyzer() if pymorphy3 else None
        self.categories = data_loader.categories

    def find(self, description: str, categories: dict | None = None) -> list[dict]:
        desc_lower = description.lower()
        results = []
        categories = categories or self.categories

        for cat in categories.values():
            matched = []

            for phrase in cat["keyPhrases"]:
                phrase_lower = phrase.lower()

                # Способ 1: точное вхождение (проверяем ВСЕ позиции)
                if self._find_exact(phrase_lower, desc_lower):
                    matched.append(phrase)
                    continue

                # Способ 2: лемматизация (или fallback-стемминг)
                if self._match_by_lemmas(phrase_lower, desc_lower):
                    matched.append(phrase)
                    continue

            if matched:
                if int(cat["mcId"]) not in [el["mcId"] for el in results]:
                    results.append({
                        "mcId": int(cat["mcId"]),
                        "mcTitle": cat["mcTitle"],
                        "matchedPhrases": matched
                    })

        return results

    def _find_exact(self, phrase: str, text: str) -> bool:
        """
        Ищет ВСЕ вхождения фразы в тексте.
        Возвращает True если хотя бы одно — настоящее (не ложное).
        """
        start = 0
        while True:
            idx = text.find(phrase, start)
            if idx == -1:
                break

            if not self._is_false_match(text, phrase, idx):
                return True

            start = idx + 1

        return False


    def _is_false_match(self, text: str, phrase: str, position: int) -> bool:
        """Проверяет ложное срабатывание."""
        if position > 0:
            if text[position - 1].isalpha():
                return True

        end = position + len(phrase)
        if end < len(text):
            if text[end].isalpha() and " " not in phrase:
                return True

        return False

    def _get_normal_form(self, word: str) -> str:
        if word in self._normal_form_cache:
            return self._normal_form_cache[word]

        if self._morph is not None:
            parsed = self._morph.parse(word)
            if parsed:
                normalized = parsed[0].normal_form
                self._normal_form_cache[word] = normalized
                return normalized

        stem = word
        if len(word) > 3:
            endings = [
                "ами",
                "ями",
                "ого",
                "его",
                "ому",
                "ему",
                "ых",
                "их",
                "ой",
                "ей",
                "ию",
                "ую",
                "ом",
                "ем",
                "ах",
                "ях",
                "ов",
                "ев",
                "ий",
                "ый",
                "ая",
                "яя",
                "ое",
                "ее",
                "ки",
                "ку",
                "ке",
                "ка",
                "ок",
                "ти",
                "ту",
                "те",
                "та",
                "ни",
                "ну",
                "не",
                "на",
                "и",
                "ы",
                "у",
                "е",
                "а",
                "о",
                "й",
            ]
            for ending in endings:
                if word.endswith(ending) and len(word) - len(ending) >= 3:
                    stem = word[: -len(ending)]
                    break

        self._normal_form_cache[word] = stem
        return stem

    def _match_by_lemmas(self, phrase: str, text: str) -> bool:
        """
        Лемматизация с проверкой близости слов.
        Поддерживаем поиск для однословных и многословных фраз.
        - Для однословных: считаем совпадением, если нормальная форма слова найдена в тексте.
        - Для многословных: слова должны быть рядом в тексте (скользящее окно).
        """
        phrase_words = re.findall(r'[а-яё]+', phrase)
        phrase_lemmas = [self._get_normal_form(w) for w in phrase_words if len(w) >= 3]
        if not phrase_lemmas:
            return False

        text_words = re.findall(r'[а-яё]+', text)
        text_lemmas = [self._get_normal_form(w) for w in text_words if len(w) >= 3]

        if len(text_lemmas) < len(phrase_lemmas):
            return False

        if len(phrase_lemmas) == 1:
            return phrase_lemmas[0] in text_lemmas

        window_size = len(phrase_lemmas) + 2 

        for i in range(len(text_lemmas) - len(phrase_lemmas) + 1):
            window = set(text_lemmas[i:i + window_size])
            if all(lemma in window for lemma in phrase_lemmas):
                return True

        return False

CandidateFinderService = CandidateFinder()
