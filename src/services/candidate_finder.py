import re
from src.services.loading_service import data_loader


class CandidateFinder:
    """Поиск кандидатных микрокатегорий по ключевым фразам."""

    def __init__(self):
        self._stem_cache: dict[str, str] = {}
        self.categories = data_loader.categories

    def find(self, description: str) -> list[dict]:
        desc_lower = description.lower()
        results = []

        for cat in self.categories.values():
            matched = []

            for phrase in cat["keyPhrases"]:
                phrase_lower = phrase.lower()

                # Способ 1: точное вхождение (проверяем ВСЕ позиции)
                if self._find_exact(phrase_lower, desc_lower):
                    matched.append(phrase)
                    continue

                # Способ 2: стемминг
                if self._match_by_stems(phrase_lower, desc_lower):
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

    def _get_stem(self, word: str) -> str:
        if word in self._stem_cache:
            return self._stem_cache[word]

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

        self._stem_cache[word] = stem
        return stem

    def _match_by_stems(self, phrase: str, text: str) -> bool:
        """
        Стемминг с проверкой близости слов.
        Поддерживаем стемминг для однословных и многословных фраз.
        - Для однословных: считаем совпадением, если стем слова найден в тексте.
        - Для многословных: слова должны быть рядом в тексте (скользящее окно).
        """
        phrase_words = re.findall(r'[а-яё]+', phrase)
        phrase_stems = [self._get_stem(w) for w in phrase_words if len(w) >= 3]
        if not phrase_stems:
            return False

        text_words = re.findall(r'[а-яё]+', text)
        text_stems = [self._get_stem(w) for w in text_words if len(w) >= 3]

        if len(text_stems) < len(phrase_stems):
            return False

        # Однословная фраза: считаем совпадением при наличии стема в тексте
        if len(phrase_stems) == 1:
            return phrase_stems[0] in text_stems

        # Многословная фраза: ищем все стемы в небольшом окне
        window_size = len(phrase_stems) + 1

        for i in range(len(text_stems) - len(phrase_stems) + 1):
            window = set(text_stems[i:i + window_size])
            if all(stem in window for stem in phrase_stems):
                return True

        return False
