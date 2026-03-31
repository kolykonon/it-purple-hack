# tests/test_llm.py

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.services.candidate_finder import CandidateFinder
from src.services.llm_service import LLMService

# Создаём экземпляры
finder = CandidateFinder()
llm = LLMService()

FAKE_CATEGORIES = [
    {
        "mcId": 101, "mcTitle": "Сантехника",
        "keyPhrases": ["разводка труб", "установка сантехники",
                       "сантехнические работы"]
    },
    {
        "mcId": 102, "mcTitle": "Электрика",
        "keyPhrases": ["электромонтажные работы", "замена проводки",
                       "электромонтаж"]
    },
    {
        "mcId": 201, "mcTitle": "Ремонт квартир и домов под ключ",
        "keyPhrases": ["ремонт под ключ", "ремонт квартир"]
    },
]


def test_should_split():
    text = ("Выполняем ремонт квартир под ключ. "
            "Также отдельно делаем сантехнические работы "
            "и электромонтажные работы.")

    candidates = finder.find(text, FAKE_CATEGORIES)
    print(f"\n  Кандидаты: {[c['mcTitle'] for c in candidates]}")

    result = llm.analyze(
        description=text,
        candidates=candidates,
        original_mc_id=201,
        original_mc_title="Ремонт квартир и домов под ключ",
        all_categories=FAKE_CATEGORIES
    )

    print(f"  detectedMcIds: {result['detectedMcIds']}")
    print(f"  shouldSplit: {result['shouldSplit']}")
    for d in result["drafts"]:
        print(f"  Черновик [{d['mcTitle']}]: {d['text'][:80]}")

    assert result["shouldSplit"] == True
    print("\n✅ test_should_split")


def test_should_not_split():
    text = ("Делаем ремонт квартир под ключ, "
            "включая сантехнические и электромонтажные работы.")

    candidates = finder.find(text, FAKE_CATEGORIES)
    print(f"\n  Кандидаты: {[c['mcTitle'] for c in candidates]}")

    result = llm.analyze(
        description=text,
        candidates=candidates,
        original_mc_id=201,
        original_mc_title="Ремонт квартир и домов под ключ",
        all_categories=FAKE_CATEGORIES
    )

    print(f"  detectedMcIds: {result['detectedMcIds']}")
    print(f"  shouldSplit: {result['shouldSplit']}")

    assert result["shouldSplit"] == False
    print("\n✅ test_should_not_split")


if __name__ == "__main__":
    print("\n🧪 Тесты LLMService\n")
    test_should_split()
    test_should_not_split()
    print("\n✅ Все тесты пройдены!\n")