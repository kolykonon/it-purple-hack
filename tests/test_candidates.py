# tests/test_candidates.py

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.services.candidate_finder import CandidateFinder

# Создаём экземпляр
finder = CandidateFinder()

FAKE_CATEGORIES = [
    {
        "mcId": 101, "mcTitle": "Сантехника",
        "keyPhrases": [
            "разводка труб", "установка сантехники",
            "монтаж унитаза", "замена смесителя",
            "сантехнические работы"
        ]
    },
    {
        "mcId": 102, "mcTitle": "Электрика",
        "keyPhrases": [
            "электромонтажные работы", "замена проводки",
            "перенос розеток", "электромонтаж"
        ]
    },
    {
        "mcId": 103, "mcTitle": "Натяжные потолки",
        "keyPhrases": ["натяжные потолки", "монтаж"]
    },
    {
        "mcId": 201, "mcTitle": "Ремонт квартир и домов под ключ",
        "keyPhrases": ["ремонт под ключ", "ремонт квартир"]
    },
    {
        "mcId": 105, "mcTitle": "Демонтажные работы",
        "keyPhrases": ["демонтаж", "демонтажные работы"]
    }
]


def test_basic():
    text = "Выполняем разводку труб и установку сантехники"
    result = finder.find(text, FAKE_CATEGORIES)
    mc_ids = [r["mcId"] for r in result]
    assert 101 in mc_ids, f"Должна быть Сантехника, получили {mc_ids}"
    print("✅ test_basic")


def test_multiple():
    text = "Делаем ремонт под ключ, электромонтажные работы"
    result = finder.find(text, FAKE_CATEGORIES)
    mc_ids = [r["mcId"] for r in result]
    assert 201 in mc_ids
    assert 102 in mc_ids
    print("✅ test_multiple")


def test_no_match():
    text = "Продаю диван в хорошем состоянии"
    result = finder.find(text, FAKE_CATEGORIES)
    assert len(result) == 0
    print("✅ test_no_match")


def test_case_insensitive():
    text = "НАТЯЖНЫЕ ПОТОЛКИ любой сложности"
    result = finder.find(text, FAKE_CATEGORIES)
    mc_ids = [r["mcId"] for r in result]
    assert 103 in mc_ids
    print("✅ test_case_insensitive")


def test_stemming():
    text = "Выполняем разводку труб и установку сантехники"
    result = finder.find(text, FAKE_CATEGORIES)
    mc_ids = [r["mcId"] for r in result]
    assert 101 in mc_ids
    print("✅ test_stemming")

def test_multiple_false_matches():
    text = "Делаем демонтажные работы и монтаж потолков"
    result = finder.find(text, FAKE_CATEGORIES)
    mc_ids = [r["mcId"] for r in result]
    assert 103 in mc_ids
    assert 105 in mc_ids
    print("✅ test_multiple_false_matches")

def test_multiple_occurrences():
    """Первое вхождение ложное, второе настоящее."""
    finder = CandidateFinder()
    
    CATS = [{
        "mcId": 103, "mcTitle": "Натяжные потолки",
        "keyPhrases": ["монтаж потолков", "монтаж"]
    }, {
        "mcId": 105, "mcTitle": "Демонтажные работы",
        "keyPhrases": ["демонтаж"]
    }]

    text = "Выполняем демонтаж стен, а также монтаж потолков"
    result = finder.find(text, CATS)
    mc_ids = [r["mcId"] for r in result]

    print(f"  Текст: {text}")
    print(f"  Найдено: {[r['mcTitle'] for r in result]}")

    assert 105 in mc_ids, "Должен быть Демонтаж"
    assert 103 in mc_ids, "Должен быть Монтаж потолков"
    print("✅ test_multiple_occurrences")


def test_all_false():
    """Все вхождения ложные."""
    finder = CandidateFinder()
    
    CATS = [{
        "mcId": 999, "mcTitle": "Тест",
        "keyPhrases": ["монтаж"]
    }]

    text = "демонтаж и электромонтаж"
    result = finder.find(text, CATS)

    print(f"  Текст: {text}")
    print(f"  Найдено: {[r['mcTitle'] for r in result]}")

    assert len(result) == 0, "Не должно быть совпадений"
    print("✅ test_all_false")

if __name__ == "__main__":
    print("\n🧪 Тесты CandidateFinder\n")
    test_basic()
    test_multiple()
    test_no_match()
    test_case_insensitive()
    test_stemming()
    test_multiple_false_matches()
    test_multiple_occurrences()
    test_all_false()
    print("\n✅ Все тесты пройдены!\n")