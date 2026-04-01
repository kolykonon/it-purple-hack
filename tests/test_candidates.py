import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import pytest
from src.services.candidate_finder import CandidateFinder


@pytest.fixture
def finder():
    return CandidateFinder()


@pytest.fixture
def fake_categories():
    return {
        101: {
            "mcId": 101, "mcTitle": "Сантехника",
            "keyPhrases": [
                "разводка труб", "установка сантехники",
                "монтаж унитаза", "замена смесителя",
                "сантехнические работы"
            ]
        },
        102: {
            "mcId": 102, "mcTitle": "Электрика",
            "keyPhrases": [
                "электромонтажные работы", "замена проводки",
                "перенос розеток", "электромонтаж"
            ]
        },
        103: {
            "mcId": 103, "mcTitle": "Натяжные потолки",
            "keyPhrases": ["натяжные потолки", "монтаж"]
        },
        201: {
            "mcId": 201, "mcTitle": "Ремонт квартир и домов под ключ",
            "keyPhrases": ["ремонт под ключ", "ремонт квартир"]
        },
        105: {
            "mcId": 105, "mcTitle": "Демонтажные работы",
            "keyPhrases": ["демонтаж", "демонтажные работы"]
        }
    }


def _get_mc_ids(result: list[dict]) -> list[int]:
    """Вспомогательная функция — достаёт mcId из результата."""
    return [r["mcId"] for r in result]


class TestBasicSearch:
    """Базовый поиск ключевых фраз."""

    def test_finds_single_category(self, finder, fake_categories):
        text = "Выполняем разводку труб и установку сантехники"
        result = finder.find(text, fake_categories)
        assert 101 in _get_mc_ids(result)

    def test_finds_multiple_categories(self, finder, fake_categories):
        text = "Делаем ремонт под ключ, электромонтажные работы"
        result = finder.find(text, fake_categories)
        mc_ids = _get_mc_ids(result)
        assert 201 in mc_ids
        assert 102 in mc_ids

    def test_no_match_on_irrelevant_text(self, finder, fake_categories):
        text = "Продаю диван в хорошем состоянии"
        result = finder.find(text, fake_categories)
        assert len(result) == 0

    def test_case_insensitive(self, finder, fake_categories):
        text = "НАТЯЖНЫЕ ПОТОЛКИ любой сложности"
        result = finder.find(text, fake_categories)
        assert 103 in _get_mc_ids(result)


class TestStemming:
    """Поиск через стемминг (разные словоформы)."""

    def test_finds_by_stem(self, finder, fake_categories):
        text = "Выполняем разводку труб и установку сантехники"
        result = finder.find(text, fake_categories)
        assert 101 in _get_mc_ids(result)


class TestFalseMatches:
    """Защита от ложных срабатываний."""

    def test_montazh_inside_demontazh(self, finder, fake_categories):
        """'монтаж' не должен ложно сработать внутри 'демонтаж'."""
        text = "Делаем демонтажные работы и монтаж потолков"
        result = finder.find(text, fake_categories)
        mc_ids = _get_mc_ids(result)
        assert 103 in mc_ids, "Должен найти монтаж"
        assert 105 in mc_ids, "Должен найти демонтаж"

    def test_first_occurrence_false_second_true(self, finder):
        """Первое вхождение ложное, второе настоящее."""
        cats = {
            103: {
                "mcId": 103, "mcTitle": "Натяжные потолки",
                "keyPhrases": ["монтаж потолков", "монтаж"]
            },
            105: {
                "mcId": 105, "mcTitle": "Демонтажные работы",
                "keyPhrases": ["демонтаж"]
            }
        }

        text = "Выполняем демонтаж стен, а также монтаж потолков"
        result = finder.find(text, cats)
        mc_ids = _get_mc_ids(result)
        assert 105 in mc_ids, "Должен быть Демонтаж"
        assert 103 in mc_ids, "Должен быть Монтаж потолков"

    def test_all_occurrences_false(self, finder):
        """Все вхождения ложные — ничего не должно найтись."""
        cats = {999: {
            "mcId": 999, "mcTitle": "Тест",
            "keyPhrases": ["монтаж"]
        }}

        text = "демонтаж и электромонтаж"
        result = finder.find(text, cats)
        assert len(result) == 0


class TestMatchedPhrases:
    """Проверка что возвращаются правильные найденные фразы."""

    def test_returns_matched_phrases(self, finder, fake_categories):
        text = "Разводка труб и замена смесителя"
        result = finder.find(text, fake_categories)

        santech = [r for r in result if r["mcId"] == 101]
        assert len(santech) == 1
        assert "разводка труб" in santech[0]["matchedPhrases"] or \
               any("разводка" in p for p in santech[0]["matchedPhrases"])