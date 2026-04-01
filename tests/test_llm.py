import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import pytest
from src.services.candidate_finder import CandidateFinder
from src.services.llm_service import LLMService


@pytest.fixture(scope="module")
def finder():
    return CandidateFinder()


@pytest.fixture(scope="module")
def llm():
    """
    scope="module" — создаётся один раз на весь файл.
    Не создаём новый LLMService на каждый тест
    (экономим инициализацию клиента).
    """
    return LLMService()


@pytest.fixture
def fake_categories():
    return [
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


class TestShouldSplit:
    """Тесты на определение необходимости сплита."""

    def test_separate_services_should_split(self, finder, llm, fake_categories):
        """Отдельные услуги → shouldSplit=True."""
        text = ("Выполняем ремонт квартир под ключ. "
                "Также отдельно делаем сантехнические работы "
                "и электромонтажные работы.")

        candidates = finder.find(text, fake_categories)
        result = llm.analyze(
            description=text,
            candidates=candidates,
            original_mc_id=201,
            original_mc_title="Ремонт квартир и домов под ключ",
            all_categories=fake_categories
        )

        assert result["shouldSplit"] is True
        assert len(result["drafts"]) > 0

    def test_composite_service_should_not_split(self, finder, llm, fake_categories):
        """Часть комплекса → shouldSplit=False."""
        text = ("Делаем ремонт квартир под ключ, "
                "включая сантехнические и электромонтажные работы.")

        candidates = finder.find(text, fake_categories)
        result = llm.analyze(
            description=text,
            candidates=candidates,
            original_mc_id=201,
            original_mc_title="Ремонт квартир и домов под ключ",
            all_categories=fake_categories
        )

        assert result["shouldSplit"] is False
        assert len(result["drafts"]) == 0


class TestDetectedCategories:
    """Тесты на определение категорий."""

    def test_detects_all_mentioned_categories(self, finder, llm, fake_categories):
        """Находит все упомянутые категории."""
        text = ("Выполняем ремонт квартир под ключ. "
                "Также отдельно делаем сантехнические работы "
                "и электромонтажные работы.")

        candidates = finder.find(text, fake_categories)
        result = llm.analyze(
            description=text,
            candidates=candidates,
            original_mc_id=201,
            original_mc_title="Ремонт квартир и домов под ключ",
            all_categories=fake_categories
        )

        assert 201 in result["detectedMcIds"], "Исходная категория должна быть"
        assert 101 in result["detectedMcIds"] or 102 in result["detectedMcIds"], \
            "Хотя бы одна дополнительная категория"


class TestDrafts:
    """Тесты на генерацию черновиков."""

    def test_drafts_exclude_original_category(self, finder, llm, fake_categories):
        """Черновики НЕ содержат исходную категорию."""
        text = ("Выполняем ремонт квартир под ключ. "
                "Также отдельно делаем сантехнические работы.")

        candidates = finder.find(text, fake_categories)
        result = llm.analyze(
            description=text,
            candidates=candidates,
            original_mc_id=201,
            original_mc_title="Ремонт квартир и домов под ключ",
            all_categories=fake_categories
        )

        draft_mc_ids = [d["mcId"] for d in result["drafts"]]
        assert 201 not in draft_mc_ids, "Исходная категория не должна быть в черновиках"

    def test_drafts_have_text(self, finder, llm, fake_categories):
        """Черновики содержат текст."""
        text = ("Выполняем ремонт квартир под ключ. "
                "Также отдельно делаем сантехнические работы.")

        candidates = finder.find(text, fake_categories)
        result = llm.analyze(
            description=text,
            candidates=candidates,
            original_mc_id=201,
            original_mc_title="Ремонт квартир и домов под ключ",
            all_categories=fake_categories
        )

        if result["drafts"]:
            for draft in result["drafts"]:
                assert "mcId" in draft
                assert "mcTitle" in draft
                assert "text" in draft
                assert len(draft["text"]) > 0, "Текст черновика не должен быть пустым"