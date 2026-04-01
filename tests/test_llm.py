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
    return LLMService()


@pytest.fixture
def fake_categories():
    return {
        101: {
            "mcId": 101, "mcTitle": "Сантехника",
            "keyPhrases": ["разводка труб", "установка сантехники",
                           "сантехнические работы"]
        },
        102: {
            "mcId": 102, "mcTitle": "Электрика",
            "keyPhrases": ["электромонтажные работы", "замена проводки",
                           "электромонтаж"]
        },
        201: {
            "mcId": 201, "mcTitle": "Ремонт квартир и домов под ключ",
            "keyPhrases": ["ремонт под ключ", "ремонт квартир"]
        },
    }


class TestShouldSplit:
    """Определение необходимости сплита."""

    def test_separate_services(self, finder, llm, fake_categories):
        """Услуги предлагаются отдельно → shouldSplit=True."""
        text = ("Выполняем ремонт квартир под ключ. "
                "Также отдельно делаем сантехнические работы "
                "и электромонтажные работы.")

        candidates = finder.find(text, fake_categories)
        result = llm.analyze(
            description=text,
            candidates=candidates,
            original_mc_id=201,
            original_mc_title="Ремонт квартир и домов под ключ",
        )

        assert result["shouldSplit"] is True
        assert len(result["targetSplitMcIds"]) > 0

    def test_composite_service(self, finder, llm, fake_categories):
        """Услуги как часть комплекса → shouldSplit=False."""
        text = ("Делаем ремонт квартир под ключ, "
                "включая сантехнические и электромонтажные работы.")

        candidates = finder.find(text, fake_categories)
        result = llm.analyze(
            description=text,
            candidates=candidates,
            original_mc_id=201,
            original_mc_title="Ремонт квартир и домов под ключ",
        )

        assert result["shouldSplit"] is False
        assert len(result["targetSplitMcIds"]) == 0

    def test_no_other_candidates(self, finder, llm, fake_categories):
        """Только исходная категория → shouldSplit=False без вызова LLM."""
        text = "Выполняем ремонт квартир под ключ"

        candidates = finder.find(text, fake_categories)
        result = llm.analyze(
            description=text,
            candidates=candidates,
            original_mc_id=201,
            original_mc_title="Ремонт квартир и домов под ключ",
        )

        assert result["shouldSplit"] is False
        assert result["targetSplitMcIds"] == []
        assert result["drafts"] == []


class TestDetectedMcIds:
    """Формирование detectedMcIds из эвристики."""

    def test_includes_all_candidates(self, finder, llm, fake_categories):
        """detectedMcIds содержит все категории от эвристики."""
        text = ("Выполняем ремонт квартир под ключ. "
                "Также отдельно делаем сантехнические работы "
                "и электромонтажные работы.")

        candidates = finder.find(text, fake_categories)
        result = llm.analyze(
            description=text,
            candidates=candidates,
            original_mc_id=201,
            original_mc_title="Ремонт квартир и домов под ключ",
        )

        candidate_ids = {c["mcId"] for c in candidates}
        for mc_id in candidate_ids:
            assert mc_id in result["detectedMcIds"], \
                f"mcId={mc_id} должен быть в detectedMcIds"

    def test_includes_original_category(self, finder, llm, fake_categories):
        """detectedMcIds всегда содержит исходную категорию."""
        text = "Только сантехнические работы"

        candidates = finder.find(text, fake_categories)
        result = llm.analyze(
            description=text,
            candidates=candidates,
            original_mc_id=201,
            original_mc_title="Ремонт квартир и домов под ключ",
        )

        assert 201 in result["detectedMcIds"]


class TestTargetSplitMcIds:
    """Формирование targetSplitMcIds."""

    def test_excludes_original_category(self, finder, llm, fake_categories):
        """targetSplitMcIds НЕ содержит исходную категорию."""
        text = ("Выполняем ремонт квартир под ключ. "
                "Также отдельно делаем сантехнические работы.")

        candidates = finder.find(text, fake_categories)
        result = llm.analyze(
            description=text,
            candidates=candidates,
            original_mc_id=201,
            original_mc_title="Ремонт квартир и домов под ключ",
        )

        assert 201 not in result["targetSplitMcIds"]

    def test_consistent_with_should_split(self, finder, llm, fake_categories):
        """shouldSplit=True ↔ targetSplitMcIds не пустой."""
        text = ("Выполняем ремонт квартир под ключ. "
                "Также отдельно делаем сантехнические работы.")

        candidates = finder.find(text, fake_categories)
        result = llm.analyze(
            description=text,
            candidates=candidates,
            original_mc_id=201,
            original_mc_title="Ремонт квартир и домов под ключ",
        )

        if result["shouldSplit"]:
            assert len(result["targetSplitMcIds"]) > 0
        else:
            assert len(result["targetSplitMcIds"]) == 0

    def test_empty_when_composite(self, finder, llm, fake_categories):
        """Комплексная услуга → targetSplitMcIds пустой."""
        text = ("Делаем ремонт квартир под ключ, "
                "включая сантехнические и электромонтажные работы.")

        candidates = finder.find(text, fake_categories)
        result = llm.analyze(
            description=text,
            candidates=candidates,
            original_mc_id=201,
            original_mc_title="Ремонт квартир и домов под ключ",
        )

        assert result["targetSplitMcIds"] == []


class TestDrafts:
    """Генерация черновиков."""

    def test_drafts_match_split_ids(self, finder, llm, fake_categories):
        """Черновики соответствуют targetSplitMcIds."""
        text = ("Выполняем ремонт квартир под ключ. "
                "Также отдельно делаем сантехнические работы "
                "и электромонтажные работы.")

        candidates = finder.find(text, fake_categories)
        result = llm.analyze(
            description=text,
            candidates=candidates,
            original_mc_id=201,
            original_mc_title="Ремонт квартир и домов под ключ",
        )

        draft_mc_ids = {d["mcId"] for d in result["drafts"]}
        split_mc_ids = set(result["targetSplitMcIds"])
        assert draft_mc_ids == split_mc_ids

    def test_drafts_exclude_original(self, finder, llm, fake_categories):
        """Черновики НЕ содержат исходную категорию."""
        text = ("Выполняем ремонт квартир под ключ. "
                "Также отдельно делаем сантехнические работы.")

        candidates = finder.find(text, fake_categories)
        result = llm.analyze(
            description=text,
            candidates=candidates,
            original_mc_id=201,
            original_mc_title="Ремонт квартир и домов под ключ",
        )

        draft_mc_ids = [d["mcId"] for d in result["drafts"]]
        assert 201 not in draft_mc_ids

    def test_drafts_have_required_fields(self, finder, llm, fake_categories):
        """Каждый черновик содержит mcId, mcTitle, text."""
        text = ("Выполняем ремонт квартир под ключ. "
                "Также отдельно делаем сантехнические работы.")

        candidates = finder.find(text, fake_categories)
        result = llm.analyze(
            description=text,
            candidates=candidates,
            original_mc_id=201,
            original_mc_title="Ремонт квартир и домов под ключ",
        )

        for draft in result["drafts"]:
            assert "mcId" in draft, "Черновик должен содержать mcId"
            assert "mcTitle" in draft, "Черновик должен содержать mcTitle"
            assert "text" in draft, "Черновик должен содержать text"
            assert len(draft["text"]) > 0, "Текст черновика не должен быть пустым"

    def test_no_drafts_when_composite(self, finder, llm, fake_categories):
        """Комплексная услуга → нет черновиков."""
        text = ("Делаем ремонт квартир под ключ, "
                "включая сантехнические и электромонтажные работы.")

        candidates = finder.find(text, fake_categories)
        result = llm.analyze(
            description=text,
            candidates=candidates,
            original_mc_id=201,
            original_mc_title="Ремонт квартир и домов под ключ",
        )

        assert result["drafts"] == []


class TestResultFormat:
    """Формат результата."""

    def test_has_all_required_fields(self, finder, llm, fake_categories):
        """Результат содержит все обязательные поля."""
        text = "Выполняем ремонт квартир под ключ и сантехнические работы"

        candidates = finder.find(text, fake_categories)
        result = llm.analyze(
            description=text,
            candidates=candidates,
            original_mc_id=201,
            original_mc_title="Ремонт квартир и домов под ключ",
        )

        assert "detectedMcIds" in result
        assert "targetSplitMcIds" in result
        assert "shouldSplit" in result
        assert "drafts" in result

        assert isinstance(result["detectedMcIds"], list)
        assert isinstance(result["targetSplitMcIds"], list)
        assert isinstance(result["shouldSplit"], bool)
        assert isinstance(result["drafts"], list)