import pytest
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.services.loading_service import data_loader
from src.services.candidate_finder import CandidateFinder
from src.services.llm_service import LLMService


@pytest.fixture(scope="module")
def categories():
    """Реальные категории из датасета."""
    return data_loader.categories


@pytest.fixture(scope="module")
def examples():
    """Реальные примеры (эталон) из датасета."""
    return data_loader.examples


@pytest.fixture(scope="module")
def finder():
    return CandidateFinder()


@pytest.fixture(scope="module")
def llm():
    return LLMService()


class TestDataLoaded:
    """Проверяем что данные загрузились корректно."""

    def test_categories_not_empty(self, categories):
        assert len(categories) > 0, "Категории пустые"
        print(f"\n  Загружено категорий: {len(categories)}")

    def test_categories_have_required_fields(self, categories):
        for cat in categories.values():
            assert "mcId" in cat, f"Нет mcId в {cat}"
            assert "mcTitle" in cat, f"Нет mcTitle в {cat}"
            assert "keyPhrases" in cat, f"Нет keyPhrases в {cat}"
            assert isinstance(cat["keyPhrases"], list), \
                f"keyPhrases должен быть list, получили {type(cat['keyPhrases'])}"

    def test_categories_phrases_no_spaces(self, categories):
        """Фразы не должны начинаться с пробела."""
        for cat in categories.values():
            for phrase in cat["keyPhrases"]:
                assert not phrase.startswith(" "), \
                    f"Пробел в начале фразы '{phrase}' в '{cat['mcTitle']}'"

    def test_examples_not_empty(self, examples):
        assert len(examples) > 0, "Примеры пустые"
        print(f"\n  Загружено примеров: {len(examples)}")

    def test_examples_have_required_fields(self, examples):
        first = list(examples.values())[0]
        required = ["itemId", "sourceMcId", "description", 
                     "targetDetectedMcIds", "shouldSplit"]
        for field in required:
            assert field in first, f"Нет поля '{field}' в примере. Есть: {list(first.keys())}"


class TestCandidateFinderWithRealData:
    """Эвристика на реальных данных."""

    def test_finds_candidates_in_real_listings(self, finder, categories, examples):
        """Эвристика находит правильные targetDetectedMcIds в реальных объявлениях."""
        examples = list(examples.values())[0:1];

        for i in range(len(examples)):
            example = examples[i]
            print(f"\n=== Пример {i+1}/{len(examples)}: itemId={example['itemId']} ===")

            candidates = finder.find(example["description"], categories)
            print(f"Кандидыты: {[c['mcId'] for c in candidates]}")

            assert len(candidates) == len(example['targetDetectedMcIds']), f"Ожидали {len(example['targetDetectedMcIds'])} кандидатов, нашли {len(candidates)}\n\nТекст: {example['description']}"
            assert candidates[0]["mcId"] == int(example["targetDetectedMcIds"][0]), f"Ожидали mcId={example['targetDetectedMcIds'][0]}, нашли {candidates[0]['mcId']}"

    def test_candidate_mc_ids_are_valid(self, finder, categories, examples):
        """Все найденные mcId существуют в словаре."""
        valid_ids = {cat["mcId"] for cat in categories.values()}

        first_example = list(examples.values())[0]
        candidates = finder.find(first_example["description"], categories)

        for c in candidates:
            assert c["mcId"] in valid_ids or str(c["mcId"]) in {str(v) for v in valid_ids}, \
                f"mcId={c['mcId']} не существует в словаре"
            


class TestFullPipelineWithRealData:
    """Полный пайплайн: эвристика → LLM → результат."""

    def test_single_real_listing(self, finder, llm, categories, examples):
        """Прогоняем одно реальное объявление."""
        example = list(examples.values())[0]

        candidates = finder.find(example["description"], categories)

        source_mc_id = int(example["sourceMcId"])
        source_mc_title = example.get("sourceMcTitle", "")

        print(f"\n  itemId: {example['itemId']}")
        print(f"  Текст: {example['description'][:100]}...")
        print(f"  Исходная категория: [{source_mc_id}] {source_mc_title}")
        print(f"  Кандидатов: {len(candidates)}")

        result = llm.analyze(
            description=example["description"],
            candidates=candidates,
            original_mc_id=source_mc_id,
            original_mc_title=source_mc_title,
        )

        assert "detectedMcIds" in result
        assert "targetSplitMcIds" in result
        assert "shouldSplit" in result
        assert "drafts" in result
        assert isinstance(result["shouldSplit"], bool)

        print(f"  detectedMcIds: {result['detectedMcIds']}")
        print(f"  targetSplitMcIds: {result['targetSplitMcIds']}")
        print(f"  shouldSplit: {result['shouldSplit']}")
        print(f"  Черновиков: {len(result['drafts'])}")

        # Сравниваем с эталоном
        gt_should_split = example.get("shouldSplit")
        print(f"\n  Эталон shouldSplit: {gt_should_split}")
        print(f"  Наш shouldSplit:    {result['shouldSplit']}")

    def test_result_format_consistent(self, finder, llm, categories, examples):
        """shouldSplit согласован с targetSplitMcIds и drafts."""
        example = list(examples.values())[0]

        candidates = finder.find(example["description"], categories)
        source_mc_id = int(example["sourceMcId"])

        result = llm.analyze(
            description=example["description"],
            candidates=candidates,
            original_mc_id=source_mc_id,
            original_mc_title=example.get("sourceMcTitle", ""),
        )

        if result["shouldSplit"]:
            assert len(result["targetSplitMcIds"]) > 0
            assert len(result["drafts"]) > 0
        else:
            assert len(result["targetSplitMcIds"]) == 0
            assert len(result["drafts"]) == 0

    def test_original_category_in_detected(self, finder, llm, categories, examples):
        """Исходная категория всегда в detectedMcIds."""
        example = list(examples.values())[0]

        candidates = finder.find(example["description"], categories)
        source_mc_id = int(example["sourceMcId"])

        result = llm.analyze(
            description=example["description"],
            candidates=candidates,
            original_mc_id=source_mc_id,
            original_mc_title=example.get("sourceMcTitle", ""),
        )

        assert source_mc_id in result["detectedMcIds"]

    def test_original_category_not_in_split(self, finder, llm, categories, examples):
        """Исходная категория НЕ в targetSplitMcIds."""
        example = list(examples.values())[0]

        candidates = finder.find(example["description"], categories)
        source_mc_id = int(example["sourceMcId"])

        result = llm.analyze(
            description=example["description"],
            candidates=candidates,
            original_mc_id=source_mc_id,
            original_mc_title=example.get("sourceMcTitle", ""),
        )

        assert source_mc_id not in result["targetSplitMcIds"]