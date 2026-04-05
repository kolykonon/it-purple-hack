"""
Скрипт для запуска полного анализа модели с LLM.
Вычисляет метрики и собирает детальные примеры для анализа.
"""

from __future__ import annotations
import sys
from pathlib import Path
import time
import json
import random

sys.path.append(str(Path(__file__).parent.parent))

from src.services.loading_service import data_loader
from src.services.candidate_finder import CandidateFinder
from src.services.llm_service import LLMService
from src.evaluation.evaluator import Evaluator


ARTIFACTS_DIR = Path("artifacts")


def build_full_predictions_detailed(
    examples: dict[int, dict],
    finder: CandidateFinder,
    llm: LLMService,
    categories: dict[int, dict],
    limit: int = 20,
    sleep: float = 2.0,
) -> tuple[list[dict], list[dict]]:
    """
    Full pipeline с сбором детальных примеров.
    
    Возвращает:
    - predictions: список предсказаний для метрик
    - detailed_examples: список примеров с полной информацией
    """
    predictions = []
    detailed_examples = []
    
    if limit:
        examples_list = list(examples.items())[:limit]
    else:
        examples_list = list(examples.items())
    
    for idx, (item_id, item) in enumerate(examples_list, start=1):
        print(f"[{idx}/{len(examples_list)}] itemId={item['itemId']}")
        
        try:
            candidates = finder.find(item["description"], categories)
            
            result = llm.analyze(
                description=item["description"],
                candidates=candidates,
                original_mc_id=int(item["sourceMcId"]),
                original_mc_title=item.get("sourceMcTitle", ""),
            )
            
            prediction = {
                "itemId": int(item["itemId"]),
                "detectedMcIds": result["detectedMcIds"],
                "targetSplitMcIds": result["targetSplitMcIds"],
                "shouldSplit": result["shouldSplit"],
                "drafts": result["drafts"],
            }
            predictions.append(prediction)
            
            detailed = {
                "itemId": int(item["itemId"]),
                "description": item["description"][:500],
                "description_full_length": len(item["description"]),
                "ground_truth": {
                    "sourceMcId": int(item["sourceMcId"]),
                    "sourceMcTitle": item.get("sourceMcTitle", ""),
                    "detectedMcIds": item.get("detectedMcIds", []),
                    "targetSplitMcIds": item.get("targetSplitMcIds", []),
                    "shouldSplit": item.get("shouldSplit", False),
                },
                "prediction": {
                    "detectedMcIds": result["detectedMcIds"],
                    "targetSplitMcIds": result["targetSplitMcIds"],
                    "shouldSplit": result["shouldSplit"],
                    "drafts": [
                        {
                            "mcId": d.get("mcId"),
                            "mcTitle": d.get("mcTitle", ""),
                            "text": d.get("text", ""),
                            "text_full_length": len(d.get("text", "")),
                        }
                        for d in result.get("drafts", [])
                    ]
                },
                "candidates": [
                    {
                        "mcId": c["mcId"],
                        "mcTitle": c.get("mcTitle", ""),
                        "confidence": c.get("confidence", 0),
                    }
                    for c in candidates[:5]
                ]
            }
            detailed_examples.append(detailed)
            
        except Exception as e:
            print(f"  ❌ Ошибка на itemId={item['itemId']}: {e}")
            prediction = {
                "itemId": int(item["itemId"]),
                "detectedMcIds": [int(item["sourceMcId"])],
                "targetSplitMcIds": [],
                "shouldSplit": False,
                "drafts": [],
            }
            predictions.append(prediction)
            
            detailed = {
                "itemId": int(item["itemId"]),
                "error": str(e),
                "description": item["description"][:500],
                "ground_truth": {
                    "sourceMcId": int(item["sourceMcId"]),
                    "sourceMcTitle": item.get("sourceMcTitle", ""),
                },
            }
            detailed_examples.append(detailed)
        
        time.sleep(sleep)
    
    return predictions, detailed_examples


def print_detailed_report(
    split_metrics: dict,
    detected_metrics: dict,
    split_accuracy: float,
) -> None:
    """Печатает детальный отчет по метрикам."""
    print("\n" + "="*60)
    print("ПОЛНЫЕ МЕТРИКИ")
    print("="*60)
    
    print("\n📊 SPLIT METRICS (targetSplitMcIds):")
    print(f"  Precision (micro):       {split_metrics['precision']:.4f}")
    print(f"  Recall (micro):          {split_metrics['recall']:.4f}")
    print(f"  F1-score (micro):        {split_metrics['f1']:.4f}")
    print(f"  ShouldSplit Accuracy:    {split_metrics['shouldSplitAccuracy']:.4f}")
    print(f"  TP/FP/FN:                {split_metrics['tp']}/{split_metrics['fp']}/{split_metrics['fn']}")
    print(f"  Total items:             {split_metrics['total']}")
    
    print("\n🎯 DETECTED METRICS (detectedMcIds):")
    print(f"  Precision (micro):       {detected_metrics['precision']:.4f}")
    print(f"  Recall (micro):          {detected_metrics['recall']:.4f}")
    print(f"  F1-score (micro):        {detected_metrics['f1']:.4f}")
    print(f"  TP/FP/FN:                {detected_metrics['tp']}/{detected_metrics['fp']}/{detected_metrics['fn']}")
    print(f"  Total items:             {detected_metrics['total']}")
    
    print("\n" + "="*60)


def print_example_details(example: dict, index: int) -> None:
    """Печатает детальный разбор одного примера."""
    if "error" in example:
        print(f"\n❌ EXAMPLE #{index} (ERROR)")
        print(f"   itemId: {example['itemId']}")
        print(f"   Error: {example['error']}")
        return
    
    gt = example.get("ground_truth", {})
    pred = example.get("prediction", {})
    
    print(f"\n📄 EXAMPLE #{index}")
    print(f"   itemId: {example['itemId']}")
    
    desc = example.get("description", "")[:150]
    print(f"\n   📌 ОБЪЯВЛЕНИЕ:")
    print(f"   {desc}...")
    
    print(f"\n   ✅ ЭТАЛОН:")
    print(f"      sourceMcId: {gt.get('sourceMcId')} ({gt.get('sourceMcTitle', '')})")
    print(f"      detectedMcIds: {gt.get('detectedMcIds', [])}")
    print(f"      targetSplitMcIds: {gt.get('targetSplitMcIds', [])}")
    print(f"      shouldSplit: {gt.get('shouldSplit', False)}")
    
    print(f"\n   🤖 ПРЕДСКАЗАНИЕ:")
    print(f"      detectedMcIds: {pred.get('detectedMcIds', [])}")
    print(f"      targetSplitMcIds: {pred.get('targetSplitMcIds', [])}")
    print(f"      shouldSplit: {pred.get('shouldSplit', False)}")
    
    drafts = pred.get('drafts', [])
    if drafts:
        print(f"\n   📝 СГЕНЕРИРОВАННЫЕ ЧЕРНОВИКИ ({len(drafts)} шт):")
        for i, draft in enumerate(drafts, 1):
            print(f"\n      Draft #{i}:")
            print(f"        mcId: {draft.get('mcId')} ({draft.get('mcTitle', '')})")
            draft_text = draft.get('text', '')[:200]
            print(f"        Текст: {draft_text}...")
            print(f"        Полная длина: {draft.get('text_full_length', 0)} символов")
    else:
        print(f"\n   📝 ЧЕРНОВИКИ: нет")
    
    print(f"\n   📊 СРАВНЕНИЕ:")
    gt_split = set(gt.get('targetSplitMcIds', []))
    pred_split = set(pred.get('targetSplitMcIds', []))
    
    if gt_split != pred_split:
        print(f"      ❌ targetSplitMcIds не совпадают")
        print(f"         Ложные позитивы (FP): {sorted(pred_split - gt_split)}")
        print(f"         Ложные негативы (FN): {sorted(gt_split - pred_split)}")
    else:
        print(f"      ✅ targetSplitMcIds совпадают")
    
    if pred.get('shouldSplit') != gt.get('shouldSplit'):
        print(f"      ❌ shouldSplit не совпадает (pred={pred.get('shouldSplit')}, gt={gt.get('shouldSplit')})")
    else:
        print(f"      ✅ shouldSplit совпадает")


def main():
    print("🚀 Запуск ПОЛНОГО анализа модели...")
    print(f"   Данные загружены: {len(data_loader.categories)} категорий, {len(data_loader.examples)} примеров")
    
    categories = data_loader.categories
    examples = data_loader.examples
    
    limit = 20
    print(f"\n📥 Загружаем {limit} примеров...")
    examples_subset = dict(list(examples.items())[:limit])
    
    finder = CandidateFinder()
    llm = LLMService()
    evaluator = Evaluator()
    
    print(f"\n⏳ Анализируем {len(examples_subset)} примеров...")
    predictions, detailed_examples = build_full_predictions_detailed(
        examples=examples_subset,
        finder=finder,
        llm=llm,
        categories=categories,
        limit=None,
        sleep=2.0,
    )
    
    print("\n📊 Вычисляем метрики...")
    split_metrics = evaluator.calculate_split_metrics(predictions, examples_subset).to_dict()
    detected_metrics = evaluator.calculate_detected_metrics(predictions, examples_subset).to_dict()
    
    print_detailed_report(
        split_metrics=split_metrics,
        detected_metrics=detected_metrics,
        split_accuracy=split_metrics.get("shouldSplitAccuracy", 0),
    )
    
    print("\n" + "="*60)
    print("ДЕТАЛЬНЫЕ ПРИМЕРЫ")
    print("="*60)
    
    num_examples = min(len(detailed_examples), 10)
    for i, example in enumerate(detailed_examples[:num_examples], 1):
        print_example_details(example, i)
    
    print(f"\n💾 Сохраняем результаты...")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    
    evaluator.save_json(predictions, ARTIFACTS_DIR / "full_metrics_predictions.json")
    evaluator.save_json(split_metrics, ARTIFACTS_DIR / "full_metrics_split_metrics.json")
    evaluator.save_json(detected_metrics, ARTIFACTS_DIR / "full_metrics_detected_metrics.json")
    evaluator.save_json(detailed_examples, ARTIFACTS_DIR / "full_metrics_detailed_examples.json")
    
    report = {
        "dataset_info": {
            "total_items_in_dataset": len(data_loader.examples),
            "total_categories": len(data_loader.categories),
            "items_analyzed": len(examples_subset),
        },
        "metrics": {
            "split": split_metrics,
            "detected": detected_metrics,
        },
        "detailed_examples": detailed_examples[:5],
    }
    
    evaluator.save_json(report, ARTIFACTS_DIR / "full_metrics_report.json")
    
    print(f"\n✅ Результаты сохранены в {ARTIFACTS_DIR.resolve()}")
    print(f"   - full_metrics_predictions.json")
    print(f"   - full_metrics_split_metrics.json")
    print(f"   - full_metrics_detected_metrics.json")
    print(f"   - full_metrics_detailed_examples.json")
    print(f"   - full_metrics_report.json")


if __name__ == "__main__":
    main()
