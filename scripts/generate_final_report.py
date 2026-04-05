"""
Генерирует финальный детальный отчет с правильными метриками и примерами.
"""

from __future__ import annotations
import datetime
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import json

ARTIFACTS_DIR = Path("artifacts")

def generate_final_report():
    """Генерирует финальный отчет."""
    
    with open(ARTIFACTS_DIR / "full_metrics_predictions.json", "r") as f:
        predictions = json.load(f)
    
    with open(ARTIFACTS_DIR / "full_metrics_detailed_examples.json", "r") as f:
        detailed_examples = json.load(f)
    
    with open(ARTIFACTS_DIR / "full_metrics_split_metrics.json", "r") as f:
        split_metrics = json.load(f)
    
    with open(ARTIFACTS_DIR / "full_metrics_detected_metrics.json", "r") as f:
        detected_metrics = json.load(f)
    
    from src.services.loading_service import data_loader
    
    tp = fp = fn = 0
    for pred in predictions:
        item_id = int(pred["itemId"])
        if item_id not in data_loader.examples:
            continue
        
        gt = data_loader.examples[item_id]
        
        pred_detected = set(pred.get("detectedMcIds", []))
        gt_detected = set(gt.get("detectedMcIds", []))
        
        tp += len(pred_detected & gt_detected)
        fp += len(pred_detected - gt_detected)
        fn += len(gt_detected - pred_detected)
    
    detected_precision = tp / (tp + fp) if (tp + fp) else 0.0
    detected_recall = tp / (tp + fn) if (tp + fn) else 0.0
    detected_f1 = 2 * detected_precision * detected_recall / (detected_precision + detected_recall) if (detected_precision + detected_recall) else 0.0
    
    detected_metrics_fixed = {
        "precision": round(detected_precision, 4),
        "recall": round(detected_recall, 4),
        "f1": round(detected_f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "total": len(predictions),
    }
    
    report = {
        "title": "ПОЛНЫЙ АНАЛИЗ МОДЕЛИ НА 20 ЗАПИСЯХ ДАННЫХ",
        "timestamp": datetime.utcnow().isoformat() + 'Z',
        "dataset": {
            "total_items_in_dataset": len(data_loader.examples),
            "total_categories": len(data_loader.categories),
            "items_analyzed": len(predictions),
        },
        "metrics": {
            "split": {
                "description": "Метрики для targetSplitMcIds (какие услуги можно разделить)",
                "precision_micro": split_metrics["precision"],
                "recall_micro": split_metrics["recall"],
                "f1_score_micro": split_metrics["f1"],
                "should_split_accuracy": split_metrics["shouldSplitAccuracy"],
                "tp": split_metrics["tp"],
                "fp": split_metrics["fp"],
                "fn": split_metrics["fn"],
                "interpretation": f"Модель правильно определила {split_metrics['tp']} случаев разделения, "
                                 f"ошибочно предсказала {split_metrics['fp']} (FP) и пропустила {split_metrics['fn']} (FN).",
            },
            "detected": {
                "description": "Метрики для detectedMcIds (все обнаруженные категории)",
                "precision_micro": detected_metrics_fixed["precision"],
                "recall_micro": detected_metrics_fixed["recall"],
                "f1_score_micro": detected_metrics_fixed["f1"],
                "tp": detected_metrics_fixed["tp"],
                "fp": detected_metrics_fixed["fp"],
                "fn": detected_metrics_fixed["fn"],
                "interpretation": f"Модель правильно обнаружила {detected_metrics_fixed['tp']} категорий, "
                                 f"ошибочно предсказала {detected_metrics_fixed['fp']} (FP) и пропустила {detected_metrics_fixed['fn']} (FN).",
            }
        },
        "examples": []
    }
    
    for i, ex in enumerate(detailed_examples[:10], 1):
        if "error" in ex:
            continue
        
        gt = ex.get("ground_truth", {})
        pred = ex.get("prediction", {})
        
        gt_split = set(gt.get("targetSplitMcIds", []))
        pred_split = set(pred.get("targetSplitMcIds", []))
        
        split_correct = gt_split == pred_split
        should_split_correct = pred.get("shouldSplit") == gt.get("shouldSplit")
        
        example_report = {
            "example_num": i,
            "itemId": ex["itemId"],
            "description_preview": ex.get("description", "")[:200],
            "description_length": ex.get("description_full_length", 0),
            "ground_truth": {
                "sourceMcId": gt.get("sourceMcId"),
                "sourceMcTitle": gt.get("sourceMcTitle"),
                "detectedMcIds": gt.get("detectedMcIds", []),
                "targetSplitMcIds": gt.get("targetSplitMcIds", []),
                "shouldSplit": gt.get("shouldSplit", False),
            },
            "prediction": {
                "detectedMcIds": pred.get("detectedMcIds", []),
                "targetSplitMcIds": pred.get("targetSplitMcIds", []),
                "shouldSplit": pred.get("shouldSplit", False),
            },
            "quality": {
                "split_correct": split_correct,
                "should_split_correct": should_split_correct,
                "overall_correct": split_correct and should_split_correct,
                "split_fp": sorted(pred_split - gt_split),
                "split_fn": sorted(gt_split - pred_split),
            },
            "generated_drafts": [
                {
                    "mcId": d.get("mcId"),
                    "mcTitle": d.get("mcTitle"),
                    "text_preview": d.get("text", "")[:150],
                    "text_length": d.get("text_full_length", 0),
                }
                for d in pred.get("drafts", [])
            ]
        }
        
        report["examples"].append(example_report)
    
    correct_split = sum(1 for ex in report["examples"] if ex["quality"]["split_correct"])
    correct_should_split = sum(1 for ex in report["examples"] if ex["quality"]["should_split_correct"])
    correct_overall = sum(1 for ex in report["examples"] if ex["quality"]["overall_correct"])
    
    report["quality_summary"] = {
        "examples_with_correct_splits": f"{correct_split}/{len(report['examples'])}",
        "examples_with_correct_should_split": f"{correct_should_split}/{len(report['examples'])}",
        "examples_with_all_correct": f"{correct_overall}/{len(report['examples'])}",
    }
    
    return report


def print_report(report):
    """Красиво печатает отчет."""
    print("\n" + "="*80)
    print(report["title"])
    print("="*80)
    
    print(f"\n📊 ДАТАСЕТ:")
    print(f"   Всего примеров в датасете: {report['dataset']['total_items_in_dataset']}")
    print(f"   Всего категорий: {report['dataset']['total_categories']}")
    print(f"   Анализировано примеров: {report['dataset']['items_analyzed']}")
    
    print(f"\n📈 МЕТРИКИ targetSplitMcIds (разделение услуг):")
    split = report["metrics"]["split"]
    print(f"   Precision (micro):       {split['precision_micro']:.4f}")
    print(f"   Recall (micro):          {split['recall_micro']:.4f}")
    print(f"   F1-score (micro):        {split['f1_score_micro']:.4f}")
    print(f"   ShouldSplit Accuracy:    {split['should_split_accuracy']:.4f}")
    print(f"   TP/FP/FN:                {split['tp']}/{split['fp']}/{split['fn']}")
    print(f"   📝 {split['interpretation']}")
    
    print(f"\n📈 МЕТРИКИ detectedMcIds (обнаружение категорий):")
    detected = report["metrics"]["detected"]
    print(f"   Precision (micro):       {detected['precision_micro']:.4f}")
    print(f"   Recall (micro):          {detected['recall_micro']:.4f}")
    print(f"   F1-score (micro):        {detected['f1_score_micro']:.4f}")
    print(f"   TP/FP/FN:                {detected['tp']}/{detected['fp']}/{detected['fn']}")
    print(f"   📝 {detected['interpretation']}")
    
    print(f"\n✅ КАЧЕСТВО:")
    for k, v in report["quality_summary"].items():
        print(f"   {k}: {v}")
    
    print(f"\n" + "="*80)
    print("ПРИМЕРЫ")
    print("="*80)
    
    for ex in report["examples"]:
        status = "✅" if ex["quality"]["overall_correct"] else "❌"
        print(f"\n{status} EXAMPLE #{ex['example_num']} (itemId={ex['itemId']})")
        
        desc = ex["description_preview"]
        print(f"   📌 {desc}...")
        
        print(f"\n   ✅ ЭТАЛОН:")
        gt = ex["ground_truth"]
        print(f"      sourceMcId: {gt['sourceMcId']} ({gt['sourceMcTitle']})")
        print(f"      detectedMcIds: {gt['detectedMcIds']}")
        print(f"      targetSplitMcIds: {gt['targetSplitMcIds']}")
        print(f"      shouldSplit: {gt['shouldSplit']}")
        
        print(f"\n   🤖 ПРЕДСКАЗАНИЕ:")
        pred = ex["prediction"]
        print(f"      detectedMcIds: {pred['detectedMcIds']}")
        print(f"      targetSplitMcIds: {pred['targetSplitMcIds']}")
        print(f"      shouldSplit: {pred['shouldSplit']}")
        
        drafts = ex["generated_drafts"]
        if drafts:
            print(f"\n   📝 СГЕНЕРИРОВАННЫЕ ЧЕРНОВИКИ ({len(drafts)} шт):")
            for i, draft in enumerate(drafts, 1):
                print(f"      Draft #{i}: mcId={draft['mcId']} ({draft['mcTitle']})")
                print(f"                 {draft['text_preview']}...")
                print(f"                 Длина: {draft['text_length']} символов")
        
        q = ex["quality"]
        print(f"\n   📊 КАЧЕСТВО:")
        if q["split_correct"] and q["should_split_correct"]:
            print(f"      ✅ Все параметры верны")
        else:
            if not q["split_correct"]:
                print(f"      ❌ targetSplitMcIds неверно")
                if q["split_fp"]:
                    print(f"         Ложные позитивы (FP): {q['split_fp']}")
                if q["split_fn"]:
                    print(f"         Ложные негативы (FN): {q['split_fn']}")
            if not q["should_split_correct"]:
                print(f"      ❌ shouldSplit неверно")


if __name__ == "__main__":
    print("🔄 Генерируем финальный отчет...")
    report = generate_final_report()
    
    print_report(report)
    
    with open(ARTIFACTS_DIR / "full_metrics_final_report.json", "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 Финальный отчет сохранен в: {ARTIFACTS_DIR}/full_metrics_final_report.json")

