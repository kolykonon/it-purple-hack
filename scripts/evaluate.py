from __future__ import annotations
import sys
from pathlib import Path
import time
sys.path.append(str(Path(__file__).parent.parent))

import argparse
from pathlib import Path

from src.services.loading_service import data_loader
from src.services.candidate_finder import CandidateFinder
from src.services.llm_service import LLMService
from src.evaluation.evaluator import Evaluator


ARTIFACTS_DIR = Path("artifacts")


def build_baseline_predictions(
    examples: dict[int, dict],
    finder: CandidateFinder,
    categories: dict[int, dict],
) -> list[dict]:
    """
    Baseline:
      - detectedMcIds = всё, что нашла эвристика
      - targetSplitMcIds = []
      - shouldSplit = False
      - drafts = []
    """
    predictions = []

    for item in examples.values():
        candidates = finder.find(item["description"], categories)

        detected_mc_ids = sorted({int(c["mcId"]) for c in candidates})
        source_mc_id = int(item["sourceMcId"])

        if source_mc_id not in detected_mc_ids:
            detected_mc_ids.append(source_mc_id)

        predictions.append({
            "itemId": int(item["itemId"]),
            "detectedMcIds": sorted(detected_mc_ids),
            "targetSplitMcIds": [],
            "shouldSplit": False,
            "drafts": [],
        })

    return predictions


def build_full_predictions(
    examples: dict[int, dict],
    finder: CandidateFinder,
    llm: LLMService,
    categories: dict[int, dict],
    sleep: float = 2.0,
) -> list[dict]:
    """
    Full pipeline:
      эвристика -> LLM -> итоговый prediction
    """
    predictions = []

    for idx, item in enumerate(examples.values(), start=1):
        print(f"[{idx}/{len(examples)}] itemId={item['itemId']}")

        try:
            candidates = finder.find(item["description"], categories)

            result = llm.analyze(
                description=item["description"],
                candidates=candidates,
                original_mc_id=int(item["sourceMcId"]),
                original_mc_title=item.get("sourceMcTitle", ""),
            )

            predictions.append({
                "itemId": int(item["itemId"]),
                "detectedMcIds": result.get("detectedMcIds", result.get("targetDetectedMcIds", [])),
                "targetSplitMcIds": result.get("targetSplitMcIds", []),
                "shouldSplit": result.get("shouldSplit", False),
                "drafts": result.get("drafts", []),
            })

        except Exception as e:
            print(f"  ❌ Ошибка на itemId={item['itemId']}: {e}")
            predictions.append({
                "itemId": int(item["itemId"]),
                "detectedMcIds": [int(item["sourceMcId"])],
                "targetSplitMcIds": [],
                "shouldSplit": False,
                "drafts": [],
            })

        time.sleep(sleep)

    return predictions


def print_baseline_report(
    split_metrics: dict,
    detected_metrics: dict,
    split_coverage: dict,
    candidate_stats: dict,
) -> None:
    print(f"\n=== baseline ===")
    print(f"Precision (split):       {split_metrics['precision']}")
    print(f"Recall (split):          {split_metrics['recall']}")
    print(f"F1 (split):              {split_metrics['f1']}")
    print(f"ShouldSplit accuracy:    {split_metrics['shouldSplitAccuracy']}")
    print(f"Detected precision:      {detected_metrics['precision']}")
    print(f"Detected recall:         {detected_metrics['recall']}")
    print(f"Detected F1:             {detected_metrics['f1']}")
    print(f"Split coverage recall:   {split_coverage['splitCoverageRecall']}")
    print(f"Avg candidates/item:     {candidate_stats['avgCandidatesPerItem']}")
    print(f"Median candidates/item:  {candidate_stats['medianCandidatesPerItem']}")
    print(f"Max candidates/item:     {candidate_stats['maxCandidatesPerItem']}")
    print(f"Items with no candidates:{candidate_stats['itemsWithNoCandidates']}")
    print(f"TP/FP/FN (split):        {split_metrics['tp']}/{split_metrics['fp']}/{split_metrics['fn']}")
    print(f"TP/FP/FN (detected):     {detected_metrics['tp']}/{detected_metrics['fp']}/{detected_metrics['fn']}")
    print(f"Total items:             {split_metrics['total']}")


def print_full_report(
    split_metrics: dict,
    detected_metrics: dict,
) -> None:
    print(f"\n=== full ===")
    print(f"Precision (split):       {split_metrics['precision']}")
    print(f"Recall (split):          {split_metrics['recall']}")
    print(f"F1 (split):              {split_metrics['f1']}")
    print(f"ShouldSplit accuracy:    {split_metrics['shouldSplitAccuracy']}")
    print(f"Detected precision:      {detected_metrics['precision']}")
    print(f"Detected recall:         {detected_metrics['recall']}")
    print(f"Detected F1:             {detected_metrics['f1']}")
    print(f"TP/FP/FN (split):        {split_metrics['tp']}/{split_metrics['fp']}/{split_metrics['fn']}")
    print(f"TP/FP/FN (detected):     {detected_metrics['tp']}/{detected_metrics['fp']}/{detected_metrics['fn']}")
    print(f"Total items:             {split_metrics['total']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "full"], default="baseline")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=2.0)
    args = parser.parse_args()

    categories = data_loader.categories
    examples = data_loader.examples

    if args.limit is not None:
        examples = dict(list(examples.items())[:args.limit])

    finder = CandidateFinder()
    evaluator = Evaluator()

    if args.mode == "baseline":
        predictions = build_baseline_predictions(examples, finder, categories)

        split_metrics = evaluator.calculate_split_metrics(predictions, examples).to_dict()
        detected_metrics = evaluator.calculate_detected_metrics(predictions, examples).to_dict()
        split_coverage = evaluator.calculate_heuristic_split_coverage(predictions, examples)
        candidate_stats = evaluator.calculate_candidate_stats(predictions)
        errors = evaluator.collect_heuristic_errors(predictions, examples)
        top_errors = evaluator.summarize_top_error_categories(errors)

        print_baseline_report(
            split_metrics=split_metrics,
            detected_metrics=detected_metrics,
            split_coverage=split_coverage,
            candidate_stats=candidate_stats,
        )

        evaluator.save_json(predictions, ARTIFACTS_DIR / "baseline_predictions.json")
        evaluator.save_json(split_metrics, ARTIFACTS_DIR / "baseline_split_metrics.json")
        evaluator.save_json(detected_metrics, ARTIFACTS_DIR / "baseline_detected_metrics.json")
        evaluator.save_json(split_coverage, ARTIFACTS_DIR / "baseline_split_coverage.json")
        evaluator.save_json(candidate_stats, ARTIFACTS_DIR / "baseline_candidate_stats.json")
        evaluator.save_json(errors, ARTIFACTS_DIR / "baseline_heuristic_errors.json")
        evaluator.save_json(top_errors, ARTIFACTS_DIR / "baseline_heuristic_top_errors.json")

    else:
        llm = LLMService()
        predictions = build_full_predictions(examples, finder, llm, categories, args.sleep)

        split_metrics = evaluator.calculate_split_metrics(predictions, examples).to_dict()
        detected_metrics = evaluator.calculate_detected_metrics(predictions, examples).to_dict()
        errors = evaluator.collect_errors(predictions, examples)
        top_errors = evaluator.summarize_top_error_categories(errors)

        print_full_report(
            split_metrics=split_metrics,
            detected_metrics=detected_metrics,
        )

        evaluator.save_json(predictions, ARTIFACTS_DIR / "full_predictions.json")
        evaluator.save_json(split_metrics, ARTIFACTS_DIR / "full_split_metrics.json")
        evaluator.save_json(detected_metrics, ARTIFACTS_DIR / "full_detected_metrics.json")
        evaluator.save_json(errors, ARTIFACTS_DIR / "full_errors.json")
        evaluator.save_json(top_errors, ARTIFACTS_DIR / "full_top_errors.json")

    print(f"\nСохранено в: {ARTIFACTS_DIR.resolve()}")


if __name__ == "__main__":
    main()