from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median


@dataclass
class EvalMetrics:
    precision: float
    recall: float
    f1: float
    should_split_accuracy: float | None
    tp: int
    fp: int
    fn: int
    total: int

    def to_dict(self) -> dict:
        result = {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "total": self.total,
        }
        if self.should_split_accuracy is not None:
            result["shouldSplitAccuracy"] = round(self.should_split_accuracy, 4)
        return result


class Evaluator:

    @staticmethod
    def save_json(obj: dict | list, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _safe_int_set(values) -> set[int]:
        if not values:
            return set()
        result = set()
        for x in values:
            try:
                result.add(int(x))
            except Exception:
                continue
        return result

    @staticmethod
    def calculate_split_metrics(
        predictions: list[dict],
        examples: dict[int, dict],
    ) -> EvalMetrics:
        tp = fp = fn = 0
        correct_should_split = 0
        total = 0

        for pred in predictions:
            item_id = int(pred["itemId"])
            if item_id not in examples:
                continue

            gt = examples[item_id]

            pred_split = Evaluator._safe_int_set(pred.get("targetSplitMcIds", []))
            gt_split = Evaluator._safe_int_set(gt.get("targetSplitMcIds", []))

            tp += len(pred_split & gt_split)
            fp += len(pred_split - gt_split)
            fn += len(gt_split - pred_split)

            if bool(pred.get("shouldSplit", False)) == bool(gt.get("shouldSplit", False)):
                correct_should_split += 1

            total += 1

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        acc = correct_should_split / total if total else 0.0

        return EvalMetrics(
            precision=precision,
            recall=recall,
            f1=f1,
            should_split_accuracy=acc,
            tp=tp,
            fp=fp,
            fn=fn,
            total=total,
        )

    @staticmethod
    def calculate_detected_metrics(
        predictions: list[dict],
        examples: dict[int, dict],
    ) -> EvalMetrics:
        """
        Сравнивает detectedMcIds prediction vs detectedMcIds ground truth.
        """
        tp = fp = fn = 0
        total = 0

        for pred in predictions:
            item_id = int(pred["itemId"])
            if item_id not in examples:
                continue

            gt = examples[item_id]

            pred_detected = Evaluator._safe_int_set(pred.get("detectedMcIds", []))
            gt_detected = Evaluator._safe_int_set(gt.get("detectedMcIds", []))

            tp += len(pred_detected & gt_detected)
            fp += len(pred_detected - gt_detected)
            fn += len(gt_detected - pred_detected)
            total += 1

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

        return EvalMetrics(
            precision=precision,
            recall=recall,
            f1=f1,
            should_split_accuracy=None,
            tp=tp,
            fp=fp,
            fn=fn,
            total=total,
        )

    @staticmethod
    def calculate_heuristic_split_coverage(
        heuristic_predictions: list[dict],
        examples: dict[int, dict],
    ) -> dict:
        """
        Насколько эвристика покрывает targetSplitMcIds через targetDetectedMcIds.
        """
        tp = fn = 0
        total = 0

        for pred in heuristic_predictions:
            item_id = int(pred["itemId"])
            if item_id not in examples:
                continue

            gt = examples[item_id]

            pred_detected = Evaluator._safe_int_set(pred.get("detectedMcIds", []))
            gt_split = Evaluator._safe_int_set(gt.get("targetSplitMcIds", []))

            tp += len(pred_detected & gt_split)
            fn += len(gt_split - pred_detected)
            total += 1

        recall = tp / (tp + fn) if (tp + fn) else 0.0

        return {
            "splitCoverageRecall": round(recall, 4),
            "tpSplitCoverage": tp,
            "fnSplitCoverage": fn,
            "totalItems": total,
        }

    @staticmethod
    def calculate_candidate_stats(
        heuristic_predictions: list[dict],
    ) -> dict:
        counts = [len(pred.get("detectedMcIds", [])) for pred in heuristic_predictions]

        if not counts:
            return {
                "avgCandidatesPerItem": 0,
                "medianCandidatesPerItem": 0,
                "maxCandidatesPerItem": 0,
                "itemsWithNoCandidates": 0,
                "totalItems": 0,
            }

        return {
            "avgCandidatesPerItem": round(sum(counts) / len(counts), 4),
            "medianCandidatesPerItem": median(counts),
            "maxCandidatesPerItem": max(counts),
            "itemsWithNoCandidates": sum(1 for x in counts if x == 0),
            "totalItems": len(counts),
        }

    @staticmethod
    def collect_errors(
        predictions: list[dict],
        examples: dict[int, dict],
    ) -> list[dict]:
        errors = []

        for pred in predictions:
            item_id = int(pred["itemId"])
            if item_id not in examples:
                continue

            gt = examples[item_id]

            pred_split = Evaluator._safe_int_set(pred.get("targetSplitMcIds", []))
            gt_split = Evaluator._safe_int_set(gt.get("targetSplitMcIds", []))

            false_pos = sorted(pred_split - gt_split)
            false_neg = sorted(gt_split - pred_split)
            split_mismatch = bool(pred.get("shouldSplit", False)) != bool(gt.get("shouldSplit", False))

            if false_pos or false_neg or split_mismatch:
                errors.append({
                    "itemId": item_id,
                    "description": gt.get("description", ""),
                    "sourceMcId": gt.get("sourceMcId"),
                    "sourceMcTitle": gt.get("sourceMcTitle", ""),
                    "gtDetectedMcIds": gt.get("detectedMcIds", []),
                    "predDetectedMcIds": pred.get("detectedMcIds", []),
                    "gtTargetSplitMcIds": gt.get("targetSplitMcIds", []),
                    "predTargetSplitMcIds": pred.get("targetSplitMcIds", []),
                    "gtShouldSplit": gt.get("shouldSplit", False),
                    "predShouldSplit": pred.get("shouldSplit", False),
                    "falsePositives": false_pos,
                    "falseNegatives": false_neg,
                })

        return errors

    @staticmethod
    def collect_heuristic_errors(
        heuristic_predictions: list[dict],
        examples: dict[int, dict],
    ) -> list[dict]:
        errors = []

        for pred in heuristic_predictions:
            item_id = int(pred["itemId"])
            if item_id not in examples:
                continue

            gt = examples[item_id]

            pred_detected = Evaluator._safe_int_set(pred.get("detectedMcIds", []))
            gt_detected = Evaluator._safe_int_set(gt.get("detectedMcIds", []))

            false_pos = sorted(pred_detected - gt_detected)
            false_neg = sorted(gt_detected - pred_detected)

            if false_pos or false_neg:
                errors.append({
                    "itemId": item_id,
                    "description": gt.get("description", ""),
                    "sourceMcId": gt.get("sourceMcId"),
                    "sourceMcTitle": gt.get("sourceMcTitle", ""),
                    "gtDetectedMcIds": gt.get("detectedMcIds", []),
                    "predDetectedMcIds": pred.get("detectedMcIds", []),
                    "falsePositives": false_pos,
                    "falseNegatives": false_neg,
                })

        return errors

    @staticmethod
    def summarize_top_error_categories(errors: list[dict]) -> dict:
        fp_counter = Counter()
        fn_counter = Counter()

        for err in errors:
            for mc_id in err.get("falsePositives", []):
                fp_counter[int(mc_id)] += 1
            for mc_id in err.get("falseNegatives", []):
                fn_counter[int(mc_id)] += 1

        return {
            "topFalsePositiveCategories": fp_counter.most_common(10),
            "topFalseNegativeCategories": fn_counter.most_common(10),
        }