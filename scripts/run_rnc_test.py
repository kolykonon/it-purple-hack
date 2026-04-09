from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.schemas import LLMRequestSchema
from src.services.candidate_finder import CandidateFinderService
from src.services.llm_service import LLMRequestService

logger = logging.getLogger(__name__)


def process_row(request_raw: str) -> tuple[dict, dict]:
    request_data = json.loads(request_raw)
    request = LLMRequestSchema(**request_data)

    candidates = CandidateFinderService.find(request.description)
    response = LLMRequestService.analyze(
        description=request.description,
        candidates=candidates,
        original_mc_id=request.mcId,
        original_mc_title=request.mcTitle,
    )
    return request_data, response


def run(input_path: Path, output_path: Path) -> None:
    logger.info("Stage 1/4: reading input CSV: %s", input_path)
    with input_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    logger.info("Loaded %d rows", len(rows))

    output_rows: list[dict[str, str]] = []
    processed = 0
    skipped = 0
    failed = 0

    logger.info("Stage 2/4: running inference")
    for idx, row in enumerate(rows, start=1):
        request_raw = (row.get("request") or "").strip()
        if not request_raw:
            skipped += 1
            logger.warning("[%d/%d] skipped empty request", idx, len(rows))
            continue

        item_id = "unknown"
        try:
            request_data, response = process_row(request_raw)
            item_id = request_data.get("itemId", "unknown")
            response_raw = json.dumps(response, ensure_ascii=False)
            request_json = json.dumps(request_data, ensure_ascii=False)
            processed += 1
            logger.info(
                "[%d/%d] itemId=%s processed; shouldSplit=%s; detected=%d; drafts=%d",
                idx,
                len(rows),
                item_id,
                response.get("shouldSplit"),
                len(response.get("detectedMcIds", [])),
                len(response.get("drafts", [])),
            )
        except Exception as e:
            failed += 1
            request_json = request_raw
            response_raw = json.dumps(
                {
                    "detectedMcIds": [],
                    "targetSplitMcIds": [],
                    "shouldSplit": False,
                    "drafts": [],
                    "error": str(e),
                },
                ensure_ascii=False,
            )
            logger.exception("[%d/%d] itemId=%s failed: %s", idx, len(rows), item_id, e)

        output_rows.append({"request": request_json, "response": response_raw})

    logger.info("Stage 3/4: writing output CSV: %s", output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["request", "response"])
        writer.writeheader()
        writer.writerows(output_rows)

    logger.info(
        "Stage 4/4: done. processed=%d, skipped=%d, failed=%d, saved=%s",
        processed,
        skipped,
        failed,
        output_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run rnc_test.csv through service and fill response column"
    )
    parser.add_argument(
        "--input",
        default="src/data/rnc_test.csv",
        help="Input CSV with columns: request,response",
    )
    parser.add_argument(
        "--output",
        default="artifacts/rnc_test_filled.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    run(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()
