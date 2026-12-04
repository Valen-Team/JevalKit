"""Unscored VisionJEV text/image checks using the registered, pinned checkpoint.

Install JevalKit and the checkpoint dependencies, then run from the repository:
    python examples/visionjev_smoke.py --root /path/to/data --output /path/to/smoke.json
"""

import argparse
import copy
from pathlib import Path
import tempfile

from PIL import Image

from jevalkit.config import build_model
from jevalkit.conformance import check_model
from jevalkit.io import atomic_json
from jevalkit.schema import answer_probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", help="An existing copy of the registered pinned checkpoint")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    text_output = args.output.with_name(args.output.stem + "-text-conformance.json")
    if args.output.exists() or text_output.exists():
        parser.error("Choose new output paths; existing smoke reports are never overwritten")
    options = {"device": args.device}
    if args.model_path:
        options["model"] = args.model_path
    model = build_model("VisionJEV-v0.2-9B", root=args.root, **options)
    report = {
        "model": "VisionJEV-v0.2-9B",
        "runtime": model.metadata(),
        "policy": "Synthetic interface checks only; no gold labels, accuracy or leaderboard score",
        "cases": [],
    }
    try:
        with tempfile.TemporaryDirectory(prefix="visionjev-smoke-") as media:
            for color in ("red", "blue"):
                Image.new("RGB", (256, 256), color).save(Path(media) / (color + ".png"))
            questions = {
                "color": {"type": "choice", "instructions": "Which color appears first?",
                          "criteria": {"red": "Red", "blue": "Blue"}},
                "has_red": {"type": "noul", "instructions": "Red is present."},
                "colors": {"type": "score", "instructions": "How many colors are present?",
                           "criteria": ["No colors", "One color", "Two colors"]},
            }
            states = {
                "text": "There are two color panels: red first, then blue.",
                "images": {"messages": [{"role": "user", "content": [
                    {"type": "text", "text": "Inspect the two panels in the supplied order."},
                    {"type": "image_url", "image_url": {"url": "red.png"}},
                    {"type": "image_url", "image_url": {"url": "blue.png"}},
                ]}]},
            }
            for name, state in states.items():
                request = {"state": state, "questions": copy.deepcopy(questions)}
                original = copy.deepcopy(request)
                response = model.predict(request, media_root=media)
                model.synchronize()
                if request != original or set(response["answers"]) != set(questions):
                    raise ValueError("The request changed or the response omitted questions")
                for qid, question in questions.items():
                    answer_probabilities(question, response["answers"][qid])
                report["cases"].append({"id": name, "status": "passed", "response": response})
        # The standard conformance helper owns model cleanup after these extra checks.
        conformance = check_model("VisionJEV-v0.2-9B", text_output, model_instance=model)
        report["text_conformance_passed"] = conformance["passed"]
        report["passed"] = conformance["passed"] and len(report["cases"]) == 2
    finally:
        model.close()
    atomic_json(args.output, report)
    print(f"VisionJEV text/image smoke passed: {report['passed']}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
