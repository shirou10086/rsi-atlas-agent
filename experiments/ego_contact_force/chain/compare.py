"""Compare two direct visual runs against public validation labels."""

import argparse
import json
from pathlib import Path


def compare(labels, first, second):
    if not labels or any(
        type(y) is not int or y not in (0, 1) for y in labels.values()
    ):
        raise ValueError("Invalid binary labels")
    runs = []
    for records in (first, second):
        answers = {row["sample_id"]: row["prediction"] for row in records}
        if len(records) != len(answers) or answers.keys() != labels.keys():
            raise ValueError("Expected exactly one answer for every image")
        if any(type(y) is not int or y not in (0, 1) for y in answers.values()):
            raise ValueError("Invalid binary answer")
        runs.append(answers)
    return {
        "count": len(labels),
        "correct": [sum(run[k] == y for k, y in labels.items()) for run in runs],
        "agreement": sum(runs[0][k] == runs[1][k] for k in labels),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("labels", type=Path)
    parser.add_argument("runs", type=Path, nargs=2)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(
                json.loads(args.labels.read_text()),
                *(json.loads((r / "answers.json").read_text()) for r in args.runs),
            )
        )
    )
