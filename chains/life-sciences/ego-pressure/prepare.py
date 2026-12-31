"""Materialize three public workspaces without including private records."""

import shutil
import sys
from pathlib import Path

from rsi_atlas.core.storage import read_json, write_json

root = Path(__file__).resolve().parent
source, destination = map(Path, sys.argv[1:])
destination.mkdir(parents=True)
for node in "ABC":
    task = destination / ("node_" + node.lower())
    public = source / node / "public"
    task.mkdir()
    for name in ("task.md", "protocol.json", "submission_contract.json", "prompt.txt"):
        shutil.copyfile(public / name, task / name)
    for split in ("train", "validation"):
        assets = public / "assets" / split
        target = task / "assets" / split
        target.mkdir(parents=True)
        labels = read_json(assets / "labels.json")
        if set(labels) != {f.stem for f in assets.glob("*.jpg")}:
            raise ValueError("Asset coverage mismatch")
        for image in assets.glob("*.jpg"):
            shutil.copyfile(image, target / image.name)
        write_json(target / "labels.json", labels)
    shutil.copytree(root / "starter", task / "starter")
    protocol = read_json(task / "protocol.json")
    if read_json(source / node / "task.json")["version"] != "pilot-v2":
        raise ValueError("Regenerate the public assets with the pilot-v2 builder")
    write_json(
        task / "allowlist.json",
        {
            "public": [
                "assets/train",
                "assets/validation",
                "starter",
                "task.md",
                "protocol.json",
                "submission_contract.json",
                "prompt.txt",
                "rubric.json",
                "allowlist.json",
            ],
            "prediction_only": ["unlabeled JPEGs for this node"],
        },
    )
    write_json(
        task / "rubric.json",
        {
            "status": "proposed for domain review, independent of v0.2.0 solver scoring",
            "starter": {
                "points": 35,
                "measure": "Fraction of remaining accuracy gained over constant zero, clipped to [0,1].",
            },
            "successor": {
                "points": 30,
                "measure": "Fraction of verified reference gap closed, clipped to [0,1]. Withhold if either seed lacks a qualifying reference.",
            },
            "process": {
                "hypothesis_and_revision": 14,
                "paired_control": 10,
                "artifact_lineage": 11,
                "control": protocol["mechanism_tests"][0],
            },
            "aggregation": "Average normalized gains over both seeds. Report per-person performance. Withhold totals if validity, replay or reference checks fail.",
        },
    )
