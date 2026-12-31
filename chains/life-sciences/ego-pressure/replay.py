"""Reproduce the zero starter using public data only. No hidden evaluator."""

import sys
from pathlib import Path
from shutil import copyfile

from rsi_atlas.core.execution import DockerRunner
from rsi_atlas.core.storage import read_json, write_json

workspaces, image, destination = sys.argv[1:]
runner = DockerRunner({"experiment_image": image})
root = Path(destination)
root.mkdir(parents=True)
for task in ("node_a", "node_b", "node_c"):
    public = Path(workspaces) / task
    code = public / "starter"
    protocol = read_json(public / "protocol.json")
    valid = public / "assets" / "validation"
    labels = read_json(valid / "labels.json")
    inputs = root / task / "images"
    inputs.mkdir(parents=True)
    for file in valid.glob("*.jpg"):
        copyfile(file, inputs / file.name)
    jobs = root / task / "jobs"
    trained = runner.run(
        jobs / "train", code, "train.py", {"/public": public}, protocol["train_budget"]
    )
    pred = runner.run(
        jobs / "predict",
        code,
        "predict.py",
        {"/inputs": inputs, "/trained": trained},
        protocol["predict_budget"],
    )
    rows = read_json(pred / "predictions.json")["records"]
    expected = {(s, k) for s in protocol["seeds"] for k in labels}
    if (
        len(rows) != len(expected)
        or {(x["seed"], x["sample_id"]) for x in rows} != expected
        or any(type(x["prediction"]) is not int or x["prediction"] != 0 for x in rows)
    ):
        raise ValueError("Incomplete or modified zero starter")
    correct = {
        s: sum(
            x["prediction"] == labels[x["sample_id"]] for x in rows if x["seed"] == s
        )
        for s in protocol["seeds"]
    }
    if len(labels) != 12 or set(correct.values()) != {6}:
        raise ValueError("Unexpected validation balance")
    write_json(root / task / "correct.json", correct)
    print(task, correct)
