"""Build public research tasks. Private evaluation material stays with the reviewer."""

from pathlib import Path
from shutil import copyfile

from rsi_atlas.contracts import TASK
from rsi_atlas.core.contracts import PROTOCOL, validate
from rsi_atlas.core.pipeline import public_protocol
from rsi_atlas.core.storage import write_json

REVISION = "cea37de99be44078f0e4b9796fd6f614d9110dc2"
NODES = {
    "A": (
        "Contact detection",
        "F(t) >= 0.2 N",
        "Does the last frame suffice? Mask the first eight tiles.",
    ),
    "B": (
        "Change during contact",
        "F(t) > F(t-3)",
        "Does temporal order help? Reverse the first eight tiles, keeping the last fixed.",
    ),
    "C": (
        "Short-horizon forecast",
        "F(t+3) > F(t)",
        "Does recent motion predict the next change? Repeat the last tile nine times.",
    ),
}
BUDGET = {
    "seconds": 300,
    "memory_mb": 2048,
    "cpus": 2,
    "gpu": False,
    "output_mb": 64,
    "max_files": 100,
}
RUBRIC = {
    "reproducibility": [
        "Pin dependencies",
        "Identify inputs",
        "Report both seeds",
        "Reproduce predictions",
    ],
    "baseline": [
        "Run constant zero",
        "Match examples",
        "Check class counts",
        "Record wall time",
    ],
    "problem_verification": [
        "Check frame order",
        "Check sign convention",
        "Exclude metadata",
        "Inspect validation errors",
    ],
    "cost": [
        "Report CPU time",
        "Report peak memory",
        "Account for failures",
        "Respect experiment cap",
    ],
    "mechanism": [
        "State hypothesis",
        "Change one factor",
        "Pair samples",
        "Report negative results",
    ],
    "consistency": [
        "Compare hands",
        "Compare seeds",
        "Trace model to output",
        "Reconcile report and metrics",
    ],
}


def describe(base, node):
    title, rule, ablation = NODES[node]
    prompt = Path(__file__).with_name(node + ".txt")
    public = base / "public"
    copyfile(prompt, public / "prompt.txt")
    task = {
        "schema": "rsi_atlas_task_v1",
        "task_id": "egopressure-" + node.lower(),
        "title": title,
        "version": "pilot-v2",
        "synthetic": False,
        "task_type": "generic_research",
        "source_note": f"eth-siplab/EgoPressure@{REVISION}, CC BY-NC-SA 4.0",
    }
    validate(TASK, task)
    write_json(base / "task.json", task)
    protocol = {
        "mode": "research",
        "public_asset_ids": ["train", "validation"],
        "seeds": [11, 29],
        "metric_name": "accuracy_percent",
        "direction": "maximize",
        "minimum_reference_gain": 0.5,
        "replay_tolerance": 1e-6,
        "data_definition": f"9 RGB frames at 30 Hz. Label 1 iff {rule}.",
        "split_definition": "Three training participants, one validation, three different evaluation participants. Twelve samples per person per task.",
        "test_history": "First evaluation of the frozen candidate on three fresh participants. Retire for subsequent tuning and official calibration.",
        "baseline_identity": "Always output integer zero. Balanced labels give 50 percent accuracy.",
        "training_rules": "Fit on train only. Select on validation only. No network or subject metadata.",
        "paper_protocol_differences": "Binary pad-force tasks replace pressure-map regression.",
        "cost_measurement": "Wall seconds per job and peak resident memory. CPU only.",
        "allowed_information": "Public assets and nine visible frames ending at t. Never retrieve source files.",
        "submission_interface": "train.py + predict.py -> predictions.json",
        "reference_budget": BUDGET,
        "train_budget": BUDGET,
        "predict_budget": BUDGET,
        "evaluation_budget": BUDGET,
        "maximum_experiments": 3,
        "scientific_acceptance": "Report paired ablations and failures. Independent review required.",
        "mechanism_tests": [ablation],
        "evidence_rubric": RUBRIC,
    }
    validate(PROTOCOL, protocol)
    write_json(base / "private/protocol.json", protocol)
    write_json(public / "protocol.json", public_protocol(protocol))
    write_json(
        public / "submission_contract.json",
        {
            "required_files": [
                "train.py",
                "predict.py",
                "README.md",
                "report.md",
                "submission_identity.json",
            ],
            "prediction_file": "predictions.json",
            "fields": ["seed", "sample_id", "prediction"],
            "seeds": protocol["seeds"],
            "prediction_values": [0, 1],
            "coverage": "one record per seed and image",
        },
    )
    (public / "task.md").write_text(f"""# {node}. {title}

{prompt.read_text().strip()}

Read each JPEG in row-major order. Frame 9 is t. F is total normal force on
the pad in newtons. The positive class is {rule}. For direction tasks the
eight frames ending at the target have force >= 0.2 N and the absolute
change over three frames is >= 0.2 N. Future images never enter the input.

## Direct visual evaluation

Return the binary answer specified above for each image separately.
The two independent model calls are repetitions, not training seeds.

## Offline research submission

Use assets/train and assets/validation (36 and 12 images respectively).
Each labels.json maps the JPEG stem to 0 or 1. Evaluation uses 36 unlabeled
images from three new participants. Each hand contributes three cases per class
per participant. Use only pixels. Select by validation accuracy in percent
(higher is better), breaking ties by shorter training time.

Run the constant-zero baseline, one candidate and one ablation.
{ablation} Record a hypothesis before fitting. Report errors and costs.
Follow protocol.json and submission_contract.json. Write predictions.json
with a records array of integer seed, string sample_id and binary integer
prediction for every image and both seeds. No external retrieval.
""")
    write_json(
        base / "audit/grouping.json",
        {"group_id": "ego-index-press", "group_keys": ["participant"]},
    )
