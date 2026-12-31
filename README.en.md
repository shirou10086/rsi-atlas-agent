# RSI Atlas Agent: Task Package Acceptance, Independent Solving, and Evaluation

[简体中文](README.md) | **English**

The standalone [RSI for Bio biomechanics pilot](experiments/ego_contact_force/) estimates and forecasts normal contact force from EgoPressure videos. It runs outside the formal evaluation pipeline.

This project starts with the materials already prepared in step 9 and provides steps 10–15 of the original Paper-chain-pipline: **accept a task package → freeze a release → solve independently → run experiments → produce evaluation results**.

It does not select or generate new tasks from papers, and pilot attempts made during task preparation do not count as official participant results. A solver can work with the public task package alone. Official scoring additionally requires the private ground truth, evaluator, reference metrics, and trusted frozen release held by the evaluation team.

**v0.2.0 contains only steps 10–15. It does not include steps 1–9 or task-generation code.** The original repository is unchanged. This project extracts the downstream runtime from a copy into `src/rsi_atlas/core/`, removing the full original pipeline and legacy commands. Only six prompt files remain: common rules and five downstream stages. See [Scope and Command Inputs/Outputs](docs/SCOPE.md).

```mermaid
flowchart TD
    S9[Step 9 materials: public task package + private evaluation materials + construction evidence] --> V[Validate structure, seeds, reference gap, and image identity]
    V --> A[10 Audit: leakage, sufficiency, method provenance, and scoring consistency]
    A --> P[11 Independent isolated pilot: public training and validation]
    P --> C[Seal selected code and training artifacts]
    C --> H[Two hidden prediction runs + two independent evaluator runs]
    H --> R[12 Research validity review + task-construction pilot score]
    R --> F[13 Freeze a trusted release]
    A -->|Rejected| X[Retain reasons and evidence; revise in a new version]
    R -->|Rejected| X
    F --> Q[question-public.zip: public materials only]
    F --> E[evaluation-private.zip: complete archive for evaluators]
    Q --> N[14 Independent solving in a new session / external submission]
    N --> T[submission.zip: code, report, evidence, and task identity]
    T --> I[15 Validate identity + retrain]
    E --> I
    I --> J[Two prediction and independent evaluation runs + replay verification]
    J --> K[Method validity review + scoring across 24 evidence items]
    K --> O[score.json + metrics + binding manifests + logs]
```

## Run a Complete Small Example First

Python **3.11 or later** is required. Local validation used Python 3.12. Run the following commands from the project root; replace `/path/to/rsi-atlas-agent` with your checkout path. If `python3` on macOS is still version 3.10, use an installed `python3.12` interpreter as shown below.

```bash
cd /path/to/rsi-atlas-agent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m pip install --no-deps .
rsi-atlas doctor
rsi-atlas demo --out runs/demo-001
```

The example requires no Docker, GPU, model API, or additional data. It executes the bundled training program, two prediction runs, two independent evaluator runs, and two negative cases. It produces **75%** accuracy for each of two seeds and a demonstration total score of **75**. The evidence score is a fixed teaching input, not a scientific review. The results include `synthetic=true`, `formal_model_score=null`, and `release_eligible=false`; the formal entry points reject demo materials for real releases.

Inspect `state.json`, `evaluation/demo_score.json`, and `packages/` under `runs/demo-001/`. Results from an actual local demo run are also included in `validation/demo/` so you can inspect the files before running anything. The complete demo data and programs are in `src/rsi_atlas/resources/demo/`.

## What You Need Before a Formal Run

| Role | Required inputs and environment | Entry points and outputs |
|---|---|---|
| Task package maintainer | Complete step 9 materials, reference experiment and calibration evidence, evaluator, hidden ground truth, the same experiment image used for the reference, Linux, and model API access | `accept` → frozen `release` |
| Maintainer receiving an already frozen task package | A trusted, complete release | `verify-release`, `package` → public package and private archive |
| Automated solver | Public package, permitted data/starting checkpoints, Linux, experiment image, Codex image, and model API access | `solve` → independent `submission`; no hidden score |
| External model or human solver | Public package, code that satisfies the submission contract, and research records | `bind-submission`, `pack-submission` → submission package bound to the task version |
| Evaluator | Frozen release, independent submission, the same experiment image used for the reference, Linux, and model API access | `evaluate` → recomputed metrics, validity review, and official `score.json` |

**Formal model workflows require a Linux host or virtual machine.** The extracted core uses `os.posix_fallocate` to preallocate model logs, so macOS cannot directly run `accept`, `solve`, or `evaluate`. macOS supports the local demo, validation, and packaging. With Docker running, it can also run the synthetic Docker demo. Formal GPU tasks require Linux, NVIDIA drivers, and container GPU support; a Mac's Metal GPU cannot substitute for this CUDA environment.

The project retains the fixed model identifier `openai/gpt-6-astra` and the Commonstack Responses adapter from the original configuration. These are constraints in the original code, not confirmation that the service is available to your account. Before a formal run, verify provider access, quota, and CLI argument compatibility. See the validation report for the status of the bundled Docker/CUDA templates.

## A Formal Command Sequence

First follow the [Docker Environment and Runbook](docs/DOCKER.md) to prepare the images, host Codex CLI, and API key environment variable. `work/stage9-task` must be a real task prepared according to the [Input Data Contracts](docs/DATA_CONTRACTS.md). Changing the demo's `synthetic` field does not turn it into a real task.

```bash
rsi-atlas doctor --config examples/config.docker.cpu.json
rsi-atlas validate-task --path work/stage9-task
rsi-atlas accept --task work/stage9-task --config examples/config.docker.cpu.json --out runs/accept-001
# Replace task-id below with the actual task_id in task.json.
rsi-atlas package --release runs/accept-001/releases/task-id --out deliverables/task-id-v1
# The solver receives only question-public.zip and extracts it into work/public-task.
rsi-atlas validate-public --path work/public-task
rsi-atlas solve --public work/public-task --config examples/config.docker.cpu.json --out runs/solve-001
rsi-atlas pack-submission --submission runs/solve-001/submission --out deliverables/submission-001.zip
# The evaluator receives the submission and uses the verified, complete release.
rsi-atlas evaluate --release runs/accept-001/releases/task-id --submission runs/solve-001/submission --config examples/config.docker.cpu.json --out runs/eval-001
```

Output directories must not already exist, to prevent overwriting experiment records. `accept` includes leakage review, a pilot attempt, pilot review, evidence scoring, and release freezing. `solve` performs research using public materials only. `evaluate` takes an existing submission, retrains it, and evaluates the results. If you already have a trusted frozen release, start with `verify-release`/`package`; no task generation is needed.

## Detailed Documentation

The supporting documents linked below are currently in Chinese. Command names, paths, configuration keys, and JSON fields are the same for both README versions.

| Document | Contents |
|---|---|
| [Scope](docs/SCOPE.md) | Explicit exclusion of steps 1–9; each command's purpose, inputs, and outputs |
| [Complete Workflow and Step-by-Step Inputs/Outputs](docs/WORKFLOW.md) | Examples for steps 10–15, failure paths, roles, and isolation boundaries |
| [Input Data Contracts](docs/DATA_CONTRACTS.md) | Data, source code, checkpoints, complete protocol fields, reference metrics, public package and submission formats |
| [Docker Environment and Runbook](docs/DOCKER.md) | The two image types, host requirements, builds, GPU support, read-only mounts, environment variables, budgets, and troubleshooting |
| [Scoring and Result Formats](docs/EVALUATION.md) | The 60+10+30 scoring rules, seeds and replay, validity gates, result JSON, and failure meanings |
| [Final Files, Packages, and Deliverables](docs/DELIVERABLES.md) | Output directories, archive contents, intended recipients, submission checklist, and verification procedures |
| [Migration and Boundaries](docs/MIGRATION.md) | Mapping to the original code, additions, prompt provenance, unsupported paths, and trusted-source limitations |
| [Validation Record](VALIDATION.md) | Tests, demo and installation checks actually performed, plus Docker/API/GPU checks not yet performed |

`schemas/` contains machine-readable JSON Schemas; commands such as `rsi-atlas schema protocol` output the same contracts. `examples/templates/` provides templates for research evidence and data descriptions. Task selection and reference implementation generation parameters have also been removed from the configuration.

## Development and Provenance Checks

```bash
python scripts/run_tests.py
python scripts/verify_scope.py
python scripts/verify_upstream.py
# Use only when the original repository is still available at its recorded path:
python scripts/verify_upstream.py --check-source
```

The source uses a `src/` layout. Installation includes only `rsi_atlas` (including the extracted downstream core), downstream prompts, and fixed demo resources. The sole command entry point is `rsi-atlas`. It no longer installs `paperchain` or includes the old pipeline, old prompts, or original task-generation templates. No standalone license file was found in the original repository; provenance records do not grant additional redistribution rights.
