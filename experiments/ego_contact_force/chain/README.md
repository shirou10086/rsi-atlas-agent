# RSI for Bio · EgoPressure visual pilot

Can a viewer distinguish contact, recent loading and future loading from the
same kind of egocentric observation? Each task uses one 3 × 3 montage made
from nine consecutive 30 Hz frames. Tiles are 576 × 324, in reading order.
The viewer sees no filenames from the dataset, force values or future frames.
The model returns a binary answer directly. Scripts handle sampling, transport
and scoring. The earlier code-generation experiment is separate.

| Node | Positive label | Inclusion | Proposed ablation |
| --- | --- | --- | --- |
| A | Force at frame 9 ≥ 0.2 N | Valid current force | Show only the final tile |
| B | Force rises between frames 6 and 9 | Sustained contact ending at 9 | Reverse the first eight tiles |
| C | Force rises between frames 9 and 12 | Sustained contact ending at 12 | Repeat the last tile nine times |

For B and C, each of the eight frames ending at the target must measure at
least 0.2 N and the absolute three-frame change must be at least 0.2 N.
C therefore measures direction **conditional on continued contact**. A uses
negative frames from press recordings so a hover-only recording cannot
identify the negative class. Total normal force is the sum of Sensel counts
divided by 1736. See the [data format](https://github.com/eth-siplab/EgoPressure/blob/master/docs/DATA.md).

## Public development data

Use Python 3.12 in the dedicated virtual environment described in the parent
README. Run from `experiments/ego_contact_force`. Download only if the
[dataset terms](https://huggingface.co/datasets/eth-siplab/EgoPressure)
permit your use (CC BY-NC-SA 4.0). The repository contains no subject images.
Use a fresh output directory for each run.

```bash
python -m pip install -r requirements.txt 'jsonschema>=4.18,<5'
export PYTHONPATH=.:../../src
python pilot.py fetch --preset mini --revision cea37de99be44078f0e4b9796fd6f614d9110dc2
python -m chain.prepare local_results/public1
python -m unittest -v chain.test_chain
```

Each node has a task identity, prompt, public protocol, submission contract,
labeled development assets and source audit. The builder also writes the
private protocol locally. Only public/ belongs in a solver workspace.
The public split uses p_001–003 for training and p_004 for validation.
Each participant supplies three examples per hand and class. Nine-frame
inputs do not overlap within a node and recording. Sampling is separate
across nodes, so scores are not paired across tasks.

## Direct visual replication

These commands send validation images to the selected model via an authenticated
Codex CLI and consume model quota. The default profile is GPT-6.3 Astra Low.
Use the exact configured model IDs below. The model settings are provider
specific. The same effort name may correspond to different compute budgets.

| --profile | Route and model ID | Requested effort |
| --- | --- | --- |
| astra63 | ChatGPT `chatgpt-gpt-6.3-astra` | low |
| astra63-xhigh | ChatGPT `chatgpt-gpt-6.3-astra` | xhigh |
| astra62 | Ark `gpt-6.2-astra` | xhigh |
| arkdeepseek | Ark `deepseek-v4.1-flash-1214` | max |
| glm | Ark `glm-5.4` | max |
| kimi | Ark `kimi-k3.1-pro` | max |

To compare GPT-6.3 Astra at low and xhigh on identical validation images,
run each profile once per task. Each call sends one montage.

```bash
for profile in astra63 astra63-xhigh; do
  for task in A B C; do
    python -m chain.infer "$task" "local_results/public1/$task/public/assets/validation" \
      "local_results/validation-$profile-$task" --profile "$profile"
  done
done
```

Example for a single validation run on node B with Ark GPT-6.2 Astra:

```bash
python -m chain.infer B local_results/public1/B/public/assets/validation \
  local_results/validation-astra62-B --profile astra62
```

For two runs with the default profile, use the loop below. Each image uses a new temporary
directory and a single JPEG. The script checks the model, reasoning level,
tool-call markers and response type. Read-only CLI mode is not a security
boundary against access to other files. Use an isolated machine for blind tests.

```bash
for node in A B C; do
  folder=local_results/public1/$node
  images=$folder/public/assets/validation
  for run in 1 2; do
    python -m chain.infer "$node" "$images" "$folder/run$run"
  done
  python -m chain.compare "$images/labels.json" "$folder/run1" "$folder/run2"
done
```

Correct counts measure accuracy against the sensor. Agreement counts equal
answers between runs, including shared mistakes. The two calls do not
represent independent participants or controlled training seeds. Replaying
the same saved predictions should produce identical scores.

## Release status

The [v2 research chain](../../../chains/life-sciences/ego-pressure/) uses three new
evaluation participants. All three packages passed local structural checks.
See the [Docker replay summary](../../../chains/life-sciences/ego-pressure/calibration/SUMMARY.md)
for reference results and remaining review steps. The following section
documents the earlier single-participant pilot.

## Local replay on a fifth participant

On 2026-12-31 we used Codex CLI 0.163.0, Python 3.12.15 and the pinned
dataset revision above. We called `chatgpt-gpt-6.3-astra` at low reasoning
effort in two fresh sessions per image, with the same prompt and JPEG.
All 72 responses parsed. There were no recorded tool calls. The model
received no examples from the public train or validation split.

| Task | Correct, run 1 | Correct, run 2 | Same answer | Correct class 0 / class 1, by run |
| --- | ---: | ---: | ---: | --- |
| A | 7/12 | 7/12 | 12/12 | 1/6 and 6/6 both times |
| B | 5/12 | 3/12 | 6/12 | 2/6 and 3/6, then 1/6 and 2/6 |
| C | 5/12 | 5/12 | 6/12 | 2/6 and 3/6, then 3/6 and 2/6 |

An always-zero control scored 6/12 in each task. A predicted contact on
11 of 12 images each time. C changed half its answers despite identical
aggregate accuracy. Each task used one participant and a separate balanced
sample. Chance accuracy is 50%. This pilot cannot establish generalization
or a statistically reliable ordering by task difficulty.

Two separate local Python processes rescored the saved predictions per
task against the private sensor labels. All six run scores matched exactly.
Each evaluator rejected missing, duplicate, out-of-range and boolean answers.
The [aggregate record](replay.json) excludes images, IDs and raw responses.
No external reviewer or container isolation was involved.
