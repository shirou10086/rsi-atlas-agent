# Contact and loading direction from egocentric video

Can a short first-person view distinguish contact from a change in normal
force, and does the visible change predict what happens 100 ms later?

A tests contact on a flat pressure pad. B removes the contact/no-contact
shortcut by restricting the target to sustained loading and asking for the
sign of a measured change. C moves the endpoint three frames past the input
cutoff. All tasks use a single 3 × 3 montage and binary accuracy in percent.
The scientific motivation comes from [EgoPressure](https://arxiv.org/abs/2409.02224).
The three tasks are new experimental questions on one dataset.

## Build the public workspaces

From the repository root, use Python 3.12 and a fresh environment. The data
remain subject to [EgoPressure's CC BY-NC-SA 4.0 terms](https://huggingface.co/datasets/eth-siplab/EgoPressure).
This downloads 24 Parquet shards for four development participants.
The commands require a fresh destination for each build.

```bash
cd experiments/ego_contact_force
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt 'jsonschema>=4.18,<5'
export PYTHONPATH=.:../../src
dir=../../chains/life-sciences/ego-pressure
python pilot.py fetch --preset mini --revision cea37de99be44078f0e4b9796fd6f614d9110dc2
python -m chain.prepare local_results/dev2
python "$dir/prepare.py" local_results/dev2 local_results/workspaces
python -m unittest -v chain.test_chain
```

The output includes node_a, node_b and node_c. Give each solver only its
own workspace, following allowlist.json. The source checkout, experiment
history, calibration summaries and private evaluation files are outside
the solver mount. Each node includes a task brief, prompt, submission
contract, public protocol, 36 training images, 12 validation images,
a starter and a proposed 35/30/35 research rubric. The v0.2.0 runner's
built-in scoring remains unchanged. The proposal is for domain review.

## Rebuild the shared image

The tested platform was Linux arm64. The lock includes transitive dependencies.
Use a fresh wheels directory. Compare wheel hashes before the offline build.
A rebuild may have a different local image ID. Use the same image ID for all jobs
in any one replay. The original image was built locally and has no public registry tag.

```bash
cd "$dir/image"
python -m pip download --only-binary=:all: --platform manylinux_2_27_aarch64 \
  --platform manylinux2014_aarch64 --python-version 312 --implementation cp \
  --abi cp312 --abi abi3 --abi none --no-deps -r requirements.txt -d wheels
shasum -a 256 -c wheels.sha256
docker build --platform linux/arm64 --network none -t rsibio:offline .
docker image inspect rsibio:offline --format '{{.Id}}'
cd -
```

## Replay the starter on public validation images

From the experiment directory with the same environment, run the following
command. It uses the repository DockerRunner with networking disabled.
The prediction job receives only the starter, its trained output and
unlabeled JPEG copies. The host compares answers with public validation
labels. Each run should score 6/12 for both seeds on all three tasks.

```bash
python "$dir/replay.py" local_results/workspaces rsibio:offline local_results/starter-replay
```

See [the local results](calibration/SUMMARY.md) for the separate held-out
experiment and [the contribution record](contribution_record.md) for disclosure.
Formal calibration and scientific acceptance are pending.
