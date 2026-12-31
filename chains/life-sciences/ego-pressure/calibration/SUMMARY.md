# Local pilot v2 · December 31, 2026

Three new participants each supplied 12 examples per task, balanced by hand
and class. The reference and direct viewer received identical JPEGs within
a task. Each clip contains nine frames, and no visible frame is shared by
two clips in the same task. Different tasks can overlap. The dataset is public.
Reserve new participants before independent calibration.

## Held-out leaderboard

**Fingertip features + ExtraTrees** uses scikit-learn 1.10.0's
`sklearn.ensemble.ExtraTreesClassifier` (256 extremely randomized decision
trees) trained from scratch. There is no pretrained backbone. A fixed
image-processing pipeline converts nine RGB frames to 376 values. Of
these, 240 summarize fingertip appearance and contour changes, and 136
describe motion using Lucas–Kanade optical flow and fingertip displacement.
These visual cues approximate deformation. The only fitted component is
the classifier, which averages the trees' class probabilities.

We fit a separate binary classifier for each task and seed (11 and 29),
using 72 labeled clips per task from six participants. A predicts contact, B predicts a
recent force increase and C predicts a future increase. Sensor readings
supply the training labels only. The **EgoTac H4 + ExtraTrees** rows use
the same classifier settings with 45 features from frozen EgoTac weights.
The **constant zero** starter always returns 0.

All methods used the same test montages. Direct viewers received identical
task prompts. The supervised rows report individual training seeds.
Download the [complete leaderboard](leaderboard.csv). A, B and C show correct answers out of 36. The overall accuracy pools
the three tasks. Some clips overlap across tasks, so the 108 answers cannot
be treated as independent trials.

| Model | Effort or run | A | B | C | Overall |
| --- | --- | ---: | ---: | ---: | ---: |
| Fingertip features + ExtraTrees | 6 train / seed 11 | 29 | 31 | 26 | 86/108 (79.63%) |
| Fingertip features + ExtraTrees | 6 train / seed 29 | 28 | 31 | 25 | 84/108 (77.78%) |
| EgoTac H4 + ExtraTrees | 6 train / seed 11 | 21 | 22 | 20 | 63/108 (58.33%) |
| EgoTac H4 + ExtraTrees | 6 train / seed 29 | 24 | 22 | 18 | 64/108 (59.26%) |
| Constant zero | starter | 18 | 18 | 18 | 54/108 (50.00%) |
| GPT-6.3 Astra | low | 22 | 16 | 21 | 59/108 (54.63%) |
| GPT-6.3 Astra | xhigh | 22 | 14 | 16 | 52/108 (48.15%) |
| GPT-6.2 Astra | xhigh | 20 | 20 | 18 | 58/108 (53.70%) |
| DeepSeek V4.1 Flash 1214 | max | 19 | 20 | 18 | 57/108 (52.78%) |
| GLM-5.4 | max | 19 | 22 | 18 | 59/108 (54.63%) |
| Kimi K3.1 Pro | max | 18 | 20 | 18 | 56/108 (51.85%) |

### Supervised results

Each training participant contributed three clips per hand and class
per task. One separate participant provided 12 validation examples per
task. The three test participants provided 36 per task.

Seeds 11 and 29 set the classifier's `random_state`. The data split,
features and 256-tree configuration stay fixed. The random feature
subsets and candidate split thresholds can change between fits.
The averages below summarize two fits on the same test set.

| Features | A | B | C | Overall |
| --- | ---: | ---: | ---: | ---: |
| Fingertip | 79.17% | 86.11% | 70.83% | 78.70% |
| EgoTac H4 | 62.50% | 61.11% | 52.78% | 58.80% |

Training features came from a mix of resized RGB frames before JPEG
encoding and decoded montages. All evaluation inputs were decoded JPEGs.
Direct viewers saw no labeled examples.

The fingertip model scored
31/36 on B for each seed, but only 7/12 and 6/12 on validation. The test
set had already been scored in the pilot. This local follow-up cannot
establish generalization to fresh participants. See [six-person training results](training6.csv) for validation and test
counts by seed and participant. Each p1–p3 column is out of 12.

### EgoTac features

The alternative uses frozen [EgoTac H4 code](https://github.com/Mr-Zwkid/EgoTac/tree/87ba7059304bd581050315f3a9af3029710ed690)
and [weights](https://huggingface.co/wkzhang/EgoTac/tree/fd2a5b12ed64aef699046d56e235c8201914ea58).
Four-frame RGB windows end at frames 4, 6, 8 and 9. We pooled hand-vertex
force and contact outputs into 45 features for the classifier. This tests
transfer to binary pad measurements. It does not estimate calibrated pad
force in newtons. The follow-up used PyTorch 2.16.0 on MPS and scikit-learn
1.10.0 locally, outside the reference Docker replay.

### Direct visual comparison

Both GPT-6.3 Astra runs used ChatGPT. The other four runs used Ark.
On the same 108 questions, Astra answered seven fewer correctly at xhigh
than at low. Five of those seven came from forecasting. Each setting ran
once per example, so sampling variation could also explain the difference.

| Task | Wrong at low, correct at xhigh | Correct at low, wrong at xhigh | Same answer |
| --- | ---: | ---: | ---: |
| A | 1 | 1 | 34 |
| B | 7 | 9 | 20 |
| C | 7 | 12 | 17 |
| Total | 15 | 22 | 71 |

Effort names describe the requested CLI settings. Compute budgets may differ
across providers and models. Each direct viewer contributed one valid answer per montage for each
model and effort setting. Three GLM calls timed out without a saved answer and were retried.
The original responses later appeared in the session logs. We used those
original answers and excluded the retries. Using the replacement answers
on B would give 21/36 instead of 22/36.
Session logs were checked for the model, effort and tool calls.

On A, the four Ark models predicted contact on 34 to 36 of 36 images,
although only 18 showed measured contact. Kimi answered “contact” every
time and scored exactly 50%. Accuracy near chance can reflect a strong
response bias. With only three participants, these results offer limited
evidence about difficulty on new participants.

[Direct viewer counts](direct.csv) include the number of positive predictions
(contact on A, increasing force on B and C), correct answers per true class
(out of 18) and per participant (p1–p3, out of 12 each).
See the [replication instructions](../../../../experiments/ego_contact_force/chain/README.md#direct-visual-replication)
for model IDs and invocation examples.

## Protocol and scope

- The original direct viewer used Codex CLI 0.163.0, GPT-6.3 Astra Low, a fixed node
  prompt and one anonymized montage per call. It received no training data.
  All 108 Astra Low answers parsed. The comparison therefore also reflects access
  to supervision. It does not measure autonomous research performance.
- The [archived Docker job records](replay.json) document the earlier
  Stage 9 structural checks only. The six-participant classifiers above
  were evaluated locally outside that replay.
- All three local Stage 9 packages passed validate_task with the default
  threshold of 0.5 percentage points above the starter for both seeds.
  This is structural validation only. The zero starter is deliberately
  simple and is tied with the expected accuracy of random guessing.
- The shared local Linux arm64 image ID was
  `sha256:ccacb7a91c0d484029cfb5fb17948177f1b26dfbdd35a11f692c4d45a42cc02f`.
  Jobs used two CPUs, 2048 MiB, no GPU and no network. A separate public
  validation replay scored 6/12 on each node for each seed.
- [Official calibration](https://rsi-atlas.ai/contribute/) requires separate
  research sessions, reviewer checks and private evaluator handoff. The
  direct binary accuracies above are not the 100-point calibration scores.
