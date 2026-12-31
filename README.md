# RSI Atlas Agent：题包验收、独立解题与评估

**简体中文** | [English](README.en.md)

[RSI for Bio 生物力学预实验](experiments/ego_contact_force/)使用 EgoPressure 第一视角视频预测触板法向力。预实验独立运行，尚未纳入正式评测。

这个项目从第 9 步已经准备好的材料开始，整理原 Paper-chain-pipline 的第 10～15 步：**验收题包 → 冻结发布 → 独立解题 → 执行实验 → 形成评估结果**。

它不负责从论文开始重新选题，也不把构造时的试答当成正式参赛成绩。只拿到公开题包时可以解题；要得到正式成绩，还必须有评测方保管的私有真值、评测器、参考指标及可信冻结版本。

**v0.2.0 仅包含第 10～15 步：不包含第 1～9 步，也不包含出题生成代码。** 原仓库保持不变；本项目从其副本中提取下游运行能力，放在 `src/rsi_atlas/core/`，移除了完整原流水线和旧命令。只保留 6 份提示词（公共规则 + 5 个下游阶段）。详见 [范围确认与命令输入输出](docs/SCOPE.md)。

```mermaid
flowchart TD
    S9[第9步材料：公开题包 + 私有评测材料 + 构造证据] --> V[结构、种子、参考差距、镜像身份检查]
    V --> A[10 审查：泄露、充分性、方法来源、评分一致性]
    A --> P[11 独立隔离试答：公开训练与验证]
    P --> C[封存选定代码和训练产物]
    C --> H[隐藏预测两次 + 独立评测两次]
    H --> R[12 研究有效性评审 + 造题试答分]
    R --> F[13 冻结可信发布版本]
    A -->|不通过| X[保留原因和证据；新版本修订]
    R -->|不通过| X
    F --> Q[question-public.zip：仅公开材料]
    F --> E[evaluation-private.zip：评测方完整归档]
    Q --> N[14 新会话独立解题 / 外部提交]
    N --> T[submission.zip：代码、报告、证据、题目身份]
    T --> I[15 校验身份 + 重新训练]
    E --> I
    I --> J[两次预测与独立评测 + 重放核验]
    J --> K[方法有效性审查 + 24项证据评分]
    K --> O[score.json + 指标 + 绑定清单 + 日志]
```

## 先运行一个完整的小例子

需要 Python **3.11 或更高版本**。本机验证使用 Python 3.12。以下命令在项目根目录运行；macOS 若 `python3` 仍是 3.10，可使用已安装的 `python3.12`。

```bash
cd /Users/xiaojie/Documents/gradient/rsi-atlas-agent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m pip install --no-deps .
rsi-atlas doctor
rsi-atlas demo --out runs/demo-001
```

示例不需要 Docker、GPU、模型 API 或额外数据。它实际执行内置训练、两次预测、两次独立评测及两个负样例，输出两个种子的准确率 **75%** 和演示总分 **75**。其中证据分是固定的教学输入，不是科学审查。`synthetic=true`、`formal_model_score=null`、`release_eligible=false` 会写入结果，正式入口会拒绝把示例用于真实发布。

查看 `runs/demo-001/state.json`、`evaluation/demo_score.json` 和 `packages/`。一份本次实际运行结果也保存在 `validation/demo/`，便于不运行时先检查文件。完整示例数据和程序位于 `src/rsi_atlas/resources/demo/`。

## 正式使用前需要什么

| 角色 | 必须准备 | 入口与产物 |
|---|---|---|
| 题包维护者 | 第 9 步完整材料、参考实验与校准证据、评测器、隐藏真值、相同实验镜像、Linux 和模型 API | `accept` → 冻结 `release` |
| 只接收已冻结题包的维护者 | 可信完整 release | `verify-release`、`package` → 公开包和私有归档 |
| 自动答题方 | 公开包、允许的数据/起点检查点、Linux、实验镜像、Codex 镜像与模型 API | `solve` → 独立 `submission`，不产生隐藏成绩 |
| 外部模型或人工答题方 | 公开包、符合契约的代码和研究记录 | `bind-submission`、`pack-submission` → 绑定版本的提交包 |
| 评测方 | 冻结 release、独立提交、与参考一致的实验镜像、Linux、模型 API | `evaluate` → 重算指标、有效性审查、正式 `score.json` |

**正式模型流程要求 Linux 宿主机/虚拟机。** 原核心使用 `os.posix_fallocate` 预分配模型日志，macOS 不能直接执行 `accept/solve/evaluate`。macOS 支持本地演示、校验和打包；启动 Docker 后还可以运行合成 Docker 演示。GPU 正式任务需 Linux + NVIDIA 驱动 + 容器 GPU 支持，不能用 Mac 的 Metal GPU 替代 CUDA 环境。

当前整理保留原配置中的 `openai/gpt-6-astra` 固定模型标识和 Commonstack Responses 适配器。这是原代码约束，不代表该服务已在你的账户中可用。正式运行需要先核验提供方、额度和 CLI 参数兼容性。内置 Docker/CUDA 模板的状态见验证报告。

## 一条正式命令链

先按 [Docker 环境与运行手册](docs/DOCKER.md) 准备镜像、宿主机 Codex 和密钥环境变量。`work/stage9-task` 是按照 [输入数据契约](docs/DATA_CONTRACTS.md) 准备的真实任务，不能用演示材料改一个 `synthetic` 字段冒充。

```bash
rsi-atlas doctor --config examples/config.docker.cpu.json
rsi-atlas validate-task --path work/stage9-task
rsi-atlas accept --task work/stage9-task --config examples/config.docker.cpu.json --out runs/accept-001
# 以下 task-id 替换为 task.json 中实际的 task_id
rsi-atlas package --release runs/accept-001/releases/task-id --out deliverables/task-id-v1
# 解题方单独拿到 question-public.zip，解压到 work/public-task
rsi-atlas validate-public --path work/public-task
rsi-atlas solve --public work/public-task --config examples/config.docker.cpu.json --out runs/solve-001
rsi-atlas pack-submission --submission runs/solve-001/submission --out deliverables/submission-001.zip
# 评测方接收该提交，运行的是已验证的完整 release
rsi-atlas evaluate --release runs/accept-001/releases/task-id --submission runs/solve-001/submission --config examples/config.docker.cpu.json --out runs/eval-001
```

输出目录必须尚不存在，避免覆盖实验记录。`accept` 内部包含泄露审查、试答、试答评审、证据评分和冻结；`solve` 只有公开研究；`evaluate` 接收已有提交，重新训练后评估。若已有可信冻结 release，可从 `verify-release`/`package` 开始，不需要再次造题。

## 详细说明在哪里

| 文档 | 重点内容 |
|---|---|
| [范围确认](docs/SCOPE.md) | 明确不包含前九步；每个命令的任务、输入、输出 |
| [完整流程与每步输入输出](docs/WORKFLOW.md) | 第 10～15 步逐项例子、失败分支、角色与隔离边界 |
| [输入数据契约](docs/DATA_CONTRACTS.md) | 数据、源码、检查点、完整协议字段、参考指标、公开包与提交格式 |
| [Docker 环境与运行手册](docs/DOCKER.md) | 两类镜像、宿主机要求、构建、GPU、只读挂载、环境变量、预算、故障处理 |
| [评分与结果格式](docs/EVALUATION.md) | 60+10+30 规则、种子与重放、有效性门槛、结果 JSON 和失败含义 |
| [最终文件、题包与交付](docs/DELIVERABLES.md) | 各输出目录、压缩包内容、发给谁、提交材料清单、复核方式 |
| [迁移与边界](docs/MIGRATION.md) | 原代码对应关系、新增部分、提示词来源、未支持路径、可信来源限制 |
| [实际验证记录](VALIDATION.md) | 已执行测试、演示、安装验证，以及未完成的 Docker/API/GPU 实测 |

`schemas/` 提供机器可读 JSON Schema；`rsi-atlas schema protocol` 等命令会输出同一契约。`examples/templates/` 提供研究证据和数据说明模板。配置中也已移除选题与参考实现生成参数。

## 开发与来源校验

```bash
python scripts/run_tests.py
python scripts/verify_scope.py
python scripts/verify_upstream.py
# 仅在原仓库仍位于原路径时使用：
python scripts/verify_upstream.py --check-source
```

源码采用 `src/` 布局，安装时仅包含 `rsi_atlas`（含裁剪后的 core）、下游提示词和固定演示资源。唯一命令入口为 `rsi-atlas`；不再安装 `paperchain`，不携带旧流水线、旧提示词或原题目生成模板。原仓库未发现独立许可证文件，来源记录不构成额外的对外再分发授权。
