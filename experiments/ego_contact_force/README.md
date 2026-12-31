# RSI for Bio 生物力学预实验

仅凭第一视角视频，能否预测手指按压触板时的法向力？我们用 EgoPressure 的头戴相机画面估计当前受力，并预测约 100 毫秒后的受力。触板传感器记录整块板上的法向合力，因此多人或多指同时按压时，无法从这个标签分出单根手指的贡献。

实验比较了五种方法，重点考察按时间顺序输入历史帧能否降低持续接触期间的平均绝对误差。详见[研究设计](protocol.md)。本实验独立运行，尚未完成 RSI-Atlas 正式校准。

## 九帧看图实验

[三阶段题包和复测说明](chain/README.md)介绍了如何用连续九帧画面判断接触、识别最近 100 毫秒的受力变化，并预测随后 100 毫秒的变化。Astra Low 直接看拼图作答。下面的命令用于单独运行回归基线。

## 快速运行

参考环境为 Python 3.12。在线下载需要能访问 Hugging Face，遵循 [数据使用条件](https://huggingface.co/datasets/eth-siplab/EgoPressure)。数据为 CC BY-NC-SA 4.0，按非商业研究用途开展。脚本不请求 MANO 注释。仓库不包含实验数据。

```bash
git clone --single-branch --branch jinli https://github.com/shirou10086/rsi-atlas-agent.git
cd rsi-atlas-agent/experiments/ego_contact_force
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_pilot
```

**第一步，核对一个人。** 仅下载头戴 RGB 和原始传感器分片，6 段视频共 12 个 Parquet 文件。首次下载记录数据集提交版本到 local_data/pilot_revision.txt。重复下载沿用同一提交，其他机器可用 --revision 指定同一版本。

```bash
python pilot.py fetch --preset smoke
python pilot.py run --preset smoke
```

先看 local_results/smoke_dev/audit.csv。检查 usable 数量、各序列的 max_N、悬停段 active 是否异乎寻常、同一人的 high 和 low 是否符合操作预期。异常时回查原始网格和对齐，避免按文件名替代真实力。若已有官方本地目录，跳过 fetch 并传 --root /path/to/egopressure_data，路径下应有 data/p_001/… 。

**第二步，跑一次端到端检查。** 取 4 人，前三人训练，第四人验证。仅检查可行性。

```bash
python pilot.py fetch --preset mini
python pilot.py run --preset mini
```

默认命令估计当前帧的力。要预测 3 帧后的力，可以在同一批数据上运行下面的命令。脚本会把结果单独写入 `local_results/mini_dev_h3`，并在摘要中记录 `horizon_frames`。

```bash
python pilot.py run --preset mini --horizon 3
```

**第三步，扩到 21 人。** 完整食指子集请求 126 段的 252 个分片。先看一个人下载的实际大小再安排磁盘空间。训练和验证与 mini 的角色划分不同，测试人员从未出现在 mini 中。

```bash
python pilot.py fetch --preset full
python pilot.py run --preset full --split dev
```

只在验证集调整超参数。下面展示接触阈值的敏感性检查。正式测试前记录数据提交版本、代码和最终参数，预先决定如何处理异常。

```bash
python pilot.py run --preset full --split dev --contact 0.1 --out local_results/dev_01
python pilot.py run --preset full --split dev --contact 0.5 --out local_results/dev_05
python pilot.py run --preset full --split dev --seed 2026 --out local_results/dev_shuffle_2026
python pilot.py run --preset full --split test
```

脚本不会覆盖已有结果。重复运行时用 --out 指定新目录。与默认值不同的参数需在最终测试命令中显式传入。开发流程中请勿将 local_data、local_results、缓存或下载凭证加入公开仓库。

## AutoDL 数据目录

在已安装 Isaac Sim 的机器上，可以用独立的 Python 3.12 虚拟环境运行上述命令。进入本实验目录并激活虚拟环境后，执行以下命令即可将原始分片、下载缓存和实验结果保存在项目代码之外。这里用数据集提交号固定下载版本。

```bash
work=/root/autodl-tmp/rsi-forbio/jinli
mkdir -p "$work/egopressure" "$work/runs" "$work/isaacsim"
export HF_HOME="$work/hf"
python pilot.py fetch --root "$work/egopressure" --preset smoke --revision cea37de99be44078f0e4b9796fd6f614d9110dc2
python pilot.py run --root "$work/egopressure" --preset smoke --out "$work/runs/smoke"
```

`isaacsim/` 留给仿真数据。真实视频实验只读取 `egopressure/`，无需启动仿真器。

## 结果怎么读

| 文件 | 内容 |
|---|---|
| audit.csv | 每段的 RGB 数、传感器行数、有效对齐数、有效窗口数、接触帧数和最大力 |
| summary.json | 运行参数、提交版本、各模型按受试者等权的平均分与支持人数 |
| subjects.csv | 每人每模型的分数和有效样本数，优先查看有多少人受益 |
| diagnostics.csv | 每个人、每只手、每种操作的绝对误差和计数，供本地排错 |
| pairs.csv | 同人同手两个按压序列的实测中位数高低与预测结果，无合格配对则不生成 |

smoke 只生成审计表和摘要。主指标为 sustained_mae_N，越小越好。方向平衡准确率 direction_bal_acc 越高越好。先核对 counts 和 subjects_with_support，缺乏有效数据的分数记空，不能补成零。对于稀疏的持续接触阶段，优先披露样本不足。

## 代码范围

- pilot.py 使用头戴相机 d 的 JPEG 和 pressure.parquet 的 force 字段。按 frame 连接，用连续帧构建历史。训练阶段只读训练角色的标签用于拟合。运行在本机同一进程中，未实现安全隔离。
- test_pilot.py 只在临时目录生成合成的 RGB 与传感器网格，验证单位换算、错序、缺失、断帧、时间方向、受试者切分和计分。合成样本数值不能用作研究结果。
- 研究正式发布前须将数据准备、模型工作区和独立评测隔离。原始文件名会泄露轻重条件，公开数据也可能被检索。请按 [RSI-Atlas 贡献页](https://rsi-atlas.ai/contribute/) 与领域评审确认保密测试协议、授权与交接方式。
