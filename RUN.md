# 运行说明

这一版补齐了之前缺的三样东西：Python 包 `src/`、`pyproject.toml`、以及运行所需的分数矩阵与扰动划分（见 Release 附件 `direction2_v2_run_inputs_2026-11-29.zip`）。

## 目录

```
递交_方向二_v2/
├── src/phenotype_modules_v0/           库代码（脚本 import 的就是它）
├── code/                               65–121 号脚本
├── docs/                               方法与结果文档
├── tables/                             结果表（含 module_table.csv）
├── pyproject.toml
└── data_chain/                         10 张整合表（在 Release 附件里）
```

## 安装

```powershell
# 建议独立虚拟环境，Python 3.11+
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

`pyproject.toml` 依赖：numpy、pandas、pyarrow、scipy、PyYAML、python-igraph、leidenalg、statsmodels。

## 数据放置

从 Release 下载三个附件，解压到项目根：

| 附件 | 解压后 | 内容 |
|---|---|---|
| `direction2_v2_run_inputs_*.zip` | `outputs/`、`data/chain/` | 分数矩阵（5 折）、扰动划分、基线模块、精修结果、共识输入、整合数据链 |
| `direction2_v0_lite_*.zip` | `v0_lite/` | 上游最小可用数据：异质图与转移矩阵（5 折）、表型/基因/PPI/GO、折划分、RWR alpha |

`--v0-root` 指向 `v0_lite/` 即可，不需要再找上游 `phenotype-network-v0` 项目。

如果已有完整上游项目，也可以把 `--v0-root` 指向它，两者等价。

## 复现主结果（三步）

主结果 A 级 73.6%（精修选点）与 46.2%（同口径基线）不是单跑一次精修就能得到的，需要三步。

```powershell

# 1. 生成候选并选点（读 outputs/lam_refine 下已有的各配置结果）
python code/85_pareto_r1.py --v0-root v0_lite --fold 0
#   产出 outputs/pareto_r1/members_fold0.parquet 与 selected_fold0.parquet
#   实测：z 中位 2.932、复现率均值 0.863、hub 中位 0.212、91 个疾病

# 2. 分级（100 次随机表型零模型，单折约 20–45 分钟）
python code/73_refined_grading.py --v0-root v0_lite --fold 0 --draws 100 `
  --members outputs/pareto_r1/members_fold0.parquet `
  --rep-source outputs/pareto_r1/selected_fold0.parquet `
  --tag r1

# 3. 基线对照（同口径）
python code/91_prep_base.py --fold 0
python code/73_refined_grading.py --v0-root v0_lite --fold 0 --draws 100 `
  --members outputs/pareto/base_members_fold0.parquet `
  --rep-source outputs/pareto/base_rep_fold0.parquet `
  --tag base
```

预期：`--tag r1` 的 A 级约 73.6%，`--tag base` 约 46.2%。

注意：单跑 `60_lam_refine.py` 得到的是某一组固定参数（λ=1、μ=1、默认规模约 35–40 个基因）的结果，A 级约 44%，不是 73.6%。73.6% 来自在 26 组候选里按「复现率≥0.7 且 hub≤0.5 取 z 最大」选点之后的模块。

## 关键参数

| 参数 | 值 | 位置 |
|---|---|---|
| 候选集 | top-200 | `60_lam_refine.py --topk` |
| 模块规模 | 25 | `--size` |
| 精修步数 | 10 | 脚本内 `STEPS` |
| 目标函数 | z + 1.0×共识频率 − 1.0×hub | `--lam`、`--mu` |
| 共识核心阈值 | 0.8 / 外围 0.6 | `discovery/baseline.py` |
| 零模型抽样 | 100 | `73 --draws` |
| A 级判据 | p≤0.01、rep≥0.7、hub≤0.5、GO≤0.05 | `grading` 模块 |

## 复现核对

跑完上面两步，fold 0 应得到约 91 个疾病、A 级比例 73.6%（精修）与 46.2%（同口径基线）。若数字差异超过 3 个百分点，先检查分数矩阵版本与折划分是否与 `data_chain/chain_manifest.json` 一致。


## 实测注意事项（2026-11-29 从发布件跑通后补）

以下三条是作者用「干净克隆 + Release 附件」实跑时遇到的，不是代码问题，但不写会浪费对方时间。

**一、不要放在 C:\Users\...\Temp 下运行。** 该目录下创建 `outputs/qc` 会报 `PermissionError [WinError 5]`。换到普通目录（例如 `D:\work\d2`）即可。

**二、`--draws` 决定 p 值的地板。** 100 次抽样地板是 0.0099，10 次是 0.0909。用 10 次做冒烟测试时 A 级必然为 0，这是抽样分辨率，不是流程坏了。要复现 73.6% 必须用 `--draws 100`，单折约 20 分钟。

**三、分级输出里会混入对照模块。**  `73_refined_grading.py` 除了给定成员，还会带上基线与共识做对照，因此行数多于 91。只要精修那一档时，按 `module_id` 过滤：

```python
import pandas as pd
d = pd.read_parquet("outputs/refined_grading/fold_0_repro/refined_graded.parquet")
d = d[d.module_id.astype(str).str.endswith(":lam1.0")]
```

冒烟测试实测输出（fold 0、runs=5）：基线 z 2.173、共识 1.650、精修 2.101，复现率 0.791 / 0.931 / 0.910。与 `--runs 20` 的主结果（2.173 / 1.650 / 2.101，0.793 / 0.924 / 0.898）一致，说明流程可复现。
