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

从 Release 下载 `direction2_v2_run_inputs.zip`，解压后把 `outputs/` 合并进项目根，得到：

```
outputs/scores/fold_0..4/score_matrix.npz      分数矩阵（约 44 MB）
outputs/partitions/fold_0..4/partitions.parquet 100 次扰动划分
outputs/modules_doc/fold_0..4/                 基线模块
outputs/lam_refine/                            精修结果（各配置）
outputs/consensus/                             共识输入
data/chain/                                    10 张整合表
```

上游异质图（`data/graphs/fold_*/`）来自主项目 `phenotype-network-v0`，按 `docs/DATA_SOURCES.md` 自行构建；本方向不重新生成图，只读它的转移矩阵与节点表。

## 跑一遍最小流程

```powershell
# 1. 精修（λ=1、μ=1、25 基因、20 次扰动）
python code/60_lam_refine.py --v0-root <主项目路径> --fold 0 --lam 1.0 --mu 1.0 --size 25 --runs 20

# 2. 单模块分级（100 次随机表型零模型）
python code/73_refined_grading.py --v0-root <主项目路径> --fold 0 --draws 100 `
  --members outputs/lam_refine/fold_0_lam1.0_mu1.0_size25/lam_refine_members.parquet `
  --tag demo --rep-source outputs/lam_refine/fold_0_lam1.0_mu1.0_size25/lam_refine.parquet
```

输出的 `refined_graded.parquet` 每行一个疾病，含 `z_spec`、`p_spec`、`replication`、`hub`、`go_fdr`、`grade`。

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
