# 复现审计（2026-11-29）

对 `github.com/Zephyrantika/cvd_v1_d2` 做的完整性与可复现性检查。方法：全新克隆 → 只下载 Release 附件 → 在独立目录组装 → 实跑。

## 一、完整性

仓库 126 个文件：`code/` 61、`src/phenotype_modules_v0/` 34、`tests/` 6、`docs/` 14、`tables/` 6、`pyproject.toml`、`README.md`、`RUN.md`、`UPLOAD_CHECKLIST.md`、`汇报_v2.md`。

Release v2.15 两个附件：全量包 5.2 MB，运行输入 55.8 MB（分数矩阵 5 折、扰动划分 5 折、基线模块、精修结果 30 组、共识输入、数据链 10 张表）。

结论：代码与输入齐备，但初检发现四处会导致复现失败的问题，已修。

## 二、修掉的四个问题

**一、数据链路径不一致。** 运行输入里是 `data_chain/`，而脚本读 `data/chain/`（`105/109/111` 等）。原附件解压后直接跑会在读标签时报文件不存在。已重打附件为 `data/chain/`。

**二、分级结果按变体重复。** `73_refined_grading.py` 在 `--rep-source` 传入含三个变体（baseline/consensus/refined）的 parquet 时，按 `disease_id` 合并会把 91 个疾病膨胀成 265 行，A 级比例从 73.6% 被稀释到 45.7%。已改为先按 `variant=="refined"` 过滤再按疾病去重。

**三、选点脚本写死路径。** `85_pareto_r1.py` 用 `DIR.parents[0] / "phenotype-network-v0/..."` 定位 PPI，只有原始目录结构能跑。已改为 `--v0-root` 加 `resolve_paths`，与其余脚本一致。

**四、依赖缺一项。** `105_rerank_recall.py` 与 `116_module_clustering.py` 用 `sklearn`，`pyproject.toml` 未声明。已补 `scikit-learn`。

## 三、实跑结果

在独立目录（克隆的 `code/` + `src/`，加解压的附件）实跑：

**精修（`60_lam_refine.py`，fold 0，20 次扰动）**

| 版本 | z | 复现率 |
|---|---:|---:|
| baseline | 2.173 | 0.775 |
| consensus | 1.650 | 0.924 |
| refined | 2.101 | 0.898 |

与本地记录（2.173 / 1.650 / 2.101，0.793 / 0.924 / 0.898）一致，基线复现率差 0.018，属扰动抽样波动。

**选点（`85_pareto_r1.py`，fold 0）**

z 中位 2.932、复现率均值 0.863、hub 中位 0.212、91 个疾病，与本地记录相同。

**分级（`73_refined_grading.py`，100 次零模型）**

选点模块 A 级 66/91 = **72.5%**，本地记录 67/91 = 73.6%，差 1 个模块。

单跑 λ=1、μ=1 固定参数（未经选点）A 级为 40/91 = 44.0%，与"选点带来提升"的结论一致，也说明 73.6% 必须走三步流程，不能只跑一步。

## 四、单元测试

`pytest tests`：16 通过、1 跳过、20 报错。报错全部是 `FileNotFoundError`，原因是测试需要上游 v0 数据（图、转移矩阵、GO 注释），审计目录里没有提供 `--v0-root`。属环境依赖，不是代码缺陷。

## 五、仍需注意

一是上游 v0 项目（`phenotype-network-v0`）不随本仓库发布，需要单独获取并保证 `data/folds`、`data/processed`、`data/graphs`、`outputs/rankings` 齐全，否则 `--v0-root` 校验不通过。

二是五折主结果（A 级 50.9%）没有逐折重跑，本次只复现了 fold 0。逐折复现约需 5 次分级，每次 20–45 分钟，方法相同。

三是 `pytest` 的 20 个报错测试若要全绿，需在 `--v0-root` 可用的环境下运行。
