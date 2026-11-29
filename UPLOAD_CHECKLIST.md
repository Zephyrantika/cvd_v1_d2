# 上传清单（全量交付标准）

以后每次上传仓库，按这张表逐项核对。缺任何一项都不算交付。

## 一、代码

| 项 | 路径 | 检查方式 |
|---|---|---|
| Python 包 | `src/phenotype_modules_v0/` | `pip install -e .` 后 `import phenotype_modules_v0` 成功 |
| 依赖声明 | `pyproject.toml` | 含 build-system、dependencies、packages 指向 `src/...` |
| 全部脚本 | `code/` | 与本地 `scripts/` 数量一致 |
| 单元测试 | `tests/` | `pytest tests -q` 可跑 |

## 二、运行输入

| 项 | 路径 | 体量 |
|---|---|---|
| 分数矩阵 | `outputs/scores/fold_0..4/score_matrix.npz` | 约 44 MB |
| 扰动划分 | `outputs/partitions/fold_0..4/partitions.parquet` | 约 6 MB |
| 基线模块 | `outputs/modules_doc/` | 约 1 MB |
| 精修结果 | `outputs/lam_refine/` | 约 1 MB |
| 共识输入 | `outputs/consensus/` | 约 0.3 MB |
| 数据链 | `data_chain/`（10 张 parquet） | 约 5.7 MB |

大文件走 Release 附件，但必须与代码版本号一致，且在 README 与 RUN.md 里写明附件名。

## 三、文档

| 项 | 路径 |
|---|---|
| 总描述 | `docs/DIRECTION2_OVERVIEW.md` |
| 五折总结 | `docs/FIVE_FOLD_SUMMARY.md` |
| 融合接口 | `docs/INTEGRATION_SPEC.md` |
| 对接答复 | `docs/INTEGRATION_RESPONSE.md` |
| 数据来源 | `docs/DATA_SOURCES.md` |
| 实验日志 | `docs/EXPERIMENT_LOG.md` |
| 运行说明 | `RUN.md` |
| 论文框架 | `docs/PAPER_PLAN.md` |

## 四、结果表

`tables/` 下至少含：五折 A 级对比、主指标、稳健性、外部证据、标签来源、模块总表（`module_table.csv`）。

## 五、上传后验证（必做）

1. 克隆到临时目录：`git clone --depth 1 <repo> /tmp/check`
2. 安装：`pip install -e .`（或 `--no-deps` 验证打包结构）
3. 导入：`python -c "import phenotype_modules_v0; print('ok')"`
4. 冒烟：用 `outputs/` 里的分数矩阵跑一次 `60_lam_refine.py --fold 0 --runs 5`，能出结果即通过
5. 若任一步失败，回滚该次发布，修好后重新发版本，不覆盖旧版本号

## 六、版本纪律

小改动升小版本（v2.13→v2.14），补齐运行所需文件升小版本，改变结果口径升中版本。

每次发布同时更新 `README.md` 的更新记录，写清楚这一版加了什么、修了什么、有没有作废的旧结论。
