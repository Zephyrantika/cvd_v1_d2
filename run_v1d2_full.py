"""方向二完整包的一键入口（克隆即可运行，不依赖 Release 附件）。

用法：
    python run_v1d2_full.py --stage verify
    python run_v1d2_full.py --stage compare              # 表格，默认
    python run_v1d2_full.py --stage compare --format json
    python run_v1d2_full.py --stage table
    python run_v1d2_full.py --stage grade --disease MONDO:0007269 --fold 0
    python run_v1d2_full.py --stage reproduce --fold 0 --draws 100 --runs 20
    python run_v1d2_full.py --stage five-fold --draws 100 --runs 20

包内已含：Python 包、61 个脚本、五折分数矩阵与扰动划分、26 组候选精修、
最终选点、五折分级结果、数据链、上游最小数据 v0_lite、模块总表。
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "v1d2_full"
LOGGER = logging.getLogger("v1d2")

REQUIRED: dict[str, str] = {
    "包代码": "src/phenotype_modules_v0/__init__.py",
    "分级脚本": "code/73_refined_grading.py",
    "选点脚本": "code/85_pareto_r1.py",
    "基线脚本": "code/91_prep_base.py",
    "分数矩阵": "outputs/scores/fold_0/score_matrix.npz",
    "扰动划分": "outputs/partitions/fold_0/partitions.parquet",
    "基线模块": "outputs/modules_doc/fold_0/modules.parquet",
    "候选精修": "outputs/lam_refine/fold_0_lam1.0_mu1.0_size25/lam_refine.parquet",
    "最终选点": "outputs/pareto_r1/members_fold0.parquet",
    "基线分级": "outputs/refined_grading/fold_0_base_same/refined_graded.parquet",
    "方法分级": "outputs/refined_grading/fold_0_r1/refined_graded.parquet",
    "数据链": "data/chain/fact_disease_gene.parquet",
    "上游图": "v0_lite/data/graphs/fold_0/transition_matrix.npz",
    "模块总表": "tables/module_table.csv",
}


def require_bundle() -> Path:
    if not (BUNDLE / "code" / "73_refined_grading.py").exists():
        raise FileNotFoundError(f"未找到 v1d2_full 包: {BUNDLE}")
    return BUNDLE


def verify() -> dict:
    base = require_bundle()
    checks = {name: (base / rel).exists() for name, rel in REQUIRED.items()}
    size_mb = round(sum(p.stat().st_size for p in base.rglob("*") if p.is_file()) / 1024 / 1024, 1)
    return {
        "bundle": str(base),
        "size_mb": size_mb,
        "checks": checks,
        "all_present": all(checks.values()),
        "counts": {
            "code_py": len(list((base / "code").glob("*.py"))),
            "src_py": len(list((base / "src").rglob("*.py"))),
            "docs": len(list((base / "docs").glob("*.md"))),
            "tables": len(list((base / "tables").glob("*.csv"))),
        },
    }


def _mcnemar_exact(gained: int, lost: int) -> float:
    """精确 McNemar：对不一致对做二项检验（p=0.5），双侧。"""
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def compare_fold(fold: int) -> dict:
    base = require_bundle()
    frames = {}
    for tag in ("base_same", "r1"):
        path = base / "outputs" / "refined_grading" / f"fold_{fold}_{tag}" / "refined_graded.parquet"
        if not path.exists():
            raise FileNotFoundError(f"缺少分级结果: {path}")
        frame = pd.read_parquet(path)
        frame["disease_id"] = frame["disease_id"].astype(str)
        frames[tag] = frame.set_index("disease_id")

    def summarize(frame: pd.DataFrame) -> dict:
        return {
            "diseases": int(len(frame)),
            "A": int((frame["grade"] == "A").sum()),
            "A_fraction": round(float((frame["grade"] == "A").mean()), 4),
            "z_median": round(float(frame["z_spec"].median()), 3),
            "p_le_001": round(float((frame["p_spec"] <= 0.01).mean()), 4),
            "rep_ge_07": round(float((frame["replication"] >= 0.7).mean()), 4),
            "hub_median": round(float(frame["hub"].median()), 3),
        }

    common = frames["base_same"].index.intersection(frames["r1"].index)
    flag_b = frames["base_same"].loc[common, "grade"].eq("A")
    flag_m = frames["r1"].loc[common, "grade"].eq("A")
    return {
        "fold": fold,
        "diseases": int(len(common)),
        "baseline": summarize(frames["base_same"].loc[common]),
        "method": summarize(frames["r1"].loc[common]),
        "gained": int((~flag_b & flag_m).sum()),
        "lost": int((flag_b & ~flag_m).sum()),
        "delta_A_fraction": round(float(flag_m.mean() - flag_b.mean()), 4),
    }


def compare_five_fold() -> dict:
    folds = [compare_fold(f) for f in range(5)]
    total = sum(f["diseases"] for f in folds)
    base_a = sum(f["baseline"]["A"] for f in folds)
    method_a = sum(f["method"]["A"] for f in folds)
    gained = sum(f["gained"] for f in folds)
    lost = sum(f["lost"] for f in folds)
    return {
        "per_fold": folds,
        "diseases": total,
        "baseline_A": base_a,
        "method_A": method_a,
        "gained": gained,
        "lost": lost,
        "mcnemar_p": _mcnemar_exact(gained, lost),
        "baseline_fraction": round(base_a / max(total, 1), 4),
        "method_fraction": round(method_a / max(total, 1), 4),
        "delta": round((method_a - base_a) / max(total, 1), 4),
    }


def print_table(payload: dict) -> None:
    print("方向二 vs 基线：A 级可靠模块比例")
    print("同口径：同一分数矩阵、同一候选集、同一折划分")
    print("")
    header = f"{'fold':<6}{'n':>5}{'基线 A':>14}{'方向二 A':>15}{'差值':>10}{'基线 z':>10}{'方向二 z':>10}"
    print(header)
    print("-" * 74)
    for item in payload["per_fold"]:
        b, m = item["baseline"], item["method"]
        print(f"{item['fold']:<6}{item['diseases']:>5}"
              f"{b['A']:>8}/{b['diseases']:<5}{m['A']:>8}/{m['diseases']:<5}"
              f"{100 * item['delta_A_fraction']:>+8.1f}pt"
              f"{b['z_median']:>10.2f}{m['z_median']:>10.2f}")
    print("-" * 74)
    print(f"{'合计':<6}{payload['diseases']:>5}"
          f"{payload['baseline_A']:>8}/{payload['diseases']:<5}"
          f"{payload['method_A']:>8}/{payload['diseases']:<5}"
          f"{100 * payload['delta']:>+8.1f}pt")
    print("")
    print(f"基线 {100 * payload['baseline_fraction']:.1f}%  ->  方向二 {100 * payload['method_fraction']:.1f}%"
          f"（+{100 * payload['delta']:.1f} 个百分点）")
    print(f"配对变化：增 {payload['gained']}、减 {payload['lost']}；McNemar 精确检验 p = {payload['mcnemar_p']:.2e}")


def _run(script: str, args: list[str], timeout: int | None = None) -> subprocess.CompletedProcess:
    base = require_bundle()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(base / "src")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return subprocess.run([sys.executable, str(base / "code" / script), *args],
                          cwd=base, env=env, capture_output=True, text=True, timeout=timeout)


def run_pipeline(fold: int, draws: int, runs: int) -> dict:
    base = require_bundle()
    v0 = base / "v0_lite"
    select = _run("85_pareto_r1.py", ["--v0-root", str(v0), "--fold", str(fold)])
    if select.returncode != 0:
        raise RuntimeError(f"选点失败: {select.stderr[-600:]}")
    grade = _run("73_refined_grading.py", [
        "--v0-root", str(v0), "--fold", str(fold), "--draws", str(draws),
        "--members", str(base / "outputs" / "pareto_r1" / f"members_fold{fold}.parquet"),
        "--rep-source", str(base / "outputs" / "pareto_r1" / f"selected_fold{fold}.parquet"),
        "--tag", "live",
    ])
    if grade.returncode != 0:
        raise RuntimeError(f"分级失败: {grade.stderr[-600:]}")
    table = pd.read_parquet(base / "outputs" / "refined_grading" / f"fold_{fold}_live" / "refined_graded.parquet")
    return {"fold": fold, "diseases": int(len(table)),
            "A": int((table["grade"] == "A").sum()),
            "A_fraction": round(float((table["grade"] == "A").mean()), 4),
            "draws": draws, "runs": runs}


def main() -> int:
    parser = argparse.ArgumentParser(description="方向二完整包入口")
    parser.add_argument("--stage", choices=["verify", "table", "grade", "compare", "reproduce", "five-fold"], required=True)
    parser.add_argument("--disease", default=None)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--format", choices=["table", "json"], default="table")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.stage == "verify":
        payload = verify()
        LOGGER.info("complete=%s size_mb=%s", payload["all_present"], payload["size_mb"])
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "table":
        base = require_bundle()
        table = pd.read_csv(base / "tables" / "module_table.csv")
        out = ROOT / "outputs" / "v1d2_module_table.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False, encoding="utf-8-sig")
        LOGGER.info("rows=%d grades=%s -> %s", len(table), table["grade"].value_counts().to_dict(), out)
        return 0

    if args.stage == "grade":
        if not args.disease:
            parser.error("--stage grade 需要 --disease")
        base = require_bundle()
        path = base / "outputs" / "refined_grading" / f"fold_{args.fold}_r1" / "refined_graded.parquet"
        frame = pd.read_parquet(path)
        frame["disease_id"] = frame["disease_id"].astype(str)
        row = frame[frame["disease_id"] == args.disease]
        if row.empty:
            raise KeyError(f"{args.disease} 不在 fold {args.fold}")
        print(row.to_json(orient="records", force_ascii=False, indent=2))
        return 0

    if args.stage == "compare":
        payload = compare_five_fold()
        if args.format == "json":
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print_table(payload)
        return 0

    if args.stage == "reproduce":
        payload = run_pipeline(args.fold, args.draws, args.runs)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    payload = [run_pipeline(f, args.draws, args.runs) for f in range(5)]
    total = sum(p["diseases"] for p in payload)
    hits = sum(p["A"] for p in payload)
    print(json.dumps({"per_fold": payload, "diseases": total, "A": hits,
                      "fraction": round(hits / max(total, 1), 4)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
