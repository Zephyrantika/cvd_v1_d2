"""为同口径对比准备基线的模块成员与复现率（每折一份）。

成员截断按传播分位降序取前 25，保证多次运行结果一致。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DIR / "src"))

from phenotype_modules_v0.config import resolve_paths  # noqa: E402
from phenotype_modules_v0.scores.provider import load_saved_scores  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v0-root", default=None)
    parser.add_argument("--fold", type=int, required=True)
    args = parser.parse_args()
    fold = args.fold
    out = DIR / "outputs/pareto"
    out.mkdir(parents=True, exist_ok=True)

    paths = resolve_paths(args.v0_root)
    matrix = load_saved_scores(DIR / f"outputs/scores/fold_{fold}/score_matrix.npz")
    percentiles = matrix.percentiles()
    position = {g: i for i, g in enumerate(matrix.gene_ids)}

    mods = pd.read_parquet(DIR / f"outputs/modules_doc/fold_{fold}/modules.parquet")
    mem = pd.read_parquet(DIR / f"outputs/modules_doc/fold_{fold}/members.parquet")
    mem["gene_id"] = mem["gene_id"].astype(str)
    largest = mods.sort_values("size", ascending=False).groupby("disease_id").first()["module_id"].to_dict()
    msets = mem.groupby("module_id")["gene_id"].apply(set).to_dict()

    rows = []
    for disease, module_id in largest.items():
        genes = list(msets.get(module_id, set()))
        if disease in matrix.disease_ids:
            di = matrix.disease_index(disease)
            genes.sort(key=lambda g: (-percentiles[di, position[g]] if g in position else 1.0, g))
        else:
            genes.sort()
        for gene in genes[:25]:
            rows.append({"module_id": f"{disease}:base", "disease_id": disease, "gene_id": gene})
    pd.DataFrame(rows).to_parquet(out / f"base_members_fold{fold}.parquet", index=False)

    lam = pd.read_parquet(DIR / f"outputs/lam_refine/fold_{fold}_lam1.0_mu1.0/lam_refine.parquet")
    base = lam[lam.variant == "baseline"][["disease_id", "replication"]]
    base.to_parquet(out / f"base_rep_fold{fold}.parquet", index=False)
    print(f"fold {fold}: {len(base)} diseases, {len(rows)} member rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
