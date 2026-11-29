"""G3 修正版：用独立的一半零模型抽样做参考，另一半做被检对象。

原 101 号脚本把同一批零模型的 z 转成秩再检验均匀性，属于自指，KS 必然通过。
这里把 100 次抽样对半切开：前 50 次估计零分布，后 50 次的模块用前 50 次算 p，
再检验这批 p 是否均匀、以及假阳性率是否接近名义水平。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import kstest, mannwhitneyu

DIR = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()

    table = pd.read_parquet(DIR / f"outputs/g3/fold_{args.fold}/null_modules.parquet")
    table["disease_id"] = table["disease_id"].astype(str)
    table["draw"] = table.groupby("disease_id").cumcount()
    reference = table[table["draw"] < 50]
    evaluation = table[table["draw"] >= 50]

    ref_dist = reference.groupby("disease_id")["z"].apply(lambda s: s.to_numpy())
    rows = []
    for row in evaluation.itertuples(index=False):
        dist = ref_dist.get(row.disease_id)
        if dist is None or len(dist) < 10:
            continue
        p = (1 + int((dist >= row.z).sum())) / (len(dist) + 1)
        rows.append({"disease_id": row.disease_id, "z": row.z, "p": p})

    graded = pd.read_parquet(DIR / f"outputs/refined_grading/fold_{args.fold}_r1/refined_graded.parquet")
    graded["disease_id"] = graded["disease_id"].astype(str)
    real_z = graded.merge(reference.groupby("disease_id")["z"].mean().rename("ref_mean"),
                          on="disease_id", how="left")

    result = pd.DataFrame(rows)
    ks = kstest(result["p"], "uniform")
    payload = {"fold": args.fold,
               "null_modules": int(len(result)),
               "ks_stat": round(float(ks.statistic), 4), "ks_p": float(ks.pvalue),
               "fpr_001": round(float((result.p <= 0.01).mean()), 4),
               "fpr_005": round(float((result.p <= 0.05).mean()), 4),
               "note": "p 由独立参考半批计算，非自指"}
    out = DIR / f"outputs/g3_fixed/fold_{args.fold}"
    out.mkdir(parents=True, exist_ok=True)
    result.to_parquet(out / "null_p.parquet", index=False)
    (out / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
