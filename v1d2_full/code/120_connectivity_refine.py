"""连通性保持的精修（高效版）：保持诱导子图连通的前提下做成员交换。

对比三档：截断基线（25）、原精修（已产出）、连通约束精修（本脚本）。
指标：命中已知基因、宏召回、密度、完全连通模块数、z。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phenotype_modules_v0.config import resolve_paths  # noqa: E402
from phenotype_modules_v0.scores.provider import load_saved_scores  # noqa: E402

BACKDROP = 20
SIZE = 25
CURATED = {"original", "clinvar", "clingen", "disgenet"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v0-root", default=None)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--neighbours", type=int, default=40)
    args = parser.parse_args()

    paths = resolve_paths(args.v0_root)
    out = paths.out("connectivity_refine", f"fold_{args.fold}")
    out.mkdir(parents=True, exist_ok=True)

    matrix = load_saved_scores(paths.out("scores", f"fold_{args.fold}", "score_matrix.npz"))
    percentiles = matrix.percentiles()
    position = {g: i for i, g in enumerate(matrix.gene_ids)}
    disease_index = {d: i for i, d in enumerate(matrix.disease_ids)}

    ppi = pd.read_parquet(paths.v0("data/processed/string_gene_edges_700.parquet"),
                          columns=["gene_a", "gene_b", "weight"])
    adj: dict[str, set[str]] = {}
    degree: dict[str, float] = {}
    for a, b, w in zip(ppi["gene_a"].astype(str), ppi["gene_b"].astype(str), ppi["weight"].astype(float)):
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
        degree[a] = degree.get(a, 0.0) + w
        degree[b] = degree.get(b, 0.0) + w

    phenotypes = pd.read_parquet(paths.v0("data/processed/cardiovascular_disease_phenotypes.parquet"),
                                 columns=["disease_id", "hpo_id"])
    phenotypes["disease_id"] = phenotypes["disease_id"].astype(str)
    phenotypes["hpo_id"] = phenotypes["hpo_id"].astype(str)
    terms_of = phenotypes.groupby("disease_id")["hpo_id"].apply(set).to_dict()
    ic = pd.read_parquet(paths.v0(f"data/folds/fold_{args.fold}/train_hpo_ic.parquet"))
    ic_lookup = dict(zip(ic["hpo_id"].astype(str), ic["ic"].astype(float)))
    fam = pd.read_parquet(paths.v0("data/folds/disease_fold_assignments.parquet"),
                          columns=["disease_id", "disease_family_id"])
    family = dict(zip(fam["disease_id"].astype(str), fam["disease_family_id"].astype(str)))

    labels = pd.read_parquet(Path(__file__).resolve().parents[1] / "data/chain/fact_disease_gene.parquet")
    labels["disease_id"] = labels["disease_id"].astype(str)
    labels["gene_id"] = labels["gene_id"].astype(str)
    labels = labels[labels["source"].isin(CURATED)].drop_duplicates()
    known_of = labels.groupby("disease_id")["gene_id"].apply(set).to_dict()

    def backdrop_ids(disease: str) -> list[int]:
        scored = []
        for other in matrix.disease_ids:
            if other == disease or family.get(other) == family.get(disease):
                continue
            shared = terms_of.get(disease, set()) & terms_of.get(other, set())
            sim = 0.0 if not shared else sum(ic_lookup.get(t, 0.0) for t in shared) / (
                np.sqrt(sum(ic_lookup.get(t, 0.0) for t in terms_of.get(disease, set())))
                * np.sqrt(sum(ic_lookup.get(t, 0.0) for t in terms_of.get(other, set()))) + 1e-9)
            scored.append((sim, other))
        return [disease_index[d] for _, d in sorted(scored, reverse=True)[:BACKDROP]]

    def is_connected(module: set[str]) -> bool:
        if not module:
            return False
        start = next(iter(module))
        seen, stack = {start}, [start]
        while stack:
            node = stack.pop()
            for nb in adj.get(node, ()):
                if nb in module and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        return len(seen) == len(module)

    def hub(module: set[str]) -> float:
        total = sum(degree.get(g, 0.0) for g in module)
        if total <= 0:
            return 1.0
        return max(degree.get(g, 0.0) for g in module) / total

    def density(module: set[str]) -> float:
        n = len(module)
        if n < 2:
            return 0.0
        edges = sum(1 for a in module for b in adj.get(a, ()) if b in module)
        return edges / (n * (n - 1))

    base_mods = pd.read_parquet(paths.out("modules_doc", f"fold_{args.fold}", "modules.parquet"))
    base_mem = pd.read_parquet(paths.out("modules_doc", f"fold_{args.fold}", "members.parquet"))
    base_mem["gene_id"] = base_mem["gene_id"].astype(str)
    largest = base_mods.sort_values("size", ascending=False).groupby("disease_id").first()["module_id"].to_dict()
    base_sets = base_mem.groupby("module_id")["gene_id"].apply(set).to_dict()

    rows = []
    for disease, module_id in largest.items():
        di = disease_index[disease]
        row = percentiles[di, :]
        pool = set(list(base_sets.get(module_id, set()))[:SIZE])
        if len(pool) < 5:
            continue
        truncated = set(sorted(pool, key=lambda g: -row[position[g]])[:SIZE])
        back_ids = backdrop_ids(disease)
        if not back_ids:
            continue
        back_mean = percentiles[back_ids, :].mean(axis=0)
        back_sd = percentiles[back_ids, :].std(axis=0, ddof=1) + 1e-9

        def z_of(module: set[str]) -> float:
            idx = [position[g] for g in module if g in position]
            if len(idx) < 5:
                return np.nan
            return float(((row[idx] - back_mean[idx]) / back_sd[idx]).mean())

        def objective(module: set[str]) -> float:
            return z_of(module) - hub(module)

        order = np.argsort(-row)[:200]
        candidate = [matrix.gene_ids[i] for i in order]
        candidate_set = set(candidate)
        current = set(truncated)
        for _ in range(args.steps):
            best_gain, best_move = 1e-9, None
            outsiders = [g for g in candidate if g not in current]
            for out_gene in sorted(current, key=lambda g: row[position[g]])[:8]:
                neighbours = {g for g in adj.get(out_gene, ()) if g in candidate_set and g not in current}
                extra = outsiders[: args.neighbours]
                for in_gene in set(list(neighbours) + extra):
                    trial = (current - {out_gene}) | {in_gene}
                    if not is_connected(trial):
                        continue
                    gain = objective(trial) - objective(current)
                    if gain > best_gain:
                        best_gain, best_move = gain, (out_gene, in_gene)
            if best_move is None:
                break
            current = (current - {best_move[0]}) | {best_move[1]}

        known = {g for g in known_of.get(disease, set()) if g in position}
        rows.append({"disease_id": disease, "known": len(known),
                     "hits_trunc": len(known & truncated), "hits_conn": len(known & current),
                     "z_trunc": z_of(truncated), "z_conn": z_of(current),
                     "density_trunc": density(truncated), "density_conn": density(current),
                     "connected_trunc": is_connected(truncated), "connected_conn": is_connected(current)})
        if len(rows) % 40 == 0:
            print(f"[info] {len(rows)} diseases", flush=True)

    table = pd.DataFrame(rows)
    table.to_parquet(out / "connectivity_refine.parquet", index=False)
    total_known = max(int(table.known.sum()), 1)
    summary = {"fold": args.fold, "diseases": int(len(table)), "known_pairs": int(table.known.sum()),
               "hits_trunc": int(table.hits_trunc.sum()), "hits_conn": int(table.hits_conn.sum()),
               "recall_trunc": round(float(table.hits_trunc.sum() / total_known), 4),
               "recall_conn": round(float(table.hits_conn.sum() / total_known), 4),
               "density_trunc": round(float(table.density_trunc.mean()), 4),
               "density_conn": round(float(table.density_conn.mean()), 4),
               "connected_trunc": int(table.connected_trunc.sum()),
               "connected_conn": int(table.connected_conn.sum()),
               "z_median_trunc": round(float(table.z_trunc.median()), 3),
               "z_median_conn": round(float(table.z_conn.median()), 3)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
