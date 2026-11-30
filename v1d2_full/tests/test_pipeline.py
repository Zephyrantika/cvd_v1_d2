"""M3/M4 组件的单元测试：分位方向、结构零模型、特异性、种子。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from phenotype_modules_v0.discovery.baseline import stable_seed
from phenotype_modules_v0.evaluation.specificity import background_by_similarity, phenotype_sets
from phenotype_modules_v0.nulls.phenotype_null import rwr_percentiles
from phenotype_modules_v0.nulls.structure_null import (
    build_adjacency,
    degree_strata,
    density_and_hub,
    stratified_sample,
)
from phenotype_modules_v0.scores.provider import ScoreMatrix


def make_matrix() -> ScoreMatrix:
    # 2 个疾病 × 3 个基因；疾病 0 的顺序是 g3 > g2 > g1
    ranks = np.array([[3, 2, 1], [1, 2, 3]], dtype=np.int32)
    scores = np.array([[0.1, 0.2, 0.9], [0.9, 0.2, 0.1]], dtype=np.float32)
    return ScoreMatrix(0, ("D0", "D1"), ("g1", "g2", "g3"), scores, ranks)


def test_percentiles_point_in_the_right_direction():
    matrix = make_matrix()
    pct = matrix.percentiles()
    assert pct[0, 2] == pytest.approx(1.0)  # D0 的第一名是 g3
    assert pct[0, 0] == pytest.approx(0.0)
    assert pct[1, 0] == pytest.approx(1.0)
    assert np.all(np.diff(np.sort(pct, axis=1), axis=1) >= -1e-9)


def test_top_k_returns_ranked_genes():
    matrix = make_matrix()
    assert matrix.top_k("D0", 2) == ("g3", "g2")
    assert matrix.top_k("D1", 1) == ("g1",)


def test_rwr_percentiles_direction():
    scores = np.array([[1, 9], [5, 5], [9, 1]], dtype=float)  # 3 个基因 × 2 列
    pct = rwr_percentiles(scores, np.array([0, 1, 2]))
    assert pct[2, 0] == pytest.approx(1.0)  # 第 0 列最高分是第 3 个基因
    assert pct[0, 1] == pytest.approx(1.0)


def test_density_and_hub_on_triangle():
    edges = pd.DataFrame({
        "gene_a": ["a", "b", "a"],
        "gene_b": ["b", "c", "c"],
        "weight": [1.0, 1.0, 1.0],
    })
    adjacency = build_adjacency(edges)
    density, hub = density_and_hub(["a", "b", "c"], adjacency)
    assert density == pytest.approx(1.0)
    assert hub == pytest.approx(2.0 / 3.0)


def test_stratified_sample_keeps_size():
    edges = pd.DataFrame({"gene_a": ["a", "b", "c"], "gene_b": ["b", "c", "d"], "weight": [1.0, 2.0, 3.0]})
    adjacency = build_adjacency(edges)
    degrees = pd.Series({g: float(sum(adjacency[g].values())) for g in adjacency})
    pool = list(adjacency)
    strata = degree_strata(pool, degrees, bins=2)
    rng = np.random.default_rng(0)
    for size in (2, 3, 4):
        assert len(stratified_sample(pool, strata, size, rng)) == size


def test_stable_seed_is_deterministic():
    assert stable_seed(42, 0, "MONDO:1", "base") == stable_seed(42, 0, "MONDO:1", "base")
    assert stable_seed(42, 0, "MONDO:1", "base") != stable_seed(42, 1, "MONDO:1", "base")


def test_background_by_similarity_excludes_near_duplicates():
    phenotypes = pd.DataFrame({
        "disease_id": ["A", "A", "B", "B", "C"],
        "hpo_id": ["HP:1", "HP:2", "HP:1", "HP:2", "HP:9"],
        "frequency_weight": [1.0] * 5,
    })
    sets = phenotype_sets(phenotypes)
    background = background_by_similarity("A", ("A", "B", "C"), sets, threshold=0.5)
    assert "B" not in background  # 与 A 完全相同
    assert "C" in background


def test_gene_baseline_is_row_mean():
    from phenotype_modules_v0.evaluation.excess import gene_baseline

    percentiles = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    baseline = gene_baseline(percentiles)
    assert baseline == pytest.approx(np.array([0.5, 0.5]))


def test_module_excess_centers_each_gene():
    from phenotype_modules_v0.evaluation.excess import gene_baseline, module_excess_by_disease

    percentiles = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    baseline = gene_baseline(percentiles)
    scores = module_excess_by_disease(percentiles, baseline, [0, 1])
    assert scores == pytest.approx(np.array([0.0, 0.0, 0.0]))


def test_empirical_p_bounds():
    from phenotype_modules_v0.evaluation.excess import empirical_p

    null = np.array([0.0, 1.0, 2.0, 3.0])
    assert empirical_p(5.0, null) == pytest.approx(1 / 5)
    assert empirical_p(-1.0, null) == pytest.approx(1.0)
    assert empirical_p(2.0, null) == pytest.approx(3 / 5)
