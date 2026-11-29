"""M0 审计的边界与产物不变量测试。只依赖小合成数据与已有产物。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "00a_audit_data.py"
CFG = {
    "tiers": {"t1_min_positives": 5, "t2_min_positives": 3, "t4_max_hpo": 3},
    "recovery": {"allowed_tiers": ["T1", "T2"]},
}


def load_script():
    spec = importlib.util.spec_from_file_location("audit_data", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def audit():
    return load_script()


@pytest.mark.parametrize(
    "n_pos,n_hpo,expected_tier,expected_t4",
    [
        (0, 10, "T3", False),
        (1, 10, "T3", False),
        (2, 10, "T3", False),
        (3, 10, "T2", False),
        (4, 10, "T2", False),
        (5, 10, "T1", False),
        (9, 10, "T1", False),
        (5, 3, "T1", True),
        (1, 3, "T3", True),
        (1, 4, "T3", False),
    ],
)
def test_assign_tier_boundaries(audit, n_pos, n_hpo, expected_tier, expected_t4):
    tier, t4 = audit.assign_tier(n_pos, n_hpo, CFG)
    assert tier == expected_tier
    assert t4 is expected_t4


@pytest.mark.parametrize(
    "n,expected",
    [(1, "1-2"), (2, "1-2"), (3, "3-5"), (5, "3-5"), (6, "6-10"), (10, "6-10"),
     (11, "11-20"), (20, "11-20"), (21, ">=21")],
)
def test_bucket_positives(audit, n, expected):
    assert audit.bucket_positives(n) == expected


def test_source_bucket(audit):
    assert audit.source_bucket("ftp://ftp.ncbi.nlm.nih.gov/gene/DATA/mim2gene_medgen") == "ncbi"
    assert audit.source_bucket("http://www.orphadata.org/data/xml/en_product6.xml") == "orphanet"
    assert audit.source_bucket("something-else") == "other"


TIERS = ROOT / "outputs" / "audit" / "disease_tiers.parquet"


@pytest.mark.skipif(not TIERS.exists(), reason="M0 产物不存在，先跑 00a_audit_data.py")
def test_tier_output_invariants():
    df = pd.read_parquet(TIERS)
    assert len(df) == 452
    assert set(df["tier"]) <= {"T1", "T2", "T3"}
    assert (df["tier"].value_counts().reindex(["T1", "T2", "T3"], fill_value=0)).sum() == 452

    # 分层与正样本数、表型数一致
    expected = [
        "T1" if n >= 5 else ("T2" if n >= 3 else "T3")
        for n in df["n_positives"]
    ]
    assert list(df["tier"]) == expected
    assert list(df["t4_phenotype_poor"]) == [bool(n <= 3) for n in df["n_hpo"]]

    # 恢复类指标只在 T1/T2 出现
    has_recovery = df["available_metrics"].str.contains("recovery")
    assert (has_recovery == df["tier"].isin(["T1", "T2"])).all()
