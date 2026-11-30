"""工程骨架的单元测试：路径解析、种子派生、清单指纹。只用合成数据。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from phenotype_modules_v0.config import ConfigError, looks_like_v0, resolve_v0_root
from phenotype_modules_v0.io.manifest import build_entry, sha256_file
from phenotype_modules_v0.seeds import DEFAULT_SEED, derive_seed


def make_v0(root: Path, genes: int = 5, modules: int = 2) -> Path:
    (root / "data/folds").mkdir(parents=True)
    (root / "data/processed").mkdir(parents=True)
    (root / "outputs/modules").mkdir(parents=True)
    pd.DataFrame({"gene_id": range(genes)}).to_parquet(
        root / "data/folds/candidate_gene_universe.parquet", index=False
    )
    pd.DataFrame({"disease_id": ["M:1"], "gene_id": [1]}).to_parquet(
        root / "data/processed/cardiovascular_disease_genes.parquet", index=False
    )
    pd.DataFrame({"module_id": [f"m{i}" for i in range(modules)]}).to_parquet(
        root / "outputs/modules/modules.parquet", index=False
    )
    return root


def test_looks_like_v0_requires_three_markers(tmp_path):
    root = make_v0(tmp_path / "v0")
    assert looks_like_v0(root)
    (root / "outputs/modules/modules.parquet").unlink()
    assert not looks_like_v0(root)


def test_resolve_prefers_explicit_path(tmp_path):
    good = make_v0(tmp_path / "explicit")
    other = make_v0(tmp_path / "other")
    resolved = resolve_v0_root(good, config_path=tmp_path / "missing.yaml")
    assert resolved == good.resolve()


def test_resolve_raises_with_actionable_message(tmp_path):
    bad = tmp_path / "not_v0"
    bad.mkdir()
    with pytest.raises(ConfigError) as excinfo:
        resolve_v0_root(bad, config_path=tmp_path / "missing.yaml")
    assert "--v0-root" in str(excinfo.value)


def test_derive_seed_is_deterministic_and_distinct():
    a = derive_seed(DEFAULT_SEED, fold=0, disease="MONDO:0000001", purpose="rwr", run=0)
    b = derive_seed(DEFAULT_SEED, fold=0, disease="MONDO:0000001", purpose="rwr", run=0)
    c = derive_seed(DEFAULT_SEED, fold=1, disease="MONDO:0000001", purpose="rwr", run=0)
    assert a == b
    assert a != c
    assert 0 <= a < 2**64


def test_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "blob.bin"
    path.write_bytes(b"phenotype-modules" * 1000)
    assert sha256_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_build_entry_records_rows_and_columns(tmp_path):
    path = tmp_path / "t.parquet"
    pd.DataFrame({"disease_id": ["a", "b"], "gene_id": [1, 2]}).to_parquet(path, index=False)
    entry = build_entry("t.parquet", path, "parquet", columns=("disease_id",))
    assert entry.rows == 2
    assert entry.columns == ["disease_id", "gene_id"]
    assert entry.extra["nunique_disease_id"] == 2
    assert entry.kind == "parquet"
