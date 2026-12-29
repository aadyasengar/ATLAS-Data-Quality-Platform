from scripts.generate_sample_data import generate

import pandas as pd
from database import db
from modules.ingestion import import_sample_datasets


def test_sample_generator_is_reproducible_and_has_joinable_sources(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_paths = generate(first_dir, seed=19)
    second_paths = generate(second_dir, seed=19)

    assert [path.name for path in first_paths] == ["ecommerce_customers.csv", "crm_customers.csv", "payment_customers.csv"]
    for first, second in zip(first_paths, second_paths):
        assert first.read_bytes() == second.read_bytes()
        assert len(pd.read_csv(first)) == 5000

    frames = [pd.read_csv(path, usecols=[column]) for path, column in zip(
        first_paths, ["cust_id", "customer_id", "user_id"]
    )]
    common = set(frames[0].iloc[:, 0]) & set(frames[1].iloc[:, 0]) & set(frames[2].iloc[:, 0])
    assert len(common) >= 4000


def test_samples_import_into_sqlite_once_and_keep_independent_ids(tmp_path):
    sample_dir = tmp_path / "samples"
    raw_dir = tmp_path / "raw"
    database_path = tmp_path / "atlas.db"
    db.initialize_db(database_path)
    generate(sample_dir, seed=29)

    imported = import_sample_datasets(sample_dir=sample_dir, raw_dir=raw_dir, db_path=database_path)
    second_import = import_sample_datasets(sample_dir=sample_dir, raw_dir=raw_dir, db_path=database_path)

    assert len(imported) == 3
    assert second_import == []
    rows = db.list_datasets(database_path)
    assert len(rows) == 3
    assert len({row["dataset_id"] for row in rows}) == 3
    assert all(row["row_count"] == 5000 and row["source_kind"] == "sample" for row in rows)
