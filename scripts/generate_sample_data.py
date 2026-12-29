"""Generate reproducible synthetic customer source files for ATLAS demos."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "sample"

FIRST_NAMES = ["Aarav", "Aditi", "Arjun", "Diya", "Ishaan", "Kavya", "Mira", "Neel", "Rohan", "Sana",
               "Tara", "Vihaan", "Zoya", "Anaya", "Dev", "Ira", "Kabir", "Leela", "Reyansh", "Samira"]
LAST_NAMES = ["Sharma", "Patel", "Iyer", "Rao", "Mehta", "Nair", "Kapoor", "Das", "Khan", "Menon",
              "Bose", "Joshi", "Singh", "Gupta", "Reddy", "Kulkarni", "Chopra", "Fernandes", "Pillai", "Sethi"]
CITIES = ["Chennai", "Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Pune", "Kolkata", "Jaipur", "Kochi", "Ahmedabad"]


def _mixed_dates(rng: np.random.Generator, count: int) -> list[str]:
    dates = []
    formats = ["%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y", "%d %b %Y"]
    start = datetime(2019, 1, 1)
    for day, format_index in zip(rng.integers(0, 2400, count), rng.integers(0, len(formats), count)):
        dates.append((start + timedelta(days=int(day))).strftime(formats[int(format_index)]))
    return dates


def _make_source(source: str, seed: int, common_count: int = 4500, total_count: int = 5000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    source_prefix = {"ecommerce": "ECO", "crm": "CRM", "payment": "PAY"}[source]
    common_ids = [f"CUST-{i:06d}" for i in range(1, common_count + 1)]
    private_ids = [f"{source_prefix}-{i:06d}" for i in range(1, total_count - common_count + 1)]
    ids = np.array(common_ids + private_ids, dtype=object)
    names = [f"{FIRST_NAMES[i % len(FIRST_NAMES)]} {LAST_NAMES[(i * 7 + seed) % len(LAST_NAMES)]}" for i in range(total_count)]
    emails = [f"{FIRST_NAMES[i % len(FIRST_NAMES)].lower()}.{LAST_NAMES[(i * 7 + seed) % len(LAST_NAMES)].lower()}{i + 1}@example.test" for i in range(total_count)]
    phones = [f"+91 {rng.integers(6000000000, 9999999999)}" for _ in range(total_count)]
    cities = rng.choice(CITIES, size=total_count).astype(object)
    dates = _mixed_dates(rng, total_count)
    values = np.round(rng.lognormal(mean=8.0, sigma=0.8, size=total_count), 2).astype(object)

    # Keep all three systems joinable for 4,500 customers while giving each source 500 distinct IDs.
    for idx in rng.choice(total_count, size=350, replace=False):
        cities[idx] = str(cities[idx]).upper() if rng.random() < 0.5 else f" {str(cities[idx]).lower()} "
    for idx in rng.choice(total_count, size=180, replace=False):
        names[idx] = f"  {names[idx].upper()}  " if rng.random() < 0.5 else names[idx].lower()
    for idx in rng.choice(total_count, size=45, replace=False):
        emails[idx] = f"invalid-email-{idx}"
    for idx in rng.choice(total_count, size=230, replace=False):
        emails[idx] = ""
    for idx in rng.choice(total_count, size=280, replace=False):
        phones[idx] = ""
    for idx in rng.choice(total_count, size=12, replace=False):
        values[idx] = "unknown"
    for idx in rng.choice(total_count, size=10, replace=False):
        values[idx] = float(values[idx]) * (35 if idx % 2 else -0.8)

    # A small number of duplicate business keys and exact duplicate records are intentional.
    for idx in range(total_count - 20, total_count - 10):
        ids[idx] = ids[idx - total_count + 20]

    if source == "ecommerce":
        frame = pd.DataFrame({
            "cust_id": ids, "cust_name": names, "email": emails, "phone_no": phones,
            "city_name": cities, "signup_date": dates, "total_spend": values,
        })
    elif source == "crm":
        frame = pd.DataFrame({
            "customer_id": ids, "customer_name": names, "email_address": emails, "mobile": phones,
            "city": cities, "created_at": dates, "account_value": values,
        })
    else:
        frame = pd.DataFrame({
            "user_id": ids, "name": names, "user_email": emails, "contact": phones,
            "location": cities, "first_seen": dates, "transaction_amount": values,
        })

    # Replacing the final rows creates exact duplicates while keeping the promised row count.
    frame.iloc[-8:] = frame.iloc[:8].to_numpy()
    return frame


def generate(output_dir: Path = OUTPUT_DIR, seed: int = 20261203) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = [
        ("ecommerce", "ecommerce_customers.csv"),
        ("crm", "crm_customers.csv"),
        ("payment", "payment_customers.csv"),
    ]
    paths = []
    for offset, (source, filename) in enumerate(sources):
        frame = _make_source(source, seed + offset)
        path = output_dir / filename
        frame.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Directory for the generated CSVs")
    parser.add_argument("--seed", type=int, default=20261203, help="Reproducible random seed")
    args = parser.parse_args()
    for path in generate(args.output_dir, args.seed):
        print(f"Generated {path.name}")


if __name__ == "__main__":
    main()
