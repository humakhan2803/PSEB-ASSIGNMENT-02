
"""
Take-Home Exercise: Karachi Housing Finder
Data cleaning, SQLite queries, and similar-home matching.
"""

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


# Standardize neighborhood names
AREA_MAP = {
    "dha phase 6": "DHA Phase 6",
    "dha-6": "DHA Phase 6",
    "clifton": "Clifton",
    "pechs": "PECHS",
    "gulshan-e-iqbal": "Gulshan-e-Iqbal",
    "gulshan": "Gulshan-e-Iqbal",
    "north nazimabad": "North Nazimabad",
    "bahria town": "Bahria Town",
}

MATCH_FEATURE_COLS = ["bedrooms", "sqft", "price_crore"]


# ============================================================
# TASK 1: ETL PIPELINE
# ============================================================

def run_housing_etl(
    areas_df: pd.DataFrame,
    raw_listings_df: pd.DataFrame,
    db_path: Path,
) -> tuple[pd.DataFrame, dict]:

    # Step 1: Copy raw data
    clean = raw_listings_df.copy()

    report = {
        "raw_listings": len(raw_listings_df)
    }

    # Step 2: Remove duplicate listing IDs
    before_duplicates = len(clean)

    clean = clean.drop_duplicates(subset=["listing_id"])

    report["duplicates_removed"] = before_duplicates - len(clean)

    # Step 3: Standardize neighborhood names
    clean["area_name"] = (
        clean["area_raw"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(AREA_MAP)
    )

    # Attach area IDs
    area_lookup = dict(
        zip(areas_df["area_name"], areas_df["area_id"])
    )

    clean["area_id"] = clean["area_name"].map(area_lookup)

    # Step 4: Remove zero and negative prices
    before_invalid = len(clean)

    clean = clean[clean["price_crore"] > 0].copy()

    report["negative_prices_dropped"] = before_invalid - len(clean)

    # Step 5: Remove price outliers using IQR
    q1 = clean["price_crore"].quantile(0.25)
    q3 = clean["price_crore"].quantile(0.75)

    iqr = q3 - q1
    upper_limit = q3 + (1.5 * iqr)

    before_outliers = len(clean)

    clean = clean[clean["price_crore"] <= upper_limit].copy()

    report["outlier_prices_dropped"] = before_outliers - len(clean)

    # Step 6: Keep missing year_built values
    report["missing_year_built_kept"] = int(
        clean["year_built"].isna().sum()
    )

    report["clean_listings"] = len(clean)

    # Step 7: Keep only required columns
    clean = clean[
        [
            "listing_id",
            "title",
            "area_id",
            "area_name",
            "bedrooms",
            "baths",
            "sqft",
            "price_crore",
            "year_built",
        ]
    ].copy()

    # Step 8: Create cleaned data directory
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Save areas and listings into SQLite
    with sqlite3.connect(db_path) as conn:
        areas_df.to_sql(
            "areas",
            conn,
            if_exists="replace",
            index=False,
        )

        clean.to_sql(
            "listings",
            conn,
            if_exists="replace",
            index=False,
        )

    # Save quality report
    report_path = db_path.parent / "quality_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return clean, report


# ============================================================
# TASK 2A: GET ALL LISTINGS WITH NEIGHBORHOOD DETAILS
# ============================================================

def query_all_listings(db_path: Path) -> pd.DataFrame:

    sql = """
        SELECT
            l.listing_id,
            l.title,
            a.area_name,
            a.zone,
            l.bedrooms,
            l.baths,
            l.sqft,
            l.price_crore,
            l.year_built
        FROM listings AS l
        INNER JOIN areas AS a
            ON l.area_id = a.area_id
        ORDER BY l.listing_id ASC
    """

    with sqlite3.connect(db_path) as conn:
        result = pd.read_sql_query(sql, conn)

    return result


# ============================================================
# TASK 2B: AREA SUMMARY WITH PARAMETERIZED HAVING
# ============================================================

def query_area_summary(
    db_path: Path,
    min_listings: int = 1,
) -> pd.DataFrame:

    sql = """
        SELECT
            a.area_name,
            a.zone,
            COUNT(l.listing_id) AS listing_count,
            ROUND(AVG(l.price_crore), 2) AS avg_price_crore,
            ROUND(AVG(l.sqft), 0) AS avg_sqft
        FROM listings AS l
        INNER JOIN areas AS a
            ON l.area_id = a.area_id
        GROUP BY a.area_name, a.zone
        HAVING COUNT(l.listing_id) >= ?
        ORDER BY avg_price_crore DESC
    """

    with sqlite3.connect(db_path) as conn:
        result = pd.read_sql_query(
            sql,
            conn,
            params=(min_listings,),
        )

    return result


# ============================================================
# TASK 2C: FIND AREAS WITH ZERO LISTINGS
# ============================================================

def query_empty_areas(db_path: Path) -> pd.DataFrame:

    sql = """
        SELECT
            a.area_id,
            a.area_name,
            a.zone
        FROM areas AS a
        LEFT JOIN listings AS l
            ON a.area_id = l.area_id
        WHERE l.listing_id IS NULL
        ORDER BY a.area_name ASC
    """

    with sqlite3.connect(db_path) as conn:
        result = pd.read_sql_query(sql, conn)

    return result


# ============================================================
# TASK 3: FIND SIMILAR HOMES
# ============================================================

def find_similar_homes(
    listings_df: pd.DataFrame,
    target_bedrooms: int,
    target_sqft: int,
    target_price_crore: float,
    top_n: int = 5,
) -> pd.DataFrame:

    # Step 1: Convert features into a NumPy matrix
    raw_matrix = listings_df[MATCH_FEATURE_COLS].to_numpy(
        dtype=np.float64
    )

    # Step 2: Calculate minimum and maximum for each feature
    col_min = raw_matrix.min(axis=0)
    col_max = raw_matrix.max(axis=0)

    # Avoid division by zero
    safe_span = np.where(
        col_max - col_min == 0,
        1.0,
        col_max - col_min,
    )

    # Step 3: Normalize listing data
    norm_matrix = (raw_matrix - col_min) / safe_span

    # Step 4: Normalize the buyer's target using the same values
    target_raw = np.array(
        [
            float(target_bedrooms),
            float(target_sqft),
            float(target_price_crore),
        ]
    )

    target_norm = (target_raw - col_min) / safe_span

    # Step 5: Calculate Euclidean distance and match percentage
    match_scores = []

    max_dist = float(np.sqrt(len(MATCH_FEATURE_COLS)))

    for i in range(len(norm_matrix)):

        dist = float(
            np.linalg.norm(norm_matrix[i] - target_norm)
        )

        match_pct = round(
            max(0.0, 1.0 - dist / max_dist) * 100,
            1,
        )

        match_scores.append(match_pct)

    # Step 6: Add scores and sort by best match
    ranked = listings_df.copy()

    ranked["match_pct"] = match_scores

    ranked = ranked.sort_values(
        by="match_pct",
        ascending=False,
    )

    return ranked.head(top_n).reset_index(drop=True)
