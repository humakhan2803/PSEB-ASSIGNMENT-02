
"""
Karachi Housing Finder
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

    # Step 1: Preserve original raw data
    clean = raw_listings_df.copy()

    report = {
        "raw_listings": len(raw_listings_df),
    }

    # Step 2: Remove duplicate listing IDs
    before_duplicates = len(clean)

    clean = clean.drop_duplicates(
        subset=["listing_id"],
        keep="first",
    ).copy()

    report["duplicates_removed"] = (
        before_duplicates - len(clean)
    )

    # Step 3: Standardize neighborhood names
    clean["area_name"] = (
        clean["area_raw"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map(AREA_MAP)
    )

    # Attach area IDs
    area_lookup = dict(
        zip(areas_df["area_name"], areas_df["area_id"])
    )

    clean["area_id"] = clean["area_name"].map(area_lookup)

    # Step 4: Remove invalid prices (zero and negative)
    clean["price_crore"] = pd.to_numeric(
        clean["price_crore"],
        errors="coerce",
    )

    before_invalid = len(clean)

    clean = clean[
        clean["price_crore"].notna()
        & (clean["price_crore"] > 0)
    ].copy()

    report["negative_prices_dropped"] = (
        before_invalid - len(clean)
    )

    # Step 5: Remove price outliers using IQR
    if not clean.empty:

        q1 = clean["price_crore"].quantile(0.25)
        q3 = clean["price_crore"].quantile(0.75)

        iqr = q3 - q1
        upper_limit = q3 + (1.5 * iqr)

        before_outliers = len(clean)

        clean = clean[
            clean["price_crore"] <= upper_limit
        ].copy()

        report["outlier_prices_dropped"] = (
            before_outliers - len(clean)
        )

    else:
        report["outlier_prices_dropped"] = 0

    # Step 6: Preserve missing year_built values
    report["missing_year_built_kept"] = int(
        clean["year_built"].isna().sum()
    )

    report["clean_listings"] = len(clean)

    # Step 7: Select required columns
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
    db_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Step 9: Save data to SQLite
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

    # Step 10: Save quality report
    report_path = db_path.parent / "quality_report.json"

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:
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

    # Handle empty input
    if listings_df.empty:
        result = listings_df.copy()
        result["match_pct"] = pd.Series(dtype=float)
        return result

    # Validate required columns
    missing_columns = [
        col for col in MATCH_FEATURE_COLS
        if col not in listings_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required matching columns: {missing_columns}"
        )

    if top_n <= 0:
        return listings_df.head(0).assign(
            match_pct=pd.Series(dtype=float)
        )

    # Step 1: Convert matching features to numeric values
    ranked = listings_df.copy()

    feature_data = ranked[MATCH_FEATURE_COLS].apply(
        pd.to_numeric,
        errors="coerce",
    )

    # Exclude only rows with invalid matching features.
    # Other columns, including year_built, are preserved.
    valid_mask = feature_data.notna().all(axis=1)

    ranked = ranked.loc[valid_mask].copy()
    feature_data = feature_data.loc[valid_mask]

    if ranked.empty:
        ranked["match_pct"] = pd.Series(dtype=float)
        return ranked.head(top_n).reset_index(drop=True)

    raw_matrix = feature_data.to_numpy(
        dtype=np.float64
    )

    # Step 2: Calculate minimum and maximum
    col_min = raw_matrix.min(axis=0)
    col_max = raw_matrix.max(axis=0)

    # Avoid division by zero
    span = col_max - col_min

    safe_span = np.where(
        span == 0,
        1.0,
        span,
    )

    # Step 3: Normalize listing data
    norm_matrix = (
        raw_matrix - col_min
    ) / safe_span

    # Step 4: Normalize buyer target using SAME minimum and span
    target_raw = np.array(
        [
            float(target_bedrooms),
            float(target_sqft),
            float(target_price_crore),
        ],
        dtype=np.float64,
    )

    target_norm = (
        target_raw - col_min
    ) / safe_span

    # Step 5: Calculate Euclidean distance
    distances = np.linalg.norm(
        norm_matrix - target_norm,
        axis=1,
    )

    # Convert distance into a 0-100 match percentage
    max_dist = float(
        np.sqrt(len(MATCH_FEATURE_COLS))
    )

    match_scores = np.maximum(
        0.0,
        1.0 - distances / max_dist,
    ) * 100

    # Step 6: Add match scores
    ranked["match_pct"] = np.round(
        match_scores,
        1,
    )

    # Step 7: Sort by highest match percentage
    ranked = ranked.sort_values(
        by="match_pct",
        ascending=False,
        kind="mergesort",
    )

    return ranked.head(top_n).reset_index(drop=True)
