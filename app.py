
"""
Karachi Housing Finder - Streamlit Application
==============================================
Features:
1. Find similar homes using normalized Euclidean distance.
2. Explore neighborhood SQL summaries and empty neighborhoods.
3. Visualize honest housing market charts.
4. Audit raw and cleaned ETL data.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from housing_service import (
    find_similar_homes,
    query_all_listings,
    query_area_summary,
    query_empty_areas,
    run_housing_etl,
)


# -------------------------------------------------
# Configuration
# -------------------------------------------------

BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "data" / "raw"
DB_PATH = BASE_DIR / "data" / "cleaned" / "karachi_housing.db"

st.set_page_config(
    page_title="Karachi Housing Finder",
    page_icon="🏠",
    layout="wide",
)

sns.set_theme(style="whitegrid", palette="deep")

st.title("🏠 Karachi Housing Finder")
st.caption(
    "Explore cleaned Karachi property listings, find similar homes, "
    "and compare neighborhood prices using honest data visualizations."
)


# -------------------------------------------------
# Load Raw Data and Run ETL
# -------------------------------------------------

areas_raw_df = pd.read_csv(RAW_DIR / "areas.csv")
listings_raw_df = pd.read_csv(RAW_DIR / "listings_raw.csv")

try:
    if "housing_report" not in st.session_state or not DB_PATH.exists():
        _, initial_report = run_housing_etl(
            areas_raw_df,
            listings_raw_df,
            DB_PATH,
        )
        st.session_state["housing_report"] = initial_report

    report = st.session_state["housing_report"]
    listings_df = query_all_listings(DB_PATH)

except NotImplementedError as todo_err:
    st.warning(f"Starter TODO: {todo_err}")
    st.info("Please complete the required functions in housing_service.py.")

    with st.expander("Preview Untouched Raw Data", expanded=True):
        st.dataframe(
            listings_raw_df,
            use_container_width=True,
            hide_index=True,
        )
    st.stop()


# -------------------------------------------------
# Dashboard Metrics
# -------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Raw Listings",
    report["raw_listings"],
)

col2.metric(
    "Duplicates Removed",
    report["duplicates_removed"],
)

col3.metric(
    "Bad / Outlier Prices Dropped",
    report["negative_prices_dropped"]
    + report["outlier_prices_dropped"],
)

col4.metric(
    "Clean Karachi Homes",
    report["clean_listings"],
)

st.divider()


# -------------------------------------------------
# Navigation
# -------------------------------------------------

active_view = st.radio(
    "Select View:",
    options=[
        "1. Find Similar Homes",
        "2. Neighborhood SQL Explorer",
        "3. Honest EDA Charts",
        "4. Raw vs Clean ETL Audit",
    ],
    horizontal=True,
    key="takehome_housing_view",
)


# =================================================
# VIEW 1: FIND SIMILAR HOMES
# =================================================

if active_view == "1. Find Similar Homes":

    st.subheader("Find Your Ideal Home")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        target_bedrooms = st.radio(
            "Bedrooms",
            options=[2, 3, 4, 5],
            index=1,
            horizontal=True,
            key="bed_choice",
        )

    with c2:
        target_sqft = st.slider(
            "Area (Sq Ft)",
            min_value=900,
            max_value=4500,
            value=1800,
            step=100,
            key="sqft_choice",
        )

    with c3:
        target_price = st.slider(
            "Target Budget (PKR Crore)",
            min_value=1.0,
            max_value=12.0,
            value=3.8,
            step=0.2,
            key="price_choice",
        )

    with c4:
        area_options = ["All Areas"] + sorted(
            listings_df["area_name"].dropna().unique().tolist()
        )

        selected_area = st.selectbox(
            "Neighborhood Filter",
            area_options,
            key="area_filter",
        )

    candidate_df = (
        listings_df
        if selected_area == "All Areas"
        else listings_df[
            listings_df["area_name"] == selected_area
        ]
    )

    try:
        matches_df = find_similar_homes(
            candidate_df,
            target_bedrooms=target_bedrooms,
            target_sqft=target_sqft,
            target_price_crore=target_price,
            top_n=5,
        )

        st.markdown("### Your Closest Matching Homes")

        if matches_df.empty:
            st.warning("No matching homes found for these preferences.")
        else:
            st.dataframe(
                matches_df,
                use_container_width=True,
                hide_index=True,
            )

    except NotImplementedError as todo_err:
        st.warning(str(todo_err))


# =================================================
# VIEW 2: NEIGHBORHOOD SQL EXPLORER
# =================================================

elif active_view == "2. Neighborhood SQL Explorer":

    st.subheader("Neighborhood SQL Explorer")

    min_listings = st.radio(
        "Minimum Listings (HAVING COUNT(*) >= ?)",
        options=[1, 3, 4],
        index=0,
        horizontal=True,
    )

    try:
        st.markdown("### Active Neighborhoods")

        st.dataframe(
            query_area_summary(
                DB_PATH,
                min_listings=min_listings,
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("### Neighborhoods With Zero Listings")

        empty_areas = query_empty_areas(DB_PATH)

        st.dataframe(
            empty_areas,
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "The LEFT JOIN identifies neighborhoods that have no matching "
            "property listings in the cleaned database."
        )

    except NotImplementedError as todo_err:
        st.warning(str(todo_err))


# =================================================
# VIEW 3: HONEST EDA CHARTS
# =================================================

elif active_view == "3. Honest EDA Charts":

    st.subheader("Karachi Housing Market Analysis")

    # -------------------------------------------------
    # Chart 1: Median Price by Neighborhood
    # -------------------------------------------------

    st.markdown("### 1. Median Property Price by Neighborhood")

    median_by_area = (
        listings_df.groupby("area_name")["price_crore"]
        .median()
        .sort_values(ascending=False)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=median_by_area,
        x="area_name",
        y="price_crore",
        color="#4C78A8",
        ax=ax,
    )

    ax.set_ylim(
        bottom=0,
        top=median_by_area["price_crore"].max() * 1.2,
    )

    ax.set_xlabel("Neighborhood")
    ax.set_ylabel("Median Price (PKR Crore)")
    ax.set_title("Median Property Price by Neighborhood")

    ax.tick_params(axis="x", rotation=25)

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.2f",
            padding=3,
            fontsize=9,
        )

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "**How to read:** Each bar represents the median property price "
        "in a neighborhood. Higher bars indicate more expensive typical "
        "property prices. Median values reduce the influence of unusually "
        "high or low prices."
    )

    st.divider()

    # -------------------------------------------------
    # Chart 2: Median Price by Bedrooms
    # -------------------------------------------------

    st.markdown("### 2. Median Property Price by Bedrooms")

    # Always display all four required bedroom categories.
    bedroom_categories = [2, 3, 4, 5]

    median_by_bed = (
        listings_df.groupby("bedrooms")["price_crore"]
        .median()
        .reindex(bedroom_categories)
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    positions = range(len(bedroom_categories))

    bars = ax.bar(
        positions,
        median_by_bed.values,
        color="#59A14F",
        width=0.6,
    )

    ax.set_xticks(list(positions))
    ax.set_xticklabels(
        [f"{bed} Bed" for bed in bedroom_categories]
    )

    valid_prices = median_by_bed.dropna()

    maximum_price = (
        valid_prices.max() if not valid_prices.empty else 1
    )

    ax.set_ylim(
        bottom=0,
        top=maximum_price * 1.2,
    )

    ax.set_xlabel("Number of Bedrooms")
    ax.set_ylabel("Median Price (PKR Crore)")
    ax.set_title("Median Property Price by Bedrooms")

    # Display actual median values.
    for bar, price in zip(bars, median_by_bed.values):

        if pd.notna(price):
            ax.annotate(
                f"{price:.2f}",
                (
                    bar.get_x() + bar.get_width() / 2,
                    price,
                ),
                ha="center",
                va="bottom",
                fontsize=9,
                xytext=(0, 3),
                textcoords="offset points",
            )

        else:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                0.02,
                "No listings",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90,
            )

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "**How to read:** Each bar shows the median property price "
        "for homes with 2, 3, 4 or 5 bedrooms. Compare the bars to "
        "understand how typical property prices vary with bedroom count. "
        "'No listings' means no homes were available in that category."
    )

    st.divider()

    # -------------------------------------------------
    # Chart 3: Property Size vs Price
    # -------------------------------------------------

    st.markdown("### 3. Property Size vs Price by Neighborhood")

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.scatterplot(
        data=listings_df,
        x="sqft",
        y="price_crore",
        hue="area_name",
        s=110,
        alpha=0.8,
        ax=ax,
    )

    ax.set_xlabel("Property Size (Square Feet)")
    ax.set_ylabel("Price (PKR Crore)")
    ax.set_title("Property Size vs Price by Neighborhood")

    ax.legend(
        title="Neighborhood",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "**How to read:** Each dot represents one property listing. "
        "Moving right indicates a larger property, while moving upward "
        "indicates a higher price. Different colors identify neighborhoods. "
        "The scatter plot helps reveal relationships between property "
        "size and price."
    )


# =================================================
# VIEW 4: RAW VS CLEAN ETL AUDIT
# =================================================

else:

    st.subheader("Raw vs Clean ETL Audit")

    st.write(
        "Inspect the original property listings and the quality "
        "report generated by the ETL pipeline."
    )

    if st.button(
        "Re-Run Repeatable ETL Pipeline",
        type="primary",
    ):

        try:
            _, fresh_report = run_housing_etl(
                areas_raw_df,
                listings_raw_df,
                DB_PATH,
            )

            st.session_state["housing_report"] = fresh_report

            st.success(
                "ETL pipeline completed successfully!"
            )

            st.rerun()

        except Exception as err:
            st.error(f"ETL execution failed: {err}")

    left_col, right_col = st.columns([2, 1])

    with left_col:

        st.markdown("### Original Raw Listings")

        st.dataframe(
            listings_raw_df,
            use_container_width=True,
            hide_index=True,
        )

    with right_col:

        st.markdown("### ETL Quality Report")

        st.json(report)
