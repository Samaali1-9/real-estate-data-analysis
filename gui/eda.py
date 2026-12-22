import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

from pathlib import Path
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from data_loader import load_no_outliers_data

BASE_DIR = Path(__file__).resolve().parent.parent


@st.cache_data
def evaluate_model():

    model = joblib.load(BASE_DIR / "price_model.joblib")

    X = pd.read_csv(
        BASE_DIR / "X_test.csv",
        index_col="row_id"
    )

    y = pd.read_csv(
        BASE_DIR / "y_test.csv",
        index_col="row_id"
    )

    if not X.index.is_unique or not y.index.is_unique:
        raise ValueError("Duplicate test row IDs.")

    if set(X.index) != set(y.index):
        raise ValueError("Test row IDs do not match.")

    actual = y.loc[X.index, "price_egp"]
    features = list(model.feature_names_in_)

    predicted = model.predict(X[features])

    results = pd.DataFrame({
        "Actual": actual.to_numpy(),
        "Predicted": predicted
    })

    results["Residual"] = (
        results["Actual"] - results["Predicted"]
    )

    results["Log Residual"] = (
        np.log(results["Actual"])
        - np.log(results["Predicted"])
    )

    return results


def show():

    st.title("Exploratory Data Analysis")

    df = load_no_outliers_data()

    tab1, tab2, tab3, tab4 = st.tabs([
        "Location Analysis",
        "Property Features",
        "Correlation Analysis",
        "Model Evaluation"
    ])

    # Location Analysis
    with tab1:

        category = st.radio(
            "Property Category",
            ["buy", "rent"],
            horizontal=True,
            key="eda_category"
        )

        data = df[df["category"] == category]

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Listings", f"{len(data):,}")

        c2.metric(
            "Median Price",
            f"{data['price_egp'].median():,.0f} EGP"
        )

        c3.metric(
            "Median Area",
            f"{data['area_sqm'].median():,.0f} m²"
        )

        st.divider()

        cities = (
            data.groupby("city")
            .agg(
                Listings=("price_egp", "size"),
                Median_Price=("price_egp", "median")
            )
            .reset_index()
        )

        left, right = st.columns(2)

        with left:

            fig = px.bar(
                cities.sort_values(
                    "Listings",
                    ascending=False
                ),
                x="city",
                y="Listings",
                title="Listings by City"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        with right:

            eligible = cities[
                cities["Listings"] >= 30
            ]

            fig = px.bar(
                eligible.sort_values(
                    "Median_Price",
                    ascending=False
                ),
                x="city",
                y="Median_Price",
                title="Median Price by City (30+ Listings)"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        towns = (
            data.groupby("town")
            .agg(
                Listings=("price_egp", "size"),
                Median_Price=("price_egp", "median")
            )
            .reset_index()
        )

        towns = towns[towns["Listings"] >= 100]

        fig = px.bar(
            towns.sort_values("Median_Price"),
            x="Median_Price",
            y="town",
            orientation="h",
            title="Median Price by Town (100+ Listings)"
        )

        st.plotly_chart(fig, width="stretch")

    # Property Features
    with tab2:

        st.subheader("Area vs Price")

        area_data = data.dropna(subset=["area_sqm"])

        sample = area_data.sample(
            min(3000, len(area_data)),
            random_state=42
        )

        log_scale = st.checkbox(
            "Use Logarithmic Scale",
            value=True
        )

        fig = px.scatter(
            sample,
            x="area_sqm",
            y="price_egp",
            color="property_type",
            log_x=log_scale,
            log_y=log_scale,
            opacity=0.5,
            labels={
                "area_sqm": "Area (m²)",
                "price_egp": "Price (EGP)"
            }
        )

        st.plotly_chart(fig, width="stretch")

        st.caption(
            "Listings with unknown area are excluded "
            "from this chart."
        )

        left, right = st.columns(2)

        with left:

            bedrooms = (
                data.groupby("bedrooms")["price_egp"]
                .median()
                .reset_index()
            )

            fig = px.bar(
                bedrooms,
                x="bedrooms",
                y="price_egp",
                title="Median Price by Bedrooms"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        with right:

            bathrooms = (
                data.groupby("bathrooms")["price_egp"]
                .agg(["count", "median"])
                .reset_index()
            )

            bathrooms = bathrooms[
                bathrooms["count"] >= 30
            ]

            fig = px.bar(
                bathrooms,
                x="bathrooms",
                y="median",
                title="Median Price by Bathrooms"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

    # Correlation Analysis
    with tab3:

        st.subheader("Correlation Heatmap")

        features = [
            "area_sqm",
            "bedrooms",
            "bathrooms",
            "images_count",
            "listing_age_days",
            "amenities_count",
            "price_egp"
        ]

        method = st.selectbox(
            "Correlation Method",
            ["pearson", "spearman"]
        )

        corr = data[features].corr(method=method)

        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1
        )

        st.plotly_chart(fig, width="stretch")

        st.metric(
            "Area–Price Correlation",
            f"{corr.loc['area_sqm', 'price_egp']:.2f}"
        )

        st.caption(
            "Correlation measures association, "
            "not causation."
        )

    # Model Evaluation
    with tab4:

        st.subheader("Regression Model Performance")

        st.caption(
            "Evaluation on unseen sale-property test data."
        )

        try:
            results = evaluate_model()

        except (FileNotFoundError, ValueError) as error:
            st.error(str(error))
            return

        actual = results["Actual"]
        predicted = results["Predicted"]

        r2 = r2_score(actual, predicted)

        mae = mean_absolute_error(
            actual, predicted
        )

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        median_error = np.median(
            np.abs(actual - predicted) / actual
        ) * 100

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("R² Score", f"{r2:.4f}")
        c2.metric("MAE", f"{mae / 1e6:.2f}M EGP")
        c3.metric("RMSE", f"{rmse / 1e6:.2f}M EGP")
        c4.metric("Median Error", f"{median_error:.2f}%")

        fig = px.scatter(
            results,
            x="Actual",
            y="Predicted",
            log_x=True,
            log_y=True,
            title="Actual vs Predicted Prices",
            opacity=0.4
        )

        low = results[["Actual", "Predicted"]].min().min()
        high = results[["Actual", "Predicted"]].max().max()

        fig.add_scatter(
            x=[low, high],
            y=[low, high],
            mode="lines",
            name="Perfect Prediction",
            line=dict(color="red", dash="dash")
        )

        st.plotly_chart(fig, width="stretch")

        fig = px.histogram(
            results,
            x="Log Residual",
            nbins=60,
            title="Log Residual Distribution"
        )

        fig.add_vline(x=0, line_dash="dash")

        st.plotly_chart(fig, width="stretch")

        st.info(
            "This model predicts sale prices only. "
            "Predictions are estimates, not exact valuations."
        )