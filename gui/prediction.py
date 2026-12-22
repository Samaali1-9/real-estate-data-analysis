
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "price_model.joblib")


@st.cache_data
def load_properties():
    df = pd.read_csv(BASE_DIR / "engineered_data.csv")
    return df[df["category"] == "buy"]


def get_options(df, column):
    return sorted(df[column].dropna().unique().tolist())


def show():

    st.title("🏠 Property Price Prediction")

    st.caption(
        "Estimate the selling price of a property in Egypt."
    )

    model = load_model()
    df = load_properties()

    st.divider()

    # Property Details
    st.subheader("Property Details")

    col1, col2 = st.columns(2)

    with col1:

        area = st.number_input(
            "Area (m²)",
            min_value=25.0,
            max_value=1754.0,
            value=180.0,
            step=5.0
        )

        bedrooms = st.number_input(
            "Bedrooms",
            min_value=0,
            max_value=7,
            value=3
        )

        bathrooms = st.number_input(
            "Bathrooms",
            min_value=1,
            max_value=7,
            value=2
        )

        amenities = st.slider(
            "Amenities Count",
            min_value=0,
            max_value=18,
            value=10
        )

    with col2:

        property_type = st.selectbox(
            "Property Type",
            get_options(df, "property_type")
        )

        completion = st.selectbox(
            "Completion Status",
            get_options(df, "completion_status")
        )

        furnished = st.selectbox(
            "Furnished",
            get_options(df, "furnished")
        )

        payment = st.selectbox(
            "Payment Method",
            get_options(df, "payment_method")
        )

    st.divider()

    # Property Location
    st.subheader("Property Location")

    col3, col4 = st.columns(2)

    with col3:

        city = st.selectbox(
            "City",
            get_options(df, "city")
        )

        city_data = df[df["city"] == city]

        town = st.selectbox(
            "Town",
            get_options(city_data, "town")
        )

        town_data = city_data[
            city_data["town"] == town
        ]

    with col4:

        district = st.selectbox(
            "District",
            get_options(town_data, "district")
        )

        district_data = town_data[
            town_data["district"] == district
        ]

        subdistrict = st.selectbox(
            "Subdistrict",
            get_options(district_data, "subdistrict")
        )

    st.divider()

    # Model Input
    input_data = pd.DataFrame([{
        "area_sqm": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "amenities_count": amenities,
        "city": city,
        "town": town,
        "district": district,
        "subdistrict": subdistrict,
        "property_type": property_type,
        "completion_status": completion,
        "furnished": furnished,
        "payment_method": payment
    }])

    # Prediction
    if st.button(
        "Predict Property Price",
        type="primary",
        width="stretch"
    ):

        try:

            features = list(model.feature_names_in_)

            prediction = float(
                model.predict(input_data[features])[0]
            )

            if not np.isfinite(prediction) or prediction <= 0:
                st.error("The model returned an invalid price.")
                return

            st.divider()

            with st.container(border=True):

                st.metric(
                    "Estimated Selling Price",
                    f"{prediction:,.0f} EGP"
                )

                st.caption(
                    "This is an estimated price, "
                    "not an official property valuation."
                )

            with st.expander("Property Summary"):

                st.dataframe(
                    input_data.T,
                    width="stretch"
                )

        except Exception as e:
            st.error(f"Prediction failed: {e}")

    # Model Performance
    st.divider()

    st.subheader("Model Performance")

    m1, m2, m3 = st.columns(3)

    m1.metric("R² Score", "0.6503")
    m2.metric("MAE", "5.03M EGP")
    m3.metric("RMSE", "10.17M EGP")

    st.caption(
        "Evaluation based on 3,701 held-out properties."
    )
