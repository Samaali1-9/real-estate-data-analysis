import streamlit as st
import pandas as pd

from data_loader import (
    load_clean_data,
    load_no_outliers_data
)


def show():

    st.title("About Project")

    before = load_clean_data()
    after = load_no_outliers_data()

    st.subheader("Real Estate Analytics System")

    st.write("""
    This project analyzes real estate listings in Egypt
    to understand the factors influencing property prices,
    identify market patterns, and estimate property
    sale prices using machine learning.
    """)

    st.divider()

    st.subheader("Dataset Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Cleaned Listings", f"{len(before):,}")
    c2.metric("Final Listings", f"{len(after):,}")
    c3.metric("Dataset Features", after.shape[1])

    st.divider()

    st.subheader("Project Objectives")

    st.markdown("""
    - Clean and preprocess real estate data.
    - Detect and handle outliers.
    - Explore property price patterns.
    - Perform feature engineering.
    - Develop and evaluate a regression model.
    - Conduct probability and hypothesis testing.
    - Apply Principal Component Analysis.
    - Integrate all results into an interactive dashboard.
    """)

    st.divider()

    st.subheader("Project Team")

    team = pd.DataFrame({
        "Member": [
            "Sama",
            "Salma",
            "Mariam",
            "Moaz",
            "Adham",
            "Zeyad",
            "Youssef",
            "Ahmed"
        ],
        "Responsibility": [
            "Data Collection & Preprocessing",
            "Outliers & Descriptive Analysis",
            "EDA & Regression Evaluation",
            "Feature Engineering & Regression",
            "Probability & Hypothesis Testing",
            "PCA Implementation",
            "PCA Evaluation & Visualization",
            "GUI & Final Integration"
        ]
    })

    st.dataframe(
        team,
        hide_index=True,
        width="stretch"
    )

    st.divider()

    st.subheader("Technologies Used")

    technologies = [
        "Python",
        "Pandas",
        "NumPy",
        "SciPy",
        "Scikit-learn",
        "Plotly",
        "Matplotlib",
        "Seaborn",
        "Streamlit",
        "Jupyter Notebook",
        "Git & GitHub"
    ]

    st.write(" • ".join(technologies))

    st.divider()

    st.subheader("Project Limitations")

    st.markdown("""
    - Predictions are limited to sale properties.
    - Prices represent advertised asking prices.
    - Some property areas are unknown.
    - Predictions are estimates, not exact valuations.
    - Dataset coverage varies across locations.
    - The dataset has no verified urban/rural classification.
    """)

    st.divider()

    st.link_button(
        "View GitHub Repository",
        "https://github.com/Samaali1-9/real-estate-data-analysis"
    )