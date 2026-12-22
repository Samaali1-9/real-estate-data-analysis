
import streamlit as st
import plotly.express as px

from data_loader import (
    load_clean_data,
    load_no_outliers_data
)


def show():
    st.title("Descriptive Analysis")

    before = load_clean_data()
    after = load_no_outliers_data()

    removed = len(before) - len(after)

    percentage = (
        removed / len(before) * 100
        if len(before) else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Before", len(before))
    c2.metric("After", len(after))
    c3.metric("Removed Records", removed)
    c4.metric("Removal Rate", f"{percentage:.2f}%")

    st.divider()

    st.subheader("Descriptive Statistics")

    tab1, tab2 = st.tabs([
        "Before Outlier Removal",
        "After Outlier Removal"
    ])

    with tab1:
        st.dataframe(
            before.describe().T,
            width="stretch"
        )

    with tab2:
        st.dataframe(
            after.describe().T,
            width="stretch"
        )

    st.divider()

    st.subheader("Outlier Visualization")

    numeric_columns = [
        col for col in before.select_dtypes(
            include="number"
        ).columns
        if col in after.columns
    ]

    if not numeric_columns:
        st.warning("No common numerical features found.")
        return

    feature = st.selectbox(
        "Select Numerical Feature",
        numeric_columns
    )

    left, right = st.columns(2)

    with left:
        fig = px.box(
            before,
            y=feature,
            title="Before Outlier Removal",
            color_discrete_sequence=["#F87171"]
        )

        st.plotly_chart(fig, width="stretch")

    with right:
        fig = px.box(
            after,
            y=feature,
            title="After Outlier Removal",
            color_discrete_sequence=["#38BDF8"]
        )

        st.plotly_chart(fig, width="stretch")
