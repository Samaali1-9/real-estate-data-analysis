
import streamlit as st
import plotly.express as px

from data_loader import (
    load_clean_data,
    load_no_outliers_data
)


def show():
    df = load_clean_data()
    df_filtered = load_no_outliers_data()

    removed = len(df) - len(df_filtered)

    st.title("Real Estate Analytics Dashboard")
    st.caption("Explore the factors influencing property prices.")

    st.divider()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Properties", f"{len(df):,}")
    c2.metric("Features", df.shape[1])
    c3.metric("Removed Records", removed)
    c4.metric("Remaining Properties", f"{len(df_filtered):,}")

    st.divider()

    st.subheader("Dataset Overview")

    left, right = st.columns(2)

    with left:
        fig = px.bar(
            x=["Before", "After"],
            y=[len(df), len(df_filtered)],
            title="Before and After Outlier Removal",
            labels={"x": "Dataset", "y": "Properties"},
            color_discrete_sequence=["#38BDF8"]
        )

        st.plotly_chart(fig, width="stretch")

    with right:
        numeric_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_columns:
            column = st.selectbox(
                "Select Feature",
                numeric_columns
            )

            fig = px.histogram(
                df,
                x=column,
                title=f"{column} Distribution",
                color_discrete_sequence=["#38BDF8"]
            )

            st.plotly_chart(fig, width="stretch")

    st.subheader("Project Objective")

    st.write(
        "Analyze the factors influencing real estate prices "
        "using data analysis and statistical modeling."
    )
