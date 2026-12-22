
import streamlit as st

from data_loader import (
    load_clean_data,
    load_no_outliers_data
)


def show():
    st.title("Data Explorer")

    dataset = st.selectbox(
        "Select Dataset",
        [
            "Clean Data",
            "Data Without Outliers"
        ]
    )

    if dataset == "Clean Data":
        df = load_clean_data()
    else:
        df = load_no_outliers_data()

    c1, c2, c3 = st.columns(3)

    c1.metric("Rows", len(df))
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.divider()

    search = st.text_input("Search Dataset")

    columns = st.multiselect(
        "Select Columns",
        df.columns.tolist(),
        default=df.columns.tolist()
    )

    if search:
        mask = df.astype(str).apply(
            lambda col: col.str.contains(
                search,
                case=False,
                regex=False,
                na=False
            )
        ).any(axis=1)

        df = df[mask]

    st.dataframe(
        df[columns],
        width="stretch",
        height=450
    )

    st.caption(f"Showing {len(df):,} records")

    st.download_button(
        label="Download CSV",
        data=df[columns].to_csv(index=False),
        file_name="filtered_properties.csv",
        mime="text/csv"
    )
