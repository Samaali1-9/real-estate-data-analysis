import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits

from data_loader import load_no_outliers_data


@st.cache_data
def calculate_pca(df):

    # Feature Selection
    features = df.select_dtypes(
        include=np.number
    ).drop(
        columns=["price_egp", "amenities_count"]
    )

    missing_before = features.isna().sum().sum()

    with threadpool_limits(limits=1):

        # Missing Values
        imputer = SimpleImputer(strategy="median")
        X_imputed = imputer.fit_transform(features)

        # Standardization
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_imputed)

        # Manual PCA
        covariance = np.cov(
            X_scaled,
            rowvar=False
        )

        eigenvalues, eigenvectors = np.linalg.eigh(
            covariance
        )

        order = np.argsort(eigenvalues)[::-1]

        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

        manual_variance = (
            eigenvalues / eigenvalues.sum()
        )

        # Scikit-learn PCA
        pca = PCA(svd_solver="covariance_eigh")
        X_pca = pca.fit_transform(X_scaled)

        explained = pca.explained_variance_ratio_
        cumulative = np.cumsum(explained)

        # Select Components
        threshold = 0.80

        n_components = int(
            np.searchsorted(cumulative, threshold) + 1
        )

        X_reduced = X_pca[:, :n_components]

        X_manual_reduced = (
            X_scaled @ eigenvectors[:, :n_components]
        )

        # Component Alignment
        alignment = np.abs(
            np.sum(
                eigenvectors * pca.components_.T,
                axis=0
            )
        )

        # Component Loadings
        loadings = pd.DataFrame(
            pca.components_.T
            * np.sqrt(pca.explained_variance_),
            index=features.columns,
            columns=[
                f"PC{i+1}"
                for i in range(len(explained))
            ]
        )

    comparison = pd.DataFrame({
        "Component": loadings.columns,
        "Manual PCA": manual_variance,
        "Scikit-learn PCA": explained,
        "Difference": np.abs(
            manual_variance - explained
        ),
        "Alignment": alignment
    })

    reduced_df = pd.DataFrame(
        X_reduced,
        columns=[
            f"PC{i+1}"
            for i in range(n_components)
        ]
    )

    manual_df = pd.DataFrame(
        X_manual_reduced,
        columns=reduced_df.columns
    )

    return {
        "features": features.columns.tolist(),
        "explained": explained,
        "cumulative": cumulative,
        "n_components": n_components,
        "loadings": loadings,
        "reduced": reduced_df,
        "manual_reduced": manual_df,
        "comparison": comparison,
        "missing_before": int(missing_before),
        "missing_after": int(np.isnan(X_imputed).sum()),
        "covariance": covariance
    }


def show():

    st.title("Principal Component Analysis")

    df = load_no_outliers_data()

    with st.spinner("Calculating PCA..."):

        result = calculate_pca(df)

    explained = result["explained"]
    cumulative = result["cumulative"]
    reduced = result["reduced"]
    n = result["n_components"]

    original = len(result["features"])

    retained = cumulative[n - 1] * 100

    reduction = (
        (original - n) / original
    ) * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Original Features", original)
    c2.metric("Reduced Features", n)
    c3.metric("Retained Variance", f"{retained:.2f}%")
    c4.metric("Dimension Reduction", f"{reduction:.2f}%")

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "PCA Overview",
        "Explained Variance",
        "PCA Visualization",
        "Component Analysis"
    ])

    # PCA Overview
    with tab1:

        st.subheader("Dimensionality Reduction")

        summary = pd.DataFrame({
            "Metric": [
                "Number of Properties",
                "Number of Dimensions",
                "Retained Variance (%)"
            ],
            "Before PCA": [
                len(df),
                original,
                100
            ],
            "After PCA": [
                len(reduced),
                n,
                round(retained, 2)
            ]
        })

        st.dataframe(
            summary,
            hide_index=True,
            width="stretch"
        )

        fig = px.bar(
            x=["Before PCA", "After PCA"],
            y=[original, n],
            text=[original, n],
            title="Dimensions Before and After PCA",
            labels={"x": "Stage", "y": "Dimensions"}
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        st.subheader("Reduced Dataset")

        st.dataframe(
            reduced.head(100),
            width="stretch"
        )

        with st.expander("Preprocessing Details"):

            st.write(
                "Missing values before imputation:",
                result["missing_before"]
            )

            st.write(
                "Missing values after imputation:",
                result["missing_after"]
            )

            st.write("Selected numerical features:")

            st.write(result["features"])

    # Explained Variance
    with tab2:

        variance_df = pd.DataFrame({
            "Component": [
                f"PC{i+1}"
                for i in range(original)
            ],
            "Explained Variance (%)": explained * 100,
            "Cumulative Variance (%)": cumulative * 100
        })

        fig = px.bar(
            variance_df,
            x="Component",
            y="Explained Variance (%)",
            title="Scree Plot"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        fig = px.line(
            x=np.arange(1, original + 1),
            y=cumulative * 100,
            markers=True,
            title="Cumulative Explained Variance",
            labels={
                "x": "Number of Components",
                "y": "Retained Variance (%)"
            }
        )

        fig.add_hline(
            y=80,
            line_dash="dash",
            line_color="red",
            annotation_text="80% Threshold"
        )

        fig.add_vline(
            x=n,
            line_dash="dash",
            line_color="green",
            annotation_text=f"{n} Components"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        st.dataframe(
            variance_df.round(4),
            width="stretch",
            hide_index=True
        )

    # PCA Visualization
    with tab3:

        st.subheader("Principal Component Visualization")

        plot_data = reduced.copy()

        plot_data["Category"] = df["category"].to_numpy()
        plot_data["Price"] = df["price_egp"].to_numpy()
        plot_data["Property Type"] = (
            df["property_type"].to_numpy()
        )

        category = st.selectbox(
            "Property Category",
            ["All", "buy", "rent"],
            key="pca_category"
        )

        if category != "All":

            plot_data = plot_data[
                plot_data["Category"] == category
            ]

        # Sample for faster visualization
        sample = plot_data.sample(
            min(3000, len(plot_data)),
            random_state=42
        )

        color_options = [
            "Category",
            "Property Type"
        ]

        if category != "All":
            color_options.append("Price")

        color = st.selectbox(
            "Color By",
            color_options
        )

        pc1 = st.selectbox(
            "X Component",
            reduced.columns,
            index=0
        )

        pc2 = st.selectbox(
            "Y Component",
            reduced.columns,
            index=1
        )

        labels = {
            f"PC{i+1}":
                f"PC{i+1} ({explained[i]*100:.2f}%)"
            for i in range(n)
        }

        fig = px.scatter(
            sample,
            x=pc1,
            y=pc2,
            color=color,
            opacity=0.6,
            labels=labels,
            title="2D PCA Visualization"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        pc3 = st.selectbox(
            "Z Component",
            reduced.columns,
            index=2
        )

        fig = px.scatter_3d(
            sample,
            x=pc1,
            y=pc2,
            z=pc3,
            color=color,
            labels=labels,
            title="3D PCA Visualization"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        st.caption(
            f"Displaying {len(sample):,} sampled properties. "
            "PCA was calculated using all properties."
        )

    # Component Analysis
    with tab4:

        st.subheader("Component Loadings")

        loadings = result["loadings"].iloc[:, :n]

        fig = px.imshow(
            loadings,
            color_continuous_scale="RdBu_r",
            color_continuous_midpoint=0,
            aspect="auto",
            title="PCA Component Loadings Heatmap"
        )

        fig.update_layout(height=800)

        st.plotly_chart(
            fig,
            width="stretch"
        )

        component = st.selectbox(
            "Select Principal Component",
            loadings.columns
        )

        top_features = (
            loadings[component]
            .abs()
            .nlargest(3)
        )

        top_df = pd.DataFrame({
            "Feature": top_features.index,
            "Loading": loadings.loc[
                top_features.index, component
            ].to_numpy(),
            "Absolute Loading": top_features.to_numpy()
        })

        st.subheader("Top 3 Contributing Features")

        st.dataframe(
            top_df.round(4),
            width="stretch",
            hide_index=True
        )

        st.divider()

        st.subheader("Manual PCA vs Scikit-learn PCA")

        comparison = result["comparison"]

        st.dataframe(
            comparison.round(8),
            width="stretch",
            hide_index=True
        )

        st.metric(
            "Maximum Variance Difference",
            f"{comparison['Difference'].max():.2e}"
        )

        st.caption(
            "Component signs may differ between PCA "
            "implementations without changing the "
            "explained variance."
        )

        st.subheader("PCA Validation")

        tests = {
            "Total explained variance equals 100%":
                np.isclose(explained.sum(), 1),

            "At least 80% variance retained":
                retained >= 80,

            "Minimum number of components selected":
                n == 1 or cumulative[n - 2] < 0.80,

            "All properties preserved":
                len(reduced) == len(df),

            "Reduced dimensions are correct":
                reduced.shape[1] == n,

            "No invalid values in reduced data":
                np.isfinite(reduced.to_numpy()).all(),

            "Manual and sklearn variance match":
                np.allclose(
                    comparison["Manual PCA"],
                    comparison["Scikit-learn PCA"]
                )
        }

        for name, passed in tests.items():

            if passed:
                st.success(f"PASS - {name}")

            else:
                st.error(f"FAIL - {name}")