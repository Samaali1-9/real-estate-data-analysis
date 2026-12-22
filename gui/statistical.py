import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from scipy import stats
from data_loader import load_no_outliers_data


def qq_plot(data, title):

    (theoretical, observed), (slope, intercept, _) = (
        stats.probplot(data, dist="norm")
    )

    fig = px.scatter(
        x=theoretical,
        y=observed,
        title=title,
        labels={
            "x": "Theoretical Quantiles",
            "y": "Observed Quantiles"
        }
    )

    fig.add_scatter(
        x=theoretical,
        y=slope * theoretical + intercept,
        mode="lines",
        name="Normal Reference",
        line=dict(color="red")
    )

    return fig


def show():

    st.title("Statistical Analysis")

    st.caption(
        "Probability and hypothesis testing for sale properties."
    )

    df = load_no_outliers_data()

    data = df[df["category"] == "buy"].copy()

    price_limit = data["price_egp"].median()
    area_limit = data["area_sqm"].median()

    data["High_Price"] = np.where(
        data["price_egp"] > price_limit,
        "Yes",
        "No"
    )

    area_data = data.dropna(
        subset=["area_sqm"]
    ).copy()

    area_data["Large_Area"] = np.where(
        area_data["area_sqm"] > area_limit,
        "Yes",
        "No"
    )

    probability = (
        data["High_Price"] == "Yes"
    ).mean()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Sale Listings", f"{len(data):,}")

    c2.metric(
        "Price Threshold",
        f"{price_limit:,.0f} EGP"
    )

    c3.metric(
        "Area Threshold",
        f"{area_limit:,.0f} m²"
    )

    c4.metric(
        "High Price Probability",
        f"{probability:.2%}"
    )

    st.divider()

    tab1, tab2, tab3 = st.tabs([
        "Probability Analysis",
        "Distributions & Assumptions",
        "Hypothesis Testing"
    ])

    # Probability Analysis
    with tab1:

        st.subheader("Conditional Probability by City")

        location_table = pd.crosstab(
            data["city"],
            data["High_Price"]
        )

        location_prob = location_table.div(
            location_table.sum(axis=1),
            axis=0
        )

        city_prob = (
            location_prob["Yes"]
            .rename("Probability")
            .reset_index()
        )

        city_prob["Listings"] = (
            city_prob["city"]
            .map(location_table.sum(axis=1))
        )

        fig = px.bar(
            city_prob.sort_values("Probability"),
            x="Probability",
            y="city",
            orientation="h",
            hover_data=["Listings"],
            title="P(High Price | City)"
        )

        fig.update_xaxes(
            tickformat=".0%",
            range=[0, 1]
        )

        st.plotly_chart(fig, width="stretch")

        st.dataframe(
            location_prob.style.format("{:.2%}"),
            width="stretch"
        )

        st.caption(
            "Probabilities for cities with few listings "
            "should be interpreted cautiously."
        )

        st.divider()

        st.subheader("Conditional Probability by Area")

        area_table = pd.crosstab(
            area_data["Large_Area"],
            area_data["High_Price"]
        )

        area_prob = area_table.div(
            area_table.sum(axis=1),
            axis=0
        )

        left, right = st.columns(2)

        left.metric(
            "P(High Price | Large Area)",
            f"{area_prob.loc['Yes', 'Yes']:.2%}"
        )

        right.metric(
            "P(High Price | Not Large Area)",
            f"{area_prob.loc['No', 'Yes']:.2%}"
        )

        st.dataframe(
            area_prob.style.format("{:.2%}"),
            width="stretch"
        )

        st.caption(
            f"Missing areas excluded: "
            f"{len(data) - len(area_data):,} | "
            f"Listings used: {len(area_data):,}"
        )

    # Geographic groups

    group_a = data[
        data["city"].isin(["Cairo", "Giza"])
    ]["price_egp"]

    group_b = data[
        data["city"].isin(["North Coast", "Red Sea"])
    ]["price_egp"]

    alpha = 0.05

    # Distributions and Assumptions
    with tab2:

        st.subheader("Price Distributions")

        scale = st.radio(
            "Price Scale",
            ["Original Price", "Log Price"],
            horizontal=True
        )

        if scale == "Log Price":
            plot_a = np.log(group_a)
            plot_b = np.log(group_b)
        else:
            plot_a = group_a
            plot_b = group_b

        left, right = st.columns(2)

        with left:

            fig = px.histogram(
                x=plot_a,
                nbins=40,
                title="Cairo / Giza"
            )

            st.plotly_chart(
                fig, width="stretch"
            )

        with right:

            fig = px.histogram(
                x=plot_b,
                nbins=40,
                title="North Coast / Red Sea"
            )

            st.plotly_chart(
                fig, width="stretch"
            )

        st.divider()

        st.subheader("Normality Analysis")

        left, right = st.columns(2)

        with left:

            st.plotly_chart(
                qq_plot(group_a, "Q-Q: Cairo / Giza"),
                width="stretch"
            )

        with right:

            st.plotly_chart(
                qq_plot(
                    group_b,
                    "Q-Q: North Coast / Red Sea"
                ),
                width="stretch"
            )

        sample_a = group_a.sample(
            min(5000, len(group_a)),
            random_state=42
        )

        sample_b = group_b.sample(
            min(5000, len(group_b)),
            random_state=42
        )

        shapiro_a = stats.shapiro(sample_a)
        shapiro_b = stats.shapiro(sample_b)

        levene = stats.levene(group_a, group_b)

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Shapiro P-value (A)",
            f"{shapiro_a.pvalue:.3e}"
        )

        c2.metric(
            "Shapiro P-value (B)",
            f"{shapiro_b.pvalue:.3e}"
        )

        c3.metric(
            "Levene P-value",
            f"{levene.pvalue:.3e}"
        )

        if (
            shapiro_a.pvalue < alpha
            or shapiro_b.pvalue < alpha
        ):
            st.warning("Evidence of non-normality.")
        else:
            st.info("Normality was not rejected.")

        if levene.pvalue < alpha:
            st.warning("Evidence of unequal variances.")
        else:
            st.info("Equal variances were not rejected.")

    # Hypothesis Testing
    with tab3:

        st.subheader("Welch's Independent T-test")

        st.warning(
            "This is an exploratory geographic comparison, "
            "not an Urban vs Rural classification. "
            "Instructor approval is required."
        )

        st.markdown("""
        **Null Hypothesis (H₀):**
        Mean sale prices are equal between both groups.

        **Alternative Hypothesis (H₁):**
        Mean sale prices differ between both groups.

        **Significance Level:** α = 0.05
        """)

        summary = pd.DataFrame({
            "Group": [
                "Cairo / Giza",
                "North Coast / Red Sea"
            ],
            "Listings": [
                len(group_a),
                len(group_b)
            ],
            "Mean Price (EGP)": [
                group_a.mean(),
                group_b.mean()
            ]
        })

        st.dataframe(
            summary,
            width="stretch",
            hide_index=True
        )

        t_stat, p_value = stats.ttest_ind(
            group_a,
            group_b,
            equal_var=False
        )

        difference = group_a.mean() - group_b.mean()

        c1, c2, c3 = st.columns(3)

        c1.metric("T-statistic", f"{t_stat:.4f}")

        c2.metric("P-value", f"{p_value:.3e}")

        c3.metric(
            "Mean Difference (A - B)",
            f"{difference:,.0f} EGP"
        )

        if p_value < alpha:

            st.success(
                "Reject H₀: Evidence of a statistically "
                "significant difference in mean sale prices."
            )

        else:

            st.info(
                "Fail to reject H₀: Insufficient evidence "
                "of a difference in mean sale prices."
            )

        st.divider()

        st.subheader("Log-price Sensitivity Analysis")

        log_t, log_p = stats.ttest_ind(
            np.log(group_a),
            np.log(group_b),
            equal_var=False
        )

        left, right = st.columns(2)

        left.metric("Log T-statistic", f"{log_t:.4f}")
        right.metric("Log P-value", f"{log_p:.3e}")

        if log_p < alpha:
            st.success("Reject H₀ for mean log prices.")
        else:
            st.info("Fail to reject H₀ for mean log prices.")

        st.caption(
            "Statistical significance does not establish "
            "causation or practical importance."
        )