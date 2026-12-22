import sys
import math
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd
import joblib

from streamlit.testing.v1 import AppTest


def open_page(module):

    source = f"""
import streamlit as st
from gui import {module}

st.set_page_config(layout="wide")
{module}.show()
"""

    return AppTest.from_string(
        source,
        default_timeout=120
    ).run()


def check_errors(app):

    assert len(app.exception) == 0, str(app.exception)
    assert len(app.error) == 0, str(app.error)


def widget(elements, label):

    return next(
        item for item in elements
        if item.label == label
    )


def metric(app, label):

    return widget(app.metric, label).value


def test_data_explorer():

    app = open_page("data_explorer")

    check_errors(app)

    assert int(metric(app, "Rows").replace(",", "")) == 37445

    widget(
        app.selectbox,
        "Select Dataset"
    ).select("Data Without Outliers").run()

    check_errors(app)

    assert int(metric(app, "Rows").replace(",", "")) == 37364

    widget(
        app.multiselect,
        "Select Columns"
    ).set_value(
        ["city", "price_egp"]
    ).run()

    check_errors(app)

    assert list(app.dataframe[0].value.columns) == [
        "city", "price_egp"
    ]

    widget(
        app.text_input,
        "Search Dataset"
    ).set_value("Cairo").run()

    check_errors(app)

    assert 0 < len(app.dataframe[0].value) < 37364

    widget(
        app.text_input,
        "Search Dataset"
    ).set_value("ZZZ_PROPERTY_NOT_FOUND_123").run()

    check_errors(app)

    assert len(app.dataframe[0].value) == 0


def test_descriptive():

    app = open_page("descriptive")

    widget(
        app.selectbox,
        "Select Numerical Feature"
    ).select("price_egp").run()

    check_errors(app)

    assert int(
        metric(app, "Removed Records").replace(",", "")
    ) == 81


def test_eda():

    app = open_page("eda")

    widget(
        app.radio,
        "Property Category"
    ).set_value("rent").run()

    check_errors(app)

    assert int(
        metric(app, "Total Listings").replace(",", "")
    ) == 18796

    widget(
        app.selectbox,
        "Correlation Method"
    ).select("spearman").run()

    check_errors(app)

    corr = next(
        item.value for item in app.metric
        if "Correlation" in item.label
    )

    assert math.isclose(
        float(corr),
        0.65,
        abs_tol=0.01
    )

    widget(
        app.checkbox,
        "Use Logarithmic Scale"
    ).set_value(False).run()

    check_errors(app)

    widget(
        app.radio,
        "Property Category"
    ).set_value("buy").run()

    check_errors(app)

    assert int(
        metric(app, "Total Listings").replace(",", "")
    ) == 18568


def check_prediction(app):

    model = joblib.load(
        BASE_DIR / "price_model.joblib"
    )

    values = {

        "area_sqm":
            app.number_input[0].value,

        "bedrooms":
            widget(app.number_input, "Bedrooms").value,

        "bathrooms":
            widget(app.number_input, "Bathrooms").value,

        "amenities_count":
            widget(app.slider, "Amenities Count").value,

        "city":
            widget(app.selectbox, "City").value,

        "town":
            widget(app.selectbox, "Town").value,

        "district":
            widget(app.selectbox, "District").value,

        "subdistrict":
            widget(app.selectbox, "Subdistrict").value,

        "property_type":
            widget(app.selectbox, "Property Type").value,

        "completion_status":
            widget(app.selectbox, "Completion Status").value,

        "furnished":
            widget(app.selectbox, "Furnished").value,

        "payment_method":
            widget(app.selectbox, "Payment Method").value
    }

    X = pd.DataFrame([values])

    expected = float(
        model.predict(X[list(model.feature_names_in_)])[0]
    )

    widget(
        app.button,
        "Predict Property Price"
    ).click().run()

    check_errors(app)

    prediction = metric(
        app,
        "Estimated Selling Price"
    )

    actual = float(
        prediction.replace(" EGP", "").replace(",", "")
    )

    assert np.isfinite(actual)
    assert actual > 0
    assert math.isclose(actual, expected, abs_tol=1)

    return actual


def test_prediction():

    app = open_page("prediction")

    check_errors(app)

    widget(
        app.selectbox, "City"
    ).select("Cairo").run()

    widget(
        app.selectbox, "Town"
    ).select("New Cairo City").run()

    widget(
        app.selectbox, "District"
    ).select("The 5th Settlement").run()

    widget(
        app.selectbox, "Subdistrict"
    ).select("5th Settlement Compounds").run()

    app.number_input[0].set_value(180.0).run()

    widget(
        app.number_input, "Bedrooms"
    ).set_value(3).run()

    normal_price = check_prediction(app)

    print(
        f"Normal Property: {normal_price:,.0f} EGP"
    )

    app.number_input[0].set_value(65.0).run()

    widget(
        app.number_input, "Bedrooms"
    ).set_value(0).run()

    widget(
        app.number_input, "Bathrooms"
    ).set_value(1).run()

    studio_price = check_prediction(app)

    print(
        f"Studio Property: {studio_price:,.0f} EGP"
    )


def test_statistical():

    app = open_page("statistical")

    widget(
        app.radio,
        "Price Scale"
    ).set_value("Log Price").run()

    check_errors(app)

    assert int(
        metric(app, "Sale Listings").replace(",", "")
    ) == 18568

    p_value = float(metric(app, "P-value"))

    assert 0 <= p_value <= 1


def test_pca():

    app = open_page("pca")

    widget(
        app.selectbox,
        "Property Category"
    ).select("buy").run()

    widget(
        app.selectbox,
        "Color By"
    ).select("Price").run()

    widget(
        app.selectbox,
        "X Component"
    ).select("PC2").run()

    check_errors(app)

    assert int(
        metric(app, "Original Features")
    ) == 27

    assert int(
        metric(app, "Reduced Features")
    ) == 13

    assert float(
        metric(app, "Retained Variance").replace("%", "")
    ) >= 80

    assert len(app.success) == 7


tests = {
    "Data Explorer Filters": test_data_explorer,
    "Descriptive Feature Selection": test_descriptive,
    "EDA Interactions": test_eda,
    "Price Prediction": test_prediction,
    "Statistical Interactions": test_statistical,
    "PCA Interactions": test_pca
}

passed = 0
failed = 0

print("\n===== USER INTERACTION TESTING =====\n")

for name, test in tests.items():

    try:
        test()
        print(f"[PASS] {name}\n")
        passed += 1

    except Exception as error:
        print(f"[FAIL] {name}")
        print(f"Reason: {type(error).__name__}: {error}\n")
        failed += 1

print("===== INTERACTION TEST RESULTS =====")

print(f"Total Tests: {len(tests)}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")
print(f"Success Rate: {passed / len(tests) * 100:.2f}%")

sys.exit(1 if failed else 0)
