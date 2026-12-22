import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from streamlit.testing.v1 import AppTest

PAGES = {
    "Overview": "overview",
    "Data Explorer": "data_explorer",
    "Descriptive Analysis": "descriptive",
    "EDA Analysis": "eda",
    "Price Prediction": "prediction",
    "Statistical Analysis": "statistical",
    "PCA Analysis": "pca",
    "About Project": "about"
}

passed = 0
failed = 0
failed_pages = []

print("\n===== FINAL GUI TESTING =====\n")

for name, module in PAGES.items():

    print(f"Testing: {name}", flush=True)

    try:

        source = f"""
import streamlit as st
from gui import {module}

st.set_page_config(layout="wide")
{module}.show()
"""

        app = AppTest.from_string(
            source,
            default_timeout=120
        )

        app.run()

        if len(app.exception) > 0:

            raise RuntimeError(
                "; ".join(
                    str(error.message)
                    for error in app.exception
                )
            )

        if len(app.error) > 0:

            raise RuntimeError(
                "; ".join(
                    str(error.value)
                    for error in app.error
                )
            )

        print(f"[PASS] {name}\n")
        passed += 1

    except Exception as error:

        print(f"[FAIL] {name}")
        print(f"Reason: {error}\n")

        failed += 1
        failed_pages.append(name)

print("===== FINAL GUI TEST RESULTS =====")

print(f"Total Pages: {len(PAGES)}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")
print(f"Success Rate: {passed / len(PAGES) * 100:.2f}%")

if failed == 0:
    print("\nALL GUI PAGE RENDERING TESTS PASSED")
else:
    print("\nFAILED PAGES:")
    for page in failed_pages:
        print(f"- {page}")

sys.exit(1 if failed else 0)
