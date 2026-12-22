
import pandas as pd
import streamlit as st
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


@st.cache_data
def load_clean_data():
    return pd.read_csv(BASE_DIR / "clean_data.csv")


@st.cache_data
def load_no_outliers_data():
    return pd.read_csv(BASE_DIR / "clean_no_outliers.csv")
