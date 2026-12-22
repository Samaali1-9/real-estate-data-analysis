
import streamlit as st
from streamlit_option_menu import option_menu
from styles import NAV_STYLES

from gui import overview
from gui import data_explorer
from gui import descriptive
from gui import prediction
from gui import eda
from gui import statistical
from gui import pca
from gui import about

# Page Configuration
st.set_page_config(
    page_title="Real Estate Analytics",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Sidebar
with st.sidebar:
    st.title("🏠 Real Estate")
    st.caption("Property Analytics System")
    st.divider()

    page = option_menu(
        menu_title=None,
        options=[
            "🏠 Overview",
            "📂 Data Explorer",
            "📋 Descriptive Analysis",
            "📊 EDA Analysis",
            "💰 Price Prediction",
            "🧪 Statistical Analysis",
            "📈 PCA Analysis",
            "ℹ️ About Project"
        ],
        icons=[""] * 8,
        default_index=0,
        styles=NAV_STYLES
    )

    st.divider()
    st.caption("Data Analysis Project")
    st.caption("Version 1.0")


# Page Navigation
# Page Navigation

if page == "🏠 Overview":
    overview.show()

elif page == "📂 Data Explorer":
    data_explorer.show()

elif page == "📋 Descriptive Analysis":
    descriptive.show()

elif page.endswith("EDA Analysis"):
    eda.show()

elif page == "💰 Price Prediction":
    prediction.show()

elif page.endswith("Statistical Analysis"):
    statistical.show()

elif page.endswith("PCA Analysis"):
    pca.show()

elif page.endswith("About Project"):
    about.show()

else:
    st.title(page)
    st.info("This section is under development.")
