"""Streamlit web UI for predicting California house prices.

Run from the project root:
    streamlit run app.py
"""

import re

import streamlit as st

import config
from src.predict import load_model, predict_price


st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered",
)


@st.cache_resource
def get_model():
    """Load the trained Pipeline once and cache it across user interactions."""
    return load_model(config.MODEL_PATH)


def read_test_r2(default_r2: str = "0.6441") -> str:
    """Read the test-set R^2 score from reports/metrics.txt if available."""
    if config.METRICS_PATH.exists():
        content = config.METRICS_PATH.read_text(encoding="utf-8")
        match = re.search(r"R2:\s*([0-9.]+)", content)
        if match:
            return match.group(1)
    return default_r2


def main() -> None:
    """Render the Streamlit prediction interface."""
    st.title("California House Price Predictor")
    st.write(
        "Enter property and neighborhood details in the sidebar to estimate the "
        "median house price using our trained machine learning model."
    )

    try:
        model = get_model()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    # Collect feature inputs in the sidebar using shared bounds from config.py
    st.sidebar.header("Property Features")
    user_features: dict[str, float] = {}

    for feat in config.SELECTED_FEATURES:
        spec = config.FEATURE_SPECS[feat]
        user_features[feat] = st.sidebar.number_input(
            label=spec["label"],
            min_value=float(spec["min"]),
            max_value=float(spec["max"]),
            value=float(spec["default"]),
            step=float(spec["step"]),
            help=spec["help"],
        )

    predict_clicked = st.sidebar.button("Predict price", type="primary", use_container_width=True)

    st.subheader("Selected Input Summary")
    cols = st.columns(3)
    for idx, feat in enumerate(config.SELECTED_FEATURES):
        cols[idx % 3].metric(label=feat, value=f"{user_features[feat]:.2f}")

    if predict_clicked:
        try:
            predicted_usd = predict_price(user_features, model=model)
            st.success(f"Estimated Median House Price: **${predicted_usd:,.0f}**")
        except (TypeError, ValueError) as exc:
            st.error(f"Invalid input: {exc}")
    else:
        st.info("Adjust the inputs in the sidebar and click **Predict price** to get an estimate.")

    r2_score_str = read_test_r2()
    st.divider()
    st.caption(
        f"**Model note:** This app uses a scikit-learn `StandardScaler` + "
        f"`LinearRegression` pipeline trained on 6 selected features from the "
        f"California Housing dataset (test-set $R^2 = {r2_score_str}$)."
    )


if __name__ == "__main__":
    main()
