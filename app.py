import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import shap

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# ── Load model and metadata ───────────────────────────────────────────────────
@st.cache_resource   # caches so model loads only once, not on every click
def load_model():
    model = joblib.load('model/xgb_model.pkl')
    feature_names = joblib.load('model/feature_names.pkl')
    return model, feature_names

model, feature_names = load_model()

# ── Title ─────────────────────────────────────────────────────────────────────
st.title("🏠 House Price Predictor")
st.caption("Enter house details below to get an instant price estimate — powered by XGBoost")

st.divider()

# ── Input form ────────────────────────────────────────────────────────────────
# Two columns layout — left for inputs, right for result
col1, col2 = st.columns([1.2, 1])

with col1:
    st.subheader("House Details")

    # Row 1
    c1, c2 = st.columns(2)
    with c1:
        overall_qual = st.slider(
            "Overall Quality (1-10)",
            min_value=1, max_value=10, value=6,
            help="1 = Very Poor, 10 = Excellent"
        )
    with c2:
        gr_liv_area = st.number_input(
            "Above Ground Living Area (sq ft)",
            min_value=300, max_value=6000, value=1500, step=50
        )

    # Row 2
    c3, c4 = st.columns(2)
    with c3:
        total_bsmt_sf = st.number_input(
            "Basement Area (sq ft)",
            min_value=0, max_value=3000, value=800, step=50
        )
    with c4:
        first_flr_sf = st.number_input(
            "First Floor Area (sq ft)",
            min_value=300, max_value=4000, value=1000, step=50
        )

    # Row 3
    c5, c6 = st.columns(2)
    with c5:
        year_built = st.number_input(
            "Year Built",
            min_value=1870, max_value=2024, value=1990
        )
    with c6:
        year_remod = st.number_input(
            "Year Remodelled",
            min_value=1950, max_value=2024, value=2000
        )

    # Row 4
    c7, c8 = st.columns(2)
    with c7:
        garage_cars = st.selectbox(
            "Garage Capacity (cars)", [0, 1, 2, 3, 4], index=2
        )
    with c8:
        full_bath = st.selectbox(
            "Full Bathrooms", [1, 2, 3, 4], index=1
        )

    # Row 5
    c9, c10 = st.columns(2)
    with c9:
        tot_rms = st.number_input(
            "Total Rooms Above Ground",
            min_value=2, max_value=14, value=7
        )
    with c10:
        fireplaces = st.selectbox(
            "Fireplaces", [0, 1, 2, 3], index=1
        )

    # Row 6
    c11, c12 = st.columns(2)
    with c11:
        lot_area = st.number_input(
            "Lot Area (sq ft)",
            min_value=1300, max_value=200000, value=9000, step=500
        )
    with c12:
        neighborhood = st.selectbox(
            "Neighborhood", list(range(0, 28)),
            format_func=lambda x: f"Neighborhood {x}"
        )

# ── Predict ──────────────────────────────────────────────────────────────────
with col2:
    st.subheader("Predicted Price")
    
    # 1. Calculate engineered values using raw user inputs
    calculated_age = 2026 - year_built
    calculated_remodel = 2026 - year_remod
    calculated_sf = gr_liv_area + total_bsmt_sf
    
    #  THE FIXED BLOCK:
    input_data = pd.DataFrame([{
        'OverallQual': overall_qual,
        'GrLivArea': gr_liv_area,
        'GarageCars': garage_cars,
        'TotalBsmtSF': total_bsmt_sf,
        '1stFlrSF': first_flr_sf,
        'YearBuilt': year_built,
        'YearRemodAdd': year_remod,
        'FullBath': full_bath,
        'TotRmsAbvGrd': tot_rms,          # CHANGED TO MATCH YOUR SLIDER Variable 'tot_rms'
        'Fireplaces': fireplaces,
        'LotArea': lot_area,
        'Neighborhood': neighborhood,
        'House Age': calculated_age,                 
        'Years Since Remodel': calculated_remodel,   
        'Total SF': calculated_sf                    
    }])
    
    # Ensure column order matches training
    input_data = input_data[feature_names]

    # Predict (model was trained on log price, so we exponentiate)
    log_pred = model.predict(input_data)[0]
    predicted_price = np.expm1(log_pred)

    # Display prediction
    st.metric(
        label="Estimated Sale Price",
        value=f"${predicted_price:,.0f}"
    )

    # Price range (±10% confidence band)
    low = predicted_price * 0.90
    high = predicted_price * 1.10
    st.caption(f"Likely range: ${low:,.0f} — ${high:,.0f}")

    st.divider()

    # ── What drives this price ────────────────────────────────────────────────
    st.subheader("What drives this price?")

    # Feature importance from the model
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=True).tail(8)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.barh(importance_df['Feature'], importance_df['Importance'], color='steelblue')
    ax.set_xlabel('Importance Score')
    ax.set_title('Top Feature Importances')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.divider()

    # ── Key stats ─────────────────────────────────────────────────────────────
    #  THE FIXED CODE:
    st.subheader("Your house summary")
    stat1, stat2 = st.columns(2)
    stat1.metric("Total Square Footage", f"{calculated_sf:,} sq ft")  # FIXED
    stat2.metric("House Age", f"{calculated_age} years")              # FIXED
    stat3, stat4 = st.columns(2)
    stat3.metric("Price per sq ft", f"${predicted_price/calculated_sf:,.0f}") # FIXED
    stat4.metric("Quality Rating", f"{overall_qual}/10")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Built with scikit-learn, XGBoost, SHAP and Streamlit | Ames Housing Dataset")