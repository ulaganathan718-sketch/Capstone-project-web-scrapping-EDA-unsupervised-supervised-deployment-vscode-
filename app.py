import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Refrigerator Price Category Predictor", layout="wide")
st.title("🧊 Refrigerator Price Category Prediction (Key Features Only)")
st.write("Predict refrigerator price category using essential specifications.")

# -------------------------
# Load model bundle
# -------------------------
model = None
scaler = None
feature_names = None

# Try tuned then default fridge model names (adjust if you saved under different names)
for path in ("best_model_tuned.pkl", "best_refrigerator_model.pkl", "best_model_bundle.pkl"):
    try:
        bundle = joblib.load(path)
        model = bundle["model"]
        scaler = bundle["scaler"]
        feature_names = bundle["features"]
        st.success(f"✅ Model loaded successfully from '{path}'")
        break
    except Exception:
        # try next
        model = None

if model is None:
    st.error("❌ Model bundle not found! Please ensure the model file (best_model_tuned.pkl or best_refrigerator_model.pkl) is present.")
    st.stop()

# -------------------------
# Price category labels
# -------------------------
price_categories = {
    0: "💰 Budget",
    1: "💵 Mid-Range",
    2: "💎 Premium"
}

# -------------------------
# Load brands (to build same encoder order)
# -------------------------
try:
    df_brands = pd.read_csv("refrigerators_detailed.csv")
    # normalize column names and ensure brand exists
    df_brands.columns = df_brands.columns.str.lower().str.replace(" ", "_")
    if "brand" not in df_brands.columns:
        st.error("❌ 'brand' column not found in refrigerators_detailed.csv")
        st.stop()
    le_brand = LabelEncoder()
    le_brand.fit(df_brands["brand"].astype(str))
    brands = list(le_brand.classes_)
except Exception as e:
    st.error(f"❌ Error loading refrigerators_detailed.csv to build brand list: {e}")
    st.stop()

# -------------------------
# User Inputs (Key Features Only)
# -------------------------
st.header("🔹 Enter Refrigerator Details")

col1, col2 = st.columns(2)

with col1:
    price = st.number_input(
        "💰 Original Price (₹)",
        min_value=1000,
        max_value=1000000,
        value=30000,
        step=500
    )
    rating = st.slider(
        "⭐ Rating (Stars)",
        min_value=1.0,
        max_value=5.0,
        value=4.0,
        step=0.1
    )

with col2:
    discount = st.slider(
        "🏷️ Discount Price (absolute value)",
        min_value=0,
        max_value=100000,
        value=5000,
        step=100
    )
    selected_brand = st.selectbox(
        "🏢 Brand",
        brands
    )

# -------------------------
# Prepare Input Data
# -------------------------
# Encode brand using the same encoder
brand_encoded = int(le_brand.transform([selected_brand])[0])

# Build input dataframe with the expected feature names
# Create a dict with possible keys then ensure we match 'feature_names' order
input_dict = {}
# common feature keys we expect: original_price, review, discount_price, brand_encoded
input_dict["original_price"] = price
input_dict["review"] = rating
# some scripts used 'discount_price' as price after discount; the model expects numeric column name present in feature_names.
# We'll set both common possibilities to the slider value; model will pick according to feature_names
input_dict["discount_price"] = discount
input_dict["brand_encoded"] = brand_encoded

# Create dataframe and ensure columns match the saved feature order
input_data = pd.DataFrame([input_dict])

# Add any missing feature columns set to 0
for col in feature_names:
    if col not in input_data.columns:
        input_data[col] = 0

# Reorder to match training
input_data = input_data[feature_names]

# -------------------------
# Prediction
# -------------------------
if st.button("🔍 Predict Price Category"):
    try:
        # Scale input (scaler from bundle)
        input_scaled = scaler.transform(input_data)
        input_scaled_df = pd.DataFrame(input_scaled, columns=feature_names)

        # Predict
        prediction = model.predict(input_scaled_df)[0]
        probabilities = None
        try:
            probabilities = model.predict_proba(input_scaled_df)[0]
            max_confidence = probabilities.max() * 100
        except Exception:
            # some estimators may not implement predict_proba
            max_confidence = None

        # Display result
        st.markdown("---")
        result_html = f"""
        <div style="background: linear-gradient(135deg, #3a7bd5 0%, #00d2ff 100%);
                    color: white; padding: 36px; border-radius: 12px; text-align: center;">
            <h2 style="margin: 0; font-size: 2.2em;">{{price_categories.get(int(prediction), 'Category')}}</h2>
            <p style="margin-top: 8px; font-size: 1em; opacity: 0.95;">Predicted Refrigerator Price Category</p>
        </div>
        """
        st.markdown(result_html, unsafe_allow_html=True)

        # Confidence metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Category", price_categories.get(int(prediction), "").split()[0])
        with col2:
            if max_confidence is not None:
                st.metric("Confidence", f"{max_confidence:.1f}%")
            else:
                st.metric("Confidence", "N/A")
        with col3:
            if max_confidence is not None:
                confidence_level = "High" if max_confidence > 70 else "Medium" if max_confidence > 50 else "Low"
            else:
                confidence_level = "Unknown"
            st.metric("Confidence Level", confidence_level)

        # Details
        st.markdown("---")
        st.markdown("### 📋 Refrigerator Specifications")

        dcol1, dcol2, dcol3, dcol4 = st.columns(4)
        with dcol1:
            st.metric("Brand", selected_brand)
        with dcol2:
            st.metric("Original Price", f"₹{price:,}")
        with dcol3:
            st.metric("Rating", f"{rating}★")
        with dcol4:
            st.metric("Discount", f"₹{discount:,}")

        # Celebration
        st.balloons()

    except Exception as e:
        st.error(f"❌ Prediction Error: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; margin-top: 20px;'>
    <p>🧊 Refrigerator Price Category Predictor</p>
    <p><small>Powered by your trained ML model</small></p>
</div>
""", unsafe_allow_html=True)
