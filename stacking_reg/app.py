import os
import pickle
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    StackingRegressor
)
from sklearn.metrics import r2_score, mean_absolute_error

# Create model folder

os.makedirs("model", exist_ok=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "insurance.csv")
MODEL_PATH = "model/stacking_model.pkl"
PREPROCESSOR_PATH = "model/preprocessor.pkl"

# Train Model
@st.cache_resource
def train_model():

    df = pd.read_csv(DATA_PATH)

    X = df.drop("charges", axis=1)
    y = df["charges"]

    categorical_cols = [
        "sex",
        "smoker",
        "region"
    ]

    numerical_cols = [
        "age",
        "bmi",
        "children"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numerical_cols
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_cols
            )
        ]
    )

    base_models = [
        ("rf", RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )),
        ("gb", GradientBoostingRegressor(
            random_state=42
        ))
    ]

    stacking_model = StackingRegressor(
        estimators=base_models,
        final_estimator=LinearRegression()
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", stacking_model)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)

    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)

    with open(PREPROCESSOR_PATH, "wb") as f:
        pickle.dump(preprocessor, f)

    return pipeline, r2, mae


model, r2, mae = train_model()


# UI
st.title("Stacking Regressor Project")
st.subheader("Medical Insurance Cost Prediction")

st.write("Predict Insurance Charges")

st.sidebar.header("Input Features")

age = st.sidebar.slider(
    "Age",
    18,
    65,
    30
)

sex = st.sidebar.selectbox(
    "Sex",
    ["male", "female"]
)

bmi = st.sidebar.slider(
    "BMI",
    10.0,
    50.0,
    25.0
)

children = st.sidebar.slider(
    "Children",
    0,
    5,
    0
)

smoker = st.sidebar.selectbox(
    "Smoker",
    ["yes", "no"]
)

region = st.sidebar.selectbox(
    "Region",
    [
        "southwest",
        "southeast",
        "northwest",
        "northeast"
    ]
)

input_df = pd.DataFrame({
    "age": [age],
    "sex": [sex],
    "bmi": [bmi],
    "children": [children],
    "smoker": [smoker],
    "region": [region]
})

if st.button("Predict Charges"):

    prediction = model.predict(input_df)[0]

    st.success(
        f"Predicted Insurance Charge: ${prediction:,.2f}"
    )

st.divider()

st.subheader("Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric("R² Score", f"{r2:.4f}")

with col2:
    st.metric("MAE", f"{mae:.2f}")

st.divider()

st.subheader("Input Data")

st.dataframe(input_df)
