import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction System")

st.write(
    "Predict whether a customer is likely to leave "
    "a subscription service using machine learning."
)


# Generate sample customer data
@st.cache_data
def generate_dataset(n_samples=1500):

    np.random.seed(42)

    data = pd.DataFrame({
        "Age": np.random.randint(18, 70, n_samples),
        "Tenure": np.random.randint(1, 73, n_samples),
        "MonthlyCharges": np.random.uniform(
            20, 120, n_samples
        ),
        "Contract": np.random.choice(
            ["Month-to-month", "One year", "Two year"],
            n_samples,
            p=[0.55, 0.30, 0.15]
        ),
        "InternetService": np.random.choice(
            ["DSL", "Fiber optic", "No"],
            n_samples,
            p=[0.35, 0.45, 0.20]
        ),
        "PaymentMethod": np.random.choice(
            [
                "Electronic check",
                "Bank transfer",
                "Credit card",
                "Mailed check"
            ],
            n_samples
        ),
        "SupportCalls": np.random.randint(
            0, 8, n_samples
        )
    })

    data["TotalCharges"] = (
        data["MonthlyCharges"] * data["Tenure"]
        + np.random.normal(0, 200, n_samples)
    ).clip(lower=0)

    churn_score = (
        0.8 * (
            data["Contract"] == "Month-to-month"
        ).astype(int)
        + 0.5 * (
            data["InternetService"] == "Fiber optic"
        ).astype(int)
        + 0.35 * (
            data["SupportCalls"] >= 4
        ).astype(int)
        + 0.25 * (
            data["MonthlyCharges"] > 80
        ).astype(int)
        - 0.7 * (
            data["Tenure"] > 36
        ).astype(int)
        - 0.4 * (
            data["Contract"] == "Two year"
        ).astype(int)
        + np.random.normal(0, 0.6, n_samples)
    )

    probability = 1 / (1 + np.exp(-churn_score))

    data["Churn"] = (
        np.random.random(n_samples)
        < probability * 0.65
    ).astype(int)

    return data


data = generate_dataset()


# Dataset preview
with st.expander("📋 View Dataset"):
    st.dataframe(
        data.head(20),
        use_container_width=True
    )


# Features
features = [
    "Age",
    "Tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "InternetService",
    "PaymentMethod",
    "SupportCalls"
]

X = data[features]
y = data["Churn"]


# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Preprocessing
numeric_features = [
    "Age",
    "Tenure",
    "MonthlyCharges",
    "TotalCharges",
    "SupportCalls"
]

categorical_features = [
    "Contract",
    "InternetService",
    "PaymentMethod"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numeric_features
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ]
)


# Random Forest
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=150,
                max_depth=10,
                random_state=42,
                class_weight="balanced"
            )
        )
    ]
)


# Train model
model.fit(X_train, y_train)


# Predictions
predictions = model.predict(X_test)


# Metrics
accuracy = accuracy_score(
    y_test,
    predictions
)

precision = precision_score(
    y_test,
    predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    zero_division=0
)


# Model performance
st.subheader("📈 Model Performance")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%"
    )

with col2:
    st.metric(
        "Precision",
        f"{precision * 100:.2f}%"
    )

with col3:
    st.metric(
        "Recall",
        f"{recall * 100:.2f}%"
    )

with col4:
    st.metric(
        "F1 Score",
        f"{f1 * 100:.2f}%"
    )


# Confusion matrix
st.subheader("🔎 Confusion Matrix")

cm = confusion_matrix(
    y_test,
    predictions
)

fig, ax = plt.subplots(
    figsize=(5, 4)
)

ax.imshow(cm)

ax.set_title(
    "Customer Churn Confusion Matrix"
)

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(
    ["No Churn", "Churn"]
)

ax.set_yticklabels(
    ["No Churn", "Churn"]
)

for i in range(2):
    for j in range(2):
        ax.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

st.pyplot(fig)


# Customer prediction
st.divider()

st.header("🔮 Predict Customer Churn")

col1, col2 = st.columns(2)

with col1:

    input_age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=35
    )

    input_tenure = st.number_input(
        "Tenure (months)",
        min_value=1,
        max_value=100,
        value=12
    )

    input_monthly = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        max_value=500.0,
        value=70.0
    )

    input_support = st.number_input(
        "Support Calls",
        min_value=0,
        max_value=20,
        value=2
    )

with col2:

    input_contract = st.selectbox(
        "Contract",
        [
            "Month-to-month",
            "One year",
            "Two year"
        ]
    )

    input_internet = st.selectbox(
        "Internet Service",
        [
            "DSL",
            "Fiber optic",
            "No"
        ]
    )

    input_payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Bank transfer",
            "Credit card",
            "Mailed check"
        ]
    )

    input_total = st.number_input(
        "Total Charges",
        min_value=0.0,
        max_value=50000.0,
        value=840.0
    )


# Prediction button
if st.button(
    "🚀 Predict Churn",
    type="primary",
    use_container_width=True
):

    customer = pd.DataFrame({
        "Age": [input_age],
        "Tenure": [input_tenure],
        "MonthlyCharges": [input_monthly],
        "TotalCharges": [input_total],
        "Contract": [input_contract],
        "InternetService": [input_internet],
        "PaymentMethod": [input_payment],
        "SupportCalls": [input_support]
    })

    prediction = model.predict(
        customer
    )[0]

    probability = model.predict_proba(
        customer
    )[0][1]

    st.divider()

    if prediction == 1:

        st.error(
            f"⚠️ High Churn Risk — "
            f"Probability: {probability * 100:.2f}%"
        )

        st.write(
            "This customer shows characteristics "
            "associated with a higher likelihood of churn."
        )

    else:

        st.success(
            f"✅ Low Churn Risk — "
            f"Probability: {probability * 100:.2f}%"
        )

        st.write(
            "This customer shows characteristics "
            "associated with a lower likelihood of churn."
        )


st.divider()

st.caption(
    "Customer Churn Prediction • "
    "Random Forest + Scikit-learn + Streamlit"
)