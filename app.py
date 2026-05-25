import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import plotly.express as px

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Logistic Regression App",
    page_icon="📊",
    layout="wide"
)

# ---------------- TITLE ----------------
st.title("📊 Logistic Regression Prediction App")

st.write("Upload CSV dataset and predict using Logistic Regression")

# ---------------- FILE UPLOADER ----------------
uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    # Load data
    data = pd.read_csv(uploaded_file)

    # Remove missing values
    data = data.dropna()

    st.subheader("Dataset Preview")
    st.dataframe(data.head())

    # Select target column
    target_column = st.selectbox(
        "Select Target Column",
        data.columns
    )

    # Feature columns
    feature_columns = st.multiselect(
        "Select Feature Columns",
        [col for col in data.columns if col != target_column]
    )

    if len(feature_columns) > 0:

        # Features and target
        X = data[feature_columns]
        y = data[target_column]

        # Convert categorical columns
        X = pd.get_dummies(X)

        # Convert target labels to numbers
        y = pd.factorize(y)[0]

        # Train test split
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        # Scaling
        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Model
        model = LogisticRegression(max_iter=1000)

        # Train model
        model.fit(X_train_scaled, y_train)

        # Prediction accuracy
        y_pred = model.predict(X_test_scaled)

        accuracy = accuracy_score(y_test, y_pred)

        st.success(f"Model Accuracy: {accuracy * 100:.2f}%")

        # ---------------- USER INPUT ----------------
        st.subheader("Enter Input Values")

        input_data = {}

        for column in X.columns:

            value = st.number_input(
                f"{column}",
                value=float(X[column].mean())
            )

            input_data[column] = value

        # Predict button
        if st.button("Predict"):

            input_df = pd.DataFrame([input_data])

            input_scaled = scaler.transform(input_df)

            prediction = model.predict(input_scaled)

            st.success(f"Prediction Result: {prediction[0]}")

        # ---------------- GRAPH ----------------
        st.subheader("Visualization")

        fig = px.scatter(
            data,
            x=feature_columns[0],
            y=target_column,
            color=target_column
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Please select feature columns")

else:
    st.info("Upload CSV file to continue")