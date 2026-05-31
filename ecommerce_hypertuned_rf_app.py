import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns

# App title
st.title("E-commerce Product Delivery Prediction")

# Upload dataset
st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload your dataset (CSV format)", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.write("### Dataset Preview")
    st.dataframe(data.head())

    # Handle non-numeric columns
    st.write("### Data Preprocessing")
    categorical_columns = data.select_dtypes(include=['object']).columns
    if len(categorical_columns) > 0:
        st.write(f"Categorical Columns: {list(categorical_columns)}")
        for col in categorical_columns:
            if data[col].nunique() <= 10:
                encoder = LabelEncoder()
                data[col] = encoder.fit_transform(data[col])
            else:
                data = pd.get_dummies(data, columns=[col], drop_first=True)
        st.write("Data after encoding:")
        st.dataframe(data.head())
    else:
        st.write("No categorical columns found.")

    # Select features and target
    st.sidebar.header("Model Configuration")
    features = st.sidebar.multiselect("Select Features", options=data.columns)
    target = st.sidebar.selectbox("Select Target", options=data.columns)

    if features and target:
        X = data[features]
        y = data[target]

        # Scale numerical data
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        # Train-test split
        test_size = st.sidebar.slider("Test Size (proportion)", min_value=0.1, max_value=0.5, value=0.2)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)

        # Address class imbalance
        smote = SMOTE(random_state=42)
        X_train, y_train = smote.fit_resample(X_train, y_train)

        # Hyperparameter tuning with extended search space
        st.write("### Hyperparameter Tuning in Progress...")
        param_grid = {
            "n_estimators": [100, 300, 500],
            "max_depth": [10, 20, 30, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ['sqrt', 'log2']
        }
        rf = RandomForestClassifier(random_state=42)
        cv_strategy = StratifiedKFold(n_splits=5)
        grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=cv_strategy, scoring="accuracy", n_jobs=-1)
        grid_search.fit(X_train, y_train)

        # Best model
        best_model = grid_search.best_estimator_
        st.write("### Best Model Parameters")
        st.json(grid_search.best_params_)

        # Model evaluation
        y_pred = best_model.predict(X_test)
        y_pred_proba = best_model.predict_proba(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')

        # Handle binary and multiclass AUC-ROC
        if len(set(y)) > 2:
            auc_score = roc_auc_score(y_test, y_pred_proba, multi_class='ovr')
        else:
            auc_score = roc_auc_score(y_test, y_pred_proba[:, 1])

        st.write("### Model Performance")
        st.write(f"Accuracy: {accuracy:.2f}")
        st.write(f"F1 Score: {f1:.2f}")
        st.write(f"AUC-ROC Score: {auc_score:.2f}")

        # Confusion Matrix
        st.write("### Confusion Matrix")
        confusion_mtx = pd.crosstab(y_test, y_pred, rownames=['Actual'], colnames=['Predicted'])
        sns.heatmap(confusion_mtx, annot=True, fmt="d", cmap="Blues")
        st.pyplot(plt)

        # Classification Report
        st.write("### Classification Report")
        report = classification_report(y_test, y_pred, output_dict=True)
        st.json(report)

        # Prediction on user input
        st.sidebar.header("Make Predictions")
        st.write("### Predict Delivery Timeliness")
        user_input = {}
        for feature in features:
            user_input[feature] = st.sidebar.number_input(f"Input {feature}", value=0.0)
        user_input_df = pd.DataFrame([user_input])

        if st.sidebar.button("Predict"):
            prediction = best_model.predict(user_input_df)
            prediction_proba = best_model.predict_proba(user_input_df)

            # Display results
            if prediction[0] == 1:  # Assuming 1 = On Time, 0 = Delayed
                st.success(f"### Prediction: Delivered On Time ✅")
                st.info(f"Probability of Being On Time: {prediction_proba[0][1]:.2f}")
            else:
                st.warning(f"### Prediction: Delayed ❌")
                st.info(f"Probability of Delay: {prediction_proba[0][0]:.2f}")

else:
    st.write("Upload a dataset to get started.")
