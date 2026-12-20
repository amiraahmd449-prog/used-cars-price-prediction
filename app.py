import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RANDOM_STATE = 42

st.set_page_config(
    page_title="Used Cars Price Prediction",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Used Cars Price Prediction — Regression App")
st.markdown(
    "Predict used car prices using **Linear Regression, Decision Tree, Random Forest, KNN, and SVR**."
)


@st.cache_data
def load_and_clean_data(uploaded_file):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_csv("used_cars.csv")

    df.columns = df.columns.astype(str).str.strip()
    missing_before = df.isna().sum()

    df["price"] = pd.to_numeric(
        df["price"].astype(str).str.replace(r"[$,]", "", regex=True).str.strip(),
        errors="coerce",
    )
    df["milage"] = pd.to_numeric(
        df["milage"].astype(str).str.replace(r"[^0-9.]", "", regex=True),
        errors="coerce",
    )

    df = df.drop_duplicates().copy()
    df = df[df["price"].notna() & (df["price"] > 0)].copy()

    cat_cols = df.select_dtypes(include=["object", "category", "string"]).columns
    for col in cat_cols:
        df[col] = df[col].fillna("Unknown").astype(str)

    missing_after = df.isna().sum()
    missing_report = pd.DataFrame({
        "Before Cleaning": missing_before.reindex(df.columns).fillna(0).astype(int),
        "After Cleaning": missing_after.astype(int),
    })
    return df, missing_report


@st.cache_resource
def train_models(df: pd.DataFrame):
    target = "price"
    feature_cols = [c for c in df.columns if c != target]

    X = df[feature_cols].copy()
    y = df[target].copy()

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in feature_cols if c not in num_cols]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=12, random_state=RANDOM_STATE),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=120, random_state=RANDOM_STATE, n_jobs=-1),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=7),
        "SVR": SVR(C=1000, kernel="rbf"),
    }

    results = []
    fitted_pipelines = {}

    for name, reg in models.items():
        pipe = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", reg),
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        results.append({
            "Model": name,
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
            "R²": round(r2, 4),
        })
        fitted_pipelines[name] = pipe

    results_df = pd.DataFrame(results).sort_values(by="R²", ascending=False).reset_index(drop=True)
    return fitted_pipelines, results_df, feature_cols, num_cols, cat_cols


st.sidebar.header("📂 Dataset & Model Settings")
uploaded_file = st.sidebar.file_uploader("Upload used_cars.csv (optional)", type=["csv"])

try:
    df, missing_report = load_and_clean_data(uploaded_file)
except FileNotFoundError:
    st.error("لم يتم العثور على ملف `used_cars.csv`. ارفعيه من القائمة الجانبية أو ضعيه بجانب `app.py`.")
    st.stop()

fitted_pipelines, results_df, feature_cols, num_cols, cat_cols = train_models(df)
selected_model_name = st.sidebar.selectbox("Choose Model for Prediction", results_df["Model"].tolist())
selected_pipe = fitted_pipelines[selected_model_name]

tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Price Predictor",
    "📊 Models Evaluation",
    "🧹 Cleaning & Missing Values",
    "📈 EDA Plots",
])

with tab1:
    st.subheader(f"Predict Car Price using: **{selected_model_name}**")
    col_inputs_1, col_inputs_2 = st.columns(2)
    user_input = {}

    for idx, col in enumerate(feature_cols):
        target_col = col_inputs_1 if idx % 2 == 0 else col_inputs_2
        if col in num_cols:
            min_val = int(df[col].min())
            max_val = int(df[col].max())
            default_val = int(df[col].median())
            step_val = 1000 if col == "milage" else 1
            user_input[col] = target_col.number_input(
                f"{col}", min_value=min_val, max_value=max_val, value=default_val, step=step_val
            )
        else:
            options = sorted(df[col].unique().tolist())
            default_idx = 0
            user_input[col] = target_col.selectbox(f"{col}", options=options, index=default_idx)

    if st.button("Predict Price", type="primary"):
        input_df = pd.DataFrame([user_input])
        predicted_price = selected_pipe.predict(input_df)[0]
        predicted_price = max(0.0, float(predicted_price))
        st.success(f"### Estimated Price: **${predicted_price:,.2f}**")

with tab2:
    st.subheader("Regression Models Performance (Test Set)")
    st.dataframe(results_df, use_container_width=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=results_df, x="R²", y="Model", palette="Blues_d", ax=ax)
    ax.set_title("R² Comparison Across Models (Higher is Better)")
    st.pyplot(fig)

with tab3:
    st.subheader("Missing Values Before vs. After Cleaning")
    col_m1, col_m2 = st.columns([1, 2])
    with col_m1:
        st.metric("Cleaned Rows", len(df))
        st.metric("Total Missing After Cleaning", int(df.isna().sum().sum()))
    with col_m2:
        st.dataframe(missing_report, use_container_width=True)
    st.dataframe(df.head(10), use_container_width=True)

with tab4:
    st.subheader("Exploratory Data Analysis (EDA)")
    c1, c2 = st.columns(2)

    with c1:
        fig1, ax1 = plt.subplots(figsize=(7, 4))
        sns.histplot(df["price"], bins=40, kde=True, color="steelblue", ax=ax1)
        ax1.set_title("Distribution of Used Car Prices")
        st.pyplot(fig1)

    with c2:
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        sns.histplot(np.log1p(df["price"]), bins=40, kde=True, color="steelblue", ax=ax2)
        ax2.set_title("Distribution of Log-Transformed Prices")
        st.pyplot(fig2)

    c3, c4 = st.columns(2)
    with c3:
        if "model_year" in df.columns:
            fig3, ax3 = plt.subplots(figsize=(7, 4))
            sns.scatterplot(data=df, x="model_year", y="price", alpha=0.45, color="steelblue", ax=ax3)
            ax3.set_title("Price vs Model Year")
            st.pyplot(fig3)
    with c4:
        if "milage" in df.columns:
            fig4, ax4 = plt.subplots(figsize=(7, 4))
            sns.scatterplot(data=df, x="milage", y="price", alpha=0.45, color="steelblue", ax=ax4)
            ax4.set_title("Price vs Mileage")
            st.pyplot(fig4)