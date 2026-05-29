
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Temperature Analysis & Classification",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Sora:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
}

/* Main background */
.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: #e0e0e0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.05);
    border-right: 1px solid rgba(255,255,255,0.1);
}

/* Metric cards */
div[data-testid="metric-container"] {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 12px;
    padding: 16px;
}

/* Headings */
h1, h2, h3 {
    font-family: 'Space Mono', monospace;
    color: #f0c27f !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #f0c27f, #e07b4f);
    color: #1a1a2e;
    font-weight: 700;
    border: none;
    border-radius: 8px;
    padding: 10px 24px;
    font-family: 'Space Mono', monospace;
    transition: 0.2s;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(240,194,127,0.35);
}

/* Info/success boxes */
.stSuccess {
    background: rgba(46,213,115,0.15);
    border-left: 4px solid #2ed573;
}
.stInfo {
    background: rgba(116,185,255,0.1);
    border-left: 4px solid #74b9ff;
}

/* Tabs */
.stTabs [role="tab"] {
    color: #aaa;
    font-family: 'Space Mono', monospace;
    font-size: 13px;
}
.stTabs [aria-selected="true"] {
    color: #f0c27f !important;
    border-bottom: 2px solid #f0c27f;
}

/* Divider */
hr { border-color: rgba(255,255,255,0.1); }

/* Select / number input */
.stSelectbox > div, .stNumberInput > div {
    background: rgba(255,255,255,0.07);
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
if "models_trained" not in st.session_state:
    st.session_state.models_trained = False


# ─────────────────────────────────────────────
# HELPER: LOAD & PREPROCESS DATA
# ─────────────────────────────────────────────
@st.cache_data(show_spinner="⚙️ Processing data…")
def load_and_preprocess(uploaded_file):
    df = pd.read_csv(uploaded_file)

    # Parse dates
    df['date'] = pd.to_datetime(df['date'], errors='coerce')

    # Interpolate missing temperature values
    cols = ['average_temperature', 'highest_temperature',
            'lowest_temperature', 'standard_deviation']
    cols_present = [c for c in cols if c in df.columns]

    if 'station_name' in df.columns:
        df = df.sort_values(['station_name', 'date'])
        df[cols_present] = df.groupby('station_name')[cols_present].transform(
            lambda x: x.interpolate(method='linear')
        )
    df[cols_present] = df[cols_present].ffill().bfill()

    # Drop duplicates
    df = df.drop_duplicates()

    # Extract date parts
    df['year']  = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day']   = df['date'].dt.day

    # Keep original names for display
    if 'district_name' in df.columns:
        df['district'] = df['district_name']
    if 'station_name' in df.columns:
        df['station']  = df['station_name']

    # Encode categoricals
    le_station  = LabelEncoder()
    le_district = LabelEncoder()
    le_param    = LabelEncoder()

    if 'station_name' in df.columns:
        df['station_name'] = le_station.fit_transform(df['station_name'].astype(str))
    else:
        le_station = None

    if 'district_name' in df.columns:
        df['district_name'] = le_district.fit_transform(df['district_name'].astype(str))
    else:
        le_district = None

    if 'parameter' in df.columns:
        df['parameter'] = le_param.fit_transform(df['parameter'].astype(str))

    # Remove outliers (IQR)
    for col in cols_present:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        df = df[(df[col] >= Q1 - 1.5*IQR) & (df[col] <= Q3 + 1.5*IQR)]

    # Temperature category
    df['temp_category'] = 'Moderate'
    df.loc[df['lowest_temperature'] < 15, 'temp_category'] = 'Low'
    df.loc[df['lowest_temperature'] > 30, 'temp_category'] = 'High'

    # Risk label
    df['Risk'] = 'Low-risk'
    df.loc[(df['highest_temperature'] >= 36) & (df['highest_temperature'] <= 40), 'Risk'] = 'Moderate-risk'
    df.loc[df['highest_temperature'] > 40, 'Risk'] = 'High-risk'

    return df, le_station, le_district


# ─────────────────────────────────────────────
# HELPER: TRAIN MODELS
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="🤖 Training models…")
def train_models(_df):
    df = _df.copy()

    results = {}

    # ── 1. Linear Regression: predict lowest_temperature ──
    feat_lr = ['year', 'month', 'average_temperature',
               'highest_temperature', 'station_name', 'district_name']
    feat_lr = [f for f in feat_lr if f in df.columns]
    X_lr = df[feat_lr]
    y_lr = df['lowest_temperature']
    Xtr, Xte, ytr, yte = train_test_split(X_lr, y_lr, test_size=0.2, random_state=42)
    lr_model = LinearRegression().fit(Xtr, ytr)
    lr_pred  = lr_model.predict(Xte)
    results['lr'] = {
        'model': lr_model,
        'mse':   mean_squared_error(yte, lr_pred),
        'r2':    r2_score(yte, lr_pred),
        'features': feat_lr
    }

    # ── 2. Logistic Regression: temp_category ──
    le_cat = LabelEncoder()
    feat_cat = ['average_temperature', 'highest_temperature',
                'year', 'month', 'station_name', 'district_name']
    feat_cat = [f for f in feat_cat if f in df.columns]
    X_cat = df[feat_cat]
    y_cat = le_cat.fit_transform(df['temp_category'])
    Xtr2, Xte2, ytr2, yte2 = train_test_split(X_cat, y_cat, test_size=0.2, random_state=42)
    sc2 = StandardScaler()
    Xtr2s = sc2.fit_transform(Xtr2)
    Xte2s  = sc2.transform(Xte2)
    log_model = LogisticRegression(max_iter=500).fit(Xtr2s, ytr2)
    log_pred  = log_model.predict(Xte2s)
    results['log'] = {
        'model': log_model, 'scaler': sc2, 'le': le_cat,
        'acc': accuracy_score(yte2, log_pred),
        'cm': confusion_matrix(yte2, log_pred),
        'classes': le_cat.classes_,
        'features': feat_cat,
        'y_test': yte2, 'y_pred': log_pred
    }

    # ── 3. Risk classifiers ──
    le_risk = LabelEncoder()
    feat_risk = ['average_temperature', 'lowest_temperature',
                 'year', 'month', 'station_name', 'district_name']
    feat_risk = [f for f in feat_risk if f in df.columns]
    X_r = df[feat_risk]
    y_r = le_risk.fit_transform(df['Risk'])
    Xtr3, Xte3, ytr3, yte3 = train_test_split(X_r, y_r, test_size=0.3, random_state=1)
    sc3 = StandardScaler()
    Xtr3s = sc3.fit_transform(Xtr3)
    Xte3s  = sc3.transform(Xte3)

    dt  = DecisionTreeClassifier().fit(Xtr3s, ytr3)
    lr2 = LogisticRegression(max_iter=500).fit(Xtr3s, ytr3)
    knn = KNeighborsClassifier(n_neighbors=5).fit(Xtr3s, ytr3)
    nb  = GaussianNB().fit(Xtr3s, ytr3)

    accs = {
        'Decision Tree': accuracy_score(yte3, dt.predict(Xte3s)),
        'Logistic Regression': accuracy_score(yte3, lr2.predict(Xte3s)),
        'KNN': accuracy_score(yte3, knn.predict(Xte3s)),
        'Naive Bayes': accuracy_score(yte3, nb.predict(Xte3s))
    }
    results['risk'] = {
        'dt': dt, 'lr2': lr2, 'knn': knn, 'nb': nb,
        'scaler': sc3, 'le': le_risk,
        'accs': accs,
        'features': feat_risk,
        'classes': le_risk.classes_,
        'cm': confusion_matrix(yte3, dt.predict(Xte3s)),
        'y_test': yte3, 'y_pred': dt.predict(Xte3s)
    }

    return results


# ─────────────────────────────────────────────
# APP HEADER
# ─────────────────────────────────────────────
st.markdown("# 🌡️ Temperature Analysis & Classification System")
st.markdown("Upload your `temperature.csv` to begin. The app will preprocess the data, train models, and let you explore everything interactively.")
st.divider()


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📂 Data Upload")
    uploaded = st.file_uploader("Upload temperature.csv", type=["csv"])

    st.divider()
    st.markdown("## 🗂️ Navigation")
    page = st.radio("Go to", [
        "📊 Overview",
        "📈 Visualizations",
        "🔮 Predict Temperature",
        "🚦 Predict Risk",
        "🤖 Model Comparison"
    ])
    st.divider()
    st.markdown("**Built with** Streamlit · scikit-learn · pandas")


# ─────────────────────────────────────────────
# MAIN CONTENT — require upload first
# ─────────────────────────────────────────────
if uploaded is None:
    st.info("👈  Please upload your `temperature.csv` file from the sidebar to get started.")
    st.stop()

# Load data
df, le_station, le_district = load_and_preprocess(uploaded)

# Train models
results = train_models(df)
st.session_state.models_trained = True

# ─────────────────────────────────────────────
# PAGE: OVERVIEW
# ─────────────────────────────────────────────
if page == "📊 Overview":
    st.header("📊 Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records",   f"{len(df):,}")
    c2.metric("Avg Temperature", f"{df['average_temperature'].mean():.1f} °C")
    c3.metric("Max Temperature", f"{df['highest_temperature'].max():.1f} °C")
    c4.metric("Min Temperature", f"{df['lowest_temperature'].min():.1f} °C")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("First 10 Rows")
        st.dataframe(df.head(10), use_container_width=True)

    with col2:
        st.subheader("Statistics")
        num_cols = ['average_temperature', 'highest_temperature',
                    'lowest_temperature', 'standard_deviation']
        num_cols = [c for c in num_cols if c in df.columns]
        st.dataframe(df[num_cols].describe().round(2), use_container_width=True)

    st.subheader("Temperature Category Distribution")
    fig, ax = plt.subplots(figsize=(6, 3), facecolor='none')
    counts = df['temp_category'].value_counts()
    bars = ax.bar(counts.index, counts.values,
                  color=['#74b9ff', '#f0c27f', '#e07b4f'])
    ax.set_facecolor('none')
    ax.tick_params(colors='white')
    ax.spines[:].set_color('#555')
    ax.yaxis.label.set_color('white')
    ax.xaxis.label.set_color('white')
    ax.title.set_color('#f0c27f')
    ax.set_title("Temperature Categories", color='#f0c27f', fontsize=12)
    ax.set_ylabel("Count", color='white')
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 20,
                str(int(bar.get_height())),
                ha='center', color='white', fontsize=9)
    st.pyplot(fig, use_container_width=True)


# ─────────────────────────────────────────────
# PAGE: VISUALIZATIONS
# ─────────────────────────────────────────────
elif page == "📈 Visualizations":
    st.header("📈 Visualizations")
    tab1, tab2, tab3, tab4 = st.tabs(["5-Year Trend", "Top States 2020", "High-Risk Districts", "Risk Distribution"])

    def dark_fig(w=10, h=4):
        fig, ax = plt.subplots(figsize=(w, h), facecolor='none')
        ax.set_facecolor('none')
        ax.tick_params(colors='white')
        for sp in ax.spines.values():
            sp.set_color('#555')
        return fig, ax

    with tab1:
        st.subheader("5-Year Total Average Temperature")
        df['year_bin'] = (df['year'] // 5) * 5
        five_yr = df.groupby('year_bin')['average_temperature'].sum().reset_index()
        fig, ax = dark_fig(12, 5)
        ax.bar(five_yr['year_bin'], five_yr['average_temperature'],
               width=4, color='#74b9ff', edgecolor='#302b63')
        ax.set_xlabel("Year (Grouped Every 5 Years)", color='white')
        ax.set_ylabel("Sum of Avg Temperature", color='white')
        ax.set_title("5-Year Temperature Totals", color='#f0c27f', fontsize=13)
        plt.xticks(five_yr['year_bin'], rotation=45, color='white')
        st.pyplot(fig, use_container_width=True)

    with tab2:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Top 5 States – Lowest Temp (2020)")
            if 'state_name' in df.columns:
                df_2020 = df[df['year'] == 2020]
                top5_low = df_2020.groupby('state_name')['lowest_temperature'].min().sort_values(ascending=True).head(5)
                fig, ax = dark_fig(7, 4)
                ax.barh(top5_low.index, top5_low.values, color='#74b9ff')
                ax.set_xlabel("Lowest Temperature (°C)", color='white')
                ax.set_title("Lowest Temp (2020)", color='#f0c27f')
                plt.yticks(color='white')
                st.pyplot(fig, use_container_width=True)
            else:
                st.info("No `state_name` column found in your dataset.")

        with col_b:
            st.subheader("Top 5 States – Highest Temp (2020)")
            if 'state_name' in df.columns:
                df_2020 = df[df['year'] == 2020]
                top5_high = df_2020.groupby('state_name')['highest_temperature'].max().sort_values(ascending=False).head(5)
                fig, ax = dark_fig(7, 4)
                ax.bar(top5_high.index, top5_high.values, color='tomato')
                ax.set_ylabel("Highest Temperature (°C)", color='white')
                ax.set_title("Highest Temp (2020)", color='#f0c27f')
                plt.xticks(rotation=30, color='white')
                st.pyplot(fig, use_container_width=True)
            else:
                st.info("No `state_name` column found in your dataset.")

    with tab3:
        st.subheader("Top 5 High-Risk Districts")
        if 'district' in df.columns:
            hr_df = df[df['Risk'] == 'High-risk']
            top5_hr = hr_df['district'].value_counts().head(5)
            fig, ax = dark_fig(10, 4)
            ax.bar(top5_hr.index, top5_hr.values, color='tomato', width=0.5)
            ax.set_ylabel("High-Risk Count", color='white')
            ax.set_title("Top 5 High-Risk Districts", color='#f0c27f', fontsize=12)
            plt.xticks(rotation=30, color='white')
            st.pyplot(fig, use_container_width=True)
        else:
            st.info("No `district` column found.")

    with tab4:
        st.subheader("Risk Level Distribution")
        risk_counts = df['Risk'].value_counts()
        fig, ax = dark_fig(6, 4)
        colors_r = ['#2ed573', '#f0c27f', '#e07b4f']
        ax.pie(risk_counts.values, labels=risk_counts.index,
               autopct='%1.1f%%', colors=colors_r, startangle=140,
               textprops={'color': 'white'})
        ax.set_title("Risk Distribution", color='#f0c27f', fontsize=13)
        st.pyplot(fig, use_container_width=True)


# ─────────────────────────────────────────────
# PAGE: PREDICT TEMPERATURE
# ─────────────────────────────────────────────
elif page == "🔮 Predict Temperature":
    st.header("🔮 Predict Lowest Temperature")
    st.markdown("Enter weather details to predict the **lowest temperature** using **Linear Regression**.")

    model_info = results['lr']
    st.info(f"Model R² Score: **{model_info['r2']:.4f}** | MSE: **{model_info['mse']:.4f}**")

    col1, col2 = st.columns(2)

    with col1:
        year_in  = st.number_input("Year",  min_value=1900, max_value=2100, value=2024, step=1)
        month_in = st.number_input("Month", min_value=1,    max_value=12,   value=6,    step=1)
        avg_in   = st.number_input("Average Temperature (°C)", value=25.0, format="%.1f")
        high_in  = st.number_input("Highest Temperature (°C)", value=32.0, format="%.1f")

    with col2:
        all_stations  = sorted(df['station'].unique())  if 'station'  in df.columns else []
        all_districts = sorted(df['district'].unique()) if 'district' in df.columns else []

        station_sel  = st.selectbox("Station",  all_stations)  if all_stations  else None
        district_sel = st.selectbox("District", all_districts) if all_districts else None

    if st.button("🔮 Predict Lowest Temperature"):
        try:
            input_data = {
                'year':  [year_in],
                'month': [month_in],
                'average_temperature': [avg_in],
                'highest_temperature': [high_in],
            }
            if le_station and station_sel:
                encoded_station = le_station.transform([station_sel])[0]
                input_data['station_name'] = [encoded_station]
            if le_district and district_sel:
                encoded_district = le_district.transform([district_sel])[0]
                input_data['district_name'] = [encoded_district]

            input_df = pd.DataFrame(input_data)
            # keep only features the model was trained on
            input_df = input_df[[f for f in model_info['features'] if f in input_df.columns]]
            pred = model_info['model'].predict(input_df)[0]

            st.success(f"### 🌡️ Predicted Lowest Temperature: **{pred:.2f} °C**")

            # Gauge-style display
            fig, ax = plt.subplots(figsize=(5, 1.5), facecolor='none')
            ax.set_facecolor('none')
            ax.barh(0, pred, color='#74b9ff', height=0.4)
            ax.set_xlim(-10, 50)
            ax.set_yticks([])
            ax.set_xlabel("°C", color='white')
            ax.tick_params(colors='white')
            for sp in ax.spines.values():
                sp.set_color('#555')
            ax.axvline(0, color='white', linewidth=0.5, linestyle='--')
            ax.text(pred, 0, f"  {pred:.1f}°C", va='center', color='#f0c27f', fontweight='bold')
            st.pyplot(fig, use_container_width=True)

        except Exception as e:
            st.error(f"Prediction error: {e}")


# ─────────────────────────────────────────────
# PAGE: PREDICT RISK
# ─────────────────────────────────────────────
elif page == "🚦 Predict Risk":
    st.header("🚦 Predict Temperature Risk Category")
    st.markdown("Enter values to classify the **risk level** (Low-risk / Moderate-risk / High-risk).")

    risk_info = results['risk']
    best_model_name = max(risk_info['accs'], key=risk_info['accs'].get)
    st.info(f"Best model: **{best_model_name}** (Accuracy: {risk_info['accs'][best_model_name]:.4f})")

    col1, col2 = st.columns(2)

    with col1:
        avg_r   = st.number_input("Average Temperature (°C)", value=28.0, key="r_avg", format="%.1f")
        low_r   = st.number_input("Lowest Temperature (°C)",  value=18.0, key="r_low", format="%.1f")
        year_r  = st.number_input("Year",  min_value=1900, max_value=2100, value=2024, step=1, key="r_yr")
        month_r = st.number_input("Month", min_value=1,    max_value=12,   value=6,    step=1, key="r_mo")

    with col2:
        all_stations  = sorted(df['station'].unique())  if 'station'  in df.columns else []
        all_districts = sorted(df['district'].unique()) if 'district' in df.columns else []

        station_r  = st.selectbox("Station",  all_stations,  key="r_st")  if all_stations  else None
        district_r = st.selectbox("District", all_districts, key="r_di") if all_districts else None

        classifier_choice = st.selectbox("Classifier", [
            "Decision Tree", "Logistic Regression", "KNN", "Naive Bayes"
        ])

    if st.button("🚦 Predict Risk Level"):
        try:
            clf_map = {
                "Decision Tree": risk_info['dt'],
                "Logistic Regression": risk_info['lr2'],
                "KNN": risk_info['knn'],
                "Naive Bayes": risk_info['nb']
            }
            chosen_clf = clf_map[classifier_choice]

            input_data = {
                'average_temperature': [avg_r],
                'lowest_temperature':  [low_r],
                'year':  [year_r],
                'month': [month_r],
            }
            if le_station and station_r:
                input_data['station_name'] = [le_station.transform([station_r])[0]]
            if le_district and district_r:
                input_data['district_name'] = [le_district.transform([district_r])[0]]

            input_df = pd.DataFrame(input_data)
            input_df = input_df[[f for f in risk_info['features'] if f in input_df.columns]]
            scaled   = risk_info['scaler'].transform(input_df)
            label    = chosen_clf.predict(scaled)[0]
            risk_str = risk_info['le'].inverse_transform([label])[0]

            color_map = {'Low-risk': '🟢', 'Moderate-risk': '🟡', 'High-risk': '🔴'}
            emoji = color_map.get(risk_str, '⚪')
            st.success(f"### {emoji} Predicted Risk: **{risk_str}**  (via {classifier_choice})")

        except Exception as e:
            st.error(f"Prediction error: {e}")

    # Confusion Matrix
    st.divider()
    st.subheader("Confusion Matrix (Decision Tree on test set)")
    fig, ax = plt.subplots(figsize=(5, 4), facecolor='none')
    ax.set_facecolor('none')
    sns.heatmap(
        risk_info['cm'], annot=True, fmt='d', cmap='Blues',
        xticklabels=risk_info['classes'],
        yticklabels=risk_info['classes'],
        ax=ax
    )
    ax.set_xlabel("Predicted", color='white')
    ax.set_ylabel("Actual", color='white')
    ax.set_title("Confusion Matrix", color='#f0c27f')
    ax.tick_params(colors='white')
    st.pyplot(fig, use_container_width=True)


# ─────────────────────────────────────────────
# PAGE: MODEL COMPARISON
# ─────────────────────────────────────────────
elif page == "🤖 Model Comparison":
    st.header("🤖 Model Accuracy Comparison")

    risk_info = results['risk']
    accs = risk_info['accs']

    c1, c2, c3, c4 = st.columns(4)
    for col, (name, acc) in zip([c1, c2, c3, c4], accs.items()):
        col.metric(name, f"{acc*100:.2f}%")

    fig, ax = plt.subplots(figsize=(9, 4), facecolor='none')
    ax.set_facecolor('none')
    colors = ['#003f5c', '#2f4b7c', '#665191', '#a05195']
    bars = ax.bar(accs.keys(), accs.values(), color=colors, width=0.5)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy", color='white')
    ax.set_title("Classification Model Accuracy (Risk Prediction)", color='#f0c27f', fontsize=13)
    ax.tick_params(colors='white', axis='x', rotation=20)
    ax.tick_params(colors='white', axis='y')
    ax.grid(axis='y', linestyle='--', alpha=0.3, color='#aaa')
    for sp in ax.spines.values():
        sp.set_color('#555')
    for bar, (name, acc) in zip(bars, accs.items()):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.01,
                f"{acc*100:.1f}%",
                ha='center', color='white', fontsize=9)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

    st.divider()
    st.subheader("Linear Regression Metrics")
    lr_info = results['lr']
    cc1, cc2 = st.columns(2)
    cc1.metric("R² Score", f"{lr_info['r2']:.4f}")
    cc2.metric("Mean Squared Error", f"{lr_info['mse']:.4f}")

    st.subheader("Temp Category (Logistic Regression) Accuracy")
    log_info = results['log']
    st.metric("Accuracy", f"{log_info['acc']*100:.2f}%")

    fig2, ax2 = plt.subplots(figsize=(5, 4), facecolor='none')
    ax2.set_facecolor('none')
    sns.heatmap(log_info['cm'], annot=True, fmt='d', cmap='Purples',
                xticklabels=log_info['classes'],
                yticklabels=log_info['classes'], ax=ax2)
    ax2.set_xlabel("Predicted", color='white')
    ax2.set_ylabel("Actual", color='white')
    ax2.set_title("Temp Category Confusion Matrix", color='#f0c27f')
    ax2.tick_params(colors='white')
    st.pyplot(fig2, use_container_width=True)
