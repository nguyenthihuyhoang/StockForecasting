# app.py
# AAPL Stock Forecasting Dashboard (Streamlit)
import os
import re
import joblib
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score
)

# 1. UI CONFIG
st.set_page_config(page_title="AAPL Forecasting Dashboard", layout="wide")
st.title("📈 AAPL Stock Analysis & Forecasting")

# 2. SIDEBAR – HYPERPARAMS & OPTIONS
with st.sidebar:
    st.header("Config")

    data_source = "Chỉ dùng yfinance (tải mới)"

    start_date = st.date_input("Start date (yfinance)", pd.to_datetime("1980-01-01"))
    auto_adjust = st.checkbox("auto_adjust giá (yfinance)", value=True)

    test_ratio = st.slider("Tỷ lệ test (%)", 10, 30, 20, step=1)

    st.markdown("---")
    st.subheader("RandomForest (Classification)")
    n_estimators = st.slider("n_estimators", 50, 500, 200, 50)
    max_depth = st.slider("max_depth (None = không giới hạn)", 0, 30, 0, 1)
    rf_max_depth = None if max_depth == 0 else max_depth
    random_state = st.number_input("random_state", value=42, step=1)

    st.markdown("---")
    st.subheader("Regression model 2: RandomForestRegressor")
    n_estimators_reg = st.slider("RFReg n_estimators", 50, 1000, 300, 50)
    max_depth_reg = st.slider("RFReg max_depth (None = không giới hạn)", 0, 50, 0, 1)
    rfreg_max_depth = None if max_depth_reg == 0 else max_depth_reg
    min_samples_leaf_reg = st.slider("RFReg min_samples_leaf", 1, 20, 1, 1)

    st.markdown("---")
    st.subheader("Features")
    horizons_default = [2, 10, 20, 50]
    horizons_str = st.text_input("MA horizons (phân cách bởi dấu phẩy)", "2,10,20,50")
    try:
        horizons = sorted({int(x.strip()) for x in horizons_str.split(",") if x.strip().isdigit()})
        if not horizons:
            horizons = horizons_default
    except Exception:
        horizons = horizons_default

    st.markdown("---")
    do_save_artifacts = st.checkbox("💾 Lưu artifacts sau khi train", value=True)
    artifacts_dir = "artifacts"

    st.markdown("---")
    st.subheader("Dự đoán nhanh (không cần train)")
    load_artifacts_now = st.checkbox("⚡ Load artifacts để dự đoán ngay", value=False)
    st.caption(
        "Cần có: artifacts/scaler_cls.joblib, scaler_reg.joblib, "
        "model_cls.joblib, model_reg.joblib, model_reg_rf.joblib"
    )

    st.write(f"Thư mục artifacts: `{artifacts_dir}`")

# 3. DATA LOADING & FEATURE ENGINEERING
@st.cache_data(show_spinner=False)
def load_data_auto(start_date, auto_adjust, data_source_choice):
    """Tải AAPL từ yfinance hoặc đọc AAPL.csv nếu có."""
    csv_exists = os.path.exists("AAPL.csv")

    if data_source_choice == "Chỉ dùng yfinance (tải mới)":
        df = yf.download("AAPL", start=str(start_date), auto_adjust=auto_adjust)
        if df is None or df.empty:
            raise ValueError("Không tải được dữ liệu từ yfinance.")
        df.to_csv("AAPL.csv")
        return df

    if data_source_choice == "Chỉ dùng AAPL.csv (nếu có)":
        if not csv_exists:
            raise FileNotFoundError("Không tìm thấy AAPL.csv.")
        return pd.read_csv("AAPL.csv", index_col=0, parse_dates=True)

    # Auto mode
    if csv_exists:
        return pd.read_csv("AAPL.csv", index_col=0, parse_dates=True)
    df = yf.download("AAPL", start=str(start_date), auto_adjust=auto_adjust)
    if df is None or df.empty:
        raise ValueError("Không tải được dữ liệu từ yfinance.")
    df.to_csv("AAPL.csv")
    return df


def to_multiindex(df):
    """Nếu cột đơn cấp → chuyển thành MultiIndex (col, 'AAPL')."""
    if isinstance(df.columns, pd.MultiIndex):
        return df.copy()
    out = df.copy()
    out.columns = pd.MultiIndex.from_tuples([(c, "AAPL") for c in df.columns])
    return out


def compute_RSI(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def feature_engineering(df_mi, horizons):
    """Tạo targets + các đặc trưng kỹ thuật/kalender cho AAPL."""
    df = df_mi.copy()
    required = [
        ("Close", "AAPL"),
        ("Open", "AAPL"),
        ("High", "AAPL"),
        ("Low", "AAPL"),
        ("Volume", "AAPL"),
    ]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Thiếu cột bắt buộc: {col}")

    # Targets (dịch 1 ngày)
    df[("Target_reg", "")] = df[("Close", "AAPL")].shift(-1)
    df[("Target_cls", "")] = (df[("Close", "AAPL")].shift(-1) > df[("Close", "AAPL")]).astype(int)

    # Moving Averages
    for h in horizons:
        df[(f"MA{h}", "AAPL")] = df[("Close", "AAPL")].rolling(h).mean()

    # MA_ratio & Price_vs_MA
    if (("MA10", "AAPL") in df.columns) and (("MA50", "AAPL") in df.columns):
        df[("MA_ratio", "AAPL")] = df[("MA10", "AAPL")] / df[("MA50", "AAPL")]
    if ("MA20", "AAPL") in df.columns:
        df[("Price_vs_MA", "AAPL")] = df[("Close", "AAPL")] / df[("MA20", "AAPL")]

    # Return / Momentum
    close = df[("Close", "AAPL")]
    df[("Return_1d", "")] = close.pct_change()
    df[("Return_5d", "")] = close.pct_change(5)
    df[("Momentum_10", "")] = close - close.shift(10)

    # Volatility & intraday range
    df[("Volatility_10d", "")] = df[("Return_1d", "")].rolling(10).std()
    df[("High_Low_Range", "")] = (df[("High", "AAPL")] - df[("Low", "AAPL")]) / close

    # Volume-based features
    df[("Volume_MA10", "AAPL")] = df[("Volume", "AAPL")].rolling(10).mean()
    vol = df[("Volume", "AAPL")].astype(float)
    vol_prev = vol.shift(1)
    safe_vol_change = (vol - vol_prev) / vol_prev.replace(0, np.nan)
    df[("Vol_Change", "")] = safe_vol_change

    # Calendar features
    idx = df.index
    df[("day_of_week", "")] = idx.dayofweek
    df[("month", "")] = idx.month
    df[("is_month_start", "")] = idx.is_month_start.astype(int)
    df[("is_month_end", "")] = idx.is_month_end.astype(int)

    # RSI 14
    df[("RSI14", "")] = compute_RSI(close, period=14)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    return df


def fig_confusion_matrix(cm, labels=("0", "1"), title="Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    return fig

# Load
with st.spinner("Đang chuẩn bị dữ liệu..."):
    try:
        raw_df = load_data_auto(start_date, auto_adjust, data_source)
    except Exception as e:
        st.error(f"Lỗi tải/đọc dữ liệu: {e}")
        st.stop()

st.success(f"✅ Dữ liệu có {len(raw_df):,} dòng. Cột: {list(raw_df.columns)}")
st.dataframe(raw_df.tail(5))

try:
    df_mi = to_multiindex(raw_df)
    df = feature_engineering(df_mi, horizons=horizons)
except Exception as e:
    st.error(f"Lỗi tạo đặc trưng: {e}")
    st.stop()

st.success(f"✅ Tạo đặc trưng xong. Số dòng sau dropna: {len(df):,}")
st.caption("Một phần dữ liệu đã xử lý")
st.dataframe(df.tail(5))

# 4. FEATURE SETS & TRAIN/TEST SPLIT
FEAT_REG_WANTED = [
    ("MA10", "AAPL"),
    ("MA50", "AAPL"),
    ("MA_ratio", "AAPL"),
    ("Price_vs_MA", "AAPL"),
    ("Return_1d", ""),
    ("Return_5d", ""),
    ("Momentum_10", ""),
    ("Volatility_10d", ""),
    ("RSI14", ""),
    ("Volume", "AAPL"),
    ("Volume_MA10", ""),
    ("Vol_Change", ""),
]

FEAT_CLS_WANTED = [
    ("MA_ratio", "AAPL"),
    ("Price_vs_MA", "AAPL"),
    ("RSI14", ""),
    ("Volatility_10d", ""),
    ("Return_1d", ""),
    ("Momentum_10", ""),
    ("Volume_MA10", ""),
    ("Vol_Change", ""),
    ("day_of_week", ""),
    ("month", ""),
    ("is_month_end", ""),
]


def resolve_feature(df, feat):
    """Nếu ('X','') không có thì thử ('X','AAPL')."""
    if feat in df.columns:
        return feat
    alt = (feat[0], "AAPL") if feat[1] == "" else (feat[0], "")
    return alt if alt in df.columns else None


def pick_features(df, wanted_list):
    picked, missing = [], []
    for f in wanted_list:
        r = resolve_feature(df, f)
        (picked if r is not None else missing).append(r if r is not None else f)
    return picked, missing


feat_reg, miss_reg = pick_features(df, FEAT_REG_WANTED)
feat_cls, miss_cls = pick_features(df, FEAT_CLS_WANTED)

if miss_reg:
    st.warning(f"Regression: thiếu các cột (bỏ qua): {miss_reg}")
if miss_cls:
    st.warning(f"Classification: thiếu các cột (bỏ qua): {miss_cls}")

target_cls = ("Target_cls", "")
target_reg = ("Target_reg", "")

# Chia theo thời gian, không shuffle
train_size = int(len(df) * (100 - test_ratio) / 100.0)
train = df.iloc[:train_size].copy()
test = df.iloc[train_size:].copy()

X_train_reg = train[feat_reg]
X_test_reg = test[feat_reg]
y_train_reg = train[target_reg]
y_test_reg = test[target_reg]

X_train_cls = train[feat_cls]
X_test_cls = test[feat_cls]
y_train_cls = train[target_cls]
y_test_cls = test[target_cls]

# 5. SCALING
def scale_xy(X_train, X_test):
    scaler = MinMaxScaler()
    Xtr = pd.DataFrame(
        scaler.fit_transform(X_train),
        index=X_train.index,
        columns=pd.MultiIndex.from_tuples(X_train.columns),
    )
    Xte = pd.DataFrame(
        scaler.transform(X_test),
        index=X_test.index,
        columns=pd.MultiIndex.from_tuples(X_test.columns),
    )
    return scaler, Xtr, Xte


x_scaler_reg, X_train_reg_scaled, X_test_reg_scaled = scale_xy(X_train_reg, X_test_reg)
x_scaler_cls, X_train_cls_scaled, X_test_cls_scaled = scale_xy(X_train_cls, X_test_cls)

# 6. HELPER CHO PHẦN INTERACTIVE
def ensure_date_in_index(idx, d):
    d = pd.to_datetime(d)
    if d in idx:
        return d
    prev = idx[idx <= d]
    return prev.max() if len(prev) else None


def get_single_row(df, columns, date_ts):
    try:
        return df.loc[[date_ts], columns]
    except KeyError:
        return None

# 7. EXPLORATORY CHARTS (PRICE & CANDLE)
colA, colB = st.columns(2)
with colA:
    st.subheader("📊 Biểu đồ giá & MA")
    fig_ma = go.Figure()
    fig_ma.add_trace(go.Scatter(x=df.index, y=df[("Close", "AAPL")], name="Close"))
    for h in horizons:
        colname = (f"MA{h}", "AAPL")
        if colname in df.columns:
            fig_ma.add_trace(go.Scatter(x=df.index, y=df[colname], name=f"MA{h}"))
    fig_ma.update_layout(title="Close & Moving Averages", xaxis_rangeslider_visible=False)
    st.plotly_chart(fig_ma, use_container_width=True)

with colB:
    st.subheader("🕯️ Candlestick")
    fig_candle = go.Figure(
        data=[
            go.Candlestick(
                x=df.index,
                open=df[("Open", "AAPL")],
                high=df[("High", "AAPL")],
                low=df[("Low", "AAPL")],
                close=df[("Close", "AAPL")],
            )
        ]
    )
    fig_candle.update_layout(title="AAPL Candlestick", xaxis_rangeslider_visible=False)
    st.plotly_chart(fig_candle, use_container_width=True)

# 8. TRAINING & EVALUATION
if st.button("🚀 Run Training & Evaluation", use_container_width=True):
    # ---- Classification: RandomForest ----
    model_cls = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=rf_max_depth,
        random_state=random_state,
        n_jobs=-1,
    )
    model_cls.fit(X_train_cls_scaled, y_train_cls)
    y_pred_cls = model_cls.predict(X_test_cls_scaled)

    accuracy = accuracy_score(y_test_cls, y_pred_cls)
    precision = precision_score(y_test_cls, y_pred_cls, zero_division=0)
    recall = recall_score(y_test_cls, y_pred_cls, zero_division=0)
    f1 = f1_score(y_test_cls, y_pred_cls, zero_division=0)
    cm = confusion_matrix(y_test_cls, y_pred_cls)
    cls_report = classification_report(y_test_cls, y_pred_cls, digits=4, zero_division=0)

    st.markdown("## 🧮 Classification Metrics (Tăng/Giảm)")
    met1, met2, met3, met4 = st.columns(4)
    met1.metric("Accuracy", f"{accuracy:.4f}")
    met2.metric("Precision", f"{precision:.4f}")
    met3.metric("Recall", f"{recall:.4f}")
    met4.metric("F1-Score", f"{f1:.4f}")
    st.pyplot(fig_confusion_matrix(cm, labels=("0", "1")))
    with st.expander("📜 Classification Report"):
        st.text(cls_report)

    results_cls = pd.DataFrame(
        {
            "Date": X_test_cls_scaled.index,
            "Actual": y_test_cls.values,
            "Predicted": y_pred_cls,
        }
    ).set_index("Date")
    if ("Close", "AAPL") in df.columns:
        results_cls["Close"] = df.loc[results_cls.index, ("Close", "AAPL")].values
    st.subheader("🔎 Kết quả phân loại (mẫu)")
    st.dataframe(results_cls.head(10))

    # ---- Regression: LinearRegression ----
    model_reg = LinearRegression()
    model_reg.fit(X_train_reg_scaled, y_train_reg)
    y_pred_reg = model_reg.predict(X_test_reg_scaled)

    mae = mean_absolute_error(y_test_reg, y_pred_reg)
    mse = mean_squared_error(y_test_reg, y_pred_reg)
    r2 = r2_score(y_test_reg, y_pred_reg)

    st.markdown("## 📐 Regression Metrics (Giá ngày mai)")
    rm1, rm2, rm3 = st.columns(3)
    rm1.metric("MAE", f"{mae:.4f}")
    rm2.metric("MSE", f"{mse:.4f}")
    rm3.metric("R²", f"{r2:.4f}")

    results_reg = pd.DataFrame(
        {
            "Date": X_test_reg_scaled.index,
            "Actual": y_test_reg.values,
            "Predicted": y_pred_reg,
        }
    ).set_index("Date")
    st.subheader("🔢 Kết quả hồi quy (mẫu)")
    st.dataframe(results_reg.head(10))

    st.subheader("📉 Actual vs Predicted – Regression")
    fig_reg = go.Figure()
    fig_reg.add_trace(go.Scatter(x=results_reg.index, y=results_reg["Actual"], name="Actual"))
    fig_reg.add_trace(
        go.Scatter(x=results_reg.index, y=results_reg["Predicted"], name="Predicted")
    )
    fig_reg.update_layout(title="Actual vs Predicted – Next-day Close", xaxis_rangeslider_visible=False)
    st.plotly_chart(fig_reg, use_container_width=True)

    # ---- Regression model 2: RandomForestRegressor ----
    model_reg2 = RandomForestRegressor(
        n_estimators=n_estimators_reg,
        max_depth=rfreg_max_depth,
        min_samples_leaf=min_samples_leaf_reg,
        random_state=random_state,
        n_jobs=-1,
    )
    model_reg2.fit(X_train_reg_scaled, y_train_reg)
    y_pred_reg2 = model_reg2.predict(X_test_reg_scaled)

    mae2 = mean_absolute_error(y_test_reg, y_pred_reg2)
    mse2 = mean_squared_error(y_test_reg, y_pred_reg2)
    r22 = r2_score(y_test_reg, y_pred_reg2)

    results_reg2 = pd.DataFrame(
        {
            "Date": X_test_reg_scaled.index,
            "Actual": y_test_reg.values,
            "Predicted_RFReg": y_pred_reg2,
        }
    ).set_index("Date")

    st.markdown("## 🔬 So sánh LinearRegression vs RandomForestRegressor")
    comp_df = pd.DataFrame(
        {
            "MAE": [mae, mae2],
            "MSE": [mse, mse2],
            "R²": [r2, r22],
        },
        index=["LinearRegression", "RandomForestRegressor"],
    )
    st.dataframe(comp_df.style.format({"MAE": "{:.4f}", "MSE": "{:.4f}", "R²": "{:.4f}"}))

    st.subheader("📉 Actual vs Predicted – LR & RFReg")
    fig_reg_compare = go.Figure()
    fig_reg_compare.add_trace(
        go.Scatter(x=results_reg.index, y=results_reg["Actual"], name="Actual")
    )
    fig_reg_compare.add_trace(
        go.Scatter(x=results_reg.index, y=results_reg["Predicted"], name="Predicted LR")
    )
    fig_reg_compare.add_trace(
        go.Scatter(x=results_reg2.index, y=results_reg2["Predicted_RFReg"], name="Predicted RFReg")
    )
    fig_reg_compare.update_layout(
        title="Actual vs Predicted – LinearRegression vs RandomForestRegressor",
        xaxis_rangeslider_visible=False,
    )
    st.plotly_chart(fig_reg_compare, use_container_width=True)

    # Download results
    st.markdown("### ⬇️ Tải kết quả (RFReg)")
    st.download_button(
        "Tải results_regression_rf.csv",
        results_reg2.to_csv().encode("utf-8"),
        file_name="results_regression_rf.csv",
    )

    merged_pred = (
        results_reg[["Actual", "Predicted"]]
        .rename(columns={"Predicted": "Predicted_LR"})
        .join(results_reg2[["Predicted_RFReg"]], how="inner")
    )
    st.download_button(
        "Tải merged_predictions.csv",
        merged_pred.to_csv().encode("utf-8"),
        file_name="merged_predictions.csv",
    )

    st.markdown("### ⬇️ Tải kết quả")
    st.download_button(
        "Tải results_classification.csv",
        results_cls.to_csv().encode("utf-8"),
        file_name="results_classification.csv",
    )
    st.download_button(
        "Tải results_regression.csv",
        results_reg.to_csv().encode("utf-8"),
        file_name="results_regression.csv",
    )

    # Lưu model & scaler để dùng lại / dự đoán tương tác
    if do_save_artifacts:
        os.makedirs(artifacts_dir, exist_ok=True)
        joblib.dump(x_scaler_cls, os.path.join(artifacts_dir, "scaler_cls.joblib"))
        joblib.dump(x_scaler_reg, os.path.join(artifacts_dir, "scaler_reg.joblib"))
        joblib.dump(model_cls, os.path.join(artifacts_dir, "model_cls.joblib"))
        joblib.dump(model_reg, os.path.join(artifacts_dir, "model_reg.joblib"))
        joblib.dump(model_reg2, os.path.join(artifacts_dir, "model_reg_rf.joblib"))
        st.success(
            "✅ Đã lưu scaler_cls, scaler_reg, model_cls, model_reg, model_reg_rf vào /artifacts"
        )

    st.session_state["model_cls"] = model_cls
    st.session_state["model_reg"] = model_reg
    st.session_state["model_reg2"] = model_reg2
    st.session_state["scaler_cls"] = x_scaler_cls
    st.session_state["scaler_reg"] = x_scaler_reg
    st.session_state["feat_cls"] = feat_cls
    st.session_state["feat_reg"] = feat_reg
    st.session_state["df_proc"] = df

# 9. LOAD ARTIFACTS (SKIP TRAIN)
if load_artifacts_now:
    try:
        st.session_state["model_cls"] = joblib.load(
            os.path.join(artifacts_dir, "model_cls.joblib")
        )
        st.session_state["model_reg"] = joblib.load(
            os.path.join(artifacts_dir, "model_reg.joblib")
        )
        st.session_state["model_reg2"] = joblib.load(
            os.path.join(artifacts_dir, "model_reg_rf.joblib")
        )
        st.session_state["scaler_cls"] = joblib.load(
            os.path.join(artifacts_dir, "scaler_cls.joblib")
        )
        st.session_state["scaler_reg"] = joblib.load(
            os.path.join(artifacts_dir, "scaler_reg.joblib")
        )
        st.session_state["feat_cls"] = feat_cls
        st.session_state["feat_reg"] = feat_reg
        st.session_state["df_proc"] = df
        st.success("⚡ Đã load artifacts. Có thể dùng phần 'Interactive Prediction' phía dưới.")
    except Exception as e:
        st.error(f"Không load được artifacts: {e}")

# 10. INTERACTIVE PREDICTION
st.markdown("---")
st.header("🔮 Interactive Prediction")

needed_keys = [
    "model_cls",
    "model_reg",
    "model_reg2",
    "scaler_cls",
    "scaler_reg",
    "feat_cls",
    "feat_reg",
    "df_proc",
]

if not all(k in st.session_state for k in needed_keys):
    st.info("Hãy **Train** hoặc bật **⚡ Load artifacts** rồi quay lại phần này để dự đoán tương tác.")
else:
    model_cls = st.session_state["model_cls"]
    model_reg = st.session_state["model_reg"]
    model_reg2 = st.session_state["model_reg2"]
    x_scaler_cls = st.session_state["scaler_cls"]
    x_scaler_reg = st.session_state["scaler_reg"]
    feat_cls = st.session_state["feat_cls"]
    feat_reg = st.session_state["feat_reg"]
    df_pred = st.session_state["df_proc"]

    prob_threshold = st.slider(
        "Classification threshold (p≥threshold → dự đoán Tăng)", 0.1, 0.9, 0.5, 0.05
    )

    default_date = df_pred.index.max()
    pred_date = st.date_input(
        "Chọn ngày trong dữ liệu để dự đoán ngày mai", value=default_date.date()
    )
    pred_ts = ensure_date_in_index(df_pred.index, pred_date)

    if pred_ts is None:
        st.error("Ngày bạn chọn nằm trước dữ liệu. Hãy chọn ngày khác.")
    else:
        x_row_cls = get_single_row(df_pred, feat_cls, pred_ts)
        x_row_reg = get_single_row(df_pred, feat_reg, pred_ts)

        if (x_row_cls is None) or (x_row_reg is None):
            st.error("Không lấy được feature ở ngày đã chọn.")
        else:
            x_row_cls_s = pd.DataFrame(
                x_scaler_cls.transform(x_row_cls),
                index=[pred_ts],
                columns=pd.MultiIndex.from_tuples(x_row_cls.columns),
            )
            x_row_reg_s = pd.DataFrame(
                x_scaler_reg.transform(x_row_reg),
                index=[pred_ts],
                columns=pd.MultiIndex.from_tuples(x_row_reg.columns),
            )

            if hasattr(model_cls, "predict_proba"):
                proba = float(model_cls.predict_proba(x_row_cls_s)[0, 1])
                pred_cls = int(proba >= prob_threshold)
            else:
                pred_cls = int(model_cls.predict(x_row_cls_s)[0])
                proba = float("nan")

            pred_lr = float(model_reg.predict(x_row_reg_s)[0])
            pred_rf = float(model_reg2.predict(x_row_reg_s)[0])

            idx_now = df_pred.index.get_indexer([pred_ts])[0]
            actual_next = None
            if idx_now + 1 < len(df_pred.index):
                next_day = df_pred.index[idx_now + 1]
                actual_next = float(df_pred.loc[next_day, ("Close", "AAPL")])

            c1, c2, c3 = st.columns(3)
            with c1:
                st.subheader("Tăng/Giảm")
                st.write(f"**Dự đoán:** {'Tăng (1)' if pred_cls == 1 else 'Giảm (0)'}")
                st.write(
                    f"**p(Tăng):** {proba:.4f}" if np.isfinite(proba) else "Không có xác suất"
                )

            with c2:
                st.subheader("Giá ngày mai – LinearRegression")
                st.write(f"**Dự đoán:** {pred_lr:,.2f} USD")
                if actual_next is not None:
                    st.write(f"**Actual:** {actual_next:,.2f} USD")
                    st.write(f"**MAE (1 điểm):** {abs(actual_next - pred_lr):,.2f}")

            with c3:
                st.subheader("Giá ngày mai – RandomForestRegressor")
                st.write(f"**Dự đoán:** {pred_rf:,.2f} USD")
                if actual_next is not None:
                    st.write(f"**Actual:** {actual_next:,.2f} USD")
                    st.write(f"**MAE (1 điểm):** {abs(actual_next - pred_rf):,.2f}")

            st.subheader("📈 Context chart")
            ctx_start = max(idx_now - 60, 0)
            ctx_end = min(idx_now + 2, len(df_pred.index) - 1)
            ctx_range = df_pred.index[ctx_start : ctx_end + 1]

            fig_ctx = go.Figure()
            fig_ctx.add_trace(
                go.Scatter(x=ctx_range, y=df_pred.loc[ctx_range, ("Close", "AAPL")], name="Close")
            )
            fig_ctx.add_vline(x=pred_ts, line_dash="dot")
            if actual_next is not None:
                next_day = df_pred.index[idx_now + 1]
                fig_ctx.add_trace(
                    go.Scatter(x=[next_day], y=[pred_lr], mode="markers", name="Pred LR")
                )
                fig_ctx.add_trace(
                    go.Scatter(x=[next_day], y=[pred_rf], mode="markers", name="Pred RF")
                )
                fig_ctx.add_trace(
                    go.Scatter(x=[next_day], y=[actual_next], mode="markers", name="Actual")
                )
            fig_ctx.update_layout(
                title="Close context & next-day prediction", xaxis_rangeslider_visible=False
            )
            st.plotly_chart(fig_ctx, use_container_width=True)

# 11. EXTRA CHARTS
st.markdown("---")
st.subheader("📦 Một số biểu đồ phụ trợ")

col1, col2 = st.columns(2)
with col1:
    st.markdown("**Khối lượng giao dịch**")
    fig_vol = go.Figure()
    fig_vol.add_trace(go.Bar(x=df.index, y=df[("Volume", "AAPL")], name="Volume"))
    fig_vol.update_layout(xaxis_rangeslider_visible=False)
    st.plotly_chart(fig_vol, use_container_width=True)

with col2:
    st.markdown("**RSI(14) & Volatility(10d)**")
    fig_rsi = go.Figure()
    fig_rsi.add_trace(go.Scatter(x=df.index, y=df[("RSI14", "")], name="RSI14"))
    fig_rsi.add_hline(y=70)
    fig_rsi.add_hline(y=30)
    fig_rsi.update_layout(title="RSI(14)")
    st.plotly_chart(fig_rsi, use_container_width=True)

    fig_vola = go.Figure()
    fig_vola.add_trace(
        go.Scatter(x=df.index, y=df[("Volatility_10d", "")], name="Volatility_10d")
    )
    fig_vola.update_layout(title="Rolling Volatility (10d)")
    st.plotly_chart(fig_vola, use_container_width=True)
