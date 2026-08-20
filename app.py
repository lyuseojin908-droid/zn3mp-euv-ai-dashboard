
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import LeaveOneOut

st.set_page_config(
    page_title="Zn–3MP EUV Resist AI Dashboard",
    page_icon="🧪",
    layout="wide"
)

# -----------------------------
# 1) Data
# -----------------------------
@st.cache_data
def load_data():
    # 'figure' points are approximate values read from Figure 2.
    return pd.DataFrame({
        "temperature_C": [
            80, 90, 100,
            80, 90, 100, 110, 120,
            90, 90,
            90, 90
        ],
        "pressure_Torr": [
            1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0,
            0.5, 2.0,
            0.5, 2.0
        ],
        "underlayer": [
            0, 0, 0,
            1, 1, 1, 1, 1,
            0, 0,
            1, 1
        ],
        "dev_rate_nm_cycle": [
            1.17, 2.50, 4.00,
            1.00, 2.00, 3.30, 6.60, 9.80,
            1.25, 5.00,
            1.00, 4.00
        ],
        "source": [
            "text", "text", "figure",
            "text", "text", "figure", "figure", "figure",
            "text", "figure",
            "figure", "figure"
        ]
    })

df = load_data()

# -----------------------------
# 2) Model + validation
# -----------------------------
def make_kernel():
    return (
        ConstantKernel(1.0, (1e-2, 1e2))
        * RBF(
            length_scale=[1.0, 1.0, 1.0],
            length_scale_bounds=(1e-2, 1e2)
        )
        + WhiteKernel(
            noise_level=0.05,
            noise_level_bounds=(1e-5, 1.0)
        )
    )

@st.cache_resource
def train_model(data):
    X = data[["temperature_C", "pressure_Torr", "underlayer"]].values
    y = data["dev_rate_nm_cycle"].values

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    model = GaussianProcessRegressor(
        kernel=make_kernel(),
        normalize_y=True,
        n_restarts_optimizer=10,
        random_state=42
    )
    model.fit(Xs, y)
    return scaler, model

@st.cache_data
def loocv_metrics(data):
    X = data[["temperature_C", "pressure_Torr", "underlayer"]].values
    y = data["dev_rate_nm_cycle"].values

    loo = LeaveOneOut()
    p_lin = np.zeros(len(y))
    p_gpr = np.zeros(len(y))

    for train_idx, test_idx in loo.split(X):
        Xtr, Xte = X[train_idx], X[test_idx]
        ytr = y[train_idx]

        lin = LinearRegression()
        lin.fit(Xtr, ytr)
        p_lin[test_idx] = lin.predict(Xte)

        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xtr)
        Xte_s = sc.transform(Xte)

        gpr = GaussianProcessRegressor(
            kernel=make_kernel(),
            normalize_y=True,
            n_restarts_optimizer=5,
            random_state=42
        )
        gpr.fit(Xtr_s, ytr)
        p_gpr[test_idx] = gpr.predict(Xte_s)

    return {
        "linear_mae": mean_absolute_error(y, p_lin),
        "linear_rmse": np.sqrt(mean_squared_error(y, p_lin)),
        "gpr_mae": mean_absolute_error(y, p_gpr),
        "gpr_rmse": np.sqrt(mean_squared_error(y, p_gpr)),
    }

scaler, gpr = train_model(df)
metrics = loocv_metrics(df)

# -----------------------------
# 3) Prediction helpers
# -----------------------------
def predict_one(temp, pressure, underlayer):
    X = np.array([[temp, pressure, underlayer]])
    Xs = scaler.transform(X)
    mean, std = gpr.predict(Xs, return_std=True)
    return float(mean[0]), float(std[0])

def make_map(underlayer):
    temps = np.linspace(80, 120, 81)
    pressures = np.linspace(0.5, 2.0, 61)
    T, P = np.meshgrid(temps, pressures)

    grid = np.column_stack([
        T.ravel(),
        P.ravel(),
        np.full(T.size, underlayer)
    ])
    grid_s = scaler.transform(grid)
    mean, std = gpr.predict(grid_s, return_std=True)

    return T, P, mean.reshape(T.shape), std.reshape(T.shape)

def candidate_table(underlayer=1):
    T, P, mean, std = make_map(underlayer)
    cand = pd.DataFrame({
        "temperature_C": T.ravel(),
        "pressure_Torr": P.ravel(),
        "underlayer": underlayer,
        "pred_rate": mean.ravel(),
        "uncertainty": std.ravel()
    })

    # Remove points too close to existing experiments
    base = df[df["underlayer"] == underlayer]

    keep = []
    for _, row in cand.iterrows():
        close = False
        for _, r in base.iterrows():
            if (
                abs(row["temperature_C"] - r["temperature_C"]) < 1.0
                and abs(row["pressure_Torr"] - r["pressure_Torr"]) < 0.05
            ):
                close = True
                break
        keep.append(not close)

    cand = cand[np.array(keep)].copy()
    cand["ucb_score"] = cand["pred_rate"] + cand["uncertainty"]
    return cand

# -----------------------------
# 4) UI
# -----------------------------
st.title("Zn–3MP EUV Resist AI Process Dashboard")
st.caption(
    "Gaussian Process Regression으로 건식현상 속도와 예측 불확실성을 추정하고 "
    "후속 실험 후보를 탐색하는 데모 대시보드"
)

st.info(
    "주의: 데이터 12개 중 일부는 논문 Figure 2에서 읽은 근사값입니다. "
    "따라서 이 대시보드는 공정 탐색용 모델이며, 실험 검증 전 예측값을 최적조건으로 확정하면 안 됩니다."
)

with st.sidebar:
    st.header("공정조건 입력")
    temp = st.slider("Temperature (°C)", 80.0, 120.0, 105.0, 0.5)
    pressure = st.slider("hfacH Pressure (Torr)", 0.5, 2.0, 1.5, 0.025)
    underlayer_label = st.selectbox(
        "Al₂O₃ Underlayer",
        ["With underlayer", "Without underlayer"]
    )
    underlayer = 1 if underlayer_label == "With underlayer" else 0

    st.divider()
    st.markdown("**모델 입력 변수**")
    st.write("• Temperature")
    st.write("• hfacH Pressure")
    st.write("• Al₂O₃ Underlayer")

pred, unc = predict_one(temp, pressure, underlayer)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Predicted Rate", f"{pred:.2f} nm/cycle")
c2.metric("Prediction Uncertainty", f"± {unc:.2f}")
c3.metric("GPR LOOCV MAE", f"{metrics['gpr_mae']:.2f}")
c4.metric("Linear LOOCV MAE", f"{metrics['linear_mae']:.2f}")

if unc < 0.25:
    st.success("현재 입력조건은 모델이 비교적 신뢰도 높게 예측하는 영역입니다.")
elif unc < 0.70:
    st.warning("현재 입력조건은 중간 수준의 예측 불확실성을 갖습니다.")
else:
    st.error("현재 입력조건은 예측 불확실성이 큰 영역입니다. 후속 실험 검증이 우선됩니다.")

tab1, tab2, tab3, tab4 = st.tabs([
    "Prediction Map",
    "Uncertainty Map",
    "Suggested Experiments",
    "Training Data"
])

with tab1:
    T, P, mean_map, std_map = make_map(underlayer)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    contour = ax.contourf(T, P, mean_map, levels=25)
    fig.colorbar(contour, ax=ax, label="Predicted Development Rate (nm/cycle)")

    exp = df[df["underlayer"] == underlayer]
    ax.scatter(
        exp["temperature_C"],
        exp["pressure_Torr"],
        marker="x",
        s=90,
        label="Experimental data"
    )
    ax.scatter(
        [temp], [pressure],
        marker="*",
        s=220,
        label="Selected condition"
    )

    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("hfacH Pressure (Torr)")
    ax.set_title("GPR Prediction Map")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)

with tab2:
    T, P, mean_map, std_map = make_map(underlayer)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    contour = ax.contourf(T, P, std_map, levels=25)
    fig.colorbar(contour, ax=ax, label="Prediction Uncertainty")

    exp = df[df["underlayer"] == underlayer]
    ax.scatter(
        exp["temperature_C"],
        exp["pressure_Torr"],
        marker="x",
        s=90,
        label="Experimental data"
    )
    ax.scatter(
        [temp], [pressure],
        marker="*",
        s=220,
        label="Selected condition"
    )

    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("hfacH Pressure (Torr)")
    ax.set_title("GPR Uncertainty Map")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)

with tab3:
    cand = candidate_table(underlayer)

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.subheader("탐색 우선")
        st.caption("불확실성이 큰 미측정 조건")
        st.dataframe(
            cand.sort_values("uncertainty", ascending=False)
                .head(10)
                .round(3),
            use_container_width=True
        )

    with col_b:
        st.subheader("고속 현상 후보")
        st.caption("예측 development rate가 높은 조건")
        st.dataframe(
            cand.sort_values("pred_rate", ascending=False)
                .head(10)
                .round(3),
            use_container_width=True
        )

    with col_c:
        st.subheader("UCB 우선")
        st.caption("높은 성능 가능성 + 높은 정보가치")
        st.dataframe(
            cand.sort_values("ucb_score", ascending=False)
                .head(10)
                .round(3),
            use_container_width=True
        )

    st.markdown("### 권장 후속 실험 3종")
    selected = pd.DataFrame({
        "목적": ["Exploration", "Validation", "Factor check"],
        "Temperature (°C)": [120.0, 105.0, 120.0],
        "Pressure (Torr)": [2.0, 1.5, 0.5],
        "설명": [
            "고성능 가능성과 불확실성이 동시에 큰 영역 탐색",
            "미측정 중간영역에서 interpolation 성능 확인",
            "고온에서 압력 효과를 분리해 확인"
        ]
    })

    preds, uncs = [], []
    for _, r in selected.iterrows():
        m, s = predict_one(
            r["Temperature (°C)"],
            r["Pressure (Torr)"],
            1
        )
        preds.append(m)
        uncs.append(s)

    selected["Predicted rate"] = np.round(preds, 3)
    selected["Uncertainty"] = np.round(uncs, 3)

    st.dataframe(selected, use_container_width=True)

with tab4:
    view = df.copy()
    view["underlayer"] = view["underlayer"].map({0: "No", 1: "Yes"})
    st.dataframe(view, use_container_width=True)

    st.markdown("### 데이터 출처")
    st.write(
        "`text`는 논문 본문에 수치가 명시된 값, "
        "`figure`는 Figure 2에서 읽은 근사값을 의미합니다."
    )

st.divider()
st.caption(
    "Model: Gaussian Process Regression | "
    "Validation: Leave-One-Out Cross Validation | "
    "Target: Development Rate (nm/cycle)"
)
