import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance ML",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (Black & White theme) ─────────────────────────────────────────
st.markdown("""
<style>
/* Global background */
.stApp { background-color: #000000; color: #ffffff; }
[data-testid="stSidebar"] { background: #111111; border-right: 1px solid #333333; }
[data-testid="stSidebar"] * { color: #ffffff !important; }
[data-testid="stSidebar"] .stRadio label { font-size: 15px; padding: 6px 0; }

/* Metric cards */
.metric-card {
    background: #111111; border-radius: 10px; padding: 18px 22px;
    margin: 6px 0; border-left: 4px solid #ffffff;
}
.metric-card h3 { color: #aaaaaa; font-size: 13px; margin: 0 0 4px; text-transform: uppercase; letter-spacing: .05em; }
.metric-card h2 { color: #ffffff; font-size: 26px; margin: 0; font-weight: 700; }

/* Pipeline step cards */
.pipeline-step {
    background: #111111; border: 1px solid #333333;
    border-radius: 10px; padding: 14px 12px; text-align: center;
    min-height: 120px;
}
.pipeline-step h4 { color: #ffffff; font-size: 14px; font-weight: 700; margin: 0 0 6px; }
.pipeline-step p  { color: #aaaaaa; font-size: 12px; margin: 2px 0; line-height: 1.4; }

/* Section titles */
.section-title { font-size: 26px; font-weight: 700; color: #ffffff; margin-bottom: 4px; }
.section-sub   { color: #aaaaaa; font-size: 14px; margin-bottom: 20px; }

/* Tabs */
.stTabs [data-baseweb="tab"] { font-size: 14px; color: #ffffff; }
.stTabs [data-baseweb="tab-list"] { background-color: #111111; }

/* Dataframe */
[data-testid="stDataFrame"] { background: #111111; }

/* Selectbox / slider labels */
label { color: #ffffff !important; }

/* Buttons */
.stButton > button { background: #ffffff; color: #000000; border: none; font-weight: 700; }
.stButton > button:hover { background: #cccccc; }

/* Form submit button */
.stFormSubmitButton > button { background: #ffffff !important; color: #000000 !important; font-weight: 700 !important; }

/* Info / success / warning boxes */
.stAlert { background: #111111 !important; border: 1px solid #333333 !important; color: #ffffff !important; }
</style>
""", unsafe_allow_html=True)

# ── Matplotlib global style (B&W) ─────────────────────────────────────────────
BG_COLOR   = "#000000"
CARD_COLOR = "#111111"
TEXT_COLOR = "#ffffff"
MUTED_COLOR= "#aaaaaa"
BORDER_COLOR="#333333"

PALETTE = ["#ffffff","#bbbbbb","#888888","#555555","#dddddd","#444444"]

def style_ax(ax):
    ax.set_facecolor(CARD_COLOR)
    ax.tick_params(colors=MUTED_COLOR)
    ax.spines[:].set_color(BORDER_COLOR)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(MUTED_COLOR)

def styled_fig(w=10, h=5, ncols=1, nrows=1):
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), facecolor=BG_COLOR)
    return fig, axes

# ── Global new_feats dictionary (used across pages) ───────────────────────────
NEW_FEATS = {
    "avg_parent_edu":    ("(Medu + Fedu) / 2",          "Average parental education level"),
    "alc_total":         ("Dalc + Walc",                 "Total alcohol consumption (weekday + weekend)"),
    "social_score":      ("goout + freetime",            "Combined social activity score"),
    "support_score":     ("schoolsup + famsup + paid",   "Sum of academic support channels"),
    "prev_avg":          ("(G1 + G2) / 2",               "Average of first two period grades"),
    "improvement":       ("G2 - G1",                     "Grade improvement from period 1 to 2"),
    "study_efficiency":  ("studytime / (failures + 1)",  "Study time normalised by failures"),
    "family_stability":  ("(famrel + Pstatus) / 2",      "Combined family stability index"),
}

# ── Data loading & caching ────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("student_data.csv")
    return df

@st.cache_data
def preprocess(df):
    dfc = df.copy()
    binary_cols = ["schoolsup","famsup","paid","activities","nursery",
                   "higher","internet","romantic"]
    for c in binary_cols:
        dfc[c] = (dfc[c] == "yes").astype(int)
    cat_cols = ["school","sex","address","famsize","Pstatus",
                "Mjob","Fjob","reason","guardian"]
    le = LabelEncoder()
    for c in cat_cols:
        dfc[c] = le.fit_transform(dfc[c])
    return dfc

@st.cache_data
def engineer_features(dfc):
    df2 = dfc.copy()
    df2["avg_parent_edu"]   = (df2["Medu"] + df2["Fedu"]) / 2
    df2["alc_total"]        = df2["Dalc"] + df2["Walc"]
    df2["social_score"]     = df2["goout"] + df2["freetime"]
    df2["support_score"]    = df2["schoolsup"] + df2["famsup"] + df2["paid"]
    df2["prev_avg"]         = (df2["G1"] + df2["G2"]) / 2
    df2["improvement"]      = df2["G2"] - df2["G1"]
    df2["study_efficiency"] = df2["studytime"] / (df2["failures"] + 1)
    df2["family_stability"] = (df2["famrel"] + df2["Pstatus"]) / 2
    return df2

@st.cache_data
def train_models(X_train, X_test, y_train, y_test):
    models = {
        "Linear Regression":  LinearRegression(),
        "Ridge Regression":   Ridge(alpha=1.0),
        "Lasso Regression":   Lasso(alpha=0.1),
        "Decision Tree":      DecisionTreeRegressor(max_depth=6, random_state=42),
        "Random Forest":      RandomForestRegressor(n_estimators=200, random_state=42),
        "Gradient Boosting":  GradientBoostingRegressor(n_estimators=200, random_state=42),
    }
    results = {}
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        cv    = cross_val_score(model, X_train, y_train, cv=kf, scoring="r2")
        results[name] = {
            "model":  model,
            "preds":  preds,
            "rmse":   np.sqrt(mean_squared_error(y_test, preds)),
            "mae":    mean_absolute_error(y_test, preds),
            "r2":     r2_score(y_test, preds),
            "cv_r2":  cv.mean(),
            "cv_std": cv.std(),
        }
    best = max(results, key=lambda k: results[k]["r2"])
    return results, best

# ── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 Student ML")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠  App Overview",
         "📊  Dataset Overview",
         "🧹  Data Cleaning",
         "⚙️  Feature Engineering",
         "🏋️  Model Training",
         "📈  Model Comparison",
         "🔍  Explainability",
         "🎯  Predict"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Dataset:** Student Performance  \n**Students:** 395  \n**Target:** Final Grade (G3)")

# ── Load & prepare data ───────────────────────────────────────────────────────
df_raw  = load_data()
df_enc  = preprocess(df_raw)
df_feat = engineer_features(df_enc)

FEATURE_COLS = [c for c in df_feat.columns if c not in ["G3"]]
X = df_feat[FEATURE_COLS]
y = df_feat["G3"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler  = StandardScaler()
X_tr_sc = scaler.fit_transform(X_train)
X_te_sc = scaler.transform(X_test)

model_results, best_model_name = train_models(
    pd.DataFrame(X_tr_sc, columns=FEATURE_COLS),
    pd.DataFrame(X_te_sc,  columns=FEATURE_COLS),
    y_train.values, y_test.values
)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: App Overview
# ══════════════════════════════════════════════════════════════════════════════
if "App Overview" in page:
    st.markdown('<p class="section-title">🎓 Student Performance Prediction</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">End-to-end ML pipeline · Feature engineering · Explainability · Live prediction</p>', unsafe_allow_html=True)
    st.markdown(f"**Dataset:** Student Performance (Math) — **{len(df_raw)} students**, two schools (GP & MS), Portugal")
    st.markdown("---")

    steps = [
        ("📦","Dataset","395 rows · 33 features","GP & MS schools","Portugal"),
        ("🧹","Data Cleaning","Encode categoricals","Binary mapping","Missing check"),
        ("⚙️","Feature Engineering","8 new features","Avg parent edu","Study efficiency"),
        ("🏋️","Model Training","6 algorithms","5-fold CV","Best model select"),
        ("📈","Comparison","RMSE · MAE · R²","CV score","Leaderboard"),
        ("🔍","Explainability","Feature importance","Permutation imp.","Error analysis"),
        ("🎯","Predict","Live grade estimate","New student input","Confidence"),
    ]
    cols = st.columns(len(steps))
    for col, (icon, title, d1, d2, d3) in zip(cols, steps):
        with col:
            st.markdown(f"""
            <div class="pipeline-step">
                <div style="font-size:22px">{icon}</div>
                <h4>{title}</h4>
                <p>{d1}</p><p>{d2}</p><p>{d3}</p>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    best = model_results[best_model_name]
    c1, c2, c3, c4, c5 = st.columns(5)
    for col, label, val in zip(
        [c1,c2,c3,c4,c5],
        ["Total Students","Features (raw)","Engineered Features","Best Model R²","Best Model RMSE"],
        [len(df_raw), "33", str(len(FEATURE_COLS)), f"{best['r2']:.3f}", f"{best['rmse']:.2f}"]
    ):
        with col:
            st.markdown(f'<div class="metric-card"><h3>{label}</h3><h2>{val}</h2></div>', unsafe_allow_html=True)

    st.markdown(f"""
<br>
<div class="metric-card">
<h3>🏆 Best Model</h3>
<h2>{best_model_name}</h2>
</div>
""", unsafe_allow_html=True)

    st.markdown("### Grade Distribution (G3)")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), facecolor=BG_COLOR)
    for ax, col, shade, label in zip(axes, ["G1","G2","G3"], PALETTE[:3],
                                      ["Period 1 (G1)","Period 2 (G2)","Final (G3)"]):
        style_ax(ax)
        ax.hist(df_raw[col], bins=15, color=shade, alpha=0.9, edgecolor=BG_COLOR)
        ax.set_title(label, color=TEXT_COLOR, fontsize=13)
        ax.set_xlabel("Grade", color=MUTED_COLOR)
        ax.set_ylabel("Count", color=MUTED_COLOR)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Dataset Overview
# ══════════════════════════════════════════════════════════════════════════════
elif "Dataset Overview" in page:
    st.markdown('<p class="section-title">📊 Dataset Overview</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Explore the raw student performance dataset</p>', unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs(["📋 Data Table","📈 Distributions","🔗 Correlations","🎯 Target Analysis"])

    with t1:
        st.markdown(f"**Shape:** {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")
        st.dataframe(df_raw.head(50), use_container_width=True, height=420)
        desc_df = pd.DataFrame({
            "Column": df_raw.columns,
            "Type":   df_raw.dtypes.astype(str).values,
            "Unique": [df_raw[c].nunique() for c in df_raw.columns],
            "Nulls":  df_raw.isnull().sum().values,
            "Sample": [str(df_raw[c].iloc[0]) for c in df_raw.columns],
        })
        st.dataframe(desc_df, use_container_width=True)

    with t2:
        num_cols = df_raw.select_dtypes(include=np.number).columns.tolist()
        sel = st.selectbox("Select column", num_cols, index=num_cols.index("G3"))
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor=BG_COLOR)
        for ax in axes: style_ax(ax)
        axes[0].hist(df_raw[sel].dropna(), bins=20, color=PALETTE[0], alpha=0.9, edgecolor=BG_COLOR)
        axes[0].set_title(f"Distribution of {sel}", color=TEXT_COLOR)
        axes[0].set_xlabel(sel, color=MUTED_COLOR); axes[0].set_ylabel("Count", color=MUTED_COLOR)
        axes[1].boxplot(df_raw[sel].dropna(), patch_artist=True,
                        boxprops=dict(facecolor=PALETTE[1], color=PALETTE[0]),
                        whiskerprops=dict(color=PALETTE[0]),
                        capprops=dict(color=PALETTE[0]),
                        medianprops=dict(color=TEXT_COLOR, linewidth=2),
                        flierprops=dict(marker="o", color=PALETTE[2], alpha=0.5))
        axes[1].set_title(f"Box Plot of {sel}", color=TEXT_COLOR)
        st.pyplot(fig); plt.close()

        cat_cols_raw = df_raw.select_dtypes(include="object").columns.tolist()
        if cat_cols_raw:
            st.markdown("#### Categorical Columns")
            cc = st.selectbox("Select categorical column", cat_cols_raw)
            vc = df_raw[cc].value_counts()
            fig2, ax2 = plt.subplots(figsize=(8, 4), facecolor=BG_COLOR)
            style_ax(ax2)
            bars = ax2.bar(vc.index.astype(str), vc.values,
                           color=PALETTE[:len(vc)], edgecolor=BG_COLOR)
            ax2.set_title(f"Value counts: {cc}", color=TEXT_COLOR)
            for bar in bars:
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                         str(int(bar.get_height())), ha="center", va="bottom",
                         color=TEXT_COLOR, fontsize=10)
            st.pyplot(fig2); plt.close()

    with t3:
        num_df = df_raw.select_dtypes(include=np.number)
        corr   = num_df.corr()
        fig, ax = plt.subplots(figsize=(14, 11), facecolor=BG_COLOR)
        style_ax(ax)
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, ax=ax, cmap="gray", center=0,
                    linewidths=0.5, linecolor=BG_COLOR,
                    annot=True, fmt=".2f", annot_kws={"size": 7, "color": TEXT_COLOR},
                    cbar_kws={"shrink": 0.8})
        ax.set_title("Feature Correlation Matrix", color=TEXT_COLOR, fontsize=14, pad=10)
        ax.tick_params(colors=MUTED_COLOR, labelsize=8)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

        g3_corr = corr["G3"].drop("G3").sort_values(key=abs, ascending=False).head(12)
        fig2, ax2 = plt.subplots(figsize=(9, 5), facecolor=BG_COLOR)
        style_ax(ax2)
        colors_bar = [PALETTE[0] if v > 0 else PALETTE[2] for v in g3_corr.values]
        ax2.barh(g3_corr.index, g3_corr.values, color=colors_bar, edgecolor=BG_COLOR)
        ax2.axvline(0, color=MUTED_COLOR, linewidth=0.8)
        ax2.set_title("Top Correlations with Final Grade (G3)", color=TEXT_COLOR, fontsize=13)
        st.pyplot(fig2); plt.close()

    with t4:
        col1, col2 = st.columns(2)
        with col1:
            xvar = st.selectbox("X-axis feature", ["studytime","failures","absences","age","Medu","Fedu"], key="t4x")
        with col2:
            hue_var = st.selectbox("Color by", ["sex","school","higher","internet","address"], key="t4h")
        fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG_COLOR)
        style_ax(ax)
        for i, grp in enumerate(df_raw[hue_var].unique()):
            sub = df_raw[df_raw[hue_var] == grp]
            ax.scatter(sub[xvar], sub["G3"], alpha=0.6, s=35,
                       color=PALETTE[i % len(PALETTE)], label=str(grp))
        ax.set_xlabel(xvar, color=MUTED_COLOR); ax.set_ylabel("Final Grade G3", color=MUTED_COLOR)
        ax.set_title(f"G3 vs {xvar} colored by {hue_var}", color=TEXT_COLOR)
        ax.legend(labelcolor=TEXT_COLOR, facecolor=CARD_COLOR, edgecolor=BORDER_COLOR)
        st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Data Cleaning
# ══════════════════════════════════════════════════════════════════════════════
elif "Data Cleaning" in page:
    st.markdown('<p class="section-title">🧹 Data Cleaning</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Handling missing values, encoding, and outlier detection</p>', unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["🔎 Missing Values","🔢 Encoding","📦 Outliers"])

    with t1:
        missing = df_raw.isnull().sum()
        pct     = (missing / len(df_raw) * 100).round(2)
        miss_df = pd.DataFrame({"Missing Count": missing, "Missing %": pct})
        st.dataframe(miss_df, use_container_width=True)
        if missing.sum() == 0:
            st.success("✅ No missing values detected in the dataset!")
        else:
            st.warning(f"⚠️ {missing.sum()} missing values found.")
        fig, ax = plt.subplots(figsize=(12, 4), facecolor=BG_COLOR)
        style_ax(ax)
        ax.bar(miss_df.index, miss_df["Missing %"],
               color=[PALETTE[2] if v > 0 else PALETTE[0] for v in miss_df["Missing %"]])
        ax.set_title("Missing Value % per Column", color=TEXT_COLOR)
        ax.set_ylabel("Missing %", color=MUTED_COLOR)
        ax.tick_params(axis="x", rotation=90)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with t2:
        cat_cols_raw = df_raw.select_dtypes(include="object").columns.tolist()
        bin_cols = ["schoolsup","famsup","paid","activities","nursery","higher","internet","romantic"]
        enc_info = []
        for c in cat_cols_raw:
            enc_info.append({"Column": c, "Original Values": ", ".join(df_raw[c].unique()[:6].astype(str)),
                             "Strategy": "LabelEncoder", "Unique Count": df_raw[c].nunique()})
        for c in bin_cols:
            enc_info.append({"Column": c, "Original Values": "yes / no",
                             "Strategy": "Binary (yes=1, no=0)", "Unique Count": 2})
        st.dataframe(pd.DataFrame(enc_info), use_container_width=True)
        sample_col = st.selectbox("Preview column", cat_cols_raw)
        prev = pd.DataFrame({
            "Original": df_raw[sample_col].head(15).values,
            "Encoded":  df_enc[sample_col].head(15).values,
        })
        st.dataframe(prev, use_container_width=True)

    with t3:
        num_cols = df_raw.select_dtypes(include=np.number).columns.tolist()
        sel_col  = st.selectbox("Select column to inspect", num_cols, index=num_cols.index("absences"))
        data     = df_raw[sel_col].dropna()
        Q1, Q3   = data.quantile(0.25), data.quantile(0.75)
        IQR      = Q3 - Q1
        lb, ub   = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        out_cnt  = ((data < lb) | (data > ub)).sum()

        c1, c2, c3, c4 = st.columns(4)
        for col_w, lbl, val in zip([c1,c2,c3,c4],
            ["Mean","Std Dev","Outliers (IQR)","Skewness"],
            [f"{data.mean():.2f}", f"{data.std():.2f}", str(out_cnt), f"{data.skew():.2f}"]):
            with col_w:
                st.markdown(f'<div class="metric-card"><h3>{lbl}</h3><h2>{val}</h2></div>', unsafe_allow_html=True)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor=BG_COLOR)
        for ax in axes: style_ax(ax)
        axes[0].boxplot(data, vert=True, patch_artist=True,
                        boxprops=dict(facecolor=PALETTE[1], color=PALETTE[0]),
                        whiskerprops=dict(color=PALETTE[0]),
                        capprops=dict(color=PALETTE[0]),
                        medianprops=dict(color=TEXT_COLOR, linewidth=2),
                        flierprops=dict(marker="o", color=PALETTE[2], alpha=0.6, markersize=5))
        axes[0].set_title(f"Box Plot: {sel_col}", color=TEXT_COLOR)
        axes[1].hist(data, bins=25, color=PALETTE[0], edgecolor=BG_COLOR, alpha=0.9)
        axes[1].axvline(lb, color=PALETTE[2], lw=1.5, linestyle="--", label=f"Lower: {lb:.1f}")
        axes[1].axvline(ub, color=PALETTE[2], lw=1.5, linestyle="--", label=f"Upper: {ub:.1f}")
        axes[1].set_title(f"Distribution: {sel_col}", color=TEXT_COLOR)
        axes[1].legend(labelcolor=TEXT_COLOR, facecolor=CARD_COLOR, edgecolor=BORDER_COLOR, fontsize=9)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

        if out_cnt > 0:
            st.warning(f"⚠️ {out_cnt} outliers detected in '{sel_col}' using IQR method.")
        else:
            st.success(f"✅ No outliers in '{sel_col}' using IQR method.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Feature Engineering
# ══════════════════════════════════════════════════════════════════════════════
elif "Feature Engineering" in page:
    st.markdown('<p class="section-title">⚙️ Feature Engineering</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Derived features that boost model accuracy</p>', unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["📐 New Features","📊 Feature Impact","🏆 Feature Importance"])

    with t1:
        rows = []
        for fname, (formula, desc) in NEW_FEATS.items():
            rows.append({"Feature": fname, "Formula": formula, "Description": desc,
                         "Mean": f"{df_feat[fname].mean():.2f}",
                         "Std":  f"{df_feat[fname].std():.2f}"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        feat_sel = st.selectbox("Preview feature vs G3", list(NEW_FEATS.keys()),
                                index=list(NEW_FEATS.keys()).index("prev_avg"))
        fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG_COLOR)
        style_ax(ax)
        ax.scatter(df_feat[feat_sel], df_feat["G3"], alpha=0.5, s=30, color=PALETTE[0])
        z  = np.polyfit(df_feat[feat_sel], df_feat["G3"], 1)
        xs = np.linspace(df_feat[feat_sel].min(), df_feat[feat_sel].max(), 100)
        ax.plot(xs, np.poly1d(z)(xs), color=PALETTE[2], lw=2, label="Trend")
        corr_val = df_feat[feat_sel].corr(df_feat["G3"])
        ax.set_title(f"{feat_sel} vs G3  (corr={corr_val:.3f})", color=TEXT_COLOR)
        ax.set_xlabel(feat_sel, color=MUTED_COLOR); ax.set_ylabel("G3", color=MUTED_COLOR)
        ax.legend(labelcolor=TEXT_COLOR, facecolor=CARD_COLOR, edgecolor=BORDER_COLOR)
        st.pyplot(fig); plt.close()

    with t2:
        corr_all = df_feat.corr()["G3"].drop("G3").sort_values(key=abs, ascending=False).head(20)
        fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG_COLOR)
        style_ax(ax)
        colors_bar = [PALETTE[0] if v > 0 else PALETTE[2] for v in corr_all.values]
        bars = ax.barh(corr_all.index, corr_all.values, color=colors_bar, edgecolor=BG_COLOR)
        ax.axvline(0, color=MUTED_COLOR, linewidth=0.8)
        ax.set_title("Feature Correlation with G3 (incl. engineered)", color=TEXT_COLOR, fontsize=13)
        for bar, name in zip(bars, corr_all.index):
            if name in NEW_FEATS:
                bar.set_edgecolor(MUTED_COLOR); bar.set_linewidth(2)
        white_p  = mpatches.Patch(color=PALETTE[0], label="Positive correlation")
        grey_p   = mpatches.Patch(color=PALETTE[2], label="Negative correlation")
        eng_p    = mpatches.Patch(edgecolor=MUTED_COLOR, facecolor="none", linewidth=2, label="New feature")
        ax.legend(handles=[white_p, grey_p, eng_p],
                  labelcolor=TEXT_COLOR, facecolor=CARD_COLOR, edgecolor=BORDER_COLOR, fontsize=9)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with t3:
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_tr_sc, y_train)
        fi = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False).head(20)
        fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG_COLOR)
        style_ax(ax)
        colors_fi = [PALETTE[2] if n in NEW_FEATS else PALETTE[0] for n in fi.index]
        ax.barh(fi.index, fi.values, color=colors_fi, edgecolor=BG_COLOR)
        ax.set_title("Random Forest Feature Importance (top 20)", color=TEXT_COLOR, fontsize=13)
        ax.set_xlabel("Importance", color=MUTED_COLOR)
        p1 = mpatches.Patch(color=PALETTE[0], label="Original feature")
        p2 = mpatches.Patch(color=PALETTE[2], label="Engineered feature")
        ax.legend(handles=[p1,p2], labelcolor=TEXT_COLOR, facecolor=CARD_COLOR, edgecolor=BORDER_COLOR)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Model Training
# ══════════════════════════════════════════════════════════════════════════════
elif "Model Training" in page:
    st.markdown('<p class="section-title">🏋️ Model Training</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">6 regression algorithms · 5-fold cross-validation · Scaled features</p>', unsafe_allow_html=True)

    model_choice = st.selectbox("Select model to inspect", list(model_results.keys()))
    res = model_results[model_choice]

    c1, c2, c3, c4 = st.columns(4)
    for col_w, lbl, val in zip([c1,c2,c3,c4],
        ["RMSE","MAE","R² Score","CV R² (mean±std)"],
        [f"{res['rmse']:.3f}", f"{res['mae']:.3f}", f"{res['r2']:.3f}",
         f"{res['cv_r2']:.3f} ± {res['cv_std']:.3f}"]):
        with col_w:
            st.markdown(f'<div class="metric-card"><h3>{lbl}</h3><h2>{val}</h2></div>', unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["📉 Actual vs Predicted","📊 Residuals","🔀 Cross-Validation"])

    with t1:
        fig, ax = plt.subplots(figsize=(8, 6), facecolor=BG_COLOR)
        style_ax(ax)
        ax.scatter(y_test, res["preds"], alpha=0.6, color=PALETTE[0], s=40, zorder=3)
        mn, mx = min(y_test.min(), res["preds"].min()), max(y_test.max(), res["preds"].max())
        ax.plot([mn, mx], [mn, mx], color=PALETTE[2], lw=2, linestyle="--", label="Perfect")
        ax.set_xlabel("Actual G3", color=MUTED_COLOR); ax.set_ylabel("Predicted G3", color=MUTED_COLOR)
        ax.set_title(f"Actual vs Predicted — {model_choice}", color=TEXT_COLOR)
        ax.legend(labelcolor=TEXT_COLOR, facecolor=CARD_COLOR, edgecolor=BORDER_COLOR)
        st.pyplot(fig); plt.close()

    with t2:
        residuals = y_test.values - res["preds"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=BG_COLOR)
        for ax in axes: style_ax(ax)
        axes[0].scatter(res["preds"], residuals, alpha=0.6, color=PALETTE[1], s=35)
        axes[0].axhline(0, color=PALETTE[2], lw=1.5, linestyle="--")
        axes[0].set_xlabel("Predicted", color=MUTED_COLOR); axes[0].set_ylabel("Residual", color=MUTED_COLOR)
        axes[0].set_title("Residuals vs Predicted", color=TEXT_COLOR)
        axes[1].hist(residuals, bins=20, color=PALETTE[0], edgecolor=BG_COLOR, alpha=0.9)
        axes[1].axvline(0, color=PALETTE[2], lw=1.5, linestyle="--")
        axes[1].set_title("Residual Distribution", color=TEXT_COLOR)
        axes[1].set_xlabel("Residual", color=MUTED_COLOR)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with t3:
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(res["model"],
                                    pd.DataFrame(X_tr_sc, columns=FEATURE_COLS),
                                    y_train, cv=kf, scoring="r2")
        fig, ax = plt.subplots(figsize=(8, 5), facecolor=BG_COLOR)
        style_ax(ax)
        fold_labels = [f"Fold {i+1}" for i in range(5)]
        bars = ax.bar(fold_labels, cv_scores, color=PALETTE[:5], edgecolor=BG_COLOR)
        ax.axhline(cv_scores.mean(), color=MUTED_COLOR, lw=2, linestyle="--",
                   label=f"Mean R²: {cv_scores.mean():.3f}")
        ax.set_title(f"5-Fold CV R² — {model_choice}", color=TEXT_COLOR)
        ax.set_ylabel("R² Score", color=MUTED_COLOR)
        for bar, v in zip(bars, cv_scores):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", color=TEXT_COLOR, fontsize=10)
        ax.legend(labelcolor=TEXT_COLOR, facecolor=CARD_COLOR, edgecolor=BORDER_COLOR)
        st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Model Comparison
# ══════════════════════════════════════════════════════════════════════════════
elif "Model Comparison" in page:
    st.markdown('<p class="section-title">📈 Model Comparison</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Side-by-side leaderboard across all trained models</p>', unsafe_allow_html=True)

    leaderboard = pd.DataFrame([
        {"Model": name, "R²": f"{r['r2']:.4f}", "RMSE": f"{r['rmse']:.4f}",
         "MAE": f"{r['mae']:.4f}", "CV R²": f"{r['cv_r2']:.4f}",
         "CV Std": f"{r['cv_std']:.4f}", "Best": "🏆" if name == best_model_name else ""}
        for name, r in sorted(model_results.items(), key=lambda x: -x[1]["r2"])
    ])
    st.dataframe(leaderboard, use_container_width=True, hide_index=True)

    t1, t2, t3 = st.tabs(["📊 Metric Bar Charts","📉 Scatter Overlay","🔁 CV Comparison"])

    with t1:
        metric = st.selectbox("Metric", ["r2","rmse","mae","cv_r2"], index=0)
        names  = list(model_results.keys())
        vals   = [model_results[n][metric] for n in names]
        fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG_COLOR)
        style_ax(ax)
        colors_bar = [PALETTE[2] if n == best_model_name else PALETTE[0] for n in names]
        bars = ax.bar(names, vals, color=colors_bar, edgecolor=BG_COLOR)
        ax.set_title(f"Model Comparison — {metric.upper()}", color=TEXT_COLOR)
        ax.set_ylabel(metric.upper(), color=MUTED_COLOR)
        ax.tick_params(axis="x", rotation=20)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                    f"{v:.3f}", ha="center", color=TEXT_COLOR, fontsize=9)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with t2:
        fig, axes = plt.subplots(2, 3, figsize=(14, 9), facecolor=BG_COLOR)
        axes = axes.flatten()
        for ax, (name, res), shade in zip(axes, model_results.items(), PALETTE):
            style_ax(ax)
            ax.scatter(y_test, res["preds"], alpha=0.55, color=shade, s=20)
            ax.plot([0, 20], [0, 20], color=MUTED_COLOR, lw=1.5, linestyle="--")
            ax.set_title(f"{name}\nR²={res['r2']:.3f}", color=TEXT_COLOR, fontsize=9)
            ax.set_xlabel("Actual", color=MUTED_COLOR, fontsize=8)
            ax.set_ylabel("Predicted", color=MUTED_COLOR, fontsize=8)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with t3:
        fig, ax = plt.subplots(figsize=(11, 5), facecolor=BG_COLOR)
        style_ax(ax)
        x = np.arange(len(model_results))
        cv_means = [model_results[n]["cv_r2"] for n in model_results]
        cv_stds  = [model_results[n]["cv_std"] for n in model_results]
        ax.bar(x, cv_means, yerr=cv_stds, capsize=5,
               color=PALETTE[:len(x)], edgecolor=BG_COLOR,
               error_kw={"ecolor": MUTED_COLOR, "elinewidth": 1.5})
        ax.set_xticks(x)
        ax.set_xticklabels(list(model_results.keys()), rotation=20, ha="right", fontsize=9)
        ax.set_title("Cross-Validation R² (mean ± std)", color=TEXT_COLOR, fontsize=13)
        ax.set_ylabel("CV R²", color=MUTED_COLOR)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Explainability  ← BUG FIXED: uses NEW_FEATS (global dict)
# ══════════════════════════════════════════════════════════════════════════════
elif "Explainability" in page:
    st.markdown('<p class="section-title">🔍 Explainability</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Feature importance · Permutation importance · Error analysis</p>', unsafe_allow_html=True)

    best_res = model_results[best_model_name]
    best_mdl = best_res["model"]

    t1, t2, t3, t4 = st.tabs(["🌲 Tree Importance","🔀 Permutation","📉 Error Analysis","🎯 Grade Bins"])

    with t1:
        if hasattr(best_mdl, "feature_importances_"):
            fi = pd.Series(best_mdl.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False).head(20)
            fig, ax = plt.subplots(figsize=(10, 7), facecolor=BG_COLOR)
            style_ax(ax)
            # FIX: use NEW_FEATS instead of undefined new_feats
            colors_fi = [PALETTE[2] if n in NEW_FEATS else PALETTE[0] for n in fi.index]
            ax.barh(fi.index[::-1], fi.values[::-1], color=colors_fi[::-1], edgecolor=BG_COLOR)
            ax.set_title(f"Feature Importance — {best_model_name}", color=TEXT_COLOR, fontsize=13)
            ax.set_xlabel("Importance", color=MUTED_COLOR)
            p1 = mpatches.Patch(color=PALETTE[0], label="Original")
            p2 = mpatches.Patch(color=PALETTE[2], label="Engineered")
            ax.legend(handles=[p1,p2], labelcolor=TEXT_COLOR, facecolor=CARD_COLOR, edgecolor=BORDER_COLOR)
            plt.tight_layout()
            st.pyplot(fig); plt.close()
        else:
            st.info("Tree-based importance not available for this model.")
            if hasattr(best_mdl, "coef_"):
                coef = pd.Series(np.abs(best_mdl.coef_), index=FEATURE_COLS).sort_values(ascending=False).head(20)
                fig, ax = plt.subplots(figsize=(10, 7), facecolor=BG_COLOR)
                style_ax(ax)
                ax.barh(coef.index[::-1], coef.values[::-1], color=PALETTE[0], edgecolor=BG_COLOR)
                ax.set_title(f"Coefficient Magnitude — {best_model_name}", color=TEXT_COLOR)
                plt.tight_layout()
                st.pyplot(fig); plt.close()

    with t2:
        with st.spinner("Computing permutation importance on test set…"):
            perm = permutation_importance(
                best_mdl,
                pd.DataFrame(X_te_sc, columns=FEATURE_COLS),
                y_test, n_repeats=10, random_state=42
            )
        perm_df = pd.Series(perm.importances_mean, index=FEATURE_COLS).sort_values(ascending=False).head(20)
        fig, ax = plt.subplots(figsize=(10, 7), facecolor=BG_COLOR)
        style_ax(ax)
        ax.barh(perm_df.index[::-1], perm_df.values[::-1], color=PALETTE[1], edgecolor=BG_COLOR)
        ax.set_title(f"Permutation Importance — {best_model_name}", color=TEXT_COLOR, fontsize=13)
        ax.set_xlabel("Mean decrease in R²", color=MUTED_COLOR)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with t3:
        errors = np.abs(y_test.values - best_res["preds"])
        err_df = pd.DataFrame({
            "Actual":    y_test.values,
            "Predicted": np.round(best_res["preds"], 2),
            "Abs Error": np.round(errors, 2)
        }).sort_values("Abs Error", ascending=False)
        st.markdown(f"**Mean Abs Error:** {errors.mean():.3f} &nbsp;|&nbsp; **Max Error:** {errors.max():.2f} &nbsp;|&nbsp; **Within ±1:** {(errors <= 1).mean()*100:.1f}%")
        st.dataframe(err_df.head(20), use_container_width=True)

        fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG_COLOR)
        style_ax(ax)
        ax.scatter(y_test.values, errors, alpha=0.6, color=PALETTE[2], s=30)
        ax.axhline(errors.mean(), color=MUTED_COLOR, lw=1.5, linestyle="--",
                   label=f"Mean error: {errors.mean():.2f}")
        ax.set_xlabel("Actual G3", color=MUTED_COLOR); ax.set_ylabel("|Error|", color=MUTED_COLOR)
        ax.set_title("Error magnitude vs Actual Grade", color=TEXT_COLOR)
        ax.legend(labelcolor=TEXT_COLOR, facecolor=CARD_COLOR, edgecolor=BORDER_COLOR)
        st.pyplot(fig); plt.close()

    with t4:
        bins   = [0, 9, 11, 13, 15, 20]
        labels = ["Fail (0-9)","D (10-11)","C (12-13)","B (14-15)","A (16-20)"]
        df_bin = df_raw.copy()
        df_bin["grade_bin"] = pd.cut(df_bin["G3"], bins=bins, labels=labels, right=True)
        vc = df_bin["grade_bin"].value_counts().reindex(labels)
        fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG_COLOR)
        style_ax(ax)
        bars = ax.bar(vc.index, vc.values, color=PALETTE[:len(labels)], edgecolor=BG_COLOR)
        for bar, v in zip(bars, vc.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f"{v}\n({v/len(df_raw)*100:.0f}%)", ha="center", color=TEXT_COLOR, fontsize=10)
        ax.set_title("Student Distribution by Grade Band", color=TEXT_COLOR, fontsize=13)
        ax.set_ylabel("Count", color=MUTED_COLOR)
        st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Predict
# ══════════════════════════════════════════════════════════════════════════════
elif "Predict" in page:
    st.markdown('<p class="section-title">🎯 Predict Student Grade</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Enter a new student\'s details to predict their final grade (G3)</p>', unsafe_allow_html=True)

    best_mdl = model_results[best_model_name]["model"]
    st.info(f"Using **{best_model_name}** (best R² = {model_results[best_model_name]['r2']:.3f})")

    with st.form("predict_form"):
        st.markdown("#### 🏫 School & Demographics")
        c1, c2, c3, c4 = st.columns(4)
        school    = c1.selectbox("School",  ["GP","MS"])
        sex       = c2.selectbox("Sex",     ["F","M"])
        age       = c3.slider("Age", 15, 22, 17)
        address   = c4.selectbox("Address", ["U","R"])
        famsize   = c1.selectbox("Family size", ["GT3","LE3"])
        Pstatus   = c2.selectbox("Parents status", ["T","A"])
        absences  = c3.slider("Absences", 0, 75, 4)

        st.markdown("#### 👨‍👩‍👧 Family & Education")
        c1, c2, c3, c4 = st.columns(4)
        Medu = c1.slider("Mother edu (0-4)", 0, 4, 2)
        Fedu = c2.slider("Father edu (0-4)", 0, 4, 2)
        Mjob = c3.selectbox("Mother job", ["at_home","health","other","services","teacher"])
        Fjob = c4.selectbox("Father job", ["at_home","health","other","services","teacher"])

        st.markdown("#### 📚 Academic")
        c1, c2, c3, c4 = st.columns(4)
        studytime = c1.slider("Study time (1-4)", 1, 4, 2)
        failures  = c2.slider("Past failures", 0, 3, 0)
        G1        = c3.slider("Grade Period 1", 0, 20, 10)
        G2        = c4.slider("Grade Period 2", 0, 20, 11)

        st.markdown("#### 🎮 Social & Support")
        c1, c2, c3, c4 = st.columns(4)
        goout      = c1.slider("Going out (1-5)", 1, 5, 3)
        freetime   = c2.slider("Free time (1-5)", 1, 5, 3)
        Dalc       = c3.slider("Weekday alcohol (1-5)", 1, 5, 1)
        Walc       = c4.slider("Weekend alcohol (1-5)", 1, 5, 2)
        health     = c1.slider("Health (1-5)", 1, 5, 3)
        famrel     = c2.slider("Family relations (1-5)", 1, 5, 4)
        traveltime = c3.slider("Travel time (1-4)", 1, 4, 1)

        st.markdown("#### ✅ Support & Activities")
        c1, c2, c3, c4 = st.columns(4)
        schoolsup  = c1.selectbox("School support", ["yes","no"])
        famsup     = c2.selectbox("Family support", ["yes","no"])
        paid       = c3.selectbox("Paid classes", ["yes","no"])
        activities = c4.selectbox("Extracurricular", ["yes","no"])
        nursery    = c1.selectbox("Nursery school", ["yes","no"])
        higher     = c2.selectbox("Wants higher edu", ["yes","no"])
        internet   = c3.selectbox("Internet access", ["yes","no"])
        romantic   = c4.selectbox("Romantic relation", ["yes","no"])

        reason   = st.selectbox("Reason for school choice", ["course","home","other","reputation"])
        guardian = st.selectbox("Guardian", ["mother","father","other"])

        submitted = st.form_submit_button("🎯 Predict Final Grade", use_container_width=True)

    if submitted:
        le_school   = LabelEncoder().fit(["GP","MS"])
        le_sex      = LabelEncoder().fit(["F","M"])
        le_addr     = LabelEncoder().fit(["R","U"])
        le_famsize  = LabelEncoder().fit(["GT3","LE3"])
        le_pstatus  = LabelEncoder().fit(["A","T"])
        le_job      = LabelEncoder().fit(["at_home","health","other","services","teacher"])
        le_reason   = LabelEncoder().fit(["course","home","other","reputation"])
        le_guardian = LabelEncoder().fit(["father","mother","other"])

        def b(v): return 1 if v == "yes" else 0

        row = {
            "school":     le_school.transform([school])[0],
            "sex":        le_sex.transform([sex])[0],
            "age":        age,
            "address":    le_addr.transform([address])[0],
            "famsize":    le_famsize.transform([famsize])[0],
            "Pstatus":    le_pstatus.transform([Pstatus])[0],
            "Medu": Medu, "Fedu": Fedu,
            "Mjob":       le_job.transform([Mjob])[0],
            "Fjob":       le_job.transform([Fjob])[0],
            "reason":     le_reason.transform([reason])[0],
            "guardian":   le_guardian.transform([guardian])[0],
            "traveltime": traveltime,
            "studytime":  studytime,
            "failures":   failures,
            "schoolsup":  b(schoolsup), "famsup": b(famsup),
            "paid":       b(paid), "activities": b(activities),
            "nursery":    b(nursery), "higher": b(higher),
            "internet":   b(internet), "romantic": b(romantic),
            "famrel": famrel, "freetime": freetime, "goout": goout,
            "Dalc": Dalc, "Walc": Walc, "health": health,
            "absences":   absences,
            "G1": G1, "G2": G2,
        }

        row_df = pd.DataFrame([row])
        row_df["avg_parent_edu"]   = (row_df["Medu"] + row_df["Fedu"]) / 2
        row_df["alc_total"]        = row_df["Dalc"] + row_df["Walc"]
        row_df["social_score"]     = row_df["goout"] + row_df["freetime"]
        row_df["support_score"]    = row_df["schoolsup"] + row_df["famsup"] + row_df["paid"]
        row_df["prev_avg"]         = (row_df["G1"] + row_df["G2"]) / 2
        row_df["improvement"]      = row_df["G2"] - row_df["G1"]
        row_df["study_efficiency"] = row_df["studytime"] / (row_df["failures"] + 1)
        row_df["family_stability"] = (row_df["famrel"] + row_df["Pstatus"]) / 2

        row_df = row_df[FEATURE_COLS]
        row_sc = scaler.transform(row_df)
        pred   = best_mdl.predict(pd.DataFrame(row_sc, columns=FEATURE_COLS))[0]
        pred   = float(np.clip(np.round(pred, 1), 0, 20))

        if pred >= 16:   grade_band, band_color = "A — Excellent", "#ffffff"
        elif pred >= 14: grade_band, band_color = "B — Good",      "#bbbbbb"
        elif pred >= 12: grade_band, band_color = "C — Average",   "#888888"
        elif pred >= 10: grade_band, band_color = "D — Below Avg", "#666666"
        else:            grade_band, band_color = "Fail",          "#444444"

        st.markdown("---")
        st.markdown(f"""
<div style="background:#111111;border-radius:14px;padding:28px 32px;
     border-left:6px solid {band_color};margin-top:8px">
  <h2 style="color:#ffffff;margin:0 0 6px">Predicted Final Grade (G3)</h2>
  <div style="font-size:60px;font-weight:800;color:{band_color};line-height:1">{pred:.1f} / 20</div>
  <div style="font-size:22px;color:#aaaaaa;margin-top:6px">{grade_band}</div>
</div>
""", unsafe_allow_html=True)

        fig, ax = plt.subplots(figsize=(8, 4), facecolor=BG_COLOR)
        ax.set_facecolor(BG_COLOR); ax.set_xlim(0, 20); ax.set_ylim(-1, 3)
        ax.axis("off")
        zones = [(0,9,PALETTE[5]),(9,11,PALETTE[4]),(11,13,PALETTE[3]),
                 (13,15,PALETTE[2]),(15,20,PALETTE[0])]
        for lo, hi, c in zones:
            ax.barh(0, hi-lo, left=lo, height=1, color=c, alpha=0.85)
        ax.axvline(pred, color=TEXT_COLOR, lw=3, ymin=0, ymax=0.7)
        ax.text(pred, 1.3, f"{pred:.1f}", ha="center", color=TEXT_COLOR, fontsize=20, fontweight="bold")
        for v, lbl in [(4.5,"Fail"),(10,"D"),(12,"C"),(14,"B"),(17.5,"A")]:
            ax.text(v, -0.7, lbl, ha="center", color=MUTED_COLOR, fontsize=11)
        ax.set_title("Grade Scale", color=MUTED_COLOR, fontsize=12, pad=8)
        st.pyplot(fig); plt.close()

        st.success(f"✅ Prediction complete using **{best_model_name}** (R²={model_results[best_model_name]['r2']:.3f})")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<p style="color:#555555;font-size:12px;text-align:center">Student Performance ML Dashboard · Built with Streamlit · scikit-learn</p>',
            unsafe_allow_html=True)
