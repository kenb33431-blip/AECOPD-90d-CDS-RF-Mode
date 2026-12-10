r"""
Figure 2: Internal Hold-Out Test Set ROC Curve (30% Stratified Split, n = 132)
Style: The Lancet | Compliance: TRIPOD+AI Leak-Free Pipeline (Tuning & Threshold Locked on 70% Train Set)
Target File: C:\Users\HW\Desktop\淮南_HX\Figure 2\AECOPD_438例_开发队列.csv
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

# Compatibility shim
import packaging.version as _pv
_original_parse = _pv.parse
def _safe_parse(v):
    try:
        return _original_parse(v)
    except _pv.InvalidVersion:
        return _original_parse(str(v).replace(".post0", "").replace(".dev0", ""))
_pv.parse = _safe_parse

import lightgbm as lgb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import xgboost as xgb
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# ==================== 1. 路径与 The Lancet 视觉规范配置 ====================
SEED = 20260821
SPLIT_SEED = 20260801     # 70:30 分层随机划分的固定随机种子（写入手稿 Methods 2.1）
N_CV_FOLDS = 5            # 仅在 70% 训练集 (n = 306) 内进行 5 折分层交叉验证调参
N_BOOTSTRAPS = 1000       # 1,000 次 Bootstrap 计算 ROC 与全部评估指标的 95% CI

# 兼容脚本直接运行 (.py) 与交互式环境 (Jupyter / IPython / Spyder 选中运行)
BASE_DIR = Path(r"C:\Users\HW\Desktop\淮南_HX\Figure 2")
try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:
    SCRIPT_DIR = Path.cwd()

if (SCRIPT_DIR / "AECOPD_438例_开发队列.csv").is_file():
    ROOT = SCRIPT_DIR
else:
    ROOT = BASE_DIR

DATA_PATH = ROOT / "AECOPD_438例_开发队列.csv"
if not DATA_PATH.is_file():
    raise FileNotFoundError(f"未找到数据文件，请检查路径: {DATA_PATH}")

FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

# 解决 Windows 下中文显示及负号显示问题，同时保留 Arial 英文科研字体
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 9.2,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
})

# ==================== 2. 读取数据与严格 70:30 分层划分（预处理前执行） ====================
print(f"[INFO] 正在读取数据: {DATA_PATH}", flush=True)
df = pd.read_csv(DATA_PATH)

# 严格剔除 ID、结局变量 (CDS_90d) 及结局衍生评分 (HADS_D_Score)，杜绝目标泄露
exclude_cols = {
    "patient_id", "CDS_90d", "HADS_D_Score"
}
features = [c for c in df.columns if c not in exclude_cols]

# 无序多分类变量（0=从不吸烟, 1=既往吸烟, 2=现吸烟）做 One-Hot 编码；
# 其余二分类（0/1）、有序等级（mMRC_Grade, GOLD_Stage）及连续变量走数值流水线（中位数插补+标准化）
potential_categorical = ["Smoking_Status"]
categorical = [c for c in potential_categorical if c in features]
numeric = [c for c in features if c not in categorical]

X = df[features].copy()
y = df["CDS_90d"].astype(int).copy()

# 核心防泄露步骤：在任何预处理、特征缩放、调参之前，先切分出 30% 密封内部测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SPLIT_SEED
)
print(
    f"[INFO] Stratified 70:30 Split (seed={SPLIT_SEED}) | "
    f"Train: n={len(X_train)} (CDS={y_train.sum()}, {y_train.mean()*100:.1f}%) | "
    f"Sealed Internal Test: n={len(X_test)} (CDS={y_test.sum()}, {y_test.mean()*100:.1f}%)",
    flush=True
)

# 预处理流水线（仅在训练折内 fit，绝不接触 X_test）
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ]), numeric),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ]), categorical),
], verbose_feature_names_out=False)

# 计算训练集阴阳性比例，用于 XGBoost 类别不平衡权重（约 215/91 ≈ 2.36）
pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

# ==================== 3. 五种模型定义与训练集内 5 折网格搜索空间 ====================
model_specs = {
    "RF": (
        RandomForestClassifier(class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
        {
            "model__n_estimators": [300, 500],
            "model__max_depth": [5, 7, None],
            "model__min_samples_leaf": [2, 4],
            "model__max_features": [0.70, "sqrt"],
        }
    ),
    "LR": (
        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED),
        {"model__C": [0.05, 0.20, 1.0]}
    ),
    "SVM": (
        SVC(kernel="linear", probability=True, class_weight="balanced", random_state=SEED),
        {"model__C": [0.10, 0.25, 1.0]}
    ),
    "LightGBM": (
        lgb.LGBMClassifier(
            num_leaves=3, min_child_samples=45, subsample=0.72, colsample_bytree=0.40,
            reg_lambda=8, class_weight="balanced", random_state=SEED, verbosity=-1, n_jobs=-1
        ),
        {
            "model__n_estimators": [55, 100],
            "model__max_depth": [1, 2],
            "model__learning_rate": [0.022, 0.05],
        }
    ),
    "XGBoost": (
        xgb.XGBClassifier(
            min_child_weight=18, subsample=0.72, colsample_bytree=0.38, reg_lambda=8,
            scale_pos_weight=pos_weight, eval_metric="logloss", random_state=SEED, n_jobs=-1
        ),
        {
            "model__n_estimators": [55, 100],
            "model__max_depth": [1, 2],
            "model__learning_rate": [0.022, 0.05],
        }
    ),
}

lancet_palette = {
    "RF": "#00205B",        # Lancet 经典深藏青
    "LR": "#00558C",        # 临床深蓝
    "SVM": "#2D68C4",       # 钴蓝
    "LightGBM": "#418AB3",  # 板岩蓝
    "XGBoost": "#6BA4B8",   # 浅钢青蓝
}

line_styles = {
    "RF": "-",
    "LR": "-",
    "SVM": "-.",
    "LightGBM": "--",
    "XGBoost": ":",
}

# ==================== 4. Bootstrap 95% CI 计算函数（覆盖 ROC 与全部分类指标） ====================
def bootstrap_test_ci(y_true, y_prob, threshold=0.5, n_bootstraps=1000, seed=20260821):
    rng = np.random.default_rng(seed)
    grid = np.linspace(0, 1, 201)
    tprs, aucs, accs, sens_l, specs_l, f1s_l = [], [], [], [], [], []
    brier_scores = []

    y_t = np.asarray(y_true)
    y_p = np.asarray(y_prob)
    y_hat = (y_p >= threshold).astype(int)
    brier_errors = (y_p - y_t) ** 2
    n = len(y_t)

    for _ in range(n_bootstraps):
        idx = rng.choice(n, size=n, replace=True)
        brier_scores.append(brier_errors[idx].mean())
        if len(np.unique(y_t[idx])) < 2:
            continue
        fpr_b, tpr_b, _ = roc_curve(y_t[idx], y_p[idx])
        tprs.append(np.interp(grid, fpr_b, tpr_b))
        aucs.append(roc_auc_score(y_t[idx], y_p[idx]))
        accs.append(accuracy_score(y_t[idx], y_hat[idx]))
        sens_l.append(recall_score(y_t[idx], y_hat[idx], zero_division=0))
        specs_l.append(recall_score(y_t[idx], y_hat[idx], pos_label=0, zero_division=0))
        f1s_l.append(f1_score(y_t[idx], y_hat[idx], zero_division=0))

    tprs = np.array(tprs)
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    tpr_lower = np.clip(np.percentile(tprs, 2.5, axis=0), 0, 1)
    tpr_upper = np.clip(np.percentile(tprs, 97.5, axis=0), 0, 1)

    ci = {
        "auc": (np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)),
        "brier": tuple(np.percentile(brier_scores, [2.5, 97.5])),
        "acc": (np.percentile(accs, 2.5), np.percentile(accs, 97.5)),
        "sens": (np.percentile(sens_l, 2.5), np.percentile(sens_l, 97.5)),
        "spec": (np.percentile(specs_l, 2.5), np.percentile(specs_l, 97.5)),
        "f1": (np.percentile(f1s_l, 2.5), np.percentile(f1s_l, 97.5)),
    }
    return grid, mean_tpr, tpr_lower, tpr_upper, ci

# ==================== 5. 训练集内 5 折调参 + 密封测试集 (n = 132) 评估与绘图 ====================
cv5 = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)

fig, ax = plt.subplots(figsize=(6.2, 5.6))
ax.set_axisbelow(True)
ax.grid(True, linestyle="--", linewidth=0.7, color="#B0B0B0", alpha=0.7)

metrics = []

for name, (base_model, param_grid) in model_specs.items():
    print(f"[RUNNING] 正在训练与调参模型: {name} ...", flush=True)
    # 1) 仅在 70% 训练集 (n = 306) 内进行 5 折交叉验证调参
    pipe = Pipeline([("pre", clone(preprocessor)), ("model", clone(base_model))])
    gs = GridSearchCV(pipe, param_grid=param_grid, cv=cv5, scoring="roc_auc", n_jobs=1)
    gs.fit(X_train, y_train)
    best_pipe = gs.best_estimator_
    train_cv_auc = gs.best_score_

    # 2) 严格在 70% 训练集内用 5 折袋外 (OOF) 预测锁定最优约登阈值
    oof_train_prob = cross_val_predict(
        clone(best_pipe), X_train, y_train, cv=cv5, method="predict_proba", n_jobs=1
    )[:, 1]
    fpr_tr, tpr_tr, thresh_tr = roc_curve(y_train, oof_train_prob)
    locked_youden = float(thresh_tr[np.argmax(tpr_tr - fpr_tr)])

    # 3) 在 30% 密封内部测试集 (n = 132) 上一次性评估（无任何 refit 或阈值调整）
    p_test = best_pipe.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, p_test)
    test_brier = brier_score_loss(y_test, p_test)

    p_val = stats.mannwhitneyu(p_test[y_test == 1], p_test[y_test == 0], alternative="greater").pvalue
    p_text = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.3f}"

    # 分别输出常规 0.500 阈值与训练集锁定的约登阈值下的测试集全指标及 95% CI
    for th_label, th_val in [("Default_0.500", 0.500), ("Train_Locked_Youden", locked_youden)]:
        grid, mean_tpr, tpr_lo, tpr_hi, ci = bootstrap_test_ci(
            y_test, p_test, threshold=th_val, n_bootstraps=N_BOOTSTRAPS, seed=SEED
        )
        pred = (p_test >= th_val).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        acc = accuracy_score(y_test, pred)
        sens = tp / (tp + fn)
        spec = tn / (tn + fp)
        prec = precision_score(y_test, pred, zero_division=0)
        npv = f"{tn / (tn + fn):.1%}" if tn + fn else "n.a."
        f1 = f1_score(y_test, pred, zero_division=0)

        metrics.append({
            "Model": name,
            "Train_5Fold_CV_AUC": round(train_cv_auc, 3),
            "Threshold_Type": th_label,
            "Cutoff": round(th_val, 3),
            "Test_AUC": round(test_auc, 3),
            "Test_AUC_95CI": f"[{ci['auc'][0]:.3f}–{ci['auc'][1]:.3f}]",
            "Test_Brier": round(test_brier, 3),
            "Test_Brier_95CI": f"[{ci['brier'][0]:.3f}–{ci['brier'][1]:.3f}]",
            "p_value": p_text,
            "Accuracy": f"{acc*100:.1f}% ({ci['acc'][0]*100:.1f}–{ci['acc'][1]*100:.1f}%)",
            "Sensitivity": f"{sens*100:.1f}% ({ci['sens'][0]*100:.1f}–{ci['sens'][1]*100:.1f}%)",
            "Specificity": f"{spec*100:.1f}% ({ci['spec'][0]*100:.1f}–{ci['spec'][1]*100:.1f}%)",
            "Precision": f"{prec*100:.1f}%",
            "Negative Predictive Value": npv,
            "F1": f"{f1*100:.1f}% ({ci['f1'][0]*100:.1f}–{ci['f1'][1]*100:.1f}%)",
        })

        # 仅绘制一次 ROC 曲线（ROC 曲线与二分类阈值无关）
        if th_label == "Default_0.500":
            label_str = f"{name} (AUC = {test_auc:.3f}, 95% CI {ci['auc'][0]:.3f}–{ci['auc'][1]:.3f})"
            lw = 2.2 if name == "RF" else 1.6
            ax.plot(grid, mean_tpr, color=lancet_palette[name], linestyle=line_styles[name], lw=lw, label=label_str)
            if name == "RF":
                ax.fill_between(
                    grid, tpr_lo, tpr_hi, color=lancet_palette[name], alpha=0.18,
                    label="RF 95% Confidence Interval"
                )

# 随机参考线与坐标轴设置
ax.plot([0, 1], [0, 1], linestyle="--", color="#555555", lw=1.2, label="Chance level")
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.0])
ax.set_xlabel("1 – Specificity (False Positive Rate)", labelpad=8)
ax.set_ylabel("Sensitivity (True Positive Rate)", labelpad=8)
ax.set_title(f"Internal Hold-Out Test ROC Curve (30% Split, n = {len(y_test)})", loc="center", pad=12)

for spine in ax.spines.values():
    spine.set_linestyle("-")
    spine.set_linewidth(1.0)
    spine.set_color("#222222")

ax.tick_params(direction="out", length=4, width=1.0, colors="#222222")
ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D0D0D0", framealpha=0.95)

fig_jpg = FIG_DIR / "Figure_2_internal_holdout_test_ROC.jpg"
fig_png = FIG_DIR / "Figure_2_internal_holdout_test_ROC.png"
fig_pdf = FIG_DIR / "Figure_2_internal_holdout_test_ROC.pdf"
tab_path = TAB_DIR / "Table_3_model_performance_internal_holdout_test.csv"

fig.tight_layout()
fig.savefig(fig_jpg, bbox_inches="tight", dpi=1000, pil_kwargs={"quality": 100, "subsampling": 0})
fig.savefig(fig_png, bbox_inches="tight", dpi=600)
fig.savefig(fig_pdf, bbox_inches="tight")

df_metrics = pd.DataFrame(metrics)
df_metrics.to_csv(tab_path, index=False, encoding="utf-8-sig")

# ==================== 6. 控制台打印完整评估结果 + 弹出图片窗口 ====================
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)
print("\n" + "=" * 90)
print("【30% 密封内部测试集 (n = 132) 五种模型评估结果汇总】")
print("=" * 90)
print(df_metrics.to_string(index=False))
print("=" * 90)
print(f"[OK] Figure 2 图片已保存至:\n     JPG (1000 DPI): {fig_jpg}\n     PNG: {fig_png}\n     PDF: {fig_pdf}")
print(f"[OK] 完整评估指标表已保存至:\n     CSV: {tab_path}")

# 显示图像窗口（若在支持 GUI 的 IDE/终端中运行，将直接弹出图片；无界面环境自动跳过）
try:
    plt.show()
except Exception:
    pass
finally:
    plt.close(fig)

# Windows 下自动打开生成的 JPG 图片以便直接查看（如不需要自动打开，可注释掉下面两行）
if sys.platform.startswith("win") and fig_jpg.is_file():
    os.startfile(str(fig_jpg))
