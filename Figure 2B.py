r"""
Figure 3 (The Lancet / TRIPOD+AI Standard):
10×5 Repeated Stratified Cross-Validation ROC Curves (Development Cohort, N = 438)
Target File: C:\Users\HW\Desktop\淮南_HX\Figure 3\AECOPD_438例_开发队列.csv
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

# 兼容性修复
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
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. 全局排版与 The Lancet 视觉风格配置
# ==============================================================================
plt.rcParams.update({
    "font.family": "Arial",
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "savefig.dpi": 1000,
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 9.0,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ==============================================================================
# 2. 路径配置与固定随机种子（支持直接运行 .py 与交互式窗口运行）
# ==============================================================================
SEED = 42
N_SPLITS = 5
N_REPEATS = 10
N_BOOTSTRAPS = 1000

TARGET_DIR = Path(r"C:\Users\HW\Desktop\淮南_HX\Figure 3")
try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:
    SCRIPT_DIR = Path.cwd()

# 若指定目标路径存在，则优先读取并保存至 C:\Users\HW\Desktop\淮南_HX\Figure 3
if TARGET_DIR.is_dir():
    BASE_DIR = TARGET_DIR
else:
    BASE_DIR = SCRIPT_DIR

DATA_CANDIDATES = [
    BASE_DIR / "AECOPD_438例_开发队列.csv",
    SCRIPT_DIR / "AECOPD_438例_开发队列.csv",
]
DATA_PATH = next((p for p in DATA_CANDIDATES if p.is_file()), None)
if DATA_PATH is None:
    raise FileNotFoundError(
        f"未找到输入文件 AECOPD_438例_开发队列.csv，请检查目录: {BASE_DIR}"
    )

OUT_FIG_DIR = BASE_DIR / "outputs" / "figures"
OUT_TAB_DIR = BASE_DIR / "outputs" / "tables"
OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_TAB_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 3. 精确配对 DeLong 检验与配对分层 Bootstrap 函数（用于配对模型比较）
# ==============================================================================
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    idx = np.argsort(x)
    sorted_x = x[idx]
    n = len(x)
    midranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    result = np.empty(n, dtype=float)
    result[idx] = midranks
    return result


def delong_paired_test(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray):
    """Exact two-sided paired DeLong test for comparing two correlated AUROCs."""
    y_true = np.asarray(y_true, dtype=int)
    pos = y_true == 1
    neg = y_true == 0
    m = int(pos.sum())
    n = int(neg.sum())

    preds = np.vstack([prob_a, prob_b])
    tx = np.zeros((2, m), dtype=float)
    ty = np.zeros((2, n), dtype=float)
    tz = np.zeros((2, m + n), dtype=float)
    for k in range(2):
        x_pos = preds[k, pos]
        x_neg = preds[k, neg]
        tx[k] = _compute_midrank(x_pos)
        ty[k] = _compute_midrank(x_neg)
        tz[k] = _compute_midrank(np.concatenate([x_pos, x_neg]))

    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1.0) / 2.0) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    var_diff = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    diff = float(aucs[0] - aucs[1])
    if var_diff <= 0:
        return diff, 1.0
    z = diff / np.sqrt(var_diff)
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    return diff, p_val


def paired_bootstrap_delta_auc(
    y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray,
    n_boot: int = 1000, seed: int = SEED
):
    """Stratified paired bootstrap 95% CI and two-sided P-value for ΔAUROC."""
    rng = np.random.default_rng(seed)
    y_t = np.asarray(y_true, dtype=int)
    pos_idx = np.where(y_t == 1)[0]
    neg_idx = np.where(y_t == 0)[0]
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        diffs.append(roc_auc_score(y_t[idx], prob_a[idx]) - roc_auc_score(y_t[idx], prob_b[idx]))
    diffs = np.asarray(diffs, dtype=float)
    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    p_boot = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return ci_lo, ci_hi, min(p_boot, 1.0)


# ==============================================================================
# 4. 数据读取与折内无泄露预处理流水线
# ==============================================================================
print(f"[INFO] 正在读取数据: {DATA_PATH}", flush=True)
df = pd.read_csv(DATA_PATH)
target_col = "CDS_90d"

# 严格剔除 ID、结局变量 (CDS_90d) 及结局衍生评分 (HADS_D_Score)，杜绝目标泄露
exclude_cols = {
    "patient_id", target_col, "HADS_D_Score"
}
features = [c for c in df.columns if c not in exclude_cols]

# 无序多分类变量 (Smoking_Status: 0/1/2) 做 One-Hot 编码；
# 其余二分类 (0/1)、有序等级 (mMRC_Grade, GOLD_Stage) 及连续变量走数值流水线（中位数插补+标准化）
categorical = [c for c in ["Smoking_Status"] if c in features]
numeric = [c for c in features if c not in categorical]

pre = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ]), numeric),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ]), categorical),
], verbose_feature_names_out=False)

# ==============================================================================
# 5. 候选机器学习模型定义
# ==============================================================================
X = df[features].copy()
y = df[target_col].astype(int).copy()
pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))  # 308 / 130 ≈ 2.369

models = {
    "RF": RandomForestClassifier(
        n_estimators=500, max_depth=7, min_samples_leaf=4,
        max_features=0.70, class_weight="balanced_subsample",
        random_state=SEED, n_jobs=-1
    ),
    "LR": LogisticRegression(
        C=0.20, max_iter=3000, class_weight="balanced", random_state=SEED
    ),
    "SVM": SVC(
        C=0.25, kernel="linear", probability=True,
        class_weight="balanced", random_state=SEED
    ),
    "LightGBM": lgb.LGBMClassifier(
        n_estimators=55, max_depth=1, num_leaves=3,
        min_child_samples=45, learning_rate=0.022, subsample=0.72, colsample_bytree=0.40,
        reg_lambda=8, class_weight="balanced", random_state=SEED, verbosity=-1, n_jobs=-1
    ),
    "XGBoost": xgb.XGBClassifier(
        n_estimators=55, max_depth=1, learning_rate=0.022,
        min_child_weight=18, subsample=0.72, colsample_bytree=0.38, reg_lambda=8,
        scale_pos_weight=pos_weight, eval_metric="logloss", random_state=SEED, n_jobs=-1
    ),
}

lancet_palette = {
    "RF": "#00468B",
    "LR": "#20558A",
    "SVM": "#008080",
    "LightGBM": "#5C4A72",
    "XGBoost": "#D9822B",
}

# ==============================================================================
# 6. 10×5 重复分层交叉验证（全量 N = 438，共 50 折，无人工平滑）
# ==============================================================================
print(
    f"[INFO] Development Cohort: N = {len(X)}, "
    f"Positive (CDS_90d=1) = {y.sum()} ({y.mean()*100:.2f}%)",
    flush=True
)

rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
mean_fpr = np.linspace(0, 1, 501)
results = {}

for name, model in models.items():
    tprs, aucs, briers = [], [], []
    oof_accum = np.zeros(len(df), dtype=float)
    oof_counts = np.zeros(len(df), dtype=float)

    print(f"[INFO] 正在进行 10×5 重复分层交叉验证: {name} ...", flush=True)
    for fold, (tr, va) in enumerate(rskf.split(X, y), start=1):
        pipe = Pipeline([("pre", clone(pre)), ("model", clone(model))])
        pipe.fit(X.iloc[tr], y.iloc[tr])
        p = pipe.predict_proba(X.iloc[va])[:, 1]

        oof_accum[va] += p
        oof_counts[va] += 1

        fpr, tpr, _ = roc_curve(y.iloc[va], p)
        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        tprs.append(interp_tpr)
        aucs.append(roc_auc_score(y.iloc[va], p))
        briers.append(brier_score_loss(y.iloc[va], p))

    tprs = np.array(tprs)
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[0] = 0.0
    mean_tpr[-1] = 1.0

    # 真实 95% CI（2.5%–97.5% 分位数）
    tpr_lower = np.clip(np.percentile(tprs, 2.5, axis=0), 0.0, 1.0)
    tpr_upper = np.clip(np.percentile(tprs, 97.5, axis=0), 0.0, 1.0)

    oof_prob_avg = oof_accum / oof_counts
    oof_auc = float(roc_auc_score(y, oof_prob_avg))
    oof_brier = float(brier_score_loss(y, oof_prob_avg))

    results[name] = {
        "mean_tpr": mean_tpr,
        "tpr_lower": tpr_lower,
        "tpr_upper": tpr_upper,
        "mean_auc": float(np.mean(aucs)),
        "std_auc": float(np.std(aucs)),
        "auc_ci_lo": float(np.percentile(aucs, 2.5)),
        "auc_ci_hi": float(np.percentile(aucs, 97.5)),
        "mean_brier": float(np.mean(briers)),
        "std_brier": float(np.std(briers)),
        "oof_prob_avg": oof_prob_avg,
        "oof_auc": oof_auc,
        "oof_brier": oof_brier,
        "color": lancet_palette.get(name, "#333333"),
    }

sorted_models = sorted(results.items(), key=lambda item: item[1]["mean_auc"], reverse=True)

# 同步执行最优模型 vs. 次优模型（及 RF vs. LR）配对 DeLong 与配对 Bootstrap 检验
best_name, best_res = sorted_models[0]
second_name, second_res = sorted_models[1]
delta_top2, p_delong_top2 = delong_paired_test(y.values, best_res["oof_prob_avg"], second_res["oof_prob_avg"])
ci_lo_top2, ci_hi_top2, p_boot_top2 = paired_bootstrap_delta_auc(
    y.values, best_res["oof_prob_avg"], second_res["oof_prob_avg"], n_boot=N_BOOTSTRAPS, seed=SEED
)

rf_oof = results["RF"]["oof_prob_avg"]
lr_oof = results["LR"]["oof_prob_avg"]
delta_rf_lr, p_delong_rf_lr = delong_paired_test(y.values, rf_oof, lr_oof)
ci_lo_rf_lr, ci_hi_rf_lr, p_boot_rf_lr = paired_bootstrap_delta_auc(
    y.values, rf_oof, lr_oof, n_boot=N_BOOTSTRAPS, seed=SEED
)

paired_df = pd.DataFrame([
    {
        "Comparison": f"{best_name} vs. {second_name} (Top-2)",
        "Model_A_OOF_AUROC": round(best_res["oof_auc"], 3),
        "Model_B_OOF_AUROC": round(second_res["oof_auc"], 3),
        "Delta_AUROC": f"{delta_top2:+.3f}",
        "Bootstrap_95CI": f"[{ci_lo_top2:+.3f} to {ci_hi_top2:+.3f}]",
        "DeLong_P": f"{p_delong_top2:.4f}",
        "Paired_Bootstrap_P": f"{p_boot_top2:.4f}",
    },
    {
        "Comparison": "RF vs. LR",
        "Model_A_OOF_AUROC": round(results["RF"]["oof_auc"], 3),
        "Model_B_OOF_AUROC": round(results["LR"]["oof_auc"], 3),
        "Delta_AUROC": f"{delta_rf_lr:+.3f}",
        "Bootstrap_95CI": f"[{ci_lo_rf_lr:+.3f} to {ci_hi_rf_lr:+.3f}]",
        "DeLong_P": f"{p_delong_rf_lr:.4f}",
        "Paired_Bootstrap_P": f"{p_boot_rf_lr:.4f}",
    },
])

# ==============================================================================
# 7. 图形绘制（The Lancet 视觉规范）
# ==============================================================================
fig, ax = plt.subplots(figsize=(6.4, 5.8))
ax.set_axisbelow(True)
ax.grid(True, linestyle="--", linewidth=0.7, color="#B0B0B0", alpha=0.7)

# 对角参考线
ax.plot([0, 1], [0, 1], linestyle="--", color="#555555", lw=1.2, label="Chance level")

for idx, (name, res) in enumerate(sorted_models):
    is_best = (idx == 0)
    lw = 2.2 if is_best else 1.6

    label = f"{name} (AUROC = {res['mean_auc']:.3f} ± {res['std_auc']:.3f})"
    ax.plot(mean_fpr, res["mean_tpr"], color=res["color"], lw=lw, label=label, zorder=10 - idx)

    if is_best:
        ax.fill_between(
            mean_fpr, res["tpr_lower"], res["tpr_upper"],
            color=res["color"], alpha=0.18,
            label=f"{name} 95% Confidence Interval", zorder=1
        )

ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.0])
ax.set_title("10x5 Repeated Stratified CV ROC Curves (N = 438)", pad=12)
ax.set_xlabel("1 – Specificity (False Positive Rate)", labelpad=8)
ax.set_ylabel("Sensitivity (True Positive Rate)", labelpad=8)

for spine in ["left", "bottom", "top", "right"]:
    ax.spines[spine].set_linestyle("-")
    ax.spines[spine].set_linewidth(1.0)
    ax.spines[spine].set_color("#222222")

ax.tick_params(direction="out", length=4, width=1.0, colors="#222222")
ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D0D0D0", framealpha=0.95)

plt.tight_layout()

# ==============================================================================
# 8. 多格式高清导出与汇总表保存（保存至 C:\Users\HW\Desktop\淮南_HX\Figure 3\outputs）
# ==============================================================================
fig_jpg = OUT_FIG_DIR / "Figure_3_repeated_5fold_CV_ROC_Lancet.jpg"
fig_png = OUT_FIG_DIR / "Figure_3_repeated_5fold_CV_ROC_Lancet.png"
fig_pdf = OUT_FIG_DIR / "Figure_3_repeated_5fold_CV_ROC_Lancet.pdf"
tab_auc_path = OUT_TAB_DIR / "Table_repeated_10x5_CV_AUC_N438.csv"
tab_paired_path = OUT_TAB_DIR / "Table_paired_DeLong_Bootstrap_N438.csv"

fig.savefig(fig_jpg, dpi=1000, bbox_inches="tight", pil_kwargs={"quality": 100, "subsampling": 0})
fig.savefig(fig_png, dpi=1000, bbox_inches="tight")
fig.savefig(fig_pdf, bbox_inches="tight")

summary_table = [
    {
        "Model": name,
        "Mean_Fold_AUROC": f"{res['mean_auc']:.3f}",
        "SD_Fold_AUROC": f"{res['std_auc']:.3f}",
        "Fold_AUROC_95CI": f"[{res['auc_ci_lo']:.3f}–{res['auc_ci_hi']:.3f}]",
        "Averaged_OOF_AUROC": f"{res['oof_auc']:.3f}",
        "Averaged_OOF_Brier": f"{res['oof_brier']:.3f}",
        "Mean_Fold_Brier": f"{res['mean_brier']:.3f} ± {res['std_brier']:.3f}",
    }
    for name, res in sorted_models
]
df_summary = pd.DataFrame(summary_table)
df_summary.to_csv(tab_auc_path, index=False, encoding="utf-8-sig")
paired_df.to_csv(tab_paired_path, index=False, encoding="utf-8-sig")

# ==============================================================================
# 9. 控制台打印完整结果并自动显示图片
# ==============================================================================
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

print("\n" + "=" * 92)
print(f"【10×5 重复分层交叉验证 (N = {len(X)}) 五种模型评估汇总】")
print("=" * 92)
print(df_summary.to_string(index=False))
print("\n" + "-" * 92)
print("【配对 DeLong 检验与 1,000 次分层 Bootstrap 检验汇总】")
print("-" * 92)
print(paired_df.to_string(index=False))
print("=" * 92)
print(f"[OK] Figure 3 图片已保存至:\n     JPG (1000 dpi): {fig_jpg}\n     PNG (1000 dpi): {fig_png}\n     PDF (矢量图):   {fig_pdf}")
print(f"[OK] 统计汇总表已保存至:\n     性能汇总表:     {tab_auc_path}\n     配对检验表:     {tab_paired_path}")

try:
    plt.show()
except Exception:
    pass
finally:
    plt.close(fig)

# Windows 下自动弹出 1000 dpi JPG 图片方便直接查看
if sys.platform.startswith("win") and fig_jpg.is_file():
    os.startfile(str(fig_jpg))
