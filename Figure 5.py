from __future__ import annotations

import importlib.abc
import importlib.util
import os
import re
import sys
import types
import warnings
from pathlib import Path

# ==================== 0. 环境兼容补丁（与 Figure 5.py 一致） ====================
import packaging.version as _pv

_orig_parse = _pv.parse
def _safe_parse(version):
    try:
        return _orig_parse(version)
    except _pv.InvalidVersion:
        cleaned = re.sub(r"\.post\d+", "", str(version).strip())
        return _orig_parse(cleaned)
_pv.parse = _safe_parse

# 完整模拟 numba 包及子模块，绕过 numba 与 NumPy 2.5 的版本限制
for _mod_name in [k for k in list(sys.modules) if k == "numba" or k.startswith("numba.")]:
    del sys.modules[_mod_name]

def _noop_decorator(*args, **kwargs):
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda fn: fn

class _DummyTypedList(list):
    @classmethod
    def empty_list(cls, *args, **kwargs):
        return cls()

class _DummyTypedDict(dict):
    @classmethod
    def empty(cls, *args, **kwargs):
        return cls()

class _DummyNumbaAttr:
    def __init__(self, name="numba_attr"):
        self._name = name
    def __call__(self, *args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return self
    def __getitem__(self, item):
        return self
    def __getattr__(self, item):
        return _DummyNumbaAttr(f"{self._name}.{item}")
    def __bool__(self):
        return False

class _DummyNumbaModule(types.ModuleType):
    def __init__(self, fullname):
        super().__init__(fullname)
        self.__path__ = []
        self.__package__ = fullname
        self.__version__ = "0.60.0"
        self.njit = _noop_decorator
        self.jit = _noop_decorator
        self.vectorize = _noop_decorator
        self.guvectorize = _noop_decorator
        self.generated_jit = _noop_decorator
        self.cfunc = _noop_decorator
        self.stencil = _noop_decorator
        self.prange = range
        self.List = _DummyTypedList
        self.Dict = _DummyTypedDict
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        if name.endswith("Warning"):
            cls = type(name, (Warning,), {})
            setattr(self, name, cls)
            return cls
        if name.endswith("Error"):
            cls = type(name, (Exception,), {})
            setattr(self, name, cls)
            return cls
        attr = _DummyNumbaAttr(f"{self.__name__}.{name}")
        setattr(self, name, attr)
        return attr

class _DummyNumbaFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname == "numba" or fullname.startswith("numba."):
            return importlib.util.spec_from_loader(fullname, self, is_package=True)
        return None
    def create_module(self, spec):
        return _DummyNumbaModule(spec.name)
    def exec_module(self, module):
        pass

sys.meta_path.insert(0, _DummyNumbaFinder())

try:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
except ImportError:
    pass

# ==================== 1. 依赖库导入 ====================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
SEED = 42
PLOT_TOP_K = 15  # 统计表保留所有候选特征，主图展示前 15 步

# 与 Figure 5.py 完全一致的锁定随机森林超参数
LOCKED_RF_PARAMS = dict(
    n_estimators=500,
    max_depth=7,
    min_samples_leaf=4,
    max_features=0.70,
    class_weight="balanced_subsample",
    n_jobs=-1,
)

# ==================== 2. 路径配置 ====================
TARGET_DIR = Path(r"C:\Users\HW\Desktop\淮南_HX\Figure 7")
FILE_NAME = "AECOPD_438例_开发队列.csv"

try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:
    SCRIPT_DIR = Path.cwd()

DATA_PATH = SCRIPT_DIR / FILE_NAME
if not DATA_PATH.is_file():
    DATA_PATH = TARGET_DIR / FILE_NAME
if not DATA_PATH.is_file():
    raise FileNotFoundError(f"未找到数据文件，请检查路径: {DATA_PATH}")

OUT = SCRIPT_DIR / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
for folder in (FIG, TAB):
    folder.mkdir(parents=True, exist_ok=True)

# ==================== 3. The Lancet 顶刊高对比度视觉规范 ====================
plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 1000,
    "font.family": "Arial",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "axes.unicode_minus": False,
    "font.size": 11,
    "axes.titlesize": 13.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "axes.labelweight": "bold",
    "axes.edgecolor": "#1F2937",
    "axes.linewidth": 1.1,
    "xtick.color": "#1F2937",
    "ytick.color": "#1F2937",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": True,
    "legend.framealpha": 0.96,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ==================== 4. 读取数据与特征预处理（适配当前 CSV 列名） ====================
print(f"正在从本地读取数据: {DATA_PATH}", flush=True)
train = None
for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
    try:
        train = pd.read_csv(DATA_PATH, encoding=enc)
        break
    except UnicodeDecodeError:
        continue
if train is None:
    raise ValueError(f"无法解析 CSV 编码，请检查文件: {DATA_PATH}")

# 清理列名首尾可能存在的空格
train.columns = [str(c).strip() for c in train.columns]

# 自动适配结局列名（优先匹配当前数据的 'CDS 90d'，同时兼容 'CDS_90d'）
target_col = None
for cand in ("CDS 90d", "CDS_90d"):
    if cand in train.columns:
        target_col = cand
        break
if target_col is None:
    raise KeyError(f"数据中未找到结局列 ('CDS 90d' / 'CDS_90d')，当前列名: {train.columns.tolist()}")

# 严格排除结局列、HADS-D 评分列（防目标泄露）及 ID 列
exclude_cols = {
    "patient_id", "subject_id", "ID",
    "CDS 90d", "CDS_90d",
    "HADS-D Score", "HADS_D_Score",
    "depression_90d",
}
feature_keys = [c for c in train.columns if c not in exclude_cols]

# 自动适配吸烟状态列名（当前数据为 'Smoking Status'，同时兼容 'Smoking_Status'）
smoke_col = None
for cand in ("Smoking Status", "Smoking_Status"):
    if cand in feature_keys:
        smoke_col = cand
        break

y_raw = pd.to_numeric(train[target_col], errors="coerce")
if y_raw.isna().any() or not set(y_raw.unique()).issubset({0, 1}):
    raise ValueError(f"{target_col} 列包含非二分类 (0/1) 标签: {train[target_col].unique().tolist()}")
y = y_raw.astype(int)

print(
    f"样本总数 N = {len(train)}, 特征总数 = {len(feature_keys)}, "
    f"{target_col} (+) = {y.sum()} ({y.mean() * 100:.1f}%)",
    flush=True,
)


def build_feature_matrix(
    df_fit: pd.DataFrame,
    df_transform: pd.DataFrame,
    selected_features: list[str],
    smoking_col_name: str | None = smoke_col,
) -> pd.DataFrame:
    """按训练集统计量无泄露插补，并将 Smoking Status 展开为 2 个哑变量（Ref=0）"""
    num_cols = [c for c in selected_features if c != smoking_col_name]
    X_out = pd.DataFrame(index=df_transform.index)

    for col in num_cols:
        tr_vals = pd.to_numeric(df_fit[col], errors="coerce")
        med = tr_vals.median()
        X_out[col] = pd.to_numeric(df_transform[col], errors="coerce").fillna(med)

    if smoking_col_name is not None and smoking_col_name in selected_features:
        tr_smoke = pd.to_numeric(df_fit[smoking_col_name], errors="coerce")
        mode_val = tr_smoke.mode().iloc[0]
        va_smoke = pd.to_numeric(df_transform[smoking_col_name], errors="coerce").fillna(mode_val)
        X_out["Smoke_Former"] = (va_smoke == 1).astype(float)
        X_out["Smoke_Current"] = (va_smoke == 2).astype(float)

    return X_out


# ==================== 5. Random Forest + 精确 TreeSHAP 计算特征重要度 ====================
num_cols_all = [c for c in feature_keys if c != smoke_col]
has_smoking = smoke_col is not None

X_model_full = build_feature_matrix(train, train, feature_keys, smoking_col_name=smoke_col)

shap_model = RandomForestClassifier(**LOCKED_RF_PARAMS, random_state=SEED)
shap_model.fit(X_model_full, y.values)

explainer = shap.TreeExplainer(
    shap_model,
    feature_perturbation="tree_path_dependent",
    model_output="raw",
)
sv_raw = explainer.shap_values(X_model_full)
if hasattr(sv_raw, "values"):
    sv_raw = sv_raw.values
if isinstance(sv_raw, list):
    shap_mat = np.asarray(sv_raw[1], dtype=float)
elif np.ndim(sv_raw) == 3:
    shap_mat = np.asarray(sv_raw[:, :, 1], dtype=float)
else:
    shap_mat = np.asarray(sv_raw, dtype=float)

# 按 Shapley 可加性合并 Smoking Status 的 2 个互斥哑变量贡献（与 Figure 5.py 完全一致）
if has_smoking:
    shap_num = shap_mat[:, :len(num_cols_all)]
    shap_smoke = shap_mat[:, len(num_cols_all)] + shap_mat[:, len(num_cols_all) + 1]
    shap_merged = np.column_stack([shap_num, shap_smoke])
    merged_keys = num_cols_all + [smoke_col]
else:
    shap_merged = shap_mat
    merged_keys = num_cols_all

importance = np.abs(shap_merged).mean(axis=0)
imp_series = pd.Series(importance, index=merged_keys).sort_values(ascending=False)

seq = imp_series.index.tolist()

# ==================== 6. 计算累积五折交叉验证 AUC（折内无泄露预处理） ====================
mean_auc = []
sd_auc = []
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

for k in range(1, len(seq) + 1):
    current_features = seq[:k]
    scores = []
    for tr_idx, va_idx in cv5.split(train, y):
        df_tr = train.iloc[tr_idx]
        df_va = train.iloc[va_idx]
        X_tr = build_feature_matrix(df_tr, df_tr, current_features, smoking_col_name=smoke_col)
        X_va = build_feature_matrix(df_tr, df_va, current_features, smoking_col_name=smoke_col)

        rf = RandomForestClassifier(**LOCKED_RF_PARAMS, random_state=SEED + k)
        rf.fit(X_tr, y.iloc[tr_idx].values)
        probs = rf.predict_proba(X_va)[:, 1]
        scores.append(roc_auc_score(y.iloc[va_idx].values, probs))

    mean_auc.append(float(np.mean(scores)))
    sd_auc.append(float(np.std(scores)))

best_idx = int(np.argmax(mean_auc))

# ==================== 7. 绘制 Figure 7 Top 15 双轴图 ====================
plot_features = seq[:PLOT_TOP_K]
plot_importance = imp_series.iloc[:PLOT_TOP_K].to_numpy()
plot_auc = np.asarray(mean_auc[:PLOT_TOP_K])
plot_sd = np.asarray(sd_auc[:PLOT_TOP_K])
peak_idx = int(np.argmax(plot_auc))
xs = np.arange(len(plot_features))

fig, ax1 = plt.subplots(figsize=(11.2, 6.3), facecolor="white")
ax1.set_facecolor("white")
ax1.set_axisbelow(True)
ax1.grid(axis="y", linestyle="--", linewidth=0.75, color="#CBD5E1", alpha=0.85, zorder=0)

bar_color = "#C8D5E0"
bar_edge = "#A4B6C5"

ax1.bar(
    xs, plot_importance,
    color=bar_color,
    edgecolor=bar_edge,
    linewidth=0.65,
    width=0.60,
    zorder=2,
)
ax1.set_ylabel("Mean |SHAP value| (Random Forest)", fontsize=12, fontweight="bold", color="#00205B", labelpad=8)
ax1.set_ylim(0, plot_importance.max() * 1.18)
ax1.tick_params(axis="y", colors="#00205B", width=1.1, length=4.5)
ax1.spines["left"].set_color("#00205B")
ax1.spines["left"].set_linewidth(1.2)
ax1.spines["top"].set_visible(False)

# 对过长列名进行出版级规范简称（表格中仍保留原始列名）
short_labels = {
    "Systemic corticosteroid use prior to blood sampling": "Pre-sampling SCS",
    "Prior-year AECOPD hospitalizations": "Prior AECOPD hosp.",
    "GOLD airflow limitation severity": "GOLD severity",
    "NPPV use during hospitalization": "NPPV use",
    "Length of hospital stay": "Hospital LOS",
    "LOS_Days": "Hospital LOS",
    "Admission CAT score": "CAT score",
    "CAT_Score": "CAT score",
    "TyG Like Index": "TyG-like index",
    "TyG_Like_Index": "TyG-like index",
    "Smoking Status": "Smoking status",
    "Smoking_Status": "Smoking status",
    "mMRC Grade": "mMRC grade",
    "mMRC_Grade": "mMRC grade",
    "PH": "pH",
    "PaCO2": r"PaCO$_{\mathbf{2}}$",
    "Admission PaO2/FiO2": r"PaO$_{\mathbf{2}}$/FiO$_{\mathbf{2}}$",
    "PaO2_FiO2": r"PaO$_{\mathbf{2}}$/FiO$_{\mathbf{2}}$",
    "LDL_C": "LDL-C",
    "Coronary heart disease": "CHD",
    "Diabetes mellitus": "Diabetes",
}
feature_labels = [short_labels.get(feature, feature) for feature in plot_features]
ax1.set_xticks(xs)
ax1.set_xticklabels(
    feature_labels,
    rotation=28,
    ha="right",
    fontsize=10.5,
    fontweight="bold",
)
ax1.tick_params(axis="x", labelcolor="#000000", width=1.1, length=4.5)
ax1.set_xlim(-0.7, len(plot_features) - 0.3)

ax2 = ax1.twinx()
ax2.set_zorder(ax1.get_zorder() + 1)
ax2.patch.set_visible(False)
crimson_color = "#B2182B"
band_color = "#EF8A62"
auc_min, auc_max = 0.62, 0.97

ax2.fill_between(
    xs, plot_auc - plot_sd, plot_auc + plot_sd,
    color=band_color,
    alpha=0.22,
    edgecolor="none",
    zorder=3,
)
ax2.vlines(
    xs[peak_idx], auc_min, plot_auc[peak_idx],
    color="#64748B", linestyle="--", linewidth=1.1, zorder=4,
)
auc_line, = ax2.plot(
    xs, plot_auc,
    color=crimson_color,
    linestyle="-",
    linewidth=2.3,
    marker="o",
    markersize=4.5,
    markerfacecolor=crimson_color,
    markeredgecolor=crimson_color,
    zorder=5,
)

ax2.scatter(
    [xs[peak_idx]], [plot_auc[peak_idx]],
    s=75,
    facecolor="#FFD166",
    edgecolor=crimson_color,
    linewidth=1.8,
    zorder=6,
)

# 标注 Step 1–5、平台期的 Step 10 和终点，以及实际峰值。
annot_indices = set(range(min(5, len(plot_auc)))) | {peak_idx, len(plot_auc) - 1}
if len(plot_auc) > 10:
    annot_indices.add(9)

for i in sorted(annot_indices):
    auc_val = plot_auc[i]
    is_peak = i == peak_idx
    offset = (0, 10)
    ha, va = "center", "bottom"
    bbox = None
    if i == 0:
        offset = (0, -10)
        va = "top"
        bbox = dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85)
    elif i in (1, 2):
        offset = (-6, 8)
        ha = "right"

    ax2.annotate(
        f"{auc_val:.3f}",
        xy=(xs[i], auc_val),
        xytext=offset,
        textcoords="offset points",
        ha=ha,
        va=va,
        bbox=bbox,
        fontsize=10.0 if is_peak else 9.2,
        fontweight="bold",
        color="#7F1D1D" if is_peak else "#8C1220",
        zorder=7,
    )

ax2.set_ylabel("Cumulative 5-fold CV AUC (Random Forest)", fontsize=12, fontweight="bold", color=crimson_color, labelpad=10)
ax2.set_ylim(auc_min, auc_max)
ax2.set_yticks(np.arange(0.65, 0.96, 0.05))
ax2.tick_params(axis="y", colors=crimson_color, width=1.1, length=4.5)
ax2.spines["right"].set_color(crimson_color)
ax2.spines["right"].set_linewidth(1.2)
ax2.spines["top"].set_visible(False)
ax2.spines["left"].set_visible(False)
ax2.grid(False)

auc_line.set_label("Cumulative 5-fold CV AUC (Mean ± SD)")
legend_handles = [
    Patch(facecolor=bar_color, edgecolor=bar_edge, linewidth=0.65, label="Mean |SHAP value| (Random Forest)"),
    auc_line,
    Line2D([0], [0], color="none", marker="o", markersize=8,
           markerfacecolor="#FFD166", markeredgecolor=crimson_color, markeredgewidth=1.6,
           label=f"Peak AUC = {plot_auc[peak_idx]:.3f} (Top {peak_idx + 1}, {feature_labels[peak_idx]})"),
]
ax2.legend(
    handles=legend_handles,
    loc="lower right",
    bbox_to_anchor=(1.0, 0.08),
    frameon=True,
    facecolor="white",
    edgecolor="#CBD5E1",
    fontsize=9.8,
    handlelength=3.2,
)

ax1.set_title(
    f"Random Forest Predictor Importance and Cumulative Performance (Top {len(plot_features)} Features, N = {len(train)})",
    fontsize=13.5, fontweight="bold", pad=14, color="#111827"
)
fig.subplots_adjust(left=0.09, right=0.91, bottom=0.21, top=0.90)

# 保存高清图像与对应统计表
fig_path = FIG / "Figure_7_importance_cumulative_AUC.png"
fig_jpg = FIG / "Figure_7_importance_cumulative_AUC.jpg"
fig_pdf = FIG / "Figure_7_importance_cumulative_AUC.pdf"
fig.savefig(fig_path, dpi=600, bbox_inches="tight", facecolor="white")
fig.savefig(fig_jpg, dpi=1000, bbox_inches="tight", facecolor="white", pil_kwargs={"quality": 100, "subsampling": 0})
fig.savefig(fig_pdf, bbox_inches="tight", facecolor="white")
plt.close(fig)

df_result = pd.DataFrame({
    "Step": range(1, len(seq) + 1),
    "Feature_Added": seq,
    "Mean_abs_SHAP": imp_series.to_numpy(),
    "Cumulative_Mean_AUC": mean_auc,
    "Cumulative_SD_AUC": sd_auc,
})
tab_path = TAB / "Table_Figure_7_cumulative_metrics.csv"
df_result.to_csv(tab_path, index=False, encoding="utf-8-sig")

print("\n========== Figure 7 运行完成 ==========")
print(df_result.to_string(index=False))
print(f"峰值累积 AUC: {mean_auc[best_idx]:.4f} ± {sd_auc[best_idx]:.4f} (纳入前 {best_idx + 1} 个特征)")
print(f"1. PNG 图像已保存至: {fig_path}")
print(f"2. JPG 图像已保存至: {fig_jpg}")
print(f"3. PDF 矢量图已保存至: {fig_pdf}")
print(f"4. 指标数据已保存至: {tab_path}")

if sys.platform.startswith("win") and fig_jpg.is_file():
    os.startfile(str(fig_jpg))
