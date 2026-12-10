r"""
Figure 6 Publication-Ready Static Risk-Screening Calculator Mockup (CAS Q1 / TRIPOD+AI)
Target Cohort: AECOPD Development Cohort (N = 438) -> Temporal Validation Cohort (N = 168)
Model: Five-predictor Random Forest + Exact Probability-Scale TreeSHAP
Target Directory: C:\Users\HW\Desktop\淮南_HX\Figure 6
Output: 1000 DPI JPG + Vector PDF
"""

from __future__ import annotations

from itertools import product

# ==============================================================================
# 0. COMPATIBILITY PATCH FOR packaging.version.InvalidVersion ('2.9.0.post0')
# ==============================================================================
try:
    import re
    import packaging.version as _pv
    _orig_parse = _pv.parse

    def _safe_parse(version_str: str):
        try:
            return _orig_parse(version_str)
        except _pv.InvalidVersion:
            cleaned = re.sub(r"\.post\d+", "", str(version_str).strip())
            return _orig_parse(cleaned)

    _pv.parse = _safe_parse
except Exception:
    pass

try:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None  # Avoid PIL pixel limit warning at 1000 DPI
except Exception:
    pass

import os
import sys
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

# Try importing shap; if Numba/NumPy version mismatch occurs, fall back to built-in exact TreeSHAP
try:
    import shap
    _HAS_SHAP = True
except Exception:
    _HAS_SHAP = False

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. PATHS, LOCKED HYPERPARAMETERS & TARGET SYNTHETIC PROBABILITY (~90%)
# ==============================================================================
TARGET_DIR = Path(r"C:\Users\HW\Desktop\淮南_HX\Figure 6")
try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:
    SCRIPT_DIR = Path.cwd()

WORK_DIR = TARGET_DIR if TARGET_DIR.is_dir() else SCRIPT_DIR

DATA_CANDIDATES = [
    WORK_DIR / "AECOPD_438例_开发队列.csv",
    SCRIPT_DIR / "AECOPD_438例_开发队列.csv",
]
EXT_CANDIDATES = [
    WORK_DIR / "时间验证队列_168.csv",
    SCRIPT_DIR / "时间验证队列_168.csv",
]

OUT_JPG = WORK_DIR / "Figure6_Risk_Calculator_Top5_1000dpi.jpg"
OUT_PDF = WORK_DIR / "Figure6_Risk_Calculator_Top5.pdf"

SEED = 42
BENCHMARK_CUTOFF = 0.500       # Conventional high-specificity benchmark
TARGET_SYNTHETIC_PROB = 0.90   # Target probability (~90%) for hypothetical high-risk illustration

LOCKED_RF_PARAMS = dict(
    n_estimators=500,
    max_depth=7,
    min_samples_leaf=4,
    max_features=0.70,
    class_weight="balanced_subsample",
    random_state=SEED,
    n_jobs=1,
)

# CSV columns and figure labels in the requested predictor order.
PREDICTOR_LABELS = {
    "SII": "SII",
    "mMRC_Grade": "mMRC Grade",
    "NAR": "NAR",
    "TyG_Like_Index": "Admission TyG Like Index",
    "PaCO2": "Arterial PaCO2",
}
MODEL_COLS = list(PREDICTOR_LABELS)


# ==============================================================================
# 2. BUILT-IN EXACT TREESHAP (LUNDBERG ET AL. 2020, ALGORITHM 2: PATH-DEPENDENT)
#    Mathematically identical to shap.TreeExplainer(..., model_output="raw")
# ==============================================================================
def _extend_path(path, p_z: float, p_o: float, p_i: int):
    l = len(path)
    new_path = [[el[0], el[1], el[2], el[3]] for el in path]
    new_path.append([p_i, p_z, p_o, 1.0 if l == 0 else 0.0])
    for i in range(l - 1, -1, -1):
        new_path[i + 1][3] += p_o * new_path[i][3] * (i + 1) / (l + 1)
        new_path[i][3] = p_z * new_path[i][3] * (l - i) / (l + 1)
    return new_path


def _unwind_path(path, idx: int):
    l = len(path) - 1
    n = path[l][3]
    z_i = path[idx][1]
    o_i = path[idx][2]
    out = [[el[0], el[1], el[2], 0.0] for k, el in enumerate(path) if k != idx]

    if o_i != 0.0:
        for j in range(l - 1, -1, -1):
            t = path[j][3]
            w_j = n * (l + 1) / ((j + 1) * o_i)
            out[j][3] = w_j
            n = t - w_j * z_i * (l - j) / (l + 1)
    else:
        for j in range(l - 1, -1, -1):
            out[j][3] = (path[j][3] * (l + 1)) / (z_i * (l - j))
    return out


def _exact_tree_shap_single_tree(tree, x_vec: np.ndarray, n_features: int):
    children_left = tree.children_left
    children_right = tree.children_right
    feature = tree.feature
    threshold = tree.threshold
    node_weights = tree.weighted_n_node_samples
    values = tree.value

    phi = np.zeros(n_features, dtype=np.float64)

    def recurse(node: int, path, p_z: float, p_o: float, p_i: int):
        m = _extend_path(path, p_z, p_o, p_i)
        if children_left[node] == -1:
            v = float(values[node, 0, 1] / np.sum(values[node, 0]))
            for i in range(1, len(m)):
                unwound = _unwind_path(m, i)
                w_sum = sum(el[3] for el in unwound)
                phi[m[i][0]] += w_sum * (m[i][2] - m[i][1]) * v
        else:
            d = int(feature[node])
            if x_vec[d] <= threshold[node]:
                h, c = int(children_left[node]), int(children_right[node])
            else:
                h, c = int(children_right[node]), int(children_left[node])

            i_z, i_o = 1.0, 1.0
            for k in range(1, len(m)):
                if m[k][0] == d:
                    i_z, i_o = m[k][1], m[k][2]
                    m = _unwind_path(m, k)
                    break

            r_j = float(node_weights[node])
            r_h = float(node_weights[h])
            r_c = float(node_weights[c])
            recurse(h, m, i_z * r_h / r_j, i_o, d)
            recurse(c, m, i_z * r_c / r_j, 0.0, d)

    recurse(0, [], 1.0, 1.0, -1)
    base_val = float(values[0, 0, 1] / np.sum(values[0, 0]))
    return phi, base_val


def exact_rf_treeshap_fallback(rf: RandomForestClassifier, x_row: pd.DataFrame):
    # Match the float32 feature values used for split decisions by scikit-learn.
    x_vec = x_row.iloc[0].to_numpy(dtype=np.float32)
    n_features = len(x_vec)
    phi_total = np.zeros(n_features, dtype=np.float64)
    base_total = 0.0
    n_trees = len(rf.estimators_)

    for est in rf.estimators_:
        phi_t, base_t = _exact_tree_shap_single_tree(est.tree_, x_vec, n_features)
        phi_total += phi_t
        base_total += base_t

    return phi_total / n_trees, base_total / n_trees


# ==============================================================================
# 3. DATA LOADING, MODEL REFITTING & SYNTHETIC HIGH-RISK CASE SELECTION (~90%)
# ==============================================================================
def read_csv_safe(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    missing_cols = [col for col in MODEL_COLS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"队列 CSV 缺少模型所需列：{', '.join(missing_cols)}")
    return df[MODEL_COLS].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def select_high_risk_synthetic_case(rf: RandomForestClassifier, target_prob: float = 0.90) -> dict:
    """
    Search a clean, rounded grid of hypothetical high-risk AECOPD clinical profiles
    and pick the one whose exact RF predicted probability is closest to target_prob (~90%).
    """
    case_values = {
        "SII": [1600, 2200, 2800, 3500],
        "mMRC_Grade": [3, 4],
        "NAR": [0.22, 0.27, 0.32, 0.38],
        "TyG_Like_Index": [7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5],
        "PaCO2": [30, 40, 50, 60, 70, 75],
    }
    grid_df = pd.DataFrame(product(*(case_values[col] for col in MODEL_COLS)), columns=MODEL_COLS)
    probs = rf.predict_proba(grid_df)[:, 1]
    best_idx = int(np.argmin(np.abs(probs - target_prob)))
    return grid_df.iloc[best_idx].to_dict()


def fit_model_and_explain():
    data_path = next((p for p in DATA_CANDIDATES if p.is_file()), None)
    if data_path is None:
        raise FileNotFoundError(
            f"未找到开发队列文件。请将 'AECOPD_438例_开发队列.csv' 放置在:\n{WORK_DIR}"
        )

    df_dev = read_csv_safe(data_path)
    X_dev = build_feature_matrix(df_dev)
    dev_medians = X_dev.median()
    if dev_medians.isna().any():
        raise ValueError(f"开发队列中以下列没有有效数值：{', '.join(dev_medians.index[dev_medians.isna()])}")
    y_dev = df_dev["CDS_90d"].astype(int).values

    # Each OOF split learns its imputation values from the training fold.
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_model = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(**LOCKED_RF_PARAMS))
    p_oof = cross_val_predict(
        oof_model, X_dev, y_dev, cv=cv5, method="predict_proba", n_jobs=1
    )[:, 1]
    fpr_oof, tpr_oof, thresh_oof = roc_curve(y_dev, p_oof)
    locked_youden = float(thresh_oof[np.argmax(tpr_oof - fpr_oof)])

    # Refit the five-predictor RF on the full development cohort.
    rf = RandomForestClassifier(**LOCKED_RF_PARAMS)
    rf.fit(X_dev.fillna(dev_medians), y_dev)

    # Evaluate temporal validation performance if 时间验证队列_168.csv is present
    ext_path = next((p for p in EXT_CANDIDATES if p.is_file()), None)
    if ext_path is not None:
        df_ext = read_csv_safe(ext_path)
        X_ext = build_feature_matrix(df_ext).fillna(dev_medians)
        y_ext = df_ext["CDS_90d"].astype(int).values
        p_ext = rf.predict_proba(X_ext)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_ext, (p_ext >= locked_youden).astype(int), labels=[0, 1]).ravel()
        ext_stats = {
            "n": len(y_ext),
            "sens": tp / (tp + fn) * 100.0 if tp + fn else None,
            "spec": tn / (tn + fp) * 100.0 if tn + fp else None,
            "npv": tn / (tn + fn) * 100.0 if tn + fn else None,
        }
        cal_slope = None
        if np.unique(y_ext).size == 2:
            p_clip = np.clip(p_ext, 1e-6, 1.0 - 1e-6)
            logit_p = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
            cal_slope = float(LogisticRegression(C=1e6, solver="lbfgs").fit(logit_p, y_ext).coef_[0][0])
    else:
        ext_stats = None
        cal_slope = None

    case = select_high_risk_synthetic_case(rf, target_prob=TARGET_SYNTHETIC_PROB)
    x_row = pd.DataFrame([{col: float(case[col]) for col in MODEL_COLS}])[MODEL_COLS]
    pred_prob = float(rf.predict_proba(x_row)[0, 1])

    if _HAS_SHAP:
        try:
            explainer = shap.TreeExplainer(
                rf,
                feature_perturbation="tree_path_dependent",
                model_output="raw",
            )
            ev = explainer.expected_value
            base_prob = float(ev[1]) if isinstance(ev, (list, np.ndarray)) and np.ndim(ev) > 0 else float(ev)
            sv = explainer.shap_values(x_row)
            if isinstance(sv, list):
                arr = np.asarray(sv[1])[0]
            elif np.ndim(sv) == 3:
                arr = np.asarray(sv)[0, :, 1]
            else:
                arr = np.asarray(sv)[0]
        except Exception:
            print("[INFO] 检测到 shap/Numba 版本兼容异常，已自动启用内置精确 TreeSHAP 引擎。")
            arr, base_prob = exact_rf_treeshap_fallback(rf, x_row)
    else:
        print("[INFO] 已启用内置精确 TreeSHAP 引擎。")
        arr, base_prob = exact_rf_treeshap_fallback(rf, x_row)

    shap_vals = np.asarray(arr, dtype=float)
    if shap_vals.shape != (len(MODEL_COLS),) or not np.isclose(
        base_prob + shap_vals.sum(), pred_prob, atol=1e-7, rtol=0
    ):
        raise ValueError("SHAP 校验失败：贡献项数量必须与模型一致，且贡献之和加上基准概率必须等于预测概率。")
    return case, pred_prob, base_prob, shap_vals, locked_youden, ext_stats, cal_slope, len(y_dev)


# ==============================================================================
# 4. REFINED UI DRAWING HELPERS
# ==============================================================================
def draw_card(ax, x, y, w, h, facecolor="#FFFFFF", edgecolor="#DCE4EE", lw=1.0, radius=0.010, shadow=True):
    if shadow:
        for dx, dy, alpha in [(0.0022, -0.0032, 0.045), (0.0012, -0.0018, 0.055)]:
            sh = FancyBboxPatch(
                (x + dx, y + dy), w, h,
                boxstyle=f"round,pad=0.0,rounding_size={radius}",
                facecolor="#0F172A", edgecolor="none", alpha=alpha,
                transform=ax.transAxes, zorder=1
            )
            ax.add_patch(sh)

    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw,
        transform=ax.transAxes, zorder=2
    )
    ax.add_patch(box)


def draw_warning_icon(ax, cx, cy, size=0.015):
    dx = size
    dy = size * 1.52
    tri = Polygon(
        [(cx, cy + dy * 0.62), (cx - dx, cy - dy * 0.48), (cx + dx, cy - dy * 0.48)],
        closed=True, facecolor="#DC2626", edgecolor="#991B1B", linewidth=1.0,
        transform=ax.transAxes, zorder=4
    )
    ax.add_patch(tri)
    ax.text(
        cx, cy + dy * 0.02, "!",
        fontsize=11.5, fontweight="bold", color="#FFFFFF",
        va="center", ha="center", transform=ax.transAxes, zorder=5
    )


def draw_rich_line(ax, fig, x, y, segments, fontsize=7.9, default_color="#334155"):
    renderer = fig.canvas.get_renderer()
    ax_bbox = ax.get_window_extent(renderer=renderer)
    curr_x = x
    for text_str, is_bold, seg_color in segments:
        t = ax.text(
            curr_x, y, text_str,
            fontsize=fontsize,
            fontweight=("bold" if is_bold else "normal"),
            color=(seg_color if seg_color else default_color),
            va="top", ha="left", transform=ax.transAxes, zorder=3
        )
        bb = t.get_window_extent(renderer=renderer)
        curr_x += bb.width / ax_bbox.width


def draw_slider_card(ax, x, y, w, h, title, val, vmin, vmax, val_fmt="{:.0f}", min_str=None, max_str=None):
    draw_card(ax, x, y, w, h, shadow=True)
    ax.text(
        x + 0.013, y + h - 0.013, title,
        fontsize=9.3, fontweight="bold", color="#0F172A",
        va="top", ha="left", transform=ax.transAxes, zorder=3
    )

    tx0 = x + 0.016
    tx1 = x + w - 0.016
    ty = y + h * 0.38
    frac = np.clip((val - vmin) / (vmax - vmin), 0.0, 1.0)
    tx_val = tx0 + frac * (tx1 - tx0)

    ax.plot([tx0, tx1], [ty, ty], color="#CBD5E1", lw=4.2, solid_capstyle="round", transform=ax.transAxes, zorder=3)
    ax.plot([tx0, tx_val], [ty, ty], color="#1D6FA5", lw=4.2, solid_capstyle="round", transform=ax.transAxes, zorder=4)
    ax.scatter([tx_val], [ty], s=76, facecolor="#1D6FA5", edgecolor="#FFFFFF", linewidth=1.6, transform=ax.transAxes, zorder=5)

    badge_x = np.clip(tx_val, tx0 + 0.024, tx1 - 0.024)
    badge_text = val_fmt.format(val)
    ax.text(
        badge_x, ty + 0.017, f" {badge_text} ",
        fontsize=8.6, fontweight="bold", color="#FFFFFF",
        va="bottom", ha="center", transform=ax.transAxes, zorder=6,
        bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.22", facecolor="#1D6FA5", edgecolor="none")
    )

    min_lbl = min_str if min_str is not None else f"Min: {val_fmt.format(vmin)}"
    max_lbl = max_str if max_str is not None else f"Max: {val_fmt.format(vmax)}"
    ax.text(tx0, y + 0.010, min_lbl, fontsize=7.8, color="#64748B", va="bottom", ha="left", transform=ax.transAxes, zorder=3)
    ax.text(tx1, y + 0.010, max_lbl, fontsize=7.8, color="#64748B", va="bottom", ha="right", transform=ax.transAxes, zorder=3)


def draw_radio_card(ax, x, y, w, h, title, options, selected_idx):
    draw_card(ax, x, y, w, h, shadow=True)
    ax.text(
        x + 0.013, y + h - 0.013, title,
        fontsize=9.3, fontweight="bold", color="#0F172A",
        va="top", ha="left", transform=ax.transAxes, zorder=3
    )

    positions = [
        (x + 0.022, y + h * 0.45),
        (x + 0.125, y + h * 0.45),
        (x + 0.225, y + h * 0.45),
        (x + 0.022, y + h * 0.17),
        (x + 0.125, y + h * 0.17),
    ]
    for idx, (label, (rx, ry)) in enumerate(zip(options, positions)):
        is_sel = (idx == selected_idx)
        outer_c = "#1D6FA5" if is_sel else "#94A3B8"
        ax.scatter([rx], [ry], s=64, facecolor="#FFFFFF", edgecolor=outer_c, linewidth=1.6, transform=ax.transAxes, zorder=4)
        if is_sel:
            ax.scatter([rx], [ry], s=22, facecolor="#1D6FA5", edgecolor="none", transform=ax.transAxes, zorder=5)
        ax.text(
            rx + 0.011, ry, label,
            fontsize=8.0, fontweight=("bold" if is_sel else "normal"),
            color=("#0F172A" if is_sel else "#475569"),
            va="center", ha="left", transform=ax.transAxes, zorder=4
        )


# ==============================================================================
# 5. MAIN FIGURE RENDERING
# ==============================================================================
def render_figure():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    for weight, style in (("normal", "normal"), ("bold", "normal"), ("normal", "italic")):
        try:
            font_manager.findfont(
                font_manager.FontProperties(family="Arial", weight=weight, style=style),
                fallback_to_default=False,
            )
        except ValueError as exc:
            raise RuntimeError("未找到 Arial 字体。请安装 Arial 后重新运行脚本。") from exc
    plt.rcParams.update({"font.family": ["Arial"], "pdf.fonttype": 42, "pdf.use14corefonts": False})

    synthetic_case, pred_prob, base_prob, shap_vals, locked_youden, ext_stats, cal_slope, n_dev = fit_model_and_explain()

    fig = plt.figure(figsize=(16.5, 10.2), dpi=300, facecolor="#F3F6FA")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#F3F6FA")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # --------------------------------------------------------------------------
    # A. TOP NAVY HEADER BANNER
    # --------------------------------------------------------------------------
    header_box = FancyBboxPatch(
        (0.0, 0.932), 1.0, 0.068,
        boxstyle="square,pad=0.0", facecolor="#0F3460", edgecolor="none",
        transform=ax.transAxes, zorder=2
    )
    ax.add_patch(header_box)
    ax.text(
        0.020, 0.966,
        "Exploratory Risk-Screening Calculator for 90-Day Clinically Significant Depressive Symptoms (90-Day CDS) in AECOPD",
        fontsize=13.2, fontweight="bold", color="#FFFFFF", va="center", ha="left", transform=ax.transAxes, zorder=3
    )

    # --------------------------------------------------------------------------
    # B. READABLE RESEARCH-USE-ONLY WARNING BANNER
    # --------------------------------------------------------------------------
    draw_card(
        ax, 0.018, 0.848, 0.964, 0.070,
        facecolor="#FFF5F5", edgecolor="#F8B4B4", lw=1.1, radius=0.008, shadow=True
    )
    ax.add_patch(FancyBboxPatch(
        (0.018, 0.848), 0.006, 0.070, boxstyle="square,pad=0.0",
        facecolor="#DC2626", edgecolor="none", transform=ax.transAxes, zorder=3
    ))
    draw_warning_icon(ax, 0.042, 0.883, size=0.0115)

    ax.text(
        0.064, 0.903,
        "FOR RESEARCH USE ONLY — CANNOT SUBSTITUTE FOR PSYCHIATRIC CLINICAL DIAGNOSIS",
        fontsize=9.4, fontweight="bold", color="#991B1B",
        va="center", ha="left", transform=ax.transAxes, zorder=4
    )
    ax.text(
        0.064, 0.880,
        "This tool is restricted to exploratory risk-screening stratification (HADS-D ≥ 8 at 90 days post-discharge) and must NOT be used as a standalone basis for initiating antidepressant therapy.",
        fontsize=8.1, color="#7F1D1D",
        va="center", ha="left", transform=ax.transAxes, zorder=4
    )
    calibration_note = ""
    if cal_slope is not None:
        calibration_note = f" Temporal validation calibration slope = {cal_slope:.3f}."
    ax.text(
        0.064, 0.861,
        f"Outputs represent uncalibrated Random Forest probabilities.{calibration_note}",
        fontsize=8.1, color="#7F1D1D",
        va="center", ha="left", transform=ax.transAxes, zorder=4
    )

    # --------------------------------------------------------------------------
    # C. VERTICAL DASHED DIVIDER
    # --------------------------------------------------------------------------
    ax.plot([0.348, 0.348], [0.025, 0.834], color="#CBD5E1", lw=1.1, ls="--", transform=ax.transAxes, zorder=2)

    # --------------------------------------------------------------------------
    # D. LEFT PANEL: PREDICTOR INPUT CARDS AND BUTTONS
    # --------------------------------------------------------------------------
    lx = 0.018
    lw_card = 0.314
    ch = 0.132
    gap = 0.014
    top_y = 0.834

    slider_ranges = {
        "SII": (200, 6000, "{:.0f}"),
        "NAR": (0.05, 0.45, "{:.2f}"),
        "TyG_Like_Index": (7.0, 11.0, "{:.2f}"),
        "PaCO2": (25, 80, "{:.0f}"),
    }
    for i, (col, label) in enumerate(PREDICTOR_LABELS.items()):
        y = top_y - ch - i * (ch + gap)
        title = f"{i + 1}. {label}"
        if col == "mMRC_Grade":
            draw_radio_card(
                ax, lx, y, lw_card, ch, title,
                [f"Grade {grade}" for grade in range(5)], selected_idx=int(synthetic_case[col]),
            )
        else:
            vmin, vmax, val_fmt = slider_ranges[col]
            draw_slider_card(ax, lx, y, lw_card, ch, title, synthetic_case[col], vmin, vmax, val_fmt=val_fmt)

    btn_y = 0.026
    btn_h = 0.058
    draw_card(ax, lx + 0.008, btn_y, 0.138, btn_h, facecolor="#F8FAFC", edgecolor="#94A3B8", lw=1.1, radius=0.011, shadow=True)
    ax.text(
        lx + 0.008 + 0.069, btn_y + btn_h / 2, "Reset",
        fontsize=10.2, fontweight="bold", color="#334155",
        va="center", ha="center", transform=ax.transAxes, zorder=3
    )

    draw_card(ax, lx + 0.164, btn_y, 0.142, btn_h, facecolor="#1D6FA5", edgecolor="#155783", lw=1.1, radius=0.011, shadow=True)
    ax.text(
        lx + 0.164 + 0.071, btn_y + btn_h / 2, "Calculate",
        fontsize=10.2, fontweight="bold", color="#FFFFFF",
        va="center", ha="center", transform=ax.transAxes, zorder=3
    )

    # --------------------------------------------------------------------------
    # E. RIGHT PANEL — TOP CARD: REORGANIZED NOTES WITH BOLD HIGHLIGHTS
    # --------------------------------------------------------------------------
    rx = 0.366
    rw = 0.616
    draw_card(ax, rx, 0.642, rw, 0.192, shadow=True)
    ax.text(
        rx + 0.016, 0.818, "Model, Scope of Applicability & Threshold Rationale",
        fontsize=10.6, fontweight="bold", color="#0F3460",
        va="top", ha="left", transform=ax.transAxes, zorder=3
    )

    validation_summary = "Temporal validation results unavailable."
    if ext_stats is not None:
        metrics = [
            f"{label} {ext_stats[key]:.1f}%" if ext_stats[key] is not None else f"{label} unavailable"
            for key, label in (("sens", "Sens"), ("spec", "Spec"), ("npv", "NPV"))
        ]
        validation_summary = f"Temporal validation (N = {ext_stats['n']}): {', '.join(metrics)}."

    bullet_blocks = [
        (0.785, [
            ("• Target Population: ", True, "#0F3460"),
            ("Hospitalized adult AECOPD patients surviving to discharge (development cohort ", False, None),
            (f"N = {n_dev}", True, "#0F172A"), (")", False, None),
        ]),
        (0.761, [
            ("   without premorbid psychiatric disorders and completing ", False, None),
            ("90-day post-discharge HADS-D", True, "#0F172A"),
            (" follow-up assessment.", False, None),
        ]),
        (0.730, [
            ("• Predictors: ", True, "#0F3460"),
            ("Admission (", False, None), ("≤24 h", True, "#0F172A"),
            (") SII (×10⁹/L), mMRC Grade (0–4), NAR (×10⁹/g),", False, None),
        ]),
        (0.706, [
            ("   Admission TyG Like Index, and Arterial PaCO2.", False, None),
        ]),
        (0.681, [
            ("• Locked Thresholds: ", True, "#0F3460"),
            ("Development OOF-locked Youden cutoff = ", False, None), (f"{locked_youden:.3f}", True, "#B91C1C"),
            (". Benchmark = ", False, None), (f"{BENCHMARK_CUTOFF:.3f}", True, "#0F172A"), (".", False, None),
        ]),
        (0.660, [
            ("   " + validation_summary, False, None),
        ]),
    ]
    for y_pos, segs in bullet_blocks:
        draw_rich_line(ax, fig, rx + 0.016, y_pos, segs, fontsize=7.85, default_color="#334155")

    # --------------------------------------------------------------------------
    # F. RIGHT PANEL — MIDDLE CARD: ENHANCED EXACT RF TREESHAP PLOT
    # --------------------------------------------------------------------------
    draw_card(ax, rx, 0.212, rw, 0.416, shadow=True)

    ax_shap = fig.add_axes([0.568, 0.306, 0.392, 0.270], facecolor="#FFFFFF")

    # barh draws the first entry at the bottom of the chart.
    labels_ord = list(reversed(PREDICTOR_LABELS.values()))
    vals_ord = shap_vals[::-1]
    colors = ["#D9534F" if v >= 0 else "#2B7BBA" for v in vals_ord]

    bars = ax_shap.barh(
        labels_ord, vals_ord, color=colors, height=0.58,
        edgecolor="#1E293B", linewidth=0.5, alpha=0.92, zorder=3
    )
    ax_shap.axvline(0.0, color="#334155", linewidth=1.1, linestyle="--", zorder=4)

    max_abs = max(0.05, float(np.max(np.abs(vals_ord))))
    ax_shap.set_xlim(-max_abs * 1.38, max_abs * 1.38)

    for bar, val in zip(bars, vals_ord):
        offset = max_abs * 0.045 if val >= 0 else -max_abs * 0.045
        ha = "left" if val >= 0 else "right"
        ax_shap.text(
            val + offset, bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}", va="center", ha=ha,
            fontsize=9.4, fontweight="bold", color="#0F172A"
        )

    ax_shap.set_xlabel(
        "Exact RF TreeSHAP Contribution (Predicted Probability Scale)",
        fontsize=9.6, fontweight="bold", color="#1E293B", labelpad=6
    )
    ax.text(
        rx + 0.016, 0.611,
        f"Individualized Feature Attribution (Exact RF TreeSHAP)  |  Base Prob = {base_prob:.3f} → Predicted Prob = {pred_prob:.3f}",
        fontsize=10.3, fontweight="bold", color="#0F3460",
        va="top", ha="left", transform=ax.transAxes, zorder=3
    )
    ax_shap.tick_params(axis="y", labelsize=9.3, colors="#0F172A")
    ax_shap.tick_params(axis="x", labelsize=8.8, colors="#475569")
    ax_shap.spines[["top", "right"]].set_visible(False)
    ax_shap.spines[["left", "bottom"]].set_color("#94A3B8")
    ax_shap.grid(axis="x", linestyle=":", alpha=0.65, color="#CBD5E1", zorder=0)

    ax.text(
        rx + 0.016, 0.220,
        "Note: Red bars (+) increase predicted probability of 90-day CDS. Blue bars (−) decrease it. Displayed values are rounded.",
        fontsize=7.6, style="italic", color="#64748B", va="bottom", ha="left", transform=ax.transAxes, zorder=3
    )

    # --------------------------------------------------------------------------
    # G. RIGHT PANEL — BOTTOM CARD: PROMINENT PREDICTION OUTPUT
    # --------------------------------------------------------------------------
    draw_card(ax, rx, 0.026, rw, 0.172, shadow=True)
    ax.text(
        rx + 0.016, 0.183, "Prediction Output (Uncalibrated Random Forest Probability)",
        fontsize=10.4, fontweight="bold", color="#0F3460",
        va="top", ha="left", transform=ax.transAxes, zorder=3
    )

    is_high = pred_prob >= locked_youden
    prob_color = "#DC2626" if is_high else "#059669"
    badge_bg = "#DC2626" if is_high else "#059669"
    badge_txt = f"Higher Screening Risk (≥ {locked_youden:.3f})" if is_high else f"Lower Screening Risk (< {locked_youden:.3f})"

    ax.text(
        rx + 0.016, 0.125,
        "Uncalibrated Predicted Probability of\n90-Day CDS (HADS-D ≥ 8):",
        fontsize=9.4, fontweight="bold", color="#1E293B", linespacing=1.28,
        va="center", ha="left", transform=ax.transAxes, zorder=3
    )
    ax.text(
        rx + 0.325, 0.125,
        f"{pred_prob * 100:.1f}%",
        fontsize=26.0, fontweight="bold", color=prob_color,
        va="center", ha="center", transform=ax.transAxes, zorder=3
    )
    ax.text(
        rx + 0.495, 0.125,
        f"   {badge_txt}   ",
        fontsize=9.6, fontweight="bold", color="#FFFFFF",
        va="center", ha="center", transform=ax.transAxes, zorder=4,
        bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.28", facecolor=badge_bg, edgecolor="none")
    )

    ax.plot([rx + 0.016, rx + rw - 0.016], [0.082, 0.082], color="#E2E8F0", lw=1.0, transform=ax.transAxes, zorder=3)
    ax.text(
        rx + 0.016, 0.062,
        f"Illustrative Case Status: Hypothetical / Synthetic Example (No Real Patient Identifiers Displayed)  |  Locked Cutoff = {locked_youden:.3f} (Benchmark = {BENCHMARK_CUTOFF:.3f})",
        fontsize=7.6, fontweight="bold", color="#475569", va="center", ha="left", transform=ax.transAxes, zorder=3
    )
    ax.text(
        rx + 0.016, 0.041,
        "Disclaimer: Exploratory research risk-screening output only — uncalibrated RF probability; does NOT constitute a DSM-5 psychiatric diagnosis or treatment indication.",
        fontsize=7.4, color="#64748B", va="center", ha="left", transform=ax.transAxes, zorder=3
    )

    # Save 1000 DPI JPG (with high-quality Pillow parameters) + Vector PDF
    try:
        fig.savefig(
            OUT_JPG,
            dpi=1000,
            format="jpg",
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
            pil_kwargs={"quality": 100, "subsampling": 0},
        )
    except TypeError:
        fig.savefig(
            OUT_JPG,
            dpi=1000,
            format="jpg",
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
        )

    fig.savefig(OUT_PDF, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"[SUCCESS] 已生成 1000 DPI JPG 及矢量 PDF:\n  JPG (1000 DPI): {OUT_JPG}\n  PDF: {OUT_PDF}")
    print(f"[INFO] 锁定约登阈值 (Development OOF): {locked_youden:.3f}")
    print(f"[INFO] 选中的虚拟高风险示例: {synthetic_case}")
    print(f"[INFO] 虚拟示例预测概率 = {pred_prob:.4f} (Base Prob = {base_prob:.4f}, 校验和 = {base_prob + np.sum(shap_vals):.4f})")

    if sys.platform.startswith("win") and OUT_JPG.is_file():
        os.startfile(str(OUT_JPG))


if __name__ == "__main__":
    render_figure()
