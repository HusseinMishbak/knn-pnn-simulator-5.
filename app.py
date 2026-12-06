from __future__ import annotations

import io
import json
import re
import zipfile
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, auc, roc_curve
from sklearn.preprocessing import label_binarize

from core import extract_features, split_data, synthetic_data
from data_io import (
    aligned_vector_variables, build_emg_frame, build_emg_frame_with_file_label,
    load_mat_variables, orient_signal_matrix, sha256_bytes,
    detect_paired_gesture_channel_matrices, build_paired_gesture_mat_frame,
)
from experiments import run_experiment
from advanced_evaluation import run_cross_subject_evaluation
from data_sources import load_zip_csv_dataset, clean_raw_dataset, audit_raw_dataset
from reporting import build_thesis_reports
from study_report import build_english_study
from experiment_design import recommend_experiment_design
from gesture_labels import infer_recording_gesture
from complete_workflow import run_complete_experiment
from signal_processing import preprocess_emg

st.set_page_config(
    page_title="مختبر التحليل العلمي لإشارات العضلات السطحية | sEMG",
    layout="wide",
)
st.markdown("""
<style>
:root{--ink:#14313a;--muted:#647a7d;--line:#d7e2dc;--paper:#fff;--ground:#f3f6f2;--teal:#16776f;--teal-dark:#10584f;--mint:#a9d8c6;--gold:#efbd68}
html,body,[class*="css"],.stApp{direction:rtl;text-align:right}.stApp{color:var(--ink);background:radial-gradient(ellipse at 9% 0%,rgba(86,164,143,.10),transparent 31rem),linear-gradient(180deg,#f8faf7,var(--ground) 54%,#f1f5f1)}
.block-container{max-width:1440px;padding:1.35rem 2.15rem 3.5rem;margin-inline:auto}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#fbfdfb,#edf4ef);border-left:1px solid var(--line)}
[data-testid="stSidebar"] *{text-align:right;color:var(--ink)}[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3{font-weight:760!important;letter-spacing:-.025em}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,[data-testid="stSidebar"] label{color:#52696a!important}[data-testid="stSidebar"] hr{border-color:var(--line);margin:1.15rem 0}
.main .block-container h1,.main .block-container h2,.main .block-container h3,.main .block-container h4{color:var(--ink);letter-spacing:-.025em;text-align:right}
.main .block-container h1{font-weight:780!important;font-size:1.8rem!important}.main .block-container h2{font-weight:760!important;font-size:1.42rem!important}.main .block-container h3{font-weight:730!important;font-size:1.13rem!important}
p,li,label{line-height:1.72}
[data-testid="stMetric"]{background:linear-gradient(145deg,#fff,#fbfdfb);border:1px solid var(--line);border-radius:15px;padding:15px 17px;box-shadow:0 5px 18px rgba(25,62,54,.045)}
[data-testid="stMetricLabel"]{color:var(--muted);font-weight:650}[data-testid="stMetricValue"]{direction:ltr;text-align:right;color:var(--ink);font-weight:780}[data-testid="stMetricDelta"]{direction:ltr}
.stButton>button,.stDownloadButton>button{border-radius:10px;min-height:2.65rem;font-weight:680;border:1px solid #c8d8d0;box-shadow:0 2px 6px rgba(20,49,58,.035);transition:background-color .16s,border-color .16s,transform .16s,box-shadow .16s}
.stButton>button[kind="primary"]{background:linear-gradient(115deg,var(--teal-dark),var(--teal));color:#fff;border:1px solid var(--teal);box-shadow:0 6px 16px rgba(22,119,111,.20)}
.stButton>button[kind="primary"]:hover{background:#0e655c;border-color:#0e655c;box-shadow:0 8px 20px rgba(22,119,111,.24);transform:translateY(-1px)}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--teal);color:var(--teal-dark)}
[data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid var(--line);border-radius:13px;overflow:hidden;background:var(--paper);box-shadow:0 4px 14px rgba(25,62,54,.035)}
[data-testid="stFileUploader"]{background:linear-gradient(145deg,#fff,#f6faf7);border:1px dashed #9bb9ad;border-radius:15px;padding:10px}
[data-testid="stExpander"]{background:rgba(255,255,255,.92);border:1px solid var(--line);border-radius:13px;margin-bottom:10px;box-shadow:0 3px 12px rgba(25,62,54,.025)}
[data-testid="stAlert"]{border-radius:12px}[data-testid="stRadio"] label,[data-testid="stCheckbox"] label{line-height:1.55}code,pre{direction:ltr;text-align:left}
.lab-hero{isolation:isolate;position:relative;overflow:hidden;display:grid;grid-template-columns:minmax(0,1.22fr) minmax(255px,.78fr);align-items:center;gap:clamp(1.5rem,4vw,4.5rem);margin:.15rem 0 1.05rem;padding:clamp(1.65rem,4vw,3.25rem);min-height:300px;color:#f5fbf7;background:radial-gradient(circle at 12% 18%,rgba(88,174,145,.23),transparent 22rem),linear-gradient(118deg,#102b34,#16454b 60%,#1a625b);border:1px solid rgba(255,255,255,.12);border-radius:23px;box-shadow:0 18px 42px rgba(16,43,52,.16)}
.lab-hero:before{content:"";position:absolute;z-index:-1;inset:0;opacity:.14;background-image:radial-gradient(rgba(230,246,236,.7) .65px,transparent .65px);background-size:17px 17px;mask-image:linear-gradient(110deg,transparent 10%,#000 70%)}
.hero-copy{position:relative;z-index:1}.hero-meta{display:flex;align-items:center;gap:.65rem;margin-bottom:1rem;color:#b6d6c9;font:650 .69rem/1.4 "SFMono-Regular",Consolas,monospace;letter-spacing:.12em;text-transform:uppercase}
.hero-live{width:8px;height:8px;border-radius:50%;background:var(--gold);box-shadow:0 0 0 4px rgba(239,189,104,.14)}.hero-index{margin-right:auto;padding:.25rem .55rem;border:1px solid rgba(206,232,218,.26);border-radius:999px;color:#d6e8df;letter-spacing:.05em}
.hero-title{max-width:760px;margin:0 0 .72rem;color:#fbfdf9;font-size:clamp(1.7rem,3.25vw,2.85rem);font-weight:780;letter-spacing:-.04em;line-height:1.35}
.hero-title span{display:inline-block;margin-top:.2rem;color:#addbc7;font:520 clamp(.95rem,1.45vw,1.17rem)/1.4 "SFMono-Regular",Consolas,monospace;letter-spacing:.045em}
.hero-subtitle{max-width:690px;margin:0;color:#d0e0d9;font-size:.99rem;line-height:1.9}
.hero-tags{display:flex;flex-wrap:wrap;gap:.5rem;margin-top:1.35rem}.hero-tags span{padding:.36rem .68rem;color:#d8eee4;background:rgba(234,248,239,.08);border:1px solid rgba(206,232,218,.20);border-radius:7px;font:600 .68rem/1.4 "SFMono-Regular",Consolas,monospace}
.signal-plate{position:relative;padding:1.05rem;background:rgba(8,30,36,.30);border:1px solid rgba(218,241,227,.22);border-radius:17px;box-shadow:inset 0 1px rgba(255,255,255,.06);backdrop-filter:blur(6px)}
.signal-plate-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:.85rem;color:#c3ded1;font:600 .64rem/1.4 "SFMono-Regular",Consolas,monospace;letter-spacing:.08em}.signal-plate-head b{color:var(--gold);font-weight:650}
.signal-plot{display:block;width:100%;height:auto;overflow:visible}.signal-footer{display:flex;justify-content:space-between;gap:.5rem;margin-top:.55rem;color:#a9c7bc;font:500 .62rem/1.5 "SFMono-Regular",Consolas,monospace}
.workflow-rail{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));margin:0 0 1.65rem;padding:.85rem 1rem;background:rgba(255,255,255,.78);border:1px solid var(--line);border-radius:13px;box-shadow:0 4px 14px rgba(25,62,54,.035)}
.workflow-step{position:relative;display:flex;align-items:center;gap:.55rem;min-width:0;padding:.2rem .55rem;color:#536a6a;font-size:.78rem;font-weight:650}
.workflow-step:not(:last-child):after{content:"";position:absolute;left:-.05rem;top:50%;width:1rem;height:1px;background:#c9d8d0}
.workflow-number{display:grid;place-items:center;flex:0 0 1.75rem;width:1.75rem;height:1.75rem;color:var(--teal-dark);background:#e4f1e9;border:1px solid #cee2d5;border-radius:50%;font:650 .62rem/1 "SFMono-Regular",Consolas,monospace}
.workflow-label{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.section-kicker{color:var(--teal-dark);font:700 .67rem/1.5 "SFMono-Regular",Consolas,monospace;letter-spacing:.1em;margin:1.25rem 0 .35rem;text-transform:uppercase;text-align:right}
.section-kicker:after{content:"";display:block;width:32px;height:2px;margin:.42rem 0 0;background:var(--gold)}
[data-testid="stCaptionContainer"]{color:var(--muted)}hr{border-color:var(--line)}
.empty-panel{position:relative;overflow:hidden;margin:.65rem 0 1rem;padding:1.5rem;background:linear-gradient(125deg,#fff,#f2f8f3);border:1px solid var(--line);border-radius:17px}
.empty-panel:after{content:"";position:absolute;left:-2rem;bottom:-3rem;width:10rem;height:10rem;border-radius:50%;background:radial-gradient(circle,rgba(74,157,126,.13),transparent 70%)}
.empty-kicker{color:var(--teal);font:650 .65rem/1.5 "SFMono-Regular",Consolas,monospace;letter-spacing:.12em}.empty-title{margin:.35rem 0;color:var(--ink);font-size:1.35rem;font-weight:760}
.empty-copy{max-width:800px;margin:0;color:var(--muted);font-size:.91rem;line-height:1.85}
@media(max-width:850px){.block-container{padding:.9rem 1rem 2.25rem}.lab-hero{grid-template-columns:1fr;min-height:unset}.signal-plate{max-width:510px}.workflow-rail{padding:.65rem .35rem}.workflow-step{flex-direction:column;justify-content:center;gap:.32rem;padding:.15rem;font-size:.68rem}.workflow-step:not(:last-child):after{display:none}}
@media(max-width:520px){.block-container{padding:.7rem .65rem 1.8rem}.lab-hero{padding:1.25rem;border-radius:16px}.hero-title{font-size:1.6rem}.hero-subtitle{font-size:.88rem}.workflow-label{white-space:normal;text-align:center;font-size:.62rem}[data-testid="stMetric"]{padding:11px 12px}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{scroll-behavior:auto!important;transition-duration:.01ms!important}}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def cached_load_mat(file_bytes: bytes):
    return load_mat_variables(file_bytes)


def scalar_mat_value(variables: dict, accepted_leaf_names: set[str]):
    for name, value in variables.items():
        leaf = name.split(".")[-1].strip("_").lower()
        arr = np.asarray(value)
        if leaf in accepted_leaf_names and arr.size == 1:
            try:
                return name, str(arr.squeeze().item())
            except (TypeError, ValueError):
                continue
    return None, None


def apply_auto_experiment_design():
    """Apply the latest dataset-aware recommendation before widgets are recreated."""
    design = st.session_state.get("auto_experiment_design")
    if not design or design.get("status") not in {"ready", "ready_with_warning"}:
        return
    st.session_state["experiment_test_size"] = float(design["test_size"])
    st.session_state["experiment_validation_size"] = float(design["validation_size"])
    st.session_state["experiment_seed"] = int(design["seed"])
    st.session_state["experiment_split_groups"] = list(design["split_groups"])
    st.session_state["features_split_groups"] = list(design["split_groups"])
    st.session_state["experiment_tuning_mode"] = "بحث تلقائي باستخدام Validation"
    for key in ("saved_experiment", "saved_figures", "saved_report_payload"):
        st.session_state.pop(key, None)
    st.session_state["auto_experiment_design_applied"] = True


def png_bytes(fig) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


def add_figure(items, name, en, ar, fig):
    items.append({"name": name, "caption_en": en, "caption_ar": ar, "png": png_bytes(fig)})


def build_figures(raw_frame, feature_frame, label_col, features, experiment, channels, sample_rate):
    items = []
    counts = feature_frame[label_col].astype(str).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    counts.plot(kind="bar", ax=ax)
    ax.set_title("Number of feature windows per gesture class")
    ax.set_xlabel("Gesture class")
    ax.set_ylabel("Windows")
    ax.tick_params(axis="x", labelrotation=35)
    fig.tight_layout()
    add_figure(items, "class_distribution", "Figure: Number of windows by gesture class.",
               "الشكل: عدد النوافذ في كل فئة من فئات الإيماءات.", fig)

    numeric_features = [c for c in features if c in feature_frame.columns]
    if len(numeric_features) >= 2:
        corr_features = numeric_features[:20]
        corr = feature_frame[corr_features].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(max(7, len(corr_features)*.45), max(6, len(corr_features)*.4)))
        image = ax.imshow(corr.to_numpy(), aspect="auto", interpolation="nearest", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr_features)), corr_features, rotation=75, ha="right")
        ax.set_yticks(range(len(corr_features)), corr_features)
        ax.set_title("Feature correlation matrix")
        fig.colorbar(image, ax=ax, label="Pearson correlation")
        fig.tight_layout()
        add_figure(items, "feature_correlation", "Figure: Pearson correlation between the first selected features.",
                   "الشكل: مصفوفة ارتباط بيرسون بين الخصائص المختارة الأولى.", fig)

    if channels and raw_frame is not None and len(raw_frame):
        channel = channels[0]
        if channel in raw_frame.columns:
            signal = pd.to_numeric(raw_frame[channel], errors="coerce").dropna().to_numpy(float)
            if len(signal):
                limit = min(len(signal), 10000)
                time_axis = np.arange(limit) / sample_rate if sample_rate and sample_rate > 0 else np.arange(limit)
                fig, ax = plt.subplots(figsize=(10, 3.5))
                ax.plot(time_axis, signal[:limit], linewidth=.7)
                ax.set_title(f"Raw / preprocessed EMG signal — {channel}")
                ax.set_xlabel("Time (s)" if sample_rate and sample_rate > 0 else "Sample index")
                ax.set_ylabel("Amplitude (source units)")
                fig.tight_layout()
                add_figure(items, "signal_trace", f"Figure: First {limit} samples of channel {channel}.",
                           f"الشكل: أول {limit} عينة من القناة {channel}.", fig)

    if numeric_features:
        chosen = numeric_features[0]
        class_values = feature_frame[label_col].astype(str)
        names = sorted(class_values.unique())
        groups = [feature_frame.loc[class_values == c, chosen].dropna().to_numpy() for c in names]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.boxplot(groups, showfliers=False)
        ax.set_xticks(range(1, len(names) + 1))
        ax.set_xticklabels(names)
        ax.set_title(f"Distribution of {chosen} across gesture classes")
        ax.set_xlabel("Gesture class")
        ax.set_ylabel(chosen)
        ax.tick_params(axis="x", labelrotation=35)
        fig.tight_layout()
        add_figure(items, "feature_boxplot", f"Figure: Distribution of {chosen} by class.",
                   f"الشكل: توزيع الخاصية {chosen} حسب الفئة.", fig)

    classes = experiment["classes"]
    for model in ("KNN", "PNN"):
        matrix = np.asarray(experiment["confusion_matrices"][model], dtype=int)
        fig, ax = plt.subplots(figsize=(max(6, len(classes)*.65), max(5, len(classes)*.55)))
        display = ConfusionMatrixDisplay(matrix, display_labels=classes)
        display.plot(ax=ax, colorbar=False, cmap="Blues", values_format="d", xticks_rotation=40)
        ax.set_title(f"{model} — final test confusion matrix")
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        fig.tight_layout()
        add_figure(items, f"confusion_{model.lower()}",
                   f"Figure: {model} confusion matrix on the held-out test partition.",
                   f"الشكل: مصفوفة الالتباس لنموذج {model} على قسم الاختبار المنفصل.", fig)

    metrics = experiment["test_metrics"]
    metric_names = ["Accuracy", "Macro-F1", "Balanced accuracy"]
    x = np.arange(len(metric_names))
    width = .34
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - width/2, [metrics["KNN"][m] for m in metric_names], width, label="KNN")
    ax.bar(x + width/2, [metrics["PNN"][m] for m in metric_names], width, label="PNN")
    ax.set_xticks(x, metric_names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("KNN vs PNN — final test metrics")
    ax.legend()
    fig.tight_layout()
    add_figure(items, "model_metrics", "Figure: KNN and PNN comparison on the final test partition.",
               "الشكل: مقارنة KNN وPNN على قسم الاختبار النهائي.", fig)

    y_true = np.asarray(experiment["y_test_encoded"], dtype=int)
    if len(classes) >= 2:
        if len(classes) == 2:
            y_bin = np.column_stack([(y_true == index).astype(int) for index in range(2)])
        else:
            y_bin = label_binarize(y_true, classes=np.arange(len(classes)))
        probability_sets = {
            "KNN": np.asarray(experiment["knn_probabilities"], dtype=float),
            "PNN": np.asarray(experiment["pnn_probabilities"], dtype=float),
        }
        for model_name, probs in probability_sets.items():
            if probs.shape != (len(y_true), len(classes)):
                continue
            fig, ax = plt.subplots(figsize=(7, 5))
            curves = 0
            for index, class_name in enumerate(classes):
                if len(np.unique(y_bin[:, index])) < 2:
                    continue
                fpr, tpr, _ = roc_curve(y_bin[:, index], probs[:, index])
                ax.plot(fpr, tpr, label=f"{class_name} (AUC={auc(fpr, tpr):.3f})")
                curves += 1
            if curves:
                ax.plot([0, 1], [0, 1], linestyle="--", label="Chance")
                ax.set_xlabel("False positive rate")
                ax.set_ylabel("True positive rate")
                ax.set_title(f"{model_name} one-vs-rest ROC curves — final test")
                ax.legend(fontsize=8, loc="lower right")
                fig.tight_layout()
                add_figure(
                    items, f"{model_name.lower()}_roc",
                    f"Figure: {model_name} one-vs-rest ROC curves on the final test partition.",
                    f"الشكل: منحنيات ROC بنمط واحد مقابل البقية لنموذج {model_name} على قسم الاختبار النهائي.",
                    fig,
                )
            else:
                plt.close(fig)
    return items


def make_report_payload(dataset, preprocessing, split_counts, split_strategy,
                        features, seed, experiment):
    return {
        "title_ar": "التحليل العلمي للتعرّف على إيماءات اليد باستخدام إشارات العضلات السطحية",
        "title_en": "Scientific Analysis of Hand Gesture Recognition Using Surface EMG",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset,
        "preprocessing": preprocessing,
        "split": {
            "strategy": split_strategy,
            "train": int(split_counts["train"]),
            "validation": int(split_counts["validation"]),
            "test": int(split_counts["test"]),
        },
        "features": list(features),
        "seed": int(seed),
        "parameters": experiment["parameters"],
        "validation_metrics": experiment["validation_metrics"],
        "test_metrics": experiment["test_metrics"],
        "per_class": experiment["per_class"],
        "tuning": experiment["tuning"].to_dict(orient="records"),
        "classes": list(experiment["classes"]),
        "confusion_matrices": experiment["confusion_matrices"],
        "software_versions": {
            "python": __import__("platform").python_version(),
            "streamlit": st.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }


st.markdown("""
<header class="lab-hero" dir="rtl">
  <div class="hero-copy">
    <div class="hero-meta"><span class="hero-live"></span> RESEARCH WORKSPACE <span class="hero-index">sEMG / 01</span></div>
    <h1 class="hero-title">مختبر الإشارات العضلية<br><span dir="ltr">Surface EMG · Signal Analysis</span></h1>
    <p class="hero-subtitle">من الإشارة الخام إلى نتيجة قابلة للتفسير وإعادة الإنتاج؛ افحص جودة التسجيلات، جهّز البيانات، ثم قارن نماذج التصنيف ضمن مسار بحثي موثّق.</p>
    <div class="hero-tags"><span>MATLAB / MAT</span><span>RAW EMG / CSV</span><span>RECORDING ZIP</span><span>KNN · PNN</span></div>
  </div>
  <div class="signal-plate" aria-label="Illustration of an EMG signal">
    <div class="signal-plate-head"><span>CHANNEL 01 / EMG</span><b>● SIGNAL PATH</b></div>
    <svg class="signal-plot" viewBox="0 0 440 150" role="img" aria-label="Decorative surface EMG waveform">
      <g stroke="rgba(210,238,222,.13)" stroke-width="1"><path d="M0 25H440M0 60H440M0 95H440M0 130H440"/><path d="M35 0V150M105 0V150M175 0V150M245 0V150M315 0V150M385 0V150"/></g>
      <path d="M0 83 C12 81 15 79 24 83 S38 87 46 82 L53 79 L58 89 L64 75 L70 83 C78 85 81 83 88 81 S101 78 107 84 L114 88 L120 56 L127 112 L134 70 L141 84 C154 89 161 80 171 83 S185 87 193 82 L199 78 L205 88 L211 73 L218 83 C229 86 237 79 247 83 S262 88 270 82 L278 77 L284 90 L290 68 L296 84 C308 88 316 79 325 82 S340 86 349 81 L357 77 L363 92 L369 72 L376 84 C387 87 395 80 404 82 S425 84 440 80" fill="none" stroke="#a9d8c6" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
    <div class="signal-footer"><span>AMPLITUDE / μV</span><span>TIME →</span><span>01 — 05</span></div>
  </div>
</header>
<nav class="workflow-rail" aria-label="Research workflow">
  <div class="workflow-step"><span class="workflow-number">01</span><span class="workflow-label">إدخال البيانات</span></div>
  <div class="workflow-step"><span class="workflow-number">02</span><span class="workflow-label">فحص الجودة</span></div>
  <div class="workflow-step"><span class="workflow-number">03</span><span class="workflow-label">المعالجة والخصائص</span></div>
  <div class="workflow-step"><span class="workflow-number">04</span><span class="workflow-label">تقييم النماذج</span></div>
  <div class="workflow-step"><span class="workflow-number">05</span><span class="workflow-label">التقرير والمرفقات</span></div>
</nav>
""", unsafe_allow_html=True)

with st.expander("مبادئ النزاهة العلمية وحدود المنصة", expanded=False):
    st.info(
        "لا تُعرض نتائج أو أعداد أو مراجع غير محسوبة من البيانات المرفوعة. "
        "البيانات الاصطناعية مخصصة لفحص البرنامج فقط، ويُشار إليها بوضوح في أي تقرير. "
        "التطبيق أداة بحثية وليس أداة تشخيص أو قرار طبي."
    )

with st.sidebar:
    st.header("مصدر البيانات")
    mode = st.radio(
        "نوع الإدخال",
        [
            "NinaPro / MATLAB MAT",
            "بيانات EMG خاصة / MATLAB MAT",
            "CSV بإشارات EMG خام",
            "ملف مضغوط ZIP — مجموعة تسجيلات",
            "CSV بخصائص مستخرجة",
            "بيانات اصطناعية للتجربة البرمجية فقط",
        ],
    )
    st.divider()
    st.header("تصميم التجربة")
    test_size = st.slider("نسبة الاختبار النهائي", .10, .35, .20, .05, key="experiment_test_size")
    val_size = st.slider("نسبة التحقق", .10, .35, .20, .05, key="experiment_validation_size")
    seed = int(st.number_input("البذرة العشوائية", 0, 999999, 17, key="experiment_seed"))
    if test_size + val_size >= .70:
        st.error("يجب أن يكون مجموع نسبتي التحقق والاختبار أقل من 70%.")
    st.divider()
    st.header("إعداد النماذج")
    tuning_mode = st.radio(
        "اختيار المعلمات", ["بحث تلقائي باستخدام Validation", "قيم يدوية"],
        key="experiment_tuning_mode",
    )
    manual_k = st.slider("K في KNN", 1, 31, 5)
    manual_sigma = st.slider("σ في PNN", .05, 4.0, .70, .05)
    pnn_prior = st.selectbox("الاحتمال القبلي لـ PNN", ["متساوية", "حسب تكرار الفئة"])

raw_frame = None
feature_frame = None
label_col = None
channels = []
segment_cols = []
split_groups = []
metadata_cols = []
subject_variable = None
dataset_info = {}
preprocessing_info = {
    "sampling_rate_hz": None,
    "bandpass_hz": None,
    "notch_hz": None,
    "window_samples": None,
    "overlap_percent": None,
    "filtering_enabled": False,
}
source_mode = mode
file_token = None
zip_manifest = None
zip_summary = None

if mode in ("NinaPro / MATLAB MAT", "بيانات EMG خاصة / MATLAB MAT"):
    uploads = st.file_uploader(
        "ارفع ملف MAT واحدًا أو عدة ملفات لأشخاص/تسجيلات مختلفة",
        type=["mat"], accept_multiple_files=True, key="mat_upload",
    )
    if uploads:
        file_payloads = [(item.name, item.getvalue()) for item in uploads]
        token_payload = b"".join(name.encode("utf-8") + b"\0" + payload + b"\0" for name, payload in file_payloads)
        upload_token = sha256_bytes(token_payload)
        file_token = upload_token
        try:
            variables = cached_load_mat(file_payloads[0][1])
            paired_file_variables = [(file_payloads[0][0], variables)]
            for filename, payload in file_payloads[1:]:
                paired_file_variables.append((filename, cached_load_mat(payload)))
            paired_layouts = [
                (filename, detect_paired_gesture_channel_matrices(file_variables))
                for filename, file_variables in paired_file_variables
            ]
            paired_flags = [layout is not None for _, layout in paired_layouts]

            if any(paired_flags) and not all(paired_flags):
                raise ValueError(
                    "ملفات MAT المرفوعة تمزج بين بنيتين مختلفتين. "
                    "ارفع ملفات مصفوفات الحركات المزدوجة معًا أو استخدم مجموعة ملفات MAT التقليدية منفصلة."
                )

            if all(paired_flags):
                reference_layout = paired_layouts[0][1]
                frames = []
                subject_ids = []
                summaries = []
                for (filename, file_variables), (_, layout) in zip(
                    paired_file_variables, paired_layouts
                ):
                    if (
                        layout["gesture_codes"] != reference_layout["gesture_codes"]
                        or layout["shape"] != reference_layout["shape"]
                    ):
                        raise ValueError(
                            f"بنية ملف {filename} تختلف عن بقية الملفات: "
                            "يجب أن تتطابق الحركات وأبعاد التكرارات والعينات."
                        )
                    subject_id = filename.rsplit(".", 1)[0]
                    frame_i, paired_channels, file_summary = build_paired_gesture_mat_frame(
                        file_variables,
                        subject_id=subject_id,
                        source_file=filename,
                    )
                    frames.append(frame_i)
                    subject_ids.append(subject_id)
                    summaries.append(file_summary)

                raw_frame = pd.concat(frames, ignore_index=True)
                label_col = "gesture_label"
                channels = ["ch_01", "ch_02"]
                segment_cols = ["subject_id", "recording_id"]
                metadata_cols = [
                    "subject_id", "recording_id", "source_file",
                    "gesture_code", "repetition", "sample_index",
                ]
                split_groups = ["subject_id"]
                subject_variable = "subject_id"
                selected_segment_variables = ["recording_id"]
                preprocessing_info["sampling_rate_hz"] = None
                preprocessing_info["sampling_rate_source_variable"] = (
                    "not present in paired gesture/channel MAT variables"
                )
                preprocessing_info["label_variable"] = "gesture_label"
                preprocessing_info["label_source"] = (
                    "gesture prefix in paired MAT variables (<gesture>_ch1/ch2)"
                )
                file_token = sha256_bytes(token_payload)
                dataset_info = {
                    "name": f"Paired gesture MAT dataset ({len(file_payloads)} files)",
                    "kind": "MAT paired gesture/channel matrices",
                    "files": [name for name, _ in file_payloads],
                    "sha256": file_token,
                    "raw_samples": int(len(raw_frame)),
                    "channels": channels,
                    "subjects": sorted(subject_ids),
                    "classes": sorted(raw_frame[label_col].astype(str).unique().tolist()),
                    "label_source": preprocessing_info["label_source"],
                    "subject_id_source": "filename stem; verify one file per participant",
                    "mat_layout": "each <gesture>_ch1/ch2 matrix is repetitions × samples",
                    "repetitions_per_subject_per_class": int(reference_layout["repetitions_per_gesture"]),
                    "samples_per_repetition": int(reference_layout["samples_per_repetition"]),
                    "recordings": int(sum(item["recordings"] for item in summaries)),
                    "sampling_rate_hz": None,
                    "is_synthetic": False,
                }
                st.success(
                    f"تم التعرف تلقائيًا على بنية مصفوفات الحركات: "
                    f"{len(file_payloads)} ملفات، {len(subject_ids)} معرفات مستمدة من أسماء الملفات، "
                    f"{len(reference_layout['gesture_codes'])} حركات، "
                    f"{reference_layout['repetitions_per_gesture']} تكرارًا لكل حركة في كل ملف، "
                    f"{reference_layout['samples_per_repetition']:,} عينة لكل تكرار، وقناتان."
                )
                st.info(
                    "استُخرجت فئة الحركة من بادئة اسم المتغير (مثل cyl_ch1/cyl_ch2)، "
                    "وجُمعت القناتان في كل تسجيل مستقل. لم يُستنتج تردد أخذ العينات؛ "
                    "لن تُطبق المرشحات الزمنية حتى تُدخل التردد الموثق."
                )
                st.caption(
                    "تنبيه: استُخدم اسم الملف معرفًا مؤقتًا للمشارك. يجب التأكد أن كل ملف يمثل شخصًا مختلفًا. "
                    "لم تُستخدم كلمات female/male كمدخلات للنموذج."
                )
                st.caption(
                    f"إجمالي صفوف العينات المجمعة: {len(raw_frame):,}؛ "
                    f"التسجيلات المستقلة: {dataset_info['recordings']:,}."
                )
            else:
                signal_candidates = []
                for name, value in variables.items():
                    try:
                        oriented = orient_signal_matrix(value)
                        if oriented.shape[1] >= 1 and oriented.shape[0] >= 2:
                            signal_candidates.append(name)
                    except (ValueError, TypeError):
                        continue

                if not signal_candidates:
                    st.error("لم أجد مصفوفة إشارة رقمية ثنائية الأبعاد في ملف MAT الأول.")
                else:
                    preferred_signals = [x for x in signal_candidates if x.split(".")[-1].lower() in {"emg", "cyl_ch1"}]
                    signal_default = preferred_signals[0] if preferred_signals else signal_candidates[0]
                    signal_name = st.selectbox(
                        "متغير مصفوفة الإشارة", signal_candidates,
                        index=signal_candidates.index(signal_default),
                        key=f"mat_signal_{upload_token[:12]}",
                    )
                    signal = orient_signal_matrix(variables[signal_name])
                    n_samples, n_channels = signal.shape
                    vector_candidates = aligned_vector_variables(variables, n_samples)

                    preferred_label_names = {
                        "restimulus", "stimulus", "gesture", "gesture_label", "gesturelabel",
                        "label", "labels", "class", "class_label", "classlabel", "target",
                        "targets", "movement", "movement_label", "activity", "activity_label",
                        "gesture_id", "class_id", "movement_id", "activity_id",
                    }
                    label_defaults = [
                        name for name in vector_candidates
                        if name.split(".")[-1].strip("_").lower() in preferred_label_names
                    ]
                    label_defaults.sort(
                        key=lambda name: (
                            0 if name.split(".")[-1].lower() == "restimulus" else
                            1 if name.split(".")[-1].lower() == "stimulus" else 2
                        )
                    )

                    label_options = ["اكتشاف تلقائي لكل تسجيل"]
                    if vector_candidates:
                        label_options.append("اختيار متغير فئة داخل MAT")
                    label_options.append("تعيين يدوي لكل تسجيل")
                    label_source = st.radio(
                        "طريقة تعيين فئة الحركة",
                        label_options,
                        index=0,
                        horizontal=True,
                        key=f"mat_label_source_{upload_token[:12]}",
                    )

                    label_name = None
                    if label_source == "اختيار متغير فئة داخل MAT":
                        label_name = st.selectbox(
                            "متغير تسمية الحركة (Gesture label)",
                            label_defaults or vector_candidates,
                            index=0,
                            key=f"mat_label_{upload_token[:12]}",
                            help=(
                                "اختر متجهًا يحتوي تسمية الحركة لكل عينة، مثل restimulus أو stimulus. "
                                "لا تختَر repetition أو رقم التسجيل بوصفه فئة حركة."
                            ),
                        )
                        label_col = label_name
                        preprocessing_info["label_variable"] = label_col
                        preprocessing_info["label_source"] = "MAT sample-aligned variable (user selected)"
                    elif label_source == "اكتشاف تلقائي لكل تسجيل":
                        if label_defaults:
                            label_name = label_defaults[0]
                            label_col = label_name
                            preprocessing_info["label_variable"] = label_col
                            preprocessing_info["label_source"] = "MAT sample-aligned label (auto-detected)"
                            st.success(
                                f"تم التعرف تلقائيًا على متجه الفئة «{label_name}»؛ "
                                "سيستخدم المختبر التسمية الموجودة لكل عينة."
                            )
                        else:
                            label_col = "gesture_label"
                            preprocessing_info["label_variable"] = label_col
                            preprocessing_info["label_source"] = "automatic file-level gesture inference"
                            st.info(
                                "سيحاول المختبر اكتشاف الحركة من اسم الملف، أو من متغير فئة مفرد داخل MAT، "
                                "أو من اسم متغير الإشارة مثل cyl_ch1. يمكنك مراجعة النتائج وتعديلها قبل الاستيراد."
                            )
                            if not vector_candidates:
                                inventory_rows = []
                                for variable_name, variable_value in variables.items():
                                    array = np.asarray(variable_value)
                                    inventory_rows.append({
                                        "المتغير": variable_name,
                                        "الشكل": " × ".join(str(dim) for dim in array.shape) or "قيمة مفردة",
                                        "الأبعاد": int(array.ndim),
                                        "عدد العناصر": int(array.size),
                                        "النوع": str(array.dtype),
                                    })
                                with st.expander("فحص بنية متغيرات ملف MAT", expanded=False):
                                    st.dataframe(
                                        pd.DataFrame(inventory_rows),
                                        use_container_width=True,
                                        hide_index=True,
                                    )
                    else:
                        label_col = "gesture_label"
                        preprocessing_info["label_variable"] = label_col
                        preprocessing_info["label_source"] = "manual file-level class label"
                        st.warning(
                            "أدخل فئة كل تسجيل يدويًا. استخدم ذلك فقط إذا كان كل ملف يحتوي حركة واحدة طوال التسجيل؛ "
                            "أما الملفات متعددة الحركات فتحتاج متجه فئة لكل عينة."
                        )

                    group_candidates = [name for name in vector_candidates if name != label_name]
                    suggested_groups = [
                        name for name in group_candidates
                        if any(key in name.lower() for key in [
                            "repetition", "rerepetition", "trial", "record",
                            "session", "subject", "subj", "participant", "person",
                        ])
                    ]
                    label_leaf = label_name.split(".")[-1].lower() if label_name else ""
                    preferred_repeat = (
                        "rerepetition" if "restimulus" in label_leaf
                        else "repetition" if "stimulus" in label_leaf
                        else None
                    )
                    if preferred_repeat:
                        suggested_groups.sort(
                            key=lambda name: (
                                0 if name.split(".")[-1].lower() == preferred_repeat else
                                1 if "repetition" in name.split(".")[-1].lower() else 2
                            )
                        )
                    selected_segment_variables = st.multiselect(
                        "متغيرات حدود المقاطع/التسجيلات داخل الملف",
                        group_candidates,
                        default=suggested_groups[:1],
                        key=f"mat_segments_{upload_token[:12]}",
                        help="مثل rerepetition مع restimulus أو repetition مع stimulus. حد الملف يضاف تلقائيًا.",
                    )

                    manual_labels = {}
                    labels_complete = True
                    if label_name is None:
                        proposed_labels = []
                        for file_index, (filename, payload) in enumerate(file_payloads):
                            file_variables = cached_load_mat(payload)
                            if label_source == "اكتشاف تلقائي لكل تسجيل":
                                inferred_label, inference_source = infer_recording_gesture(
                                    filename, signal_name, file_variables
                                )
                            else:
                                inferred_label, inference_source = None, "إدخال يدوي"
                            proposed_labels.append({
                                "رقم التسجيل": file_index + 1,
                                "اسم الملف": filename,
                                "فئة الحركة": inferred_label or "",
                                "مصدر الاكتشاف": inference_source,
                            })

                        st.markdown("**تعيين فئة الحركة لكل تسجيل**")
                        if label_source == "اكتشاف تلقائي لكل تسجيل":
                            auto_count = sum(bool(row["فئة الحركة"]) for row in proposed_labels)
                            st.caption(
                                f"اكتُشفت فئة تلقائيًا في {auto_count} من أصل {len(proposed_labels)} تسجيلات. "
                                "الخانة قابلة للتعديل للتصحيح، ويمكنك استكمال التسجيلات غير المحددة."
                            )
                        mapping_df = st.data_editor(
                            pd.DataFrame(proposed_labels),
                            hide_index=True,
                            use_container_width=True,
                            disabled=["رقم التسجيل", "اسم الملف", "مصدر الاكتشاف"],
                            key=f"mat_gesture_mapping_{upload_token[:12]}_{signal_name}",
                            num_rows="fixed",
                            column_config={
                                "فئة الحركة": st.column_config.TextColumn(
                                    "فئة الحركة",
                                    help="تُملأ تلقائيًا عند وجود دليل واضح؛ راجعها وعدّلها إذا لزم الأمر.",
                                )
                            },
                        )
                        manual_labels = {
                            int(row["رقم التسجيل"]) - 1: (str(row["فئة الحركة"]).strip() if pd.notna(row["فئة الحركة"]) else "")
                            for _, row in mapping_df.iterrows()
                        }
                        labels_complete = (
                            len(manual_labels) == len(file_payloads)
                            and all(manual_labels.get(index, "") for index in range(len(file_payloads)))
                        )
                        if not labels_complete:
                            unresolved = [
                                file_payloads[index][0]
                                for index in range(len(file_payloads))
                                if not manual_labels.get(index, "")
                            ]
                            st.warning(
                                "تعذر اكتشاف فئة بعض التسجيلات تلقائيًا. أكمل الخانات الفارغة فقط: "
                                + "، ".join(unresolved)
                            )
                        elif label_source == "اكتشاف تلقائي لكل تسجيل":
                            st.success("تم تعيين فئات الحركة تلقائيًا لجميع التسجيلات. راجع الجدول قبل المتابعة.")
                        if labels_complete:
                            file_token = sha256_bytes(
                                token_payload + b"\0recording-labels\0" +
                                json.dumps(manual_labels, ensure_ascii=False, sort_keys=True).encode("utf-8")
                            )
                            if len(set(manual_labels.values())) < 2:
                                st.warning(
                                    "جميع التسجيلات تحمل الفئة نفسها. يمكن فحص الإشارة واستخراج خصائصها، "
                                    "لكن تدريب KNN وPNN يتطلب فئتين حقيقيتين على الأقل."
                                )

                    subject_candidates = [
                        name for name, value in variables.items()
                        if name.split(".")[-1].strip("_").lower()
                        in {"subject", "subj", "subjectid", "subject_id", "participant", "participant_id"}
                        and np.asarray(value).size == 1
                    ]
                    filename_subjects_available = all(
                        re.match(r"(?i)^s(\d+)[_-]", filename) is not None
                        for filename, _ in file_payloads
                    )
                    subject_options = ["— لا يوجد —", *subject_candidates]
                    if filename_subjects_available:
                        subject_options.append("من اسم ملف NinaPro (S<رقم>_...)")
                    subject_variable = st.selectbox(
                        "متغير رقم الشخص (إن وجد)",
                        subject_options,
                        index=1 if subject_candidates else (
                            len(subject_options) - 1 if filename_subjects_available else 0
                        ),
                        key=f"mat_subject_{upload_token[:12]}",
                    )
                    if subject_variable == "من اسم ملف NinaPro (S<رقم>_...)":
                        subject_variable = "__filename_subject__"
                    elif subject_variable == "— لا يوجد —":
                        subject_variable = None

                    channel_indices = st.multiselect(
                        "قنوات sEMG المستخدمة", list(range(n_channels)),
                        default=list(range(n_channels)),
                        format_func=lambda value: f"Channel {value + 1}",
                        key=f"mat_channels_{upload_token[:12]}",
                    )

                    if channel_indices and (label_name is not None or labels_complete):
                        frames = []
                        subjects = []
                        frequencies = []
                        for file_index, (filename, payload) in enumerate(file_payloads):
                            file_variables = cached_load_mat(payload)
                            if signal_name not in file_variables:
                                available = ", ".join(file_variables.keys()) or "لا توجد متغيرات رقمية"
                                raise ValueError(
                                    f"الملف {filename} لا يحتوي متغير الإشارة {signal_name}. "
                                    f"المتغيرات المقروءة: {available}"
                                )
                            if label_name:
                                if label_name not in file_variables:
                                    raise ValueError(
                                        f"الملف {filename} لا يحتوي متغير الفئة {label_name}."
                                    )
                                frame_i, channel_names_i = build_emg_frame(
                                    file_variables, signal_name, label_name,
                                    selected_segment_variables, channel_indices,
                                )
                            else:
                                frame_i, channel_names_i = build_emg_frame_with_file_label(
                                    file_variables, signal_name, manual_labels[file_index],
                                    selected_segment_variables, channel_indices,
                                    label_column="gesture_label",
                                )

                            expected_channels = [f"ch_{index + 1:02d}" for index in channel_indices]
                            if channel_names_i != expected_channels:
                                raise ValueError(f"شكل القنوات غير متطابق في الملف {filename}.")
                            frame_i["source_file"] = filename

                            if subject_variable:
                                if subject_variable == "__filename_subject__":
                                    match = re.match(r"(?i)^s(\d+)[_-]", filename)
                                    if not match:
                                        raise ValueError(f"تعذر استخراج رقم الشخص من اسم الملف {filename}.")
                                    subject_id = match.group(1)
                                else:
                                    if (
                                        subject_variable not in file_variables
                                        or np.asarray(file_variables[subject_variable]).size != 1
                                    ):
                                        raise ValueError(
                                            f"متغير الشخص {subject_variable} غير موجود/غير مفرد في {filename}."
                                        )
                                    subject_id = str(
                                        np.asarray(file_variables[subject_variable]).squeeze().item()
                                    )
                                frame_i["subject_id"] = subject_id
                                subjects.append(subject_id)

                            _, freq_value = scalar_mat_value(
                                file_variables,
                                {"frequency", "sampling_frequency", "samplingrate", "sampling_rate", "fs"},
                            )
                            if freq_value is not None:
                                try:
                                    frequencies.append(float(freq_value))
                                except ValueError:
                                    pass
                            frames.append(frame_i)

                        raw_frame = pd.concat(frames, ignore_index=True)
                        channels = [f"ch_{index + 1:02d}" for index in channel_indices]
                        segment_cols = [*selected_segment_variables, "source_file"]
                        split_options = list(segment_cols)
                        metadata_cols = list(segment_cols)
                        if subject_variable:
                            segment_cols = list(dict.fromkeys(["subject_id", *segment_cols]))
                            split_options.insert(0, "subject_id")
                            metadata_cols = list(dict.fromkeys([*metadata_cols, "subject_id"]))

                        unique_subjects = set(subjects)
                        default_split = []
                        if subject_variable and len(unique_subjects) >= 3:
                            default_split = ["subject_id"]
                        else:
                            for candidate in selected_segment_variables:
                                if "repetition" in candidate.lower() or "trial" in candidate.lower():
                                    if raw_frame[candidate].nunique() >= 3:
                                        default_split = [candidate]
                                        break
                            if not default_split and raw_frame["source_file"].nunique() >= 3:
                                default_split = ["source_file"]

                        split_groups = st.multiselect(
                            "مجموعات الفصل المستقل Train / Validation / Test",
                            split_options,
                            default=default_split,
                            key=f"mat_split_{upload_token[:12]}",
                            help=(
                                "عند اختيار subject_id يُعزل الشخص كاملًا. لاختبار التكرارات داخل شخص واحد "
                                "اختر repetition/rerepetition فقط ولا تحدد subject_id."
                            ),
                        )

                        if frequencies and len(set(frequencies)) == 1 and len(frequencies) == len(file_payloads):
                            preprocessing_info["sampling_rate_hz"] = frequencies[0]
                            preprocessing_info["sampling_rate_source_variable"] = (
                                "Frequency (consistent across MAT files)"
                            )
                        elif frequencies:
                            preprocessing_info["sampling_rate_hz"] = None
                            preprocessing_info["sampling_rate_source_variable"] = (
                                "inconsistent or missing across MAT files"
                            )
                            st.warning(
                                "تردد أخذ العينات غير متطابق أو غير متوفر في جميع الملفات؛ "
                                "تحقق منه قبل الترشيح."
                            )

                        dataset_info = {
                            "name": f"{len(file_payloads)} MAT file(s): "
                                    + ", ".join(name for name, _ in file_payloads[:5]),
                            "kind": "NinaPro MAT" if mode.startswith("NinaPro") else "Custom MATLAB MAT",
                            "files": [name for name, _ in file_payloads],
                            "sha256": file_token,
                            "raw_samples": int(len(raw_frame)),
                            "channels": channels,
                            "subjects": sorted(unique_subjects),
                            "classes": sorted(raw_frame[label_col].astype(str).unique().tolist()),
                            "label_source": preprocessing_info["label_source"],
                            "is_synthetic": False,
                        }
                        st.success(
                            f"تمت قراءة {len(file_payloads)} ملف/ملفات: "
                            f"{len(raw_frame):,} عينة × {len(channel_indices)} قناة."
                        )
        except Exception as exc:
            raw_frame = None
            st.error(f"تعذر فتح ملفات MAT: {exc}")
elif mode == "CSV بإشارات EMG خام":
    upload = st.file_uploader("ارفع CSV: صف لكل عينة زمنية وعمود لكل قناة", type=["csv"], key="raw_csv")
    if upload is not None:
        file_bytes = upload.getvalue()
        file_token = sha256_bytes(file_bytes)
        try:
            raw = pd.read_csv(upload)
            if raw.empty:
                raise ValueError("ملف CSV لا يحتوي صفوفًا.")
            time_columns = [
                name for name in raw.columns
                if str(name).strip().lower() in {"time (ms)", "time_ms", "time (milliseconds)"}
            ]
            if time_columns:
                time_values = pd.to_numeric(raw[time_columns[0]], errors="coerce").dropna().to_numpy(float)
                positive_steps = np.diff(time_values)
                positive_steps = positive_steps[positive_steps > 0]
                if len(positive_steps):
                    step_ms = float(np.median(positive_steps))
                    if step_ms > 0 and np.allclose(positive_steps, step_ms, rtol=1e-3, atol=1e-9):
                        preprocessing_info["sampling_rate_hz"] = 1000.0 / step_ms
                        preprocessing_info["sampling_rate_source_variable"] = (
                            f"derived from {time_columns[0]} median positive interval ({step_ms:g} ms)"
                        )
            label_col = st.selectbox("عمود تسمية الحركة", raw.columns.tolist(), key="csv_raw_label")
            identifiers = [c for c in raw.columns if c != label_col]
            candidates = raw.select_dtypes(include=np.number).columns.tolist()
            likely_ids = [c for c in identifiers if any(k in c.lower() for k in ["subject", "participant", "person", "record", "session", "trial", "rep", "sample", "time", "index"])]
            channel_candidates = [c for c in candidates if c != label_col]
            suggested_channels = [c for c in channel_candidates if c not in likely_ids]
            channels = st.multiselect(
                "قنوات EMG الرقمية",
                channel_candidates,
                default=suggested_channels,
            )
            segment_cols = st.multiselect(
                "أعمدة حدود المقاطع/التسجيلات",
                identifiers,
                default=[c for c in identifiers if any(k in c.lower() for k in ["subject", "record", "session", "trial", "rep"])],
            )
            metadata_cols = list(segment_cols)
            split_groups = st.multiselect(
                "مجموعات الفصل المستقل",
                segment_cols,
                default=[c for c in segment_cols if any(k in c.lower() for k in ["subject", "participant", "person"])][:1],
            )
            if channels:
                raw_frame = raw.copy()
                raw_frame[label_col] = raw_frame[label_col].astype("string").str.strip()
                dataset_info = {
                    "name": upload.name,
                    "kind": "Custom raw EMG CSV",
                    "sha256": file_token,
                    "raw_samples": int(len(raw_frame)),
                    "channels": channels,
                    "sampling_rate_hz": preprocessing_info.get("sampling_rate_hz"),
                    "sampling_rate_source": preprocessing_info.get("sampling_rate_source_variable"),
                    "is_synthetic": False,
                }
        except Exception as exc:
            st.error(f"تعذر قراءة CSV: {exc}")

elif mode == "ملف مضغوط ZIP — مجموعة تسجيلات":
    st.subheader("استيراد مجموعة بيانات مضغوطة")
    st.write(
        "ارفع أرشيف ZIP يحتوي ملفات MAT أو CSV للتسجيلات. سيقرأ المختبر الملفات مباشرة من الأرشيف "
        "دون استخراجها إلى مجلد عام، ويفحص الأسماء والبنية والحجم والتوافق قبل جمعها."
    )
    st.caption(
        "تسمية الملفات مثل P1_G1_Resting_R01.csv تساعد على استنتاج الشخص والإيماءة والتسجيل. "
        "لن يُنشئ المختبر فئة أو هوية غير موجودة في الملف أو اسم التسجيل."
    )
    zip_upload = st.file_uploader(
        "ملف مجموعة البيانات المضغوط (.zip)",
        type=["zip"],
        accept_multiple_files=False,
        key="dataset_zip_upload",
    )
    if zip_upload is not None:
        zip_bytes = zip_upload.getvalue()
        file_token = sha256_bytes(zip_bytes)
        try:
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
                members = [info for info in archive.infolist() if not info.is_dir() and info.filename.lower().endswith((".mat", ".csv"))]
                if len(members) > 500:
                    raise ValueError("الأرشيف يحتوي أكثر من 500 ملف بيانات؛ قسّمه إلى مجموعات أصغر.")
                if sum(info.file_size for info in members) > 300_000_000:
                    raise ValueError("الحجم غير المضغوط للأرشيف يتجاوز حد الذاكرة الآمن (300 MB). قسّم التسجيلات إلى أرشيفات أصغر.")
                if any(info.file_size > 200_000_000 for info in members):
                    raise ValueError("يوجد ملف داخل الأرشيف يتجاوز حد 200 MB.")
                if any(info.compress_size and info.file_size / info.compress_size > 1000 for info in members):
                    raise ValueError("رُفض الأرشيف بسبب نسبة ضغط غير آمنة لأحد الملفات.")
                mat_members = [info for info in members if info.filename.lower().endswith(".mat")]
                csv_members = [info for info in members if info.filename.lower().endswith(".csv")]
                if mat_members and csv_members:
                    raise ValueError("الأرشيف يمزج ملفات MAT وCSV. افصل النوعين في أرشيفين لتجنب إسقاط سجلات بصمت.")
                loaded = [(info.filename, cached_load_mat(archive.read(info))) for info in mat_members] if mat_members else []

            if mat_members:
                paired_layouts = [(filename, detect_paired_gesture_channel_matrices(variables)) for filename, variables in loaded]
                paired_flags = [layout is not None for _, layout in paired_layouts]
                frames = []
                if any(paired_flags) and not all(paired_flags):
                    raise ValueError("الأرشيف يمزج بين بنيتي MAT مختلفتين؛ افصل مجموعات المصفوفات المزدوجة وملفات MAT التقليدية.")
                source_rows = []
                if all(paired_flags):
                    explicit_subject = True
                    estimated_rows = sum(
                        len(layout["gesture_codes"]) * layout["repetitions_per_gesture"] * layout["samples_per_repetition"]
                        for _, layout in paired_layouts
                    )
                    if estimated_rows > 500_000:
                        raise ValueError(
                            f"الأرشيف يحتوي نحو {estimated_rows:,} عينة خام، وهو أكبر من الحد الآمن للاستيراد في الخطة الحالية (500,000). "
                            "قسّم التسجيلات إلى مجموعات أصغر؛ لم يبدأ التحليل."
                        )
                    reference = paired_layouts[0][1]
                    for (filename, variables), (_, layout) in zip(loaded, paired_layouts):
                        if layout["gesture_codes"] != reference["gesture_codes"]:
                            raise ValueError(f"مجموعة الحركات في ملف {filename} تختلف عن بقية ملفات MAT داخل الأرشيف.")
                        stem = filename.rsplit("/", 1)[-1].rsplit(".", 1)[0]
                        match = re.search(r"(?:^|[_-])(?:p|s|subject|participant)(\d+)(?:[_-]|$)", stem, re.I)
                        if not match:
                            explicit_subject = False
                        parsed_subject = f"S{match.group(1)}" if match else stem
                        frame_i, _, _ = build_paired_gesture_mat_frame(variables, subject_id=parsed_subject, source_file=filename)
                        frame_i["subject_id"] = parsed_subject if match else pd.NA
                        frames.append(frame_i)
                    raw = pd.concat(frames, ignore_index=True)
                    label_col = "gesture_label"
                    channels = ["ch_01", "ch_02"]
                    subject_ids = sorted(raw["subject_id"].dropna().astype(str).unique().tolist())
                    subject_variable = "subject_id" if explicit_subject else None
                    classes = sorted(raw[label_col].astype(str).unique().tolist())
                    recordings = int(raw["recording_id"].nunique())
                    layout_note = "paired gesture/channel matrices"
                    source_rows = [{"file": name, "format": "MAT", "status": "loaded"} for name, _ in loaded]
                else:
                    expected_channels = None
                    explicit_subject = True
                    estimated_rows = 0
                    for index, (filename, variables) in enumerate(loaded):
                        signal_candidates = []
                        for name, value in variables.items():
                            try:
                                matrix = orient_signal_matrix(value)
                                if matrix.shape[0] >= 2:
                                    signal_candidates.append(name)
                            except (ValueError, TypeError):
                                continue
                        if not signal_candidates:
                            raise ValueError(f"لم توجد مصفوفة إشارة رقمية صالحة في {filename}.")
                        preferred_signal = next((name for name in signal_candidates if name.split(".")[-1].lower() == "emg"), signal_candidates[0])
                        signal_name = st.selectbox(f"متغير الإشارة — {filename}", signal_candidates, index=signal_candidates.index(preferred_signal), key=f"zip_mat_signal_{file_token[:10]}_{index}")
                        signal = orient_signal_matrix(variables[signal_name])
                        estimated_rows += int(signal.shape[0])
                        if estimated_rows > 500_000:
                            raise ValueError(
                                f"ملفات MAT تتجاوز حد الاستيراد الآمن البالغ 500,000 عينة ({estimated_rows:,} عينة حتى الآن). "
                                "قسّم التسجيلات إلى مجموعات أصغر؛ لم يبدأ التحليل."
                            )
                        vectors = aligned_vector_variables(variables, signal.shape[0])
                        preferred_labels = [name for name in vectors if name.split(".")[-1].strip("_").lower() in {"restimulus", "stimulus", "gesture", "gesture_label", "label", "labels", "class", "target", "movement"}]
                        if not vectors:
                            raise ValueError(f"لم يوجد متجه فئة بمحاذاة العينات في {filename}.")
                        label_default = preferred_labels[0] if preferred_labels else vectors[0]
                        label_name = st.selectbox(f"متغير فئة الحركة — {filename}", vectors, index=vectors.index(label_default), key=f"zip_mat_label_{file_token[:10]}_{index}")
                        frame_i, channel_names = build_emg_frame(variables, signal_name, label_name)
                        if expected_channels is None:
                            expected_channels = len(channel_names)
                        elif len(channel_names) != expected_channels:
                            raise ValueError("عدد قنوات الإشارة غير متطابق بين ملفات MAT داخل الأرشيف.")
                        frame_i = frame_i.rename(columns={label_name: "gesture_label"})
                        stem = filename.rsplit("/", 1)[-1].rsplit(".", 1)[0]
                        match = re.search(r"(?:^|[_-])(?:p|s|subject|participant)(\d+)(?:[_-]|$)", stem, re.I)
                        if not match:
                            explicit_subject = False
                        frame_i["source_file"] = filename
                        frame_i["recording_id"] = filename
                        frame_i["subject_id"] = f"S{match.group(1)}" if match else pd.NA
                        frames.append(frame_i)
                        source_rows.append({"file": filename, "rows": int(len(frame_i)), "signal_variable": signal_name, "label_variable": label_name, "channels": len(channel_names), "subject_id": frame_i["subject_id"].iloc[0]})
                    raw = pd.concat(frames, ignore_index=True)
                    label_col = "gesture_label"
                    channels = [f"ch_{i + 1:02d}" for i in range(expected_channels or 0)]
                    subject_variable = "subject_id" if explicit_subject else None
                    classes = sorted(raw[label_col].dropna().astype(str).unique().tolist())
                    subject_ids = sorted(raw["subject_id"].dropna().astype(str).unique().tolist())
                    recordings = int(raw["recording_id"].nunique())
                    layout_note = "sample-aligned signal and label variables"
                raw_frame = raw.copy()
                raw_frame[label_col] = raw_frame[label_col].astype("string").str.strip()
                segment_cols = ["source_file", "recording_id"]
                metadata_cols = ["source_file", "recording_id", "sample_index"]
                if subject_variable:
                    segment_cols.insert(0, "subject_id")
                    metadata_cols.insert(0, "subject_id")
                split_groups = ["subject_id"] if subject_variable and len(subject_ids) >= 3 else ["source_file"]
                zip_manifest = pd.DataFrame(source_rows)
                zip_summary = {"data_files_loaded": len(loaded), "combined_rows": int(len(raw_frame)), "unique_subjects": subject_ids, "unique_gestures": classes, "recordings": recordings}
                dataset_info = {"name": zip_upload.name, "kind": "ZIP collection of MATLAB MAT recordings", "archive_files": [name for name, _ in loaded], "archive_summary": zip_summary, "sha256": file_token, "raw_samples": int(len(raw_frame)), "channels": channels, "subjects": subject_ids, "classes": classes, "recordings": recordings, "sampling_rate_hz": None, "sampling_rate_source": "not inferred from MAT archive", "is_synthetic": False}
                preprocessing_info["sampling_rate_source_variable"] = "not recorded or verified; no filtering enabled"
                st.markdown("#### تقرير محتويات الأرشيف")
                z1, z2, z3, z4 = st.columns(4)
                z1.metric("ملفات MAT", f"{len(loaded):,}")
                z2.metric("العينات", f"{len(raw_frame):,}")
                z3.metric("الأشخاص", f"{len(subject_ids):,}" if subject_ids else "غير محدد")
                z4.metric("الإيماءات", f"{len(classes):,}")
                st.dataframe(zip_manifest, use_container_width=True, hide_index=True)
                st.info(f"تمت قراءة الأرشيف ببنية {layout_note}. لم يُستنتج تردد أخذ العينات؛ لن تُطبق المرشحات الزمنية دون تردد موثق. عُرضت معرفات الأشخاص فقط عند وجود نمط صريح في الاسم.")
                st.success(f"تمت قراءة {len(loaded):,} ملف MAT وتجميع {len(raw_frame):,} عينة.")
            else:
                raw, zip_manifest, zip_summary = load_zip_csv_dataset(zip_bytes)
                if raw.empty:
                    raise ValueError("لم تُنتج ملفات CSV عينات قابلة للتحليل.")
                raw = raw.copy()

                time_columns = [
                    name for name in raw.columns
                    if str(name).strip().lower() in {"time (ms)", "time_ms", "time (milliseconds)"}
                ]
                if time_columns:
                    time_values = pd.to_numeric(raw[time_columns[0]], errors="coerce").dropna().to_numpy(float)
                    positive_steps = np.diff(time_values)
                    positive_steps = positive_steps[positive_steps > 0]
                    if len(positive_steps):
                        step_ms = float(np.median(positive_steps))
                        if step_ms > 0 and np.allclose(positive_steps, step_ms, rtol=1e-3, atol=1e-9):
                            preprocessing_info["sampling_rate_hz"] = 1000.0 / step_ms
                            preprocessing_info["sampling_rate_source_variable"] = (
                                f"derived from {time_columns[0]} median positive interval ({step_ms:g} ms)"
                            )

                label_candidates = raw.columns.tolist()
                preferred_label = (
                    label_candidates.index("gesture_label")
                    if "gesture_label" in label_candidates else 0
                )
                label_col = st.selectbox(
                    "عمود تسمية الإيماءة",
                    label_candidates,
                    index=preferred_label,
                    key="zip_label_col",
                    help="استخدم العمود الموجود داخل CSV أو التسمية المستنتجة من اسم الملف عند توفرها.",
                )
                identifiers = [c for c in raw.columns if c != label_col]
                candidates = raw.select_dtypes(include=np.number).columns.tolist()
                likely_ids = [
                    c for c in identifiers
                    if any(k in c.lower() for k in [
                        "subject", "participant", "person", "record", "session",
                        "trial", "rep", "sample", "time", "index", "gesture",
                        "source_file", "archive_member",
                    ])
                ]
                channel_candidates = [c for c in candidates if c != label_col]
                suggested_channels = [c for c in channel_candidates if c not in likely_ids]
                channels = st.multiselect(
                    "قنوات EMG الرقمية",
                    channel_candidates,
                    default=suggested_channels,
                    key="zip_channels",
                )
                segment_candidates = [
                    c for c in identifiers
                    if any(k in c.lower() for k in [
                        "subject", "participant", "person", "record", "session",
                        "trial", "rep", "source_file", "archive_member",
                    ])
                ]
                segment_defaults = [
                    c for c in ("subject_id", "recording_id", "source_file")
                    if c in segment_candidates
                ]
                segment_cols = st.multiselect(
                    "أعمدة حدود التسجيلات",
                    identifiers,
                    default=segment_defaults,
                    key="zip_segment_cols",
                    help="هذه الأعمدة تمنع دمج النوافذ بين الأشخاص والتسجيلات المنفصلة.",
                )
                metadata_cols = list(segment_cols)
                split_defaults = []
                if "subject_id" in segment_cols and raw["subject_id"].nunique() >= 3:
                    split_defaults = ["subject_id"]
                elif "source_file" in segment_cols and raw["source_file"].nunique() >= 3:
                    split_defaults = ["source_file"]
                elif "recording_id" in segment_cols and raw["recording_id"].nunique() >= 3:
                    split_defaults = ["recording_id"]
                split_groups = st.multiselect(
                    "مجموعات الفصل المستقل",
                    segment_cols,
                    default=split_defaults,
                    key="zip_split_groups",
                )

                st.markdown("#### تقرير محتويات الأرشيف")
                z1, z2, z3, z4 = st.columns(4)
                z1.metric("ملفات CSV", f"{zip_summary['csv_files_loaded']:,}")
                z2.metric("العينات", f"{zip_summary['combined_rows']:,}")
                z3.metric("الأشخاص", f"{len(zip_summary['unique_subjects']):,}" if zip_summary["unique_subjects"] else "غير محدد")
                z4.metric("الإيماءات", f"{len(zip_summary['unique_gestures']):,}" if zip_summary["unique_gestures"] else "غير محدد")
                st.dataframe(zip_manifest, use_container_width=True, hide_index=True)
                if zip_summary["schema_mismatches"]:
                    st.warning(
                        "بعض الملفات تختلف في أعمدتها. تم جمع الأعمدة المتاحة دون إسقاطها، "
                        "لكن راجع جدول المحتويات والقيم المفقودة قبل المتابعة."
                    )
                if zip_summary["skipped_files"]:
                    st.caption(
                        "عناصر غير CSV لم تُحمّل: "
                        + "، ".join(zip_summary["skipped_files"][:10])
                    )
                if zip_summary["numeric_conversion_invalid"]:
                    st.warning(
                        "عُثر على نصوص في أعمدة يفترض أن تكون رقمية وحُوّلت إلى قيم مفقودة قابلة للمراجعة: "
                        + str(zip_summary["numeric_conversion_invalid"])
                    )
                if not zip_summary["unique_subjects"]:
                    st.warning("لم يمكن استنتاج subject_id من الأعمدة أو أسماء الملفات. أضف معرّف الشخص أو راجعه يدويًا.")
                if not zip_summary["unique_gestures"]:
                    st.warning("لم يمكن استنتاج gesture_label من الأعمدة أو أسماء الملفات. اختر عمود الفئة الصحيح أو أصلح تسمية الملفات.")
                if channels:
                    raw_frame = raw.copy()
                    raw_frame[label_col] = raw_frame[label_col].astype("string").str.strip()
                    dataset_info = {
                        "name": zip_upload.name,
                        "kind": "ZIP collection of raw CSV recordings",
                        "archive_files": zip_manifest["file"].tolist(),
                        "archive_summary": zip_summary,
                        "sha256": file_token,
                        "raw_samples": int(len(raw_frame)),
                        "channels": channels,
                        "sampling_rate_hz": preprocessing_info.get("sampling_rate_hz"),
                        "sampling_rate_source": preprocessing_info.get("sampling_rate_source_variable"),
                        "subjects": zip_summary["unique_subjects"],
                        "classes": zip_summary["unique_gestures"],
                        "is_synthetic": False,
                    }
                    st.success(
                        f"تمت قراءة {zip_summary['csv_files_loaded']:,} ملف CSV "
                        f"وتجميع {len(raw_frame):,} عينة في ذاكرة المختبر."
                    )
        except Exception as exc:
            raw_frame = None
            st.error(f"تعذر قراءة أرشيف ZIP: {exc}")

elif mode == "CSV بخصائص مستخرجة":
    upload = st.file_uploader("ارفع CSV: صف لكل نافذة وخصائص رقمية مع عمود الفئة", type=["csv"], key="features_csv")
    if upload is not None:
        file_bytes = upload.getvalue()
        file_token = sha256_bytes(file_bytes)
        try:
            feature_frame = pd.read_csv(upload)
            if feature_frame.empty:
                raise ValueError("ملف CSV لا يحتوي صفوفًا.")
            label_col = st.selectbox("عمود الفئة/الإيماءة", feature_frame.columns.tolist(), key="csv_feature_label")
            metadata_cols = [
                c for c in feature_frame.columns
                if c != label_col and (
                    not pd.api.types.is_numeric_dtype(feature_frame[c])
                    or any(k in c.lower() for k in ["subject", "participant", "person", "record", "session", "trial", "rep", "index", "window"])
                )
            ]
            split_groups = [c for c in metadata_cols if any(k in c.lower() for k in ["subject", "participant", "person", "record", "session", "trial", "rep"])]
            dataset_info = {
                "name": upload.name,
                "kind": "Feature CSV",
                "sha256": file_token,
                "raw_samples": None,
                "channels": [],
                "is_synthetic": False,
                "feature_rows": int(len(feature_frame)),
                "classes": sorted(feature_frame[label_col].astype(str).unique().tolist()),
            }
            preprocessing_info["features_source"] = "features supplied in CSV; preprocessing not reconstructed"
        except Exception as exc:
            st.error(f"تعذر قراءة ملف الخصائص: {exc}")
            feature_frame = None

elif mode == "بيانات اصطناعية للتجربة البرمجية فقط":
    n = st.slider("عدد العينات الاصطناعية", 120, 2400, 600, 60)
    class_count = st.slider("عدد الفئات الاصطناعية", 2, 8, 3)
    noise = st.slider("مستوى التداخل", .2, 2.0, .75, .05)
    demo_seed = int(st.number_input("بذرة توليد البيانات", 0, 999999, 17))
    feature_frame = synthetic_data(n, class_count, noise, demo_seed)
    label_col = "label"
    split_groups = []
    metadata_cols = []
    feature_cols = ["MAV_demo", "RMS_demo", "WL_demo"]
    file_token = f"synthetic:{n}:{class_count}:{noise}:{demo_seed}"
    dataset_info = {
        "name": "Generated synthetic demonstration",
        "kind": "Synthetic demonstration",
        "sha256": "not applicable — procedurally generated data",
        "raw_samples": None,
        "channels": [],
        "is_synthetic": True,
        "feature_rows": int(len(feature_frame)),
        "classes": sorted(feature_frame[label_col].unique().tolist()),
    }
    preprocessing_info["features_source"] = "synthetic; not measured sEMG"

if file_token and st.session_state.get("dataset_token") != file_token:
    for key in ("saved_features", "saved_experiment", "saved_cross_subject_experiment",
                "saved_figures", "saved_report_payload", "experiment_token", "cross_experiment_token",
                "complete_workflow_token", "complete_workflow_run", "complete_workflow_error",
                "experiment_split_groups", "auto_experiment_design", "auto_experiment_design_applied",
                "processed_raw", "processing_token", "preprocessing_meta",
                "cleaned_raw", "cleaning_log", "cleaning_config_token"):
        st.session_state.pop(key, None)
    st.session_state["dataset_token"] = file_token

if st.session_state.get("preprocessing_meta") and st.session_state.get("processing_token") == file_token:
    preprocessing_info.update(st.session_state["preprocessing_meta"])

if raw_frame is not None:
    if label_col is not None and label_col in raw_frame.columns:
        candidate_subject_cols = [
            name for name in (subject_variable, "subject_id", "subject", "participant_id", "participant")
            if name and name in raw_frame.columns
        ]
        candidate_recording_cols = [
            name for name in ("recording_id", "trial_id", "segment_id", "source_file", "repetition")
            if name in raw_frame.columns
        ]
        participants_detected = (
            int(raw_frame[candidate_subject_cols[0]].nunique(dropna=True))
            if candidate_subject_cols else None
        )
        recordings_detected = (
            int(raw_frame[candidate_recording_cols[0]].nunique(dropna=True))
            if candidate_recording_cols else None
        )
        missing_labels_detected = int(raw_frame[label_col].isna().sum())
        missing_channels_detected = int(
            raw_frame[channels].apply(pd.to_numeric, errors="coerce").isna().sum().sum()
        ) if channels else None
        sample_rate_detected = (
            preprocessing_info.get("sampling_rate_hz")
            or dataset_info.get("sampling_rate_hz")
        )
        intake_rows = [
            {"Item": "Dataset / source", "Extracted information": dataset_info.get("name") or source_mode},
            {"Item": "Uploaded file(s)", "Extracted information": ", ".join(dataset_info.get("files", [])) or "See uploader"},
            {"Item": "Raw rows / samples", "Extracted information": f"{len(raw_frame):,}"},
            {"Item": "Channels", "Extracted information": ", ".join(map(str, channels)) or "Not identified"},
            {"Item": "Gesture classes", "Extracted information": ", ".join(sorted(raw_frame[label_col].dropna().astype(str).unique())) or "None found"},
            {"Item": "Participants", "Extracted information": f"{participants_detected:,}" if participants_detected is not None else "Not identified"},
            {"Item": "Recordings", "Extracted information": f"{recordings_detected:,}" if recordings_detected is not None else "Not identified"},
            {"Item": "Sampling rate", "Extracted information": f"{sample_rate_detected:g} Hz" if sample_rate_detected else "Not documented"},
            {"Item": "Missing labels / channel values", "Extracted information": f"{missing_labels_detected:,} / {missing_channels_detected:,}" if missing_channels_detected is not None else f"{missing_labels_detected:,} / Not available"},
            {"Item": "Label source", "Extracted information": preprocessing_info.get("label_source") or label_col},
        ]
        st.markdown('<div class="section-kicker">DATA INTAKE · REVIEW BEFORE ANALYSIS</div>', unsafe_allow_html=True)
        st.subheader("المعلومات الأساسية المستخرجة ومراجعتها")
        st.dataframe(pd.DataFrame(intake_rows), use_container_width=True, hide_index=True)
        if not sample_rate_detected:
            st.info("تردد أخذ العينات غير موجود في الملف. أدخله من مصدر موثوق في إعدادات التجربة قبل استخدامه أو اعتماد أي وحدات زمنية.")
    st.subheader("جودة البيانات والمعالجة المسبقة")
    if mode.startswith("NinaPro") or mode.startswith("بيانات EMG"):
        if "label_variable" in preprocessing_info:
            label_col = preprocessing_info["label_variable"]
    if label_col is not None:
        raw_frame = raw_frame.copy()
        cleaning_defaults = {
            "drop_duplicates": False,
            "drop_invalid": False,
        }
        with st.expander("التنظيف الأولي ومراجعة جودة البيانات", expanded=mode == "ملف مضغوط ZIP — مجموعة تسجيلات"):
            st.write(
                "يُنشئ المختبر نسخة عمل مستقلة. تحويل القنوات إلى قيم رقمية وتنظيف أسماء الأعمدة "
                "يُسجّلان في سجل المعالجة؛ لا تُعدّل الملفات الأصلية."
            )
            drop_duplicates_choice = st.checkbox(
                "إزالة الصفوف المتطابقة بالكامل",
                value=False,
                key="clean_drop_duplicates",
                help="لا تفعّلها إلا بعد التأكد أن الصفوف المتطابقة ليست عينات حقيقية متكررة.",
            )
            drop_invalid_choice = st.checkbox(
                "استبعاد الصفوف التي تفتقد تسمية الإيماءة أو قيمة في إحدى القنوات",
                value=False,
                key="clean_drop_invalid",
                help="الخيار الافتراضي هو الاحتفاظ بها وإظهار النواقص بدل حذف البيانات تلقائيًا.",
            )
            cleaning_config = (
                file_token, label_col, tuple(channels),
                bool(drop_duplicates_choice), bool(drop_invalid_choice),
            )
            if st.session_state.get("cleaning_config_token") != cleaning_config:
                for key in ("cleaned_raw", "cleaning_log", "processed_raw", "saved_features",
                            "saved_experiment", "saved_cross_subject_experiment",
                            "saved_figures", "saved_report_payload", "complete_workflow_token",
                            "complete_workflow_run", "processing_token",
                            "preprocessing_meta"):
                    st.session_state.pop(key, None)
                st.session_state["cleaning_config_token"] = cleaning_config
            if st.button("تنفيذ التنظيف وإنشاء نسخة التحليل", key="run_initial_cleaning"):
                try:
                    cleaned, cleaning_log = clean_raw_dataset(
                        raw_frame,
                        channel_cols=channels,
                        label_col=label_col,
                        drop_exact_duplicates=drop_duplicates_choice,
                        drop_invalid_signal_rows=drop_invalid_choice,
                    )
                    st.session_state["cleaned_raw"] = cleaned
                    st.session_state["cleaning_log"] = cleaning_log
                    st.success(
                        f"اكتمل إعداد نسخة التحليل: {cleaning_log['input_rows']:,} ← "
                        f"{cleaning_log['output_rows']:,} صف."
                    )
                except Exception as exc:
                    st.error(f"تعذر تنظيف نسخة التحليل: {exc}")

            cleaning_log = st.session_state.get("cleaning_log")
            if cleaning_log:
                st.markdown("**سجل إجراءات التنظيف**")
                st.json(cleaning_log, expanded=False)
                st.caption("يظل المصدر الأصلي كما هو؛ التنظيف يُطبّق على نسخة التحليل فقط.")

        if st.session_state.get("cleaning_config_token") == (
            file_token, label_col, tuple(channels),
            bool(st.session_state.get("clean_drop_duplicates", False)),
            bool(st.session_state.get("clean_drop_invalid", False)),
        ) and st.session_state.get("cleaned_raw") is not None:
            raw_frame = st.session_state["cleaned_raw"].copy()
            if "cleaning_log" in st.session_state:
                dataset_info["cleaning_log"] = st.session_state["cleaning_log"]

        if "cleaning_log" in st.session_state and "trimmed column-name whitespace" in st.session_state["cleaning_log"].get("operations", []):
            label_col = str(label_col).replace("\ufeff", "").strip()
            channels = [str(c).replace("\ufeff", "").strip() for c in channels]
            segment_cols = [str(c).replace("\ufeff", "").strip() for c in segment_cols]
            split_groups = [str(c).replace("\ufeff", "").strip() for c in split_groups]
            metadata_cols = [str(c).replace("\ufeff", "").strip() for c in metadata_cols]

        with st.expander("تقرير فحص جودة البيانات", expanded=mode == "ملف مضغوط ZIP — مجموعة تسجيلات"):
            try:
                quality_report = audit_raw_dataset(raw_frame, channels, label_col)
                qa1, qa2, qa3, qa4 = st.columns(4)
                qa1.metric("عدد الصفوف", f"{quality_report['rows']:,}")
                qa2.metric("الصفوف المتطابقة", f"{quality_report['exact_duplicate_rows']:,}")
                qa3.metric("تسميات مفقودة", f"{quality_report['missing_labels']:,}")
                qa4.metric(
                    "قيم قنوات مفقودة/غير رقمية",
                    f"{sum(quality_report['missing_channel_values'].values()):,}",
                )
                st.dataframe(
                    pd.DataFrame([
                        {"القناة": channel, "قيم مفقودة أو غير رقمية": count}
                        for channel, count in quality_report["missing_channel_values"].items()
                    ]),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    "هذا تقرير فحص فقط. لا تُحذف القيم أو الصفوف تلقائيًا؛ اختر قواعد التنظيف صراحةً أعلاه."
                )
            except Exception as audit_exc:
                st.warning(f"تعذر إنشاء تقرير الجودة: {audit_exc}")

        raw_frame[label_col] = raw_frame[label_col].astype("string").str.strip()
        all_labels = sorted(raw_frame[label_col].dropna().unique().tolist())
        excluded_labels = st.multiselect("فئات لا تريد إدراجها في التدريب (اختياري)", all_labels, default=[])
        if excluded_labels:
            raw_frame = raw_frame.loc[~raw_frame[label_col].isin(excluded_labels)].copy()
        qc1, qc2, qc3, qc4 = st.columns(4)
        qc1.metric("عدد العينات", f"{len(raw_frame):,}")
        qc2.metric("عدد القنوات", str(len(channels)))
        qc3.metric("عدد الفئات المتبقية", str(raw_frame[label_col].nunique()))
        qc4.metric("القيم المفقودة", f"{int(raw_frame[[*channels, label_col]].isna().sum().sum()):,}")
        st.dataframe(
            raw_frame[label_col].value_counts().rename_axis("Gesture label").reset_index(name="Samples"),
            use_container_width=True,
        )

        st.markdown("#### إعدادات التشغيل الشامل")
        with st.expander("مراجعة إعدادات التجربة والمعالجة", expanded=True):
            complete_sampling_rate = st.number_input(
                "تردد أخذ العينات الحقيقي (Hz)",
                min_value=0.0,
                value=float(preprocessing_info.get("sampling_rate_hz") or 0.0),
                step=10.0,
                key=f"complete_fs_{str(file_token)[:12]}",
                help="استخدم القيمة الموثقة من قاعدة البيانات أو جهاز التسجيل. اتركها صفراً إذا لم تكن معروفة؛ لن يخترع المختبر تردداً.",
            )
            if complete_sampling_rate > 0:
                complete_window_ms = st.number_input(
                    "مدة نافذة التحليل (ms)",
                    min_value=20.0,
                    max_value=2000.0,
                    value=200.0,
                    step=10.0,
                    key=f"complete_window_ms_{str(file_token)[:12]}",
                    help="يحوّل المختبر هذه المدة إلى عينات باستخدام تردد أخذ العينات الذي أدخلته.",
                )
                complete_window_samples = 200
            else:
                complete_window_ms = 200.0
                complete_window_samples = int(st.number_input(
                    "طول النافذة (عدد العينات)",
                    min_value=16,
                    max_value=2000,
                    value=200,
                    step=16,
                    key=f"complete_window_samples_{str(file_token)[:12]}",
                    help="لا يوجد تردد أخذ عينات موثق في الملفات؛ لذلك يُحدد طول النافذة بالعينات لا بالمللي ثانية.",
                ))
            complete_overlap = st.slider(
                "تداخل النوافذ (%)",
                min_value=0,
                max_value=90,
                value=50,
                step=5,
                key=f"complete_overlap_{str(file_token)[:12]}",
            )
            complete_feature_set = st.multiselect(
                "الخصائص الزمنية",
                ["MAV", "RMS", "WL", "STD", "MAD", "IEMG", "VAR", "ZC", "SSC"],
                default=["MAV", "RMS", "WL", "STD", "MAD"],
                key=f"complete_features_{str(file_token)[:12]}",
            )
            complete_apply_bandpass = st.checkbox(
                "تطبيق Band-pass تلقائياً عند توفر تردد عينات صالح",
                value=True,
                key=f"complete_bandpass_{str(file_token)[:12]}",
            )
            complete_notch_choice = st.selectbox(
                "مرشح Notch لإزالة تداخل الكهرباء",
                ["بدون", "50 Hz", "60 Hz"],
                index=0,
                key=f"complete_notch_{str(file_token)[:12]}",
                help="فعّله فقط إذا كان تردد التداخل معروفاً في بيئة التسجيل.",
            )
            complete_filter_order = st.slider(
                "رتبة Butterworth",
                min_value=1,
                max_value=8,
                value=4,
                key=f"complete_filter_order_{str(file_token)[:12]}",
            )
            complete_pnn_prior = st.selectbox(
                "الاحتمال القبلي لـ PNN",
                ["متساوية", "حسب تكرار الفئة"],
                index=0,
                key=f"complete_pnn_prior_{str(file_token)[:12]}",
            )
            st.caption(
                "يختار المختبر K وSigma تلقائياً باستخدام Validation فقط. "
                "تبقى مجموعة Test محفوظة للتقييم النهائي."
            )
        complete_notch_hz = (
            None if complete_notch_choice == "بدون"
            else float(complete_notch_choice.split()[0])
        )

        complete_workflow_key = (
            str(file_token),
            str(label_col),
            tuple(channels),
            tuple(segment_cols),
            tuple(metadata_cols),
            tuple(sorted(excluded_labels)),
            st.session_state.get("cleaning_config_token"),
            float(complete_sampling_rate),
            float(complete_window_ms),
            int(complete_window_samples),
            int(complete_overlap),
            tuple(complete_feature_set),
            bool(complete_apply_bandpass),
            complete_notch_hz,
            int(complete_filter_order),
            complete_pnn_prior,
        )
        existing_complete_key = st.session_state.get("complete_workflow_token")
        if existing_complete_key is not None and existing_complete_key != complete_workflow_key:
            for stale_key in (
                "complete_workflow_token", "complete_workflow_run",
                "saved_features", "saved_experiment", "saved_figures",
                "saved_report_payload", "features_label",
                "features_split_groups", "features_metadata_cols",
            ):
                st.session_state.pop(stale_key, None)

        st.markdown("#### التشغيل الشامل للتجربة")
        st.caption(
            "ينفذ الإجراء التالي فحص الجودة، والمعالجة المسبقة الآمنة، واستخراج الخصائص، "
            "واختيار تقسيم مستقل، وضبط KNN وPNN، وإنشاء الرسوم وتقرير Word."
        )
        if st.button(
            "إعداد وتشغيل التجربة الكاملة وإنتاج تقرير Word",
            type="primary",
            key=f"run_complete_workflow_{str(file_token)[:12]}",
            use_container_width=True,
        ):
            try:
                workflow = run_complete_experiment(
                    raw_frame=raw_frame,
                    label_column=label_col,
                    channel_columns=channels,
                    boundary_columns=segment_cols,
                    group_candidates=list(dict.fromkeys([*segment_cols, *metadata_cols])),
                    dataset_info=dataset_info,
                    sampling_rate_hz=complete_sampling_rate if complete_sampling_rate > 0 else None,
                    seed=17,
                    selected_features=complete_feature_set,
                    window_duration_ms=float(complete_window_ms),
                    window_samples_if_unknown=int(complete_window_samples),
                    overlap_percent=int(complete_overlap),
                    apply_bandpass=bool(complete_apply_bandpass),
                    notch_hz=complete_notch_hz,
                    filter_order=int(complete_filter_order),
                    pnn_prior=complete_pnn_prior,
                )
                figures = build_figures(
                    workflow["processed_raw"],
                    workflow["features"],
                    workflow["label_column"],
                    workflow["model_feature_columns"],
                    workflow["experiment"],
                    workflow["channels"],
                    workflow["preprocessing"].get("sampling_rate_hz") or 0.0,
                )
                report_payload = make_report_payload(
                    workflow["dataset"],
                    workflow["preprocessing"],
                    workflow["split_counts"],
                    workflow["split_strategy"],
                    workflow["model_feature_columns"],
                    17,
                    workflow["experiment"],
                )
                report_payload.update({
                    "quality_report": workflow["quality_report"],
                    "cleaning_log": workflow["cleaning_log"],
                    "split_class_counts": workflow["split_class_counts"],
                    "experiment_design": workflow["experiment_design"],
                    "processing_notes": workflow["processing_notes"],
                    "feature_summary": workflow["feature_summary"],
                    "workflow_mode": "complete automatic workflow",
                })

                preprocessing_info.update(workflow["preprocessing"])
                dataset_info.update(workflow["dataset"])
                st.session_state["processed_raw"] = workflow["processed_raw"]
                st.session_state["processing_token"] = file_token
                st.session_state["preprocessing_meta"] = dict(preprocessing_info)
                st.session_state["cleaning_log"] = workflow["cleaning_log"]
                st.session_state["saved_features"] = workflow["features"]
                st.session_state["features_label"] = workflow["label_column"]
                st.session_state["features_split_groups"] = workflow["split_groups"]
                st.session_state["features_metadata_cols"] = list(metadata_cols)
                st.session_state["features_source_name"] = dataset_info.get("name")
                st.session_state["saved_experiment"] = workflow["experiment"]
                st.session_state["saved_figures"] = figures
                st.session_state["saved_report_payload"] = report_payload
                st.session_state["complete_workflow_run"] = workflow
                st.session_state.pop("complete_workflow_error", None)
                st.session_state["complete_workflow_token"] = complete_workflow_key
                st.success(
                    f"اكتملت التجربة: {len(workflow['features']):,} نافذة، "
                    f"{len(workflow['experiment']['classes'])} فئات، "
                    f"{len(figures)} رسوم علمية. أصبح تقرير Word جاهزًا للتنزيل أدناه."
                )
                for note in workflow["processing_notes"]:
                    st.caption(note)
            except Exception as exc:
                st.session_state.pop("complete_workflow_token", None)
                st.session_state["complete_workflow_error"] = str(exc)
                st.error(f"تعذر إكمال المسار التلقائي: {exc}")

        if st.session_state.get("complete_workflow_error"):
            st.warning(st.session_state["complete_workflow_error"])

        if st.session_state.get("complete_workflow_token") != complete_workflow_key:
            with st.expander("إعدادات المرشحات — اختيارية"):
                apply_bandpass = st.checkbox("تطبيق Band-pass filter")
                filter_rate = st.number_input(
                    "تردد أخذ العينات الحقيقي (Hz)",
                    min_value=0.0, value=float(preprocessing_info.get("sampling_rate_hz") or 0.0), step=10.0,
                    help="لا تفعّل المرشحات قبل إدخال تردد أخذ العينات الصحيح من وصف قاعدة البيانات أو جهاز التسجيل.",
                )
                default_low_cut = min(20.0, max(0.5, filter_rate * 0.05)) if filter_rate > 0 else 20.0
                default_high_cut = min(450.0, filter_rate * 0.45) if filter_rate > 0 else 450.0
                low_cut = st.number_input("الحد الأدنى للمرشح (Hz)", min_value=0.1, value=float(default_low_cut), step=1.0)
                high_cut = st.number_input("الحد الأعلى للمرشح (Hz)", min_value=0.2, value=float(default_high_cut), step=5.0)
                notch_choice = st.selectbox("Notch filter", ["بدون", "50 Hz", "60 Hz"])
                filter_order = st.slider("رتبة Butterworth", 1, 8, 4)
            processing_config_token = (file_token, label_col, subject_variable, tuple(excluded_labels),
                                       tuple(channels), tuple(segment_cols), tuple(metadata_cols),
                                       apply_bandpass, filter_rate, low_cut, high_cut, notch_choice, filter_order)
            if st.session_state.get("processing_config_token") != processing_config_token:
                for key in ("processed_raw", "saved_features", "saved_experiment",
                            "saved_cross_subject_experiment", "saved_figures",
                            "saved_report_payload", "preprocessing_meta", "processing_token",
                            "extraction_config_token"):
                    st.session_state.pop(key, None)
                preprocessing_info.update({
                    "sampling_rate_hz": None, "bandpass_hz": None, "notch_hz": None,
                    "filtering_enabled": False,
                })
                st.session_state["processing_config_token"] = processing_config_token
            if st.button("تطبيق إعدادات المعالجة وتجهيز الإشارة", type="primary"):
                try:
                    processed = raw_frame.copy()
                    bandpass = (float(low_cut), float(high_cut)) if apply_bandpass else None
                    notch_hz = None if notch_choice == "بدون" else float(notch_choice.split()[0])
                    if apply_bandpass or notch_hz is not None:
                        if filter_rate <= 0:
                            raise ValueError("أدخل تردد أخذ العينات الحقيقي قبل تفعيل المرشح.")
                        boundaries = [label_col, *segment_cols]
                        order_col = "sample_index" if "sample_index" in processed.columns else None
                        processed, filter_details = preprocess_emg(
                            processed, channels, filter_rate, bandpass, notch_hz, boundaries, filter_order,
                            order_col=order_col,
                        )
                        preprocessing_info.update(filter_details)
                        preprocessing_info["filtering_enabled"] = True
                    else:
                        preprocessing_info.update({
                            "sampling_rate_hz": float(filter_rate) if filter_rate > 0 else None,
                            "bandpass_hz": None,
                            "notch_hz": None,
                            "filtering_enabled": False,
                        })
                    st.session_state["processed_raw"] = processed
                    st.session_state["processing_token"] = file_token
                    st.session_state["preprocessing_meta"] = dict(preprocessing_info)
                    st.success("تم تجهيز نسخة التحليل. الإشارة الأصلية لم تُعدّل في الملف المرفوع.")
                except Exception as exc:
                    st.error(f"تعذرت المعالجة: {exc}")

            active_raw = st.session_state.get("processed_raw", raw_frame)
            sample_rate = preprocessing_info.get("sampling_rate_hz") or 0.0
            if channels:
                plot_channel = st.selectbox("قناة المعاينة", channels)
                values = pd.to_numeric(active_raw[plot_channel], errors="coerce").dropna().to_numpy(float)
                if len(values):
                    limit = min(len(values), 6000)
                    x = np.arange(limit) / sample_rate if sample_rate else np.arange(limit)
                    fig, ax = plt.subplots(figsize=(12, 3))
                    ax.plot(x, values[:limit], linewidth=.7)
                    ax.set_xlabel("Time (s)" if sample_rate else "Sample index")
                    ax.set_ylabel("Amplitude")
                    ax.set_title(f"Signal preview — {plot_channel}")
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

            st.subheader("استخراج الخصائص")
            window = st.number_input("طول النافذة بالعينات", min_value=16, max_value=20000, value=200, step=16)
            overlap = st.slider("تداخل النوافذ (%)", 0, 90, 50, 5)
            selected_features = st.multiselect(
                "الخصائص الزمنية",
                ["MAV", "RMS", "WL", "STD", "MAD", "IEMG", "VAR", "ZC", "SSC"],
                default=["MAV", "RMS", "WL", "STD"],
            )
            zc_threshold = st.number_input("عتبة ZC وSSC بوحدة الإشارة", min_value=0.0, value=.01, step=.01)
            extraction_config_token = (
                processing_config_token, int(window), int(overlap), tuple(selected_features), float(zc_threshold)
            )
            if st.session_state.get("extraction_config_token") != extraction_config_token:
                for key in ("saved_features", "saved_experiment", "saved_cross_subject_experiment",
                            "saved_figures", "saved_report_payload"):
                    st.session_state.pop(key, None)
                st.session_state["extraction_config_token"] = extraction_config_token
            processing_required = apply_bandpass or notch_choice != "بدون"
            processing_ready = st.session_state.get("processing_token") == file_token
            if processing_required and not processing_ready:
                st.warning("فعّل المعالجة أولًا بزر تطبيق إعدادات المعالجة قبل استخراج الخصائص.")
            if st.button("استخراج خصائص النوافذ", type="primary", disabled=processing_required and not processing_ready):
                try:
                    active = st.session_state.get("processed_raw", raw_frame).copy()
                    step = max(1, int(round(window * (1 - overlap/100))))
                    order_col = "sample_index" if "sample_index" in active.columns else None
                    extracted = extract_features(
                        active, label_col, channels, segment_cols,
                        int(window), step, selected_features, float(zc_threshold),
                        order_col=order_col,
                    )
                    st.session_state["saved_features"] = extracted
                    st.session_state["features_label"] = label_col
                    st.session_state["features_split_groups"] = list(split_groups)
                    st.session_state["features_metadata_cols"] = list(metadata_cols)
                    st.session_state["features_source_name"] = dataset_info.get("name")
                    preprocessing_info.update({
                        "window_samples": int(window),
                        "overlap_percent": int(overlap),
                        "selected_features": list(selected_features),
                        "zc_ssc_threshold": float(zc_threshold),
                    })
                    st.session_state["preprocessing_meta"] = dict(preprocessing_info)
                    dataset_info["feature_rows"] = int(len(extracted))
                    dataset_info["classes"] = sorted(extracted[label_col].astype(str).unique().tolist())
                    st.success(f"تم استخراج {len(extracted):,} نافذة و{len(selected_features)} خصائص لكل قناة.")
                except Exception as exc:
                    st.error(f"فشل استخراج الخصائص: {exc}")


    feature_frame = st.session_state.get("saved_features", feature_frame)
    if feature_frame is not None and label_col is not None:
        label_col = st.session_state.get("features_label", label_col)
        split_groups = st.session_state.get("features_split_groups", split_groups)
        metadata_cols = st.session_state.get("features_metadata_cols", metadata_cols)

if feature_frame is not None:
    if "features_label" in st.session_state and mode not in ("CSV بخصائص مستخرجة", "بيانات اصطناعية للتجربة البرمجية فقط"):
        label_col = st.session_state["features_label"]
    if label_col is None:
        label_col = st.selectbox("عمود الفئة", feature_frame.columns.tolist(), key="fallback_label")
    if mode == "CSV بخصائص مستخرجة":
        label_col = label_col or st.session_state.get("csv_feature_label")
    numeric_cols = feature_frame.select_dtypes(include=np.number).columns.tolist()
    if mode == "CSV بخصائص مستخرجة":
        metadata_options = [c for c in feature_frame.columns if c != label_col]
        metadata_cols = st.multiselect(
            "أعمدة تعريفية لا تدخل في تدريب النموذج",
            metadata_options,
            default=[c for c in metadata_options if c in metadata_cols],
            help="حدد أعمدة الشخص أو التسجيل أو التكرار أو الوقت قبل اختيار الخصائص الرقمية.",
        )
    excluded = [label_col, "sample_index", "window_start", "window_end", *split_groups, *metadata_cols]
    candidate_features = [c for c in numeric_cols if c not in excluded]
    if not candidate_features:
        st.error("لم يتبق أي عمود خصائص رقمي. تحقق من اختيار عمود الفئة والمعرّفات.")
    else:
        selected_model_features = st.multiselect(
            "الخصائص التي ستدخل إلى KNN وPNN",
            candidate_features,
            default=candidate_features,
        )
        remaining_group_options = [
            c for c in feature_frame.columns
            if c != label_col and c not in selected_model_features
            and c not in ("sample_index", "window_start", "window_end")
        ]
        split_groups = st.multiselect(
            "أعمدة الفصل المستقل (الشخص/التسجيل/التكرار)",
            remaining_group_options,
            default=[c for c in remaining_group_options if c in split_groups],
            key="experiment_split_groups",
            help="لا تختر عمودًا مشتقًا من الفئة على أنه معرف مستقل.",
        )
        auto_group_candidates = [
            column for column in remaining_group_options
            if any(token in str(column).lower() for token in (
                "subject", "subj", "participant", "person", "recording",
                "record", "trial", "repetition", "rerepetition", "session",
                "source_file", "archive_member",
            ))
            and not any(token in str(column).lower() for token in ("gesture", "label", "class", "code"))
        ]
        auto_design = recommend_experiment_design(
            feature_frame,
            label_col,
            group_candidates=auto_group_candidates,
            preferred_groups=split_groups,
            seed=17,
            feature_columns=selected_model_features,
        )
        st.session_state["auto_experiment_design"] = auto_design
        with st.expander("إعداد تصميم التجربة تلقائيًا", expanded=False):
            if auto_design["status"] in {"ready", "ready_with_warning"}:
                st.info(auto_design["message"])
                strategy_label = (
                    "فصل مستقل حسب المجموعات"
                    if auto_design["strategy"] == "group"
                    else "تقسيم طبقي على مستوى النوافذ"
                )
                rec1, rec2, rec3 = st.columns(3)
                rec1.metric("استراتيجية التقسيم", strategy_label)
                rec2.metric("الاختبار النهائي", f"{auto_design['test_size']:.0%}")
                rec3.metric("التحقق", f"{auto_design['validation_size']:.0%}")
                if auto_design["split_groups"]:
                    st.caption(
                        "معرّفات الفصل المقترحة: " + "، ".join(auto_design["split_groups"])
                    )
                    st.caption(
                        f"أقل عدد مجموعات مستقلة متاحة لكل فئة: "
                        f"{auto_design['min_groups_per_class']}"
                    )
                st.caption(
                    f"البذرة العشوائية المقترحة: {auto_design['seed']} — "
                    "تُحفظ لإعادة إنتاج التقسيم نفسه."
                )
            else:
                st.warning(auto_design["message"])
                st.caption(
                    f"عدد الفئات: {auto_design['classes']} · "
                    f"أقل عدد نوافذ في الفئة: {auto_design['min_class_windows']} · "
                    f"أقل عدد مجموعات مستقلة للفئة: {auto_design['min_groups_per_class']}"
                )
            st.button(
                "تطبيق إعداد التجربة التلقائي",
                key="apply_auto_experiment_design",
                type="primary",
                disabled=auto_design["status"] not in {"ready", "ready_with_warning"},
                on_click=apply_auto_experiment_design,
                help="يضبط نسب الاختبار والتحقق والبذرة ومعرّفات الفصل الملائمة للبيانات.",
            )
            if st.session_state.get("auto_experiment_design_applied"):
                st.success("تم تطبيق الإعداد التلقائي. يمكنك مراجعة القيم في الشريط الجانبي قبل التنفيذ.")

        subject_options_detected = [
            c for c in feature_frame.columns
            if any(token in str(c).lower() for token in ("subject", "subj", "participant", "person"))
        ]
        recording_options_detected = [
            c for c in feature_frame.columns
            if any(token in str(c).lower() for token in ("recording_uid", "source_file", "recording", "record", "trial", "repetition", "rerepetition", "session"))
        ]
        if dataset_info.get("kind") == "ZIP collection of raw CSV recordings":
            archive_single_file = len(dataset_info.get("archive_files", [])) == 1
            if archive_single_file and "recording_id" in recording_options_detected:
                recording_options_detected = ["recording_id"] + [
                    c for c in recording_options_detected if c != "recording_id"
                ]
            elif "source_file" in recording_options_detected:
                recording_options_detected = ["source_file"] + [
                    c for c in recording_options_detected if c != "source_file"
                ]
        elif "recording_uid" in recording_options_detected:
            recording_options_detected = ["recording_uid"] + [
                c for c in recording_options_detected if c != "recording_uid"
            ]
        elif "source_file" in recording_options_detected:
            recording_options_detected = ["source_file"] + [
                c for c in recording_options_detected if c != "source_file"
            ]
        distinct_subjects = int(feature_frame[subject_options_detected[0]].nunique()) if subject_options_detected else 0
        distinct_recordings = int(feature_frame[recording_options_detected[0]].nunique()) if recording_options_detected else 0
        st.markdown('<div class="section-kicker">DATASET OVERVIEW · نظرة عامة على البيانات</div>', unsafe_allow_html=True)
        overview = st.columns(4)
        overview[0].metric("نوافذ التحليل", f"{len(feature_frame):,}")
        overview[1].metric("فئات الإيماءات", f"{feature_frame[label_col].nunique():,}")
        overview[2].metric("المشاركون", f"{distinct_subjects:,}" if subject_options_detected else "غير محدد")
        overview[3].metric("التسجيلات", f"{distinct_recordings:,}" if recording_options_detected else "غير محدد")

        with st.expander("توزيع الفئات وجودة مجموعة الخصائص", expanded=bool(subject_options_detected)):
            if subject_options_detected:
                profile_subject_col = subject_options_detected[0]
                subject_class_table = pd.crosstab(
                    feature_frame[profile_subject_col].astype(str),
                    feature_frame[label_col].astype(str),
                )
                st.markdown("**عدد نوافذ الخصائص لكل شخص وفئة**")
                st.dataframe(subject_class_table, use_container_width=True)
                missing_subject_classes = [
                    f"{subject}: {gesture}"
                    for subject, row in subject_class_table.iterrows()
                    for gesture in subject_class_table.columns
                    if int(row[gesture]) == 0
                ]
                if missing_subject_classes:
                    st.warning(
                        "بعض المشاركين لا يملكون جميع الفئات: "
                        + "، ".join(missing_subject_classes[:12])
                        + ". لن يكون تقييم Leave-One-Subject-Out متاحًا قبل استكمال هذه الفئات."
                    )
            numeric_for_qc = [
                c for c in feature_frame.select_dtypes(include=np.number).columns
                if c not in ("window_start", "window_end")
            ]
            q1, q2, q3 = st.columns(3)
            q1.metric("قيم مفقودة في الخصائص", f"{int(feature_frame[numeric_for_qc].isna().sum().sum()):,}" if numeric_for_qc else "—")
            q2.metric("صفوف مكررة بالكامل", f"{int(feature_frame.duplicated().sum()):,}")
            q3.metric("خصائص رقمية", f"{len(numeric_for_qc):,}")
            st.caption("يُفحص التكرار على مستوى صف الخصائص الكامل؛ لا يُحذف أي صف تلقائيًا حتى لا تتغير البيانات دون مراجعة.")
        st.subheader("مراجعة جدول الخصائص")
        st.dataframe(feature_frame.head(12), use_container_width=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("عدد النوافذ", f"{len(feature_frame):,}")
        c2.metric("عدد الفئات", str(feature_frame[label_col].nunique()))
        c3.metric("عدد الخصائص", str(len(selected_model_features)))
        st.download_button(
            "تنزيل مجموعة الخصائص CSV",
            feature_frame.to_csv(index=False).encode("utf-8-sig"),
            "semg_features.csv",
            "text/csv",
        )

        with st.expander("تحليل أولي للخصائص"):
            counts = feature_frame[label_col].astype(str).value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(8, 3))
            counts.plot(kind="bar", ax=ax)
            ax.set_title("Feature windows per class")
            ax.set_xlabel("Class")
            ax.set_ylabel("Windows")
            ax.tick_params(axis="x", labelrotation=35)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            if len(selected_model_features) >= 2:
                corr = feature_frame[selected_model_features[:20]].corr(numeric_only=True)
                fig, ax = plt.subplots(figsize=(8, 6))
                im = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, aspect="auto")
                ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=70, ha="right")
                ax.set_yticks(range(len(corr.index)), corr.index)
                ax.set_title("Feature correlation")
                fig.colorbar(im, ax=ax)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

        st.divider()
        st.markdown('<div class="section-kicker">EXPERIMENT DESIGN · تصميم التقييم</div>', unsafe_allow_html=True)
        evaluation_mode = st.radio(
            "بروتوكول التقييم",
            ["تقسيم قياسي Train / Validation / Test", "تقييم مستقل بين الأشخاص (LOSO)"],
            horizontal=True,
            key="evaluation_mode",
        )
        if evaluation_mode == "تقييم مستقل بين الأشخاص (LOSO)":
            st.subheader("التقييم المستقل بين الأشخاص")
            st.write(
                "يحجز التطبيق مشاركًا كاملًا للاختبار في كل طية، ويضبط K وσ على تسجيلات مستقلة "
                "من بقية المشاركين. لا يدخل الشخص المختبَر في التدريب أو التطبيع أو اختيار المعلمات."
            )
            cross_subject_col = st.selectbox(
                "معرّف المشارك", subject_options_detected, key="cross_subject_col",
                disabled=not subject_options_detected,
            ) if subject_options_detected else None
            preferred_recordings = [c for c in recording_options_detected if c != cross_subject_col]
            recording_select_options = [
                c for c in feature_frame.columns
                if c not in [label_col, *selected_model_features, cross_subject_col]
            ]
            cross_recording_cols = st.multiselect(
                "معرّف/معرّفات التسجيل المستقل",
                recording_select_options,
                default=[c for c in preferred_recordings[:1] if c in recording_select_options],
                key="cross_recording_cols",
                help="يلزم معرّف تسجيل حتى تبقى النوافذ المتداخلة من التسجيل نفسه في قسم واحد عند ضبط المعلمات.",
            )
            st.info(
                "عند وجود مشاركين اثنين فقط، ينفذ التطبيق اتجاهين: التدريب على الأول والاختبار على الثاني، "
                "ثم يعكس الاتجاه. تعامل مع المتوسط بوصفه وصفًا أوليًا لا تقديرًا عامًا للتعميم."
            )
            st.caption(
                "إذا كان لدى الشخص المستخدم للتدريب تسجيل واحد فقط لكل إيماءة، اختر «قيم يدوية». "
                "سيستخدم التطبيق جميع تسجيلات التدريب ويترك ضبط Validation، مع إبقاء الشخص المختبَر خارج التدريب."
            )
            cross_key = (
                file_token, tuple(selected_model_features), label_col, cross_subject_col,
                tuple(cross_recording_cols), float(val_size), int(seed),
                tuning_mode, manual_k, manual_sigma, pnn_prior,
            )
            if st.session_state.get("cross_experiment_token") != cross_key:
                st.session_state.pop("saved_cross_subject_experiment", None)
                st.session_state["cross_experiment_token"] = cross_key
            can_run_cross = bool(cross_subject_col and cross_recording_cols and distinct_subjects >= 2)
            if not subject_options_detected:
                st.warning("لم يتم العثور على عمود مشارك. أضف subject_id أو participant_id إلى مجموعة البيانات.")
            elif not cross_recording_cols:
                st.warning("حدد عمود تسجيل مستقلًا واحدًا على الأقل قبل تشغيل التقييم بين الأشخاص.")
            elif distinct_subjects < 2:
                st.warning("يلزم وجود مشاركين اثنين على الأقل.")
            if st.button("تشغيل تقييم Leave-One-Subject-Out", type="primary", disabled=not can_run_cross):
                try:
                    cross_result = run_cross_subject_evaluation(
                        feature_frame, selected_model_features, label_col,
                        cross_subject_col, cross_recording_cols,
                        validation_size=float(val_size), knn_k=int(manual_k),
                        pnn_sigma=float(manual_sigma), pnn_prior=pnn_prior,
                        auto_tune=(tuning_mode == "بحث تلقائي باستخدام Validation"),
                        seed=int(seed),
                    )
                    st.session_state["saved_cross_subject_experiment"] = cross_result
                    st.success(
                        f"اكتمل التقييم في {len(cross_result['folds'])} طية مستقلة، "
                        "مع حجز كل مشارك للاختبار مرة واحدة."
                    )
                except Exception as exc:
                    st.error(f"تعذر تنفيذ التقييم بين الأشخاص: {exc}")

            cross_result = st.session_state.get("saved_cross_subject_experiment")
            if cross_result is not None:
                st.markdown("#### متوسط الأداء عبر المشاركين المختبَرين")
                st.dataframe(cross_result["aggregate_metrics"], use_container_width=True)
                st.markdown("#### أداء كل اتجاه/مشارك")
                st.dataframe(
                    cross_result["subject_metrics"].pivot_table(
                        index=["held_out_subject", "model"], columns="metric", values="score"
                    ).reset_index(),
                    use_container_width=True,
                )
                fold_table = pd.DataFrame([
                    {
                        "المشارك المختبَر": fold["held_out_subject"],
                        "مشاركو التدريب": ", ".join(fold["training_subjects"]),
                        "نوافذ التدريب": fold["train_windows"],
                        "نوافذ التحقق": fold["validation_windows"],
                        "نسبة التحقق الفعلية": (
                            f"{fold['validation_fraction']:.1%}"
                            if fold["validation_folds"] else "لا يوجد — قيم يدوية"
                        ),
                        "استراتيجية التحقق": (
                            "مجموعات تسجيلات"
                            if fold["validation_folds"] else "لا يوجد — معلمات محددة مسبقًا"
                        ),
                        "طيات التحقق": fold["validation_folds"],
                        "نوافذ الاختبار": fold["test_windows"],
                        "K": fold["parameters"]["knn_k"],
                        "Sigma": fold["parameters"]["pnn_sigma"],
                    }
                    for fold in cross_result["folds"]
                ])
                with st.expander("تفاصيل الطيات ومعلمات النماذج"):
                    st.dataframe(fold_table, use_container_width=True)
                    st.dataframe(cross_result["tuning"], use_container_width=True)
                st.download_button(
                    "تنزيل تنبؤات التقييم بين الأشخاص CSV",
                    cross_result["predictions"].to_csv(index=False).encode("utf-8-sig"),
                    "cross_subject_predictions.csv", "text/csv",
                    key="download_cross_subject_predictions",
                )
                st.download_button(
                    "تنزيل نتائج المقارنة بين المشاركين CSV",
                    cross_result["subject_metrics"].to_csv(index=False).encode("utf-8-sig"),
                    "cross_subject_metrics.csv", "text/csv",
                    key="download_cross_subject_metrics",
                )
                st.download_button(
                    "تنزيل سجل ضبط المعلمات CSV",
                    cross_result["tuning"].to_csv(index=False).encode("utf-8-sig"),
                    "cross_subject_validation_tuning.csv", "text/csv",
                    key="download_cross_subject_tuning",
                )
                st.warning(
                    "قيد علمي: عدد المشاركين الحالي محدود. لا تُفسّر نتائج شخصين على أنها دليل "
                    "على التعميم السكاني، ولا تستنتج دلالة إحصائية من متوسط هذه الطيات."
                )
        else:
            st.subheader("تجارب KNN وPNN")
            person_split_cols = [
                name for name in split_groups
                if any(token in str(name).lower() for token in ("subject", "subj", "participant", "person"))
            ]
            if not split_groups:
                split_strategy = "تقسيم طبقي على مستوى النوافذ"
                st.warning(
                    "لا يوجد معرّف فصل مستقل. سيستخدم التطبيق تقسيمًا طبقيًا على مستوى النوافذ، "
                    "وقد يؤدي ذلك إلى تسرب بين النوافذ المتداخلة أو تسجيلات الشخص نفسه."
                )
            elif person_split_cols:
                split_strategy = "تقسيم مستقل على مستوى الشخص باستخدام: " + person_split_cols[0]
                st.info(
                    f"سيُستخدم {person_split_cols[0]} لتجميع الشخص كاملًا في قسم واحد. "
                    "وتُستخدم معرّفات التسجيل/التكرار الأخرى لحماية حدود النوافذ فقط."
                )
            else:
                split_strategy = "تقسيم مستقل حسب المجموعة المركبة: " + ", ".join(split_groups)
                st.info("ستبقى كل مجموعة مركبة من معرّفات الفصل في قسم واحد فقط.")
            experiment_key = (
                file_token, tuple(selected_model_features), label_col, tuple(split_groups),
                test_size, val_size, seed, tuning_mode, manual_k, manual_sigma, pnn_prior,
            )
            if st.session_state.get("experiment_token") != experiment_key:
                st.session_state.pop("saved_experiment", None)
                st.session_state.pop("saved_figures", None)
                st.session_state.pop("saved_report_payload", None)
                st.session_state["experiment_token"] = experiment_key
            try:
                train_df, val_df, test_df = split_data(
                    feature_frame, selected_model_features, label_col, split_groups,
                    float(test_size), float(val_size), int(seed),
                )
                counts = {
                    "train": len(train_df),
                    "validation": len(val_df),
                    "test": len(test_df),
                }
                st.write(
                    f"Training: **{len(train_df):,}** · Validation: **{len(val_df):,}** · "
                    f"Test: **{len(test_df):,}**"
                )
                st.caption("يُختار K وσ من Validation فقط، ثم يُقيّم الإعداد المختار على Test مرة واحدة.")
                if st.button("تنفيذ التجربة وتقييم الاختبار النهائي", type="primary"):
                    result = run_experiment(
                        train_df, val_df, test_df, selected_model_features, label_col,
                        manual_k, manual_sigma, pnn_prior,
                        tuning_mode == "بحث تلقائي باستخدام Validation",
                        seed,
                    )
                    figures = build_figures(
                        st.session_state.get("processed_raw", raw_frame),
                        feature_frame, label_col, selected_model_features, result,
                        channels, preprocessing_info.get("sampling_rate_hz") or 0.0,
                    )
                    dataset_report = dict(dataset_info)
                    dataset_report["feature_rows"] = int(len(feature_frame))
                    dataset_report["classes"] = sorted(feature_frame[label_col].astype(str).unique().tolist())
                    payload = make_report_payload(
                        dataset_report, preprocessing_info, counts,
                        split_strategy, selected_model_features, seed, result,
                    )
                    st.session_state["saved_experiment"] = result
                    st.session_state["saved_figures"] = figures
                    st.session_state["saved_report_payload"] = payload
                    st.success("اكتملت التجربة. النتائج التالية محسوبة على مجموعة الاختبار المنفصلة.")
            except Exception as exc:
                if feature_frame[label_col].astype(str).nunique() < 2:
                    st.warning(
                        "هذه مجموعة من فئة واحدة فقط: "
                        + ", ".join(sorted(feature_frame[label_col].astype(str).unique().tolist()))
                        + ". يمكن تحليل خط الأساس واستخراج الخصائص، لكن لا يمكن تدريب KNN/PNN "
                        "أو حساب دقة تصنيف من دون فئتين على الأقل."
                    )
                    st.caption(
                        "أضف لاحقًا تسجيلات لإيماءات/حركات أخرى مع تسميات صحيحة للمقارنة التصنيفية. "
                        "لا تُحوّل نوافذ الراحة إلى فئات مصطنعة."
                    )
                    descriptive = feature_frame[selected_model_features].describe().T
                    st.subheader("إحصاءات خصائص خط الأساس")
                    st.dataframe(descriptive, use_container_width=True)
                    st.download_button(
                        "تنزيل إحصاءات خصائص الراحة CSV",
                        descriptive.to_csv().encode("utf-8-sig"),
                        "resting_baseline_feature_summary.csv",
                        "text/csv",
                        key="download_resting_feature_summary",
                    )
                    recording_key = next(
                        (
                            name for name in ("recording_id", "source_file", "trial_id", "repetition", "rerepetition")
                            if name in feature_frame.columns
                        ),
                        None,
                    )
                    if recording_key:
                        grouped = feature_frame.groupby(recording_key)[selected_model_features].agg(
                            ["count", "mean", "std", "median"]
                        )
                        grouped.columns = [f"{feature}_{stat}" for feature, stat in grouped.columns]
                        grouped = grouped.reset_index()
                        st.subheader("مقارنة خط الأساس بين التسجيلات")
                        st.dataframe(grouped, use_container_width=True)
                        st.download_button(
                            "تنزيل ملخص التسجيلات CSV",
                            grouped.to_csv(index=False).encode("utf-8-sig"),
                            "resting_baseline_by_recording.csv",
                            "text/csv",
                            key="download_resting_recording_summary",
                        )
                else:
                    st.error(f"تعذر إعداد/تشغيل التجربة: {exc}")

            result = st.session_state.get("saved_experiment")
            if result is not None:
                st.subheader("نتائج الاختبار النهائي")
                st.dataframe(
                    pd.DataFrame([
                        {"Model": m, **result["test_metrics"][m]}
                        for m in ("KNN", "PNN")
                    ]),
                    use_container_width=True,
                )
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("KNN Accuracy", f"{result['test_metrics']['KNN']['Accuracy']:.2%}")
                m2.metric("PNN Accuracy", f"{result['test_metrics']['PNN']['Accuracy']:.2%}")
                m3.metric("KNN Macro-F1", f"{result['test_metrics']['KNN']['Macro-F1']:.2%}")
                m4.metric("PNN Macro-F1", f"{result['test_metrics']['PNN']['Macro-F1']:.2%}")
                st.write(
                    f"المعلمات المعتمدة بعد Validation: K={result['parameters']['knn_k']}، "
                    f"σ={result['parameters']['pnn_sigma']}، prior={result['parameters']['pnn_prior']}."
                )
                with st.expander("سجل ضبط المعلمات — Validation"):
                    st.dataframe(result["tuning"], use_container_width=True)
                with st.expander("المقاييس التفصيلية حسب الحركة"):
                    for model_name, table in result["per_class"].items():
                        st.markdown(f"**{model_name}**")
                        st.dataframe(pd.DataFrame(table).T, use_container_width=True)
                st.subheader("الرسوم العلمية")
                figures = st.session_state.get("saved_figures", [])
                for start in range(0, len(figures), 2):
                    cols = st.columns(2)
                    for col, figure in zip(cols, figures[start:start+2]):
                        with col:
                            st.image(figure["png"], caption=figure["caption_en"], use_container_width=True)
                            st.caption(figure["caption_ar"])
                st.download_button(
                    "تنزيل تنبؤات الاختبار CSV",
                    result["predictions"].to_csv(index=False).encode("utf-8-sig"),
                    "final_test_predictions.csv",
                    "text/csv",
                )
                st.download_button(
                    "تنزيل نتائج ضبط المعلمات CSV",
                    result["tuning"].to_csv(index=False).encode("utf-8-sig"),
                    "validation_tuning.csv",
                    "text/csv",
                )
                if dataset_info.get("is_synthetic"):
                    st.error(
                        "هذه تجربة ببيانات اصطناعية. لا تستخدم مقاييسها أو رسومها كدليل تجريبي في مشروع التخرج."
                    )
                else:
                    st.success(
                        "النتائج مرتبطة بملف البيانات وبصمته وإعدادات التجربة المسجلة. "
                        "تحقق من بروتوكول التقسيم ومصدر البيانات قبل اعتمادها أكاديميًا."
                    )

                st.divider()
                st.subheader("تقرير مشروع التخرج")
                st.write(
                    "ينشئ التطبيق فصلًا للبيانات والمعالجة وتصميم التجربة والنتائج والمناقشة وقابلية إعادة التجربة. "
                    "لا يخترع مراجع أو نتائج أو قيم دلالة إحصائية."
                )
                payload = st.session_state.get("saved_report_payload")
                try:
                    docx_report, pdf_report = build_thesis_reports(payload, figures)
                    english_docx, english_pdf = build_english_study(payload, figures)
                    d1, d2 = st.columns(2)
                    with d1:
                        st.download_button(
                            "تنزيل تقرير Word ثنائي اللغة",
                            docx_report,
                            "sEMG_thesis_report_bilingual.docx",
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            use_container_width=True,
                        )
                    with d2:
                        st.download_button(
                            "تنزيل تقرير PDF ثنائي اللغة",
                            pdf_report,
                            "sEMG_thesis_report_bilingual.pdf",
                            "application/pdf",
                            use_container_width=True,
                        )
                    st.markdown("#### Brief study in English")
                    st.caption("A concise, results-based study with figures, methods, test metrics and limitations. The evidence files are bundled below.")
                    e1, e2 = st.columns(2)
                    with e1:
                        st.download_button(
                            "Download English study — Word",
                            english_docx,
                            "sEMG_brief_study_english.docx",
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            use_container_width=True,
                        )
                    with e2:
                        st.download_button(
                            "Download English study — PDF",
                            english_pdf,
                            "sEMG_brief_study_english.pdf",
                            "application/pdf",
                            use_container_width=True,
                        )
                    json_summary = {
                        "dataset": payload["dataset"],
                        "preprocessing": payload["preprocessing"],
                        "split": payload["split"],
                        "features": payload["features"],
                        "parameters": payload["parameters"],
                        "validation_metrics": payload["validation_metrics"],
                        "test_metrics": payload["test_metrics"],
                        "per_class": payload["per_class"],
                        "seed": payload["seed"],
                        "generated_at": payload["generated_at"],
                    }
                    st.download_button(
                        "تنزيل سجل التجربة JSON لإعادة الإنتاج",
                        json.dumps(json_summary, ensure_ascii=False, indent=2).encode("utf-8"),
                        "experiment_provenance.json",
                        "application/json",
                    )
                    figure_zip = io.BytesIO()
                    with zipfile.ZipFile(figure_zip, "w", zipfile.ZIP_DEFLATED) as archive:
                        for figure in figures:
                            archive.writestr(f"{figure['name']}.png", figure["png"])
                    st.download_button(
                        "تنزيل جميع الرسوم PNG بدقة 300 DPI",
                        figure_zip.getvalue(),
                        "semg_scientific_figures.zip",
                        "application/zip",
                    )
                    experiment_package = io.BytesIO()
                    with zipfile.ZipFile(experiment_package, "w", zipfile.ZIP_DEFLATED) as archive:
                        archive.writestr("study/sEMG_brief_study_english.docx", english_docx)
                        archive.writestr("study/sEMG_brief_study_english.pdf", english_pdf)
                        archive.writestr("report/sEMG_thesis_report_bilingual.docx", docx_report)
                        archive.writestr("report/sEMG_thesis_report_bilingual.pdf", pdf_report)
                        archive.writestr(
                            "data/feature_windows.csv",
                            st.session_state.get("saved_features", feature_frame).to_csv(index=False).encode("utf-8-sig"),
                        )
                        archive.writestr(
                            "results/final_test_predictions.csv",
                            result["predictions"].to_csv(index=False).encode("utf-8-sig"),
                        )
                        archive.writestr(
                            "results/validation_tuning.csv",
                            result["tuning"].to_csv(index=False).encode("utf-8-sig"),
                        )
                        archive.writestr(
                            "provenance/experiment_provenance.json",
                            json.dumps(json_summary, ensure_ascii=False, indent=2).encode("utf-8"),
                        )
                        for figure in figures:
                            archive.writestr(f"figures/{figure['name']}.png", figure["png"])
                    st.download_button(
                        "Download complete package — English study + figures + data + results",
                        experiment_package.getvalue(),
                        "sEMG_complete_experiment_package.zip",
                        "application/zip",
                        type="primary",
                        use_container_width=True,
                    )
                except Exception as exc:
                    st.error(f"تعذر إنشاء ملفات التقرير: {exc}")
else:
    st.markdown("""
<div class="empty-panel">
  <div class="empty-kicker">DATASET WORKSPACE / READY</div>
  <div class="empty-title">ابدأ من مصدر بياناتك</div>
  <p class="empty-copy">اختر صيغة الإشارة من لوحة الإعدادات. سيبدأ المختبر بفحص بنية الملفات ومعرّفات المشاركين، ثم يوجّهك لمراجعة الجودة والمعالجة قبل بناء الخصائص وتشغيل KNN وPNN. المدخلات: ملفات MAT وCSV الخام وZIP لمجموعات التسجيلات، أو CSV للخصائص المستخرجة.</p>
</div>
""", unsafe_allow_html=True)

with st.expander("تعريفات الخصائص والحدود المنهجية"):
    st.markdown(
        """
        **الخصائص:** MAV متوسط القيمة المطلقة، RMS الجذر التربيعي لمتوسط المربعات، WL طول الشكل الموجي،
        STD الانحراف المعياري، IEMG مجموع القيم المطلقة، VAR التباين، ZC عبور الصفر، وSSC تغيّر إشارة الميل.

        **الحدود:** لا يقرأ التطبيق بنية كل قاعدة MATLAB تلقائيًا دون مراجعة المتغيرات؛ يجب التأكد من معنى متغير
        الفئة ومعدل أخذ العينات ووحدة الإشارة وترتيب العينات. لا تُطبّق المرشحات تلقائيًا. لا تُستخدم مجموعة
        الاختبار لضبط المعلمات. لا يُعد تقسيم الصفوف بديلًا عن التقسيم حسب الشخص عندما يكون سؤال البحث هو
        التعميم على أشخاص جدد.
        """
    )
st.caption("sEMG Scientific Lab — نتائج قابلة للتتبع، مع فصل واضح بين البيانات المقاسة والبيانات الاصطناعية.")
