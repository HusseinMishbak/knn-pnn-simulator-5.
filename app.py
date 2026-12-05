import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

st.set_page_config(page_title="محاكي KNN وPNN", page_icon="🧪", layout="wide")
st.title("محاكي مشروع KNN وPNN")
st.caption("محاكاة تعليمية قابلة للتجربة. النتائج الاصطناعية لا تمثل نتائج sEMG الحقيقية.")

def pnn_predict(X_train, y_train, X_query, sigma, classes):
    """Gaussian Parzen class-density PNN; average kernel score per class."""
    preds = []
    scores_all = []
    for x in X_query:
        scores = []
        for cls in classes:
            samples = X_train[y_train == cls]
            d2 = np.sum((samples - x) ** 2, axis=1)
            score = np.mean(np.exp(-d2 / (2.0 * sigma ** 2)))
            scores.append(score)
        scores = np.asarray(scores)
        preds.append(classes[int(np.argmax(scores))])
        scores_all.append(scores)
    return np.asarray(preds), np.asarray(scores_all)

def make_synthetic(n_samples, n_classes, noise, random_state):
    centers = []
    for i in range(n_classes):
        angle = 2*np.pi*i/n_classes
        centers.append([2.4*np.cos(angle), 2.4*np.sin(angle)])
    X, y = make_blobs(n_samples=n_samples, centers=np.array(centers),
                      cluster_std=noise, random_state=random_state)
    return pd.DataFrame({"feature_1": X[:,0], "feature_2": X[:,1], "label": y})

def feature_extract_from_raw(df, label_col, subject_col=None, segment_col=None, window=200, step=100):
    """Extract basic time-domain features from contiguous recording segments."""
    excluded_cols = {label_col}
    if subject_col:
        excluded_cols.add(subject_col)
    if segment_col:
        excluded_cols.add(segment_col)
    numeric_cols = [c for c in df.select_dtypes(include=np.number).columns if c not in excluded_cols]
    if not numeric_cols:
        raise ValueError("لم أجد أعمدة رقمية لقنوات sEMG.")
    outputs = []
    # Segment/session/trial ID is strongly recommended to prevent windows crossing repetitions.
    group_cols = [label_col] + ([subject_col] if subject_col else []) + ([segment_col] if segment_col else [])
    # Keep groups in source order; users should ensure each group represents a continuous recording.
    for keys, group in df.groupby(group_cols, sort=False, dropna=False):
        vals = group[numeric_cols].to_numpy(dtype=float)
        if len(vals) < window:
            continue
        if not isinstance(keys, tuple):
            keys = (keys,)
        labels = dict(zip(group_cols, keys))
        for start in range(0, len(vals)-window+1, step):
            seg = vals[start:start+window]
            feats = {}
            for j, col in enumerate(numeric_cols):
                x = seg[:,j]
                feats[f"{col}_MAV"] = np.mean(np.abs(x))
                feats[f"{col}_RMS"] = np.sqrt(np.mean(x*x))
                feats[f"{col}_WL"] = np.sum(np.abs(np.diff(x)))
                feats[f"{col}_STD"] = np.std(x)
            feats.update(labels)
            feats["window_start"] = start
            outputs.append(feats)
    if not outputs:
        raise ValueError("لم يتم إنشاء نوافذ. قلّل طول النافذة أو تحقق من عدد العينات.")
    return pd.DataFrame(outputs)

with st.sidebar:
    st.header("إعدادات المحاكاة")
    mode = st.radio("مصدر البيانات", ["بيانات اصطناعية للتجربة", "ملف CSV بخصائص جاهزة", "ملف CSV بإشارات sEMG خام"])
    st.markdown("---")
    st.subheader("إعدادات النماذج")
    k = st.slider("قيمة K في KNN", 1, 25, 5)
    sigma = st.slider("معامل sigma في PNN", 0.05, 3.0, 0.65, 0.05)
    test_size = st.slider("نسبة الاختبار", 0.10, 0.40, 0.25, 0.05)
    random_state = st.number_input("رقم عشوائي ثابت لإعادة التجربة", 0, 99999, 17)

data = None
label_col = None
subject_col = None
if mode == "بيانات اصطناعية للتجربة":
    col1, col2, col3 = st.columns(3)
    with col1:
        n_samples = st.slider("عدد العينات", 120, 2000, 600, 60)
    with col2:
        n_classes = st.slider("عدد الفئات/الإيماءات", 2, 8, 3)
    with col3:
        noise = st.slider("تداخل الفئات (الضوضاء)", 0.25, 2.0, 0.8, 0.05)
    data = make_synthetic(n_samples, n_classes, noise, int(random_state))
    label_col = "label"
    st.info("هذه بيانات افتراضية من ميزتين؛ استخدمها لفهم البرنامج فقط، لا لكتابة نتائج المشروع النهائي.")
elif mode == "ملف CSV بخصائص جاهزة":
    uploaded = st.file_uploader("ارفع CSV: كل صف عينة، أعمدة الخصائص رقمية، وعمود واحد للفئة", type=["csv"])
    if uploaded:
        data = pd.read_csv(uploaded)
        label_col = st.selectbox("اختر عمود الفئة/الإيماءة", data.columns.tolist())
        subject_options = ["لا يوجد"] + [c for c in data.columns if c != label_col]
        subject_choice = st.selectbox("عمود الشخص (اختياري للفصل حسب الأشخاص)", subject_options)
        subject_col = None if subject_choice == "لا يوجد" else subject_choice
else:
    uploaded = st.file_uploader("ارفع CSV بإشارات خام: صف لكل عينة زمنية، أعمدة للقنوات، وعمود للإيماءة", type=["csv"])
    if uploaded:
        raw = pd.read_csv(uploaded)
        label_col = st.selectbox("عمود تسمية الإيماءة", raw.columns.tolist())
        subject_options = ["لا يوجد"] + [c for c in raw.columns if c != label_col]
        subject_choice = st.selectbox("عمود الشخص (اختياري)", subject_options)
        subject_col = None if subject_choice == "لا يوجد" else subject_choice
        segment_options = ["لا يوجد"] + [c for c in raw.columns if c not in [label_col, subject_col]]
        segment_choice = st.selectbox("عمود التسجيل/التكرار/المقطع (مهم لمنع دمج تسجيلات منفصلة)", segment_options)
        segment_col = None if segment_choice == "لا يوجد" else segment_choice
        window = st.number_input("طول النافذة (عدد العينات)", min_value=16, max_value=5000, value=200, step=16)
        overlap_pct = st.slider("تداخل النوافذ (%)", 0, 90, 50, 5)
        step = max(1, int(window * (1-overlap_pct/100)))
        try:
            data = feature_extract_from_raw(raw, label_col, subject_col, segment_col, int(window), step)
            label_col = label_col
            st.success(f"تم استخراج {len(data)} نافذة.")
        except Exception as e:
            st.error(str(e))

if data is not None and label_col:
    st.subheader("معاينة البيانات")
    st.dataframe(data.head(10), use_container_width=True)
    st.write(f"عدد الصفوف: {len(data)} | عدد الفئات: {data[label_col].nunique()}")

    excluded = [label_col, "window_start"]
    if subject_col and subject_col in data.columns:
        excluded.append(subject_col)
    feature_cols = [c for c in data.select_dtypes(include=np.number).columns if c not in excluded]
    if len(feature_cols) < 1:
        st.error("يجب أن يحتوي CSV على عمود رقمي واحد على الأقل للخصائص.")
        st.stop()

    # For subject-independent evaluation, hold out whole subjects when selected.
    if subject_col and st.checkbox("اختبار على أشخاص غير موجودين في التدريب (Subject-independent)", value=True):
        subjects = data[subject_col].dropna().unique()
        if len(subjects) < 2:
            st.error("يلزم وجود شخصين على الأقل لتنفيذ فصل الأشخاص.")
            st.stop()
        rng = np.random.default_rng(int(random_state))
        shuffled = rng.permutation(subjects)
        n_test_subjects = max(1, int(round(len(subjects)*test_size)))
        test_subjects = set(shuffled[:n_test_subjects])
        test_mask = data[subject_col].isin(test_subjects)
        train_df, test_df = data.loc[~test_mask], data.loc[test_mask]
        if train_df.empty or test_df.empty:
            st.error("تقسيم الأشخاص أنتج مجموعة تدريب أو اختبار فارغة.")
            st.stop()
        X_train = train_df[feature_cols].to_numpy(float)
        X_test = test_df[feature_cols].to_numpy(float)
        y_train_raw = train_df[label_col].to_numpy()
        y_test_raw = test_df[label_col].to_numpy()
    else:
        X = data[feature_cols].to_numpy(float)
        y = data[label_col].to_numpy()
        try:
            X_train, X_test, y_train_raw, y_test_raw = train_test_split(
                X, y, test_size=test_size, random_state=int(random_state), stratify=y
            )
        except ValueError as e:
            st.error(f"تعذر التقسيم الطبقي: {e}")
            st.stop()

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(y_train_raw.astype(str))
    # Drop test labels absent from training; flag the limitation.
    known = np.isin(y_test_raw.astype(str), encoder.classes_)
    if not known.all():
        st.warning("بعض فئات الاختبار غير موجودة في التدريب؛ ستُستبعد من حساب المقاييس.")
        X_test = X_test[known]
        y_test_raw = y_test_raw[known]
    y_test = encoder.transform(y_test_raw.astype(str))
    if len(np.unique(y_train)) < 2 or len(y_test) == 0:
        st.error("لا توجد فئات كافية في التدريب أو الاختبار.")
        st.stop()

    scaler = StandardScaler().fit(X_train)
    Xtr = scaler.transform(X_train)
    Xte = scaler.transform(X_test)

    k_eff = min(int(k), len(Xtr))
    knn = KNeighborsClassifier(n_neighbors=k_eff)
    knn.fit(Xtr, y_train)
    pred_knn = knn.predict(Xte)
    pred_pnn, _ = pnn_predict(Xtr, y_train, Xte, float(sigma), np.unique(y_train))

    knn_acc = accuracy_score(y_test, pred_knn)
    pnn_acc = accuracy_score(y_test, pred_pnn)
    knn_f1 = f1_score(y_test, pred_knn, average="macro", zero_division=0)
    pnn_f1 = f1_score(y_test, pred_pnn, average="macro", zero_division=0)

    st.subheader("النتائج")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("KNN Accuracy", f"{knn_acc:.3%}")
    m2.metric("PNN Accuracy", f"{pnn_acc:.3%}")
    m3.metric("KNN Macro-F1", f"{knn_f1:.3%}")
    m4.metric("PNN Macro-F1", f"{pnn_f1:.3%}")

    labels = np.arange(len(encoder.classes_))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred_knn, labels=labels),
                          display_labels=encoder.classes_).plot(ax=axes[0], colorbar=False, values_format="d")
    axes[0].set_title("KNN - Confusion Matrix")
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred_pnn, labels=labels),
                          display_labels=encoder.classes_).plot(ax=axes[1], colorbar=False, values_format="d")
    axes[1].set_title("PNN - Confusion Matrix")
    fig.tight_layout()
    st.pyplot(fig)

    report = pd.DataFrame({
        "Model": ["KNN", "PNN"],
        "Accuracy": [knn_acc, pnn_acc],
        "Macro-F1": [knn_f1, pnn_f1],
        "Parameters": [f"K={k_eff}", f"sigma={sigma}"]
    })
    st.dataframe(report, use_container_width=True)
    st.download_button("تحميل جدول النتائج CSV", report.to_csv(index=False).encode("utf-8-sig"),
                      file_name="knn_pnn_results.csv", mime="text/csv")

    st.subheader("تصدير ملخص التجربة")
    summary = f"""KNN and PNN experiment summary
Data mode: {mode}
Samples total: {len(data)}
Features: {', '.join(feature_cols)}
Classes: {', '.join(map(str, encoder.classes_))}
Train samples: {len(X_train)}
Test samples: {len(X_test)}
KNN: K={k_eff}, Accuracy={knn_acc:.4f}, Macro-F1={knn_f1:.4f}
PNN: sigma={sigma}, Accuracy={pnn_acc:.4f}, Macro-F1={pnn_f1:.4f}
Note: If synthetic mode was used, these are not real sEMG project results.
"""
    st.download_button("تحميل ملخص TXT", summary.encode("utf-8"),
                      file_name="experiment_summary.txt", mime="text/plain")
else:
    st.warning("اختر مصدر البيانات أو ارفع ملف CSV لبدء المحاكاة.")

st.markdown("---")
st.markdown("**تنبيه منهجي:** إذا كان الهدف التعميم على أشخاص جدد، استخدم فصل الأشخاص لا تقسيم النوافذ عشوائيًا. لا تسمح بتداخل نوافذ التدريب والاختبار من التسجيل نفسه، ولا تضبط K أو sigma باستخدام مجموعة الاختبار.")
