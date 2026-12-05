from __future__ import annotations

import io
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, ConfusionMatrixDisplay
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

from core import synthetic_data, pnn_predict, extract_features, split_data

st.set_page_config(page_title="مختبر KNN وPNN لإشارات sEMG", page_icon="🧪", layout="wide")
st.markdown("""
<style>
html, body, [class*="css"], .stApp { direction: rtl; text-align: right; }
[data-testid="stSidebar"] * { text-align: right; }
[data-testid="stMetricValue"] { direction: ltr; text-align: right; }
code, pre { direction: ltr; text-align: left; }
.block-container { padding-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)

st.title("🧪 مختبر التعرّف على إيماءات اليد باستخدام KNN وPNN")
st.write("بيئة تعليمية لتجربة تصنيف إيماءات اليد باستخدام خصائص إشارات العضلات السطحية (sEMG).")
st.warning("البيانات الافتراضية والملف التجريبي بيانات مصطنعة للتعلّم واختبار الواجهة فقط، وليست قياسات sEMG حقيقية.")

def csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8-sig")

def metrics(y, pred):
    return {
        "Accuracy": accuracy_score(y, pred),
        "Macro-F1": f1_score(y, pred, average="macro", zero_division=0),
        "Balanced accuracy": balanced_accuracy_score(y, pred),
    }

def show_matrices(y, knn, pnn, names, title):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, pred, name in [(axes[0], knn, "KNN"), (axes[1], pnn, "PNN")]:
        cm = confusion_matrix(y, pred, labels=np.arange(len(names)))
        ConfusionMatrixDisplay(cm, display_labels=names).plot(
            ax=ax, colorbar=False, cmap="Blues", values_format="d"
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.tick_params(axis="x", labelrotation=35)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with st.sidebar:
    st.header("مصدر البيانات")
    mode = st.radio("اختر طريقة الإدخال", [
        "بيانات افتراضية للتعلّم",
        "CSV بخصائص جاهزة",
        "CSV بإشارات sEMG خام",
    ])
    st.divider()
    st.header("تقسيم البيانات")
    test_size = st.slider("نسبة الاختبار النهائي", .10, .35, .20, .05)
    val_size = st.slider("نسبة التحقق", .10, .35, .20, .05)
    seed = int(st.number_input("رقم عشوائي لإعادة التجربة", 0, 999999, 17))
    if test_size + val_size >= .70:
        st.error("اجعل مجموع نسبتي التحقق والاختبار أقل من 70%.")
    st.caption("يُستخدم التدريب لتعلّم النماذج والتقييس، والتحقق لضبط المعلمات، والاختبار للتقييم النهائي.")
    st.divider()
    st.header("معلمات التصنيف")
    k = st.slider("عدد الجيران K في KNN", 1, 31, 5)
    sigma = st.slider("عرض نواة Gaussian (σ) في PNN", .05, 4.0, .70, .05)
    prior = st.selectbox("الاحتمال القبلي للفئات في PNN", ["متساوية", "حسب تكرار الفئة"])

frame = None
label_col = None
split_groups = []
metadata_cols = []
source = mode

if mode == "بيانات افتراضية للتعلّم":
    a, b, c = st.columns(3)
    with a:
        n = st.slider("عدد العينات الافتراضية", 120, 2400, 600, 60)
    with b:
        classes = st.slider("عدد الإيماءات", 2, 8, 3)
    with c:
        noise = st.slider("تداخل الفئات/الضوضاء", .2, 2.0, .75, .05)
    frame = synthetic_data(n, classes, noise, seed)
    label_col = "label"
    split_choice = st.selectbox("طريقة الفصل", ["عشوائي طبقي على مستوى العينات", "فصل حسب الشخص الافتراضي"])
    if split_choice == "فصل حسب الشخص الافتراضي":
        split_groups = ["subject_id"]
    st.info("الميزات الثلاث في هذا الوضع افتراضية، والغرض منها توضيح الخوارزميتين.")

elif mode == "CSV بخصائص جاهزة":
    upload = st.file_uploader("ارفع CSV: كل صف نافذة/عينة، والخصائص في أعمدة رقمية", type=["csv"])
    if upload is not None:
        try:
            frame = pd.read_csv(upload)
            if frame.empty:
                raise ValueError("الملف لا يحتوي صفوفًا.")
            label_col = st.selectbox("عمود الفئة/الإيماءة", frame.columns.tolist())
            candidates = [c for c in frame.columns if c != label_col]
            suggested = [c for c in candidates if any(x in c.lower() for x in
                         ["subject", "participant", "person", "record", "session", "trial", "segment"])]
            split_groups = st.multiselect(
                "أعمدة الفصل المستقل (اختياري)",
                candidates, default=suggested[:1],
                help="اختر subject/person للتعميم على أشخاص جدد، أو recording/trial لاختبار تسجيلات مستقلة.",
            )
            metadata_cols = split_groups
        except Exception as exc:
            st.error(f"تعذر قراءة الملف: {exc}")
            frame = None

else:
    upload = st.file_uploader(
        "ارفع CSV للإشارات الخام: صف لكل عينة زمنية وعمود لكل قناة sEMG", type=["csv"]
    )
    if upload is not None:
        try:
            raw = pd.read_csv(upload)
            label_col = st.selectbox("عمود اسم الإيماءة", raw.columns.tolist(), key="raw_label")
            identifiers = [c for c in raw.columns if c != label_col]
            default_ids = [c for c in identifiers if any(x in c.lower() for x in
                           ["subject", "participant", "person", "record", "session", "trial", "segment"])]
            extract_groups = st.multiselect(
                "معرّفات الشخص/التسجيل/التكرار لحماية حدود التسجيل",
                identifiers, default=default_ids,
                key="raw_extract_groups",
            )
            split_groups = st.multiselect(
                "أعمدة الفصل بين التدريب والتحقق والاختبار",
                extract_groups,
                default=[c for c in extract_groups if any(x in c.lower() for x in
                         ["subject", "participant", "person"])][:1],
                key="raw_split_groups",
                help="اختر subject لاختبار أشخاص لم يظهروا في التدريب. تبقى معرّفات التسجيل مستخدمة لمنع عبور حدود النوافذ.",
            )
            channels = st.multiselect(
                "قنوات sEMG الرقمية",
                [c for c in raw.select_dtypes(include=np.number).columns if c not in extract_groups],
                default=[c for c in raw.select_dtypes(include=np.number).columns if c not in extract_groups],
                key="raw_channels",
            )
            with st.expander("إعدادات استخراج الخصائص", expanded=True):
                x1, x2 = st.columns(2)
                with x1:
                    window = st.number_input("طول النافذة بالعينات", 16, 10000, 200, 16)
                with x2:
                    overlap = st.slider("تداخل النوافذ (%)", 0, 90, 50, 5)
                selected = st.multiselect(
                    "الخصائص الزمنية",
                    ["MAV", "RMS", "WL", "STD", "IEMG", "VAR", "ZC", "SSC"],
                    default=["MAV", "RMS", "WL", "STD"],
                )
                threshold = st.number_input("عتبة ZC وSSC بوحدة الإشارة", min_value=0.0, value=.01, step=.01)
            if not extract_groups:
                st.warning("حدد معرّف تسجيل/تكرار كي لا تعبر النوافذ بين تسجيلات منفصلة. تأكد أيضًا من ترتيب الصفوف زمنيًا.")
            if st.button("استخراج الخصائص", type="primary"):
                try:
                    step = max(1, int(round(window * (1-overlap/100))))
                    extracted = extract_features(
                        raw, label_col, channels, extract_groups, int(window), step,
                        selected, float(threshold),
                    )
                    st.session_state["extracted_features"] = extracted
                    st.session_state["extracted_label"] = label_col
                    st.session_state["extracted_split_groups"] = list(split_groups)
                    st.session_state["extracted_metadata"] = list(extract_groups)
                    st.success(f"اكتمل استخراج الخصائص: {len(extracted)} نافذة.")
                except Exception as exc:
                    st.error(f"تعذر استخراج الخصائص: {exc}")
            if "extracted_features" in st.session_state:
                frame = st.session_state["extracted_features"]
                label_col = st.session_state["extracted_label"]
                split_groups = st.session_state["extracted_split_groups"]
                metadata_cols = st.session_state["extracted_metadata"]
        except Exception as exc:
            st.error(f"تعذر قراءة الملف: {exc}")
            frame = None

if frame is None or label_col is None:
    st.subheader("كيف تستخدم المختبر؟")
    st.markdown(
        "1. ابدأ بالبيانات الافتراضية لاستكشاف تأثير K وσ.\\n"
        "2. ارفع CSV بخصائص جاهزة، أو CSV بالإشارات الخام.\\n"
        "3. اختر معرّف الشخص أو التسجيل عند توفره لمنع تسرب النوافذ.\\n"
        "4. استخدم مجموعة التحقق لاختيار المعلمات، ثم اضغط زر الاختبار النهائي مرة واحدة."
    )
    st.stop()

st.subheader("معاينة البيانات")
st.dataframe(frame.head(10), use_container_width=True)
c1, c2, c3 = st.columns(3)
c1.metric("عدد الصفوف", f"{len(frame):,}")
c2.metric("عدد الفئات", str(frame[label_col].nunique()))
c3.metric("أعمدة الفصل", str(len(split_groups)))

exclude = [label_col, "window_start", *split_groups, *metadata_cols]
features = [c for c in frame.select_dtypes(include=np.number).columns if c not in exclude]
if not features:
    st.error("لم يتم العثور على خصائص رقمية. راجع ملف البيانات واختيارات الأعمدة.")
    st.stop()

if split_groups:
    st.info("سيتم إبقاء كل شخص/تسجيل محدد في قسم واحد فقط (تدريب أو تحقق أو اختبار).")
else:
    st.warning("تقسيم طبقي على مستوى الصفوف. عند استخدام نوافذ متداخلة، اختر عمود الشخص أو التسجيل لتجنّب تسرب المعلومات.")

try:
    train_df, val_df, test_df = split_data(
        frame, features, label_col, split_groups,
        float(test_size), float(val_size), seed,
    )
except Exception as exc:
    st.error(f"تعذر تقسيم البيانات: {exc}")
    st.stop()

total = len(train_df) + len(val_df) + len(test_df)
st.subheader("توزيع البيانات")
st.dataframe(pd.DataFrame({
    "المجموعة": ["التدريب", "التحقق", "الاختبار النهائي"],
    "عدد الصفوف": [len(train_df), len(val_df), len(test_df)],
    "النسبة": [len(train_df)/total, len(val_df)/total, len(test_df)/total],
}), use_container_width=True)
if total < len(frame):
    st.caption(f"تم استبعاد {len(frame)-total} صفوف تحتوي قيمًا ناقصة أو غير صالحة.")

try:
    encoder = LabelEncoder()
    y_train = encoder.fit_transform(train_df[label_col].astype(str))
    y_val = encoder.transform(val_df[label_col].astype(str))
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[features].to_numpy(float))
    X_val = scaler.transform(val_df[features].to_numpy(float))
    k_eff = min(k, len(X_train))
    knn = KNeighborsClassifier(n_neighbors=k_eff, weights="uniform")
    knn.fit(X_train, y_train)
    pred_knn_val = knn.predict(X_val)
    pred_pnn_val, prob_pnn_val = pnn_predict(
        X_train, y_train, X_val, sigma, np.arange(len(encoder.classes_)), prior
    )
except Exception as exc:
    st.error(f"تعذر تدريب النماذج: {exc}")
    st.stop()

names = encoder.classes_
m_knn = metrics(y_val, pred_knn_val)
m_pnn = metrics(y_val, pred_pnn_val)
st.divider()
st.subheader("نتائج مجموعة التحقق — اضبط المعلمات هنا")
st.caption("مجموعة التحقق مخصصة لاختيار K وσ. لا تستخدم مجموعة الاختبار لهذا الغرض.")
st.dataframe(pd.DataFrame([
    {"النموذج": "KNN", **m_knn, "المعلمات": f"K={k_eff}"},
    {"النموذج": "PNN", **m_pnn, "المعلمات": f"σ={sigma:.2f}؛ prior={prior}"},
]), use_container_width=True)
m1, m2, m3, m4 = st.columns(4)
m1.metric("KNN Accuracy", f"{m_knn['Accuracy']:.2%}")
m2.metric("PNN Accuracy", f"{m_pnn['Accuracy']:.2%}")
m3.metric("KNN Macro-F1", f"{m_knn['Macro-F1']:.2%}")
m4.metric("PNN Macro-F1", f"{m_pnn['Macro-F1']:.2%}")
show_matrices(y_val, pred_knn_val, pred_pnn_val, names, "Validation")

validation_predictions = pd.DataFrame({
    "الفئة_الحقيقية": names[y_val],
    "تنبؤ_KNN": names[pred_knn_val],
    "تنبؤ_PNN": names[pred_pnn_val],
    "ثقة_PNN": np.max(prob_pnn_val, axis=1),
})
st.download_button(
    "تنزيل تنبؤات التحقق CSV", csv_bytes(validation_predictions),
    "validation_predictions.csv", "text/csv",
)

st.divider()
st.subheader("الاختبار النهائي")
st.write("بعد تثبيت K وσ بالاعتماد على Validation، شغّل اختبارًا نهائيًا على بيانات لم تُستخدم في اختيار المعلمات.")
if st.button("اعتماد المعلمات وإجراء الاختبار النهائي", type="primary"):
    y_test = encoder.transform(test_df[label_col].astype(str))
    X_test = scaler.transform(test_df[features].to_numpy(float))
    pred_knn_test = knn.predict(X_test)
    pred_pnn_test, prob_pnn_test = pnn_predict(
        X_train, y_train, X_test, sigma, np.arange(len(names)), prior
    )
    tm_knn = metrics(y_test, pred_knn_test)
    tm_pnn = metrics(y_test, pred_pnn_test)
    st.success("تم تقييم النموذج على مجموعة الاختبار النهائية.")
    st.write(f"المعلمات المستخدمة: K={k_eff}، σ={sigma:.2f}، prior={prior}")
    st.dataframe(pd.DataFrame([
        {"النموذج": "KNN", **tm_knn},
        {"النموذج": "PNN", **tm_pnn},
    ]), use_container_width=True)
    show_matrices(y_test, pred_knn_test, pred_pnn_test, names, "Final Test")
    final_predictions = pd.DataFrame({
        "الفئة_الحقيقية": names[y_test],
        "تنبؤ_KNN": names[pred_knn_test],
        "تنبؤ_PNN": names[pred_pnn_test],
        "ثقة_PNN": np.max(prob_pnn_test, axis=1),
    })
    st.download_button(
        "تنزيل تنبؤات الاختبار CSV", csv_bytes(final_predictions),
        "final_test_predictions.csv", "text/csv",
    )
    report = (
        "ملخص تجربة KNN وPNN\n"
        f"المصدر: {source}\nعدد العينات المستخدمة: {total}\n"
        f"الخصائص: {', '.join(features)}\nالفئات: {', '.join(names)}\n"
        f"مجموعات الفصل: {', '.join(split_groups) if split_groups else 'تقسيم طبقي على مستوى الصفوف'}\n"
        f"KNN: K={k_eff}, Accuracy={tm_knn['Accuracy']:.5f}, Macro-F1={tm_knn['Macro-F1']:.5f}\n"
        f"PNN: sigma={sigma:.3f}, prior={prior}, Accuracy={tm_pnn['Accuracy']:.5f}, Macro-F1={tm_pnn['Macro-F1']:.5f}\n"
        "تنبيه: لا تضبط المعلمات باستخدام مجموعة الاختبار. البيانات الافتراضية ليست قياسات حقيقية.\n"
    )
    st.download_button("تنزيل ملخص التجربة TXT", report.encode("utf-8"), "experiment_summary.txt", "text/plain")

with st.expander("شرح مختصر للخصائص الزمنية"):
    st.markdown(
        "- **MAV:** متوسط القيمة المطلقة للإشارة.\n"
        "- **RMS:** الجذر التربيعي لمتوسط مربعات الإشارة.\n"
        "- **WL:** مجموع الفروق المطلقة بين العينات المتتالية.\n"
        "- **STD:** الانحراف المعياري.\n"
        "- **IEMG:** مجموع القيم المطلقة.\n"
        "- **VAR:** التباين.\n"
        "- **ZC:** عدد عبور الصفر وفق عتبة.\n"
        "- **SSC:** عدد تغيّر اتجاه الميل وفق عتبة."
    )
with st.expander("المنهجية والحدود"):
    st.markdown(
        "1. KNN يعتمد تصويت أقرب K عينات بعد تقييس الخصائص.\n"
        "2. PNN يستخدم نواة Gaussian/Parzen؛ وتتحكم σ في عرض النواة.\n"
        "3. يتعلم StandardScaler من التدريب فقط، ثم يطبق على التحقق والاختبار.\n"
        "4. لا يطبق هذا الإصدار Band-pass أو Notch filtering أو إزالة artifacts تلقائيًا.\n"
        "5. يجب ترتيب الإشارات زمنيًا واختيار معرّف مستقل لكل تسجيل حتى لا تتجاوز النوافذ حدوده.\n"
        "6. اختر K وσ باستخدام Validation فقط. لا تعاود ضبطهما بناءً على Test.\n"
        "7. البيانات الافتراضية وملف العينة لا تصلح نتائجها للاستنتاجات العلمية عن sEMG."
    )
st.caption("محاكي تعليمي — راجع README_AR.md لتعليمات إعداد البيانات والاستخدام العلمي.")
