"""Core algorithms for the educational KNN/PNN sEMG simulator."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split


def synthetic_data(n_samples=600, n_classes=3, noise=0.8, random_state=17):
    """Clearly synthetic data for software demonstrations, never empirical evidence."""
    if n_classes < 2 or n_classes > 8 or n_samples < n_classes * 3:
        raise ValueError("عدد العينات أو الفئات غير صالح.")
    rng = np.random.default_rng(random_state)
    y = np.resize(np.arange(n_classes), n_samples)
    rng.shuffle(y)
    centers = np.array([[2.8*np.cos(2*np.pi*i/n_classes),
                         2.8*np.sin(2*np.pi*i/n_classes), 1.0+0.35*i]
                        for i in range(n_classes)])
    X = np.vstack([centers[c] + rng.normal(0, noise, 3) for c in y])
    return pd.DataFrame({
        "MAV_demo": X[:, 0], "RMS_demo": X[:, 1], "WL_demo": X[:, 2],
        "label": [f"gesture_{c+1}" for c in y],
        "subject_id": [f"S{i%12+1:02d}" for i in range(n_samples)],
    })


def _logsumexp(a, axis=1):
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m + np.log(np.sum(np.exp(a-m), axis=axis, keepdims=True)), axis=axis)


def pnn_predict(X_train, y_train, X_query, sigma, classes=None, prior="متساوية"):
    """Gaussian Parzen PNN with stable log-density calculations and batching."""
    X_train = np.asarray(X_train, float)
    X_query = np.asarray(X_query, float)
    y_train = np.asarray(y_train)
    if sigma <= 0 or X_train.ndim != 2 or X_query.ndim != 2:
        raise ValueError("تحقق من أبعاد الخصائص وقيمة sigma.")
    if X_train.shape[1] != X_query.shape[1] or len(X_train) != len(y_train):
        raise ValueError("أبعاد بيانات التدريب والاستعلام غير متطابقة.")
    if not np.isfinite(X_train).all() or not np.isfinite(X_query).all():
        raise ValueError("توجد قيم غير منتهية في الخصائص.")
    classes = np.asarray(sorted(np.unique(y_train)) if classes is None else classes)
    groups = [X_train[y_train == c] for c in classes]
    if any(len(g) == 0 for g in groups):
        raise ValueError("توجد فئة بلا عينات تدريب.")
    batch_size = max(1, min(128, 1_000_000 // max(len(g) for g in groups)))
    all_scores = []
    for start in range(0, len(X_query), batch_size):
        q = X_query[start:start+batch_size]
        qn = np.sum(q*q, axis=1, keepdims=True)
        scores = []
        for g in groups:
            d2 = qn + np.sum(g*g, axis=1)[None, :] - 2*q@g.T
            np.maximum(d2, 0, out=d2)
            log_density = _logsumexp(-d2/(2*sigma*sigma), axis=1) - np.log(len(g))
            log_prior = np.log(len(g)/len(y_train)) if prior == "حسب تكرار الفئة" else -np.log(len(classes))
            scores.append(log_density + log_prior)
        all_scores.append(np.column_stack(scores))
    z = np.vstack(all_scores)
    probabilities = np.exp(z - _logsumexp(z, axis=1)[:, None])
    return classes[np.argmax(z, axis=1)], probabilities


def _contiguous_runs(frame: pd.DataFrame, columns: list[str], order_col: str | None = None):
    """Yield contiguous runs; do not merge repeated labels from separate events."""
    if len(frame) == 0:
        return
    keys = frame[columns].astype(str).fillna("<NA>").to_numpy()
    breaks = np.any(keys[1:] != keys[:-1], axis=1)
    if order_col and order_col in frame:
        order = pd.to_numeric(frame[order_col], errors="coerce").to_numpy()
        breaks |= np.diff(order) != 1
    starts = np.r_[0, np.flatnonzero(breaks) + 1]
    ends = np.r_[starts[1:], len(frame)]
    for start, end in zip(starts, ends):
        yield int(start), int(end)


def extract_features(raw, label_col, channel_cols, boundary_cols=(), window=200, step=100,
                     selected=("MAV", "RMS", "WL", "STD"), threshold=0.01,
                     order_col=None):
    """Extract time-domain features without crossing label or recording boundaries."""
    allowed = {"MAV", "RMS", "WL", "STD", "MAD", "IEMG", "VAR", "ZC", "SSC"}
    if not channel_cols or window < 2 or step < 1 or not selected or set(selected)-allowed:
        raise ValueError("تحقق من القنوات وطول النافذة والخصائص المختارة.")
    required = [label_col, *boundary_cols, *channel_cols]
    if order_col is not None:
        if order_col not in raw.columns:
            raise ValueError(f"عمود ترتيب العينات غير موجود: {order_col}")
        if order_col not in required:
            required.append(order_col)
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError("أعمدة غير موجودة: " + ", ".join(missing))
    frame = raw[required].copy()
    if order_col is not None:
        frame["_source_order"] = pd.to_numeric(frame[order_col], errors="coerce")
    else:
        frame["_source_order"] = np.arange(len(raw), dtype=np.int64)
    frame["_source_order"] = frame["_source_order"].astype(float)
    for c in channel_cols:
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    frame = frame.dropna(subset=required + ["_source_order"]).reset_index(drop=True)
    if frame.empty:
        raise ValueError("لا توجد صفوف صالحة بعد تنظيف القيم المفقودة.")
    grouping = [label_col, *[c for c in boundary_cols if c != label_col]]
    output = []
    for run_start, run_end in _contiguous_runs(frame, grouping, "_source_order"):
        run = frame.iloc[run_start:run_end]
        seg_values = run[channel_cols].to_numpy(float)
        meta = {c: run.iloc[0][c] for c in grouping}
        order_offset = int(run.iloc[0]["_source_order"])
        for start in range(0, len(seg_values)-window+1, step):
            row = dict(meta)
            row["window_start"] = order_offset + start
            row["window_end"] = order_offset + start + window
            segment = seg_values[start:start+window]
            for j, channel in enumerate(channel_cols):
                x = segment[:, j]
                dx = np.diff(x)
                ax = np.abs(x)
                if "MAV" in selected:
                    row[f"{channel}_MAV"] = float(np.mean(ax))
                if "RMS" in selected:
                    row[f"{channel}_RMS"] = float(np.sqrt(np.mean(x*x)))
                if "WL" in selected:
                    row[f"{channel}_WL"] = float(np.sum(np.abs(dx)))
                if "STD" in selected:
                    row[f"{channel}_STD"] = float(np.std(x, ddof=1))
                if "MAD" in selected:
                    row[f"{channel}_MAD"] = float(np.mean(np.abs(x - np.mean(x))))
                if "IEMG" in selected:
                    row[f"{channel}_IEMG"] = float(np.sum(ax))
                if "VAR" in selected:
                    row[f"{channel}_VAR"] = float(np.var(x, ddof=1))
                if "ZC" in selected:
                    row[f"{channel}_ZC"] = int(np.sum((x[:-1]*x[1:] < 0) &
                        (np.abs(dx) >= threshold)))
                if "SSC" in selected:
                    row[f"{channel}_SSC"] = int(np.sum((dx[:-1]*dx[1:] < 0) &
                        (np.minimum(np.abs(dx[:-1]), np.abs(dx[1:])) >= threshold)))
            output.append(row)
    if not output:
        raise ValueError("لم تُنشأ نوافذ؛ قلّل طول النافذة أو تحقق من أطوال المقاطع المتصلة.")
    return pd.DataFrame(output)


def split_data(df, features, label, groups=(), test_size=.2, validation_size=.2, seed=17, attempts=200):
    """Create train/validation/test partitions; never split a selected group."""
    if test_size <= 0 or validation_size <= 0 or test_size+validation_size >= .7:
        raise ValueError("مجموع نسبتي التحقق والاختبار يجب أن يكون أقل من 70%.")
    required = [*features, label, *groups]
    clean = df[required].copy().replace([np.inf, -np.inf], np.nan).dropna(subset=required)
    clean[label] = clean[label].astype(str)
    y = clean[label].to_numpy()
    classes = set(np.unique(y))
    if len(classes) < 2:
        raise ValueError("يلزم وجود فئتين على الأقل.")
    X = clean[list(features)].to_numpy(float)
    if not groups:
        try:
            a, test = train_test_split(np.arange(len(clean)), test_size=test_size,
                                       random_state=seed, stratify=y)
            train, val = train_test_split(a, test_size=validation_size/(1-test_size),
                                          random_state=seed+1, stratify=y[a])
        except ValueError as exc:
            raise ValueError("العينات قليلة أو غير متوازنة للتقسيم الطبقي: " + str(exc))
    else:
        person_cols = [
            c for c in groups
            if any(token in str(c).lower() for token in ("subject", "subj", "participant", "person"))
        ]
        if person_cols:
            # When a person identifier is present, keep the entire person in one
            # partition even if additional recording/trial columns were selected.
            group_frame = clean[[person_cols[0]]].astype(str).fillna("<NA>")
        else:
            group_frame = clean[list(groups)].astype(str).fillna("<NA>")
        group_ids = group_frame.iloc[:, 0].to_numpy() if group_frame.shape[1] == 1 else group_frame.agg("¦".join, axis=1).to_numpy()
        if len(np.unique(group_ids)) < 3:
            raise ValueError("التقسيم بحسب المجموعات يتطلب ثلاث مجموعات مستقلة على الأقل.")
        found = None
        for i in range(attempts):
            a, test = next(GroupShuffleSplit(n_splits=1, test_size=test_size,
                                             random_state=seed+i).split(X, y, group_ids))
            tr, va = next(GroupShuffleSplit(n_splits=1, test_size=validation_size/(1-test_size),
                                            random_state=seed+1000+i).split(X[a], y[a], group_ids[a]))
            train, val = a[tr], a[va]
            if all(set(np.unique(y[ix])) == classes for ix in (train, val, test)):
                found = train, val, test
                break
        if found is None:
            raise ValueError("تعذر إنشاء تقسيم يحافظ على جميع الفئات في الأقسام الثلاثة مع فصل المجموعات. راجع توزيع البيانات.")
        train, val, test = found
    return clean.iloc[train].copy(), clean.iloc[val].copy(), clean.iloc[test].copy()
