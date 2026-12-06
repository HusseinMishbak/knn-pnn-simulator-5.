"""Train/validation/test experiment pipeline with validation-only tuning."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_recall_fscore_support,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

from core import pnn_predict


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Macro-F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "Balanced accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def _per_class(y_true, y_pred, labels, class_names) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        str(name): {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1-score": float(f1[i]),
            "support": int(support[i]),
        }
        for i, name in enumerate(class_names)
    }


def _validate_partition(train_df, val_df, test_df, feature_cols, label_col):
    for name, part in (("train", train_df), ("validation", val_df), ("test", test_df)):
        if part.empty:
            raise ValueError(f"قسم {name} فارغ.")
        missing = [c for c in [*feature_cols, label_col] if c not in part]
        if missing:
            raise ValueError(f"أعمدة غير موجودة في {name}: {', '.join(missing)}")
        values = part[feature_cols].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"توجد قيم غير منتهية في خصائص قسم {name}.")
    classes = set(train_df[label_col].astype(str))
    if len(classes) < 2:
        raise ValueError("يلزم وجود فئتين على الأقل في التدريب.")
    for name, part in (("validation", val_df), ("test", test_df)):
        if set(part[label_col].astype(str)) != classes:
            raise ValueError(f"يجب أن يحتوي قسم {name} على جميع فئات التدريب. أعد تقسيم البيانات أو راجع الفئات والمجموعات.")



def _group_bootstrap_intervals(y_true, pred_knn, pred_pnn, labels, groups, seed, replicates=1000):
    """Cluster bootstrap intervals; return unavailable if independent groups are absent."""
    if groups is None:
        return {"available": False, "reason": "No confirmed independent group IDs were supplied; window-level intervals are not reported."}
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        return {"available": False, "reason": "At least two independent test groups are required."}
    y_true = np.asarray(y_true)
    predictions = {"KNN": np.asarray(pred_knn), "PNN": np.asarray(pred_pnn)}
    indices = {group: np.flatnonzero(groups == group) for group in unique_groups}
    rng = np.random.default_rng(seed)
    scores = {model: {"Macro-F1": [], "Balanced accuracy": []} for model in predictions}
    for _ in range(replicates):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([indices[group] for group in sampled])
        yt = y_true[idx]
        for model, yp_all in predictions.items():
            yp = yp_all[idx]
            recalls = precision_recall_fscore_support(yt, yp, labels=labels, zero_division=0)[1]
            scores[model]["Macro-F1"].append(float(f1_score(
                yt, yp, labels=labels, average="macro", zero_division=0
            )))
            scores[model]["Balanced accuracy"].append(float(np.mean(recalls)))
    return {
        "available": True, "method": "cluster bootstrap by independent group",
        "confidence_level": 0.95, "groups": int(len(unique_groups)),
        "replicates": int(replicates),
        "intervals": {
            model: {
                metric: [float(np.quantile(values, .025)), float(np.quantile(values, .975))]
                for metric, values in metrics.items()
            }
            for model, metrics in scores.items()
        },
    }

def run_experiment(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str,
    knn_k: int = 5,
    pnn_sigma: float = 0.7,
    pnn_prior: str = "متساوية",
    auto_tune: bool = True,
    seed: int = 17,
    group_columns: list[str] | None = None,
) -> dict:
    """Tune K and sigma on validation only, then evaluate the untouched test set."""
    if not feature_cols:
        raise ValueError("اختر خاصية رقمية واحدة على الأقل.")
    _validate_partition(train_df, validation_df, test_df, feature_cols, label_col)

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(train_df[label_col].astype(str))
    y_val = encoder.transform(validation_df[label_col].astype(str))
    y_test = encoder.transform(test_df[label_col].astype(str))
    class_ids = np.arange(len(encoder.classes_))
    class_names = [str(x) for x in encoder.classes_]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols].to_numpy(dtype=float))
    X_val = scaler.transform(validation_df[feature_cols].to_numpy(dtype=float))
    X_test = scaler.transform(test_df[feature_cols].to_numpy(dtype=float))

    tuning_rows = []
    if auto_tune:
        k_candidates = sorted({x for x in (1, 3, 5, 7, 9, 11, 15, 21, 31) if x <= len(X_train)})
        sigma_candidates = [0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
    else:
        k_candidates = [max(1, min(int(knn_k), len(X_train)))]
        sigma_candidates = [float(pnn_sigma)]
    if not k_candidates:
        k_candidates = [1]

    best_k, best_knn_val_f1 = None, -1.0
    best_knn_model = None
    for candidate in k_candidates:
        model = KNeighborsClassifier(n_neighbors=candidate, weights="uniform")
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        score = float(f1_score(y_val, pred, average="macro", zero_division=0))
        tuning_rows.append({"model": "KNN", "parameter": f"K={candidate}", "validation_macro_f1": score})
        if score > best_knn_val_f1:
            best_k, best_knn_val_f1, best_knn_model = candidate, score, model

    best_sigma, best_pnn_val_f1 = None, -1.0
    best_pnn_pred_val = None
    for candidate in sigma_candidates:
        pred, _ = pnn_predict(
            X_train, y_train, X_val, candidate, class_ids, pnn_prior
        )
        score = float(f1_score(y_val, pred, average="macro", zero_division=0))
        tuning_rows.append({"model": "PNN", "parameter": f"sigma={candidate:g}", "validation_macro_f1": score})
        if score > best_pnn_val_f1:
            best_sigma, best_pnn_val_f1, best_pnn_pred_val = candidate, score, pred

    assert best_knn_model is not None and best_sigma is not None
    pred_knn_val = best_knn_model.predict(X_val)
    pred_pnn_val, prob_pnn_val = pnn_predict(
        X_train, y_train, X_val, best_sigma, class_ids, pnn_prior
    )

    # Hyperparameters are fixed using validation only. Refit transforms and models on
    # train+validation, then evaluate once on the untouched test partition.
    fit_df = pd.concat([train_df, validation_df], ignore_index=True)
    y_fit = encoder.transform(fit_df[label_col].astype(str))
    scaler = StandardScaler()
    X_fit = scaler.fit_transform(fit_df[feature_cols].to_numpy(dtype=float))
    X_test = scaler.transform(test_df[feature_cols].to_numpy(dtype=float))
    final_knn_model = KNeighborsClassifier(n_neighbors=int(best_k), weights="uniform")
    final_knn_model.fit(X_fit, y_fit)
    pred_knn_test = final_knn_model.predict(X_test)
    prob_knn_test = final_knn_model.predict_proba(X_test)
    pred_pnn_test, prob_pnn_test = pnn_predict(
        X_fit, y_fit, X_test, best_sigma, class_ids, pnn_prior
    )

    val_metrics = {
        "KNN": _metrics(y_val, pred_knn_val),
        "PNN": _metrics(y_val, pred_pnn_val),
    }
    test_metrics = {
        "KNN": _metrics(y_test, pred_knn_test),
        "PNN": _metrics(y_test, pred_pnn_test),
    }
    per_class = {
        "KNN": _per_class(y_test, pred_knn_test, class_ids, class_names),
        "PNN": _per_class(y_test, pred_pnn_test, class_ids, class_names),
    }
    confusions = {
        "KNN": confusion_matrix(y_test, pred_knn_test, labels=class_ids).tolist(),
        "PNN": confusion_matrix(y_test, pred_pnn_test, labels=class_ids).tolist(),
    }
    predictions = pd.DataFrame({
        "true_label": encoder.inverse_transform(y_test),
        "KNN_prediction": encoder.inverse_transform(pred_knn_test),
        "PNN_prediction": encoder.inverse_transform(pred_pnn_test),
        "KNN_confidence": np.max(prob_knn_test, axis=1),
        "PNN_confidence": np.max(prob_pnn_test, axis=1),
    })
    val_predictions = pd.DataFrame({
        "true_label": encoder.inverse_transform(y_val),
        "KNN_prediction": encoder.inverse_transform(pred_knn_val),
        "PNN_prediction": encoder.inverse_transform(pred_pnn_val),
        "KNN_confidence": np.max(best_knn_model.predict_proba(X_val), axis=1),
        "PNN_confidence": np.max(prob_pnn_val, axis=1),
    })
    return {
        "classes": class_names,
        "class_ids": class_ids.tolist(),
        "parameters": {
            "knn_k": int(best_k),
            "pnn_sigma": float(best_sigma),
            "pnn_prior": pnn_prior,
            "auto_tune": bool(auto_tune),
        },
        "tuning": pd.DataFrame(tuning_rows),
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "per_class": per_class,
        "confusion_matrices": confusions,
        "predictions": predictions,
        "validation_predictions": val_predictions,
        "group_confidence_intervals": _group_bootstrap_intervals(
            y_test, pred_knn_test, pred_pnn_test, class_ids,
            test_df[group_columns].astype(str).agg("¦".join, axis=1).to_numpy()
            if group_columns and all(c in test_df for c in group_columns) else None,
            seed,
        ),
        "evaluation_note": "Hyperparameters selected on validation; final scaler and models refit on train+validation; test held out.",
        "y_test_encoded": y_test,
        "knn_probabilities": prob_knn_test,
        "pnn_probabilities": prob_pnn_test,
        "seed": int(seed),
        "scaler": scaler,
        "encoder": encoder,
    }

