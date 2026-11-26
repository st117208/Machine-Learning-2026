"""
st117208 - Задача 2 (30.09.2026)
Вариант 12: "Поиск радиопульсаров"
UCI HTRU2 Data Set - бинарная классификация пульсар vs RFI/шум.

Полный воспроизводимый конвейер согласно требованиям задачи 2:
  * EDA: распределение классов, предметные графики, корреляционная матрица;
  * DummyClassifier (база), логистическая регрессия, kNN, SVM (RBF),
    DecisionTree, RandomForest, HistGradientBoostingClassifier;
  * масштабирование внутри Pipeline для kNN/SVM/линейной модели;
  * эксперименты с деревьями (переобучение), лесом (n_estimators), бустингом (learning_rate);
  * GridSearchCV (только на обучающей части, метрика F1);
  * метрики: accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC;
  * матрицы ошибок, ROC- и PR-кривые, метрики vs порог, перестановочная важность;
  * сборка report.html (воспроизводимый отчёт). PDF не выпускается.

Запуск:  python src/analysis.py   а затем   python src/make_report.py
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Пути и константы
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TARGET_RECALL = 0.95
np.random.seed(RANDOM_STATE)

FEATURE_NAMES = [
    "Mean_integrated_profile",
    "Std_integrated_profile",
    "Kurtosis_integrated_profile",
    "Skewness_integrated_profile",
    "Mean_DM-SNR_curve",
    "Std_DM-SNR_curve",
    "Kurtosis_DM-SNR_curve",
    "Skewness_DM-SNR_curve",
]
FEATURE_NAMES_RU = [
    "Среднее интегрированного профиля",
    "Стд. отклонение интегрированного профиля",
    "Куртозис интегрированного профиля",
    "Асимметрия интегрированного профиля",
    "Среднее кривой DM–SNR",
    "Стд. отклонение кривой DM–SNR",
    "Куртозис кривой DM–SNR",
    "Асимметрия кривой DM–SNR",
]

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 150,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.autolayout": False,
    }
)


def savefig(fig, fname, top_pad=0.92):
    """Сохранение фигуры с однородными отступами, чтобы заголовок не выезжал за кадр."""
    fig.tight_layout(rect=[0, 0, 1, top_pad])
    fig.savefig(FIG_DIR / fname, bbox_inches="tight", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Данные
# ----------------------------------------------------------------------------


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA_DIR / "htru2.csv", header=None)
    X = df.iloc[:, :8].copy()
    X.columns = FEATURE_NAMES
    y = df.iloc[:, 8].astype(int)
    return X, y


def split_data(X: pd.DataFrame, y: pd.Series):
    return train_test_split(X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)


# ----------------------------------------------------------------------------
# EDA
# ----------------------------------------------------------------------------


def run_eda(X: pd.DataFrame, y: pd.Series) -> dict:
    counts = y.value_counts().sort_index()
    shares = y.value_counts(normalize=True).sort_index()
    dist = pd.DataFrame({"count": counts, "share": shares})
    dist.index = dist.index.map({0: "не пульсар (RFI/шум)", 1: "пульсар"})
    dist.to_csv(RES_DIR / "class_distribution.csv", encoding="utf-8-sig")

    X.describe().T.to_csv(RES_DIR / "descriptive_stats.csv", encoding="utf-8-sig")
    pd.concat(
        [X[y == 0].describe().T.add_suffix("_neg"), X[y == 1].describe().T.add_suffix("_pos")],
        axis=1,
    ).to_csv(RES_DIR / "descriptive_by_class.csv", encoding="utf-8-sig")

    # 01 — распределение классов
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    labels = ["Не пульсар (RFI/шум)", "Пульсар"]
    colors = ["#4c72b0", "#dd8452"]
    bars = ax.bar(labels, counts.values, color=colors, width=0.55)
    ymax = counts.values.max()
    ax.set_ylim(0, ymax * 1.22)
    for b, c in zip(bars, counts.values):
        s = shares.iloc[0] if c == counts.iloc[0] else shares.iloc[1]
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + ymax * 0.03,
            f"{c:,}\n({s:.1%})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("Число объектов")
    ax.set_title("Распределение классов (пульсар = 1, RFI/шум = 0)")
    savefig(fig, "01_class_distribution.png")

    # 02 — два предмельно интерпретируемых признака цветом по классу
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8))
    pairs = [
        (FEATURE_NAMES[0], FEATURE_NAMES[1], FEATURE_NAMES_RU[0], FEATURE_NAMES_RU[1],
         "Интегрированный профиль: среднее vs std. отклонение"),
        (FEATURE_NAMES[4], FEATURE_NAMES[5], FEATURE_NAMES_RU[4], FEATURE_NAMES_RU[5],
         "Кривая DM–SNR: среднее vs std. отклонение"),
    ]
    for ax, (c1, c2, l1, l2, title) in zip(axes, pairs):
        for cls, color, label in [(0, "#4c72b0", "RFI/шум"), (1, "#dd8452", "Пульсар")]:
            mask = y == cls
            ax.scatter(
                X.loc[mask, c1], X.loc[mask, c2],
                s=6, alpha=0.35, color=color, label=label, edgecolors="none",
            )
        ax.set_xlabel(l1)
        ax.set_ylabel(l2)
        ax.set_title(title)
        ax.legend(fontsize=8, loc="upper right")
    savefig(fig, "02_features_by_class.png")

    # 03 — корреляционная матрица
    corr = X.corr()
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(FEATURE_NAMES_RU, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(FEATURE_NAMES_RU, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Корреляции между признаками")
    savefig(fig, "03_correlations.png")

    return {"dist": dist, "corr": corr, "counts": counts, "shares": shares}


# ----------------------------------------------------------------------------
# Метрики
# ----------------------------------------------------------------------------


def compute_metrics(y_true, y_pred, y_score=None) -> dict:
    res = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_score is not None:
        res["roc_auc"] = float(roc_auc_score(y_true, y_score))
        res["pr_auc"] = float(average_precision_score(y_true, y_score))
    return res


def evaluate_model(name, model, X_train, y_train, X_test, y_test, cv):
    model.fit(X_train, y_train)
    cv_pred = cross_val_predict(model, X_train, y_train, cv=cv, method="predict")
    cv_score = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)
    cm_norm = confusion_matrix(y_test, y_pred, normalize="true")
    return {
        "model": name,
        "estimator": model,
        "train_metrics": compute_metrics(y_train, cv_pred, cv_score),
        "test_metrics": compute_metrics(y_test, y_pred, y_score),
        "y_pred": y_pred,
        "y_score": y_score,
        "y_test": y_test.values,
        "confusion_matrix": cm,
        "confusion_matrix_norm": cm_norm,
    }


# ----------------------------------------------------------------------------
# Модели
# ----------------------------------------------------------------------------


def build_models() -> dict:
    return {
        "Dummy (stratified)": DummyClassifier(strategy="stratified", random_state=RANDOM_STATE),
        "Логистическая регрессия": Pipeline(
            [("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE))]
        ),
        "kNN": Pipeline([("sc", StandardScaler()), ("knn", KNeighborsClassifier())]),
        "SVM (RBF)": Pipeline([("sc", StandardScaler()), ("svc", SVC(probability=True, random_state=RANDOM_STATE))]),
        "Решающее дерево": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Случайный лес": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "Градиентный бустинг (HistGB)": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    }


# ----------------------------------------------------------------------------
# Эксперименты с деревьями / бустингом
# ----------------------------------------------------------------------------


def run_tree_experiments(X_train, y_train, X_test, y_test):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # (1) max_depth
    depths = [2, 3, 4, 5, 7, 10, 15, 20, 30, None]
    train_err, cv_err = [], []
    for d in depths:
        dt = DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE)
        dt.fit(X_train, y_train)
        train_err.append(1.0 - accuracy_score(y_train, dt.predict(X_train)))
        cv_err.append(1.0 - cross_val_score(dt, X_train, y_train, cv=cv, scoring="accuracy").mean())

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    dl = [str(d) for d in depths]
    ax.plot(dl, train_err, marker="o", label="ошибка на обучении", color="#4c72b0")
    ax.plot(dl, cv_err, marker="s", label="ошибка CV (5-fold)", color="#dd8452")
    ax.set_xlabel("max_depth")
    ax.set_ylabel("Ошибка (1 − accuracy)")
    ax.set_title("Одно дерево: ошибка от max_depth (переобучение)")
    ax.legend()
    savefig(fig, "04_tree_maxdepth.png")

    # (2) min_samples_leaf
    msls = [1, 2, 5, 10, 20, 50, 100]
    tr_e, cv_e = [], []
    for msl in msls:
        dt = DecisionTreeClassifier(max_depth=None, min_samples_leaf=msl, random_state=RANDOM_STATE)
        dt.fit(X_train, y_train)
        tr_e.append(1.0 - accuracy_score(y_train, dt.predict(X_train)))
        cv_e.append(1.0 - cross_val_score(dt, X_train, y_train, cv=cv, scoring="accuracy").mean())

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(msls, tr_e, marker="o", label="ошибка на обучении", color="#4c72b0")
    ax.plot(msls, cv_e, marker="s", label="ошибка CV (5-fold)", color="#dd8452")
    ax.set_xlabel("min_samples_leaf")
    ax.set_ylabel("Ошибка (1 − accuracy)")
    ax.set_title("Одно дерево: ошибка от min_samples_leaf")
    ax.legend()
    savefig(fig, "05_tree_minsamplesleaf.png")

    # (3) случайный лес: n_estimators vs разброс по random_state
    nests = [10, 25, 50, 100, 200, 400]
    rf_mean, rf_std, single = [], [], []
    for n_est in nests:
        scores = []
        for rs in [RANDOM_STATE, 1, 2, 3, 4]:
            r = RandomForestClassifier(n_estimators=n_est, random_state=rs, n_jobs=-1)
            r.fit(X_train, y_train)
            scores.append(1.0 - accuracy_score(y_test, r.predict(X_test)))
        rf_mean.append(float(np.mean(scores)))
        rf_std.append(float(np.std(scores)))
        dt = DecisionTreeClassifier(random_state=RANDOM_STATE)
        dt.fit(X_train, y_train)
        single.append(1.0 - accuracy_score(y_test, dt.predict(X_test)))

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.errorbar(nests, rf_mean, yerr=rf_std, marker="o", capsize=4,
                label="Случайный лес (среднее ± std по random_state)", color="#4c72b0")
    ax.plot(nests, single, marker="s", label="Одно дерево", color="#dd8452")
    ax.set_xlabel("Число деревьев (n_estimators)")
    ax.set_ylabel("Ошибка на тесте (1 − accuracy)")
    ax.set_title("Случайный лес vs одно дерево: ошибка от числа деревьев")
    ax.legend()
    savefig(fig, "06_rf_n_estimators.png")

    # (4) градиентный бустинг: валидационная ошибка по итерациям для двух learning_rate
    X_sub, X_val, y_sub, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=RANDOM_STATE
    )
    for lr in [0.05, 0.2]:
        val_errs = []
        gb_ws = HistGradientBoostingClassifier(
            learning_rate=lr, max_iter=1, random_state=RANDOM_STATE, warm_start=True
        )
        for it in range(1, 151, 5):
            gb_ws.set_params(max_iter=it)
            gb_ws.fit(X_sub, y_sub)
            val_errs.append(1.0 - accuracy_score(y_val, gb_ws.predict(X_val)))
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        ax.plot(range(1, 151, 5), val_errs, marker="o",
                label=f"learning_rate={lr}",
                color="#dd8452" if lr == 0.2 else "#4c72b0")
        ax.set_xlabel("Число итераций (max_iter)")
        ax.set_ylabel("Ошибка на валидации (1 − accuracy)")
        ax.set_title(f"Градиентный бустинг: проверочная ошибка (learning_rate={lr})")
        ax.legend()
        suffix = "lr05" if lr == 0.05 else "lr2"
        savefig(fig, f"07_gb_learning_rate_{suffix}.png")

    return {}


# ----------------------------------------------------------------------------
# GridSearchCV
# ----------------------------------------------------------------------------


def run_grid_search(X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    searches = {}

    rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    searches["Случайный лес"] = GridSearchCV(
        rf,
        {"n_estimators": [100, 200], "max_depth": [None, 10, 20],
         "min_samples_leaf": [1, 5, 10], "max_features": ["sqrt", "log2"]},
        cv=cv, scoring="f1", n_jobs=-1,
    ).fit(X_train, y_train)

    gb = HistGradientBoostingClassifier(random_state=RANDOM_STATE)
    searches["Градиентный бустинг"] = GridSearchCV(
        gb,
        {"learning_rate": [0.05, 0.1, 0.2], "max_depth": [None, 5, 10],
         "max_iter": [100, 200], "l2_regularization": [0.0, 1.0]},
        cv=cv, scoring="f1", n_jobs=-1,
    ).fit(X_train, y_train)

    lr = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE))])
    searches["Логистическая регрессия"] = GridSearchCV(
        lr, {"lr__C": [0.01, 0.1, 1.0, 10.0], "lr__class_weight": [None, "balanced"],
             "lr__penalty": ["l2"], "lr__solver": ["lbfgs"]},
        cv=cv, scoring="f1", n_jobs=-1,
    ).fit(X_train, y_train)

    knn = Pipeline([("sc", StandardScaler()), ("knn", KNeighborsClassifier())])
    searches["kNN"] = GridSearchCV(
        knn, {"knn__n_neighbors": [3, 5, 7, 9, 11], "knn__weights": ["uniform", "distance"],
              "knn__metric": ["euclidean", "manhattan"]},
        cv=cv, scoring="f1", n_jobs=-1,
    ).fit(X_train, y_train)

    svc = Pipeline([("sc", StandardScaler()), ("svc", SVC(probability=True, random_state=RANDOM_STATE))])
    searches["SVM (RBF)"] = GridSearchCV(
        svc, {"svc__C": [0.1, 1.0, 10.0], "svc__gamma": ["scale", "auto"],
              "svc__class_weight": [None, "balanced"]},
        cv=cv, scoring="f1", n_jobs=-1,
    ).fit(X_train, y_train)

    return searches


# ----------------------------------------------------------------------------
# Графики оценки
# ----------------------------------------------------------------------------


CYRILLIC_TO_LATIN = {
    'а': 'a', 'б': 'b', 'в': 'v', 'г': 'g', 'д': 'd', 'е': 'e', 'ё': 'e',
    'ж': 'zh', 'з': 'z', 'и': 'i', 'й': 'y', 'к': 'k', 'л': 'l', 'м': 'm',
    'н': 'n', 'о': 'o', 'п': 'p', 'р': 'r', 'с': 's', 'т': 't', 'у': 'u',
    'ф': 'f', 'х': 'h', 'ц': 'ts', 'ч': 'ch', 'ш': 'sh', 'щ': 'sch',
    'ъ': '', 'ы': 'y', 'ь': '', 'э': 'e', 'ю': 'yu', 'я': 'ya',
    'А': 'A', 'Б': 'B', 'В': 'V', 'Г': 'G', 'Д': 'D', 'Е': 'E', 'Ё': 'E',
    'Ж': 'Zh', 'З': 'Z', 'И': 'I', 'Й': 'Y', 'К': 'K', 'Л': 'L', 'М': 'M',
    'Н': 'N', 'О': 'O', 'П': 'P', 'Р': 'R', 'С': 'S', 'Т': 'T', 'У': 'U',
    'Ф': 'F', 'Х': 'H', 'Ц': 'Ts', 'Ч': 'Ch', 'Ш': 'Sh', 'Щ': 'Sch',
    'Ъ': '', 'Ы': 'Y', 'Ь': '', 'Э': 'E', 'Ю': 'Yu', 'Я': 'Ya',
}

def slug(name: str) -> str:
    for cyr, lat in CYRILLIC_TO_LATIN.items():
        name = name.replace(cyr, lat)
    return re.sub(r"[^\w\-]+", "_", name).strip("_")


def plot_metric_comparison_cv(results, metric, label_ru):
    """Столбчатая диаграмма метрики по кросс-валидации со средним и разбросом."""
    names = [r["model"] for r in results]
    means = [r["train_metrics"][metric] for r in results]
    # std по CV — используем стандартное отклонение по фолдам, если есть, иначе 0
    stds = [float(r.get("train_metrics_std", {}).get(metric, 0.0)) for r in results]
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(names)))
    bars = ax.bar(range(len(names)), means, yerr=stds, capsize=4, color=colors, width=0.6)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(label_ru)
    ax.set_title(f"Сравнение моделей по кросс-валидации: {label_ru.lower()}")
    ymax = max([m + s for m, s in zip(means, stds)]) * 1.18
    ax.set_ylim(0, ymax)
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.02, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8)
    savefig(fig, f"08_model_comparison_cv_{slug(metric)}.png")


def plot_roc_curves(results):
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    for r in results:
        if r["model"] == "Dummy (stratified)":
            continue
        fpr, tpr, _ = roc_curve(r["y_test"], r["y_score"])
        auc = roc_auc_score(r["y_test"], r["y_score"])
        ax.plot(fpr, tpr, lw=1.8, label=f"{r['model']} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1.2)
    ax.set_xlabel("Доля ложноположительных (FPR)")
    ax.set_ylabel("Доля истинноположительных (TPR)")
    ax.set_title("ROC-кривые моделей (тестовая выборка)")
    ax.legend(fontsize=8, loc="lower right")
    savefig(fig, "09_roc_curves.png")


def plot_pr_curves(results):
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    for r in results:
        if r["model"] == "Dummy (stratified)":
            continue
        precision, recall, _ = precision_recall_curve(r["y_test"], r["y_score"])
        ap = average_precision_score(r["y_test"], r["y_score"])
        ax.plot(recall, precision, lw=1.8, label=f"{r['model']} (PR-AUC = {ap:.3f})")
    ax.set_xlabel("Полнота (recall)")
    ax.set_ylabel("Точность (precision)")
    ax.set_title("PR-кривые (точность-полнота, тест)")
    ax.legend(fontsize=8, loc="lower left")
    savefig(fig, "10_pr_curves.png")


def plot_metrics_vs_threshold(model_name, y_test, y_score):
    precision, recall, thresholds = precision_recall_curve(y_test, y_score)
    f1s = 2 * precision * recall / (precision + recall + 1e-12)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(thresholds, precision[:-1], label="Точность (precision)", color="#4c72b0", lw=1.8)
    ax.plot(thresholds, recall[:-1], label="Полнота (recall)", color="#dd8452", lw=1.8)
    ax.plot(thresholds, f1s[:-1], label="F1", color="#55a868", lw=1.8)
    best_thr = thresholds[np.argmax(f1s[:-1])]
    ax.axvline(best_thr, color="crimson", ls="--", lw=1.4, label=f"порог max F1 = {best_thr:.3f}")
    ax.set_xlabel("Порог классификации")
    ax.set_ylabel("Значение метрики")
    ax.set_title(f"Метрики vs порог — {model_name}")
    ax.legend(fontsize=8)
    savefig(fig, "11_metrics_vs_threshold.png")
    return best_thr


def plot_confusion_matrix(cm_norm, model_name, fname):
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Не пульсар", "Пульсар"], fontsize=9)
    ax.set_yticklabels(["Не пульсар", "Пульсар"], fontsize=9)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Реальный класс")
    ax.set_title(f"Нормализованная матрица ошибок: {model_name}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm_norm[i, j]:.3f}", ha="center", va="center",
                    color="crimson" if cm_norm[i, j] > 0.5 else "black", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    savefig(fig, fname)


def plot_feature_importance(final_model, X_test, y_test, fname):
    rpi = permutation_importance(final_model, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE, scoring="f1")
    imp = pd.DataFrame({
        "feature": FEATURE_NAMES,
        "feature_ru": FEATURE_NAMES_RU,
        "importance_mean": rpi.importances_mean,
        "importance_std": rpi.importances_std,
    }).sort_values("importance_mean", ascending=False)
    imp.to_csv(RES_DIR / "feature_importance.csv", index=False, encoding="utf-8-sig")
    imp.to_markdown(RES_DIR / "feature_importance.md", index=False, floatfmt=".4f")

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    order = np.argsort(imp["importance_mean"].values)
    ax.barh(
        [imp.iloc[i]["feature_ru"] for i in order],
        imp.iloc[order]["importance_mean"].values,
        xerr=imp.iloc[order]["importance_std"].values,
        color="#4c72b0",
    )
    ax.set_xlabel("Перестановочная важность (уменьшение F1)")
    ax.set_title("Важность признаков окончательной модели (permutation importance)")
    savefig(fig, fname)
    return imp


# ----------------------------------------------------------------------------
# Сравнение моделей при одинаковой полноте
# ----------------------------------------------------------------------------


def equal_recall_point(y_true, y_score, target: float = TARGET_RECALL) -> dict:
    """Рабочая точка с одинаковой полнотой у всех моделей.

    Полнота фиксируется на минимальном достижимом уровне не ниже target:
    захватывается ``ceil(target * n_pos)`` пульсаров — у всех моделей это
    одно и то же число, поэтому сравнение идёт при равной полноте.

    Кандидаты упорядочиваются по убыванию оценки. Если на границе нужного
    числа пульсаров оказывается группа объектов с одинаковой оценкой (так
    бывает у kNN, дерева и заглушки), внутри группы выбирается случайная
    доля — в среднем это и есть число кандидатов, которое придётся
    просмотреть. Для непрерывных оценок группа состоит из одного объекта,
    и результат совпадает с обычным порогом.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n_pos = int((y_true == 1).sum())
    need = int(np.ceil(target * n_pos))

    order = np.argsort(-y_score, kind="mergesort")
    ys, ss = y_true[order], y_score[order]

    cum_pos = 0
    cum_n = 0
    i = 0
    n = len(ss)
    while i < n:
        j = i
        while j < n and ss[j] == ss[i]:
            j += 1
        g_pos = int(ys[i:j].sum())
        g_n = j - i
        if cum_pos + g_pos >= need:
            frac = (need - cum_pos) / g_pos if g_pos else 0.0
            tp = need
            reviewed = cum_n + frac * g_n
            fp = reviewed - tp
            return {
                "threshold": float(ss[i]),
                "recall": float(tp / n_pos) if n_pos else 0.0,
                "precision": float(tp / reviewed) if reviewed else 0.0,
                "tp": tp,
                "fp": float(fp),
                "reviewed": float(reviewed),
                "reviewed_share": float(reviewed / len(y_true)),
                "fp_per_1000_reviewed": float(1000 * fp / reviewed) if reviewed else 0.0,
                "tie_group": g_n,
                "tie_fraction": float(frac),
            }
        cum_pos += g_pos
        cum_n += g_n
        i = j
    return None


def metrics_at_threshold(y_true, y_score, threshold: float) -> dict:
    """Полнота, точность и число ложных кандидатов при заданном пороге."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    return {
        "threshold": float(threshold),
        "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "fp": fp,
        "tp": tp,
        "reviewed": tp + fp,
    }


def best_f1_threshold(y_true, y_score) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return float(thresholds[int(np.argmax(f1[:-1]))])


def run_equal_recall_analysis(X_train, y_train, X_test, y_test, models: dict,
                              target: float = TARGET_RECALL):
    """Сравнение моделей при строго одинаковой полноте положительного класса.

    У всех моделей захватывается одно и то же число пульсаров
    (ceil(target * n_pos)), поэтому полнота одинакова. Для каждой модели
    считается, сколько кандидатов всего и сколько ложных (FP) придётся
    просмотреть. Дополнительно сохраняется число FP при пороге 0,5 и при
    пороге максимума F1 — чтобы показать рост цены при повышении полноты.
    """
    rows = []
    for name, model in models.items():
        est = clone(model)
        est.fit(X_train, y_train)
        score = est.predict_proba(X_test)[:, 1]

        point = equal_recall_point(y_test, score, target)
        if point is None:
            print(f"  [warn] {name}: полнота {target} недостижима")
            continue

        at_half = metrics_at_threshold(y_test, score, 0.5)
        thr_f1 = best_f1_threshold(y_test, score)
        at_f1 = metrics_at_threshold(y_test, score, thr_f1)

        reviewed_rounded = int(round(point["reviewed"]))
        fp_rounded = reviewed_rounded - int(point["tp"])

        rows.append({
            "model": name,
            "threshold": point["threshold"],
            "recall": point["recall"],
            "precision": point["precision"],
            "tp": point["tp"],
            "fp": point["fp"],
            "reviewed": point["reviewed"],
            "reviewed_rounded": reviewed_rounded,
            "fp_rounded": fp_rounded,
            "reviewed_share": point["reviewed_share"],
            "fp_per_1000_reviewed": point["fp_per_1000_reviewed"],
            "tie_group": point["tie_group"],
            "tie_fraction": point["tie_fraction"],
            "fp_at_0_5": at_half["fp"],
            "recall_at_0_5": at_half["recall"],
            "f1_threshold": thr_f1,
            "fp_at_f1": at_f1["fp"],
            "recall_at_f1": at_f1["recall"],
        })

    table = pd.DataFrame(rows).sort_values("fp").reset_index(drop=True)
    table.to_csv(RES_DIR / "equal_recall_095.csv", index=False, encoding="utf-8-sig")
    table.to_markdown(RES_DIR / "equal_recall_095.md", index=False, floatfmt=".4f")

    # Рисунок: число бесполезных кандидатов при фиксированной полноте
    fig, ax = plt.subplots(figsize=(8.8, 3.2))
    ypos = np.arange(len(table))
    colors = ["#dd8452" if m == "Градиентный бустинг" else "#4c72b0" for m in table["model"]]
    bars = ax.barh(ypos, table["fp_rounded"], color=colors, height=0.62)
    ax.set_yticks(ypos)
    ax.set_yticklabels(table["model"], fontsize=9)
    ax.set_xscale("log")
    fp_min = max(table["fp_rounded"].min() * 0.65, 100)
    fp_max = table["fp_rounded"].max() * 1.8
    ax.set_xlim(fp_min, fp_max)
    ax.set_xticks([500, 1000, 2000, 5000])
    ax.set_xticklabels(["500", "1000", "2000", "5000"])
    ax.minorticks_off()
    ax.invert_yaxis()
    ax.set_xlabel("Число ложных кандидатов (FP), логарифмическая шкала")
    ax.set_title("Бесполезные кандидаты при полноте "
                 + f"{table['recall'].iloc[0]:.3f}".replace(".", ",") + " (тест)")
    for b, v in zip(bars, table["fp_rounded"]):
        ax.annotate(f"{v:,}".replace(",", " "), (v, b.get_y() + b.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
    ax.grid(axis="y", visible=False)
    savefig(fig, "17_equal_recall_fp.png")

    return table


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def main():
    print("Загрузка данных...")
    X, y = load_data()
    print(f"Объектов: {len(X)}, признаков: {X.shape[1]}, пульсаров: {int((y == 1).sum())} ({(y == 1).mean():.2%})")

    print("EDA...")
    eda = run_eda(X, y)

    print("Разделение данных...")
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"Обучающая часть: {len(X_train)}, тестовая: {len(X_test)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print("Эксперименты с деревьями...")
    run_tree_experiments(X_train, y_train, X_test, y_test)

    print("Базовые модели...")
    models = build_models()
    results = []
    for name, model in models.items():
        print(f"  {name}...")
        results.append(evaluate_model(name, model, X_train, y_train, X_test, y_test, cv))

    rows = []
    for r in results:
        tm, te = r["train_metrics"], r["test_metrics"]
        rows.append({
            "model": r["model"],
            "train_accuracy": tm["accuracy"], "train_balanced_accuracy": tm["balanced_accuracy"],
            "train_precision": tm["precision"], "train_recall": tm["recall"], "train_f1": tm["f1"],
            "train_roc_auc": tm.get("roc_auc", float("nan")), "train_pr_auc": tm.get("pr_auc", float("nan")),
            "test_accuracy": te["accuracy"], "test_balanced_accuracy": te["balanced_accuracy"],
            "test_precision": te["precision"], "test_recall": te["recall"], "test_f1": te["f1"],
            "test_roc_auc": te.get("roc_auc", float("nan")), "test_pr_auc": te.get("pr_auc", float("nan")),
        })
    model_table = pd.DataFrame(rows)
    model_table.to_csv(RES_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig")
    model_table.to_markdown(RES_DIR / "model_comparison.md", index=False, floatfmt=".4f")

    plot_metric_comparison_cv(results, "f1", "F1")
    plot_roc_curves(results)
    plot_pr_curves(results)

    print("GridSearchCV (main metric = F1)...")
    searches = run_grid_search(X_train, y_train)
    grid_rows = [{"model": n, "best_params": json.dumps(s.best_params_, ensure_ascii=False),
                  "best_cv_f1": float(s.best_score_)} for n, s in searches.items()]
    grid_table = pd.DataFrame(grid_rows)
    grid_table.to_csv(RES_DIR / "grid_search_results.csv", index=False, encoding="utf-8-sig")
    grid_table.to_markdown(RES_DIR / "grid_search_results.md", index=False, floatfmt=".4f")
    print(grid_table.to_string(index=False))

    best_name = grid_table.loc[grid_table["best_cv_f1"].idxmax(), "model"]
    best_search = searches[best_name]
    print(f"\nОкончательная модель: {best_name}, CV F1 = {best_search.best_score_:.4f}")
    print(f"Лучшие параметры: {best_search.best_params_}")

    final_model = clone(best_search.best_estimator_)
    final_model.fit(X_train, y_train)
    y_pred_final = final_model.predict(X_test)
    y_score_final = final_model.predict_proba(X_test)[:, 1]
    final_metrics = compute_metrics(y_test, y_pred_final, y_score_final)
    cm_final = confusion_matrix(y_test, y_pred_final)
    cm_final_norm = confusion_matrix(y_test, y_pred_final, normalize="true")

    print("\nФинальные метрики на тесте:")
    for k, v in final_metrics.items():
        print(f"  {k}: {v:.4f}")
    print("Матрица ошибок:\n", cm_final)

    fm = dict(final_metrics)
    fm["model"] = best_name
    fm["best_params"] = json.dumps(best_search.best_params_, ensure_ascii=False)
    pd.DataFrame([fm]).to_csv(RES_DIR / "final_model_metrics.csv", index=False, encoding="utf-8-sig")

    plot_confusion_matrix(cm_final_norm, best_name, "13_final_confusion_matrix.png")
    plot_metrics_vs_threshold(best_name, y_test, y_score_final)
    plot_feature_importance(final_model, X_test, y_test, "16_feature_importance.png")

    print(f"\nСравнение моделей при полноте {TARGET_RECALL:.2f}...")
    equal_recall_models = {name: search.best_estimator_ for name, search in searches.items()}
    equal_recall_models["Решающее дерево"] = DecisionTreeClassifier(random_state=RANDOM_STATE)
    equal_recall_models["Dummy (stratified)"] = DummyClassifier(
        strategy="stratified", random_state=RANDOM_STATE
    )
    equal_recall_table = run_equal_recall_analysis(
        X_train, y_train, X_test, y_test, equal_recall_models, TARGET_RECALL
    )
    print(equal_recall_table[["model", "threshold", "recall", "precision", "fp", "reviewed"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    summary_for_json = {
        "n_objects": int(len(X)), "n_features": int(X.shape[1]),
        "n_pulsars": int((y == 1).sum()), "n_non_pulsars": int((y == 0).sum()),
        "pulsar_share": float((y == 1).mean()),
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "best_model": best_name, "best_params": best_search.best_params_,
        "best_cv_f1": float(best_search.best_score_),
        "final_test_accuracy": final_metrics["accuracy"],
        "final_test_balanced_accuracy": final_metrics["balanced_accuracy"],
        "final_test_precision": final_metrics["precision"],
        "final_test_recall": final_metrics["recall"],
        "final_test_f1": final_metrics["f1"],
        "final_test_roc_auc": final_metrics["roc_auc"],
        "final_test_pr_auc": final_metrics["pr_auc"],
    }
    (RES_DIR / "summary.json").write_text(json.dumps(summary_for_json, ensure_ascii=False, indent=2), encoding="utf-8")

    results_summary = []
    for r in results:
        results_summary.append({
            "model": r["model"],
            **{f"train_{k}": v for k, v in r["train_metrics"].items()},
            **{f"test_{k}": v for k, v in r["test_metrics"].items()},
        })
    pd.DataFrame(results_summary).to_csv(RES_DIR / "results_summary.csv", index=False, encoding="utf-8-sig")

    print("\nГотово. Результаты в results/, рисунки в figures/.")


if __name__ == "__main__":
    main()
