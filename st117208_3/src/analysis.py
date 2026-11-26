"""
st117208 - Задача 3 (07.10.2026)
Вариант 7: "Общие и специфические отклики химических датчиков"
UCI Air Quality Data Set.

Цель: найти общую изменчивость пяти полупроводниковых газовых сенсоров
PT08.S1-S5 и отличить её от влияния погоды (T, RH) и долгосрочного дрейфа.

Методы (требования задачи 3):
  * аудит данных;
  * PCA с центрированием и стандартизацией, спектр, доля объяснённой дисперсии,
    ошибка восстановления inverse_transform на отложенных данных;
  * FactorAnalysis (sklearn) на тех же признаках (не на PCA-компонентах),
    2/3/5 факторов, нагрузки, noise_variance_, log-правдоподобие на отложенных;
  * сравнение PCA и FA;
  * кластеризация KMeans / AgglomerativeClustering (ward) / DBSCAN на одной и
    той же фиксированной подвыборке (<=1200 объектов) и одних и тех же
    PCA-координатах (2-8 компонент);
  * спецграфики варианта: PCA-плоскость по месяцу и по CO(GT); временные ряды
    первых компонент с наложенной температурой/влажностью.

ВАЖНО: временной ряд не перемешивается. Обучение на ранней части,
реконструкция/проверка на поздних месяцах. Пропуски (-200) заполняются только
историей (forward fill) — без использования будущих наблюдений.

Запуск:  python src/analysis.py   (затем python src/make_report.py)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.inspection import permutation_importance  # не используется, оставлен для расширяемости
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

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
np.random.seed(RANDOM_STATE)

# Пять сенсоров + погода (по варианту)
SENSORS = [
    "PT08.S1(CO)",
    "PT08.S2(NMHC)",
    "PT08.S3(NOx)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
]
METEO = ["T", "RH"]
SENS_METEO = SENSORS + METEO  # 7 признаков для PCA+FA вместе с погодой
SENS_ONLY = SENSORS  # 5 признаков для PCA только сенсоров

# Сертифицированные концентрации — только для проверки/раскраски, НЕ для обучения
GT_TARGETS = ["CO(GT)", "NMHC(GT)", "C6H6(GT)", "NOx(GT)", "NO2(GT)"]
CO_GT = "CO(GT)"

# Ограничения вычислений (по задаче)
MAX_FA_ROWS = 2000
MAX_CLUSTER_ROWS = 1200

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

# ----------------------------------------------------------------------------
# Вспомогательные функции сохранения фигур
# ----------------------------------------------------------------------------


def savefig(fig, fname, top_pad=0.90):
    fig.tight_layout(rect=[0, 0, 1, top_pad])
    fig.savefig(FIG_DIR / fname, bbox_inches="tight", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Загрузка и аудит данных
# ----------------------------------------------------------------------------


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "air_quality.csv", sep=";", decimal=",")
    # collections date/time
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H.%M.%S", errors="coerce"
    )
    df = df.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)
    df["month"] = df["datetime"].dt.month
    df["date"] = df["datetime"].dt.date
    return df


def audit_data(df: pd.DataFrame) -> dict:
    info = {}
    info["n_rows_raw"] = int(len(df))
    info["date_min"] = str(df["datetime"].min())
    info["date_max"] = str(df["datetime"].max())
    info["n_unique_datetime"] = int(df["datetime"].nunique())
    info["n_sensors"] = len(SENSORS)
    info["n_meteo"] = len(METEO)
    info["n_gt"] = len(GT_TARGETS)

    # пропуски -200 -> NaN
    nan_report = {}
    for c in SENSORS + METEO + GT_TARGETS:
        n_m200 = int((df[c] == -200).sum()) if c in df.columns else None
        n_na = int(df[c].isna().sum())
        nan_report[c] = {"minus200": n_m200, "na": n_na,
                         "min": float(df[c].min()), "max": float(df[c].max()),
                         "mean": float(df[c].mean()), "std": float(df[c].std())}
    info["nan_report"] = nan_report

    #連続ность пропусков: идут ли -200 подряд блоком
    m = (df[SENSORS[0]] == -200)
    idx = np.where(m)[0]
    if len(idx):
        info["missing_block_start"] = int(idx[0])
        info["missing_block_end"] = int(idx[-1])
        info["missing_block_len"] = int(len(idx))
        info["missing_is_contiguous"] = bool(np.all(np.diff(idx) == 1))
    else:
        info["missing_is_contiguous"] = False

    # выбросы (по 99.9 персентилю) для сенсоров после замены -200 на NaN
    outliers = {}
    for c in SENSORS:
        s = df[c].replace(-200, np.nan)
        q = float(s.quantile(0.999))
        outliers[c] = {"q999": q, "n_above_q999": int((s > q).sum())}
    info["outliers"] = outliers

    (RES_DIR / "audit.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return info


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Заменяет -200 на NaN и заполняет пропуски только историей (forward fill),
    без использования будущих наблюдений. Начальные остаточные NaN — медианой."""
    out = df.copy()
    for c in SENSORS + METEO:
        out[c] = out[c].replace(-200, np.nan)
        out[c] = out[c].ffill()  # только прошлое
    # начальные NaN (если блок пропусков в начале) — медианой, без будущего
    for c in SENSORS + METEO:
        if out[c].isna().any():
            out[c] = out[c].fillna(out[c].median())
    return out


# ----------------------------------------------------------------------------
# PCA
# ----------------------------------------------------------------------------


def run_pca(X_train: np.ndarray, X_test: np.ndarray, feature_names: list, tag: str):
    """PCA со стандартизацией. Возвращает объекты, метрики и сохраняет графики."""
    scaler = StandardScaler().fit(X_train)
    Xtr_s = scaler.transform(X_train)
    Xte_s = scaler.transform(X_test)

    pca_full = PCA().fit(Xtr_s)
    explained = pca_full.explained_variance_ratio_
    cum = np.cumsum(explained)

    # 01: спектр PCA + накопленная сумма
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    comps = np.arange(1, len(explained) + 1)
    ax.bar(comps, explained, color="#4c72b0", width=0.6, label="доля объяснённой дисперсии")
    ax.plot(comps, cum, color="#dd8452", marker="o", lw=1.8, label="накопленная сумма")
    ax.set_xlabel("Главная компонента")
    ax.set_ylabel("Доля объяснённой дисперсии")
    ax.set_title(f"Спектр PCA: {tag}")
    ax.set_xticks(comps)
    ax.legend()
    savefig(fig, f"pca_{tag}_spectrum.png")

    # ошибка восстановления на отложенных данных при разных размерностях
    dims = [1, 2, 3, 4, 5, 6, 7, 8]
    dims = [d for d in dims if d <= Xtr_s.shape[1]]
    recon_errors = []
    for d in dims:
        pca_d = PCA(n_components=d).fit(Xtr_s)
        Z = pca_d.transform(Xte_s)
        Xrec = pca_d.inverse_transform(Z)
        recon_errors.append(float(np.mean((Xte_s - Xrec) ** 2)))

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(dims, recon_errors, marker="o", color="#dd8452", lw=1.8)
    ax.set_xlabel("Число главных компонент (размерность)")
    ax.set_ylabel("Средняя квадратная ошибка восстановления (стандартизированные данные)")
    ax.set_title(f"Ошибка восстановления PCA.inverse_transform на отложенных данных: {tag}")
    ax.set_xticks(dims)
    savefig(fig, f"pca_{tag}_recon.png")

    # нагрузки первых двух компонент
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    loadings = pca_full.components_.T  # (n_features, n_components)
    x = np.arange(len(feature_names))
    width = 0.35
    ax.bar(x - width / 2, loadings[:, 0], width, label="PC1", color="#4c72b0")
    ax.bar(x + width / 2, loadings[:, 1], width, label="PC2", color="#dd8452")
    ax.set_xticks(x)
    ax.set_xticklabels(feature_names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Нагрузка (коэффициент компоненты)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(f"Нагрузки признаков на PC1 и PC2: {tag}")
    ax.legend()
    savefig(fig, f"pca_{tag}_loadings.png")

    return {
        "scaler": scaler,
        "pca_full": pca_full,
        "explained": explained,
        "cum": cum,
        "dims": dims,
        "recon_errors": recon_errors,
        "Xtr_s": Xtr_s,
        "Xte_s": Xte_s,
        "X_train": X_train,
        "X_test": X_test,
        "feature_names": feature_names,
        "tag": tag,
    }


def run_pca_centering_vs_scaling(X_train: np.ndarray, X_test: np.ndarray,
                                 feature_names: list, tag: str):
    """Сравнение PCA с чистым центрированием и со стандартизацией на тех же данных."""
    # только центрирование (вычитаем среднее, не делим на стандартное отклонение)
    mean = X_train.mean(axis=0)
    Xtr_c = X_train - mean
    Xte_c = X_test - mean
    pca_c = PCA().fit(Xtr_c)
    expl_c = pca_c.explained_variance_ratio_

    # стандартизация (центрирование + деление на std)
    scaler = StandardScaler().fit(X_train)
    Xtr_s = scaler.transform(X_train)
    Xte_s = scaler.transform(X_test)
    pca_s = PCA().fit(Xtr_s)
    expl_s = pca_s.explained_variance_ratio_

    comps = np.arange(1, len(expl_c) + 1)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.bar(comps - 0.2, expl_c, width=0.4, label="только центрирование",
           color="#4c72b0", alpha=0.7)
    ax.bar(comps + 0.2, expl_s, width=0.4, label="центрирование + стандартизация",
           color="#dd8452", alpha=0.7)
    ax.set_xlabel("Главная компонента")
    ax.set_ylabel("Доля объяснённой дисперсии")
    ax.set_title(f"PCA: центрирование vs стандартизация ({tag})")
    ax.set_xticks(comps)
    ax.legend()
    savefig(fig, f"pca_{tag}_centering_vs_scaling.png")

    # ошибка восстановления на тесте для обоих вариантов при размерности=2
    recon_c = float(np.mean((Xte_c - pca_c.inverse_transform(pca_c.transform(Xte_c))) ** 2))
    recon_s = float(np.mean((Xte_s - pca_s.inverse_transform(pca_s.transform(Xte_s))) ** 2))
    return {
        "centered_explained": expl_c.tolist(),
        "scaled_explained": expl_s.tolist(),
        "recon_centered": recon_c,
        "recon_scaled": recon_s,
    }


# ----------------------------------------------------------------------------
# FactorAnalysis
# ----------------------------------------------------------------------------


def run_fa(X_train: np.ndarray, X_test: np.ndarray, feature_names: list, tag: str):
    """FactorAnalysis на стандартизированных данных, n_samples <= 2000."""
    scaler = StandardScaler().fit(X_train)
    Xtr_s = scaler.transform(X_train)
    Xte_s = scaler.transform(X_test)

    n_rows = min(MAX_FA_ROWS, Xtr_s.shape[0])
    Xtr_sub = Xtr_s[:n_rows]

    results = {}
    for n_factors in [2, 3, 5]:
        if n_factors >= Xtr_sub.shape[1]:
            continue
        fa = FactorAnalysis(n_components=n_factors, random_state=RANDOM_STATE)
        fa.fit(Xtr_sub)
        score = fa.score(Xte_s)  # логарифмическое правдоподобие на отложенных
        results[n_factors] = {
            "fa": fa,
            "score": float(score),
            "noise_variance": fa.noise_variance_.copy(),
            "components": fa.components_.copy(),  # (n_factors, n_features)
        }

    # 04: нагрузки факторов FA (барчарт, первая пара факторов для каждой модели)
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2), sharey=True)
    for ax, n_factors in zip(axes, [2, 3, 5]):
        if n_factors not in results:
            ax.set_visible(False)
            continue
        loadings = results[n_factors]["components"].T  # (n_features, n_factors)
        x = np.arange(len(feature_names))
        width = 0.8 / n_factors
        for f in range(n_factors):
            ax.bar(x + (f - (n_factors - 1) / 2) * width, loadings[:, f], width,
                   label=f"фактор {f + 1}")
        ax.set_xticks(x)
        ax.set_xticklabels(feature_names, rotation=35, ha="right", fontsize=7)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"FA: нагрузки, {n_factors} факторов")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Нагрузка фактора")
    fig.suptitle(f"FactorAnalysis: нагрузки факторов ({tag})")
    savefig(fig, f"fa_{tag}_loadings.png")

    return {
        "scaler": scaler,
        "Xtr_s": Xtr_s,
        "Xte_s": Xte_s,
        "results": results,
        "feature_names": feature_names,
        "tag": tag,
    }


# ----------------------------------------------------------------------------
# Кластеризация
# ----------------------------------------------------------------------------


def run_clustering(Z_train: np.ndarray, Z_test: np.ndarray,
                   labels_train, labels_test, times_train, times_test,
                   n_components: int, cluster_rows: np.ndarray):
    """Кластеризация на фиксированной подвыборке cluster_rows (<=1200),
    первые n_components PCA-координат, стандартизированные."""
    # подвыборка — первые cluster_rows объектов по времени (без перемешивания)
    n_use = min(MAX_CLUSTER_ROWS, Z_train.shape[0])
    Z_sub = Z_train[:n_use]
    # стандартизация PCA-координат (каждая компонента одинаковый вес)
    scaler_z = StandardScaler().fit(Z_sub)
    Zs = scaler_z.transform(Z_sub)

    # подбор числа кластеров для KMeans и Agglomerative
    k_range = range(2, 7)
    km_sil, agg_sil = [], []
    km_db, agg_db = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        km_lab = km.fit_predict(Zs)
        km_sil.append(silhouette_score(Zs, km_lab))
        km_db.append(davies_bouldin_score(Zs, km_lab))

        ag = AgglomerativeClustering(n_clusters=k, linkage="ward")
        ag_lab = ag.fit_predict(Zs)
        agg_sil.append(silhouette_score(Zs, ag_lab))
        agg_db.append(davies_bouldin_score(Zs, ag_lab))

    # чувствительность к масштабу признаков: кластеризация на сырых PCA-координатах (без стандартизации)
    km_sil_raw, agg_sil_raw = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        km_lab_raw = km.fit_predict(Z_sub)
        km_sil_raw.append(silhouette_score(Z_sub, km_lab_raw))
        ag = AgglomerativeClustering(n_clusters=k, linkage="ward")
        ag_lab_raw = ag.fit_predict(Z_sub)
        agg_sil_raw.append(silhouette_score(Z_sub, ag_lab_raw))

    # 09: силуэт vs число кластеров (со стандартизацией и без)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(list(k_range), km_sil, marker="o", label="KMeans (стандартизировано)", color="#4c72b0")
    ax.plot(list(k_range), agg_sil, marker="s", label="Agglomerative (стандартизировано)", color="#dd8452")
    ax.plot(list(k_range), km_sil_raw, marker="o", ls="--", label="KMeans (сырые координаты)", color="#4c72b0", alpha=0.5)
    ax.plot(list(k_range), agg_sil_raw, marker="s", ls="--", label="Agglomerative (сырые координаты)", color="#dd8452", alpha=0.5)
    ax.set_xlabel("Число кластеров k")
    ax.set_ylabel("Коэффициент силуэта")
    ax.set_title("Чувствительность кластеризации к масштабу признаков (силуэт)")
    ax.set_xticks(list(k_range))
    ax.legend(fontsize=7)
    savefig(fig, "cluster_silhouette_vs_k.png")

    # отдельный график разницы (стандартизация minus сырые)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    km_diff = np.array(km_sil) - np.array(km_sil_raw)
    agg_diff = np.array(agg_sil) - np.array(agg_sil_raw)
    ax.bar(np.array(list(k_range)) - 0.2, km_diff, width=0.4, label="KMeans", color="#4c72b0")
    ax.bar(np.array(list(k_range)) + 0.2, agg_diff, width=0.4, label="Agglomerative", color="#dd8452")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Число кластеров k")
    ax.set_ylabel("Силуэт (стандартизация) − силуэт (сырые данные)")
    ax.set_title("Влияние стандартизации PCA-координат на качество кластеризации")
    ax.set_xticks(list(k_range))
    ax.legend()
    savefig(fig, "cluster_scaling_sensitivity.png")

    # 10: дерево слияний Agglomerative на 100 наблюдениях
    n_dendro = min(100, Zs.shape[0])
    Z_link = linkage(Zs[:n_dendro], method="ward")
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    dendrogram(Z_link, ax=ax, no_labels=True, color_threshold=0)
    ax.set_xlabel("Наблюдение (по времени, первые 100)")
    ax.set_ylabel("Расстояние объединения (Ward)")
    ax.set_title("Иерархическая кластеризация: дерево слияний (первые 100 наблюдений по времени)")
    savefig(fig, "cluster_dendrogram.png")

    # финальные модели при выбранном k (по最大 silhouette KMeans)
    best_k = int(k_range[int(np.argmax(km_sil))])
    km_final = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    km_lab_sub = km_final.fit_predict(Zs)

    # Agglumerative финал
    ag_final = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
    ag_lab_sub = ag_final.fit_predict(Zs)

    # DBSCAN: выбор eps по графику расстояния до k-го соседа
    from sklearn.neighbors import NearestNeighbors

    min_samples = 5
    nn = NearestNeighbors(n_neighbors=min_samples).fit(Zs)
    distances, _ = nn.kneighbors(Zs)
    k_dist = np.sort(distances[:, -1])  # расстояние до min_samples-го соседа

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(k_dist, color="#dd8452", lw=1.8)
    ax.set_xlabel("Наблюдение (отсортировано по расстоянию до k-го соседа)")
    ax.set_ylabel(f"Расстояние до {min_samples}-го соседа")
    ax.set_title(f"DBSCAN: график k-го соседа (k = min_samples = {min_samples}) для выбора eps")
    savefig(fig, "cluster_dbscan_knee.png")

    # выбор eps — «локоть» (возьмём перцентиль 90 как стартовую точку, покажем диапазон)
    eps_candidates = [float(np.percentile(k_dist, p)) for p in [70, 80, 90, 95]]
    db_results = {}
    for eps in eps_candidates:
        db = DBSCAN(eps=eps, min_samples=min_samples)
        db_lab = db.fit_predict(Zs)
        n_noise = int((db_lab == -1).sum())
        share_noise = n_noise / len(db_lab)
        uniq = np.unique(db_lab)
        n_clusters = len(uniq) - (1 if -1 in uniq else 0)
        sil = float("nan")
        dbm = float("nan")
        non_noise = db_lab != -1
        if non_noise.sum() > 1 and len(uniq) - (1 if -1 in uniq else 0) > 1:
            sil = float(silhouette_score(Zs[non_noise], db_lab[non_noise]))
            dbm = float(davies_bouldin_score(Zs[non_noise], db_lab[non_noise]))
        db_results[eps] = {
            "eps": eps, "n_clusters": n_clusters, "n_noise": n_noise,
            "share_noise": float(share_noise),
            "silhouette": sil, "davies_bouldin": dbm,
        }

    # финальный DBSCAN при eps = перцентиль 90
    eps_final = float(np.percentile(k_dist, 90))
    db_final = DBSCAN(eps=eps_final, min_samples=min_samples)
    db_lab_sub = db_final.fit_predict(Zs)

    # Применение меток к полному отложенному набору (только для KMeans и Agglomerative — у них есть predict;
    # для DBSCAN predict нет standard, поэтому только на подвыборке, это указано в отчёте)
    km_lab_test = km_final.predict(Z_test) if Z_test is not None else None
    # Agglomerative нет predict — только подвыборка (указание в отчёте)

    return {
        "n_use": n_use,
        "k_range": list(k_range),
        "km_sil": km_sil,
        "agg_sil": agg_sil,
        "km_db": km_db,
        "agg_db": agg_db,
        "best_k": best_k,
        "km_lab_sub": km_lab_sub,
        "ag_lab_sub": ag_lab_sub,
        "db_results": db_results,
        "eps_final": eps_final,
        "db_lab_sub": db_lab_sub,
        "km_lab_test": km_lab_test,
        "Z_sub": Zs,
        "times_sub": times_train[:n_use],
        "scaler_z": scaler_z,
    }


def plot_cluster_comparison(Z_sub, km_lab, ag_lab, db_lab, fname,
                            eps=None, noise_share=None):
    """03: сравнение кластеров в PCA-плоскости (PC1 vs PC2), включая шум DBSCAN."""
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), sharex=True, sharey=True)
    db_note = ""
    if eps is not None:
        db_note = "eps=%.2f" % eps
        if noise_share is not None:
            db_note += ", шум = %.1f%%" % (100 * noise_share)
    titles = ["KMeans (k=%d)" % (len(np.unique(km_lab))),
              "Agglomerative (ward, k=%d)" % (len(np.unique(ag_lab))),
              "DBSCAN (%s)" % (db_note or "eps по k-му соседу")]
    methods = [km_lab, ag_lab, db_lab]
    colors = plt.cm.tab10(np.linspace(0, 1, 12))
    for ax, lab, title in zip(axes, methods, titles):
        uniq = np.unique(lab)
        for i, c in enumerate(uniq):
            mask = lab == c
            col = "gray" if c == -1 else colors[i % len(colors)]
            ax.scatter(Z_sub[mask, 0], Z_sub[mask, 1], s=8, alpha=0.6,
                       color=col, label=f"кластер {c}" if c != -1 else "шум DBSCAN",
                       edgecolors="none")
        ax.set_xlabel("PC1 (стандартизировано)")
        ax.set_ylabel("PC2 (стандартизировано)")
        ax.set_title(title)
        ax.legend(fontsize=7, loc="upper right", markerscale=1.2)
    fig.suptitle("Сравнение алгоритмов кластеризации в PCA-плоскости (одни и те же объекты, PC1-PC2)")
    savefig(fig, fname)


# ----------------------------------------------------------------------------
# Специальные графики варианта
# ----------------------------------------------------------------------------


def plot_variant_specifics(Z_all, times_all, months_all, co_all,
                           pca_full, scaler, X_all_s, feature_names, tag):
    """Графики варианта 7:
    - PCA-плоскость PC1-PC2 раскраска по месяцу
    - PCA-плоскость PC1-PC2 раскраска по CO(GT)
    - временные ряды первых компонент с наложенной температурой"""
    # проекция всех данных на PCA (обученные на обучении)
    Z_all_proj = pca_full.transform(X_all_s)
    pc1 = Z_all_proj[:, 0]
    pc2 = Z_all_proj[:, 1]

    # месяц
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    sc = ax.scatter(pc1, pc2, c=months_all, cmap="tab10", s=6, alpha=0.5, edgecolors="none")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("PCA-плоскость (PC1 vs PC2), раскраска по месяцу")
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Месяц")
    savefig(fig, "variant_pca_month.png")

    # CO(GT): только точки с реально измеренной концентрацией (−200 — пропуск)
    co_valid = np.asarray(co_all, dtype=float) > 0
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    sc = ax.scatter(pc1[co_valid], pc2[co_valid], c=np.asarray(co_all)[co_valid],
                    cmap="viridis", s=6, alpha=0.6, edgecolors="none")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("PCA-плоскость (PC1 vs PC2), раскраска по концентрации CO (GT)")
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("CO (GT), концентрация")
    savefig(fig, "variant_pca_co.png")

    # временные ряды первых компонент с температурой
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 6.8), sharex=True)
    times = pd.to_datetime(times_all)
    # температура из исходного df (передаём отдельно? здесь нет доступа к T — добавим аргумент)
    # Сделаем проще: здесь только компоненты, температуру добавим в основном коде отдельно.
    for i, (pc, name) in enumerate([(pc1, "PC1"), (pc2, "PC2")]):
        ax = axes[i]
        ax.plot(times, pc, color="#4c72b0", lw=0.8, label=name)
        ax.set_ylabel(name)
        ax.set_title(f"Временной ряд главной компоненты {name}")
        ax.legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Время")
    fig.suptitle("Временные ряды первых главных компонент (отложенный период)")
    savefig(fig, "variant_components_timeseries.png")

    return {"pc1": pc1, "pc2": pc2}


def plot_components_with_meteo(times_all, pc1, pc2, T_all, RH_all):
    """Временные ряды первых компонент с наложенной температурой и влажностью."""
    fig, axes = plt.subplots(3, 1, figsize=(11.0, 7.6), sharex=True)
    times = pd.to_datetime(times_all)
    ax = axes[0]
    ax.plot(times, pc1, color="#4c72b0", lw=0.8, label="PC1")
    ax.set_ylabel("PC1")
    ax.set_title("PC1 во времени")
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[1]
    ax.plot(times, pc2, color="#dd8452", lw=0.8, label="PC2")
    ax.set_ylabel("PC2")
    ax.set_title("PC2 во времени")
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[2]
    ax.plot(times, T_all, color="#2ca02c", lw=0.8, label="Температура T")
    ax.plot(times, RH_all, color="#7f7f7f", lw=0.8, label="Влажность RH")
    ax.set_ylabel("T (°C), RH (%)")
    ax.set_title("Температура и относительная влажность во времени")
    ax.legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Время")
    fig.suptitle("Главные компоненты и метеопараметры во времени (сезонность и медленный ход уровня)")
    savefig(fig, "variant_components_with_meteo.png")


# ----------------------------------------------------------------------------
# Проверка дрейфа по остаткам
# ----------------------------------------------------------------------------

DRIFT_HAC_LAG = 168  # неделя: остатки автокоррелированы на десятки часов


def _ols_hac(y, X, lag: int = DRIFT_HAC_LAG):
    """МНК с ошибками Ньюи–Уэста (HAC). X передаётся без столбца константы."""
    X = np.column_stack([np.ones(len(y)), X])
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    n, k = X.shape
    xe = X * resid[:, None]
    meat = xe.T @ xe
    for l in range(1, lag + 1):
        w = 1.0 - l / (lag + 1)
        g = (X[l:] * resid[l:, None]).T @ (X[:-l] * resid[:-l, None])
        meat += w * (g + g.T)
    cov = xtx_inv @ meat @ xtx_inv * n / (n - k)
    se = np.sqrt(np.diag(cov))
    p = 2.0 * (1.0 - stats.norm.cdf(np.abs(beta / se)))
    return beta, se, p, resid, cov


def _acf(x, max_lag: int):
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    denom = float(np.dot(x, x))
    return np.array([float(np.dot(x[:-l], x[l:])) / denom for l in range(1, max_lag + 1)])


def run_drift_residual_analysis(dfp, pca_sm, scaler_sm):
    """Проверка вывода о дрейфе по остаткам.

    Для общей компоненты и для каждого сенсора строится регрессия на погоду и
    эталонную концентрацию соответствующего газа, после чего остаток
    проверяется на линейный тренд. Ошибки — Ньюи–Уэста (лаг 168 ч), потому что
    остатки сильно автокоррелированы; дополнительно считается наклон
    Тейла–Сена и коэффициент Кендалла.
    """
    t = ((dfp["datetime"] - dfp["datetime"].min()).dt.total_seconds()
         / (365.25 * 24 * 3600)).values
    T = dfp["T"].values
    RH = dfp["RH"].values
    hour = dfp["datetime"].dt.hour.values
    doy = dfp["datetime"].dt.dayofyear.values
    season = np.column_stack([
        np.sin(2 * np.pi * hour / 24.0), np.cos(2 * np.pi * hour / 24.0),
        np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
    ])

    X_all = scaler_sm.transform(dfp[SENS_METEO].values)
    pc1 = pca_sm["pca_full"].transform(X_all)[:, 0]

    co = dfp[CO_GT].replace(-200, np.nan).values
    ok_co = np.isfinite(co)

    rows = []

    def add(name, control, y, controls, tt):
        Xc = np.column_stack(controls) if controls else np.empty((len(y), 0))
        X1 = np.column_stack([Xc, tt]) if Xc.shape[1] else tt[:, None]
        b1, se1, p1, _, _ = _ols_hac(y, X1)
        b0, se0, p0, resid0, _ = _ols_hac(y, Xc)
        # робастная проверка: наклон Тейла–Сена по остаткам и времени,
        # очищенному от тех же контролей (иначе оценка смещена)
        t_clean = tt - Xc @ np.linalg.lstsq(Xc, tt, rcond=None)[0] if Xc.shape[1] else tt
        ts = stats.theilslopes(resid0, t_clean)
        tau = stats.kendalltau(t_clean, resid0)
        row = {
            "series": name, "control": control, "n": int(len(y)),
            "slope_per_year": float(b1[-1]),
            "ci_low": float(b1[-1] - 1.96 * se1[-1]),
            "ci_high": float(b1[-1] + 1.96 * se1[-1]),
            "p_value": float(p1[-1]),
            "theil_sen": float(ts[0]),
            "kendall_tau": float(tau[0]),
            "kendall_p": float(tau[1]),
        }
        rows.append(row)
        return row, resid0

    add("PC1", "без контроля", pc1, [], t)
    add("PC1", "погода (T, RH, час, день года)", pc1, [T, RH, season], t)
    pc1_row, pc1_resid = add(
        "PC1", "CO + T + RH", pc1[ok_co], [co[ok_co], T[ok_co], RH[ok_co]], t[ok_co]
    )

    pairs = {
        "PT08.S1(CO)": "CO(GT)",
        "PT08.S3(NOx)": "NOx(GT)",
        "PT08.S4(NO2)": "NO2(GT)",
        "PT08.S5(O3)": "NO2(GT)",
    }
    for sensor, gas in pairs.items():
        j = SENS_METEO.index(sensor)
        y = X_all[:, j]
        g = dfp[gas].replace(-200, np.nan).values
        ok = np.isfinite(g) & np.isfinite(y)
        add(sensor, f"{gas} + T + RH", y[ok], [g[ok], T[ok], RH[ok]], t[ok])

    table = pd.DataFrame(rows)
    table.to_csv(RES_DIR / "drift_residuals.csv", index=False, encoding="utf-8-sig")
    table.to_markdown(RES_DIR / "drift_residuals.md", index=False, floatfmt=".4f")

    # --- Рисунок 19: остатки PC1 и их автокорреляция ---
    times = pd.to_datetime(dfp.loc[ok_co, "datetime"].values)
    resid = np.asarray(pc1_resid)
    x0 = t[ok_co]

    fig, axes = plt.subplots(2, 1, figsize=(9.6, 6.4),
                             gridspec_kw={"height_ratios": [2.3, 1.0]})
    ax = axes[0]
    ax.scatter(times, resid, s=3, alpha=0.22, color="#4c72b0", edgecolors="none",
               label="остаток модели")
    roll = pd.Series(resid, index=times).rolling("30D", min_periods=24 * 7).median()
    ax.plot(roll.index, roll.values, color="#1f3b73", lw=1.6, label="медиана за 30 дней")
    br, ser, pr, _, covr = _ols_hac(resid, x0[:, None])
    line = br[0] + br[1] * x0
    band = 1.96 * np.sqrt(covr[0, 0] + 2 * x0 * covr[0, 1] + x0 ** 2 * covr[1, 1])
    ax.plot(times, line, color="#dd8452", lw=2.0,
            label=f"тренд {pc1_row['slope_per_year']:+.2f} σ/год")
    ax.fill_between(times, line - band, line + band, color="#dd8452", alpha=0.18,
                    lw=0, label="95 % доверительная полоса")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Остаток PC1, σ")
    ax.set_title("а) Остатки PC1 после учёта CO, температуры и влажности")
    ax.legend(fontsize=8, loc="upper right", ncol=2)

    ax = axes[1]
    max_lag = 72
    acf = _acf(resid, max_lag)
    ax.bar(np.arange(1, max_lag + 1), acf, width=0.8, color="#4c72b0")
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(1.96 / np.sqrt(len(resid)), color="#dd8452", lw=0.9, ls="--")
    ax.set_xlabel("Лаг, ч")
    ax.set_ylabel("Автокорреляция")
    ax.set_title("б) Автокорреляционная функция остатков (первые 72 часа)")
    savefig(fig, "drift_pc1_residuals.png")

    # --- Рисунок 20: сдвиг остатков за год с доверительными интервалами ---
    forest = table[table["series"].isin(
        ["PC1", "PT08.S1(CO)", "PT08.S3(NOx)", "PT08.S4(NO2)", "PT08.S5(O3)"]
    )].copy()
    labels = []
    for _, r in forest.iterrows():
        if r["series"] == "PC1":
            labels.append("PC1\n(погода + CO)" if "CO" in r["control"] else
                          "PC1\n(без контроля)" if r["control"] == "без контроля" else
                          "PC1\n(погода)")
        else:
            labels.append(r["series"].replace("PT08.", "").replace("(", "\n("))
    forest = forest.reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    ypos = np.arange(len(forest))
    for i, r in forest.iterrows():
        sig = (r["ci_low"] > 0) or (r["ci_high"] < 0)
        color = "#dd8452" if sig else "#4c72b0"
        ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=color, lw=2.0, solid_capstyle="butt")
        ax.plot(r["slope_per_year"], i, "o", color=color, ms=6)
        ax.text(r["ci_high"] + 0.06, i, f"{r['slope_per_year']:+.2f}".replace(".", ","),
                va="center", fontsize=8)
    ax.axvline(0, color="black", lw=1.0)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Сдвиг остатка за год, σ (95 % доверительный интервал)")
    ax.set_title("Тренд остатков: общая компонента и отдельные сенсоры")
    ax.set_xlim(forest["ci_low"].min() - 0.35, forest["ci_high"].max() + 0.45)
    ax.grid(axis="y", visible=False)
    savefig(fig, "drift_sensor_trends.png")

    return table


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def main():
    print("Загрузка данных...")
    df = load_data()
    print(f"Загружено записей: {len(df)}, с {df['datetime'].min()} по {df['datetime'].max()}")

    print("Аудит данных...")
    audit = audit_data(df)
    print(audit["missing_is_contiguous"], "пропусков подряд:",
          audit.get("missing_block_len"))

    print("Предобработка (только forward fill, без будущего)...")
    dfp = preprocess(df)

    # Временное разделение: обучение — ранняя часть (до конца 2004), тест — поздние месяцы (2005)
    split_date = pd.Timestamp("2005-01-01")
    train_mask = dfp["datetime"] < split_date
    test_mask = dfp["datetime"] >= split_date
    print(f"Обучение: {int(train_mask.sum())} ({dfp.loc[train_mask,'datetime'].min()} - {dfp.loc[train_mask,'datetime'].max()})")
    print(f"Тест:     {int(test_mask.sum())} ({dfp.loc[test_mask,'datetime'].min()} - {dfp.loc[test_mask,'datetime'].max()})")

    # PCA: сенсоры отдельно
    print("\nPCA: сенсоры отдельно (стандартизация)...")
    Xtr_sens = dfp.loc[train_mask, SENSORS].values
    Xte_sens = dfp.loc[test_mask, SENSORS].values
    pca_sens = run_pca(Xtr_sens, Xte_sens, SENSORS, "sensors_only")

    # PCA: сенсоры + погода
    print("PCA: сенсоры + погода (стандартизация)...")
    Xtr_sm = dfp.loc[train_mask, SENS_METEO].values
    Xte_sm = dfp.loc[test_mask, SENS_METEO].values
    pca_sm = run_pca(Xtr_sm, Xte_sm, SENS_METEO, "sensors_meteo")

    # Ошибка восстановления: обучение vs отложенный режим (общие требования п.42)
    dims = [1, 2, 3, 4, 5, 6, 7]
    recon_train, recon_test = [], []
    for d in dims:
        pca_d = PCA(n_components=d).fit(pca_sm["Xtr_s"])
        Ztr = pca_d.transform(pca_sm["Xtr_s"])
        Zte = pca_d.transform(pca_sm["Xte_s"])
        recon_train.append(float(np.mean((pca_sm["Xtr_s"] - pca_d.inverse_transform(Ztr)) ** 2)))
        recon_test.append(float(np.mean((pca_sm["Xte_s"] - pca_d.inverse_transform(Zte)) ** 2)))

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(dims, recon_train, marker="o", label="обучение", color="#4c72b0", lw=1.8)
    ax.plot(dims, recon_test, marker="s", label="отложенный режим (тест)", color="#dd8452", lw=1.8)
    ax.set_xlabel("Число главных компонент")
    ax.set_ylabel("Средняя квадратная ошибка восстановления")
    ax.set_title("Ошибка восстановления PCA: обучение vs отложенный режим")
    ax.set_xticks(dims)
    ax.legend()
    savefig(fig, "pca_train_vs_test_recon.png")

    # Сравнение центрирования vs стандартизации (сенсоры+погода)
    print("PCA: центрирование vs стандартизация...")
    cent_scale = run_pca_centering_vs_scaling(Xtr_sm, Xte_sm, SENS_METEO, "sensors_meteo")
    print(f"  центрирование:      PC1={cent_scale['centered_explained'][0]:.3f}, PC2={cent_scale['centered_explained'][1]:.3f}")
    print(f"  центрир+стандарт:   PC1={cent_scale['scaled_explained'][0]:.3f}, PC2={cent_scale['scaled_explained'][1]:.3f}")

    # FA: на сенсорах + погода, <=2000 строк
    print("FactorAnalysis (сенсоры + погода, <=2000 строк)...")
    fa_res = run_fa(Xtr_sm, Xte_sm, SENS_METEO, "sensors_meteo")

    # подготовить полную проекцию для спецграфиков (все данные, обучающиеся на обучении)
    scaler_sm = pca_sm["scaler"]
    X_all_sm = dfp.loc[:, SENS_METEO].values
    X_all_sm_s = scaler_sm.transform(X_all_sm)
    Z_all_proj = pca_sm["pca_full"].transform(X_all_sm_s)

    # спецграфики варианта
    print("Специальные графики варианта...")
    plot_variant_specifics(Z_all_proj, dfp["datetime"].values, dfp["month"].values,
                           dfp[CO_GT].values, pca_sm["pca_full"], scaler_sm,
                           X_all_sm_s, SENS_METEO, "sensors_meteo")
    plot_components_with_meteo(dfp["datetime"].values, Z_all_proj[:, 0], Z_all_proj[:, 1],
                               dfp["T"].values, dfp["RH"].values)

    # проверка вывода о дрейфе: тренд остатков после учёта погоды и эталонов
    print("Проверка дрейфа по остаткам...")
    drift_table = run_drift_residual_analysis(dfp, pca_sm, scaler_sm)
    print(drift_table[["series", "control", "slope_per_year", "ci_low", "ci_high", "p_value"]]
          .to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    # кластеризация: подвыборка из обучения (первые 1200 по времени), PCA-координаты (сенсоры+погода)
    print("Кластеризация (<=1200 объектов, PCA-координаты сенсоры+погода)...")
    Z_tr_sm = pca_sm["Xtr_s"]  # стандарт. координаты обучения
    # компоненты для кластеризации — первые 8 PC
    n_comp_clust = min(8, Z_tr_sm.shape[1])
    Z_tr_clust = Z_tr_sm[:, :n_comp_clust]
    times_tr = dfp.loc[train_mask, "datetime"].values

    # тестовые координаты (для KMeans predict)
    Z_te_sm = pca_sm["Xte_s"][:, :n_comp_clust]

    cl = run_clustering(Z_tr_clust, Z_te_sm,
                        dfp.loc[train_mask, CO_GT].values,
                        dfp.loc[test_mask, CO_GT].values,
                        times_tr, dfp.loc[test_mask, "datetime"].values,
                        n_comp_clust, dfp.loc[train_mask].index.values)

    plot_cluster_comparison(cl["Z_sub"], cl["km_lab_sub"], cl["ag_lab_sub"],
                            cl["db_lab_sub"], "cluster_comparison.png",
                            eps=cl["eps_final"],
                            noise_share=float(np.mean(np.array(cl["db_lab_sub"]) == -1)))

    # таблица сравнения кластеризации
    rows = []
    for k, sil, dbm in zip(cl["k_range"], cl["km_sil"], cl["km_db"]):
        rows.append({"method": "KMeans", "k": k, "silhouette": sil, "davies_bouldin": dbm})
    for k, sil, dbm in zip(cl["k_range"], cl["agg_sil"], cl["agg_db"]):
        rows.append({"method": "Agglomerative(ward)", "k": k, "silhouette": sil, "davies_bouldin": dbm})
    for eps, d in cl["db_results"].items():
        rows.append({"method": "DBSCAN", "k": d["n_clusters"], "eps": eps,
                     "silhouette": d["silhouette"], "davies_bouldin": d["davies_bouldin"],
                     "n_noise": d["n_noise"], "share_noise": d["share_noise"]})
    cl_table = pd.DataFrame(rows)
    cl_table.to_csv(RES_DIR / "clustering_comparison.csv", index=False, encoding="utf-8-sig")
    cl_table.to_markdown(RES_DIR / "clustering_comparison.md", index=False, floatfmt=".4f")

    # сводка
    summary = {
        "dataset": "UCI Air Quality",
        "n_rows": int(len(df)),
        "date_min": str(df["datetime"].min()),
        "date_max": str(df["datetime"].max()),
        "n_sensors": len(SENSORS),
        "sensors": SENSORS,
        "meteo": METEO,
        "missing_block_len": int(audit.get("missing_block_len", 0)),
        "missing_is_contiguous": bool(audit.get("missing_is_contiguous", False)),
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "split_date": str(split_date),
        "pca_sensors_only": {
            "n_components": int(pca_sens["pca_full"].n_components_),
            "explained_variance_ratio": pca_sens["explained"].tolist(),
            "cum_variance": pca_sens["cum"].tolist(),
            "recon_errors": dict(zip([str(d) for d in pca_sens["dims"]],
                                     [round(v, 6) for v in pca_sens["recon_errors"]])),
        },
        "pca_sensors_meteo": {
            "n_components": int(pca_sm["pca_full"].n_components_),
            "explained_variance_ratio": pca_sm["explained"].tolist(),
            "cum_variance": pca_sm["cum"].tolist(),
            "recon_errors": dict(zip([str(d) for d in pca_sm["dims"]],
                                     [round(v, 6) for v in pca_sm["recon_errors"]])),
        },
        "fa": {str(nf): {"score": r["score"],
                         "noise_variance": r["noise_variance"].tolist()} for nf, r in fa_res["results"].items()},
        "clustering_best_k": cl["best_k"],
        "clustering_dbscan_eps_final": cl["eps_final"],
        "clustering_dbscan_results": cl["db_results"],
        "drift_residuals": drift_table.round(4).to_dict(orient="records"),
    }

    (RES_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nГотово. Результаты в results/, рисунки в figures/.")


if __name__ == "__main__":
    main()
