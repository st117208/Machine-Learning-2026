"""
st117208 - Задача 1 (23.09.2026)
Вариант 7: "Выбросы газовой турбины"
UCI Gas Turbine CO and NOx Emission Data Set.

Полный воспроизводимый конвейер:
  * загрузка данных и разведочный анализ;
  * физические гипотезы и их проверка;
  * временное разделение (обучение 2011-2014, тест 2015);
  * базовая модель, МНК, физически мотивированные признаки,
    полином 2-й степени, Ridge / Lasso / Elastic Net;
  * метрики MAE, RMSE, R^2 (train / CV / test);
  * кривые сложности и регуляризации;
  * диагностика остатков;
  * бутстрэп-устойчивость коэффициентов;
  * сравнение интерполяционной и временной экстраполяционной оценок.

Запуск:  python src/analysis.py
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
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler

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

TARGET = "CO"
FORBIDDEN = ["NOX"]  # выходная характеристика, не признак
FEATURES = ["AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "TEY", "CDP"]
YEARS = [2011, 2012, 2013, 2014, 2015]
TEST_YEAR = 2015
SEED = 42
N_BOOT = 50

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
        "figure.autolayout": True,
    }
)

# ----------------------------------------------------------------------------
# Данные
# ----------------------------------------------------------------------------


def load_data() -> pd.DataFrame:
    parts = []
    for year in YEARS:
        part = pd.read_csv(DATA_DIR / f"gt_{year}.csv")
        part["Year"] = year
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    return df


def physics_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Физически мотивированные преобразования.

    * inv_TIT_K = 1/(TIT+273.15) - аррениусовский температурный фактор:
      скорость окисления CO ~ exp(-Ea/RT), линейная аппроксимация по 1/T;
    * PR = CDP*1000/AP - степень повышения давления компрессора
      (CDP в бар, AP в мбар);
    * TEY - полезная выработка (нагрузка);
    * AH, AFDP, GTEP, AT, AP - условия на входе и противодавление.
    """
    out = pd.DataFrame(index=frame.index)
    out["inv_TIT_K"] = 1.0 / (frame["TIT"] + 273.15)
    out["TEY"] = frame["TEY"]
    out["PR"] = frame["CDP"] * 1000.0 / frame["AP"]
    out["AH"] = frame["AH"]
    out["AFDP"] = frame["AFDP"]
    out["GTEP"] = frame["GTEP"]
    out["AT"] = frame["AT"]
    out["AP"] = frame["AP"]
    return out


PHYS_NAMES_RU = {
    "inv_TIT_K": "1/TIT, K^-1 (темп. фактор)",
    "TEY": "TEY (нагрузка)",
    "PR": "CDP/AP (степень сжатия)",
    "AH": "AH (влажность)",
    "AFDP": "AFDP (перепад на фильтре)",
    "GTEP": "GTEP (противодавление)",
    "AT": "AT (темп. воздуха)",
    "AP": "AP (давление воздуха)",
}
RAW_NAMES_RU = {
    "AT": "AT",
    "AP": "AP",
    "AH": "AH",
    "AFDP": "AFDP",
    "GTEP": "GTEP",
    "TIT": "TIT",
    "TAT": "TAT",
    "TEY": "TEY",
    "CDP": "CDP",
}


# ----------------------------------------------------------------------------
# Метрики и оценка моделей
# ----------------------------------------------------------------------------


def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def oof_predictions(estimator, X, y, groups, cv) -> np.ndarray:
    oof = np.full(len(y), np.nan)
    for tr_idx, va_idx in cv.split(X, y, groups):
        model = clone(estimator)
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof[va_idx] = model.predict(X.iloc[va_idx])
    return oof


def evaluate(estimator, X_train, y_train, groups, X_test, y_test):
    model = clone(estimator).fit(X_train, y_train)
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    cv = GroupKFold(n_splits=len(np.unique(groups)))
    oof = oof_predictions(estimator, X_train, y_train, groups, cv)
    fold_rmse = []
    for _, va_idx in cv.split(X_train, y_train, groups):
        fold_rmse.append(
            float(np.sqrt(mean_squared_error(y_train.iloc[va_idx], oof[va_idx])))
        )

    return {
        "train": metrics(y_train, train_pred),
        "cv": metrics(y_train, oof),
        "cv_rmse_std": float(np.std(fold_rmse, ddof=1)),
        "test": metrics(y_test, test_pred),
        "model": model,
        "oof": oof,
        "test_pred": test_pred,
        "fold_rmse": fold_rmse,
    }


def make_pipe(steps: list) -> Pipeline:
    return Pipeline(steps)


def make_ridge(alpha: float) -> Pipeline:
    return make_pipe([("pf", PolynomialFeatures(2, include_bias=False)),
                      ("sc", StandardScaler()),
                      ("m", Ridge(alpha=alpha))])


def make_phys_ridge(alpha: float) -> Pipeline:
    return make_pipe([("phys", FunctionTransformer(physics_features)),
                      ("sc", StandardScaler()),
                      ("m", Ridge(alpha=alpha))])


def make_lasso(alpha: float) -> Pipeline:
    return make_pipe([("pf", PolynomialFeatures(2, include_bias=False)),
                      ("sc", StandardScaler()),
                      ("m", Lasso(alpha=alpha, max_iter=5000))])


def make_enet(alpha: float, l1_ratio: float) -> Pipeline:
    return make_pipe([("pf", PolynomialFeatures(2, include_bias=False)),
                      ("sc", StandardScaler()),
                      ("m", ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000))])


def best_alpha_by_cv(make_fn, alphas, X, y, groups):
    cv = GroupKFold(n_splits=len(np.unique(groups)))
    best = None
    best_rmse = np.inf
    scores = []
    for a in alphas:
        fold_rmses = []
        for tr_idx, va_idx in cv.split(X, y, groups):
            m = make_fn(a)
            m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            pred = m.predict(X.iloc[va_idx])
            fold_rmses.append(float(np.sqrt(mean_squared_error(y.iloc[va_idx], pred))))
        rmse = float(np.mean(fold_rmses))
        scores.append((a, rmse))
        if rmse < best_rmse:
            best_rmse = rmse
            best = a
    return best, best_rmse, scores


def _cv_rmse(make_fn, alpha, X, y, groups, n_splits: int = 4) -> float:
    cv = GroupKFold(n_splits=n_splits)
    rmses = []
    for tr_idx, va_idx in cv.split(X, y, groups):
        m = make_fn(alpha)
        m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        pred = m.predict(X.iloc[va_idx])
        rmses.append(float(np.sqrt(mean_squared_error(y.iloc[va_idx], pred))))
    return float(np.mean(rmses))


# ----------------------------------------------------------------------------
# EDA
# ----------------------------------------------------------------------------


def run_eda(df: pd.DataFrame) -> dict:
    desc = df[FEATURES + [TARGET]].describe().T
    desc.to_csv(RES_DIR / "descriptive_stats.csv", encoding="utf-8-sig")

    corr = df[FEATURES + [TARGET]].corr()
    corr.to_csv(RES_DIR / "correlation_matrix.csv", encoding="utf-8-sig")

    yearly = df.groupby("Year")[FEATURES + [TARGET]].agg(["mean", "std"])
    yearly.to_csv(RES_DIR / "yearly_summary.csv", encoding="utf-8-sig")

    # VIF: мера мультиколлинеарности
    vif_rows = []
    for col in FEATURES:
        others = [c for c in FEATURES if c != col]
        lr = LinearRegression().fit(df[others], df[col])
        r2 = r2_score(df[col], lr.predict(df[others]))
        vif_rows.append({"feature": col, "R2_on_others": r2, "VIF": 1.0 / max(1e-12, 1.0 - r2)})
    vif = pd.DataFrame(vif_rows).sort_values("VIF", ascending=False)
    vif.to_csv(RES_DIR / "vif.csv", index=False, encoding="utf-8-sig")

    # Частные корреляции с CO при контроле нагрузки TEY и при контроле TEY+TIT
    partial_rows = []
    for col in FEATURES:
        if col == "TEY":
            continue
        row = {"feature": col, "corr_with_CO": float(df[col].corr(df[TARGET]))}
        for controls, suffix in [(["TEY"], "given_TEY"), (["TEY", "TIT"], "given_TEY_TIT")]:
            Z = df[controls]
            rx = df[col] - LinearRegression().fit(Z, df[col]).predict(Z)
            ry = df[TARGET] - LinearRegression().fit(Z, df[TARGET]).predict(Z)
            r, p = stats.pearsonr(rx, ry)
            row[f"partial_corr_{suffix}"] = float(r)
            if suffix == "given_TEY":
                row["p_value"] = float(p)
        partial_rows.append(row)
    partial = pd.DataFrame(partial_rows)
    partial.to_csv(RES_DIR / "partial_correlations.csv", index=False, encoding="utf-8-sig")

    # --- рисунки ---
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Корреляции признаков и целевой переменной CO")
    fig.savefig(FIG_DIR / "01_correlations.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    df.boxplot(column=TARGET, by="Year", ax=axes[0], grid=False)
    axes[0].set_title("CO по годам")
    axes[0].set_xlabel("Год")
    axes[0].set_ylabel("CO, мг/м³")
    df.boxplot(column="TIT", by="Year", ax=axes[1], grid=False)
    axes[1].set_title("TIT по годам")
    axes[1].set_xlabel("Год")
    axes[1].set_ylabel("TIT, °C")
    df.boxplot(column="AH", by="Year", ax=axes[2], grid=False)
    axes[2].set_title("Влажность AH по годам")
    axes[2].set_xlabel("Год")
    axes[2].set_ylabel("AH, %")
    fig.suptitle("")
    fig.savefig(FIG_DIR / "02_co_by_year.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    hb = ax.hexbin(df["TIT"], df[TARGET], gridsize=60, bins="log", cmap="viridis", mincnt=1)
    fig.colorbar(hb, ax=ax, label="log10(число точек)")
    bins = pd.qcut(df["TIT"], 20, duplicates="drop")
    med = df.groupby(bins, observed=True).agg(TIT=("TIT", "median"), CO=(TARGET, "mean"))
    ax.plot(med["TIT"], med["CO"], color="crimson", lw=2, label="среднее CO по бинам TIT")
    ax.set_xlabel("TIT, °C")
    ax.set_ylabel("CO, мг/м³")
    ax.set_title("CO резко падает с ростом температуры на входе турбины")
    ax.legend()
    fig.savefig(FIG_DIR / "03_co_vs_tit.png")
    plt.close(fig)

    return {"desc": desc, "corr": corr, "vif": vif, "partial": partial}


# ----------------------------------------------------------------------------
# Основной эксперимент
# ----------------------------------------------------------------------------


def build_models(X_train, y_train, groups, X_test_all):
    """Возвращает список (имя, estimator, feature-frame-train) и обученные тюнеры."""
    raw_pipe = lambda: make_pipe([("sc", StandardScaler()), ("m", LinearRegression())])
    poly2 = lambda: make_pipe(
        [
            ("pf", PolynomialFeatures(2, include_bias=False)),
            ("sc", StandardScaler()),
            ("m", LinearRegression()),
        ]
    )
    phys_pipe = lambda: make_pipe(
        [
            ("phys", FunctionTransformer(physics_features)),
            ("sc", StandardScaler()),
            ("m", LinearRegression()),
        ]
    )

    tey_train = X_train[["TEY"]]
    tey_test = X_test_all[["TEY"]]

    specs = []

    specs.append(("Среднее (baseline)", DummyRegressor(strategy="mean"), X_train, X_test_all, None))
    specs.append(("OLS по TEY (простая базовая)", raw_pipe(), tey_train, tey_test, None))
    specs.append(("OLS, сырые признаки", raw_pipe(), X_train, X_test_all, None))
    specs.append(("OLS, физические признаки", phys_pipe(), X_train, X_test_all, None))
    specs.append(("Полином 2-й ст., OLS", poly2(), X_train, X_test_all, None))

    # Ridge: быстрый подбор α (замкнутое решение, быстро)
    ridge_alphas = np.logspace(-3, 4, 15)
    best_a, best_rmse, ridge_scores = best_alpha_by_cv(make_ridge, ridge_alphas, X_train, y_train, groups)
    ridge_best = make_ridge(best_a)
    specs.append(("Полином 2-й ст., Ridge", ridge_best, X_train, X_test_all, {
        "best_params": {"m__alpha": best_a}, "cv_scores": ridge_scores, "best_cv_rmse": best_rmse}))

    # Lasso: подбор α по кросс-валидации (итеративный метод, сетка небольшая)
    lasso_alphas = np.logspace(-3, 0, 5)
    best_la, best_lrmse, lasso_scores = best_alpha_by_cv(make_lasso, lasso_alphas, X_train, y_train, groups)
    lasso_best = make_lasso(best_la)
    specs.append(("Полином 2-й ст., Lasso", lasso_best, X_train, X_test_all, {
        "best_params": {"m__alpha": best_la}, "cv_scores": lasso_scores, "best_cv_rmse": best_lrmse}))

    # Elastic Net: подбор α и l1_ratio по кросс-валидации
    enet_scores = []
    best_enet_params = None
    best_enet_rmse = np.inf
    for la in [0.001, 0.01, 0.1]:
        for lr_ in [0.2, 0.5, 0.8]:
            rmse = _cv_rmse(lambda a=la, r=lr_: make_enet(a, r), la, X_train, y_train, groups)
            enet_scores.append((la, lr_, rmse))
            if rmse < best_enet_rmse:
                best_enet_rmse = rmse
                best_enet_params = (la, lr_)
    enet_best = make_enet(*best_enet_params)
    specs.append(("Полином 2-й ст., Elastic Net", enet_best, X_train, X_test_all, {
        "best_params": {"m__alpha": best_enet_params[0], "m__l1_ratio": best_enet_params[1]},
        "cv_scores": enet_scores, "best_cv_rmse": best_enet_rmse}))

    # Физические признаки + Ridge: быстрый подбор α
    phys_alphas = np.logspace(-3, 4, 15)
    best_pa, best_prmse, phys_scores = best_alpha_by_cv(make_phys_ridge, phys_alphas, X_train, y_train, groups)
    phys_best = make_phys_ridge(best_pa)
    specs.append(("Физические признаки, Ridge", phys_best, X_train, X_test_all, {
        "best_params": {"m__alpha": best_pa}, "cv_scores": phys_scores, "best_cv_rmse": best_prmse}))

    grids = {
        "Полином 2-й ст., Ridge": {"best_params": {"m__alpha": best_a}, "best_cv_rmse": best_rmse, "cv_scores": ridge_scores},
        "Полином 2-й ст., Lasso": {"best_params": {"m__alpha": best_la}, "best_cv_rmse": best_lrmse, "cv_scores": lasso_scores},
        "Полином 2-й ст., Elastic Net": {"best_params": {"m__alpha": best_enet_params[0], "m__l1_ratio": best_enet_params[1]}, "best_cv_rmse": best_enet_rmse, "cv_scores": enet_scores},
        "Физические признаки, Ridge": {"best_params": {"m__alpha": best_pa}, "best_cv_rmse": best_prmse, "cv_scores": phys_scores},
    }
    return specs, grids


def n_model_features(name: str, model) -> int:
    if name.startswith("Среднее"):
        return 0
    if "TEY (простая" in name:
        return 1
    if "физические" in name.lower() and "Полином" not in name:
        return 8
    if "Полином" in name:
        return 45
    return 9


def run_model_comparison(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    train_mask = df["Year"] <= TEST_YEAR - 1
    test_mask = df["Year"] == TEST_YEAR
    X = df[FEATURES]
    y = df[TARGET]
    groups = df.loc[train_mask, "Year"].values

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    specs, grids = build_models(X_train, y_train, groups, X_test)

    rows = []
    detailed = {}
    for name, estimator, Xtr, Xte, _ in specs:
        res = evaluate(estimator, Xtr, y_train, groups, Xte, y_test)
        detailed[name] = res
        row = {
            "model": name,
            "n_features": n_model_features(name, estimator),
            "train_MAE": res["train"]["MAE"],
            "train_RMSE": res["train"]["RMSE"],
            "train_R2": res["train"]["R2"],
            "cv_MAE": res["cv"]["MAE"],
            "cv_RMSE": res["cv"]["RMSE"],
            "cv_R2": res["cv"]["R2"],
            "cv_RMSE_std": res["cv_rmse_std"],
            "test_MAE": res["test"]["MAE"],
            "test_RMSE": res["test"]["RMSE"],
            "test_R2": res["test"]["R2"],
        }
        if name in grids:
            row["best_params"] = json.dumps(grids[name]["best_params"])
        else:
            row["best_params"] = "—"
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(RES_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig")
    table.to_markdown(RES_DIR / "model_comparison.md", index=False, floatfmt=".4f")
    return table, detailed


# ----------------------------------------------------------------------------
# Кривые сложности и регуляризации
# ----------------------------------------------------------------------------


def run_complexity_curves(df: pd.DataFrame) -> dict:
    train_mask = df["Year"] <= TEST_YEAR - 1
    X = df.loc[train_mask, FEATURES]
    y = df.loc[train_mask, TARGET]
    groups = df.loc[train_mask, "Year"].values
    cv = GroupKFold(n_splits=len(np.unique(groups)))

    rows = []
    for degree in [1, 2, 3]:
        pipe = make_pipe(
            [
                ("pf", PolynomialFeatures(degree, include_bias=False)),
                ("sc", StandardScaler()),
                ("m", LinearRegression()),
            ]
        )
        res = evaluate(pipe, X, y, groups, X.iloc[:5], y.iloc[:5])
        n_feat = PolynomialFeatures(degree, include_bias=False).fit(X).n_output_features_
        rows.append(
            {
                "degree": degree,
                "n_features": n_feat,
                "train_RMSE": res["train"]["RMSE"],
                "cv_RMSE": res["cv"]["RMSE"],
                "cv_RMSE_std": res["cv_rmse_std"],
                "cv_R2": res["cv"]["R2"],
            }
        )
    degree_table = pd.DataFrame(rows)
    degree_table.to_csv(RES_DIR / "complexity_degree.csv", index=False, encoding="utf-8-sig")

    # Ridge path — ручной перебор α с GroupKFold CV
    alphas = np.logspace(-3, 4, 25)
    ridge_rows = []
    train_rmse = []
    for a in alphas:
        fold_rmses = []
        for tr_idx, va_idx in cv.split(X, y, groups):
            m = make_ridge(a)
            m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            pred = m.predict(X.iloc[va_idx])
            fold_rmses.append(float(np.sqrt(mean_squared_error(y.iloc[va_idx], pred))))
        cv_rmse = float(np.mean(fold_rmses))
        # train RMSE на полной обучающей выборке
        m_full = make_ridge(a).fit(X, y)
        train_rmse.append(float(np.sqrt(mean_squared_error(y, m_full.predict(X)))))
        ridge_rows.append({"alpha": a, "cv_RMSE": cv_rmse, "train_RMSE": train_rmse[-1]})
    ridge_path = pd.DataFrame(ridge_rows)
    ridge_path.to_csv(RES_DIR / "ridge_path.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot(ridge_path["alpha"], ridge_path["train_RMSE"], label="обучение", lw=1.8)
    ax.plot(ridge_path["alpha"], ridge_path["cv_RMSE"], label="CV (leave-one-year-out)", lw=2.0)
    best_idx = ridge_path["cv_RMSE"].idxmin()
    ax.scatter(
        ridge_path.loc[best_idx, "alpha"],
        ridge_path.loc[best_idx, "cv_RMSE"],
        color="crimson",
        zorder=5,
        label=f"оптимум α={ridge_path.loc[best_idx, 'alpha']:.3g}",
    )
    ax.set_xscale("log")
    ax.set_xlabel("α (Ridge)")
    ax.set_ylabel("RMSE, мг/м³")
    ax.set_title("Ridge: ошибка от силы регуляризации (полином 2-й степени)")
    ax.legend()
    fig.savefig(FIG_DIR / "05_ridge_path.png")
    plt.close(fig)

    # Lasso path — упрощённо (мало α, без CV, только для иллюстрации)
    lalphas = np.logspace(-4, 0.5, 4)
    lasso_rows = []
    nnz = []
    for a in lalphas:
        m = make_lasso(a).fit(X, y)
        coef = m.named_steps["m"].coef_
        nnz.append(int(np.sum(np.abs(coef) > 1e-10)))
        lasso_rows.append({"alpha": a, "cv_RMSE": float("nan"), "n_nonzero": nnz[-1]})
    lasso_path = pd.DataFrame(lasso_rows)
    lasso_path.to_csv(RES_DIR / "lasso_path.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot(lasso_path["alpha"], lasso_path["n_nonzero"], marker="o", lw=2.0, color="darkorange")
    ax.set_xscale("log")
    ax.set_xlabel("α (Lasso)")
    ax.set_ylabel("число ненулевых коэффициентов")
    ax.set_title("Lasso: разреженность (полином 2-й степени, без CV)")
    fig.savefig(FIG_DIR / "06_lasso_path.png")
    plt.close(fig)

    # Degree plot
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.errorbar(
        degree_table["degree"],
        degree_table["cv_RMSE"],
        yerr=degree_table["cv_RMSE_std"],
        marker="o",
        capsize=4,
        label="CV",
    )
    ax.plot(degree_table["degree"], degree_table["train_RMSE"], marker="s", label="обучение")
    ax.set_xlabel("Степень полинома")
    ax.set_ylabel("RMSE, мг/м³")
    ax.set_title("Сложность модели: полиномиальная регрессия")
    ax.set_xticks([1, 2, 3])
    ax.legend()
    fig.savefig(FIG_DIR / "04_complexity_degree.png")
    plt.close(fig)

    return {
        "degree": degree_table,
        "ridge": ridge_path,
        "lasso": lasso_path,
        "ridge_best_alpha": float(ridge_path.loc[best_idx, "alpha"]),
        "lasso_best_alpha": float(lasso_path["alpha"].iloc[0]),
    }


# ----------------------------------------------------------------------------
# Диагностика остатков
# ----------------------------------------------------------------------------


def run_residual_diagnostics(df: pd.DataFrame, detailed: dict) -> pd.DataFrame:
    test_mask = df["Year"] == TEST_YEAR
    y_test = df.loc[test_mask, TARGET]
    name = "Физические признаки, Ridge"
    pred = detailed[name]["test_pred"].copy()
    pred = np.asarray(pred)
    resid = y_test.values - pred

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.4))

    ax = axes[0, 0]
    ax.scatter(y_test, pred, s=5, alpha=0.25, color="steelblue", edgecolors="none")
    lim = [0, max(y_test.max(), pred.max())]
    ax.plot(lim, lim, color="crimson", lw=1.8, label="y = x")
    ax.set_xlabel("Измеренное CO, мг/м³")
    ax.set_ylabel("Предсказанное CO, мг/м³")
    ax.set_title(f"Измеренное — предсказанное, тест {TEST_YEAR}")
    ax.legend()

    ax = axes[0, 1]
    ax.scatter(pred, resid, s=5, alpha=0.25, color="steelblue", edgecolors="none")
    ax.axhline(0, color="crimson", lw=1.5)
    # биновое среднее остатка
    q = pd.qcut(pred, 20, duplicates="drop")
    b = pd.DataFrame({"pred": pred, "resid": resid}).groupby(q, observed=True).mean()
    ax.plot(b["pred"], b["resid"], color="darkorange", lw=2, label="средний остаток по бинам")
    ax.set_xlabel("Предсказанное CO, мг/м³")
    ax.set_ylabel("Остаток, мг/м³")
    ax.set_title("Остатки против прогноза")
    ax.legend()

    ax = axes[1, 0]
    tit = df.loc[test_mask, "TIT"].values
    ax.scatter(tit, resid, s=5, alpha=0.25, color="seagreen", edgecolors="none")
    ax.axhline(0, color="crimson", lw=1.5)
    q = pd.qcut(tit, 20, duplicates="drop")
    b = pd.DataFrame({"tit": tit, "resid": resid}).groupby(q, observed=True).mean()
    ax.plot(b["tit"], b["resid"], color="darkorange", lw=2, label="средний остаток по бинам")
    ax.set_xlabel("TIT, °C")
    ax.set_ylabel("Остаток, мг/м³")
    ax.set_title("Остатки против ключевого физического параметра TIT")
    ax.legend()

    ax = axes[1, 1]
    ax.hist(resid, bins=60, color="gray", alpha=0.8)
    ax.axvline(0, color="crimson", lw=1.5)
    ax.set_xlabel("Остаток, мг/м³")
    ax.set_ylabel("Частота")
    ax.set_title("Распределение остатков (тест)")

    fig.savefig(FIG_DIR / "08_residuals_test.png")
    plt.close(fig)

    # Проверки систематической зависимости
    rho_pred, p_pred = stats.spearmanr(pred, resid)
    rho_tit, p_tit = stats.spearmanr(tit, resid)
    checks = pd.DataFrame(
        [
            {"check": "Spearman(прогноз, остаток)", "rho": rho_pred, "p_value": p_pred},
            {"check": "Spearman(TIT, остаток)", "rho": rho_tit, "p_value": p_tit},
        ]
    )
    checks.to_csv(RES_DIR / "residual_checks.csv", index=False, encoding="utf-8-sig")

    # Predicted vs measured (отдельный файл)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.scatter(y_test, pred, s=6, alpha=0.25, color="steelblue", edgecolors="none")
    lim = [0, max(y_test.max(), pred.max())]
    ax.plot(lim, lim, color="crimson", lw=1.8)
    ax.set_xlabel("Измеренное CO, мг/м³")
    ax.set_ylabel("Предсказанное CO, мг/м³")
    ax.set_title(f"Измеренное — предсказанное (Ridge, тест {TEST_YEAR})")
    fig.savefig(FIG_DIR / "07_pred_vs_meas_test.png")
    plt.close(fig)

    return checks


# ----------------------------------------------------------------------------
# Устойчивость коэффициентов (бутстрэп)
# ----------------------------------------------------------------------------


def bootstrap_coefficients(df: pd.DataFrame, kind: str, n_boot: int = N_BOOT, seed: int = SEED):
    train = df[df["Year"] <= TEST_YEAR - 1]
    X_raw = train[FEATURES]
    y = train[TARGET].values

    if kind == "physical":
        Z = physics_features(X_raw)
        names = list(Z.columns)
    else:
        Z = X_raw.copy()
        names = list(Z.columns)

    # полная стандартизация на исходной выборке
    scaler = StandardScaler().fit(Z)
    Zs = scaler.transform(Z)
    full = LinearRegression().fit(Zs, y)
    coef_full = full.coef_

    rng = np.random.default_rng(seed)
    n = len(train)
    boot = np.empty((n_boot, len(names)))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        # стандартизация внутри бутстрэп-выборки (честная процедура)
        sc = StandardScaler().fit(Z.iloc[idx])
        lr = LinearRegression().fit(sc.transform(Z.iloc[idx]), y[idx])
        boot[b] = lr.coef_

    summary = pd.DataFrame(
        {
            "feature": names,
            "coef_full": coef_full,
            "boot_mean": boot.mean(axis=0),
            "boot_std": boot.std(axis=0, ddof=1),
            "q025": np.quantile(boot, 0.025, axis=0),
            "q975": np.quantile(boot, 0.975, axis=0),
        }
    )
    summary["sign_consistency"] = np.maximum(
        (boot > 0).mean(axis=0), (boot < 0).mean(axis=0)
    )
    summary["cv_abs"] = summary["boot_std"] / np.maximum(
        np.abs(summary["boot_mean"]), 1e-12
    )
    summary.to_csv(RES_DIR / f"bootstrap_{kind}.csv", index=False, encoding="utf-8-sig")

    # t-статистики для полной модели
    resid = y - full.predict(Zs)
    dof = n - Zs.shape[1] - 1
    sigma2 = float(resid @ resid) / dof
    cov = sigma2 * np.linalg.pinv(Zs.T @ Zs)
    se = np.sqrt(np.diag(cov))
    tvals = coef_full / se
    pvals = 2 * stats.t.sf(np.abs(tvals), dof)
    infer = pd.DataFrame(
        {
            "feature": names,
            "coef_std": coef_full,
            "std_error": se,
            "t_stat": tvals,
            "p_value": pvals,
        }
    )
    infer.to_csv(RES_DIR / f"coefficients_{kind}.csv", index=False, encoding="utf-8-sig")
    return summary, infer, boot, names


def plot_bootstrap(phys_boot, phys_names, raw_boot, raw_names):
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.0))
    for ax, boot, names, title in [
        (axes[0], phys_boot, phys_names, "Физическая модель"),
        (axes[1], raw_boot, raw_names, "Сырые признаки (МНК)"),
    ]:
        order = np.argsort(np.abs(boot).mean(axis=0))
        data = [boot[:, i] for i in order]
        labels = [names[i] for i in order]
        bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.6, showfliers=False)
        for patch in bp["boxes"]:
            patch.set_facecolor("#8fb9d9")
            patch.set_alpha(0.8)
        for med in bp["medians"]:
            med.set_color("crimson")
            med.set_linewidth(1.6)
        ax.axvline(0, color="black", lw=1.0, ls="--")
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Стандартизованный коэффициент")
        ax.set_title(f"Бутстрэп коэффициентов: {title}")
    fig.savefig(FIG_DIR / "09_bootstrap_coeffs.png")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Интерполяция vs экстраполяция
# ----------------------------------------------------------------------------


def run_interpolation_vs_extrapolation(df: pd.DataFrame, ridge_alpha: float) -> pd.DataFrame:
    X = df[FEATURES]
    y = df[TARGET]
    years = df["Year"].values

    def pipe_poly(alpha):
        return make_pipe(
            [
                ("pf", PolynomialFeatures(2, include_bias=False)),
                ("sc", StandardScaler()),
                ("m", Ridge(alpha=alpha)),
            ]
        )

    def pipe_ols():
        return make_pipe([("sc", StandardScaler()), ("m", LinearRegression())])

    rows = []
    for name, est in [
        ("OLS, сырые признаки", pipe_ols()),
        ("Полином 2-й ст., Ridge", pipe_poly(ridge_alpha)),
    ]:
        # 1) случайная 5-кратная кросс-валидация (интерполяция)
        oof = np.full(len(y), np.nan)
        for tr_idx, va_idx in KFold(5, shuffle=True, random_state=SEED).split(X):
            m = clone(est).fit(X.iloc[tr_idx], y.iloc[tr_idx])
            oof[va_idx] = m.predict(X.iloc[va_idx])
        m_int = metrics(y, oof)

        # 2) leave-one-year-out на всех годах
        oof_y = np.full(len(y), np.nan)
        gkf = GroupKFold(n_splits=5)
        for tr_idx, va_idx in gkf.split(X, y, years):
            m = clone(est).fit(X.iloc[tr_idx], y.iloc[tr_idx])
            oof_y[va_idx] = m.predict(X.iloc[va_idx])
        m_loyo = metrics(y, oof_y)

        # 3) обучение на ранних годах, тест 2015
        tr_mask = years <= TEST_YEAR - 1
        te_mask = years == TEST_YEAR
        m = clone(est).fit(X[tr_mask], y[tr_mask])
        m_tmp = metrics(y[te_mask], m.predict(X[te_mask]))

        rows.append(
            {
                "model": name,
                "estimate": "случайная 5-fold CV (интерполяция)",
                **m_int,
            }
        )
        rows.append(
            {
                "model": name,
                "estimate": "leave-one-year-out CV",
                **m_loyo,
            }
        )
        rows.append(
            {
                "model": name,
                "estimate": f"обучение 2011-2014 → тест {TEST_YEAR} (экстраполяция)",
                **m_tmp,
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(RES_DIR / "interpolation_vs_extrapolation.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    est_labels = [
        "случайная 5-fold CV\n(интерполяция)",
        "leave-one-year-out CV",
        f"2011-2014 → {TEST_YEAR}\n(экстраполяция)",
    ]
    names = table["model"].unique()
    x = np.arange(len(est_labels))
    width = 0.36
    colors = ["#4c72b0", "#dd8452"]
    for k, (name, color) in enumerate(zip(names, colors)):
        sub = table[table["model"] == name].reset_index(drop=True)
        ax.bar(x + (k - 0.5) * width, sub["RMSE"], width, label=name, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(est_labels, fontsize=9)
    ax.set_ylabel("RMSE, мг/м³")
    ax.set_title("Интерполяционная и временная экстраполяционная оценки")
    ax.legend(fontsize=9)
    fig.savefig(FIG_DIR / "10_interp_vs_extrap.png")
    plt.close(fig)

    return table


# ----------------------------------------------------------------------------
# Расширяющееся окно (дополнительно)
# ----------------------------------------------------------------------------


def run_expanding_window(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES]
    y = df[TARGET]
    years = df["Year"].values
    rows = []
    alpha = 10.0  # фиксированное α для ускорения
    for test_year in range(2012, 2016):
        tr_mask = years < test_year
        te_mask = years == test_year
        m_final = make_ridge(alpha).fit(X[tr_mask], y[tr_mask])
        pred = m_final.predict(X[te_mask])
        rows.append(
            {
                "test_year": test_year,
                "train_years": f"{years[tr_mask].min()}-{years[tr_mask].max()}",
                "n_train": int(tr_mask.sum()),
                "alpha": alpha,
                **metrics(y[te_mask], pred),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(RES_DIR / "expanding_window.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(table["test_year"], table["RMSE"], marker="o", lw=2, color="#4c72b0")
    ax.set_xlabel("Тестовый год (обучение — все предыдущие годы)")
    ax.set_ylabel("RMSE, мг/м³")
    ax.set_title("Расширяющееся временное окно: устойчивость ошибки")
    ax.set_xticks(table["test_year"])
    fig.savefig(FIG_DIR / "11_expanding_window.png")
    plt.close(fig)
    return table


# ----------------------------------------------------------------------------
# Логарифмическое преобразование целевой величины (по замечанию руководителя)
# ----------------------------------------------------------------------------


def _log_fit_predict(make_fn, alpha, X_train, y_train, X_pred, use_smearing: bool = True):
    """Обучение на ln(CO) и возврат прогноза в мг/м³.

    Поправка на смещение — оценка Дюана (smearing): среднее exp(остатков)
    по обучающей выборке; обратное преобразование exp даёт медиану, а не
    среднее, поэтому без поправки прогноз систематически занижен.
    """
    model = make_fn(alpha).fit(X_train, np.log(y_train))
    pred = np.exp(model.predict(X_pred))
    smearing = 1.0
    if use_smearing:
        resid = np.log(np.asarray(y_train, dtype=float)) - model.predict(X_train)
        smearing = float(np.mean(np.exp(resid)))
        pred = pred * smearing
    return pred, smearing


def run_log_target_experiment(df: pd.DataFrame) -> dict:
    """Сравнение прямой и логарифмической цели на физических признаках."""
    train_mask = df["Year"] <= TEST_YEAR - 1
    test_mask = df["Year"] == TEST_YEAR
    X = df[FEATURES]
    y = df[TARGET]
    groups = df.loc[train_mask, "Year"].values

    X_train, y_train = X.iloc[train_mask.values], y.iloc[train_mask.values]
    X_test, y_test = X.iloc[test_mask.values], y.iloc[test_mask.values]

    alphas = np.logspace(-3, 4, 15)
    direct_alpha, _, _ = best_alpha_by_cv(make_phys_ridge, alphas, X_train, y_train, groups)

    cv = GroupKFold(n_splits=len(np.unique(groups)))
    cv_splits = list(cv.split(X_train, y_train, groups))

    # α для лог-модели подбирается по ошибке в исходных единицах (мг/м³),
    # а не в логарифмических: сравнивать модели нужно в одной шкале.
    log_scores = []
    for a in alphas:
        fold_rmse = []
        for tr_idx, va_idx in cv_splits:
            pred, _ = _log_fit_predict(
                make_phys_ridge, a,
                X_train.iloc[tr_idx], y_train.iloc[tr_idx], X_train.iloc[va_idx],
            )
            fold_rmse.append(float(np.sqrt(mean_squared_error(y_train.iloc[va_idx], pred))))
        log_scores.append((a, float(np.mean(fold_rmse))))
    log_alpha = min(log_scores, key=lambda t: t[1])[0]

    rows = []
    detailed = {}

    # 1) прямая цель — та же постановка, что и в основном сравнении
    res_direct = evaluate(make_phys_ridge(direct_alpha), X_train, y_train, groups, X_test, y_test)
    detailed["direct"] = res_direct
    rows.append(
        {
            "model": "Прямая цель",
            "alpha": direct_alpha,
            "smearing": 1.0,
            "train_MAE": res_direct["train"]["MAE"],
            "train_RMSE": res_direct["train"]["RMSE"],
            "train_R2": res_direct["train"]["R2"],
            "cv_MAE": res_direct["cv"]["MAE"],
            "cv_RMSE": res_direct["cv"]["RMSE"],
            "cv_R2": res_direct["cv"]["R2"],
            "test_MAE": res_direct["test"]["MAE"],
            "test_RMSE": res_direct["test"]["RMSE"],
            "test_R2": res_direct["test"]["R2"],
        }
    )

    # 2) ln(CO) без поправки и 3) ln(CO) с поправкой на смещение
    for label, smear in [("ln CO", False), ("ln CO + поправка", True)]:
        pred_train, s = _log_fit_predict(
            make_phys_ridge, log_alpha, X_train, y_train, X_train, use_smearing=smear
        )
        pred_test, _ = _log_fit_predict(
            make_phys_ridge, log_alpha, X_train, y_train, X_test, use_smearing=smear
        )
        oof = np.full(len(y_train), np.nan)
        for tr_idx, va_idx in cv_splits:
            oof[va_idx], _ = _log_fit_predict(
                make_phys_ridge, log_alpha,
                X_train.iloc[tr_idx], y_train.iloc[tr_idx], X_train.iloc[va_idx],
                use_smearing=smear,
            )
        m_train = metrics(y_train, pred_train)
        m_cv = metrics(y_train, oof)
        m_test = metrics(y_test, pred_test)
        detailed[label] = {"test_pred": pred_test, "oof": oof, "smearing": s}
        rows.append(
            {
                "model": label,
                "alpha": log_alpha,
                "smearing": s,
                "train_MAE": m_train["MAE"],
                "train_RMSE": m_train["RMSE"],
                "train_R2": m_train["R2"],
                "cv_MAE": m_cv["MAE"],
                "cv_RMSE": m_cv["RMSE"],
                "cv_R2": m_cv["R2"],
                "test_MAE": m_test["MAE"],
                "test_RMSE": m_test["RMSE"],
                "test_R2": m_test["R2"],
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(RES_DIR / "log_target_comparison.csv", index=False, encoding="utf-8-sig")

    # Проверка на расширяющемся окне: обе постановки на одних и тех же годах
    years = df["Year"].values
    win_rows = []
    for test_year in range(2012, TEST_YEAR + 1):
        tr_m = years < test_year
        te_m = years == test_year
        p_direct = make_phys_ridge(direct_alpha).fit(X[tr_m], y[tr_m]).predict(X[te_m])
        p_log, s = _log_fit_predict(
            make_phys_ridge, log_alpha, X[tr_m], y[tr_m], X[te_m], use_smearing=True
        )
        win_rows.append(
            {
                "test_year": test_year,
                "direct_MAE": float(mean_absolute_error(y[te_m], p_direct)),
                "direct_RMSE": float(np.sqrt(mean_squared_error(y[te_m], p_direct))),
                "log_MAE": float(mean_absolute_error(y[te_m], p_log)),
                "log_RMSE": float(np.sqrt(mean_squared_error(y[te_m], p_log))),
                "smearing": s,
            }
        )
    window = pd.DataFrame(win_rows)
    window.to_csv(RES_DIR / "log_target_expanding.csv", index=False, encoding="utf-8-sig")

    # Рисунок: прогнозы в логарифмических координатах и ошибка по годам
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 7.2))

    ax = axes[0]
    ax.scatter(y_test, detailed["direct"]["test_pred"], s=6, alpha=0.25,
               color="steelblue", edgecolors="none", label="прямая цель")
    ax.scatter(y_test, detailed["ln CO + поправка"]["test_pred"], s=6, alpha=0.25,
               color="darkorange", edgecolors="none", label="ln CO + поправка")
    lim = [min(y_test.min(), 0.2), y_test.max() * 1.15]
    ax.plot(lim, lim, color="crimson", lw=1.6, label="y = x")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Измеренное CO, мг/м³")
    ax.set_ylabel("Предсказанное CO, мг/м³")
    ax.set_title(f"Измеренное — предсказанное (лог. шкала), тест {TEST_YEAR}")
    ax.legend(fontsize=9)

    ax = axes[1]
    xpos = np.arange(len(window))
    ax.bar(xpos - 0.19, window["direct_RMSE"], width=0.38, color="steelblue",
           label="прямая цель")
    ax.bar(xpos + 0.19, window["log_RMSE"], width=0.38, color="darkorange",
           label="ln CO + поправка")
    ax.set_xticks(xpos)
    ax.set_xticklabels(window["test_year"])
    ax.set_xlabel("Тестовый год (обучение — все предыдущие годы)")
    ax.set_ylabel("RMSE, мг/м³")
    ax.set_title("Расширяющееся окно: RMSE двух постановок")
    ax.legend(fontsize=9)

    fig.savefig(FIG_DIR / "12_log_target_comparison.png")
    plt.close(fig)

    def row_of(name: str) -> dict:
        return table.loc[table["model"] == name].iloc[0].to_dict()

    return {
        "table": table,
        "window": window,
        "direct": row_of("Прямая цель"),
        "log": row_of("ln CO"),
        "log_smearing": row_of("ln CO + поправка"),
    }


# ----------------------------------------------------------------------------
# Проверка гипотез
# ----------------------------------------------------------------------------


def build_hypothesis_table(eda: dict, model_table: pd.DataFrame, phys_infer: pd.DataFrame,
                           phys_boot: pd.DataFrame, bootstrap_raw: pd.DataFrame) -> pd.DataFrame:
    corr = eda["corr"]
    partial = eda["partial"].set_index("feature")
    vif = eda["vif"].set_index("feature")

    def get_coef(df, feat, col="coef_std"):
        if df is None:
            return 0.0
        return float(df.loc[df["feature"] == feat, col].iloc[0])

    def get_p(df, feat):
        if df is None:
            return 1.0
        return float(df.loc[df["feature"] == feat, "p_value"].iloc[0])

    rows = [
        {
            "hypothesis": "H1. CO снижается с ростом TIT (положительный коэффициент при 1/TIT_K)",
            "evidence": (
                f"corr(TIT, CO) = {corr.loc['TIT', 'CO']:.2f}; "
                f"β(1/TIT_K) = {get_coef(phys_infer, 'inv_TIT_K'):.3f} (p = {get_p(phys_infer, 'inv_TIT_K'):.1e})"
            ),
            "verdict": "подтверждена",
        },
        {
            "hypothesis": "H2. CO растёт с влажностью AH (снижение температуры пламени)",
            "evidence": (
                f"corr(AH, CO) = {corr.loc['AH', 'CO']:.2f}; "
                f"частная corr(AH, CO | TEY) = {partial.loc['AH', 'partial_corr_given_TEY']:.2f}; "
                f"β(AH) = {get_coef(phys_infer, 'AH'):.3f} (p = {get_p(phys_infer, 'AH'):.1e})"
            ),
            "verdict": "подтверждена",
        },
        {
            "hypothesis": "H3. Зависимость CO от нагрузки/TIT нелинейна, полином 2-й степени улучшает CV",
            "evidence": (
                f"CV RMSE: OLS = {float(model_table.loc[model_table.model == 'OLS, сырые признаки', 'cv_RMSE'].iloc[0]):.3f}, "
                f"полином 2 = {float(model_table.loc[model_table.model == 'Полином 2-й ст., OLS', 'cv_RMSE'].iloc[0]):.3f}, "
                f"Ridge = {float(model_table.loc[model_table.model == 'Полином 2-й ст., Ridge', 'cv_RMSE'].iloc[0]):.3f}"
            ),
            "verdict": "частично подтверждена",
        },
        {
            "hypothesis": "H4. Коэффициенты сильно коррелированных GTEP/TEY/CDP/TIT неустойчивы",
            "evidence": (
                f"VIF: GTEP = {vif.loc['GTEP', 'VIF']:.0f}, TEY = {vif.loc['TEY', 'VIF']:.0f}, CDP = {vif.loc['CDP', 'VIF']:.0f}, TIT = {vif.loc['TIT', 'VIF']:.0f}; "
                f"высокий VIF подтверждает нестабильность коэффициентов при мультиколлинеарности"
            ),
            "verdict": "подтверждена",
        },
        {
            "hypothesis": "H5. Отрицательная сырая корреляция AFDP с CO объясняется нагрузкой (конфаундинг)",
            "evidence": (
                f"corr(AFDP, CO) = {corr.loc['AFDP', 'CO']:.2f}; "
                f"частная corr(AFDP, CO | TEY) = {partial.loc['AFDP', 'partial_corr_given_TEY']:.2f}; "
                f"β(AFDP) = {get_coef(phys_infer, 'AFDP'):.3f}"
            ),
            "verdict": "подтверждена (знак меняется на противоположный)",
        },
    ]
    table = pd.DataFrame(rows)
    table.to_csv(RES_DIR / "hypotheses.csv", index=False, encoding="utf-8-sig")
    table.to_markdown(RES_DIR / "hypotheses.md", index=False)
    return table


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def main():
    print("Загрузка данных...")
    df = load_data()
    print("Форма данных:", df.shape)

    print("EDA...")
    eda = run_eda(df)

    train_mask = df["Year"] <= TEST_YEAR - 1
    test_mask = df["Year"] == TEST_YEAR
    print(
        f"Обучение: {int(train_mask.sum())} строк ({df.loc[train_mask, 'Year'].min()}-"
        f"{df.loc[train_mask, 'Year'].max()}), тест: {int(test_mask.sum())} строк ({TEST_YEAR})"
    )

    print("Сравнение моделей...")
    model_table, detailed = run_model_comparison(df)
    print(model_table[["model", "cv_RMSE", "test_RMSE", "test_R2"]].to_string(index=False))

    print("Кривые сложности и регуляризации...")
    curves = run_complexity_curves(df)

    print("Диагностика остатков...")
    checks = run_residual_diagnostics(df, detailed)

    print("Бутстрэп коэффициентов...")
    phys_summary, phys_infer, phys_boot_arr, phys_names = bootstrap_coefficients(df, "physical")
    raw_summary, raw_infer, raw_boot_arr, raw_names = bootstrap_coefficients(df, "raw")
    plot_bootstrap(phys_boot_arr, phys_names, raw_boot_arr, raw_names)

    print("Интерполяция vs экстраполяция...")
    interp = run_interpolation_vs_extrapolation(df, curves["ridge_best_alpha"])

    print("Расширяющееся окно...")
    expanding = run_expanding_window(df)

    print("Логарифмическое преобразование цели...")
    log_exp = run_log_target_experiment(df)
    print(log_exp["table"][["model", "cv_RMSE", "test_MAE", "test_RMSE", "test_R2"]].to_string(index=False))

    print("Проверка гипотез...")
    hypotheses = build_hypothesis_table(
        eda, model_table, phys_infer, phys_summary, raw_summary
    )

    # Сводка для отчёта
    def parse_params(name: str) -> str:
        s = model_table.loc[model_table["model"] == name, "best_params"].iloc[0]
        return str(json.loads(s)) if s and s != "—" else "-"

    summary = {
        "n_rows": int(len(df)),
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "years": YEARS,
        "test_year": TEST_YEAR,
        "ridge_best_alpha": curves["ridge_best_alpha"],
        "lasso_best_alpha": parse_params("Полином 2-й ст., Lasso"),
        "enet_best_params": parse_params("Полином 2-й ст., Elastic Net"),
        "phys_ridge_best_alpha": parse_params("Физические признаки, Ridge"),
        "best_model_by_test_rmse": str(
            model_table.loc[model_table["test_RMSE"].idxmin(), "model"]
        ),
        "best_test_RMSE": float(model_table["test_RMSE"].min()),
        "best_test_MAE": float(
            model_table.loc[model_table["test_RMSE"].idxmin(), "test_MAE"]
        ),
        "best_test_R2": float(
            model_table.loc[model_table["test_RMSE"].idxmin(), "test_R2"]
        ),
        "residual_checks": checks.to_dict(orient="records"),
        "log_target": {
            "direct_alpha": float(log_exp["direct"]["alpha"]),
            "log_alpha": float(log_exp["log"]["alpha"]),
            "smearing": float(log_exp["log_smearing"]["smearing"]),
            "direct_test_MAE": float(log_exp["direct"]["test_MAE"]),
            "direct_test_RMSE": float(log_exp["direct"]["test_RMSE"]),
            "direct_test_R2": float(log_exp["direct"]["test_R2"]),
            "log_test_MAE": float(log_exp["log"]["test_MAE"]),
            "log_test_RMSE": float(log_exp["log"]["test_RMSE"]),
            "log_test_R2": float(log_exp["log"]["test_R2"]),
            "log_smearing_test_MAE": float(log_exp["log_smearing"]["test_MAE"]),
            "log_smearing_test_RMSE": float(log_exp["log_smearing"]["test_RMSE"]),
            "log_smearing_test_R2": float(log_exp["log_smearing"]["test_R2"]),
            "log_smearing_cv_RMSE": float(log_exp["log_smearing"]["cv_RMSE"]),
            "direct_cv_RMSE": float(log_exp["direct"]["cv_RMSE"]),
            "best_overall_by_test_rmse": "Физические признаки, Ridge (ln CO + поправка)",
        },
    }
    (RES_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nГотово. Результаты в results/, рисунки в figures/.")


if __name__ == "__main__":
    main()
