"""
st117208 - Задача 5 (18.11.2026)
Вариант 21: "Диагностика повреждений подшипника по вибросигналу", CNN / ResNet1D.

Полный воспроизводимый конвейер:
  * 16 mat-файлов CWRU: normal baseline 97-100 (48 кГц) и дефекты 0,007"
    12 kHz drive-end: внутреннее кольцо 105-108, тело качения 118-121,
    наружное кольцо 130-133 (центр @6:00);
  * антиалиасинговое понижение normal 48 -> 12 кГц и общий ФНЧ 5,4 кГц
    для выравнивания АЧХ трактов;
  * неперекрывающиеся окна 512 отсчётов, разбиение по нагрузкам целиком:
    обучение - 0 и 1 hp, проверка - 2 hp, тест - 3 hp;
  * собственная ResNet1D (3 остаточных блока по 16 каналов, GAP);
  * контроль: та же сеть без остаточных связей и RMS/эксцесс + логистическая
    регрессия; ablation остаточных связей; чувствительность к шуму;
  * early stopping, фиксация seed, число параметров, эпох, памяти и CPU-времени;
  * тестовая тренировка на 10 % данных;
  * проверка shortcut по частоте дискретизации (domain-детектор и occlusion);
  * физические метрики: эксплуатационная цена ошибки, огибающие спектры и
    пики на теоретических частотах дефектов;
  * графики, таблицы, summary.json.

Запуск:  python src/analysis.py            (полный прогон)
         python src/analysis.py --smoke    (только 10 % данных)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import threading
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.signal as sig
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import kurtosis, skew
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Пути, константы, воспроизводимость
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
for _d in (PROC_DIR, FIG_DIR, RES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

FS = 12_000
WIN = 512
WINDOWS_PER_FILE = 125
MAX_EPOCHS = 30
PATIENCE = 8
BATCH = 64
LR = 3e-3
WD = 1e-4
SEEDS = [42, 43, 44]
CPU_THREADS = min(4, os.cpu_count() or 1)
SMOKE = False

# Рисунки печатаются на ширину 165 мм, поэтому физический размер полотна
# уменьшается: при том же кегле подписи на странице получаются крупнее.
FIG_SCALE = 0.9

# Общий ФНЧ: выравнивает АЧХ normal (после decimation) и native 12 кГц
# записей дефектов. Срез 5,4 кГц оставляет физически полезную полосу
# 0-5 кГц и убирает край 5-6 кГц, где тракты заведомо различаются.
COMMON_TAPS = 101
COMMON_CUTOFF = 5400.0
COMMON_BETA = 8.0

np.random.seed(42)
random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(CPU_THREADS)

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 150,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    }
)

CLASS_RU = ["Исправен", "Внутреннее кольцо", "Наружное кольцо", "Тело качения"]
CLASS_SHORT = ["Норма", "Внутр. кольцо", "Внеш. кольцо", "Тело качения"]
COLORS = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]
LOAD_NAMES = {0: "0 hp", 1: "1 hp", 2: "2 hp", 3: "3 hp"}
TRAIN_LOADS = [0, 1]
VAL_LOADS = [2]
TEST_LOADS = [3]

# 16 файлов CWRU: 12k drive-end, дефект 0,007" + normal baseline 48 кГц.
FILE_SPECS = [
    # normal (48 кГц), нагрузки 0..3
    dict(file="97.mat", cls=0, load=0, rpm=1796.0, fs=48_000, key="X097_DE_time"),
    dict(file="98.mat", cls=0, load=1, rpm=1772.0, fs=48_000, key="X098_DE_time"),
    dict(file="99.mat", cls=0, load=2, rpm=1750.0, fs=48_000, key="X099_DE_time"),
    dict(file="100.mat", cls=0, load=3, rpm=1725.0, fs=48_000, key="X100_DE_time"),
    # внутреннее кольцо 0,007"
    dict(file="105.mat", cls=1, load=0, rpm=1797.0, fs=12_000, key="X105_DE_time"),
    dict(file="106.mat", cls=1, load=1, rpm=1774.0, fs=12_000, key="X106_DE_time"),
    dict(file="107.mat", cls=1, load=2, rpm=1752.0, fs=12_000, key="X107_DE_time"),
    dict(file="108.mat", cls=1, load=3, rpm=1728.0, fs=12_000, key="X108_DE_time"),
    # тело качения 0,007"
    dict(file="118.mat", cls=3, load=0, rpm=1796.0, fs=12_000, key="X118_DE_time"),
    dict(file="119.mat", cls=3, load=1, rpm=1774.0, fs=12_000, key="X119_DE_time"),
    dict(file="120.mat", cls=3, load=2, rpm=1754.0, fs=12_000, key="X120_DE_time"),
    dict(file="121.mat", cls=3, load=3, rpm=1729.0, fs=12_000, key="X121_DE_time"),
    # наружное кольцо 0,007", центр @6:00
    dict(file="130.mat", cls=2, load=0, rpm=1796.0, fs=12_000, key="X130_DE_time"),
    dict(file="131.mat", cls=2, load=1, rpm=1771.0, fs=12_000, key="X131_DE_time"),
    dict(file="132.mat", cls=2, load=2, rpm=1748.0, fs=12_000, key="X132_DE_time"),
    dict(file="133.mat", cls=2, load=3, rpm=1721.0, fs=12_000, key="X133_DE_time"),
]

# Геометрия подшипника SKF 6205-2RS JEM (drive end): 9 шариков,
# d = 7,94 мм, D = 39,04 мм, угол контакта 0.
N_BALLS = 9
D_BALL = 7.94
D_PITCH = 39.04
D_RATIO = D_BALL / D_PITCH

# Эксплуатационная цена ошибки (условные единицы на одно окно).
COST = np.zeros((4, 4), dtype=float)
COST[0, 1:] = 1.0      # ложная тревога: лишняя проверка
COST[1:, 0] = 10.0     # пропущенный дефект: риск аварии
for i in range(1, 4):
    for j in range(1, 4):
        if i != j:
            COST[i, j] = 3.0  # неверная локализация дефекта


def fault_freqs(rpm: float) -> dict:
    """Теоретические частоты дефектов подшипника, Гц."""
    fr = rpm / 60.0
    bpfo = 0.5 * N_BALLS * fr * (1.0 - D_RATIO)
    bpfi = 0.5 * N_BALLS * fr * (1.0 + D_RATIO)
    bsf = 0.5 * (D_PITCH / D_BALL) * fr * (1.0 - D_RATIO ** 2)
    ftf = 0.5 * fr * (1.0 - D_RATIO)
    return {"fr": fr, "BPFO": bpfo, "BPFI": bpfi, "BSF": bsf, "FTF": ftf}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def savefig(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print("  figure:", name)


# ----------------------------------------------------------------------------
# Данные
# ----------------------------------------------------------------------------
def common_fir() -> np.ndarray:
    return sig.firwin(COMMON_TAPS, COMMON_CUTOFF, fs=FS, window=("kaiser", COMMON_BETA))


def _spec_hash() -> str:
    payload = json.dumps(
        {"files": FILE_SPECS, "taps": COMMON_TAPS, "cutoff": COMMON_CUTOFF,
         "beta": COMMON_BETA, "fs": FS},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_signals(equalize: bool = True) -> tuple[dict, list]:
    """Читает mat-файлы, понижает normal 48 -> 12 кГц.

    equalize=True  - дополнительно общий ФНЧ 5,4 кГц для всех записей;
    equalize=False - только антиалиасинговое понижение normal (для проверки
    shortcut по частоте дискретизации).
    """
    h = common_fir() if equalize else None
    signals, meta = {}, []
    for spec in FILE_SPECS:
        path = RAW_DIR / spec["file"]
        if not path.exists():
            raise FileNotFoundError(
                f"нет {path}; запустите python src/download_data.py"
            )
        d = sio.loadmat(path)
        x = np.asarray(d[spec["key"]], dtype=np.float64).ravel()
        if spec["fs"] == 48_000:
            # антиалиасинговое понижение 48 -> 12 кГц
            x = sig.resample_poly(x, 1, 4)
        if h is not None:
            x = sig.filtfilt(h, [1.0], x)
        x = np.asarray(x, dtype=np.float32)
        signals[spec["file"]] = x
        meta.append(
            {
                **{k: spec[k] for k in ("file", "cls", "load", "rpm", "fs", "key")},
                "n_samples_12k": int(x.size),
                "sha256": sha256(path),
                "size_bytes": int(path.stat().st_size),
            }
        )
    return signals, meta


def prepare_signals() -> dict:
    cache = PROC_DIR / "signals_12k_v2.npz"
    meta_path = PROC_DIR / "signals_meta_v2.json"
    if cache.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("spec_hash") == _spec_hash():
            print("[data] кэш:", cache.name)
            z = np.load(cache)
            return {"signals": {k: z[k] for k in z.files}, "meta": meta["files"]}
        print("[data] кэш устарел, пересчёт")
    print("[data] чтение mat-файлов...")
    signals, meta = load_signals(equalize=True)
    np.savez_compressed(cache, **signals)
    meta_path.write_text(
        json.dumps({"spec_hash": _spec_hash(), "files": meta},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for row in meta:
        print(f"  {row['file']}: {row['n_samples_12k']} отсчётов @12 кГц")
    return {"signals": signals, "meta": meta}


def make_windows(signals: dict) -> dict:
    """Неперекрывающиеся окна 512; начало - после 0,2 с переходного процесса."""
    X, y, load, file_id, rpm = [], [], [], [], []
    start = int(0.2 * FS)
    for i, spec in enumerate(FILE_SPECS):
        x = signals[spec["file"]]
        n = min(WINDOWS_PER_FILE, max(0, (x.size - start) // WIN))
        for k in range(n):
            a = start + k * WIN
            X.append(x[a:a + WIN])
            y.append(spec["cls"])
            load.append(spec["load"])
            file_id.append(i)
            rpm.append(spec["rpm"])
    return {
        "X_raw": np.asarray(X, dtype=np.float32),
        "y": np.asarray(y, dtype=np.int64),
        "load": np.asarray(load, dtype=np.int64),
        "file_id": np.asarray(file_id, dtype=np.int64),
        "rpm": np.asarray(rpm, dtype=np.float64),
    }


def normalize_windows(X: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True) + 1e-8
    return ((X - mu) / sd).astype(np.float32)


def split_masks(load: np.ndarray) -> dict:
    return {
        "train": np.isin(load, TRAIN_LOADS),
        "val": np.isin(load, VAL_LOADS),
        "test": np.isin(load, TEST_LOADS),
    }


def add_noise(X: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Гауссов шум с заданным SNR относительно мощности каждого окна."""
    rms = np.sqrt(np.mean(X.astype(np.float64) ** 2, axis=1, keepdims=True)) + 1e-12
    sigma = rms * 10.0 ** (-snr_db / 20.0)
    return (X + rng.normal(0.0, 1.0, X.shape) * sigma).astype(np.float32)


# ----------------------------------------------------------------------------
# Признаки для контрольной логистической регрессии
# ----------------------------------------------------------------------------
FEATURE_NAMES = (
    ["log_RMS", "эксцесс", "асимметрия", "пик-фактор", "форм-фактор",
     "импульсный фактор", "фактор клиренса", "размах", "частота переходов",
     "спектральный центроид", "ширина спектра", "энтропия спектра"]
    + [f"доля энергии {i}-{i + 1} кГц" for i in range(6)]
)


def window_features(w: np.ndarray) -> np.ndarray:
    x = w.astype(np.float64)
    x = x - x.mean()
    rms = math.sqrt(np.mean(x ** 2)) + 1e-12
    peak = np.max(np.abs(x)) + 1e-12
    mean_abs = np.mean(np.abs(x)) + 1e-12
    sqrt_mean = np.mean(np.sqrt(np.abs(x))) ** 2 + 1e-12
    p2p = np.ptp(x) + 1e-12
    zcr = np.mean(np.abs(np.diff(np.signbit(x)))) if x.size > 1 else 0.0
    kurt = float(kurtosis(x, fisher=False))
    sk = float(skew(x))

    spec = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    freqs = np.fft.rfftfreq(x.size, 1.0 / FS)
    total = spec.sum() + 1e-15
    p = spec / total
    centroid = float((freqs * p).sum())
    bandwidth = float(np.sqrt(((freqs - centroid) ** 2 * p).sum()))
    entropy = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    bands = []
    for i in range(6):
        m = (freqs >= i * 1000) & (freqs < (i + 1) * 1000)
        bands.append(float(p[m].sum()))

    return np.nan_to_num(
        np.array(
            [
                math.log(rms), kurt, sk, peak / rms, rms / mean_abs,
                peak / mean_abs, peak / sqrt_mean, p2p, zcr,
                centroid, bandwidth, entropy,
            ]
            + bands,
            dtype=np.float64,
        )
    )


def build_features(X_raw: np.ndarray) -> np.ndarray:
    return np.vstack([window_features(w) for w in X_raw])


# ----------------------------------------------------------------------------
# Модели
# ----------------------------------------------------------------------------
class BasicBlock1d(nn.Module):
    """Остаточный блок: y = ReLU(F(x) + shortcut(x)), F - две свёртки 3x1."""

    def __init__(self, channels: int, dilation: int = 1, residual: bool = True):
        super().__init__()
        self.residual = residual
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + x
        return self.act(out)


class ResNet1D(nn.Module):
    """Малая 1D ResNet: stem 7x1, три блока по 16 каналов, GAP, линейный слой."""

    def __init__(self, n_classes: int = 4, channels: int = 16, residual: bool = True):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, channels, 7, padding=3),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            BasicBlock1d(channels, dilation=1, residual=residual),
            BasicBlock1d(channels, dilation=2, residual=residual),
            BasicBlock1d(channels, dilation=4, residual=residual),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(channels, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 512) -> (batch, 1, 512)
        h = self.stem(x.unsqueeze(1))
        h = self.blocks(h)
        h = self.gap(h).flatten(1)
        return self.fc(h)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------
# Обучение и метрики
# ----------------------------------------------------------------------------
class RSSMonitor(threading.Thread):
    def __init__(self, interval: float = 0.1):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()

    def run(self):
        import psutil

        proc = psutil.Process()
        while not self._stop.is_set():
            self.peak = max(self.peak, proc.memory_info().rss)
            time.sleep(self.interval)

    def stop(self):
        self._stop.set()
        self.join(timeout=1)


def evaluate_probs(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            xb = torch.from_numpy(X[i:i + 512])
            outs.append(torch.softmax(model(xb), dim=1).numpy())
    return np.vstack(outs)


def compute_metrics(y_true: np.ndarray, prob: np.ndarray, n_classes: int = 4) -> dict:
    pred = prob.argmax(axis=1)
    cm = confusion_matrix(y_true, pred, labels=np.arange(n_classes))
    per_class = f1_score(y_true, pred, labels=np.arange(n_classes), average=None,
                         zero_division=0)
    try:
        auc_macro = roc_auc_score(y_true, prob, multi_class="ovr", average="macro",
                                  labels=np.arange(n_classes))
    except ValueError:
        auc_macro = float("nan")
    miss = float(((y_true != 0) & (pred == 0)).sum() / max(1, (y_true != 0).sum()))
    fa = float(((y_true == 0) & (pred != 0)).sum() / max(1, (y_true == 0).sum()))
    cost = float(COST[y_true, pred].mean() * 1000.0)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "roc_auc_ovr": float(auc_macro),
        "per_class_f1": [float(v) for v in per_class],
        "confusion": cm.tolist(),
        "miss_rate": miss,
        "false_alarm_rate": fa,
        "cost_per_1000": cost,
    }


def train_model(
    model: nn.Module,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    seed: int,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
) -> tuple[nn.Module, list, int, int, float, float]:
    """Обучение с early stopping.

    Критерий: максимум макро-F1 на проверке; при равном F1 выбирается эпоха
    с меньшей проверочной кросс-энтропией. Счётчик терпения растёт, пока F1
    не улучшается (уточнение весов при том же F1 не сбрасывает терпение).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    g = torch.Generator().manual_seed(seed)

    Xtr_t = torch.from_numpy(Xtr)
    ytr_t = torch.from_numpy(ytr)
    Xva_t = torch.from_numpy(Xva)
    yva_t = torch.from_numpy(yva)

    opt = optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    loss_fn = nn.CrossEntropyLoss()

    history = []
    best_state = copy.deepcopy(model.state_dict())
    best_f1 = -1.0
    best_loss = float("inf")
    best_epoch = 0
    bad = 0
    t0 = time.process_time()

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=g)
        total_loss = 0.0
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            xb, yb = Xtr_t[idx], ytr_t[idx]
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            total_loss += float(loss) * len(idx)
        train_loss = total_loss / len(Xtr_t)

        model.eval()
        with torch.no_grad():
            val_logits = model(Xva_t)
            val_loss = float(loss_fn(val_logits, yva_t))
            val_pred = val_logits.argmax(dim=1).numpy()
        val_f1 = float(f1_score(yva, val_pred, average="macro", zero_division=0))
        val_acc = float(accuracy_score(yva, val_pred))
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1": val_f1,
                "val_accuracy": val_acc,
            }
        )

        improved_f1 = val_f1 > best_f1 + 1e-4
        if improved_f1:
            best_f1 = val_f1
            bad = 0
            if val_loss < best_loss - 1e-6:
                best_loss = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
        elif abs(val_f1 - best_f1) <= 1e-4 and val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad += 1
        else:
            bad += 1

        print(
            f"    эпоха {epoch:2d}: train_loss={train_loss:.3f} "
            f"val_loss={val_loss:.3f} val_F1={val_f1:.3f}"
        )
        if bad >= patience:
            print(f"    early stopping на эпохе {epoch} (лучшая {best_epoch})")
            break

    cpu_time = time.process_time() - t0
    model.load_state_dict(best_state)
    return model, history, best_epoch, len(history), cpu_time, best_f1


def fit_model(
    Xtr, ytr, Xva, yva, Xte, seed: int, residual: bool = True, smoke: bool = False
) -> dict:
    model = ResNet1D(residual=residual)
    mon = RSSMonitor()
    mon.start()
    t_wall = time.perf_counter()
    model, history, best_epoch, stop_epoch, cpu_time, best_val = train_model(
        model, Xtr, ytr, Xva, yva, seed,
        max_epochs=12 if smoke else MAX_EPOCHS,
        patience=4 if smoke else PATIENCE,
    )
    wall = time.perf_counter() - t_wall
    mon.stop()
    prob_te = evaluate_probs(model, Xte)
    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "stop_epoch": stop_epoch,
        "best_val_f1": best_val,
        "cpu_time": cpu_time,
        "wall_time": wall,
        "peak_rss_mb": mon.peak / 1024 ** 2,
        "n_params": count_params(model),
        "prob_test": prob_te,
    }


# ----------------------------------------------------------------------------
# Огибающие спектры и физические частоты
# ----------------------------------------------------------------------------
def envelope_spectrum(x: np.ndarray, band=(2000.0, 5000.0)) -> tuple[np.ndarray, np.ndarray]:
    sos = sig.butter(4, band, btype="bandpass", fs=FS, output="sos")
    xb = sig.sosfiltfilt(sos, x.astype(np.float64))
    env = np.abs(sig.hilbert(xb))
    env = env - env.mean()
    w = np.hanning(env.size)
    spec = np.abs(np.fft.rfft(env * w)) / env.size
    freqs = np.fft.rfftfreq(env.size, 1.0 / FS)
    return freqs, spec


def peak_ratio(freqs: np.ndarray, spec: np.ndarray, f0: float) -> float:
    tol = max(2.0, 0.02 * f0)
    m = np.abs(freqs - f0) <= tol
    if not m.any():
        return float("nan")
    base = (freqs >= 20) & (freqs <= 500)
    return float(spec[m].max() / (np.median(spec[base]) + 1e-15))


def top_peak(freqs: np.ndarray, spec: np.ndarray, fmax: float = 500.0) -> tuple[float, float]:
    m = (freqs >= 5) & (freqs <= fmax)
    if not m.any():
        return float("nan"), float("nan")
    i = int(np.argmax(spec[m]))
    return float(freqs[m][i]), float(spec[m][i])


# ----------------------------------------------------------------------------
# Тестовая тренировка на 10 % данных
# ----------------------------------------------------------------------------
def run_smoke(ds: dict) -> dict:
    X_raw, y, load = ds["X_raw"], ds["y"], ds["load"]
    keep = []
    for i in range(len(FILE_SPECS)):
        idx = np.flatnonzero(ds["file_id"] == i)
        n = max(2, len(idx) // 10)
        pick = np.linspace(0, len(idx) - 1, n).round().astype(int)
        keep.extend(idx[pick])
    keep = np.sort(np.asarray(keep))
    Xs = normalize_windows(X_raw[keep])
    ys, ls = y[keep], load[keep]
    masks = split_masks(ls)
    print(f"\n[smoke] 10 % данных: {len(ys)} окон; "
          f"train={int(masks['train'].sum())}, val={int(masks['val'].sum())}, "
          f"test={int(masks['test'].sum())}")
    r = fit_model(
        Xs[masks["train"]], ys[masks["train"]],
        Xs[masks["val"]], ys[masks["val"]],
        Xs[masks["test"]], seed=42, smoke=True,
    )
    met = compute_metrics(ys[masks["test"]], r["prob_test"])
    info = {
        "n_windows": int(len(ys)),
        "n_train": int(masks["train"].sum()),
        "n_val": int(masks["val"].sum()),
        "n_test": int(masks["test"].sum()),
        "val_macro_f1": float(r["best_val_f1"]),
        "test_macro_f1": float(met["macro_f1"]),
        "test_accuracy": float(met["accuracy"]),
        "epochs": int(r["stop_epoch"]),
        "best_epoch": int(r["best_epoch"]),
        "cpu_time": float(r["cpu_time"]),
        "peak_rss_mb": float(r["peak_rss_mb"]),
        "n_params": int(r["n_params"]),
    }
    (RES_DIR / "smoke_summary.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  10 %: val F1 = {info['val_macro_f1']:.3f}, "
          f"test F1 = {info['test_macro_f1']:.3f}, "
          f"{info['epochs']} эпох, {info['cpu_time']:.1f} c CPU")
    return info


# ----------------------------------------------------------------------------
# Shortcut по частоте дискретизации
# ----------------------------------------------------------------------------
def _band_feats(X: np.ndarray, lo=5000.0, hi=6000.0, nb=4) -> np.ndarray:
    out = []
    for w in X:
        x = w.astype(np.float64) - w.mean()
        sp = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
        f = np.fft.rfftfreq(x.size, 1.0 / FS)
        tot = sp.sum() + 1e-15
        edges = np.linspace(lo, hi, nb + 1)
        e = [np.log10(sp[(f >= a) & (f < b)].sum() / tot + 1e-14)
             for a, b in zip(edges[:-1], edges[1:])]
        band = (f >= lo) & (f <= hi)
        slope = np.polyfit(f[band], np.log10(sp[band] / tot + 1e-14), 1)[0]
        out.append(e + [slope])
    return np.asarray(out)


def run_shortcut_check(signals_eq: dict) -> dict:
    """Проверяем, различаются ли normal и дефекты по полосе 5-6 кГц,
    где тракты заведомо разные (normal пришёл с 48 кГц, дефекты - с 12 кГц).
    Сравниваем native (только decimation normal) и equalized (общий ФНЧ).
    """
    print("\n[shortcut] domain-детектор норма/дефект по полосе 5-6 кГц...")
    out = {}
    for tag, signals in (("native", None), ("equalized", signals_eq)):
        if signals is None:
            signals, _ = load_signals(equalize=False)
        ds = make_windows(signals)
        F = _band_feats(ds["X_raw"])
        yy = (ds["y"] != 0).astype(int)
        tr = np.isin(ds["load"], TRAIN_LOADS)
        te = np.isin(ds["load"], TEST_LOADS)
        sc = StandardScaler().fit(F[tr])
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(F[tr]), yy[tr])
        prob = clf.predict_proba(sc.transform(F[te]))[:, 1]
        out[tag] = {
            "auc": float(roc_auc_score(yy[te], prob)),
            "accuracy": float(accuracy_score(yy[te], (prob > 0.5).astype(int))),
            "n_test": int(te.sum()),
        }
        print(f"  {tag}: AUC={out[tag]['auc']:.3f}, "
              f"accuracy={out[tag]['accuracy']:.3f}")
    return out


def run_occlusion(X_raw_test: np.ndarray, y_test: np.ndarray, model: nn.Module) -> list:
    """Идеальный ФНЧ на разных частотах: какая полоса нужна модели."""
    print("\n[shortcut] occlusion-тест полосы...")
    rows = []
    for cut in (6000.0, 5000.0, 4000.0, 3000.0, 2000.0):
        if cut >= FS / 2:
            Xo = X_raw_test.copy()
        else:
            F = np.fft.rfft(X_raw_test, axis=1)
            f = np.fft.rfftfreq(X_raw_test.shape[1], 1.0 / FS)
            F[:, f > cut] = 0.0
            Xo = np.fft.irfft(F, n=X_raw_test.shape[1], axis=1).astype(np.float32)
        prob = evaluate_probs(model, normalize_windows(Xo))
        met = compute_metrics(y_test, prob)
        rows.append({"cutoff_hz": float(cut), **met})
        print(f"  ФНЧ {cut:.0f} Гц: macro-F1={met['macro_f1']:.3f}, "
              f"цена={met['cost_per_1000']:.0f}")
    return rows


# ----------------------------------------------------------------------------
# Основной конвейер
# ----------------------------------------------------------------------------
def main(smoke: bool = False) -> None:
    global SMOKE, FIG_DIR, RES_DIR
    SMOKE = smoke
    if smoke:
        FIG_DIR = ROOT / "figures" / "smoke"
        RES_DIR = ROOT / "results" / "smoke"
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        RES_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    t_cpu_start = time.process_time()
    run_info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "sklearn": __import__("sklearn").__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "cpu_threads": CPU_THREADS,
        "seed": 42,
        "seeds": SEEDS if not smoke else [42],
        "smoke": smoke,
        "device": "cpu",
        "common_filter": {"taps": COMMON_TAPS, "cutoff_hz": COMMON_CUTOFF,
                          "kaiser_beta": COMMON_BETA},
        "window": WIN,
        "windows_per_file": WINDOWS_PER_FILE,
    }

    print("=" * 70)
    print("Задача 5, вариант 21: CWRU, ResNet1D")
    print("=" * 70)
    print("Устройство: cpu, потоков:", CPU_THREADS)
    print("Данные: 0,007\" 12k drive-end; normal 48 -> 12 кГц; общий ФНЧ 5,4 кГц")

    data = prepare_signals()
    ds = make_windows(data["signals"])
    X_raw, y, load = ds["X_raw"], ds["y"], ds["load"]
    X = normalize_windows(X_raw)
    masks = split_masks(load)

    print("\n[data] окон по частям:")
    for part, m in masks.items():
        print(f"  {part}: {int(m.sum())} ({len(np.unique(y[m]))} классов)")
    split_table = []
    for part, m in masks.items():
        for c in range(4):
            split_table.append(
                {"part": part, "class": CLASS_RU[c], "n": int(((y == c) & m).sum())}
            )
    pd.DataFrame(split_table).to_csv(RES_DIR / "split_table.csv", index=False)

    # --- тестовая тренировка на 10 % ---
    print("\n[1] Тестовая тренировка на 10 % данных...")
    smoke_info = run_smoke(ds)
    if smoke:
        print("\nГотово (smoke). Время:", round(time.perf_counter() - t_start, 1), "c")
        return

    # --- признаки + логистическая регрессия ---
    print("\n[2] Контроль: RMS/эксцесс + логистическая регрессия...")
    t_feat = time.process_time()
    F = build_features(X_raw)
    feature_cpu = time.process_time() - t_feat
    scaler = StandardScaler().fit(F[masks["train"]])
    Fs = scaler.transform(F)
    t_lr = time.process_time()
    best_C, best_val = 1.0, -1.0
    for C in (0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced")
        clf.fit(Fs[masks["train"]], y[masks["train"]])
        vf1 = f1_score(y[masks["val"]], clf.predict(Fs[masks["val"]]),
                       average="macro", zero_division=0)
        if vf1 > best_val:
            best_val, best_C = vf1, C
    lr_model = LogisticRegression(C=best_C, max_iter=5000, class_weight="balanced")
    lr_model.fit(Fs[masks["train"]], y[masks["train"]])
    lr_cpu = time.process_time() - t_lr
    prob_lr = lr_model.predict_proba(Fs)
    lr_metrics = compute_metrics(y[masks["test"]], prob_lr[masks["test"]])
    lr_metrics["best_C"] = best_C
    lr_metrics["n_params"] = int(lr_model.coef_.size + lr_model.intercept_.size)
    lr_metrics["cpu_time"] = float(lr_cpu)
    print(f"  LR: test macro-F1 = {lr_metrics['macro_f1']:.3f} (C={best_C}), "
          f"параметров {lr_metrics['n_params']}, CPU {lr_cpu:.2f} c")

    # --- ResNet1D и контрольная CNN без residual ---
    seeds = SEEDS
    results = {"resnet": [], "plain": []}
    run_rows = []
    for name, residual in (("resnet", True), ("plain", False)):
        print(f"\n[3] Обучение {name} (residual={residual})...")
        for seed in seeds:
            print(f"  seed={seed}")
            r = fit_model(
                X[masks["train"]], y[masks["train"]],
                X[masks["val"]], y[masks["val"]],
                X[masks["test"]], seed=seed, residual=residual,
            )
            r["seed"] = seed
            r["metrics"] = compute_metrics(y[masks["test"]], r["prob_test"])
            r["val_metrics"] = compute_metrics(
                y[masks["val"]], evaluate_probs(r["model"], X[masks["val"]])
            )
            r["train_metrics"] = compute_metrics(
                y[masks["train"]], evaluate_probs(r["model"], X[masks["train"]])
            )
            results[name].append(r)
            run_rows.append({
                "model": name, "seed": seed,
                "epochs": r["stop_epoch"], "best_epoch": r["best_epoch"],
                "cpu_time": r["cpu_time"], "wall_time": r["wall_time"],
                "peak_rss_mb": r["peak_rss_mb"],
                "val_macro_f1": r["val_metrics"]["macro_f1"],
                **{k: r["metrics"][k] for k in
                   ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc_ovr",
                    "miss_rate", "false_alarm_rate", "cost_per_1000")},
            })

            print(f"    test macro-F1 = {r['metrics']['macro_f1']:.3f}, "
                  f"эпох={r['stop_epoch']}, лучшая={r['best_epoch']}, "
                  f"CPU={r['cpu_time']:.1f} c, RAM={r['peak_rss_mb']:.0f} МБ")
    pd.DataFrame(run_rows).to_csv(RES_DIR / "runs.csv", index=False)

    # --- шум ---
    print("\n[4] Чувствительность к шуму...")
    snr_levels = [10, 5, 0, -5]
    noise_rows = []
    noise_probs = {name: {} for name in ("resnet", "plain")}
    lr_noise_probs = {}
    Xte_raw = X_raw[masks["test"]]
    yte = y[masks["test"]]
    for snr in snr_levels:
        rng = np.random.default_rng(1000 + snr)
        Xn_raw = add_noise(Xte_raw, snr, rng)
        Xn = normalize_windows(Xn_raw)
        for name in ("resnet", "plain"):
            probs = [evaluate_probs(r["model"], Xn) for r in results[name]]
            for r, p in zip(results[name], probs):
                r.setdefault("noise_probs", {})[snr] = p
            per_met = [compute_metrics(yte, p) for p in probs]
            mt_mean = {
                key: float(np.mean([m[key] for m in per_met]))
                for key in ("accuracy", "balanced_accuracy", "macro_f1",
                            "roc_auc_ovr", "miss_rate", "false_alarm_rate",
                            "cost_per_1000")
            }
            noise_rows.append({
                "model": name, "snr_db": snr, **mt_mean,
                "macro_f1_std": float(np.std([m["macro_f1"] for m in per_met])),
                "cost_per_1000_std": float(np.std(
                    [m["cost_per_1000"] for m in per_met]
                )),
            })
            prob_ens_n = np.mean(probs, axis=0)
            noise_probs[name][snr] = prob_ens_n
            mt_ens = compute_metrics(yte, prob_ens_n)
            noise_rows.append({
                "model": f"{name}_ensemble", "snr_db": snr, **mt_ens,
                "macro_f1_std": 0.0, "cost_per_1000_std": 0.0,
            })
        Fn = build_features(Xn_raw)
        prob_lr_n = lr_model.predict_proba(scaler.transform(Fn))
        lr_noise_probs[snr] = prob_lr_n
        mt = compute_metrics(yte, prob_lr_n)
        noise_rows.append({"model": "features_lr", "snr_db": snr, **mt,
                           "macro_f1_std": 0.0, "cost_per_1000_std": 0.0})
        print(f"  SNR={snr:>3} дБ: ResNet F1="
              f"{next(x for x in noise_rows if x['model'] == 'resnet' and x['snr_db'] == snr)['macro_f1']:.3f}, "
              f"plain="
              f"{next(x for x in noise_rows if x['model'] == 'plain' and x['snr_db'] == snr)['macro_f1']:.3f}, "
              f"LR={mt['macro_f1']:.3f}")
    pd.DataFrame(noise_rows).to_csv(RES_DIR / "noise_robustness.csv", index=False)

    # --- сводка по моделям ---
    def agg(rows, key):
        vals = [r["metrics"][key] for r in rows]
        return float(np.mean(vals)), float(np.std(vals))

    summary_rows = []
    for name in ("resnet", "plain"):
        rows = results[name]
        row = {
            "model": name,
            "n_params": rows[0]["n_params"],
            "cpu_time": float(np.mean([r["cpu_time"] for r in rows])),
            "cpu_time_std": float(np.std([r["cpu_time"] for r in rows])),
            "wall_time": float(np.mean([r["wall_time"] for r in rows])),
            "peak_rss_mb": float(np.max([r["peak_rss_mb"] for r in rows])),
            "epochs": float(np.mean([r["stop_epoch"] for r in rows])),
            "best_epoch": float(np.mean([r["best_epoch"] for r in rows])),
        }
        for key in ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc_ovr",
                    "miss_rate", "false_alarm_rate", "cost_per_1000"):
            m, s = agg(rows, key)
            row[key] = m
            row[key + "_std"] = s
        med = int(np.argsort([r["metrics"]["macro_f1"] for r in rows])[len(rows) // 2])
        row["confusion"] = rows[med]["metrics"]["confusion"]
        row["per_class_f1"] = rows[med]["metrics"]["per_class_f1"]
        row["seed_median"] = int(rows[med]["seed"])
        summary_rows.append(row)

    summary_rows.append({
        "model": "features_lr", "n_params": lr_metrics["n_params"],
        "cpu_time": lr_metrics["cpu_time"], "cpu_time_std": 0.0,
        "wall_time": lr_metrics["cpu_time"], "peak_rss_mb": float("nan"),
        "epochs": 0.0, "best_epoch": 0.0,
        "confusion": lr_metrics["confusion"],
        "per_class_f1": lr_metrics["per_class_f1"],
        **{k: lr_metrics[k] for k in
           ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc_ovr",
            "miss_rate", "false_alarm_rate", "cost_per_1000")},
        **{k + "_std": 0.0 for k in
           ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc_ovr",
            "miss_rate", "false_alarm_rate", "cost_per_1000")},
    })

    # ансамбль ResNet по 3 seed
    prob_ens = np.mean([r["prob_test"] for r in results["resnet"]], axis=0)
    prob_ens_all = np.mean([evaluate_probs(r["model"], X) for r in results["resnet"]],
                           axis=0)
    ens_metrics = compute_metrics(yte, prob_ens)
    summary_rows.append({
        "model": "resnet_ensemble", "n_params": results["resnet"][0]["n_params"],
        "cpu_time": float(sum(r["cpu_time"] for r in results["resnet"])),
        "cpu_time_std": 0.0,
        "wall_time": float(sum(r["wall_time"] for r in results["resnet"])),
        "peak_rss_mb": float(max(r["peak_rss_mb"] for r in results["resnet"])),
        "epochs": float(sum(r["stop_epoch"] for r in results["resnet"])),
        "best_epoch": float(sum(r["best_epoch"] for r in results["resnet"])),
        **ens_metrics,
        **{k + "_std": 0.0 for k in
           ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc_ovr",
            "miss_rate", "false_alarm_rate", "cost_per_1000")},
    })
    # ансамбль plain
    prob_ens_plain = np.mean([r["prob_test"] for r in results["plain"]], axis=0)
    ens_plain = compute_metrics(yte, prob_ens_plain)
    summary_rows.append({
        "model": "plain_ensemble", "n_params": results["plain"][0]["n_params"],
        "cpu_time": float(sum(r["cpu_time"] for r in results["plain"])),
        "cpu_time_std": 0.0,
        "wall_time": float(sum(r["wall_time"] for r in results["plain"])),
        "peak_rss_mb": float(max(r["peak_rss_mb"] for r in results["plain"])),
        "epochs": float(sum(r["stop_epoch"] for r in results["plain"])),
        "best_epoch": float(sum(r["best_epoch"] for r in results["plain"])),
        **ens_plain,
        **{k + "_std": 0.0 for k in
           ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc_ovr",
            "miss_rate", "false_alarm_rate", "cost_per_1000")},
    })
    pd.DataFrame(summary_rows).to_csv(RES_DIR / "model_summary.csv", index=False)

    # --- метрики по нагрузкам ---
    print("\n[5] Метрики по нагрузкам...")
    per_load_rows = []
    for name in ("resnet", "plain"):
        for ld in (0, 1, 2, 3):
            m = load == ld
            f1s = []
            for r in results[name]:
                p = r["prob_test"] if ld == 3 else evaluate_probs(r["model"], X[m])
                f1s.append(f1_score(y[m], p.argmax(axis=1), average="macro",
                                    zero_division=0))
            per_load_rows.append({"model": name, "load": ld,
                                  "macro_f1": float(np.mean(f1s)),
                                  "macro_f1_std": float(np.std(f1s))})
    for ld in (0, 1, 2, 3):
        m = load == ld
        per_load_rows.append({
            "model": "features_lr", "load": ld,
            "macro_f1": float(f1_score(y[m], prob_lr[m].argmax(axis=1),
                                       average="macro", zero_division=0)),
            "macro_f1_std": 0.0,
        })
    for ld in (0, 1, 2, 3):
        m = load == ld
        per_load_rows.append({
            "model": "resnet_ensemble", "load": ld,
            "macro_f1": float(f1_score(y[m], prob_ens_all[m].argmax(axis=1),
                                       average="macro", zero_division=0)),
            "macro_f1_std": 0.0,
        })
    pd.DataFrame(per_load_rows).to_csv(RES_DIR / "per_load_f1.csv", index=False)

    # --- физические частоты и огибающие ---
    print("\n[6] Огибающие спектры и частоты дефектов...")
    test_specs = [s for s in FILE_SPECS if s["load"] == 3]
    env_data = {}
    phys_rows = []
    for spec in test_specs:
        c = spec["cls"]
        x = data["signals"][spec["file"]]
        f, s = envelope_spectrum(x)
        env_data[c] = (f, s)
        ff = fault_freqs(spec["rpm"])
        f0_name = {0: "fr", 1: "BPFI", 2: "BPFO", 3: "BSF"}[c]
        f0 = ff[f0_name]
        r1 = peak_ratio(f, s, f0)
        r2 = peak_ratio(f, s, 2 * f0)
        fp, ap = top_peak(f, s)
        phys_rows.append({
            "class": CLASS_RU[c], "file": spec["file"], "rpm": spec["rpm"],
            "f0_name": f0_name, "f0_hz": float(f0),
            "ratio_f0": float(r1), "ratio_2f0": float(r2),
            "top_peak_hz": float(fp), "top_peak_ratio": float(ap),
        })
        print(f"  {CLASS_RU[c]}: {f0_name}={f0:.1f} Гц, "
              f"пик/медиана={r1:.1f}, 2f0={r2:.1f}")
    pd.DataFrame(phys_rows).to_csv(RES_DIR / "physical_peaks.csv", index=False)

    # --- shortcut и occlusion ---
    shortcut = run_shortcut_check(data["signals"])
    pd.DataFrame([
        {"tag": k, **v} for k, v in shortcut.items()
    ]).to_csv(RES_DIR / "shortcut.csv", index=False)

    # медианный по test F1 seed (при равенстве - первый)
    f1s = [r["metrics"]["macro_f1"] for r in results["resnet"]]
    med_idx = int(np.argsort(f1s)[len(f1s) // 2])
    med_model = results["resnet"][med_idx]["model"]
    occlusion = run_occlusion(Xte_raw, yte, med_model)
    pd.DataFrame(occlusion).to_csv(RES_DIR / "occlusion.csv", index=False)

    # --- графики ---
    print("\n[7] Графики...")
    plot_split_scheme(ds, masks)
    plot_architecture()
    plot_confusion_perload(results, y, load, masks, lr_noise_probs)
    plot_learning_curves(results)
    plot_ablation_noise(summary_rows, noise_rows)
    plot_roc_pr(results, y, masks)
    plot_waveforms_spectra(X_raw, y, load)
    plot_envelope(env_data, phys_rows)
    plot_failures(results, Xte_raw, yte, phys_rows)
    plot_shortcut(shortcut, occlusion)

    # --- сохранение историй и предсказаний ---
    hist_rows = []
    for name in ("resnet", "plain"):
        for r in results[name]:
            for h in r["history"]:
                hist_rows.append({"model": name, "seed": r["seed"], **h})
    pd.DataFrame(hist_rows).to_csv(RES_DIR / "histories.csv", index=False)

    test_idx = np.flatnonzero(masks["test"])
    pred_rows = []
    for k, i in enumerate(test_idx):
        row = {"true": int(y[i]), "pred": int(prob_ens.argmax(axis=1)[k]),
               "load": int(load[i]), "file_id": int(ds["file_id"][i]),
               "file": FILE_SPECS[int(ds["file_id"][i])]["file"]}
        for c in range(4):
            row[f"p{c}"] = float(prob_ens[k, c])
        pred_rows.append(row)
    pd.DataFrame(pred_rows).to_csv(RES_DIR / "test_predictions.csv", index=False)

    # --- сводка ---
    summary = {
        "run_info": run_info,
        "files": data["meta"],
        "splits": {part: int(m.sum()) for part, m in masks.items()},
        "windows_total": int(len(y)),
        "smoke_run": smoke_info,
        "shortcut": shortcut,
        "occlusion": occlusion,
        "models": summary_rows,
        "per_load": per_load_rows,
        "runs": run_rows,
        "noise": noise_rows,
        "physical_peaks": phys_rows,
        "total_wall_time_sec": time.perf_counter() - t_start,
        "total_cpu_time_sec": time.process_time() - t_cpu_start,
        "feature_cpu_time_sec": feature_cpu,
        "limits": {"max_windows": 2000, "max_epochs": MAX_EPOCHS,
                   "max_cpu_hours": 1.0},
    }
    (RES_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nГотово. Время:", round(summary["total_wall_time_sec"], 1), "c")
    print("Результаты в results/, рисунки в figures/")


# ----------------------------------------------------------------------------
# Графики
# ----------------------------------------------------------------------------
def plot_split_scheme(ds: dict, masks: dict) -> None:
    """Схема разбиения: строки — классы, столбцы — нагрузки, в клетках — файл.

    Схема показывает главное требование варианта: файл и нагрузка целиком
    попадают только в одну часть выборки, поэтому соседние окна одного файла
    не оказываются по разные стороны разбиения.
    """
    fig, ax = plt.subplots(figsize=(9.4 * FIG_SCALE, 4.6 * FIG_SCALE))
    ax.set_xlim(-1.75, 4.0)
    ax.set_ylim(-0.55, 5.55)
    ax.axis("off")

    part_color = {0: "#4c72b0", 1: "#4c72b0", 2: "#dd8452", 3: "#55a868"}
    part_label = {0: "обучение", 1: "обучение", 2: "проверка", 3: "тест"}

    for j, load in enumerate((0, 1, 2, 3)):
        color = part_color[load]
        for i, cls in enumerate(range(4)):
            spec = next(s for s in FILE_SPECS if s["cls"] == cls and s["load"] == load)
            n = int(((ds["y"] == cls) & (ds["load"] == load)).sum())
            y = 3 - i
            ax.add_patch(plt.Rectangle((j, y), 1, 1, facecolor=color, alpha=0.16,
                                       edgecolor="white", lw=2.0))
            ax.text(j + 0.5, y + 0.63, spec["file"], ha="center", va="center",
                    fontsize=9.5, fontweight="bold")
            ax.text(j + 0.5, y + 0.30, f"{n} окон", ha="center", va="center",
                    fontsize=7.5, color="#333333")
        ax.text(j + 0.5, 4.55, f"{load} hp", ha="center", va="center", fontsize=10)

    ax.text(-0.08, 4.55, "Нагрузка", ha="right", va="center", fontsize=10)
    for i, name in enumerate(CLASS_RU):
        ax.text(-0.08, 3 - i + 0.5, name, ha="right", va="center", fontsize=9)

    spans = ((0, 2, "Обучение — 989 окон", "#4c72b0"),
             (2, 3, "Проверка — 500", "#dd8452"),
             (3, 4, "Тест — 500", "#55a868"))
    for x0, x1, label, color in spans:
        ax.add_patch(plt.Rectangle((x0 + 0.02, 5.05), x1 - x0 - 0.04, 0.16,
                                   facecolor=color, edgecolor="none"))
        ax.text((x0 + x1) / 2, 5.32, label, ha="center", va="center",
                fontsize=8.5, color=color, fontweight="bold")

    ax.text(2.0, -0.42,
            "В клетке — mat-файл и число неперекрывающихся окон по 512 отсчётов; "
            "файл целиком относится только к одной части выборки",
            ha="center", va="center", fontsize=8, color="#333333")
    ax.set_title(f"Разбиение данных по нагрузкам: всего {len(ds['y'])} окон",
                 fontsize=11, pad=4)
    savefig(fig, "01_split_scheme.png")


def plot_architecture() -> None:
    fig, ax = plt.subplots(figsize=(9.4 * FIG_SCALE, 3.5 * FIG_SCALE))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")

    def box(x, y, w, h, text, color="#dce6f2"):
        r = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#333333", lw=1.0)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5)

    box(0.1, 1.05, 1.05, 0.95, "Вход\n512×1", "#f2f2f2")
    box(1.4, 1.05, 1.15, 0.95, "Conv 7×1\n16 + BN\n+ ReLU")
    box(2.8, 1.05, 1.3, 0.95, "Блок 1\n16 кан., d=1")
    box(4.35, 1.05, 1.3, 0.95, "Блок 2\n16 кан., d=2")
    box(5.9, 1.05, 1.3, 0.95, "Блок 3\n16 кан., d=4")
    box(7.45, 1.05, 0.85, 0.95, "GAP\n16")
    box(8.55, 1.05, 1.05, 0.95, "FC\n4 класса", "#f7e2d4")
    for x0, x1 in ((1.15, 1.4), (2.55, 2.8), (4.1, 4.35), (5.65, 5.9),
                   (7.2, 7.45), (8.3, 8.55)):
        ax.annotate("", xy=(x1, 1.52), xytext=(x0, 1.52),
                    arrowprops=dict(arrowstyle="->", lw=1.0, color="#333333"))
    for x in (3.45, 5.0, 6.55):
        ax.annotate("", xy=(x + 0.52, 2.12), xytext=(x - 0.52, 2.12),
                    arrowprops=dict(arrowstyle="->", lw=0.9, color="#c44e52",
                                    connectionstyle="arc3,rad=-0.45"))
        ax.text(x, 2.48, "+ x", ha="center", fontsize=9, color="#c44e52")
    ax.text(5.0, 0.52, "3 остаточных блока: y = ReLU(F(x) + x), F — две свёртки 3×1",
            ha="center", fontsize=9.5)
    ax.set_title("Схема ResNet1D (5 124 параметра)", fontsize=11)
    savefig(fig, "02_architecture.png")


def plot_learning_curves(results) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2 * FIG_SCALE, 3.9 * FIG_SCALE))
    for name, color, label in (("resnet", "#4c72b0", "ResNet1D"),
                               ("plain", "#dd8452", "CNN без residual")):
        rows = results[name]
        max_len = max(len(r["history"]) for r in rows)
        tl = np.full((len(rows), max_len), np.nan)
        vl = np.full((len(rows), max_len), np.nan)
        vf = np.full((len(rows), max_len), np.nan)
        for k, r in enumerate(rows):
            h = r["history"]
            tl[k, :len(h)] = [e["train_loss"] for e in h]
            vl[k, :len(h)] = [e["val_loss"] for e in h]
            vf[k, :len(h)] = [e["val_macro_f1"] for e in h]
        ep = np.arange(1, max_len + 1)
        axes[0].plot(ep, np.nanmean(tl, axis=0), color=color, label=f"{label}, обучение")
        axes[0].plot(ep, np.nanmean(vl, axis=0), color=color, ls="--",
                     label=f"{label}, проверка")
        axes[1].plot(ep, np.nanmean(vf, axis=0), color=color, label=label)
        axes[1].fill_between(ep, np.nanmean(vf, axis=0) - np.nanstd(vf, axis=0),
                             np.nanmean(vf, axis=0) + np.nanstd(vf, axis=0),
                             color=color, alpha=0.15)
        stop = int(np.median([r["stop_epoch"] for r in rows]))
        best = int(np.median([r["best_epoch"] for r in rows]))
        axes[1].axvline(stop, color=color, ls=":", lw=1.1)
        mean_vf = np.nanmean(vf, axis=0)
        axes[1].plot([best], [mean_vf[min(best, len(mean_vf)) - 1]], "o", ms=4,
                     color=color)
    axes[0].set_xlabel("эпоха")
    axes[0].set_ylabel("кросс-энтропия")
    axes[0].set_title("Кривые потерь (среднее по 3 seed)")
    axes[0].legend(fontsize=8.5)
    axes[1].set_xlabel("эпоха")
    axes[1].set_ylabel("макро-F1 на проверке")
    axes[1].set_title("Проверочный макро-F1")
    axes[1].legend(fontsize=9)
    axes[1].set_ylim(0.0, 1.05)
    savefig(fig, "04_learning_curves.png")


def plot_waveforms_spectra(X_raw, y, load) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(10.6 * FIG_SCALE, 9.0 * FIG_SCALE))
    m = load == 3
    t = np.arange(WIN) / FS * 1000.0
    for c in range(4):
        idx = np.flatnonzero((y == c) & m)
        i = int(idx[0])
        x = X_raw[i].astype(np.float64)
        x = x - x.mean()
        axes[c, 0].plot(t, x, lw=0.8, color=COLORS[c])
        axes[c, 0].set_ylabel("а, отн. ед.")
        axes[c, 0].set_title(f"{CLASS_RU[c]}: осциллограмма", fontsize=9)
        spec = np.abs(np.fft.rfft(x * np.hanning(x.size))) / x.size
        freqs = np.fft.rfftfreq(x.size, 1.0 / FS)
        db = 20 * np.log10(spec / (spec.max() + 1e-15) + 1e-6)
        axes[c, 1].plot(freqs / 1000, db, lw=0.8, color=COLORS[c])
        axes[c, 1].set_xlim(0, 6)
        axes[c, 1].set_ylim(-70, 3)
        axes[c, 1].set_title(f"{CLASS_RU[c]}: амплитудный спектр", fontsize=9)
        axes[c, 1].set_ylabel("амплитуда, дБ")
    for ax in axes[-1]:
        ax.set_xlabel("время, мс" if ax is axes[-1, 0] else "частота, кГц")
    fig.suptitle("Типичные окна 512 отсчётов (42,7 мс) при нагрузке 3 hp; "
                 "спектр нормирован на максимум", fontsize=11)
    savefig(fig, "07_waveforms_spectra.png")


def plot_confusion_perload(results, y, load, masks, lr_noise_probs) -> None:
    rows = results["resnet"]
    f1s = [r["metrics"]["macro_f1"] for r in rows]
    r = rows[int(np.argsort(f1s)[len(f1s) // 2])]
    cm = np.asarray(r["metrics"]["confusion"], dtype=int)

    fig, axes = plt.subplots(1, 2, figsize=(11.6 * FIG_SCALE, 4.4 * FIG_SCALE),
                             gridspec_kw={"width_ratios": [1.0, 1.3]})
    im = axes[0].imshow(cm, cmap="Blues", vmin=0, vmax=max(1, int(cm.max())))
    for i in range(4):
        for j in range(4):
            axes[0].text(j, i, f"{cm[i, j]:d}", ha="center", va="center",
                         color="white" if cm[i, j] > 0.55 * cm.max() else "black",
                         fontsize=9)
    cm_labels = ["Норма", "Внутр.", "Внеш.", "Тело"]
    axes[0].set_xticks(range(4), cm_labels, fontsize=9)
    axes[0].set_yticks(range(4), cm_labels, fontsize=9)
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].set_xlabel("предсказание")
    axes[0].set_ylabel("истина")
    axes[0].set_title(f"Матрица ошибок, тест 3 hp (seed {r['seed']})", fontsize=10)
    cbar = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.03)
    cbar.set_label("окон", fontsize=8.5)

    pl = pd.read_csv(RES_DIR / "per_load_f1.csv")
    x = np.arange(4)
    width = 0.26
    for k, (name, label, color) in enumerate(
        (("features_lr", "Признаки + LR", "#8c8c8c"),
         ("plain", "CNN без residual", "#dd8452"),
         ("resnet", "ResNet1D", "#4c72b0"))
    ):
        vals = [float(pl[(pl.model == name) & (pl.load == ld)]["macro_f1"].iloc[0])
                for ld in range(4)]
        errs = [float(pl[(pl.model == name) & (pl.load == ld)]["macro_f1_std"].iloc[0])
                for ld in range(4)]
        pos = x + (k - 1) * width
        axes[1].bar(pos, vals, width, yerr=errs, label=label,
                    color=color, capsize=3)
    axes[1].set_xticks(x, [f"{LOAD_NAMES[ld]}\n" + ("тест" if ld == 3 else
                                                    "проверка" if ld == 2 else "обучение")
                           for ld in range(4)], fontsize=9)
    axes[1].set_ylim(0, 1.10)
    axes[1].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[1].set_ylabel("макро-F1")
    axes[1].set_title("Макро-F1 по нагрузкам: 0, 1 — обучение; 2 — проверка; 3 — тест",
                      fontsize=10)
    axes[1].legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.30),
                   ncol=3, frameon=False)
    savefig(fig, "03_confusion_perload.png")


def plot_ablation_noise(summary_rows, noise_rows) -> None:
    """Ablation остаточных связей: статистическая и физическая ошибки.

    Слева — макро-F1 (статистическая ошибка), в центре — доля пропущенных
    дефектов (физическая ошибка, самая дорогая на практике), справа —
    эксплуатационная цена ошибки. Все модели обучены при одном бюджете.
    """
    df = pd.DataFrame(noise_rows)
    fig, axes = plt.subplots(1, 3, figsize=(12.8 * FIG_SCALE, 4.0 * FIG_SCALE))
    order = [("features_lr", "Признаки + LR", "#8c8c8c"),
             ("plain", "CNN без residual", "#dd8452"),
             ("resnet", "ResNet1D", "#4c72b0")]
    for name, label, color in order:
        sub = df[df.model == name].sort_values("snr_db", ascending=False)
        axes[0].plot(sub.snr_db, sub.macro_f1, "o-", label=label, color=color, ms=4)
        axes[0].fill_between(sub.snr_db, sub.macro_f1 - sub.macro_f1_std,
                             sub.macro_f1 + sub.macro_f1_std, color=color, alpha=0.12)
        axes[1].plot(sub.snr_db, 100.0 * sub.miss_rate, "o-", label=label,
                     color=color, ms=4)
        axes[2].plot(sub.snr_db, sub.cost_per_1000, "o-", label=label,
                     color=color, ms=4)
        axes[2].fill_between(sub.snr_db,
                             sub.cost_per_1000 - sub.cost_per_1000_std,
                             sub.cost_per_1000 + sub.cost_per_1000_std,
                             color=color, alpha=0.12)

    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("макро-F1")
    axes[0].set_title("Статистическая ошибка:\nмакро-F1")
    axes[0].legend(fontsize=8.5, loc="lower left")
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("пропуск дефекта, %")
    axes[1].set_title("Физическая ошибка:\nпропуск дефекта")
    axes[2].set_ylim(0, None)
    axes[2].set_ylabel("цена ошибки на 1000 окон, у. е.")
    axes[2].set_title("Цена ошибки на 1000 окон")
    for ax in axes:
        ax.set_xlabel("SNR, дБ")
        ax.set_xticks([10, 5, 0, -5])
        ax.invert_xaxis()
    fig.suptitle("Ablation остаточных связей и чувствительность к шуму (тест 3 hp)",
                 fontsize=11)
    savefig(fig, "05_ablation_noise.png")


def plot_roc_pr(results, y, masks) -> None:
    rows = results["resnet"]
    f1s = [r["metrics"]["macro_f1"] for r in rows]
    r = rows[int(np.argsort(f1s)[len(f1s) // 2])]
    prob = r["noise_probs"][5]
    yte = y[masks["test"]]
    fig, axes = plt.subplots(1, 2, figsize=(10.2 * FIG_SCALE, 3.9 * FIG_SCALE))
    for c in range(4):
        yc = (yte == c).astype(int)
        fpr, tpr, _ = roc_curve(yc, prob[:, c])
        axes[0].plot(fpr, tpr, color=COLORS[c],
                     label=f"{CLASS_SHORT[c]} (AUC={auc(fpr, tpr):.3f})")
        prec, rec, _ = precision_recall_curve(yc, prob[:, c])
        ap = average_precision_score(yc, prob[:, c])
        axes[1].plot(rec, prec, color=COLORS[c],
                     label=f"{CLASS_SHORT[c]} (AP={ap:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set_xlabel("доля ложных тревог")
    axes[0].set_ylabel("доля верных обнаружений")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.02)
    axes[0].set_title("ROC, один-против-остальных (SNR 5 дБ)")
    axes[0].legend(fontsize=7.2, loc="lower right")
    axes[1].set_xlabel("полнота")
    axes[1].set_ylabel("точность")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("PR-кривые по классам (SNR 5 дБ)")
    axes[1].legend(fontsize=7.2, loc="lower left")
    savefig(fig, "06_roc_pr.png")


def plot_envelope(env_data, phys_rows) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.2 * FIG_SCALE, 6.5 * FIG_SCALE), sharex=True)
    for c, ax in enumerate(axes.ravel()):
        f, s = env_data[c]
        m = f <= 500
        ax.plot(f[m], s[m], color=COLORS[c], lw=0.9)
        row = next(r for r in phys_rows if r["class"] == CLASS_RU[c])
        f0 = row["f0_hz"]
        for k in (1, 2):
            ax.axvline(k * f0, color="crimson", ls="--", lw=0.8,
                       label=("f₀" if k == 1 else "2f₀"))
        ax.set_title(f"{CLASS_RU[c]} ({row['f0_name']} = {f0:.1f} Гц; "
                     f"пик/медиана = {row['ratio_f0']:.1f})", fontsize=8.5)
        ax.set_ylabel("огибающая, отн. ед.")
        ax.legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("частота огибающей, Гц")
    fig.suptitle("Спектры огибающей полных записей (полоса 2–5 кГц), тест 3 hp",
                 fontsize=11)
    savefig(fig, "08_envelope_spectra.png")


def _pick_failures(results, yte):
    """Два наиболее уверенных ошибочных окна при SNR 5 дБ."""
    rows = results["resnet"]
    # seed с наименьшим F1 при 5 дБ
    scores = []
    for r in rows:
        prob = r["noise_probs"][5]
        scores.append(f1_score(yte, prob.argmax(1), average="macro"))
    k = int(np.argmin(scores))
    r = rows[k]
    prob = r["noise_probs"][5]
    pred = prob.argmax(1)
    err = np.flatnonzero(pred != yte)
    if len(err) < 2:
        err = np.argsort(-np.abs(prob.max(1) - prob[np.arange(len(yte)), yte]))[:2]
    conf = prob[err, pred[err]] - prob[err, yte[err]]
    order = np.argsort(-conf)
    picks = err[order][:2]
    return r, prob, picks


def plot_failures(results, Xte_raw, yte, phys_rows) -> None:
    r, prob, picks = _pick_failures(results, yte)
    rng = np.random.default_rng(1005)
    Xte_noisy = add_noise(Xte_raw, 5, rng)
    fig, axes = plt.subplots(len(picks), 2, figsize=(10.4 * FIG_SCALE, 3.5 * len(picks) * FIG_SCALE),
                             squeeze=False)
    t = np.arange(WIN) / FS * 1000.0
    for row, j in enumerate(picks):
        x = Xte_noisy[j].astype(np.float64)
        x = x - x.mean()
        axes[row, 0].plot(t, x, color="#333333", lw=0.9)
        axes[row, 0].set_xlabel("время, мс")
        axes[row, 0].set_ylabel("а, отн. ед.")
        axes[row, 0].set_title(
            f"Истина: {CLASS_RU[yte[j]]}\n"
            f"предсказано: {CLASS_RU[prob[j].argmax()]} "
            f"(P={prob[j, yte[j]]:.2f})", fontsize=9
        )
        f, s = envelope_spectrum(Xte_noisy[j])
        m = f <= 500
        axes[row, 1].plot(f[m], s[m], color="#c44e52", lw=0.9)
        true_row = next(z for z in phys_rows if z["class"] == CLASS_RU[yte[j]])
        pred_row = next(z for z in phys_rows
                        if z["class"] == CLASS_RU[prob[j].argmax()])
        axes[row, 1].axvline(true_row["f0_hz"], color="black", ls="--", lw=0.9,
                             label="f₀ истины")
        axes[row, 1].axvline(pred_row["f0_hz"], color="#4c72b0", ls=":", lw=0.9,
                             label="f₀ предсказания")
        axes[row, 1].set_xlabel("частота огибающей, Гц")
        axes[row, 1].set_ylabel("огибающая, отн. ед.")
        axes[row, 1].set_title("спектр огибающей зашумлённого окна (SNR 5 дБ)",
                               fontsize=9)
        axes[row, 1].legend(fontsize=7)
    fig.suptitle("Два характерных неудачных примера при SNR 5 дБ", fontsize=11)
    savefig(fig, "09_failures.png")


def plot_shortcut(shortcut, occlusion) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4 * FIG_SCALE, 3.7 * FIG_SCALE))
    labels = ["исходные записи\n(normal 48 кГц, дефект 12 кГц)",
              "после общего ФНЧ\n5,4 кГц"]
    vals = [shortcut["native"]["auc"], shortcut["equalized"]["auc"]]
    bars = axes[0].bar(np.arange(2), vals, color=["#c44e52", "#55a868"], width=0.55)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}",
                     ha="center", fontsize=10)
    axes[0].axhline(0.5, color="black", ls="--", lw=0.8)
    axes[0].set_xticks(np.arange(2), labels, fontsize=9)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_ylabel("AUC, норма/дефект")
    axes[0].set_title("Shortcut по полосе 5-6 кГц")

    oc = pd.DataFrame(occlusion)
    axes[1].plot(oc.cutoff_hz / 1000, oc.macro_f1, "o-", color="#4c72b0")
    axes[1].axvline(5.0, color="crimson", ls="--", lw=0.9, label="срез 5 кГц")
    axes[1].set_xlabel("идеальный ФНЧ, кГц")
    axes[1].set_ylabel("макро-F1 на тесте")
    axes[1].set_ylim(0, 1.05)
    axes[1].invert_xaxis()
    axes[1].set_title("Occlusion: какая полоса нужна модели")
    axes[1].legend(fontsize=9)
    savefig(fig, "10_shortcut.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(smoke=args.smoke)
