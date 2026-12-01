# -*- coding: utf-8 -*-
"""Полный конвейер задачи 5 (вариант 21) одной командой.

Шаги:
  1. проверка и при необходимости скачивание 16 mat-файлов CWRU
     (размер и SHA256; повторный запуск ничего не качает);
  2. расчёт данных, обучение ResNet1D и контролей, ablation, шум,
     shortcut, графики, таблицы, results/summary.json;
  3. сборка report.pdf и report.html из report.md.

Запуск:
  python run.py           # использует готовые results/, если они свежие
  python run.py --force   # принудительно пересчитать всё заново
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
SUMMARY = ROOT / "results" / "summary.json"


def run(script: str) -> None:
    print(f"\n=== {script} ===", flush=True)
    t0 = time.perf_counter()
    subprocess.run([sys.executable, str(SRC / script)], cwd=ROOT, check=True)
    print(f"=== {script}: {time.perf_counter() - t0:.1f} c ===", flush=True)


def is_fresh() -> bool:
    """Результаты есть и новее кода, который их считает."""
    if not SUMMARY.exists():
        return False
    built = SUMMARY.stat().st_mtime
    return (SRC / "analysis.py").stat().st_mtime <= built


def main() -> None:
    force = "--force" in sys.argv[1:]
    t0 = time.perf_counter()
    run("download_data.py")
    if force or not is_fresh():
        run("analysis.py")
    else:
        print("\n[analysis] results/summary.json новее src/analysis.py — "
              "пересчёт пропущен (python run.py --force для пересчёта)")
    run("make_report.py")
    print(
        f"\nГотово: report.pdf, report.html. "
        f"Полное время: {time.perf_counter() - t0:.1f} c"
    )


if __name__ == "__main__":
    main()
