# st117208 — Задача 2 (30.09.2026)

**Вариант 12. «Поиск радиопульсаров» (бинарная классификация, UCI HTRU2)**

## Что сделано

* EDA: распределение классов (пульсар 9.16% vs шум 90.84%), предметные графики (2 признака цветом по классу), корреляционная матрица;
* Модели: DummyClassifier (база), логистическая регрессия, kNN, SVM (RBF), DecisionTree, RandomForest, HistGradientBoostingClassifier;
* Масштабирование внутри Pipeline для kNN/SVM/линейной модели; для деревьев и леса проверено, что масштабирование не требуется;
* Эксперименты с деревьями: max_depth/min_samples_leaf (переобучение), n_estimators для леса, learning_rate для бустинга;
* GridSearchCV (main metric = F1, только на обучающей части);
* Метрики: accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC;
* Матрицы ошибок, ROC- и PR-кривые, метрики vs порог, перестановочная важность признаков;
* Воспроизводимый отчёт: report.html (самостоятельный) и report.pdf.

## Лучшая модель (по CV F1)

**Градиентный бустинг (HistGradientBoostingClassifier)**
Параметры: `l2_regularization=1.0, learning_rate=0.1, max_depth=5, max_iter=100`

| Метрика (тест) | Значение |
|---|---:|
| Accuracy | 0.9801 |
| Balanced accuracy | 0.9205 |
| Precision | 0.9287 |
| Recall | 0.8476 |
| F1 | 0.8863 |
| ROC-AUC | 0.9775 |
| PR-AUC | 0.9280 |

## Воспроизведение

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/analysis.py      # вычисления, графики, таблицы (~2–5 мин)
python src/make_report.py   # сборка report.html и report.pdf
```

Данные уже лежат в `data/htru2.csv`.

## Структура архива `st117208_2.zip`

```
st117208_2/
├── data/                   # htru2.csv, README_dataset.txt
├── src/
│   ├── analysis.py         # конвейер анализа
│   └── make_report.py      # сборка отчёта
├── figures/                # рисунки (png)
├── results/                # таблицы метрик (csv/md/json)
├── report.md               # отчёт (Markdown)
├── report.html             # отчёт (HTML, картинки встроены)
├── report.pdf              # отчёт (PDF)
├── requirements.txt
└── README.md
```
