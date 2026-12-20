# Задание 0 (st117208): аудит репозитория `caustix` и собственный проект `vertical_throw`

Все действия выполнялись только внутри неё; другие папки заданий не использовались.

## 1. Краткое резюме

| Пункт | Результат |
|---|---|
| Выбранный репозиторий | `BeastAnniee/caustix` — https://github.com/BeastAnniee/caustix |
| Клон | `source/` (корень репозитория), ветка `main` |
| Зафиксированный коммит | `f9405dae7d66eb9873fb736ffed033009b4765c3` |
| Автор и дата коммита | Aldair Nava, 2026-10-23 09:44:39 -0600, «Merge pull request #2 from BeastAnniee/docs/readme-raiz» |
| Лицензия | MIT (`source/LICENSE`, `source/python/pyproject.toml:11`) |
| Размер | 45 отслеживаемых файлов; `git status` чистый (до и после аудита), `source/` не изменялся |
| Что делает репозиторий | Учебная библиотека физики на Python: MRU, MRUA, бросок под углом без сопротивления (аналитика) и с квадратичным сопротивлением воздуха (RK4); Fortran-валидатор для сверки |
| Зависимости | Python >= 3.10, `numpy>=1.24`; опционально `matplotlib`; dev — `pytest`, `ruff`, `mypy` (`source/python/pyproject.toml:10,28-41`) |
| Собственный проект | `my_project/` — `vertical_throw`, только стандартная библиотека Python |
| Проверки собственного проекта | `Ran 20 tests ... OK`, `unittest` |

Код и тесты репозитория **не запускались**: тесты требуют `pytest`, которого нет в окружении, а установка зависимостей и запуск чужого кода требуют предварительного согласия пользователя (п. 4 задания). Вместо этого все проверяемые численные утверждения воспроизведены независимым скриптом на стандартной библиотеке: `audit/independent_checks.py` (результат — `audit/independent_checks_output.txt`).

## 2. Выбранный репозиторий и его структура

* URL: https://github.com/BeastAnniee/caustix
* `git remote -v` в `source/`: `origin https://github.com/BeastAnniee/caustix.git`
* Коммит HEAD: `f9405dae7d66eb9873fb736ffed033009b4765c3` (ветка `main`)
* Инструменты в окружении: Python 3.13.0, git 2.56.1.windows.1.

Структура (по `git ls-files`):

```
source/
├── README.md                     # краткое описание и пример
├── LICENSE                       # MIT
├── .github/workflows/ci.yml      # CI: lint (ruff, mypy), тесты Python 3.10–3.14
├── python/
│   ├── README.md                 # полное руководство, примеры, выбор dt
│   ├── pyproject.toml            # пакет caustix, numpy, dev-инструменты
│   ├── CHANGELOG.md
│   ├── src/caustix/
│   │   ├── __init__.py           # публичный API, __version__ = "1.0.0"
│   │   ├── errors.py             # IntegrationError(ArithmeticError)
│   │   ├── kinematics.py         # mru, mrua
│   │   ├── projectile.py         # launch_velocity, projectile (аналитика)
│   │   ├── drag.py               # projectile_with_drag (квадратичное сопротивление)
│   │   ├── _rk4.py               # RK4, бюджет шагов, проверка устойчивости
│   │   ├── _events.py            # Hermite + бисекция:impact/apex
│   │   ├── _validate.py          # валидация входных данных
│   │   ├── results.py            # Motion, Trajectory, энергии, range/max_height
│   │   ├── plotting.py           # plot_trajectory (ленивый matplotlib)
│   │   └── py.typed
│   ├── tests/                    # 13 тестовых модулей + fixtures/fortran_rk4.csv
│   └── tools/                    # bench.py, check_dist.py
└── fortran/
    ├── README.md
    ├── src/caustix_rk4.f90       # независимый RK4 + Hermite + бисекция
    ├── app/verify.f90            # сверка с аналитикой падения и порядок сходимости
    ├── app/gen_fixtures.f90      # генератор CSV-фикстур
    ├── cases.txt
    └── tools/regen.py
```

Публичный API (`source/python/src/caustix/__init__.py:12-22`, `source/python/README.md:74-77`): `mru`, `mrua`, `launch_velocity`, `projectile`, `projectile_with_drag`, `plot_trajectory`, `Motion`, `Trajectory`, `IntegrationError`; версия `1.0.0`.

## 3. Научный аудит

Аудит статический: прочитаны все исходники пакета, тесты, README, pyproject, CI и Fortran-валидатор. Численные утверждения проверены независимой реализацией тех же формул и схем (`audit/independent_checks.py`), без импорта `caustix`.

### 3.1. Допущения и единицы

| Допущение | Где зафиксировано |
|---|---|
| Все величины в СИ: м, с, кг, м/с, м/с², Дж, кг/м³ | `source/python/README.md:7-9` |
| Ось вертикали — **последняя** ось вектора; гравитация направлена вдоль неё вниз, `g_vec = (0, …, −g)` | `source/python/src/caustix/projectile.py:66-70`, `source/python/src/caustix/results.py:51-54` |
| `projectile`: без сопротивления воздуха, аналитическое решение, `g > 0` | `source/python/src/caustix/projectile.py:64-77` |
| `projectile_with_drag`: модель квадратичного сопротивления `m·dv/dt = m·g_vec − ½·ρ·C_d·A·|v|·v`, т. е. `a = g_vec − k·|v|·v`, `k = ρ·C_d·A/(2m)`; `ρ, C_d, A` постоянны, `g >= 0` | `source/python/src/caustix/drag.py:40-41,50-54,89,93-95` |
| `launch_velocity`: углы в **радианах**; 2D `v = s·(cos ε, sin ε)`, 3D `v = s·(cos ε·cos α, cos ε·sin α, sin ε)` | `source/python/src/caustix/projectile.py:23-30,42-53` |
| `ground` — произвольный уровень земли; начальная точка не ниже него; вертикальная координата отсчитывается от абсолютного нуля, а `max_height` — от `ground` | `source/python/src/caustix/_validate.py:78-93`, `source/python/src/caustix/results.py:62,188-193` |
| Модель точечная: вращение, сила Магнуса, ветер, вращение Земли, зависимость `g` от высоты не учитываются | явно не перечислены как эффекты; из уравнений `projectile.py:66-70` и `drag.py:40-41` следует, что учитывается только сила тяжести и (в drag) квадратичная сила сопротивления |

### 3.2. Проверка формул

| Величина / связь | Формула в коде | Ссылка | Вывод |
|---|---|---|---|
| MRU | `x(t) = x0 + v·t`, `v(t) = v` | `source/python/src/caustix/kinematics.py:35,61-62` | Корректно; переполнение результата ловится (`kinematics.py:23-29,63`) |
| MRUA | `x(t) = x0 + v0·t + ½·a·t²`, `v(t) = v0 + a·t` | `source/python/src/caustix/kinematics.py:69,97-98` | Корректно; переполнение ловится (`kinematics.py:23-29,99`) |
| Вектор начальной скорости | `s·(cos ε, sin ε)` / `s·(cos ε cos α, cos ε sin α, sin ε)` | `source/python/src/caustix/projectile.py:47-53` | Корректно, модуль равен `s` |
| Траектория без сопротивления | `x(t) = x0 + v0·t + ½·g_vec·t²`, `v(t) = v0 + g_vec·t` | `source/python/src/caustix/projectile.py:124-128` | Корректно |
| Время полёта | `t_v = (v_z + √(v_z² + 2g(z0 − ground)))/g`; для `v_z < 0` — устойчивая эквивалентная форма `2h/(disc − v_z)`, `disc = hypot(v_z, √(2gh))` | `source/python/src/caustix/projectile.py:68-69,100-106` | Корректно: положительный корень `h + v_z t − g t²/2 = 0`; `hypot` и рационализация предотвращают переполнение и потерю точности |
| Частный случай старта с земли вниз/в покое | одна выборка, `t = 0` | `source/python/src/caustix/projectile.py:101-102,118-120` | Корректно и документировано (`projectile.py:80-81`) |
| Максимальная высота без сопротивления | `z_apex = z0 + v_z²/(2g)` при `v_z > 0`, иначе `z0`; возвращается `z_apex − ground` | `source/python/src/caustix/projectile.py:131-133` | Корректно (но см. замечание о переполнении `v_z²` в §3.5) |
| Уравнение с сопротивлением | `a = g_vec − k·|v|·v`, `k = ρ·C_d·A/(2m)` | `source/python/src/caustix/drag.py:40-41,89,93-95` | Стандартная модель квадратичного сопротивления; размерность `k` — 1/м, `k|v|v` — м/с² |
| RK4 | классическая 4-стадийная схема для `(x, v)` | `source/python/src/caustix/_rk4.py:64-76` | Корректно |
| Интерполяция событий | кубический Hermite по `(позиция, скорость)` и по `(скорость, ускорение)`; бисекция 60 итераций | `source/python/src/caustix/_events.py:12,15-38,72-103,106-132` | Корректно; для апекса используется `v_z(s) = 0`, для удара `z(s) = ground` |
| Устойчивость RK4 | `2·k·max(|v|, v_t)·dt <= 2.78`, `v_t = √(g/k)` | `source/python/src/caustix/_rk4.py:18-20,79-91` | Консервативная эвристика; точная граница на отрицательной вещественной оси `|z*| = 2.785294` (см. §3.3) |
| Энергии | `E_c = ½m|v|²`; `E_p = m g z` (абсолютная `z`); `E = E_c + E_p` | `source/python/src/caustix/results.py:94-173` | Формулы корректны; `E_p` зависит от выбора нуля, механическая энергия conserved с точностью до аддитивной константы |
| Дальность | `range = ||position[-1, :-1] − position[0, :-1]||` | `source/python/src/caustix/results.py:61,191,199` | Это горизонтальное перемещение по прямой, а не длина дуги; явно так описано в docstring и проверено `source/python/tests/test_trajectory.py:43-47` |

Размерности согласованы во всех формулах; углы в `launch_velocity` — радианы (проверяется тестами `source/python/tests/test_projectile.py:122-128`).

### 3.3. Численный метод и независимая проверка заявлений

Что заявлено в репозитории:
* RK4 имеет глобальный порядок `O(dt⁴)`; удар и апекс локализуются кубическим Hermite с ошибкой `O(dt⁴)` (`source/python/README.md:67-68`, `source/python/src/caustix/drag.py:42-44`).
* Для падения с 100 м (`m=1`, `ρ=1.225`, `C_d=0.47`, `A=0.01`) ошибка времени удара ≈ `3·10⁻⁷` с при `dt=0.4` и ≈ `1·10⁻¹⁰` с при `dt=0.05` (`source/python/README.md:67-69`).
* Примеры из README и docstring: `(91.77, 22.94, 4.326)` для вакуума; `(58.93, 17.72)` для мяча с сопротивлением; `round(..., 2) = 4.74` для падения с 100 м (`source/README.md:29-30`, `source/python/README.md:38-41,48-56`, `source/python/src/caustix/drag.py:70-75`).

Независимая проверка (`audit/independent_checks.py`; используется только стандартная библиотека, `math`):

| Проверка | Независимый результат | Заявление репозитория | Статус |
|---|---|---|---|
| Вакуум, `v0=30`, 45°, `dt=0.01` | `t=4.326289` с, `range=91.7745` м, `h=22.9436` м | `4.326`, `91.77`, `22.94` | Подтверждено |
| Сопротивление, мяч `m=0.145`, `v0=30`, 45°, `dt=0.01` | `k=0.008537` 1/м, `v_t=33.89` м/с, `t=3.7916` с, `range=58.9332` м, `h=17.7193` м; энергия падает с 65.25 до 30.37 Дж | `58.93`, `17.72`, `hit_ground=True`, энергия убывает | Подтверждено |
| Падение с 100 м, docstring `drag.py` | точное время `4.735476` с; RK4+Hermite при `dt=0.05` — `4.735476` с, `round = 4.74` | `4.74` | Подтверждено |
| Устойчивость RK4 на вещественной оси | `|z*| = 2.785294` (бисекция по `|1+z+z²/2+z³/6+z⁴/24| = 1`) | порог `2.78` | Подтверждено; порог консервативнее на ~0.19 % |

Таблица ошибки времени удара при падении с 100 м (независимое воспроизведение RK4 + Hermite):

| `dt`, с | `t_impact`, с | Ошибка, с | Наблюдаемый порядок |
|---:|---:|---:|---:|
| 0.8 | 4.735479100 | 3.192e-06 | — |
| 0.4 | 4.735476227 | 3.188e-07 | 3.32 |
| 0.2 | 4.735475936 | 2.800e-08 | 3.51 |
| 0.1 | 4.735475910 | 1.927e-09 | 3.86 |
| 0.05 | 4.735475909 | 1.151e-10 | 4.07 |
| 0.025 | 4.735475908 | 8.002e-12 | 3.85 |
| 0.01 | 4.735475908 | 1.465e-13 | 5.77 (выход на шум округления) |

Заявления README подтверждаются: `3.19·10⁻⁷` с при `dt=0.4` (≈ `3·10⁻⁷`) и `1.15·10⁻¹⁰` с при `dt=0.05` (≈ `1·10⁻¹⁰`); на средних шагах порядок близок к 4-му, затем ошибка упирается в шум округления.

Дополнительно проверена вертикальная задача с квадратичным сопротивлением (аналитика `z_max = (v_t²/(2g))·ln(1 + (v0/v_t)²)`, `t_up = (v_t/g)·atan(v0/v_t)`; `v0=30` м/с, `k` как для падения с 100 м): точные значения `z_max = 40.718389741` м, `t_up = 2.825753532` с. Ошибка высоты вершины: `1.7e-6` м (`dt=0.2`), `1.3e-8` м (`dt=0.05`), `1.9e-11` м (`dt=0.0125`) — порядок ≈4; ошибка времени вершины на мелких шагах упирается в шум ~`1.4e-11` с (при `dt=0.0125`). Тест репозитория `source/python/tests/test_events.py:58-71` для апекса проверяет порядок только по высоте (≥3) и для времени требует лишь сходимость и `< 1e-10`, что согласуется с наблюдаемым поведением.

### 3.4. Обработка данных, валидация, ограничения

* Валидация входных данных: `finite_scalar` (отклоняет `bool`, `str`, `complex`, NaN/inf), `positive`, `non_negative`, `as_vector` (вещественный вектор размерности 1–3), `launch_state` (2D/3D, совпадение размерностей, точка не ниже земли) — `source/python/src/caustix/_validate.py:15-93`.
* Результаты — неизменяемые `dataclass`-объекты; массивы копируются в `float64` и переводятся в режим «только чтение» (`source/python/src/caustix/results.py:15-19,42-46,88-92`); тесты на неизменяемость и детерминизм — `source/python/tests/test_trajectory.py:69-79`, `source/python/tests/test_projectile.py:80-87`.
* Ограничение числа выборок в `projectile` проверяется до выделения памяти (`source/python/src/caustix/projectile.py:15,108-113`); в `projectile_with_drag` бюджет шагов `t_max/dt <= max_steps` проверяется заранее (`source/python/src/caustix/_rk4.py:42-61`, `source/python/src/caustix/drag.py:14-15,87`). По умолчанию `t_max = 600` с, `max_steps = 1_000_000`.
* RK4: фиксированный шаг, последний шаг укорачивается до `t_max` (`source/python/src/caustix/_rk4.py:141-143`); до и после каждого шага проверяется устойчивость (`_rk4.py:144,151`) и конечность состояния (`_rk4.py:146-149`); при первом шаге под землёй/на земле с `v_z < 0` интегрирование останавливается (`_rk4.py:156-164`).
* События: удар уточняется внутри последнего шага по Hermite и бисекции; вертикальная координата удара принудительно равна `ground` (`source/python/src/caustix/_events.py:95-103`); для старта с земли вверх используется `_descent_start`, чтобы не принять `z(0)=0` за ложный корень (`_events.py:41-69`). Апекс — первый интервал с `v_z <= 0`, бисекция по Hermite-скорости (`_events.py:106-132`).
* Fortran-сверка: фикстуры `python/tests/fixtures/fortran_rk4.csv` версионированы; тест `test_fortran_crosscheck.py` читает их без `gfortran` (`source/python/tests/test_fortran_crosscheck.py:1-4,20-40`). Формат заголовка `#case,...` (17 полей до `p0`) и дополнение `p0`/`v0` до 3 компонент в генераторе (`source/fortran/app/gen_fixtures.f90:44-49`) согласуются с жёсткими срезами `f[17:17+dim]` и `f[20:20+dim]` в `source/python/tests/_fixtures.py:68-69` — ошибки индексации нет.
* Графики: `plot_trajectory` лениво импортирует `matplotlib`; числовой API работает без него (`source/python/src/caustix/plotting.py:40-43`, `source/python/tests/test_plotting.py:19-27`).

### 3.5. Подтверждённые проблемы

1. **`projectile()` не проверяет конечность результата при экстремальных, но конечных входах (подтверждено, низкая критичность).**
   В `source/python/src/caustix/projectile.py:104-106` время полёта вычисляется безопасно через `hypot`, но затем `source/python/src/caustix/projectile.py:127` и `:131` напрямую считают `v0*col`, `gvec*col**2` и `vz*vz/(2·grav)` без проверки переполнения; `build_trajectory` (`source/python/src/caustix/results.py:176-203`) также не проверяет конечность. Пример: `projectile([0.0, 0.0], [0.0, 1e200], dt=1e200)` проходит проверку числа выборок (`t_flight/dt ≈ 0.204`), после чего возвращает `position` с `NaN` в горизонтальной координате на последней выборке, `range = NaN`, `max_height = inf`, не бросая исключения. Это противоречит заявлению «fallan de forma explícita ante entradas inválidas» (`source/README.md:7-9`) и отличается от `mru`/`mrua`, где переполнение результата явно перехватывается и превращается в `OverflowError` (`source/python/src/caustix/kinematics.py:23-29,48,83`). Численно воспроизведено: `audit/independent_checks.py` (раздел 6 вывода — `max_height = inf`), а отдельное повторение векторных операций строк 127–133 на NumPy даёт также `NaN` в `position` и `range = NaN`. На обычных физических диапазонах не проявляется.
2. **Небольшое расхождение в пределе числа выборок `projectile` (подтверждено, косметическое).**
   Docstring обещает `ValueError`, если траектория требует больше 1 000 000 выборок (`source/python/src/caustix/projectile.py:86-87`), а проверка сравнивает с пределом отношение `t_flight/dt` (`projectile.py:108-109`). При нецелом `t_flight/dt ≤ 1 000 000` число выборок равно `floor(t_flight/dt) + 2` (сетка `0..n·dt` плюс добавленная `t_flight`, `projectile.py:114-122`), т. е. может достигать **1 000 001** (например, при `t_flight/dt = 999 999.5`). При точном кратном также получается 1 000 001. Превышение предела — на одну выборку; практического влияния нет.

### 3.6. Подтверждённые особенности (не ошибки)

* `potential_energy` использует **абсолютную** вертикальную координату `z` (`source/python/src/caustix/results.py:125,146`), тогда как `max_height` отсчитывается от `ground` (`results.py:62,188-193`). Это явно задокументировано; при `ground ≠ 0` механическая энергия отличается от «энергии относительно земли» на константу `m·g·ground`, но закон сохранения/убывания не нарушается.
* `range` — норма горизонтального перемещения между первой и последней выборками, а не длина дуги (`results.py:61,191,199`); это соответствует docstring и тесту `test_trajectory.py:43-47`.
* В `projectile_with_drag` разрешено `g = 0` (`source/python/src/caustix/drag.py:54,83`), в отличие от `projectile`, где требуется `g > 0` (`projectile.py:76,96`). Это осознанное решение, покрытое тестами `source/python/tests/test_drag.py:76-78,253-257`; при `g = 0` тело с горизонтальной/вертикальной скоростью и сопротивлением не «падает» само по себе.
* Порог устойчивости `2.78` вместо точных `2.785294` — консервативный запас; формула с `max(|v|, v_t)` предназначена для оценки жёсткости при квадратичном сопротивлении (см. ниже).

### 3.7. Гипотезы и ограничения (не подтверждены как ошибки)

* **Критерий устойчивости — эвристика, а не строгое доказательство.** `_check_stability` (`source/python/src/caustix/_rk4.py:18-20,79-91`) использует наибольшее собственное значение якобиана вдоль скорости `−2k|v|` с оценкой `max(|v|, v_t)` и проверкой до/после шага. Для нелинейного уравнения это практический достаточный, но не доказанный аналитически критерий; контрпримера (когда проверка пропускает неустойчивый шаг и возвращается физически бессмысленный результат) при аудите не найдено.
* **Допуск «точного» приземления растёт с числом шагов.** `landing_tol = 4·eps·max(n,16)` и `z_scale` (`source/python/src/caustix/_rk4.py:139,158-162`) при `n` до `10⁶` дают относительный допуск ~`10⁻⁹` по вертикальной координате. Это осознанная мера против ложных срабатываний на сетке (описано в `_rk4.py:108-113`), но для очень больших высот/малых `dt` она может сдвигать момент удара на величину порядка `tol/|v_z|`; отдельно этот режим не исследовался. Статус: гипотеза/ограничение, не ошибка.
* **Независимость Fortran-сверки.** Она опирается на закоммиченные фикстуры; исходники Фортрана в репозитории есть, но `gfortran` не запускался. Если фикстуры не соответствуют текущему коду на Фортране, тест этого не заметит; проверить это можно только пересборкой (`source/fortran/tools/regen.py`). Статус: ограничение аудита.
* **Тесты репозитория не запускались** (нет `pytest`; установка зависимостей требует согласования). Верификация утверждений выполнена независимой реализацией по формулам из исходников; возможные расхождения с фактическим поведением пакета в непроверенных ветках (например, обработка экстремальных `dt`) не исключены.

### 3.8. Итог аудита

В обычных физических диапазонах научных ошибок в формулах, единицах и численной схеме не обнаружено. Примеры из README и docstring, заявленная точность времени удара и порядок RK4 подтверждены независимым расчётом. Найдены два подтверждённых дефекта: отсутствие проверки конечности результата `projectile()` на экстремальных конечных входах и расхождение на одну выборку в заявленном пределе (1 000 001 вместо 1 000 000). Остальные отмеченные места — задокументированные проектные решения или ограничения, требующие дополнительной проверки.

## 4. Собственный проект `my_project/` — `vertical_throw`

### 4.1. Постановка, допущения и единицы

Задача: найти высоту и скорость тела, брошенного вертикально вверх, без сопротивления воздуха.

Допущения:
* тело — материальная точка; движение одномерное вдоль оси `z`, положительное направление — вверх; `z = 0` — уровень земли;
* ускорение свободного падения `g` постоянно и не зависит от высоты; по умолчанию `G_STANDARD = 9.80665` м/с²;
* сопротивление воздуха, ветер, сила Архимеда, вращение Земли и релятивистские эффекты не учитываются;
* время `t ≥ 0` отсчитывается от броска; `h0 ≥ 0` — начальная высота, `g > 0`, `v0` — любое конечное число (`v0 > 0` вверх, `v0 = 0` свободное падение, `v0 < 0` вниз).

Единицы СИ: `z`, `h0` — м; `v`, `v0` — м/с; `a`, `g` — м/с²; `t` — с; удельная энергия — Дж/кг. Зависимости: только стандартная библиотека Python (проверено на Python 3.13.0; требуется Python >= 3.10 из-за `dataclass(slots=True)`).

Формулы (`my_project/vertical_throw/model.py`):

```
z(t) = h0 + v0*t - g*t^2/2
v(t) = v0 - g*t
a(t) = -g
t_up     = v0/g                    (v0 > 0), иначе 0
h_max    = h0 + v0^2/(2g)          (v0 > 0), иначе h0
t_return = 2*v0/g                  (v0 > 0), иначе 0    — возврат на высоту h0
t_ground = (v0 + sqrt(v0^2 + 2*g*h0))/g                 — падение на землю
v_ground = sqrt(v0^2 + 2*g*h0)                          — скорость при падении
E/m      = v(t)^2/2 + g*z(t) = v0^2/2 + g*h0 = const
```

Для `v0 < 0` время падения вычисляется в эквивалентной устойчивой форме `2*h0/(sqrt(v0^2+2g h0) − v0)`; дискриминант — через `math.hypot`. Параметры, для которых характерные величины не представимы в `float64`, отклоняются с `ValueError`; состояние при `t`, дающем переполнение, — с `OverflowError`.

### 4.2. Структура и запуск

```
my_project/
├── README.md
├── vertical_throw/
│   ├── __init__.py      # экспорт VerticalThrow, State, G_STANDARD
│   ├── model.py         # модель, формулы, валидация
│   └── __main__.py      # CLI: python -m vertical_throw
└── tests/
    └── test_model.py    # 20 проверок unittest
```

Команды (из каталога `my_project`):

```bash
python -m vertical_throw 20
python -m vertical_throw 20 --h0 5 --time 1
python -m unittest discover -s tests -v
```

Фактический вывод `python -m vertical_throw 20`:

```
Vertical throw without air resistance (SI units)
Parameters: v0 = 20.000000000 m/s, h0 = 0.000000000 m, g = 9.806650000 m/s^2

t_up (time of maximum height) : 2.039432426 s
max_height                    : 20.394324260 m
t_return (back to h0)         : 4.078864852 s
t_ground (reaches ground)     : 4.078864852 s
landing_speed                 : 20.000000000 m/s
```

Фактический вывод `python -m vertical_throw 20 --h0 5 --time 1`:

```
Vertical throw without air resistance (SI units)
Parameters: v0 = 20.000000000 m/s, h0 = 5.000000000 m, g = 9.806650000 m/s^2

t_up (time of maximum height) : 2.039432426 s
max_height                    : 25.394324260 m
t_return (back to h0)         : 4.078864852 s
t_ground (reaches ground)     : 4.315174246 s
landing_speed                 : 22.317403523 m/s

state at t = 1.000000000 s: z = 20.096675000 m, v = 10.193350000 m/s, a = -9.806650000 m/s^2
```

### 4.3. Проверки

`tests/test_model.py` проверяет начальные условия (`z(0)=h0`, `v(0)=v0`, `a=−g`), время максимальной высоты `t_up=v0/g` и `v(t_up)=0`, высоту `h_max=h0+v0²/(2g)`, возврат на исходную высоту `t_return=2v0/g` с `z=h0`, `v=−v0`, падение на землю с высоты, свободное падение, бросок вниз, устойчивую формулу времени падения, сохранение удельной энергии, валидацию, неизменяемость и CLI.

Фактический вывод `python -m unittest discover -s tests -v` (из `my_project/`, Python 3.13.0):

```
test_cli_invalid_parameters_exit_with_error (test_model.CliTests.test_cli_invalid_parameters_exit_with_error) ... ok
test_cli_reports_vertical_throw (test_model.CliTests.test_cli_reports_vertical_throw) ... ok
test_cli_state_at_time (test_model.CliTests.test_cli_state_at_time) ... ok
test_specific_mechanical_energy_is_conserved (test_model.EnergyTests.test_specific_mechanical_energy_is_conserved) ... ok
test_bool_and_non_numeric_are_rejected (test_model.InitialConditionsTests.test_bool_and_non_numeric_are_rejected) ... ok
test_default_gravity_is_standard (test_model.InitialConditionsTests.test_default_gravity_is_standard) ... ok
test_equations_of_motion (test_model.InitialConditionsTests.test_equations_of_motion) ... ok
test_non_finite_and_out_of_range_parameters_are_rejected (test_model.InitialConditionsTests.test_non_finite_and_out_of_range_parameters_are_rejected) ... ok
test_state_at_zero_equals_initial_conditions (test_model.InitialConditionsTests.test_state_at_zero_equals_initial_conditions) ... ok
test_state_is_immutable (test_model.InitialConditionsTests.test_state_is_immutable) ... ok
test_state_rejects_bad_time (test_model.InitialConditionsTests.test_state_rejects_bad_time) ... ok
test_maximum_height_value_and_properties (test_model.MaximumHeightTests.test_maximum_height_value_and_properties) ... ok
test_time_of_maximum_height_is_v0_over_g (test_model.MaximumHeightTests.test_time_of_maximum_height_is_v0_over_g) ... ok
test_zero_or_downward_initial_velocity_has_apex_at_start (test_model.MaximumHeightTests.test_zero_or_downward_initial_velocity_has_apex_at_start) ... ok
test_free_fall_from_rest (test_model.ReturnToInitialHeightTests.test_free_fall_from_rest) ... ok
test_ground_time_and_landing_speed_from_height (test_model.ReturnToInitialHeightTests.test_ground_time_and_landing_speed_from_height) ... ok
test_ground_time_is_computable_without_cancellation (test_model.ReturnToInitialHeightTests.test_ground_time_is_computable_without_cancellation) ... ok
test_object_starting_on_ground_downward_lands_at_t0 (test_model.ReturnToInitialHeightTests.test_object_starting_on_ground_downward_lands_at_t0) ... ok
test_return_time_equals_flight_time_from_ground (test_model.ReturnToInitialHeightTests.test_return_time_equals_flight_time_from_ground) ... ok
test_returns_to_initial_height_at_2v0_over_g (test_model.ReturnToInitialHeightTests.test_returns_to_initial_height_at_2v0_over_g) ... ok

----------------------------------------------------------------------
Ran 20 tests in 0.196s

OK
```

## 5. Как использовался агент

1. Проверены доступность GitHub, наличие git/Python и пустота целевой папки; репозиторий склонирован в `source/`, зафиксированы URL, ветка и commit.
2. Прочитаны README, pyproject, CI, все модули пакета, тесты и Fortran-валидатор; `source/` не изменялся (контроль `git status`).
3. Проведён статический научный аудит с привязкой утверждений к `файл:строка`; для независимой проверки численных заявлений написан stdlib-скрипт `audit/independent_checks.py`, его вывод сохранён в `audit/independent_checks_output.txt`.
4. Поскольку запуск тестов репозитория требует `pytest` и установки зависимостей, код и тесты `caustix` не запускались; расчётные утверждения проверены независимой реализацией формул и RK4/Hermite.
5. Создан собственный проект `my_project/` (модель, CLI, README, 20 тестов `unittest`), выполнены запуски, выводы зафиксированы в этом отчёте.
6. Все результаты сохранены внутри `st117208_0`; итоговый отчёт — этот `REPORT.md`.

## 6. Созданные файлы

* `REPORT.md` — настоящий отчёт.
* `source/` — клон https://github.com/BeastAnniee/caustix (коммит `f9405dae7d66eb9873fb736ffed033009b4765c3`), без изменений.
* `audit/independent_checks.py` — независимые проверки (стандартная библиотека, без импорта `caustix`).
* `audit/independent_checks_output.txt` — вывод независимых проверок.
* `my_project/README.md` — описание собственного проекта.
* `my_project/vertical_throw/__init__.py` — публичные имена пакета.
* `my_project/vertical_throw/model.py` — модель, формулы, валидация.
* `my_project/vertical_throw/__main__.py` — командная строка.
* `my_project/tests/test_model.py` — 20 проверок `unittest`.
