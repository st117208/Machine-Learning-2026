# -*- coding: utf-8 -*-
"""Кинематика тела, брошенного вертикально вверх без сопротивления воздуха.

Модель (допущения):
  * тело — материальная точка;
  * движение одномерное вдоль вертикальной оси z, положительное направление — вверх;
  * ускорение свободного падения g постоянно и не зависит от высоты
    (по умолчанию G_STANDARD = 9.80665 м/с², стандартное значение);
  * сопротивление воздуха, ветер, сила Архимеда, вращение Земли (сила Кориолиса)
    и релятивистские эффекты не учитываются;
  * время t отсчитывается от момента броска, t >= 0;
  * начало координат — уровень земли (z = 0), h0 >= 0 — начальная высота над землёй.

Единицы (СИ): z, h0 [м]; v, v0 [м/с]; a, g [м/с²]; t [с]; E/m [Дж/кг].

Уравнения движения:
    z(t) = h0 + v0*t - g*t²/2
    v(t) = v0 - g*t
    a(t) = -g
"""
from __future__ import annotations

import math
from dataclasses import dataclass

G_STANDARD = 9.80665  # м/с², стандартное ускорение свободного падения


def _real(name: str, value: object) -> float:
    """Возвращает value как float; bool, нечисловые и неконечные значения запрещены."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: expected a finite real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name}: value must be finite, got {value!r}")
    return result


@dataclass(frozen=True, slots=True)
class State:
    """Состояние тела в момент t.

    Attributes:
        t: момент времени, с.
        z: высота над землёй, м.
        v: вертикальная скорость (вверх — плюс), м/с.
        a: ускорение, м/с² (всегда -g).
    """

    t: float
    z: float
    v: float
    a: float


@dataclass(frozen=True, slots=True)
class VerticalThrow:
    """Бросок тела вертикально вверх без сопротивления воздуха.

    Args:
        v0: начальная вертикальная скорость, м/с; вверх — положительная.
        h0: начальная высота над землёй, м (>= 0).
        g: ускорение свободного падения, м/с² (> 0).

    Raises:
        ValueError: если параметры не конечны, h0 < 0, g <= 0 либо характерные
            величины не представимы в float64.
    """

    v0: float
    h0: float = 0.0
    g: float = G_STANDARD

    def __post_init__(self) -> None:
        v0 = _real("v0", self.v0)
        h0 = _real("h0", self.h0)
        g = _real("g", self.g)
        if h0 < 0.0:
            raise ValueError(f"h0: initial height must be >= 0, got {h0!r}")
        if g <= 0.0:
            raise ValueError(f"g: gravitational acceleration must be > 0, got {g!r}")
        object.__setattr__(self, "v0", v0)
        object.__setattr__(self, "h0", h0)
        object.__setattr__(self, "g", g)
        probe = {
            "t_up": self.t_up,
            "max_height": self.max_height,
            "t_return": self.t_return,
            "t_ground": self.t_ground,
            "landing_speed": self.landing_speed,
        }
        bad = [name for name, value in probe.items() if not math.isfinite(value)]
        if bad:
            raise ValueError(
                f"parameters out of float64 range: not representable: {', '.join(bad)}; "
                f"got v0={v0!r}, h0={h0!r}, g={g!r}"
            )

    # ------------------------------------------------------------ движение
    def state(self, t: float) -> State:
        """Состояние в момент t (с): z = h0 + v0*t - g*t²/2, v = v0 - g*t, a = -g.

        Raises:
            ValueError: если t < 0 или t не конечно.
            OverflowError: если результат не представим в float64.
        """
        t_ = _real("t", t)
        if t_ < 0.0:
            raise ValueError(f"t: time must be >= 0, got {t_!r}")
        z = self.h0 + self.v0 * t_ - 0.5 * self.g * t_ * t_
        v = self.v0 - self.g * t_
        if not (math.isfinite(z) and math.isfinite(v)):
            raise OverflowError(f"t={t_!r} s: result is not representable in float64")
        return State(t=t_, z=z, v=v, a=-self.g)

    def height(self, t: float) -> float:
        """Высота z(t), м."""
        return self.state(t).z

    def velocity(self, t: float) -> float:
        """Вертикальная скорость v(t), м/с."""
        return self.state(t).v

    # ------------------------------------------- характерные моменты
    @property
    def t_up(self) -> float:
        """Момент достижения максимальной высоты: v0/g при v0 > 0, иначе 0 (с)."""
        return self.v0 / self.g if self.v0 > 0.0 else 0.0

    @property
    def max_height(self) -> float:
        """Максимальная высота над землёй: h0 + v0²/(2g) при v0 > 0, иначе h0 (м)."""
        if self.v0 > 0.0:
            return self.h0 + 0.5 * self.v0 * (self.v0 / self.g)
        return self.h0

    @property
    def t_return(self) -> float:
        """Момент возвращения на исходную высоту h0: 2*v0/g при v0 > 0, иначе 0 (с)."""
        return 2.0 * self.v0 / self.g if self.v0 > 0.0 else 0.0

    @property
    def t_ground(self) -> float:
        """Первый момент t >= 0, когда z(t) = 0 (падение на землю), с.

        Решение h0 + v0*t - g*t²/2 = 0:
            t = (v0 + sqrt(v0² + 2*g*h0)) / g
        (для v0 < 0 используется эквивалентная форма без потери точности).
        """
        if self.h0 == 0.0 and self.v0 <= 0.0:
            return 0.0
        disc = math.hypot(self.v0, math.sqrt(2.0 * self.g * self.h0))
        if self.v0 >= 0.0:
            return (self.v0 + disc) / self.g
        return 2.0 * self.h0 / (disc - self.v0)

    @property
    def landing_speed(self) -> float:
        """Модуль скорости при падении на землю: sqrt(v0² + 2*g*h0), м/с."""
        return math.hypot(self.v0, math.sqrt(2.0 * self.g * self.h0))

    def specific_energy(self, t: float) -> float:
        """Удельная механическая энергия E/m = v(t)²/2 + g*z(t), Дж/кг (постоянна)."""
        s = self.state(t)
        return 0.5 * s.v * s.v + self.g * s.z
