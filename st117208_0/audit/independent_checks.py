# -*- coding: utf-8 -*-
"""Независимые проверки численных утверждений caustix (аудит, только stdlib).

Скрипт не импортирует caustix и не использует NumPy: он заново реализует
схему RK4 и локализацию событий, описанные в исходниках, и сравнивает
результаты с аналитическими формулами и с числами из README.

Запуск (из папки st117208_0):
    python audit/independent_checks.py
"""
from __future__ import annotations

import math

G = 9.80665


# ---------------------------------------------------------------- утилиты
def hermite(p0, m0, p1, m1, h, s):
    s2 = s * s
    s3 = s2 * s
    h00 = 2 * s3 - 3 * s2 + 1
    h10 = s3 - 2 * s2 + s
    h01 = -2 * s3 + 3 * s2
    h11 = s3 - s2
    return h00 * p0 + h10 * h * m0 + h01 * p1 + h11 * h * m1


def bisect(f, lo=0.0, hi=1.0, iterations=60):
    sign_lo = f(lo) > 0.0
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if (f(mid) > 0.0) == sign_lo:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------- RK4 с моделью
def accel(vx, vy, k, g):
    """a = -k*|v|*v - (0, g)."""
    speed = math.hypot(vx, vy)
    return -k * speed * vx, -k * speed * vy - g


def rk4_step(x, y, vx, vy, h, k, g):
    k1vx, k1vy = accel(vx, vy, k, g)
    k2vx, k2vy = accel(vx + 0.5 * h * k1vx, vy + 0.5 * h * k1vy, k, g)
    k3vx, k3vy = accel(vx + 0.5 * h * k2vx, vy + 0.5 * h * k2vy, k, g)
    k4vx, k4vy = accel(vx + h * k3vx, vy + h * k3vy, k, g)
    k2x = vx + 0.5 * h * k1vx
    k2y = vy + 0.5 * h * k1vy
    k3x = vx + 0.5 * h * k2vx
    k3y = vy + 0.5 * h * k2vy
    k4x = vx + h * k3vx
    k4y = vy + h * k3vy
    x_new = x + (h / 6) * (vx + 2 * k2x + 2 * k3x + k4x)
    y_new = y + (h / 6) * (vy + 2 * k2y + 2 * k3y + k4y)
    vx_new = vx + (h / 6) * (k1vx + 2 * k2vx + 2 * k3vx + k4vx)
    vy_new = vy + (h / 6) * (k1vy + 2 * k2vy + 2 * k3vy + k4vy)
    return x_new, y_new, vx_new, vy_new


def integrate(x0, y0, vx0, vy0, dt, k, g=G, t_max=1e9, ground=0.0):
    """Фиксированный шаг; остановка на первом шаге, где y <= ground."""
    t = [0.0]
    x, y, vx, vy = x0, y0, vx0, vy0
    xs, ys, vxs, vys = [x], [y], [vx], [vy]
    ts = [0.0]
    while ts[-1] < t_max - 1e-15:
        h = min(dt, t_max - ts[-1])
        x, y, vx, vy = rk4_step(x, y, vx, vy, h, k, g)
        t.append(ts[-1] + h)
        xs.append(x); ys.append(y); vxs.append(vx); vys.append(vy)
        ts.append(t[-1])
        if y <= ground and vy < 0.0:
            break
    return t, xs, ys, vxs, vys


def impact_state(t, xs, ys, vxs, vys, k, g=G, ground=0.0):
    """Hermite-куб по последнему шагу + бисекция (как в _events.py)."""
    h = t[-1] - t[-2]
    p0, p1 = ys[-2], ys[-1]
    m0, m1 = vys[-2], vys[-1]

    def height(s):
        return hermite(p0, m0, p1, m1, h, s) - ground

    s = 1.0 if height(1.0) == 0.0 else bisect(height)
    x_hit = hermite(xs[-2], vxs[-2], xs[-1], vxs[-1], h, s)
    t_hit = t[-1] if s == 1.0 else t[-2] + s * h
    return t_hit, x_hit


# ------------------------------------------------------------- аналитика
def fall_t_exact(y0, k, g=G):
    vt = math.sqrt(g / k)
    return (vt / g) * math.acosh(math.exp(g * y0 / vt**2))


def apex_hermite(x, y, vx, vy, k, g=G):
    """t, z вершины по Эрмиту (как locate_apex)."""
    for i in range(len(vy) - 1):
        if vy[i] > 0.0 and vy[i + 1] <= 0.0:
            h = x[i + 1] - x[i]
            a0x, a0y = accel(vx[i], vy[i], k, g)
            a1x, a1y = accel(vx[i + 1], vy[i + 1], k, g)

            def vvert(s):
                return hermite(vy[i], a0y, vy[i + 1], a1y, h, s)

            s = bisect(vvert)
            z = hermite(y[i], vy[i], y[i + 1], vy[i + 1], h, s)
            return x[i] + s * h, z
    raise ValueError("no apex")


def rk4_stability_radius():
    """Граница |R(z)| = 1 для RK4 на отрицательной вещественной оси."""
    def R(z):
        return 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24

    lo, hi = -2.9, -2.6  # R(lo) > 1, R(hi) < 1
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if abs(R(mid)) > 1.0:
            lo = mid
        else:
            hi = mid
    return -0.5 * (lo + hi)


def main() -> None:
    print("=" * 72)
    print("1. Пример из README: бросок без сопротивления (v0=30, 45 deg, dt=0.01)")
    vx = 30 * math.cos(math.radians(45))
    vz = 30 * math.sin(math.radians(45))
    t_f = 2 * vz / G
    print(f"   t полёта = {t_f:.6f} с, дальность = {vx * t_f:.4f} м, "
          f"высота = {vz**2 / (2 * G):.4f} м  (README: 91.77, 22.94, 4.326)")

    print("=" * 72)
    print("2. Пример из README: бросок с квадратичным сопротивлением (бейсбольный мяч)")
    m, rho, cd, area = 0.145, 1.225, 0.47, 0.0043
    k = rho * cd * area / (2 * m)
    t, xs, ys, vxs, vys = integrate(0.0, 0.0, vx, vz, 0.01, k)
    t_imp, x_imp = impact_state(t, xs, ys, vxs, vys, k)
    t_apex, z_apex = apex_hermite(t, ys, vxs, vys, k)
    e0 = 0.5 * m * (vxs[0] ** 2 + vys[0] ** 2) + m * G * ys[0]
    elast = 0.5 * m * (vxs[-1] ** 2 + vys[-1] ** 2) + m * G * 0
    print(f"   k = {k:.6f} 1/м, v_term = {math.sqrt(G / k):.2f} м/с")
    print(f"   t полёта = {t_imp:.4f} с, дальность = {x_imp:.4f} м, "
          f"высота = {z_apex:.4f} м  (README: 58.93, 17.72)")
    print(f"   E(0)={e0:.4f} Дж, E(конец)={elast:.4f} Дж, убыль={100 * (1 - elast / e0):.1f} %")

    print("=" * 72)
    print("3. Пример из docstring drag.py: падение с 100 м, m=1, rho=1.225, cd=0.47, A=0.01")
    k1 = 1.225 * 0.47 * 0.01 / 2.0
    t_exact_100 = fall_t_exact(100.0, k1)
    t_d, xs_d, ys_d, vxs_d, vys_d = integrate(0.0, 100.0, 0.0, 0.0, 0.05, k1)
    ti_d, _ = impact_state(t_d, xs_d, ys_d, vxs_d, vys_d, k1)
    print(f"   точное время падения = {t_exact_100:.6f} с (docstring: 4.74)")
    print(f"   RK4+Hermite, dt=0.05: {ti_d:.6f} с -> round(...,2) = {round(ti_d, 2)}")

    print("=" * 72)
    print("4. README: ошибка времени удара о землю (падение с 100 м)")
    print("   dt      t_impact-точно        ошибка, с     порядок")
    prev = None
    for dt in [0.8, 0.4, 0.2, 0.1, 0.05, 0.025, 0.01]:
        t, xs, ys, vxs, vys = integrate(0.0, 100.0, 0.0, 0.0, dt, k1)
        ti, _ = impact_state(t, xs, ys, vxs, vys, k1)
        err = abs(ti - t_exact_100)
        order = "" if prev is None else f"{math.log2(prev / err):.2f}"
        prev = err
        print(f"   {dt:<7} {ti:.9f}   {err:.3e}    {order}")
    print("   README заявляет: ~3e-7 с при dt=0.4 и ~1e-10 с при dt=0.05")

    print("=" * 72)
    print("5. Граница устойчивости RK4 на вещественной оси: |z*| = "
          f"{rk4_stability_radius():.6f} (в коде порог 2.78 — консервативнее)")

    print("=" * 72)
    print("6. Угол переполнения projectile(): vz=1e200 м/с, dt=1e200 с, высота 0")
    vz_huge = 1e200
    disc = math.hypot(vz_huge, math.sqrt(2 * G * 0.0))
    t_flight = (vz_huge + disc) / G
    samples = t_flight / 1e200
    apex = 0.0 + vz_huge * vz_huge / (2 * G)
    print(f"   t_flight = {t_flight:.3e} с (конечно), samples = t_flight/dt = {samples:.3f}")
    print(f"   n = floor(samples) = {math.floor(samples)}; apex = vz*vz/(2g) = {apex}")
    print("   -> projectile() не проверяет конечность результата: max_height = inf")

    print("=" * 72)
    print("7. Вертикальный бросок с квадратичным сопротивлением: вершина (Эрмит)")
    print("   аналитика: z_max = (v_t^2/(2g)) ln(1 + (v0/v_t)^2), "
          "t_up = (v_t/g) atan(v0/v_t)")
    v0 = 30.0
    vt = math.sqrt(G / k1)
    z_exact = (vt**2 / (2 * G)) * math.log(1 + (v0 / vt) ** 2)
    t_exact = (vt / G) * math.atan(v0 / vt)
    print(f"   точные z_max = {z_exact:.9f} м, t_up = {t_exact:.9f} с")
    print("   dt       z_max-ошибка, м   порядок    t_up-ошибка, с   порядок")
    prev_z = prev_t = None
    for dt in [0.2, 0.1, 0.05, 0.025, 0.0125]:
        t, xs, ys, vxs, vys = integrate(0.0, 0.0, 0.0, v0, dt, k1, t_max=20.0)
        ta, za = apex_hermite(t, ys, vxs, vys, k1)
        ez, et = abs(za - z_exact), abs(ta - t_exact)
        oz = "" if prev_z is None else f"{math.log2(prev_z / ez):.2f}"
        ot = "" if prev_t is None else f"{math.log2(prev_t / et):.2f}"
        prev_z, prev_t = ez, et
        print(f"   {dt:<8} {ez:.3e}       {oz:<8} {et:.3e}        {ot}")


if __name__ == "__main__":
    main()
