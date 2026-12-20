# -*- coding: utf-8 -*-
"""Командная строка: расчёт вертикального броска без сопротивления воздуха.

Примеры (из каталога my_project):
    python -m vertical_throw 20
    python -m vertical_throw 20 --h0 5
    python -m vertical_throw 20 --time 1.5
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from vertical_throw import G_STANDARD, VerticalThrow


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vertical_throw",
        description=(
            "Vertical throw without air resistance (SI units: m, s, m/s, m/s^2). "
            "z is measured upward from the ground; v0 > 0 means upward."
        ),
    )
    parser.add_argument("v0", type=float, help="initial vertical velocity, m/s")
    parser.add_argument("--h0", type=float, default=0.0, help="initial height above ground, m (default 0)")
    parser.add_argument(
        "--g",
        type=float,
        default=G_STANDARD,
        help=f"gravitational acceleration, m/s^2 (default {G_STANDARD})",
    )
    parser.add_argument(
        "--time",
        dest="time",
        type=float,
        default=None,
        metavar="T",
        help="also print the state at time T, s",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        throw = VerticalThrow(v0=args.v0, h0=args.h0, g=args.g)
        state = throw.state(args.time) if args.time is not None else None
    except (ValueError, OverflowError) as exc:
        parser.error(str(exc))
        return 2  # недостижимо: parser.error завершает процесс

    print("Vertical throw without air resistance (SI units)")
    print(f"Parameters: v0 = {throw.v0:.9f} m/s, h0 = {throw.h0:.9f} m, g = {throw.g:.9f} m/s^2")
    print()
    print(f"t_up (time of maximum height) : {throw.t_up:.9f} s")
    print(f"max_height                    : {throw.max_height:.9f} m")
    print(f"t_return (back to h0)         : {throw.t_return:.9f} s")
    print(f"t_ground (reaches ground)     : {throw.t_ground:.9f} s")
    print(f"landing_speed                 : {throw.landing_speed:.9f} m/s")
    if state is not None:
        print()
        print(
            f"state at t = {state.t:.9f} s: z = {state.z:.9f} m, "
            f"v = {state.v:.9f} m/s, a = {state.a:.9f} m/s^2"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
