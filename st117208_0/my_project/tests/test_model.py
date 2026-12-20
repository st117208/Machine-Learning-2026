# -*- coding: utf-8 -*-
"""Проверки модели вертикального броска (только стандартная библиотека)."""
from __future__ import annotations

import math
import subprocess
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vertical_throw import G_STANDARD, State, VerticalThrow  # noqa: E402


class InitialConditionsTests(unittest.TestCase):
    def test_state_at_zero_equals_initial_conditions(self) -> None:
        for v0, h0, g in [(20.0, 0.0, G_STANDARD), (10.0, 5.0, 9.8), (0.0, 7.5, 10.0), (-4.0, 2.0, 9.81)]:
            with self.subTest(v0=v0, h0=h0, g=g):
                throw = VerticalThrow(v0=v0, h0=h0, g=g)
                s = throw.state(0.0)
                self.assertIsInstance(s, State)
                self.assertEqual(s.t, 0.0)
                self.assertEqual(s.z, h0)
                self.assertEqual(s.v, v0)
                self.assertEqual(s.a, -g)
                self.assertEqual(throw.height(0.0), h0)
                self.assertEqual(throw.velocity(0.0), v0)

    def test_default_gravity_is_standard(self) -> None:
        self.assertEqual(VerticalThrow(v0=1.0).g, G_STANDARD)
        self.assertEqual(G_STANDARD, 9.80665)

    def test_equations_of_motion(self) -> None:
        throw = VerticalThrow(v0=12.5, h0=3.0, g=9.81)
        for t in (0.0, 0.25, 1.0, 2.0):
            with self.subTest(t=t):
                s = throw.state(t)
                self.assertAlmostEqual(s.z, 3.0 + 12.5 * t - 9.81 * t * t / 2.0, places=12)
                self.assertAlmostEqual(s.v, 12.5 - 9.81 * t, places=12)
                self.assertEqual(s.a, -9.81)

    def test_bool_and_non_numeric_are_rejected(self) -> None:
        for kwargs in ({"v0": True}, {"v0": "10"}, {"v0": None}, {"v0": 1.0, "h0": False}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    VerticalThrow(**kwargs)  # type: ignore[arg-type]

    def test_non_finite_and_out_of_range_parameters_are_rejected(self) -> None:
        bad = [
            {"v0": math.nan},
            {"v0": math.inf},
            {"v0": 1.0, "h0": -0.1},
            {"v0": 1.0, "h0": math.nan},
            {"v0": 1.0, "h0": math.inf},
            {"v0": 1.0, "g": 0.0},
            {"v0": 1.0, "g": -9.8},
            {"v0": 1.0, "g": math.inf},
            {"v0": 1e200},  # max_height не представима в float64
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    VerticalThrow(**kwargs)

    def test_state_rejects_bad_time(self) -> None:
        throw = VerticalThrow(v0=10.0)
        for t in (-0.1, math.nan, math.inf, True):
            with self.subTest(t=t):
                with self.assertRaises(ValueError):
                    throw.state(t)  # type: ignore[arg-type]
        with self.assertRaises(OverflowError):
            throw.state(1e200)

    def test_state_is_immutable(self) -> None:
        s = VerticalThrow(v0=10.0).state(1.0)
        with self.assertRaises(AttributeError):
            s.z = 0.0  # type: ignore[misc]
        throw = VerticalThrow(v0=10.0)
        with self.assertRaises(AttributeError):
            throw.v0 = 0.0  # type: ignore[misc]


class MaximumHeightTests(unittest.TestCase):
    def test_time_of_maximum_height_is_v0_over_g(self) -> None:
        for v0, h0, g in [(20.0, 0.0, G_STANDARD), (30.0, 5.0, 9.8), (1e-3, 2.0, 10.0)]:
            with self.subTest(v0=v0, h0=h0, g=g):
                throw = VerticalThrow(v0=v0, h0=h0, g=g)
                t_up = v0 / g
                self.assertAlmostEqual(throw.t_up, t_up, places=12)
                self.assertAlmostEqual(throw.velocity(t_up), 0.0, places=10)
                self.assertAlmostEqual(
                    throw.height(t_up), h0 + v0 * v0 / (2.0 * g), places=10
                )

    def test_maximum_height_value_and_properties(self) -> None:
        throw = VerticalThrow(v0=20.0, h0=0.0, g=G_STANDARD)
        expected = 20.0 * 20.0 / (2.0 * G_STANDARD)
        self.assertAlmostEqual(throw.max_height, expected, places=12)
        self.assertAlmostEqual(throw.height(throw.t_up), throw.max_height, places=10)
        self.assertEqual(throw.height(throw.t_up), throw.max_height)  # одно и то же выражение
        # до и после вершины высота меньше максимальной
        self.assertLess(throw.height(throw.t_up * 0.5), throw.max_height)
        self.assertLess(throw.height(throw.t_up * 1.5), throw.max_height)

    def test_zero_or_downward_initial_velocity_has_apex_at_start(self) -> None:
        for v0 in (0.0, -3.0):
            with self.subTest(v0=v0):
                throw = VerticalThrow(v0=v0, h0=7.0)
                self.assertEqual(throw.t_up, 0.0)
                self.assertEqual(throw.max_height, 7.0)
                self.assertEqual(throw.t_return, 0.0)


class ReturnToInitialHeightTests(unittest.TestCase):
    def test_returns_to_initial_height_at_2v0_over_g(self) -> None:
        for v0, h0, g in [(20.0, 0.0, G_STANDARD), (15.0, 4.0, 9.81), (2.0, 100.0, 10.0)]:
            with self.subTest(v0=v0, h0=h0, g=g):
                throw = VerticalThrow(v0=v0, h0=h0, g=g)
                t_back = 2.0 * v0 / g
                self.assertAlmostEqual(throw.t_return, t_back, places=12)
                self.assertAlmostEqual(throw.height(t_back), h0, places=10)
                self.assertAlmostEqual(throw.velocity(t_back), -v0, places=10)
                self.assertAlmostEqual(throw.t_return, 2.0 * throw.t_up, places=12)

    def test_return_time_equals_flight_time_from_ground(self) -> None:
        throw = VerticalThrow(v0=20.0, h0=0.0)
        self.assertAlmostEqual(throw.t_ground, throw.t_return, places=12)
        self.assertAlmostEqual(throw.landing_speed, throw.v0, places=12)
        self.assertAlmostEqual(throw.height(throw.t_ground), 0.0, places=10)

    def test_ground_time_and_landing_speed_from_height(self) -> None:
        for v0, h0, g in [(20.0, 5.0, G_STANDARD), (0.0, 7.0, 9.8), (-5.0, 10.0, 9.81)]:
            with self.subTest(v0=v0, h0=h0, g=g):
                throw = VerticalThrow(v0=v0, h0=h0, g=g)
                t_ground = (v0 + math.sqrt(v0 * v0 + 2.0 * g * h0)) / g
                speed = math.sqrt(v0 * v0 + 2.0 * g * h0)
                self.assertAlmostEqual(throw.t_ground, t_ground, places=10)
                self.assertAlmostEqual(throw.landing_speed, speed, places=10)
                self.assertAlmostEqual(throw.height(throw.t_ground), 0.0, places=9)
                self.assertAlmostEqual(abs(throw.velocity(throw.t_ground)), speed, places=9)

    def test_free_fall_from_rest(self) -> None:
        throw = VerticalThrow(v0=0.0, h0=20.0, g=10.0)
        self.assertAlmostEqual(throw.t_ground, 2.0, places=12)
        self.assertAlmostEqual(throw.landing_speed, 20.0, places=12)
        self.assertAlmostEqual(throw.t_up, 0.0, places=12)
        self.assertAlmostEqual(throw.max_height, 20.0, places=12)

    def test_object_starting_on_ground_downward_lands_at_t0(self) -> None:
        throw = VerticalThrow(v0=-2.0, h0=0.0)
        self.assertEqual(throw.t_ground, 0.0)
        self.assertEqual(throw.t_return, 0.0)
        self.assertEqual(throw.landing_speed, 2.0)

    def test_ground_time_is_computable_without_cancellation(self) -> None:
        # v0 < 0: формула (v0 + sqrt(...))/g теряет точность при |v0| >> sqrt(2gh0);
        # модель использует устойчивую эквивалентную форму 2*h0/(sqrt(...) - v0).
        throw = VerticalThrow(v0=-1e8, h0=1e-10, g=9.80665)
        self.assertAlmostEqual(throw.t_ground, 1e-18, delta=1e-30)
        self.assertGreaterEqual(throw.t_ground, 0.0)


class EnergyTests(unittest.TestCase):
    def test_specific_mechanical_energy_is_conserved(self) -> None:
        throw = VerticalThrow(v0=20.0, h0=3.0)
        expected = 0.5 * 20.0**2 + G_STANDARD * 3.0
        for t in (0.0, 0.3 * throw.t_up, throw.t_up, throw.t_return, throw.t_ground):
            with self.subTest(t=t):
                self.assertAlmostEqual(throw.specific_energy(t), expected, places=9)


class CliTests(unittest.TestCase):
    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "vertical_throw", *args],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

    def test_cli_reports_vertical_throw(self) -> None:
        result = self._run("20")
        self.assertEqual(result.returncode, 0, result.stderr)
        throw = VerticalThrow(v0=20.0)
        self.assertIn(f"t_up (time of maximum height) : {throw.t_up:.9f} s", result.stdout)
        self.assertIn(f"max_height                    : {throw.max_height:.9f} m", result.stdout)
        self.assertIn(f"t_return (back to h0)         : {throw.t_return:.9f} s", result.stdout)
        self.assertIn(f"landing_speed                 : 20.000000000 m/s", result.stdout)

    def test_cli_state_at_time(self) -> None:
        result = self._run("20", "--h0", "5", "--time", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("state at t = 1.000000000 s: z = 20.096675000 m, v = 10.193350000 m/s", result.stdout)

    def test_cli_invalid_parameters_exit_with_error(self) -> None:
        result = self._run("20", "--h0", "-1")
        self.assertEqual(result.returncode, 2)
        self.assertIn("h0", result.stderr)


if __name__ == "__main__":
    unittest.main()
