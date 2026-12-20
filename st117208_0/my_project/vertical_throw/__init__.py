# -*- coding: utf-8 -*-
"""Движение тела, брошенного вертикально вверх без сопротивления воздуха.

Модель и формулы описаны в :mod:`vertical_throw.model`.
"""
from __future__ import annotations

from vertical_throw.model import G_STANDARD, State, VerticalThrow

__all__ = ["G_STANDARD", "State", "VerticalThrow"]
__version__ = "1.0.0"
