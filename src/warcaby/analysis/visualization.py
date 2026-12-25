"""Модуль D: El. 8 -- Wizualizacja danych (графіки для звіту; кожен рисунок підписується і нумерується у звіті)."""

from __future__ import annotations

from ..types import Game


def plot_eval_curve(evals: list[float], path: str) -> None:
    """TODO(D): оцінка позиції по ходах + позначки помилок."""
    raise NotImplementedError


def plot_style_radar(features_white, features_black, path: str) -> None:
    """TODO(D): порівняння стилю двох гравців."""
    raise NotImplementedError


def render_report(game: Game, errors: list, styles: dict, out_dir: str) -> str:
    """TODO(D): зібрати підсумковий звіт партії (HTML/PDF) -- Etap «raport po zakończeniu rozgrywki»."""
    raise NotImplementedError
