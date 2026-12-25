"""Модуль D: Etap 6 -- Analiza stylu gry (ознаки з таблиці викладача) і клас гравця."""

from __future__ import annotations

from dataclasses import dataclass

from ..types import Game

LEVELS = ("początkujący", "średniozaawansowany", "zaawansowany")


@dataclass
class StyleFeatures:
    avg_move_length: float      # średnia długość ruchu      -> zachowawczość
    captures: int               # liczba bić                 -> agresywność
    kings: int                  # liczba dam                 -> kontrola gry
    avg_time_between_moves: float  # czas między ruchami [s] -> pewność decyzji (потрібні timestamp_s від C)
    strategic_errors: int       # błędy strategiczne         -> poziom gracza


def extract_features(game: Game, side: str, errors: list) -> StyleFeatures:
    """TODO(D): порахувати 5 ознак для одного гравця."""
    raise NotImplementedError


def classify_level(features: StyleFeatures) -> str:
    """TODO(D): один з LEVELS. Пороги треба ОБҐРУНТУВАТИ для звіту (дані / джерело / простий класифікатор)."""
    raise NotImplementedError
