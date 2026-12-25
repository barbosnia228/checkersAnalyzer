"""Модуль C: El. 5 -- Śledzenie obiektów (стабілізація стану дошки між кадрами)."""

from __future__ import annotations

from typing import Iterable, Iterator

from ..types import BoardState


def stable_states(states: Iterable[BoardState], n_stable: int = 3, min_conf: float = 0.5) -> Iterator[BoardState]:
    """TODO(C): віддавати лише «стабільні» стани.

    Ідея: стан вважається стабільним, коли n_stable кадрів ПОСПІЛЬ дали однаковий grid
    (або голосування по клітинках), а впевненість >= min_conf. Кадри з рукою над дошкою
    (багато змін/низька впевненість/розмиття) пропускати.
    """
    raise NotImplementedError
