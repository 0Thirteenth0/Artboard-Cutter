"""Long names that are cut short keep the part that tells them apart. Boothworks' home page does the same, see its gallery.py."""

from __future__ import annotations

import os
from functools import lru_cache

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QStyledItemDelegate

WORD = 12  # letters. A longer run of them is no word to begin at


@lru_cache(maxsize=16)
def differences(names):
    """{name: where the part begins that tells it from the name most like it}. names is a tuple."""
    names, found = sorted(set(names)), {}
    alike = [0, *(len(os.path.commonprefix(pair)) for pair in zip(names, names[1:])), 0]
    for n, name in enumerate(names):
        at = start = max(alike[n], alike[n + 1])
        while start and name[start - 1].isalnum() and at - start < WORD:
            start -= 1
        found[name] = start if not start or not name[start - 1].isalnum() else at
    return found


def short_name(name, names, metrics, width):
    """A name that fits, with the part that tells it from the others in sight."""
    cut = metrics.elidedText(name, Qt.TextElideMode.ElideMiddle, int(width))
    start = differences(tuple(names)).get(name, 0)
    dots = "…" if "…" in cut else "..."  # some fonts have no sign for them
    head, _dots, tail = cut.partition(dots)
    if cut == name or start < len(head) or start >= len(name) - len(tail):
        return cut
    made = metrics.elidedText(dots + name[start:], Qt.TextElideMode.ElideRight, int(width))
    return made if made.strip("….") else cut  # no room for more than the dots


class NameDelegate(QStyledItemDelegate):
    """The first column of a list. names() gives all the names that a row is to be told from."""

    def __init__(self, parent, names):
        super().__init__(parent)
        self.names = names

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        beside = 48 + (0 if option.icon.isNull() else option.decorationSize.width() + 6)  # the tick box, its margins and the picture
        option.text = short_name(option.text, self.names(), option.fontMetrics, option.rect.width() - beside)
