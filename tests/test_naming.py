"""Names of print files and long names on the screen."""

import tempfile
import unittest
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontMetrics

from src.artboard_cutter_core.cuts import Cuts, Piece, piece_names
from src.artboard_cutter_core.output_io import build_output_paths, find_stale_panel_outputs
from src.artboard_cutter_ui.naming import short_name
from tests.qt_case import desktop_application

LED = Cuts(screen=Piece(150, 100, 300, 180))
ROWS = Cuts(pieces=(Piece(0, 0, 100, 400), Piece(100, 0, 100, 200, 2), Piece(100, 200, 100, 200, 2)))


class NamingTests(unittest.TestCase):
    def paths(self, folder, count, names=()):
        return build_output_paths(folder, "Wall", count, "pdf", names=names)

    def test_pieces_and_their_files_have_the_same_names(self):
        self.assertEqual(piece_names(None, 600, 400), ())
        self.assertEqual(piece_names(LED, 600, 400), ("1 Left", "2-1 Top", "2-2 Bottom", "3 Right"))
        self.assertEqual(piece_names(ROWS, 200, 400), ("1", "2-1", "2-2"))
        names = [path.name for path in self.paths(Path("."), 4, piece_names(LED, 600, 400))]
        self.assertEqual(names, ["Wall_1 Left.pdf", "Wall_2-1 Top.pdf", "Wall_2-2 Bottom.pdf", "Wall_3 Right.pdf"])
        self.assertEqual([path.name for path in self.paths(Path("."), 2)], ["Wall_1.pdf", "Wall_2.pdf"])
        with self.assertRaises(ValueError):
            self.paths(Path("."), 3, ("1", "2"))

    def test_files_of_an_earlier_layout_are_found(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            plans = {n: self.paths(root, len(names) or n, names) for n, names in ((3, ()), (4, piece_names(LED, 600, 400)), (5, ("1", "2-1", "2-2")))}
            for path in (*(p for plan in plans.values() for p in plan), root / "Wall_new.pdf", root / "Wall_2-1 Front.pdf", root / "Wallpaper_1.pdf"):
                path.touch()
            every = {p for plan in plans.values() for p in plan}
            for plan in plans.values():
                self.assertEqual(set(find_stale_panel_outputs(plan)), every - set(plan))

    def test_what_tells_long_names_apart_stays_in_sight(self):
        desktop_application()
        metrics = QFontMetrics(QFont("Segoe UI"))  # off screen, the default font can be any
        names = [f"2027_CES_Prologium_{letter}_Cutting Shape" for letter in "FGH"]
        width = metrics.horizontalAdvance(names[0]) * .5
        shown = [short_name(name, names, metrics, width) for name in names]
        self.assertEqual(len(set(shown)), 3)
        for letter, text in zip("FGH", shown):
            self.assertIn(f"{letter}_", text)
        for tight in range(0, int(width), 5):
            text = short_name(names[0], names, metrics, tight)
            self.assertTrue(text.strip("….") or not metrics.elidedText(names[0], Qt.TextElideMode.ElideMiddle, tight).strip("…."))
        self.assertEqual(short_name("Wall", ["Wall", *names], metrics, width), "Wall")

        class Plain:
            """A font without a sign for three dots, as some computers have."""

            @staticmethod
            def elidedText(*args):
                return metrics.elidedText(*args).replace("…", "...")

        for letter, name in zip("FGH", names):
            self.assertTrue(short_name(name, names, Plain, width).startswith(f"...{letter}_"))


if __name__ == "__main__":
    unittest.main()
