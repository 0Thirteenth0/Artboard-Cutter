"""Slow artwork is drawn once. Its screen picture is kept, and nothing that is printed may come from it."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz
from PIL import Image, ImageChops

from src.artboard_cutter_core.errors import ExportCancelled
from src.artboard_cutter_ui import backend, kept
from tests.qt_case import DesktopCase


class KeptPreviewTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, ARTBOARD_CUTTER_DATA_DIR=str(self.root / "state")))
        self.enterContext(patch.multiple(kept, SLOW=0))
        self.enterContext(patch.multiple(backend, HEAVY=1000))
        self.path = self.root / "Wall.pdf"
        self.draw((200, 30, 40))

    def draw(self, color):
        picture = Image.effect_noise((640, 480), 90).convert("RGB")
        picture.paste(color, (0, 0, 320, 240))
        picture.save(self.root / "noise.png")
        with fitz.open() as doc:
            page = doc.new_page(width=640, height=480)
            page.insert_image(page.rect, filename=str(self.root / "noise.png"))
            page.draw_rect(fitz.Rect(400, 300, 500, 400), fill=(0, 1, 0))
            doc.save(self.path)

    def load(self, **options):
        return backend.load_document(self.path, preview_only=True, **options)

    def never_drawn(self):
        return patch.object(backend, "open_pdf_robust", side_effect=AssertionError("drawn again"))

    def test_the_second_time_shows_exactly_the_same_without_opening_the_file(self):
        first = self.load(with_colors=True)
        with self.never_drawn():
            second = self.load(with_colors=True)
        self.assertIsNone(ImageChops.difference(first.image, second.image).getbbox())
        self.assertEqual((first.colors, first.pictures), (second.colors, second.pictures))
        self.assertTrue(first.pictures and first.colors.modes)
        self.assertEqual(first.profile, second.profile)

    def test_a_thumbnail_is_enough_to_have_the_large_preview(self):
        small = self.load(max_pixels=320)
        self.assertEqual(max(small.image.size), 320)
        with self.never_drawn():
            large = self.load(with_colors=True)
        self.assertGreater(max(large.image.size), 1200)
        self.assertEqual(large.colors.modes, ("RGB", "Gray"))

    def test_changed_artwork_is_drawn_again(self):
        self.load()
        self.draw((10, 20, 250))
        self.assertEqual(self.load().image.getpixel((40, 40)), (10, 20, 250))

    def test_each_crop_has_its_own_picture(self):
        whole, part = self.load(), self.load(crop=(0, 0, 0.5, 0.5))
        self.assertEqual(part.image.getextrema(), ((200, 200), (30, 30), (40, 40)))
        with self.never_drawn():
            self.assertEqual(self.load(crop=(0, 0, 0.5, 0.5)).image.tobytes(), part.image.tobytes())
            self.assertEqual(self.load().image.tobytes(), whole.image.tobytes())

    def test_a_damaged_picture_is_drawn_again(self):
        first = self.load()
        place, = (self.root / "state" / "Previews").glob("*.preview")
        for damage in (b"", b"\0\0\0\2{}", place.read_bytes()[:-2000]):
            place.write_bytes(damage)
            with self.assertLogs("artboard_cutter.gui", "WARNING"):
                self.assertEqual(self.load().image.tobytes(), first.image.tobytes())

    def test_quick_artwork_and_the_files_that_are_printed_are_left_alone(self):
        with patch.object(kept, "SLOW", 60):
            self.load()
        backend.load_document(self.path)
        self.assertFalse((self.root / "state" / "Previews").exists())

    def test_the_folder_stays_small(self):
        with patch.object(kept, "KEEP_BYTES", 1):
            self.load()
            self.load(crop=(0, 0, 0.5, 1))
        self.assertLess(len(list((self.root / "state" / "Previews").iterdir())), 2)

    def test_a_cancelled_drawing_keeps_nothing(self):
        with self.assertRaises(ExportCancelled):
            self.load(cancelled=lambda: True)
        self.assertFalse((self.root / "state" / "Previews").exists())


class ReopenedTests(DesktopCase):
    def test_a_slow_file_shows_the_next_time_without_starting_the_renderer(self):
        path = self.root / "Mural.png"
        Image.new("RGB", (1280, 640), (112, 52, 201)).save(path, compress_level=0)
        with patch.object(kept, "SLOW", 0):  # the renderer is another process, so it is kept from here
            backend.load_document(path, preview_only=True)
        with patch.object(self.w.workers.renderer, "call", side_effect=AssertionError("renderer used")):
            self.queue(self.row(path))
        self.assertEqual(self.w.canvas.image.pixelColor(10, 10).getRgb(), (112, 52, 201, 255))
