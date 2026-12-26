"""Warnings glow around artboards and are listed in the settings, and exporting never asks about them."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pymupdf as fitz
from PIL import Image
from PySide6.QtCore import QPoint

from src.artboard_cutter_core.cuts import Cuts, Piece
from src.artboard_cutter_core.issues import find_issues, level
from src.artboard_cutter_core.jobs import load_job, save_job
from src.artboard_cutter_core.picture_quality import Picture
from src.artboard_cutter_ui.glow import GLOWS
from tests.qt_case import DesktopCase


class IssueTests(DesktopCase):
    def photo(self, name, side):
        """Prints 100 mm large, so 300 pixels are 76 dpi."""
        path = self.root / f"{name}.png"
        grid = np.indices((side, side)).sum(axis=0) // 4 % 2 * 255
        Image.fromarray(grid.astype(np.uint8)).convert("RGB").save(path)
        return self.row(path, panel_widths="50 50", height_mm="100", output_name=name)

    def open(self):
        w = self.w
        w.resize(1300, 865)
        keys = self.queue(self.photo("Good", 300), self.photo("Blurry", 200), self.photo("Awful", 60))
        self.wait(lambda: len(w.canvas.cache.pictures) == 3)
        return keys

    def codes(self, **changes):
        row = self.row(**{"panel_widths": "100 100", "height_mm": "100", **changes})
        return [issue.code for issue in find_issues(row)]

    def test_what_is_found_and_what_is_meant(self):
        self.assertEqual(self.codes(), [])
        self.assertEqual(self.codes(height_mm="900"), [])  # a typed size is meant, however much it stretches
        for marks in ({"panel_widths": "200"}, {"bleed_mm": "0"}, {"overlap_mm": "0"}, {"bleed_on": False}):
            self.assertEqual(self.codes(**{"bleed_mm": "20", "overlap_mm": "40", "overlap_marks": True, **marks}), [], marks)
        self.assertEqual(self.codes(bleed_mm="0.5", overlap_mm="10", overlap_marks=True, export_format="JPG"), ["marks"])
        self.assertEqual(self.codes(panel_widths="6000", export_mode="PDF Preserve"), ["sheet"])
        self.assertEqual(self.codes(source_changed=True, output_status="Error"), ["failed", "changed"])
        self.assertEqual(self.codes(validation_state="missing"), ["missing"])
        self.assertEqual(self.codes(height_mm="tall"), ["settings"])

    def test_what_stops_an_export_cannot_be_dismissed(self):
        found = find_issues(self.row(height_mm="tall"))
        self.assertEqual(level(found, ("settings",)), "severe")
        self.assertEqual(level(find_issues(self.row(source_changed=True)), ("changed",)), "")

    def test_a_file_that_cannot_be_read_says_why(self):
        locked = self.root / "locked.pdf"
        with fitz.open() as document:
            document.new_page()
            document.save(locked, encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="a", owner_pw="b")
        why = {"locked.pdf": "locked with a password", "empty.jpg": "empty", "old.ai": "Only Illustrator", "bad.png": "damaged"}
        for name, data in (("empty.jpg", b""), ("old.ai", b"%!PS-Adobe-3.0"), ("bad.png", b"no picture")):
            (self.root / name).write_bytes(data)
        for name, words in why.items():
            issue, = find_issues(self.row(file_path=str(self.root / name)), unreadable=True)
            self.assertIn(words, issue.text)

    def logo(self, name="Logo", color=(1, 1, 1), page=False):
        """Letters on an empty page, or on a page of their own colour."""
        path = self.root / f"{name}.pdf"
        with fitz.open() as document:
            sheet = document.new_page(width=300, height=100)
            if page:
                sheet.draw_rect(sheet.rect, color=None, fill=color)
            for x in (20, 120, 220):
                sheet.draw_rect(fitz.Rect(x, 20, x + 60, 80), color=None, fill=color)
            document.save(path)
        return path

    def test_white_artwork_is_shown_on_grey_and_warned_about_where_it_would_vanish(self):
        w = self.w
        white, dark, sheet = self.queue(*(self.row(path, panel_widths="300", height_mm="100", export_mode="PDF Preserve") for path in (
            self.logo(), self.logo("Dark", (.2, 0, 0)), self.logo("Sheet", page=True))))
        self.wait(lambda: len(w.canvas.cache.pictures) == 3)
        self.assertEqual(w.canvas.cache.white, {white})
        self.assertEqual(w.canvas.cache.thumbnail(white).pixelColor(0, 0).name(), "#707a8a")
        self.assertEqual(w.canvas.cache.thumbnail(dark).pixelColor(0, 0).name(), "#ffffff")
        self.assertEqual([i.code for key in (white, dark, sheet) for i in w.issues[key]], [])
        for kind, words in (("TIFF", "in a TIFF"), ("JPG", "in a JPG"), ("PDF", "in a raster PDF")):
            for key in (white, dark, sheet):
                w.profiles[key].export_mode, w.profiles[key].export_format = "Raster", kind
                w.profiles[key].apply_export_mode_rules()
            w.check_issues()
            issue, = w.issues[white]
            self.assertEqual((issue.code, issue.severe, w.issues[dark], w.issues[sheet]), ("white", True, (), ()))
            self.assertIn(words, issue.text)

    def test_a_picture_only_counts_where_it_prints(self):
        """It lies at the bottom right of the artwork."""
        picture = Picture((30, 30), (300, 0), (0, 300), (.6, .6, .9, .9))
        row = self.row(panel_widths="1000", height_mm="1000", original_width_mm=1000, original_height_mm=1000)
        found = lambda cuts: [i.code for i in find_issues(replace(row, cuts=cuts, bleed_mm="10", overlap_mm="20"), (picture,))]
        self.assertEqual(found(None), ["very blurry"])
        self.assertEqual(found(Cuts(pieces=(Piece(0, 0, 400, 400),))), [])
        self.assertEqual(found(Cuts(pieces=(Piece(0, 0, 595, 595),))), ["very blurry"])  # within its bleed
        self.assertEqual(found(Cuts(screen=Piece(550, 550, 400, 400))), [])
        self.assertEqual(found(Cuts(screen=Piece(700, 550, 250, 400))), ["very blurry"])

    def test_a_missing_file_is_found_again_with_its_sizes(self):
        w = self.w
        old = self.png("Old")
        key, other = self.queue(self.row(old, panel_widths="30 40", height_mm="50"), self.row())
        self.wait()
        job = self.root / "Wall.artboard-job"
        save_job(job, list(w.profiles.values()))
        new = old.rename(self.root / "New.png")
        w.load_job_path(job)
        self.wait()
        key, other = w.profiles
        w.pick_board(key)
        self.assertEqual([i.code for i in w.issues[key]], ["missing"])
        with patch("src.artboard_cutter_ui.issues.QFileDialog.getOpenFileName", return_value=(str(new), "")):
            w.issue_list.rows["missing"].find.click()
        self.wait(lambda: w.canvas.cache.thumbnail(key))
        self.assertNotIn("missing", [i.code for i in w.issues[key]])
        p = w.profiles[key]
        self.assertEqual((p.file_path, p.panel_widths, p.height_mm, list(w.profiles)), (str(new), "30 40", "50", [key, other]))
        self.assertIn(new, w.tree.groups)

    def test_glow_and_dismiss(self):
        w = self.w
        good, blurry, awful = self.open()
        self.assertEqual(w.canvas.scene.levels, {blurry: "warning", awful: "severe"})
        w.pick_boards(set())
        image = w.canvas.grab().toImage()

        def beside(key):
            """The colour just outside the left side of an artboard."""
            box = w.canvas.scene.visible(w.canvas)[key]
            return image.pixelColor(QPoint(round(box.left()) - 2, round(box.center().y())) * image.devicePixelRatio()).name()
        for key, level_ in ((blurry, "warning"), (awful, "severe")):
            self.assertEqual(beside(key), GLOWS[level_])
        self.assertEqual(beside(good), GLOWS["regular"])

        w.pick_board(blurry)
        self.wait()
        self.assertEqual(w.page_tabs.button(3).text(), "Warnings 1")
        self.assertIn("lurry", w._feedback)
        w.page_tabs.button(3).click()
        row = w.issue_list.rows["blurry"]
        self.assertTrue(row.isVisible() and row.dismiss.isVisible())
        self.assertIn("51 dpi", row.text.text())
        row.dismiss.click()
        self.assertEqual(w.canvas.scene.levels, {awful: "severe"})
        self.assertEqual(w.page_tabs.button(3).text(), "Warnings")
        self.assertFalse(w.issue_list.rows)
        self.assertFalse(row.isVisible())
        self.assertTrue(w.no_issues.isVisible())
        self.assertNotIn("lurry", w._feedback)
        self.assertEqual(w.issue_list.back.text(), "Bring back 1 dismissed")
        w.issue_list.back.click()
        self.assertEqual(w.canvas.scene.levels[blurry], "warning")
        self.wait()
        self.assertTrue(w.issue_list.rows["blurry"].isVisible())
        self.assertFalse(w.issue_list.back.isVisible())
        w.pick_board(good)
        self.wait()
        self.assertFalse(w.issue_list.rows)
        self.assertFalse(w.no_issues.isHidden())

    def test_worse_than_what_was_dismissed_warns_again(self):
        w = self.w
        _, blurry, _ = self.open()
        w.dismiss_warning([blurry], "blurry")
        self.assertNotIn(blurry, w.canvas.scene.levels)
        w.pick_board(blurry)
        self.wait()
        w.height_edit.setText("300")
        w._commit()
        self.assertEqual(w.canvas.scene.levels[blurry], "severe")

    def test_one_click_dismisses_for_all_selected(self):
        w = self.w
        good, blurry, awful = self.open()
        w.pick_boards({good, blurry, awful})
        self.wait()
        s = w.selection_settings
        self.assertTrue(s.warnings.isVisible())
        self.assertEqual(list(s.issues.rows), ["very blurry", "blurry"])
        self.assertIn("1 of 3 artboards: Awful", s.issues.rows["very blurry"].text.text())
        for row in list(s.issues.rows.values()):
            row.dismiss.click()
        self.assertFalse(w.canvas.scene.levels)
        self.assertFalse(s.issues.rows)
        self.assertEqual(s.issues.back.text(), "Bring back 2 dismissed")
        self.assertEqual(w.profiles[awful].dismissed, ("very blurry",))
        self.assertEqual(w.profiles[good].dismissed, ())
        w.pick_boards({good})
        self.assertFalse(s.isVisible())

    def test_export_does_not_ask_and_dismissals_are_saved(self):
        w = self.w
        _, blurry, _ = self.open()
        w.dismiss_warning([blurry], "blurry")
        w.confirm = lambda title, text: self.fail(title)
        w.export()
        self.wait()
        self.assertTrue(all(p.output_status == "Done" for p in w.profiles.values()))
        self.assertFalse(self.messages)
        job = self.root / "Wall.artboard-job"
        w.save_job_path(job)
        self.wait()
        self.assertFalse(w.has_unsaved_changes())
        self.assertEqual([p.dismissed for p in load_job(job)], [(), ("blurry",), ()])
        w.restore_warnings([blurry])
        self.assertTrue(w.has_unsaved_changes())
        row = self.row(dismissed="blurry")
        save_job(job, [row])
        with self.assertRaisesRegex(ValueError, "dismissed"):
            load_job(job)

    def test_removed_and_restored_artboards_keep_up(self):
        w = self.w
        _, blurry, awful = self.open()
        w.remove_artboards([awful])
        self.wait()
        self.assertEqual(w.canvas.scene.levels, {blurry: "warning"})
        w._history(-1)
        self.wait(lambda: awful in w.canvas.cache.pictures)
        self.assertEqual(w.canvas.scene.levels[awful], "severe")
