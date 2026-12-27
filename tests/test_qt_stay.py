"""Artboards stay where they are. Only the one that was changed may go elsewhere, when it grew over another."""

from src.artboard_cutter_core.jobs import load_job, save_job
from tests.qt_case import DesktopCase


class Stay(DesktopCase):
    def setUp(self):
        super().setUp()
        self.keys = self.queue(*(self.row(self.png(f"Board{n}"), panel_widths="400 400", height_mm="500", selected=False) for n in range(7)))
        self.w.pick_board(self.keys[2])
        self.wait()

    def lies(self):
        """Where each artboard lies, counted from the last one, which nothing here changes."""
        rects = self.w.canvas.scene.rects
        return {k: (round(r.x() - rects[self.keys[6]].x(), 3), round(r.y() - rects[self.keys[6]].y(), 3)) for k, r in rects.items()}

    def apart(self):
        rects = list(self.w.canvas.scene.rects.values())
        return not any(a.intersects(b) for n, a in enumerate(rects) for b in rects[n + 1:])

    def typed(self, box, value):
        box.setText(value)
        box.editingFinished.emit()
        self.w._commit()

    def check(self, changed, act, undo=True):
        before = self.lies()
        act()
        self.wait()
        after = self.lies()
        self.assertEqual({k: v for k, v in after.items() if k in before and k not in changed}, {k: v for k, v in before.items() if k in after and k not in changed})
        self.assertTrue(self.apart())
        if undo:
            self.w.undo.click()
            self.wait()
            self.assertEqual(self.lies(), before)
            self.w.redo.click()
            self.wait()
            still = lambda lies: {k: v for k, v in lies.items() if k not in changed}
            self.assertEqual(still(self.lies()), still(after))
            self.assertTrue(self.apart())
            self.w.undo.click()
            self.wait()

    def test_every_change_of_one(self):
        w, one = self.w, self.keys[2]
        for name, act in {
            "a little higher": lambda: self.typed(w.height_edit, "520"),
            "much higher": lambda: self.typed(w.height_edit, "3000"),
            "smaller": lambda: self.typed(w.height_edit, "90"),
            "much wider": lambda: self.typed(w.total, "9000"),
            "cropped": lambda: w.set_crop((0, 0, 1, .5)),
            "batch": lambda: w.change_selected([one], width=5000, height=4000),
            "batch of three": lambda: w.change_selected(self.keys[1:4], width=2000, height=1500),
        }.items():
            with self.subTest(name):
                self.check(self.keys[1:4] if "three" in name else {one}, act)

    def test_a_moved_one_stays_under_the_mouse_when_it_grows(self):
        one = self.keys[2]
        self.w.canvas.scene.put([one])
        before = self.lies()
        self.typed(self.w.height_edit, "3000")
        self.assertEqual(self.lies(), before)

    def test_adding_and_removing(self):
        before = self.lies()
        paths = [self.png(f"New{n}") for n in range(5)]
        self.check((), lambda: self.w.add_files(paths), undo=False)
        self.assertEqual(len(self.w.canvas.scene.rects), 12)
        self.w.remove_artboards(list(self.w.profiles)[7:])
        self.wait()
        self.assertEqual(self.lies(), before)
        self.check((), lambda: self.w.remove_artboards(self.keys[1:3]))

    def test_everything_made_larger_is_laid_out_again(self):
        self.w.change_selected(self.keys, width=5000, height=4000)
        self.wait()
        self.assertTrue(self.apart())
        self.assertIn("Arranged them again", self.w.status.toolTip())

    def test_the_job_opens_as_it_was(self):
        self.typed(self.w.height_edit, "3000")
        self.wait()
        before = list(self.lies().values())
        path = self.root / "stay.artboard-job"
        save_job(path, list(self.w.profiles.values()))
        self.keys = self.queue(*load_job(path))
        self.assertEqual(list(self.lies().values()), before)

    def test_the_others_stay_on_screen_too_when_there_is_room(self):
        canvas, one = self.w.canvas, self.keys[2]
        canvas.zoom_by(0.2)
        before = canvas._corners()
        self.typed(self.w.height_edit, "1500")
        after = canvas._corners()
        self.assertGreater((after[one] - before[one]).manhattanLength(), 5)
        for key in set(self.keys) - {one}:
            self.assertLess((after[key] - before[key]).manhattanLength(), .01)
