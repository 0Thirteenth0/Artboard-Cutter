"""Warnings about artboards: their glow on the canvas, the Warnings tab and the buttons that dismiss them."""

from __future__ import annotations

from dataclasses import fields
from functools import partial
from operator import attrgetter
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QFrame, QVBoxLayout

from src.artboard_cutter_core.issues import find_issues, level, live
from src.artboard_cutter_core.profiles import ArtworkProfile

from .controls import ARTWORK, label, row
from .glow import GLOWS

# Everything that a warning may depend on. Moving and selecting artboards doesn't check them again.
_state = attrgetter(*(f.name for f in fields(ArtworkProfile)
                      if f.name not in ("selected", "canvas_position", "dismissed")))


class IssueRow(QFrame):
    """One warning, with a button that dismisses it or helps with it."""

    def __init__(self, studio, issue, dismiss, find):
        super().__init__()
        dot = label("●")
        dot.setStyleSheet(f"color: {GLOWS['severe' if issue.severe else 'warning']};")
        self.title = label(issue.title, "name")
        self.title.setWordWrap(True)
        self.text = label("", "sub")
        self.text.setWordWrap(True)
        self.dismiss = None
        if not issue.fixed:
            self.dismiss = studio.button("Dismiss", "It doesn't matter here. The warning and its glow go away.",
                                         partial(dismiss, issue.code), kind="outline")
            self.dismiss.setAccessibleName(f"Dismiss: {issue.title}")
            self.dismiss.setFixedHeight(26)
        self.find = None
        if issue.code == "missing":
            self.find = studio.button("Find the file…", "Choose where it is now, or a newer one. Sizes and cuts stay.", find, kind="outline")
            self.find.setFixedHeight(26)
        top = row(dot, self.title, self.dismiss or self.find or label("Fix first", "sub"), spacing=6)
        top.layout().setStretch(1, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 4)
        layout.setSpacing(3)
        layout.addWidget(top)
        layout.addWidget(self.text)


class IssueList(QFrame):
    """The warnings of one artboard, or of several together. keys() says which."""

    def __init__(self, studio, keys):
        super().__init__()
        self.studio = studio
        self.keys = keys
        self.rows = {}
        self.heads = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.back = studio.button("Bring back", "Show the dismissed warnings again",
                                  lambda: studio.restore_warnings(keys()), kind="link")
        layout.addWidget(self.back, 0, Qt.AlignmentFlag.AlignLeft)

    def refresh(self):
        keys, found, dismissed = self.keys(), {}, 0  # found is {code: [(artboard, warning)]}
        for key in keys:
            p, issues = self.studio.profiles[key], self.studio.issues.get(key, ())
            counting = live(issues, p.dismissed)
            dismissed += len(issues) - len(counting)
            for issue in counting:
                found.setdefault(issue.code, []).append((p, issue))
        found = dict(sorted(found.items(), key=lambda item: not item[1][0][1].severe))
        heads = [(code, hits[0][1].title) for code, hits in found.items()]
        if heads != self.heads:  # else a button keeps its focus
            self.heads = heads
            for old in self.rows.values():
                self.layout().removeWidget(old)
                old.hide()
                old.deleteLater()
            self.rows = {code: IssueRow(self.studio, hits[0][1], self._dismiss, self._find) for code, hits in found.items()}
            for i, new in enumerate(self.rows.values()):
                self.layout().insertWidget(i, new)
        for code, hits in found.items():
            text = hits[0][1].text
            if len(keys) > 1:
                names = [p.file_name for p, _ in hits]
                more = f" and {len(names) - 4} more" if len(names) > 4 else ""
                text = f"{len(hits)} of {len(keys)} artboards: {', '.join(names[:4])}{more}"
            self.rows[code].text.setText(text)
        self.back.setText(f"Bring back {dismissed} dismissed")
        self.back.setVisible(bool(dismissed))

    @property
    def empty(self):
        return not self.rows and self.back.isHidden()

    def _find(self):
        self.studio.find_file(self.keys())

    def _dismiss(self, code):
        self.studio.dismiss_warning(self.keys(), code)


class IssueActions:
    def setup_issues(self):
        self.issues = {}  # {artboard: its warnings}, dismissed ones too
        self._checked_states = {}

    def live_issues(self):
        """Of the open artboard, without the dismissed ones."""
        return live(self.issues.get(self.active, ()), self.profile.dismissed) if self.profile else []

    def check_issues(self):
        """Look again at the artboards that changed, and show the result everywhere."""
        if self._closing or not hasattr(self, "issues"):
            return
        cache, levels = self.canvas.cache, {}
        for gone in self._checked_states.keys() - self.profiles.keys():
            del self._checked_states[gone], self.issues[gone]
        for key, p in self.profiles.items():
            pictures, white, unreadable = cache.pictures.get(key, ()), key in cache.white, key in cache.failed
            problem = "Enter a positive total width." if key in self.invalid_totals else ""
            state = _state(p), pictures, white, unreadable, problem
            if self._checked_states.get(key) != state:
                self._checked_states[key] = state
                self.issues[key] = (*find_issues(p, pictures, white=white, unreadable=unreadable, problem=problem), *self.more_issues(p))
            if found := level(self.issues[key], p.dismissed):
                levels[key] = found
        scene = self.canvas.scene
        exported = frozenset(key for key, p in self.profiles.items() if p.output_status == "Done")
        if (levels, exported) != (scene.levels, scene.exported):
            scene.levels, scene.exported = levels, exported
            scene.revision += 1
            self.canvas.update()
        if self.active in self.profiles:
            self.issue_list.refresh()
            self.no_issues.setVisible(not self.issue_list.rows)
            count = len(self.live_issues())
            tab = self.page_tabs.button(3)
            tab.setText(f"Warnings {count}" if count else "Warnings")
            style = f"color: {GLOWS[levels[self.active]]};" if count else ""
            if tab.styleSheet() != style:
                tab.setStyleSheet(style)

    def more_issues(self, profile):
        """What only the program around this one knows."""
        return ()

    def find_file(self, keys):
        """Ask where the first missing file of these artboards is now."""
        missing = next((p for p in map(self.profiles.get, keys) if p and p.validation_state == "missing"), None)
        if self.busy or missing is None:
            return
        old = Path(missing.file_path)
        near = next((folder for folder in (old.parent, self.artwork_folder) if folder and Path(folder).is_dir()), Path.home())
        name, _ = QFileDialog.getOpenFileName(self, f"Find {old.name}", str(near), ARTWORK)
        if name and not self.busy:
            self.use_file(old, Path(name).absolute())

    def use_file(self, old, new):
        """The artboards of a missing file show this one from now on, at the sizes and with the cuts they have."""
        if new != old and new in self.tree.groups:
            self._status(f"{new.name} is in this job already.", True, temporary=True)
            return
        rows = [key for key, p in self.profiles.items() if Path(p.file_path) == old]
        for key in rows:
            p = self.profiles[key]
            p.file_path = str(new)
            p.mark_edited()
            self.canvas.cache.invalidate(key)
        self.tree.rebuild(list(self.profiles.items()))
        self._title()
        self.schedule_recovery()
        self._refresh()
        if self.active in rows:
            self.preview(self.active)
        self.canvas.update()

    def dismiss_warning(self, keys, code):
        if self.busy:
            return
        for key in keys:
            p = self.profiles[key]
            if any(issue.code == code for issue in live(self.issues.get(key, ()), p.dismissed)):
                p.dismissed = (*p.dismissed, code)
        self._warnings_changed()

    def restore_warnings(self, keys):
        """Count the dismissed ones again."""
        if self.busy:
            return
        for key in keys:
            for issue in self.issues.get(key, ()):
                self.profiles[key].warn_again(issue.code)
        self._warnings_changed()

    def _warnings_changed(self):
        self.schedule_recovery()
        self._refresh(keep_message=True)
