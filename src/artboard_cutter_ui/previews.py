"""Memory-bounded preview images. Only the GUI thread owns the cache and scheduling."""

import json
from collections import OrderedDict
from math import isqrt
from pathlib import Path
from threading import Event

import pymupdf
from PySide6.QtCore import QBuffer, QIODevice, Qt, QTimer
from PySide6.QtGui import QImage
from src.artboard_cutter_core.picture_quality import Picture

from .backend import kept_document, load_document
from .canvas import preview_image
from .render_process import large_source


def _packed(image, pictures, white):
    room = QBuffer()
    room.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(room, "PNG")
    facts = json.dumps([[(p.pixels, p.across, p.down, p.box) for p in pictures], white]).encode()
    return facts + b"\n" + room.data().data()


def _unpacked(data):
    """(image, pictures, whether it is white artwork) as they were kept, or None."""
    facts, line, picture = (data or b"").partition(b"\n")
    try:
        rows, white = json.loads(facts)
        pictures = tuple(Picture(*map(tuple, row)) for row in rows)
    except (ValueError, TypeError):
        return None
    image = QImage.fromData(picture, "PNG") if line else QImage()
    if image.isNull():
        return None
    kind = QImage.Format.Format_ARGB32_Premultiplied if image.hasAlphaChannel() else QImage.Format.Format_RGB32
    return image.convertToFormat(kind), pictures, white


class PreviewCache:
    THUMB_BYTES = 64 * 1024**2
    DETAIL_BYTES = 128 * 1024**2

    def __init__(self, studio):
        self.studio = studio
        self.thumbs = {}
        self.details = OrderedDict()
        self.pictures = {}  # what is known about the pictures inside each artwork, see picture_quality.py
        self.white = set()  # artwork that is mostly white on an empty page
        self.refined = {}
        self.enlarge = ()
        self.detail_bytes = 0
        self.failed = set()
        # Boothworks keeps small pictures, so that not every computer has to read whole files over the network:
        # known(path, what) gives the bytes, named(path, what) the name for this version of the file, and
        # remembered(path, what, bytes, name) keeps them. They are called beside the window.
        self.known = self.named = self.remembered = None
        self.wanted = ()
        self.edge = 320
        self.pending = None
        self.timer = QTimer(studio, singleShot=True)
        self.timer.timeout.connect(self.start)
        self.refresh = QTimer(studio, singleShot=True, interval=45)
        self.refresh.timeout.connect(studio.canvas.update)
        self.idle = QTimer(studio, singleShot=True, interval=180)
        self.idle.timeout.connect(self.refine)

    def sync(self):
        live = self.studio.profiles.keys()
        self.enlarge = ()
        self.refined.clear()
        for key in self.thumbs.keys() - live:
            del self.thumbs[key]
        for key in self.pictures.keys() - live:
            del self.pictures[key]
        for key in self.details.keys() - live:
            self._remove_detail(key)
        self.failed.intersection_update(live)
        self.white.intersection_update(live)
        if self.pending and self.pending[0] not in live:
            self.cancel()
        # Budget a square image for each possible row, allowing for rounding
        # when the PDF rasterizer maps non-integral page bounds to pixels.
        # Include the backlog to avoid repeatedly resampling every existing
        # thumbnail as successive batches from a large drop arrive.
        count = max(1, len(live) + len(self.studio.pending))
        edge = max(1, min(320, isqrt(self.THUMB_BYTES // (4 * count)) - 2))
        if edge < self.edge:
            for key, image in self.thumbs.items():
                self.thumbs[key] = self._small(image, edge)
        self.edge = edge
        if len(live) < 2:
            self.wanted = ()
            self.cancel()

    @staticmethod
    def _small(image, edge):
        if max(image.width(), image.height()) <= edge:
            return image
        return image.scaled(edge, edge, Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation)

    def _remove_detail(self, key):
        if key in self.details:
            self.detail_bytes -= self.details.pop(key)[0].sizeInBytes()

    def lookup(self, key):
        if key in self.details:
            self.details.move_to_end(key)
            return self.details[key]
        return None

    def remember(self, key, image, page):
        self.refined.pop(key, None)
        self.failed.discard(key)
        self.thumbs[key] = self._small(image, self.edge)
        self.know(key, page.pictures, page.white)
        self._remove_detail(key)
        self.details[key] = image, page
        self.detail_bytes += image.sizeInBytes()
        while self.detail_bytes > self.DETAIL_BYTES:
            self._remove_detail(next(iter(self.details)))

    def know(self, key, pictures, white):
        self.pictures[key] = pictures
        (self.white.add if white else self.white.discard)(key)

    def invalidate(self, key):
        if self.pending and self.pending[0] == key:
            self.cancel()
        self._remove_detail(key)
        self.thumbs.pop(key, None)
        self.refined.pop(key, None)
        self.failed.discard(key)
        self.studio.canvas.background.clear()
        self.studio.canvas.group.clear()
        self.studio.canvas.update()

    def fail(self, key):
        self.invalidate(key)
        self.failed.add(key)
        self.studio.check_issues()

    def thumbnail(self, key):
        return self.thumbs.get(key)

    def request(self, visible):
        wanted = tuple(visible)
        if wanted != self.wanted:
            self.wanted = wanted
            if self.pending and self.pending[0] not in visible:
                self.cancel()
        if not self.pending and not self.timer.isActive() and any(
                k not in self.thumbs and k not in self.failed and k != self.studio.active for k in visible):
            self.timer.start(0)
        # Sharpen only a few large neighbors once the camera settles.
        if len(visible) <= 16 and not self.idle.isActive():
            self.idle.start()
        elif len(visible) > 16:
            self.idle.stop()
            self.enlarge = ()
            self.refined.clear()

    def refine(self):
        w, c = self.studio, self.studio.canvas
        if (not c.scene.multi or c.settle.isActive() or c.editing_gesture or c._pan_origin
                or w.pending or w.busy or w._closing or not c.isVisible()):
            return
        visible = c.scene.visible(c)
        candidates = [k for k, box in visible.items() if k != w.active and k not in self.details
                      and k in self.thumbs and max(box.width(), box.height()) > self.edge * 1.5]
        candidates.sort(key=lambda k: (visible[k].center()-c._center()).manhattanLength())
        self.enlarge = tuple(candidates[:3])
        for k in self.refined.keys() - set(self.enlarge):
            del self.refined[k]
        self.start()

    def cancel(self):
        self.timer.stop()
        self.idle.stop()
        self.enlarge = ()
        if self.pending:
            self.pending[1].set()

    def start(self):
        w = self.studio
        if (self.pending or w.busy or w._closing or w.current_preview or not w.canvas.isVisible()
                or not w.canvas.scene.multi):
            return
        key = next((k for k in self.wanted if k in w.profiles and k != w.active
                    and k not in self.thumbs and k not in self.failed), None)
        refining = key is None
        if refining:
            if w.pending or w.canvas.settle.isActive() or w.canvas.editing_gesture or w.canvas._pan_origin:
                return
            key = next((k for k in self.enlarge if k in self.wanted and k in w.profiles and k != w.active
                        and k not in self.refined and k in self.thumbs and k not in self.details), None)
            if key is None:
                return
        profile = w.profiles[key]
        path, index, edge, crop = Path(profile.file_path), profile.source_page_index, self.edge, profile.crop
        if refining:
            edge = 1024
        cancel = Event()
        self.pending = key, cancel

        def read():
            what = json.dumps(["artboard 2", pymupdf.VersionBind, index, edge, crop])
            if self.known and (found := _unpacked(self.known(path, what))):
                return found
            named = self.named(path, what) if self.named else None  # for the file as it is now, since it can change meanwhile
            image, pictures, white = draw()
            image = preview_image(image)
            if self.remembered and not cancel.is_set():
                self.remembered(path, what, _packed(image, pictures, white), named)
            return image, pictures, white

        def draw():
            if page := kept_document(path, index, max_pixels=edge, crop=crop):
                return page.image, page.pictures, page.white
            if large_source(path):
                return w.workers.renderer.call("thumbnail", path, index, edge, crop, cancelled=cancel.is_set)
            page = load_document(path, index, preview_only=True, max_pixels=edge, cancelled=cancel.is_set, crop=crop)
            return page.image, page.pictures, page.white

        def finished(result, error):
            image, pictures, white = result or (None, (), False)
            self.pending = None
            if not w._closing and not cancel.is_set() and w.profiles.get(key) is profile and key != w.active:
                if refining:
                    if key in self.enlarge:
                        self.refined[key] = None if error else image
                elif error:
                    self.fail(key)
                    w.log(f"[WARN] Thumbnail unavailable for {path}: {error}")
                else:
                    self.thumbs[key] = self._small(image, self.edge)
                    self.know(key, pictures, white)
                    w.check_issues()
                    w.selection_settings.refresh()
                if not self.refresh.isActive():
                    self.refresh.start()
            self.start()

        w.workers.start(read, finished)
