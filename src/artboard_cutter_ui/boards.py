"""Physical artboard placement and painting. Scene positions never enter a print job."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import accumulate

from PySide6.QtCore import QLineF, QPointF, QRectF, QSizeF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen

from src.artboard_cutter_core.batch import validate_profile
from src.artboard_cutter_core.cuts import build_layout
from src.artboard_cutter_core.layout import format_panel_label, parse_widths_list

from .cut_canvas import draw_sheets
from .glow import REACH
from .naming import short_name
from .workspace import Alignment


@dataclass
class BoardPress:
    """A canvas gesture stays provisional until the left button is released."""
    key: str | None
    part: str
    start: QPointF
    origins: dict[str, QPointF] = field(default_factory=dict)
    box: QRectF | None = None
    hits: frozenset[str] = frozenset()
    add: bool = False  # the box adds to the selection instead of replacing it
    alignment: Alignment | None = None
    outlines: dict[str, QRectF] = field(default_factory=dict)


@dataclass
class Board:
    width: float
    height: float
    bleed: float
    seams: tuple
    dimensions: str
    valid: bool = True
    sheets: tuple | None = None

    def cut_sheets(self, profile):
        if self.sheets is None:
            try:
                v = validate_profile(profile, preview=True)
                sheets, _, _ = build_layout(v.widths_mm, v.height_mm, v.bleed_mm, v.overlap_mm,
                                             v.overlap_mode, v.cuts)
                self.sheets = tuple(sheets)
            except (ValueError, OverflowError):
                # Invalid drafts can still be selected for correction.
                self.sheets = ()
        return self.sheets

    @classmethod
    def from_profile(cls, profile):
        try:
            widths = parse_widths_list(profile.panel_widths)
            w, h, b = sum(widths), float(profile.height_mm), profile.active_bleed_mm if profile.bleed_mm else 0.0
            if (not widths or min(widths) <= 0 or min(w, h) <= 0 or b < 0
                    or not math.isfinite(w + h + 2 * b)):
                raise ValueError
            return cls.create(widths, h, b)
        except (ValueError, OverflowError):
            # A draft or missing file still needs a selectable location.
            return cls(1, 1, 0, (), "Check size", False)

    @classmethod
    def create(cls, widths, height, bleed):
        width = sum(widths)
        dims = f"{format_panel_label(width)} × {format_panel_label(height)} mm"
        return cls(width + 2 * bleed, height + 2 * bleed, bleed,
                   tuple(accumulate(widths[:-1], initial=bleed))[1:], dims)


class BoardScene:
    """Queue order, a common mm scale and a single camera for the whole job."""

    def __init__(self):
        self.profiles = {}
        self.active = None
        self.boards = {}
        self.rects = {}
        self.levels = {}  # {artboard: "warning" or "severe"}
        self.exported = frozenset()  # artboards that didn't change since they were exported
        self.width = self.height = 1.
        self.gap = 0.
        self.revision = 0
        self.sizes = {}  # {artboard: its size when they were laid out}
        self.coming = set()  # artboards of files that are being added. They get one grid together
        self.loose = set()  # artboards that got their place here and not by hand
        self.away = {}  # {artboard that went elsewhere because it grew over another: (some other one, how far from that it was)}
        self.went = set()  # those that went elsewhere, or back, at the last change
        self.held = {}  # {artboard: its corner} since one was removed, those that undo can bring back included

    @property
    def multi(self):
        return len(self.boards) > 1

    def glow(self, key):
        """A warning comes first, also after an export."""
        return self.levels.get(key) or ("done" if key in self.exported else "regular")

    def sync(self, profiles, more=False):
        """Take in which artboards there are. more: others of the same files are still to come."""
        self.profiles = profiles
        if self.boards.keys() == profiles.keys():
            self.coming = self.coming if more else set()
            return
        self.coming |= profiles.keys() - self.boards.keys()
        self._hold(profiles)
        self.boards = {k: self.boards.get(k) or Board.from_profile(p) for k, p in profiles.items()}
        for key in self.coming & self.loose:
            if self.rects.pop(key, None) is not None:
                profiles[key].canvas_position = None
        self.arrange()
        if not more:
            self.coming = set()

    def _hold(self, profiles):
        """After a removal the others keep their places, and undo puts it back in its own."""
        spots = {k: r.topLeft() for k, r in self.rects.items()}
        by = next((spots[k] - self.held[k] for k in spots if k in self.held), QPointF())
        spots = {**{k: spot + by for k, spot in self.held.items()}, **spots}
        self.held = spots if profiles.keys() <= spots.keys() else {}

    def rearrange(self):
        """Put them in a fresh grid."""
        self.rects, self.held, self.away = {}, {}, {}
        self.arrange()

    def put(self, keys):
        """These were moved by hand, so they stay there also when they grow."""
        self.loose -= set(keys)
        self.away = {}

    def update_active(self, opts, panels):
        if self.active not in self.boards:
            return
        old = self.boards[self.active]
        new = Board.create(opts.widths_mm, opts.height_mm, opts.bleed_mm)
        if opts.cuts:
            new.sheets = tuple(panels)
        self.boards[self.active] = new
        if (old.width, old.height, old.valid) != (new.width, new.height, new.valid):
            self.arrange()

    def update_boards(self, keys):
        """Measure several artboards again after their size changed."""
        self.boards.update({k: Board.from_profile(self.profiles[k]) for k in keys if k in self.boards})
        self.arrange()

    def arrange(self):
        """Lay out what has no place yet. Everything else stays where it is."""
        self.revision += 1
        was, self.rects, self.went = self.rects, {}, set()
        before, self.sizes = self.sizes, {k: (b.width, b.height) for k, b in self.boards.items() if b.valid}
        if not self.multi:
            return
        valid = self.sizes.values()
        avg_w = sum(w for w, _ in valid) / len(valid) if valid else 1.
        avg_h = sum(h for _, h in valid) / len(valid) if valid else 1.
        sizes = {k: self.sizes.get(k) or ((was[k].width(), was[k].height()) if k in was else (avg_w, avg_h)) for k in self.boards}
        gap_x, self.gap = avg_w * .095, avg_h * (.24 if len(sizes) <= 9 else .48)
        spots = {k: QPointF(*p.canvas_position) for k, p in self.profiles.items() if k in sizes and p.canvas_position is not None}
        moved = bool(spots)
        spots = {**self.held, **({} if moved else {k: r.topLeft() for k, r in was.items()}), **spots}
        spots = {k: spot for k, spot in spots.items() if k in sizes}
        self.rects = {k: QRectF(spot, QSizeF(*sizes[k])) for k, spot in spots.items()}
        new = {k: size for k, size in sizes.items() if k not in spots}
        grown = [k for k in was if k in spots and k in self.sizes and before.get(k) != self.sizes[k]]
        self.loose = {k for k in self.loose if k in spots} | new.keys()
        for key in grown:
            self._give_way(key, was, gap_x)
        self._add(new, gap_x)
        self.rects = {k: self.rects[k] for k in sizes}
        if moved or spots and (new or grown):
            self.recenter()
            return
        bounds = self.bounds()
        self.width, self.height = bounds.width(), bounds.height()
        for rect in self.rects.values():
            rect.translate(-bounds.center())

    def _give_way(self, key, was, gap):
        """An artboard that grew over another one goes to the nearest free place, and back when there is room again."""
        others = {k: r for k, r in self.rects.items() if k != key}
        free = lambda rect: not any(rect.intersects(r) for r in others.values())
        rect = self.rects[key]
        beside, offset = self.away.get(key, (None, None))
        if beside in others and free(back := QRectF(others[beside].topLeft() + offset, rect.size())):
            self.rects[key] = back
            self.went.add(key)
            del self.away[key]
            return
        if key not in self.loose or all(was[k].intersects(was[key]) for k, r in others.items() if k in was and r.intersects(rect)):
            return
        w, h, high = rect.width(), rect.height(), self.gap
        xs = {rect.x(), *(r.left() - gap - w for r in others.values()), *(r.right() + gap for r in others.values())}
        ys = {rect.y(), *(r.top() - high - h for r in others.values()), *(r.bottom() + high for r in others.values())}
        spots = sorted((QRectF(x, y, w, h) for x in xs for y in ys), key=lambda r: math.hypot(r.x() - rect.x(), r.y() - rect.y()))
        roomy = lambda r: not any(r.intersects(o.adjusted(-gap * .9, -high * .9, gap * .9, high * .9)) for o in others.values())
        self.rects[key] = next(filter(roomy, spots))
        self.went.add(key)
        if key not in self.away:
            name = next(iter(others))
            self.away[key] = name, rect.topLeft() - others[name].topLeft()

    def _add(self, sizes, gap_x):
        """Put artboards in a grid, beside or below those that are there."""
        if not sizes:
            return
        n, there = len(sizes), self.bounds()
        avg_w, avg_h = (sum(size[side] for size in sizes.values()) / n for side in (0, 1))
        # Choose the row length that uses a landscape workspace best. Keeping
        # positions in mm means a window resize never reorders the boards.
        ideal = round(math.sqrt(n * 1.8 * (avg_h + self.gap) / (avg_w + gap_x)))
        best, items = math.inf, [(k, *size) for k, size in sizes.items()]
        for cols in sorted({1, n, *(max(1, min(n, ideal + i)) for i in range(-2, 3))}):
            rows = [items[i:i + cols] for i in range(0, n, cols)]
            widths = [sum(w for _, w, _ in row) + gap_x * (len(row)-1) for row in rows]
            heights = [max(h for _, _, h in row) for row in rows]
            w, h = max(widths), sum(heights) + self.gap * (len(rows)-1)
            ways = [(0., 0., w, h)]
            if self.rects:
                ways = [(there.right() + gap_x, there.top(), there.width() + gap_x + w, max(there.height(), h)),
                        (there.left(), there.bottom() + self.gap, max(there.width(), w), there.height() + self.gap + h)]
            for left, top, whole_w, whole_h in ways:
                if (score := max(whole_w / 1.8, whole_h)) < best:
                    best, layout = score, (rows, widths, heights, left, top, w)
        rows, widths, heights, left, y, wide = layout
        for row, width, height in zip(rows, widths, heights, strict=True):
            x = left + ((wide - width) / 2 if not there.width() else 0)
            for key, w, h in row:
                self.rects[key] = QRectF(x, y, w, h)
                x += w + gap_x
            y += height + self.gap

    def bounds(self):
        area = QRectF()
        for rect in self.rects.values():
            area = area.united(rect)
        return area

    def recenter(self):
        self.revision += 1
        bounds = self.bounds()
        self.width, self.height = bounds.width(), bounds.height()
        center = bounds.center()
        for key, rect in self.rects.items():
            rect.translate(-center)
            self.profiles[key].canvas_position = (rect.x(), rect.y())
        return center

    def rect(self, key, scale, center):
        r = self.rects[key]
        return QRectF(center.x() + r.x()*scale, center.y() + r.y()*scale,
                      r.width()*scale, r.height()*scale)

    def intersecting(self, canvas, area):
        """Test artwork bounds at the current zoom without loading any previews."""
        if not self.multi:
            if (self.active and canvas.options and not canvas.image.isNull()
                    and canvas.page_rect().intersects(area)):
                yield self.active
            return
        scale, center = canvas.scale, canvas._center() + canvas.pan
        world = QRectF((area.topLeft()-center)/scale, (area.bottomRight()-center)/scale)
        for key, rect in self.rects.items():
            if world.intersects(rect):
                yield key

    def visible(self, canvas, area=None):
        if not self.multi:
            return {}
        scale, center = canvas.scale, canvas._center() + canvas.pan
        viewport = (area or QRectF(canvas.rect())).adjusted(-REACH, -REACH, REACH, 30)
        visible = {key: self.rect(key, scale, center) for key in self.intersecting(canvas, viewport)}
        if self.active in visible:
            visible[self.active] = visible.pop(self.active)
        return visible

    def header(self, box, scale):
        if box.width() < 19 or self.gap * scale < 16:
            return QRectF()
        h = min(23., self.gap * scale - 2)
        return QRectF(box.x(), box.y() - h - 1, box.width(), h)

    def hit(self, canvas, pos):
        if not self.multi:
            if self.active and canvas.options and not canvas.image.isNull() and canvas.page_rect().contains(pos):
                return self.active, "art"
        else:
            scale = canvas.scale
            # Keep the same label padding and stacking order as the painter.
            visible = self.visible(canvas, QRectF(pos.x() - 1, pos.y() - 1, 2, 2))
            for key, rect in reversed(visible.items()):
                if rect.contains(pos):
                    return key, "art"
                header = self.header(rect, scale)
                if header.contains(pos):
                    return key, "name"
        return None

    def names(self):
        return tuple(p.file_name for p in self.profiles.values())

    @staticmethod
    def _label_font(canvas, painter):
        font = QFont(canvas.font())
        font.setPixelSize(12)
        painter.setFont(font)
        return painter.fontMetrics()

    def draw_labels(self, canvas, painter, visible, dirty):
        metrics, scale, highlighted = self._label_font(canvas, painter), canvas.scale, canvas.highlighted_boards
        names = self.names()
        for key, box in visible.items():
            header = self.header(box, scale)
            if not header.isEmpty() and dirty.intersects(header.toAlignedRect()):
                self._label(painter, metrics, header, self.profiles[key], self.boards[key], key in highlighted, names)

    def draw(self, canvas, painter, visible, *, moving=False, dirty=None, everything=True):
        """dirty is the only part of the canvas that is painted, if not all of it. Glows and labels are only drawn with everything."""
        cache = canvas.cache
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, not moving)
        metrics, names = self._label_font(canvas, painter), self.names()
        scale = canvas.scale
        highlighted = canvas.kept_boards if moving else canvas.highlighted_boards
        if dirty is not None:
            visible = {key: box for key, box in visible.items()
                       if dirty.intersects(box.adjusted(-REACH, -30, REACH, REACH).toAlignedRect())}
        touched = lambda box: dirty is None or dirty.intersects(box.toAlignedRect())
        first, allowed = canvas.effects.chosen(), canvas.effects.allowed
        for key, box in sorted(visible.items(), key=lambda item: item[0] in self.levels) if everything else ():  # warnings over the others
            canvas.effects.draw(painter, key, box, self.glow(key), key in first, key in highlighted, allowed)
        for key, box in visible.items():
            b, profile = self.boards[key], self.profiles[key]
            current = key == self.active
            selected = key in highlighted
            header = self.header(box, scale)
            if box.width() >= 56 and box.height() >= 30:
                painter.fillRect(box.adjusted(1, 3, 2, 4), QColor(0, 0, 0, 48))
                painter.fillRect(box.adjusted(0, 1, 1, 2), QColor(0, 0, 0, 67))
            if everything and not header.isEmpty() and touched(header):
                self._label(painter, metrics, header, profile, b, selected, names)
            if selected:
                painter.setPen(QPen(QColor("#80cdff"), 2))
                painter.drawRect(box.adjusted(-2, -2, 2, 2))
            elif key == canvas.hovered_board and not moving:
                painter.setPen(QPen(QColor("#95b7d0"), 1))
                painter.drawRect(box.adjusted(-1, -1, 1, 1))
            if current and canvas.options and not canvas.image.isNull():
                continue
            if not touched(box):
                continue
            thumb = cache.thumbnail(key)
            if not moving and max(box.width(), box.height()) > cache.edge:
                thumb = cache.details[key][0] if key in cache.details else cache.refined.get(key) or thumb
            if thumb is None:
                painter.fillRect(box, QColor("#3c3c3c"))
                if box.width() > 66 and box.height() > 20:
                    painter.setPen(QColor("#ededed"))
                    painter.drawText(box, Qt.AlignmentFlag.AlignCenter,
                                     "Unavailable" if key in cache.failed else "Loading…")
                continue
            painter.drawImage(box, thumb)
            if not b.valid or min(box.width(), box.height()) < 16:
                continue
            if profile.cuts:
                sheets = b.cut_sheets(profile)
                if sheets:
                    draw_sheets(painter, box, scale, sheets, canvas.guides)
            elif canvas.guides:
                painter.setPen(QPen(QColor(225, 245, 255, 195), 1))
                last = -math.inf
                for seam in b.seams:
                    x = box.x() + seam * scale
                    if x-last >= 3:
                        painter.drawLine(QLineF(x, box.top(), x, box.bottom()))
                        last = x
        painter.restore()

    @staticmethod
    def _label(p, metrics, rect, profile, board, selected, names):
        p.setPen(QColor("#8bdaff" if selected else "#ededed"))
        text = rect.adjusted(0, 0, -1, 0)
        name = profile.file_name
        if text.width() > metrics.horizontalAdvance(name + board.dimensions) + 24:
            p.drawText(text, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, board.dimensions)
        p.drawText(text, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   short_name(name, names, metrics, text.width()))
