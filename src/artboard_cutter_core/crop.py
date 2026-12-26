"""Show only part of the artwork, like a clipping mask. The source file and its vectors stay as they are.

A crop is (left, top, right, bottom) as shares of the visible page, from 0 to 1, measured from its
top left corner. None shows the whole page. Shares keep their meaning at every print size.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pymupdf as fitz

Crop = tuple[float, float, float, float]
WHOLE: Crop = (0.0, 0.0, 1.0, 1.0)
_NEAR = 1e-9
SAME = 3  # of 255. Less than any tint that prints


def check_crop(value) -> Crop | None:
    """A crop that can be used, or None for the whole page. Raises ValueError for anything else."""
    if value is None:
        return None
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)):
        raise ValueError("The crop needs four numbers.")
    left, top, right, bottom = (min(1.0, max(0.0, float(v))) if -_NEAR < v < 1 + _NEAR else math.nan for v in value)
    if not (left < right and top < bottom):  # also False for a side outside the page
        raise ValueError("The crop must keep a part of the artwork.")
    crop = left, top, right, bottom
    return None if all(abs(a - b) < _NEAR for a, b in zip(crop, WHOLE, strict=True)) else crop


def span(crop: Crop | None) -> tuple[float, float]:
    """The kept share of the width and of the height."""
    return (1.0, 1.0) if crop is None else (crop[2] - crop[0], crop[3] - crop[1])


def crop_rect(rect: fitz.Rect, crop: Crop | None) -> fitz.Rect:
    if crop is None:
        return fitz.Rect(rect)
    return fitz.Rect(rect.x0 + crop[0] * rect.width, rect.y0 + crop[1] * rect.height,
                     rect.x0 + crop[2] * rect.width, rect.y0 + crop[3] * rect.height)


def drop_hidden(data: bytes) -> bytes:
    """A PDF without what lies outside its first page, so that nobody can bring back what a crop left out.

    Vectors, inks, blending and pictures stay as they are. What shows only in part stays whole. When anything on
    the page would look different, less is taken away, and in the end nothing.
    """
    with fitz.open(stream=data, filetype="pdf") as doc:
        before = _looks(doc[0])
    for spare in (0, 20):  # a letter can reach out of the box that its font gives it
        with fitz.open(stream=data, filetype="pdf") as doc:
            page = doc[0]
            kept = _set_aside(doc)
            page.clip_to_rect(page.rect + (-spare, -spare, spare, spare))
            _put_back(doc, kept)
            made = doc.tobytes(garbage=4, deflate=True)
        with fitz.open(stream=made, filetype="pdf") as doc:
            if _alike(before, _looks(doc[0])):
                return made
    return data


# MuPDF takes a gradient that fills its clip for a picture, and drops it unless that would be on the page. So each gets a
# form of its own, which stays with its place and size, and while MuPDF clips there is only a mark in it.
_GRADIENT = re.compile(rb"/([^\s/<>\[\](){}%]+)\s+sh(?![^\s/<>\[\](){}%])")
_MARK = re.compile(rb"/(KeptGradient(\d+))\s+MP(?![^\s/<>\[\](){}%])")
_FORM = "<</Type/XObject/Subtype/Form/BBox[-1000000 -1000000 1000000 1000000]/Resources<<>>>>"


def _contents(doc):
    """The number of every stream that can draw on the first page."""
    page = doc[0].get_contents()
    return [xref for xref in range(1, doc.xref_length())
            if doc.xref_is_stream(xref) and (xref in page or doc.xref_get_key(xref, "Subtype")[1] == "/Form")]


def _add_resource(doc, owner, group, name, xref):
    path = []
    for key in ("Resources", group):  # each can be an object of its own, and PyMuPDF writes only into the one it is given
        kind, value = doc.xref_get_key(owner, "/".join((*path, key)))
        owner, path = (int(value.split()[0]), []) if kind == "xref" else (owner, [*path, key])
    doc.xref_set_key(owner, "/".join((*path, name)), f"{xref} 0 R")


def _set_aside(doc):
    """Put a form with a mark in place of every gradient. Returns the numbers of the gradients."""
    kept, page = [], doc[0]
    for xref in _contents(doc):
        def mark(found, owner=page.xref if xref in page.get_contents() else xref):
            kind, value = doc.xref_get_key(owner, "Resources/Shading/" + found[1].decode("latin-1"))
            if kind == "dict":
                doc.update_object(number := doc.get_new_xref(), value)
            elif kind == "xref":
                number = int(value.split()[0])
            else:
                return found[0]
            name = f"KeptGradient{len(kept)}"
            kept.append(number)
            doc.update_object(form := doc.get_new_xref(), _FORM)
            doc.update_stream(form, f"/{name} MP".encode(), new=True)
            _add_resource(doc, owner, "XObject", name, form)
            return f"/{name} Do".encode()

        before = doc.xref_stream(xref)
        if (after := _GRADIENT.sub(mark, before)) != before:
            doc.update_stream(xref, after)
    return kept


def _put_back(doc, kept):
    for xref in _contents(doc):
        before = doc.xref_stream(xref)
        for name, n in _MARK.findall(before):
            doc.xref_set_key(xref, "Resources", f"<</Shading<</{name.decode()} {kept[int(n)]} 0 R>>>>")
        if (after := _MARK.sub(rb"/\1 sh", before)) != before:
            doc.update_stream(xref, after)


def _looks(page):
    """The page on nothing, where white artwork shows as well, and in inks."""
    size = 1500 / max(page.rect.width, page.rect.height, 1)
    shown = [page.get_pixmap(matrix=fitz.Matrix(size, size), colorspace=space, alpha=alpha)
             for space, alpha in ((fitz.csRGB, True), (fitz.csCMYK, False))]
    return [np.frombuffer(one.samples, np.uint8).reshape(one.height, one.width, one.n) for one in shown]


def _alike(before, after):
    """Whether two pictures show the same. Spacing of letters is rounded when they are written again, so edges may differ by a hair."""
    return all(a.shape == b.shape and (np.array_equal(a, b) or _within(a, b) and _within(b, a)) for a, b in zip(before, after, strict=True))


def _within(one, other):
    """Whether every dot has a color that the other picture has there or right beside it, or one in between."""
    low = high = np.pad(other, ((1, 1), (1, 1), (0, 0)), "edge")
    for cut in (np.s_[:-2], np.s_[1:-1], np.s_[2:]), (np.s_[:, :-2], np.s_[:, 1:-1], np.s_[:, 2:]):
        low, high = np.minimum.reduce([low[c] for c in cut]), np.maximum.reduce([high[c] for c in cut])
    return bool(((one >= low - np.minimum(low, SAME)) & (one <= high + np.minimum(255 - high, SAME))).all())


def crop_pdf_page(doc, index: int, crop: Crop | None) -> None:
    """Narrow the CropBox of an open PDF. Only the copy in memory changes, and nothing on the page does."""
    if crop is None:
        return
    page = doc.load_page(index)
    kept = crop_rect(page.rect, crop)
    if min(kept.width, kept.height) < 1:
        raise ValueError("The cropped artwork must be at least one point (0.353 mm) wide and high in its file.")
    mupdf = fitz.mupdf
    obj = mupdf.pdf_page_from_fz_page(page.this).obj()

    def box(name):
        value = mupdf.pdf_dict_gets_inheritable(obj, name)
        return fitz.Rect(mupdf.pdf_to_rect(value)).normalize() if mupdf.pdf_is_array(value) else None

    media = box("MediaBox") or fitz.Rect(0, 0, 612, 792)
    visible = box("CropBox") or media
    visible = fitz.Rect(max(media.x0, visible.x0), max(media.y0, visible.y0),
                        min(media.x1, visible.x1), min(media.y1, visible.y1))
    if visible.is_empty:
        visible = media
    left, top, right, bottom = crop
    # Shares of the box before the page is turned: from its left side, and up from its bottom.
    x0, y0, x1, y1 = {
        0: (left, 1 - bottom, right, 1 - top),
        90: (top, left, bottom, right),
        180: (1 - right, top, 1 - left, bottom),
        270: (1 - bottom, 1 - right, 1 - top, 1 - left),
    }[page.rotation % 360]
    values = (visible.x0 + x0 * visible.width, visible.y0 + y0 * visible.height,
              visible.x0 + x1 * visible.width, visible.y0 + y1 * visible.height)
    doc.xref_set_key(page.xref, "CropBox", "[" + " ".join(f"{v:.8f}" for v in values) + "]")
