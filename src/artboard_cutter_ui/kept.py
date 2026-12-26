"""Screen pictures of slow artwork, kept on disk so that a file is only slow the first time.

Only what the screen shows comes from here. Exports, print sizes and white edges always read the client's own file.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import struct
import threading
from io import BytesIO
from pathlib import Path

import pymupdf
from PIL import Image

from src.artboard_cutter_core.artwork_colors import ArtworkColors
from src.artboard_cutter_core.picture_quality import Picture
from src.artboard_cutter_core.settings import default_app_data_dir
from src.artboard_cutter_core.source_state import SourcePage

VERSION = 2  # goes up when previews are drawn differently
SLOW = 0.5  # seconds. Anything quicker is simply drawn again
KEEP_BYTES = 512 * 1024 * 1024
EDGE = 1600  # the longest side that is kept. Smaller pictures are made from it
log = logging.getLogger("artboard_cutter.gui")


def _folder() -> Path:
    return default_app_data_dir() / "Previews"


def _place(path: Path, stamp: str, page: int, crop) -> Path:
    # The stamp changes with every save of the artwork, so an old picture is never shown for a new file.
    text = json.dumps([VERSION, pymupdf.VersionBind, str(path), stamp, page, crop])
    return _folder() / f"{hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest()[:32]}.preview"


def find(path: Path, stamp: str, page: int, crop):
    """(picture, facts about the page) that were kept for the file as it is now, or None."""
    place = _place(path, stamp, page, crop)
    try:
        data = place.read_bytes()
        size, = struct.unpack(">I", data[:4])
        facts = json.loads(data[4:4 + size])
        with Image.open(BytesIO(data[4 + size:]), formats=("PNG",)) as image:
            image.load()
        colors = facts["colors"] and ArtworkColors(*map(tuple, facts["colors"]))
        pictures = tuple(Picture(*map(tuple, row)) for row in facts["pictures"])
        info = SourcePage(stamp, *facts["page"], colors, pictures, facts["white"])
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, KeyError, struct.error, SyntaxError):
        log.warning("A kept preview could not be read. It is drawn again.", exc_info=True)
        return None
    try:
        os.utime(place)  # used lately
    except OSError:
        pass
    return image, info


def keep(path: Path, stamp: str, page: int, crop, image: Image.Image, info: SourcePage) -> None:
    colors = info.colors and (info.colors.modes, info.colors.spots)
    facts = json.dumps({
        "page": (info.width_mm, info.height_mm, info.page_count), "colors": colors, "white": info.white,
        "pictures": [(p.pixels, p.across, p.down, p.box) for p in info.pictures],
    }).encode()
    out = BytesIO()
    image.save(out, "PNG", compress_level=1)  # exact, so that it looks like a preview that was just drawn
    place = _place(path, stamp, page, crop)
    making = place.with_suffix(f".{os.getpid()}-{threading.get_ident()}.part")
    try:
        place.parent.mkdir(parents=True, exist_ok=True)
        making.write_bytes(struct.pack(">I", len(facts)) + facts + out.getvalue())
        os.replace(making, place)
        _clear_old(place.parent)
    except OSError:
        log.warning("A preview could not be kept. It is drawn again next time.", exc_info=True)
        making.unlink(missing_ok=True)


def _clear_old(folder: Path) -> None:
    """Keep the pictures that were used last, up to a total size."""
    rows = sorted(((s.st_mtime, s.st_size, p) for p in folder.glob("*.preview") for s in [p.stat()]),
                  key=lambda row: row[0], reverse=True)
    total = 0
    for _when, size, path in rows:
        total += size
        if total > KEEP_BYTES:
            path.unlink(missing_ok=True)
