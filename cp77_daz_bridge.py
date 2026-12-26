"""CP77 DAZ Bridge: bring DAZ Studio clothing to Cyberpunk 2077.

Made by ryourbee (https://instagram.com/rayandiakhmad).

Install: Edit > Preferences > Add-ons > Install from Disk, then pick this file.
Panel:   3D Viewport > press N > "CP77 DAZ" tab.

Setup      Pick the .glb files of V's body. The add-on writes morph sliders for Genesis
           and a "CP77 Send" script for DAZ Studio.
Clothes    Dress Genesis in DAZ Studio and run that script. Blender opens with the
           clothing already fitted and weighted to V's body.
Fit        Edit the shape, paint weights, test poses, add cloth bones.
Mod        Weights, GarmentSupport and textures are finished and saved with the .glb,
           or built as a complete mod and installed, without opening WolvenKit.

Original DAZ files are never changed. To remove a morph, delete its .dsf file.
"""

bl_info = {
    "name": "CP77 DAZ Bridge",
    "author": "ryourbee",
    "version": (8, 0, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar > CP77 DAZ",
    "description": "Fit DAZ Studio clothing to Cyberpunk 2077 bodies",
    "doc_url": "https://github.com/idnayar/cp77_daz_bridge",
    "category": "Import-Export",
}

import ast
import base64
import contextlib
import copy
import datetime
import functools
import difflib
import gzip
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import traceback
import urllib.error
import urllib.request
import zipfile
import zlib
from pathlib import Path
from urllib.parse import quote, unquote
from xml.sax.saxutils import escape, unescape

import bmesh
import bpy
import bpy.utils.previews
import numpy as np
from bpy.props import (
    BoolProperty, CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty,
    PointerProperty, StringProperty,
)
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

WELD = 1e-5  # metres; vertices this close count as one (UV seams)
GS_KEY = "GarmentSupport"
MAX_VERTICES = 65535  # per submesh
MAX_BUFFER = 1_400_000  # bytes; WolvenKit 9.1.1 may write larger meshes incorrectly
MAX_INFLUENCES = 8  # WolvenKit's limit per vertex
VENDOR = "CP77 Bridge"
AUTHOR, AUTHOR_URL = "ryourbee", "https://instagram.com/rayandiakhmad"
SEND = "_Send"  # suffix of the hidden morph used by the send script
REPORT = "CP77 Report"

# Settings used while converting. Everything in this table is remembered between sessions.
DEFAULTS = {
    "budget": 16000, "split": True, "push": True, "hug": True, "double": True, "gap": 0.001, "hollows": 1.0, "auto_fit": False, "loosen_by": 0.002, "weights": "AUTO",
    "weight_smooth": 3, "support": True, "support_offset": 0.0005, "presses": True,
    "repair": True, "loosen": 0.003, "shape": "BLENDER", "textures": True, "texture_size": "2048",
    "all_bodies": False, "atelier": True, "daz_colors": True, "match_colors": True, "fancy_colors": True,
    "live": False, "gpu": True, "engine": True, "hot": True, "cli_threads": True, "kind": "TIGHT", "preset": "",
}
# Folders and names. Remembered too, and never touched by "Reset settings".
PLACES = ("library", "figure", "figure_file", "label", "code", "output", "cli", "game", "head",
          "repo", "auto_check", "mod_name", "line_name", "author", "appearance", "projects", "item_files",
          "store_name", "store_icon", "store_mode", "store_link", "jade_folder", "prefix", "version", "logo_url",
          "poster_url", "nexus_extra", "credits")
PREFIX = "ryb VP"  # shown in the game; file names and IDs use ryb_VP
HOME = Path.home()


# ---------------------------------------------------------------- geometry

def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def vertex_normals(co, tris):
    """Vertex normals, weighted by triangle area."""
    a, b, c = co[tris[:, 0]], co[tris[:, 1]], co[tris[:, 2]]
    face = np.cross(b - a, c - a)
    out = np.zeros_like(co)
    for i in range(3):
        np.add.at(out, tris[:, i], face)
    return unit(out)


# ------------------------------------------------------------ how long things take
PHASE_TIME = {}  # phase -> seconds of the current import or export
_PHASES = []  # stack: (name, started, time of inner phases)


def phase(name):
    """Count the time of a function under a phase; inner phases count for themselves."""
    def wrap(function):
        @functools.wraps(function)
        def timed(*args, **kwargs):
            if threading.current_thread() is not threading.main_thread():
                return function(*args, **kwargs)  # threads overlap the main work: not counted twice
            _PHASES.append([name, time.monotonic(), 0.0])
            try:
                return function(*args, **kwargs)
            finally:
                own, started, inner = _PHASES.pop()
                spent = time.monotonic() - started
                PHASE_TIME[own] = PHASE_TIME.get(own, 0) + spent - inner
                if _PHASES:
                    _PHASES[-1][2] += spent
        return timed
    return wrap


def timing_start():
    PHASE_TIME.clear()
    return time.monotonic()


def duration(seconds):
    seconds = int(round(seconds))
    return f"{seconds // 60} min {seconds % 60:02d} s" if seconds >= 60 else f"{seconds} s"


def timing_log():
    try:
        return json.loads((config_folder() / "timings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def timing_save(kind, started, garments, items, extra=0.0):
    """Add this run to the log next to the settings. Returns report lines with the averages.

    'extra': seconds before Blender started counting, such as DAZ Studio writing the clothing.
    """
    spent = time.monotonic() - started + extra
    record = {"kind": kind, "when": datetime.datetime.now().isoformat(timespec="seconds"),
              "seconds": round(spent, 1), "garments": garments, "items": items,
              "gpu": GPU["name"] if GPU["device"] == "GPU" else "",
              "phases": {k: round(v, 1) for k, v in sorted(PHASE_TIME.items(), key=lambda e: -e[1]) if v >= 0.1}}
    rest = spent - extra - sum(v for k, v in PHASE_TIME.items() if k not in {"DAZ Studio", "Blender start"})
    if rest >= 1:
        record["phases"]["other"] = round(rest, 1)
    log = [*timing_log(), record][-200:]
    try:
        (config_folder() / "timings.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    except OSError:
        pass
    lines = ["", f"Time: {duration(spent)} for {garments} garments" + (f", {items} items" if items else "")]
    if record["phases"]:
        lines.append("  " + ", ".join(f"{k} {duration(v)}" for k, v in record["phases"].items()))
    lines.append(f"  rendered on {record['gpu'] or 'the processor'}")
    summary = timing_summary(kind, log)
    if summary:
        lines.append("  " + summary)
    return lines


def timing_summary(kind, log=None):
    """'average of 5 exports: 1 min 10 s, 25 s per garment' or ''."""
    runs = [r for r in (log if log is not None else timing_log()) if r.get("kind") == kind]
    if not runs:
        return ""
    total = sum(r["seconds"] for r in runs) / len(runs)
    per = sum(r["seconds"] for r in runs) / max(1, sum(r.get("garments", 0) for r in runs))
    return f"average of {len(runs)} {kind}s: {duration(total)}, {duration(per)} per garment"


def weld(co):
    """Merge vertices at the same position. Returns (representatives, map back)."""
    key = np.round(co / WELD).astype(np.int64)
    if not len(key):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    key -= key.min(0)
    span = key.max(0) + 1
    if np.prod(span.astype(float)) < 2 ** 62:  # one number per position: much faster than rows
        flat = (key[:, 0] * span[1] + key[:, 1]) * span[2] + key[:, 2]
        _, first, inverse = np.unique(flat, return_index=True, return_inverse=True)
    else:
        _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return first, inverse.reshape(-1)


def unique_edges(tris):
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.sort(e, axis=1)
    e = e[e[:, 0] != e[:, 1]]
    if not len(e):
        return e
    n = np.int64(e.max()) + 1
    flat = np.unique(e[:, 0].astype(np.int64) * n + e[:, 1])
    return np.stack([flat // n, flat % n], axis=1).astype(e.dtype)


def smooth(values, edges, rounds, strength=0.5):
    """Smooth per-vertex data along the edges."""
    if not len(edges) or rounds <= 0:
        return values
    values = np.array(values, dtype=float, copy=True)
    if values.ndim == 2 and values.shape[1] > 4:  # weights: only the columns that hold something
        busy = np.flatnonzero(np.abs(values).max(0) > 0)
        if len(busy) < values.shape[1]:
            values[:, busy] = smooth(values[:, busy], edges, rounds, strength)
            return values
    i = np.concatenate([edges[:, 0], edges[:, 1]])
    j = np.concatenate([edges[:, 1], edges[:, 0]])
    lib = engine()
    if lib and values.ndim == 2 and len(values):
        start, after = neighbour_rows(len(values), i, j)
        values = np.ascontiguousarray(values, dtype=np.float64)
        lib.cp77_smooth(len(values), values.shape[1], start.ctypes.data, after.ctypes.data,
                        values.ctypes.data, int(rounds), float(strength))
        return values
    if values.ndim == 2 and values.shape[1] > 6:
        order = np.argsort(i, kind="stable")
        i, j = i[order], j[order]
        rows, starts, degree = np.unique(i, return_index=True, return_counts=True)
        share = strength / degree[:, None]
        for _ in range(rounds):
            values[rows] = values[rows] * (1 - strength) + np.add.reduceat(values[j], starts, axis=0) * share
        return values
    n = len(values)
    degree = np.bincount(i, minlength=n).astype(float)
    linked = degree > 0
    for _ in range(rounds):
        mean = np.stack(
            [np.bincount(i, values[j, k], minlength=n) for k in range(values.shape[1])],
            axis=1,
        )
        mean[linked] /= degree[linked, None]
        values[linked] += strength * (mean[linked] - values[linked])
    return values


# ------------------------------------------------------------ fast engine
# Closest points on the skin are what fitting asks most. This small compiled engine (C source in
# the repository, engine/cp77_engine.c) answers them on every processor core. Without it,
# Blender's own BVH tree answers, one point at a time.
ENGINE_FILES = {
    "nt": """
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
1l+clisT89/2bUvtseHnPhad+J8er/+4vIyyhm9p5vnK/i+M91ZBQU55AQ1l4adnNT03721Z2Ddzjz5ZtMFbtb41/l8qa1n02q6J
W8V/5TLvXy35W6JvPlPOJQx/+PlX97v88UGVbI3TmQaj1T0Tvli4Y/jiii3/eHw//a5f7+tucX7DG11uVrv5935PFwXXdXfPMPWf
S9CcmfWaXpjezrX3gbq978uMLZ/CrWZF7hEZAQ3HhpfIGn+X0+3XXW7n5jWl/x/Ksto3HziGvwx7ny/Wb96y1eJ9Wg2zfR9hve9R
WdW3820Zf7vOfSTCer8uoAi77WLi9mSnWxHID432GczwX3dJSeuftqaY+ACfa4qvWqsMsm8CpjC+yTh1f7+irccSUy918F4x74Sp
X9KeGVl5wX367sTYv4mRVngyRolP/6FsefQR2S8BGRF1hxxKrHV1I7Y7xaZfd8gt+JF/azy+nP+y3Z9b/Qr+WGJzuod/9fsfVnvi
dsL7CLkm6sX7ha/iB43VtY9wp+vV83W2/DUds705jcCnRdm+4T9sT+Ir6hfllUQzBbD5z+b7VJPb8JsamYS131+FKYXKPJV4gd5T
l/JjDHvffjjO6R27zdhLeRQ8pw/xgvFgQ692uLj6W/Nr8Tb972jTPxWJeybO2LtvTVWfrqnN1KVqP7/EGxuz3h+y2G9g0q5Wdh0P
+y0/My1r48WZU2vFjXiaZrwnazXO7qOpusfzF8wsr+PS74Hsk/f3biptWMM97OsFVavHPpa5Rb/jfCrt09A7O58c7tC7XHbt9Z9e
n9/rp/LXBs6N33+2Uua/+U+nGSWr7o7oWH79SdFT2e0a1vTrFfJClKjRajVezq/TWX9H8bvuOMzzo32F3BA+ZrW9JjtIBg5lsd9h
/3+9w+GyM/Z7xJnlxpP4Xe735HTHZv206Od/6XuaxkHvPcizhfomrj2V2L3+kO4/f7Sng58lHf4n3xv9rdh8z3gbfp2+t2X/lida
rw/rE88vDA/pf3uUX5uxqZMGLVvv98QwjOEWCZ9wHOR3l8imXaCJiMfIBm/o6fFebEMRb5J17BMttcRn+jW9/L4l/jTCBp+R/D08
yjz7npffbOQztl9ukSy/V7HwPVf5Z55YdPX1Vqt0Qv2awT6dfnNTrdZVLX9d4Mvz6Lsnzn97Yff7Pe/2Sd95KnTaWyF+JTMyz8hP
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
""",
    "linux": """
eNrtfQt4VNW978xkAoOM2RNOaKOipj1jO7EICUTNVNQM2QN7ww6iBE00EmAAoYYkQgJoeckk4O6wA+3Fqqe29fTJOaenaqst9fqY
JOTB0yQKgqBEEZkhPEKEECAw9/dfa+/JZJrYfve733fv/T52vuy11+u/Xv/1f63/nr3Gq0yymM0m40ow3Wfqi5lMOXr44lOxadmm
4biPMt3EylpNg1+dw/qHJgcPqF5iTDw+LJzYP4ytx9qbrafHhTlD+4ex9YbgP7SYx0Or+odrLTzcbOlfz6LX69Hr9azqH7aY+4c2
vbpV/9+qw4sP00z9w/h6zXq5+NBp6h8acz/jWMW8/532puv1fqPPX3x42NQ/NNp7EPWGmP75y1jeh/T2BluHVEv/0BzTrkPHmcnT
ZtK6BK0MX/vyU/Q45acfOdTxRmPLzzzrF/9u7bqf5x20/v73Jj0/OQYfMh4ym37i+mxtsl7/m/i//anIL63Wg6fe/PWXJxd8a1iJ
03n964tX/erH9l5byeq5+177S97FuzbebBv+racipwYbbxP+RwwyD2kDpA83D1x+5iBwfj9I+puDpJsHaffsIOX/OEj6k4Okbxgk
ffwg4xo9SH8WDALnmUHSJ+H/2wOkb2Llk0yvZfH4dXr6zWae3inz+OuJPHxZLx/Uy9+sI3ednt7+fZ0e6XCSdTjTJ/P4T3V8PWi0
ew+PV+nle/T0V+7T95eOuMf09JwJ+r7S4ew20nU4+nYxWYx2dbrYpW9Il57+2gM8/pJBx4qLn1hcVlq8tGLOkoriYlOxnJ9XPG/+
kvlPLFpaMX9Jfl5uSVnp/Pw5c0vm87yBc4p9K+YUL1hUOqdk0TMUBTjfk8W+hU8WL5izqMS09KklFabyioVL5s+ZV+zDvWJ+NPqD
skWlpqVPL/WVlS4w+crvvrt42fwlSxeVlfLI3MpFJfNMvjklJWU+02IeFBcvnr/YV/40NcBLLVgyfz5/Kp0/Z8n8pRV68hzfotIn
+PPSxWVlFQtNvKaevaikhD89WVpqempp2RK93tJy6hp/Lp+zaMlS/rhkfsmcFbz1pfMrWOsli+YuHrO0bMxd9OTjT5MVeWJu8bgx
48bcGX0enxV9zOx7HD+m7zmLcRMz/hPwb8VTIsIh+vNQ9mQe8I/vX7Mpx9xHPypvXASOOtSUbzb2d6JpirmPzr7x458OIQo3W0/b
wuKJpif1eMUNVN9qWqbHUxYtup6o4zo9zuFbovAN+mzwjXJ9M3bGpWfo6bPX9k834s1reDhE563G1RKTPjQm/UBM+vUx6e0x6Y7Y
ja+3MzSGd7B+xKQnxNLjmPRYOSY1Jj0xJj0tJj2W/7li0m0x6Rkx6cNi0rNj0q+Llbdi0ofHpEsx6faY9Okx6Ukx6QUx6YLp2nXt
unZdu65d167+11fCLZck/0mbFEisLQObqQ5WWCItkn+7rZ7lR+7cieTIbbtxF27NYeUXUkb480gksmAzixOjDbf1xYmxh+v64sRw
w3/qixOjDf+qL04MNvyTvjgx1vC6vjgxsfCSvjgx2PDcvjgx1vBDfXFiqOGJfXFipOFx0Xjkti9LoWkIt4p8/JHbuuPip+Pi8eU/
jYvvj4vvjYs3xsXfjYv/JS7+x7j47+Liv4jGJe3efy+lIPHfKHD3VIzEUp5ezJdyWKRduJVJAvV6iPJPsfJ3/oCC9KuS2inVnr5f
qu1JkMyNUuvVihQAeEcHYIu083aM+tT+2nvvKCUR8XszJf+9/0aaiaQeq7BLgXuTkB566WokEpqH2W5MTETc/Djq9qsfXo5MPe55
2DPTky9qcyMzZ3irvxBqvkSirF6U1PMedY9XrfNmdudqKd8R1eNetVNtqQ3dam5p7ZFeDIjVJs2aI5pbpBe7PILDWutx9wibfkzV
fS1S7ecWRSsaiYHmj7R6AsM1q8yKLvAIY621y24TbuWaWeA6jz9oltUPJH+dtX+h5Ucl30eSVvQ8AXm+NzBesy6LNmevXSCMbV6W
FhjnP2OWqPoJ69/nL29Hp1bfKrrPrPqe1x1aY/eqjV73OWFTOmbgscc9RZ7HPbPqPep46gQAqcPDdyHHo/Z2HNDXV+2U1UvqXsl3
SVFrJW26NU/dJaW3Sv6LduGFWjn9A9l/GU91Va1C1UpsRBlFZDciZYhIgetvUigYOUqhuXdcb+dhIoWSapPU6XZZtclq8ldCsmQT
tVF34yEn5SsPRenusVV3CzWkRsycIQd+kCYHHs3OCzyUo69fIP8dgudYIJwJaikPaVkjJF+3pNn/jEl41PonZA0TxrYuswKqDRHZ
LoyV7MsSqTU7wDtsNIuJ1JAJk27mj2YqiSqO6VZ/nZlAS742gJG0rH1M6SXYbRwKFZMdgOrgcQdBlawEdgjByrECrsfKIx5Wmjoy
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
/i8kGM6/
""",
}
ENGINE = {"lib": None, "tried": False, "cores": 0}


def engine():
    """The compiled engine, or None."""
    if ENGINE["tried"]:
        return ENGINE["lib"]
    ENGINE["tried"] = True
    try:
        if not read_config()["settings"].get("engine", True):
            return None
    except (OSError, ValueError, KeyError):
        pass
    import ctypes
    import platform
    kind = "nt" if os.name == "nt" else "linux" if sys.platform.startswith("linux") else ""
    if not kind or platform.machine().lower() not in {"amd64", "x86_64"}:
        return None
    try:
        data = zlib.decompress(base64.b64decode("".join(ENGINE_FILES[kind].split())))
        digest = hashlib.sha256(data).hexdigest()[:12]
        try:
            folder = config_folder() / "engine"
        except Exception:
            folder = Path(tempfile.gettempdir()) / "cp77_engine"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"cp77_engine_{digest}{'.dll' if kind == 'nt' else '.so'}"
        if not path.is_file() or path.stat().st_size != len(data):
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(data)
            os.replace(temporary, path)
        lib = ctypes.CDLL(str(path))
        lib.cp77_version.restype = ctypes.c_int
        lib.cp77_build.restype = ctypes.c_void_p
        lib.cp77_build.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        lib.cp77_nearest.restype = None
        lib.cp77_nearest.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                     ctypes.c_void_p, ctypes.c_int]
        lib.cp77_free.restype = None
        lib.cp77_free.argtypes = [ctypes.c_void_p]
        lib.cp77_smooth.restype = None
        lib.cp77_smooth.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_int, ctypes.c_double]
        lib.cp77_fill.restype = ctypes.c_int
        lib.cp77_fill.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_void_p, ctypes.c_int, ctypes.c_double]
        lib.cp77_facing.restype = None
        lib.cp77_facing.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.cp77_knn.restype = None
        lib.cp77_knn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.cp77_spread.restype = None
        lib.cp77_spread.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_void_p, ctypes.c_int]
        lib.cp77_pairs.restype = ctypes.c_longlong
        lib.cp77_pairs.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_void_p, ctypes.c_longlong]
        lib.cp77_relax.restype = None
        lib.cp77_relax.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_void_p, ctypes.c_int]
        if lib.cp77_version() != 6:
            return None
        ENGINE["lib"], ENGINE["cores"] = lib, os.cpu_count() or 1
    except Exception as error:  # an old or blocked file: Blender's own tree answers instead
        print(f"[CP77] fast engine not used: {error}")
        ENGINE["lib"] = None
    return ENGINE["lib"]


def neighbour_rows(n, i, j):
    """Neighbours of every vertex in compressed rows: (start, next) for the engine."""
    order = np.argsort(i, kind="stable")
    start = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(np.bincount(i, minlength=n), out=start[1:])
    return start, np.ascontiguousarray(j[order], dtype=np.int32)


def nearest_points(reference, query, k, size):
    """k nearest reference points per query point: (index, distance); index -1 = none. Engine only."""
    lib = engine()
    reference = np.ascontiguousarray(reference, dtype=np.float64).reshape(-1, 3)
    query = np.ascontiguousarray(query, dtype=np.float64).reshape(-1, 3)
    index = np.full((len(query), k), -1, dtype=np.int32)
    distance = np.full((len(query), k), -1.0)
    if len(query) and len(reference):
        lib.cp77_knn(reference.ctypes.data, len(reference), query.ctypes.data, len(query), k, float(size),
                     index.ctypes.data, distance.ctypes.data, 0)
    return index, distance


def close_pairs(points, reach):
    """Every pair of points closer than reach, each point with itself too: (first, second, distance)."""
    lib = engine()
    points = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
    room = max(1024, len(points) * 64)
    while True:
        first, second = np.empty(room, np.int32), np.empty(room, np.int32)
        away = np.empty(room)
        total = lib.cp77_pairs(points.ctypes.data, len(points), float(reach), first.ctypes.data,
                               second.ctypes.data, away.ctypes.data, room)
        if total <= room:
            return first[:total].astype(np.int64), second[:total].astype(np.int64), away[:total]
        room = int(total)


class EngineTree:
    """A surface in the engine; freed when the last Surface that uses it is gone."""

    def __init__(self, lib, co, tris):
        self.lib = lib
        self.co = np.ascontiguousarray(co, dtype=np.float64)
        self.tris = np.ascontiguousarray(tris, dtype=np.int32)
        self.handle = lib.cp77_build(self.co.ctypes.data, len(self.co), self.tris.ctypes.data, len(self.tris))

    def nearest(self, points):
        points = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
        hit = np.empty_like(points)
        face = np.empty(len(points), dtype=np.int32)
        if len(points):
            self.lib.cp77_nearest(self.handle, points.ctypes.data, len(points), hit.ctypes.data,
                                  face.ctypes.data, 0)
        return hit, face.astype(np.int64)

    def facing(self, points, normals, reach, keep=6):
        """Per point the 'keep' best triangles that face its way: (faces, scores); -1 = none."""
        points = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
        normals = np.ascontiguousarray(normals, dtype=np.float64).reshape(-1, 3)
        reach = np.ascontiguousarray(reach, dtype=np.float64).reshape(-1)
        faces = np.full((len(points), keep), -1, dtype=np.int32)
        scores = np.full((len(points), keep), np.inf)
        if len(points):
            self.lib.cp77_facing(self.handle, points.ctypes.data, normals.ctypes.data, reach.ctypes.data,
                                 len(points), keep, faces.ctypes.data, scores.ctypes.data, 0)
        return faces.astype(np.int64), scores

    def __getattr__(self, name):  # ray_cast and the rest: Blender's own tree, made when first asked
        if name.startswith("__") or name in {"lib", "co", "tris", "handle", "bvh"}:
            raise AttributeError(name)
        if "bvh" not in self.__dict__:
            self.bvh = BVHTree.FromPolygons(self.co.tolist(), self.tris.tolist())
        return getattr(self.bvh, name)

    def __del__(self):
        try:
            if self.handle:
                self.lib.cp77_free(self.handle)
                self.handle = None
        except Exception:
            pass



class Surface:
    """Triangle surface with closest-point and signed-distance queries."""

    def __init__(self, co, tris):
        first, inverse = weld(co)
        self.co = co[first]
        tris = inverse[tris]
        good = (
            (tris[:, 0] != tris[:, 1])
            & (tris[:, 1] != tris[:, 2])
            & (tris[:, 2] != tris[:, 0])
        )
        self.tris = tris[good]
        self.edges = unique_edges(self.tris)
        self.refresh()

    def refresh(self):
        self.normals = vertex_normals(self.co, self.tris)
        lib = engine()
        if lib and len(self.tris):
            self.tree = EngineTree(lib, self.co, self.tris)
        else:
            self.tree = BVHTree.FromPolygons(self.co.tolist(), self.tris.tolist())

    def closest(self, points):
        """Closest point, its triangle, barycentric weights and smooth normal."""
        if isinstance(self.tree, EngineTree):
            hit, face = self.tree.nearest(points)
        else:
            found = list(map(self.tree.find_nearest, np.asarray(points, dtype=float).tolist()))
            hit = np.array([item[0] for item in found], dtype=float).reshape(-1, 3)
            face = np.fromiter((item[2] for item in found), dtype=np.int64, count=len(found))
        corner = self.tris[face]
        a, b, c = (self.co[corner[:, k]] for k in range(3))
        v0, v1, v2 = b - a, c - a, hit - a
        d00 = (v0 * v0).sum(1)
        d01 = (v0 * v1).sum(1)
        d11 = (v1 * v1).sum(1)
        d20 = (v2 * v0).sum(1)
        d21 = (v2 * v1).sum(1)
        det = d00 * d11 - d01 * d01
        det = np.where(np.abs(det) < 1e-20, 1e-20, det)
        v = (d11 * d20 - d01 * d21) / det
        w = (d00 * d21 - d01 * d20) / det
        bary = np.clip(np.stack([1 - v - w, v, w], axis=1), 0, 1)
        bary /= bary.sum(1, keepdims=True)
        normal = unit((self.normals[corner] * bary[:, :, None]).sum(1))
        return hit, corner, bary, normal

    def signed(self, points):
        """Signed distance: positive = outside the body."""
        hit, _corner, _bary, normal = self.closest(points)
        offset = points - hit
        length = np.linalg.norm(offset, axis=1)
        side = np.where((offset * normal).sum(1) < 0, -1.0, 1.0)
        return length * side, hit, normal


class Samples:
    """Test points: every vertex, edge middle and triangle centre."""

    def __init__(self, count, edges, faces):
        self.count, self.edges, self.faces = count, edges, faces

    def at(self, co):
        return np.concatenate(
            [co, co[self.edges].mean(1), co[self.faces].mean(1)]
        )

    def to_vertices(self, push, size):
        """For each vertex, take the largest push of the test points around it."""
        n, e = self.count, len(self.edges)
        sample = np.concatenate(
            [np.arange(n), np.repeat(np.arange(n, n + e), 2),
             np.repeat(np.arange(n + e, len(push)), 3)]
        )
        vertex = np.concatenate(
            [np.arange(n), self.edges.ravel(), self.faces.ravel()]
        )
        order = np.argsort(size[sample], kind="stable")
        out = np.zeros((n, 3))
        out[vertex[order]] = push[sample[order]]  # the largest is written last
        return out


# ------------------------------------------------------- read Blender meshes

def rest_coordinates(obj):
    """Basis coordinates, without shape keys or armature."""
    mesh = obj.data
    out = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
    if mesh.shape_keys:
        mesh.shape_keys.reference_key.data.foreach_get("co", out)
    else:
        mesh.vertices.foreach_get("co", out)
    return out.reshape(-1, 3)


def triangles(obj):
    mesh = obj.data
    mesh.calc_loop_triangles()
    out = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", out)
    return out.reshape(-1, 3).astype(np.int64)


def to_world(obj, co):
    m = np.array(obj.matrix_world)
    return co @ m[:3, :3].T + m[:3, 3]


def body_meshes(collection):
    """Body meshes of a collection; only LOD 1 when there are several."""
    # No vertex groups means it is not body, e.g. the "Icosphere" bone marker.
    meshes = [o for o in collection.all_objects
              if o.type == "MESH" and o.data.polygons and o.vertex_groups]
    lods = {o: re.search(r"LOD_(\d+)", o.name, re.I) for o in meshes}
    if any(lods.values()):
        meshes = [o for o in meshes if not lods[o] or lods[o].group(1) == "1"]
    return sorted(meshes, key=lambda o: o.name)


# Bodies change rarely: their surfaces and weights are kept between fits.
_REMEMBERED = {}


def body_signature(collection):
    marks = [collection.name]
    for obj in body_meshes(collection):
        co = rest_coordinates(obj)
        marks.append((obj.name, len(co), round(float(co.sum()), 5), round(float((co[:, 0] * co[:, 2]).sum()), 5),
                      tuple(np.round(np.array(obj.matrix_world), 5).ravel()), len(obj.vertex_groups)))
    return tuple(marks)


def forget_bodies():
    _REMEMBERED.clear()


import atexit  # noqa: E402  (cached BVH trees must go before Blender checks its memory)
atexit.register(forget_bodies)


def remembered(kind, collection, extra, build):
    key = (kind, extra, body_signature(collection))
    if key not in _REMEMBERED:
        while len(_REMEMBERED) > 16:
            _REMEMBERED.pop(next(iter(_REMEMBERED)))
        _REMEMBERED[key] = build()
    return copy.copy(_REMEMBERED[key])


def body_surface(collection):
    return remembered("surface", collection, None, lambda: on_disk(
        "surface", collection, None, lambda: Surface(*body_geometry(collection)),
        lambda surface: {"co": surface.co, "tris": surface.tris.astype(np.int32)},
        lambda data: ready_surface(data["co"], data["tris"])))


def skin_source(collection, allowed=None, order=None):
    extra = (tuple(sorted(allowed)) if allowed is not None else None, tuple(order) if order else None)

    def unpack(data):
        skin = SkinSource.__new__(SkinSource)
        skin.names = [str(n) for n in data["names"]]
        skin.weights = np.zeros(tuple(data["w_shape"]))
        skin.weights[data["w_rows"], data["w_cols"]] = data["w_vals"]
        skin.surface = ready_surface(data["co"], data["tris"])
        return skin
    return remembered("skin", collection, extra, lambda: on_disk(
        "skin", collection, extra, lambda: SkinSource(collection, allowed, order),
        lambda skin: {"names": np.array(skin.names), "w_shape": np.array(skin.weights.shape),
                      **dict(zip(("w_rows", "w_cols"), (k.astype(np.int32) for k in np.nonzero(skin.weights)))),
                      "w_vals": skin.weights[np.nonzero(skin.weights)],
                      "co": skin.surface.co, "tris": skin.surface.tris.astype(np.int32)}, unpack))


def ready_surface(co, tris):
    """A Surface from vertices and triangles that are already welded and clean."""
    surface = Surface.__new__(Surface)
    surface.co, surface.tris = np.asarray(co, dtype=float), np.asarray(tris, dtype=np.int64)
    surface.edges = unique_edges(surface.tris)
    surface.refresh()
    return surface


def on_disk(kind, collection, extra, build, pack, unpack):
    """Kept next to the settings too, so a new Blender does not read the body again."""
    try:
        name = hashlib.sha1(repr((kind, extra, body_signature(collection), DISK_STAMP)).encode()).hexdigest()[:20]
        place = config_folder() / "cache" / f"body_{kind}_{name}.npz"
        if place.is_file():
            with np.load(place, allow_pickle=False) as data:
                return unpack({key: data[key] for key in data.files})
    except Exception as error:  # a damaged file: build it again
        print(f"[CP77] body cache not used: {error}")
        place = None
    made = build()
    try:
        if place:
            place.parent.mkdir(parents=True, exist_ok=True)
            for old in place.parent.glob(f"body_{kind}_*.npz"):
                if time.time() - old.stat().st_mtime > 30 * 86400:
                    old.unlink(missing_ok=True)  # bodies not used for a month
            with open(place.with_suffix(".tmp"), "wb") as out:
                np.savez(out, **pack(made))
            os.replace(place.with_suffix(".tmp"), place)
    except Exception as error:
        print(f"[CP77] body cache not saved: {error}")
    return made


DISK_STAMP = 2  # raise when what is kept on disk changes


def body_geometry(collection):
    points, faces, offset = [], [], 0
    for obj in body_meshes(collection):
        co = to_world(obj, rest_coordinates(obj))
        tris = triangles(obj)
        if np.linalg.det(np.array(obj.matrix_world)[:3, :3]) < 0:
            tris = tris[:, ::-1]
        points.append(co)
        faces.append(tris + offset)
        offset += len(co)
    if not points:
        raise ValueError(f"Collection '{collection.name}' contains no mesh.")
    return np.concatenate(points), np.concatenate(faces)


# ------------------------------------------------------------ read DAZ files

def read_dson(path):
    data = Path(path).read_bytes()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return json.loads(data.decode("utf-8-sig"))


def fragment(url):
    return unquote(url.rsplit("#", 1)[-1])


def point(value):
    """DSON point: a list of {id, value} channels or [x, y, z]."""
    if value and isinstance(value[0], dict):
        axes = {c["id"]: c.get("current_value", c.get("value", 0)) for c in value}
        return np.array([axes.get(a, 0.0) for a in "xyz"], dtype=float)
    return np.array(value, dtype=float)


def daz_to_blender(co):
    """DAZ: cm, Y up, facing +Z. Blender: m, Z up, facing -Y."""
    co = np.asarray(co, dtype=float)
    return np.stack([co[..., 0], -co[..., 2], co[..., 1]], axis=-1) * 0.01


def blender_to_daz(co):
    return np.stack([co[..., 0], co[..., 2], -co[..., 1]], axis=-1) * 100


def standard_names(nodes):
    """Bone IDs in a figure file -> standard names (lShldrBend and so on).

    IDs in the .dsf are not always the names shown in DAZ. Match by ID, name and label;
    find the rest by walking up from the hands and shins.
    """
    def plain(text):
        return re.sub(r"[^a-z0-9]", "", str(text or "").lower())

    ids = {node["id"] for node in nodes}
    if "l_upperarm" in ids:  # Genesis 9 already uses the standard names
        return {}
    standard = {row[0] for row in SEGMENTS.values() if row[0]}
    known = {}
    for name in standard:
        word = {"l": "left", "r": "right"}[name[0]]
        known[plain(name)] = known[word + plain(name[1:])] = name
        for other in {"ShldrBend": ("shldr", "shoulderbend"),
                      "ForearmBend": ("forearm",), "ThighBend": ("thigh",)}.get(name[1:], ()):
            known[name[0] + other] = known[word + other] = name
    parents = {n["id"]: fragment(n["parent"]) for n in nodes if n.get("parent")}
    alias, used = {}, set()

    def take(node, name):
        if name not in used and node not in alias:
            alias[node] = name
            used.add(name)

    for name in sorted(ids & standard):
        take(name, name)
    for key in ("name", "id", "label"):
        for node in nodes:
            if plain(node.get(key)) in known:
                take(node["id"], known[plain(node.get(key))])
    twist = {n["id"] for n in nodes
             if any("twist" in plain(n.get(k)) for k in ("id", "name", "label"))}
    where = {name: node for node, name in alias.items()}
    for side in "lr":
        for start, chain in (("Hand", ("ForearmBend", "ShldrBend")), ("Shin", ("ThighBend",))):
            node = where.get(side + start)
            for name in chain:
                node = parents.get(node)
                while node in twist:
                    node = parents.get(node)
                if node:
                    take(node, side + name)
    return alias


class Genesis:
    """Base mesh, joints and weights from a Genesis figure file."""

    def __init__(self, path):
        data = read_dson(path)
        try:
            shape = max(data["geometry_library"], key=lambda g: g["vertices"]["count"])
            nodes = data["node_library"]
        except (KeyError, ValueError):
            raise ValueError(f"{Path(path).name} is not a Genesis figure file.") from None
        self.geometry_id = shape["id"]
        self.url = data.get("asset_info", {}).get("id", "")
        self.co = daz_to_blender(shape["vertices"]["values"])
        tris, kinds = [], []
        for poly in shape["polylist"]["values"]:
            corner = poly[2:]
            tris += [(corner[0], corner[k], corner[k + 1]) for k in range(1, len(corner) - 1)]
            kinds += [poly[1]] * (len(corner) - 2)
        self.tris = np.array(tris, dtype=np.int64)
        self.surfaces = shape.get("polygon_material_groups", {}).get("values", [])
        self.tri_surface = np.array(kinds, dtype=np.int64)
        self.joints, self.parents, self.ends, self.ids = {}, {}, {}, {}
        tops = [n for n in nodes if n.get("type") == "figure"] + [
            n for n in nodes if not n.get("parent")] + nodes
        self.figure_id = tops[0]["id"]
        self.node_names = [(n["id"], n.get("name", ""), n.get("label", "")) for n in nodes]
        alias = standard_names(nodes)
        for node in nodes:
            name = alias.get(node["id"], node["id"])
            if "center_point" in node:
                self.joints[name] = daz_to_blender(point(node["center_point"]))
                self.ids[name] = node["id"]
                if "end_point" in node:
                    self.ends[name] = daz_to_blender(point(node["end_point"]))
            if node.get("parent"):
                parent = fragment(node["parent"])
                self.parents[name] = alias.get(parent, parent)
        skins = [m["skin"] for m in data.get("modifier_library", []) if "skin" in m]
        self.weights = {}
        for joint in skins[0]["joints"] if skins else []:
            values = joint.get("node_weights", {}).get("values")
            if values:
                node = fragment(joint.get("node", joint["id"]))
                self.weights[alias.get(node, node)] = values
        if not self.weights:
            raise ValueError("The weights of this figure are not supported. Use Genesis 3, 8, 8.1 or 9.")


# ------------------------------------------------- match pose and proportions

# segment: (Genesis 3/8, Genesis 9, Cyberpunk, parent)
FINGERS = (("Index", "index", "Index"), ("Mid", "mid", "Middle"),
           ("Ring", "ring", "Ring"), ("Pinky", "pinky", "Pinky"))


def segment_table():
    table = {"torso": (None, None, None, None)}
    for side, g8, g9, cp in (("L", "l", "l_", "Left"), ("R", "r", "r_", "Right")):
        def add(name, a, b, c, parent):
            table[f"{side}.{name}"] = (g8 + a, g9 + b, cp + c,
                                       parent if parent == "torso" else f"{side}.{parent}")
        add("upper", "ShldrBend", "upperarm", "Arm", "torso")
        add("fore", "ForearmBend", "forearm", "ForeArm", "upper")
        add("hand", "Hand", "hand", "Hand", "fore")
        add("thigh", "ThighBend", "thigh", "UpLeg", "torso")
        add("shin", "Shin", "shin", "Leg", "thigh")
        add("foot", "Foot", "foot", "Foot", "shin")
        add("toe", "Toe", "toes", "ToeBase", "foot")
        for a, b, c in FINGERS:
            add(f"{a}1", f"{a}1", f"{b}1", f"Hand{c}1", "hand")
            add(f"{a}2", f"{a}2", f"{b}2", f"Hand{c}2", f"{a}1")
            add(f"{a}3", f"{a}3", f"{b}3", f"Hand{c}3", f"{a}2")
        add("Thumb1", "Thumb1", "thumb1", "HandThumb1", "hand")
        add("Thumb2", "Thumb2", "thumb2", "HandThumb2", "Thumb1")
    return table


SEGMENTS = segment_table()
# the next segment, which sets the direction and length of this one
NEXT = {"upper": "fore", "fore": "hand", "hand": "Mid1", "thigh": "shin", "shin": "foot",
        "foot": "toe", "Thumb1": "Thumb2",
        **{f"{a}{n}": f"{a}{n + 1}" for a, _b, _c in FINGERS for n in (1, 2)}}


def rotation_between(a, b):
    return np.array(Vector(a).rotation_difference(Vector(b)).to_matrix())


def body_frame(joints):
    """Body centre and axes from the shoulder and hip joints."""
    hip = (joints["L.thigh"] + joints["R.thigh"]) / 2
    chest = (joints["L.upper"] + joints["R.upper"]) / 2
    up = unit(chest - hip)
    side = joints["L.upper"] - joints["R.upper"]
    side = unit(side - up * (side @ up))
    axes = np.stack([side, np.cross(up, side), up], axis=1)
    return hip, axes, np.linalg.norm(chest - hip)


def sole_lines(co, joints):
    """Direction and length of each foot and its toes along the sole, and the balls of the feet.

    Joints sit at different places in every rig, so they cannot tell whether a foot is flat.
    """
    lines, balls = {}, {}
    for side in "LR":
        ankle, toe = joints[f"{side}.foot"], joints[f"{side}.toe"]
        ahead = (toe - ankle) * [1, 1, 0]
        length = np.linalg.norm(ahead)
        ahead /= length
        along = (co - ankle) @ ahead
        across = np.cross([0, 0, 1], ahead)
        aside = (co - ankle) @ across
        foot = (np.abs(aside) < 0.09) & (co[:, 0] * ankle[0] > 0) & (co[:, 2] < ankle[2] + 0.03) & (np.abs(along) < 2.5 * length)

        def bottom(at):
            near = foot & (np.abs(along - at) < 0.01)
            if not near.any():
                raise ValueError("The soles of the feet could not be found.")
            middle = (aside[near].min() + aside[near].max()) / 2
            flat = ankle + ahead * at + across * middle
            return np.array([flat[0], flat[1], co[near, 2].min()])

        heel, ball = bottom(-0.25 * length), bottom(1.05 * length)
        tip = bottom(along[foot].max() - 0.012)
        lines[f"{side}.foot"], lines[f"{side}.toe"] = ball - heel, tip - ball
        balls[f"{side}.toe"] = ball
    return lines, balls


def segment_transforms(source, target, source_feet, target_feet):
    """For each segment: matrix A and points p, q so that x -> A (x - p) + q.

    Returns the transforms into V's pose, and the same without any rotation: V's
    proportions in Genesis' own pose.
    """
    (source_sole, source_ball), (target_sole, target_ball) = source_feet, target_feet
    hip_a, axes_a, size_a = body_frame(source)
    hip_b, axes_b, size_b = body_frame(target)
    turn = axes_b @ axes_a.T
    rotation, scale = {"torso": turn}, {"torso": size_b / size_a}
    posed = {"torso": (turn * scale["torso"], hip_a, hip_b)}
    own, place = dict(posed), {}
    for name, (_g8, _g9, _cp, parent) in SEGMENTS.items():
        if name == "torso" or name not in source or name not in target:
            continue
        if parent == "torso" or parent not in place:
            place[name] = target[name]
        else:
            place[name] = place[parent] + turn @ np.linalg.inv(rotation[parent]) @ (
                target[name] - target[parent])
        while parent not in rotation:
            parent = SEGMENTS[parent][3]
        side, part = name.split(".")
        after = f"{side}.{NEXT.get(part, '')}"
        r, s = rotation[parent], scale[parent]
        if after in source and after in target:
            a, b = source[after] - source[name], target[after] - target[name]
        else:
            a = b = None
        if name in source_sole:
            line_a, line_b = source_sole[name], target_sole[name]
            a, b = (line_a, line_b) if a is None else (a, b)
            r = rotation_between(r @ line_a, line_b) @ r
        elif a is not None:
            r = rotation_between(r @ a, b) @ r
        if a is not None:
            s = np.linalg.norm(b) / max(np.linalg.norm(a), 1e-6)
        rotation[name], scale[name] = r, s
        p, q = source[name], target[name]
        if name in source_ball:
            p, q = source_ball[name], target_ball[name]
            side_foot = f"{side}.foot"
            place[name] = place[side_foot] + turn @ np.linalg.inv(rotation[side_foot]) @ (
                q - target[side_foot])
        posed[name], own[name] = (r * s, p, q), (turn * s, p, place[name])
    return posed, own


def pitch(line):
    """Degrees that a sole points down towards the toes."""
    return np.degrees(np.arctan2(-line[2], np.linalg.norm(line[:2])))


def named_joints(column, positions):
    """Joint positions by segment. column: 0 = Genesis 3/8, 1 = Genesis 9, 2 = Cyberpunk."""
    return {
        name: np.asarray(positions[row[column]], dtype=float)
        for name, row in SEGMENTS.items()
        if row[column] and row[column] in positions
    }


NEEDED = [f"{s}.{p}" for s in "LR"
          for p in ("upper", "fore", "hand", "thigh", "shin", "foot", "toe")]


def check_joints(joints, label):
    missing = [SEGMENTS[n][2] for n in NEEDED if n not in joints]
    if missing:
        raise ValueError(f"Missing joints in {label}: {', '.join(missing[:4])}")


def genesis_joints(genesis):
    column = 1 if "l_upperarm" in genesis.joints else 0
    joints = named_joints(column, genesis.joints)
    try:
        check_joints(joints, "Genesis")
    except ValueError as error:
        show_report("Bones in the Genesis file", [" | ".join(row) for row in genesis.node_names])
        raise ValueError(f"{error}. The bone list is in the Text Editor, 'CP77 Report'.") from None
    return column, joints


def pose_genesis(genesis, transforms):
    """Apply segment transforms with Genesis' own weights.

    Returns the vertices, the matrix at each vertex and a function that moves joints.
    """
    column = 1 if "l_upperarm" in genesis.joints else 0
    segment_of = {row[column]: n for n, row in SEGMENTS.items() if n in transforms and row[column]}

    total = np.zeros(len(genesis.co))
    moved = np.zeros_like(genesis.co)
    linear = np.zeros((len(genesis.co), 3, 3))
    for bone, values in genesis.weights.items():
        matrix, p, q = transforms[segment_for(genesis, bone, segment_of)]
        values = np.asarray(values, dtype=float)
        index, weight = values[:, 0].astype(np.int64), values[:, 1]
        moved[index] += ((genesis.co[index] - p) @ matrix.T + q) * weight[:, None]
        linear[index] += matrix * weight[:, None, None]
        total[index] += weight
    matrix, p, q = transforms["torso"]
    loose = total < 1e-6
    moved[loose] = (genesis.co[loose] - p) @ matrix.T + q
    linear[loose] = matrix
    moved[~loose] /= total[~loose, None]
    linear[~loose] /= total[~loose, None, None]

    def move(bone, at):
        matrix, p, q = transforms[segment_for(genesis, bone, segment_of)]
        return matrix @ (at - p) + q
    return moved, linear, move


def segment_for(genesis, bone, segment_of):
    """Segment of a bone; twist, face and chest bones follow their nearest parent that has one."""
    while bone and bone not in segment_of:
        bone = genesis.parents.get(bone)
    return segment_of.get(bone, "torso")


# ---------------------------------------------------- wrap onto V's surface

def open_border(surface):
    """Mark points on open borders, e.g. the neck, where V's body ends."""
    e = np.sort(np.concatenate(
        [surface.tris[:, [0, 1]], surface.tris[:, [1, 2]], surface.tris[:, [2, 0]]]), axis=1)
    pairs, count = np.unique(e, axis=0, return_counts=True)
    border = np.zeros(len(surface.co), dtype=bool)
    border[pairs[count == 1].ravel()] = True
    return border


def wrap(co, tris, target, rounds=24, reach=0.06, skip=None, stiff=20, least=1):
    """Pull a mesh onto the target surface while keeping it smooth.

    Parts without a counterpart (head, eyes, teeth) move along with their neighbours.
    skip marks points that must not stick, such as the inside of the mouth.
    """
    first, inverse = weld(co)
    start = co[first]
    faces = inverse[tris]
    edges = unique_edges(faces)
    border = open_border(target)
    inner = np.flatnonzero(~border)
    inner = inner[:: max(1, len(inner) // 20000)]
    probes, probe_normals = target.co[inner], target.normals[inner]
    shift = np.zeros_like(start)
    for n in range(rounds):
        progress = (n + 1) / rounds
        now = start + shift
        normals = vertex_normals(now, faces)
        hit, corner, bary, normal = target.closest(now)
        agree = np.clip(((normal * normals).sum(1) - 0.2) / 0.5, 0, 1)
        edge_share = (bary * border[corner]).sum(1)
        distance = np.linalg.norm(hit - now, axis=1)
        trust = agree * (edge_share < 0.01) * (distance < reach)
        good = trust > 0.5
        if skip is not None:
            good &= ~skip[first]
        if not good.any():
            raise ValueError("V's body and Genesis do not overlap. Check that you picked the right body.")
        step = np.where(good[:, None], hit - now, 0)
        # Fill unmatched points from the nearest trusted ones, then smooth.
        bad = np.flatnonzero(~good)
        if len(bad):
            step[bad] = fill(start, edges, step, good, bad)
        # The other way round: hollows of V that were not reached pull Genesis in.
        step = step + reverse_pull(now + step, faces, probes, probe_normals, reach)
        shift = shift + step
        shift = smooth(shift, edges, int(round(stiff * (1 - progress) ** 2)) + least)
    final = start + shift
    return final[inverse], good[inverse]


def reverse_pull(co, faces, probes, probe_normals, reach):
    moving = Surface.__new__(Surface)
    moving.co, moving.tris = co, faces
    moving.refresh()
    hit, corner, bary, normal = moving.closest(probes)
    gap = probes - hit
    distance = np.linalg.norm(gap, axis=1)
    use = ((normal * probe_normals).sum(1) > 0.3) & (distance < reach)
    pull, share = np.zeros_like(co), np.zeros(len(co))
    for k in range(3):
        np.add.at(pull, corner[use, k], gap[use] * bary[use, k, None])
        np.add.at(share, corner[use, k], bary[use, k])
    return 0.7 * pull / np.maximum(share, 1.0)[:, None]


def fill(co, edges, values, good, bad):
    from mathutils.kdtree import KDTree

    known = np.flatnonzero(good)
    tree = KDTree(len(known))
    for n, i in enumerate(known):
        tree.insert(Vector(co[i]), n)
    tree.balance()
    out = values.copy()
    for i in bad:
        near = tree.find_n(Vector(co[i]), 8)
        out[i] = values[known[[item[1] for item in near]]].mean(0)
    for _ in range(4):
        mixed = smooth(out, edges, 5)
        out[bad] = mixed[bad]
    return out[bad]


# ----------------------------------------------------------- Cyberpunk body

def armature_of(collection):
    """The armature with the most bones: for a body in parts, that is the main one."""
    rigs = [o for o in collection.all_objects if o.type == "ARMATURE"]
    if not rigs:
        raise ValueError(
            f"Collection '{collection.name}' has no armature. Import a .glb from WolvenKit.")
    return max(rigs, key=lambda o: len(o.data.bones))


def cyberpunk_joints(collection):
    """Joints of all armatures together: body mods often ship the arms separately."""
    armature_of(collection)
    positions = {}
    for obj in collection.all_objects:
        if obj.type == "ARMATURE":
            for bone in obj.data.bones:
                positions.setdefault(bone.name, np.array(obj.matrix_world @ bone.head_local))
    joints = named_joints(2, positions)
    check_joints(joints, collection.name)
    return joints


def check_arms(target, joints, turn):
    """Without the arm meshes, Genesis' arms would have nothing to match."""
    points = np.array([(joints[f"{s}.{a}"] + joints[f"{s}.{b}"]) / 2
                       for s in "LR" for a, b in (("upper", "fore"), ("fore", "hand"))])
    points = points @ turn.T
    if np.linalg.norm(target.closest(points)[0] - points, axis=1).max() > 0.1:
        raise ValueError("Arms not found. Also pick a0_000_..._l.glb and _r.glb "
                         "together with the body.")


def facing_turn(joints):
    """Rotation that makes V's body face -Y like a DAZ import."""
    forward = sum(joints[f"{s}.toe"][1] - joints[f"{s}.foot"][1] for s in "LR")
    turn = np.diag([-1.0, -1.0, 1.0]) if forward > 0 else np.eye(3)
    if (turn @ (joints["L.upper"] - joints["R.upper"]))[0] <= 0:
        raise ValueError("Left and right of V's body are swapped. Import the .glb again without mirroring.")
    return turn


# ----------------------------------------------------------------- V's head

JAW = "mid_J_jaw_JNT"  # this bone only exists in head meshes
NOT_SKIN = ("Mouth", "Mouth Cavity", "Teeth", "EyeSocket", "Pupils", "Irises", "Sclera",
            "Cornea", "EyeMoisture", "EyeReflection", "Tear", "Lacrimals", "InnerMouth", "Gums", "Tongue")
EYES = ("Pupils", "Irises", "Sclera", "Cornea", "EyeMoisture", "EyeReflection")
TEETH = ("Teeth", "Gums")


def is_head(obj):
    if obj.type == "ARMATURE":
        return JAW in obj.data.bones
    return obj.type == "MESH" and JAW in obj.vertex_groups


def head_of(collection):
    """Collection of the head that was imported with this body, if any."""
    folder = bpy.data.collections.get(collection.get("cp77_head", ""))
    return folder if folder and body_meshes(folder) else None


def outer_skin(co, tris):
    """Only what is visible from outside: no eye sockets, mouth or nostrils."""
    surface = Surface(co, tris)
    middle = surface.co[surface.tris].mean(1)
    a, b, c = (surface.co[surface.tris[:, k]] for k in range(3))
    normal = unit(np.cross(b - a, c - a))
    n = np.arange(60) + 0.5
    turn, lift = np.pi * (1 + 5 ** 0.5) * n, 1 - 2 * n / 60
    around = np.stack([np.cos(turn) * np.sqrt(1 - lift ** 2),
                       np.sin(turn) * np.sqrt(1 - lift ** 2), lift], axis=1)
    seen = np.zeros(len(middle), dtype=bool)
    for i, (at, out) in enumerate(zip(middle, normal)):
        facing = around @ out
        start = Vector(at + out * 1e-4)
        free = 0
        for k in np.argsort(-facing)[:18]:
            if surface.tree.ray_cast(start, Vector(around[k]), 0.5)[0] is None:
                free += 1
                if free == 4:
                    seen[i] = True
                    break
    return surface.co, surface.tris[seen]


def face_profile(tree, heights, side=0.0):
    """Face depth (y) at each height, seen from the front. nan = nothing there."""
    out = np.full(len(heights), np.nan)
    for i, z in enumerate(heights):
        hit = tree.ray_cast(Vector((side, -2, z)), Vector((0, 1, 0)))[0]
        if hit is not None:
            out[i] = hit.y
    return out


def deepest(depth, heights, low, high):
    """Profile point furthest behind the straight line between two heights."""
    inside = np.flatnonzero((heights > low) & (heights < high) & np.isfinite(depth))
    if len(inside) < 3:
        return None
    z, y = heights[inside], depth[inside]
    line = y[0] + (y[-1] - y[0]) * (z - z[0]) / (z[-1] - z[0])
    k = (y - line).argmax()
    return np.array([0, y[k], z[k]])


def shared_marks(tree, eye, lip_top, lip_bottom):
    """Face landmarks found the same way on both heads (facing -Y)."""
    marks = {}
    z = np.arange(lip_bottom - 0.06, eye + 0.07, 0.0005)
    y = face_profile(tree, z)
    nose = np.flatnonzero((z > lip_top + 0.006) & (z < eye - 0.004) & np.isfinite(y))
    if not len(nose):
        raise ValueError("the nose could not be found")
    tip = nose[y[nose].argmin()]
    marks["nose tip"] = np.array([0, y[tip], z[tip]])
    marks["nose base"] = deepest(y, z, lip_top, z[tip])
    marks["nose bridge"] = deepest(y, z, z[tip], eye + 0.035)
    chin = np.flatnonzero((z < lip_bottom - 0.01) & (z > lip_bottom - 0.035) & np.isfinite(y))
    if len(chin):
        k = chin[y[chin].argmin()]
        marks["chin"] = np.array([0, y[k], z[k]])
        marks["lip fold"] = deepest(y, z, z[k], lip_bottom)
        under = tree.ray_cast(Vector((0, y[k] + 0.015, lip_bottom - 0.12)), Vector((0, 0, 1)))[0]
        if under is not None and under.z > lip_bottom - 0.06:
            marks["under chin"] = np.array(under)
    # nostril wings: where the depth drops off most sharply
    if marks["nose base"] is not None:
        level = (marks["nose base"][2] * 2 + z[tip]) / 3
        x = np.arange(0.006, 0.03, 0.0005)
        for sign in (1, -1):
            row = np.array([face_profile(tree, [level], sign * v)[0] for v in x])
            jump = np.diff(row)
            if np.isfinite(jump).any():
                k = int(np.nanargmax(jump))
                marks[f"nostril {sign}"] = np.array([sign * x[k], row[k], level])
    for name, at, way in (
            ("crown", (0, marks["nose tip"][1] + 0.10, eye + 0.4), (0, 0, -1)),
            ("back", (0, 2, eye + 0.02), (0, -1, 0)),
            ("forehead", (0, -2, eye + 0.05), (0, 1, 0)),
            ("temple 1", (2, marks["nose tip"][1] + 0.07, eye + 0.04), (-1, 0, 0)),
            ("temple -1", (-2, marks["nose tip"][1] + 0.07, eye + 0.04), (1, 0, 0))):
        hit = tree.ray_cast(Vector(at), Vector(way))[0]
        if hit is not None:
            marks[name] = np.array(hit)
    return {k: v for k, v in marks.items() if v is not None}


def cyberpunk_face(folder, turn, surface):
    """V's face landmarks from the face bones. Left = +x after turning."""
    bones = {}
    for obj in folder.all_objects:
        if obj.type == "ARMATURE":
            for bone in obj.data.bones:
                bones[bone.name] = turn @ np.array(obj.matrix_world @ bone.head_local)

    def mean(*names):
        return np.mean([bones[n] for n in names], axis=0)

    marks = {}
    try:
        for side, sign in (("l", 1), ("r", -1)):
            p = f"{side}_J_"
            marks[f"eye inner {sign}"] = bones[p + "eye_lid_corner_inside_0_JNT"]
            marks[f"eye outer {sign}"] = mean(p + "eye_lid_up_rowA_3_JNT", p + "eye_lid_dn_rowA_3_JNT")
            marks[f"eye top {sign}"] = mean(p + "eye_lid_up_rowA_1_JNT", p + "eye_lid_up_rowA_2_JNT")
            marks[f"eye bottom {sign}"] = mean(p + "eye_lid_dn_rowA_1_JNT", p + "eye_lid_dn_rowA_2_JNT")
            marks[f"mouth corner {sign}"] = mean(p + "mug_mouth_rowA_3_JNT", p + "mug_mouth_rowA_4_JNT")
        marks["upper lip"] = mean("l_J_mug_mouth_rowA_0_JNT", "r_J_mug_mouth_rowA_0_JNT")
        marks["lower lip"] = mean("l_J_mug_mouth_rowA_6_JNT", "r_J_mug_mouth_rowA_6_JNT")
        head = bones["Head"]
    except KeyError as error:
        raise ValueError(f"face bone {error} is missing") from None
    for sign in (1, -1):  # ears have no bones; their position is fixed relative to the Head bone
        for name, x, y, z in EARS:
            marks[f"ear {name} {sign}"] = head + [sign * x, y, z]
    names = list(marks)
    found = surface.closest(np.array([marks[n] for n in names]))[0]
    return dict(zip(names, found))


def genesis_face(genesis, co):
    """Genesis face landmarks from material borders: eyelids, lips and ears."""
    index = {name.lower(): n for n, name in enumerate(genesis.surfaces)}
    missing = [n for n in ("Lips", "Ears", "EyeSocket", "Face") if n.lower() not in index]
    if missing and "mouth cavity" in index:
        return genesis9_face(genesis, co, index)
    if missing:
        raise ValueError("this figure has no material " + ", ".join(missing))

    def points(name):
        return np.unique(genesis.tris[genesis.tri_surface == index[name.lower()]])

    marks, rims = {}, {}
    rim = np.intersect1d(points("EyeSocket"), points("Face"))
    for sign in (1, -1):
        edge = rim[co[rim, 0] * sign > 0]
        ear = points("Ears")
        ear = ear[co[ear, 0] * sign > 0]
        if len(edge) < 6 or len(ear) < 6:
            raise ValueError("the eyelid or ear borders could not be found")
        rims[sign] = edge
        inner, outer = edge[(co[edge, 0] * sign).argmin()], edge[(co[edge, 0] * sign).argmax()]
        marks[f"eye inner {sign}"], marks[f"eye outer {sign}"] = co[inner], co[outer]
        middle = np.abs(co[edge, 0] - (co[inner, 0] + co[outer, 0]) / 2)
        near = edge[middle < 0.25 * abs(co[outer, 0] - co[inner, 0])]
        half = np.median(co[near, 2])
        marks[f"eye top {sign}"] = co[near[co[near, 2] >= half]].mean(0)
        marks[f"eye bottom {sign}"] = co[near[co[near, 2] < half]].mean(0)
        marks[f"ear top {sign}"] = co[ear[co[ear, 2].argmax()]]
        marks[f"ear bottom {sign}"] = co[ear[co[ear, 2].argmin()]]
        marks[f"ear back {sign}"] = co[ear[co[ear, 1].argmax()]]
    lips = points("Lips")
    marks["mouth corner 1"] = co[lips[co[lips, 0].argmax()]]
    marks["mouth corner -1"] = co[lips[co[lips, 0].argmin()]]
    centre = lips[np.abs(co[lips, 0]) < 0.004]
    if not len(centre):
        raise ValueError("the lips could not be found")
    marks["upper lip"] = co[centre[co[centre, 2].argmax()]] * [0, 1, 1]
    marks["lower lip"] = co[centre[co[centre, 2].argmin()]] * [0, 1, 1]
    return marks, rims


def eye_sockets(genesis):
    """Genesis 9 has no eyeballs, and the skin inside its eye sockets is part of the head.
    That skin faces the eyeball. Returns a mask; Genesis 8 has its own material for it."""
    inside = np.zeros(len(genesis.co), dtype=bool)
    if any(name.lower() == "eyesocket" for name in genesis.surfaces):
        return inside
    normals = vertex_normals(genesis.co, genesis.tris)
    for bone in ("l_eye", "r_eye"):
        if bone in genesis.joints:
            toward = genesis.joints[bone] - genesis.co
            far = np.linalg.norm(toward, axis=1)
            inside |= (far < 0.02) & ((normals * toward).sum(1) > 0.3 * far)
    return inside


def genesis9_face(genesis, co, index):
    """Genesis 9 has no materials for lips, ears and eyelids. Its eyelids are the only open
    borders of the mesh, the ears have their own bones, and the lips end at the mouth cavity."""
    tris = genesis.tris
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    edges, count = np.unique(edges, axis=0, return_counts=True)
    open_rim = np.unique(edges[count == 1])
    marks, rims = {}, {}
    for sign in (1, -1):
        edge = open_rim[co[open_rim, 0] * sign > 0]
        bone = next((b for b in genesis.weights if b.lower() in (
            ("l_ear", "lear") if sign > 0 else ("r_ear", "rear"))), None)
        if len(edge) < 6 or not bone:
            raise ValueError("the eyelids or ears of Genesis 9 could not be found")
        values = np.asarray(genesis.weights[bone], dtype=float)
        ear = values[values[:, 1] > 0.5, 0].astype(np.int64)
        rims[sign] = edge
        inner, outer = edge[(co[edge, 0] * sign).argmin()], edge[(co[edge, 0] * sign).argmax()]
        marks[f"eye inner {sign}"], marks[f"eye outer {sign}"] = co[inner], co[outer]
        middle = np.abs(co[edge, 0] - (co[inner, 0] + co[outer, 0]) / 2)
        near = edge[middle < 0.25 * abs(co[outer, 0] - co[inner, 0])]
        half = np.median(co[near, 2])
        marks[f"eye top {sign}"] = co[near[co[near, 2] >= half]].mean(0)
        marks[f"eye bottom {sign}"] = co[near[co[near, 2] < half]].mean(0)
        marks[f"ear top {sign}"] = co[ear[co[ear, 2].argmax()]]
        marks[f"ear bottom {sign}"] = co[ear[co[ear, 2].argmin()]]
        marks[f"ear back {sign}"] = co[ear[co[ear, 1].argmax()]]
    cavity = genesis.tri_surface == index["mouth cavity"]
    border = np.intersect1d(np.unique(tris[cavity]), np.unique(tris[~cavity]))
    if len(border) < 6:
        raise ValueError("the lips of Genesis 9 could not be found")
    marks["mouth corner 1"] = co[border[co[border, 0].argmax()]]
    marks["mouth corner -1"] = co[border[co[border, 0].argmin()]]
    centre = border[np.abs(co[border, 0]) < 0.004]
    if not len(centre):
        raise ValueError("the lips of Genesis 9 could not be found")
    # Where the lips end: 40 % of the way from the front of the lip to the fold beside it,
    # which is where the lip material of Genesis 8 ends.
    skin = Surface(co, tris[~cavity])
    z = np.arange(co[centre, 2].min() - 0.03, co[centre, 2].max() + 0.03, 0.0005)
    y = face_profile(skin.tree, z)
    for name, start, way in (("upper lip", co[centre, 2].max(), 1), ("lower lip", co[centre, 2].min(), -1)):
        lip = np.flatnonzero(np.isfinite(y) & ((z - start) * way >= 0) & ((z - start) * way < 0.012))
        if not len(lip):
            raise ValueError("the lips of Genesis 9 could not be found")
        front = lip[y[lip].argmin()]
        beyond = np.flatnonzero(np.isfinite(y) & ((z - z[front]) * way > 0)
                                & ((z - z[front]) * way < 0.015))
        if not len(beyond):
            raise ValueError("the lips of Genesis 9 could not be found")
        goal = y[front] + 0.4 * (y[beyond].max() - y[front])
        past = beyond[y[beyond] >= goal]
        end = past[np.abs(z[past] - z[front]).argmin()] if len(past) else beyond[-1]
        marks[name] = np.array([0, y[end], z[end]])
    return marks, rims


def ease_up(z, low, high):
    """0 below low, 1 above high, smooth in between."""
    t = np.clip((z - low) / max(high - low, 1e-3), 0, 1)
    return t * t * (3 - 2 * t)


def bend_space(source, target, ease=1e-4):
    """3D thin-plate spline: a smooth function that carries source onto target."""
    n = len(source)
    distance = np.linalg.norm(source[:, None] - source[None], axis=2)
    side = np.c_[np.ones(n), source]
    matrix = np.zeros((n + 4, n + 4))
    matrix[:n, :n] = -distance + ease * np.eye(n)
    matrix[:n, n:], matrix[n:, :n] = side, side.T
    solved = np.linalg.lstsq(matrix, np.r_[target, np.zeros((4, 3))], rcond=None)[0]

    def move(points):
        out = np.empty((len(points), 3))
        for start in range(0, len(points), 4000):
            p = points[start:start + 4000]
            d = np.linalg.norm(p[:, None] - source[None], axis=2)
            out[start:start + 4000] = -d @ solved[:n] + np.c_[np.ones(len(p)), p] @ solved[n:]
        return out
    return move


def similarity(a, b):
    """Best move, rotation and uniform scale from points a to b."""
    ca, cb = a.mean(0), b.mean(0)
    u, d, vt = np.linalg.svd((b - cb).T @ (a - ca))
    flip = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    turn = u @ flip @ vt
    scale = (d * np.diag(flip)).sum() / max(((a - ca) ** 2).sum(), 1e-12)
    return lambda p: scale * (p - ca) @ turn.T + cb


def pieces(tris, chosen):
    """Separate islands among the chosen triangles."""
    part = tris[chosen]
    if not len(part):
        return []
    points, local = np.unique(part, return_inverse=True)
    local = local.reshape(-1, 3)
    label = np.arange(len(points))
    while True:
        low = label[local].min(1)
        fresh = label.copy()
        for k in range(3):
            np.minimum.at(fresh, local[:, k], low)
        fresh = fresh[fresh]
        if (fresh == label).all():
            return [points[label == n] for n in np.unique(label)]
        label = fresh


def fit_head(genesis, posed, body_shape, folder, turn, body_surface, neck):
    """V's head shape on the Genesis mesh. Returns all vertices; the body is unchanged."""
    co, tris = body_geometry(folder)
    outer_co, outer_tris = outer_skin(co @ turn.T, tris)
    surface = Surface(outer_co, outer_tris)
    v_marks = cyberpunk_face(folder, turn, surface)
    v_marks.update(shared_marks(surface.tree, v_marks["eye top 1"][2],
                                v_marks["upper lip"][2], v_marks["lower lip"][2]))
    g_marks, rims = genesis_face(genesis, posed)
    kinds = [str(name).lower() for name in genesis.surfaces]
    inner = np.isin(genesis.tri_surface,
                    [n for n, k in enumerate(kinds) if k in {x.lower() for x in NOT_SKIN}])
    skin = Surface(posed, genesis.tris[~inner])
    g_marks.update(shared_marks(skin.tree, g_marks["eye top 1"][2],
                                g_marks["upper lip"][2], g_marks["lower lip"][2]))
    names = [n for n in g_marks if n in v_marks]
    a = np.array([g_marks[n] for n in names])
    b = np.array([v_marks[n] for n in names])
    # The lower neck already fits from the body step, so it anchors the head.
    low, high = neck
    ring = np.flatnonzero((body_shape[:, 2] > low - 0.05) & (body_shape[:, 2] < low)
                          & (np.abs(body_shape[:, 0]) < 0.12))
    ring = ring[:: max(1, len(ring) // 40)]
    move = bend_space(np.r_[a, posed[ring]], np.r_[b, body_shape[ring]])
    part = ease_up(posed[:, 2], low, high)[:, None]
    region = np.flatnonzero(part[:, 0] > 0)
    start = body_shape.copy()
    start[region] += part[region] * (move(posed[region]) - body_shape[region])

    every = Surface(np.r_[body_surface.co, surface.co],
                    np.r_[body_surface.tris, surface.tris + len(body_surface.co)])
    skip = eye_sockets(genesis)
    skip[np.unique(genesis.tris[inner])] = True
    shape, good = wrap(start, genesis.tris, every, 14, 0.012, skip, 12, 2)
    shape = start + part * (shape - start)
    balls = []
    # Eyeballs and teeth must not be dented: move them as a whole.
    for group in (EYES, TEETH):
        ids = [n for n, k in enumerate(kinds) if k in {x.lower() for x in group}]
        for piece in pieces(genesis.tris, np.isin(genesis.tri_surface, ids)):
            if group is EYES:
                edge = rims[1 if posed[piece, 0].mean() > 0 else -1]
                shape[piece] = similarity(posed[edge], shape[edge])(posed[piece])
                balls.append(piece)
            else:
                shape[piece] = similarity(posed[piece], start[piece])(posed[piece])
    keep_lids_out(genesis, posed, shape, balls)
    face = part[:, 0] > 0.99
    gap = np.linalg.norm(every.closest(shape[face & good])[0] - shape[face & good], axis=1)
    note = f"head is off by {gap.mean() * 1000:.1f} mm, {len(names)} landmarks"
    return shape, note


def keep_lids_out(genesis, before, shape, balls):
    """Keep eyelids and sockets as far outside the eyeballs as they were."""
    for sign in (1, -1):
        mine = [p for p in balls if before[p, 0].mean() * sign > 0]
        if not mine:
            continue
        ball = max(mine, key=lambda p: np.ptp(before[p], axis=0).prod())
        old, new = (np.ptp(c[ball], axis=0) / 2 + c[ball].min(0) for c in (before, shape))
        size = np.linalg.norm(before[ball] - old, axis=1).max()
        grown = np.linalg.norm(shape[ball] - new, axis=1).max() / size
        skin = np.setdiff1d(np.arange(len(shape)), np.concatenate(balls))
        far = np.linalg.norm(before[skin] - old, axis=1)
        skin, far = skin[far < 1.5 * size], far[far < 1.5 * size]
        away = shape[skin] - new
        now = np.linalg.norm(away, axis=1)
        least = np.minimum(far, 1.02 * size) * grown
        low = now < least
        shape[skin[low]] = new + away[low] * (least[low] / np.maximum(now[low], 1e-9))[:, None]


def clean_toes(genesis, before, after, rounds=60):
    """Toes lie so close together that they get pulled onto their neighbours.

    Keep Genesis' own toes, already scaled to V, and let them continue from the foot.
    """
    column = 1 if "l_upperarm" in genesis.joints else 0
    segment_of = {row[column]: n for n, row in SEGMENTS.items() if row[column]}
    share = np.zeros(len(before))
    for bone, values in genesis.weights.items():
        if segment_for(genesis, bone, segment_of).endswith(".toe"):
            values = np.asarray(values, dtype=float)
            share[values[:, 0].astype(np.int64)] += values[:, 1]
    first, inverse = weld(genesis.co)
    edges = unique_edges(inverse[genesis.tris])
    shift = (after - before)[first]
    toes = share[first] > 0.3
    nearby = edges[toes[edges].any(1)]
    soft = shift.copy()
    for _ in range(rounds):
        soft = smooth(soft, nearby, 8)
        soft[~toes] = shift[~toes]
    return before + soft[inverse]


def build_morph(genesis, collection, rounds=24):
    """V's body and head for Genesis (DAZ frame in Blender axes, metres).

    Returns a dict: 'send' = delta in V's pose for sending clothing, 'own' = delta in
    Genesis' own pose for the slider, 'shifts' = joint shifts for the slider,
    'heel' = (foot, toe) degrees of V's raised heels, and 'notes' for the report.
    """
    joints = cyberpunk_joints(collection)
    turn = facing_turn(joints)
    co, tris = body_geometry(collection)
    target = Surface(co @ turn.T, tris)
    check_arms(target, joints, turn)
    wanted = {n: turn @ p for n, p in joints.items()}
    _column, source = genesis_joints(genesis)
    flat, raised = sole_lines(genesis.co, source), sole_lines(target.co, wanted)
    into_v, into_own = segment_transforms(source, wanted, flat, raised)
    posed, bend, _move = pose_genesis(genesis, into_v)
    final, matched = wrap(posed, genesis.tris, target, rounds)
    final = clean_toes(genesis, posed, final)
    matched &= posed[:, 2] < target.co[:, 2].max()
    # V's body ends at the neck. Above it, the Genesis face only moves along.
    top = target.co[:, 2].max()
    neck = (top - 0.03, top + 0.03)
    ring = matched & (posed[:, 2] > top - 0.05) & (posed[:, 2] < top) & (np.abs(posed[:, 0]) < 0.1)
    lift = (final[ring] - posed[ring]).mean(0) if ring.any() else np.zeros(3)
    part = ease_up(posed[:, 2], *neck)[:, None]
    final = final * (1 - part) + (posed + lift) * part
    gap = np.linalg.norm(target.closest(final[matched])[0] - final[matched], axis=1)
    notes = [f"body is off by {gap.mean() * 1000:.1f} mm, {matched.mean():.0%} matched"]

    rest, plain, move = pose_genesis(genesis, into_own)
    back = plain @ np.linalg.inv(bend)
    folder, change = head_of(collection), None
    if folder:
        try:
            shape, note = fit_head(genesis, posed, final, folder, turn, target, neck)
            change = np.einsum("nij,nj->ni", back, shape - final)
            final = shape
            notes.append(note)
        except ValueError as error:
            notes.append(f"head skipped: {error}")
    # The same shape, back in Genesis' own pose.
    rest = rest + np.einsum("nij,nj->ni", back, final - posed)
    # The slider must not move the figure: same floor, same centre.
    stay = (source["L.thigh"] + source["R.thigh"]) / 2 - (
        into_own["L.thigh"][2] + into_own["R.thigh"][2]) / 2
    stay[2] = genesis.co[:, 2].min() - rest[:, 2].min()

    def joint(bone, at):
        there = move(bone, at)
        return there + lift * ease_up(there[2], *neck) - at + stay

    face = face_shifts(genesis, change) if change is not None else {}
    shifts = {}
    for bone, at in genesis.joints.items():
        if bone in genesis.parents:  # the figure node itself stays put
            end, extra = genesis.ends.get(bone), face.get(bone, 0)
            shifts[genesis.ids[bone]] = (
                joint(bone, at) + extra, None if end is None else joint(bone, end) + extra)
    flat, raised = flat[0], raised[0]
    foot = np.mean([pitch(raised[f"{s}.foot"]) - pitch(flat[f"{s}.foot"]) for s in "LR"])
    toes = np.mean([pitch(raised[f"{s}.toe"]) - pitch(flat[f"{s}.toe"]) for s in "LR"]) - foot
    return {"send": final - genesis.co, "own": rest + stay - genesis.co, "shifts": shifts,
            "heel": (foot, toes) if foot > 8 else (25.0, -25.0), "notes": notes}


def face_shifts(genesis, change):
    """Face joints (eyes, jaw, lips) follow the part of the face they move."""
    root = next((b for b in genesis.joints if b.lower() == "head"), None)
    shifts = {}
    for bone in genesis.joints:
        above = genesis.parents.get(bone)
        while above and above != root:
            above = genesis.parents.get(above)
        values = np.asarray(genesis.weights.get(bone, ()), dtype=float)
        if not above or not len(values):
            continue
        index, weight = values[:, 0].astype(np.int64), values[:, 1] ** 2
        shift = (change[index] * weight[:, None]).sum(0) / max(weight.sum(), 1e-9)
        shifts[bone] = shift
    return shifts


# V's ears relative to the Head bone, metres: (name, sideways, back, up)
EARS = (("top", 0.0753, -0.0071, 0.0628), ("bottom", 0.0666, -0.0183, 0.0074),
        ("back", 0.0809, 0.0133, 0.0404))


# ------------------------------------------------------------- write to DAZ

def safe_name(text):
    return re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_") or "V"


def library_root(path):
    """DAZ library folder = parent of the 'data' folder that holds the figure."""
    for parent in Path(path).parents:
        if parent.name.lower() == "data":
            return parent.parent
    raise ValueError("The figure file must be inside the 'data' folder of a DAZ library.")


def formula(genesis, figure, bone, channel, slider, amount):
    """DSON formula: one bone channel follows a slider."""
    return {
        "output": f"{quote(bone)}:{figure}#{quote(bone)}?{channel}",
        "operations": [
            {"op": "push", "url": f"{quote(genesis.figure_id)}:#{slider}?value"},
            {"op": "push", "val": round(float(amount), 5)},
            {"op": "mult"}]}


def joint_formulas(genesis, figure, name, shifts):
    """Move the joints with the slider, so the figure can still be posed."""
    return [formula(genesis, figure, bone, f"{channel}/{axis}", name, value)
            for bone, points in shifts.items()
            for channel, shift in zip(("center_point", "end_point"), points) if shift is not None
            for axis, value in zip("xyz", blender_to_daz(shift)) if abs(value) >= 1e-3]


def heel_formulas(genesis, figure, name, heel):
    """Bend feet and toes. Only rotations, so the figure stays exactly where it is."""
    column, _joints = genesis_joints(genesis)
    return [formula(genesis, figure, genesis.ids[SEGMENTS[f"{side}.{part}"][column]],
                    "rotation/x", name, angle)
            for side in "LR" for part, angle in zip(("foot", "toe"), heel)]


def write_morph(figure_path, genesis, label, delta=None, shifts=None, heel=None):
    """Write one morph file.

    With shifts: the body slider. With heel: the heel slider. Otherwise the hidden morph
    that the send script uses.
    """
    figure_path = Path(figure_path)
    root = library_root(figure_path)
    hidden = shifts is None and heel is None
    name = f"CP77_{safe_name(label)}" + (SEND if hidden else "_Heels" if heel else "")
    title = f"CP77 {label}" + (" (used by CP77 Send)" if hidden else " Heels" if heel else "")
    path = figure_path.parent / "Morphs" / VENDOR / "Body" / f"{name}.dsf"
    asset = "/" + quote(path.relative_to(root).as_posix())
    figure = genesis.url or "/" + quote(figure_path.relative_to(root).as_posix())
    if delta is None:
        values = [[0, 0, 0, 0]]
    else:
        cm = blender_to_daz(delta)
        used = np.flatnonzero(np.abs(cm).max(1) > 1e-4)
        values = [[int(i), *(round(float(v), 5) for v in cm[i])] for i in used]
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    formulas = {}
    if heel:
        formulas["formulas"] = heel_formulas(genesis, figure, name, heel)
    elif shifts:
        formulas["formulas"] = joint_formulas(genesis, figure, name, shifts)
    document = {
        "file_version": "0.6.0.0",
        "asset_info": {
            "id": asset, "type": "modifier",
            "contributor": {"author": AUTHOR, "email": "", "website": AUTHOR_URL},
            "revision": "1.0", "modified": now,
        },
        "modifier_library": [{
            "id": name, "name": name,
            "parent": f"{figure}#{quote(genesis.geometry_id)}",
            "presentation": {
                "type": "Modifier/Pose" if heel else "Modifier/Shape", "label": title, "description": "",
                "icon_large": "", "colors": [[0.35, 0.35, 0.35], [1, 1, 1]],
            },
            "channel": {
                "id": "value", "type": "float", "name": name, "label": title,
                "visible": not hidden, "auto_follow": not heel, "clamped": True,
                "value": 0, "min": 0, "max": 2 if heel else 1,
                "display_as_percent": True, "step_size": 0.01,
            },
            "region": "Actor", "group": "/CP77",
            "morph": {
                "vertex_count": len(genesis.co),
                "deltas": {"count": len(values), "values": values},
            },
            **formulas,
        }],
        "scene": {"modifiers": [{"id": f"{name}-1", "url": f"#{name}"}]},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, separators=(",", ":")), encoding="utf-8")
    for old in ("_Kirim", "_Kepala", "_Head"):  # names used before 4.1
        (path.parent / f"CP77_{safe_name(label)}{old}.dsf").unlink(missing_ok=True)
    return path


# ------------------------------------------------------ DAZ clothing to Cyberpunk

def evaluated_copy(obj):
    """The mesh as seen in the viewport, but without subdivision."""
    heavy = [m for m in obj.modifiers if m.type in {"SUBSURF", "MULTIRES"} and m.show_viewport]
    for modifier in heavy:
        modifier.show_viewport = False
    try:
        graph = bpy.context.evaluated_depsgraph_get()
        graph.update()
        final = obj.evaluated_get(graph)
        mesh = bpy.data.meshes.new_from_object(final, depsgraph=graph)
        mesh.transform(final.matrix_world)
        if final.matrix_world.determinant() < 0:
            mesh.flip_normals()
    finally:
        for modifier in heavy:
            modifier.show_viewport = True
    return mesh


def decimated(mesh, ratio):
    obj = bpy.data.objects.new("cp77_tmp", mesh)
    bpy.context.scene.collection.objects.link(obj)
    modifier = obj.modifiers.new("Decimate", "DECIMATE")
    modifier.ratio = ratio
    modifier.use_collapse_triangulate = True
    graph = bpy.context.evaluated_depsgraph_get()
    graph.update()
    out = bpy.data.meshes.new_from_object(obj.evaluated_get(graph), depsgraph=graph)
    bpy.data.objects.remove(obj)
    bpy.data.meshes.remove(mesh)
    return out


def split_by_material(mesh):
    """One mesh per material in use."""
    used = sorted({p.material_index for p in mesh.polygons})
    if len(used) < 2:
        return [mesh]
    parts = []
    for slot in used:
        part = mesh.copy()
        bm = bmesh.new()
        bm.from_mesh(part)
        bmesh.ops.delete(
            bm, geom=[f for f in bm.faces if f.material_index != slot], context="FACES")
        bm.to_mesh(part)
        bm.free()
        material = mesh.materials[slot] if slot < len(mesh.materials) else None
        part.materials.clear()
        if material:
            part.materials.append(material)
        for polygon in part.polygons:
            polygon.material_index = 0
        parts.append(part)
    bpy.data.meshes.remove(mesh)
    return parts


def keep_faces(mesh, keep):
    """Remove every face that is not marked in keep; weights and shape keys stay."""
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if not keep[f.index]], context="FACES")
    bm.to_mesh(mesh)
    bm.free()


def split_garment(garment, chosen, name, rest_name):
    """Move the chosen faces ({object: flags}) to a garment of their own."""
    if not any(flags.any() for flags in chosen.values()):
        raise ValueError("Nothing is selected. In Edit Mode, select the faces of one part "
                         "(L selects connected faces).")
    if all(flags.all() for flags in chosen.values()):
        raise ValueError("Everything is selected. Select only the part to split off.")
    if safe_name(name).lower() == safe_name(rest_name).lower():
        raise ValueError("Give the two parts different names.")
    if garment.get("cp77_auto"):
        sync_colors(garment)
    other = bpy.data.collections.new(f"{safe_name(name)}_CP77")
    bpy.context.scene.collection.children.link(other)
    for key in garment.keys():
        if key.startswith("cp77_") and key != "cp77_built":
            other[key] = garment[key]
    rig = armature_of(garment)
    new_rig = rig.copy()
    new_rig.data = rig.data.copy()
    other.objects.link(new_rig)
    for obj, flags in chosen.items():
        if flags.any():
            part = obj.copy()
            part.data = obj.data.copy()
            other.objects.link(part)
            part.parent = new_rig
            part.matrix_parent_inverse = obj.matrix_parent_inverse.copy()
            for modifier in part.modifiers:
                if modifier.type == "ARMATURE":
                    modifier.object = new_rig
            keep_faces(part.data, flags)
        if flags.all():
            bpy.data.objects.remove(obj)
        else:
            keep_faces(obj.data, ~flags)
    if garment.cp77_colors:
        copy_colors(garment, other)
    for collection, title in ((garment, rest_name), (other, name)):
        label_garment(collection, title)
        collection.name = f"{safe_name(title)}_CP77"
        for number, obj in enumerate(body_meshes(collection)):
            obj.name = f"submesh_{number:02d}_LOD_1"
    bpy.context.view_layer.update()
    return other


def clean_layers(mesh):
    """Keep one UV map; remove colour attributes from DAZ."""
    keep = next((layer.name for layer in mesh.uv_layers if layer.active_render), None)
    for name in [layer.name for layer in mesh.uv_layers if layer.name != keep]:
        mesh.uv_layers.remove(mesh.uv_layers[name])
    if keep:
        mesh.uv_layers[keep].name = "UVMap"
    for name in [a.name for a in mesh.color_attributes]:
        mesh.color_attributes.remove(mesh.color_attributes[name])


def crumpled(rest, moved, faces):
    """Vertices where the fabric got creases or was torn apart, compared with rest."""
    pairs = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(faces)), 3)
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    pairs, owner = pairs[order], owner[order]
    twin = np.flatnonzero((pairs[1:] == pairs[:-1]).all(1))

    def bend(co):  # cosine between the two faces at each shared edge
        a, b, c = (co[faces[:, k]] for k in range(3))
        flat = unit(np.cross(b - a, c - a))
        return (flat[owner[twin]] * flat[owner[twin + 1]]).sum(1)

    before, after = (np.linalg.norm(co[pairs[:, 0]] - co[pairs[:, 1]], axis=1)
                     for co in (rest, moved))
    # tiny edges change length easily without being visible
    torn = (after > 2.2 * before) & (after - before > 0.002)
    creased = twin[np.degrees(np.arccos(np.clip(bend(moved), -1, 1)))
                   - np.degrees(np.arccos(np.clip(bend(rest), -1, 1))) > 40]
    bad = np.zeros(len(rest), dtype=bool)
    bad[pairs[torn].ravel()] = True
    bad[pairs[creased].ravel()] = True
    return bad


# ------------------------------------------------- chains, beads, buckles and cords

RELAX = 300  # rounds that give hard pieces their edge lengths back (engine: about 0.3 s per 200k edges)
THICK = 0.003  # metres of volume per area (half the thickness of a bone): more is not cloth
ROUND = 0.15  # bend of the surface times its thickness: bones and horns ~0.35, thick leather ~0.05
KIND = {"now": None}  # "TIGHT" or "DRESS": the clothing type of the job being built


def garment_kind(garment):
    """'TIGHT' or 'DRESS' of a garment (collection)."""
    kind = garment.get("cp77_kind_set") if garment else None
    return kind if kind in ("TIGHT", "DRESS") else "TIGHT"


def dress_mode():
    if KIND["now"]:
        return KIND["now"] == "DRESS"
    try:
        return bpy.context.scene.cp77_bridge.kind == "DRESS"
    except AttributeError:
        return False


def roundness(start, faces, part, count, volume, area):
    """Per part: how round its cross-section is. A bone or horn bends as much as it is thick; cloth,
    even thick leather with its back side modelled, is a flat sheet."""
    normals = vertex_normals(start, faces)
    edges = unique_edges(faces)
    bend = (np.linalg.norm(normals[edges[:, 0]] - normals[edges[:, 1]], axis=1)
            / np.maximum(np.linalg.norm(start[edges[:, 0]] - start[edges[:, 1]], axis=1), 1e-9))
    owner = part[edges[:, 0]]
    order = np.argsort(owner, kind="stable")
    owner, bend = owner[order], bend[order]
    cuts = np.searchsorted(owner, np.arange(count + 1))
    middle = np.array([np.median(bend[cuts[k]:cuts[k + 1]]) if cuts[k + 1] > cuts[k] else 0.0
                       for k in range(count)])
    return middle * volume / np.maximum(area, 1e-9)


class SmallParts:
    """Chain links, beads, buttons, cords and other parts that are not fabric.

    Fabric may bend at every vertex. These parts have to keep their shape, and a chain has to
    move as one piece, or its links fall apart.
    """
    LINK, CORD, NEAR = 0.05, 0.05, 0.02  # metres: longest link, girth of a cord, reach
    SOLID = 0.45  # longest solid ornament, such as a bone, a horn or a thick choker

    def __init__(self, co, tris, hard=None):
        """hard: the garment is carved (bones, armour). None: decided from the shape."""
        first, self.inverse = weld(co)
        self.start, self.first = co[first], first
        faces = proper(self.inverse[tris])
        label = connected(len(first), unique_edges(faces))
        names, self.part = np.unique(label, return_inverse=True)
        self.part = self.part.reshape(-1)
        low, high = np.full((len(names), 3), np.inf), np.full((len(names), 3), -np.inf)
        np.minimum.at(low, self.part, self.start)
        np.maximum.at(high, self.part, self.start)
        long = np.linalg.norm(high - low, axis=1)
        a, b, c = (self.start[faces[:, k]] for k in range(3))
        area = np.bincount(self.part[faces[:, 0]], np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2,
                           minlength=len(names))
        edge = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        width = np.int64(len(self.start)) + 1
        key, uses = np.unique(edge[:, 0].astype(np.int64) * width + edge[:, 1], return_counts=True)
        open_part = np.zeros(len(names), bool)
        open_part[self.part[(key[uses == 1] // width).astype(np.int64)]] = True
        self.rigid = (long < self.LINK) & ~open_part | (long < 0.02)
        cord = ~self.rigid & ~open_part & (area < self.CORD * long)
        # Closed, not wrapped around the body: a carved piece, not fabric. It may bend a little
        # with the body, but must not stretch where the body changes shape under it.
        volume = np.abs(np.bincount(self.part[faces[:, 0]], np.einsum("ij,ij->i", a, np.cross(b, c)) / 6,
                                    minlength=len(names)))
        # closed and slim, or thick and round (a bone winding around the body is long but thick;
        # leather with its back side modelled is thick too, but flat)
        bulky = ~self.rigid & ~open_part & (volume > THICK * np.maximum(area, 1e-9))
        if bulky.any() and dress_mode():  # thick leather is in dresses
            bulky &= roundness(self.start, faces, self.part, len(names), volume, area) > ROUND
        carved = ~self.rigid & ~open_part & (area < 0.2 * np.maximum(long, 1e-6)) | bulky
        if hard is None:  # mostly thick round pieces: a skeleton, horns
            hard = bool((bulky if dress_mode() else carved)[self.part].mean() >= 0.5)
        self.hard = hard
        # A hard garment keeps every carved piece in shape, also one that reaches around the body.
        solid = carved & ((long < self.SOLID) | hard)
        self.solid, self.carved = int(solid.sum()), solid
        self.mine = np.flatnonzero((self.rigid | cord | solid)[self.part])
        if not len(self.mine):
            return
        if hard:  # the edges of the carved pieces, to keep their lengths
            inside = np.zeros(len(first), bool)
            inside[self.mine] = True
            both = unique_edges(faces)
            both = both[inside[both[:, 0]] & inside[both[:, 1]]]
            self.edges = both
            self.rest = np.linalg.norm(self.start[both[:, 0]] - self.start[both[:, 1]], axis=1)
        # Everything is averaged over cells of a few millimetres, across the gaps between links.
        cell = np.round(self.start[self.mine] / 0.004).astype(np.int64)
        cell -= cell.min(0)
        span = cell.max(0) + 1  # one number per cell, in the same order as the rows
        _, self.cell = np.unique((cell[:, 0] * span[1] + cell[:, 1]) * span[2] + cell[:, 2], return_inverse=True)
        self.cell = self.cell.reshape(-1)
        self.count = np.bincount(self.cell)
        centre = self.mean(self.start[self.mine])
        reach = self.NEAR * 0.999
        pairs, crowded = [], np.arange(len(centre))
        if engine():  # cells within reach of every cell, all at once
            first, second, away = close_pairs(centre, reach)
            pairs, crowded = [(first, second, 1 - (away / self.NEAR) ** 2)], []
        if len(crowded):
            tree = KDTree(len(centre))
            for number, place in enumerate(centre):
                tree.insert(Vector(place), number)
            tree.balance()
            found = [(number, other, 1 - (away / self.NEAR) ** 2) for number in crowded
                     for _co, other, away in tree.find_range(Vector(centre[number]), reach)]
            pairs.append(tuple(np.array([f[k] for f in found]) for k in range(3)))
        self.a, self.b = (np.concatenate([p[k] for p in pairs]).astype(np.int64) for k in (0, 1))
        self.share = np.concatenate([p[2] for p in pairs]) ** 2
        if engine():  # the same pairs in rows, for the engine's spread
            order = np.argsort(self.a, kind="stable")
            self.rows = (*neighbour_rows(len(centre), self.a, self.b),
                         np.ascontiguousarray(self.share[order], dtype=np.float64))
        if engine():  # the cells around every vertex, all at once
            index, near = nearest_points(centre, self.start[self.mine], 6, 0.004)
            share = np.where(index >= 0, np.exp(-(np.maximum(near, 0) / 0.004) ** 2), 0.0)
            self.reach = (np.maximum(index, 0).astype(np.int64), share)
        else:
            tree = KDTree(len(centre))
            for number, place in enumerate(centre):
                tree.insert(Vector(place), number)
            tree.balance()
            self.reach = []
            for place in self.start[self.mine]:
                found = tree.find_n(Vector(place), 6)
                near = np.array([item[2] for item in found])
                share = np.exp(-(near / 0.004) ** 2)
                self.reach.append(([item[1] for item in found] + [0] * (6 - len(found)),
                                   list(share) + [0.0] * (6 - len(found))))
            self.reach = (np.array([row[0] for row in self.reach]),
                          np.array([row[1] for row in self.reach]))
        self.reach[1][:] /= self.reach[1].sum(1, keepdims=True)

    def mean(self, values):
        return np.stack([np.bincount(self.cell, values[:, k]) for k in range(values.shape[1])],
                        axis=1) / self.count[:, None]

    def spread(self, values, rounds=10):
        """Values per vertex of these parts -> the same, even along the whole chain."""
        cells = self.mean(values)
        if getattr(self, "rows", None) is not None and engine():
            start, after, share = self.rows
            cells = np.ascontiguousarray(cells, dtype=np.float64)
            engine().cp77_spread(len(cells), cells.shape[1], start.ctypes.data, after.ctypes.data,
                                 share.ctypes.data, cells.ctypes.data, int(rounds))
            return (cells[self.reach[0]] * self.reach[1][..., None]).sum(1)
        total = np.bincount(self.a, self.share, minlength=len(cells))[:, None]
        for _ in range(rounds):
            cells = np.stack([np.bincount(self.a, self.share * cells[self.b, k], minlength=len(cells))
                              for k in range(cells.shape[1])], axis=1) / total
        return (cells[self.reach[0]] * self.reach[1][..., None]).sum(1)

    def links(self, carved=False):
        """The vertices of every rigid part (carved: also every solid ornament)."""
        whole = self.rigid | self.carved if carved else self.rigid
        here = self.mine[whole[self.part[self.mine]]]
        order = here[np.argsort(self.part[here], kind="stable")]
        return np.split(order, np.flatnonzero(np.diff(self.part[order])) + 1) if len(order) else []

    def stiff(self, place, carved=False):
        """Put the links back in shape: each one is only moved and turned."""
        for link in self.links(carved):
            old, new = self.start[link], place[link]
            middle, now = old.mean(0), new.mean(0)
            u, size, v = np.linalg.svd((old - middle).T @ (new - now))
            turn = np.eye(3)
            if size[1] > 1e-12:
                flip = np.diag([1, 1, np.sign(np.linalg.det(u @ v))])
                turn = u @ flip @ v
            place[link] = (old - middle) @ turn + now
        return place

    def relax(self, place, rounds=30):
        """Give the edges of hard pieces their own length back, a little at a time."""
        edges = getattr(self, "edges", None)
        if edges is None or not len(edges):
            return place
        if engine():
            place = np.ascontiguousarray(place, dtype=np.float64)
            a = np.ascontiguousarray(edges[:, 0], dtype=np.int32)
            b = np.ascontiguousarray(edges[:, 1], dtype=np.int32)
            rest = np.ascontiguousarray(self.rest, dtype=np.float64)
            engine().cp77_relax(len(place), len(a), a.ctypes.data, b.ctypes.data, rest.ctypes.data,
                                place.ctypes.data, int(rounds))
            return place
        a, b, rest, count = edges[:, 0], edges[:, 1], self.rest, len(place)
        many = np.maximum(np.bincount(a, minlength=count) + np.bincount(b, minlength=count), 1)[:, None]
        for _ in range(rounds):
            line = place[b] - place[a]
            long = np.linalg.norm(line, axis=1)
            fix = line * (0.5 * (long - rest) / np.maximum(long, 1e-12))[:, None]
            step = np.stack([np.bincount(a, fix[:, k], count) - np.bincount(b, fix[:, k], count)
                             for k in range(3)], axis=1)
            place = place + 0.9 * step / many
        return place

    def keep(self, moved, body=None, gap=0.0, carved=False):
        """Correct a change of shape. body: lift the parts that ended up below gap.
        carved: solid ornaments (bones, horns) also move as one piece instead of bending."""
        if not len(self.mine):
            return moved
        hard = self.hard
        place = moved[self.first].copy()
        place[self.mine] = self.start[self.mine] + self.spread((place - self.start)[self.mine],
                                                               40 if hard else 10)
        place = self.stiff(place, carved)
        place = self.relax(place, RELAX) if hard else place
        for _ in range(12 if hard else 3) if body else ():
            away, _hit, outward = body.signed(place[self.mine])
            short = np.clip(gap - away, 0, 0.02)
            if short.max() < 2e-4:
                break
            need = np.zeros(len(self.count))
            np.maximum.at(need, self.cell, short)
            wide = np.zeros_like(need)
            np.maximum.at(wide, self.a, need[self.b] * np.minimum(1, 1.6 * self.share))
            lift = self.spread(outward * wide[self.cell][:, None], 6 if hard else 3)
            place[self.mine] += lift
            place = self.stiff(place, carved)
            place = self.relax(place, RELAX // 3) if hard else place
        result = moved.copy()
        touched = np.zeros(len(self.start), bool)
        touched[self.mine] = True
        touched = touched[self.inverse]
        result[touched] = place[self.inverse][touched]
        return result

    def weights(self, table):
        """The same weights for a whole link, and nearly the same for its neighbours."""
        if not len(self.mine):
            return table
        rows = table[self.first].copy()
        rows[self.mine] = self.spread(rows[self.mine])
        for link in self.links():
            rows[link] = rows[link].mean(0)
        rows[self.mine] = limit_weights(rows[self.mine])
        result = table.copy()
        touched = np.zeros(len(self.start), bool)
        touched[self.mine] = True
        touched = touched[self.inverse]
        result[touched] = rows[self.inverse][touched]
        return result


def lighter(meshes, budget):
    """Fewer vertices. Small parts such as chain links lose fewer, fabric can spare more."""
    kept, fabric, small = [], 0, 0
    for mesh in meshes:
        co = np.array([v.co for v in mesh.vertices])
        mesh.calc_loop_triangles()
        tris = np.array([t.vertices for t in mesh.loop_triangles])
        parts = SmallParts(co, tris)
        flags = np.zeros(len(parts.start), bool)
        flags[parts.mine] = True
        flags = flags[parts.inverse]
        kept.append(flags)
        small += int(flags.sum())
        fabric += int((~flags).sum())
    if small:
        small_ratio = min(1, max(budget - fabric, 0.6 * budget) / small)
        fabric_ratio = min(1, (budget - small * small_ratio) / fabric) if fabric else 1
    else:
        small_ratio, fabric_ratio = 1, budget / fabric
    out = []
    for mesh, flags in zip(meshes, kept):
        pieces = []
        for which, ratio in ((~flags, fabric_ratio), (flags, small_ratio)):
            if not which.any():
                continue
            piece = mesh.copy()
            keep_faces(piece, np.array([which[p.vertices[0]] for p in piece.polygons], bool))
            pieces.append(decimated(piece, ratio) if ratio < 0.999 else piece)
        if len(pieces) == 2:
            bm = bmesh.new()
            for piece in pieces:
                bm.from_mesh(piece)
            bm.to_mesh(pieces[0])
            bm.free()
            bpy.data.meshes.remove(pieces.pop())
        bpy.data.meshes.remove(mesh)
        out.append(pieces[0])
    return out


def calm(rest, moved, tris, body=None):
    """Smooth the movement where it crumpled the fabric. Returns (positions, vertices changed).

    The shape of the fabric comes from rest, so seams and folds that belong there stay.
    Each damaged spot is judged on its own and only changed when that removes the creases
    and does not push the fabric into the body.
    """
    first, inverse = weld(rest)
    faces = inverse[tris]
    faces = proper(faces)
    edges = unique_edges(faces)
    if not len(edges):
        return moved, 0
    start = rest[first]
    move = np.stack([np.bincount(inverse, (moved - rest)[:, k]) for k in range(3)], axis=1)
    move /= np.bincount(inverse)[:, None]
    changed = np.zeros(len(start), dtype=bool)
    step = np.median(np.linalg.norm(start[edges[:, 0]] - start[edges[:, 1]], axis=1))
    bad = crumpled(start, start + move, faces)
    for reach in (0.006, 0.012, 0.025, 0.04):
        if not bad.any():
            break
        area = bad.copy()
        for _ in range(int(np.clip(reach / max(step, 1e-4), 1, 40))):
            area[edges[area[edges].any(1)].ravel()] = True
        spot = connected(len(start), edges[area[edges].all(1)])
        trial = fill_smooth(move, edges, area)
        still = crumpled(start, start + trial, faces)
        # a new crease just outside the spot counts too
        halo = spot.copy()
        for side, other in ((0, 1), (1, 0)):
            rim = area[edges[:, side]] & ~area[edges[:, other]]
            halo[edges[rim, other]] = spot[edges[rim, side]]
        old = np.bincount(halo[bad], minlength=len(start))
        new = np.bincount(halo[still], minlength=len(start))
        good = area & (new[spot] <= 0.3 * old[spot])
        if body and good.any():
            where = np.flatnonzero(good)
            deep, deeper = np.zeros(len(start)), np.zeros(len(start))
            for depth, shift in ((deep, move), (deeper, trial)):
                np.maximum.at(depth, spot[where],
                              -body.signed(start[where] + shift[where])[0])
            good &= deeper[spot] <= np.maximum(deep[spot], 0.006)
        move[good] = trial[good]
        changed |= good
        bad = crumpled(start, start + move, faces)
    if not changed.any():
        return moved, 0
    result = moved.copy()
    touched = changed[inverse]
    result[touched] = rest[touched] + move[inverse][touched]
    return result, int(changed.sum())


def turns(before, after, tris):
    """How far the skin around each vertex rotated between two shapes."""
    edges = unique_edges(tris)
    a, b = np.concatenate([edges, edges[:, ::-1]]).T
    old, new = before[b] - before[a], after[b] - after[a]
    spread = np.stack([np.bincount(a, old[:, i] * new[:, j], minlength=len(before))
                       for i in range(3) for j in range(3)], axis=1)
    spread = smooth(spread, edges, 2).reshape(-1, 3, 3)
    u, _size, vt = np.linalg.svd(spread)
    flip = np.ones((len(before), 3))
    flip[:, 2] = np.sign(np.linalg.det(np.einsum("nji,nkj->nik", vt, u)))
    return np.einsum("nji,nj,nkj->nik", vt, flip, u)


def refit(rest, tris, figure, target, figure_tris):
    """Move clothing from one body shape to another with the same vertices.

    Every point follows all the skin around it instead of only the nearest point, so
    neighbours can not be sent to opposite sides of a gap.
    """
    first, inverse = weld(rest)
    start, faces = rest[first], inverse[tris]
    edges = unique_edges(faces)
    keep, back = weld(figure)
    old, new, skin_tris = figure[keep], target[keep], back[figure_tris]
    used = np.unique(skin_tris)
    tree = KDTree(len(used))
    for number, index in enumerate(used):
        tree.insert(Vector(old[index]), int(index))
    tree.balance()
    turned = turns(old, new, skin_tris)
    skin_normal, normal = vertex_normals(old, skin_tris), vertex_normals(start, faces)
    count = min(24, len(used))
    near = np.empty((len(start), count), dtype=np.int64)
    away = np.empty((len(start), count))
    for number, place in enumerate(start):
        for slot, (_co, index, distance) in enumerate(tree.find_n(Vector(place), count)):
            near[number, slot], away[number, slot] = index, distance
    reach = 0.006 + 0.5 * away[:, :1]
    facing = np.einsum("nki,ni->nk", skin_normal[near], normal)
    share = np.exp(-(away ** 2 - away[:, :1] ** 2) / (2 * reach ** 2)) * (0.05 + facing ** 2)
    share /= share.sum(1, keepdims=True)
    moved = new[near] + np.einsum("nkij,nkj->nki", turned[near], start[:, None] - old[near])
    move = (moved * share[:, :, None]).sum(1) - start

    was, is_now = Surface(old, skin_tris), Surface(new, skin_tris)
    gap = was.signed(start)[0]
    loose = np.clip((np.abs(gap) - 0.02) / 0.05, 0, 1)[:, None]
    move = move * (1 - loose) + smooth(move, edges, 60) * loose
    for _ in range(2):  # keep the distance to the skin
        distance, _hit, outward = is_now.signed(start + move)
        lost = np.clip(gap - distance, -0.015, 0.015)[:, None] * (1 - loose)
        outward = unit(smooth(outward, edges, 6))
        move = move + smooth(outward * lost, edges, 3)
    moved = calm(start, start + move, faces, is_now)[0]
    return SmallParts(start, faces).keep(moved, is_now, 0.0003)[inverse]


def connected(count, edges):
    """Label per vertex: the lowest vertex number it is connected to."""
    label = np.arange(count)
    while len(edges):
        low = np.minimum(label[edges[:, 0]], label[edges[:, 1]])
        before = label.copy()
        np.minimum.at(label, edges[:, 0], low)
        np.minimum.at(label, edges[:, 1], low)
        label = label[label]
        if (label == before).all():
            break
    return label


def fill_smooth(values, edges, area, rounds=600):
    """Replace the values inside an area by a smooth transition between its borders."""
    inner = edges[area[edges].any(1)]
    nodes, local = np.unique(inner, return_inverse=True)
    local = local.reshape(-1, 2)
    i = np.concatenate([local[:, 0], local[:, 1]])
    j = np.concatenate([local[:, 1], local[:, 0]])
    free = area[nodes]
    if free.all():  # no border left: use the average movement
        out = values.copy()
        out[nodes] = np.median(values[nodes], axis=0)
        return out
    degree = np.bincount(i, minlength=len(nodes))[:, None]
    now = values[nodes].copy()
    now[free] = np.median(now[~free], axis=0)
    lib = engine()
    if lib and now.ndim == 2:
        start, after = neighbour_rows(len(nodes), i, j)
        now = np.ascontiguousarray(now, dtype=np.float64)
        loose = np.ascontiguousarray(free, dtype=np.uint8)
        lib.cp77_fill(len(nodes), now.shape[1], start.ctypes.data, after.ctypes.data, now.ctypes.data,
                      loose.ctypes.data, int(rounds), 1e-6)
        out = values.copy()
        out[nodes] = now
        return out
    previous = now.copy()
    for number in range(rounds):
        mean = np.stack([np.bincount(i, now[j, k], minlength=len(nodes))
                         for k in range(now.shape[1])], axis=1) / degree
        pace = min(0.97, number / (number + 3))  # momentum: converges in far fewer rounds
        after = now.copy()
        after[free] = (mean + pace * (now - previous) * 0.9)[free]
        previous, now = now, after
        if np.abs(now - previous).max() < 1e-6:
            break
    out = values.copy()
    out[nodes] = now
    return out


def push_out(co, tris, body, gap, rounds=10, depth=0.02):
    """Move clothing that pokes slightly through the skin out again (up to depth)."""
    first, inverse = weld(co)
    start = co[first]
    faces = inverse[tris]
    edges = unique_edges(faces)
    samples = Samples(len(start), edges, faces)
    delta = np.zeros_like(start)
    distance = normal = None
    moved = 0.0  # how far any point went since its distance was last measured
    for n in range(rounds):
        points = samples.at(start + delta)
        if distance is None:
            distance, _hit, normal = body.signed(points)
        else:  # a point moves at most `moved`, so far points cannot need a push yet
            near = np.flatnonzero((distance < gap + moved) & (distance > -depth - moved))
            if len(near):
                distance[near], _hit, normal[near] = body.signed(points[near])
        short = np.where(distance > -depth, np.maximum(gap - distance, 0), 0)
        if short.max(initial=0) < 1e-5:
            break
        # Between two skin surfaces that face each other, such as the buttocks, the skin
        # normals fight. Their average points out of the gap.
        steady = unit(smooth(normal[:len(start)], edges, 8))
        steady = np.concatenate([steady, unit(steady[edges].mean(1)), unit(steady[faces].mean(1))])
        along = (steady * normal).sum(1)
        away = steady * (short / np.maximum(along, 0.5))[:, None]
        push = samples.to_vertices(away, short)
        if n < rounds - 2:
            spread = smooth(push, edges, 2)
            longer = np.linalg.norm(spread, axis=1) > np.linalg.norm(push, axis=1)
            push = np.where(longer[:, None], spread, push)
        delta += push
        moved += float(np.linalg.norm(push, axis=1).max(initial=0))
    points = samples.at(start + delta)
    if distance is None:
        distance = body.signed(points)[0]
    else:
        near = np.flatnonzero((distance < gap + moved) & (distance > -depth - moved))
        if len(near):
            distance[near] = body.signed(points[near])[0]
    left = int(((distance > -depth) & (distance < -1e-4)).sum())
    return (start + delta)[inverse], left


# Fabric is stretched over hollows of the body instead of sinking into them, except these.
TIGHT_WORDS = ("bra|bralette|panty|panties|pantie|thong|brief|underwear|lingerie|bikini|knickers|"
               "stocking|tights|sock|pantyhose|leggings|glove|pasties")
LIMB = re.compile(r"(Left|Right)(Shoulder|Arm|ForeArm|Hand\w*|Leg|Foot|ToeBase)|Neck1?|Head")
HOLLOWS = {}


def is_tight(name):
    words = " ".join(re.findall("[A-Z]?[a-z]+|[A-Z]+", name)).lower()
    return bool(re.search(rf"\b({TIGHT_WORDS})s?\b", words))


def main_bone(name):
    """The bone of the main chain that a helper bone belongs to."""
    for _ in range(8):
        if not name or name in SPINE or re.fullmatch(
                r"(Left|Right)(Shoulder|Arm|ForeArm|Hand\w*|UpLeg|Leg|Foot|ToeBase)", name):
            return name
        name = bone_parent(name)
    return name


def hollow_lift(skin, radius=0.06, most=0.04):
    """How far the skin of the torso has to be lifted along its normal to close its hollows.

    A ball is set on the skin from outside. Where it touches skin elsewhere, such as the other
    breast or buttock, it is lifted until it rests on both; fabric under tension spans the
    hollow in the same way. Skin facing back (an arm, the other thigh) does not count.
    """
    surface = skin.surface
    known = (len(surface.co), round(float(surface.co.sum()), 4))
    if HOLLOWS.get("key") != known:
        limbs = [n for n, name in enumerate(skin.names) if LIMB.fullmatch(main_bone(name) or "")]
        free = np.clip(1 - skin.weights[:, limbs].sum(1), 0, 1) if limbs else np.ones(len(surface.co))
        lift = np.zeros(len(surface.co))
        for i in np.flatnonzero(free > 0.05):
            point, normal, rise = surface.co[i], surface.normals[i], 0.0
            for _ in range(10):
                hit, facing, _face, away = surface.tree.find_nearest(Vector(point + normal * (radius + rise)))
                if hit is None or away >= radius - 1e-4 or np.dot(facing, normal) < 0:
                    break
                rise += radius - away
                if rise >= most:
                    break
            lift[i] = min(rise, most) * free[i]
        HOLLOWS.update(key=known, lift=smooth(lift[:, None], surface.edges, 4)[:, 0])
    return HOLLOWS["lift"]


def span_hollows(co, tris, skin, amount, gap):
    """Clothing that sinks into a hollow of the body is lifted to span it."""
    lift = hollow_lift(skin) * amount
    if lift.max(initial=0) < 0.001:
        return co
    first, inverse = weld(co)
    start, edges = co[first], unique_edges(inverse[tris])
    distance, _hit, normal = skin.surface.signed(start)
    _hit, corner, bary, _normal = skin.surface.closest(start)
    wanted = (lift[corner] * bary).sum(1)
    rise = np.where((distance > -0.01) & (distance < wanted + 0.01),
                    np.maximum(wanted + gap - distance, 0), 0)
    # Neighbours that rise unevenly would crease the fabric.
    rise = np.maximum(rise, smooth(rise[:, None], edges, 4)[:, 0])
    return (start + normal * rise[:, None])[inverse]


# V's neck and head belong to the head mesh, so a body has no skin and only one bone there.
NECK_BONES = {  # bones of the game's rig as imported by Blender, facing +Y
    "Neck": ((0, 1, 0, 0), (0.342542, 0, 0.939503, -0.076475), (0.939503, 0, -0.342542, 1.508661)),
    "Neck1": ((0, 1, 0, 0), (0.197963, 0, 0.980209, -0.054785), (0.980209, 0, -0.197963, 1.568153)),
    "Head": ((0, 1, 0, 0), (0, 0, 1, -0.040332), (1, 0, 0, 1.639715)),
}
# Measured on V: distance in 0.1 mm from a line 11.5 mm in front of the Neck bone to the skin.
# Rows go up by 10 mm from the bone, columns from the throat to the nape by 15 degrees. 0: body.
NECK_ROUND = np.array((
    (512, 540, 550, 590, 665, 0, 0, 0, 0, 834, 671, 571, 531),
    (492, 512, 526, 549, 610, 745, 0, 0, 952, 766, 622, 528, 493),
    (488, 504, 516, 528, 563, 641, 824, 935, 838, 692, 564, 478, 448),
    (506, 511, 517, 519, 530, 569, 670, 764, 718, 603, 494, 425, 403),
    (547, 532, 526, 520, 512, 524, 568, 610, 589, 507, 426, 377, 361),
    (595, 563, 541, 528, 507, 498, 505, 512, 486, 423, 368, 333, 322),
    (649, 602, 561, 544, 513, 484, 469, 450, 415, 364, 319, 292, 283),
    (719, 657, 590, 562, 523, 476, 441, 407, 363, 315, 276, 253, 246))) / 1e4
# Weights of V's head in percent for Neck, Neck1 and Head; the rest belongs to the chest.
# Rows go up by 10 mm from 15 mm below the bone, columns from the throat to the nape by 30 degrees.
NECK_BEND = np.array((
    ((10, 0, 0), (21, 0, 0), (20, 0, 0), (13, 0, 0), (5, 0, 0), (7, 0, 0), (6, 0, 0)),
    ((14, 1, 0), (21, 0, 0), (20, 0, 0), (12, 0, 0), (12, 1, 0), (10, 0, 0), (17, 0, 0)),
    ((22, 5, 0), (21, 3, 0), (21, 1, 0), (20, 4, 0), (15, 3, 0), (15, 1, 0), (27, 0, 0)),
    ((25, 9, 0), (24, 7, 0), (31, 4, 0), (24, 7, 0), (8, 1, 0), (23, 2, 0), (39, 3, 0)),
    ((27, 14, 1), (27, 10, 2), (38, 8, 1), (15, 5, 0), (13, 5, 0), (33, 5, 0), (46, 6, 0)),
    ((30, 18, 1), (28, 14, 5), (41, 16, 3), (27, 15, 1), (22, 10, 0), (42, 11, 0), (49, 13, 0)),
    ((31, 23, 3), (27, 19, 10), (36, 27, 7), (33, 29, 3), (30, 21, 1), (47, 19, 0), (50, 20, 1)),
    ((31, 28, 7), (27, 24, 17), (32, 31, 13), (34, 38, 6), (33, 30, 4), (43, 28, 3), (47, 29, 3)),
    ((29, 34, 12), (24, 25, 27), (28, 33, 22), (32, 43, 10), (33, 40, 7), (40, 38, 6), (41, 41, 6)),
    ((18, 26, 47), (18, 23, 45), (22, 32, 34), (28, 47, 13), (31, 47, 10), (34, 46, 11), (34, 48, 11)),
    ((0, 0, 100), (10, 17, 68), (15, 31, 47), (24, 50, 19), (26, 52, 15), (25, 53, 16), (26, 53, 17)),
    ((0, 0, 100), (1, 4, 95), (9, 27, 61), (18, 53, 24), (18, 54, 22), (17, 56, 24), (16, 57, 24)),
    ((0, 0, 100), (0, 0, 100), (5, 23, 70), (13, 51, 33), (12, 52, 33), (9, 53, 37), (9, 53, 37)),
    ((0, 0, 100), (0, 0, 100), (4, 20, 76), (8, 46, 44), (6, 44, 49), (4, 43, 52), (4, 43, 52)),
    ((0, 0, 100), (0, 0, 100), (3, 16, 82), (4, 36, 59), (2, 31, 67), (1, 29, 70), (1, 29, 70)),
    ((0, 0, 100), (0, 0, 100), (1, 9, 90), (2, 23, 74), (0, 16, 84), (0, 15, 85), (0, 15, 85)))) / 100
NECK_NAME = "submesh_99_LOD_1_neck"
NECK_STAMP = 3  # 1: weights by height only, 2: the weights of V's head mesh, 3: V's head mesh itself
HEAD_MESH = "h0_000_pwa_c__basehead.mesh"


def neck_weights(co):
    """Spine3, Neck, Neck1 and Head as on V's head, for points relative to the Neck bone."""
    side, ahead, up = co.T
    ahead = ahead - 0.0115
    row = np.clip((up + 0.015) / 0.01, 0, len(NECK_BEND) - 1.001)
    column = np.clip(np.degrees(np.arctan2(np.abs(side), ahead)) / 30, 0, 5.999)
    i, j = row.astype(int), column.astype(int)
    u, v = (row - i)[:, None], (column - j)[:, None]
    table = ((1 - u) * ((1 - v) * NECK_BEND[i, j] + v * NECK_BEND[i, j + 1])
             + u * ((1 - v) * NECK_BEND[i + 1, j] + v * NECK_BEND[i + 1, j + 1]))
    return np.c_[1 - table.sum(1), table]


def head_weights(co, table, names, bones, joints):
    """Weights of the head mesh for bones that clothing can follow.

    Much of the head is moved by bones of the face. Clothing has none of these, so the face
    counts as the Head bone. The bones of the throat move like the sides of the neck do at
    the same height.
    """
    order = [name for name in names if name in bones]
    kept = table[:, [names.index(name) for name in order]]
    throat = [n for n, name in enumerate(names) if name not in bones
              and ("neck" in name.lower() or "throat" in name.lower())]
    face = [n for n, name in enumerate(names) if name not in bones and n not in throat]
    kept[:, order.index("Head")] += table[:, face].sum(1)
    sure = kept.sum(1)
    sides = (sure > 0.5) & (co[:, 1] < 0.02) & (np.abs(co[:, 0]) > 0.02)
    clean = kept / np.maximum(sure, 1e-9)[:, None]
    for n in throat:
        near = sides * np.exp(-((co[:, 2] - joints[names[n]][2]) / 0.006) ** 2)
        side = (clean * near[:, None]).sum(0) / max(near.sum(), 1e-9)
        kept += table[:, n, None] * side
    return kept / np.maximum(kept.sum(1, keepdims=True), 1e-9), order


def read_head(path, bones):
    """Skin and weights of V's head from a .glb, relative to the Neck bone."""
    known, groups = set(bpy.data.objects), set(bpy.data.collections)
    bpy.ops.import_scene.gltf(filepath=str(path))
    added = [o for o in bpy.data.objects if o not in known]
    try:
        rig = next(o for o in added if o.type == "ARMATURE")
        mesh = max((o for o in added if o.type == "MESH" and o.vertex_groups),
                   key=lambda o: len(o.data.vertices))
        co, tris = to_world(mesh, rest_coordinates(mesh)), triangles(mesh)
        base = np.array((rig.matrix_world @ rig.data.bones["Neck"].matrix_local).translation)
        joints = {bone.name: np.array(rig.matrix_world @ bone.head_local) - base
                  for bone in rig.data.bones}
        co -= base
        names = [group.name for group in mesh.vertex_groups]
        table = np.zeros((len(co), len(names)))
        for vertex in mesh.data.vertices:
            for g in vertex.groups:
                table[vertex.index, g.group] = g.weight
    finally:
        for obj in added:
            data = obj.data
            bpy.data.objects.remove(obj)
            if data and not data.users and isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
        for folder in set(bpy.data.collections) - groups:
            bpy.data.collections.remove(folder)
    first, inverse = weld(co)
    weights, order = head_weights(co[first], table[first], names, bones, joints)
    return {"co": co[first], "tris": inverse[tris], "weights": weights, "names": np.array(order)}


HEAD = {}  # the head mesh of the game, or why there is none


def head_source():
    """The .glb of V's head chosen in Preferences, or "game"."""
    try:
        chosen = read_config()["settings"].get("head", "")
    except (ValueError, OSError):
        chosen = ""
    return str(Path(chosen)) if chosen and Path(chosen).is_file() else "game"


def game_head(bones):
    """V's own head mesh: the chosen .glb, or read once from the game. None: use the table."""
    source, store = head_source(), config_folder() / "head.npz"
    if HEAD.get("source") != source:
        HEAD.clear()
        HEAD["source"] = source
    if "skin" not in HEAD and store.is_file():
        try:
            with np.load(store) as data:
                if str(data["source"]) == source:
                    HEAD["skin"] = {key: data[key] for key in ("co", "tris", "weights", "names")}
        except (OSError, ValueError, KeyError):
            store.unlink(missing_ok=True)
    if "skin" not in HEAD and "problem" not in HEAD:
        try:
            if source != "game":
                print("[CP77] Reading V's head from the chosen .glb ...", flush=True)
                HEAD["skin"] = read_head(Path(source), bones)
            else:
                saved = read_config()["settings"]
                cli, problem = wolvenkit_cli(saved.get("cli", ""))
                game = None if problem else game_folder(saved.get("game", ""))
                if problem or not game:
                    raise ValueError(problem or "the game folder is not set")
                print("[CP77] Reading V's head from the game, only this once ...", flush=True)
                mesh = game_files({"cli": cli, "game": game}, (HEAD_MESH,))[0]
                with tempfile.TemporaryDirectory(prefix="cp77_head_") as work:
                    _failed, said = run_cli(cli, "export", mesh, "-o", work, "-gp", game)
                    made = next(Path(work).rglob("*.glb"), None)
                    if not made:
                        raise ValueError(f"the head could not be exported: {said}")
                    HEAD["skin"] = read_head(made, bones)
            np.savez_compressed(store, source=source, **HEAD["skin"])
        except (ValueError, OSError, RuntimeError, StopIteration, KeyError) as error:
            HEAD["problem"] = str(error) or "unknown reason"
            print(f"[CP77] V's head was not read: {HEAD['problem']}", flush=True)
    return HEAD.get("skin")


def neck_correction(co, base):
    """From the neck of the fitted Genesis to V's own neck. V faces +Y, base is the Neck bone."""
    side, ahead, up = (co - np.array(base)).T
    ahead = ahead - 0.0115
    away = np.hypot(side, ahead)
    row = np.clip((up - 0.001) / 0.01, 0, len(NECK_ROUND) - 1.001)
    column = np.clip(np.degrees(np.arctan2(np.abs(side), ahead)) / 15, 0, 11.999)
    i, j = row.astype(int), column.astype(int)
    u, v = row - i, column - j
    cells = np.stack([NECK_ROUND[i, j], NECK_ROUND[i, j + 1],
                      NECK_ROUND[i + 1, j], NECK_ROUND[i + 1, j + 1]])
    share = np.stack([(1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v])
    known = (cells > 0) * share
    wanted = (cells * known).sum(0) / np.maximum(known.sum(0), 1e-9)
    # Above the throat is the chin, behind it the neck goes on.
    top = np.where(column < 4, 0.044, 0.060)
    amount = np.clip(1 - (up - top) / 0.015, 0, 1) * np.clip((up + 0.010) / 0.011, 0, 1)
    amount *= np.clip(known.sum(0) * 2 - 0.5, 0, 1) * np.clip(2 - np.abs(wanted - away) / 0.012, 0, 1)
    move = (wanted - away) * amount / np.maximum(away, 1e-6)
    return np.stack([side * move, ahead * move, np.zeros(len(co))], axis=1)


def follow_neck(co, collection):
    """Clothing that fits the Genesis neck -> the same at V's neck."""
    neck = next((o for o in collection.all_objects if NECK_NAME in o.name), None)
    key = neck and neck.data.shape_keys and neck.data.shape_keys.key_blocks.get("Genesis")
    if not key:
        return co
    new = rest_coordinates(neck)
    old = np.empty(new.size)
    key.data.foreach_get("co", old)
    old = old.reshape(-1, 3)
    skin = Surface.__new__(Surface)
    skin.co, skin.tris = old, triangles(neck)
    skin.refresh()
    near = np.flatnonzero((co > old.min(0) - 0.08).all(1) & (co < old.max(0) + 0.08).all(1))
    if not len(near):
        return co
    hit, corner, bary, _normal = skin.closest(co[near])
    share = np.clip(1.6 - np.linalg.norm(co[near] - hit, axis=1) / 0.05, 0, 1)[:, None]
    moved = co.copy()
    moved[near] += ((new - old)[corner] * bary[:, :, None]).sum(1) * share
    return moved


def add_neck_bones(rig):
    """Give the rig of a body the bones of the upper neck and the head. Returns their names."""
    if "Neck" not in rig.data.bones:
        return []
    missing = [name for name in ("Neck1", "Head") if name not in rig.data.bones]
    if missing:
        game = {name: Matrix([*rows, (0, 0, 0, 1)]) for name, rows in NECK_BONES.items()}
        # Importers turn the axes of every bone in the same way, so compare with the Neck.
        own = rig.matrix_world @ rig.data.bones["Neck"].matrix_local
        turn = (game["Neck"].to_3x3().inverted() @ own.to_3x3()).normalized().to_4x4()
        shift = Matrix.Translation(own.translation - game["Neck"].translation)
        context = bpy.context
        active, chosen = context.view_layer.objects.active, list(context.selected_objects)
        shown = rig.hide_viewport, rig.hide_get()
        if context.object and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        rig.hide_viewport = False
        rig.hide_set(False)
        for obj in chosen:
            obj.select_set(False)
        rig.select_set(True)
        context.view_layer.objects.active = rig
        size = rig.data.bones["Neck"].length
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            for name in missing:
                bone = rig.data.edit_bones.new(name)
                bone.head, bone.tail = (0, 0, 0), (0, size, 0)
                bone.matrix = rig.matrix_world.inverted() @ shift @ game[name] @ turn
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
            rig.select_set(False)
            rig.hide_viewport = shown[0]
            rig.hide_set(shown[1])
            for obj in chosen:
                obj.select_set(True)
            context.view_layer.objects.active = active
    return ["Spine3", "Neck", "Neck1", "Head"]


def add_neck(collection, genesis):
    """Skin for chokers, necklaces, collars and hats: the neck and head of the fitted Genesis."""
    old = next((obj for obj in collection.all_objects if NECK_NAME in obj.name), None)
    if (old and old.get("cp77_stamp") == NECK_STAMP and old.get("cp77_head") == (
            "table" if HEAD.get("problem") else head_source())) or not Path(genesis).is_file():
        return
    if old:
        bpy.data.objects.remove(old)
    rig = armature_of(collection)
    names = add_neck_bones(rig)
    if not names:
        return
    with np.load(genesis) as data:
        key = next((k for k in data.files if not k.endswith("_tris")), None)
        co, tris = data[key].astype(float), data[key + "_tris"].astype(np.int64)
    joints = cyberpunk_joints(collection)
    co = co @ facing_turn(joints)  # the turn is its own inverse
    base = (rig.matrix_world @ rig.data.bones["Neck"].matrix_local).translation
    if abs(co[:, 2].max() - base.z - 0.28) > 0.12:
        return  # another figure: rather no neck than a wrong one
    plain = co
    head = game_head({bone.name for bone in rig.data.bones})
    if head and all(name in rig.data.bones for name in head["names"]):
        return real_neck(collection, rig, co, tris, base, head)
    edges = unique_edges(tris)
    shift = neck_correction(co, base)
    touched = np.linalg.norm(shift, axis=1) > 1e-6
    co = co + np.where(touched[:, None], smooth(shift, edges, 1), 0)
    upper = (co[:, 2] > base.z - 0.04) & (np.abs(co[:, 0] - base.x) < 0.13)
    body = body_surface(collection)
    where = np.flatnonzero(upper)
    away = np.linalg.norm(body.closest(co[where])[0] - co[where], axis=1)
    upper[where[away < 0.003]] = False
    tris = tris[upper[tris].all(1)]
    if not len(tris):
        return
    used, tris = np.unique(tris, return_inverse=True)
    co, plain, tris = co[used], plain[used], tris.reshape(-1, 3)
    # Without the pieces inside: mouth, teeth and eye sockets.
    label = connected(len(co), unique_edges(tris))
    largest = np.bincount(label[tris[:, 0]]).argmax()
    tris = tris[label[tris[:, 0]] == largest]
    used, tris = np.unique(tris, return_inverse=True)
    co, plain, tris = co[used], plain[used], tris.reshape(-1, 3)
    weights = neck_weights(co - np.array(base))
    make_neck(collection, co, tris, plain, weights, names, "table")


def real_neck(collection, rig, genesis, tris, base, head):
    """The neck and head: V's own head mesh, so they join the body as in the game.

    The shape key "Genesis" says where each point is on the fitted Genesis, so that clothing
    made for that neck can be moved to V's neck (see follow_neck).
    """
    co = head["co"] + np.array(base)
    upper = (genesis[:, 2] > base.z - 0.06) & (np.abs(genesis[:, 0] - base.x) < 0.14)
    tris = tris[upper[tris].all(1)]
    label = connected(len(genesis), unique_edges(tris))
    largest = np.bincount(label[tris[:, 0]]).argmax()
    skin = Surface(genesis, tris[label[tris[:, 0]] == largest])
    hit = skin.closest(co)[0]
    # The face of Genesis is another face, and only the neck has to match closely.
    away = np.linalg.norm(hit - co, axis=1)
    share = np.clip((0.025 - away) / 0.010, 0, 1)
    share = smooth(share[:, None], unique_edges(head["tris"]), 3)[:, 0]
    plain = co + (hit - co) * share[:, None]
    make_neck(collection, co, head["tris"], plain, head["weights"], list(head["names"]),
              head_source())


def make_neck(collection, co, tris, plain, weights, names, source):
    mesh = bpy.data.meshes.new(NECK_NAME)
    mesh.from_pydata(co.tolist(), [], tris.tolist())
    obj = bpy.data.objects.new(NECK_NAME, mesh)
    collection.objects.link(obj)
    obj.shape_key_add(name="Basis", from_mix=False)
    key = obj.shape_key_add(name="Genesis", from_mix=False)
    key.data.foreach_set("co", plain.astype(np.float32).ravel())
    key.value = 0
    bpy.context.view_layer.update()
    set_weights([obj], [slice(0, len(co))], weights, names)
    obj.hide_render, obj["cp77_stamp"] = True, NECK_STAMP
    obj["cp77_head"] = source


@phase("weights and support")
def refresh_neck(garment, objects, body, profile, options):
    """Clothing from an older version: let the part at the neck follow V's head. Report lines."""
    if garment.get("cp77_neck") == NECK_STAMP or garment.get("cp77_drape"):
        return []
    add_neck(body, profile.get("genesis", ""))
    neck = next((obj for obj in body.all_objects if NECK_NAME in obj.name), None)
    if not neck:
        return []
    rig = armature_of(garment)
    placed = garment.get("cp77_neck", int("Neck1" in rig.data.bones))
    garment["cp77_neck"] = NECK_STAMP
    skin = Surface(rest_coordinates(neck), triangles(neck))
    co, tris, parts, table, names = read_weights(objects)
    mask = np.linalg.norm(skin.closest(co)[0] - co, axis=1) < 0.04
    if not mask.any():
        return []
    add_neck_bones(rig)
    source = skin_source(body, {bone.name for bone in rig.data.bones})
    new = garment_weights(co, tris, source, options["weight_smooth"],
                          80 if options["weights"] == "AUTO" else 0)
    order = {name: number for number, name in enumerate([*names, *(
        n for n in source.names if n not in names)])}
    full = np.pad(table, ((0, 0), (0, len(order) - len(names))))
    full[mask] = 0
    full[np.ix_(mask, [order[name] for name in source.names])] = new[mask]
    set_weights(objects, parts, SmallParts(co, tris).weights(full), list(order))
    lines = ["  the part at the neck follows V's head now", *neck_note(body)]
    if not placed and np.abs(follow_neck(co, body) - co).max() > 0.001:
        lines.append("  Warning: made before version 5.5, so it has the shape of another neck. "
                     "Send it from DAZ again")
    return lines


def neck_note(body):
    """Report line when V's own head could not be used."""
    if HEAD.get("problem") and any(NECK_NAME in obj.name for obj in body.all_objects):
        where = "the chosen .glb" if HEAD.get("source", "game") != "game" else "the game"
        return [f"  V's head was not read from {where} ({HEAD['problem']}), so the neck is "
                "measured from a table. Choose V's head (.glb) in Preferences"]
    return []


def merge_neck_bones(objects):
    """For a WolvenKit that can not add bones: the Neck takes over. Returns True when used."""
    found = False
    for obj in objects:
        groups = [obj.vertex_groups.get(name) for name in ("Neck1", "Head")]
        groups = [group for group in groups if group]
        if not groups:
            continue
        found = True
        neck = obj.vertex_groups.get("Neck") or obj.vertex_groups.new(name="Neck")
        numbers = {group.index for group in groups}
        for vertex in obj.data.vertices:
            extra = sum(g.weight for g in vertex.groups if g.group in numbers)
            if extra > 0:
                neck.add([vertex.index], extra, "ADD")
        for group in groups:
            obj.vertex_groups.remove(group)
    return found


class SkinSource:
    """Weights of a Cyberpunk body or garment, read at any surface point."""

    def __init__(self, collection, allowed=None, order=None):
        points, faces, rows, names, offset = [], [], [], {}, 0
        names = {name: n for n, name in enumerate(order or [])}
        for obj in body_meshes(collection):
            co = to_world(obj, rest_coordinates(obj))
            groups = {g.index: g.name for g in obj.vertex_groups
                      if allowed is None or g.name in allowed}
            for name in groups.values():
                names.setdefault(name, len(names))
            for vertex in obj.data.vertices:
                for g in vertex.groups:
                    if g.group in groups and g.weight > 0:
                        rows.append((offset + vertex.index, names[groups[g.group]], g.weight))
            points.append(co)
            faces.append(triangles(obj) + offset)
            offset += len(co)
        if not rows:
            raise ValueError(f"Collection '{collection.name}' has no usable weights.")
        co, tris = np.concatenate(points), np.concatenate(faces)
        self.names = list(names)
        table = np.array(rows)
        full = np.zeros((len(co), len(names)))
        full[table[:, 0].astype(int), table[:, 1].astype(int)] = table[:, 2]
        self.surface = Surface(co, tris)
        self.weights = full[weld(co)[0]]

    def at(self, co, normals=None):
        """Weights at each point. Returns (weights, doubtful flags).

        The closest point may lie on the wrong body part (next finger, arm to waist,
        thigh to thigh). When the directions disagree, look for a surface nearby that
        faces the same way as the garment.
        """
        surface = self.surface
        hit, corner, bary, normal = surface.closest(co)
        w = (self.weights[corner] * bary[:, :, None]).sum(1)
        if normals is None:
            return w, np.zeros(len(co), dtype=bool)
        away = np.linalg.norm(co - hit, axis=1)
        agree = (normals * normal).sum(1)
        doubt = agree < 0.5
        unsure = np.flatnonzero(agree < 0.8)
        if isinstance(surface.tree, EngineTree):  # all at once, on every core
            faces, scores = surface.tree.facing(co[unsure], normals[unsure], away[unsure] * 1.8 + 0.01)
            have = faces[:, 0] >= 0
            unsure, faces, scores = unsure[have], faces[have], scores[have]
            share = np.where(faces >= 0, np.exp(-(scores - scores[:, :1]) / 0.003), 0.0)
            rows = self.weights[surface.tris[np.maximum(faces, 0)]].mean(2)  # (points, keep, bones)
            w[unsure] = (rows * share[:, :, None]).sum(1) / share.sum(1, keepdims=True)
            doubt[unsure] = False
            return w, doubt
        if not hasattr(surface, "flat"):
            a, b, c = (surface.co[surface.tris[:, k]] for k in range(3))
            surface.flat, surface.centre = unit(np.cross(b - a, c - a)), (a + b + c) / 3
        flat, centre = surface.flat, surface.centre
        for n in unsure:
            near = surface.tree.find_nearest_range(Vector(co[n]), away[n] * 1.8 + 0.01)
            if not near:
                continue
            face = np.array([item[2] for item in near])
            gap = np.array([item[3] for item in near])
            match = flat[face] @ normals[n]
            good = (match > 0.5) & ((co[n] - centre[face]) @ normals[n] > 0)
            if not good.any():
                continue
            face, score = face[good], gap[good] * (2 - match[good])
            best = np.argsort(score)[:6]
            share = np.exp(-(score[best] - score[best[0]]) / 0.003)
            w[n] = (self.weights[surface.tris[face[best]]].mean(1) * share[:, None]).sum(0)
            w[n] /= share.sum()
            doubt[n] = False
        return w, doubt


def limit_weights(w):
    """Drop tiny weights, keep at most 8 per vertex, normalise to 1."""
    w = w.copy()
    if w.shape[1] > MAX_INFLUENCES:
        extra = np.argpartition(w, -MAX_INFLUENCES, axis=1)[:, :-MAX_INFLUENCES]
        np.put_along_axis(w, extra, 0, axis=1)
    w[w < 0.002] = 0
    return w / np.maximum(w.sum(1, keepdims=True), 1e-9)


def garment_weights(co, tris, source, rounds, loose_rounds=0, drape=None):
    """Garment weights, smoothed across seams and submesh borders.

    loose_rounds > 0: parts far from the skin (skirts, coats) are smoothed more, so they
    do not split along the legs.
    drape: SkinSource of a cloth rig; parts far from the skin use its weights.
    """
    first, inverse = weld(co)
    faces = inverse[tris]
    edges = unique_edges(faces)
    start = co[first]
    w, doubt = source.at(start, vertex_normals(start, faces))
    if doubt.any() and not doubt.all():
        w = spread_into(w, edges, doubt)
    # Dense meshes need more rounds for the same distance; 8 mm is a usual edge length.
    step = np.median(np.linalg.norm(start[edges[:, 0]] - start[edges[:, 1]], axis=1))
    w = smooth(w, edges, int(min(rounds * max(1, (0.008 / max(step, 1e-4)) ** 2), 150)))
    if loose_rounds or drape:
        away = np.linalg.norm(source.surface.closest(start)[0] - start, axis=1)
        share = np.clip((away - 0.015) / 0.045, 0, 1)[:, None]
        share = smooth(share * share * (3 - 2 * share), edges, 8)
        other = drape.at(start)[0] if drape else smooth(w, edges, loose_rounds)
        w = w * (1 - share) + other * share
    return limit_weights(w)[inverse]


def settle_weights(co, tris, weights, names, body_collection, skin):
    """Smooth the weights where the fabric creases in the test poses.

    Typical spots are the gap between the buttocks and the crotch, where neighbouring
    vertices would otherwise follow different legs. A spot is only changed when that does not
    let more skin through. Returns (weights, vertices changed).
    """
    joints = cyberpunk_joints(body_collection)
    turn, heads = facing_turn(joints), {}
    for obj in body_collection.all_objects:
        if obj.type == "ARMATURE":
            for bone in obj.data.bones:
                heads.setdefault(bone.name, np.array(obj.matrix_world @ bone.head_local))
    first, inverse = weld(co)
    start, faces = co[first], inverse[tris]
    faces = proper(faces)
    edges, now = unique_edges(faces), weights[first].copy()
    if not len(edges):
        return weights, 0
    bones = [pose_matrices(names, heads, pose, turn) for pose in POSES.values()]
    bodies = []

    def creased(table):
        bad = np.zeros(len(start), dtype=int)
        for matrices in bones:
            bad += crumpled(start, transform(skin_matrices(table, matrices), start), faces)
        return bad

    def covered(table, where):
        """Vertices per pose that end up below the skin."""
        if not bodies:
            bodies.extend(surface for _label, surface in posed_bodies(body_collection, skin, heads, turn))
        count = np.zeros(len(start), dtype=int)
        for matrices, posed in zip(bones, bodies):
            away = posed.signed(transform(skin_matrices(table[where], matrices), start[where]))[0]
            count[where] += (away < -0.0005) & (away > -0.03)
        return count

    step = np.median(np.linalg.norm(start[edges[:, 0]] - start[edges[:, 1]], axis=1))
    changed, bad = np.zeros(len(start), dtype=bool), creased(now)
    for reach in (0.004, 0.008, 0.015, 0.025):
        if not bad.any():
            break
        area = bad > 0
        for _ in range(int(np.clip(reach / max(step, 1e-4), 1, 50))):
            area[edges[area[edges].any(1)].ravel()] = True
        spot = connected(len(start), edges[area[edges].all(1)])
        trial = limit_weights(fill_smooth(now, edges, area))
        still = creased(trial)
        where = np.flatnonzero(area)
        old, new = (np.bincount(spot, (3 * creases + covered(table, where)) * area,
                                minlength=len(start))
                    for creases, table in ((bad, now), (still, trial)))
        good = area & (new[spot] < 0.95 * old[spot])
        now[good] = trial[good]
        changed |= good
        bad = creased(now)
    out = weights.copy()
    touched = changed[inverse]
    out[touched] = now[inverse][touched]
    return out, int(changed.sum())


def spread_into(values, edges, holes, rounds=200):
    """Fill doubtful vertices from neighbours that are certain."""
    n = len(values)
    i = np.concatenate([edges[:, 0], edges[:, 1]])
    j = np.concatenate([edges[:, 1], edges[:, 0]])
    keep = holes[i]
    i, j = i[keep], j[keep]
    values, known = values.copy(), ~holes
    for _ in range(rounds):
        use = known[j]
        count = np.bincount(i[use], minlength=n)
        ready = holes & (count > 0)
        if not ready.any():
            break
        mean = np.stack([np.bincount(i[use], values[j[use], k], minlength=n)
                         for k in range(values.shape[1])], axis=1)
        values[ready] = mean[ready] / count[ready, None]
        if (known | ready).all() and known.all():
            break
        known = known | ready
    return values


def set_weights(objects, parts, weights, names):
    for obj, part in zip(objects, parts):
        obj.vertex_groups.clear()
        block = weights[part]
        for column in np.flatnonzero(block.any(0)):
            group = obj.vertex_groups.new(name=names[column])
            for index in np.flatnonzero(block[:, column]):
                group.add([int(index)], float(block[index, column]), "REPLACE")


def pack(objects):
    """Join all submeshes, so their borders do not crack when edited."""
    points, faces, parts, offset = [], [], [], 0
    for obj in objects:
        co = to_world(obj, rest_coordinates(obj))
        points.append(co)
        faces.append(triangles(obj) + offset)
        parts.append(slice(offset, offset + len(co)))
        offset += len(co)
    return np.concatenate(points), np.concatenate(faces), parts


def move_garment(objects, parts, delta):
    """Move all shape keys by the same amount, so GarmentSupport still fits."""
    for obj, part in zip(objects, parts):
        mesh = obj.data
        local = (delta[part] @ np.linalg.inv(np.array(obj.matrix_world)[:3, :3]).T).ravel()
        layers = list(mesh.shape_keys.key_blocks) if mesh.shape_keys else []
        base = rest_coordinates(obj).ravel() + local
        for key in layers:
            co = np.empty(base.size)
            key.data.foreach_get("co", co)
            key.data.foreach_set("co", (co + local).astype(np.float32))
        mesh.vertices.foreach_set("co", base.astype(np.float32))
        mesh.update()


# ------------------------------------------------------------ garment support

def squeezed_body(collection):
    """The body, and how it moves when squeezed by clothing (its own GarmentSupport key)."""
    co, tris = body_geometry(collection)
    shifts = []
    for obj in body_meshes(collection):
        base = rest_coordinates(obj)
        key = obj.data.shape_keys.key_blocks.get(GS_KEY) if obj.data.shape_keys else None
        moved = base
        if key:
            moved = np.empty(base.size)
            key.data.foreach_get("co", moved)
            moved = moved.reshape(-1, 3)
        shifts.append((moved - base) @ np.array(obj.matrix_world)[:3, :3].T)
    return Surface(co, tris), np.concatenate(shifts)[weld(co)[0]]


def squeezed_bodies(collection):
    """(body, how it moves when squeezed, squeezed body), kept between garments."""
    def build():
        body, shift = squeezed_body(collection)
        squeezed = Surface.__new__(Surface)
        squeezed.co, squeezed.tris = body.co + shift, body.tris
        squeezed.refresh()
        return body, shift, squeezed

    def mark():  # the GarmentSupport key of the body counts too
        return tuple(round(float(np.abs(key_coordinates(obj)).sum()), 4) for obj in body_meshes(collection))
    return tuple(remembered("squeezed", collection, mark(), build))


def key_coordinates(obj):
    key = obj.data.shape_keys.key_blocks.get(GS_KEY) if obj.data.shape_keys else None
    if not key:
        return np.zeros(0)
    moved = np.empty(len(obj.data.vertices) * 3, np.float32)
    key.data.foreach_get("co", moved)
    return moved


def opacity_of(obj):
    """Opacity of the fabric around every vertex, 0 to 1. Lace counts as see-through."""
    mesh, count = obj.data, 64
    found = np.ones(len(mesh.vertices))
    corner, uv = np.empty(len(mesh.loops), int), np.zeros(len(mesh.loops) * 2, np.float32)
    mesh.loops.foreach_get("vertex_index", corner)
    if mesh.uv_layers.active:
        mesh.uv_layers.active.uv.foreach_get("vector", uv)
    column, row = ((uv.reshape(-1, 2) % 1) * count).astype(int).clip(0, count - 1).T
    slot = np.zeros(len(mesh.polygons), int)
    mesh.polygons.foreach_get("material_index", slot)
    slot = np.repeat(slot, [p.loop_total for p in mesh.polygons])
    for number, material in enumerate(mesh.materials):
        if not material or not principled(material):
            continue
        here, alpha = slot == number, opacity_pixels(material, 512)
        if alpha is None:
            value = np.zeros(here.sum())  # made with nodes: it is there to be see-through
        elif min(alpha.shape) < count:
            value = np.full(here.sum(), alpha.mean())
        else:
            high, wide = alpha.shape[0] // count, alpha.shape[1] // count
            mean = alpha.reshape(count, high, count, wide).mean((1, 3))
            value = mean[row[here], column[here]]
        np.minimum.at(found, corner[here], value)
    return found


SUPPORT_NEAR, SUPPORT_FAR = 0.012, 0.03  # metres from the skin: pressed fully, not at all
HARD_WORDS = re.compile(r"bone|skelet|skull|rib\b|ribs|spine|claw|horn|tusk|fang|armou?r|metal|chrome|steel|"
                        r"gold\b|silver|plastic|resin|crystal|glass|stone|ceramic|carved", re.I)


def hard_share(co, tris, objects):
    """Part of the garment, 0 to 1, made of closed carved pieces rather than cloth, and whether
    its names say it is hard (bones, horns, armour, metal)."""
    first, inverse = weld(co)
    start = co[first]
    faces = proper(inverse[tris])
    if not len(faces):
        return 0.0, False
    names, part = np.unique(connected(len(first), unique_edges(faces)), return_inverse=True)
    part = part.reshape(-1)
    low, high = np.full((len(names), 3), np.inf), np.full((len(names), 3), -np.inf)
    np.minimum.at(low, part, start)
    np.maximum.at(high, part, start)
    long = np.linalg.norm(high - low, axis=1)
    a, b, c = (start[faces[:, k]] for k in range(3))
    area = np.bincount(part[faces[:, 0]], np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2,
                       minlength=len(names))
    edge = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    width = np.int64(len(start)) + 1
    key, uses = np.unique(edge[:, 0].astype(np.int64) * width + edge[:, 1], return_counts=True)
    open_part = np.zeros(len(names), bool)
    open_part[part[(key[uses == 1] // width).astype(np.int64)]] = True
    volume = np.abs(np.bincount(part[faces[:, 0]], np.einsum("ij,ij->i", a, np.cross(b, c)) / 6,
                                minlength=len(names)))
    bulky = ~open_part & (volume > THICK * np.maximum(area, 1e-9))
    if bulky.any() and dress_mode():  # thick leather is in dresses
        bulky &= roundness(start, faces, part, len(names), volume, area) > ROUND
    carved = ~open_part & (area < 0.2 * np.maximum(long, 1e-6)) | bulky
    words = " ".join([o.name for o in objects] + [m.name for o in objects for m in o.data.materials if m]
                     + [c.name for o in objects for c in o.users_collection])
    return float(carved[part].mean()), bool(HARD_WORDS.search(words))


@phase("weights and support")
def add_garment_support(objects, body_collection, offset, presses, squeeze="AUTO"):
    """Create the GarmentSupport shape key and its colour attributes.

    The shape key is the garment while other clothing is worn over it. It stays outside the
    skin, and also outside the skin that is squeezed itself, because bodies like Angel shrink
    at the chest. 'presses': AUTO (not under see-through fabric), ON or OFF.
    'squeeze': ON presses it onto the skin, OFF keeps its shape, AUTO keeps hard garments in shape.
    Returns a line for the report, or "".
    """
    body, shift, squeezed = squeezed_bodies(body_collection)
    co, tris, parts = pack(objects)
    first, inverse = weld(co)
    start = co[first]
    edges = unique_edges(inverse[tris])
    hit, corner, bary, normal = body.closest(start)
    distance = np.linalg.norm(start - hit, axis=1)
    inward = (shift[corner] * bary[:, :, None]).sum(1)
    lift = offset + 0.1 * np.minimum(distance, 0.03)
    note = ""
    if squeeze == "AUTO":
        share, named = hard_share(co, tris, objects)
        if share >= 0.5 or named:
            squeeze = "OFF"
            note = "  hard garment: keeps its shape under other clothing (Under clothing: Automatic)"
    if squeeze == "OFF":  # the same shape: the squeezed skin is inside the normal skin anyway
        final = co.copy()
    else:
        # Only what lies on the skin is pressed onto it. Parts that stand off (a skirt, bones held in
        # front of the body) keep their place, or they would be pulled flat and stretched.
        near = np.clip((SUPPORT_FAR - distance) / (SUPPORT_FAR - SUPPORT_NEAR), 0, 1)[:, None]
        if squeeze == "ON":  # everything onto the skin, as before 6.6
            near = np.ones_like(near)
        moved = smooth((hit + inward + normal * lift[:, None] - start) * near, edges, 3)
        final = start + moved
        # Closer than this, skin shows through between the vertices and when V moves.
        keep = np.minimum(np.maximum(body.signed(start)[0], offset), max(offset, 0.0015))
        for _ in range(3):
            for skin, gap in ((squeezed, offset), (body, keep)):
                away, _hit, normal = skin.signed(final)
                final = final + normal * np.maximum(gap - away, 0)[:, None]
        final = cover_tips(final[inverse], tris, body, 0.0005)
        final = SmallParts(co, tris).keep(final, body, offset, carved=True)
    for obj, part in zip(objects, parts):
        mesh = obj.data
        if not mesh.shape_keys:
            obj.shape_key_add(name="Basis", from_mix=False)
        old = mesh.shape_keys.key_blocks.get(GS_KEY)
        if old:
            obj.shape_key_remove(old)
        key = obj.shape_key_add(name=GS_KEY, from_mix=False)
        inv = np.linalg.inv(np.array(obj.matrix_world))
        local = final[part] @ inv[:3, :3].T + inv[:3, 3]
        key.data.foreach_set("co", local.astype(np.float32).ravel())
        key.value = 0
        red, black = (1.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)
        # Red in the cap: this part does not press on the layers below.
        if presses == "AUTO":
            cap = np.where(opacity_of(obj)[:, None] < 0.9, red, black)
        else:
            cap = black if presses == "ON" else red
        for name, kind, domain, color in (
            ("Color", "BYTE_COLOR", "CORNER", black),
            ("_GARMENTSUPPORTWEIGHT", "FLOAT_COLOR", "POINT", red),
            ("_GARMENTSUPPORTCAP", "FLOAT_COLOR", "POINT", cap),
        ):
            layer = mesh.color_attributes.get(name)
            if layer:
                mesh.color_attributes.remove(layer)
            layer = mesh.color_attributes.new(name, kind, domain)
            color = np.broadcast_to(np.array(color, np.float32), (len(layer.data), 4))
            layer.data.foreach_set("color", np.ascontiguousarray(color).ravel())
        mesh.update()
    return note


# ------------------------------------------------------------------ conversion

def convert_garments(objects, body_collection, settings):
    """Returns (new collection, statistics)."""
    armature = armature_of(body_collection)
    base_mesh = body_meshes(body_collection)[0]
    turn = np.linalg.inv(facing_turn(cyberpunk_joints(body_collection)))
    body = body_surface(body_collection)
    bones = {b.name for b in armature.data.bones}
    skin = skin_source(body_collection, bones)

    meshes = [evaluated_copy(o) for o in objects]
    for mesh in meshes:
        mesh.transform(Matrix(turn.tolist()).to_4x4())
    corners = np.array([v.co for m in meshes for v in m.vertices])
    low, high = body.co.min(0) - 0.6, body.co.max(0) + 0.6
    if not len(corners) or ((corners < low) | (corners > high)).any(1).mean() > 0.5:
        for mesh in meshes:
            bpy.data.meshes.remove(mesh)
        raise ValueError("The garment is not at V's position. Check the DAZ import scale (0.01) "
                         "and send it with the CP77 Send script.")
    total = len(corners)
    if total > settings["budget"]:
        meshes = lighter(meshes, settings["budget"])
    if settings["split"]:
        meshes = [part for m in meshes for part in split_by_material(m)]

    collection = bpy.data.collections.new(f"{safe_name(objects[0].name)}_CP77")
    bpy.context.scene.collection.children.link(collection)
    rig = armature.copy()
    rig.data = armature.data.copy()
    collection.objects.link(rig)
    to_local = Matrix(np.linalg.inv(np.array(base_mesh.matrix_world)).tolist())
    parts_made = []
    for number, mesh in enumerate(meshes):
        clean_layers(mesh)
        mesh.transform(to_local)
        obj = bpy.data.objects.new(f"submesh_{number:02d}_LOD_1", mesh)
        collection.objects.link(obj)
        obj.parent = rig
        obj.matrix_parent_inverse = base_mesh.matrix_parent_inverse.copy()
        obj.matrix_basis = base_mesh.matrix_basis.copy()
        modifier = obj.modifiers.new("Armature", "ARMATURE")
        modifier.object = rig
        parts_made.append(obj)
    bpy.context.view_layer.update()

    co, tris, parts = pack(parts_made)
    auto = settings.get("auto_fit", True)
    moved = follow_neck(co, body_collection) if auto else co
    if not np.array_equal(moved, co):
        moved = SmallParts(co, tris).keep(moved)
        move_garment(parts_made, parts, moved - co)
        co = moved
    if settings.get("hug", True) and is_tight(objects[0].name) and not any(
            o.type == "MESH" and o.data.get("cp77_dforce") for o in objects):
        hugged = tighten(co, tris, body, settings["gap"], np.ones(len(co), dtype=bool))
        hugged = SmallParts(co, tris).keep(hugged, body, settings["gap"])
        move_garment(parts_made, parts, hugged - co)
        co = hugged
    left = 0
    if settings["push"]:  # only points inside the skin move, so also without Auto fit
        pushed, left = push_out(co, tris, body, settings["gap"])
        pushed, _changed = calm(co, pushed, tris, body)
        pushed = cover_tips(pushed, tris, body, settings["gap"])
        pushed = SmallParts(co, tris).keep(pushed, body, settings["gap"])
        move_garment(parts_made, parts, pushed - co)
        co = pushed
    dforce = any(o.type == "MESH" and o.data.get("cp77_dforce") for o in objects)
    amount = 0 if dforce or is_tight(objects[0].name) else settings.get("hollows", 0)
    if amount and SmallParts(co, tris).hard:  # carved pieces do not span hollows like cloth
        amount = 0
    if settings["push"] and auto and amount > 0:
        spanned = span_hollows(co, tris, skin, amount, settings["gap"])
        spanned = SmallParts(co, tris).keep(spanned, body, settings["gap"])
        move_garment(parts_made, parts, spanned - co)
        co = spanned
    weights = garment_weights(co, tris, skin, settings["weight_smooth"],
                              80 if settings["weights"] == "AUTO" else 0)
    weights, _changed = settle_weights(co, tris, weights, skin.names, body_collection, skin)
    weights = SmallParts(co, tris).weights(weights)
    set_weights(parts_made, parts, weights, skin.names)
    if any(NECK_NAME in obj.name for obj in body_collection.all_objects):
        collection["cp77_neck"] = NECK_STAMP
    return collection, {"before": total, "after": len(co),
                        "parts": len(meshes), "inside": left}


# ------------------------------------------------------------------ pose test

KEYWORD_PARENTS = (  # helper bone -> main bone; an estimate for testing only
    (("calf", "lowleg", "knee"), "Leg"), (("thigh", "leg_", "groin", "buttock"), "UpLeg"),
    (("knuckle", "thumb", "pinky", "ring_", "mid_", "ind_"), "Hand"),
    (("wrist", "elbow"), "ForeArm"), (("biceps", "triceps", "deltoid", "shl"), "Arm"),
)
SPINE = ("Hips", "Spine", "Spine1", "Spine2", "Spine3", "Neck", "Neck1", "Head")


def bone_parent(name):
    if name in SPINE:
        at = SPINE.index(name)
        return SPINE[at - 1] if at else None
    for side, prefix in (("Left", "l_"), ("Right", "r_")):
        if name.startswith(side):
            part = name[len(side):]
            finger = re.fullmatch(r"(Hand[A-Z][a-z]+)([23])", part)
            if finger:
                return f"{side}{finger[1]}{int(finger[2]) - 1}"
            chain = {"Shoulder": "Spine3", "Arm": f"{side}Shoulder", "ForeArm": f"{side}Arm",
                     "Hand": f"{side}ForeArm", "UpLeg": "Hips", "Leg": f"{side}UpLeg",
                     "Foot": f"{side}Leg", "ToeBase": f"{side}Foot"}
            return chain.get(part, f"{side}Hand")
        if name.startswith(prefix):
            for words, owner in KEYWORD_PARENTS:
                if any(word in name.lower() for word in words):
                    return side + owner
    return "Spine3"


# (bone, axis, degrees) on a body facing -Y with its left side at +X
POSES = {
    "arms up": (("LeftShoulder", "Y", -10), ("RightShoulder", "Y", 10),
                       ("LeftArm", "Y", -55), ("RightArm", "Y", 55)),
    "arms forward": (("LeftArm", "X", -55), ("RightArm", "X", -55)),
    "squat": (("LeftUpLeg", "X", -80), ("RightUpLeg", "X", -80), ("LeftLeg", "X", 95),
                ("RightLeg", "X", 95), ("Spine", "X", 15)),
    "step": (("LeftUpLeg", "X", -35), ("RightUpLeg", "X", 20), ("RightLeg", "X", 35)),
    "twist": (("Spine1", "Z", 20), ("Spine2", "Z", 15)),
    "look down": (("Neck", "X", 15), ("Neck1", "X", 10), ("Head", "X", 10)),
}


def pose_matrices(names, heads, pose, turn):
    local = {}
    for bone, axis, angle in pose:  # several turns of one bone add up, in the order given
        local[bone] = (turn.T @ np.array(Matrix.Rotation(np.radians(angle), 3, axis)) @ turn
                       @ local.get(bone, np.eye(3)))
    ready = {}

    def solve(name):
        if name is None:
            return np.eye(4)
        if name not in ready:
            matrix = np.eye(4)
            if name in local and name in heads:
                matrix[:3, :3] = local[name]
                matrix[:3, 3] = heads[name] - local[name] @ heads[name]
            ready[name] = solve(bone_parent(name)) @ matrix
        return ready[name]

    return np.array([solve(name) for name in names])


def show_pose(collections, joints, label):
    """Pose all armatures, so the garment and body can be seen moving."""
    turn = facing_turn(joints)
    heads = {}
    rigs = [o for c in collections for o in c.all_objects if o.type == "ARMATURE"]
    for rig in rigs:
        for bone in rig.data.bones:
            heads.setdefault(bone.name, np.array(rig.matrix_world @ bone.head_local))
    for rig in rigs:
        names = [bone.name for bone in rig.data.bones]
        bends = label if isinstance(label, tuple) else POSES.get(label, ())
        moves = dict(zip(names, pose_matrices(names, heads, bends, turn)))
        world, back = rig.matrix_world, rig.matrix_world.inverted()
        posed = {bone.name: back @ Matrix(moves[bone.name].tolist()) @ world @ bone.matrix_local
                 for bone in rig.data.bones}
        for bone in rig.pose.bones:
            rest = bone.bone.matrix_local
            if bone.parent:
                base = posed[bone.parent.name] @ bone.parent.bone.matrix_local.inverted() @ rest
            else:
                base = rest
            bone.matrix_basis = base.inverted() @ posed[bone.name]
        rig.data.pose_position = "POSE"


def posed_points(obj, collections, joints, pose):
    """World positions of a mesh with weights but no armature (V's head), bent like show_pose.
    Bones the rig lacks (Head, Neck1) move with their nearest parent that it has."""
    turn = facing_turn(joints)
    heads = {}
    for rig in (o for c in collections for o in c.all_objects if o.type == "ARMATURE"):
        for bone in rig.data.bones:
            heads.setdefault(bone.name, np.array(rig.matrix_world @ bone.head_local))
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    world = np.array(obj.matrix_world)
    co = co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
    names = [group.name for group in obj.vertex_groups]
    bones = []
    for name in names:
        while name and name not in heads:
            name = bone_parent(name)
        bones.append(name or "Hips")
    moves = pose_matrices(bones, heads, pose, turn)
    out, total = np.zeros_like(co), np.zeros(len(co))
    for vertex in obj.data.vertices:
        for group in vertex.groups:
            if group.weight > 0:
                move = moves[group.group]
                out[vertex.index] += group.weight * (move[:3, :3] @ co[vertex.index] + move[:3, 3])
                total[vertex.index] += group.weight
    free = total == 0
    out[~free] /= total[~free, None]
    out[free] = co[free]
    return out


def read_weights(objects):
    co, tris, parts = pack(objects)
    table, names = garment_weight_table(objects, parts, len(co))
    return co, tris, parts, table, names


def loosen(co, tris, body, amount, mask):
    """Fabric near the skin moves away from it. Fabric that hangs free stays where it is."""
    first, inverse = weld(co)
    start, edges = co[first], unique_edges(inverse[tris])
    distance, _hit, normal = body.signed(start)
    near = np.clip(1 - (distance - amount) / 0.01, 0, 1) * (distance > -0.02)
    near *= mask[first]
    # Neighbours move together, so the fabric does not crease.
    shift = smooth(normal * (amount * near)[:, None], edges, 3)
    shift[~mask[first]] = 0
    return (start + shift)[inverse]


def tighten(co, tris, body, gap, mask, reach=0.035):
    """Fabric that floats a little off the skin moves onto it, keeping 'gap'. Layers stay apart:
    every vertex moves as far as the layer nearest the skin around it needs to. Fabric that hangs
    well away from the body (bows, a skirt, more than twice 'reach') stays where it is."""
    first, inverse = weld(co)
    start, edges = co[first], unique_edges(inverse[tris])
    distance, _hit, normal = body.signed(start)
    tree = KDTree(len(start))
    for index, point in enumerate(start):
        tree.insert(point, index)
    tree.balance()
    nearest = distance.copy()  # the closest layer within 6 mm
    for index, point in enumerate(start):
        for _co, other, _gap in tree.find_range(point, 0.006):
            if np.dot(normal[index], normal[other]) > 0.5 and distance[other] < nearest[index]:
                nearest[index] = distance[other]
    reachable = np.clip(2 - distance / reach, 0, 1)
    pull = np.clip(nearest - gap, 0, None) * reachable * mask[first]
    shift = smooth(-normal * pull[:, None], edges, 3)
    shift[~mask[first]] = 0
    return (start + shift)[inverse]


def chosen_vertices(objects, parts, count, only_selected):
    if not only_selected:
        return np.ones(count, dtype=bool)
    mask = np.zeros(count, dtype=bool)
    for obj, part in zip(objects, parts):
        flags = np.empty(len(obj.data.vertices), dtype=bool)
        obj.data.vertices.foreach_get("select", flags)
        mask[part] = flags
    if not mask.any():
        raise ValueError("No vertices selected. Select some in Edit Mode, or turn off "
                         "'Selected vertices only'.")
    return mask


@phase("weights and support")
def tidy_weights(objects, bones):
    """Remove foreign groups, fill empty vertices from neighbours, limit to 8, normalise."""
    for obj in objects:
        for group in [g for g in obj.vertex_groups if g.name not in bones]:
            obj.vertex_groups.remove(group)
    co, tris, parts, table, names = read_weights(objects)
    empty = table.sum(1) < 1e-4
    if empty.all():
        raise ValueError("The garment has no weights. Click 'Calculate from body'.")
    first, inverse = weld(co)
    if empty.any():
        edges = unique_edges(inverse[tris])
        filled = spread_into(table[first], edges, empty[first])[inverse]
        table[empty] = filled[empty]
        lonely = np.flatnonzero(table.sum(1) < 1e-4)
        if len(lonely):  # separate parts without any weight
            known = np.flatnonzero(table.sum(1) >= 1e-4)
            for index in lonely:
                nearest = known[np.linalg.norm(co[known] - co[index], axis=1).argmin()]
                table[index] = table[nearest]
    set_weights(objects, parts, limit_weights(table), names)
    return int(empty.sum())


def mirror_name(name):
    for a, b in (("Left", "Right"), ("Right", "Left"), ("l_", "r_"), ("r_", "l_")):
        if name.startswith(a):
            return b + name[len(a):]
    return name


def mirror_weights(objects, from_left, joints):
    """Copy the weights of one side to the other by mirrored position."""
    from mathutils.kdtree import KDTree

    co, _tris, parts, table, names = read_weights(objects)
    sign = np.sign(joints["L.upper"][0]) * (1 if from_left else -1)
    order = {name: n for n, name in enumerate(names)}
    for name in list(order):
        order.setdefault(mirror_name(name), len(order))
    table = np.pad(table, ((0, 0), (0, len(order) - table.shape[1])))
    swap = np.array([order[mirror_name(name)] for name in order])
    giver = np.flatnonzero(co[:, 0] * sign > 1e-4)
    taker = np.flatnonzero(co[:, 0] * sign < -1e-4)
    if not len(giver) or not len(taker):
        raise ValueError("This garment exists on one side only.")
    tree = KDTree(len(giver))
    for n, index in enumerate(giver):
        tree.insert(Vector(co[index]), n)
    tree.balance()
    done = 0
    for index in taker:
        _point, n, distance = tree.find(Vector((-co[index][0], co[index][1], co[index][2])))
        if distance < 0.01:  # asymmetric parts are left alone
            table[index] = table[giver[n]][swap]
            done += 1
    set_weights(objects, parts, limit_weights(table), list(order))
    return done


def use_drape_rig(garment, body_collection, base_collection, rounds):
    """Switch the garment to a cloth rig. Loose parts follow its bones, the rest the body."""
    rig = armature_of(base_collection)
    bones = {b.name for b in rig.data.bones}
    body_bones = {b.name for o in body_collection.all_objects if o.type == "ARMATURE"
                  for b in o.data.bones}
    cloth = sorted(bones - body_bones)
    if not cloth:
        raise ValueError(f"'{base_collection.name}' has no extra cloth bones.")
    objects = body_meshes(garment)
    old = armature_of(garment)
    body = skin_source(body_collection, bones)
    names = body.names + [n for n in sorted(bones) if n not in body.names]
    body.weights = np.pad(body.weights, ((0, 0), (0, len(names) - len(body.names))))
    drape = skin_source(base_collection, bones, names)
    co, tris, parts = pack(objects)
    weights = garment_weights(co, tris, body, rounds, drape=drape)
    new = rig.copy()
    new.data = rig.data.copy()
    garment.objects.link(new)
    bpy.context.view_layer.update()
    for obj in objects:
        world = obj.matrix_world.copy()
        obj.parent = new
        obj.matrix_parent_inverse = new.matrix_world.inverted()
        obj.matrix_world = world
        for modifier in obj.modifiers:
            if modifier.type == "ARMATURE":
                modifier.object = new
    bpy.data.objects.remove(old)
    bpy.context.view_layer.update()
    set_weights(objects, parts, weights, names)
    garment["cp77_drape"] = True
    columns = [names.index(n) for n in cloth]
    return len(cloth), float((weights[:, columns].sum(1) > 0.5).mean())


JADE = {  # module: (name in the panel, Nexus page of the mod that players install)
    "short_skirt": ("Short skirt", 9130), "long_skirt": ("Long skirt", 9131),
    "short_jacket": ("Short jacket", 0), "long_jacket": ("Long jacket", 0)}
ARM_BONES = ("LeftArm", "RightArm")


def jade_module(config, key):
    """A JADE module from its 'FOR MODDERS' package: game paths of its rig and animgraph, and its
    meshes, which carry the bones (one, or upper and lower when the bones do not fit in one mesh)."""
    label = JADE[key][0]
    folder = Path(config["settings"].get("jade_folder", "").strip() or "")
    if not str(folder).strip(".") or not folder.is_dir():
        raise ValueError("Choose the folder with the unpacked JADE 'FOR MODDERS' packages "
                         "(Setup > Folders > JADE).")
    rigs = sorted(folder.rglob(f"jade_{key}_*.rig"))
    if not rigs:
        raise ValueError(f"JADE {label} is not in {folder}: unpack its 'FOR MODDERS' package there.")
    rig = rigs[0]
    meshes = sorted(rig.parent.glob(f"jade_{key}*.mesh"), key=lambda p: ("lower" in p.stem, p.stem))
    parts = [{"mesh": m, "blend": m.with_suffix(".blend")} for m in meshes]
    missing = [p["blend"].name for p in parts if not p["blend"].is_file()]
    if not parts or missing:
        raise ValueError(f"JADE {label}: {', '.join(missing) or 'the .mesh and .blend files'} missing in "
                         f"{rig.parent}.")
    place = rf"base\johnson\jade_{key}"
    return {"key": key, "label": label, "name": f"jade_{key}", "rig": rf"{place}\{rig.name}",
            "graph": rf"{place}\{rig.stem}.animgraph", "parts": parts, "nexus": JADE[key][1]}


def jade_parts(module):
    """The meshes of a JADE module in Blender, hidden: they give the bones and the weights.
    Returns (collection with all of them, [{'collection', 'rig', 'names', 'low', 'high'}])."""
    title = f"JADE {module['label']}"
    stamp = "|".join(f"{p['blend']}:{p['blend'].stat().st_mtime}" for p in module["parts"])
    top = bpy.data.collections.get(title)
    if top and top.get("cp77_stamp") != stamp:
        for obj in list(top.all_objects):
            bpy.data.objects.remove(obj)
        for child in list(top.children):
            bpy.data.collections.remove(child)
        bpy.data.collections.remove(top)
        top = None
    if not top:
        top = bpy.data.collections.new(title)
        top["cp77_stamp"] = stamp
        bpy.context.scene.collection.children.link(top)
        for number, part in enumerate(module["parts"], 1):
            child = bpy.data.collections.new(f"{title} {number}")
            top.children.link(child)
            with bpy.data.libraries.load(str(part["blend"]), link=False) as (_source, target):
                target.objects = list(_source.objects)
            for obj in target.objects:
                if obj is not None:
                    child.objects.link(obj)
        bpy.context.view_layer.update()  # so the objects get their place (FBX: centimetres, Y up)
        for obj in top.all_objects:  # they come selected from their file: keep them out of every export
            obj.select_set(False)
        top.hide_render = True
        layer = bpy.context.view_layer.layer_collection.children.get(top.name)
        if layer:
            layer.hide_viewport = True  # still evaluated, unlike a collection hidden for good
    for obj in top.all_objects:  # read their place from their own values, also when not evaluated
        if obj.parent is None:
            obj.matrix_world = obj.matrix_basis
    for obj in top.all_objects:
        if obj.parent is not None:
            obj.matrix_world = obj.parent.matrix_world @ obj.matrix_parent_inverse @ obj.matrix_basis
    parts = []
    for child in sorted(top.children, key=lambda c: c.name):
        rig = armature_of(child)
        heights = np.concatenate([to_world(o, rest_coordinates(o))[:, 2] for o in body_meshes(child)])
        parts.append({"collection": child, "rig": rig, "names": [b.name for b in rig.data.bones],
                      "low": float(heights.min()), "high": float(heights.max())})
    return top, parts


JADE_ANCHORS = ("Hips", "LeftUpLeg", "RightUpLeg", "Spine", "Spine3", "Neck", "LeftShoulder", "RightShoulder")


def align_jade(top, parts, body_rig):
    """Turn and move the JADE meshes onto V's skeleton (their FBX faces the other way)."""
    source = parts[0]["rig"]
    names = [n for n in JADE_ANCHORS if n in source.data.bones and n in body_rig.data.bones]
    theirs = np.array([list(source.matrix_world @ source.data.bones[n].head_local) for n in names])
    ours = np.array([list(body_rig.matrix_world @ body_rig.data.bones[n].head_local) for n in names])
    a, b = theirs - theirs.mean(0), ours - ours.mean(0)
    u, _s, vt = np.linalg.svd(a.T @ b)
    flip = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])
    turn = vt.T @ flip @ u.T  # a proper rotation, no mirror
    move = ours.mean(0) - turn @ theirs.mean(0)
    if np.abs(turn - np.eye(3)).max() < 1e-4 and np.abs(move).max() < 1e-4:
        return
    fit = Matrix.Translation(Vector(move)) @ Matrix([list(r) for r in turn]).to_4x4()
    for obj in top.all_objects:
        if obj.parent is None:
            obj.matrix_world = fit @ obj.matrix_world
    for obj in top.all_objects:
        if obj.parent is not None:
            obj.matrix_world = obj.parent.matrix_world @ obj.matrix_parent_inverse @ obj.matrix_basis
    for part in parts:  # heights changed
        heights = np.concatenate([to_world(o, rest_coordinates(o))[:, 2] for o in body_meshes(part["collection"])])
        part["low"], part["high"] = float(heights.min()), float(heights.max())


def jade_split(parts):
    """Height where an upper and a lower JADE mesh meet, or None for one mesh."""
    return (parts[0]["low"] + parts[1]["high"]) / 2 if len(parts) > 1 else None


def edit_rig(rig, work):
    """Run work(edit_bones) with rig in edit mode, and leave everything as it was."""
    context = bpy.context
    active, chosen = context.view_layer.objects.active, list(context.selected_objects)
    shown = rig.hide_viewport, rig.hide_get()
    if context.object and context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    rig.hide_viewport = False
    rig.hide_set(False)
    for obj in chosen:
        obj.select_set(False)
    rig.select_set(True)
    context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        return work(rig.data.edit_bones)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
        rig.select_set(False)
        rig.hide_viewport = shown[0]
        rig.hide_set(shown[1])
        for obj in chosen:
            obj.select_set(True)
        context.view_layer.objects.active = active


def add_jade_bones(rig, parts):
    """Give the garment's rig the JADE bones, where the JADE rig has them."""
    found = {}
    for part in parts:
        source = part["rig"]
        for bone in source.data.bones:
            if bone.name.startswith("jade") and bone.name not in found:
                head = source.matrix_world @ bone.head_local
                tail = source.matrix_world @ bone.tail_local
                found[bone.name] = (source.matrix_world @ bone.matrix_local, (tail - head).length,
                                    bone.parent.name if bone.parent else None)
    missing = [name for name in found if name not in rig.data.bones]
    if not missing:
        return 0
    # Importers turn the axes of the bones in their own way: compare a bone that both rigs have.
    source = parts[0]["rig"]
    theirs = (source.matrix_world @ source.data.bones["Hips"].matrix_local).to_3x3().normalized()
    ours = (rig.matrix_world @ rig.data.bones["Hips"].matrix_local).to_3x3().normalized()
    turn = theirs.inverted() @ ours
    back = rig.matrix_world.inverted()

    def work(bones):
        for name in missing:
            matrix, length, _parent = found[name]
            bone = bones.new(name)
            bone.head, bone.tail = (0, 0, 0), (0, max(length, 0.01), 0)
            bone.matrix = back @ (Matrix.Translation(matrix.translation)
                                  @ (matrix.to_3x3().normalized() @ turn).to_4x4())
        for name in missing:
            parent = found[name][2]
            if parent and parent in bones:
                bones[name].parent = bones[parent]
    edit_rig(rig, work)
    return len(missing)


STILL_WORDS = re.compile(r"garter|thigh|leg|belt|buckle|harness|strap_?leg|anklet|ring|chain|holster", re.I)


def garment_materials(garment):
    """Names of the DAZ surfaces (or materials) that the garment's faces use, in order."""
    names = []
    table = json.loads(garment.get("cp77_surfaces", "[]"))
    for obj in body_meshes(garment):
        layer = obj.data.attributes.get(SURFACE)
        if layer is not None and table:
            found = np.zeros(len(obj.data.polygons), dtype=np.int32)
            layer.data.foreach_get("value", found)
            for index in np.unique(found):
                if 0 <= index < len(table) and table[index] not in names:
                    names.append(table[index])
            continue
        used = set(np.unique(np.array([p.material_index for p in obj.data.polygons], dtype=int)))
        for index, slot in enumerate(obj.material_slots):
            if index in used and slot.material and slot.material.name not in names:
                names.append(slot.material.name)
    return names


def jade_still(garment, keep=True):
    """Materials that keep following the body instead of the JADE bones (garters, belts).
    keep=False: only read (panels may not write)."""
    if "cp77_jade_still" not in garment:  # first time: the usual names are ticked, change it in the panel
        guess = [n for n in garment_materials(garment) if STILL_WORDS.search(n)]
        if not keep:
            return set(guess)
        garment["cp77_jade_still"] = json.dumps(guess)
    try:
        return set(json.loads(garment["cp77_jade_still"]))
    except (TypeError, ValueError):
        return set()


def still_vertices(objects, still, table=()):
    """Per vertex of pack(objects): True where a face with one of these surfaces touches it."""
    flags = []
    for obj in objects:
        mark = np.zeros(len(obj.data.vertices), dtype=bool)
        layer = obj.data.attributes.get(SURFACE)
        found = None
        if layer is not None and table:
            found = np.zeros(len(obj.data.polygons), dtype=np.int32)
            layer.data.foreach_get("value", found)
        names = [slot.material.name if slot.material else "" for slot in obj.material_slots]
        for polygon in obj.data.polygons:
            if found is not None:
                name = table[found[polygon.index]] if 0 <= found[polygon.index] < len(table) else ""
            else:
                name = names[polygon.material_index] if polygon.material_index < len(names) else ""
            if name in still:
                mark[list(polygon.vertices)] = True
        flags.append(mark)
    return np.concatenate(flags) if flags else np.zeros(0, dtype=bool)


PHYSICS = "cp77_physics"  # vertex group: how much each point moves with the JADE cloth


def read_group(objects, name):
    """Weights of one vertex group per vertex of pack(objects), or None when no object has it."""
    found, values = False, []
    for obj in objects:
        own = np.zeros(len(obj.data.vertices))
        group = obj.vertex_groups.get(name)
        if group is not None:
            found = True
            for vertex in obj.data.vertices:
                for g in vertex.groups:
                    if g.group == group.index:
                        own[vertex.index] = g.weight
        values.append(own)
    return np.concatenate(values) if found and values else None


def write_group(objects, parts, values, name):
    for obj, part in zip(objects, parts):
        old = obj.vertex_groups.get(name)
        if old is not None:
            obj.vertex_groups.remove(old)
        group = obj.vertex_groups.new(name=name)
        own = values[part]
        for level in np.unique(np.round(own, 3)):
            if level > 0:
                group.add([int(i) for i in np.flatnonzero(np.round(own, 3) == level)], float(level), "REPLACE")


def use_jade(garment, body_collection, module, rounds):
    """JADE cloth physics: the skirt part of the garment follows the JADE bones (weights of the
    JADE meshes), the rest the body bones that a JADE mesh carries. Returns (bones, share)."""
    top, parts = jade_parts(module)
    align_jade(top, parts, armature_of(body_collection))
    rig = armature_of(garment)
    add_jade_bones(rig, parts)
    objects = body_meshes(garment)
    co, tris, place = pack(objects)
    first, inverse = weld(co)
    faces = inverse[tris]
    edges, start = unique_edges(faces), co[first]
    body = skin_source(body_collection)
    from_body = garment_weights(co, tris, body, rounds)[first]
    # A JADE mesh carries only some body bones: the others give their weight to the nearest parent
    keep = [n for n in parts[0]["names"] if not n.startswith("jade")]
    family = {b.name: b.parent.name if b.parent else None for b in armature_of(body_collection).data.bones}

    def home(name):
        while name and name not in keep:
            name = family.get(name)
        return name or "Hips"

    def under(name, roots):
        while name:
            if name in roots:
                return True
            name = family.get(name)
        return False
    jade = sorted({n for part in parts for n in part["names"] if n.startswith("jade")})
    names = keep + jade
    column = {n: k for k, n in enumerate(names)}
    weights, arm = np.zeros((len(start), len(names))), np.zeros(len(start))
    for k, name in enumerate(body.names):
        weights[:, column[home(name)]] += from_body[:, k]
        if under(name, ARM_BONES):
            arm += from_body[:, k]
    drape = skin_source(top, None, names)
    probe = start.copy()  # a hem below the JADE skirt takes the weights of its lowest bones
    probe[:, 2] = np.maximum(probe[:, 2], drape.surface.co[:, 2].min() + 0.01)
    away = np.linalg.norm(drape.surface.closest(probe)[0] - probe, axis=1)
    from_jade = drape.at(probe)[0][:, :len(names)]
    share = (np.clip((0.25 - away) / 0.13, 0, 1)
             * np.clip((drape.surface.co[:, 2].max() - start[:, 2]) / 0.06, 0, 1)
             * (1 - np.clip(arm, 0, 1)))
    share = smooth((share * share * (3 - 2 * share))[:, None], edges, 8)
    still = jade_still(garment)
    if still:  # garters, belts: on the body, wherever they are
        held = np.zeros(len(start), dtype=bool)
        np.logical_or.at(held, inverse, still_vertices(objects, still, json.loads(garment.get("cp77_surfaces", "[]"))))
        share[held] = 0
    painted = read_group(objects, PHYSICS) if garment.get("cp77_jade_paint") else None
    if painted is not None:  # painted by hand: 1 moves with the cloth, 0 follows the body
        total, count = np.zeros(len(start)), np.zeros(len(start))
        np.add.at(total, inverse, painted)
        np.add.at(count, inverse, 1)
        share = (total / np.maximum(count, 1))[:, None]
    weights = weights * (1 - share) + from_jade * share
    split = jade_split(parts)
    if split is not None:  # both meshes must give the cut the same weights: only bones they share
        shared = np.array([n in parts[0]["names"] and n in parts[1]["names"] for n in names])
        band = np.abs(start[:, 2] - split) < 0.05
        kept = weights[band] * shared
        empty = kept.sum(1) < 1e-6
        kept[empty, column["Hips"]] = 1
        weights[band] = kept
        garment["cp77_jade_split"] = split
    elif "cp77_jade_split" in garment:
        del garment["cp77_jade_split"]
    weights = limit_weights(weights)
    set_weights(objects, place, weights[inverse], names)
    write_group(objects, place, share[:, 0][inverse], PHYSICS)  # shown, and painted over by hand
    garment["cp77_drape"] = True
    garment["cp77_jade_done"] = module["key"]
    return len(jade), float((weights[:, len(keep):].sum(1) > 0.5).mean())


def jade_exports(collection, module, target, name, code, split):
    """One .glb per JADE mesh, with only its bones and the part of the garment it carries.
    Returns [(glb, .mesh to import into)]."""
    _top, parts = jade_parts(module)
    made, rig = [], armature_of(collection)
    for number, part in enumerate(parts):
        glb = target / (f"{name}_{code}.glb" if number == 0 else f"{name}_jade{number + 1}_{code}.glb")
        keep = set(part["names"])
        temp = bpy.data.collections.new("cp77_jade_part")
        bpy.context.scene.collection.children.link(temp)
        own = rig.copy()
        own.data = rig.data.copy()
        temp.objects.link(own)
        copies = []
        try:
            edit_rig(own, lambda bones: [bones.remove(b) for b in list(bones) if b.name not in keep])
            for obj in body_meshes(collection):
                copy = obj.copy()
                copy.data = obj.data.copy()
                temp.objects.link(copy)
                copies.append(copy)
                copy.parent = own
                for modifier in copy.modifiers:
                    if modifier.type == "ARMATURE":
                        modifier.object = own
                mesh = bmesh.new()
                mesh.from_mesh(copy.data)
                if split is not None:
                    world = copy.matrix_world
                    upper = number == 0
                    gone = [f for f in mesh.faces if ((world @ f.calc_center_median()).z >= split) != upper]
                    bmesh.ops.delete(mesh, geom=gone, context="FACES")
                    bmesh.ops.delete(mesh, geom=[v for v in mesh.verts if not v.link_faces], context="VERTS")
                layer = mesh.verts.layers.deform.verify()
                allowed = {g.index for g in copy.vertex_groups if g.name in keep}
                for vertex in mesh.verts:
                    weights = {k: w for k, w in vertex[layer].items() if k in allowed and w > 0}
                    total = sum(weights.values())
                    vertex[layer].clear()
                    for k, w in weights.items():
                        vertex[layer][k] = w / total
                mesh.to_mesh(copy.data)
                mesh.free()
                for group in [g for g in copy.vertex_groups if g.name not in keep]:
                    copy.vertex_groups.remove(group)
            for copy in [c for c in copies if not c.data.polygons]:  # nothing of it in this part
                data = copy.data
                bpy.data.objects.remove(copy)
                bpy.data.meshes.remove(data)
            if not any(o.type == "MESH" for o in temp.objects):
                continue
            glb.unlink(missing_ok=True)
            export_garment(bpy.context, temp, glb)
            made.append((glb, module["parts"][number]["mesh"]))
        finally:
            for obj in list(temp.objects):
                data = obj.data
                bpy.data.objects.remove(obj)
                if isinstance(data, bpy.types.Mesh):
                    bpy.data.meshes.remove(data)
                elif isinstance(data, bpy.types.Armature):
                    bpy.data.armatures.remove(data)
            bpy.data.collections.remove(temp)
    return made


def skin_matrices(weights, matrices):
    w = weights / np.maximum(weights.sum(1, keepdims=True), 1e-9)
    return np.tensordot(w, matrices, axes=1)


def transform(matrices, co):
    return np.einsum("nij,nj->ni", matrices[:, :3, :3], co) + matrices[:, :3, 3]


def garment_weight_table(objects, parts, count):
    names, rows = {}, []
    for obj, part in zip(objects, parts):
        groups = {g.index: names.setdefault(g.name, len(names)) for g in obj.vertex_groups}
        for vertex in obj.data.vertices:
            rows += [(part.start + vertex.index, groups[g.group], g.weight)
                     for g in vertex.groups if g.weight > 0]
    table = np.zeros((count, max(len(names), 1)))
    if rows:
        rows = np.array(rows)
        table[rows[:, 0].astype(int), rows[:, 1].astype(int)] = rows[:, 2]
    return table, list(names)


def posed_bodies(body_collection, skin, heads, turn):
    """The body in each test pose: [(label, Surface)], kept between garments."""
    def build():
        out = []
        for label, pose in POSES.items():
            posed = Surface.__new__(Surface)
            posed.co = transform(skin_matrices(
                skin.weights, pose_matrices(skin.names, heads, pose, turn)), skin.surface.co)
            posed.tris = skin.surface.tris
            posed.refresh()
            out.append((label, posed))
        return out
    def pack(made):
        return {"labels": np.array([label for label, _s in made]), "tris": made[0][1].tris.astype(np.int32),
                **{f"co{k}": surface.co for k, (_label, surface) in enumerate(made)}}

    def unpack(data):
        return [(str(label), ready_surface(data[f"co{k}"], data["tris"]))
                for k, label in enumerate(data["labels"])]
    extra = (tuple(sorted(skin.names)), tuple(POSES), round(float(np.sum(turn)), 5),
             round(float(sum(np.sum(v) for v in heads.values())), 5))
    return remembered("posed", body_collection, extra, lambda: on_disk(
        "posed", body_collection, extra, build, pack, unpack))


@phase("pose test")
def pose_test(objects, body_collection, repair, limit=0.003, rounds=3):
    """Count points that poke through in each pose; loosen the garment there if asked."""
    joints = cyberpunk_joints(body_collection)
    turn = facing_turn(joints)
    heads = {}
    for obj in body_collection.all_objects:
        if obj.type == "ARMATURE":
            for bone in obj.data.bones:
                heads.setdefault(bone.name, np.array(obj.matrix_world @ bone.head_local))
    skin = skin_source(body_collection)
    co, tris, parts = pack(objects)
    table, names = garment_weight_table(objects, parts, len(co))
    first, inverse = weld(co)
    start, table = co[first], table[first]
    faces = inverse[tris]
    edges = unique_edges(faces)
    samples = Samples(len(start), edges, faces)
    # Only points outside the skin at rest are judged.
    outside = skin.surface.signed(samples.at(start))[0] > -1e-4

    scenes = []
    for label, posed in posed_bodies(body_collection, skin, heads, turn):
        scenes.append((label, posed, skin_matrices(
            table, pose_matrices(names, heads, POSES[label], turn))))

    def count(delta):
        out = {}
        for label, posed, matrices in scenes:
            away = posed.signed(samples.at(transform(matrices, start + delta)))[0]
            out[label] = int((outside & (away < -0.0005) & (away > -0.03)).sum())
        return out

    delta = np.zeros_like(start)
    before = count(delta)
    if not repair or not any(before.values()):
        return before, before, 0.0
    # Only let the fabric out, evenly and by a few millimetres. Following every point that
    # pokes through in a deep squat would ruin the shape at rest.
    _away, _hit, outward = skin.surface.signed(start)
    outward = unit(smooth(outward, edges, 10))
    near = neighbours(start, 0.02)
    amount = np.zeros(len(start))
    for _ in range(rounds):
        need = np.zeros(len(start))
        for _label, posed, matrices in scenes:
            away = posed.signed(samples.at(
                transform(matrices, start + outward * amount[:, None])))[0]
            short = np.where(outside & (away > -0.03), np.clip(-away, 0, limit), 0)
            part = samples.to_vertices(np.repeat(short[:, None], 3, axis=1), short)[:, 0]
            need = np.maximum(need, part)
        amount = np.minimum(blur(amount + need, near), limit)
    best, after = np.zeros_like(start), before
    for share in (1, 0.5, 0.25):
        delta = outward * (amount * share)[:, None]
        now = count(delta)
        if sum(now.values()) < sum(after.values()) and not (
                crumpled(start, start + delta, proper(faces)).any()):
            best, after = delta, now
            break
    if after is before:
        return before, before, 0.0
    best = SmallParts(start, faces).keep(start + best) - start
    move_garment(objects, parts, best[inverse])
    return before, after, float(np.linalg.norm(best, axis=1).max())


def cover_tips(co, tris, body, gap, depth=0.01):
    """Let the fabric out where a small part of the body sticks through a face.

    The other checks test points of the fabric; this one tests the points of the body.
    """
    first, inverse = weld(co)
    start, faces = co[first].copy(), proper(inverse[tris])
    normals = body.normals
    broad = unit(smooth(normals, body.edges, 12))
    inside = ((body.co > start.min(0) - 0.01) & (body.co < start.max(0) + 0.01)).all(1)
    tips = np.unique(np.flatnonzero(inside)[weld(body.co[inside])[0]]) if inside.any() else ()
    # Skin folds face each other and are not meant to carry the fabric.
    tips = [tip for tip in tips if normals[tip] @ broad[tip] > 0.6 and body.tree.ray_cast(
        Vector(body.co[tip] + broad[tip] * 0.0005), Vector(broad[tip]), 0.04)[2] is None]
    original = start.copy()
    near = None
    for _ in range(4):
        tree = BVHTree.FromPolygons(start.tolist(), faces.tolist())
        need, way = np.zeros(len(start)), np.zeros((len(start), 3))
        for tip in tips:
            _hit, _normal, face, away = tree.ray_cast(
                Vector(body.co[tip]), Vector(-broad[tip]), depth)
            if face is None:
                continue
            for corner in faces[face]:
                if away + gap > need[corner]:
                    need[corner], way[corner] = away + gap, broad[tip]
        if not need.any():
            break
        near = near or neighbours(start, 0.015)
        a, b, share = near
        amount = np.zeros(len(start))
        np.maximum.at(amount, a, need[b] * share)
        total = np.stack([np.bincount(a, (need[b] * share) * way[b, k], minlength=len(start))
                          for k in range(3)], axis=1)
        start += unit(total) * amount[:, None]
    for _ in range(6):  # rather a little skin than a crease
        bad = crumpled(original, start, faces)
        if near is None or not bad.any():
            break
        back = np.zeros(len(start))
        np.maximum.at(back, near[0], bad[near[1]].astype(float))
        start = start + (original - start) * back[:, None]
    return start[inverse]


def proper(faces):
    """Faces with three different corners."""
    return faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2])
                 & (faces[:, 2] != faces[:, 0])]


def neighbours(co, reach):
    """Pairs of vertices closer than reach, with a weight that fades with the distance.

    Works through space, so the inner and outer layer of thick fabric stay together.
    """
    tree = KDTree(len(co))
    for number, place in enumerate(co):
        tree.insert(Vector(place), number)
    tree.balance()
    a, b, w = [], [], []
    for number, place in enumerate(co):
        for _co, other, distance in tree.find_n(Vector(place), 60):
            if distance < reach:
                a.append(number)
                b.append(other)
                w.append((1 - (distance / reach) ** 2) ** 2)
    return np.array(a), np.array(b), np.array(w)


def blur(values, near):
    a, b, w = near
    size = len(values)
    return np.bincount(a, w * values[b], minlength=size) / np.bincount(a, w, minlength=size)


# -------------------------------------------------------------- other bodies

def light_body(surface, limit=16000):
    """Light copy of a body for matching; Angel has over 100,000 vertices."""
    if len(surface.co) <= limit:
        return surface.co, surface.tris
    mesh = bpy.data.meshes.new("cp77_tmp")
    mesh.from_pydata(surface.co.tolist(), [], surface.tris.tolist())
    mesh = decimated(mesh, limit / len(surface.co))
    mesh.calc_loop_triangles()
    co = np.array([v.co for v in mesh.vertices], dtype=float)
    tris = np.array([f.vertices for f in mesh.loop_triangles], dtype=np.int64)
    bpy.data.meshes.remove(mesh)
    return co, tris


def presses_of(garment, settings):
    chosen = getattr(garment, "cp77_press", "AUTO")
    return chosen if chosen != "AUTO" or settings["presses"] else "OFF"


def make_variant(collection, source_collection, target_collection, label, settings):
    """Copy a Cyberpunk garment and refit it from one V body to another."""
    target = body_surface(target_collection)
    check_arms(target, cyberpunk_joints(target_collection), np.eye(3))
    light = Surface(*light_body(body_surface(source_collection)))
    final, _matched = wrap(light.co, light.tris, target)
    shift = final - light.co

    new = bpy.data.collections.new(f"{re.sub('_CP77$', '', collection.name)}_{safe_name(label)}")
    bpy.context.scene.collection.children.link(new)
    rig = armature_of(collection)
    rig_copy = rig.copy()
    rig_copy.data = rig.data.copy()
    new.objects.link(rig_copy)
    objects = []
    for obj in body_meshes(collection):
        copy = obj.copy()
        copy.data = obj.data.copy()
        new.objects.link(copy)
        copy.parent = rig_copy
        for modifier in copy.modifiers:
            if modifier.type == "ARMATURE":
                modifier.object = rig_copy
        objects.append(copy)
    bpy.context.view_layer.update()

    co, tris, parts = pack(objects)
    first, inverse = weld(co)
    _hit, corner, bary, _normal = light.closest(co[first])
    delta = (shift[corner] * bary[:, :, None]).sum(1)
    delta = smooth(delta, unique_edges(inverse[tris]), 6)[inverse]
    moved, left = push_out(co + delta, tris, target, settings["gap"], depth=0.04)
    moved = SmallParts(co, tris).keep(moved, target, settings["gap"])
    move_garment(objects, parts, moved - co)
    if any(o.data.shape_keys for o in objects):
        add_garment_support(objects, target_collection, settings["support_offset"],
                            presses_of(collection, settings), getattr(collection, "cp77_squeeze", "AUTO"))
    return new, left


# ------------------------------------------------------------------- textures

CHANNELS = (  # (output name, words in socket names, words in file names)
    ("Normal", ("normal",), ("normal", "nrm", "_nm", "_n")),
    ("Bump", ("bump", "height", "displacement"), ("bump", "height", "disp", "_b")),
    ("Roughness", ("rough",), ("rough", "_r")),
    ("Metalness", ("metal",), ("metal", "_m")),
    ("Opacity", ("alpha", "opacity", "cutout", "transparen"),
     ("opacity", "alpha", "cutout", "trans", "_o", "_t")),
    ("BaseColor", ("base color", "diffuse", "albedo", "color"),
     ("basecolor", "diffuse", "albedo", "diff", "color", "_d")),
)


def socket_channel(link):
    if link.to_node.type == "NORMAL_MAP":
        return "Normal"
    if link.to_node.type in {"BUMP", "DISPLACEMENT"} and link.to_socket.name != "Normal":
        return "Bump"
    text = f"{link.to_node.label} {link.to_socket.name}".lower()
    if any(word in text for word in ("translucen", "subsurface", "sheen", "coat", "emission",
                                     "specular", "refract")):
        return "Lain"
    for channel, words, _files in CHANNELS[:5]:
        if any(word in text for word in words):
            return channel
    if link.to_node.type in {"BSDF_PRINCIPLED", "GROUP", "BSDF_DIFFUSE"}:
        return "BaseColor" if "color" in text or "diffuse" in text else None
    return None


def picture_behind(socket):
    """The image that feeds a socket unchanged, as (image, channel or None, inverted).

    None when something else is connected, such as a Mix, a Noise or a Mapping node; the
    result of those can only be found by baking.
    """
    part, flip = None, False
    while socket.links:
        link = socket.links[0]
        node, output = link.from_node, link.from_socket.name
        if node.type == "REROUTE":
            socket = node.inputs[0]
        elif node.type in {"SEPARATE_COLOR", "SEPRGB"} and output[0] in "RGB" and (
                getattr(node, "mode", "RGB") == "RGB"):
            part, socket = "RGB".index(output[0]), node.inputs[0]
        elif node.type == "INVERT" and not node.inputs[0].links and (
                node.inputs[0].default_value == 1):
            flip, socket = not flip, node.inputs["Color"]
        elif node.type == "TEX_IMAGE" and node.image and node.projection == "FLAT":
            place = node.inputs["Vector"].links
            if place and not (place[0].from_node.type in {"UVMAP", "TEX_COORD"}
                              and place[0].from_socket.name == "UV"):
                return None
            return node.image, 3 if output == "Alpha" else part, flip
        else:
            return None
    return None


LOOK_NODE = "cp77_look"  # shows the chosen Look in the viewport; export reads past it


def alpha_socket(shader):
    """The socket that really holds the fabric's opacity: before the Look preview node."""
    socket = shader.inputs["Alpha"]
    if socket.links and socket.links[0].from_node.name == LOOK_NODE:
        socket = socket.links[0].from_node.inputs[0]
    return socket


def preview_look(garment):
    """Show in the viewport what the game will show for the chosen Look."""
    style = (garment.cp77_thin_mode if garment.cp77_thin else "OFF") if hasattr(
        garment, "cp77_thin") else "SOFT"
    operation, value, method = {"OFF": ("MAXIMUM", 1.0, "DITHERED"),
                                "CUTOUT": ("GREATER_THAN", 0.4, "DITHERED"),
                                "FILM": ("MULTIPLY", 1.0, "BLENDED")}.get(style, ("MULTIPLY", 1.0, "DITHERED"))
    materials = {m for obj in body_meshes(garment) for m in obj.data.materials if m}
    for color in getattr(garment, "cp77_colors", ()):
        materials |= {part.material for part in color.parts if part.material}
    for material in materials:
        shader = principled(material)
        if not shader:
            continue
        tree, socket = material.node_tree, shader.inputs["Alpha"]
        node = tree.nodes.get(LOOK_NODE)
        if node is None:
            if not socket.links and socket.default_value >= 0.999:
                continue  # solid fabric: nothing to show
            node = tree.nodes.new("ShaderNodeMath")
            node.name = node.label = LOOK_NODE
            node.location = (shader.location.x - 180, shader.location.y - 620)
            if socket.links:
                tree.links.new(socket.links[0].from_socket, node.inputs[0])
            else:
                node.inputs[0].default_value = socket.default_value
            tree.links.new(node.outputs[0], socket)
        node.operation, node.inputs[1].default_value = operation, value
        if hasattr(material, "surface_render_method"):
            material.surface_render_method = method
        else:
            material.blend_method = {"BLENDED": "BLEND"}.get(method, "HASHED")


def look_changed(garment, _context):
    if not QUIET:
        preview_look(garment)


def opacity_source(material):
    """(picture or None, strength) of the opacity; strength None when it is made with nodes."""
    shader = principled(material) if material else None
    if not shader:
        return None, None
    socket, strength = alpha_socket(shader), 1.0
    if not socket.links:
        return None, float(socket.default_value)
    node = socket.links[0].from_node
    if node.type == "MATH" and node.operation == "MULTIPLY" and not node.inputs[1].links:
        socket, strength = node.inputs[0], float(node.inputs[1].default_value)
    picture = picture_behind(socket)
    return picture, strength if picture else None


def opacity_pixels(material, size, exact=None):
    """Opacity (height, width), or None when it has to be baked."""
    picture, strength = opacity_source(material)
    if picture:
        pixels = read_picture(picture, size, exact)
        return None if pixels is None else pixels[..., 0] * strength
    if strength is None:
        return None
    wide, high = exact or (64, 64)
    return np.full((high, wide), strength, dtype=np.float32)


def set_opacity(material, strength):
    """Make the fabric thinner, on top of its opacity texture."""
    shader = principled(material)
    if not shader or strength > 0.99:
        return
    socket = shader.inputs["Alpha"]
    if not socket.links:
        socket.default_value = strength
        return
    tree, source = material.node_tree, socket.links[0].from_socket
    node = tree.nodes.new("ShaderNodeMath")
    node.operation, node.label = "MULTIPLY", "Opacity"
    node.location = (shader.location.x - 200, shader.location.y - 500)
    node.inputs[1].default_value = strength
    tree.links.new(source, node.inputs[0])
    tree.links.new(node.outputs[0], socket)


def principled(material):
    nodes = material.node_tree.nodes if getattr(material, "node_tree", None) else ()
    found = [n for n in nodes if n.type == "BSDF_PRINCIPLED"]
    return next((n for n in found if n.outputs[0].links), found[0] if found else None)


def material_textures(material):
    """Channel -> (image, colour channel, inverted), read from the Principled BSDF."""
    found, shader = {}, principled(material)
    if shader:
        for channel, socket in (("BaseColor", "Base Color"), ("Roughness", "Roughness"),
                                ("Metalness", "Metallic"), ("Opacity", "Alpha")):
            found[channel] = (opacity_source(material)[0] if channel == "Opacity"
                              else picture_behind(shader.inputs[socket]))
        links = shader.inputs["Normal"].links
        node = links[0].from_node if links else None
        if node and node.type == "NORMAL_MAP" and node.space == "TANGENT" and (
                not node.inputs["Strength"].links and node.inputs["Strength"].default_value == 1):
            found["Normal"] = picture_behind(node.inputs["Color"])
        found = {channel: picture for channel, picture in found.items() if picture}
        return found
    return {c: (image, None, False) for c, image in guessed_textures(material).items()}


SOCKETS = {"BaseColor": "Base Color", "Normal": "Normal", "Roughness": "Roughness",
           "Metalness": "Metallic", "Opacity": "Alpha"}


def bake_socket(material, objects, channel, size):
    """What the nodes behind one Principled input look like on the UV map, as pixels."""
    scene, layer = bpy.context.scene, bpy.context.view_layer
    if layer.objects.active and layer.objects.active.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    chosen, active = [o for o in layer.objects if o.select_get()], layer.objects.active
    before = scene.render.engine, scene.cycles.samples, scene.cycles.device
    room = bpy.data.collections.new("cp77_bake")
    scene.collection.children.link(room)
    image = bpy.data.images.new("cp77_bake", size, size, alpha=False)
    image.colorspace_settings.name = "sRGB" if channel == "BaseColor" else "Non-Color"
    copy, meshes = material.copy(), []
    try:
        tree, shader = copy.node_tree, principled(copy)
        target = tree.nodes.new("ShaderNodeTexImage")
        target.image = image
        for node in tree.nodes:
            node.select = node == target
        tree.nodes.active = target
        output = tree.get_output_node("CYCLES") or tree.nodes.new("ShaderNodeOutputMaterial")
        if channel == "Normal":
            tree.links.new(shader.outputs[0], output.inputs["Surface"])
        else:
            light = tree.nodes.new("ShaderNodeEmission")
            source = alpha_socket(shader) if channel == "Opacity" else shader.inputs[SOCKETS[channel]]
            tree.links.new(source.links[0].from_socket, light.inputs[0])
            tree.links.new(light.outputs[0], output.inputs["Surface"])
        for obj in objects:
            part = bpy.data.objects.new("cp77_bake", obj.data.copy())
            meshes.append(part.data)
            part.matrix_world = obj.matrix_world
            room.objects.link(part)
            part.shape_key_clear()
            part.data.materials.clear()
            part.data.materials.append(copy)
            if not part.data.uv_layers:
                raise ValueError(f"{obj.name} has no UV map.")
            # The game repeats textures, so faces beyond the first tile go back into it.
            count = len(part.data.loops)
            uv, start = np.empty(count * 2, np.float32), np.empty(len(part.data.polygons), int)
            part.data.uv_layers.active.data.foreach_get("uv", uv)
            part.data.polygons.foreach_get("loop_start", start)
            uv = uv.reshape(-1, 2)
            sizes = np.diff(np.append(start, count))
            uv -= np.repeat(np.floor(np.add.reduceat(uv, start) / sizes[:, None]), sizes, axis=0)
            tile = part.data.uv_layers.new(name="cp77_tile")
            tile.data.foreach_set("uv", uv.astype(np.float32).ravel())
            part.data.uv_layers.active = tile
        layer.update()
        for obj in chosen:
            obj.select_set(False)
        for part in room.objects:
            part.select_set(True)
        layer.objects.active = room.objects[0]
        scene.render.engine = "CYCLES"
        scene.cycles.samples, scene.cycles.device = 4, cycles_device() if size >= 2048 else "CPU"
        bpy.ops.object.bake(
            type="NORMAL" if channel == "Normal" else "EMIT", target="IMAGE_TEXTURES",
            save_mode="INTERNAL", normal_space="TANGENT", normal_r="POS_X", normal_g="POS_Y",
            normal_b="POS_Z", margin=16, use_clear=True, use_selected_to_active=False)
        pixels = np.empty(size * size * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        return pixels.reshape(size, size, 4)
    finally:
        scene.render.engine, scene.cycles.samples, scene.cycles.device = before
        for part in list(room.objects):
            bpy.data.objects.remove(part)
        for mesh in meshes:
            bpy.data.meshes.remove(mesh)
        bpy.data.collections.remove(room)
        bpy.data.materials.remove(copy)
        bpy.data.images.remove(image)
        for obj in chosen:
            obj.select_set(True)
        layer.objects.active = active


def guessed_textures(material):
    """For materials without a Principled BSDF: follow the links, then guess from file names."""
    found, unsure = {}, []
    for channel, path in json.loads(material.get("cp77_maps", "{}")).items():
        if Path(path).is_file():
            found[channel] = load_picture(path, channel)
    tree = getattr(material, "node_tree", None)
    if found or not tree:
        return found
    for node in tree.nodes:
        if node.type != "TEX_IMAGE" or not node.image:
            continue
        channel, front, seen = None, [node], set()
        while front and not channel:
            current = front.pop(0)
            if current in seen:
                continue
            seen.add(current)
            for socket in current.outputs:
                for link in socket.links:
                    channel = channel or socket_channel(link)
                    front.append(link.to_node)
        if channel == "Lain":
            continue
        if channel:
            found.setdefault(channel, node.image)
        else:
            unsure.append(node.image)
    for image in unsure:
        stem = Path(image.filepath or image.name).stem.lower()
        for channel, _words, files in CHANNELS:
            if any(stem.endswith(w) if w.startswith("_") else w in stem for w in files):
                found.setdefault(channel, image)
                break
    return found


def load_picture(path, channel):
    image = bpy.data.images.load(path, check_existing=True)
    if channel != "BaseColor":
        image.colorspace_settings.name = "Non-Color"
    return image


def show_textures(material, maps, color=None):
    """Connect the DAZ textures to a Principled BSDF, where they can be seen and replaced."""
    material["cp77_maps"] = json.dumps({k: str(v) for k, v in maps.items()}, sort_keys=True)  # its look
    material.use_nodes = True
    tree, shader = material.node_tree, principled(material)

    def add(kind, height, target=None, output=0):
        node = tree.nodes.new(kind)
        node.location = (shader.location.x - (600 if kind == "ShaderNodeTexImage" else 250), height)
        if target:
            tree.links.new(node.outputs[output], target)
        return node

    inputs = shader.inputs
    if color:
        inputs["Base Color"].default_value = (*(linear(c) for c in color), 1)
    normal = inputs["Normal"]
    for row, channel in enumerate(("BaseColor", "Metalness", "Roughness", "Opacity",
                                   "Bump", "Normal")):
        if channel not in maps or not Path(maps[channel]).is_file():
            continue
        height = 300 - 280 * row
        if channel == "Bump":
            node = add("ShaderNodeBump", height, normal)
            node.inputs["Strength"].default_value = 0.2
            target, normal = node.inputs["Height"], node.inputs["Normal"]
        elif channel == "Normal":
            target = add("ShaderNodeNormalMap", height, normal).inputs["Color"]
        else:
            target = inputs[{"BaseColor": "Base Color", "Metalness": "Metallic",
                             "Opacity": "Alpha"}.get(channel, channel)]
        add("ShaderNodeTexImage", height, target).image = load_picture(maps[channel], channel)


def linear(value):
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def srgb(value):
    value = np.clip(value, 0, 1)
    return np.where(value <= 0.0031308, value * 12.92, 1.055 * value ** (1 / 2.4) - 0.055)


def read_picture(picture, size=2048, exact=None, color=False):
    """Pixels (height, width, 4) of one picture from material_textures, or None."""
    image, part, flip = picture
    copy = image.copy()
    try:
        if not copy.size[0] or not copy.size[1]:
            return None
        # WolvenKit rejects odd sizes; powers of two work with every compression.
        wanted = exact or [min(size, 2 ** round(np.log2(side))) for side in copy.size]
        if list(wanted) != list(copy.size):
            copy.scale(*wanted)
        pixels = np.empty(copy.size[0] * copy.size[1] * 4, dtype=np.float32)
        copy.pixels.foreach_get(pixels)
        pixels = pixels.reshape(copy.size[1], copy.size[0], 4)
        if color and copy.is_float:
            pixels[..., :3] = srgb(pixels[..., :3])
    finally:
        bpy.data.images.remove(copy)
    if part is not None:
        pixels[..., :3] = pixels[..., part, None]
        pixels[..., 3] = 1
    if flip:
        pixels[..., :3] = 1 - pixels[..., :3]
    return pixels


def write_picture(pixels, path, color=False):
    height, width = pixels.shape[:2]
    out = bpy.data.images.new("cp77_tex", width, height, alpha=True)
    try:
        out.colorspace_settings.name = "sRGB" if color else "Non-Color"
        out.pixels.foreach_set(np.ascontiguousarray(pixels, dtype=np.float32).ravel())
        out.file_format = "PNG"
        out.filepath_raw = str(path)
        out.save()
    finally:
        bpy.data.images.remove(out)


def save_texture(picture, path, size, channel):
    pixels = read_picture(picture, size, color=channel == "BaseColor")
    if pixels is None:
        return False
    if channel == "Normal":
        pixels[..., 1] = 1 - pixels[..., 1]  # Cyberpunk uses DirectX normals, DAZ OpenGL
    write_picture(pixels, path, channel == "BaseColor")
    return True


def export_textures(objects, folder, size):
    """Save the textures of each material."""
    folder.mkdir(parents=True, exist_ok=True)
    lines, done, saved = [], set(), 0
    for obj in objects:
        for material in filter(None, obj.data.materials):
            if material in done:
                continue
            done.add(material)
            textures = material_textures(material)
            label = material.get("cp77_name", material.name)
            name = safe_name(label)
            lines.append(f"[{label}]")
            for channel, picture in sorted(textures.items()):
                path = folder / f"{name}_{channel}.png"
                if save_texture(picture, path, size, channel):
                    saved += 1
                    lines.append(f"  {channel}: {path.name}")
                else:
                    lines.append(f"  {channel}: COULD NOT BE READ ({picture[0].name})")
            missing = [c for c in ("BaseColor", "Normal", "Roughness") if c not in textures]
            if missing:
                lines.append(f"  missing: {', '.join(missing)}")
            if "Opacity" in textures:
                lines.append("  uses transparency: metal_base.remt alone is not enough")
    return saved, lines


# --------------------------------------------------------------- checks

@phase("checks")
def check_garment(collection, body_collection):
    """Returns (errors, warnings)."""
    errors, warnings = [], []
    meshes = [o for o in collection.all_objects if o.type == "MESH"]
    rigs = [o for o in collection.all_objects if o.type == "ARMATURE"]
    if not meshes:
        return ["The collection contains no mesh."], warnings
    if len(rigs) != 1:
        errors.append(f"There must be exactly one armature, found {len(rigs)}.")
    bones = {b.name for rig in rigs for b in rig.data.bones}
    numbers, support, size = [], [], 0
    for obj in sorted(meshes, key=lambda o: o.name):
        mesh, name = obj.data, obj.name
        match = re.match(r"submesh_(\d+)_LOD_1(\.\d+)?$", name)
        if match:
            numbers.append(int(match[1]))
        else:
            errors.append(f"{name}: name must be submesh_00_LOD_1, submesh_01_LOD_1 and so on.")
        if not mesh.polygons:
            errors.append(f"{name}: has no faces.")
            continue
        uv = mesh.uv_layers.active
        corner = np.empty(len(mesh.loops), dtype=np.int64)
        mesh.loops.foreach_get("vertex_index", corner)
        real = len(mesh.vertices)
        if uv:
            flat = np.empty(len(mesh.loops) * 2, dtype=np.float32)
            uv.uv.foreach_get("vector", flat)
            flat = flat.reshape(-1, 2)
            key = np.column_stack([corner, np.round(flat * 1e5).astype(np.int64)])
            real = len(np.unique(key, axis=0))
            if np.ptp(flat, axis=0).max() < 1e-6:
                errors.append(f"{name}: UV map is empty.")
        else:
            errors.append(f"{name}: has no UV map.")
        if real > MAX_VERTICES:
            errors.append(f"{name}: {real} vertices after UV seams, the limit is {MAX_VERTICES}.")
        # Estimate: 56 bytes per vertex (with GarmentSupport) + 2 bytes per index.
        size += real * 56 + sum(p.loop_total - 2 for p in mesh.polygons) * 6
        totals = [(sum(g.weight for g in v.groups), sum(g.weight > 0 for g in v.groups))
                  for v in mesh.vertices]
        empty = sum(total < 1e-4 for total, _n in totals)
        if empty:
            errors.append(f"{name}: {empty} vertices without weights.")
        if max(n for _t, n in totals) > MAX_INFLUENCES:
            warnings.append(f"{name}: a vertex has more than {MAX_INFLUENCES} weights.")
        alien = [g.name for g in obj.vertex_groups if g.name not in bones]
        if alien:
            errors.append(f"{name}: vertex groups without a bone: {', '.join(alien[:3])}.")
        extra = [m.name for m in obj.modifiers if m.type != "ARMATURE"]
        if extra:
            warnings.append(f"{name}: modifiers not applied: {', '.join(extra)}.")
        keys = [k.name for k in mesh.shape_keys.key_blocks] if mesh.shape_keys else []
        support.append(GS_KEY in keys)
        strange = [k for k in keys[1:] if k != GS_KEY]
        if strange:
            warnings.append(f"{name}: shape keys ignored by WolvenKit: {', '.join(strange[:3])}.")
    if size > MAX_BUFFER:
        warnings.append(f"Mesh size is about {size / 1e6:.1f} MB. Above 1.4 MB, WolvenKit 9.1.1 "
                        "may write files the game cannot read; lower 'Max vertices'.")
    if numbers and sorted(numbers) != list(range(len(numbers))):
        errors.append("Submesh numbers do not count up from 00, or some are duplicates.")
    if any(support) and not all(support):
        errors.append("Only some submeshes have GarmentSupport; WolvenKit will drop it.")
    elif not any(support):
        warnings.append("No GarmentSupport yet.")
    if body_collection:
        body = body_surface(body_collection)
        co, _tris, _parts = pack([o for o in meshes if o.data.polygons])
        away = body.signed(co)[0]
        inside = int(((away < -1e-4) & (away > -0.02)).sum())
        if inside:
            warnings.append(f"{inside} vertices poke through the skin at rest.")
    return errors, warnings


def show_report(title, lines):
    """Report in the Text Editor and the console."""
    text = bpy.data.texts.get(REPORT) or bpy.data.texts.new(REPORT)
    text.clear()
    text.write("\n".join([title, "=" * len(title), *lines, ""]))
    print(text.as_string())


# -------------------------------------------------------------------- export

BONE_AXES = {  # glTF rotation (x, y, z, w) of some bones in the meshes that WolvenKit exports
    "Hips": (0.70407, 0.70408, 0.06544, -0.06544),
    "Spine": (0.70404, 0.70404, -0.06577, 0.06577),
    "LeftUpLeg": (-0.003, -0.01776, -0.73753, 0.67507),
    "RightUpLeg": (0.67507, 0.73753, -0.01776, 0.003),
    "LeftLeg": (-0.01832, -0.03178, -0.73731, 0.67456),
    "LeftFoot": (-0.34139, -0.31717, -0.61109, 0.63986),
}


def restore_bone_axes(path):
    """Give the bones in a .glb the axes of the game. Returns False when it has no rig.

    WolvenKit copies the bone rotations into the .mesh, but importers such as the WolvenKit
    add-on turn the axes of every bone to suit Blender. A wrong axis twists the clothing.
    """
    data = path.read_bytes()
    size = struct.unpack("<I", data[12:16])[0]
    scene, binary = json.loads(data[20:20 + size]), bytearray(data[20 + size:])
    if not scene.get("skins"):
        return False
    nodes = scene["nodes"]
    joints = {index for skin in scene["skins"] for index in skin["joints"]}

    def turn(values):
        return Quaternion((values[3], *values[:3]))

    # The same turn D for every bone: rotation in the file = game rotation * D
    turns = [turn(BONE_AXES[nodes[i]["name"]]).inverted()
             @ turn(nodes[i].get("rotation", (0, 0, 0, 1)))
             for i in joints if nodes[i].get("name") in BONE_AXES]
    if not turns or turns[0].angle < 0.02 or turns[0].angle > 6.26:
        return True
    extra = turns[0]
    if any(extra.rotation_difference(other).angle % 6.2832 > 0.02
           and extra.rotation_difference(other).angle < 6.26 for other in turns):
        return True  # not a change of axes but another skeleton or pose
    back = extra.inverted()
    parents = {child: i for i, node in enumerate(nodes) for child in node.get("children", ())}
    for index in joints:
        node = nodes[index]
        rotation = turn(node.get("rotation", (0, 0, 0, 1))) @ back
        if parents.get(index) in joints:
            rotation = extra @ rotation
            node["translation"] = list(extra @ Vector(node.get("translation", (0, 0, 0))))
        node["rotation"] = [rotation.x, rotation.y, rotation.z, rotation.w]
    matrix = extra.to_matrix().to_4x4()
    for skin in scene["skins"]:
        accessor = scene["accessors"][skin["inverseBindMatrices"]]
        view = scene["bufferViews"][accessor["bufferView"]]
        start = 8 + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        for number in range(accessor["count"]):
            place = start + 64 * number
            inverse = Matrix([struct.unpack_from("<4f", binary, place + 16 * k) for k in range(4)])
            inverse = (matrix @ inverse.transposed()).transposed()  # stored column by column
            struct.pack_into("<16f", binary, place, *(v for row in inverse for v in row))
    text = json.dumps(scene, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(text) + len(binary))
                     + struct.pack("<I4s", len(text), b"JSON") + text + binary)
    return True


def drop_empty_groups(meshes):
    """Remove vertex groups that hold no weight. WolvenKit refuses to export a mesh with them."""
    removed = 0
    for obj in meshes:
        used = set()
        for vertex in obj.data.vertices:
            used.update(g.group for g in vertex.groups if g.weight > 1e-6)
        for group in [g for g in obj.vertex_groups if g.index not in used]:
            obj.vertex_groups.remove(group)
            removed += 1
    return removed


def real_vertices(mesh):
    """Vertices as the game counts them: split where the UV map has seams."""
    uv = mesh.uv_layers.active
    if not uv or not len(mesh.loops):
        return len(mesh.vertices)
    corner = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corner)
    flat = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    uv.uv.foreach_get("vector", flat)
    key = np.column_stack([corner, np.round(flat.reshape(-1, 2) * 1e5).astype(np.int64)])
    return len(np.unique(key, axis=0))


def both_sides(mesh):
    """Give every open piece of single-layer fabric a back side: a copy with the faces turned
    around, carrying the same UVs, weights and shape keys. Closed pieces (thick fabric, buttons,
    bones) already show from every side. Returns the number of faces added."""
    bm = bmesh.new()
    bm.from_mesh(mesh)
    try:
        seen, chosen = set(), []
        for start in bm.faces:
            if start.index in seen:
                continue
            island, stack, opened = [], [start], False
            seen.add(start.index)
            while stack:
                face = stack.pop()
                island.append(face)
                for edge in face.edges:
                    if len(edge.link_faces) == 1:
                        opened = True
                    for other in edge.link_faces:
                        if other.index not in seen:
                            seen.add(other.index)
                            stack.append(other)
            if opened:
                chosen += island
        if not chosen:
            return 0
        share = sum(len(f.verts) for f in chosen) / max(sum(len(f.verts) for f in bm.faces), 1)
        if real_vertices(mesh) * (1 + share) > MAX_VERTICES * 0.95:
            return 0  # would pass the game's limit: keep one side
        verts = list({v for f in chosen for v in f.verts})
        edges = list({e for f in chosen for e in f.edges})
        made = bmesh.ops.duplicate(bm, geom=verts + edges + chosen)
        added = [g for g in made["geom"] if isinstance(g, bmesh.types.BMFace)]
        bmesh.ops.reverse_faces(bm, faces=added)
        bm.to_mesh(mesh)
        mesh.update()
        return len(added)
    finally:
        bm.free()


def doubled_for_export(meshes):
    """Swap in meshes with back sides for the export. Returns what to put back."""
    try:
        wanted = bpy.context.scene.cp77_bridge.double
    except AttributeError:
        wanted = True
    swaps = []
    for obj in meshes:
        copy = obj.data.copy()
        stripped = False
        for name in (PROBLEM_ATTR, DAZ_ATTR):  # only for the viewport
            layer = copy.color_attributes.get(name) or copy.attributes.get(name)
            if layer:
                try:
                    copy.color_attributes.remove(layer) if name == PROBLEM_ATTR else copy.attributes.remove(layer)
                    stripped = True
                except (RuntimeError, TypeError):
                    pass
        if (wanted and both_sides(copy)) or stripped:
            swaps.append((obj, obj.data))
            obj.data = copy
        else:
            bpy.data.meshes.remove(copy)
    return swaps


def undo_doubled(swaps):
    for obj, mesh in swaps:
        copy = obj.data
        obj.data = mesh
        bpy.data.meshes.remove(copy)


@phase("meshes")
def export_garment(context, collection, path):
    meshes = [o for o in collection.all_objects if o.type == "MESH"]
    rig = armature_of(collection)
    drop_empty_groups(meshes)
    if path.exists():
        backup = path.with_suffix(".glb.bak")
        if not backup.exists():
            shutil.copy2(path, backup)
    # Blender adds .001 to duplicate names; give the real names back for a moment.
    renamed = []
    for obj in meshes:
        wanted = re.sub(r"\.\d+$", "", obj.name)
        if wanted != obj.name:
            other, own = bpy.data.objects.get(wanted), obj.name
            if other:
                other.name = "cp77_swap"
            obj.name = wanted
            renamed.append((obj, own, other, wanted))
    selected, active = list(context.selected_objects), context.view_layer.objects.active
    for obj in selected:
        obj.select_set(False)
    # Blender leaves hidden objects out, and without the rig the clothing would not move.
    hidden = [(obj, obj.hide_viewport, obj.hide_get()) for obj in [*meshes, rig]]
    for obj in [*meshes, rig]:
        obj.hide_viewport = False
        obj.hide_set(False)
        obj.select_set(True)
    context.view_layer.objects.active = meshes[0]
    swaps = []
    remove_game_view(meshes)
    try:
        swaps = doubled_for_export(meshes)
        if hasattr(bpy.types, "EXPORT_SCENE_OT_cp77_glb"):
            result = bpy.ops.export_scene.cp77_glb(
                filepath=str(path), limit_selected=True, is_skinned=True, export_poses=False)
            tool = "WolvenKit add-on"
        else:
            result = bpy.ops.export_scene.gltf(
                filepath=str(path), export_format="GLB", use_selection=True, export_yup=True,
                export_skins=True, export_all_influences=True, export_morph=True,
                export_morph_normal=False, export_attributes=True, export_animations=False,
                export_tangents=True, export_materials="PLACEHOLDER", export_apply=False)
            tool = "Blender's glTF exporter"
    finally:
        undo_doubled(swaps)
        for obj, own, other, wanted in reversed(renamed):
            obj.name = own
            if other:
                other.name = wanted
        for obj, viewport, eye in hidden:
            obj.select_set(False)
            obj.hide_set(eye)
            obj.hide_viewport = viewport
        for obj in selected:
            obj.select_set(True)
        context.view_layer.objects.active = active
    if "FINISHED" not in result or not path.is_file():
        raise ValueError("Export failed. See the System Console.")
    if not restore_bone_axes(path):
        raise ValueError("The rig is missing in the .glb, so the clothing would not move. Make "
                         f"'{rig.name}' visible in the Outliner and export again.")
    return tool


# ------------------------------------------------------------ DAZ send script

SEND_SCRIPT = r"""// DAZ Studio version 4.x filetype DAZ Script
// CP77 DAZ Bridge by ryourbee. Works in DAZ Studio 4.x and 6.x.
// Send: sends the clothing worn by Genesis to Blender, or only the garments that are selected.
// Toolkit: a window that checks the clothing first, picks what to send, has tools for posing,
// V's shape, unfitted clothing and dForce, and keeps the add-on and these scripts up to date.
(function () {
    var sMode = %MODE%; // "send" or "toolkit"
    var sTitle = (sMode === "toolkit" ? "CP77 Toolkit " : "CP77 Send ") + %LABEL%;
    var sLaunchTweak = %LAUNCH_TWEAK%; // .cmd files in the jobs folder (Windows)
    var sLaunchAuto = %LAUNCH_AUTO%;
    var bTweak = %TWEAK%; // true = open Blender to tweak, false = export right away
    var sBlender = %BLENDER%;
    var sAddon = %ADDON%;
    var sJobs = %JOBS%;
    var sMorph = %MORPH%;
    var sVersion = %VERSION%;
    var sRepo = %REPO%;
    var sHelper = %HELPER%;
    var oSkip = /eyelash|eyebrow|brows|tear|mouth|eyes|hair|scalp|beard|genital|anatom/i;

    function text(sValue) {
        return "\"" + encodeURI(String(sValue)).replace(/"/g, "%22") + "\"";
    }

    function meshOf(oNode) {
        var oObject = oNode.getObject();
        var oShape = oObject ? oObject.getCurrentShape() : null;
        return oShape && oShape.inherits("DzFacetShape") ? oObject : null;
    }

    function vertexText(oGeom) {
        var i, v, aLines = [];
        var nCount = oGeom.getNumVertices();
        for (i = 0; i < nCount; i++) {
            v = oGeom.getVertex(i);
            aLines.push(v.x + "," + v.y + "," + v.z);
        }
        return "[" + aLines.join(",\n") + "]";
    }

    function writeVertices(oFile, oGeom) {
        oFile.writeLine("\"vertices\":" + vertexText(oGeom));
    }

    function baseGeometry(oNode, oObject) {
        oObject.forceCacheUpdate(oNode, false);
        return oObject.getCachedGeom();
    }

    function groupName(oGroup) {
        return oGroup.name !== undefined ? oGroup.name : oGroup.getName();
    }

    function writeMaterial(oFile, oShape, sName, sEnd) {
        var i, oProperty, oTexture, oColor, nOpacity, sColor = "", sOpacity = "", aMaps = [];
        var oMaterial = oShape.findMaterial(sName);
        for (i = 0; oMaterial && i < oMaterial.getNumProperties(); i++) {
            oProperty = oMaterial.getProperty(i);
            oTexture = null;
            if (oProperty.inherits("DzImageProperty")) {
                oTexture = oProperty.getValue();
            } else if (oProperty.inherits("DzNumericProperty") && oProperty.isMapped()) {
                oTexture = oProperty.getMapValue();
            }
            if (!sOpacity && /^(cutout opacity|opacity strength)$/i.test(oProperty.getLabel())) {
                try { // the number next to the picture; 1 is solid
                    nOpacity = Number(oProperty.getValue());
                    sOpacity = nOpacity >= 0 && nOpacity < 1 ? ",\"opacity\":" + nOpacity : "";
                } catch (oError) {
                    sOpacity = "";
                }
            }
            if (!sColor && /^(diffuse|base) color$/i.test(oProperty.getLabel())) {
                try {
                    oColor = oProperty.getColorValue();
                    sColor = ",\"color\":[" + [oColor.red, oColor.green, oColor.blue].join(",") + "]";
                    sColor = /^[^a-z]*color[^a-z]*$/.test(sColor) ? sColor : "";
                } catch (oError) {
                    sColor = "";
                }
            }
            if (oTexture && oTexture.getFilename()) {
                aMaps.push(text(oProperty.getLabel()) + ":" + text(oTexture.getFilename()));
            }
        }
        oFile.writeLine("{\"name\":" + text(sName) + ",\"maps\":{" + aMaps.join(",") + "}" +
            sColor + sOpacity + "}" + sEnd);
    }

    // dForce clothing: its shape is the result of the simulation, so Blender keeps it.
    function hasDForce(oObject) {
        var i;
        for (i = 0; oObject && i < oObject.getNumModifiers(); i++) {
            if (oObject.getModifier(i).inherits("DzDForceModifier")) {
                return true;
            }
        }
        return false;
    }

    // The garment a loose part (bow, button, buckle) is attached to, or null.
    function garmentOf(oNode, oFigure) {
        var oParent = oNode.inherits("DzSkeleton") ? null : oNode.getNodeParent();
        while (oParent && !oParent.inherits("DzSkeleton") && !meshOf(oParent)) {
            oParent = oParent.getNodeParent(); // bones and rigid follow nodes
        }
        if (oParent && !oParent.inherits("DzSkeleton")) {
            return garmentOf(oParent, oFigure) || oParent;
        }
        return oParent && oParent.elementID !== oFigure.elementID ? oParent : null;
    }

    // Bikini / tight or Dress / loose: chosen in the toolkit and remembered per item, else guessed.
    var oLooseWords = /dress|skirt|gown|robe|cape|cloak|coat|kimono|cheongsam|qipao|hanfu|toga|sari|poncho/i;
    function kindOf(oNode) {
        var sSaved = oSettings.getStringValue("kind/" + oNode.getLabel(), "");
        if (sSaved === "TIGHT" || sSaved === "DRESS") {
            return sSaved;
        }
        return hasDForce(meshOf(oNode)) && oLooseWords.test(oNode.getLabel()) ? "DRESS" : "TIGHT";
    }

    function kindText(sKind) {
        return sKind === "DRESS" ? "Dress" : "Tight";
    }

    function writeItem(oFile, oNode, sBase, nOwner, sEnd, oSim) {
        var i, uv, f, bQuad;
        var oObject = meshOf(oNode);
        var oGeom = baseGeometry(oNode, oObject);
        var oUVs = oGeom.getUVs();
        var aUVs = [];
        var aFaces = [];
        oFile.writeLine("{\"label\":" + text(oNode.getLabel()) + ",\"part_of\":" + nOwner +
            ",\"materials\":[");
        var nGroups = oGeom.getNumMaterialGroups();
        for (i = 0; i < nGroups; i++) {
            writeMaterial(oFile, oObject.getCurrentShape(), groupName(oGeom.getMaterialGroup(i)),
                i < nGroups - 1 ? "," : "");
        }
        for (i = 0; i < oUVs.getNumValues(); i++) {
            uv = oUVs.getPnt2Vec(i);
            aUVs.push(uv.x + "," + uv.y);
        }
        oFile.writeLine("],\"uvs\":[" + aUVs.join(",\n") + "],");
        for (i = 0; i < oGeom.getNumFacets(); i++) {
            f = oGeom.getFacet(i);
            bQuad = f.vertIdx4 >= 0;
            aFaces.push("[" + [f.materialIndex, f.vertIdx1, f.vertIdx2, f.vertIdx3].join(",") +
                (bQuad ? "," + f.vertIdx4 : "") + "," +
                [f.uvwIdx1, f.uvwIdx2, f.uvwIdx3].join(",") + (bQuad ? "," + f.uvwIdx4 : "") + "]");
        }
        oFile.writeLine("\"faces\":[" + aFaces.join(",\n") + "],");
        oFile.writeLine("\"base\":" + sBase + ",\"dforce\":" + hasDForce(oObject) + ",\"kind\":\"" +
            kindOf(oNode) + "\",");
        if (oSim && oSim.count === oGeom.getNumVertices()) {
            oFile.writeLine("\"vertices\":" + oSim.text + ","); // the simulation, read before anything changed
            oFile.writeLine("\"posed\":" + vertexText(oGeom)); // after V's morph and the zero pose
        } else {
            writeVertices(oFile, oGeom);
        }
        oFile.writeLine("}" + sEnd);
    }

    function belongsTo(oNode, oFigure) {
        var oTarget, oParent;
        if (oNode.inherits("DzSkeleton")) {
            for (oTarget = oNode.getFollowTarget(); oTarget; oTarget = oTarget.getFollowTarget()) {
                if (oTarget.elementID === oFigure.elementID) {
                    return true;
                }
            }
        }
        for (oParent = oNode.getNodeParent(); oParent; oParent = oParent.getNodeParent()) {
            if (oParent.elementID === oFigure.elementID) {
                return true;
            }
        }
        return false;
    }

    // Put every changed value back, last one first.
    function restore(aRestore) {
        while (aRestore.length) {
            var aLast = aRestore.pop();
            aLast[0].setValue(aLast[1]);
        }
    }

    // The Genesis that has V's morph: {figure, morph}, or null.
    function findFigure() {
        var i, oNode, oObject, oMorph;
        for (i = 0; i < Scene.getNumNodes(); i++) {
            oNode = Scene.getNode(i);
            oObject = oNode.inherits("DzSkeleton") && !oNode.getFollowTarget() ? meshOf(oNode) : null;
            oMorph = oObject ? oObject.findModifier(sMorph) : null;
            if (oMorph && oMorph.inherits("DzMorph")) {
                return {figure: oNode, morph: oMorph};
            }
        }
        return null;
    }

    // Everything with a mesh that Genesis wears: {all: every item, picked: the selected ones, worn: visible
    // and not hair or eyes}.
    function wornItems(oFigure) {
        var i, oNode, oOwner, oOut = {all: [], picked: [], worn: []};
        for (i = 0; i < Scene.getNumNodes(); i++) {
            oNode = Scene.getNode(i);
            if (!oNode.inherits("DzBone") && oNode.elementID !== oFigure.elementID && meshOf(oNode) &&
                belongsTo(oNode, oFigure)) {
                oOut.all.push(oNode);
                if (!oNode.isVisible()) {
                    continue;
                }
                oOwner = garmentOf(oNode, oFigure);
                if (oNode.isSelected() || (oOwner && oOwner.isSelected())) {
                    oOut.picked.push(oNode);
                }
                if (!oSkip.test(oNode.getLabel())) {
                    oOut.worn.push(oNode);
                }
            }
        }
        return oOut;
    }

    function noFigure() {
        MessageBox.information("No Genesis with the morph " + sMorph + " in this scene.\n" +
            "Load Genesis, dress it and run this again. If Genesis is already there, " +
            "reload the scene.", sTitle, "&OK");
    }

    // aChosen: the items to send; without it, the selected garments or else everything worn.
    function send(aRestore, aChosen) {
        var i, k, nOwner, oOwner, oNode, oObject, oFigure, oMorph, oFound, oWorn;
        var aBase = [], sFigure, aItems, aPose = [], lBones, sJob, oFile, oStart;

        function setFor(oControl, nValue) {
            if (oControl && Math.abs(oControl.getValue() - nValue) > 0.0001) {
                aRestore.push([oControl, oControl.getValue()]);
                oControl.setValue(nValue);
            }
        }

        var nStarted = new Date().getTime();
        oFound = findFigure();
        if (!oFound) {
            noFigure();
            return false;
        }
        oFigure = oFound.figure;
        oMorph = oFound.morph;
        if (aChosen) {
            aItems = aChosen;
        } else {
            oWorn = wornItems(oFigure);
            aItems = oWorn.picked.length ? oWorn.picked : oWorn.worn;
        }
        if (!aItems.length) {
            MessageBox.information("Genesis is not wearing any clothing.", sTitle, "&OK");
            return false;
        }

        // ---- the last frame of the timeline: where a simulation (and a transition to V's shape) ends.
        // The current frame comes back afterwards with the other values.
        try {
            var oRange = Scene.getPlayRange(), nNow = Scene.getTime();
            if (oSettings.getIntValue("frame", 0) === 0 && oRange && oRange.end > oRange.start &&
                oRange.end !== nNow) {
                aRestore.push([{setValue: function (nTime) { Scene.setTime(nTime); }}, nNow]);
                Scene.setTime(oRange.end);
                refresh();
            }
        } catch (oError) {}

        // ---- dForce clothing before anything else: its shape is the simulation result, and changing the
        // resolution, the pose or the morph below can make DAZ Studio drop it.
        var aSim = [], aSimBase = [];
        function simShapes(aOut) {
            var n, oSimObject, oSimGeom;
            for (n = 0; n < aItems.length; n++) {
                oSimObject = meshOf(aItems[n]);
                if (hasDForce(oSimObject)) {
                    oSimGeom = oSimObject.getCachedGeom();
                    aOut[n] = {count: oSimGeom.getNumVertices(), text: vertexText(oSimGeom)};
                }
            }
        }
        simShapes(aSim);

        // ---- base resolution first: every update after this is much faster, and it is put back afterwards
        for (i = 0; i <= aItems.length; i++) {
            oObject = meshOf(i < aItems.length ? aItems[i] : oFigure);
            try {
                setFor(oObject ? oObject.getCurrentShape().getLODControl() : null, 0);
            } catch (oError) {}
        }

        refresh();
        simShapes(aSimBase); // at base resolution, for clothing that was simulated subdivided
        for (i = 0; i < aItems.length; i++) {
            if (aSim[i] && aSimBase[i] && aSim[i].count !== aSimBase[i].count) {
                aSim[i] = aSimBase[i];
            }
        }

        // ---- V's body shape, zero pose
        oObject = meshOf(oFigure);
        for (i = 0; i < oObject.getNumModifiers(); i++) { // turn off other V sliders first, heels also turn the feet
            oNode = oObject.getModifier(i);
            if (oNode.inherits("DzMorph") && oNode.name.indexOf("CP77_") === 0 && oNode.name !== sMorph) {
                setFor(oNode.getValueChannel(), 0);
            }
        }
        // In DAZ Studio 6 this list is not a real Array, so copy it item by item.
        lBones = oFigure.getAllBones();
        for (i = 0; i < lBones.length; i++) {
            aPose.push(lBones[i]);
        }
        aPose.push(oFigure);
        for (i = 0; i < aPose.length; i++) {
            setFor(aPose[i].getXRotControl(), 0);
            setFor(aPose[i].getYRotControl(), 0);
            setFor(aPose[i].getZRotControl(), 0);
            setFor(aPose[i].getXPosControl(), 0);
            setFor(aPose[i].getYPosControl(), 0);
            setFor(aPose[i].getZPosControl(), 0);
        }
        setFor(oFigure.getScaleControl(), 1);
        // Clothing follows a moment later than Genesis, so ask for an update each time.
        function refresh() {
            var k, aNodes = [oFigure].concat(aItems);
            for (k = 0; k < aItems.length; k++) { // a rigid follow node moves its part
                if (!aItems[k].inherits("DzSkeleton") && aItems[k].getNodeParent()) {
                    aNodes.push(aItems[k].getNodeParent());
                    aNodes.push(aItems[k]);
                }
            }
            for (k = 0; k < aNodes.length; k++) {
                try {
                    aNodes[k].update();
                    aNodes[k].finalize();
                } catch (oError) {}
            }
            try {
                Scene.update();
            } catch (oError) {}
            try {
                processEvents();
            } catch (oError) {}
        }

        // The clothing as it looks on plain Genesis; Blender fits it to V from here.
        setFor(oMorph.getValueChannel(), 0);
        refresh();
        sFigure = vertexText(baseGeometry(oFigure, oObject));
        for (i = 0; i < aItems.length; i++) {
            aBase.push(vertexText(baseGeometry(aItems[i], meshOf(aItems[i]))));
        }
        setFor(oMorph.getValueChannel(), 1);
        refresh();

        // ---- write the job
        sJob = sJobs + "/" + (new Date()).getTime();
        new DzDir(sJobs).mkpath(sJob);
        oFile = new DzFile(sJob + "/scene.json");
        if (!oFile.open(DzFile.WriteOnly)) {
            MessageBox.information("Cannot write to " + sJob, sTitle, "&OK");
            return;
        }
        oFile.writeLine("{\"format\":1,\"morph\":" + text(sMorph) + ",\"figure\":{\"label\":" +
            text(oFigure.getLabel()) + ",\"base\":" + sFigure + ",");
        writeVertices(oFile, baseGeometry(oFigure, oObject));
        oFile.writeLine("},\"items\":[");
        for (i = 0; i < aItems.length; i++) {
            oOwner = garmentOf(aItems[i], oFigure);
            nOwner = aItems[i].inherits("DzSkeleton") ? -1 : -2; // -2 = loose, on Genesis itself
            for (k = 0; oOwner && k < aItems.length; k++) {
                nOwner = aItems[k].elementID === oOwner.elementID ? k : nOwner;
            }
            writeItem(oFile, aItems[i], aBase[i], nOwner, i < aItems.length - 1 ? "," : "", aSim[i]);
        }
        oFile.writeLine("],\"daz_seconds\":" + ((new Date().getTime() - nStarted) / 1000) + "}");
        oFile.close();
        if (launcher()) {
            oStart = new DzFile(sJob + "/open.cmd");
            if (oStart.open(DzFile.WriteOnly)) {
                oStart.writeLine("@call \"%~dp0..\\" + launcher() + "\" \"%~dp0.\"");
                oStart.close();
            }
        }
        restore(aRestore);
        oSettings.setStringValue("lastJob", sJob);
        launch(sJob);
        return true;
    }

    function launcher() {
        return bTweak ? sLaunchTweak : sLaunchAuto;
    }

    // ---- start Blender, independent of DAZ Studio
    function started(aArguments) {
        try {
            oProcess = new DzProcess(aArguments);
            return oProcess.start() !== false;
        } catch (oError) {
            return false;
        }
    }

    // A Blender that is already open takes the clothing: much faster than starting a new one.
    function handOver(sJob) {
        var aLines = readFileText(sJobs + "/blender_ready.txt").split("\n");
        var nNow = Math.floor(new Date().getTime() / 1000), nThen = parseInt(aLines[0], 10);
        if (!nThen || nNow - nThen > 4 || nNow < nThen - 60) {
            return false;
        }
        var sName = sJob.replace(/\\/g, "/").split("/").pop(), sInbox = sJobs + "/inbox_" + sName;
        var oFile = new DzFile(sInbox + ".tmp"), bMoved = false;
        if (!oFile.open(DzFile.WriteOnly)) {
            return false;
        }
        oFile.writeLine(sJob);
        oFile.writeLine(bTweak ? "tweak" : "auto");
        oFile.close();
        try {
            bMoved = oFile.rename(sInbox + ".txt") ? true : false; // whole at once: Blender never reads half
        } catch (ignore) {}
        if (!bMoved) {
            try {
                oFile.remove();
            } catch (ignore) {}
            oFile = new DzFile(sInbox + ".txt");
            if (!oFile.open(DzFile.WriteOnly)) {
                return false;
            }
            oFile.writeLine(sJob);
            oFile.writeLine(bTweak ? "tweak" : "auto");
            oFile.close();
        }
        return true;
    }

    function readFileText(sPath) {
        var sText = "", oFile = new DzFile(sPath);
        try {
            if (oFile.exists() && oFile.open(DzFile.ReadOnly)) {
                sText = String(oFile.read());
                oFile.close();
            }
        } catch (ignore) {}
        return sText.replace(/\r/g, "");
    }

    function launch(sJob) {
        if (handOver(sJob)) {
            return;
        }
        if (launcher() && started(["cmd.exe", "/c", (sJob + "/open.cmd").replace(/\//g, "\\")])) {
            return;
        }
        if (started(bTweak ?
            [sBlender, "--python", sAddon, "--", "--job", sJob, "--tweak"] :
            [sBlender, "-b", "--python", sAddon, "--", "--job", sJob])) {
            return;
        }
        MessageBox.information("The clothing was sent, but Blender could not be started from here.\n" +
            "Open Blender, go to the CP77 DAZ tab and click Open last sent clothing.", sTitle, "&OK");
    }

    function report(oError) {
        var sText = "DAZ Studio version: " + App.versionString + "\n" + oError + "\n" +
            (oError.stack ? oError.stack : "line " + oError.lineNumber);
        var oLog = new DzFile(sJobs + "/daz_error.txt");
        if (oLog.open(DzFile.WriteOnly)) {
            oLog.writeLine(sText);
            oLog.close();
        }
        MessageBox.warning("Sending stopped. Your pose and shapes were restored.\n\n" + sText +
            "\n\nLog: " + sJobs + "/daz_error.txt", sTitle, "&OK");
    }

    // ================================================================== toolkit
    var oSettings = new DzAppSettings("CP77DazBridge");
    var STYLE =
        "QDialog, QWidget { background: #17181c; color: #e4e4e7; font-size: 12px; }" +
        "QGroupBox { border: 1px solid #2c2e35; border-radius: 6px; margin-top: 14px; padding: 8px 6px 6px 6px; }" +
        "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #fcee0a; font-weight: bold; }" +
        "QPushButton { background: #24262d; border: 1px solid #34363e; border-radius: 4px; padding: 5px 10px; }" +
        "QPushButton:hover { border-color: #fcee0a; }" +
        "QPushButton:pressed { background: #2f3139; }" +
        "QPushButton#primary { background: #fcee0a; color: #111; border: none; font-weight: bold; }" +
        "QPushButton#primary:hover { background: #fff35a; }" +
        "QComboBox { background: #202228; border: 1px solid #34363e; border-radius: 4px; padding: 3px 6px; }" +
        "QTreeView, QListView, Q3ListView, QTreeWidget { background: #1c1e23; alternate-background-color: #202228; " +
        "border: 1px solid #2c2e35; border-radius: 4px; selection-background-color: #0e7490; }" +
        "QHeaderView::section { background: #202228; color: #a1a1aa; border: none; padding: 4px; }" +
        "QLabel#title { font-size: 17px; font-weight: bold; color: #fcee0a; }" +
        "QLabel#hint { color: #8b8d96; }" +
        "QLabel#news { color: #22d3ee; font-weight: bold; }";

    function named(wWidget, sName) {
        try {
            wWidget.getWidget().objectName = sName;
        } catch (ignore) {}
        return wWidget;
    }

    function label(wParent, sText, sName) {
        var w = new DzLabel(wParent);
        w.text = sText;
        w.wordWrap = true;
        return sName ? named(w, sName) : w;
    }

    function button(wParent, sText, sTip, fClick) {
        var w = new DzPushButton(wParent);
        w.text = sText;
        w.toolTip = sTip || "";
        connect(w, "clicked()", function () {
            try {
                fClick();
            } catch (oError) {
                try {
                    clearBusyCursor();
                } catch (ignore) {}
                MessageBox.warning(String(oError), sTitle, "&OK");
            }
        });
        return w;
    }

    function row(wParent) {
        var w = new DzWidget(wParent);
        var l = new DzHBoxLayout(w);
        l.margin = 0;
        return {widget: w, layout: l};
    }

    // ---- files and processes
    // Waits until the process ends or its answer file has text, at most nSeconds.
    function wait(oProc, nSeconds, sAnswer) {
        var n, bRunning;
        for (n = 0; n < nSeconds * 10; n++) {
            try {
                bRunning = oProc.isRunning();
            } catch (oError) {
                bRunning = true; // cannot tell: wait for the answer file
            }
            if (!bRunning || (sAnswer && readText(sAnswer))) {
                if (sAnswer && !readText(sAnswer) && n < 20) { // give the file a moment to appear
                    sleep(100);
                    continue;
                }
                return true;
            }
            sleep(100);
            processEvents();
        }
        return false;
    }

    function readText(sPath) {
        var sText = "", oFile = new DzFile(sPath);
        try {
            if (oFile.open(DzFile.ReadOnly)) {
                sText = String(oFile.read());
                oFile.close();
            }
        } catch (ignore) {}
        return sText.replace(/\r/g, "");
    }

    function removeFile(sPath) {
        try {
            var oFile = new DzFile(sPath);
            if (oFile.exists()) {
                oFile.remove();
            }
        } catch (ignore) {}
    }

    function fileExists(sPath) {
        try {
            return new DzFileInfo(sPath).exists();
        } catch (oError) {
            return true; // cannot tell: do not warn
        }
    }

    function openPath(sPath) {
        try {
            App.showURL("file:///" + encodeURI(sPath.replace(/\\/g, "/")));
        } catch (oError) {
            MessageBox.information(sPath, sTitle, "&OK");
        }
    }

    // ---- updates
    function numbers(sVersionText) {
        var a = String(sVersionText || "").split("."), i;
        for (i = 0; i < 3; i++) {
            a[i] = parseInt(a[i], 10) || 0;
        }
        return a;
    }

    function isNewer(sA, sB) {
        var a = numbers(sA), b = numbers(sB), i;
        for (i = 0; i < 3; i++) {
            if (a[i] !== b[i]) {
                return a[i] > b[i];
            }
        }
        return false;
    }

    // The newest commit on GitHub, so the check never reads an old copy from its 5-minute cache.
    function latestCommit() {
        var oProc, sSha, sFile = sJobs + "/latest_commit.txt";
        removeFile(sFile);
        try {
            oProc = new DzProcess(["curl", "-s", "-L", "--max-time", "8", "-H", "Accept: application/vnd.github.sha",
                "-o", sFile, "https://api.github.com/repos/" + sRepo + "/commits/HEAD"]);
            if (oProc.start() === false) {
                return "HEAD";
            }
            wait(oProc, 10, sFile);
        } catch (oError) {
            return "HEAD";
        }
        sSha = readText(sFile).replace(/\s/g, "");
        removeFile(sFile);
        return /^[0-9a-f]{40}$/.test(sSha) ? sSha : "HEAD";
    }

    // The version on GitHub, read from the top of the add-on file; "" when it cannot be reached.
    function latestVersion() {
        var oProc, aMatch, sFile = sJobs + "/latest_version.txt";
        if (!sRepo) {
            return "";
        }
        var sCommit = latestCommit();
        removeFile(sFile);
        try {
            oProc = new DzProcess(["curl", "-s", "-L", "--max-time", "8", "-r", "0-4000", "-o", sFile,
                "https://raw.githubusercontent.com/" + sRepo + "/" + sCommit + "/cp77_daz_bridge.py"]);
            if (oProc.start() === false) {
                return "";
            }
            wait(oProc, 10, sFile);
        } catch (oError) {
            return "";
        }
        aMatch = /"version":\s*\((\d+),\s*(\d+),\s*(\d+)\)/.exec(readText(sFile));
        removeFile(sFile);
        return aMatch ? aMatch[1] + "." + aMatch[2] + "." + aMatch[3] : "";
    }

    // Once a day at most, or every time when asked.
    function newVersion(bNow) {
        var nNow = Math.floor(new Date().getTime() / 1000), sLatest;
        if (bNow || nNow - oSettings.getIntValue("lastCheck", 0) > 86400) {
            sLatest = latestVersion();
            if (sLatest) {
                oSettings.setIntValue("lastCheck", nNow);
                oSettings.setStringValue("latest", sLatest);
            }
        } else {
            sLatest = oSettings.getStringValue("latest", "");
        }
        return isNewer(sLatest, sVersion) ? sLatest : "";
    }

    // Blender downloads the add-on and writes new DAZ scripts, in the background.
    function runUpdate(sNew) {
        var oProc, aLines, sResult = sJobs + "/update_result.txt";
        if (MessageBox.question("Update CP77 DAZ Bridge from " + sVersion + " to " + sNew + "?\n\n" +
            "Blender updates the add-on in the background and writes new scripts for DAZ Studio. It takes " +
            "about a minute. The old add-on is kept as a backup.", sTitle, "&Update", "&Not now") !== 0) {
            return false;
        }
        removeFile(sResult);
        try {
            oProc = new DzProcess([sBlender, "-b", "--python", sAddon, "--", "--update", "--result", sResult]);
            if (oProc.start() === false) {
                throw "not started";
            }
        } catch (oError) {
            MessageBox.warning("Blender could not be started:\n" + sBlender, sTitle, "&OK");
            return false;
        }
        setBusyCursor();
        wait(oProc, 300, sResult);
        clearBusyCursor();
        aLines = readText(sResult).split("\n");
        if (aLines[0] === "ok") {
            oSettings.setStringValue("latest", aLines[1] || sNew);
            MessageBox.information((aLines[2] || "Updated to " + sNew + ".") + "\n\nOpen the toolkit again " +
                "to use the new version. Restart Blender if it is open.", sTitle, "&OK");
            return true;
        }
        MessageBox.warning("The update did not work.\n\n" + (aLines[2] || aLines[0] || "Blender gave no answer."),
            sTitle, "&OK");
        return false;
    }

    // ---- checks
    function smoothed(oObject) {
        var i;
        for (i = 0; i < oObject.getNumModifiers(); i++) {
            if (oObject.getModifier(i).inherits("DzMeshSmoothModifier")) {
                return true;
            }
        }
        return false;
    }

    function missingTextures(oObject) {
        var i, j, oShape = oObject.getCurrentShape(), oMaterial, oProperty, oTexture, sFile, nMissing = 0;
        var oSeen = {};
        for (i = 0; i < oShape.getNumMaterials(); i++) {
            oMaterial = oShape.getMaterial(i);
            for (j = 0; j < oMaterial.getNumProperties(); j++) {
                oProperty = oMaterial.getProperty(j);
                oTexture = null;
                if (oProperty.inherits("DzImageProperty")) {
                    oTexture = oProperty.getValue();
                } else if (oProperty.inherits("DzNumericProperty") && oProperty.isMapped()) {
                    oTexture = oProperty.getMapValue();
                }
                sFile = oTexture ? oTexture.getFilename() : "";
                if (sFile && !oSeen[sFile]) {
                    oSeen[sFile] = true;
                    nMissing += fileExists(sFile) ? 0 : 1;
                }
            }
        }
        return nMissing;
    }

    // Short notes for the list: what Blender will do differently, or what to look at.
    function notesOf(oNode) {
        var aNotes = [], oObject = meshOf(oNode), nMissing, oLod;
        var nCount = oObject.getCurrentShape().getGeometry().getNumVertices();
        if (!oNode.isVisible()) {
            aNotes.push("hidden");
        }
        if (oSkip.test(oNode.getLabel())) {
            aNotes.push("hair, eyes or anatomy");
        }
        if (hasDForce(oObject)) {
            aNotes.push("dForce: simulate first");
        }
        if (nCount > 40000) {
            aNotes.push("dense: Blender simplifies it");
        }
        nMissing = missingTextures(oObject);
        if (nMissing) {
            aNotes.push(nMissing + (nMissing === 1 ? " texture" : " textures") + " missing");
        }
        try {
            oLod = oObject.getCurrentShape().getLODControl();
            if (oLod && oLod.getValue() > 0) {
                aNotes.push("SubD: sent at base resolution");
            }
        } catch (ignore) {}
        if (smoothed(oObject)) {
            aNotes.push("smoothing");
        }
        return aNotes.length ? aNotes.join(", ") : "ready";
    }

    // Figures in the scene that should be worn by Genesis but are not fitted to it.
    function looseClothing(oFigure) {
        var i, oNode, oObject, aOut = [];
        for (i = 0; i < Scene.getNumNodes(); i++) {
            oNode = Scene.getNode(i);
            oObject = oNode.inherits("DzSkeleton") ? meshOf(oNode) : null;
            if (oObject && oNode.elementID !== oFigure.elementID && !oNode.getFollowTarget() &&
                !oNode.getNodeParent() && !/genesis/i.test(oNode.getLabel()) && !oObject.findModifier(sMorph)) {
                aOut.push(oNode);
            }
        }
        return aOut;
    }

    // ---- tools
    function zeroPose(oFigure) {
        var i, k, lBones = oFigure.getAllBones(), aControls;
        beginUndo();
        for (i = 0; i < lBones.length; i++) {
            aControls = [lBones[i].getXRotControl(), lBones[i].getYRotControl(), lBones[i].getZRotControl(),
                lBones[i].getXPosControl(), lBones[i].getYPosControl(), lBones[i].getZPosControl()];
            for (k = 0; k < aControls.length; k++) {
                if (aControls[k] && aControls[k].getValue() !== 0) {
                    aControls[k].setValue(0);
                }
            }
        }
        acceptUndo("CP77 zero pose");
    }

    function previewShape(oMorph, wButton) {
        var oChannel = oMorph.getValueChannel(), bOn = oChannel.getValue() < 0.5;
        beginUndo();
        oChannel.setValue(bOn ? 1 : 0);
        acceptUndo("CP77 preview V's body");
        wButton.text = bOn ? "Show Genesis shape" : "Show V's shape";
    }

    function runHelper() {
        try {
            var oScript = new DzScript();
            if (oScript.loadFromFile(sHelper)) {
                oScript.execute();
                return;
            }
        } catch (ignore) {}
        MessageBox.information("Run Scripts > CP77 > CP77 dForce Helper.", sTitle, "&OK");
    }

    // DAZ Studio's dialogs have close(); accept() and reject() are not available to scripts in every version.
    function closeDialog(wDialog) {
        var aWays = ["close", "accept", "done"], i;
        for (i = 0; i < aWays.length; i++) {
            try {
                if (typeof wDialog[aWays[i]] === "function") {
                    if (aWays[i] === "done") {
                        wDialog.done(1);
                    } else {
                        wDialog[aWays[i]]();
                    }
                    return;
                }
            } catch (ignore) {}
        }
    }

    // A small window with Tight / Dress for each ticked item.
    function chooseKinds(aRows) {
        var k, wDlg = new DzBasicDialog(), wBox = new DzWidget(wDlg), lBox = new DzVBoxLayout(wBox), oLine;
        var aCombos = [];
        wDlg.caption = sTitle + "  Type";
        try {
            wDlg.getWidget().styleSheet = STYLE;
        } catch (ignore) {}
        lBox.addWidget(label(wBox, "Tight: bikini, lingerie, close to the skin. Dress: dress or skirt " +
            "draped with dForce (frills on it stay Tight).", "hint"));
        for (k = 0; k < aRows.length; k++) {
            if (!aRows[k].row.on) {
                continue;
            }
            oLine = row(wBox);
            oLine.layout.addWidget(label(oLine.widget, aRows[k].node.getLabel(), ""));
            oLine.layout.addStretch(1);
            var wCombo = new DzComboBox(oLine.widget);
            wCombo.addItem("Tight");
            wCombo.addItem("Dress");
            wCombo.currentItem = kindOf(aRows[k].node) === "DRESS" ? 1 : 0;
            oLine.layout.addWidget(wCombo);
            lBox.addWidget(oLine.widget);
            aCombos.push({entry: aRows[k], combo: wCombo});
        }
        if (!aCombos.length) {
            MessageBox.information("Tick at least one item.", sTitle, "&OK");
            return;
        }
        wDlg.addWidget(wBox);
        wDlg.setAcceptButtonText("OK");
        if (!wDlg.exec()) {
            return;
        }
        for (k = 0; k < aCombos.length; k++) {
            var sKind = aCombos[k].combo.currentItem === 1 ? "DRESS" : "TIGHT";
            oSettings.setStringValue("kind/" + aCombos[k].entry.node.getLabel(), sKind);
            aCombos[k].entry.row.setText(1, kindText(sKind));
        }
    }

    function summaryOf(aRows) {
        var k, nItems = 0, nVerts = 0, nDress = 0;
        for (k = 0; k < aRows.length; k++) {
            if (aRows[k].row.on) {
                nItems += 1;
                nVerts += meshOf(aRows[k].node).getCurrentShape().getGeometry().getNumVertices();
                nDress += kindOf(aRows[k].node) === "DRESS" ? 1 : 0;
            }
        }
        return nItems + " ticked (" + nDress + " Dress), " + nVerts + " vertices. Ticked items and their " +
            "types are sent; Blender keeps a Tight item's shape from DAZ Studio.";
    }

    // ---- the window
    function toolkit() {
        var i, oFound, oFigure, oWorn, aRows = [], aLoose, sNew, oChoice = {send: false};
        var wDlg, wBox, lBox, wList, oRow, oLine, wMode, wFrame, wShape, wNews, wUpdate, oMorph;
        oFound = findFigure();
        if (!oFound) {
            noFigure();
            return;
        }
        oFigure = oFound.figure;
        oMorph = oFound.morph;
        sNew = newVersion(false);

        wDlg = new DzBasicDialog();
        wDlg.caption = sTitle + "  " + sVersion;
        try {
            wDlg.getWidget().styleSheet = STYLE;
        } catch (ignore) {}

        wBox = new DzWidget(wDlg);
        lBox = new DzVBoxLayout(wBox);
        lBox.margin = 2;
        lBox.addWidget(label(wBox, "CP77 Toolkit", "title"));
        lBox.addWidget(label(wBox, "Check the clothing on " + oFigure.getLabel() + ", tick what goes to " +
            "Blender and send it. Hidden items, hair and eyes are left unticked.", "hint"));
        oLine = row(wBox);
        wNews = label(oLine.widget, sNew ? "Version " + sNew + " is available." : "Version " + sVersion,
            sNew ? "news" : "hint");
        oLine.layout.addWidget(wNews);
        oLine.layout.addStretch(1);
        wUpdate = button(oLine.widget, sNew ? "Update now" : "Check for updates",
            "Updates the Blender add-on and these DAZ scripts from GitHub", function () {
                var sFound = sNew || newVersion(true);
                if (!sFound) {
                    wNews.text = "Version " + sVersion + " is the latest.";
                    return;
                }
                sNew = sFound;
                wNews.text = "Version " + sNew + " is available.";
                wUpdate.text = "Update now";
                if (runUpdate(sNew)) {
                    closeDialog(wDlg);
                }
            });
        if (sNew) {
            named(wUpdate, "primary");
        }
        oLine.layout.addWidget(wUpdate);
        lBox.addWidget(oLine.widget);
        wDlg.addWidget(wBox);

        // clothing
        wBox = new DzGroupBox(wDlg);
        wBox.title = "Clothing";
        lBox = new DzVBoxLayout(wBox);
        wList = new DzListView(wBox);
        wList.addColumn("Item");
        wList.addColumn("Type");
        wList.addColumn("Vertices");
        wList.addColumn("Notes");
        wList.allColumnsShowFocus = true;
        try {
            wList.setSorting(-1);
        } catch (ignore) {}
        wList.setColumnWidth(0, 230);
        wList.setColumnWidth(1, 60);
        wList.setColumnWidth(2, 70);
        wList.setColumnWidth(3, 300);
        wList.minHeight = 220;
        oWorn = wornItems(oFigure);
        for (i = oWorn.all.length - 1; i >= 0; i--) { // each new row goes on top
            oRow = new DzCheckListItem(wList, DzCheckListItem.CheckBox, i);
            oRow.setText(0, oWorn.all[i].getLabel());
            oRow.setText(1, kindText(kindOf(oWorn.all[i])));
            oRow.setText(2, String(meshOf(oWorn.all[i]).getCurrentShape().getGeometry().getNumVertices()));
            oRow.setText(3, notesOf(oWorn.all[i]));
            oRow.on = oWorn.all[i].isVisible() && !oSkip.test(oWorn.all[i].getLabel());
            aRows.unshift({node: oWorn.all[i], row: oRow});
        }
        lBox.addWidget(wList);
        oLine = row(wBox);
        oLine.layout.addWidget(button(oLine.widget, "Tick all", "", function () {
            for (i = 0; i < aRows.length; i++) {
                aRows[i].row.on = true;
            }
        }));
        oLine.layout.addWidget(button(oLine.widget, "Only selected", "Tick only what is selected in the scene",
            function () {
                var k;
                for (k = 0; k < aRows.length; k++) {
                    aRows[k].row.on = aRows[k].node.isSelected() || (garmentOf(aRows[k].node, oFigure) !== null &&
                        garmentOf(aRows[k].node, oFigure).isSelected());
                }
            }));
        oLine.layout.addWidget(button(oLine.widget, "Type…", "Tight (bikini, lingerie) or Dress (dress, skirt " +
            "draped with dForce) for each ticked item. Blender reads them differently", function () {
                chooseKinds(aRows);
            }));
        oLine.layout.addWidget(button(oLine.widget, "Hide unticked", "Hides what is not ticked, to check " +
            "the rest (can be undone)", function () {
                var k;
                beginUndo();
                for (k = 0; k < aRows.length; k++) {
                    aRows[k].node.setVisible(aRows[k].row.on);
                }
                acceptUndo("CP77 hide unticked");
            }));
        oLine.layout.addWidget(button(oLine.widget, "Show all", "Shows every item again", function () {
            var k;
            beginUndo();
            for (k = 0; k < aRows.length; k++) {
                aRows[k].node.setVisible(true);
            }
            acceptUndo("CP77 show all");
        }));
        aLoose = looseClothing(oFigure);
        if (aLoose.length) {
            oLine.layout.addWidget(button(oLine.widget, "Fit " + aLoose.length + " loose item" +
                (aLoose.length > 1 ? "s" : ""), "Clothing in the scene that is not fitted to Genesis, so it " +
                "would not be sent", function () {
                    var k, aNames = [];
                    for (k = 0; k < aLoose.length; k++) {
                        aNames.push(aLoose[k].getLabel());
                    }
                    if (MessageBox.question("Fit to " + oFigure.getLabel() + ":\n" + aNames.join("\n"), sTitle,
                        "&Fit", "&Cancel") !== 0) {
                        return;
                    }
                    beginUndo();
                    for (k = 0; k < aLoose.length; k++) {
                        aLoose[k].setFollowTarget(oFigure);
                    }
                    acceptUndo("CP77 fit clothing");
                    MessageBox.information("Fitted. Open the toolkit again to see them in the list.", sTitle, "&OK");
                }));
        }
        oLine.layout.addStretch(1);
        lBox.addWidget(oLine.widget);
        wDlg.addWidget(wBox);

        // tools
        wBox = new DzGroupBox(wDlg);
        wBox.title = "Tools";
        lBox = new DzVBoxLayout(wBox);
        oLine = row(wBox);
        wShape = button(oLine.widget, oMorph.getValueChannel().getValue() < 0.5 ? "Show V's shape" :
            "Show Genesis shape", "Turns V's body morph on or off, to see how the clothing fits", function () {
                previewShape(oMorph, wShape);
            });
        oLine.layout.addWidget(wShape);
        oLine.layout.addWidget(button(oLine.widget, "Zero pose", "Puts every bone back to zero (can be undone)",
            function () {
                zeroPose(oFigure);
            }));
        oLine.layout.addWidget(button(oLine.widget, "dForce Helper", "Opens the dForce Helper", runHelper));
        oLine.layout.addWidget(button(oLine.widget, "Open last job", "Opens the last sent clothing in " +
            "Blender again, without sending it again", function () {
                var sLast = oSettings.getStringValue("lastJob", "");
                if (sLast && fileExists(sLast + "/scene.json")) {
                    bTweak = true;
                    launch(sLast);
                } else {
                    MessageBox.information("Nothing was sent yet.", sTitle, "&OK");
                }
            }));
        oLine.layout.addWidget(button(oLine.widget, "Jobs folder", "Where sent clothing is kept", function () {
            openPath(sJobs);
        }));
        oLine.layout.addWidget(button(oLine.widget, "Last report", "The report of the last export", function () {
            if (fileExists(sJobs + "/last_report.txt") && readText(sJobs + "/last_report.txt")) {
                openPath(sJobs + "/last_report.txt");
            } else {
                MessageBox.information("There is no report yet.", sTitle, "&OK");
            }
        }));
        oLine.layout.addStretch(1);
        lBox.addWidget(oLine.widget);
        wDlg.addWidget(wBox);

        // send
        wBox = new DzGroupBox(wDlg);
        wBox.title = "Send";
        lBox = new DzVBoxLayout(wBox);
        lBox.addWidget(label(wBox, summaryOf(aRows), "hint"));
        oLine = row(wBox);
        wMode = new DzComboBox(oLine.widget);
        wMode.addItem("Open in Blender to tweak");
        wMode.addItem("Export the mod right away");
        wMode.currentItem = oSettings.getIntValue("mode", bTweak ? 0 : 1);
        oLine.layout.addWidget(wMode);
        wFrame = new DzComboBox(oLine.widget);
        wFrame.addItem("Last frame of the timeline");
        wFrame.addItem("Current frame");
        wFrame.currentItem = oSettings.getIntValue("frame", 0);
        oLine.layout.addWidget(wFrame);
        oLine.layout.addStretch(1);
        oLine.layout.addWidget(named(button(oLine.widget, "Send to Blender", "Sends the ticked items", function () {
            var k, nCount = 0;
            for (k = 0; k < aRows.length; k++) {
                nCount += aRows[k].row.on ? 1 : 0;
            }
            if (!nCount) {
                MessageBox.information("Tick at least one item.", sTitle, "&OK");
                return;
            }
            oChoice.send = true;
            closeDialog(wDlg);
        }), "primary"));
        lBox.addWidget(oLine.widget);
        wDlg.addWidget(wBox);

        wDlg.setAcceptButtonText("Close");
        wDlg.showCancelButton(false);
        wDlg.exec();
        if (!oChoice.send) {
            return;
        }
        oSettings.setIntValue("mode", wMode.currentItem);
        oSettings.setIntValue("frame", wFrame.currentItem);
        bTweak = wMode.currentItem === 0;
        var aChosen = [];
        for (i = 0; i < aRows.length; i++) {
            if (aRows[i].row.on) {
                aChosen.push(aRows[i].node);
            }
        }
        send(aChanged, aChosen);
    }

    var oProcess = null;
    var aChanged = [];
    try {
        if (sMode === "toolkit") {
            toolkit();
        } else {
            send(aChanged);
        }
        restore(aChanged);
    } catch (oError) {
        restore(aChanged);
        report(oError);
    }
})();
"""

# Scripts > CP77 > CP77 dForce Helper: dForce setup with fabric presets and blowup checks.
DFORCE_SCRIPT = r"""// DAZ Studio version 4.x filetype DAZ Script
// CP77 dForce Helper by ryourbee (instagram.com/rayandiakhmad). Part of CP77 DAZ Bridge.
// Sets up dForce on the clothing in the scene: finds the parts that should move and the parts that
// should stay still, fabric and quality presets, pins, timeline transitions, faster simulations and a
// blowup check. Works in DAZ Studio 4.x and 6.x.
(function () {
    var TITLE = "CP77 dForce Helper";
    var VERSION = "1.4";
    var SKIP = /eyelash|eyebrow|brows|tear|mouth|eyes|genital|anatom|graft|hair|scalp|beard/i;
    var GRAFT = /genital|anatom|graft|nipple/i;
    var NOISY = /eyelash|lashes|eyebrow|brows|tear|eye moisture|eyes$/i;
    var LOOSE = /hair|scalp|beard|ponytail|earring|necklace|choker|piercing|jewel|bracelet|bangle|watch/i;

    // Part names, after splitting camelCase and underscores into words.
    var HARD = /\b(buckles?|buttons?|zips?|zipper|rivets?|studs?|metal|chains?|rings?|clasps?|hooks?|eyelets?|grommets?|logo|emblem|badge|pendant|gems?|jewel\w*|crystals?|soles?|heels?|plastic|glass|beads?|sequins?|hardware|pins?|snaps?|toggles?|ornaments?|spikes?|charms?)\b/;
    var STIFF = /\b(collar|cuffs?|waist ?bands?|bands?|belts?|straps?|trim|piping|cups?|underwire|boning|corset|elastic|garter|placket|lapel|yoke|binding|edging)\b/;
    var LINING = /\b(lining|liner|inner|inside|interior|back ?face|underside)\b/;
    var NO_SIM = /\b(shoes?|boots?|heels?|sandals?|sneakers?|pumps?|gloves?|helmet|hat|cap|glasses|goggles|mask|armou?r|bracelets?|necklace|earrings?|choker|rings?|watch|bag|purse|weapon|gun|sword)\b/;
    var TOP_PIN = /\b(skirt|pants|trousers|shorts|jeans|leggings?|tube|bandeau|strapless|sarong|bottoms?|panty|panties|bikini|thong|briefs|stockings?|socks?|tights)\b/;

    // Surface settings, found by their label in the Surfaces pane (Simulation group).
    var SURFACE = {
        dynamics: ["Dynamics Strength"],
        friction: ["Friction"],
        stretch: ["Stretch Stiffness"],
        shear: ["Shear Stiffness"],
        bend: ["Bend Stiffness"],
        bucklingStiffness: ["Buckling Stiffness"],
        bucklingRatio: ["Buckling Ratio"],
        density: ["Density (g/m^2)", "Density"],
        ratio: ["Contraction-Expansion Ratio", "Contraction Expansion Ratio"],
        damping: ["Damping"],
        layer: ["Collision Layer"],
        offset: ["Collision Offset (cm)", "Collision Offset"],
        selfCollide: ["Self Collide", "Self-Collide", "Self Collision"]
    };

    // Simulation Settings pane.
    var GLOBAL = {
        memorized: ["Start Bones From Memorized Pose"],
        stabilize: ["Stabilization Time"],
        frames: ["Frames To Simulate"],
        fps: ["Frames Per Second (FPS) Multiplier", "FPS Multiplier", "Frames Per Second Multiplier"],
        collisionMode: ["Collision Mode"],
        collisionIterations: ["Collision Iterations"],
        collisionResolution: ["Collision Mesh Resolution"]
    };

    // name, values, tip. ratio is Contraction-Expansion (1 = 100%).
    var FABRICS = [
        ["Keep current", null, "Leave the fabric values as they are."],
        ["Cotton", {friction: 0.25, stretch: 0.8, shear: 0.2, bend: 0.3, density: 150, damping: 0.1, ratio: 1.0},
            "Everyday shirts, dresses and skirts."],
        ["Silk / satin", {friction: 0.12, stretch: 0.7, shear: 0.1, bend: 0.05, density: 90, damping: 0.1, ratio: 1.0},
            "Smooth and light, many soft folds."],
        ["Chiffon / sheer", {friction: 0.1, stretch: 0.6, shear: 0.05, bend: 0.01, density: 45, damping: 0.15, ratio: 1.0},
            "Very light and floaty."],
        ["Lace", {friction: 0.2, stretch: 0.6, shear: 0.1, bend: 0.02, density: 60, damping: 0.15, ratio: 1.0},
            "Thin lace and mesh."],
        ["Knit / wool", {friction: 0.4, stretch: 0.4, shear: 0.2, bend: 0.4, density: 250, damping: 0.2, ratio: 1.0},
            "Sweaters, soft and a little stretchy."],
        ["Denim", {friction: 0.45, stretch: 0.9, shear: 0.5, bend: 1.2, density: 380, damping: 0.15, ratio: 1.0},
            "Jeans and jackets, stiff folds."],
        ["Leather", {friction: 0.5, stretch: 1.0, shear: 0.7, bend: 2.0, density: 550, damping: 0.25, ratio: 1.0},
            "Heavy, holds its shape."],
        ["Spandex / latex (hugs the body)", {friction: 0.6, stretch: 0.35, shear: 0.2, bend: 0.1, density: 140, damping: 0.15, ratio: 0.94},
            "Shrinks a little so it follows chest and glutes instead of bridging over them."],
        ["Elastic tube top", {friction: 0.7, stretch: 0.3, shear: 0.3, bend: 0.15, density: 160, damping: 0.15, ratio: 0.92},
            "Tight band that grips the body and does not slide down."],
        ["Loose / oversized", {friction: 0.3, stretch: 0.8, shear: 0.2, bend: 0.3, density: 180, damping: 0.1, ratio: 1.04},
            "Grows a little so it hangs loosely."]
    ];
    // Fabric guessed from the part or item name: [words, FABRICS index]
    var FABRIC_WORDS = [
        [/\b(denim|jeans?)\b/, 6], [/\b(leather|pvc|vinyl)\b/, 7],
        [/\b(latex|spandex|lycra|bodysuit|catsuit|leggings?|stockings?|tights)\b/, 8],
        [/\b(tube|bandeau|strapless)\b/, 9], [/\b(silk|satin)\b/, 2],
        [/\b(chiffon|sheer|tulle|organza|voile|mesh)\b/, 3], [/\blace\b/, 4],
        [/\b(knit|wool|sweater|cardigan|jumper|hoodie)\b/, 5], [/\b(cotton|shirt|tee|blouse)\b/, 1]
    ];
    var AUTO_FABRIC = -2, DEFAULT_FABRIC = -1;

    var MODES = ["Auto", "Cloth", "Stiff", "Pinned", "Off"];
    var MODE_TIPS = {
        Auto: "Uses the suggestion in the Suggested column.",
        Cloth: "Moves with dForce.",
        Stiff: "Moves, but keeps its shape: collars, cuffs, waistbands, straps.",
        Pinned: "Follows the body exactly, no dForce motion (Dynamics Strength 0).",
        Off: "No dForce motion; when every part of an item is Off it is left out of the simulation."
    };

    // Body areas for "Move only this area" and "Keep this area still".
    var AREAS = [
        ["Breasts", "Bra cups and the fabric over the breasts."],
        ["Glutes", "The fabric over the glutes."],
        ["Front", "Everything on the front of the body."],
        ["Back", "Everything on the back of the body: back bands, hooks, the back of a skirt."],
        ["Shoulders and straps", "Everything above the chest: shoulder straps, halter and neck ties."],
        ["Hanging parts", "Fabric more than 1.5 cm off the skin: skirt hems, frills, loose ends."]
    ];

    var QUALITY = [
        ["Fast preview", {stabilize: 0.3, fps: 1, collisionMode: "good", collisionIterations: 1}],
        ["Safe (recommended)", {stabilize: 0.6, fps: 1, collisionMode: "best", collisionIterations: 2}],
        ["Max safety (slow)", {stabilize: 1.5, fps: 2, collisionMode: "best", collisionIterations: 4}]
    ];
    var FRAMES = ["Current frame, from the memorized pose", "Timeline play range (your animation)",
        "Timeline transition from the zero pose"];

    var oSettings = new DzAppSettings("CP77DAZBridge/dForceHelper");
    var aItems = [];  // {node, obj, geom, figure, label, hasDForce, checked, layer, manualLayer, mats, row, stats, sug...}
    var aRows = [];   // {item, mat} mat == null for an item row
    var oGrids = {};  // figure elementID -> grid of its vertices for skin distances
    var oBodies = {}; // figure elementID -> the unposed body for body areas
    var wDlg, wList, wLog, wFabric, wDefault, wQuality, wTop, wSoft, wFrames, wLength, wArea, aChecks = {};

    // ------------------------------------------------------------------ helpers
    var aEarly = []; // lines logged before the dialog exists

    function log(sText) {
        if (wLog) {
            wLog.append(sText);
        } else {
            aEarly.push(sText);
        }
        print("[CP77 dForce] " + sText);
    }

    function guard(fFunction) {
        return function () {
            try {
                fFunction();
            } catch (e) {
                log("Error: " + e);
                try {
                    clearBusyCursor();
                } catch (ignore) {}
            }
        };
    }

    function fn(oThing, sName) {
        return oThing && typeof oThing[sName] === "function";
    }

    function round(n, nPlaces) {
        var f = Math.pow(10, nPlaces === undefined ? 2 : nPlaces);
        return Math.round(n * f) / f;
    }

    function seconds(nStart) {
        return round((new Date().getTime() - nStart) / 1000, 1) + " s";
    }

    // "Top_BandInner2" -> " top band inner "
    function words(sName) {
        return " " + String(sName).replace(/([a-z])([A-Z])/g, "$1 $2").replace(/[_\-.0-9]+/g, " ").toLowerCase() + " ";
    }

    function groupName(oGroup) {
        return oGroup.name !== undefined ? oGroup.name : oGroup.getName();
    }

    function meshOf(oNode) {
        var oObject = oNode ? oNode.getObject() : null;
        var oShape = oObject ? oObject.getCurrentShape() : null;
        return oShape && oShape.inherits("DzFacetShape") ? oObject : null;
    }

    function topFigure(oNode) {
        var oNext;
        while (oNode) {
            if (oNode.inherits("DzBone")) {
                oNode = oNode.getSkeleton();
                continue;
            }
            if (oNode.inherits("DzSkeleton") && oNode.getFollowTarget()) {
                oNode = oNode.getFollowTarget();
                continue;
            }
            oNext = oNode.getNodeParent();
            if (!oNext) {
                return oNode.inherits("DzSkeleton") ? oNode : null;
            }
            oNode = oNext;
        }
        return null;
    }

    function dforceOf(oObject) {
        var i;
        for (i = 0; oObject && i < oObject.getNumModifiers(); i++) {
            if (oObject.getModifier(i).inherits("DzDForceModifier")) {
                return oObject.getModifier(i);
            }
        }
        return null;
    }

    // A property by its label (exact first, then the start of the label), or null.
    function findProp(oElement, aLabels) {
        var i, j, oProp, sLabel, oTree, aAll = [];
        if (!oElement) {
            return null;
        }
        for (i = 0; i < aLabels.length; i++) {
            oProp = null;
            if (fn(oElement, "findPropertyByLabel")) {
                oProp = oElement.findPropertyByLabel(aLabels[i]);
            }
            if (!oProp && fn(oElement, "getPropertyGroups")) {
                oTree = oElement.getPropertyGroups();
                oProp = oTree && fn(oTree, "findPropertyByLabel") ? oTree.findPropertyByLabel(aLabels[i]) : null;
            }
            if (!oProp && fn(oElement, "findProperty")) {
                oProp = oElement.findProperty(aLabels[i]);
            }
            if (oProp) {
                return oProp;
            }
        }
        if (fn(oElement, "getNumProperties")) {
            for (i = 0; i < oElement.getNumProperties(); i++) {
                aAll.push(oElement.getProperty(i));
            }
        }
        for (j = 0; j < aLabels.length; j++) {
            for (i = 0; i < aAll.length; i++) {
                sLabel = String(aAll[i].getLabel()).toLowerCase();
                if (sLabel.indexOf(aLabels[j].toLowerCase()) === 0) {
                    return aAll[i];
                }
            }
        }
        return null;
    }

    function getValue(oProp) {
        if (!oProp) {
            return null;
        }
        if (oProp.inherits("DzBoolProperty")) {
            return oProp.getBoolValue();
        }
        if (oProp.inherits("DzEnumProperty")) {
            return oProp.getStringValue();
        }
        return oProp.getValue();
    }

    // Sets a bool, an enum (by a word in the item) or a number (kept in its limits).
    function setValue(oProp, value) {
        var i, n;
        if (!oProp) {
            return false;
        }
        if (oProp.inherits("DzBoolProperty")) {
            oProp.setBoolValue(Boolean(value));
            return true;
        }
        if (oProp.inherits("DzEnumProperty")) {
            for (i = 0; i < oProp.getNumItems(); i++) {
                if (String(oProp.getItem(i)).toLowerCase().indexOf(String(value).toLowerCase()) >= 0) {
                    oProp.setValue(i);
                    return true;
                }
            }
            return false;
        }
        n = Number(value);
        if (fn(oProp, "isClamped") && oProp.isClamped() && fn(oProp, "getMin")) {
            n = Math.max(oProp.getMin(), Math.min(oProp.getMax(), n));
        }
        oProp.setValue(n);
        return true;
    }

    function providerOf(oItem, sMaterial) {
        var oShape = oItem.obj.getCurrentShape();
        return fn(oShape, "findSimulationSettingsProvider") ? oShape.findSimulationSettingsProvider(sMaterial) : null;
    }

    // Everything that may hold the Simulation Settings: what each engine reports (asked in a few ways,
    // because the argument is not documented), the engines and the manager.
    function simElements() {
        var i, j, k, aList, aOut = [];
        var oMgr = App.getSimulationMgr();
        var aEngines = [], aNodes = [];
        if (!oMgr) {
            return [];
        }
        if (oMgr.getActiveSimulationEngine()) {
            aEngines.push(oMgr.getActiveSimulationEngine());
        }
        for (i = 0; fn(oMgr, "getNumSimulationEngines") && i < oMgr.getNumSimulationEngines(); i++) {
            aEngines.push(oMgr.getSimulationEngine(i));
        }
        for (i = 0; i < Scene.getNumNodes(); i++) {
            aNodes.push(Scene.getNode(i));
        }
        function add(oThing) {
            for (k = 0; k < aOut.length; k++) {
                if (aOut[k] === oThing) {
                    return;
                }
            }
            if (oThing) {
                aOut.push(oThing);
            }
        }
        for (i = 0; i < aEngines.length; i++) {
            var aTries = [[], aNodes];
            for (j = 0; j < aTries.length; j++) {
                try {
                    aList = aEngines[i].getSimulationElements(aTries[j]) || [];
                } catch (e) {
                    aList = [];
                }
                for (k = 0; k < aList.length; k++) {
                    add(aList[k]);
                }
                for (k = 0; k < aTries[j].length && j === 0; k++) {
                    add(aTries[j][k]); // some versions fill the list that was passed in
                }
            }
            add(aEngines[i]);
        }
        add(oMgr);
        return aOut;
    }

    function framesProp() {
        var i, oProp, aElements = simElements();
        for (i = 0; i < aElements.length; i++) {
            oProp = findProp(aElements[i], GLOBAL.frames);
            if (oProp) {
                return oProp;
            }
        }
        return null;
    }

    // Labels of what was found, for the log when the settings cannot be reached.
    function describeElements() {
        var i, j, oElement, aOut = [], aLabels, aElements = simElements();
        for (i = 0; i < aElements.length; i++) {
            oElement = aElements[i];
            aLabels = [];
            for (j = 0; fn(oElement, "getNumProperties") && j < oElement.getNumProperties() && j < 12; j++) {
                aLabels.push(oElement.getProperty(j).getLabel());
            }
            aOut.push((fn(oElement, "className") ? oElement.className() : "?") +
                (aLabels.length ? " [" + aLabels.join(", ") + "]" : ""));
        }
        return aOut.join("; ");
    }

    function findAction(sName, oPattern) {
        var i, oAction, sClass;
        var oMgr = MainWindow.getActionMgr();
        oAction = oMgr.findAction(sName);
        for (i = 0; !oAction && oPattern && i < oMgr.getNumActions(); i++) {
            sClass = String(oMgr.getAction(i).className());
            if (oPattern.test(sClass)) {
                oAction = oMgr.getAction(i);
            }
        }
        return oAction;
    }

    // Runs a function with exactly these nodes selected, then puts the old selection back.
    function withSelected(aNodes, fFunction) {
        var i, aOld = Scene.getSelectedNodeList();
        Scene.selectAllNodes(false);
        for (i = 0; i < aNodes.length; i++) {
            aNodes[i].select(true);
        }
        try {
            fFunction();
        } finally {
            Scene.selectAllNodes(false);
            for (i = 0; i < aOld.length; i++) {
                aOld[i].select(true);
            }
        }
    }

    // ------------------------------------------------------------------ scene
    function collect() {
        var i, j, oNode, oObject, oFigure, oGeom, oItem, nFigures = 0;
        aItems = [];
        oGrids = {};
        oBodies = {};
        for (i = 0; i < Scene.getNumNodes(); i++) {
            oNode = Scene.getNode(i);
            if (oNode.inherits("DzSkeleton") && !oNode.getFollowTarget() && meshOf(oNode)) {
                nFigures++;
            }
        }
        for (i = 0; i < Scene.getNumNodes(); i++) {
            oNode = Scene.getNode(i);
            oObject = meshOf(oNode);
            if (!oObject || oNode.inherits("DzBone") || SKIP.test(oNode.getLabel())) {
                continue;
            }
            oFigure = topFigure(oNode);
            if (!oFigure || oFigure.elementID === oNode.elementID) {
                continue;
            }
            oGeom = oObject.getCurrentShape().getGeometry();
            oItem = {node: oNode, obj: oObject, geom: oGeom, figure: oFigure,
                label: oNode.getLabel() + (nFigures > 1 ? "  (" + oFigure.getLabel() + ")" : ""),
                hasDForce: dforceOf(oObject) !== null, layer: 0, manualLayer: false, mats: [], stats: null,
                sugUse: true, sugWhy: "", sugTop: 0};
            for (j = 0; j < oGeom.getNumMaterialGroups(); j++) {
                oItem.mats.push({name: groupName(oGeom.getMaterialGroup(j)), index: j, mode: "Auto",
                    fabric: AUTO_FABRIC, row: null, sug: "Cloth", why: "", fabricGuess: -1});
            }
            aItems.push(oItem);
        }
        analyze();
        var bAny = false;
        for (i = 0; i < aItems.length; i++) {
            bAny = bAny || aItems[i].hasDForce;
        }
        for (i = 0; i < aItems.length; i++) {
            aItems[i].checked = bAny ? aItems[i].hasDForce : aItems[i].sugUse;
            aItems[i].layer = currentLayer(aItems[i]);
        }
    }

    function currentLayer(oItem) {
        var oProp = oItem.mats.length ? findProp(providerOf(oItem, oItem.mats[0].name), SURFACE.layer) : null;
        return oProp ? Math.round(oProp.getValue()) : 0;
    }

    // One pass over the unposed mesh: sizes, areas, short edges and open edges per surface.
    function stats(oItem) {
        var i, j, k, a, b, f, oV, oMat, nCount, nKey;
        if (oItem.stats) {
            return oItem.stats;
        }
        var oGeom = oItem.geom;
        var nVerts = oGeom.getNumVertices();
        var nFacets = oGeom.getNumFacets();
        var aX = new Array(nVerts), aY = new Array(nVerts), aZ = new Array(nVerts);
        for (i = 0; i < nVerts; i++) {
            oV = oGeom.getVertex(i);
            aX[i] = oV.x;
            aY[i] = oV.y;
            aZ[i] = oV.z;
        }
        var aMat = [];
        for (i = 0; i < oItem.mats.length; i++) {
            aMat.push({edges: [], area: 0, facets: [], minX: 1e9, minY: 1e9, minZ: 1e9, maxX: -1e9, maxY: -1e9,
                maxZ: -1e9, tight: 0, loose: 0});
        }
        var aF = new Array(nFacets * 4); // corners, -1 for triangles
        for (i = 0; i < nFacets; i++) {
            f = oGeom.getFacet(i);
            aF[4 * i] = f.vertIdx1;
            aF[4 * i + 1] = f.vertIdx2;
            aF[4 * i + 2] = f.vertIdx3;
            aF[4 * i + 3] = f.vertIdx4 >= 0 ? f.vertIdx4 : -1;
            oMat = aMat[f.materialIndex] || aMat[0];
            oMat.facets.push(i);
            nCount = f.vertIdx4 >= 0 ? 4 : 3;
            a = f.vertIdx1;
            b = f.vertIdx2;
            oMat.edges.push(Math.sqrt((aX[a] - aX[b]) * (aX[a] - aX[b]) + (aY[a] - aY[b]) * (aY[a] - aY[b]) +
                (aZ[a] - aZ[b]) * (aZ[a] - aZ[b])));
            for (k = 0; k < nCount; k++) {
                a = aF[4 * i + k];
                if (aX[a] < oMat.minX) { oMat.minX = aX[a]; }
                if (aY[a] < oMat.minY) { oMat.minY = aY[a]; }
                if (aZ[a] < oMat.minZ) { oMat.minZ = aZ[a]; }
                if (aX[a] > oMat.maxX) { oMat.maxX = aX[a]; }
                if (aY[a] > oMat.maxY) { oMat.maxY = aY[a]; }
                if (aZ[a] > oMat.maxZ) { oMat.maxZ = aZ[a]; }
            }
            for (k = 1; k + 1 < nCount; k++) {
                oMat.area += triangleArea(aX, aY, aZ, aF[4 * i], aF[4 * i + k], aF[4 * i + k + 1]);
            }
        }
        for (i = 0; i < aMat.length; i++) {
            oMat = aMat[i];
            oMat.edges.sort(function (x, y) {
                return x - y;
            });
            oMat.short = oMat.edges.length ? oMat.edges[Math.floor(oMat.edges.length * 0.1)] : 1;
            oMat.size = oMat.edges.length ? Math.sqrt(Math.pow(oMat.maxX - oMat.minX, 2) +
                Math.pow(oMat.maxY - oMat.minY, 2) + Math.pow(oMat.maxZ - oMat.minZ, 2)) : 0;
            oMat.edges = null;
            // closed meshes (no open edges) are solid parts or thick, double-walled fabric
            oMat.closed = false;
            if (oMat.facets.length && oMat.facets.length <= 4000) {
                var oUses = {}, nOpen = 0;
                for (j = 0; j < oMat.facets.length; j++) {
                    f = oMat.facets[j];
                    nCount = aF[4 * f + 3] >= 0 ? 4 : 3;
                    for (k = 0; k < nCount; k++) {
                        a = aF[4 * f + k];
                        b = aF[4 * f + (k + 1) % nCount];
                        nKey = a < b ? a * nVerts + b : b * nVerts + a;
                        oUses[nKey] = (oUses[nKey] || 0) + 1;
                    }
                }
                for (nKey in oUses) {
                    if (oUses[nKey] === 1) {
                        nOpen++;
                    }
                }
                oMat.closed = nOpen === 0;
            }
        }
        oItem.stats = {x: aX, y: aY, z: aZ, n: nVerts, nFacets: nFacets, mats: aMat, f: aF, edges: null,
            tight: 0, topTight: 0};
        return oItem.stats;
    }

    // Every edge as a pair, built only when soft pin edges need it.
    function edgeList(oItem) {
        var i, k, nCount, s = stats(oItem), aOut = [];
        if (s.edges) {
            return s.edges;
        }
        for (i = 0; i < s.nFacets; i++) {
            nCount = s.f[4 * i + 3] >= 0 ? 4 : 3;
            for (k = 0; k < nCount; k++) {
                aOut.push(s.f[4 * i + k], s.f[4 * i + (k + 1) % nCount]);
            }
        }
        s.edges = aOut;
        return aOut;
    }

    function triangleArea(aX, aY, aZ, a, b, c) {
        var ux = aX[b] - aX[a], uy = aY[b] - aY[a], uz = aZ[b] - aZ[a];
        var vx = aX[c] - aX[a], vy = aY[c] - aY[a], vz = aZ[c] - aZ[a];
        var cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
        return 0.5 * Math.sqrt(cx * cx + cy * cy + cz * cz);
    }

    function isTiny(oMatStats) {
        return oMatStats.area > 0 && oMatStats.area < 6 && oMatStats.size < 4; // cm^2, cm
    }

    // ------------------------------------------------------------------ skin distance
    function cachedPositions(oNode) {
        var i, oV, oObject = meshOf(oNode), oGeom, aOut = {x: [], y: [], z: []};
        oObject.forceCacheUpdate(oNode, false);
        oGeom = oObject.getCachedGeom();
        for (i = 0; oGeom && i < oGeom.getNumVertices(); i++) {
            oV = oGeom.getVertex(i);
            aOut.x.push(oV.x);
            aOut.y.push(oV.y);
            aOut.z.push(oV.z);
        }
        return aOut;
    }

    // The posed body in 2 cm cells, so the nearest skin point is found quickly.
    function gridOf(oFigure) {
        var i, sKey, oCells = {}, p;
        if (oGrids[oFigure.elementID]) {
            return oGrids[oFigure.elementID];
        }
        p = cachedPositions(oFigure);
        for (i = 0; i < p.x.length; i++) {
            sKey = Math.floor(p.x[i] / 2) + "," + Math.floor(p.y[i] / 2) + "," + Math.floor(p.z[i] / 2);
            if (!oCells[sKey]) {
                oCells[sKey] = [];
            }
            oCells[sKey].push(i);
        }
        oGrids[oFigure.elementID] = {cells: oCells, p: p};
        return oGrids[oFigure.elementID];
    }

    // Distance to the nearest body vertex in cm, or 4 when it is 4 cm or more.
    function skinDistance(oGrid, x, y, z) {
        var i, j, k, n, aCell, d, nBest = 16;
        var cx = Math.floor(x / 2), cy = Math.floor(y / 2), cz = Math.floor(z / 2);
        for (i = -1; i <= 1; i++) {
            for (j = -1; j <= 1; j++) {
                for (k = -1; k <= 1; k++) {
                    aCell = oGrid.cells[(cx + i) + "," + (cy + j) + "," + (cz + k)];
                    for (n = 0; aCell && n < aCell.length; n++) {
                        d = Math.pow(oGrid.p.x[aCell[n]] - x, 2) + Math.pow(oGrid.p.y[aCell[n]] - y, 2) +
                            Math.pow(oGrid.p.z[aCell[n]] - z, 2);
                        if (d < nBest) {
                            nBest = d;
                        }
                    }
                }
            }
        }
        return Math.sqrt(nBest);
    }

    // Share of each surface lying on the skin (< 0.8 cm) and hanging off it (> 2.5 cm).
    function skinFit(oItem) {
        var i, j, f, v, d, oMat, nTight, nLoose, nCount, nStep, nTop, nTopTight = 0, nTopCount = 0;
        var s = stats(oItem), p, oGrid, nAllTight = 0, nAll = 0;
        if (!oItem.node.inherits("DzSkeleton") || !meshOf(oItem.figure)) {
            return false; // props: no reliable fit
        }
        p = cachedPositions(oItem.node);
        if (p.x.length !== s.n) {
            return false;
        }
        oGrid = gridOf(oItem.figure);
        nTop = -1e9;
        for (i = 0; i < s.n; i++) {
            nTop = Math.max(nTop, p.y[i]);
        }
        for (i = 0; i < s.mats.length; i++) {
            oMat = s.mats[i];
            nTight = 0;
            nLoose = 0;
            nCount = 0;
            nStep = Math.max(1, Math.floor(oMat.facets.length / 1500));
            for (j = 0; j < oMat.facets.length; j += nStep) {
                f = oMat.facets[j];
                v = s.f[4 * f];
                d = skinDistance(oGrid, p.x[v], p.y[v], p.z[v]);
                nCount++;
                if (d < 0.8) {
                    nTight++;
                } else if (d > 2.5) {
                    nLoose++;
                }
                if (p.y[v] > nTop - 2) {
                    nTopCount++;
                    nTopTight += d < 1.2 ? 1 : 0;
                }
            }
            oMat.tight = nCount ? nTight / nCount : 0;
            oMat.loose = nCount ? nLoose / nCount : 0;
            nAllTight += nTight;
            nAll += nCount;
        }
        s.topTight = nTopCount ? nTopTight / nTopCount : 0;
        s.tight = nAll ? nAllTight / nAll : 0;
        return true;
    }

    // ------------------------------------------------------------------ body areas
    // Areas are worked out on the unposed, unmorphed body and clothing, so pose and morphs do not matter.
    // AREAS BEGIN
    // The unposed body in 1 cm slices: the front and back of its center line and of the whole slice.
    function bodyShape(aX, aY, aZ) {
        var i, b, sKey, n = aY.length, nTop = -1e9, nLow = 1e9;
        var o = {front: {}, back: {}, allFront: {}, allBack: {}, cells: {}, p: {x: aX, y: aY, z: aZ}};
        for (i = 0; i < n; i++) {
            nTop = Math.max(nTop, aY[i]);
            nLow = Math.min(nLow, aY[i]);
        }
        for (i = 0; i < n; i++) {
            b = Math.floor(aY[i]);
            o.allFront[b] = o.allFront[b] === undefined ? aZ[i] : Math.max(o.allFront[b], aZ[i]);
            o.allBack[b] = o.allBack[b] === undefined ? aZ[i] : Math.min(o.allBack[b], aZ[i]);
        }
        for (i = 0; i < n; i++) {
            b = Math.floor(aY[i]);
            if (Math.abs(aX[i]) < 2) { // the center line: breastbone in front, spine and cleft behind
                if (aZ[i] > (o.allFront[b] + o.allBack[b]) / 2) {
                    o.front[b] = o.front[b] === undefined ? aZ[i] : Math.max(o.front[b], aZ[i]);
                } else {
                    o.back[b] = o.back[b] === undefined ? aZ[i] : Math.min(o.back[b], aZ[i]);
                }
            }
            sKey = Math.floor(aX[i] / 2) + "," + Math.floor(aY[i] / 2) + "," + Math.floor(aZ[i] / 2);
            if (!o.cells[sKey]) {
                o.cells[sKey] = [];
            }
            o.cells[sKey].push(i);
        }
        o.low = nLow;
        o.h = nTop - nLow;
        // breast tips: the frontmost point on each side at chest height
        o.tips = [null, null];
        for (i = 0; i < n; i++) {
            b = (aY[i] - nLow) / o.h;
            if (b > 0.66 && b < 0.82 && Math.abs(aX[i]) > 3 && Math.abs(aX[i]) < 0.11 * o.h) {
                sKey = aX[i] > 0 ? 0 : 1;
                if (!o.tips[sKey] || aZ[i] > o.tips[sKey].z) {
                    o.tips[sKey] = {x: aX[i], y: aY[i], z: aZ[i]};
                }
            }
        }
        return o;
    }

    // The value of the nearest slice that has one, within 5 cm.
    function sliceOf(oTable, y) {
        var k, b = Math.floor(y);
        for (k = 0; k <= 5; k++) {
            if (oTable[b - k] !== undefined) {
                return oTable[b - k];
            }
            if (oTable[b + k] !== undefined) {
                return oTable[b + k];
            }
        }
        return undefined;
    }

    // Is this unposed clothing point in body area nArea (an index into AREAS)?
    function inArea(o, nArea, x, y, z, fDistance) {
        var t = (y - o.low) / o.h, nFront, nBack, oTip, nDx, nDy;
        if (nArea === 0) { // breasts: an oval around each breast tip, on the front
            oTip = o.tips[x > 0 ? 0 : 1];
            if (!oTip) {
                return false;
            }
            nDx = (x - oTip.x) / (Math.abs(x) > Math.abs(oTip.x) ? 0.05 * o.h : Math.abs(oTip.x) + 1);
            nDy = (y - oTip.y) / (y > oTip.y ? 0.06 * o.h : 0.04 * o.h);
            return nDx * nDx + nDy * nDy <= 1 && z > oTip.z - 0.05 * o.h;
        }
        if (nArea === 1) { // glutes: behind the cleft at hip height
            nBack = sliceOf(o.back, y);
            return t > 0.42 && t < 0.58 && Math.abs(x) < 0.12 * o.h && nBack !== undefined && z < nBack - 1;
        }
        if (nArea === 2 || nArea === 3) {
            nFront = sliceOf(o.front, y);
            nBack = sliceOf(o.back, y);
            if (nFront === undefined || Math.floor(y) < o.low + 0.45 * o.h && o.front[Math.floor(y)] === undefined) {
                nFront = sliceOf(o.allFront, y); // legs: the whole slice
                nBack = sliceOf(o.allBack, y);
            }
            if (nFront === undefined) {
                return false;
            }
            return nArea === 2 ? z > (nFront + nBack) / 2 : z <= (nFront + nBack) / 2;
        }
        if (nArea === 4) { // above the chest: shoulder straps, halter ties
            return t >= 0.815;
        }
        return fDistance(o, x, y, z) > 1.5; // hanging off the skin
    }
    // AREAS END

    function restBody(oFigure) {
        var i, oV, oGeom, aX = [], aY = [], aZ = [];
        if (oBodies[oFigure.elementID] === undefined) {
            oGeom = meshOf(oFigure) ? meshOf(oFigure).getCurrentShape().getGeometry() : null;
            for (i = 0; oGeom && i < oGeom.getNumVertices(); i++) {
                oV = oGeom.getVertex(i);
                aX.push(oV.x);
                aY.push(oV.y);
                aZ.push(oV.z);
            }
            oBodies[oFigure.elementID] = aX.length ? bodyShape(aX, aY, aZ) : null;
        }
        return oBodies[oFigure.elementID];
    }

    function areaVertices(oItem, nArea) {
        var j, s = stats(oItem), o = restBody(oItem.figure), aOut = [];
        for (j = 0; o && j < s.n; j++) {
            if (inArea(o, nArea, s.x[j], s.y[j], s.z[j], skinDistance)) {
                aOut.push(j);
            }
        }
        return aOut;
    }

    // ------------------------------------------------------------------ suggestions
    function guessFabric(sText) {
        var i;
        for (i = 0; i < FABRIC_WORDS.length; i++) {
            if (FABRIC_WORDS[i][0].test(sText)) {
                return FABRIC_WORDS[i][1];
            }
        }
        return -1;
    }

    function suggestPart(oMat, m, bFit) {
        var sName = words(oMat.name);
        if (HARD.test(sName)) {
            return ["Pinned", "hard part (" + sName.replace(/^ +| +$/g, "") + ")"];
        }
        if (isTiny(m)) {
            return ["Pinned", "tiny part, " + round(m.size, 1) + " cm"];
        }
        if (m.closed && m.size < 15) {
            return ["Pinned", "solid closed part"];
        }
        if (LINING.test(sName)) {
            return ["Pinned", "lining under the outer fabric"];
        }
        if (STIFF.test(sName)) {
            return ["Stiff", "band, strap or edge that holds its shape"];
        }
        if (m.closed) {
            return ["Stiff", "thick closed mesh, can blow up as soft cloth"];
        }
        if (bFit && m.loose > 0.3) {
            return ["Cloth", "hangs loose (" + Math.round(m.loose * 100) + "% off the skin)"];
        }
        if (bFit && m.tight > 0.7) {
            return ["Cloth", "skin-tight: dForce smooths it over chest and glutes"];
        }
        return ["Cloth", "fabric"];
    }

    function analyze() {
        var i, j, oItem, s, bFit, aSug, sLabel, nStart = new Date().getTime();
        startProgress("CP77 dForce Helper: looking at the clothing", aItems.length, false);
        try {
            for (i = 0; i < aItems.length; i++) {
                oItem = aItems[i];
                s = stats(oItem);
                bFit = false;
                try {
                    bFit = skinFit(oItem);
                } catch (e) {
                    bFit = false;
                }
                for (j = 0; j < oItem.mats.length; j++) {
                    aSug = suggestPart(oItem.mats[j], s.mats[j], bFit);
                    oItem.mats[j].sug = aSug[0];
                    oItem.mats[j].why = aSug[1];
                    oItem.mats[j].fabricGuess = guessFabric(words(oItem.mats[j].name));
                    if (oItem.mats[j].fabricGuess < 0) {
                        oItem.mats[j].fabricGuess = guessFabric(words(oItem.node.getLabel()));
                    }
                }
                sLabel = words(oItem.node.getLabel());
                oItem.sugUse = !NO_SIM.test(sLabel);
                oItem.sugWhy = oItem.sugUse ? "simulate" : "leave out: does not need dForce";
                oItem.sugTop = 0;
                if (oItem.sugUse && (TOP_PIN.test(sLabel) || (bFit && s.topTight > 0.6 && s.tight < 0.8))) {
                    oItem.sugTop = 2;
                    oItem.sugWhy += ", pin top 2 cm";
                }
                stepProgress(1);
            }
        } finally {
            finishProgress();
        }
        log("Looked at " + aItems.length + " item(s) in " + seconds(nStart) + ".");
    }

    function modeOf(oMat) {
        return oMat.mode === "Auto" ? oMat.sug : oMat.mode;
    }

    function fabricIndex(oMat) {
        if (oMat.fabric >= 0) {
            return oMat.fabric;
        }
        if (oMat.fabric === AUTO_FABRIC && oMat.fabricGuess >= 0) {
            return oMat.fabricGuess;
        }
        return wDefault.currentItem;
    }

    // ------------------------------------------------------------------ dForce setup
    function addDForce(aNeed) {
        var i, oAction = findAction("DzAddDForceModifierDynamicSurfaceAction", /AddDForceModifierDynamicSurfaceAction$/);
        if (!aNeed.length) {
            return;
        }
        if (!oAction) {
            throw "DAZ Studio has no 'Add dForce Modifier: Dynamic Surface' action. Is dForce installed?";
        }
        withSelected(aNeed, function () {
            oAction.trigger();
        });
        for (i = 0; i < aNeed.length; i++) {
            log("Added dForce to " + aNeed[i].getLabel());
        }
    }

    // Outer clothes get a higher collision layer: ranked by how far they sit from the body's center line.
    function autoLayers(aChosen) {
        var i, j, s, n, r, aRank = [], nZ;
        for (i = 0; i < aChosen.length; i++) {
            if (aChosen[i].manualLayer) {
                continue;
            }
            s = stats(aChosen[i]);
            nZ = centerZ(aChosen[i]);
            r = 0;
            n = 0;
            for (j = 0; j < s.n; j += Math.max(1, Math.floor(s.n / 4000))) {
                r += Math.sqrt(s.x[j] * s.x[j] + Math.pow(s.z[j] - nZ, 2));
                n++;
            }
            aRank.push([n ? r / n : 0, aChosen[i]]);
        }
        aRank.sort(function (a, b) {
            return a[0] - b[0];
        });
        for (i = 0; i < aRank.length; i++) {
            aRank[i][1].layer = i + 1;
        }
    }

    function centerZ(oItem) {
        var oBox, oGeom;
        if (oItem.figureZ === undefined) {
            oGeom = meshOf(oItem.figure) ? meshOf(oItem.figure).getCurrentShape().getGeometry() : null;
            oBox = oGeom && fn(oGeom, "getBoundingBox") ? oGeom.getBoundingBox() : null;
            oItem.figureZ = oBox ? (oBox.minZ + oBox.maxZ) / 2 : 0;
        }
        return oItem.figureZ;
    }

    function applySurface(oItem, oMat, oStats, aMissing) {
        var sKey, oProp, oValues = {}, oFabric = FABRICS[fabricIndex(oMat)] ? FABRICS[fabricIndex(oMat)][1] : null;
        var oProvider = providerOf(oItem, oMat.name);
        var sMode = modeOf(oMat);
        if (!oProvider) {
            aMissing.push(oItem.node.getLabel() + " / " + oMat.name);
            return "";
        }
        if (oFabric) {
            for (sKey in oFabric) {
                oValues[sKey] = oFabric[sKey];
            }
        }
        oValues.dynamics = sMode === "Pinned" || sMode === "Off" ? 0 : 1;
        if (sMode === "Stiff") {
            oValues.stretch = 1;
            oValues.shear = 1;
            oValues.bend = Math.max(2, 6 * (oValues.bend !== undefined ? oValues.bend :
                Number(getValue(findProp(oProvider, SURFACE.bend))) || 0.5));
        }
        if (aChecks.layers.checked || oItem.manualLayer) {
            oValues.layer = oItem.layer;
        }
        if (aChecks.offset.checked) {
            oProp = findProp(oProvider, SURFACE.offset);
            if (oProp) {
                // small polygons blow up when they are smaller than the collision offset
                oValues.offset = Math.min(oProp.getValue(), Math.max(0.05, round(0.4 * oStats.short, 3)));
            }
        }
        oValues.selfCollide = true;
        for (sKey in oValues) {
            setValue(findProp(oProvider, SURFACE[sKey]), oValues[sKey]);
        }
        return sMode;
    }

    function applyGlobal(nQuality) {
        var j, sKey, oProp, aFound = [], aMissing = [];
        var oValues = {}, oPreset = QUALITY[nQuality][1];
        var aElements = simElements();
        if (!aElements.length) {
            log("No simulation engine found (dForce needs a supported graphics card).");
            return;
        }
        for (sKey in oPreset) {
            oValues[sKey] = oPreset[sKey];
        }
        oValues.frames = wFrames.currentItem === 0 ? "current" : "timeline";
        oValues.memorized = wFrames.currentItem !== 2; // the transition already starts in the zero pose
        if (aChecks.lowres.checked) {
            oValues.collisionResolution = "base";
        }
        for (sKey in oValues) {
            oProp = null;
            for (j = 0; j < aElements.length && !oProp; j++) {
                oProp = findProp(aElements[j], GLOBAL[sKey]);
            }
            if (oProp && setValue(oProp, oValues[sKey])) {
                aFound.push(GLOBAL[sKey][0] + " = " + getValue(oProp));
            } else {
                aMissing.push(GLOBAL[sKey][0]);
            }
        }
        log("Simulation Settings: " + (aFound.length ? aFound.join(", ") : "none could be set"));
        if (aMissing.length) {
            log("Not found (set these in the Simulation Settings pane if needed): " + aMissing.join(", "));
        }
    }

    // The simulation device decides most of the speed: a graphics card is many times faster than the CPU.
    function checkDevice() {
        var i, j, oElement, oProp, sValue, aElements = simElements();
        for (i = 0; i < aElements.length; i++) {
            oElement = aElements[i];
            for (j = 0; fn(oElement, "getNumProperties") && j < oElement.getNumProperties(); j++) {
                oProp = oElement.getProperty(j);
                if (/device|opencl/i.test(String(oProp.getLabel()))) {
                    sValue = String(getValue(oProp));
                    log("Simulation device: " + sValue);
                    if (/cpu|intel\(r\) core|ryzen/i.test(sValue)) {
                        log("This is the CPU. Picking your graphics card under Simulation Settings > Advanced " +
                            "makes simulating many times faster.");
                    }
                    return;
                }
            }
        }
    }

    // Leaves eyelashes and similar small meshes out: they poke through clothing and blow it up.
    function quietColliders(aChosen) {
        var i, oNode, aNames = [], oChosen = {};
        for (i = 0; i < aChosen.length; i++) {
            oChosen[aChosen[i].node.elementID] = true;
        }
        for (i = 0; i < Scene.getNumNodes(); i++) {
            oNode = Scene.getNode(i);
            if (oChosen[oNode.elementID] || oNode.inherits("DzBone") || !meshOf(oNode) || dforceOf(meshOf(oNode))) {
                continue;
            }
            if ((aChecks.lashes.checked && NOISY.test(oNode.getLabel())) ||
                (aChecks.loose.checked && LOOSE.test(oNode.getLabel()))) {
                if (oNode.isVisibleInSimulation()) {
                    oNode.setVisibleInSimulation(false);
                    aNames.push(oNode.getLabel());
                }
            }
        }
        if (aNames.length) {
            log("Left out of the simulation: " + aNames.join(", ") +
                " (turn back on in Parameters > Display > Visible in Simulation).");
        }
    }

    // For the run only: everything except the chosen clothing, their bodies and geografts is left out.
    // Fewer objects make both the preparation before the simulation and the simulation itself faster.
    function onlyBody(aChosen) {
        var i, oNode, oFigure, aOff = [], oKeep = {};
        for (i = 0; i < aChosen.length; i++) {
            oKeep[aChosen[i].node.elementID] = true;
            oKeep[aChosen[i].figure.elementID] = true;
        }
        for (i = 0; i < Scene.getNumNodes(); i++) {
            oNode = Scene.getNode(i);
            if (oKeep[oNode.elementID] || oNode.inherits("DzBone") || !meshOf(oNode) || !oNode.isVisibleInSimulation()) {
                continue;
            }
            oFigure = topFigure(oNode);
            if (oFigure && oKeep[oFigure.elementID] && GRAFT.test(oNode.getLabel())) {
                continue; // geografts are part of the skin
            }
            oNode.setVisibleInSimulation(false);
            aOff.push(oNode);
        }
        if (aOff.length) {
            log("For this run, " + aOff.length + " other object(s) are left out of the simulation.");
        }
        return aOff;
    }

    function putBack(aOff) {
        for (var i = 0; i < aOff.length; i++) {
            aOff[i].setVisibleInSimulation(true);
        }
    }

    function chosenItems() {
        var i, aOut = [];
        for (i = 0; i < aItems.length; i++) {
            if (aItems[i].checked) {
                aOut.push(aItems[i]);
            }
        }
        return aOut;
    }

    function applyAll() {
        var i, j, s, sMode, aNeed = [], aMissing = [], oCount, aChosen, aPinFailed = [];
        syncChecks();
        aChosen = chosenItems();
        if (!aChosen.length) {
            log("Tick at least one clothing item.");
            return false;
        }
        setBusyCursor();
        beginUndo();
        try {
            for (i = 0; i < aChosen.length; i++) {
                if (!dforceOf(aChosen[i].obj)) {
                    aNeed.push(aChosen[i].node);
                }
            }
            addDForce(aNeed);
            if (aChecks.layers.checked) {
                autoLayers(aChosen);
            }
            for (i = 0; i < aChosen.length; i++) {
                aChosen[i].hasDForce = dforceOf(aChosen[i].obj) !== null;
                aChosen[i].node.setVisibleInSimulation(true);
                s = stats(aChosen[i]);
                oCount = {};
                for (j = 0; j < aChosen[i].mats.length; j++) {
                    sMode = applySurface(aChosen[i], aChosen[i].mats[j], s.mats[j], aMissing);
                    if (sMode) {
                        oCount[sMode] = (oCount[sMode] || 0) + 1;
                    }
                }
                log(aChosen[i].node.getLabel() + ": layer " + aChosen[i].layer + ", " + countText(oCount));
                offIfAllOff(aChosen[i]);
                if (aChecks.toppin.checked && aChosen[i].sugTop > 0) {
                    if (pinTopOf(aChosen[i], aChosen[i].sugTop) === false) {
                        aPinFailed.push(aChosen[i].node.getLabel());
                    }
                }
            }
            quietColliders(aChosen);
            applyGlobal(wQuality.currentItem);
            acceptUndo("CP77 dForce setup");
        } catch (e) {
            cancelUndo();
            clearBusyCursor();
            throw e;
        }
        clearBusyCursor();
        if (aMissing.length) {
            log("No dForce settings on: " + aMissing.join(", ") + ". Add dForce to them first.");
        }
        if (aPinFailed.length) {
            mapHelp(aPinFailed);
        }
        refreshList();
        return true;
    }

    function countText(oCount) {
        var sKey, aText = [];
        for (sKey in oCount) {
            aText.push(oCount[sKey] + " " + sKey.toLowerCase());
        }
        return aText.join(", ");
    }

    // An item whose surfaces are all Off is hidden from the simulation as a whole.
    function offIfAllOff(oItem) {
        var i;
        for (i = 0; i < oItem.mats.length; i++) {
            if (modeOf(oItem.mats[i]) !== "Off") {
                return;
            }
        }
        oItem.node.setVisibleInSimulation(false);
    }

    // ------------------------------------------------------------------ timeline
    // Pose and shape controls of a figure that a transition moves: bone rotations and positions, and
    // visible morphs (the body shape) when blending them is on. The figure itself stays where it is.
    function transitionProps(oFigure) {
        var i, j, oBone, oObject, oMod, oProp, aOut = [];
        var aBones = oFigure.getNodeChildren(true);
        for (i = 0; i < aBones.length; i++) {
            oBone = aBones[i];
            if (!oBone.inherits("DzBone")) {
                continue;
            }
            aOut.push(oBone.getXRotControl(), oBone.getYRotControl(), oBone.getZRotControl(),
                oBone.getXPosControl(), oBone.getYPosControl(), oBone.getZPosControl());
        }
        oObject = meshOf(oFigure);
        for (i = 0; aChecks.morphs.checked && oObject && i < oObject.getNumModifiers(); i++) {
            oMod = oObject.getModifier(i);
            if (!oMod.inherits("DzMorph")) {
                continue;
            }
            oProp = oMod.getValueControl();
            if (oProp && !oProp.isHidden() && oProp.canAnimate()) {
                aOut.push(oProp);
            }
        }
        for (j = aOut.length - 1; j >= 0; j--) {
            if (!aOut[j]) {
                aOut.splice(j, 1);
            }
        }
        return aOut;
    }

    // Keys at two or more frames on the figure: bones, the figure itself or any morph (the timeline's
    // "Properties" row). One key at frame 0 alone is not an animation.
    function animation(aFigures) {
        var i, j, k, oFigure, oObject, aProps, oProp, nEnd = 0, aNames = [];
        for (i = 0; i < aFigures.length; i++) {
            oFigure = aFigures[i];
            aProps = [oFigure.getXRotControl(), oFigure.getYRotControl(), oFigure.getZRotControl(),
                oFigure.getXPosControl(), oFigure.getYPosControl(), oFigure.getZPosControl()];
            var aBones = oFigure.getNodeChildren(true);
            for (j = 0; j < aBones.length; j++) {
                if (aBones[j].inherits("DzBone")) {
                    aProps.push(aBones[j].getXRotControl(), aBones[j].getYRotControl(), aBones[j].getZRotControl(),
                        aBones[j].getXPosControl(), aBones[j].getYPosControl(), aBones[j].getZPosControl());
                }
            }
            oObject = meshOf(oFigure);
            for (j = 0; oObject && j < oObject.getNumModifiers(); j++) {
                if (oObject.getModifier(j).inherits("DzMorph")) {
                    aProps.push(oObject.getModifier(j).getValueControl());
                }
            }
            var bFound = false;
            for (j = 0; j < aProps.length; j++) {
                oProp = aProps[j];
                if (!oProp || oProp.getNumKeys() < 2) {
                    continue;
                }
                for (k = 0; k < oProp.getNumKeys(); k++) {
                    nEnd = Math.max(nEnd, oProp.getKeyTime(k));
                }
                bFound = true;
            }
            if (bFound) {
                aNames.push(oFigure.getLabel());
            }
        }
        return aNames.length ? {names: aNames, end: Math.round(nEnd / Scene.getTimeStep())} : null;
    }

    // Our own transition has exactly two keys, the first at frame 0.
    function isTransition(oProp) {
        return oProp.getNumKeys() === 2 && oProp.getKeyTime(0) === 0;
    }

    function figuresOf(aChosen) {
        var i, aOut = [], oSeen = {};
        for (i = 0; i < aChosen.length; i++) {
            if (!oSeen[aChosen[i].figure.elementID]) {
                oSeen[aChosen[i].figure.elementID] = true;
                aOut.push(aChosen[i].figure);
            }
        }
        return aOut;
    }

    // Frame 0: zero pose (and base shape); last frame: the pose (and shape) you have now. The cloth
    // settles while the body moves into place, the safest way to dress a posed or strongly morphed body.
    function makeTransition(aChosen) {
        var i, oProp, nValue, oRange, aProps = [], nKeyed = 0;
        var nFrames = wLength.value;
        var nEnd = nFrames * Scene.getTimeStep();
        var aFigures = figuresOf(aChosen);
        for (i = 0; i < aFigures.length; i++) {
            aProps = aProps.concat(transitionProps(aFigures[i]));
        }
        if (animation(aFigures)) {
            log("The figure already has keys on the timeline, so that animation is used as it is. " +
                "(Remove transition deletes old transition keys if you want a new one.)");
            return false;
        }
        beginUndo();
        for (i = 0; i < aProps.length; i++) {
            oProp = aProps[i];
            nValue = isTransition(oProp) ? oProp.getKeyValue(1) : oProp.getValue();
            if (oProp.hasKeys()) {
                oProp.deleteAllKeys();
            }
            if (Math.abs(nValue - oProp.getDefaultValue()) < 1e-5) {
                oProp.setValue(nValue);
                continue;
            }
            oProp.setValue(0, oProp.getDefaultValue());
            oProp.setValue(nEnd, nValue);
            nKeyed++;
        }
        oRange = Scene.getAnimRange();
        if (oRange.end < nEnd) {
            Scene.setAnimRange(new DzTimeRange(oRange.start, nEnd));
        }
        Scene.setPlayRange(new DzTimeRange(0, nEnd));
        Scene.setFrame(nFrames);
        acceptUndo("CP77 dForce transition");
        log("Transition over " + nFrames + " frames: " + nKeyed + " pose/shape value(s) keyed.");
        return true;
    }

    function removeTransition() {
        var i, j, oProp, nValue, aFigures, aProps, nDone = 0;
        syncChecks();
        aFigures = figuresOf(chosenItems().length ? chosenItems() : aItems);
        if (MessageBox.question("Remove keys that go from frame 0 to one other frame (transitions) on the " +
            "pose and morphs of " + names(aFigures) + "? Each keeps its last value.", TITLE, "&Remove", "&Cancel") !== 0) {
            return;
        }
        beginUndo();
        for (i = 0; i < aFigures.length; i++) {
            aProps = transitionProps(aFigures[i]);
            for (j = 0; j < aProps.length; j++) {
                oProp = aProps[j];
                if (isTransition(oProp)) {
                    nValue = oProp.getKeyValue(1);
                    oProp.deleteAllKeys();
                    oProp.setValue(nValue);
                    nDone++;
                }
            }
        }
        acceptUndo("CP77 dForce transition");
        log(nDone ? "Removed the transition keys; the figure keeps its final pose." : "No transition keys found.");
    }

    function lastFrame() {
        var oRange = Scene.getPlayRange();
        return Math.round(oRange.end / Scene.getTimeStep());
    }

    // ------------------------------------------------------------------ pinning with the influence map
    function influenceMap(oItem, bCreate) {
        var i, oMap = null, oAction;
        var oMod = dforceOf(oItem.obj);
        var nVerts = oItem.geom.getNumVertices();
        if (!oMod) {
            return null;
        }
        if (fn(oMod, "getInfluenceWeights")) {
            oMap = oMod.getInfluenceWeights();
        }
        if (!oMap && bCreate && fn(oMod, "setInfluenceWeights")) {
            oMap = new DzWeightMap();
            oMap.setNumWeights(nVerts);
            for (i = 0; i < nVerts; i++) {
                oMap.setFloatWeight(i, 1);
            }
            oMod.setInfluenceWeights(oMap);
            oMap = oMod.getInfluenceWeights() || oMap;
        }
        if (!oMap && bCreate) {
            oAction = findAction("DzCreateDForceModifierWeightNodeAction", /DForce.*Weight.*Node|Weight.*Node.*DForce/i);
            if (oAction) {
                withSelected([oItem.node], function () {
                    oAction.trigger();
                });
                oMap = fn(oMod, "getInfluenceWeights") ? oMod.getInfluenceWeights() : null;
            }
        }
        if (oMap && oMap.getNumWeights() !== nVerts) {
            oMap.setNumWeights(nVerts, true);
        }
        return oMap;
    }

    function selectedVertices(oItem) {
        var i, k, f, aOut = [], oSeen = {}, aFacets = null, s;
        var oGeom = oItem.geom;
        if (fn(oGeom, "getSelectedVertices")) {
            aOut = oGeom.getSelectedVertices() || [];
        }
        if (aOut.length) {
            return aOut;
        }
        if (fn(oGeom, "getSelectedFacetIndices")) {
            aFacets = oGeom.getSelectedFacetIndices();
        } else if (fn(oGeom, "getSelectedFacets")) {
            aFacets = oGeom.getSelectedFacets();
        } else if (fn(oGeom, "isFacetSelected")) {
            aFacets = [];
            for (i = 0; i < oGeom.getNumFacets(); i++) {
                if (oGeom.isFacetSelected(i)) {
                    aFacets.push(i);
                }
            }
        }
        s = aFacets && aFacets.length ? stats(oItem) : null;
        for (i = 0; s && i < aFacets.length; i++) {
            f = aFacets[i];
            for (k = 0; k < 4; k++) {
                if (s.f[4 * f + k] >= 0 && !oSeen[s.f[4 * f + k]]) {
                    oSeen[s.f[4 * f + k]] = true;
                    aOut.push(s.f[4 * f + k]);
                }
            }
        }
        return aOut;
    }

    // Neighbour rings around the pinned area fade from pinned to free.
    function writeWeights(oItem, aVerts, nWeight) {
        var i, j, k, a, b, t, nNew, nOld, nRings = wSoft.currentItem, oMap, oSet = {}, oRing, oNext, aEdges;
        oMap = influenceMap(oItem, true);
        if (!oMap) {
            return false;
        }
        for (i = 0; i < aVerts.length; i++) {
            oSet[aVerts[i]] = 0;
        }
        if (nRings > 0 && nWeight < 0.5) {
            aEdges = edgeList(oItem);
            oRing = oSet;
            for (k = 1; k <= nRings; k++) {
                oNext = {};
                for (i = 0; i < aEdges.length; i += 2) {
                    a = aEdges[i];
                    b = aEdges[i + 1];
                    if (oRing[a] !== undefined && oSet[b] === undefined) {
                        oNext[b] = k;
                    } else if (oRing[b] !== undefined && oSet[a] === undefined) {
                        oNext[a] = k;
                    }
                }
                for (j in oNext) {
                    oSet[j] = oNext[j];
                }
                oRing = oNext;
            }
        }
        if (fn(oMap, "beginEdit")) {
            oMap.beginEdit();
        }
        for (j in oSet) {
            i = Number(j);
            t = oSet[j] / (nRings + 1); // 0 in the selection, rising towards the edge of the fade
            nNew = nWeight + (1 - nWeight) * t;
            nOld = oMap.getFloatWeight(i);
            // pinning never frees a vertex that is pinned harder
            oMap.setFloatWeight(i, nWeight < 0.5 ? Math.min(nOld, nNew) : nWeight);
        }
        if (fn(oMap, "finishEdit")) {
            oMap.finishEdit();
        }
        if (fn(dforceOf(oItem.obj), "invalidateInfluenceWeights")) {
            dforceOf(oItem.obj).invalidateInfluenceWeights();
        }
        return true;
    }

    function pinSelection(nWeight) {
        var i, aVerts, nDone = 0, aFailed = [];
        syncChecks();
        beginUndo();
        for (i = 0; i < aItems.length; i++) {
            aVerts = selectedVertices(aItems[i]);
            if (!aVerts.length) {
                continue;
            }
            if (!dforceOf(aItems[i].obj)) {
                addDForce([aItems[i].node]);
            }
            if (writeWeights(aItems[i], aVerts, nWeight)) {
                nDone++;
                log((nWeight < 0.5 ? "Pinned " : "Freed ") + aVerts.length + " vertices on " + aItems[i].node.getLabel());
            } else {
                aFailed.push(aItems[i].node.getLabel());
            }
        }
        acceptUndo("CP77 dForce pins");
        if (aFailed.length) {
            mapHelp(aFailed);
        } else if (!nDone) {
            log("Nothing is selected. Choose the Geometry Editor tool, select the polygons to pin on the " +
                "clothing, then press the button again.");
        }
    }

    // Pins the top nCm of an item; false when no influence map could be made.
    function pinTopOf(oItem, nCm) {
        var j, s = stats(oItem), nTop = -1e9, aVerts = [];
        for (j = 0; j < s.n; j++) {
            nTop = Math.max(nTop, s.y[j]);
        }
        for (j = 0; j < s.n; j++) {
            if (s.y[j] >= nTop - nCm) {
                aVerts.push(j);
            }
        }
        if (!dforceOf(oItem.obj)) {
            addDForce([oItem.node]);
        }
        if (!writeWeights(oItem, aVerts, 0)) {
            return false;
        }
        log("Pinned the top " + round(nCm, 1) + " cm of " + oItem.node.getLabel() + " (" + aVerts.length + " vertices)");
        return true;
    }

    function pinTop() {
        var i, aFailed = [], aChosen;
        syncChecks();
        aChosen = selectedItems();
        if (!aChosen.length) {
            aChosen = chosenItems();
        }
        beginUndo();
        for (i = 0; i < aChosen.length; i++) {
            if (pinTopOf(aChosen[i], wTop.value) === false) {
                aFailed.push(aChosen[i].node.getLabel());
            }
        }
        acceptUndo("CP77 dForce pins");
        if (aFailed.length) {
            mapHelp(aFailed);
        }
    }

    function clearPins() {
        var i, j, oMap, aChosen;
        syncChecks();
        aChosen = selectedItems();
        if (!aChosen.length) {
            aChosen = chosenItems();
        }
        beginUndo();
        for (i = 0; i < aChosen.length; i++) {
            oMap = influenceMap(aChosen[i], false);
            if (!oMap) {
                continue;
            }
            if (fn(oMap, "beginEdit")) {
                oMap.beginEdit();
            }
            for (j = 0; j < oMap.getNumWeights(); j++) {
                oMap.setFloatWeight(j, 1);
            }
            if (fn(oMap, "finishEdit")) {
                oMap.finishEdit();
            }
            log("Cleared the pins of " + aChosen[i].node.getLabel());
        }
        acceptUndo("CP77 dForce pins");
    }

    // ------------------------------------------------------------------ pins by body area
    function areaTargets() {
        var aChosen = selectedItems();
        if (!aChosen.length) {
            aChosen = chosenItems();
        }
        if (!aChosen.length) {
            log("Tick a clothing item in the list (or pick one) first.");
        }
        return aChosen;
    }

    function areaName() {
        return AREAS[wArea.currentItem][0].toLowerCase();
    }

    function resetMap(oItem) {
        var j, oMap = influenceMap(oItem, true);
        if (!oMap) {
            return false;
        }
        if (fn(oMap, "beginEdit")) {
            oMap.beginEdit();
        }
        for (j = 0; j < oMap.getNumWeights(); j++) {
            oMap.setFloatWeight(j, 1);
        }
        if (fn(oMap, "finishEdit")) {
            oMap.finishEdit();
        }
        return true;
    }

    // Surfaces set to Pinned or Off stay still even inside a free area: say so, but respect the choice.
    function stillSurfaces(oItem, aVerts) {
        var i, j, sMode, oSet = {}, s = stats(oItem), aStill = [];
        for (i = 0; i < aVerts.length; i++) {
            oSet[aVerts[i]] = true;
        }
        for (j = 0; j < oItem.mats.length; j++) {
            sMode = modeOf(oItem.mats[j]);
            if (sMode !== "Pinned" && sMode !== "Off") {
                continue;
            }
            for (i = 0; i < s.mats[j].facets.length; i++) {
                if (oSet[s.f[4 * s.mats[j].facets[i]]]) {
                    aStill.push(oItem.mats[j].name + " (" + sMode + ")");
                    break;
                }
            }
        }
        if (aStill.length) {
            log("  These surfaces stay still anyway: " + aStill.join(", ") + ". Set them to Cloth or Stiff in " +
                "the list if they should move, then Apply.");
        }
    }

    // Only the area moves with dForce; the rest of the item follows the body.
    function moveOnlyArea() {
        var i, j, oItem, aVerts, oSet, aRest, aFailed = [], aChosen;
        syncChecks();
        aChosen = areaTargets();
        beginUndo();
        for (i = 0; i < aChosen.length; i++) {
            oItem = aChosen[i];
            aVerts = areaVertices(oItem, wArea.currentItem);
            if (!aVerts.length) {
                log(oItem.node.getLabel() + ": has no " + areaName() + " area, left as it was.");
                continue;
            }
            if (!dforceOf(oItem.obj)) {
                addDForce([oItem.node]);
            }
            oSet = {};
            aRest = [];
            for (j = 0; j < aVerts.length; j++) {
                oSet[aVerts[j]] = true;
            }
            for (j = 0; j < stats(oItem).n; j++) {
                if (!oSet[j]) {
                    aRest.push(j);
                }
            }
            if (!resetMap(oItem) || (aRest.length && !writeWeights(oItem, aRest, 0))) {
                aFailed.push(oItem.node.getLabel());
                continue;
            }
            log(oItem.node.getLabel() + ": only the " + areaName() + " area moves (" + aVerts.length +
                " vertices), the rest follows the body.");
            stillSurfaces(oItem, aVerts);
        }
        acceptUndo("CP77 dForce pins");
        if (aFailed.length) {
            mapHelp(aFailed);
        }
    }

    function keepAreaStill() {
        var i, oItem, aVerts, aFailed = [], aChosen;
        syncChecks();
        aChosen = areaTargets();
        beginUndo();
        for (i = 0; i < aChosen.length; i++) {
            oItem = aChosen[i];
            aVerts = areaVertices(oItem, wArea.currentItem);
            if (!aVerts.length) {
                log(oItem.node.getLabel() + ": has no " + areaName() + " area, left as it was.");
                continue;
            }
            if (!dforceOf(oItem.obj)) {
                addDForce([oItem.node]);
            }
            if (writeWeights(oItem, aVerts, 0)) {
                log(oItem.node.getLabel() + ": the " + areaName() + " area follows the body (" + aVerts.length +
                    " vertices).");
            } else {
                aFailed.push(oItem.node.getLabel());
            }
        }
        acceptUndo("CP77 dForce pins");
        if (aFailed.length) {
            mapHelp(aFailed);
        }
    }

    // Selects the area's polygons so it can be checked in the viewport and fixed with the Geometry Editor.
    function selectArea() {
        var i, j, k, f, nCount, bAll, oItem, oGeom, aVerts, oSet, s, oMgr, nShown = 0, aChosen = areaTargets();
        for (i = 0; i < aChosen.length; i++) {
            oItem = aChosen[i];
            oGeom = oItem.geom;
            if (!fn(oGeom, "selectFacet")) {
                log("This DAZ Studio cannot select polygons from a script. Use Move only / Keep still directly.");
                return;
            }
            aVerts = areaVertices(oItem, wArea.currentItem);
            oSet = {};
            for (j = 0; j < aVerts.length; j++) {
                oSet[aVerts[j]] = true;
            }
            if (fn(oGeom, "deselectAllFacets")) {
                oGeom.deselectAllFacets();
            }
            s = stats(oItem);
            for (f = 0; f < s.nFacets; f++) {
                nCount = s.f[4 * f + 3] >= 0 ? 4 : 3;
                bAll = true;
                for (k = 0; k < nCount && bAll; k++) {
                    bAll = oSet[s.f[4 * f + k]] === true;
                }
                if (bAll) {
                    oGeom.selectFacet(f, true);
                    nShown++;
                }
            }
        }
        if (!aChosen.length) {
            return;
        }
        Scene.selectAllNodes(false);
        for (i = 0; i < aChosen.length; i++) {
            aChosen[i].node.select(true);
        }
        try {
            oMgr = MainWindow.getViewportMgr();
            for (i = 0; i < oMgr.getNumTools(); i++) {
                if (oMgr.getTool(i).inherits("DzGeometryEditorTool")) {
                    oMgr.setActiveTool(oMgr.getTool(i));
                    break;
                }
            }
        } catch (e) {
            log("Choose the Geometry Editor tool to see the selection.");
        }
        log("Selected the " + areaName() + " (" + nShown + " polygons). Add or remove polygons with the Geometry " +
            "Editor if needed, then press Pin selection or Free selection.");
    }

    function mapHelp(aNames) {
        log("Could not make an influence map for: " + aNames.join(", ") + ". Do this once: select the item, " +
            "Create > New dForce Modifier Weight Node, then in Tool Settings > Node Weight Map Brush > " +
            "Unused Maps pick Influence Weights > Add Map. Then press the pin button again.");
    }

    // ------------------------------------------------------------------ simulate with a blowup check
    // A sample of edges (the first edge of every n-th polygon) measured on the current shape.
    function edgeLengths(oItem) {
        var i, a, b, oA, oB, oGeom, aOut = [], s = stats(oItem);
        oItem.obj.forceCacheUpdate(oItem.node, false);
        oGeom = oItem.obj.getCachedGeom();
        if (!oGeom || oGeom.getNumVertices() !== s.n) {
            return null; // subdivided: use the size only
        }
        var nStep = Math.max(1, Math.floor(s.nFacets / 20000));
        for (i = 0; i < s.nFacets; i += nStep) {
            a = s.f[4 * i];
            b = s.f[4 * i + 1];
            oA = oGeom.getVertex(a);
            oB = oGeom.getVertex(b);
            aOut.push(Math.sqrt(Math.pow(oA.x - oB.x, 2) + Math.pow(oA.y - oB.y, 2) + Math.pow(oA.z - oB.z, 2)));
        }
        return aOut;
    }

    function boxSize(oItem) {
        var oBox = oItem.node.getWSBoundingBox();
        return Math.sqrt(Math.pow(oBox.maxX - oBox.minX, 2) + Math.pow(oBox.maxY - oBox.minY, 2) +
            Math.pow(oBox.maxZ - oBox.minZ, 2));
    }

    function snapshot(aChosen) {
        var i, aOut = [];
        for (i = 0; i < aChosen.length; i++) {
            aOut.push({edges: edgeLengths(aChosen[i]), size: boxSize(aChosen[i])});
        }
        return aOut;
    }

    // Items that blew up: edges stretched far beyond their length before the simulation, or the item grew.
    function blownUp(aChosen, aBefore) {
        var i, j, r, nLong, nMax, aAfter = snapshot(aChosen), aOut = [];
        for (i = 0; i < aChosen.length; i++) {
            nLong = 0;
            nMax = 1;
            if (aBefore[i].edges && aAfter[i].edges) {
                for (j = 0; j < aBefore[i].edges.length; j++) {
                    r = aAfter[i].edges[j] / Math.max(aBefore[i].edges[j], 0.001);
                    nMax = Math.max(nMax, r);
                    if (r > 2.5) {
                        nLong++;
                    }
                }
                if (nMax > 8 || nLong > 0.005 * aBefore[i].edges.length) {
                    aOut.push(aChosen[i]);
                    continue;
                }
            }
            if (aAfter[i].size > 1.5 * aBefore[i].size) {
                aOut.push(aChosen[i]);
            }
        }
        return aOut;
    }

    function runSimulation() {
        var oMgr = App.getSimulationMgr();
        var nWait = 0, nStart = new Date().getTime();
        var oAction = findAction("DzSimulateAction", /^DzSimulateAction$/);
        oMgr.clearSimulation();
        if (oAction) {
            oAction.trigger(); // the same as the Simulate button, so the pane's settings are used
        } else {
            oMgr.simulate();
        }
        processEvents();
        while (oMgr.isSimulating() && nWait < 36000) { // waits up to an hour
            sleep(100);
            processEvents();
            nWait++;
        }
        log("Simulated in " + seconds(nStart) + ".");
    }

    function simulate() {
        var i, j, oProp, oProvider, aBlown = [], nTry, aBefore, aOff = [], nEnd = -1;
        var oMgr = App.getSimulationMgr();
        if (!oMgr || !oMgr.getActiveSimulationEngine()) {
            log("dForce is not available here (no simulation engine).");
            return;
        }
        if (!applyAll()) {
            return;
        }
        var aChosen = chosenItems();
        var nQuality = wQuality.currentItem;
        var nTries = aChecks.retry.checked ? 2 : 0;
        if (wFrames.currentItem === 2) {
            makeTransition(aChosen);
        }
        if (wFrames.currentItem > 0) {
            nEnd = lastFrame();
            Scene.setFrame(nEnd); // the blowup check and CP77 Send look at the last frame
        }
        if (!framesReady()) {
            return;
        }
        checkDevice();
        if (aChecks.solo.checked) {
            aOff = onlyBody(aChosen);
        }
        try {
            oMgr.clearSimulation();
            aBefore = snapshot(aChosen);
            for (nTry = 0; nTry <= nTries; nTry++) {
                log(nTry ? "Trying again, safer (" + QUALITY[nQuality][0] + ")..." : "Simulating...");
                runSimulation();
                if (nEnd >= 0) {
                    Scene.setFrame(nEnd);
                }
                aBlown = blownUp(aChosen, aBefore);
                if (!aBlown.length) {
                    log("Done. No blowups found." + (nEnd >= 0 ? " Showing frame " + nEnd + "; send from this frame." : ""));
                    return;
                }
                log("Blowup on: " + names(aBlown));
                if (nTry === nTries) {
                    break;
                }
                // safer: more substeps, smaller collision offset, more damping on the items that blew up
                nQuality = Math.min(QUALITY.length - 1, nQuality + 1);
                beginUndo();
                applyGlobal(nQuality);
                for (i = 0; i < aBlown.length; i++) {
                    for (j = 0; j < aBlown[i].mats.length; j++) {
                        oProvider = providerOf(aBlown[i], aBlown[i].mats[j].name);
                        oProp = findProp(oProvider, SURFACE.offset);
                        if (oProp) {
                            setValue(oProp, Math.max(0.03, oProp.getValue() * 0.6));
                        }
                        oProp = findProp(oProvider, SURFACE.damping);
                        if (oProp) {
                            setValue(oProp, Math.min(0.5, oProp.getValue() + 0.1));
                        }
                    }
                }
                acceptUndo("CP77 dForce safer settings");
            }
        } finally {
            putBack(aOff);
        }
        MessageBox.warning("These items still blow up: " + names(aBlown) + "\n\n" +
            "Things that usually help:\n" +
            "- Use 'Timeline transition from the zero pose' so the body moves into place slowly.\n" +
            "- Set tiny parts (buttons, bows, buckles) to Pinned.\n" +
            "- Give layered clothes different layers (outer = higher).\n" +
            "- Use Max safety quality.\n" +
            "'Clear simulation' puts the clothing back.", TITLE, "&OK");
    }

    // The timeline only counts when Frames To Simulate says so; otherwise only the current frame runs.
    function framesReady() {
        var oProp = framesProp();
        var bTimeline = wFrames.currentItem > 0;
        var sValue = oProp ? String(getValue(oProp)) : "";
        if (oProp && (/anim|timeline|range/i.test(sValue) === bTimeline)) {
            log("Frames To Simulate: " + sValue + (bTimeline ? ", frames " +
                Math.round(Scene.getPlayRange().start / Scene.getTimeStep()) + "-" + lastFrame() : ""));
            return true;
        }
        log(oProp ? "Frames To Simulate is '" + sValue + "' and could not be changed." :
            "Frames To Simulate was not found. Found: " + describeElements());
        return MessageBox.question("dForce would simulate " + (bTimeline ? "only the current frame, not the timeline" :
            "the timeline, not only the current frame") + ".\n\nIn the Simulation Settings pane set Frames To " +
            "Simulate to '" + (bTimeline ? "Animated (Use Timeline Play Range)" : "Current Frame") + "', then " +
            "press Simulate here again. (Please send me the log so the script can set it next time.)", TITLE,
            "&Stop", "Simulate &anyway") === 1;
    }

    function names(aList) {
        var i, aOut = [];
        for (i = 0; i < aList.length; i++) {
            aOut.push((aList[i].node || aList[i]).getLabel());
        }
        return aOut.join(", ");
    }

    // ------------------------------------------------------------------ list
    function fabricName(oMat) {
        var nIndex = fabricIndex(oMat);
        var sName = FABRICS[nIndex] ? FABRICS[nIndex][0] : "?";
        if (oMat.fabric === AUTO_FABRIC) {
            return oMat.fabricGuess >= 0 ? "auto: " + sName : "auto: " + sName + " (default)";
        }
        return oMat.fabric === DEFAULT_FABRIC ? sName + " (default)" : sName;
    }

    function modeName(oMat) {
        return oMat.mode === "Auto" ? "Auto: " + oMat.sug : oMat.mode;
    }

    function refreshList() {
        var i, j, oItem, oRow, oChild, oMat;
        wList.clear();
        aRows = [];
        for (i = aItems.length - 1; i >= 0; i--) { // each new row goes on top, so add them backwards
            oItem = aItems[i];
            oRow = new DzCheckListItem(wList, DzCheckListItem.CheckBox, aRows.length);
            aRows.push({item: oItem, mat: null});
            oRow.setText(0, oItem.label);
            oRow.setText(1, oItem.hasDForce ? "dForce" : "add dForce");
            oRow.setText(2, oItem.sugWhy);
            oRow.setText(3, "");
            oRow.setText(4, oItem.layer ? String(oItem.layer) : "-");
            oRow.on = oItem.checked;
            oItem.row = oRow;
            for (j = oItem.mats.length - 1; j >= 0; j--) {
                oMat = oItem.mats[j];
                oChild = new DzListViewItem(oRow, aRows.length);
                aRows.push({item: oItem, mat: oMat});
                oChild.setText(0, oMat.name);
                oChild.setText(1, modeName(oMat));
                oChild.setText(2, oMat.sug + ": " + oMat.why);
                oChild.setText(3, fabricName(oMat));
                oChild.setText(4, "");
                oMat.row = oChild;
            }
            oRow.open = aItems.length < 4;
        }
    }

    function syncChecks() {
        var i;
        for (i = 0; i < aItems.length; i++) {
            if (aItems[i].row) {
                aItems[i].checked = aItems[i].row.on;
            }
        }
    }

    // Surfaces picked in the list; picking an item row means all its surfaces.
    function selectedMats() {
        var oRow, oChild, bAll, aOut = [];
        for (oRow = wList.firstChild(); oRow; oRow = oRow.nextSibling()) {
            bAll = wList.isSelected(oRow);
            for (oChild = oRow.firstChild(); oChild; oChild = oChild.nextSibling()) {
                if (bAll || wList.isSelected(oChild)) {
                    aOut.push(aRows[oChild.id].mat);
                }
            }
        }
        return aOut;
    }

    function selectedItems() {
        var oRow, oChild, bAny, aOut = [];
        for (oRow = wList.firstChild(); oRow; oRow = oRow.nextSibling()) {
            bAny = wList.isSelected(oRow);
            for (oChild = oRow.firstChild(); oChild && !bAny; oChild = oChild.nextSibling()) {
                bAny = wList.isSelected(oChild);
            }
            if (bAny) {
                aOut.push(aRows[oRow.id].item);
            }
        }
        return aOut;
    }

    function setMode(sMode) {
        var i, aMats = selectedMats();
        if (!aMats.length) {
            log("Pick surfaces (or a whole item) in the list first.");
            return;
        }
        for (i = 0; i < aMats.length; i++) {
            aMats[i].mode = sMode;
            aMats[i].row.setText(1, modeName(aMats[i]));
        }
        log(aMats.length + " surface(s) set to " + sMode + ": " + MODE_TIPS[sMode]);
    }

    function setFabric() {
        var i, aMats = selectedMats(), nIndex = wFabric.currentItem - 2; // (auto), (default), fabrics...
        if (!aMats.length) {
            log("Pick surfaces (or a whole item) in the list first.");
            return;
        }
        for (i = 0; i < aMats.length; i++) {
            aMats[i].fabric = nIndex;
            aMats[i].row.setText(3, fabricName(aMats[i]));
        }
        log(aMats.length + " surface(s): " + fabricName(aMats[0]));
    }

    function useSuggestions() {
        var i, j;
        for (i = 0; i < aItems.length; i++) {
            aItems[i].checked = aItems[i].sugUse;
            for (j = 0; j < aItems[i].mats.length; j++) {
                aItems[i].mats[j].mode = "Auto";
                aItems[i].mats[j].fabric = AUTO_FABRIC;
            }
        }
        aChecks.toppin.checked = true;
        refreshList();
        log("Suggestions in use: ticks, modes, fabrics and top-edge pins follow the Suggested column.");
    }

    function moveLayer(nStep) {
        var i, aChosen = selectedItems();
        if (!aChosen.length) {
            log("Pick an item in the list first.");
            return;
        }
        for (i = 0; i < aChosen.length; i++) {
            aChosen[i].layer = Math.max(1, (aChosen[i].layer || 1) + nStep);
            aChosen[i].manualLayer = true;
            aChosen[i].row.setText(4, String(aChosen[i].layer));
        }
        log("Layers set by hand; higher numbers sit on top.");
    }

    // ------------------------------------------------------------------ dialog
    var STYLE =
        "QDialog, QWidget { background: #17181c; color: #e4e4e7; font-size: 12px; }" +
        "QGroupBox { border: 1px solid #2c2e35; border-radius: 6px; margin-top: 14px; padding: 8px 6px 6px 6px; }" +
        "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #fcee0a; font-weight: bold; }" +
        "QPushButton { background: #24262d; border: 1px solid #34363e; border-radius: 4px; padding: 5px 10px; }" +
        "QPushButton:hover { border-color: #fcee0a; }" +
        "QPushButton:pressed { background: #2f3139; }" +
        "QPushButton#primary { background: #fcee0a; color: #111; border: none; font-weight: bold; }" +
        "QPushButton#primary:hover { background: #fff35a; }" +
        "QComboBox, QLineEdit, QTextEdit, QAbstractSpinBox { background: #202228; border: 1px solid #34363e; " +
        "border-radius: 4px; padding: 3px 6px; }" +
        "QTextEdit { color: #a1a1aa; font-family: Consolas, monospace; font-size: 11px; }" +
        "QTreeView, QListView, Q3ListView, QTreeWidget { background: #1c1e23; alternate-background-color: #202228; " +
        "border: 1px solid #2c2e35; border-radius: 4px; selection-background-color: #0e7490; }" +
        "QHeaderView::section { background: #202228; color: #a1a1aa; border: none; padding: 4px; }" +
        "QCheckBox { spacing: 6px; }" +
        "QLabel#title { font-size: 17px; font-weight: bold; color: #fcee0a; }" +
        "QLabel#hint { color: #8b8d96; }";

    function named(wWidget, sName) {
        try {
            wWidget.getWidget().objectName = sName;
        } catch (ignore) {}
        return wWidget;
    }

    function button(wParent, sText, sTip, fClick) {
        var w = new DzPushButton(wParent);
        w.text = sText;
        w.toolTip = sTip || "";
        connect(w, "clicked()", guard(fClick));
        return w;
    }

    function check(wParent, sKey, sText, sTip, bDefault) {
        var w = new DzCheckBox(wParent);
        w.text = sText;
        w.toolTip = sTip;
        w.checked = oSettings.getBoolValue(sKey, bDefault);
        aChecks[sKey] = w;
        return w;
    }

    function combo(wParent, aEntries, nDefault, sTip) {
        var i, w = new DzComboBox(wParent);
        for (i = 0; i < aEntries.length; i++) {
            w.addItem(aEntries[i]);
        }
        w.currentItem = Math.max(0, Math.min(aEntries.length - 1, nDefault));
        w.toolTip = sTip || "";
        return w;
    }

    function label(wParent, sText, sName) {
        var w = new DzLabel(wParent);
        w.text = sText;
        w.wordWrap = true;
        if (sName) {
            named(w, sName);
        }
        return w;
    }

    function firstColumn(aList) {
        var i, aOut = [];
        for (i = 0; i < aList.length; i++) {
            aOut.push(aList[i][0]);
        }
        return aOut;
    }

    function saveSettings() {
        var sKey;
        for (sKey in aChecks) {
            oSettings.setBoolValue(sKey, aChecks[sKey].checked);
        }
        oSettings.setIntValue("quality", wQuality.currentItem);
        oSettings.setIntValue("fabric", wDefault.currentItem);
        oSettings.setFloatValue("top", wTop.value);
        oSettings.setIntValue("soft", wSoft.currentItem);
        oSettings.setIntValue("area", wArea.currentItem);
        oSettings.setIntValue("frames", wFrames.currentItem);
        oSettings.setIntValue("length", wLength.value);
    }

    function build() {
        var i, wBox, wGrid, wRow, wHead;
        wDlg = new DzBasicDialog();
        wDlg.caption = TITLE + " " + VERSION;
        try {
            wDlg.getWidget().styleSheet = STYLE;
        } catch (ignore) {}

        wHead = new DzWidget(wDlg);
        var lHead = new DzVBoxLayout(wHead);
        lHead.margin = 2;
        lHead.addWidget(label(wHead, "CP77 dForce Helper", "title"));
        lHead.addWidget(label(wHead, "Each part has a suggestion: what moves, what stays still, and the fabric. " +
            "Check the Suggested column, change what you like, then Apply + Simulate.", "hint"));
        wDlg.addWidget(wHead);

        // ---- presets and frames
        wBox = new DzGroupBox(wDlg);
        wBox.title = "Presets and frames";
        wGrid = new DzGridLayout(wBox);
        wGrid.addWidget(label(wBox, "Default fabric"), 0, 0);
        wDefault = combo(wBox, firstColumn(FABRICS), oSettings.getIntValue("fabric", 1),
            "Fabric for parts whose name gives no fabric, and for parts set to (default).");
        wGrid.addWidget(wDefault, 0, 1);
        wGrid.addWidget(label(wBox, "Quality"), 0, 2);
        wQuality = combo(wBox, firstColumn(QUALITY), oSettings.getIntValue("quality", 1),
            "Higher quality takes longer and is less likely to blow up.");
        wGrid.addWidget(wQuality, 0, 3);
        wGrid.addWidget(label(wBox, "Frames"), 1, 0);
        wFrames = combo(wBox, FRAMES, oSettings.getIntValue("frames", 0),
            "Current frame: quickest, for still poses. Play range: simulates your own animation on the " +
            "timeline. Transition: keys the zero pose at frame 0 and your pose (and body shape) at the last " +
            "frame, the safest way for strong poses and morphs.");
        wGrid.addWidget(wFrames, 1, 1, 1, 3);
        wGrid.addWidget(label(wBox, "Transition frames"), 2, 0);
        wLength = new DzIntSlider(wBox);
        wLength.min = 5;
        wLength.max = 90;
        wLength.value = oSettings.getIntValue("length", 30);
        wLength.toolTip = "Fewer frames simulate faster; more frames are gentler on the cloth.";
        wGrid.addWidget(wLength, 2, 1);
        wGrid.addWidget(check(wBox, "morphs", "Blend body shape too",
            "The transition also moves body morphs (like the CP77 body) from 0 to their value.", true), 2, 2);
        wGrid.addWidget(button(wBox, "Remove transition", "Deletes the transition keys; the figure keeps its " +
            "final pose and shape.", removeTransition), 2, 3);
        wGrid.setColStretch(1, 1);
        wGrid.setColStretch(3, 1);
        wDlg.addWidget(wBox);

        // ---- clothing list
        wBox = new DzGroupBox(wDlg);
        wBox.title = "Clothing and parts";
        var lList = new DzVBoxLayout(wBox);
        wList = new DzListView(wBox);
        wList.addColumn("Item / surface");
        wList.addColumn("Mode");
        wList.addColumn("Suggested");
        wList.addColumn("Fabric");
        wList.addColumn("Layer");
        wList.rootIsDecorated = true;
        wList.allColumnsShowFocus = true;
        try {
            wList.setSorting(-1); // keep the scene order
        } catch (ignore) {}
        try {
            wList.selectionMode = DzListView.Extended;
        } catch (ignore) {}
        wList.setColumnWidth(0, 200);
        wList.setColumnWidth(1, 100);
        wList.setColumnWidth(2, 260);
        wList.setColumnWidth(3, 170);
        wList.setColumnWidth(4, 45);
        wList.minHeight = 240;
        lList.addWidget(wList);

        wRow = new DzWidget(wBox);
        var lModes = new DzHBoxLayout(wRow);
        lModes.margin = 0;
        lModes.addWidget(label(wRow, "Mode:"));
        for (i = 0; i < MODES.length; i++) {
            (function (sMode) {
                lModes.addWidget(button(wRow, sMode, MODE_TIPS[sMode], function () {
                    setMode(sMode);
                }));
            })(MODES[i]);
        }
        lModes.addStretch(1);
        lModes.addWidget(named(button(wRow, "Use suggestions", "Ticks, modes, fabrics and top-edge pins all " +
            "follow the Suggested column.", useSuggestions), "primary"));
        lList.addWidget(wRow);

        wRow = new DzWidget(wBox);
        var lFabric = new DzHBoxLayout(wRow);
        lFabric.margin = 0;
        lFabric.addWidget(label(wRow, "Fabric:"));
        wFabric = combo(wRow, ["(auto from names)", "(default fabric)"].concat(firstColumn(FABRICS)), 0, "");
        connect(wFabric, "activated(int)", function (n) {
            wFabric.toolTip = n > 1 ? FABRICS[n - 2][2] : "";
        });
        lFabric.addWidget(wFabric, 1);
        lFabric.addWidget(button(wRow, "Set fabric", "Give the picked surfaces this fabric.", setFabric));
        lFabric.addSpacing(12);
        lFabric.addWidget(label(wRow, "Layer:"));
        lFabric.addWidget(button(wRow, "Outer +", "Move the picked item outwards (collides on top).", function () {
            moveLayer(1);
        }));
        lFabric.addWidget(button(wRow, "Inner -", "Move the picked item inwards.", function () {
            moveLayer(-1);
        }));
        lList.addWidget(wRow);
        wDlg.addWidget(wBox, 1);

        // ---- pins inside a surface
        wBox = new DzGroupBox(wDlg);
        wBox.title = "Move only part of a mesh";
        wGrid = new DzGridLayout(wBox);
        wGrid.addWidget(label(wBox, "Pick a body area: only that part moves and the rest follows the body, or keep " +
            "just that part still. Uses the picked items, or all ticked items. For your own shape, select " +
            "polygons with the Geometry Editor tool and use Pin / Free selection.", "hint"), 0, 0, 1, 5);
        wArea = combo(wBox, firstColumn(AREAS), oSettings.getIntValue("area", 0),
            "The body area, found on the unposed body, so it works in any pose.");
        wGrid.addWidget(wArea, 1, 0, 1, 2);
        wGrid.addWidget(button(wBox, "Move only this", "Only this area moves with dForce, everything else on " +
            "the item follows the body. Example: Breasts on a bra keeps the back band and straps still.",
            moveOnlyArea), 1, 2);
        wGrid.addWidget(button(wBox, "Keep this still", "This area follows the body, the rest keeps its pins.",
            keepAreaStill), 1, 3);
        wGrid.addWidget(button(wBox, "Show", "Selects the area so you can see it in the viewport (Geometry " +
            "Editor) and add or remove polygons before Pin / Free selection.", selectArea), 1, 4);
        wGrid.addWidget(button(wBox, "Pin selection", "Selected polygons follow the body.", function () {
            pinSelection(0);
        }), 2, 0);
        wGrid.addWidget(button(wBox, "Free selection", "Selected polygons move with dForce again.", function () {
            pinSelection(1);
        }), 2, 1);
        wGrid.addWidget(label(wBox, "Soft edge"), 2, 2);
        wSoft = combo(wBox, ["None", "1 ring", "2 rings", "3 rings"], oSettings.getIntValue("soft", 2),
            "Polygons around the pinned area fade from pinned to free, so there is no hard crease.");
        wGrid.addWidget(wSoft, 2, 3);
        wGrid.addWidget(button(wBox, "Clear pins", "Free every vertex of the picked (or ticked) items.",
            clearPins), 2, 4);
        wGrid.addWidget(label(wBox, "Top edge (cm)"), 3, 0);
        wTop = new DzFloatSlider(wBox);
        wTop.min = 0.5;
        wTop.max = 20;
        wTop.value = oSettings.getFloatValue("top", 3);
        wTop.toolTip = "How far down from the top edge to pin.";
        wGrid.addWidget(wTop, 3, 1, 1, 3);
        wGrid.addWidget(button(wBox, "Pin top edge", "Pins the waistband of skirts and pants, or the top " +
            "of tube tops, so they do not slide down. Uses the picked items, or all ticked items.", pinTop), 3, 4);
        wDlg.addWidget(wBox);

        // ---- speed and safety
        wBox = new DzGroupBox(wDlg);
        wBox.title = "Speed and safety";
        wGrid = new DzGridLayout(wBox);
        wGrid.addWidget(check(wBox, "solo", "Only the body collides (faster)",
            "During the run, props, other figures, hair and unticked clothing are left out of the simulation, " +
            "which shortens the preparation and the simulation. They are put back afterwards.", true), 0, 0);
        wGrid.addWidget(check(wBox, "lowres", "Simple collision body (faster)",
            "Collides against the body at base resolution instead of the subdivided body.", true), 0, 1);
        wGrid.addWidget(check(wBox, "offset", "Collision offset from polygon size",
            "Polygons smaller than the collision offset grow and explode. This lowers the offset to fit the mesh.",
            true), 1, 0);
        wGrid.addWidget(check(wBox, "layers", "Layer clothes automatically",
            "Clothes further from the body get a higher collision layer and sit on top.", true), 1, 1);
        wGrid.addWidget(check(wBox, "toppin", "Pin top edge where suggested",
            "Skirts, pants, tube tops and stockings get their top 2 cm pinned so they do not slide down.",
            true), 2, 0);
        wGrid.addWidget(check(wBox, "lashes", "Leave eyelashes, brows and tears out",
            "They poke through clothing and are a common cause of blowups.", true), 2, 1);
        wGrid.addWidget(check(wBox, "loose", "Leave hair and jewelry out",
            "Hair and jewelry that are not dForce items do not collide with the clothing.", false), 3, 0);
        wGrid.addWidget(check(wBox, "retry", "Check for blowups and retry safer (2x)",
            "After simulating, stretched or exploded clothing is found and simulated again with safer settings.",
            true), 3, 1);
        wDlg.addWidget(wBox);

        // ---- log and actions
        wLog = new DzTextEdit(wDlg);
        wLog.readOnly = true;
        wLog.minHeight = 70;
        wLog.maxHeight = 110;
        wDlg.addWidget(wLog);
        for (i = 0; i < aEarly.length; i++) {
            wLog.append(aEarly[i]);
        }
        aEarly = [];

        wRow = new DzWidget(wDlg);
        var lActions = new DzHBoxLayout(wRow);
        lActions.margin = 0;
        lActions.addWidget(button(wRow, "Rescan scene", "Read and look at the clothing in the scene again.",
            function () {
                collect();
                refreshList();
                log("Found " + aItems.length + " clothing item(s).");
            }));
        lActions.addWidget(button(wRow, "Clear simulation", "Puts the clothing back to its unsimulated shape.",
            function () {
                App.getSimulationMgr().clearSimulation();
                log("Simulation cleared.");
            }));
        lActions.addStretch(1);
        lActions.addWidget(button(wRow, "Apply settings", "Set up dForce without simulating.", applyAll));
        lActions.addWidget(named(button(wRow, "Apply + Simulate", "Set up and simulate now.", simulate), "primary"));
        wDlg.addWidget(wRow);

        wDlg.setAcceptButtonText("Close");
        wDlg.showCancelButton(false);
        wDlg.minWidth = 760;
        wDlg.minHeight = 820;
    }

    // ------------------------------------------------------------------ main
    try {
        if (!App.getSimulationMgr()) {
            MessageBox.information("This version of DAZ Studio has no dForce.", TITLE, "&OK");
            return;
        }
        collect();
        if (!aItems.length) {
            MessageBox.information("No clothing found. Load a figure, dress it and run this again.", TITLE, "&OK");
            return;
        }
        build();
        refreshList();
        var oAnim = animation(figuresOf(aItems));
        if (oAnim) {
            if (wFrames.currentItem === 0) {
                wFrames.currentItem = 1;
            }
            log("Timeline: " + oAnim.names.join(", ") + " has keys up to frame " + oAnim.end + "; play range " +
                Math.round(Scene.getPlayRange().start / Scene.getTimeStep()) + "-" + lastFrame() +
                ". Frames is set to " + FRAMES[wFrames.currentItem] + ".");
            if (lastFrame() < oAnim.end) {
                log("The play range ends before the last key (" + oAnim.end + "); the simulation stops at frame " +
                    lastFrame() + ".");
            }
        }
        log("Found " + aItems.length + " clothing item(s). Pick rows to change their mode or fabric; " +
            "picking an item row changes all of its surfaces.");
        wDlg.exec();
        saveSettings();
    } catch (e) {
        MessageBox.warning("Something went wrong:\n" + e + "\n\nDAZ Studio " + App.versionString, TITLE, "&OK");
    }
})();
"""


# -------------------------------------------------------------- setup

def config_folder():
    if not CONFIG_FOLDER or threading.current_thread() is threading.main_thread():
        CONFIG_FOLDER[:] = [Path(bpy.utils.user_resource("CONFIG", path="cp77_bridge", create=True))]
    folder = CONFIG_FOLDER[0]  # threads use what the main thread found: they never call Blender
    folder.mkdir(parents=True, exist_ok=True)
    return folder


CONFIG_FOLDER = []


def read_config():
    """Saved settings and prepared bodies. A new Blender version takes over the old file."""
    path = config_folder() / "config.json"
    if not path.is_file():
        older = list(config_folder().parents[2].glob("*/config/cp77_bridge/config.json"))
        path = max(older, key=lambda p: p.stat().st_mtime, default=None)
    config = {}
    for candidate in (path, path.with_suffix(".bak")) if path else ():
        try:
            config = json.loads(candidate.read_text(encoding="utf-8"))
            break
        except (OSError, json.JSONDecodeError) as error:
            print(f"[CP77] {candidate.name} is damaged, trying the backup: {error}")
    if "settings" not in config:  # layout used before 4.0
        config["settings"] = {
            **config.pop("options", {}),
            **{k: str(config.pop(k)) for k in ("output", "cli", "texture_size") if config.get(k)}}
    config.setdefault("bodies", {})
    STATUS["bodies"], STATUS["last"] = list(config["bodies"]), config.get("last")
    STATUS["codes"] = {b.get("label", k): b.get("code", "") for k, b in config["bodies"].items()}
    return config


def write_config(config):
    path = config_folder() / "config.json"
    fresh = path.with_suffix(".new")
    fresh.write_text(json.dumps(config, indent=1), encoding="utf-8")
    STATUS["bodies"], STATUS["last"] = list(config["bodies"]), config.get("last")
    STATUS["codes"] = {b.get("label", k): b.get("code", "") for k, b in config["bodies"].items()}
    os.replace(fresh, path)  # a crash while saving never leaves half a file
    shutil.copy2(path, path.with_suffix(".bak"))


def options_of(config):
    return {**DEFAULTS, **config["settings"]}


def output_folder(config):
    documents = HOME / "Documents"
    return Path(config["settings"].get("output")
                or (documents if documents.is_dir() else HOME) / "CP77 Clothing")


def daz_libraries():
    """DAZ library folders from the Windows registry and the default locations."""
    found = []
    try:
        import winreg

        def scan(key, depth):
            try:
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as handle:
                    keys, count, _time = winreg.QueryInfoKey(handle)
                    for index in range(count):
                        name, value, _kind = winreg.EnumValue(handle, index)
                        if name.startswith("ContentDir") and isinstance(value, str):
                            found.append(value)
                    children = [winreg.EnumKey(handle, index) for index in range(keys)]
            except OSError:
                return
            for child in children if depth else []:
                scan(key + "\\" + child, depth - 1)

        scan(r"Software\DAZ", 3)  # Studio4, Studio6 and later
    except ImportError:
        pass
    public = Path(os.environ.get("PUBLIC", "C:/Users/Public"))
    found += [public / "Documents/My DAZ 3D Library", public / "Documents/DAZ 3D/Studio/My Library",
              HOME / "Documents/DAZ 3D/Studio/My Library", HOME / "Documents/My DAZ 3D Library"]
    out = []
    for item in found:
        path = Path(item)
        if path.is_dir() and path not in out:
            out.append(path)
    return out


def figure_paths(settings):
    """Genesis figures that get the morph. The library that was found is remembered."""
    if settings.figure == "CUSTOM":
        path = Path(bpy.path.abspath(settings.figure_file))
        if not path.is_file():
            raise ValueError("Pick the figure .dsf file first.")
        return [path]
    given = Path(bpy.path.abspath(settings.library)) if settings.library else None
    if given and given.name.lower() == "data":
        given = given.parent
    wanted = [(p, label) for p, label in FIGURES
              if settings.figure == p or settings.figure == "AUTO" and not label.endswith(" Male")]
    out = {}
    for library in [given] if given else daz_libraries():
        for relative, label in wanted:
            for vendor in ("DAZ 3D", "Daz 3D", "daz 3d"):
                path = library / "data" / vendor / relative
                if label not in out and path.is_file():
                    out[label] = path
    if not out:
        raise ValueError(f"{wanted[0][1]} was not found. Set 'DAZ library' to the folder that "
                         "contains 'data' and 'People'.")
    if not settings.library:
        settings.library = str(library_root(next(iter(out.values()))))
    return list(out.values())


def save_body(collection, name):
    path = config_folder() / f"{name}.blend"
    head = bpy.data.collections.get(collection.get("cp77_head", ""))
    bpy.data.libraries.write(str(path), {collection, *([head] if head else [])}, compress=True)
    return {"file": str(path), "collection": collection.name, **({"head": head.name} if head else {})}


def body_profile(config, name):
    profile = config.get("bodies", {}).get(name)
    if not profile:
        raise ValueError(f"Body '{name}' is not prepared yet. Open Setup in the CP77 DAZ tab first.")
    return profile


def load_body(entry):
    stamp = f"{entry['file']}|{Path(entry['file']).stat().st_mtime}"
    for collection in bpy.context.scene.collection.children:
        if collection.get("cp77_body") == stamp and not collection.get("cp77_is_head") and body_meshes(collection):
            return collection
    wanted = [entry["collection"], *([entry["head"]] if entry.get("head") else [])]
    with bpy.data.libraries.load(entry["file"], link=False) as (source, target):
        target.collections = [n for n in source.collections if n in wanted]
    found = [c for c in target.collections if c]
    collection = next((c for c in found if c.get("cp77_head") is not None or len(found) == 1), None) \
        or next((c for c in found if not c.name.startswith("HEAD_")), None)
    if not collection:
        raise ValueError("The saved body is damaged. Create the morph in Setup again.")
    collection["cp77_body"] = stamp
    bpy.context.scene.collection.children.link(collection)
    head = next((c for c in found if c is not collection), None)
    if head:  # the head with its textures, only to look at
        head["cp77_body"], head["cp77_is_head"] = stamp, True
        bpy.context.scene.collection.children.link(head)
        collection["cp77_head"] = head.name
        for obj in head.all_objects:
            obj.hide_select = True
    bpy.context.view_layer.update()
    return collection


def body_of(profile):
    """The prepared body, with the neck and head of the fitted Genesis."""
    collection = load_body(profile["body"])
    try:
        add_neck(collection, profile.get("genesis", ""))
    except (RuntimeError, ValueError, KeyError, OSError) as error:
        print(f"[CP77] no neck: {error}", flush=True)  # everything below the neck still works
    return collection


def template_mesh(paths):
    """The .mesh that belongs to a .glb in a WolvenKit project (source/raw, source/archive)."""
    for path in paths:
        if "base__full" not in path.stem and len(paths) > 1:
            continue
        if path.suffix.lower() == ".mesh":
            return path
        parts = list(path.parts)
        for index in range(len(parts) - 1, -1, -1):
            if parts[index].lower() == "raw":
                parts[index] = "archive"
                twin = Path(*parts).with_suffix(".mesh")
                if twin.is_file():
                    return twin
                break
    return None


def prepare(settings, paths):
    """Prepare one V body: morphs, body data and DAZ scripts. Other bodies stay as they are."""
    figures = figure_paths(settings)
    shapes, lines, roots = {}, [], []
    key = safe_name(settings.label)
    for path in figures:
        genesis = Genesis(path)
        made = build_morph(genesis, settings.body)
        write_morph(path, genesis, settings.label, made["send"])
        write_morph(path, genesis, settings.label, made["own"], shifts=made["shifts"])
        slider = write_morph(path, genesis, settings.label, heel=made["heel"])
        lines.append(f"Sliders 'CP77 {settings.label}' and 'CP77 {settings.label} Heels': "
                     f"{slider.parent}")
        lines += [f"{path.stem}: {note}" for note in made["notes"]]
        shapes[path.stem] = (genesis.co + made["send"]).astype(np.float32)
        shapes[path.stem + "_tris"] = genesis.tris.astype(np.int32)
        root = library_root(path)
        if root not in roots:
            roots.append(root)
    folder = config_folder()
    np.savez_compressed(folder / f"genesis_{key}.npz", **shapes)
    config = read_config()
    jobs = folder / "jobs"
    jobs.mkdir(exist_ok=True)
    twin = template_mesh(paths)
    template = folder / f"template_{key}.mesh"
    if twin:
        shutil.copy2(twin, template)
    config["bodies"][key] = {
        "label": settings.label, "code": safe_name(settings.code).lower(),
        "body": save_body(settings.body, f"body_{key}"),
        "genesis": str(folder / f"genesis_{key}.npz"), "template": str(template) if twin else "",
        "roots": [str(root) for root in roots], "morph": f"CP77_{key}{SEND}",
    }
    config.update({"jobs": str(jobs), "scripts": script_stamp()})
    write_config(config)
    lines += [f"DAZ script: {p}" for p in write_send_scripts(key, config["bodies"][key], jobs, roots)]
    lines.append(f"Prepared bodies: {', '.join(config['bodies'])}")
    return lines


def write_send_scripts(key, body, jobs, roots):
    """Write the CP77 scripts of one body to each DAZ library: Send, Send (auto export) and Toolkit."""
    written = []
    try:
        repo = repo_name(read_config()["settings"].get("repo") or "idnayar/cp77_daz_bridge")
    except (ValueError, OSError, KeyError):
        repo = "idnayar/cp77_daz_bridge"
    launchers = {tweak: write_launcher(Path(jobs), tweak) if os.name == "nt" else "" for tweak in (True, False)}
    for mode, tweak, name in (("send", True, f"CP77 Send {key}"), ("send", False, f"CP77 Send {key} (auto export)"),
                              ("toolkit", True, f"CP77 Toolkit {key}")):
        values = {"BLENDER": Path(bpy.app.binary_path).as_posix(),
                  "ADDON": Path(__file__).resolve().as_posix(), "JOBS": Path(jobs).as_posix(),
                  "MORPH": body.get("morph", f"CP77_{key}"), "LABEL": body["label"], "TWEAK": tweak,
                  "MODE": mode, "LAUNCH_TWEAK": launchers[True], "LAUNCH_AUTO": launchers[False],
                  "VERSION": version_text(bl_info["version"]), "REPO": repo}
        text = SEND_SCRIPT
        for field, value in values.items():
            text = text.replace(f"%{field}%", json.dumps(value))
        for root in roots:
            target = Path(root) / "Scripts" / "CP77" / f"{name}.dsa"
            target.parent.mkdir(parents=True, exist_ok=True)
            helper = (target.parent / "CP77 dForce Helper.dsa").as_posix()
            target.write_text(text.replace("%HELPER%", json.dumps(helper)), encoding="utf-8")
            written.append(target)
            for old in (f" Kirim {key}", f" Kirim {key} (langsung jadi)", f"_{key}",
                        f"_{key}_Lepas", f"_{key}_Kepala", f"_{key}_Kepala_Lepas"):
                (target.parent / f"CP77{old}.dsa").unlink(missing_ok=True)  # before 4.0
    for root in roots:
        target = Path(root) / "Scripts" / "CP77" / "CP77 dForce Helper.dsa"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(DFORCE_SCRIPT, encoding="utf-8")
        written.append(target)
    return written


def script_stamp():
    return [*bl_info["version"], bpy.app.binary_path]


def refresh_scripts(force=False):
    """Rewrite the DAZ scripts after the add-on or Blender itself was updated."""
    try:
        config = read_config()
        if (config.get("scripts") == script_stamp() and not force) or not config["bodies"]:
            return
        for key, body in config["bodies"].items():
            roots = [r for r in body.get("roots", []) if Path(r).is_dir()]
            write_send_scripts(key, body, config["jobs"], roots)
        config["scripts"] = script_stamp()
        write_config(config)
    except (ValueError, OSError, KeyError) as error:
        print(f"[CP77] DAZ scripts were not updated: {error}")


def write_launcher(jobs, tweak):
    """.cmd file that opens Blender independently of DAZ Studio."""
    name = "Open in Blender.cmd" if tweak else "Auto export.cmd"
    blender, addon = (str(p).replace("%", "%%") for p in (
        Path(bpy.app.binary_path), Path(__file__).resolve()))
    start = f'start "CP77" "{blender}"' if tweak else f'start "CP77" /min "{blender}" -b'
    line = f'{start} --python "{addon}" -- --job "%~1"' + (" --tweak" if tweak else "")
    (jobs / name).write_bytes(f"@echo off\r\nchcp 65001 >nul\r\n{line}\r\n".encode("utf-8"))
    return name


# --------------------------------------------------------------- sent clothing

MAP_LABELS = (  # DAZ material property -> channel; earlier entries win
    ("BaseColor", ("diffuse color", "base color")), ("Normal", ("normal map",)),
    ("Roughness", ("glossy roughness", "lobe 1 roughness", "diffuse roughness")),
    ("Metalness", ("metallic weight", "metallicity")),
    ("Opacity", ("cutout opacity", "opacity strength")),
    ("Bump", ("base bump", "bump strength", "displacement strength")),
)


def decode(value):
    return unquote(value)


def sunk(co, surface):
    """Average depth of the vertices below a surface, in metres."""
    return float(np.clip(-surface.signed(co)[0], 0, None).mean())


def build_item(item, fix, body=None, shapes=None, method="BLENDER"):
    """Blender object from one garment sent by DAZ, facing -Y."""
    label = decode(item["label"])
    mesh = bpy.data.meshes.new(label)
    co = daz_to_blender(np.array(item["vertices"], dtype=float).reshape(-1, 3))
    faces, corners, slots = [], [], []
    for face in item["faces"]:
        size = (len(face) - 1) // 2
        corner = face[1:1 + size]
        if len(set(corner)) < size:
            continue
        slots.append(face[0])
        faces.append(corner)
        corners += face[1 + size:]
    if not faces:
        raise ValueError(f"{label}: has no surface.")
    co = fix(co)
    base = np.array(item.get("base") or item["vertices"], dtype=float).reshape(-1, 3)
    if item.get("dforce"):
        mesh["cp77_dforce"] = True
    if item.get("dforce") and shapes:
        # A simulation made on plain Genesis (V's morph off) hangs on the smaller body: move the
        # drape onto V's body, as Auto fit does for other clothing. Made on V's body: kept as it is.
        tris = np.array([(f[0], f[k], f[k + 1]) for f in faces for k in range(1, len(f) - 1)])
        plain, ready = (sunk(co, Surface(shape, shapes[2])) for shape in shapes[:2])
        far = [np.clip(np.abs(Surface(shape, shapes[2]).signed(co)[0]), 0, 0.05).mean() for shape in shapes[:2]]
        if 3 * plain + far[0] < 3 * ready + far[1]:
            co = refit(co, tris, *shapes)
            mesh["cp77_fit"] = ("dForce shape made on plain Genesis, moved onto V's body in Blender "
                                "(simulate with V's shape on for the closest result)")
        else:
            mesh["cp77_fit"] = "shape of the dForce simulation in DAZ Studio, kept as it is"
    elif method == "DIRECT":
        mesh["cp77_fit"] = "kept exactly as it was in DAZ Studio"
    elif item.get("dforce"):
        mesh["cp77_fit"] = "shape of the dForce simulation in DAZ Studio, kept as it is"
    elif shapes or item.get("base"):
        tris = np.array([(f[0], f[k], f[k + 1]) for f in faces for k in range(1, len(f) - 1)])
        base = daz_to_blender(base)
        if shapes:
            rest = base if method == "BLENDER" else co
            plain, ready = (sunk(rest, Surface(shape, shapes[2])) for shape in shapes[:2])
            # DAZ Studio does not always update clothing while a script runs, so look at
            # where the clothing really is instead of trusting that it followed the morph.
            far = [np.clip(np.abs(Surface(shape, shapes[2]).signed(rest)[0]), 0, 0.05).mean()
                   for shape in shapes[:2]]
            if 3 * plain + far[0] < 3 * ready + far[1]:
                co = refit(rest, tris, *shapes)
                mesh["cp77_fit"] = "fitted from Genesis to V's body in Blender"
            else:
                co = rest
                mesh["cp77_fit"] = "already had the shape of V's body"
            if min(plain, ready) > 0.006:
                mesh["cp77_fit"] += (
                    f". Warning: it was {min(plain, ready) * 1000:.0f} mm inside Genesis. Set "
                    "the CP77 sliders to 0 in DAZ Studio, check the clothing and send it again")
        else:
            co, _changed = calm(base, co, tris, body)
            if body and (body.signed(co)[0] < -0.01).mean() > 0.1:
                raise ValueError(f"{label} was not updated by DAZ Studio and does not fit V's "
                                 "body. Send it again with the newest script.")
            mesh["cp77_fit"] = "shape made by DAZ Studio"
    origin = daz_to_blender(np.array(item.get("base") or item["vertices"], dtype=float).reshape(-1, 3))
    if not item.get("dforce") and len(origin) == len(co):
        # Carved pieces, chains and cords keep the shape they have on plain Genesis: DAZ Studio and
        # the refit move every vertex on its own, which stretches them where the body changes most.
        every = np.array([(f[0], f[k], f[k + 1]) for f in faces for k in range(1, len(f) - 1)])
        pieces = SmallParts(origin, every)
        co = pieces.keep(co)
        if pieces.hard and pieces.solid:
            mesh["cp77_fit"] = (mesh.get("cp77_fit", "") + ". Hard pieces kept the shape they have on "
                                "plain Genesis: the morph in DAZ Studio stretches them").lstrip(". ")
    mesh.from_pydata(co.tolist(), [], faces)
    uvs = np.array(item["uvs"], dtype=np.float32).reshape(-1, 2)
    layer = mesh.uv_layers.new(name="UVMap")
    if len(uvs):
        layer.uv.foreach_set("vector", uvs[np.clip(corners, 0, len(uvs) - 1)].ravel())
    for entry in item["materials"]:
        material = bpy.data.materials.new(decode(entry["name"]))
        maps = {decode(k).lower(): decode(v) for k, v in entry["maps"].items()}
        chosen = {}
        for channel, words in MAP_LABELS:
            match = next((v for word in words for k, v in maps.items() if word in k), None)
            if match:
                chosen[channel] = match
        show_textures(material, chosen, [c / 255 for c in entry.get("color", ())])
        if entry.get("color"):
            set_tint(material, [linear(c / 255) for c in entry["color"]])
        set_opacity(material, float(entry.get("opacity", 1)))
        material["cp77_name"] = decode(entry["name"])  # without Blender's .001 suffix
        mesh.materials.append(material)
    if mesh.materials:
        mesh.polygons.foreach_set("material_index", np.clip(slots, 0, len(mesh.materials) - 1))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    mesh.update()
    obj = bpy.data.objects.new(label, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def plain_genesis(name, roots):
    """Genesis without morphs, from the DAZ library."""
    for root in dict.fromkeys([*map(str, roots), *map(str, daz_libraries())]):
        for inside, _label in FIGURES:
            path = Path(root) / "data" / "DAZ 3D" / inside
            if path.stem == name and path.is_file():
                return Genesis(path).co
    return None


def same_genesis(actual, options):
    """Find the prepared Genesis in a figure that was sent with extra or other vertices.

    An add-on grafted to the skin or a High Resolution figure has more vertices. The
    original ones usually come first. Returns (name, index of each original vertex, sorted).
    """
    best, distance = None, 0.15
    for name, shape in options.items():
        if len(actual) >= len(shape):
            off = np.linalg.norm(shape - actual[:len(shape)], axis=1)
            if np.percentile(off, 95) < distance:
                best, distance = (name, np.arange(len(shape)), True), np.percentile(off, 95)
    if best:
        return best
    distance = 0.02
    for name, shape in options.items():  # another vertex order: take the nearest ones
        if len(actual) >= len(shape):
            tree = KDTree(len(actual))
            for number, point in enumerate(actual):
                tree.insert(point, number)
            tree.balance()
            found = [tree.find(point) for point in shape]
            off = np.percentile([f[2] for f in found], 95)
            if off < distance:
                best, distance = (name, np.array([f[1] for f in found]), False), off
    return best


def shape_correction(figure, shapes, method="DAZ", roots=()):
    """Compare the Genesis that was sent with the V shape it should have.

    Small differences (a character morph is still on) are corrected on the garment too.
    """
    actual = daz_to_blender(np.array(figure["vertices"], dtype=float).reshape(-1, 3))
    with np.load(shapes, allow_pickle=False) as data:
        known = {k: data[k].astype(float) for k in data.files if not k.endswith("_tris")}
        corners = {k: data[k + "_tris"].astype(np.int64) for k in known}
    options = [k for k in known if len(known[k]) == len(actual)]
    sent, note, index, ordered = len(actual), None, None, True
    if options:
        best = min(options, key=lambda k: np.linalg.norm(known[k] - actual, axis=1).mean())
    else:
        found = same_genesis(actual, known)
        if not found:
            expected = " or ".join(f"{k} ({len(known[k])} vertices)" for k in known)
            raise ValueError(
                f"'{decode(figure.get('label', 'Genesis'))}' was sent with {sent} vertices, but "
                f"Setup was done for {expected}, and its shape is different too. Use that "
                "figure in its zero pose, or create the morph for this figure in Setup.")
        best, index, ordered = found
        actual = actual[index]
        note = (f"Genesis was sent with {sent} vertices instead of {len(known[best])}, because of "
                "a grafted add-on or High Resolution; ")
    wanted, tris = known[best], corners[best]
    shapes = base = None
    if figure.get("base"):
        base = daz_to_blender(np.array(figure["base"], dtype=float).reshape(-1, 3))
        if index is not None:
            base = base[index] if len(base) == sent else None
    if base is None:  # sent with an older script
        base = plain_genesis(best, roots)
    if base is not None and len(base) == len(wanted):
        shapes = (base, wanted, tris)
    if not ordered:
        return (lambda co: co), note + "the shape matches, so the clothing was not changed.", shapes
    note = note and note + "only the original ones were used."
    off = wanted - actual
    size = np.linalg.norm(off, axis=1)
    far = float(np.percentile(size, 95))
    if far > 0.08 and not (shapes and method == "BLENDER"):
        raise ValueError(f"Genesis is off by {far * 100:.0f} cm from V's body. Remove poses "
                         "and character morphs (Zero Figure), then send again.")
    if far < 0.0005:
        return (lambda co: co), note, shapes
    surface = Surface(actual, tris)
    off = off[weld(actual)[0]]

    def fix(co):
        _hit, corner, bary, _normal = surface.closest(co)
        return co + (off[corner] * bary[:, :, None]).sum(1)

    other = (f"Genesis uses other morphs (up to {far * 1000:.0f} mm off); "
             "the clothing was corrected for that.")
    return fix, f"{note} {other}" if note else other, shapes


def import_mesh(config, template, glb):
    """Put the .glb into a copy of the template .mesh with WolvenKit.CLI."""
    cli, _problem = wolvenkit_cli(config["settings"].get("cli", ""))
    if not cli or not template or not Path(template).is_file():
        return None
    mesh = glb.with_suffix(".mesh")
    shutil.copy2(template, mesh)
    before = mesh.read_bytes()
    failed, said = run_cli(cli, "import", glb, "-o", glb.parent, "--keep")
    if failed or mesh.read_bytes() == before:
        mesh.unlink()
        return f"  .mesh was not created automatically: {said}"
    return f"  {mesh.name}"


@phase("WolvenKit")
def run_cli(cli, *arguments, **settings):
    """Run WolvenKit.CLI. Returns (failed, last message)."""
    run = subprocess.run(
        [str(cli), *map(str, arguments)], capture_output=True, text=True, errors="replace",
        check=False, env={**os.environ, **settings},
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    said = [line.strip() for line in (run.stdout + run.stderr).splitlines() if line.strip()]
    wrong = [line for line in said if "error" in line.lower() or "failed" in line.lower()]
    return run.returncode != 0, (wrong or said[-1:] or ["no message"])[0][:200]


# ------------------------------------------------------------ WolvenKit project

SHADER = "engine\\materials\\metal_base.remt"
MOD_TEXTURES = {  # channel -> (file suffix, texture group, raw format, compression, sRGB)
    "BaseColor": ("d", "TEXG_Generic_Color", "TRF_TrueColor", "TCM_QualityColor", "true"),
    "Normal": ("n", "TEXG_Generic_Normal", "TRF_TrueColor", "TCM_Normalmap", "false"),
    "Roughness": ("r", "TEXG_Generic_Grayscale", "TRF_Grayscale", "TCM_QualityR", "false"),
    "Metalness": ("m", "TEXG_Generic_Grayscale", "TRF_Grayscale", "TCM_QualityR", "false"),
}
DECAL_CHANNELS = {"DiffuseTexture": "BaseColor", "NormalTexture": "Normal",
                  "RoughnessTexture": "Roughness", "MetalnessTexture": "Metalness",
                  "MaskTexture": "Roughness"}  # glass: Roughness and Normal keep their names


def projects_folder(config):
    return Path(config["settings"].get("projects") or output_folder(config) / "WolvenKit projects")


def mod_names(saved):
    """(prefix for files, mod name without prefix, name of the project and the .archive)"""
    name, prefix = saved.get("mod_name", "").strip(), saved.get("prefix", PREFIX)
    tag = safe_name(prefix) if re.search("[A-Za-z0-9]", prefix) else ""
    plain = safe_name(name)
    if tag and plain.lower().startswith(f"{tag}_".lower()):  # typed by hand
        plain = plain[len(tag) + 1:]
    return tag, plain, f"{tag}_{plain}" if tag else plain


def with_prefix(saved, text):
    """Text shown in the game, such as 'ryb VP Red dress'."""
    prefix = saved.get("prefix", PREFIX).strip()
    if not prefix or safe_name(text).lower().startswith(safe_name(prefix).lower()):
        return text
    return f"{prefix} {text}"


def project_root(config):
    folder, name = projects_folder(config), config["settings"].get("mod_name", "").strip()
    full = mod_names(config["settings"])[2]
    # Projects from before the prefix, or made in WolvenKit itself, keep their folder.
    known = [full, safe_name(name)] + ([name] if not re.search(r'[\\/:*?"<>|]', name) else [])
    return folder / next((n for n in known if n and any((folder / n).glob("*.cpmodproj"))), full)


def name_project_file(root, full):
    """WolvenKit names the .archive after this file, so an older project gets the new name."""
    files = list(root.glob("*.cpmodproj"))
    if len(files) != 1 or files[0].stem == full or not (root / "blender" / "made.json").is_file():
        return
    text = files[0].read_text(encoding="utf-8-sig")
    for tag in ("Name", "ModName"):
        text = re.sub(f"<{tag}>.*?</{tag}>", f"<{tag}>{full}</{tag}>", text, count=1)
    files[0].write_text(text, encoding="utf-8")
    files[0].rename(root / f"{full}.cpmodproj")


def open_project(config):
    """Create the project folders, or add to a project that already exists."""
    saved = config["settings"]
    name, author = saved.get("mod_name", "").strip(), saved.get("author", "").strip()
    if not re.search("[A-Za-z0-9]", name):
        raise ValueError("Type a mod name first (letters and digits).")
    tag, plain, full = mod_names(saved)
    root = project_root(config)
    for part in ("archive", "raw", "resources"):
        (root / "source" / part).mkdir(parents=True, exist_ok=True)
    name_project_file(root, full)
    if not any(root.glob("*.cpmodproj")):
        tags = {"Name": full, "ModName": full, "Author": author,
                "Version": saved.get("version", "").strip() or "1.0.0"}
        body = "".join(f"  <{tag}>{escape(text)}</{tag}>\n" for tag, text in tags.items())
        (root / f"{full}.cpmodproj").write_text(
            f'<?xml version="1.0" encoding="utf-8"?>\n<CP77Mod>\n{body}</CP77Mod>\n',
            encoding="utf-8")
    legacy = [safe_name(p).lower() for p in (author, name) if re.search("[A-Za-z0-9]", p)]
    parts = [tag.lower(), plain.lower()] if tag else legacy
    cli, problem = wolvenkit_cli(saved.get("cli", ""))
    return {"root": root, "parts": parts, "tag": tag, "legacy": legacy, "saved": saved,
            "cli": cli, "problem": problem,
            "appearance": saved.get("appearance", "").strip() or "default",
            "game": game_folder(saved.get("game", "")) if cli else None,
            "items": saved.get("item_files", True), "meshes": [], "spawn": [], "written": [],
            "wanted": [], "made": {},
            "notes": [f"No .mesh and .xbm files were made: {problem}"] if problem else []}


def earlier_names(project):
    """The same project with the prefixes it had before, to find files with old names."""
    used = [{"tag": "", "parts": project["legacy"]}, *read_state(project["root"]).get("ids", ())]
    return [{**project, **ids} for number, ids in enumerate(used) if ids not in used[:number]
            and ids != {"tag": project["tag"], "parts": project["parts"]}]


def in_project(project, kind, *more):
    return project["root"].joinpath("source", kind, *project["parts"], *more)


def game_path(project, path):
    """Path as the game writes it, e.g. author\\mod\\top\\top_angel.mesh"""
    return "\\".join(path.relative_to(project["root"] / "source" / "archive").parts)


# ---------------------------------------------------------------------- colours

RECOLOR = "CP77 Recolor"
MAX_COLORS = 24


QUIET = []  # not empty: values are set by the add-on itself


@contextlib.contextmanager
def quiet():
    QUIET.append(1)
    try:
        yield
    finally:
        QUIET.pop()


def slot_of(obj):
    """A name for the place of this submesh, the same in every colour."""
    if not obj.get("cp77_slot"):
        used = {o.get("cp77_slot") for o in bpy.data.objects}
        number = 1
        while f"part {number}" in used:
            number += 1
        obj["cp77_slot"] = f"part {number}"
    return obj["cp77_slot"]


def part_of(color, slot):
    return next((part for part in color.parts if part.slot == slot), None)


def first_material(obj):
    return next(iter(obj.data.materials), None)


SURFACE = "cp77_surface"  # face attribute: which DAZ surface a face came from, after submeshes were joined


def material_look(material):
    """What a material looks like: its pictures and plain values. Same look = same submesh."""
    if material is None:
        return None
    if not material.use_nodes or not material.node_tree:
        return ("plain", tuple(round(v, 3) for v in material.diffuse_color))
    pictures, values = [], []
    for node in material.node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image:
            pictures.append(node.image.filepath_raw or node.image.name)
        for socket in node.inputs:
            if socket.is_linked or not hasattr(socket, "default_value"):
                continue
            value = socket.default_value
            try:
                value = tuple(round(float(v), 3) for v in value)
            except TypeError:
                value = round(float(value), 3) if isinstance(value, (int, float)) else str(value)
            values.append((node.bl_idname, socket.identifier, value))
    extra = tuple(sorted((k, str(material[k])) for k in material.keys() if k != "cp77_name"))
    return tuple(sorted(pictures)), tuple(sorted(values, key=str)), extra, material.blend_method


def merge_same_looks(garment):
    """Join submeshes whose material looks the same in every colour (DAZ often gives each seam its
    own surface): fewer submeshes in Blender and in the game. The DAZ surface of every face stays
    readable for 'Stays on the body'. Returns how many submeshes were joined away."""
    objects = [o for o in body_meshes(garment) if not o.name.endswith("_sheer")]
    if len(objects) < 2:
        return 0
    colors = list(getattr(garment, "cp77_colors", ()))
    names = list(json.loads(garment.get("cp77_surfaces", "[]")))

    def surface_names(obj):
        mesh = obj.data
        known = mesh.attributes.get(SURFACE)
        if known is None:
            own = first_material(obj)
            name = own.get("cp77_name", own.name) if own else obj.name
            if name not in names:
                names.append(name)
            layer = mesh.attributes.new(SURFACE, "INT", "FACE")
            layer.data.foreach_set("value", [names.index(name)] * len(mesh.polygons))

    def key(obj):
        slot = slot_of(obj)
        looks = [material_look(first_material(obj))]
        for color in colors:
            part = part_of(color, slot)
            looks.append(material_look(part.material) if part else None)
        return repr(looks), bool(obj.data.shape_keys)
    groups = {}
    for obj in objects:
        groups.setdefault(key(obj), []).append(obj)
    joined = 0
    context = bpy.context
    if context.object and context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for members in groups.values():
        if len(members) < 2:
            continue
        keep = max(members, key=lambda o: len(o.data.vertices))
        for obj in members:
            surface_names(obj)
        gone = {slot_of(o) for o in members if o is not keep}
        shown = [(o, o.hide_viewport, o.hide_get()) for o in members]
        for obj in members:
            obj.hide_viewport = False
            obj.hide_set(False)
        with context.temp_override(active_object=keep, object=keep, selected_objects=members,
                                   selected_editable_objects=members):
            bpy.ops.object.join()
        for obj, hidden, off in shown:
            if obj is keep:
                obj.hide_viewport = hidden
                obj.hide_set(off)
        mesh = keep.data
        mesh.polygons.foreach_set("material_index", [0] * len(mesh.polygons))
        while len(mesh.materials) > 1:
            mesh.materials.pop(index=len(mesh.materials) - 1)
        mesh.update()
        for color in colors:
            for index in reversed([n for n, part in enumerate(color.parts) if part.slot in gone]):
                color.parts.remove(index)
        joined += len(members) - 1
    garment["cp77_surfaces"] = json.dumps(names)
    for number, obj in enumerate(sorted(body_meshes(garment), key=lambda o: o.name)):
        obj.name = f"cp77_tmp_{number}"
    for number, obj in enumerate(sorted(body_meshes(garment), key=lambda o: o.name)):
        obj.name = f"submesh_{number:02d}_LOD_1"
    return joined


def wear(obj, material):
    if first_material(obj) != material:
        obj.data.materials.clear()
        obj.data.materials.append(material)


def add_color(garment, label, origin, materials):
    """materials = {slot: material}"""
    color = garment.cp77_colors.add()
    color.label, color.origin, color.use = label, origin, True
    for slot, material in materials.items():
        part = color.parts.add()
        part.slot, part.material = slot, material
    return color


def sync_colors(garment):
    """Put what the garment wears now in its active colour. Returns that colour.

    Materials can be replaced by hand and submeshes can be split, so look at the objects.
    """
    objects = body_meshes(garment)
    if not garment.cp77_colors:
        add_color(garment, "Original", "ORIGINAL", {slot_of(o): first_material(o) for o in objects})
        pick_color(garment, 0)
    active = garment.cp77_colors[min(garment.cp77_color, len(garment.cp77_colors) - 1)]
    seen = {}
    for obj in objects:
        slot = slot_of(obj)
        if slot in seen and seen[slot] != first_material(obj):  # a half with its own material now
            del obj["cp77_slot"]
            fresh = slot_of(obj)
            for color in garment.cp77_colors:
                old = part_of(color, slot)
                part = color.parts.add()
                part.slot, part.material = fresh, old.material if old else first_material(obj)
            slot = fresh
        seen[slot] = first_material(obj)
        for color in garment.cp77_colors:
            if not part_of(color, slot):
                part = color.parts.add()
                part.slot, part.material = slot, first_material(obj)
        if part_of(active, slot).material != first_material(obj):
            part_of(active, slot).material = first_material(obj)
    return active


def pick_color(garment, number):
    """Mark a colour as the visible one, without changing the materials."""
    with quiet():
        garment.cp77_color = number
    garment["cp77_shown"] = number


def show_color(garment, color):
    for obj in body_meshes(garment):
        part = part_of(color, slot_of(obj))
        if part:
            wear(obj, part.material)
    if not QUIET:
        preview_look(garment)


def change_color(garment, _context):
    """Another colour was clicked in the list."""
    if QUIET:
        return
    shown = garment.get("cp77_shown", 0)
    chosen = garment.cp77_color
    if shown != chosen and shown < len(garment.cp77_colors):
        pick_color(garment, shown)  # keep edits of the colour that was visible
        sync_colors(garment)
        pick_color(garment, chosen)
    if chosen < len(garment.cp77_colors):
        show_color(garment, garment.cp77_colors[chosen])
        garment["cp77_shown"] = chosen


def copy_colors(source, target):
    """After a split both halves keep all colours."""
    target.cp77_colors.clear()
    slots = {slot_of(o) for o in body_meshes(target)}
    for color in source.cp77_colors:
        made = add_color(target, color.label, color.origin,
                         {p.slot: p.material for p in color.parts if p.slot in slots})
        SYNCING["on"] = True
        try:
            made.use, made.swatch = color.use, color.swatch
            made.plain, made.sources, made.also, made.shared = color.plain, color.sources, color.also, color.shared
        finally:
            SYNCING["on"] = False
        with quiet():
            for part in made.parts:
                for name in ("recolor", "neutral", "light", "tint"):
                    setattr(part, name, getattr(part_of(color, part.slot), name))
    pick_color(target, source.cp77_color)


def color_files(colors):
    """(colour, suffix of the item ID, label) for every colour that is exported."""
    found, used = [], set()
    for color in colors:
        base = safe_name(color.plain or color.label).lower()
        suffix, number = base, 2
        if color.origin == "ORIGINAL":
            suffix = ""  # keeps the ID it had when it was the only colour
        while suffix in used:
            suffix, number = f"{base}_{number}", number + 1
        used.add(suffix)
        label = "" if color.origin == "ORIGINAL" and color.label == "Original" else color.label
        found.append((color, suffix, label.strip()))
    return found


def average_color(material, size=64):
    """Average base colour of a material in sRGB, without its see-through parts."""
    shader = principled(material) if material else None
    if not shader:
        return np.array([0.5, 0.5, 0.5])
    pixels = small_base(material, size)
    weight = np.ones(pixels.shape[:2])
    opacity = opacity_source(material)[0] if min(weight.shape) > 1 else None
    cut = small_picture(opacity, size) if opacity else None
    if cut is not None:
        rows, columns = (np.arange(n) * have // n for n, have in zip(weight.shape, cut.shape))
        weight = cut[rows][:, columns][..., 0] + 1e-3
    return (pixels[..., :3] * weight[..., None]).sum((0, 1)) / weight.sum()


def refresh_swatch(color):
    values = [average_color(part.material) for part in color.parts if part.material]
    if values:
        color.swatch = [float(linear(v)) for v in np.mean(values, axis=0)]


# ------------------------------------------------------------- colours made in Blender

def recolor_group():
    """Node group: gives coloured fabric another colour and keeps its light and dark parts."""
    group = bpy.data.node_groups.get(RECOLOR)
    if group:
        return group
    group = bpy.data.node_groups.new(RECOLOR, "ShaderNodeTree")
    for name, kind, value in (
            ("Color", "NodeSocketColor", (0.8, 0.8, 0.8, 1)), ("Tint", "NodeSocketColor", (0, 0.2, 0.8, 1)),
            ("Neutral", "NodeSocketFloat", 0), ("Light", "NodeSocketFloat", 1),
            ("Reference", "NodeSocketFloat", 0.5)):
        group.interface.new_socket(name, in_out="INPUT", socket_type=kind).default_value = value
    group.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    nodes, link = group.nodes, group.links.new
    start, end = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")

    def math(kind, *values):
        node = nodes.new("ShaderNodeMath")
        node.operation = kind
        for number, value in enumerate(values):
            if isinstance(value, (int, float)):
                node.inputs[number].default_value = value
            else:
                link(value, node.inputs[number])
        return node.outputs[0]

    split = nodes.new("ShaderNodeSeparateColor")
    split.mode = "HSV"
    link(start.outputs["Color"], split.inputs[0])
    edge = nodes.new("ShaderNodeMapRange")
    edge.interpolation_type = "SMOOTHSTEP"
    edge.inputs["From Min"].default_value, edge.inputs["From Max"].default_value = 0.15, 0.5
    link(split.outputs[1], edge.inputs["Value"])
    mask = math("MAXIMUM", edge.outputs["Result"], start.outputs["Neutral"])
    shade = math("MULTIPLY", math("DIVIDE", split.outputs[2], start.outputs["Reference"]),
                 start.outputs["Light"])
    scale = nodes.new("ShaderNodeVectorMath")
    scale.operation = "SCALE"
    link(start.outputs["Tint"], scale.inputs[0])
    link(shade, scale.inputs["Scale"])
    mix = nodes.new("ShaderNodeMix")
    mix.data_type, mix.clamp_result = "RGBA", True
    link(mask, mix.inputs["Factor"])
    colors = [s for s in mix.inputs if s.type == "RGBA"]
    link(start.outputs["Color"], colors[0])
    link(scale.outputs[0], colors[1])
    link(next(s for s in mix.outputs if s.type == "RGBA"), end.inputs[0])
    for number, node in enumerate(nodes):
        node.location = (number * 180, 0)
    return group


def set_tint(material, value):
    """DAZ multiplies the texture with the colour next to it (linear values)."""
    tree, socket = material.node_tree, principled(material).inputs["Base Color"]
    if not socket.links or min(value) >= 0.97:
        return
    mix = tree.nodes.new("ShaderNodeMix")
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    mix.inputs["Factor"].default_value = 1
    colors = [s for s in mix.inputs if s.type == "RGBA"]
    tree.links.new(socket.links[0].from_socket, colors[0])
    colors[1].default_value = (*value, 1)
    tree.links.new(next(s for s in mix.outputs if s.type == "RGBA"), socket)


def base_source(shader):
    """(socket with the texture or colour, DAZ's multiply colour or None, recolour node or None)"""
    node, socket = recolor_node(shader), shader.inputs["Base Color"]
    source = node.inputs["Color"] if node else socket
    before = source.links[0].from_node if source.links else None
    if before and before.type == "MIX" and before.data_type == "RGBA" and (
            before.blend_type == "MULTIPLY"):
        first, second = [s for s in before.inputs if s.type == "RGBA"][:2]
        factor = before.inputs["Factor"]
        if not second.links and not factor.links and factor.default_value == 1:
            return first, np.array(second.default_value[:3]), node
    return source, None, node


def multiply(pixels, factor):
    """Multiply sRGB pixels with a linear colour, as Blender and DAZ Studio do."""
    if factor is not None:
        color = np.clip(pixels[..., :3], 0, 1)
        flat = np.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)
        pixels[..., :3] = srgb(flat * factor)
    return pixels


def small_base(material, size=64):
    """The base colour of a material as a small sRGB picture."""
    shader = principled(material)
    source, factor, node = base_source(shader)
    picture = picture_behind(source)
    pixels = small_picture(picture, size, True) if picture else None
    if pixels is None:
        flat = np.array(source.default_value[:3], dtype=np.float32)[None, None]
        pixels = np.dstack([srgb(flat), np.ones((1, 1, 1))])
    pixels = multiply(pixels, factor)
    return recolor_pixels(pixels, node) if node else pixels


SMALL = {"keep": False}  # small copies of textures, only while colours are compared


def small_picture(picture, size, color=False):
    if not SMALL["keep"]:
        return read_picture(picture, size, color=color)
    key = picture[0].name, *picture[1:], size, color
    if key not in SMALL:
        SMALL[key] = read_picture(picture, size, color=color)
    return None if SMALL[key] is None else SMALL[key].copy()


def small_look(material, size=32):
    """(size, size, 4) sRGB and opacity; two colours with the same look are doubles."""
    if not material or not principled(material):
        return np.full((size, size, 4), 0.5)
    look = np.ones((size, size, 4))

    def fit(pixels):
        rows, columns = (np.arange(size) * n // size for n in pixels.shape[:2])
        return pixels[rows][:, columns]

    look[..., :3] = fit(small_base(material, size))[..., :3]
    picture, strength = opacity_source(material)
    if picture:
        pixels = small_picture(picture, size)
        if pixels is not None:
            look[..., 3] = fit(pixels)[..., 0] * strength
    elif strength is not None:
        look[..., 3] = strength
    look[..., :3] *= look[..., 3:]
    return look


def recolor_node(shader):
    links = shader.inputs["Base Color"].links
    node = links[0].from_node if links else None
    return node if node and node.type == "GROUP" and node.node_tree and (
        node.node_tree.name.startswith(RECOLOR)) else None


def recolor_pixels(pixels, node):
    """The node group as a calculation, so the texture keeps its full quality."""
    tint = np.array(node.inputs["Tint"].default_value[:3])
    neutral, light, reference = (node.inputs[n].default_value
                                 for n in ("Neutral", "Light", "Reference"))
    out = pixels.copy()
    rgb = pixels[..., :3]
    rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    high, low = rgb.max(-1), rgb.min(-1)
    part = np.clip(((high - low) / np.maximum(high, 1e-6) - 0.15) / 0.35, 0, 1)
    mask = np.maximum(part * part * (3 - 2 * part), neutral)[..., None]
    made = tint * (high / max(reference, 1e-4) * light)[..., None]
    out[..., :3] = srgb(rgb * (1 - mask) + made * mask)
    return out


def apply_recolor(part):
    """Put the tint of a colour in the nodes of its material, or take it out."""
    material = part.material
    shader = principled(material) if material else None
    if not shader:
        return
    tree, socket, node = material.node_tree, shader.inputs["Base Color"], recolor_node(shader)
    if not part.recolor:
        if node:
            source = node.inputs["Color"]
            if source.links:
                tree.links.new(source.links[0].from_socket, socket)
            else:
                socket.default_value = source.default_value
                tree.links.remove(socket.links[0])
            tree.nodes.remove(node)
        return
    if not node:
        source = socket.links[0].from_socket if socket.links else None
        picture, pixels = picture_behind(socket), None
        if picture:
            pixels = read_picture(picture, 64, color=True)
        values = (pixels[..., :3].reshape(-1, 3) if pixels is not None
                  else srgb(np.array(socket.default_value[:3]))[None])
        values = np.array([[linear(v) for v in row] for row in values])
        bright = values.max(1)
        vivid = (bright - values.min(1)) / np.maximum(bright, 1e-6) > 0.3
        chosen = bright[vivid & (bright > 0.02)] if (vivid & (bright > 0.02)).mean() > 0.05 else bright
        node = tree.nodes.new("ShaderNodeGroup")
        node.node_tree = recolor_group()
        node.location = (shader.location.x - 220, shader.location.y + 120)
        node.inputs["Reference"].default_value = max(float(np.percentile(chosen, 80)), 0.02)
        node.inputs["Color"].default_value = socket.default_value
        if source:
            tree.links.new(source, node.inputs["Color"])
        tree.links.new(node.outputs[0], socket)
    node.inputs["Tint"].default_value = (*part.tint, 1)
    node.inputs["Neutral"].default_value, node.inputs["Light"].default_value = part.neutral, part.light


def change_tint(part, _context):
    if QUIET:
        return
    apply_recolor(part)
    garment = part.id_data
    for color in getattr(garment, "cp77_colors", ()):
        if any(p.slot == part.slot and p.material == part.material for p in color.parts):
            mixed = [p for p in color.parts if p.recolor]
            if mixed:
                color.swatch = np.mean([list(p.tint) for p in mixed], axis=0).tolist()


def new_color(garment):
    """A copy of the colour that is visible, ready to be changed."""
    active = sync_colors(garment)
    names = {color.label for color in garment.cp77_colors}
    number = 1
    while f"Custom {number}" in names:
        number += 1
    label, copies = f"Custom {number}", {}
    for part in active.parts:
        if part.material and part.material.name not in copies:
            copy = part.material.copy()
            copy.name = f"{part.material.get('cp77_name', part.material.name)} {label}"
            copy["cp77_name"] = copy.name
            copies[part.material.name] = copy
    tint = [(0.02, 0.12, 0.7), (0.35, 0.02, 0.5), (0.02, 0.35, 0.12), (0.8, 0.3, 0.02)][(number - 1) % 4]
    wanted = [(p.slot, copies[p.material.name] if p.material else None) for p in active.parts]
    color = add_color(garment, label, "CUSTOM", dict(wanted))
    for part in color.parts:
        shader = principled(part.material) if part.material else None
        if shader and recolor_node(shader):  # copied from another colour made here
            node = recolor_node(shader)
            with quiet():
                part.neutral, part.light = (
                    node.inputs[n].default_value for n in ("Neutral", "Light"))
        with quiet():
            part.tint = tint
        part.recolor = True
    garment.cp77_color = len(garment.cp77_colors) - 1
    return color


# ------------------------------------------------------------ colours from the DAZ library

DUF_CHANNELS = (  # property in a .duf preset -> channel
    ("BaseColor", ("diffuse", "diffuse color", "base color")), ("Normal", ("normal map", "normal")),
    ("Roughness", ("glossy roughness", "specular lobe 1 roughness", "diffuse roughness")),
    ("Metalness", ("metallic weight", "metallicity")),
    ("Opacity", ("cutout opacity", "transparency", "opacity strength")),
)


def duf_channel(name):
    name = name.lower().strip()
    return next((channel for channel, names in DUF_CHANNELS if name in names), None)


def preset_materials(data):
    """{material: {channel: {"image": path or None, "value": ...}}} from a .duf preset."""
    images = {}
    for entry in data.get("image_library", ()):
        layers = [layer.get("url") for layer in entry.get("map", ()) if layer.get("url")]
        if entry.get("id") and layers:
            images[unquote(entry["id"])] = unquote(layers[0])
    found = {}

    def note(material, channel, kind, value):
        if channel:
            if kind == "image":  # a reference to the image library, or nothing
                value = images.get(unquote(str(value)).lstrip("#")) if value else None
            elif kind == "image_file":
                kind, value = "image", unquote(value) if value else None
            found.setdefault(material, {}).setdefault(channel, {})[kind] = value

    def channel_values(material, channel):
        name = duf_channel(str(channel.get("id", ""))) or duf_channel(str(channel.get("label", "")))
        for kind in ("image", "image_file"):
            if channel.get(kind):
                note(material, name, kind, channel[kind])
        value = channel.get("current_value", channel.get("value"))
        if value is not None:
            note(material, name, "value", value)

    scene = data.get("scene", {})
    library = {entry.get("id"): entry for entry in data.get("material_library", ())}
    for entry in scene.get("materials", ()):
        for name in entry.get("groups", ()):
            for part in (library.get(unquote(entry.get("url", "")).lstrip("#"), {}), entry):
                if "diffuse" in part:
                    channel_values(name, {"id": "diffuse", **part["diffuse"].get("channel", {})})
                for extra in part.get("extra", ()):
                    for channel in extra.get("channels", ()):
                        channel_values(name, channel.get("channel", {}))
    for entry in scene.get("animations", ()):
        match = re.search(r"#materials/(.+?):\?(.+)/(image_file|image|value)$", unquote(entry.get("url", "")))
        keys = entry.get("keys") or ()
        if match and keys and len(keys[0]) > 1:
            place = match[2].split("/channels/")[-1]
            note(match[1], duf_channel(place), match[3], keys[0][1])
    return found


def library_place(path):
    """(library folder, path inside it) of a texture, such as /Runtime/Textures/..."""
    parts = Path(path).parts
    for number in range(len(parts) - 1, 0, -1):
        if parts[number].lower() == "runtime":
            return Path(*parts[:number]), "/" + "/".join(parts[number:])
    return None, ""


def plain(text):
    return re.sub("[^a-z0-9]", "", text.lower())


PICTURE_FILE = re.compile(r'"([^"]+?\.(?:jpe?g|png|tiff?|bmp|tga|exr|hdr|webp))"', re.I)
PRESET_TYPE = re.compile(r'"asset_info"\s*:\s*\{.*?"type"\s*:\s*"([^"]*)"', re.S)


def read_preset(path):
    """[is a material preset, texture folders it uses] of a .duf file, or None."""
    try:
        data = Path(path).read_bytes()
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
        text = data.decode("utf-8-sig", "ignore")
    except (OSError, EOFError, zlib.error):
        return None
    kind = PRESET_TYPE.search(text[:6000])
    if not kind or "material" not in kind[1]:
        return [False, []]
    return [True, sorted({unquote(name).replace(chr(92), "/").rpartition("/")[0].lower()
                          for name in PICTURE_FILE.findall(text)})]


def library_files(root, words, seconds):
    """(near, far) .duf files of a DAZ library with (path, mtime, size); near = folder named like the clothing."""
    near, far, started = [], [], time.monotonic()

    def walk(folder, close):
        try:
            entries = list(os.scandir(folder))
        except OSError:
            return
        close = close or any(word in plain(Path(folder).name) for word in words)
        for entry in entries:
            if time.monotonic() - started > seconds:
                return
            try:
                if entry.is_dir(follow_symlinks=False):
                    walk(entry.path, close)
                elif entry.name.lower().endswith(".duf"):
                    info = entry.stat()  # free on Windows: it comes with the folder listing
                    (near if close else far).append((Path(entry.path), info.st_mtime, info.st_size))
            except OSError:
                continue

    for top in sorted(root.iterdir()):
        if top.is_dir() and top.name.lower() not in {"data", "runtime"}:
            walk(top, False)
    return near, far, time.monotonic() - started <= seconds


@phase("DAZ library")
def find_presets(root, folders, seconds=40):
    """Material presets in a DAZ library that use textures from these folders.

    What every .duf holds is kept in an index next to the settings, so only new or changed files
    are read again on the next send.
    """
    wanted = {unquote(folder).lower().rstrip("/") for folder in folders}
    words = {plain(part) for folder in folders for part in folder.split("/")[3:] if len(plain(part)) > 3}
    store = config_folder() / "preset_index" / f"{hashlib.md5(str(root).lower().encode()).hexdigest()[:12]}.json"
    try:
        index = json.loads(store.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        index = {}
    started = time.monotonic()
    near, far, complete = library_files(root, words, seconds)
    fresh, todo = {}, []
    for path, mtime, size in near + far:
        key = str(path)
        entry = index.get(key)
        if entry and entry[0] == mtime and entry[1] == size:
            fresh[key] = entry
        else:
            todo.append((path, mtime, size))
    if todo:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = [(item, pool.submit(read_preset, item[0])) for item in todo]
            for (path, mtime, size), job in jobs:
                remaining = seconds - (time.monotonic() - started)
                try:
                    got = job.result(timeout=max(remaining, 0.01))
                except Exception:  # too slow or unreadable: tried again next time
                    job.cancel()
                    complete = False
                    continue
                if got is not None:
                    fresh[str(path)] = [mtime, size] + got
    if fresh != index:
        if complete:
            index = fresh
        else:
            index.update(fresh)
        try:
            store.parent.mkdir(parents=True, exist_ok=True)
            temporary = store.with_suffix(".tmp")
            temporary.write_text(json.dumps(index, separators=(",", ":")), encoding="utf-8")
            temporary.replace(store)
        except OSError as error:
            print(f"[CP77] could not save the preset index: {error}")

    def uses(entry):
        return entry[2] and any(want in place + "/" for want in wanted for place in entry[3])

    found = []
    for group in (near, far):
        for path, _mtime, _size in group:
            entry = fresh.get(str(path))
            if not entry or not uses(entry):
                continue
            try:
                data = path.read_bytes()
                if data[:2] == b"\x1f\x8b":
                    data = gzip.decompress(data)
                content = json.loads(data.decode("utf-8-sig", "ignore"))
            except (OSError, ValueError, EOFError, zlib.error):
                continue
            found.append((path, preset_materials(content)))
        if found:
            break
    return sorted(found, key=lambda entry: entry[0].name.lower())


def color_labels(names, title):
    """Short names: 'AH BLO Dress 02 Black' and 'AH BLO Dress 03 Blue' -> Black, Blue."""
    words = [re.findall(r"[A-Za-z]+|\d+", re.sub("([a-z])([A-Z])", r"\1 \2", name)) for name in names]
    common = set.intersection(*({w.lower() for w in row} for row in words)) if len(words) > 1 else set()
    skip = common | {w.lower() for w in re.findall("[A-Za-z]+", title)} | {
        "iray", "material", "materials", "mat", "mats", "preset", "all", "color", "colour", "base"}
    labels = []
    for name, row in zip(names, words):
        left = [w for w in row if w.lower() not in skip]
        letters = [w for w in left if not w.isdigit()]
        label = " ".join(letters or left) or name
        while label in labels:
            label = f"{label} 2" if not re.search(r" \d+$", label) else re.sub(
                r"\d+$", lambda m: str(int(m[0]) + 1), label)
        labels.append(label[:1].upper() + label[1:])
    return labels


def sibling_looks(current):
    """Colours from file names only: '... 01 Red_Base_color.jpg' next to '... 02 Black_...'."""
    looks = {}
    for material, maps in current.items():
        base = Path(maps.get("BaseColor", ""))
        if not base.is_file():
            continue
        tokens = re.split(r"([ _.-]+)", base.stem)
        for path in sorted(base.parent.iterdir()):
            other = re.split(r"([ _.-]+)", path.stem)
            if path.suffix.lower() != base.suffix.lower() or len(other) != len(tokens) or path == base:
                continue
            differ = [n for n in range(0, len(tokens), 2) if tokens[n].lower() != other[n].lower()]
            if not differ or differ[-1] - differ[0] > 4 or not any(
                    other[n].isalpha() and len(other[n]) > 2 for n in differ) or 0 in differ:
                continue
            swap = {tokens[n]: other[n] for n in differ}
            if any(duf_word in "".join(swap.values()).lower() for duf_word in (
                    "rough", "metal", "normal", "opac", "height", "spec", "gloss", "bump", "color")):
                continue
            made = {}
            for channel, old in maps.items():
                old = Path(old)
                stem = "".join(swap.get(t, t) for t in re.split(r"([ _.-]+)", old.stem))
                new = old.with_name(stem + old.suffix)
                made[channel] = {"image": str(new if new.is_file() else old)}
            looks.setdefault(" ".join(other[n] for n in differ), {})[material] = made
    return list(looks.items())


def current_maps(garment):
    """{DAZ material: {channel: file}} and {DAZ material: slots} of the original colour."""
    color = next((c for c in garment.cp77_colors if c.origin == "ORIGINAL"), garment.cp77_colors[0])
    maps, slots = {}, {}
    for part in color.parts:
        if not part.material:
            continue
        name = part.material.get("cp77_name", re.sub(r"\.\d+$", "", part.material.name))
        slots.setdefault(name, []).append(part)
        maps[name] = {
            channel: bpy.path.abspath(image.filepath, library=image.library)
            for channel, (image, _part, _flip) in material_textures(part.material).items()
            if image.filepath}
        shader = principled(part.material)
        picture = picture_behind(base_source(shader)[0]) if shader else None
        if picture and picture[0].filepath:
            maps[name]["BaseColor"] = bpy.path.abspath(
                picture[0].filepath, library=picture[0].library)
    return maps, slots


# Words that do not tell which product a garment belongs to.
SET_NOISE = {"genesis", "female", "male", "base", "the", "and", "for", "with", "outfit", "set",
             "top", "bottom", "pants", "shirt", "skirt", "dress", "shoes", "boots", "panty", "panties",
             "bra", "thong", "necklace", "garter", "gloves", "jacket", "socks", "stockings", "hat"}


def color_key(label, preset, title):
    """What makes colours of two garments the same: their words and their number."""
    label_words = frozenset(w.lower() for w in re.findall("[A-Za-z]+", label) if not re.fullmatch(
        r"\d+", w))
    skip = set(re.findall(r"\d+", title))
    numbers = frozenset(n.lstrip("0") or "0" for n in re.findall(r"\d+", preset or "") if n not in skip)
    return label_words, numbers


def same_color(a, b):
    (words_a, numbers_a), (words_b, numbers_b) = a, b
    if numbers_a and numbers_b:
        return bool(numbers_a & numbers_b) and (not words_a or not words_b or words_a == words_b)
    return bool(words_a) and words_a == words_b


def garment_sets(garments):
    """Garments of one product: their names share a word that is not a kind of clothing."""
    def words(garment):  # the DAZ names: the item names in the game share the mod's own word
        daz = f"{garment.get('cp77_daz_label', '')} {garment.get('cp77_item', '')}".strip()
        text = re.sub("([a-z])([A-Z])", r"\1 \2", daz or garment.cp77_title)
        return {w.lower() for w in re.findall("[A-Za-z]{2,}", text)} - SET_NOISE
    sets = []
    for garment in garments:
        own = words(garment)
        joined = [group for group in sets if group["words"] & own]
        group = {"words": set(own), "members": [garment]}
        for other in joined:
            group["words"] |= other["words"]
            group["members"] += other["members"]
            sets.remove(other)
        sets.append(group)
    return [group["members"] for group in sets if len(group["members"]) > 1]


def match_sets(plan):
    """Leave out colours that not every garment of a set has. plan: {garment: [(label, look)]}."""
    lines = []
    for members in garment_sets(list(plan)):
        keys = {g: [color_key(label, look[0], g.cp77_title) for label, look in plan[g]] for g in members}
        coloured = [g for g in members if keys[g]]
        if len(coloured) < 2:
            continue
        for garment in coloured:
            kept, dropped = [], []
            for (label, look), key in zip(plan[garment], keys[garment]):
                if all(any(same_color(key, other) for other in keys[g]) for g in coloured if g != garment):
                    kept.append((label, look))
                else:
                    dropped.append(label)
            plan[garment] = kept
            if dropped:
                lines.append(f"  {garment.get('cp77_item', garment.name)}: left out {', '.join(dropped)} "
                             "(not in every part of the set)")
    return lines


def add_daz_colors(garments, extra_roots=(), match=True, fancy=True):
    """Find the other colours of these garments in the DAZ library. Returns report lines."""
    OUTFIT_PRESETS.clear()
    info = {}
    for garment in garments:
        sync_colors(garment)
        info[garment] = current_maps(garment)
    libraries = {}
    for maps, _slots in info.values():
        for files in maps.values():
            if files.get("BaseColor"):
                root, inside = library_place(files["BaseColor"])
                if root and root.is_dir():
                    libraries.setdefault(root, set()).add(inside.rpartition("/")[0])
    presets = [entry + (root,) for root, folders in libraries.items()
               for entry in find_presets(root, folders)]

    def locate(path, root):
        for place in (root, *map(Path, extra_roots)):
            full = Path(path) if re.match("[A-Za-z]:", path) else place / path.lstrip("/")
            if full.is_file():
                return str(full)
        return None

    def closeness(garment, changes):
        """How much the new textures look like those this garment has now."""
        best = 0
        for name, channels in changes.items():
            old = info[garment][0].get(name, {}).get("BaseColor")
            new = channels.get("BaseColor", {}).get("image")
            if old and new:
                best = max(best, difflib.SequenceMatcher(
                    None, Path(old).stem.lower(), Path(new).stem.lower()).ratio())
        return best

    def words(text):
        return {w.lower() for w in re.findall("[A-Za-z]{3,}", re.sub("([a-z])([A-Z])", r"\1 \2", text))}

    called = {g: words(f"{g.cp77_title} {g.get('cp77_item', '')}") for g in garments}
    shared = set.intersection(*called.values()) if len(called) > 1 else set()

    def score(garment, path, materials):
        """(how well a preset belongs to this garment, part of the garment, part of the preset)"""
        own, names = set(info[garment][1]), {n for n, c in materials.items() if "BaseColor" in c}
        hit = len(own & names)
        if not hit:
            return 0, 0, 0
        place = words(" ".join(path.parts[-4:]))
        named = len((called[garment] - shared) & place) > 0
        return (hit / len(own) + hit / len(names) + named + closeness(garment, materials) / 2,
                hit / len(own), hit / len(names))

    chosen = {garment: [] for garment in garments}
    for path, materials, root in presets:
        marks = {garment: score(garment, path, materials) for garment in garments}
        best = max(mark[0] for mark in marks.values())
        # A preset for the whole outfit has materials of several garments.
        outfit = not any(mark[2] == 1 for mark in marks.values())
        if outfit and sum(1 for mark in marks.values() if mark[1]) > 1:
            OUTFIT_PRESETS.add(str(path))
        for garment, (mark, own, _names) in marks.items():
            if own and (mark >= best - 0.02 or (outfit and own > 0.6)):
                chosen[garment].append((mark, own, path, materials, root))

    lines, plan = [], {}
    SMALL["keep"] = True
    for garment in garments:
        maps, slots = info[garment]
        found = chosen[garment]
        if any(own == 1 for _mark, own, *_rest in found):  # leave out presets for other products
            top = max(mark for mark, *_rest in found)
            found = [row for row in found if row[0] > top - 0.8]
        looks = [(path.stem, {n: c for n, c in materials.items() if n in slots and "BaseColor" in c},
                  root, path) for _mark, _own, path, materials, root in found]
        if not looks:
            looks = [(name, changes, None, None) for name, changes in sibling_looks(maps)]
        labels = color_labels([look[0] for look in looks], garment.cp77_title) if looks else []
        plan[garment] = list(zip(labels, looks))
    for garment in garments:
        maps, slots = info[garment]
        lines += place_colors(garment, maps, slots, plan[garment], locate)
    lines += pair_colors(garments, match)
    if fancy:
        name_colors(garments)
    return lines


def plain_path(path):
    return os.path.normcase(str(path or "")).replace(chr(92), "/").lower()


def natural(label):
    return [(0, int(part)) if part.isdigit() else (1, part) for part in
            re.findall(r"\d+|\D+", label.lower())]


def place_colors(garment, maps, slots, looks, locate):
    """Add the colours that were found, without doubles. Returns report lines."""
    colors = garment.cp77_colors
    shown = colors[min(garment.cp77_color, len(colors) - 1)].label
    ticks = {(color.plain or color.label): color.use for color in colors}
    if looks:  # searched again: start over, but keep colours that somebody made or changed
        for number in reversed(range(len(colors))):
            if colors[number].origin == "DAZ" and not any(p.recolor for p in colors[number].parts):
                colors.remove(number)
    for color in colors:
        color.also = ""
    known = {name.lower() for color in colors for name in (color.label, color.plain) if name}
    seen = [(color.label, {part.slot: small_look(part.material) for part in color.parts})
            for color in colors]
    notes, untinted = [], []
    for label, (_name, changes, root, path) in looks:
        if len(colors) > MAX_COLORS:
            break
        materials, fresh, same = {}, [], bool(maps)
        for name, files in maps.items():
            new, value, source = dict(files), None, slots[name][0].material
            for channel, entry in changes.get(name, {}).items():
                if "image" in entry:
                    full = locate(entry["image"], root) if entry["image"] and root else entry["image"]
                    if full:
                        new[channel] = full
                    elif not entry["image"]:
                        new.pop(channel, None)
                if channel == "Opacity" and isinstance(entry.get("value"), (int, float)):
                    new["Strength"] = float(entry["value"])
                if channel == "BaseColor" and isinstance(entry.get("value"), list):
                    value = [float(v) for v in entry["value"][:3]]
            same &= plain_path(new.get("BaseColor")) == plain_path(files.get("BaseColor"))
            if name in changes:
                if not value and principled(source):  # not in the preset: it stays as it was
                    factor = base_source(principled(source))[1]
                    value = None if factor is None else list(map(float, factor))
                source = preset_material(source, f"{name} {label}", new, value)
                fresh.append(source)
            for part in slots[name]:
                materials[part.slot] = source
        look = {slot: small_look(material) for slot, material in materials.items()}
        double = next((old for old, pictures in seen if pictures.keys() == look.keys() and all(
            np.abs(pictures[slot] - look[slot]).mean() < 0.012 for slot in look)), None)
        if double or label.lower() in known:
            for material in fresh:
                bpy.data.materials.remove(material)
            twin = next((color for color in colors if color.label == double), None)
            if twin and label.lower() not in known:
                if twin.label == "Original":
                    seen = [(label if old == "Original" else old, p) for old, p in seen]
                    shown = label if shown == "Original" else shown
                    twin.label = label
                    ticks[label] = ticks.get("Original", True)
                else:
                    twin.also = f"{twin.also}|{label}".strip("|")
                    notes.append(f"    {label} looks the same as {twin.label}")
                if path:
                    twin.sources = f"{twin.sources}|{path}".strip("|")
                known.add(label.lower())
            continue
        color = add_color(garment, label, "DAZ", materials)
        color.use = ticks.get(label, True)
        color.plain = label
        color.sources = str(path or "")
        refresh_swatch(color)
        seen.append((label, look))
        if same and any(files.get("BaseColor") for files in maps.values()):
            untinted.append(label)
        known.add(label.lower())
        if path and f"    from {'/'.join(path.parts[-3:-1])}" not in notes:
            notes.append(f"    from {'/'.join(path.parts[-3:-1])}")
    original = next((color for color in colors if color.origin == "ORIGINAL"), None)
    if original and original.label == "Original" and len(untinted) == 1:
        # Sent by an older version, which left out the colour that DAZ puts over the texture.
        color = next(color for color in colors if color.label == untinted[0])
        wanted = [(part.slot, part.material) for part in color.parts]
        colors.remove(next(n for n, c in enumerate(colors) if c.label == untinted[0]))
        original = next(color for color in colors if color.origin == "ORIGINAL")
        for slot, material in wanted:
            part = part_of(original, slot)
            if part:
                part.material = material
        original.label = untinted[0]
        shown = untinted[0] if shown == "Original" else shown
    if original:
        refresh_swatch(original)
    order = sorted(range(len(colors)), key=lambda n: (colors[n].origin != "ORIGINAL",
                                                      natural(colors[n].label)))
    for place, label in enumerate([colors[n].label for n in order]):
        colors.move(next(n for n, color in enumerate(colors) if color.label == label), place)
    number = next((n for n, color in enumerate(colors) if color.label == shown), 0)
    show_color(garment, colors[number])
    pick_color(garment, number)
    others = [color.label for color in colors if color.origin == "DAZ"]
    return [f"  {garment.get('cp77_item', garment.name)}: " + (
        f"{len(others) + 1} colours, also {', '.join(others)}" if others else "no other colours found"),
        *notes]


# ------------------------------------------------------------- colour pairs and catchy names
OUTFIT_PRESETS = set()  # presets that dress several garments at once: the maker's own pairs

# Words in DAZ names -> colour family. Two-word names first.
COLOR_PHRASES = {
    "baby blue": "babyblue", "light blue": "babyblue", "sky blue": "babyblue", "powder blue": "babyblue",
    "pale blue": "babyblue", "ice blue": "cyan", "deep blue": "navy", "dark blue": "navy", "navy blue": "navy",
    "royal blue": "blue", "dark red": "wine", "deep red": "wine", "blood red": "red", "hot pink": "magenta",
    "light pink": "pink", "pale pink": "pink", "dusty pink": "pink", "dark green": "forest",
    "deep green": "forest", "light green": "mint", "lime green": "lime", "neon green": "lime",
    "dark purple": "purple", "deep purple": "purple", "light purple": "lavender", "dark grey": "grey",
    "dark gray": "grey", "light grey": "silver", "light gray": "silver", "off white": "cream",
    "rose gold": "coral", "dark brown": "brown", "light brown": "nude",
}
COLOR_WORDS = {
    "black": "black", "noir": "black", "onyx": "black", "white": "white", "snow": "white",
    "ivory": "cream", "cream": "cream", "offwhite": "cream", "grey": "grey", "gray": "grey",
    "charcoal": "grey", "silver": "silver", "red": "red", "scarlet": "red", "crimson": "red", "ruby": "red",
    "cherry": "red", "wine": "wine", "burgundy": "wine", "maroon": "wine", "bordeaux": "wine",
    "merlot": "wine", "pink": "pink", "rose": "pink", "blush": "pink", "magenta": "magenta",
    "fuchsia": "magenta", "coral": "coral", "peach": "coral", "salmon": "coral", "orange": "orange",
    "rust": "orange", "copper": "orange", "yellow": "yellow", "lemon": "yellow", "gold": "gold",
    "golden": "gold", "mustard": "gold", "amber": "gold", "beige": "nude", "nude": "nude", "tan": "nude",
    "champagne": "nude", "sand": "nude", "brown": "brown", "chocolate": "brown", "coffee": "brown",
    "mocha": "brown", "olive": "olive", "khaki": "olive", "army": "olive", "green": "green",
    "emerald": "green", "jade": "green", "forest": "forest", "mint": "mint", "sage": "mint", "lime": "lime",
    "teal": "teal", "turquoise": "teal", "aqua": "cyan", "cyan": "cyan", "blue": "blue", "navy": "navy",
    "cobalt": "blue", "sapphire": "blue", "denim": "blue", "indigo": "navy", "purple": "purple",
    "violet": "purple", "plum": "purple", "grape": "purple", "lavender": "lavender", "lilac": "lavender",
    "mauve": "lavender", "babyblue": "babyblue",
}
# Catchy names per family; every name is used once per mod.
FANCY_COLORS = {
    "black": ["Midnight", "Onyx", "Noir", "Obsidian", "Raven", "After Dark", "Eclipse", "Night Shift"],
    "white": ["Pearl", "Snowfall", "Moonlight", "Porcelain", "Frost", "Bridal", "Cloud"],
    "cream": ["Vanilla", "Buttercream", "Oat Milk", "Soft Opal", "Eggshell", "Ivory Dream"],
    "grey": ["Smoke", "Graphite", "Ash", "Storm", "Gunmetal", "Fog"],
    "silver": ["Silver Fox", "Chrome", "Platinum", "Mercury", "Moonstone", "Steel"],
    "red": ["Cherry Bomb", "Scarlet", "Ruby", "Lipstick", "Red Alert", "Firecracker", "Hot Sauce"],
    "wine": ["Bordeaux", "Merlot", "Black Cherry", "Oxblood", "Vampire", "Sangria"],
    "pink": ["Bubblegum", "Flamingo", "Rose Quartz", "Strawberry Milk", "Candy Floss", "Blush"],
    "magenta": ["Fuchsia", "Neon Kiss", "Orchid", "Berry Rush", "Dragon Fruit", "Electric Pink"],
    "coral": ["Coral Reef", "Peach Fizz", "Grapefruit", "Sunkissed", "Apricot", "Rose Gold"],
    "orange": ["Tangerine", "Blaze", "Sunset", "Papaya", "Copper", "Wildfire"],
    "yellow": ["Lemon Drop", "Sunbeam", "Canary", "Citrus", "Hazard", "Sunflower"],
    "gold": ["Gold Rush", "Honey", "Liquid Gold", "Amber", "Brass", "Treasure"],
    "nude": ["Latte", "Caramel", "Second Skin", "Bare", "Champagne", "Skin Deep", "Sand"],
    "brown": ["Cocoa", "Mocha", "Espresso", "Chestnut", "Whiskey", "Cinnamon"],
    "olive": ["Moss", "Militia", "Fatigue", "Camo", "Safari", "Bayou"],
    "green": ["Emerald", "Jade", "Venom", "Absinthe", "Toxic", "Envy"],
    "forest": ["Pine", "Evergreen", "Bottle Green", "Jungle", "Hunter", "Wildwood"],
    "mint": ["Pistachio", "Matcha", "Sea Glass", "Spearmint", "Mojito", "Fresh Mint"],
    "lime": ["Acid", "Kiwi", "Electric Lime", "Highlighter", "Neon Zest", "Sour Apple"],
    "teal": ["Lagoon", "Peacock", "Mermaid", "Atlantis", "Tidepool", "Deep Lagoon"],
    "cyan": ["Ice", "Glacier", "Cyber Cyan", "Neon Aqua", "Arctic", "Coolant"],
    "babyblue": ["Sky", "Powder", "Cloud Nine", "Daydream", "Cotton Sky", "Bluebell"],
    "blue": ["Cobalt", "Sapphire", "Electric Blue", "Ocean", "Royal", "Riptide"],
    "navy": ["Deep Sea", "Admiral", "Abyss", "Night Sky", "Indigo", "Midnight Blue"],
    "purple": ["Amethyst", "Ultraviolet", "Plum", "Grape", "Royal Purple", "Nightshade"],
    "lavender": ["Wisteria", "Orchid Mist", "Heather", "Lilac Dream", "Fairy Dust", "Soft Lilac"],
}


PAIR_COLORS = {  # two colours in one name: "Black White" -> Tuxedo
    "black white": ["Tuxedo", "Panda", "Domino", "Checkmate", "Magpie", "Monochrome", "Zebra"],
    "black red": ["Black Widow", "Ladybug", "Blood Moon", "Vampire Kiss", "Red Queen", "Dark Cherry"],
    "black gold": ["Black Gold", "Art Deco", "Gilded Night", "Night Gala", "Golden Noir"],
    "black silver": ["Gunsmoke", "Black Ice", "Chrome Night", "Moonless"],
    "black pink": ["Punk Rose", "Black Orchid", "Dark Bloom", "Cyber Rose"],
    "black magenta": ["Neon Noir", "Night Club", "Black Fuchsia"],
    "black purple": ["Witching Hour", "Dark Violet", "Night Bloom"],
    "black lavender": ["Gothic Lilac", "Dark Wisteria"],
    "black blue": ["Deep Space", "Black Sapphire", "Midnight Ocean"],
    "black navy": ["Abyssal", "Dark Tide"],
    "babyblue black": ["Storm Sky", "Night Frost"],
    "black cyan": ["Neon Night", "Cyber Ice", "Black Light"],
    "black teal": ["Black Pearl", "Deep Lagoon"],
    "black green": ["Black Mamba", "Toxic Night", "Dark Venom"],
    "black forest": ["Black Forest", "Night Pine"],
    "black mint": ["Dark Mint", "Mint Noir"],
    "black lime": ["Acid Rain", "Radioactive"],
    "black olive": ["Tactical", "Night Ops"],
    "black yellow": ["Bumblebee", "Wasp", "Hazard Tape"],
    "black orange": ["Tiger", "Ember Night", "Jack Lantern"],
    "black coral": ["Black Coral", "Dark Peach"],
    "black grey": ["Charcoal", "Shadow", "Smoke Signal"],
    "black cream": ["Typewriter", "Tiramisu", "Ink Wash"],
    "black nude": ["Burlesque", "Boudoir", "Mocha Noir"],
    "black wine": ["Gothic Rose", "Dark Romance"],
    "black brown": ["Dark Roast", "Espresso Noir"],
    "red white": ["Candy Cane", "Peppermint", "Strawberry Cream", "Valentine"],
    "blue white": ["Sailor", "Delft", "Porcelain Blue"],
    "navy white": ["Nautical", "Marina", "Yacht Club"],
    "babyblue white": ["Baby Breath", "Sky Cotton"],
    "cyan white": ["Glacier Peak", "Arctic Frost"],
    "teal white": ["Seafoam", "Coastline"],
    "green white": ["Matcha Latte", "Mint Julep", "Fresh Cut"],
    "mint white": ["Mint Frost", "Peppermint Cream"],
    "forest white": ["Snowy Pine", "Winter Pine"],
    "lime white": ["Key Lime", "Lime Sorbet"],
    "olive white": ["Olive Branch", "Safari Linen"],
    "pink white": ["Cherry Blossom", "Sakura", "Cotton Candy"],
    "magenta white": ["Orchid Frost", "Neon Bride"],
    "white wine": ["Rose Wine", "Raspberry Swirl"],
    "coral white": ["Peach Cream", "Coral Shell"],
    "orange white": ["Creamsicle", "Orange Cream"],
    "white yellow": ["Lemon Meringue", "Daisy"],
    "gold white": ["Royal Wedding", "Champagne Toast", "Gilded Pearl"],
    "silver white": ["Snow Queen", "Ice Palace", "Frostbite"],
    "grey white": ["Overcast", "Silver Lining", "Cloud Cover"],
    "cream white": ["Vanilla Bean", "Linen"],
    "nude white": ["Bridal Lace", "Barely There"],
    "brown white": ["Cappuccino", "Latte Art"],
    "purple white": ["Lilac Frost", "Orchid Bloom"],
    "lavender white": ["Fairy Tale", "Lilac Snow"],
    "gold red": ["Imperial", "Royal Flush", "Dynasty", "Lucky Charm"],
    "pink red": ["Sweetheart", "Love Letter", "Heartbreaker"],
    "blue red": ["Thermal", "Fire Opal"],
    "navy red": ["Regatta", "Varsity"],
    "green red": ["Watermelon", "Poison Apple"],
    "orange red": ["Wildfire", "Inferno", "Lava Flow"],
    "red yellow": ["Flame", "Phoenix"],
    "purple red": ["Royal Velvet", "Berry Crush"],
    "red silver": ["Speedster", "Racing Chrome"],
    "brown red": ["Rust", "Rosewood"],
    "cream red": ["Red Velvet", "Cherry Cream"],
    "grey red": ["Smoky Rouge", "Ash Rose"],
    "nude red": ["Rouge", "Lip Gloss"],
    "gold pink": ["Pink Champagne", "Rose Gilt"],
    "pink purple": ["Berry Sorbet", "Unicorn"],
    "babyblue pink": ["Cotton Cloud", "Pastel Dream"],
    "blue pink": ["Bubble Pop", "Twilight Pop"],
    "grey pink": ["Dusty Rose", "Faded Bloom"],
    "pink silver": ["Pink Chrome", "Pearl Blush"],
    "green pink": ["Rose Garden", "Lotus"],
    "pink yellow": ["Pink Lemonade", "Tutti Frutti"],
    "orange pink": ["Sunset Sorbet", "Guava"],
    "lavender pink": ["Fairy Floss", "Sugarplum"],
    "gold silver": ["Jewel Box", "Precious Metal"],
    "blue gold": ["Starry Night", "Royal Seal"],
    "gold navy": ["Admiral Gold", "Regal Night"],
    "gold green": ["Emerald Crown", "Jungle Gold"],
    "gold purple": ["Royalty", "Empress"],
    "brown gold": ["Bronze Age", "Toffee"],
    "gold wine": ["Opulence", "Velvet Crown"],
    "cream gold": ["Champagne Cream", "Honey Butter"],
    "gold nude": ["Golden Hour", "Gilded Skin"],
    "blue green": ["Peacock Feather", "Earthrise"],
    "blue silver": ["Cobalt Chrome", "Blue Steel"],
    "blue yellow": ["Sunny Coast", "Sunflower Sky"],
    "blue orange": ["Retro Racer", "Ocean Sunset"],
    "blue purple": ["Galaxy", "Nebula"],
    "navy purple": ["Deep Nebula", "Midnight Plum"],
    "green purple": ["Aurora", "Northern Lights"],
    "cyan magenta": ["Synthwave", "Vaporwave", "Neon Dream"],
    "magenta teal": ["Electric Reef", "Neon Lagoon"],
    "orange teal": ["Tropical", "Cinematic"],
    "lime magenta": ["Rave", "Glowstick"],
    "lime purple": ["Acid Trip", "Rave Night"],
    "navy pink": ["Twilight", "Dusk"],
    "brown olive": ["Safari", "Desert Ops"],
    "nude olive": ["Khaki Drill", "Field Day"],
    "green olive": ["Camouflage", "Woodland"],
    "forest olive": ["Ranger", "Wilderness"],
    "brown cream": ["Mocha Cream", "Tiramisu Cream"],
    "brown nude": ["Caramel Latte", "Cinnamon Skin"],
    "cream nude": ["Soft Linen", "Oat Latte"],
    "cream grey": ["Pebble", "Driftwood"],
    "grey silver": ["Titanium", "Steel Storm"],
    "grey navy": ["Harbour", "Slate Sea"],
    "blue grey": ["Rainy Day", "Denim"],
    "brown orange": ["Autumn", "Pumpkin Spice"],
    "orange yellow": ["Mango", "Sunrise"],
    "green yellow": ["Lemon Lime", "Citrus Grove"],
    "lime yellow": ["Highlighter Pop", "Zest"],
    "coral teal": ["Coral Lagoon", "Reef"],
    "lavender mint": ["Pastel Garden", "Sweet Pea"],
    "babyblue lavender": ["Daydream Mist", "Lullaby"],
    "babyblue yellow": ["Easter", "Spring Sky"],
    "mint pink": ["Macaron", "Neapolitan Mint"],
    "purple yellow": ["Iris", "Pansy"],
    "silver wine": ["Garnet Steel", "Ruby Chrome"],
    "pink wine": ["Rosé", "Raspberry"],
    "navy wine": ["Oxford", "Old Money"],
    "cyan silver": ["Hologram", "Liquid Chrome"],
    "magenta silver": ["Disco", "Glam Rock"],
}
NEUTRALS = ("black", "white", "cream", "grey", "silver", "nude")


def words_family(text):
    """Colour families named in a DAZ name, in order: 'Black Green' -> ['black', 'green']."""
    text = " " + " ".join(re.findall("[a-z]+", re.sub("([a-z])([A-Z])", r"\1 \2", text).lower())) + " "
    found = []
    for phrase, family in COLOR_PHRASES.items():
        place = text.find(f" {phrase} ")
        if place >= 0:
            found.append((place, family))
            text = text.replace(f" {phrase} ", " " + "_" * len(phrase) + " ")
    for place, word in ((m.start(), m[0]) for m in re.finditer("[a-z]+", text)):
        if word in COLOR_WORDS:
            found.append((place, COLOR_WORDS[word]))
    out = []
    for _place, family in sorted(found):
        if family not in out:
            out.append(family)
    return out


def pixel_family(rgb):
    """Colour family of an sRGB colour."""
    import colorsys
    h, s, v = colorsys.rgb_to_hsv(*(float(c) for c in np.clip(rgb, 0, 1)[:3]))
    h *= 360
    if v < 0.16 or (v < 0.3 and s < 0.35):
        return "black"
    if s < 0.14:
        return "white" if v > 0.86 else "silver" if v > 0.6 else "grey"
    if s < 0.32 and v > 0.72 and 18 <= h <= 62:
        return "cream" if s < 0.18 else "nude"
    if h < 12 or h >= 345:
        return "wine" if v < 0.45 else "pink" if s < 0.45 and v > 0.7 else "red"
    if h < 22:
        return "brown" if v < 0.5 else "coral" if s < 0.65 and v > 0.7 else "orange"
    if h < 45:
        return "brown" if v < 0.55 else "nude" if s < 0.45 else "orange"
    if h < 70:
        return "olive" if v < 0.55 else "gold" if h < 55 and s > 0.5 else "yellow"
    if h < 90:
        return "olive" if v < 0.6 else "lime"
    if h < 160:
        return "forest" if v < 0.42 else "mint" if s < 0.45 and v > 0.7 else "green"
    if h < 190:
        return "teal" if v < 0.75 else "cyan"
    if h < 200:
        return "cyan"
    if h < 250:
        return "navy" if v < 0.42 else "babyblue" if s < 0.5 and v > 0.75 else "blue"
    if h < 285:
        return "lavender" if s < 0.45 and v > 0.7 else "purple"
    if h < 330:
        return "magenta" if s > 0.5 else "lavender" if h < 300 else "pink"
    return "pink" if v > 0.7 else "magenta"


def color_pixels(color):
    """Base colour pixels of a colour (sRGB), without see-through parts."""
    rows = []
    for part in color.parts:
        if not part.material or not principled(part.material):
            continue
        try:
            pixels = small_base(part.material, 24)
        except Exception:
            continue
        flat = pixels[..., :3].reshape(-1, 3)
        opacity = opacity_source(part.material)[0] if min(pixels.shape[:2]) > 1 else None
        cut = small_picture(opacity, 24) if opacity else None
        if cut is not None:
            index = (np.arange(pixels.shape[0]) * cut.shape[0] // pixels.shape[0])[:, None], \
                (np.arange(pixels.shape[1]) * cut.shape[1] // pixels.shape[1])[None, :]
            keep = cut[index[0], index[1]][..., 0].reshape(-1) > 0.3
            flat = flat[keep] if keep.any() else flat
        rows.append(flat)
    return np.concatenate(rows) if rows else np.array(srgb(np.array(color.swatch[:3])))[None]


def pixel_families(color):
    """One or two colour families seen in the textures, the larger first."""
    pixels = color_pixels(color)
    if len(pixels) < 8:
        return [pixel_family(pixels.mean(0))]
    centres = np.stack([pixels[np.argmin(pixels.sum(1))], pixels[np.argmax(pixels.sum(1))]])
    for _ in range(8):
        group = np.argmin(((pixels[:, None] - centres[None]) ** 2).sum(2), axis=1)
        centres = np.stack([pixels[group == k].mean(0) if (group == k).any() else centres[k] for k in (0, 1)])
    share = np.bincount(group, minlength=2) / len(group)
    order = np.argsort(-share)
    first, second = (pixel_family(centres[k]) for k in order)
    if share[order[1]] >= 0.25 and first != second and np.abs(centres[0] - centres[1]).sum() > 0.45:
        return [first, second]
    return [pixel_family(pixels.mean(0))]


def color_names(color):
    return [n for n in (color.plain or color.label, *color.also.split("|")) if n]


def color_link(garment, color, other, candidate):
    """How sure it is that two colours of different garments belong together (0 = not at all)."""
    if color.origin == "ORIGINAL" and candidate.origin == "ORIGINAL":
        return 3  # worn together in DAZ
    kits = {p for p in color.sources.split("|") if p in OUTFIT_PRESETS}
    if kits & {p for p in candidate.sources.split("|") if p in OUTFIT_PRESETS}:
        return 2  # one outfit preset made both
    if any(same_color(color_key(x, x, garment.cp77_title), color_key(y, y, other.cp77_title))
           for x in color_names(color) for y in color_names(candidate)):
        return 1  # same name or number
    for x in color_names(color):
        for y in color_names(candidate):
            a, b = set(words_family(x)), set(words_family(y))
            numbers_x, numbers_y = color_key(x, x, garment.cp77_title)[1], color_key(y, y, other.cp77_title)[1]
            if a and b and a != b and (a < b or b < a) and (not numbers_x or not numbers_y or numbers_x & numbers_y):
                return 0.5  # 'Green' with 'Black Green': the plain one matches the accent
    return 0


def color_groups(members):
    """[[(garment, colour index)]]: colours of a set that go together, at most one per garment.

    The surest links are joined first, so the order of the garments does not matter.
    """
    nodes = [(g, n) for g in members for n in range(len(g.cp77_colors))]
    links = []
    for i, (g, n) in enumerate(nodes):
        for h, m in nodes[i + 1:]:
            if h is not g:
                mark = color_link(g, g.cp77_colors[n], h, h.cp77_colors[m])
                if mark:
                    links.append((mark, (g, n), (h, m)))
    group = {node: [node] for node in nodes}

    def free(a, b):  # can a and b still be joined?
        return group[a] is not group[b] and not (
            {id(g) for g, _n in group[a]} & {id(g) for g, _n in group[b]})

    def join(a, b):
        joined = group[a] + group[b]
        for node in joined:
            group[node] = joined

    for mark, a, b in sorted((link for link in links if link[0] >= 1), key=lambda link: -link[0]):
        if free(a, b):
            join(a, b)
    halves = [(a, b) for mark, a, b in links if mark == 0.5 and free(a, b)]
    count = {}
    for a, b in halves:
        count[(a, id(b[0]))] = count.get((a, id(b[0])), 0) + 1
        count[(b, id(a[0]))] = count.get((b, id(a[0])), 0) + 1
    for a, b in halves:  # only when it is the one candidate on both sides
        if count[(a, id(b[0]))] == 1 and count[(b, id(a[0]))] == 1 and free(a, b):
            join(a, b)
    out, seen = [], set()
    for node in nodes:
        if id(group[node]) not in seen:
            seen.add(id(group[node]))
            out.append(group[node])
    return out


def pair_colors(garments, match=True):
    """Colours that belong together across the garments of one product.

    Sure pairs: the colours DAZ dressed together (Original), colours from one outfit preset, and
    colours with the same name or number. A colour without a partner on every garment of the set is
    left out of the mod (unticked, so it can still be ticked by hand). Returns report lines.
    """
    lines = []
    for garment in garments:
        for color in garment.cp77_colors:
            color.lonely = False
    if not match:
        return lines
    for members in garment_sets(list(garments)):
        for group in color_groups(members):
            for g, n in group:
                g.cp77_colors[n].lonely = len(group) < len(members)
            if len(group) == len(members):
                continue
            have = {g for g, _n in group}
            missing = [m.get("cp77_item", m.name) for m in members if m not in have]
            for g, n in group:
                color = g.cp77_colors[n]
                if color.use and color.origin != "ORIGINAL":
                    color.use = False
                    lines.append(f"  {g.get('cp77_item', g.name)}: left out {color.plain or color.label} "
                                 f"(no matching colour on {', '.join(missing)})")
    return lines


def name_colors(garments, turn=0):
    """Give every colour a catchy name that still tells its colour; paired colours share one name."""
    garments = [g for g in garments if len(getattr(g, "cp77_colors", ()))]
    if not garments:
        return
    sets = garment_sets(garments)
    single = [[g] for g in garments if not any(g in members for members in sets)]
    used = set()
    scene = getattr(bpy.context, "scene", None)
    line = scene.cp77_bridge.line_name if scene and hasattr(scene, "cp77_bridge") else ""
    seed = int(hashlib.md5(line.strip().lower().encode()).hexdigest()[:6], 16) + turn
    used |= {f"word:{w}" for w in re.findall("[a-z]+", line.lower())}  # no 'Midnight Bra Midnight'
    for members in sets + single:
        for group in color_groups(members):
            first = group[0][0].cp77_colors[group[0][1]]
            families = []  # the name that tells the most, such as 'Black Green' over 'Green'
            for g, n in group:
                for name in color_names(g.cp77_colors[n]):
                    found = words_family(name) if name.lower() != "original" else []
                    if len(found) > len(families):
                        families = found
            if not families:
                families = pixel_families(first)
            title = fancy_title(families[:2], used, seed)
            used.add(title.lower())
            SYNCING["on"] = True
            try:
                for g, n in group:
                    color = g.cp77_colors[n]
                    if not color.plain:
                        color.plain = color.label
                    color.label = color.shared = title
            finally:
                SYNCING["on"] = False


def fancy_title(families, used, seed):
    blocked = {key[5:] for key in used if key.startswith("word:")}

    def free(pick):
        return pick.lower() not in used and not set(re.findall("[a-z]+", pick.lower())) & blocked

    if len(families) == 1:
        options = FANCY_COLORS.get(families[0], ["Signature"])
        for k in range(len(options)):
            pick = options[(seed + k) % len(options)]
            if free(pick):
                return pick
        number = 2
        while f"{options[seed % len(options)]} {number}".lower() in used:
            number += 1
        return f"{options[seed % len(options)]} {number}"
    # Two colours get one name: a name made for the pair, else the name of the brighter colour.
    lead = families[1] if families[0] in NEUTRALS and families[1] not in NEUTRALS else families[0]
    for options in (PAIR_COLORS.get(" ".join(sorted(families[:2])), []), FANCY_COLORS.get(lead, ["Signature"])):
        for k in range(len(options)):
            pick = options[(seed + k) % len(options)]
            if free(pick):
                return pick
    options = PAIR_COLORS.get(" ".join(sorted(families[:2]))) or FANCY_COLORS.get(lead, ["Signature"])
    number = 2
    while f"{options[0]} {number}".lower() in used:
        number += 1
    return f"{options[0]} {number}"



@phase("colours")
def safe_colors(garments, config):
    """Like add_daz_colors, but a problem with a preset never stops the clothing."""
    roots = [r for body in config["bodies"].values() for r in body.get("roots", ())]
    try:
        return add_daz_colors(garments, [*roots, *filter(None, [config["settings"].get("library")])],
                              config["settings"].get("match_colors", True),
                              config["settings"].get("fancy_colors", True))
    except Exception as error:
        traceback.print_exc()
        return [f"  the DAZ colours could not be read: {error}"]
    finally:
        SMALL.clear()
        SMALL["keep"] = False


def preset_material(source, name, files, value):
    """A material like 'source' with the textures and colour of a DAZ preset."""
    material = bpy.data.materials.new(name)
    material["cp77_name"] = name
    if principled(material) is None:
        material.use_nodes = True
    show_textures(material, files)
    shader, old = principled(material), principled(source)
    strength = files.get("Strength", opacity_source(source)[1])
    set_opacity(material, 1 if strength is None else strength)
    if old:
        for socket in ("Roughness", "Metallic"):
            if not shader.inputs[socket].links and not old.inputs[socket].links:
                shader.inputs[socket].default_value = old.inputs[socket].default_value
    if value and not files.get("BaseColor"):
        shader.inputs["Base Color"].default_value = (*value, 1)
    elif value:
        set_tint(material, value)
    return material


@phase("textures")
def mod_materials(project, item, objects, size, looks):
    """Textures of every submesh in every colour. Adds 'chunks' to the looks.

    'looks' = [{"color": ..., "appearance": ...}]. Returns (materials, report).
    """
    made, lines, seen = {}, [], {}
    for look in looks:
        show_color(look["garment"], look["color"])
        look["chunks"] = look_materials(
            project, item, objects, size, made, seen, lines, look["garment"])
    return list(made.values()), lines


def look_materials(project, item, objects, size, made, seen, lines, garment):
    """Textures of the materials that the garment wears now. Returns a name per submesh."""
    raw, chunks = in_project(project, "raw", item, "textures"), []
    raw.mkdir(parents=True, exist_ok=True)
    layered = {slot_of(obj) for obj in objects if obj.get("cp77_sheer")}
    style = thin_style(garment, project)
    for obj in objects:
        material = next(iter(obj.data.materials), None)
        key = material.name if material else ""
        if key not in made:
            label = material.get("cp77_name", re.sub(r"\.\d+$", "", key)) if material else "plain"
            base = name = safe_name(label).lower()
            number = 2
            while name in [m["name"] for m in made.values()]:
                name, number = f"{base}_{number}", number + 1
            made[key] = {"name": name, **bake_material(
                project, material, [o for o in objects if material and material.name in o.data.materials],
                raw, name, size, lines, seen,
                style if style != "FILM" or slot_of(obj) in layered else "CUTOUT")}
        if obj.get("cp77_sheer"):
            glass = obj["cp77_sheer"] == "glass"
            soft = f"{key}|{'glass' if glass else 'sheer'}"
            if soft not in made:
                made[soft] = sheer_material(made[key], glass)
            key = soft
        chunks.append(made[key]["name"])
    return chunks


def store_picture(project, pixels, path, color, seen):
    """Write a texture. Colours that share a texture also share the file."""
    key = path.stem.rpartition("_")[2], pixels.shape, hashlib.sha1(
        (np.clip(pixels, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes()).hexdigest()
    if key not in seen:
        write_picture(pixels, path, color)
        seen[key] = path
        project["written"].append(path)
    return seen[key]


@phase("textures")
def bake_material(project, material, objects, folder, name, size, lines, seen, style):
    """Write the .png files of one material. Values without a picture become a plain colour."""
    pictures = material_textures(material) if material else {}
    shader = principled(material) if material else None
    files, masked, baked, thin, soft, no_mips = {}, False, [], None, False, False
    sheer = {"tint": np.array([0.5, 0.5, 0.5]), "opacity": 0.0}

    tint = recolor_node(shader) if shader else None
    if tint:
        source = picture_behind(tint.inputs["Color"])
        if source or not tint.inputs["Color"].links:
            pictures["BaseColor"] = source

    def read(channel, exact=None):
        if channel == "BaseColor" and tint and channel in pictures:
            if pictures[channel]:
                pixels = read_picture(pictures[channel], size, exact, True)
            else:
                pixels = np.ones((64, 64, 4), dtype=np.float32)
                pixels[..., :3] = srgb(np.array(tint.inputs["Color"].default_value[:3]))
            return None if pixels is None else recolor_pixels(pixels, tint)
        if channel == "BaseColor" and shader and not tint and channel not in pictures:
            source, factor, _node = base_source(shader)
            picture = picture_behind(source) if factor is not None else None
            if picture:
                pixels = read_picture(picture, size, exact, True)
                return None if pixels is None else multiply(pixels, factor)
        if channel in pictures:
            return read_picture(pictures[channel], size, exact, channel == "BaseColor")
        if shader and shader.inputs[SOCKETS[channel]].links:
            baked.append(SOCKETS[channel])
            return bake_socket(material, objects, channel, exact[0] if exact else size)
        return None

    for channel, (suffix, *_rest) in MOD_TEXTURES.items():
        path = folder / f"{name}_{suffix}.png"
        color = channel == "BaseColor"
        pixels = read(channel)
        if channel in pictures and pixels is None:
            lines.append(f"  Warning: {name}: the {channel} picture could not be read "
                         f"({pictures[channel][0].name})")
        if pixels is None:
            if channel == "Normal":
                path.unlink(missing_ok=True)
                continue
            value = {"BaseColor": (0.8, 0.8, 0.8), "Roughness": 0.5, "Metalness": 0}[channel]
            if shader:
                value = shader.inputs[SOCKETS[channel]].default_value
            value = srgb(np.array(value[:3])) if color else value
            pixels = np.ones((64, 64, 4), dtype=np.float32)
            pixels[..., :3] = value
        if channel == "Normal":
            pixels[..., 1] = 1 - pixels[..., 1]  # DirectX normals
        pixels[..., 3] = 1
        if color:
            cut = opacity_pixels(material, size, (pixels.shape[1], pixels.shape[0]))
            if cut is None:
                cut = read("Opacity", (pixels.shape[1], pixels.shape[0]))
                cut = None if cut is None else cut[..., 0]
            if cut is not None and cut.shape != pixels.shape[:2]:  # baked, so square
                cut = cut[np.arange(pixels.shape[0]) * cut.shape[0] // pixels.shape[0]]
            if cut is not None and cut.min() < 0.99:
                alpha, masked = cut.copy(), True
                area = soft_area(alpha)
                soft = style == "SOFT" and area.mean() > 0.002
                if style == "FILM":  # the layer shows the thin part, this texture the rest
                    pixels[..., 3] = np.where(area, alpha, 0)
                    thin = store_picture(project, pixels, folder / f"{name}_sheer_d.png", True, seen)
                    if area.any():
                        sheer["tint"] = pixels[area, :3].mean(0)
                        sheer["opacity"] = float(alpha[area].mean())
                        mask = np.zeros_like(pixels)  # the fabric's own opacity texture, unchanged
                        mask[..., :3] = cut[..., None]
                        mask[..., 3] = 1
                        sheer["mask"] = store_picture(
                            project, mask, folder / f"{name}_sheer_a.png", False, seen)
                    alpha[area] = 0
                elif style == "OFF":
                    alpha[area] = 1
                elif style == "DITHER" and area.any():
                    alpha = dither(alpha, area)
                    no_mips = True  # smaller copies would blur the dots away
                    lines.append(f"  {name}: see-through part as dots, {area.mean():.0%} of the "
                                 f"texture, {alpha[area].mean():.0%} of its dots solid")
                pixels[..., 3] = alpha
            if style == "FILM" and not thin:  # another colour is thin, this one is not
                empty = np.zeros((64, 64, 4), dtype=np.float32)
                thin = store_picture(project, empty, folder / f"{name}_sheer_d.png", True, seen)
            if style == "FILM" and "mask" not in sheer:
                empty = np.zeros((64, 64, 4), dtype=np.float32)
                empty[..., 3] = 1
                sheer["mask"] = store_picture(project, empty, folder / f"{name}_sheer_a.png", False, seen)
        files[channel] = store_picture(project, pixels, path, color, seen)
    if baked:
        lines.append(f"  {name}: baked from the nodes: {', '.join(baked)}")
    lines.append(f"  material {name}: {', '.join(p.name for p in files.values())}"
                 + (" (see-through)" if soft else " (with transparency)" if masked else ""))
    return {"files": files, "masked": masked, "thin": thin, "sheer": sheer, "no_mips": no_mips,
            "shader": SOFT_SHADER if soft else SHADER}


def make_xbm(project, paths, kind, target, **more):
    """.png -> .xbm. 'kind' = texture group, format, compression, sRGB. Returns warnings.

    During an export the conversion runs in the background while Blender goes on; flush_xbm()
    waits for it at the end.
    """
    group, form, packing, gamma = kind
    target.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="cp77_xbm_"))
    job = {"paths": [Path(p) for p in paths], "group": group, "target": target, "work": work,
           "process": start_cli(project["cli"], work / "said.txt", "import", *paths, "-o", work,
                                XbmImportArgs__TextureGroup=group, XbmImportArgs__RawFormat=form,
                                XbmImportArgs__Compression=packing, XbmImportArgs__IsGamma=gamma, **more)}
    if not project.get("async_xbm"):
        copied, lines = collect_xbm(job)
        project["written"].extend(copied)
        return lines
    project.setdefault("pending", []).append(job)
    project["wanted"].extend(target / f"{path.stem}.xbm" for path in job["paths"])
    while sum(j["process"].poll() is None for j in project["pending"]) > XBM_AT_ONCE:
        time.sleep(0.05)
    return []


XBM_AT_ONCE = max(2, min(4, (os.cpu_count() or 4) // 4))  # WolvenKit runs at once; more slows Blender


def start_cli(cli, said, *arguments, **settings):
    """Start WolvenKit.CLI without waiting; what it says goes to the file 'said'."""
    with open(said, "w", encoding="utf-8", errors="replace") as out:
        return subprocess.Popen(
            [str(cli), *map(str, arguments)], stdout=out, stderr=subprocess.STDOUT,
            env={**os.environ, **settings}, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def collect_xbm(job):
    """Wait for one conversion and copy its .xbm files. Returns (copied files, warnings)."""
    started = time.monotonic()
    job["process"].wait()
    PHASE_TIME["WolvenKit"] = PHASE_TIME.get("WolvenKit", 0) + time.monotonic() - started
    try:
        text = (job["work"] / "said.txt").read_text(encoding="utf-8", errors="replace")
        said = [line.strip() for line in text.splitlines() if line.strip()]
        wrong = [line for line in said if "error" in line.lower() or "failed" in line.lower()]
        message = (wrong or said[-1:] or ["no message"])[0][:200]
        copied, lines = [], []
        for path in job["paths"]:
            made = job["work"] / f"{path.stem}.xbm"
            if not made.is_file():
                raise ValueError(f"{made.name} was not created: {message}")
            # WolvenKit stores the names of the settings inside the file.
            if job["group"] != "TEXG_Generic_Color" and job["group"].encode() not in made.read_bytes():
                lines.append(f"  Warning: {made.name} was not imported as {job['group']}. "
                             "Import it again in WolvenKit.")
            job["target"].mkdir(parents=True, exist_ok=True)  # tidying may have removed it meanwhile
            shutil.copy2(made, job["target"] / made.name)
            copied.append(job["target"] / made.name)
        return copied, lines
    finally:
        shutil.rmtree(job["work"], ignore_errors=True)


def flush_xbm(project):
    """Wait for the textures still converting. Returns (report lines, failed)."""
    lines, failed, copied = [], False, []
    for job in project.pop("pending", []):
        try:
            made, notes = collect_xbm(job)
            copied += made
            lines += notes
        except ValueError as error:
            lines.append(f"  ERROR: {error}")
            failed = True
    if copied:
        mark_made(project, copied)
    return lines, failed


@phase("textures")
def import_textures(project, item, materials):
    """.png -> .xbm with the settings that WolvenKit itself picks for each kind of texture."""
    target, lines = in_project(project, "archive", item, "textures"), []
    target.mkdir(parents=True, exist_ok=True)
    groups = {}
    for material in materials:
        for channel, path in material["files"].items():
            flat = bool(material.get("no_mips")) and channel == "BaseColor"
            group = groups.setdefault(
                (MOD_TEXTURES[DECAL_CHANNELS.get(channel, channel)][1:], flat), [])
            if path not in group:  # colours share textures
                group.append(path)
    for (kind, flat), paths in groups.items():
        more = {"XbmImportArgs__GenerateMipMaps": "false"} if flat else {}
        for start in range(0, len(paths), 40):
            lines += make_xbm(project, paths[start:start + 40], kind, target, **more)
    lines.append(f"  {sum(map(len, groups.values()))} .xbm files")
    return lines


def cname(text):
    return {"$type": "CName", "$storage": "string", "$value": text}


def resource(path):
    return {"DepotPath": {"$type": "ResourcePath", "$storage": "string", "$value": path},
            "Flags": "Default"}


def handle_ids(data):
    if isinstance(data, dict):
        if str(data.get("HandleId", "")).isdigit():
            yield int(data["HandleId"])
        data = data.values()
    elif not isinstance(data, list):
        return
    for value in data:
        yield from handle_ids(value)


# ------------------------------------------------------------------ see-through fabric

SOFT_SHADER = "base\\materials\\metal_base_dithered.mt"  # metal_base, but alpha fades smoothly
DECAL_SHADER = "base\\materials\\mesh_decal.mt"  # blends with what is behind it, like eyebrows
# See-through cloth as in Hanako's dress: tinted glass, the mask holds the pattern. A decal only shows
# where it lies on something (it vanished on a loose skirt), glass shows everywhere.
GLASS_SHADER = "base\\materials\\glass_onesided.mt"


def thin_style(garment, project=None):
    """SOFT, CUTOUT, FILM, DITHER or OFF. DITHER replaces SOFT when the game's soft shader can not
    be used on clothing: the fabric keeps its colours and pattern, and its opacity texture becomes
    a fine pattern of dots, as Blender shows Soft."""
    style = garment.cp77_thin_mode if garment.cp77_thin else "OFF"
    return "DITHER" if style == "SOFT" and project and not soft_shader(project)[0] else style


def bayer(size=8):
    """Ordered dither thresholds 0..1, size x size."""
    matrix = np.zeros((1, 1))
    while len(matrix) < size:
        matrix = np.block([[4 * matrix, 4 * matrix + 2], [4 * matrix + 3, 4 * matrix + 1]])
    return (matrix + 0.5) / matrix.size


def dither(alpha, area):
    """Half see-through texels become fully there or fully gone; as many are there as the opacity
    texture says. The game's temporal anti-aliasing blends the dots back into a soft fabric."""
    steps = bayer(8)
    rows, cols = alpha.shape
    threshold = np.tile(steps, (rows // 8 + 1, cols // 8 + 1))[:rows, :cols]
    return np.where(area, (alpha > threshold).astype(alpha.dtype), alpha)


def soft_area(alpha):
    """Where the fabric itself is half see-through; the soft edges of solid fabric do not count."""
    soft, solid = (alpha > 0.04) & (alpha < 0.9), alpha >= 0.9
    if not soft.any() or not solid.any():
        return soft
    side = 9

    def nearby(flags):
        total = np.pad(np.pad(flags.astype(np.float32), 4, mode="edge"), ((1, 0), (1, 0)))
        total = total.cumsum(0, dtype=np.float64).cumsum(1)
        return (total[side:, side:] - total[:-side, side:] - total[side:, :-side]
                + total[:-side, :-side])

    # next to an edge there is solid fabric, inside thin fabric or net there is not
    return soft & (nearby(soft) > 1.5 * nearby(solid))


def glass_shader(project):
    """Can the see-through layer use the game's glass shader? Returns (yes, why not)."""
    return shader_check(project, "glass", GLASS_SHADER, ("MaskTexture", "TintColor"))


def soft_shader(project):
    """Is the game's dithered cloth shader there, and made for clothing? Returns (yes, why not)."""
    return shader_check(project, "soft", SOFT_SHADER,
                        ("MVF_GarmentMeshSkinned", "MVF_GarmentMeshExtSkinned", "BaseColor"))


def shader_check(project, key, shader, words):
    """Is the shader in the game and does its file name these words? Cached per project."""
    if key not in project:
        project[key] = True, ""
        if project["cli"]:
            name = shader.rpartition("\\")[2]
            try:
                text = json.dumps(serialized(project["cli"], game_files(project, (name,)))[0])
                lacks = [word for word in words if f'"{word}"' not in text]
                if lacks:
                    project[key] = False, f"{name} has no {lacks[0]}"
            except (ValueError, OSError) as error:
                project[key] = False, str(error)
    return project[key]


def soft_faces(obj, count=128):
    """Faces with half see-through fabric in the colour that is shown now."""
    mesh = obj.data
    flags = np.zeros(len(mesh.polygons), bool)
    material = first_material(obj)
    alpha = opacity_pixels(material, 1024) if material else None
    if alpha is None or not mesh.uv_layers.active:
        return flags
    if min(alpha.shape) < count:
        return flags | bool(soft_area(alpha).mean() > 0.02)
    high, wide = alpha.shape[0] // count, alpha.shape[1] // count
    share = soft_area(alpha[:high * count, :wide * count]).reshape(count, high, count, wide).mean((1, 3))
    total = np.array([p.loop_total for p in mesh.polygons])
    uv, face = np.zeros(len(mesh.loops) * 2, np.float32), np.repeat(np.arange(len(total)), total)
    mesh.uv_layers.active.uv.foreach_get("vector", uv)
    uv = uv.reshape(-1, 2)
    middle = np.stack([np.bincount(face, uv[:, k]) for k in (0, 1)], 1) / total[:, None]
    best = np.zeros(len(total))
    for spots, owner in ((uv, face), (middle, np.arange(len(total))),
                         ((uv + middle[face]) / 2, face)):
        column, row = ((spots % 1) * count).astype(int).clip(0, count - 1).T
        np.maximum.at(best, owner, share[row, column])
    return best > 0.02


def add_sheer(garment, objects, colors, lines, project, body=None):
    """Layers that really blend, for the thin parts. Returns (all objects, new objects).
    Thin fabric that lies on the skin gets a decal layer: it shows the fabric's own colours and
    pattern, but only where there is something right behind it. Thin fabric that hangs free
    (a skirt) gets the game's see-through cloth (glass), which shows everywhere."""
    if thin_style(garment) != thin_style(garment, project):
        lines.append(f"  Soft is made of fine dots, the game's soft shader cannot be used "
                     f"({soft_shader(project)[1]})")
    if thin_style(garment, project) != "FILM":
        return objects, []  # DITHER and the rest stay in the fabric's own texture
    flags = [np.zeros(len(obj.data.polygons), bool) for obj in objects]
    for color in colors:  # all colours share the mesh
        show_color(garment, color)
        flags = [old | soft_faces(obj) for old, obj in zip(flags, objects)]
    skin = None
    if body is not None and glass_shader(project)[0]:
        skin = Surface(*pack(body_meshes(body))[:2])
    added = []
    for obj, thin in zip(objects, flags):
        if not thin.any():
            continue
        slot_of(obj)
        loose = np.zeros(len(thin), bool)
        if skin is not None:
            world = np.array(obj.matrix_world)
            centers = np.array([f.center for f in obj.data.polygons]) @ world[:3, :3].T + world[:3, 3]
            gap = np.linalg.norm(skin.closest(centers)[0] - centers, axis=1)
            loose = thin & (gap > 0.012)
        for faces, kind in ((thin & ~loose, "decal"), (loose, "glass")):
            if not faces.any():
                continue
            part = obj.copy()
            part.data = obj.data.copy()
            part["cp77_sheer"] = kind
            garment.objects.link(part)
            keep_faces(part.data, faces)
            if kind == "glass":
                add_back_side(part.data)
            added.append(part)
    for number, part in enumerate(added, len(objects)):
        part.name = f"submesh_{number:02d}_LOD_1"
        lines.append(f"  submesh_{number:02d} = see-through layer, "
                     + ("on the skin" if part["cp77_sheer"] == "decal" else "hanging free"))
    bpy.context.view_layer.update()
    return body_meshes(garment) if added else objects, added


def add_back_side(mesh, gap=0.0004):
    """Glass is drawn from one side only: a flipped copy just inside shows the far side of a skirt."""
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.normal_update()
    faces = list(bm.faces)
    copied = bmesh.ops.duplicate(bm, geom=faces)["geom"]
    new_faces = [item for item in copied if isinstance(item, bmesh.types.BMFace)]
    new_verts = [item for item in copied if isinstance(item, bmesh.types.BMVert)]
    for vert in new_verts:
        vert.co -= vert.normal * gap
    bmesh.ops.reverse_faces(bm, faces=new_faces)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def sheer_material(base, glass=False):
    """Material of the see-through layer, with the textures of the fabric it belongs to."""
    if glass:
        sheer = base["sheer"]
        files = {"MaskTexture": sheer["mask"]}
        if "Normal" in base["files"]:
            files["Normal"] = base["files"]["Normal"]
        tint = [int(round(255 * float(np.clip(value, 0, 1)))) for value in sheer["tint"]]
        # how see-through it is comes only from the fabric's opacity texture (the mask), as in DAZ
        values = {"Opacity": 1.0, "IOR": 0.3, "BlurRadius": 0.0, "MaskOpacity": 1.0,
                  "NormalStrength": 1.0 if "Normal" in base["files"] else 0.0}
        return {"name": f"{base['name']}_glass", "files": files, "masked": True,
                "shader": GLASS_SHADER, "values": values, "colors": {"TintColor": tint}}
    files = {"DiffuseTexture": base["thin"], "RoughnessTexture": base["files"]["Roughness"],
             "MetalnessTexture": base["files"]["Metalness"]}
    if "Normal" in base["files"]:
        files["NormalTexture"] = base["files"]["Normal"]
    values = {"DiffuseAlpha": 1.0, "RoughnessMetalnessAlpha": 1.0, "DepthThreshold": 10.0,
              "NormalAlpha": 1.0 if "Normal" in base["files"] else 0.0}
    return {"name": f"{base['name']}_sheer", "files": files, "masked": True,
            "shader": DECAL_SHADER, "values": values}


# ------------------------------------------------------------------------ heels

FEET = {  # (extra degrees of the foot when the game's own feet cannot be measured, tags)
    "NORMAL": (0, ["Heels"]), "HIGH": (20, ["HighHeels", "Stilettos"]),
    "FLAT": (-25, ["FlatShoes", "Sneakers"]),
}
NOT_MEASURED = set()
FEET_MESH = {"HIGH": "l0_000_pwa_base__high_heels.mesh", "FLAT": "l0_000_pwa_base__flat_shoes.mesh"}


def feet_of(garment, slot):
    """Which feet V gets in this garment; None when it is not footwear."""
    if slot != "Feet":
        return None
    if garment.cp77_feet != "AUTO":
        return garment.cp77_feet
    words = " ".join(re.findall("[A-Z]?[a-z]+|[A-Z]+", garment.cp77_title)).lower()
    if re.search(r"\b(high ?heels?|heels?|stilettos?|pumps?|platforms?)\b", words):
        return "HIGH"
    if re.search(r"\b(sneakers?|flats?|slippers?|ballet|barefoot|flip ?flops?)\b", words):
        return "FLAT"
    return "NORMAL"


def side_axis(joints, letter):
    ahead = (joints[f"{letter}.toe"] - joints[f"{letter}.foot"]) * [1, 1, 0]
    return np.cross([0, 0, 1], ahead / np.linalg.norm(ahead))


def turn_about(axis, degrees, pivot):
    """4x4 matrix; positive degrees point the toes down."""
    spin = np.eye(4)
    spin[:3, :3] = np.array(Matrix.Rotation(np.radians(degrees), 3, Vector(axis)))
    spin[:3, 3] = pivot - spin[:3, :3] @ pivot
    return spin


def match_part(points, target, axis, pivot, guesses):
    """Turn and move points, seen from the side, until they lie on the target. Returns (error, matrix)."""
    best = None
    for guess in guesses:
        total = turn_about(axis, guess, pivot)
        for _ in range(25):
            now = points @ total[:3, :3].T + total[:3, 3]
            hit = target.closest(now)[0]
            gap = np.linalg.norm(hit - now, axis=1)
            good = gap <= np.percentile(gap, 80)
            start, end = now[good].mean(0), hit[good].mean(0)
            one, two = now[good] - start, hit[good] - end
            angle = np.degrees(np.arctan2((np.cross(one, two) @ axis).sum(),
                                          ((one * two).sum(1) - (one @ axis) * (two @ axis)).sum()))
            step = turn_about(axis, angle, start)
            step[:3, 3] += (end - start) - axis * ((end - start) @ axis)
            total = step @ total
            if abs(angle) < 0.01:
                break
        error = float(np.sort(gap)[:int(len(gap) * 0.8)].mean())
        if best is None or error < best[0]:
            best = error, total
    return best


def degrees_of(matrix, axis):
    side = np.cross(axis, [0, 0, 1])
    side /= np.linalg.norm(side)
    turned = matrix[:3, :3] @ side
    return float(np.degrees(np.arctan2(np.cross(side, turned) @ axis, side @ turned)))


def game_feet(project, feet, body, joints):
    """{side: (matrix of the foot, matrix of the toes)} to the feet of the game, or None."""
    memory = config_folder() / "feet.json"
    known = json.loads(memory.read_text(encoding="utf-8")) if memory.is_file() else {}
    if feet in known or feet in NOT_MEASURED:
        return known.get(feet) and {k: tuple(map(np.array, v)) for k, v in known[feet].items()}
    found = None
    if project["cli"] and project["game"]:
        added = []
        try:
            path = mesh_to_glb(game_files(project, (FEET_MESH[feet],))[0], bpy.context.scene.cp77_bridge)
            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=str(path))
            added = [o for o in bpy.data.objects if o not in before]
            parts = [o for o in added if o.type == "MESH" and o.vertex_groups]
            target = Surface(*pack(parts)[:2])
            found = {}
            for side, letter in (("Left", "L"), ("Right", "R")):
                axis, matrices = side_axis(joints, letter), []
                for bone, guesses in ((f"{side}Foot", range(-40, 45, 10)), (f"{side}ToeBase", (-30, -15, 0, 15))):
                    points = []
                    for obj in body_meshes(body):
                        group = obj.vertex_groups.get(bone)
                        if group:
                            chosen = [v.index for v in obj.data.vertices
                                      if any(g.group == group.index and g.weight > 0.85 for g in v.groups)]
                            world = np.array(obj.matrix_world)
                            points.append(rest_coordinates(obj)[chosen] @ world[:3, :3].T + world[:3, 3])
                    points = np.concatenate(points)[::2]
                    if matrices:  # the toes start where the foot has brought them
                        moved = points @ matrices[0][:3, :3].T + matrices[0][:3, 3]
                        pivot = matrices[0][:3, :3] @ joints[f"{letter}.toe"] + matrices[0][:3, 3]
                        error, matrix = match_part(moved, target, axis, pivot, guesses)
                        matrix = matrix @ matrices[0]
                    else:
                        error, matrix = match_part(points, target, axis, joints[f"{letter}.foot"], guesses)
                    if error > 0.008:
                        raise ValueError(f"the feet do not match, {error * 1000:.0f} mm apart")
                    matrices.append(matrix)
                if not 3 < abs(degrees_of(matrices[0], axis)) < 60:
                    raise ValueError("the feet have the same angle")
                found[letter] = tuple(matrices)
        except (ValueError, OSError, RuntimeError, KeyError) as error:
            found = None
            print(f"[CP77] The feet of the game were not measured: {error}")
        finally:
            for obj in added:
                bpy.data.objects.remove(obj)
    if found is None:
        NOT_MEASURED.add(feet)  # do not search the game again before Blender restarts
    else:
        known[feet] = {k: [m.tolist() for m in v] for k, v in found.items()}
        memory.write_text(json.dumps(known), encoding="utf-8")
    return found


@contextlib.contextmanager
def restored(objects, saved):
    try:
        yield
    finally:
        for obj, blocks in zip(objects, saved):
            for block, co in blocks:
                block.foreach_set("co", co)
            obj.data.update()


COVER_GENITALS = ("LegsInner", "LegsMiddle", "BodyInner", "BodyMiddle")


def bend_feet(garment, objects, body, slot, project):
    """Turn shoes to the feet that the game will show. Returns (undo, report, tags)."""
    feet = feet_of(garment, slot)
    if not feet:
        return contextlib.nullcontext(), [], []
    angle, tags = FEET[feet]
    source, moves, joints = "standard value", None, cyberpunk_joints(body)
    if feet != "NORMAL":
        if garment.cp77_heel:
            angle, source = garment.cp77_heel * (1 if feet == "HIGH" else -1), "set by hand"
        else:
            moves = game_feet(project, feet, body, joints)
            if moves:
                angle, source = degrees_of(moves["L"][0], side_axis(joints, "L")), "measured from the game"
    label = {"NORMAL": "normal", "HIGH": "high heels", "FLAT": "flat"}[feet]
    notes = [f"  feet: {label}" + (f", {abs(angle):.0f} degrees ({source})" if angle else "")]
    if not angle:
        return contextlib.nullcontext(), notes, tags
    if not moves:  # the ball of the foot stays on the floor, the ankle goes up or down
        turn = facing_turn(joints)
        balls = sole_lines(body_geometry(body)[0] @ turn.T, {n: turn @ p for n, p in joints.items()})[1]
        moves = {k: (turn_about(side_axis(joints, k), angle, balls[f"{k}.toe"] @ turn), np.eye(4))
                 for k in "LR"}
    saved = []
    for obj in objects:
        mesh, world = obj.data, np.array(obj.matrix_world)
        back = np.linalg.inv(world)
        data = ([key.data for key in mesh.shape_keys.key_blocks] if mesh.shape_keys else []) + [mesh.vertices]
        names = [group.name for group in obj.vertex_groups]
        weight = {name: np.zeros(len(mesh.vertices)) for side in ("Left", "Right")
                  for name in (f"{side}Foot", f"{side}ToeBase", f"{side}Leg")}
        for vertex in mesh.vertices:
            for group in vertex.groups:
                name = names[group.group]
                if name in weight:
                    weight[name][vertex.index] = group.weight
        blocks = []
        for block in data:
            old = np.zeros(len(block) * 3, np.float32)
            block.foreach_get("co", old)
            blocks.append((block, old.copy()))
            co = old.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
            shift = np.zeros_like(co)
            for side, letter in (("Left", "L"), ("Right", "R")):
                ankle, knee = joints[f"{letter}.foot"], joints[f"{letter}.shin"]
                for bone, matrix in zip(("Foot", "ToeBase"), moves[letter]):
                    moved = co @ matrix[:3, :3].T + matrix[:3, 3]
                    shift += weight[f"{side}{bone}"][:, None] * (moved - co)
                foot = moves[letter][0]
                up = foot[:3, :3] @ ankle + foot[:3, 3] - ankle
                part = np.clip((knee[2] - co[:, 2]) / (knee[2] - ankle[2]), 0, 1)
                shift += (weight[f"{side}Leg"] * part)[:, None] * up
            new = (co + shift) @ back[:3, :3].T + back[:3, 3]
            block.foreach_set("co", new.astype(np.float32).ravel())
        saved.append(blocks)
        mesh.update()
    return restored(objects, saved), notes, tags


def dress_mesh(data, materials, looks):
    """Replace the materials in a .mesh that WolvenKit saved as JSON."""
    mesh = data["Data"]["RootChunk"]
    if mesh.get("$type") != "CMesh":
        raise ValueError("WolvenKit.CLI wrote the .mesh in an unknown format.")
    for name in ("externalMaterials", "localMaterialInstances", "preloadExternalMaterials",
                 "preloadLocalMaterialInstances", "appearances"):
        mesh[name] = []
    mesh["materialEntries"] = [
        {"$type": "CMeshMaterialEntry", "index": number, "isLocalInstance": 1,
         "name": cname(material["name"])} for number, material in enumerate(materials)]
    mesh["localMaterialBuffer"] = {"$type": "meshMeshMaterialBuffer", "materials": [
        {"$type": "CMaterialInstance", "baseMaterial": resource(material["shader"]),
         "enableMask": int(material["masked"]), "resourceVersion": 4,
         "values": [*({"$type": "Float", name: value}
                      for name, value in material.get("values", {}).items()),
                    *({"$type": "Color", name: {"$type": "Color", "Alpha": 255, "Red": rgb[0],
                                                 "Green": rgb[1], "Blue": rgb[2]}}
                      for name, rgb in material.get("colors", {}).items()),
                    *({"$type": "rRef:ITexture", channel: resource(path)}
                      for channel, path in material["paths"].items())]}
        for material in materials]}
    mesh["appearances"] = [
        {"HandleId": str(max(handle_ids(data), default=-1) + 1 + number),
         "Data": {"$type": "meshMeshAppearance",
                  "chunkMaterials": [cname(chunk) for chunk in look["chunks"]],
                  "name": cname(look["appearance"])}} for number, look in enumerate(looks)]


def mesh_textures(data):
    """Textures per material in a .mesh saved as JSON; used to check the result."""
    mesh = data["Data"]["RootChunk"]
    return [{key: value["DepotPath"]["$value"] for entry in material["values"]
             for key, value in entry.items()
             if key != "$type" and entry["$type"] == "rRef:ITexture"}
            for material in mesh["localMaterialBuffer"]["materials"]]


@phase("WolvenKit")
def project_mesh(project, item, glb, container, materials, looks):
    """.glb -> .mesh with its materials already connected."""
    cli, target = project["cli"], in_project(project, "archive", item, f"{glb.stem}.mesh")
    if not container or not Path(container).is_file():
        container = target if target.is_file() else None
    if not container:
        raise ValueError(f"No .mesh to import into. Put one at {target} and build again "
                         "(for moving cloth: the .mesh of the cloth rig).")
    for material in materials:
        folder = in_project(project, "archive", item, "textures")
        material["paths"] = {c: game_path(project, folder / f"{p.stem}.xbm")
                             for c, p in material["files"].items()}
        material["paths"].update(material.get("game_files", {}))  # textures of the game itself
    with tempfile.TemporaryDirectory(prefix="cp77_mesh_") as work:
        work = Path(work)
        mesh, text = work / target.name, work / f"{target.name}.json"
        shutil.copy2(container, mesh)
        shutil.copy2(glb, work / glb.name)
        before = mesh.read_bytes()
        failed, said = run_cli(cli, "import", work / glb.name, "-o", work, "--keep")
        if failed or mesh.read_bytes() == before:
            raise ValueError(f"{mesh.name} was not imported: {said}")

        def as_json():
            text.unlink(missing_ok=True)
            _failed, said = run_cli(cli, "convert", "serialize", mesh, "-o", work)
            if not text.is_file():
                raise ValueError(f"{mesh.name} could not be read back: {said}")
            return json.loads(text.read_text(encoding="utf-8-sig"))

        data = as_json()
        dress_mesh(data, materials, looks)
        text.write_text(json.dumps(data), encoding="utf-8")
        imported = mesh.read_bytes()
        _failed, said = run_cli(cli, "convert", "deserialize", text, "-o", work)
        if mesh.read_bytes() == imported:  # WolvenKit did not write it: read it back to be sure
            if mesh_textures(as_json()) != [m["paths"] for m in materials]:
                raise ValueError(f"The materials were not saved in {mesh.name}: {said}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mesh, target)
    project["meshes"].append(target)
    project["written"].append(target)
    return [f"  {target.name}, appearances: {', '.join(look['appearance'] for look in looks)}"]


AREAS = {  # game slot: TweakDB base
    "HEAD": "Head", "FACE": "Face", "INNER": "InnerChest", "OUTER": "OuterChest", "LEGS": "Leg",
    "FEET": "Foot",
}
# Every Equipment-EX slot, in the order and with the names of its wardrobe screen:
# (slot, name, game slot without Equipment-EX, component prefix, use). One text is a heading.
OUTFIT_SLOTS = (
    "Head",
    ("Head", "Head", "HEAD", "h1", "Hats, helmets"),
    ("Balaclava", "Balaclava", "HEAD", "h1", "Balaclavas"),
    ("Mask", "Mask", "FACE", "f1", "Face masks"),
    ("Glasses", "Glasses", "FACE", "f1", "Glasses, visors"),
    ("Eyes", "Eyes", "FACE", "f1", "Lenses, visors"),
    ("EyeLeft", "Left Eye", "FACE", "f1", "Lens, eye patch"),
    ("EyeRight", "Right Eye", "FACE", "f1", "Lens, eye patch"),
    ("Wreath", "Wreath", "FACE", "f1", "Wreaths"),
    ("EarLeft", "Left Ear", "HEAD", "i1", "Earrings"),
    ("EarRight", "Right Ear", "HEAD", "i1", "Earrings"),
    "Neck",
    ("Neckwear", "Neckwear", "HEAD", "i1", "Scarves, collars"),
    ("NecklaceTight", "Necklace / Tight", "HEAD", "i1", "Chokers"),
    ("NecklaceShort", "Necklace / Short", "HEAD", "i1", "Short necklaces"),
    ("NecklaceLong", "Necklace / Long", "HEAD", "i1", "Long necklaces"),
    "Torso",
    ("TorsoUnder", "Torso / Under", "INNER", "t1", "Bras, tight long sleeves"),
    ("TorsoInner", "Torso / Inner", "INNER", "t1", "Tops, T-shirts, tight dresses"),
    ("TorsoMiddle", "Torso / Middle", "OUTER", "t2", "Blazers, loose shirts, loose dresses"),
    ("TorsoOuter", "Torso / Outer", "OUTER", "t2", "Jackets, coats"),
    ("TorsoAux", "Torso / Aux", "OUTER", "t2", "Vests, harnesses"),
    ("Back", "Back", "OUTER", "i1", "Backpacks, swords"),
    ("Waist", "Waist", "OUTER", "i1", "Belts"),
    "Arms",
    ("ShoulderLeft", "Left Shoulder", "OUTER", "i1", ""),
    ("ShoulderRight", "Right Shoulder", "OUTER", "i1", ""),
    ("ElbowLeft", "Left Elbow", "OUTER", "i1", ""),
    ("ElbowRight", "Right Elbow", "OUTER", "i1", ""),
    ("WristLeft", "Left Wrist", "OUTER", "i1", "Watches, bands"),
    ("WristRight", "Right Wrist", "OUTER", "i1", "Watches, bands"),
    "Hands",
    ("Hands", "Hands", "INNER", "g1", "Gloves"),
    ("HandLeft", "Left Hand", "INNER", "g1", "Glove"),
    ("HandRight", "Right Hand", "INNER", "g1", "Glove"),
    ("HandPropLeft", "Left Hand Prop", "OUTER", "i1", "Props for photo mode"),
    ("HandPropRight", "Right Hand Prop", "OUTER", "i1", "Props for photo mode"),
    ("FingersLeft", "Left Fingers", "INNER", "i1", "Rings"),
    ("FingersRight", "Right Fingers", "INNER", "i1", "Rings"),
    ("FingernailsLeft", "Left Fingernails", "INNER", "i1", "Nails"),
    ("FingernailsRight", "Right Fingernails", "INNER", "i1", "Nails"),
    "Legs",
    ("LegsInner", "Legs / Inner", "LEGS", "l1", "Underwear, tights, stockings"),
    ("LegsMiddle", "Legs / Middle", "LEGS", "l1", "Tight pants, tight shorts"),
    ("LegsOuter", "Legs / Outer", "LEGS", "l1", "Loose pants, skirts"),
    ("ThighLeft", "Left Thigh", "LEGS", "i1", ""),
    ("ThighRight", "Right Thigh", "LEGS", "i1", ""),
    ("KneeLeft", "Left Knee", "LEGS", "i1", ""),
    ("KneeRight", "Right Knee", "LEGS", "i1", ""),
    ("AnkleLeft", "Left Ankle", "LEGS", "i1", ""),
    ("AnkleRight", "Right Ankle", "LEGS", "i1", ""),
    "Feet",
    ("Feet", "Feet", "FEET", "s1", "Footwear"),
    ("ToesLeft", "Left Toes", "FEET", "i1", "Accessories"),
    ("ToesRight", "Right Toes", "FEET", "i1", "Accessories"),
    ("ToenailsLeft", "Left Toenails", "FEET", "i1", "Nails"),
    ("ToenailsRight", "Right Toenails", "FEET", "i1", "Nails"),
    "Body",
    ("BodyUnder", "Body / Under", "INNER", "t1", "Netrunning suits"),
    ("BodyInner", "Body / Inner", "INNER", "t1", "Bodysuits"),
    ("BodyMiddle", "Body / Middle", "OUTER", "t2", "Jumpsuits, tracksuits"),
    ("BodyOuter", "Body / Outer", "OUTER", "t2", ""),
)
SLOTS = {slot[0]: slot[1:] for slot in OUTFIT_SLOTS if isinstance(slot, tuple)}
SLOT_WORDS = (  # first match wins; whole words, also with a plural s
    ("NecklaceTight", "choker"), ("NecklaceShort", "necklace|pendant"),
    ("Neckwear", "collar|scarf|tie"), ("EarLeft", "earring"), ("Glasses", "glasses|sunglasses|goggles"),
    ("Mask", "mask"), ("Head", "hat|cap|helmet|beanie|headband|crown"),
    ("Hands", "glove|mitten"), ("Waist", "belt"), ("Back", "backpack|wings"),
    ("Feet", "shoe|boot|heel|sandal|sneaker|pump"),
    ("LegsInner", "panty|panties|thong|brief|underwear|bottom|stocking|tights|sock|pantyhose|leggings"),
    ("TorsoUnder", "bra|bralette"), ("LegsOuter", "skirt|miniskirt"),
    ("LegsMiddle", "pants|jeans|shorts|trousers"),
    ("TorsoOuter", "jacket|coat|hoodie|cardigan|robe"), ("TorsoAux", "vest|harness"),
    ("BodyInner", "bodysuit|leotard|swimsuit|catsuit"), ("BodyMiddle", "jumpsuit|overall|romper"),
    ("TorsoInner", "dress|top|shirt|tshirt|blouse|corset|sweater|gown"),
)
ROOT_ENTITY = "player_underwear_item.ent"
APP_FILE = "player_underwear_item_appearances.app"
# Only its garment component is kept, so it works for every slot. Helmets do not have one.
MESH_ENTITY = "t1_079_pwa_tshirt__casual.ent"
BODY_MESH = "t0_000_pwa_base__full.mesh"  # has all the bones that clothing needs


def guess_slot(name, objects):
    """Slot from the name, else from the height of the garment on V's body in metres."""
    words = " ".join(re.findall("[A-Z]?[a-z]+|[A-Z]+", name)).lower()
    for slot, pattern in SLOT_WORDS:
        if re.search(rf"\b({pattern})s?\b", words):
            return slot
    low, high = np.percentile(pack(objects)[0][:, 2], (2, 98))
    if high < 0.55:
        return "Feet"
    if high < 1.15:
        return "LegsMiddle"
    if low > 1.45:
        return "Head"
    return "BodyInner" if low < 0.6 else "TorsoInner"


# Names that anyone understands, instead of product codes like "AH_BLO_Dress_G8".
KINDS = (  # (words in the DAZ name, name in the game); first match wins, longer names first
    ("garter belt|garter|garters|suspender|suspenders", "Garter Belt"), ("crop top|croptop", "Crop Top"),
    ("tank top|tanktop", "Tank Top"), ("tube top|tubetop|bandeau", "Tube Top"),
    ("t shirt|tshirt|tee", "T-Shirt"), ("body suit|bodysuit", "Bodysuit"), ("cat suit|catsuit", "Catsuit"),
    ("night gown|nightgown|nightie|nightdress", "Nightgown"), ("babydoll|baby doll", "Babydoll"),
    ("negligee", "Negligee"), ("chemise", "Chemise"), ("camisole|cami", "Camisole"), ("teddy", "Teddy"),
    ("bralette", "Bralette"), ("bra", "Bra"), ("thong|g string|gstring", "Thong"),
    ("panty|panties|knickers", "Panties"), ("briefs|brief", "Briefs"), ("bikini", "Bikini"),
    ("swimsuit|swim suit|monokini", "Swimsuit"), ("leotard", "Leotard"), ("lingerie", "Lingerie"),
    ("pantyhose|tights", "Tights"), ("stockings|stocking|thigh highs", "Stockings"),
    ("socks|sock", "Socks"), ("leggings", "Leggings"), ("jeans", "Jeans"), ("shorts", "Shorts"),
    ("pants|trousers", "Pants"), ("miniskirt|mini skirt", "Mini Skirt"), ("skirt", "Skirt"),
    ("gown", "Gown"), ("dress", "Dress"), ("corset", "Corset"), ("blouse", "Blouse"),
    ("shirt", "Shirt"), ("sweater|jumper|pullover", "Sweater"), ("hoodie", "Hoodie"),
    ("cardigan", "Cardigan"), ("jacket", "Jacket"), ("coat", "Coat"), ("vest", "Vest"),
    ("robe|kimono", "Robe"), ("harness", "Harness"), ("choker", "Choker"), ("necklace|pendant", "Necklace"),
    ("earrings|earring", "Earrings"), ("bracelet|bangle", "Bracelet"), ("gloves|glove", "Gloves"),
    ("high heels|heels|pumps|stilettos", "Heels"), ("sandals|sandal", "Sandals"),
    ("sneakers|sneaker", "Sneakers"), ("boots|boot", "Boots"), ("shoes|shoe", "Shoes"),
    ("belt", "Belt"), ("hat", "Hat"), ("cap", "Cap"), ("mask", "Mask"), ("glasses|sunglasses", "Glasses"),
    ("top", "Top"),
)
FABRIC_WORDS = (  # words in names of the item, its materials or textures -> word in the game name
    ("fishnet", "Fishnet"), ("lace|lacy", "Lace"), ("latex", "Latex"), ("vinyl|pvc", "Vinyl"),
    ("leather", "Leather"), ("satin", "Satin"), ("silk|silky", "Silk"), ("velvet", "Velvet"),
    ("denim", "Denim"), ("chiffon", "Chiffon"), ("tulle", "Tulle"), ("mesh", "Mesh"),
    ("sheer", "Sheer"), ("knit|knitted", "Knit"), ("wool", "Wool"), ("cotton", "Cotton"),
    ("pearl|pearls", "Pearl"), ("chain|chains", "Chain"), ("crystal|crystals", "Crystal"),
)
SHAPE_WORDS = (("mini", "Mini"), ("micro", "Micro"), ("maxi", "Maxi"), ("long", "Long"),
               ("cropped", "Cropped"), ("pleated", "Pleated"), ("ruffled|ruffle|ruffles|frilly", "Ruffled"),
               ("strappy", "Strappy"), ("wrap", "Wrap"), ("open", "Open"), ("high waist|high waisted", "High-Waist"))
# A catchy first word, picked from the product name, so every part of one set shares it. They
# suit any clothing, so a thong, a necklace and shoes of one set can all be "Moonlit".
THEMES = ("Moonlit", "Midnight", "Vixen", "Starlight", "Afterglow", "Twilight", "Siren", "Rose Noir",
          "Black Orchid", "Eclipse", "Aurora", "Neon", "Chrome", "Nova", "Halo", "Mirage", "Muse",
          "Allure", "Ember", "Stardust", "Obsidian", "Sapphire", "Crimson", "Ivory", "Phantom", "Lotus",
          "Venom", "Paradise", "Daydream", "Wildfire")


def product_key(label):
    """The product part of a DAZ name: 'LA_Soft_Thong_G8' -> 'la soft'."""
    own = name_words(label)
    kind_words = {w for words, _n in KINDS if re.search(rf" ({words}) ", own)
                  for w in words.replace("|", " ").split()}
    fabric = {w for words, _n in (*FABRIC_WORDS, *SHAPE_WORDS) for w in words.replace("|", " ").split()}
    return " ".join(sorted(set(own.split()) - kind_words - fabric - {
        "g", "8", "9", "8f", "9f", "f", "genesis", "female", "male", "iray", "dforce"}))


def theme_word(label, turn=0):
    seed = int(hashlib.sha1(product_key(label).encode()).hexdigest(), 16)
    return THEMES[(seed + turn) % len(THEMES)]


SLOT_KINDS = {"LegsInner": "Panties", "TorsoUnder": "Bra", "LegsOuter": "Skirt", "LegsMiddle": "Pants",
              "TorsoOuter": "Jacket", "TorsoInner": "Top", "BodyInner": "Bodysuit", "BodyMiddle": "Jumpsuit",
              "Feet": "Shoes", "Hands": "Gloves", "Head": "Hat", "NecklaceShort": "Necklace",
              "NecklaceTight": "Choker", "Waist": "Belt"}


def name_words(text):
    """'LA_Soft_NightgownG8' -> 'la soft nightgown g 8'"""
    text = unquote(text)
    text = re.sub(r"([a-z])([A-Z])|([A-Za-z])(\d)|(\d)([A-Za-z])", lambda m: " ".join(filter(None, (
        m[1], m[2])) if m[1] else filter(None, (m[3], m[4])) if m[3] else filter(None, (m[5], m[6]))), text)
    return " " + " ".join(re.findall("[a-z0-9]+", unquote(text).lower())) + " "


def describe(label, garment=None):
    """(fabric and shape words, kind of clothing or None) of a garment, from its names and textures."""
    own = name_words(label)
    extra = ""
    if garment is not None:
        for obj in body_meshes(garment):
            for material in obj.data.materials:
                if not material:
                    continue
                extra += name_words(material.get("cp77_name", material.name))
                for image, *_rest in material_textures(material).values():
                    extra += name_words(Path(image.filepath).stem if image.filepath else image.name)
    kind = next((name for words, name in KINDS if re.search(rf" ({words}) ", own)), None)
    if not kind and garment is not None:
        kind = SLOT_KINDS.get(guess_slot(label, body_meshes(garment)))
    picked = []
    for words, name in SHAPE_WORDS:
        if re.search(rf" ({words}) ", own) and name not in (kind or "") and len(picked) < 1:
            picked.append(name)
    for words, name in FABRIC_WORDS:
        if len(picked) < 2 and re.search(rf" ({words}) ", own + extra) and name not in (kind or ""):
            picked.append(name)
    if garment is not None and not any(p in ("Lace", "Fishnet", "Mesh", "Sheer", "Chiffon", "Tulle")
                                       for p in picked) and len(picked) < 2:
        if any("Opacity" in material_textures(m) for obj in body_meshes(garment)
               for m in obj.data.materials if m):
            picked.append("Sheer")
    return picked, kind


def compose(lead, picked, kind):
    """'Moonlit' + ['Lace'] + 'Thong' -> 'Moonlit Lace Thong'; four words at most."""
    room = max(0, 4 - len(lead.split()) - len(kind.split()))
    return " ".join([lead, *picked[:room], kind])


def friendly_title(label, garment=None, turn=None):
    """A catchy name that still says what it is: 'LA_Soft_Thong_G8' -> 'Moonlit Lace Thong'."""
    picked, kind = describe(label, garment)
    if kind:
        if turn is None:
            turn = free_turn(label, garment)
        return compose(theme_word(label, turn), picked, kind)
    # no kind of clothing: the DAZ name without codes such as AH, BLO, G8
    left = [w for w in re.findall("[A-Za-z]+", unquote(label).replace("_", " "))
            if not (w.isupper() and len(w) <= 4) and w.lower() not in {"g", "genesis", "female", "male",
                                                                       "iray", "dforce", "gf"}]
    return " ".join(w[:1].upper() + w[1:] for w in left) or unquote(label).replace("_", " ")


# Words for the name ideas, besides THEMES: a mood that fits the kind of clothing.
MOODS = {
    "night": ("Sultry", "Daring", "Teasing", "Tempting", "Wicked", "Flirty", "Dreamy", "Secret",
              "Sinful", "Sweet Tease", "Late Night", "Forbidden"),
    "street": ("Rebel", "Edgy", "Wild", "Rogue", "Electric", "Fearless", "Street Queen", "Outlaw",
               "Renegade", "Hardwired", "Riot", "Night Shift"),
    "jewel": ("Radiant", "Dazzling", "Shimmering", "Glowing", "Glittering", "Precious", "Gleaming",
              "Celestial"),
    "dress": ("Elegant", "Graceful", "Enchanting", "Timeless", "Glamorous", "Red Carpet", "Femme Fatale",
              "Showstopper", "Dazzling", "Sophisticated"),
}
NIGHT_KINDS = {"Thong", "Panties", "Briefs", "Bra", "Bralette", "Garter Belt", "Stockings", "Tights",
               "Nightgown", "Babydoll", "Negligee", "Chemise", "Camisole", "Teddy", "Lingerie",
               "Bodysuit", "Corset", "Robe", "Bikini", "Swimsuit", "Leotard", "Catsuit", "Tube Top"}
JEWEL_KINDS = {"Necklace", "Choker", "Earrings", "Bracelet"}
DRESS_KINDS = {"Dress", "Gown", "Skirt", "Mini Skirt", "Blouse", "Heels"}


def name_ideas(label, garment=None, round_=0, count=8, kind=None):
    """[(first words, full name)]: a few theme words and a few moods, new ones every round."""
    picked, found = describe(label, garment)
    kind = kind or found or "Outfit"
    group = ("night" if kind in NIGHT_KINDS else "jewel" if kind in JEWEL_KINDS
             else "dress" if kind in DRESS_KINDS else "street")
    seed = int(hashlib.sha1(f"{product_key(label)}|{round_}".encode()).hexdigest(), 16)
    mixer = np.random.default_rng(seed % (2 ** 32))
    themes = [THEMES[n] for n in mixer.permutation(len(THEMES))]
    moods = [MOODS[group][n] for n in mixer.permutation(len(MOODS[group]))]
    leads = themes[:count - count // 3] + moods[:count // 3]
    ideas = []
    for number, lead in enumerate(leads):
        # every other idea without the fabric, so short names are there too
        ideas.append((lead, compose(lead, picked if number % 2 == 0 else picked[:1], kind)))
    return ideas


def free_turn(label, garment=None):
    """0, unless another product in Blender already has this theme: then the next free one."""
    taken = set()
    for other in bpy.data.collections:
        if other == garment or not other.get("cp77_auto") or not getattr(other, "cp77_title", ""):
            continue
        if product_key(other.get("cp77_daz_label", "")) != product_key(label):
            taken.add(other.cp77_title.split(" ")[0])
    for turn in range(len(THEMES)):
        if theme_word(label, turn).split(" ")[0] not in taken:
            return turn
    return 0


def label_garment(garment, name, title=""):
    """Names of a new garment: the files, the name in the game, the slot and the rig."""
    garment["cp77_item"] = safe_name(name)
    # 'Armature' has to stay in the name; WolvenKit looks for it.
    armature_of(garment).name = f"Armature_{safe_name(name)}"
    if hasattr(garment, "cp77_title"):
        garment.cp77_title = title or safe_name(name).replace("_", " ")
        garment.cp77_outfit_slot = guess_slot(title or name, body_meshes(garment))


def game_files(project, names):
    """Files from the game to start from, the same ones as in WolvenKit's item wizard."""
    folder = config_folder() / "game"
    folder.mkdir(exist_ok=True)

    def find():
        return {name: next(folder.rglob(name), None) for name in names}

    if not all(find().values()):
        if not project["game"]:
            raise FileNotFoundError("Set the game folder, so the item files can be made.")
        wanted = {ROOT_ENTITY, APP_FILE, BODY_MESH, MESH_ENTITY, *names}
        _failed, said = run_cli(
            project["cli"], "unbundle", project["game"] / "archive" / "pc" / "content",
            "-o", folder, "-r", rf"[\\/]({'|'.join(map(re.escape, wanted))})$")
        missing = [name for name, path in find().items() if not path]
        if missing:
            raise ValueError(f"{missing[0]} could not be read from the game: {said}")
    return [find()[name] for name in names]


def handle(data, content):
    return {"HandleId": str(max(handle_ids(data), default=-1) + 1), "Data": content}


def set_tags(data, tags):
    mesh = data["Data"]["RootChunk"]
    schema = (mesh.get("visualTagsSchema") or {}).get("Data")
    if not schema:
        mesh["visualTagsSchema"] = handle(data, {"$type": "entVisualTagsSchema"})
        schema = mesh["visualTagsSchema"]["Data"]
    schema["visualTags"] = {"$type": "redTagList", "tags": [cname(tag) for tag in tags]}


def item_data(root, app, entity, paths, uid, looks, prefix, mesh, dynamic, appearance, tags,
              atlas=None, extra=None, physics=None):
    """Fill the five item files. The first three start as copies of game files."""
    main = root["Data"]["RootChunk"]
    main["appearances"] = [{
        "$type": "entTemplateAppearance", "name": cname(f"{uid}_"),
        "appearanceName": cname(f"{uid}_"), "appearanceResource": resource(paths["app"])}]
    main["defaultAppearance"] = cname("default")
    set_tags(root, ["DynamicAppearance", *tags])

    # '&gender=w': male V sees nothing instead of crashing on a missing mesh
    app["Data"]["RootChunk"]["appearances"] = []
    app["Data"]["RootChunk"]["appearances"] = [handle(app, {
        "$type": "appearanceAppearanceDefinition", "name": cname(f"{uid}_&gender=w"),
        "partsValues": [{"$type": "appearanceAppearancePart",
                         "resource": {**resource(paths["entity"]), "Flags": "Soft"}}]})]

    main = entity["Data"]["RootChunk"]
    parts = main.get("components") or []
    part = next((c for c in parts if c.get("$type") == "entGarmentSkinnedMeshComponent"), None)
    if not part:
        raise ValueError(f"{MESH_ENTITY} from the game has an unknown format.")
    part["name"] = cname(f"{prefix}_{uid}")
    part["id"] = str(int(hashlib.sha1(uid.encode()).hexdigest()[:15], 16))
    part["mesh"] = {**resource(mesh), "Flags": "Soft" if dynamic else "Default"}
    part["meshAppearance"] = cname(appearance)
    part["chunkMask"], part["isEnabled"] = str(2 ** 64 - 1), 1
    part["parentTransform"] = handle(entity, {
        "$type": "entHardTransformBinding", "bindName": cname("root")})
    main["components"] = [part]
    part["skinning"] = handle(entity, {"$type": "entSkinningBinding", "bindName": cname("root")})
    if extra:  # the lower half of a long JADE skirt: same settings, its own mesh
        lower = json.loads(json.dumps(part))
        lower["name"] = cname(f"{prefix}_{uid}_2")
        lower["id"] = str(int(hashlib.sha1(f"{uid}_2".encode()).hexdigest()[:15], 16))
        lower["mesh"] = {**resource(extra), "Flags": "Soft" if dynamic else "Default"}
        main["components"].append(lower)
        lower["parentTransform"] = handle(entity, {"$type": "entHardTransformBinding", "bindName": cname("root")})
        lower["skinning"] = handle(entity, {"$type": "entSkinningBinding", "bindName": cname("root")})
    if physics:  # JADE: its rig and animgraph come with the JADE mod that players install
        moving = {
            "$type": "entAnimatedComponent", "name": cname(physics["name"]),
            "id": str(int(hashlib.sha1(f"{uid}_{physics['name']}".encode()).hexdigest()[:15], 16)),
            "rig": resource(physics["rig"]), "graph": resource(physics["graph"]),
            "animations": {"$type": "animAnimSetup", "cinematics": [], "gameplay": [],
                           "hash": "1099511628211"},
            "calculateAccelerationWs": 1, "isEnabled": 1, "isReplicable": 0}
        main["components"].append(moving)
        moving["controlBinding"] = handle(entity, {"$type": "entAnimationControlBinding",
                                                   "bindName": cname("root")})
    set_tags(entity, [])

    def new_file(chunk):
        return {"Header": root["Header"], "Data": {
            **{k: v for k, v in root["Data"].items() if k in ("Version", "BuildVersion")},
            "RootChunk": chunk, "EmbeddedFiles": []}}

    columns = ["name", "path", "preload"]
    factory = new_file({
        "$type": "C2dArray", "compiledData": [[f"{uid}_factory", paths["root"], "true"]],
        "compiledHeaders": columns, "data": [], "headers": columns})
    texts = new_file({"$type": "JsonResource", "root": {"HandleId": "0", "Data": {
        "$type": "localizationPersistenceOnScreenEntries", "entries": [
            {"$type": "localizationPersistenceOnScreenEntry", "femaleVariant": text,
             "maleVariant": "", "primaryKey": "0", "secondaryKey": f"{look['key']}_{key}"}
            for look in looks for key, text in (("name", look["title"]), ("text", look["title"]))]}}})
    made = {"root": root, "app": app, "entity": entity, "factory": factory, "texts": texts}
    if atlas:
        made["icon"] = new_file(atlas)
    return made


# ---------------------------------------------------------- icons and Virtual Atelier

ICON, STORE_ICON = 160, 200  # pixels, the sizes that the game and Virtual Atelier use
STORE_PICTURE = """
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
8f+5FPkknFl7uudqFJNmKiND71kveOF5xycmuwMCAQEBKDHZt9x30833j4FZDho5Yx9bL5Sf+gFYps1hj79vm4I2yshAzwln
nXPGSWsW095D25/c+MADT48DCQ+6oMi0ORj+xOMpaLNkkZm8ZPXqNatWLFrS37sANDw+duDg7l3bd+zYy+Sk8KDRhU8ynHYr
FrySYyxJkWl/Eh6BQ0Ew831DHjOAT6x2OzZTSxIQEQFISBARBN3ateNrxgzz2r+NoND1e/9qOU339r/FCi0Y+czfpYlKU/iX
ftFToRGmX73hxUQAwW9dkK3UcEbe+XvvPY7J+YUE5R7ayyWvWhUw+hClCgBWUDgg4DcAAFCYAJ0BKsgAyAA+IQ6FQaGFuwuH
BgCBLYEOADMUhl+k/jN3Wlxu3/1D9XvYnqP9e/tH6F/u//T/0vyi6Wel/9x50nl/7H/mf8P+1/9f////s+5/+1/5f43fKj9N
f7v3Bv1a/x/+L/a39///t9ZH7Ae639wP+F7DP59/bf9j/e/dX/2H+z9nH9N/1X+b/XL5BP5N/PfvP+a7/jeyR/k/+d7A/8r/
tXphf9r/Jfv/9HH7Nf9//K/v/9Bf8w/sf/B/PD5APQA9SD+Afvb3B385/EnwK/vv5K+Zv4x8y/df7b/jf85/av/X/s/iI/vf
Br6F++f7r/K+pP8d+4v4f+z/th/fP2n+S+/f4w/4P2u/IR+O/zP/A/3T9qv77/6f+p9U/yvc+22+2b4Gvc76v/qf7z+6f+A9
MH+69Ifz3+8/9H3Av5P/Ov8n/bv3C/vf/1+q/8x/1fHm/B/53/if7H4Af5r/V/9t/dP3Z/w3//+2D+k/6X+j/2v/l/1Ptu/R
f8h/zv87+TP2Efyn+of6r+9/5//tf4r///9P7y/ZH+zHsefsn9/7kOj3qa/JIo9jKLdPcrT9eGOIvdAfN9r9l3oElKLTjkSh
O4vFaU8cjEqpVbSENCyybp9aLfCqR/WZNef0UXqnqJA/Y4wJR5Bllb12h6YYG884Lz1hwfjAnO1KoZSquLDGXAICA2gCBy7r
1tsl5jilVeB3geQwF1HAU0lo9f9BtvC4KPl2ZI2OF3qOP5aAOTTcf3Mh10axV7JIL0vIQOtheyjYoQbr8gs3xDAjW5ndt9/d
u4cvyxW37VEC0klzF58z30QzZ4iMICpUPQ3OcZfdajZ8HAGmkZB6VdLsvCyt5YHrqez7VfSwP7jes1MsrgVaaCFkyaEJ5XGW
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
FWMmCdGweJQCr/6lPOlyaLaWwAD1gAAAAAAAAA==
"""


def fit_icon(path, size):
    """Any picture -> a square icon with a transparent border, as pixels."""
    try:
        image = bpy.data.images.load(str(path))
    except RuntimeError:
        raise ValueError(f"{Path(path).name} is not a picture.") from None
    try:
        if not all(image.size):
            raise ValueError(f"{Path(path).name} is not a picture.")
        big = size * 4
        scale = big / max(image.size)
        wide, high = (max(1, round(side * scale)) for side in image.size)
        image.scale(wide, high)
        pixels = np.empty(wide * high * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        pixels = pixels.reshape(high, wide, 4)
        if image.is_float:
            pixels[..., :3] = srgb(pixels[..., :3])
    finally:
        bpy.data.images.remove(image)
    square = np.zeros((big, big, 4), dtype=np.float32)
    top, left = (big - high) // 2, (big - wide) // 2
    square[top:top + high, left:left + wide] = pixels
    return half_icon(square, 4)


def half_icon(pixels, step=2):
    """Smaller version; clear pixels do not darken the edges."""
    high, wide = pixels.shape[0] // step, pixels.shape[1] // step
    pixels = pixels.copy()
    pixels[..., :3] *= pixels[..., 3:]
    pixels = pixels.reshape(high, step, wide, step, 4).mean((1, 3))
    pixels[..., :3] /= np.maximum(pixels[..., 3:], 1e-4)
    return pixels


def render_icon(objects, body, path, back=False):
    """Picture of a garment alone, from the front and slightly from above."""
    render_icons(objects, body, [(path, None)], back)


@phase("icons")
def render_icons(objects, body, jobs, back=False):
    """Pictures of one garment, [(path, prepare)]: prepare() puts the next colour on before its picture.

    One scene serves every colour, and Cycles keeps it loaded between pictures, so only the
    materials change. The graphics card renders when there is one.
    """
    scene = bpy.data.scenes.new("cp77_icon")
    world, camera = bpy.data.worlds.new("cp77_icon"), bpy.data.cameras.new("cp77_icon")
    lights, meshes, made, copies = [], [], [], []

    def put(name, data, matrix=None):
        made.append(bpy.data.objects.new(name, data))
        if matrix is not None:
            made[-1].matrix_world = matrix
        scene.collection.objects.link(made[-1])
        return made[-1]

    try:
        corners = []
        for obj in objects:  # copies without rig and shape keys: the garment at rest
            copy = put("cp77_icon", obj.data.copy(), obj.matrix_world)
            copy.shape_key_clear()
            copies.append((obj, copy))
            meshes.append(copy.data)
            co = np.empty(len(copy.data.vertices) * 3, np.float32)
            copy.data.vertices.foreach_get("co", co)
            matrix = np.array(obj.matrix_world)
            corners.append(co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
        corners = np.concatenate(corners)
        forward = np.array([0.0, -1, 0]) @ facing_turn(cyberpunk_joints(body))
        if back:
            forward = -forward
        turned = Matrix.Rotation(np.radians(22), 3, "Z") @ Vector(forward)
        eye = (turned + Vector((0, 0, 0.18))).normalized()
        view = eye.to_track_quat("Z", "Y").to_matrix()
        flat = corners @ np.array(view)
        low, high = flat.min(0), flat.max(0)
        camera.type, camera.ortho_scale = "ORTHO", float(max(high[:2] - low[:2])) * 1.06
        camera.clip_end = 20
        middle = np.array([*(low + high)[:2] / 2, high[2] + 2])
        scene.camera = put("cp77_icon", camera, Matrix.LocRotScale(
            Vector(np.array(view) @ middle), view, None))
        for (x, y, z), power in (((-0.8, 0.9, 1), 3.2), ((1, 0.2, 0.7), 1.2), ((0.6, 0.8, -0.9), 2.5)):
            light = bpy.data.lights.new("cp77_icon", "SUN")
            light.energy, light.angle = power, 0.35
            lights.append(light)
            way = view @ Vector((x, y, z))
            put("cp77_icon", light, way.to_track_quat("Z", "Y").to_matrix().to_4x4())
        scene.world = world
        world.use_nodes = True
        shade = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
        if shade:
            shade.inputs["Color"].default_value = (1, 1, 1, 1)
            shade.inputs["Strength"].default_value = 0.45
        render = scene.render
        render.engine, render.film_transparent = "CYCLES", True
        scene.cycles.device = cycles_device()
        # Twice the icon size and then halved: smooth edges at a fraction of the old cost.
        scene.cycles.samples, scene.cycles.use_adaptive_sampling = ICON_SAMPLES, True
        scene.cycles.use_denoising, scene.cycles.transparent_max_bounces = False, 24
        scene.cycles.max_bounces, scene.cycles.diffuse_bounces, scene.cycles.glossy_bounces = 6, 2, 2
        render.use_persistent_data = True
        scene.view_settings.view_transform = "Standard"
        render.resolution_x = render.resolution_y = ICON * 2
        render.resolution_percentage = 100
        render.use_compositing = render.use_sequencer = False
        render.image_settings.file_format = "PNG"
        render.image_settings.color_mode = "RGBA"
        render.use_file_extension = False
        for path, prepare in jobs:
            if prepare:
                prepare()
            for source, copy in copies:  # the colour the garment shows now
                copy.data.materials.clear()
                for material in source.data.materials:
                    copy.data.materials.append(material)
            render.filepath = str(Path(path))
            bpy.ops.render.render(write_still=True, scene=scene.name)
    finally:
        # Cycles keeps the scene loaded for the next picture; let it go before the scene is removed,
        # or it points at freed objects and Blender crashes later (seen when exporting a second time).
        try:
            scene.render.use_persistent_data = False  # frees what Cycles kept
        except Exception:
            pass
        for obj in made:
            bpy.data.objects.remove(obj)
        for mesh in meshes:
            bpy.data.meshes.remove(mesh)
        for light in lights:
            bpy.data.lights.remove(light)
        bpy.data.cameras.remove(camera)
        bpy.data.worlds.remove(world)
        bpy.data.scenes.remove(scene)


ICON_SAMPLES = 16
GPU = {"device": None, "name": ""}  # what cycles_device() found, once per session


def cycles_device():
    """'GPU' when the graphics card can render (OptiX for RTX, else CUDA, HIP, Metal or oneAPI), else 'CPU'.

    Blender's own choice in Preferences > System is used when it has one; otherwise the add-on picks
    the best card for this session.
    """
    if GPU["device"]:
        return GPU["device"]
    GPU["device"], GPU["name"] = "CPU", ""
    try:
        if not read_config()["settings"].get("gpu", True):
            return GPU["device"]
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except (KeyError, AttributeError, OSError, ValueError):
        return GPU["device"]

    def cards(kind):  # asks only this kind: asking all of them warns about missing AMD or Intel drivers
        try:
            return [d for d in prefs.get_devices_for_type(kind) if d.type == kind]
        except (AttributeError, RuntimeError, TypeError):
            try:
                prefs.refresh_devices()
            except (AttributeError, RuntimeError):
                pass
            return [d for d in prefs.devices if d.type == kind]

    chosen = getattr(prefs, "compute_device_type", "NONE")
    if chosen != "NONE" and any(d.use and d.type == chosen for d in cards(chosen)):
        GPU["device"] = "GPU"
        GPU["name"] = ", ".join(d.name for d in prefs.devices if d.use and d.type == chosen)
        return GPU["device"]
    kinds = ("METAL",) if sys.platform == "darwin" else ("OPTIX", "CUDA", "HIP", "ONEAPI")
    for kind in kinds:
        try:
            prefs.compute_device_type = kind
        except (TypeError, ValueError):
            continue
        found = cards(kind)
        if found:
            for device in prefs.devices:
                device.use = device.type == kind
            GPU["device"], GPU["name"] = "GPU", ", ".join(d.name for d in found)
            return GPU["device"]
    try:
        prefs.compute_device_type = chosen
    except (TypeError, ValueError):
        pass
    return GPU["device"]


def render_device():
    """GPU when there is a card that can render, else the processor."""
    return cycles_device()


def save_icon(project, pixels, raw, target, name):
    """Write an icon as .png and .xbm, for 4K and for 1080p. Returns warnings."""
    raw.mkdir(parents=True, exist_ok=True)
    paths = [raw / f"{name}.png", raw / f"{name}_1080p.png"]
    for path, picture in zip(paths, (pixels, half_icon(pixels))):
        write_picture(picture, path, True)
        project["written"].append(path)
    return make_xbm(
        project, paths, ("TEXG_Generic_UI", "TRF_TrueColor", "TCM_QualityColor", "true"), target,
        XbmImportArgs__GenerateMipMaps="false", XbmImportArgs__IsStreamable="false",
        XbmImportArgs__PremultiplyAlpha="true")


ICON_ROW = 8


def atlas_chunk(project, folder, name, parts, size):
    """Contents of an .inkatlas; the icons stand in rows of eight, starting at the top left."""
    wide, high = min(len(parts), ICON_ROW), (len(parts) - 1) // ICON_ROW + 1

    def slot(suffix, size):
        entries = []
        for number, part in enumerate(parts):
            row, column = divmod(number, ICON_ROW)
            entries.append({
                "$type": "inkTextureAtlasMapper",
                "clippingRectInPixels": {
                    "$type": "Rect", "bottom": (row + 1) * size, "left": column * size,
                    "right": (column + 1) * size, "top": row * size},
                "clippingRectInUVCoords": {
                    "$type": "RectF", "Bottom": (row + 1) / high, "Left": column / wide,
                    "Right": (column + 1) / wide, "Top": row / high},
                "partName": cname(part)})
        return {"$type": "inkTextureSlot", "parts": entries, "slices": [],
                "texture": {**resource(game_path(project, folder / f"{name}{suffix}.xbm")),
                            "Flags": "Soft"}}

    return {"$type": "inkTextureAtlas", "activeTexture": "StaticTexture",
            "isSingleTextureMode": 1, "parts": [], "slices": [],
            "slots": {"Elements": [slot("", size), slot("_1080p", size // 2)]},
            "textureResolution": "UltraHD_3840_2160"}


@phase("icons")
def garment_icons(project, garment, objects, body, item, slot, looks):
    """Icons of one garment in all colours: renders, or the chosen picture for the first."""
    chosen, lines, source = bpy.path.abspath(garment.cp77_icon.strip()), [], "rendered"
    wide, high = min(len(looks), ICON_ROW), (len(looks) - 1) // ICON_ROW + 1
    sheet = np.zeros((high * ICON, wide * ICON, 4), dtype=np.float32)
    pictures = {}
    if chosen:
        try:
            pictures[0], source = fit_icon(chosen, ICON), Path(chosen).name
        except ValueError as error:
            lines.append(f"  Warning: the icon is rendered instead: {error}")
    with tempfile.TemporaryDirectory(prefix="cp77_icon_") as work:
        jobs = [(Path(work) / f"icon_{number}.png",
                 (lambda color=look["color"]: show_color(garment, color)))
                for number, look in enumerate(looks) if number not in pictures]
        if jobs:
            render_icons([o for o in objects if not o.get("cp77_sheer")], body, jobs, back=slot == "Back")
        for path, _prepare in jobs:
            pictures[int(path.stem.split("_")[1])] = fit_icon(path, ICON)
    for number in range(len(looks)):
        row, column = divmod(number, ICON_ROW)  # pixels start at the bottom
        row = high - 1 - row
        sheet[row * ICON:(row + 1) * ICON, column * ICON:(column + 1) * ICON] = pictures[number]
    show_color(garment, looks[0]["color"])
    lines += save_icon(project, sheet, in_project(project, "raw", item),
                       in_project(project, "archive", item), f"{item}_icon")
    return [*lines, f"  {len(looks)} icons" if len(looks) > 1 else f"  icon: {source}"]


def read_state(root):
    """What the add-on remembers about a project: its names, store and garments."""
    path = Path(root) / "blender" / "project.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def write_state(project, config):
    """Remember the garments, including those of earlier exports that still exist."""
    saved = config["settings"]
    state = read_state(project["root"])
    items = {**state.get("items", {}), **project["made"]}
    state = {**{k: saved.get(k, "") for k in ("mod_name", "line_name", "author", "appearance",
                                              "store_name", "store_icon", "store_link")},
             "store_mode": saved.get("store_mode", "OWN"),
             "prefix": saved.get("prefix", PREFIX),
             "ids": [{k: p[k] for k in ("tag", "parts")} for p in (*earlier_names(project), project)],
             "items": {k: v for k, v in items.items()
                       if any(item_id(p, k)[1].is_file() or in_project(p, "raw", k).is_dir()
                              for p in (project, *earlier_names(project)))},
             "stores": state.get("stores", []),
             "header": project.get("header") or state.get("header")}
    return save_state(project, state)


def save_state(project, state):
    path = project["root"] / "blender" / "project.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")
    return state


def saved_stores(config):
    return [entry for entry in config.get("stores", ()) if entry.get("name")]


def find_store(config, name):
    """A saved store with this name; capitals and spaces around it do not matter."""
    wanted = " ".join(name.split()).casefold()
    return next((e for e in saved_stores(config)
                 if " ".join(e["name"].split()).casefold() == wanted), None)


def save_store(name, icon, **more):
    """Remember a store, so other mods can use it. more: its ID ('words', 'shown', 'folder'),
    'link' of its own mod on Nexus. Returns its entry."""
    config = read_config()
    entry = find_store(config, name)
    if not entry:
        entry = {"name": " ".join(name.split())}
        config["stores"] = [*saved_stores(config), entry]
    entry["icon"] = icon
    entry.update({k: v for k, v in more.items() if v not in (None, "")})
    write_config(config)
    return entry


def found_stores(config):
    """Stores made by this add-on in your other projects and in the game folder, which a mod can
    put its items in: [{'name', 'words', 'folder', 'where'}]. Shops made by hand are left out,
    because their list of items cannot be added to."""
    saved, found, seen = config["settings"], [], set()
    places = []
    try:
        places.append((project_root(config).parent, "*/source/resources/r6/scripts/*/*_store.reds"))
    except (KeyError, ValueError, OSError):
        pass
    game = game_folder(saved.get("game", "")) if saved.get("game") else None
    if game:
        places.append((game, "r6/scripts/**/*_store.reds"))
    for base, pattern in places:
        try:
            scripts = sorted(base.glob(pattern))
        except OSError:
            continue
        for script in scripts:
            try:
                text = script.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            shop = re.search(r'GetStringArray\(t"(\w+)Shop\.Inventory"\)', text)
            shown = re.search(r'AddStore\(\s*n"\w+",\s*"([^"]*)"', text)
            words = script.stem[:-len("_store")].split("_")
            if not shop or not shown or "".join(w.capitalize() for w in words) != shop[1]:
                continue
            if tuple(words) in seen:
                continue
            seen.add(tuple(words))
            mine = "source" in script.parts
            found.append({"name": shown[1], "words": words, "folder": script.parent.name,
                          "where": script.parents[5].name if mine else "game"})
    return found


def store_info(project, config):
    """Name, icon and ID of the store. The same name gives the same ID in every mod."""
    saved = config["settings"]
    name, icon = saved.get("store_name", "").strip(), saved.get("store_icon", "").strip()
    known = find_store(config, name) if name else None
    if known:
        name, icon = known["name"], icon or known.get("icon", "")
    name = with_prefix(saved, " ".join((name or saved["mod_name"]).split()))
    name = name.replace("\\", "/").replace('"', "'")
    words = re.findall("[a-z0-9]+", name.lower())
    if not words or not name.isascii():  # letters that an ID cannot hold
        words.append("x" + hashlib.sha1(name.casefold().encode()).hexdigest()[:8])
    if known and known.get("words"):  # the ID it was made with, also if the prefix changed since
        words, name = list(known["words"]), known.get("shown", name)
    return {"name": name, "icon": icon, "words": words,
            "folder": (known or {}).get("folder") or project["tag"] or "atelier_stores",
            "link": (known or {}).get("link", "")}


def store_places(project, store):
    """Files of a store: script, list of this mod's items, folders for .png and .xbm.

    The script and the icon have the same path in every mod with this store, so they simply
    replace each other. The items of all these mods are collected by TweakXL.
    """
    stem, folder = "_".join(store["words"]), store["folder"]
    resources, root = project["root"] / "source" / "resources" / "r6", project["root"] / "source"
    own = "_".join([project["tag"], *project["parts"][1:]] if project["tag"] else project["parts"])
    return (resources / "scripts" / folder / f"{stem}_store.reds",
            resources / "tweaks" / folder / f"{own}_atelier.yaml",
            *(root / kind / folder.lower() / "stores" / stem for kind in ("raw", "archive")))


def remove_store(project, store=None):
    """Delete the files of a store; without 'store' those from before version 4.8."""
    if store:
        script, listed, raw, folder = store_places(project, store)
    else:
        name = project["tag"] or project["parts"][0]
        stem = "_".join([name, *project["parts"][1:]])
        script = (project["root"] / "source" / "resources" / "r6" / "scripts" / name
                  / f"{stem}_atelier.reds")
        listed, raw, folder = script, *(in_project(project, k, "store") for k in ("raw", "archive"))
    for path in (script, listed, folder / "store_icon.inkatlas",
                 *(where / f"store_icon{size}.{kind}" for size in ("", "_1080p")
                   for where, kind in ((raw, "png"), (folder, "xbm")))):
        if path.is_file() and may_write(project, path):
            path.unlink()
        clear_folders(path.parent)


def clear_folders(folder):
    """Delete a folder and the ones around it while they are empty."""
    while folder.is_dir() and folder.name not in (
            "archive", "raw", "tweaks", "scripts", "resources") and not any(folder.iterdir()):
        folder.rmdir()
        folder = folder.parent


def file_header(project, state):
    """The header that this WolvenKit writes in its .json files."""
    header = project.get("header") or state.get("header")
    if not header:
        source = game_files(project, (ROOT_ENTITY,))[0]
        with tempfile.TemporaryDirectory(prefix="cp77_header_") as work:
            _failed, said = run_cli(project["cli"], "convert", "serialize", source, "-o", work)
            text = Path(work) / f"{source.name}.json"
            if not text.is_file():
                raise ValueError(f"The game files could not be opened: {said}")
            header = json.loads(text.read_text(encoding="utf-8-sig"))["Header"]
    project["header"] = state["header"] = header
    return header


def store_items(project, state):
    """[(item, price)] of the mod: from the add-on, and from .yaml files made by hand."""
    items = {item_id(project, item)[0] + (f"_{suffix}" if suffix else ""): int(info.get("price", 0))
             for item, info in state.get("items", {}).items()
             if item_id(project, item)[1].is_file() for suffix in info.get("suffixes", [""])}
    tweaks = project["root"] / "source" / "resources" / "r6" / "tweaks"
    for path in sorted([*tweaks.rglob("*.yaml"), *tweaks.rglob("*.yml")]):
        if path.name.endswith("_atelier.yaml"):
            continue
        text = path.read_text(encoding="utf-8-sig", errors="ignore")
        for found in re.finditer(r"(?m)^Items\.([A-Za-z0-9_]+):[ \t]*(?:#.*)?$", text):
            block = re.split(r"(?m)^\S", text[found.end():], maxsplit=1)[0]
            if re.search(r"(?m)^\s+\$base:|^\s+entityName:", block):
                items.setdefault(found[1], 1000)
    return list(items.items())


def store_stamp(pixels):
    """Says which picture a finished icon was made from."""
    return hashlib.sha1(np.round(np.asarray(pixels) * 255).astype(np.uint8).tobytes()).hexdigest()


def store_files(folder):
    return [folder / name for name in
            ("store_icon.inkatlas", "store_icon.xbm", "store_icon_1080p.xbm")]


def make_store_icon(project, pixels, raw, folder, atlas):
    lines = save_icon(project, pixels, raw, folder, "store_icon")
    with tempfile.TemporaryDirectory(prefix="cp77_store_") as work:
        text = Path(work) / f"{atlas.name}.json"
        text.write_text(json.dumps({"Header": project["header"], "Data": {
            "Version": 195, "BuildVersion": 0, "EmbeddedFiles": [], "RootChunk": atlas_chunk(
                project, folder, "store_icon", ["slot_01"], STORE_ICON)}}), encoding="utf-8")
        _failed, said = run_cli(project["cli"], "convert", "deserialize", text, "-o", work)
        if not (Path(work) / atlas.name).is_file():
            raise ValueError(f"{atlas.name} was not created: {said}")
        shutil.copy2(Path(work) / atlas.name, atlas)
    project["written"].append(atlas)
    return lines


def make_store_mod(config):
    """The store alone as its own mod (script and icon, no clothing), for example to put on Nexus
    as the shop of all your mods. Its items come from the mods that use it. Returns (zip, lines)."""
    saved = config["settings"]
    if not saved.get("store_name", "").strip():
        raise ValueError("Type or choose the name of the store first (Mod > Store > Name).")
    base = open_project(config)
    if base["problem"]:
        raise ValueError(base["problem"])
    store = store_info(base, config)
    stem = "_".join(store["words"])
    root = project_root(config).parent / f"{stem}_store"
    for part in ("archive", "raw", "resources"):
        (root / "source" / part).mkdir(parents=True, exist_ok=True)
    version = saved.get("version", "").strip() or "1.0.0"
    if not any(root.glob("*.cpmodproj")):
        tags = {"Name": stem, "ModName": stem, "Author": saved.get("author", "").strip(), "Version": version}
        body = "".join(f"  <{tag}>{escape(text)}</{tag}>\n" for tag, text in tags.items())
        (root / f"{stem}.cpmodproj").write_text(
            f'<?xml version="1.0" encoding="utf-8"?>\n<CP77Mod>\n{body}</CP77Mod>\n', encoding="utf-8")
    project = {**base, "root": root, "written": [], "made": {}, "meshes": [], "spawn": [], "wanted": []}
    state = read_state(root)
    if base.get("header") or read_state(base["root"]).get("header"):
        project["header"] = base.get("header") or read_state(base["root"])["header"]
    file_header(project, state)
    save_state(project, state)
    store_saved = dict(saved, store_mode="OWN")
    lines = make_store(project, {**config, "settings": store_saved}, state, own_mod=True)
    shutil.rmtree(root / "packed", ignore_errors=True)
    packed = pack_mod(project)
    if project["game"]:
        install_mod(project, packed)
        lines.append("  Installed in the game.")
    folder = root / "release"
    folder.mkdir(exist_ok=True)
    target = folder / f"{stem} {re.sub('[^0-9A-Za-z._-]', '_', version)}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as out:
        for path in sorted(packed.rglob("*")):
            if path.is_file():
                out.write(path, path.relative_to(packed).as_posix())
    save_store(saved["store_name"], store["icon"], words=store["words"], shown=store["name"],
               folder=store["folder"], link=saved.get("store_link", "").strip(), own_mod=True)
    return target, lines


def make_store(project, config, state, own_mod=False):
    """A shop with all garments of the mod for Virtual Atelier. Returns report lines."""
    saved, store = config["settings"], store_info(project, config)
    items = [] if own_mod else store_items(project, state)
    wanted = own_mod or (saved.get("atelier", DEFAULTS["atelier"]) and items)
    for old in (project, *earlier_names(project)):
        remove_store(old)
        for used in state.get("stores", ()):
            if not wanted or store_places(old, used) != store_places(project, store):
                remove_store(old, used)
    state["stores"] = [{k: store[k] for k in ("words", "folder")}] if wanted else []
    if wanted:
        file_header(project, state)
    save_state(project, state)
    if not wanted:
        return []
    join = saved.get("store_mode", "OWN") == "JOIN"
    if saved.get("store_name", "").strip():
        save_store(saved["store_name"], store["icon"], words=store["words"], shown=store["name"],
                   folder=store["folder"], link=saved.get("store_link", "").strip(),
                   project=None if join else str(project["root"]))
    elif join:
        raise ValueError("Choose the store that already exists (Mod > Store > Name).")
    script, listed, raw, folder = store_places(project, store)
    atlas = folder / "store_icon.inkatlas"
    project["written"], lines = [], []
    if join:  # only the list of items: the script and the icon come with the mod that has the store
        for path in (script, *store_files(folder), *(raw / f"store_icon{size}.png" for size in ("", "_1080p"))):
            if path.is_file() and may_write(project, path):
                path.unlink()
                clear_folders(path.parent)
        number = "".join(word.capitalize() for word in store["words"]) + "Shop"
        entries = "".join(f"    - !append-once Items.{uid}\n" for uid, _price in items)
        listed.parent.mkdir(parents=True, exist_ok=True)
        listed.write_text(f"{number}.Inventory:\n  $type: array:String\n  $value:\n{entries}"
                          + "".join(f"Items.{uid}.atelierPrice: {price}\n" for uid, price in items),
                          encoding="utf-8")
        project["written"].append(listed)
        mark_made(project, project["written"])
        return ["", f"Virtual Atelier store '{store['name']}' (already made), {len(items)} items of this "
                    "mod added to it", "  players also need the mod that has the store"]
    pixels, chosen = None, bpy.path.abspath(store["icon"])
    if chosen:
        try:
            pixels = fit_icon(chosen, STORE_ICON)
        except ValueError as error:
            lines.append(f"  Warning: the standard store icon is used: {error}")
    if pixels is None:
        with tempfile.TemporaryDirectory(prefix="cp77_icon_") as work:
            picture = Path(work) / "store.webp"
            picture.write_bytes(base64.b64decode(STORE_PICTURE))
            pixels = fit_icon(picture, STORE_ICON)
    # The shop itself is made once. Later exports, also of other mods, use the same files.
    ready = config_folder() / "stores" / store["folder"] / "_".join(store["words"])
    stamp, note = store_stamp(pixels), ready / "made.txt"
    known = note.is_file() and note.read_text(encoding="utf-8") == stamp and all(
        path.is_file() for path in store_files(ready))
    if known:
        folder.mkdir(parents=True, exist_ok=True)
        for path in store_files(ready):
            if may_write(project, folder / path.name):
                shutil.copy2(path, folder / path.name)
                project["written"].append(folder / path.name)
    else:
        lines += make_store_icon(project, pixels, raw, folder, atlas)
        ready.mkdir(parents=True, exist_ok=True)
        for path in store_files(folder):
            shutil.copy2(path, ready / path.name)
        note.write_text(stamp, encoding="utf-8")
    number = "".join(word.capitalize() for word in store["words"]) + "Shop"
    made = f'''// Made by CP77 DAZ Bridge. Without Virtual Atelier this file does nothing.
// Every mod with this store has the same file. TweakXL collects the items of all of them.
@if(ModuleExists("VirtualAtelier.Systems"))
@addMethod(gameuiInGameMenuGameController)
protected cb func Register{number}(event: ref<VirtualShopRegistration>) -> Bool {{
  let listed: array<String> = TweakDBInterface.GetStringArray(t"{number}.Inventory");
  let items: array<String>;
  let prices: array<Int32>;
  let qualities: array<String>;
  for item in listed {{
    let id: TweakDBID = TDBID.Create(item);
    if IsDefined(TweakDBInterface.GetItemRecord(id)) {{
      ArrayPush(items, item);
      ArrayPush(prices, TweakDBInterface.GetInt(id + t".atelierPrice", 0));
      ArrayPush(qualities, "Legendary");
    }};
  }};
  if ArraySize(items) > 0 {{
    event.AddStore(
      n"{number}",
      "{store["name"]}",
      items,
      prices,
      r"{game_path(project, atlas).replace(chr(92), "/")}",
      n"slot_01",
      qualities
    );
  }};
}}
'''
    entries = "".join(f"    - !append-once Items.{uid}\n" for uid, _price in items)
    tweaks = (f"{number}.Inventory:\n  $type: array:String\n  $value:\n{entries}"
              + "".join(f"Items.{uid}.atelierPrice: {price}\n" for uid, price in items))
    for path, text in ((script, made), *(() if own_mod else ((listed, tweaks),))):
        if may_write(project, path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            project["written"].append(path)
        else:
            lines.append(f"  kept your own changes in {path.name}")
    mark_made(project, project["written"])
    if own_mod:
        return ["", f"Virtual Atelier store '{store['name']}' as its own mod: the script and the icon, "
                    "no items. The items come from the mods that use this store"]
    return ["", f"Virtual Atelier store '{store['name']}', {len(items)} items of this mod",
            *(["  the store was already made, so only its list of items was updated"]
              if known else []), *lines]


def may_write(project, path):
    """False when somebody changed the file after the add-on made it."""
    made = project["root"] / "blender" / "made.json"
    known = json.loads(made.read_text(encoding="utf-8")) if made.is_file() else {}
    key = path.relative_to(project["root"]).as_posix()
    return not path.is_file() or known.get(key) == hashlib.sha1(path.read_bytes()).hexdigest()


def mark_made(project, paths):
    made = project["root"] / "blender" / "made.json"
    made.parent.mkdir(exist_ok=True)
    known = json.loads(made.read_text(encoding="utf-8")) if made.is_file() else {}
    for path in paths:
        known[path.relative_to(project["root"]).as_posix()] = (
            hashlib.sha1(path.read_bytes()).hexdigest())
    made.write_text(json.dumps(known, indent=1), encoding="utf-8")


def item_id(project, item):
    """Name of the item in the game and its two text files."""
    # 'maskini_top' already contains the mod name, so it is not repeated
    tag, parts = project["tag"], project["parts"]
    if tag:
        item = item.removeprefix(f"{parts[0]}_")
        uid = "_".join([tag, *(p for p in parts[1:] if not item.startswith(p)), item])
    else:
        uid = "_".join([*(p for p in parts if not item.startswith(p)), item])
    folder = project["root"] / "source" / "resources"
    return (uid, folder / "r6" / "tweaks" / (tag or parts[0]) / f"{uid}.yaml",
            folder / f"{uid}.archive.xl")


def sweep(project, item, wanted=()):
    """Delete files of an item that the add-on made earlier and that are no longer needed."""
    made = project["root"] / "blender" / "made.json"
    if not made.is_file():
        return
    known = json.loads(made.read_text(encoding="utf-8"))
    folders = [in_project(project, kind, item) for kind in ("archive", "raw")]
    for key in list(known):
        path = project["root"] / key
        ours = path in item_id(project, item)[1:] or any(f in path.parents for f in folders)
        if not ours or path in wanted:
            continue
        if may_write(project, path):  # files that somebody changed stay
            path.unlink(missing_ok=True)
        del known[key]
    made.write_text(json.dumps(known, indent=1), encoding="utf-8")
    for folder in folders:
        clear_folders(folder / "textures")
        clear_folders(folder)
    clear_folders(item_id(project, item)[1].parent)


def serialized(cli, sources):
    """The game files as JSON. They never change, so WolvenKit reads them once and the JSON is kept."""
    folder = config_folder() / "cache"
    folder.mkdir(parents=True, exist_ok=True)

    def place(path):
        info = Path(path).stat()
        key = f"{Path(path).resolve()}|{info.st_size}|{info.st_mtime_ns}|{WOLVENKIT_STAMP}"
        return folder / f"{Path(path).name}.{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"

    missing = [path for path in sources if not place(path).is_file()]
    if missing:
        with tempfile.TemporaryDirectory(prefix="cp77_json_") as work:
            _failed, said = run_cli(cli, "convert", "serialize", *missing, "-o", work)
            for path in missing:
                text = Path(work) / f"{Path(path).name}.json"
                if not text.is_file():
                    raise ValueError(f"The game files could not be opened: {said}")
                shutil.copy2(text, place(path))
    return [json.loads(place(path).read_text(encoding="utf-8-sig")) for path in sources]


WOLVENKIT_STAMP = "1"  # raise when the JSON layout of WolvenKit changes


@phase("WolvenKit")
def make_item(project, item, title, slot, meshes, looks, tags):
    """Everything the game needs to know the garment as an item (ArchiveXL and TweakXL)."""
    label, area, prefix, _use = SLOTS[slot]
    base = AREAS[area]
    folder = in_project(project, "archive", item)
    uid, yaml, xl = item_id(project, item)
    key_name, title = uid.lower(), with_prefix(project["saved"], title)
    for look in looks:
        end = f"_{look['suffix']}" if look["suffix"] else ""
        look["uid"], look["key"] = uid + end, key_name + end
        look["title"] = f"{title} {look['label']}".strip()
    # With several colours ArchiveXL takes the appearance from the name after the '!'.
    shown = "*{variant}" if len(looks) > 1 else looks[0]["appearance"]
    files = {"root": f"{item}_root.ent", "app": f"{item}.app", "entity": f"{item}_mesh.ent",
             "factory": f"{item}_factory.csv", "texts": f"{item}_texts.json",
             "icon": f"{item}_icon.inkatlas"}
    files = {key: folder / name for key, name in files.items()}
    paths = {key: game_path(project, path) for key, path in files.items()}
    # Several bodies: ArchiveXL picks the file, and falls back to base_body.
    # A long JADE skirt has a second mesh (item_jade2_body), because its bones do not fit in one.
    second = [m for m in meshes if f"{item}_jade2_" in m.name]
    meshes = [m for m in meshes if m not in second]
    mesh, dynamic = meshes[0], len(meshes) > 1

    def place(own, middle=""):
        if not dynamic:
            return game_path(project, own[0])
        spare = folder / f"{item}{middle}_base_body.mesh"
        if not any(m.name == spare.name for m in own):
            shutil.copy2(own[0], spare)
            project["written"].append(spare)
        return "*" + game_path(project, folder / f"{item}{middle}_{{body}}.mesh")
    mesh = place(meshes)
    extra = place(second, "_jade2") if second else None
    physics = (project.get("physics") or {}).get(item)

    sources = game_files(project, (ROOT_ENTITY, APP_FILE, MESH_ENTITY))
    with tempfile.TemporaryDirectory(prefix="cp77_item_") as work:
        work = Path(work)
        data = item_data(*serialized(project["cli"], sources),
                         paths, key_name, looks, prefix, mesh, dynamic, shown, tags,
                         atlas_chunk(project, folder, f"{item}_icon", [l["appearance"] for l in looks],
                                     ICON), extra=extra, physics=physics)
        project["header"] = data["root"]["Header"]
        out = work / "out"
        out.mkdir()
        for key, content in data.items():
            (work / f"{files[key].name}.json").write_text(json.dumps(content), encoding="utf-8")
        _failed, said = run_cli(project["cli"], "convert", "deserialize",
                                *(work / f"{path.name}.json" for path in files.values()),
                                "-o", out)
        for path in files.values():
            made = out / path.name
            if not made.is_file() or not made.stat().st_size:
                raise ValueError(f"{path.name} was not created: {said}")
        files["yaml"], files["xl"] = yaml, xl
        (out / files["yaml"].name).write_text("".join(f"""Items.{look["uid"]}:
  $base: Items.Generic{base}Clothing
  entityName: {key_name}_factory
  appearanceName: {key_name}_!{look["appearance"]}
  displayName: LocKey#{look["key"]}_name
  localizedDescription: LocKey#{look["key"]}_text
  icon:
    atlasResourcePath: {paths["icon"]}
    atlasPartName: {look["appearance"]}
  quality: Quality.Legendary
  appearanceSuffixes: []
  statModifiers:
    - !append Quality.IconicItem
    - !append Character.ScaleToPlayerLevel
  statModifierGroups:
    - !append-once Items.IconicQualityRandomization
  placementSlots:
    - !append-once OutfitSlots.{slot}
""" for look in looks), encoding="utf-8")
        (out / files["xl"].name).write_text(f"""factories:
  - {paths["factory"]}
localization:
  onscreens:
    en-us: {paths["texts"]}
""", encoding="utf-8")
        kept = []
        for path in files.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            if may_write(project, path):
                shutil.copy2(out / path.name, path)
                project["written"].append(path)
            else:
                kept.append(path.name)
            project["wanted"].append(path)
    project["spawn"] += [f'Game.AddToInventory("Items.{look["uid"]}")' for look in looks]
    return [*(f"  item Items.{look['uid']}, slot: {label}" for look in looks),
            *([f"  kept your own changes in {', '.join(kept)}"] if kept else [])]


@phase("WolvenKit")
def pack_mod(project):
    """Pack the project to a .archive. Returns the folder with all files of the mod."""
    _failed, said = run_cli(project["cli"], "build", project["root"])
    packed = project["root"] / "packed"
    if not any(packed.glob("archive/pc/mod/*.archive")):
        raise ValueError(f"The mod could not be packed: {said}")
    return packed


def store_in_use(game, name):
    """True for the script of a store that another installed mod still puts items in."""
    path = game / name
    if not name.endswith("_store.reds") or not path.is_file():
        return False
    found = re.search(r'GetStringArray\(t"(\w+\.Inventory)"', path.read_text(encoding="utf-8"))
    return bool(found) and any(
        found[1] in tweak.read_text(encoding="utf-8", errors="ignore")
        for tweak in (game / "r6" / "tweaks").rglob("*_atelier.yaml"))


def install_mod(project, packed):
    """Copy the packed mod to the game and remove files of an earlier version."""
    if not project["game"]:
        raise ValueError("Set the game folder to install the mod.")
    files = [path.relative_to(packed) for path in packed.rglob("*") if path.is_file()]
    record = project["root"] / "blender" / "installed.json"
    before = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else []
    now = [path.as_posix() for path in files]
    try:
        for path in files:
            target = project["game"] / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(packed / path, target)
        for old in sorted(set(before) - set(now), reverse=True):  # tweaks before scripts
            if not store_in_use(project["game"], old):
                (project["game"] / old).unlink(missing_ok=True)
    except PermissionError as error:
        raise ValueError(f"{Path(error.filename or '').name} is in use. "
                         "Close the game and try again.") from None
    record.parent.mkdir(exist_ok=True)
    record.write_text(json.dumps(now, indent=1), encoding="utf-8")
    return now


@phase("fitting")
def open_item(item, fix, body, key, options, shapes=None, quick=False, hosts=(), keep=None):
    """Garment sent by DAZ -> Cyberpunk collection, ready to tweak.
    hosts: [(base, shape)] of garments this one is attached to; keep: gets this one's (base, shape)."""
    turn = facing_turn(cyberpunk_joints(body))
    skin, tris = body_geometry(body)
    obj = build_item(item, fix, Surface(skin @ turn.T, tris), shapes,
                     options["shape"] if options["auto_fit"] else "DIRECT")
    keep_daz_shape(obj, item, fix)
    base = item_base(item, fix)
    if base is not None and len(base) == len(obj.data.vertices):
        co = np.empty(len(base) * 3)
        obj.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        moved = co
        for host_base, host_shape in hosts:
            moved = ride_along(base, moved, obj.data, host_base, host_shape, Surface(skin @ turn.T, tris))
        if moved is not co:
            obj.data.vertices.foreach_set("co", moved.ravel())
            obj.data.update()
            obj.data["cp77_fit"] = (obj.data.get("cp77_fit", "") + ". Kept on the garment it is attached to"
                                    ).lstrip(". ")
        if keep is not None:
            keep[:] = [(base, moved.copy())]
    name, fitted = safe_name(obj.name), obj.data.get("cp77_fit")
    garment, info = convert_garments([obj], body, options)
    bpy.data.objects.remove(obj)
    garment["cp77_auto"] = True
    label_garment(garment, name, unquote(item["label"]))
    garment["cp77_daz_label"] = unquote(item["label"])
    if hasattr(garment, "cp77_title"):
        garment.cp77_title = friendly_title(garment["cp77_daz_label"], garment)
    garment["cp77_body_key"] = key
    preview_look(garment)
    if quick:  # live preview: the pose test takes too long
        return garment, [f"  {info['parts']} submeshes, {info['after']} vertices"]
    before, after, _moved = pose_test(
        body_meshes(garment), body, options["repair"] and options["auto_fit"], options["loosen"])
    lines = [f"  {info['parts']} submeshes, {info['after']} vertices"
             f"{' (simplified from %d)' % info['before'] if info['before'] > info['after'] * 1.05 else ''}, "
             f"{info['inside']} points poke through at rest, {sum(after.values())} in motion "
             f"(was {sum(before.values())})"]
    if fitted:
        lines.append(f"  {fitted}")
    return garment, lines


def finish_item(garment, body, config, folder, project=None):
    """Finish weights, GarmentSupport and textures, then export. Returns (report, ok)."""
    options = options_of(config)
    KIND["now"] = garment_kind(garment)
    name = garment.get("cp77_item") or re.sub("_CP77.*$", "", garment.name)
    if project:
        name = name.lower()  # the game only knows lower-case paths
        project["written"], project["wanted"] = [], []
    target = folder / name
    target.mkdir(parents=True, exist_ok=True)
    objects = body_meshes(garment)
    key = garment.get("cp77_body_key")
    lines = refresh_neck(garment, objects, body, config["bodies"].get(key, {}), options)
    filled = tidy_weights(objects, {b.name for b in armature_of(garment).data.bones})
    if filled:
        lines.append(f"  {filled} vertices without weights were filled from neighbours")
    if options["support"]:
        note = add_garment_support(objects, body, options["support_offset"],
                                   presses_of(garment, options), garment.cp77_squeeze)
        if note:
            lines.append(note)
    if project:
        sync_colors(garment)
        visible = garment.cp77_color
        colors = [c for c in garment.cp77_colors if c.use] or [garment.cp77_colors[visible]]
        slot = garment.cp77_outfit_slot
        slot = guess_slot(garment.cp77_title or name, objects) if slot == "AUTO" else slot
        try:
            undo, notes, tags = bend_feet(garment, objects, body, slot, project)
            if slot in COVER_GENITALS:  # else they poke through tight underwear and pants
                tags = [*tags, "hide_Genitals"]
            with undo:
                objects, extra = add_sheer(garment, objects, colors, lines, project, body)
                try:
                    return finish_project(garment, body, config, target, project, name, objects,
                                          lines + notes, slot, tags, colors)
                finally:
                    for obj in extra:
                        mesh = obj.data
                        bpy.data.objects.remove(obj)
                        bpy.data.meshes.remove(mesh)
        finally:
            if visible < len(garment.cp77_colors):
                show_color(garment, garment.cp77_colors[visible])
                pick_color(garment, visible)
    return export_parts(garment, body, config, target, None, name, objects, lines, None, None, None, None)


def finish_project(garment, body, config, target, project, name, objects, lines, slot, tags,
                   colors):
    """All colours of one garment -> textures, meshes and item files."""
    looks = [{"garment": garment, "color": color, "suffix": suffix, "label": label,
              "appearance": suffix or project["appearance"]}
             for color, suffix, label in color_files(colors)]
    if len(looks) == 1:
        looks[0]["label"] = ""  # nothing to tell apart
    materials, notes = mod_materials(
        project, name, objects, int(options_of(config)["texture_size"]), looks)
    lines = lines + notes
    show_color(garment, looks[0]["color"])
    if project["cli"]:
        lines += import_textures(project, name, materials)
    return export_parts(garment, body, config, target, project, name, objects, lines, slot, tags,
                        materials, looks)


def export_parts(garment, body, config, target, project, name, objects, lines, slot, tags,
                 materials, looks):
    """The .glb for every body, and for a mod also the .mesh and the item. Returns (report, ok)."""
    options, good = options_of(config), True
    key = garment["cp77_body_key"]
    profile = body_profile(config, key)
    jade = None
    if garment.cp77_jade != "NONE":
        jade = jade_module(config, garment.cp77_jade)
        if garment.get("cp77_jade_done") != garment.cp77_jade:
            count, share = use_jade(garment, body, jade, options.get("weight_smooth", 4))
            lines.append(f"  JADE {jade['label']}: {count} cloth bones, {share:.0%} of the vertices move with "
                         "the cloth")
    if project:
        project.setdefault("physics", {})[name] = (
            {k: jade[k] for k in ("name", "rig", "graph")} if jade else None)
    for number, part in enumerate(objects):
        slots = part.data.materials
        material = slots[0].get("cp77_name", slots[0].name) if slots and slots[0] else "-"
        lines.append(f"  submesh_{number:02d} = material {material}")
    if not project and options["textures"]:
        saved, notes = export_textures(objects, target / "textures", int(options["texture_size"]))
        lines.append(f"  {saved} textures")
        lines += [f"  {line}" for line in notes if "missing" in line or "transparency" in line]
    if project:
        title = garment.cp77_title.strip() or name.replace("_", " ")
        project["meshes"] = []
    # During a build, WolvenKit's part runs on its own thread while Blender goes on with the next garment.
    background, todo = bool(project and project["cli"] and project.get("async_cli")), []
    outputs = [(profile["code"], garment, body, profile["template"])]
    if options["all_bodies"]:
        for other_key, other in config["bodies"].items():
            if other_key == key:
                continue
            other_body = body_of(other)
            made, left = make_variant(garment, body, other_body, other["code"], options)
            made["cp77_variant"] = True
            other_body.hide_viewport = True
            lines.append(f"  version for {other['label']}: {left} points poke through")
            outputs.append((other["code"], made, other_body, other["template"]))
    for code, collection, shape, template in outputs:
        errors, warnings = check_garment(collection, shape)
        lines += [f"  Warning ({code}): {w}" for w in warnings]
        if errors:
            good = False
            lines += [f"  ERROR ({code}): {e}" for e in errors]
            continue
        path = target / f"{name}_{code}.glb"
        if project:
            path.unlink(missing_ok=True)  # made again on every build, so no backup is needed
        if jade:
            pieces = jade_exports(collection, jade, target, name, code, garment.get("cp77_jade_split"))
        else:
            export_garment(bpy.context, collection, path)
            pieces = [(path, None)]
        if collection is not garment:
            collection.hide_viewport = True
        for path, jade_mesh in pieces:
          if project:
            project["written"].append(path)
          lines.append(f"  {path.name}")
          if project:
            if project["cli"]:
                spare = [b["template"] for b in config["bodies"].values()]  # same skeleton
                container = next((t for t in (template, *spare) if t and Path(t).is_file()), "")
                if not container and project["game"] and not garment.get("cp77_drape"):
                    container = game_files(project, (BODY_MESH,))[0]
                box = str(jade_mesh) if jade_mesh else "" if garment.get("cp77_drape") else container
                if background:
                    todo.append((path, box))
                    continue
                try:
                    lines += project_mesh(project, name, path, box, materials, looks)
                except ValueError:
                    if garment.get("cp77_drape") or not merge_neck_bones(body_meshes(collection)):
                        raise
                    export_garment(bpy.context, collection, path)
                    lines += project_mesh(project, name, path, box, materials, looks)
                    lines.append("  this WolvenKit can not add the bones of the upper neck, so "
                                 "the Neck bone is used. A newer WolvenKit.CLI is better here")
            continue
          if jade:
            lines.append(f"  JADE {jade['label']}: import it into {Path(jade_mesh).name}")
            continue
          if garment.get("cp77_drape"):  # other skeleton, so the body template does not fit
            lines.append("  uses a cloth rig: import it into a copy of that rig's .mesh")
            continue
          result = import_mesh(config, template, path)
          if result:
            lines.append(result)
    if jade:
        lines.append(f"  moving cloth: JADE {jade['label']} (players need it: "
                     f"{NEXUS}{jade['nexus']})" if jade["nexus"] else f"  moving cloth: JADE {jade['label']}")
    elif project and garment.get("cp77_drape"):
        lines.append("  moving cloth: add the entAnimatedComponent of the cloth rig to the "
                     "_mesh.ent file in WolvenKit")
    if background and good:
        if project["items"]:
            try:
                lines += garment_icons(project, garment, objects, body, name, slot, looks)
            except FileNotFoundError as error:
                project["notes"].append(str(error))
        start_cli_work(project, garment, body, config, name, title, slot, tags, profile, materials, looks,
                       todo)
        return lines, None  # finished by finish_cli_work()
    if project and good and project["cli"] and project["items"]:
        try:
            lines += garment_icons(project, garment, objects, body, name, slot, looks)
            lines += make_item(project, name, title, slot, project["meshes"], looks, tags)
        except FileNotFoundError as error:  # no game folder: the meshes are still useful
            project["notes"].append(str(error))
    elif project:
        lines += [f"  mesh: {game_path(project, path)}" for path in project["meshes"]]
    if project and good:
        lines += close_garment(project, garment, name, title, slot, profile, looks, materials)
    return lines, good


def close_garment(project, garment, name, title, slot, profile, looks, materials):
    """Remember what was made for one garment and remove what it no longer uses. Returns report lines."""
    lines = []
    mark_made(project, project["written"])
    sweep(project, name, {*project["written"], *project["wanted"]})
    for older in earlier_names(project):
        sweep(older, name)
    root, _bar, old = garment.get("cp77_built", "").rpartition("|")
    if root == str(project["root"]) and old != name and old not in project["names"]:
        for place in (project, *earlier_names(project)):
            sweep(place, old)
        lines.append(f"  renamed: the files of '{old}' were removed")
    garment["cp77_built"] = f"{project['root']}|{name}"
    project["made"][name] = {
        "title": title, "slot": slot, "price": garment.cp77_price, "icon": garment.cp77_icon,
        "press": garment.cp77_press, "squeeze": garment.cp77_squeeze, "code": profile["code"], "materials": looks[0]["chunks"],
        "suffixes": [look["suffix"] for look in looks],
        "colors": [{"label": look["color"].label, "origin": look["color"].origin,
                    "also": look["color"].also, "swatch": hex_color(look["color"].swatch[:]),
                    "chunks": look["chunks"]} for look in looks],
        "textures": {m["name"]: {c: p.name for c, p in m["files"].items()} for m in materials},
        "thin": thin_style(garment), "feet": garment.cp77_feet, "angle": garment.cp77_heel,
        "drape": bool(garment.get("cp77_drape")), "neck": garment.get("cp77_neck", 0),
        "jade": garment.get("cp77_jade_done", "") if garment.cp77_jade != "NONE" else ""}
    return lines


CLI_AT_ONCE = threading.BoundedSemaphore(2)  # garments in WolvenKit at the same time


def blender_refs(value, path="", found=None, depth=0):
    """Paths of Blender objects inside plain data (dicts, lists, tuples)."""
    found = [] if found is None else found
    if isinstance(value, bpy.types.bpy_struct):
        found.append(path or "value")
    elif depth < 6 and isinstance(value, dict):
        for k, v in value.items():
            blender_refs(v, f"{path}[{k!r}]", found, depth + 1)
    elif depth < 6 and isinstance(value, (list, tuple, set)):
        for i, v in enumerate(value):
            blender_refs(v, f"{path}[{i}]", found, depth + 1)
    return found[:5]


def start_cli_work(project, garment, body, config, name, title, slot, tags, profile, materials, looks, todo):
    """Run the .mesh imports and the item files of one garment on a thread. Only plain data goes in:
    the thread never touches Blender."""
    # its own lists: project["written"] belongs to the next garment soon. The waiting jobs stay out
    part = {k: v for k, v in project.items() if k != "cli_jobs"}
    part["meshes"] = []
    # no Blender objects may live in the thread, not even unused: freeing one there can crash Blender
    plain = [{k: v for k, v in look.items() if k not in ("garment", "color")} for look in looks]
    leftover = blender_refs((part, plain, materials, todo))
    if leftover:
        raise RuntimeError(f"Blender data would go into a WolvenKit thread: {leftover}")
    work = {"lines": [], "error": None, "retry": False}

    def run():
        with CLI_AT_ONCE:
            try:
                for path, box in todo:
                    try:
                        work["lines"] += project_mesh(part, name, path, box, materials, plain)
                    except ValueError:
                        if garment_drape or not has_upper_neck:
                            raise
                        work["retry"] = True  # needs Blender: done again on the main thread
                        return
                if part["items"]:
                    work["lines"] += make_item(part, name, title, slot, part["meshes"], plain, tags)
                else:
                    work["lines"] += [f"  mesh: {game_path(part, path)}" for path in part["meshes"]]
            except FileNotFoundError as error:
                project["notes"].append(str(error))
            except Exception as error:
                work["error"] = error
                work["trace"] = traceback.format_exc()

    garment_drape = bool(garment.get("cp77_drape"))
    has_upper_neck = any(g.name in {"Neck1", "Head"} for o in body_meshes(garment) for g in o.vertex_groups)
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    project.setdefault("cli_jobs", []).append({
        "thread": thread, "work": work, "part": part, "garment": garment, "body": body, "config": config,
        "name": name, "title": title, "slot": slot, "profile": profile, "looks": looks,
        "materials": materials})


def finish_cli_work(project, folder):
    """Wait for the WolvenKit threads and finish their garments. Returns (report lines, done, failed)."""
    lines, done, failed = [], 0, 0
    for job in project.pop("cli_jobs", []):
        started = time.monotonic()
        job["thread"].join()
        PHASE_TIME["WolvenKit"] = PHASE_TIME.get("WolvenKit", 0) + time.monotonic() - started
        work, part, garment, name = job["work"], job["part"], job["garment"], job["name"]
        lines.append(f"{garment.get('cp77_item', garment.name)}: WolvenKit")
        if work["retry"]:  # an older WolvenKit: build this garment again the slow way
            project["async_cli"] = False
            try:
                notes, good = finish_item(garment, job["body"], job["config"], folder, project)
            finally:
                project["async_cli"] = True
            lines += notes
            done, failed = done + good, failed + (not good)
            continue
        lines += work["lines"]
        if work["error"]:
            failed += 1
            lines.append(f"  FAILED: {work['error']}")
            if not isinstance(work["error"], ValueError):
                lines += [f"    {line}" for line in work.get("trace", "").splitlines()]
            continue
        project["header"] = part.get("header", project.get("header"))
        project["meshes"] = part["meshes"]
        lines += close_garment(part, garment, name, job["title"], job["slot"], job["profile"], job["looks"],
                               job["materials"])
        done += 1
    return lines, done, failed


def result_folder(config):
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H.%M.%S")
    folder = output_folder(config) / stamp
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def clear_start_scene():
    """Remove the default cube if Blender was just opened."""
    cube = bpy.data.objects.get("Cube")
    if cube and not bpy.data.filepath and len(bpy.data.objects) <= 3:
        bpy.data.objects.remove(cube)


def keep_recent(jobs, count=10):
    """Keep a few recent jobs, so they can be opened again without DAZ."""
    found = sorted((p.parent for p in Path(jobs).glob("*/scene.json")),
                   key=lambda p: (p / "scene.json").stat().st_mtime)
    for old in found[:-count]:
        shutil.rmtree(old, ignore_errors=True)


def finished(path):
    """A job that was cut off does not end with ']}'."""
    with open(path, "rb") as handle:
        handle.seek(max(path.stat().st_size - 16, 0))
        return handle.read().rstrip().endswith(b"]}")


LOOSE_PART = re.compile(
    r"(?<![a-z])(bow|button|buckle|zip|zipper|ribbon|clasp|rivet|stud)s?(?![a-z])", re.I)


def find_owners(items):
    """Parts that hang on Genesis instead of on a garment belong to the garment they touch."""
    loose = [n for n, item in enumerate(items) if item.get("part_of") == -2
             or "part_of" not in item and LOOSE_PART.search(decode(item["label"]))]
    trees = {}
    for number, item in enumerate(items):
        if loose and number not in loose and item.get("part_of", -1) < 0 and item["faces"]:
            co = np.array(item["vertices"], dtype=float).reshape(-1, 3)
            middle = [co[face[1:1 + (len(face) - 1) // 2]].mean(0) for face in item["faces"]]
            points = np.concatenate([co, middle])
            trees[number] = tree = KDTree(len(points))
            for index, point in enumerate(points):
                tree.insert(point, index)
            tree.balance()
    for number in loose:
        part = np.array(items[number]["vertices"], dtype=float).reshape(-1, 3)
        part = part[::max(1, len(part) // 500)]
        near = {n: np.percentile([tree.find(p)[2] for p in part], 10)
                for n, tree in trees.items()} if len(part) else {}
        best = min(near, key=near.get, default=None)
        items[number]["part_of"] = best if best is not None and near[best] < 3 else -1  # cm


def join_parts(items):
    """Add bows, buttons and buckles to the garment they hang on. Returns (items, names)."""
    find_owners(items)
    kept, names = [], {}
    for number, item in enumerate(items):
        owner, seen = number, set()
        while items[owner].get("part_of", -1) >= 0 and owner not in seen:
            seen.add(owner)
            owner = items[owner]["part_of"]
        if owner == number or owner in seen:
            kept.append(item)
            continue
        target = items[owner]
        corner, uv = len(target["vertices"]) // 3, len(target["uvs"]) // 2
        slot = len(target["materials"])
        for face in item["faces"]:
            half = 1 + (len(face) - 1) // 2
            target["faces"].append([face[0] + slot, *(v + corner for v in face[1:half]),
                                    *(v + uv for v in face[half:])])
        for field in ("materials", "uvs", "vertices", "base"):
            target[field] = target[field] + item[field]
        names.setdefault(target["label"], []).append(decode(item["label"]))
    return kept, names


def unsimulated(data, item):
    """True when dForce clothing only followed the morph: every part moved like the skin under it,
    also the loose parts that a simulation lets fall."""
    try:
        base = np.array(item["base"], dtype=float).reshape(-1, 3)
        now = np.array(item["vertices"], dtype=float).reshape(-1, 3)
        skin = np.array(data["figure"]["base"], dtype=float).reshape(-1, 3)
        moved = np.array(data["figure"]["vertices"], dtype=float).reshape(-1, 3)
    except (KeyError, TypeError, ValueError):
        return False
    if len(base) != len(now) or len(skin) != len(moved) or not len(base):
        return False
    tree = KDTree(len(skin))
    for index, point in enumerate(skin):
        tree.insert(point, index)
    tree.balance()
    found = [tree.find(point) for point in base]
    nearest = np.array([f[1] for f in found], dtype=int)
    away = np.array([f[2] for f in found])
    apart = np.linalg.norm((now - base) - (moved - skin)[nearest], axis=1)  # centimetres
    loose = away > 3  # more than 3 cm from the skin: a simulation moves these
    return bool(loose.sum() > 20 and np.percentile(apart[loose], 95) < 2.0)


ATTACHED = 0.006  # metres: parts this close on plain Genesis are attached to each other


def item_base(item, fix):
    """The garment on plain Genesis, where build_item puts its shape (or None)."""
    if not item.get("base"):
        return None
    base = daz_to_blender(np.array(item["base"], dtype=float).reshape(-1, 3))
    return fix(base) if fix else base


def attachments(items):
    """{rider: [hosts]}: garments that touch a dForce garment on plain Genesis (a frill on a dress).
    The simulation moves the dForce garment in its own way, so what is attached to it rides along.
    Garments that DAZ Studio or Blender fit the same way stay together by themselves."""
    bases = [np.array(item["base"], dtype=float).reshape(-1, 3) / 100 if item.get("base") else None
             for item in items]
    plan = {}
    for a, first in enumerate(bases):
        for b, second in enumerate(bases):
            if b <= a or first is None or second is None:
                continue
            if bool(items[a].get("dforce")) == bool(items[b].get("dforce")):
                continue
            tree = KDTree(len(second))
            for index, point in enumerate(second):
                tree.insert(point, index)
            tree.balance()
            close = sum(1 for point in first if tree.find(point)[2] < ATTACHED)
            if close < 8:
                continue
            host, rider = (a, b) if items[a].get("dforce") else (b, a)
            plan.setdefault(rider, []).append(host)
    return plan


def ride_along(base, shape, mesh, host_base, host_shape, body=None):
    """Move the parts of a garment that touch another garment on plain Genesis the way that garment
    moved, so a frill stays on its dress. The dress's movement is averaged over a few centimetres
    (a simulated surface is full of small folds), it fades out within 3 cm of the dress, and the
    change is smoothed along the mesh; what then lies in the skin is lifted out as a whole area,
    not point by point, so nothing crumples."""
    tree = KDTree(len(host_base))
    for index, point in enumerate(host_base):
        tree.insert(point, index)
    tree.balance()
    host_move = host_shape - host_base
    away = np.empty(len(base))
    field = np.empty_like(base)
    for n, point in enumerate(base):
        near = tree.find_n(point, 24)
        away[n] = near[0][2]
        weight = np.array([1 / (0.004 + d) for _co, _i, d in near])
        field[n] = (host_move[[i for _co, i, _d in near]] * weight[:, None]).sum(0) / weight.sum()
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    share = np.clip((0.03 - away) / (0.03 - ATTACHED), 0, 1)
    if not len(edges) or not (share > 0.99).sum():
        return shape
    share = smooth(share[:, None], edges, 10)
    moved = shape + smooth((field - (shape - base)) * share, edges, 30)
    for _ in range(8 if body is not None else 0):
        away_skin, _hit, outward = body.signed(moved)
        short = np.clip(0.002 - away_skin, 0, 0.02)
        if short.max() < 2e-4:
            break
        moved = moved + 1.5 * smooth(outward * short[:, None], edges, 12)
    return moved


def as_kind(data, options, chosen=None):
    """Each garment's type: from 'chosen' ({DAZ label: type}), else what DAZ Studio sent, else the
    default type. Bikini / tight: read as before the dress steps existed (the shape DAZ Studio had
    after V's morph and the zero pose; a dForce drape counts as ordinary clothing).
    Dress / loose: dForce garments use the simulation and the dress steps."""
    default = "DRESS" if options.get("kind", "TIGHT") == "DRESS" else "TIGHT"
    for item in data["items"]:
        kind = (chosen or {}).get(item["label"]) or item.get("kind")
        kind = kind if kind in ("TIGHT", "DRESS") else default
        item["cp77_kind"] = kind
        if kind != "DRESS":
            if item.get("posed"):
                item["vertices"] = item["posed"]
            item["dforce"] = False
    KIND["now"] = default
    return data


def open_job(job):
    """Open a DAZ job for tweaking. Returns (garments, body, report, failures)."""
    config = read_config()
    data = json.loads((Path(job) / "scene.json").read_text(encoding="utf-8"))
    morph = decode(data["morph"])
    key = next((k for k, b in config["bodies"].items()
                if b.get("morph", f"CP77_{k}") == morph), morph)
    profile = body_profile(config, key)
    options = options_of(config)
    as_kind(data, options)
    for old in bpy.data.collections:
        if old.get("cp77_auto") or old.get("cp77_body"):
            old.hide_viewport = True  # hidden, not deleted
    if options["auto_fit"]:
        fix, note, shapes = shape_correction(data["figure"], profile["genesis"], options["shape"],
                                             profile.get("roots", ()))
    else:
        fix, shapes = (lambda co: co), None
        note = "Auto fit is off: clothing keeps its shape from DAZ Studio."
        if any(item.get("dforce") for item in data["items"]):  # to tell on which body it was simulated
            try:
                shapes = shape_correction(data["figure"], profile["genesis"], options["shape"],
                                          profile.get("roots", ()))[2]
            except (ValueError, OSError, KeyError):
                shapes = None
    lines, garments, failed = [note] if note else [], [], 0
    kinds = [item["cp77_kind"] for item in data["items"]]
    lines.append(f"Clothing type: {kinds.count('TIGHT')} Bikini / tight, {kinds.count('DRESS')} Dress / loose.")
    body = body_of(profile)
    body.hide_viewport = False
    lines += [line.strip() for line in neck_note(body)]
    items, joined = join_parts(data["items"])
    started = timing_start()
    before = 0.0
    try:  # DAZ Studio writing the clothing, then Blender starting
        daz = max(0.0, float(data.get("daz_seconds", 0)))
        waiting = time.time() - (Path(job) / "scene.json").stat().st_mtime
        if daz:
            PHASE_TIME["DAZ Studio"] = daz
        if 0 < waiting < 90:  # longer: opened by hand later, not just started by DAZ
            PHASE_TIME["Blender start"] = waiting
            before = daz + waiting
    except (OSError, TypeError, ValueError):
        pass
    plan = attachments(items)
    shaped = {}  # item number -> [(base, shape)] once made, for the garments attached to it
    order = sorted(range(len(items)), key=lambda n: n in plan)  # garments ridden on come first
    for number, position in enumerate(order, 1):
        item = items[position]
        label = decode(item["label"])
        print(f"[CP77] {number}/{len(items)} {label} ...", flush=True)
        lines.append(label)
        begun = time.monotonic()
        if item["label"] in joined:
            lines.append(f"  with its loose parts: {', '.join(joined[item['label']])}")
        try:
            hosts = [pair for host in plan.get(position, ()) for pair in shaped.get(host, ())]
            shaped[position] = []
            KIND["now"] = item.get("cp77_kind", "TIGHT")
            garment, notes = open_item(item, fix, body, key, options, shapes, hosts=hosts,
                                       keep=shaped[position])
            if hosts:
                names = ", ".join(decode(items[h]["label"]) for h in plan[position])
                notes = [*notes, f"  attached to {names}: moved along with it"]
            if item.get("dforce") and unsimulated(data, item):
                notes = [*notes, "  dForce: this clothing looks unsimulated (it only followed V's morph). "
                                 "Simulate it in DAZ Studio (CP77 dForce Helper or Simulate) and send it again; "
                                 "ignore this if it is tight and was simulated"]
            garment["cp77_job"], garment["cp77_job_item"] = str(job), item["label"]
            garment["cp77_kind_set"] = item.get("cp77_kind", "TIGHT")
            garments.append(garment)
            lines += notes
            lines.append(f"  ready in {time.monotonic() - begun:.0f} s")
        except Exception as error:  # one failure does not stop the others
            failed += 1
            lines.append(f"  FAILED: {error}")
            if not isinstance(error, ValueError):
                lines += [f"    {line}" for line in traceback.format_exc().splitlines()]
    give_line_name(garments)
    if garments and options["daz_colors"] and hasattr(garments[0], "cp77_colors"):
        begun = time.monotonic()
        lines += ["", "Colours", *safe_colors(garments, config)]
        for garment in garments:  # submeshes that look the same in every colour become one
            try:
                gone = merge_same_looks(garment)
            except (RuntimeError, ValueError) as error:
                lines.append(f"  {garment.name}: submeshes not joined ({error})")
                continue
            if gone:
                lines.append(f"  {garment.get('cp77_item', garment.name)}: {gone} submeshes with the same look "
                             f"joined, {len(body_meshes(garment))} left")
        lines.append(f"  found in {time.monotonic() - begun:.0f} s")
    lines += timing_save("import", started, len(garments), 0, before)
    keep_last_report("\n".join(["CP77 DAZ Bridge: clothing opened", "", *lines, ""]))
    if hasattr(bpy.context.scene, "cp77_bridge"):
        settings = bpy.context.scene.cp77_bridge
        settings.body = body
        if garments:
            settings.garment = garments[-1]
    keep_recent(config["jobs"])
    return garments, body, lines, failed


# Settings that change how clothing is fitted; with Live preview on, the chosen garment is built
# again from what DAZ Studio sent whenever one of them changes.
LIVE_KEYS = ("kind", "auto_fit", "push", "hug", "gap", "hollows", "shape", "split", "budget", "weights",
             "weight_smooth", "repair")
LIVE = {"busy": False}


KIND_CHANGE = {"name": ""}


def rebuild_kind():
    """Build a garment again after its type changed."""
    settings = bpy.context.scene.cp77_bridge
    garment = bpy.data.collections.get(KIND_CHANGE["name"])
    if not garment or LIVE["busy"]:
        return None
    LIVE["busy"] = True
    try:
        settings.garment = garment
        rebuild_garment(garment, settings)
        STATUS["note"] = ""
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        STATUS["note"] = f"Type not changed: {error}"
        print(f"[CP77] {STATUS['note']}", flush=True)
    finally:
        LIVE["busy"] = False
    return None


def schedule_live():
    """Rebuild a moment after the last change, so dragging a slider builds once."""
    if bpy.app.timers.is_registered(live_rebuild):
        bpy.app.timers.unregister(live_rebuild)
    bpy.app.timers.register(live_rebuild, first_interval=0.7)


def live_rebuild():
    settings = bpy.context.scene.cp77_bridge
    garment = settings.garment
    if LIVE["busy"] or not settings.live or not garment or not garment.get("cp77_job"):
        return None
    LIVE["busy"] = True
    try:
        rebuild_garment(garment, settings)
    except Exception as error:  # a failed preview must not break Blender
        print(f"[CP77] Live preview failed: {error}", flush=True)
        traceback.print_exc()
    finally:
        LIVE["busy"] = False
    return None


def rebuild_garment(old, settings):
    """Build one garment again from its DAZ job with the current settings, keeping its names,
    colours and Look. Hand edits on it are lost: that is what Live preview is for."""
    job = Path(old["cp77_job"])
    config = read_config()
    data = as_kind(json.loads((job / "scene.json").read_text(encoding="utf-8")), options_of(config),
                   {old["cp77_job_item"]: garment_kind(old)})
    items, _joined = join_parts(data["items"])
    item = next((i for i in items if i["label"] == old["cp77_job_item"]), None)
    if item is None:
        raise ValueError(f"{old['cp77_job_item']} is no longer in {job}")
    key = old.get("cp77_body_key") or next(iter(config["bodies"]), "")
    profile, options = body_profile(config, key), options_of(config)
    if options["auto_fit"]:
        fix, _note, shapes = shape_correction(data["figure"], profile["genesis"], options["shape"],
                                              profile.get("roots", ()))
    else:
        fix, shapes = (lambda co: co), None
        if item.get("dforce"):  # to tell on which body it was simulated, as when opening
            try:
                shapes = shape_correction(data["figure"], profile["genesis"], options["shape"],
                                          profile.get("roots", ()))[2]
            except (ValueError, OSError, KeyError):
                shapes = None
    body = settings.body or body_of(profile)
    KIND["now"] = item.get("cp77_kind", "TIGHT")
    new, _lines = open_item(item, fix, body, key, options, shapes, quick=True)
    new["cp77_kind_set"] = item.get("cp77_kind", "TIGHT")
    for name in ("cp77_job", "cp77_job_item", "cp77_daz_label", "cp77_item", "cp77_name_turn"):
        if name in old:
            new[name] = old[name]
    for name in garment_props():
        if name != "cp77_colors" and hasattr(old, name):
            try:
                setattr(new, name, getattr(old, name))
            except (TypeError, AttributeError, ValueError):
                pass
    if len(getattr(old, "cp77_colors", ())) > 1:
        copy_colors(old, new)
    preview_look(new)
    for obj in list(old.all_objects):
        data_block = obj.data
        bpy.data.objects.remove(obj)
        if data_block is not None and data_block.users == 0:
            if isinstance(data_block, bpy.types.Mesh):
                bpy.data.meshes.remove(data_block)
            elif isinstance(data_block, bpy.types.Armature):
                bpy.data.armatures.remove(data_block)
    for child in list(old.children_recursive):
        bpy.data.collections.remove(child)
    title, name = getattr(new, "cp77_title", ""), old.name
    bpy.data.collections.remove(old)
    new.name = name
    settings.garment = new
    print(f"[CP77] Live preview: {title or new.name} built again", flush=True)


def write_report(folder, lines, done, failed):
    text = "\n".join([f"CP77 DAZ Bridge: {done} done, {failed} failed", "", *lines, ""])
    (folder / "REPORT.txt").write_text(text, encoding="utf-8")
    keep_last_report(text)
    print(text, flush=True)


def keep_last_report(text):
    """A copy in the jobs folder, for Last report in the DAZ toolkit."""
    try:
        jobs = Path(read_config().get("jobs", ""))
        if jobs.is_dir():
            (jobs / "last_report.txt").write_text(text, encoding="utf-8")
    except (OSError, ValueError):
        pass


def finish_all(garments, body, config, project=None):
    folder = in_project(project, "raw") if project else result_folder(config)
    lines, done, failed = [], 0, 0
    if project:
        project["names"] = [garment.get("cp77_item", "").lower() for garment in garments]
        project["async_xbm"] = bool(project["cli"])
        project["async_cli"] = bool(project["cli"]) and config["settings"].get("cli_threads", True)
    try:
        for garment in garments:
            lines.append(garment.get("cp77_item", garment.name))
            try:
                notes, good = finish_item(garment, body, config, folder, project)
                lines += notes
                if good is not None:  # None: WolvenKit is still at work on it
                    done, failed = done + good, failed + (not good)
            except Exception as error:
                failed += 1
                lines.append(f"  FAILED: {error}")
                if not isinstance(error, ValueError):
                    lines += [f"    {line}" for line in traceback.format_exc().splitlines()]
    finally:
        if project:
            notes, good, wrong = finish_cli_work(project, folder)
            lines += notes
            done, failed = done + good, failed + wrong
            project["async_xbm"] = project["async_cli"] = False
            notes, wrong = flush_xbm(project)
            if notes:
                lines += ["Textures", *notes]
            failed += wrong
    return folder, lines, done, failed


def run_job(job):
    """Auto export: open, finish and export without a Blender window."""
    config = read_config()
    try:
        garments, body, opened, failed = open_job(job)
        started = timing_start()
        folder, lines, done, more = finish_all(garments, body, config)
        lines += timing_save("export", started, len(garments), 0)
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / "edit.blend"), copy=True)
        lines, failed = opened + ["", "Export"] + lines, failed + more
    except (ValueError, OSError, KeyError) as error:
        folder, lines, done, failed = result_folder(config), [f"FAILED: {error}"], 0, 1
    write_report(folder, lines, done, failed)
    return folder, done, failed


# ------------------------------------------------------------- poster and Nexus Mods

def poster_looks(garments):
    """[(label, {garment: colour})]: garments with the same colour name stand together."""
    named, spelled, first = {}, {}, []
    for garment in garments:
        sync_colors(garment)
        for color in [c for c in garment.cp77_colors if c.use] or garment.cp77_colors[:1]:
            for label in (color.label, *filter(None, color.also.split("|"))):
                named.setdefault(label.lower(), {}).setdefault(garment, color)
                if label == color.label:
                    spelled.setdefault(label.lower(), label)
            if color.origin == "ORIGINAL":
                first.append(color.label.lower())
    names = [name for name in first if name != "original"]
    if names and "original" in named:  # some garments know which preset they came with
        main = max(names, key=names.count)
        for garment, color in named.pop("original").items():
            named[main].setdefault(garment, color)
    looks, used = [], set()
    for label in sorted((name for name in named if name in spelled),
                        key=lambda name: (name != "original", natural(name))):
        own = named[label]
        wanted = np.mean([color.swatch[:] for color in own.values()], axis=0)
        wear_now = {g: own.get(g) or min(
            [c for c in g.cp77_colors if c.use] or g.cp77_colors[:1],
            key=lambda c: np.abs(srgb(np.array(c.swatch[:])) - srgb(wanted)).sum()) for g in garments}
        key = tuple(color.label for color in wear_now.values())
        if key not in used:
            used.add(key)
            looks.append((spelled[label], wear_now))
    return looks


def can_denoise():
    try:
        import _cycles
        return bool(_cycles.with_openimagedenoise)
    except (ImportError, AttributeError):
        return False


# Poses for the poster: (bone, axis, degrees), on a body facing -Y with its left side at +X. The whole
# body moves, and V's head follows the neck; no hand comes near the head.
POSE_HIP_SWAY = (  # weight on one leg, S-curve through hips and shoulders, hand on the hip, head tilted
    ("Hips", "Y", 11), ("Hips", "Z", 10), ("RightUpLeg", "Y", -8), ("LeftUpLeg", "Y", 7),
    ("LeftUpLeg", "X", -14), ("LeftLeg", "X", 28), ("LeftFoot", "X", -16), ("Spine", "Y", -4),
    ("Spine1", "Y", -8), ("Spine2", "Y", -4), ("Spine2", "Z", -7), ("Neck", "Y", 9), ("Neck", "Z",
    -10), ("RightForeArm", "Z", 62), ("LeftArm", "Y", 30), ("LeftForeArm", "Z", 12), ("LeftForeArm",
    "X", -10), ("RightUpLeg", "Y", -3))
POSE_HANDS_ON_HIPS = (  # both hands on the hips, hip out, chin up and head turned
    ("Hips", "Y", -9), ("Hips", "Z", -8), ("LeftUpLeg", "Y", 9), ("RightUpLeg", "Y", 2),
    ("RightUpLeg", "X", -12), ("RightLeg", "X", 24), ("RightFoot", "X", -14), ("Spine", "Y", 4),
    ("Spine1", "Y", 6), ("Spine2", "Y", 4), ("Spine2", "Z", 8), ("Spine2", "X", -5), ("Neck", "X",
    -8), ("Neck", "Z", 14), ("Neck", "Y", -6), ("RightForeArm", "Z", 62), ("LeftForeArm", "Z", -62),
    ("RightArm", "Y", -18), ("RightForeArm", "Y", -10))
POSE_RUNWAY = (  # mid-step on a runway, arms swinging, shoulders against the hips
    ("Hips", "Z", -9), ("Hips", "Y", -4), ("LeftUpLeg", "X", -24), ("LeftUpLeg", "Y", 5),
    ("LeftLeg", "X", 14), ("LeftFoot", "X", 8), ("RightUpLeg", "X", 12), ("RightLeg", "X", 18),
    ("RightFoot", "X", -26), ("Spine1", "Z", 6), ("Spine2", "Z", 8), ("Spine1", "Y", 3), ("Neck",
    "Z", -6), ("Neck", "X", -3), ("LeftArm", "Y", 32), ("LeftArm", "X", 20), ("LeftForeArm", "Z",
    10), ("RightArm", "Y", -32), ("RightArm", "X", -22), ("RightForeArm", "Z", -10))
POSE_OVER_SHOULDER = (  # hips turned away, shoulders and head turned back to the camera
    ("Hips", "Z", 38), ("Hips", "Y", 6), ("RightUpLeg", "Y", -6), ("LeftUpLeg", "X", -16),
    ("LeftUpLeg", "Y", 6), ("LeftLeg", "X", 30), ("LeftFoot", "X", -20), ("Spine1", "Z", -10),
    ("Spine2", "Z", -14), ("Spine2", "Y", -5), ("Neck", "Z", -22), ("Neck", "Y", 7),
    ("RightForeArm", "Z", 62), ("LeftArm", "Y", 28), ("LeftForeArm", "Z", 12))
POSE_SHY = (  # knees together, shoulders a little forward, head tilted down
    ("Hips", "Y", 6), ("LeftUpLeg", "Y", 12), ("LeftUpLeg", "X", -16), ("LeftLeg", "X", 30),
    ("LeftFoot", "X", -14), ("RightUpLeg", "Y", -2), ("RightLeg", "X", 8), ("Spine2", "X", 6),
    ("Spine1", "Y", -5), ("Spine2", "Z", -6), ("Neck", "X", 8), ("Neck", "Y", 10), ("Neck", "Z",
    12), ("LeftArm", "Y", 27), ("LeftForeArm", "Z", 10), ("RightArm", "Y", -27), ("RightForeArm",
    "Z", -10), ("RightForeArm", "X", -15))
POSE_ARCHED = (  # back arched, chest forward, arms back, chin up
    ("Hips", "Y", -7), ("Hips", "Z", 12), ("LeftUpLeg", "Y", 6), ("RightUpLeg", "X", -12),
    ("RightUpLeg", "Y", 5), ("RightLeg", "X", 22), ("RightFoot", "X", -16), ("Spine", "X", -3),
    ("Spine1", "X", -5), ("Spine2", "X", -7), ("Spine1", "Y", 6), ("Spine2", "Z", -10), ("Neck",
    "X", -10), ("Neck", "Z", -14), ("LeftArm", "Y", 30), ("LeftArm", "X", 18), ("LeftForeArm", "Z",
    12), ("RightArm", "Y", -30), ("RightArm", "X", 18), ("RightForeArm", "Z", -12))
POSTER_POSE = POSE_HIP_SWAY


def mirror_pose(pose):
    """The same pose with left and right swapped."""
    def swap(name):
        return ("Right" + name[4:] if name.startswith("Left") else
                "Left" + name[5:] if name.startswith("Right") else name)
    return tuple((swap(bone), axis, angle if axis == "X" else -angle) for bone, axis, angle in pose)


_BASE_POSES = (POSE_HIP_SWAY, POSE_HANDS_ON_HIPS, POSE_RUNWAY, POSE_OVER_SHOULDER, POSE_SHY,
               POSE_ARCHED)
# every figure on the poster stands differently: six poses, then the same six the other way round
POSTER_POSES = (*_BASE_POSES, *(mirror_pose(pose) for pose in _BASE_POSES))
POSTER_TURNS = (-14, -6, -18, -10, -22, -4, 12, 6, 16, 0, 20, 8)  # degrees the figure turns


def poster_font():
    """The title font, written once next to the settings."""
    path = config_folder() / "fonts" / "CormorantGaramond-SemiBold.ttf"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(zlib.decompress(base64.b64decode("".join(POSTER_FONT))))
    for font in bpy.data.fonts:
        if font.filepath and Path(bpy.path.abspath(font.filepath)) == path:
            return font
    return bpy.data.fonts.load(str(path))


@phase("poster")
def make_poster(garments, body, title, author, path, size=(1920, 1080)):
    """A studio picture of V in every colour of the clothing, the title underneath."""
    looks = poster_looks(garments)[:12]
    rows = 1 if len(looks) <= 8 else 2
    columns = -(-len(looks) // rows)
    scene = bpy.data.scenes.new("cp77_poster")
    world = bpy.data.worlds.new("cp77_poster")
    made, trash = [], [world]
    joints = cyberpunk_joints(body)
    turn = facing_turn(joints)
    visible = {g: g.cp77_color for g in garments}
    aspect = size[0] / size[1]

    def put(data, matrix=None):
        obj = bpy.data.objects.new("cp77_poster", data)
        if matrix is not None:
            obj.matrix_world = matrix
        scene.collection.objects.link(obj)
        made.append(obj)
        trash.append(data)
        return obj

    def surface(name, color, rough=0.5, coat=0.0):
        material = bpy.data.materials.new(name)
        if principled(material) is None:
            material.use_nodes = True
        shader = principled(material)
        shader.inputs["Base Color"].default_value = (*color, 1)
        shader.inputs["Roughness"].default_value = rough
        for socket, value in (("Coat Weight", coat), ("Coat Roughness", 0.12), ("Specular IOR Level", 0.6)):
            if socket in shader.inputs:
                shader.inputs[socket].default_value = value
        trash.append(material)
        return material

    def glow(name, color, strength=1.0, fade=None):
        """Flat colour that lights cannot change: text, lines and the backdrop.
        fade: 'up' makes it see-through towards the top (a soft edge), 'round' a spotlight."""
        material = bpy.data.materials.new(name)
        material.use_nodes = True
        nodes, links = material.node_tree.nodes, material.node_tree.links
        nodes.clear()
        out = nodes.new("ShaderNodeOutputMaterial")
        light = nodes.new("ShaderNodeEmission")
        light.inputs["Color"].default_value = (*color, 1)
        light.inputs["Strength"].default_value = strength
        if fade is None:
            links.new(light.outputs[0], out.inputs[0])
        else:
            where = nodes.new("ShaderNodeTexCoord")
            parts = nodes.new("ShaderNodeSeparateXYZ")
            links.new(where.outputs["Generated"], parts.inputs[0])
            curve = nodes.new("ShaderNodeMath")
            if fade == "up":  # opaque at the bottom, gone at the top
                curve.operation, curve.inputs[1].default_value = "POWER", 1.6
                links.new(parts.outputs["Z"], curve.inputs[0])
                clear = nodes.new("ShaderNodeBsdfTransparent")
                mix = nodes.new("ShaderNodeMixShader")
                links.new(curve.outputs[0], mix.inputs[0])
                links.new(light.outputs[0], mix.inputs[1])
                links.new(clear.outputs[0], mix.inputs[2])
                links.new(mix.outputs[0], out.inputs[0])
            else:  # bright behind the figures, darker to the edges
                ramp = nodes.new("ShaderNodeTexGradient")
                ramp.gradient_type = "SPHERICAL"
                center = nodes.new("ShaderNodeVectorMath")
                center.operation, center.inputs[1].default_value = "SUBTRACT", (0.5, 0.5, 0.6)
                links.new(where.outputs["Generated"], center.inputs[0])
                squash = nodes.new("ShaderNodeVectorMath")  # wider than high, like a spotlight on a wall
                squash.operation, squash.inputs[1].default_value = "MULTIPLY", (1.5, 0.0, 2.4)
                links.new(center.outputs[0], squash.inputs[0])
                links.new(squash.outputs[0], ramp.inputs[0])
                curve.operation, curve.inputs[1].default_value = "POWER", 1.8
                links.new(ramp.outputs["Fac"], curve.inputs[0])
                mix = nodes.new("ShaderNodeMix")
                mix.data_type = "RGBA"
                mix.inputs["A"].default_value = (0.004, 0.003, 0.005, 1)
                mix.inputs["B"].default_value = (*color, 1)
                links.new(curve.outputs[0], mix.inputs["Factor"])
                links.new(mix.outputs["Result"], light.inputs["Color"])
                links.new(light.outputs[0], out.inputs[0])
        trash.append(material)
        return material

    def light(kind, energy, color, place, aim, width=1.0):
        data = bpy.data.lights.new("cp77_poster", kind)
        data.energy, data.color = energy, color
        if kind == "AREA":
            data.shape, data.size, data.size_y = "RECTANGLE", width, width * 1.6
        way = (Vector(place) - Vector(aim)).to_track_quat("Z", "Y").to_matrix().to_4x4()
        put(data, Matrix.Translation(place) @ way)

    def write(text, place, height, material, font=None, spacing=1.0, align="CENTER"):
        data = bpy.data.curves.new("cp77_poster", "FONT")
        data.body, data.size, data.align_x, data.align_y = text, height, align, "CENTER"
        data.space_character = spacing
        if font:
            data.font = font
        data.materials.append(material)
        return put(data, Matrix.Translation(place) @ Matrix.Rotation(np.pi / 2, 4, "X"))

    def plane(corners, material, depth):
        mesh = bpy.data.meshes.new("cp77_poster")
        (x0, z0), (x1, z1) = corners
        mesh.from_pydata([(x0, depth, z0), (x1, depth, z0), (x1, depth, z1), (x0, depth, z1)], [],
                         [(0, 1, 2, 3)])
        mesh.materials.append(material)
        return put(mesh)

    try:
        # a mid-tone figure, so dark and light clothing both stand out; lighter for mostly dark clothing
        shades = [float(np.dot(srgb(np.array(color.swatch[:3])), (0.2126, 0.7152, 0.0722)))
                  for _label, wear in looks for color in wear.values() if color]
        tone = 0.11 if shades and np.median(shades) < 0.18 else 0.05
        figure = surface("cp77_figure", (tone, tone * 0.87, tone * 0.84), rough=0.48, coat=0.15)
        owners = {obj: garment for garment in garments for obj in body_meshes(garment)}
        spin = Matrix(turn.tolist()).to_4x4()
        shapes, tops, bottoms = [], [], []
        for pose in POSTER_POSES[:max(1, len(looks))]:
            show_pose([body, *garments], joints, pose)
            bpy.context.view_layer.update()
            graph = bpy.context.evaluated_depsgraph_get()
            meshes = {}
            for owner in (body, *garments):
                for obj in body_meshes(owner):
                    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(graph))
                    if any(m.type == "ARMATURE" for m in obj.modifiers) or not obj.vertex_groups:
                        mesh.transform(spin @ obj.matrix_world)
                    else:  # V's head only carries weights: bend it with the body
                        points = posed_points(obj, [body, *garments], joints, pose)
                        if len(points) == len(mesh.vertices):
                            mesh.vertices.foreach_set("co", points.astype(np.float32).ravel())
                            mesh.transform(spin)
                        else:
                            mesh.transform(spin @ obj.matrix_world)
                    trash.append(mesh)
                    meshes[obj] = mesh
                    co = np.empty(len(mesh.vertices) * 3, np.float32)
                    mesh.vertices.foreach_get("co", co)
                    if owner == body:
                        mesh.materials.clear()
                        mesh.materials.append(figure)
                        tops.append(co[2::3].max())
                    else:
                        bottoms.append(np.percentile(co[2::3], 0.5))
            shapes.append(meshes)
        # head to just below the clothing, and at least down to the knees
        top = max(tops) + 0.07
        low = min(min(bottoms) - 0.12, top - 1.15)
        low = -0.02 if low < 0.15 else low
        tall = top - low
        band = 0.24  # part of the picture under the figures, for the title
        total = max(rows * tall * 1.04 / (1 - band), columns * 0.78 / aspect)
        wide, foot = total * aspect, total * band
        cell = (total - foot) / rows
        room = 1.04 if rows == 1 else 1.12
        grow = min(cell / (tall * room), wide / columns / 0.8)
        if rows == 1:  # narrow figures leave height to spare: show more of the legs instead
            low = max(-0.02, top - cell / (room * grow))
            tall = top - low
        step = min(0.8 * grow, wide / columns)
        label_ink = glow("cp77_label", (0.62, 0.58, 0.55))
        for number, (label, wear_now) in enumerate(looks):
            row, column = divmod(number, columns)
            in_row = min(columns, len(looks) - row * columns)
            x = (column - (in_row - 1) / 2) * step
            floor = foot + (rows - 1 - row) * cell
            angle = POSTER_TURNS[number % len(POSTER_TURNS)]
            place = Matrix.Translation((x, 0, floor)) @ Matrix.Scale(grow, 4) @ (
                Matrix.Translation((0, 0, -low)) @ Matrix.Rotation(np.radians(angle), 4, "Z"))
            for obj, mesh in shapes[number % len(shapes)].items():
                owner = owners.get(obj)
                if owner or row < rows - 1:
                    mesh = mesh.copy()
                    trash.append(mesh)
                if owner:  # clothing: the colour of this look
                    part = part_of(wear_now[owner], slot_of(obj))
                    mesh.materials.clear()
                    mesh.materials.append(part.material if part else None)
                if row < rows - 1:  # the legs would hang into the row below
                    cut = bmesh.new()
                    cut.from_mesh(mesh)
                    bmesh.ops.bisect_plane(cut, geom=cut.verts[:] + cut.edges[:] + cut.faces[:],
                                           plane_co=(0, 0, low), plane_no=(0, 0, 1), clear_inner=True)
                    cut.to_mesh(mesh)
                    cut.free()
                put(mesh, place)
            if len(looks) > 1 or label != "Original":
                write(label.upper(), (x, -1.0, floor - foot * 0.11 if row == rows - 1 else floor - cell * 0.035),
                      foot * 0.085, label_ink, spacing=1.35)
        # backdrop: a soft pool of light behind the figures
        plane(((-wide, -total * 0.2), (wide, total * 1.3)), glow("cp77_back", (0.16, 0.1, 0.13), fade="round"), 1.4)
        # the band under the figures, with a soft edge into them
        dark = (0.006, 0.005, 0.007)
        plane(((-wide, -total), (wide, foot * 0.82)), glow("cp77_band", dark), -0.6)
        plane(((-wide, foot * 0.82), (wide, foot * 0.82 + cell * 0.16)), glow("cp77_fade", dark, fade="up"), -0.6)
        gold = glow("cp77_gold", (0.78, 0.62, 0.40))
        plane(((-wide * 0.025, foot * 0.585), (wide * 0.025, foot * 0.585 + total * 0.0018)), gold, -0.9)
        name = " ".join(title.split()).upper()
        height = min(foot * 0.3, wide * 0.8 / max(1, len(name) * 0.78))
        write(name, (0, -1.0, foot * 0.37), height, glow("cp77_title", (0.93, 0.9, 0.85)), poster_font(), 1.12)
        under = [f"A COLLECTION BY {author.upper()}" if author else "", f"{len(looks)} COLOURS" if len(looks) > 1 else ""]
        write("   \u00b7   ".join(filter(None, under)), (0, -1.0, foot * 0.13), foot * 0.07,
              glow("cp77_small", (0.5, 0.47, 0.45)), spacing=1.6)
        # studio light: a big soft key, a fill, and two rims that draw the outline of the dark figures
        middle = foot + (total - foot) / 2
        light("AREA", 220 * wide, (1.0, 0.96, 0.92), (-wide * 0.35, -6, middle + total * 0.45), (0, 0, middle), wide * 0.6)
        light("AREA", 80 * wide, (0.92, 0.94, 1.0), (wide * 0.45, -5, middle), (0, 0, middle), wide * 0.5)
        light("AREA", 220 * wide, (1.0, 0.6, 0.66), (-wide * 0.6, 1.0, middle + total * 0.2), (0, 0, middle), 0.8)
        light("AREA", 220 * wide, (0.62, 0.72, 1.0), (wide * 0.6, 1.0, middle + total * 0.2), (0, 0, middle), 0.8)
        camera = bpy.data.cameras.new("cp77_poster")
        camera.type, camera.ortho_scale, camera.clip_end = "ORTHO", wide, 50
        scene.camera = put(camera, Matrix.Translation((0, -8, total / 2)) @ Matrix.Rotation(np.pi / 2, 4, "X"))
        scene.world = world
        if world.node_tree is None:
            world.use_nodes = True
        for node in world.node_tree.nodes:
            if node.type == "BACKGROUND":
                node.inputs["Color"].default_value = (0.4, 0.38, 0.42, 1)
                node.inputs["Strength"].default_value = 0.08
        render = scene.render
        render.engine = "CYCLES"
        scene.cycles.samples, scene.cycles.device = 64, render_device()
        scene.cycles.use_adaptive_sampling, scene.cycles.adaptive_threshold = True, 0.03
        scene.cycles.max_bounces, scene.cycles.transparent_max_bounces = 4, 16
        scene.cycles.use_denoising = can_denoise()
        try:
            scene.view_settings.view_transform = "AgX"
            scene.view_settings.look = "AgX - Punchy"
        except TypeError:
            scene.view_settings.view_transform = "Standard"
        render.resolution_x, render.resolution_y = size
        render.resolution_percentage = 100
        render.use_compositing = render.use_sequencer = False
        render.image_settings.file_format, render.image_settings.color_mode = "PNG", "RGB"
        path.parent.mkdir(parents=True, exist_ok=True)
        render.filepath, render.use_file_extension = str(path), False
        bpy.ops.render.render(write_still=True, scene=scene.name)
    finally:
        show_pose([body, *garments], joints, "rest")
        for garment, number in visible.items():
            if number < len(garment.cp77_colors):
                show_color(garment, garment.cp77_colors[number])
        for obj in made:
            for data in (obj.data,):
                if data not in trash:
                    trash.append(data)
            bpy.data.objects.remove(obj)
        bpy.data.scenes.remove(scene)
        unique = []
        for data in trash:
            if data not in unique:
                unique.append(data)
        bpy.data.batch_remove(unique)
    return len(looks)


POSTER_FONT = (  # Cormorant Garamond SemiBold, SIL Open Font License 1.1, (c) The Cormorant Project Authors
    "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"
)


NEXUS = "https://www.nexusmods.com/cyberpunk2077/mods/"
NEEDS = (("RED4ext", 2380), ("ArchiveXL", 4198), ("TweakXL", 4197))


def make_release(project, config, state):
    """ZIP of the packed mod and a description for Nexus Mods. Returns the folder."""
    saved, root = config["settings"], project["root"]
    packed = root / "packed"
    files = sorted(path for path in packed.rglob("*") if path.is_file())
    if not any(path.suffix == ".archive" for path in files):
        raise ValueError("Click 'Export .archive' first.")
    full, version = mod_names(saved)[2], saved.get("version", "").strip() or "1.0.0"
    folder = root / "release"
    folder.mkdir(exist_ok=True)
    target = folder / f"{full} {re.sub('[^0-9A-Za-z._-]', '_', version)}.zip"
    fresh = target.with_suffix(".new")
    with zipfile.ZipFile(fresh, "w", zipfile.ZIP_DEFLATED) as out:
        for path in files:  # the folders match the game folder, as mod managers expect
            out.write(path, path.relative_to(packed).as_posix())
    os.replace(fresh, target)
    text, _summary = nexus_page(project, config, state)
    (folder / "nexus_description.txt").write_text(text, encoding="utf-8")
    project_file = next(root.glob("*.cpmodproj"), None)
    if project_file:
        old = project_file.read_text(encoding="utf-8-sig")
        project_file.write_text(re.sub(
            "<Version>.*?</Version>", lambda _m: f"<Version>{escape(version)}</Version>", old, count=1),
            encoding="utf-8")
    return target


def hex_color(linear):
    """Colour of Blender (linear) -> '#rrggbb' as the eye sees it."""
    value = np.round(srgb(np.array(linear[:3], dtype=float)) * 255).astype(int)
    return "#" + "".join(f"{int(v):02x}" for v in value)


def accent_color(hexes):
    """A bright colour of the clothing for titles, or Cyberpunk yellow when all are grey."""
    import colorsys
    best, score = None, 0.18
    for code in hexes:
        r, g, b = (int(code[k:k + 2], 16) / 255 for k in (1, 3, 5))
        hue, saturation, value = colorsys.rgb_to_hsv(r, g, b)
        if saturation * value > score and value > 0.3:
            best, score = (hue, saturation, value), saturation * value
    if not best:
        return "#fcee0a"
    hue, saturation, value = best
    r, g, b = colorsys.hsv_to_rgb(hue, max(saturation, 0.65), max(value, 0.9))  # readable on dark
    return "#" + "".join(f"{round(v * 255):02x}" for v in (r, g, b))


def page_items(project, state):
    """[(info, uid, colours [(name, hex)])] of the items that were exported."""
    live = {garment.get("cp77_item", "").lower(): garment for garment in bpy.data.collections
            if garment.get("cp77_item")} if bpy.data else {}
    found = []
    for item, info in state.get("items", {}).items():
        uid, yaml, _xl = item_id(project, item)
        if not yaml.is_file():
            continue
        garment, colors = live.get(item), []
        for color in info.get("colors", ()):
            code = color.get("swatch")
            if not code and garment is not None:  # exported before 6.8
                same = [c for c in garment.cp77_colors if c.label == color["label"]]
                code = hex_color(same[0].swatch[:]) if same else ""
            colors.append((color["label"], code or "#bbbbbb"))
        found.append((info, uid, colors))
    return found


NEXUS_SIZE = {"title": 5, "head": 4, "text": 3}


def nexus_page(project, config, state, logo="", poster=""):
    """(BBCode for the description of the mod on Nexus Mods, short summary of up to 350 letters)."""
    saved, root = config["settings"], project["root"]
    packed = root / "packed"
    files = sorted(path for path in packed.rglob("*") if path.is_file()) if packed.is_dir() else []
    name = with_prefix(saved, saved["mod_name"].strip())
    title = saved.get("line_name", "").strip() or saved["mod_name"].strip()
    author = saved.get("author", "").strip()
    logo = logo or saved.get("logo_url", "").strip()
    poster = poster or saved.get("poster_url", "").strip()
    store = saved.get("atelier", DEFAULTS["atelier"]) and state.get("stores")
    items = page_items(project, state)
    if not items:
        raise ValueError("Click 'Export .archive' first: the page lists the exported items.")
    every = {}
    for _info, _uid, colors in items:
        for label, code in colors:
            every.setdefault(label, code)
    accent = accent_color(list(every.values()))
    bodies = {info.get("code", "") for info, _uid, _colors in items}
    body = ", ".join(sorted(b["label"] for b in config["bodies"].values() if b["code"] in bodies))
    variants = sum(max(1, len(colors)) for _info, _uid, colors in items)
    slots = sorted({SLOTS[info["slot"]][0] for info, _uid, _colors in items if info.get("slot") in SLOTS})
    see_through = any(info.get("thin", "OFF") != "OFF" and any(
        "Opacity" in channels for channels in (info.get("textures") or {}).values())
        for info, _uid, _colors in items)
    heels = any(info.get("feet") in ("HIGH",) or info.get("angle", 0) > 5 for info, _uid, _colors in items)
    moving = any(info.get("drape") for info, _uid, _colors in items)
    jades = sorted({info["jade"] for info, _uid, _colors in items if info.get("jade") in JADE})
    plural = lambda count, word: f"{count} {word}{'' if count == 1 else 's'}"

    features = [f"{plural(len(items), 'item')} in {plural(len(every), 'colour')}, "
                f"{plural(variants, 'piece')} to wear in all"]
    if body:
        features.append(f"Made for the [b]{body}[/b] body: fitted to its shape, with its weights")
    features.append("Every colour is its own item, with its own inventory icon")
    if store:
        features.append(f"Sold in the [b]{state['stores'][0].get('name') or saved.get('store_name') or name}[/b] "
                        "store of Virtual Atelier")
    if slots:
        features.append(f"Own clothing slots for Equipment-EX: {', '.join(slots)}")
    if saved.get("support", True):
        features.append("Layers cleanly: clothing worn over it does not poke through")
    if see_through:
        features.append("See-through lace and sheer fabric stay see-through in the game")
    if heels:
        features.append("High heels: V's feet are posed to stand in them")
    if jades:
        features.append("Moving cloth with JADE cloth physics ("
                        + ", ".join(JADE[k][0].lower() for k in jades) + ")")
    elif moving:
        features.append("Moving cloth")
    features += [line.strip() for line in saved.get("nexus_extra", "").split(";") if line.strip()]

    def head(text):
        return f"[size={NEXUS_SIZE['head']}][b][color={accent}]{text.upper()}[/color][/b][/size]"

    def swatch(label, code):
        return f"[color={code}]\u2588\u2588\u2588[/color] {label}"

    rows = []
    for info, uid, colors in items:
        slot = SLOTS[info["slot"]][0] if info.get("slot") in SLOTS else ""
        rows.append(f"[size={NEXUS_SIZE['text']}][b]{info.get('title', uid)}[/b][/size]"
                    + (f"  [i]{slot}[/i]" if slot else ""))
        rows.append("   ".join(swatch(label, code) for label, code in colors) if colors else "One colour")
        rows.append("")
    codes = [f'Game.AddToInventory("Items.{uid}{f"_{s}" if s else ""}")'
             for info, uid, _colors in items for s in info.get("suffixes", [""])]
    needs = [*NEEDS, *([("redscript", 1511)] if store else []),
             *((f"JADE Cloth Physics - {JADE[k][0]}", JADE[k][1]) for k in jades if JADE[k][1])]
    joined = store and saved.get("store_mode", "OWN") == "JOIN"
    shop = store_info(project, config) if joined else {}
    extra = [("Equipment-EX", 6945, "to wear everything at once in its own slots"),
             *([("Virtual Atelier", 2987, "for the store")] if store else []),
             ("Cyber Engine Tweaks", 107, "for the console commands")]
    credits = [line.strip() for line in saved.get("credits", "").split(";") if line.strip()]
    top = [f"[img]{logo}[/img]" if logo else f"[size={NEXUS_SIZE['title']}][b]{name}[/b][/size]"]
    lines = [
        "[center]", *top, "",
        f"[size={NEXUS_SIZE['head']}][color={accent}]Clothing for female V"
        + (f", made for {body}" if body else "") + "[/color][/size]",
        "", *([f"[img]{poster}[/img]", ""] if poster else []),
        "   ".join(swatch(label, code) for label, code in list(every.items())[:16]),
        "[/center]", "", "[line]", head("Features"), "[list]",
        *(f"[*]{line}" for line in features), "[/list]", "",
        "[line]", head("Items and colours"), "", *rows,
        "[line]", head("Requirements"), "[list]",
        *(f"[*][url={NEXUS}{number}]{label}[/url]" for label, number in needs),
        *([f"[*][url={saved.get('store_link', '').strip() or shop.get('link')}]{shop['name']}[/url], the store"
           if (saved.get("store_link", "").strip() or shop.get("link")) else f"[*]{shop['name']}, the store"]
          if joined else []), "[/list]",
        "Optional:", "[list]",
        *(f"[*][url={NEXUS}{number}]{label}[/url], {why}" for label, number, why in extra), "[/list]", "",
        "[line]", head("Installation"),
        "Install with Vortex or Mod Organizer 2, or extract the ZIP into the Cyberpunk 2077 folder.", "",
        head("How to get the items"),
        ("Buy them in the Virtual Atelier store (in-game computer), or add them with the Cyber Engine "
         "Tweaks console:" if store else "Add them with the Cyber Engine Tweaks console:"),
        f"[spoiler][code]{chr(10).join(codes)}[/code][/spoiler]", "",
        head("Uninstall"), "Delete these files from the Cyberpunk 2077 folder:",
        f"[spoiler][code]{chr(10).join(p.relative_to(packed).as_posix() for p in files) or '-'}[/code][/spoiler]",
        "", "[line]", head("Credits"), "[list]",
        *(f"[*]{line}" for line in credits), f"[*]Converted and fitted by [b]{author or '-'}[/b]",
        "[/list]",
    ]
    if saved.get("version", "").strip():
        lines += ["", f"[size=2][color=#888888]Version {saved['version'].strip()}[/color][/size]"]
    text = "\n".join(lines) + "\n"
    summary = (f"{title}: {plural(len(items), 'item')} for female V in {plural(len(every), 'colour')}" + (f", fitted to {body}" if body else "")
               + (". Virtual Atelier store" if store else "") + ", inventory icons for every colour.")
    return text, summary[:350]


BB_SIZES = {1: 10, 2: 12, 3: 15, 4: 19, 5: 24, 6: 30, 7: 38}


def bbcode_html(text, title, pictures):
    """Preview of a Nexus Mods description as a web page. pictures: {link: file shown instead}."""
    from html import escape as html_escape
    body = html_escape(text, quote=False)
    for link, local in pictures.items():
        if link:
            body = body.replace(f"[img]{html_escape(link, quote=False)}[/img]", f"[img]{local}[/img]")
    simple = {"b": "strong", "i": "em", "u": "u", "s": "s"}
    for tag, html_tag in simple.items():
        body = re.sub(rf"\[{tag}\](.*?)\[/{tag}\]", rf"<{html_tag}>\1</{html_tag}>", body, flags=re.S)
    body = re.sub(r"\[size=(\d)\](.*?)\[/size\]",
                  lambda m: f'<span style="font-size:{BB_SIZES.get(int(m[1]), 15)}px">{m[2]}</span>', body, flags=re.S)
    body = re.sub(r"\[color=(#?\w+)\](.*?)\[/color\]", r'<span style="color:\1">\2</span>', body, flags=re.S)
    body = re.sub(r"\[url=([^\]]+)\](.*?)\[/url\]", r'<a href="\1">\2</a>', body, flags=re.S)
    body = re.sub(r"\[img\](.*?)\[/img\]", r'<img src="\1" alt="">', body, flags=re.S)
    body = re.sub(r"\[center\](.*?)\[/center\]", r'<div class="center">\1</div>', body, flags=re.S)
    body = re.sub(r"\[code\](.*?)\[/code\]", r"<pre>\1</pre>", body, flags=re.S)
    body = re.sub(r"\[spoiler\](.*?)\[/spoiler\]", r"<details><summary>Spoiler</summary>\1</details>",
                  body, flags=re.S)
    body = re.sub(r"\[list\]\s*(.*?)\[/list\]", lambda m: "<ul>" + "".join(
        f"<li>{part.strip()}</li>" for part in m[1].split("[*]") if part.strip()) + "</ul>", body, flags=re.S)
    body = body.replace("[line]", "<hr>")
    parts = re.split(r"(<pre>.*?</pre>|<ul>.*?</ul>)", body, flags=re.S)
    body = "".join(part if part.startswith(("<pre>", "<ul>")) else part.replace("\n", "<br>\n")
                   for part in parts)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html_escape(title)} - Nexus page preview</title>
<style>
body {{ background:#1d1d1d; color:#d6d6d6; font:15px/1.5 "Roboto","Segoe UI",Arial,sans-serif; margin:0; }}
main {{ max-width:960px; margin:32px auto; background:#2a2a2a; padding:28px 36px; border-radius:4px; }}
.note {{ max-width:960px; margin:16px auto 0; color:#999; font-size:13px; }}
.center {{ text-align:center; }} img {{ max-width:100%; }} a {{ color:#d98f40; }}
hr {{ border:0; border-top:1px solid #444; margin:22px 0; }}
pre {{ background:#1b1b1b; padding:10px; overflow:auto; font-size:12px; text-align:left; }}
details {{ background:#333; padding:6px 10px; margin:6px 0; }} summary {{ cursor:pointer; color:#aaa; }}
</style></head><body>
<p class="note">Preview of the description on Nexus Mods. The text to paste is in nexus_description.txt
(also on the clipboard).</p>
<main>{body}</main></body></html>
"""


@phase("poster")
def make_mod_logo(title, author, accent, path, size=(1600, 440)):
    """Title of the mod as a picture with a see-through background, for the top of the page."""
    scene = bpy.data.scenes.new("cp77_logo")
    made, materials = [], []

    def glow(code, strength=1.0):
        material = bpy.data.materials.new("cp77_logo")
        material.use_nodes = True
        nodes = material.node_tree.nodes
        nodes.clear()
        out = nodes.new("ShaderNodeOutputMaterial")
        light = nodes.new("ShaderNodeEmission")
        rgb = [int(code[k:k + 2], 16) / 255 for k in (1, 3, 5)]
        linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
        light.inputs["Color"].default_value = (*linear, 1)
        light.inputs["Strength"].default_value = strength
        material.node_tree.links.new(light.outputs[0], out.inputs["Surface"])
        materials.append(material)
        return material

    def write(text, height, code, font=None, spacing=1.0):
        data = bpy.data.curves.new("cp77_logo", "FONT")
        data.body, data.size, data.align_x, data.align_y = text, height, "CENTER", "CENTER"
        data.space_character = spacing
        if font:
            data.font = font
        data.materials.append(glow(code))
        obj = bpy.data.objects.new("cp77_logo", data)
        scene.collection.objects.link(obj)
        made.append(obj)
        return obj

    try:
        width = 16.0
        label = write("CYBERPUNK 2077   \u00b7   CLOTHING FOR V", 0.36, accent, spacing=1.35)
        name = write(title.upper(), 2.0, "#f4f1ea", poster_font(), 1.12)
        by = write(f"by {author}" if author else "", 0.5, "#cfcac0", poster_font(), 1.05)
        line = bpy.data.meshes.new("cp77_logo")
        line.from_pydata([(-1, -0.025, 0), (1, -0.025, 0), (1, 0.025, 0), (-1, 0.025, 0)], [], [(0, 1, 2, 3)])
        line.materials.append(glow(accent))
        bar = bpy.data.objects.new("cp77_logo", line)
        scene.collection.objects.link(bar)
        made.append(bar)
        def measure(obj):  # text is only laid out in a scene that is shown, so briefly in this one
            here = bpy.context.scene.collection
            here.objects.link(obj)
            try:
                bpy.context.view_layer.update()
                graph = bpy.context.evaluated_depsgraph_get()
                corners = np.array([list(c) for c in obj.evaluated_get(graph).bound_box])
            finally:
                here.objects.unlink(obj)
            return np.ptp(corners[:, 0]), np.ptp(corners[:, 1])

        name_w, name_h = measure(name)
        fit = min(1.0, 13.6 / max(name_w, 1e-6), 2.2 / max(name_h, 1e-6))
        name.scale = (fit, fit, 1)
        name_h *= fit
        label.location = (0, name_h / 2 + 0.75, 0)
        name.location = (0, 0.05, 0)
        bar.scale = (min(3.4, name_w * fit / 2 * 0.55), 1, 1)
        bar.location = (0, -name_h / 2 - 0.4, 0)
        by.location = (0, -name_h / 2 - 1.0, 0)
        camera_data = bpy.data.cameras.new("cp77_logo")
        camera_data.type, camera_data.ortho_scale = "ORTHO", width
        camera = bpy.data.objects.new("cp77_logo", camera_data)
        camera.location = (0, 0, 10)
        scene.collection.objects.link(camera)
        made.append(camera)
        scene.camera = camera
        render = scene.render
        render.engine = "CYCLES"
        render.resolution_x, render.resolution_y, render.resolution_percentage = *size, 100
        render.film_transparent = True
        render.image_settings.file_format, render.image_settings.color_mode = "PNG", "RGBA"
        scene.view_settings.view_transform = "Standard"
        scene.cycles.samples, scene.cycles.use_denoising = 48, False
        scene.cycles.device = cycles_device()
        render.filepath = str(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.render.render(write_still=True, scene=scene.name)
    finally:
        for obj in made:
            data = obj.data
            bpy.data.objects.remove(obj)
            if isinstance(data, bpy.types.Curve):
                bpy.data.curves.remove(data)
            elif isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
            elif isinstance(data, bpy.types.Camera):
                bpy.data.cameras.remove(data)
        for material in materials:
            bpy.data.materials.remove(material)
        bpy.data.scenes.remove(scene)
    return path


def make_nexus_page(project, config, state):
    """logo.png, nexus_description.txt, nexus_summary.txt and nexus_preview.html in 'release'.
    Returns (folder, BBCode, summary)."""
    saved = config["settings"]
    folder = project["root"] / "release"
    folder.mkdir(parents=True, exist_ok=True)
    text, summary = nexus_page(project, config, state)
    every = [code for _info, _uid, colors in page_items(project, state) for _label, code in colors]
    title = saved.get("line_name", "").strip() or saved["mod_name"].strip()
    make_mod_logo(title, saved.get("author", "").strip(), accent_color(every), folder / "logo.png")
    # the preview shows the pictures that are here when their links are not known yet
    logo, poster = saved.get("logo_url", "").strip(), saved.get("poster_url", "").strip()
    shown, _summary = nexus_page(project, config, state, logo or "LOGO_LINK",
                                 poster or ("POSTER_LINK" if (folder / "poster.png").is_file() else ""))
    pictures = {logo or "LOGO_LINK": "logo.png", poster or "POSTER_LINK": "poster.png"}
    (folder / "nexus_description.txt").write_text(text, encoding="utf-8")
    (folder / "nexus_summary.txt").write_text(summary + "\n", encoding="utf-8")
    (folder / "nexus_preview.html").write_text(bbcode_html(shown, title, pictures), encoding="utf-8")
    return folder, text, summary


# ------------------------------------------------------- safety copies, open a project

BACKUP = {"changed": False, "project": None}
BACKUP_SECONDS = 120


def my_garments():
    if not bpy.data:  # Blender is already closing
        return []
    return [c for c in bpy.data.collections if c.get("cp77_auto") and body_meshes(c)]


def backup_file():
    """The project's folder once the clothing was exported, before that the config folder."""
    root = project_root(read_config())
    ours = any(c.get("cp77_built", "").rpartition("|")[0] == str(root) for c in my_garments())
    if ours and root.is_dir():
        (root / "blender").mkdir(exist_ok=True)
        return root / "blender" / "autosave.blend"
    return config_folder() / "autosave.blend"


def keep_copy():
    """Save a copy of the scene, so nothing is lost when Blender closes or crashes."""
    if not BACKUP["changed"] or not my_garments():
        return None
    try:
        path = backup_file()
        fresh = path.with_name("autosave_new.blend")  # a crash never leaves half a file
        bpy.ops.wm.save_as_mainfile(filepath=str(fresh), copy=True, check_existing=False)
        os.replace(fresh, path)
        BACKUP["changed"] = False
        return path
    except (RuntimeError, OSError, ValueError) as error:
        print(f"[CP77] Safety copy not saved: {error}")
        return None


@bpy.app.handlers.persistent
def note_change(*_args):
    BACKUP["changed"] = True


@bpy.app.handlers.persistent
def before_leaving(*_args):
    try:
        keep_copy()
    except TypeError:  # Python is already shutting down
        pass


def backup_timer():
    if bpy.app.is_job_running("RENDER") or any(
            window.modal_operators for window in bpy.context.window_manager.windows):
        return 10  # not in the middle of a brush stroke
    keep_copy()
    return BACKUP_SECONDS


def load_blend(path):
    try:
        return "FINISHED" in bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    except RuntimeError as error:
        print(f"[CP77] {path.name} could not be opened: {error}")
        return False


def adopt_project(root):
    """Point the panel at this project, so the next export goes back into it."""
    settings, state = bpy.context.scene.cp77_bridge, read_state(root)
    try:
        text = next(root.glob("*.cpmodproj")).read_text(encoding="utf-8-sig")
        author = re.search("<Author>(.*?)</Author>", text, re.S)
        author = unescape(author[1].strip()) if author else ""
    except (StopIteration, OSError):
        author = ""
    if root.parent != projects_folder(read_config()):
        settings.projects = str(root.parent)
    name = state.get("mod_name", "")
    if "prefix" in state:
        settings.prefix = state["prefix"]
    names = mod_names({"mod_name": name or root.name, "prefix": settings.prefix})
    known = root.name in (safe_name(name), names[2])
    settings.mod_name = name if name and known else names[1] if known else root.name
    settings.author = state.get("author", author)
    settings.store_name = state.get("store_name", "")
    if state.get("line_name"):
        settings.line_name = state["line_name"]
    for key in ("appearance", "store_icon", "store_mode", "store_link"):
        if key in state:
            setattr(settings, key, state[key])
    for garment in my_garments():  # the folder may have been moved
        old = garment.get("cp77_built", "").rpartition("|")[2]
        if old:
            garment["cp77_built"] = f"{root}|{old}"


def material_from_files(material, folder, stem, shared=None, thin=None):
    """Principled BSDF from the .png files that the add-on made for this material."""
    files = {channel: folder / f"{stem}_{suffix}.png" for channel, suffix in (
        ("BaseColor", "d"), ("Normal", "n"), ("Roughness", "r"), ("Metalness", "m"))}
    if shared:  # colours can use a texture of another colour
        files = {channel: folder / shared[channel] for channel in files if channel in shared}
    show_textures(material, {channel: str(path) for channel, path in files.items()})
    material["cp77_name"] = stem
    shader, found = principled(material), [c for c, path in files.items() if path.is_file()]
    if "BaseColor" in found:
        node = shader.inputs["Base Color"].links[0].from_node
        pixels = np.empty(node.image.size[0] * node.image.size[1] * 4, np.float32)
        node.image.pixels.foreach_get(pixels)
        if thin and (folder / thin).is_file():  # the see-through layer has the rest of the fabric
            layer = bpy.data.images.load(str(folder / thin))
            if tuple(layer.size) == tuple(node.image.size):
                more = np.empty_like(pixels)
                layer.pixels.foreach_get(more)
                pixels[3::4] = np.maximum(pixels[3::4], more[3::4])
                node.image = node.image.copy()
                node.image.pixels.foreach_set(pixels)
                node.image.pack()
            bpy.data.images.remove(layer)
        if pixels[3::4].min() < 0.99:
            material.node_tree.links.new(node.outputs["Alpha"], shader.inputs["Alpha"])
    if "Normal" in found:  # the game uses DirectX normals, Blender OpenGL
        image = shader.inputs["Normal"].links[0].from_node.inputs["Color"].links[0].from_node.image
        if not image.get("cp77_opengl"):  # several colours can share this image
            pixels = np.empty(image.size[0] * image.size[1] * 4, np.float32)
            image.pixels.foreach_get(pixels)
            pixels[1::4] = 1 - pixels[1::4]
            image.pixels.foreach_set(pixels)
            image.pack()
            image["cp77_opengl"] = True
    return bool(found)


def material_names(root, item, count, folder):
    """Material of every submesh. The .glb has no materials, so look where they were noted."""
    names = read_state(root).get("items", {}).get(item, {}).get("materials")
    report = root / "blender" / "REPORT.txt"
    if not names and report.is_file():  # exported before version 4.7
        lines, names = report.read_text(encoding="utf-8").splitlines(), []
        start = next((n for n, line in enumerate(lines) if line.lower() == item), len(lines))
        for line in lines[start + 1:]:
            if not line.startswith("  "):
                break
            found = re.match(r"  submesh_\d+ = material (.+)", line)
            names += [safe_name(found[1]).lower()] if found else []
    if not names or len(names) != count:
        stems = [p.name[:-len("_d.png")] for p in sorted(folder.glob("*_d.png"))]
        names = stems * count if len(stems) == 1 else [f"{item}_{n:02d}" for n in range(count)]
    return names


def garment_from_glb(path, body, key, item, info, names):
    """A garment of an existing project, rebuilt from its exported .glb."""
    known = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path), merge_vertices=True)
    added = [o for o in bpy.data.objects if o not in known]
    parts = sorted((o for o in added if o.type == "MESH" and o.vertex_groups and o.data.polygons
                    and not re.search("LOD_[^1]", o.name)), key=lambda o: o.name)
    rigs = [o for o in added if o.type == "ARMATURE"]
    if not parts or not rigs:
        for obj in added:
            bpy.data.objects.remove(obj)
        raise ValueError("this file contains no weighted mesh.")
    main, base = armature_of(body), body_meshes(body)[0]
    bones = {b.name for b in main.data.bones}
    neck = info.get("neck", int("Neck1" in rigs[0].data.bones))
    own = any(g.name not in bones for o in parts for g in o.vertex_groups)  # moving cloth
    collection = bpy.data.collections.new(f"{item}_CP77")
    bpy.context.scene.collection.children.link(collection)
    rig = rigs[0].copy() if own else main.copy()
    rig.data = rig.data.copy()
    collection.objects.link(rig)
    to_local = np.linalg.inv(np.array(base.matrix_world))
    made = []
    for number, part in enumerate(parts):
        mesh = part.data
        obj = bpy.data.objects.new(f"submesh_{number:02d}_LOD_1", mesh)
        obj.shape_key_clear()
        mesh.transform(Matrix((to_local @ np.array(part.matrix_world)).tolist()))
        clean_layers(mesh)
        collection.objects.link(obj)
        obj.parent = rig
        obj.matrix_parent_inverse = base.matrix_parent_inverse.copy()
        obj.matrix_basis = base.matrix_basis.copy()
        obj.modifiers.new("Armature", "ARMATURE").object = rig
        made.append(obj)
    for obj in added:
        bpy.data.objects.remove(obj)
    bpy.context.view_layer.update()
    missing, materials, chunks = [], {}, names(len(made))

    def material(name):
        if name not in materials:
            materials[name] = bpy.data.materials.new(name)
            if not material_from_files(materials[name], path.parent / "textures", name,
                                       info.get("textures", {}).get(name),
                                       info.get("textures", {}).get(f"{name}_sheer", {})
                                       .get("DiffuseTexture")):
                missing.append(name)
        return materials[name]

    for obj, name in zip(list(made), chunks):
        if name.endswith("_sheer"):  # made again at every export
            made.remove(obj)
            bpy.data.objects.remove(obj)
        else:
            wear(obj, material(name))
    collection["cp77_auto"], collection["cp77_body_key"] = True, key
    collection["cp77_neck"] = neck
    if own:
        collection["cp77_drape"] = True
    label_garment(collection, item, info.get("title", ""))
    if info.get("slot") in SLOTS:
        collection.cp77_outfit_slot = info["slot"]
    collection.cp77_price = int(info.get("price", collection.cp77_price))
    collection.cp77_icon = info.get("icon", "")
    for name, allowed in (("press", ("AUTO", "ON", "OFF")), ("squeeze", ("AUTO", "ON", "OFF")),
                          ("feet", ("AUTO", *FEET)), ("jade", tuple(JADE))):
        if info.get(name) in allowed:
            setattr(collection, f"cp77_{name}", info[name])
    collection.cp77_heel = float(info.get("angle", 0))
    collection.cp77_thin = "OFF" not in (info.get("thin"), info.get("sheer"))
    if info.get("thin") in ("SOFT", "CUTOUT", "FILM"):
        collection.cp77_thin_mode = info["thin"]
    slots = [slot_of(obj) for obj in made]
    for look in info.get("colors", ()):
        worn = [name for name in look["chunks"] if not name.endswith("_sheer")]
        if len(worn) == len(slots):
            color = add_color(collection, look["label"], look["origin"],
                              {slot: material(name) for slot, name in zip(slots, worn)})
            color.also = look.get("also", "")
            refresh_swatch(color)
    if collection.cp77_colors:
        pick_color(collection, 0)
    return collection, missing


def rebuild_project(root):
    """Open a project without a .blend file, from its meshes. Returns (garments, report)."""
    config, state = read_config(), read_state(root)
    if not config["bodies"]:
        raise ValueError("Open Setup first: the clothing needs V's body.")
    codes = {body["code"]: key for key, body in config["bodies"].items()}
    raw, archive = root / "source" / "raw", root / "source" / "archive"
    files = {path.relative_to(raw).with_suffix(""): path for path in sorted(raw.rglob("*.glb"))}
    for path in sorted(archive.rglob("*.mesh")):  # made in WolvenKit, never exported to .glb
        files.setdefault(path.relative_to(archive).with_suffix(""), path)
    chosen = {}
    for place, path in files.items():
        code = next((c for c in sorted(codes, key=len, reverse=True)
                     if place.name.endswith(f"_{c}")), None)
        item = place.name[:-len(code) - 1] if code else place.name
        if not code and place.name.endswith("_base_body"):
            item = place.name[:-len("_base_body")]
        if item not in chosen or (code and not chosen[item][1]):  # one body is enough
            chosen[item] = path, code
    for old in bpy.data.collections:
        if old.get("cp77_auto") or old.get("cp77_body"):
            old.hide_viewport = True
    garments, lines, shown = [], [], None
    for item, (path, code) in chosen.items():
        lines.append(item)
        try:
            key = codes.get(code) or next(iter(config["bodies"]))
            body = body_of(body_profile(config, key))
            body.hide_viewport = False
            shown = body
            if path.suffix == ".mesh":
                path = mesh_to_glb(path, bpy.context.scene.cp77_bridge)
            garment, missing = garment_from_glb(
                path, body, key, item, state.get("items", {}).get(item, {}),
                lambda count, item=item, folder=path.parent / "textures": material_names(
                    root, item, count, folder))
            garments.append(garment)
            if state.get("items", {}).get(item):
                garment["cp77_built"] = f"{root}|{item}"
            lines.append(f"  opened from {path.name}")
            lines += [f"  no textures found for material {name}" for name in missing]
        except (ValueError, RuntimeError, OSError) as error:
            lines.append(f"  FAILED: {error}")
    if garments:
        settings = bpy.context.scene.cp77_bridge
        settings.body, settings.garment = shown, garments[-1]
    return garments, lines


def open_folder(folder):
    if hasattr(os, "startfile"):
        os.startfile(folder)  # Windows only


def update_from_daz(result):
    """The DAZ toolkit asked for an update: install it and let the new version write new DAZ scripts."""
    def answer(*lines):
        if result:
            Path(result).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("[CP77]", " / ".join(lines), flush=True)

    try:
        repo = read_config()["settings"].get("repo") or "idnayar/cp77_daz_bridge"
        version, data = fetch_release(repo)
        if version <= bl_info["version"]:
            refresh_scripts(force=True)
            answer("ok", version_text(bl_info["version"]),
                   f"Version {version_text(bl_info['version'])} is already the latest; the DAZ scripts were renewed.")
            return
        target = Path(__file__).resolve()
        shutil.copy2(target, config_folder() / f"backup_{version_text(bl_info['version'])}.py")
        fresh = target.with_suffix(".new")
        fresh.write_bytes(data)
        os.replace(fresh, target)
        try:  # the new version writes its own DAZ scripts
            done = subprocess.run([bpy.app.binary_path, "-b", "--python", str(target), "--", "--write-scripts"],
                                  capture_output=True, text=True, timeout=240).returncode == 0
        except (OSError, subprocess.SubprocessError):
            done = False
        note = "" if done else " The DAZ scripts are renewed the next time Blender opens."
        answer("ok", version_text(version), f"Updated to version {version_text(version)}.{note}")
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        answer("failed", "", str(error))


def command_line():
    """Called by the DAZ script: blender [-b] --python this_file.py -- --job folder [--tweak]

    Also: --update [--result file] (install the latest version) and --write-scripts (renew the DAZ scripts).
    """
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if "--update" in arguments:
        update_from_daz(arguments[arguments.index("--result") + 1] if "--result" in arguments[:-1] else "")
        return True
    if "--write-scripts" in arguments:
        refresh_scripts(force=True)
        return True
    if "--job" not in arguments:
        return False
    job = arguments[arguments.index("--job") + 1]
    refresh_scripts()  # after an update, also when Blender only runs in the background
    if "--tweak" not in arguments:
        folder, _done, _failed = run_job(job)
        open_folder(folder)
        return True
    if not hasattr(bpy.types, "CP77_PT_bridge_top"):
        register()

    def start():  # wait until the Blender window is ready
        try:
            bpy.ops.cp77bridge.open_job(job=job)
        except RuntimeError as error:  # the operator's own message, without a traceback
            text = str(error).strip().removeprefix("Error: ")
            print(f"[CP77] {text}")

            def message(popup, _context):
                for line in textwrap.wrap(text, 90):
                    popup.layout.label(text=line)

            for window in bpy.context.window_manager.windows[:1]:
                with bpy.context.temp_override(window=window):
                    bpy.context.window_manager.popup_menu(
                        message, title="The clothing was not opened", icon="ERROR")

    bpy.app.timers.register(start, first_interval=0.5)
    return True


# ------------------------------------------------------------------ settings

TABS = (("CLOTHES", "Clothes", "Open clothing from DAZ Studio and choose its name, slot and colours"),
        ("FIT", "Fit", "Test poses, weights and moving cloth"),
        ("MOD", "Mod", "Name the mod, export it and share it"),
        ("SETUP", "Setup", "V's body, folders and updates"))
TAB_ICONS = {"CLOTHES": "MATCLOTH", "FIT": "MOD_CLOTH", "MOD": "PACKAGE", "SETUP": "PREFERENCES"}
STATUS = {"bodies": None, "last": None, "note": ""}  # prepared bodies, so drawing does not have to read a file

FIGURES = (
    ("Genesis 8/Female/Genesis8Female.dsf", "Genesis 8 Female"),
    ("Genesis 8/Male/Genesis8Male.dsf", "Genesis 8 Male"),
    ("Genesis 8/Female 8_1/Genesis8_1Female.dsf", "Genesis 8.1 Female"),
    ("Genesis 8/Male 8_1/Genesis8_1Male.dsf", "Genesis 8.1 Male"),
    ("Genesis 9/Base/Genesis9.dsf", "Genesis 9"),
    ("Genesis 3/Female/Genesis3Female.dsf", "Genesis 3 Female"),
    ("Genesis 3/Male/Genesis3Male.dsf", "Genesis 3 Male"),
)


_loading = False


def remember(name):
    """Update callback: save one setting the moment it changes."""
    def update(settings, _context):
        if _loading:
            return
        value = getattr(settings, name)
        if isinstance(value, str) and value.startswith("//"):
            value = bpy.path.abspath(value)  # relative paths only work in this .blend file
        store({name: value})
    return update


def store(values):
    try:
        config = read_config()
        config["settings"].update(values)
        write_config(config)
    except (ValueError, OSError) as error:
        print(f"[CP77] Setting not saved: {error}")


def load_settings(scene):
    """Put the saved settings into the panel, whatever the .blend file contains."""
    global _loading
    settings = scene.cp77_bridge
    try:
        saved = read_config()["settings"]
    except (ValueError, OSError) as error:
        print(f"[CP77] Settings not loaded: {error}")
        return
    adopted = {}  # folders that older versions kept elsewhere
    for name in ("library", "cli", "game"):
        value = getattr(settings, name) or getattr(addon_preferences(), name, "")
        if value and not saved.get(name):
            adopted[name] = saved[name] = bpy.path.abspath(value)
    _loading = True
    try:
        for name in (*DEFAULTS, *PLACES):
            if name in saved:
                try:
                    setattr(settings, name, saved[name])
                except (TypeError, ValueError):
                    continue  # value from an older version
        settings.loaded = True
    finally:
        _loading = False
    if adopted:
        store(adopted)


@bpy.app.handlers.persistent
def on_load(_file=None):
    for scene in bpy.data.scenes:
        load_settings(scene)
    root, BACKUP["project"] = BACKUP["project"], None
    if root:
        adopt_project(root)
    BACKUP["changed"] = False


def first_load():
    on_load()
    if bpy.app.background:
        return
    refresh_scripts()
    settings = bpy.context.scene.cp77_bridge
    if settings.auto_check and settings.repo and bpy.app.online_access:
        threading.Thread(target=check_quietly, args=(settings.repo,), daemon=True).start()
        bpy.app.timers.register(show_update, first_interval=2)


# -------------------------------------------------------------------- update

UPDATE = {"version": None, "busy": False, "installed": False}


def repo_name(value):
    """'owner/repo' from the setting or from a full GitHub address."""
    match = re.fullmatch(
        r"(?:https?://)?(?:www\.)?(?:github\.com/)?([\w.-]+)/([\w.-]+?)(?:\.git)?/?",
        value.strip())
    if not match:
        raise ValueError("Set 'Update from' in the add-on preferences, for example owner/cp77_daz_bridge.")
    return f"{match[1]}/{match[2]}"


def latest_commit(repo):
    """The newest commit, so the download is never an old copy from GitHub's 5-minute cache."""
    request = urllib.request.Request(
        f"https://api.github.com/repos/{repo_name(repo)}/commits/HEAD",
        headers={"User-Agent": "CP77-DAZ-Bridge", "Accept": "application/vnd.github.sha"})
    try:
        with urllib.request.urlopen(request, timeout=10) as answer:
            sha = answer.read(100).decode("ascii", "ignore").strip()
        return sha if re.fullmatch("[0-9a-f]{40}", sha) else "HEAD"
    except (OSError, ValueError):
        return "HEAD"


def fetch_release(repo):
    """Download the add-on and make sure it is complete. Returns (version, contents)."""
    url = f"https://raw.githubusercontent.com/{repo_name(repo)}/{latest_commit(repo)}/cp77_daz_bridge.py"
    request = urllib.request.Request(url, headers={"User-Agent": "CP77-DAZ-Bridge"})
    try:
        with urllib.request.urlopen(request, timeout=20) as answer:
            data = answer.read(8_000_000)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise ValueError("cp77_daz_bridge.py is not in that repository. It must be public, "
                             "with the file in the top folder.") from None
        raise ValueError(f"GitHub answered {error.code}. Try again later.") from None
    except OSError as error:
        raise ValueError(f"Could not reach GitHub: {error}") from None
    try:
        tree = ast.parse(data.decode("utf-8"))
        info = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and getattr(n.targets[0], "id", "") == "bl_info")
        if info["name"] != bl_info["name"] or not data.rstrip().endswith(b"register()"):
            raise ValueError
        return tuple(info["version"]), data
    except (ValueError, SyntaxError, StopIteration, KeyError, TypeError):
        raise ValueError("The file in the repository is damaged or not this add-on. Nothing was changed.") from None


def check_quietly(repo):  # runs in another thread, so it must not touch bpy
    UPDATE["busy"] = True
    try:
        version, _data = fetch_release(repo)
        UPDATE["version"] = version if version > bl_info["version"] else None
    except ValueError as error:
        print(f"[CP77] Update check: {error}")
    finally:
        UPDATE["busy"] = False


def show_update():
    if UPDATE["busy"]:
        return 1
    if UPDATE["version"]:
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                area.tag_redraw()
    return None


def version_text(version):
    return ".".join(map(str, version))


def draw_update(layout):
    if UPDATE["installed"]:
        layout.label(text="Update installed. Restart Blender.", icon="CHECKMARK")
    elif UPDATE["version"]:
        layout.operator("cp77bridge.update", icon="IMPORT",
                        text=f"Install version {version_text(UPDATE['version'])}")


def addon_preferences():
    addon = bpy.context.preferences.addons.get(__name__)
    return addon.preferences if addon else None


class CP77BridgePreferences(bpy.types.AddonPreferences):
    bl_idname = __name__

    # Only read once, to take over folders saved before 4.0.
    library: StringProperty(options={"HIDDEN"})
    cli: StringProperty(options={"HIDDEN"})
    game: StringProperty(options={"HIDDEN"})

    def draw(self, context):
        settings, layout = context.scene.cp77_bridge, self.layout
        layout.label(text="In the 3D Viewport, press N and open the CP77 DAZ tab.", icon="INFO")
        layout.use_property_split = True
        for name in ("library", "game", "cli", "head", "projects", "output", "repo"):
            layout.prop(settings, name)
        draw_about(layout, settings, context)


def draw_credits(layout):
    layout.operator("wm.url_open", text=f"Made by {AUTHOR}", icon="URL").url = AUTHOR_URL


def change_pose(settings, _context):
    if not settings.body:
        return
    collections = [settings.body] + [c for c in bpy.data.collections if c.get("cp77_auto")]
    if settings.garment and settings.garment not in collections:
        collections.append(settings.garment)
    try:
        show_pose(collections, cyberpunk_joints(settings.body), settings.pose)
    except ValueError as error:
        print(f"[CP77] {error}")


def saved_props():
    """Properties that are written to the settings file when they change."""
    made = {
        "library": StringProperty(
            name="DAZ library", subtype="DIR_PATH",
            description="Folder with 'data', 'People' and 'Scripts'. Empty = find it automatically"),
        "figure": EnumProperty(
            name="Figure", default=FIGURES[0][0],
            items=[("AUTO", "All female figures", "Including Genesis 9")]
            + [(path, label, "") for path, label in FIGURES]
            + [("CUSTOM", "Other file", "Pick a .dsf file yourself")]),
        "figure_file": StringProperty(name="Figure .dsf", subtype="FILE_PATH"),
        "label": StringProperty(
            name="Body name", default="Angel", description="Name of the sliders in DAZ Studio"),
        "code": StringProperty(
            name="Body code", default="angel",
            description="ArchiveXL {body} value and file name suffix; vanilla = base_body"),
        "output": StringProperty(
            name="Output folder", subtype="DIR_PATH",
            description="Empty = Documents/CP77 Clothing"),
        "prefix": StringProperty(
            name="Prefix", default=PREFIX,
            description="Put before the name of the mod, the items and the store. File names "
                        "and item IDs use _ instead of spaces"),
        "mod_name": StringProperty(
            name="Mod name", description="Name of the mod, without the prefix"),
        "line_name": StringProperty(
            name="Item name",
            description="One catchy name for every item of this mod. Only the part of the clothing "
                        "and the colour differ: Phantom gives 'Phantom Thong Black' and 'Phantom "
                        "Necklace Red'. Empty: one is picked when clothing arrives"),
        "author": StringProperty(
            name="Author", description="Written in the project. Without a prefix it is also the "
                                       "first folder inside the mod"),
        "appearance": StringProperty(
            name="Appearance", default="default",
            description="Appearance name in the .mesh; must match the one in your item files"),
        "projects": StringProperty(
            name="Projects folder", subtype="DIR_PATH",
            description="Where WolvenKit projects are stored. "
                        "Empty = 'WolvenKit projects' in the output folder"),
        "item_files": BoolProperty(
            name="Make item files", default=True,
            description="Also make the .ent, .app, .csv, .json, .yaml and .xl files. Turn off if "
                        "you made them yourself in WolvenKit"),
        "daz_colors": BoolProperty(
            name="Find colours in DAZ",
            description="Add the other colours of the clothing, from the material presets in the "
                        "DAZ library"),
        "engine": BoolProperty(
            name="Fast engine",
            description="Compiled engine for closest points and smoothing, on every processor core. Off: "
                        "Blender's own Python tools (slower, same result)"),
        "cli_threads": BoolProperty(
            name="WolvenKit in the background",
            description="During a build, WolvenKit works on each garment while Blender goes on with the next. "
                        "Off: one step after the other (slower), for finding the cause of a problem"),
        "hot": BoolProperty(
            name="Take clothing in this Blender",
            description="When Blender is already open, DAZ Studio sends the clothing straight to it: no new "
                        "Blender starts and the body is already loaded. Your current work is kept as a "
                        "safety copy first"),
        "gpu": BoolProperty(
            name="Use the graphics card",
            description="Render icons, posters and large texture bakes on the graphics card (OptiX on "
                        "NVIDIA RTX, else CUDA, HIP, Metal or oneAPI). Off: the processor renders"),
        "live": BoolProperty(
            name="Live preview",
            description="Show changes of the fit settings (Auto fit, Out of skin, gap, hollows and "
                        "the rest) right away: the chosen garment is built again from what DAZ "
                        "Studio sent. Hand edits on it are lost, so turn this off before editing"),
        "match_colors": BoolProperty(
            name="Matching colours only",
            description="For clothing of one set (the same product name, such as a top and pants), "
                        "keep only the colours or numbers that every part has: top 02 is left out "
                        "when there are no pants 02"),
        "fancy_colors": BoolProperty(
            name="Catchy colour names",
            description="Name colours like 'Cherry Bomb' or 'Midnight & Jade' instead of 'Red' or 'Black "
                        "Green'. Matching colours of a set share one name. The item IDs keep the DAZ name"),
        "version": StringProperty(
            name="Version", default="1.0.0", description="Version of your mod, for the ZIP file"),
        "logo_url": StringProperty(
            name="Logo link", description="Link of logo.png after you uploaded it to the Images tab of your "
                                          "mod on Nexus Mods (right-click the picture, copy image address)"),
        "poster_url": StringProperty(
            name="Poster link", description="Link of poster.png after you uploaded it to Nexus Mods"),
        "nexus_extra": StringProperty(
            name="More features", description="Your own lines for the feature list, separated by ;"),
        "credits": StringProperty(
            name="Credits", description="Who made the original clothing (the DAZ product and its artist), "
                                        "separated by ;"),
        "atelier": BoolProperty(
            name="Virtual Atelier store",
            description="Add a shop with the garments of this mod. Without the mod Virtual "
                        "Atelier the game ignores it"),
        "store_name": StringProperty(
            name="Store",
            description="Name of the shop. Mods with the same name share one shop. "
                        "Empty = a shop with the name of this mod"),
        "store_icon": StringProperty(
            name="Icon", subtype="FILE_PATH",
            description="Picture of the shop, square, at least 200 x 200. Empty = standard icon"),
        "store_mode": EnumProperty(
            name="Store", default="OWN", items=[
                ("OWN", "Made in this mod", "This mod carries the store itself (its script and icon), "
                                            "so it works on its own"),
                ("JOIN", "Already made", "The store already exists in another mod of yours, such as the "
                                         "store's own mod. This mod only adds its items to it, and players "
                                         "need that mod too")]),
        "store_link": StringProperty(
            name="Store mod link", description="Nexus Mods page of the mod that has the store, for the "
                                               "requirements on the page of this mod"),
        "cli": StringProperty(
            name="WolvenKit.CLI.exe", subtype="FILE_PATH",
            description="Optional. Reads and writes .mesh files without opening WolvenKit"),
        "head": StringProperty(
            name="V's head (.glb)", subtype="FILE_PATH",
            description=("Optional. h0_000_pwa_c__basehead exported with WolvenKit. Necklaces, collars "
                         "and hats follow its weights. Empty = read it from the game")),
        "game": StringProperty(
            name="Game folder", subtype="DIR_PATH",
            description="Optional, only used with WolvenKit.CLI. Empty = find it automatically"),
        "jade_folder": StringProperty(
            name="JADE", subtype="DIR_PATH",
            description="Folder with the unpacked 'FOR MODDERS' packages of JADE cloth physics (Long Skirt, "
                        "Short Skirt, ...) from Nexus Mods. Their files go into your mods, never into this "
                        "add-on"),
        "repo": StringProperty(
            name="Update from", default="idnayar/cp77_daz_bridge",
            description="Public GitHub repository that contains cp77_daz_bridge.py"),
        "auto_check": BoolProperty(
            name="Check at startup", default=True,
            description="Only tells you. Nothing is installed until you click the button"),
        "budget": IntProperty(
            name="Max vertices", min=1000, max=400000,
            description="For the whole garment. Anything above this is decimated"),
        "split": BoolProperty(name="Split by material"),
        "push": BoolProperty(
            name="Push out of the skin",
            description="Move points of the clothing that are inside V's skin just outside it. "
                        "The rest keeps its shape"),
        "gap": FloatProperty(
            name="Skin gap", min=0, max=0.02, precision=4, subtype="DISTANCE"),
        "double": BoolProperty(
            name="Both sides", default=True,
            description="Cyberpunk draws only the front of each face, so single-layer cloth is "
                        "see-through from behind and inside. The exported mesh gets a back side "
                        "for every open piece of fabric (Blender keeps one layer to edit)"),
        "hug": BoolProperty(
            name="Hug the skin",
            description="Underwear, stockings and other tight clothing that floats off the skin is "
                        "pulled onto it (keeping the gap), so a thong does not hang loose between "
                        "the legs. Layers of the fabric stay apart; bows and loose parts stay"),
        "auto_fit": BoolProperty(
            name="Auto fit",
            description=("Fit clothing to V's body in Blender, span hollows and loosen it for "
                         "motion. Off: clothing keeps the shape it has in DAZ Studio; only points "
                         "inside the skin are pushed out (Out of skin) and the weights are made")),
        "loosen_by": FloatProperty(
            name="Loosen by", min=0.0002, max=0.02, precision=4, subtype="DISTANCE",
            description="How far 'Loosen' moves fabric near the skin away from it"),
        "hollows": FloatProperty(
            name="Span hollows", min=0, max=1, subtype="FACTOR",
            description=("How far fabric spans the cleavage, the crease under the chest and between "
                         "the buttocks instead of sinking in. Underwear, socks, gloves and clothing "
                         "simulated with dForce stay as they are")),
        "preset": StringProperty(name="Preset", description="The preset last used"),
        "kind": EnumProperty(name="Default type", items=[
            ("TIGHT", "Bikini / tight", "Bikinis, lingerie and other clothing close to the skin. "
             "Imported the proven way: the shape from DAZ Studio (dForce drape included) is kept and "
             "only fitted to the skin; none of the dress steps"),
            ("DRESS", "Dress / loose", "Dresses, skirts and other loose clothing draped with dForce. "
             "Uses the simulation result, moves a drape made on plain Genesis onto V's body and "
             "lets frills and trims follow the dress")]),
        "shape": EnumProperty(name="Fit to body", items=[
            ("BLENDER", "In Blender", "Fit the original clothing straight to V's body"),
            ("DAZ", "From DAZ", "Use the shape that DAZ Studio made with its morph")]),
        "repair": BoolProperty(
            name="Fix clipping in motion",
            description="Loosen the garment where skin pokes through in five test poses"),
        "loosen": FloatProperty(
            name="Max loosening", min=0.001, max=0.05, precision=4, subtype="DISTANCE"),
        "weights": EnumProperty(name="Fit", items=[
            ("AUTO", "Automatic", "Follows the body; loose parts are smoothed like a skirt"),
            ("BODY", "Tight", "Follows the nearest skin everywhere")]),
        "weight_smooth": IntProperty(
            name="Smoothing", min=0, max=200,
            description="3 for tight clothing, 40 or more for skirts"),
        "support": BoolProperty(name="GarmentSupport"),
        "support_offset": FloatProperty(
            name="Offset", min=0, max=0.01, precision=4, subtype="DISTANCE"),
        "presses": BoolProperty(
            name="Compress layers below",
            description="For all garments. Per garment it can be set in Clothes > More > Below"),
        "textures": BoolProperty(name="Save textures"),
        "texture_size": EnumProperty(name="Max texture size", items=[
            (size, size, "") for size in ("1024", "2048", "4096")]),
        "all_bodies": BoolProperty(
            name="Export for every prepared body",
            description="Also refit the garment to the other bodies from Setup"),
    }
    for name, prop in made.items():
        prop.keywords["update"] = remember(name)
        if name in DEFAULTS:
            prop.keywords["default"] = DEFAULTS[name]
    saving, naming = made["line_name"].keywords["update"], made["mod_name"].keywords["update"]

    def new_line_name(settings, context):
        saving(settings, context)
        if not _loading:
            names = saved_line_names()
            names[settings.mod_name.strip()] = settings.line_name
            store({"line_names": names})  # one item name per mod
            retitle_all(settings.line_name)

    def new_mod_name(settings, context):
        global _loading
        naming(settings, context)
        if _loading:
            return
        known = saved_line_names().get(settings.mod_name.strip(), "")
        _loading = True  # the clothing keeps its names until a new item name is chosen
        try:
            settings.line_name = known
        finally:
            _loading = False
        store({"line_name": known})
    made["line_name"].keywords["update"] = new_line_name

    def new_engine(settings, context):
        saving_engine(settings, context)
        ENGINE.update(tried=False, lib=None)
        _REMEMBERED.clear()  # its trees were made by the other engine
    saving_engine = made["engine"].keywords["update"]
    made["engine"].keywords["update"] = new_engine

    def new_gpu(settings, context):
        saving_gpu(settings, context)
        GPU["device"] = None  # look again
    saving_gpu = made["gpu"].keywords["update"]
    made["gpu"].keywords["update"] = new_gpu
    made["mod_name"].keywords["update"] = new_mod_name
    saving_kind = made["kind"].keywords["update"]

    def new_kind(settings, context):
        saving_kind(settings, context)
        KIND["now"] = settings.kind
    made["kind"].keywords["update"] = new_kind

    def watching(name, saving):
        def update(settings, context):
            saving(settings, context)
            if not _loading and (name == "live" or settings.live):
                schedule_live()
        return update
    for name in (*LIVE_KEYS, "live"):
        if name in made:
            made[name].keywords["update"] = watching(name, made[name].keywords["update"])
    return made


class CP77ColorPart(bpy.types.PropertyGroup):
    slot: StringProperty()
    material: PointerProperty(type=bpy.types.Material)
    recolor: BoolProperty(
        name="Recolour", description="Give this material another colour; shading and patterns stay",
        update=change_tint)
    tint: FloatVectorProperty(
        name="Colour", subtype="COLOR", size=3, min=0, max=1, default=(0.02, 0.12, 0.7),
        update=change_tint)
    neutral: FloatProperty(
        name="White and black too", min=0, max=1, subtype="FACTOR", update=change_tint,
        description="0 keeps white lace, black trim and metal as they are; 1 colours everything")
    light: FloatProperty(name="Brightness", min=0, max=4, default=1, update=change_tint)


SYNCING = {"on": False}


def color_partners(color):
    """The same colour on the other garments of the set: they share its name."""
    garment = color.id_data
    name = color.shared or color.label
    out = []
    for members in garment_sets([g for g in my_garments() if hasattr(g, "cp77_colors")]):
        if garment in members:
            out += [c for g in members if g != garment for c in g.cp77_colors
                    if (c.shared or c.label) == name]
    return out


def sync_use(color, _context):
    if SYNCING["on"] or not color.shared:
        return
    SYNCING["on"] = True
    try:
        for other in color_partners(color):
            other.use = color.use
    finally:
        SYNCING["on"] = False


def sync_label(color, _context):
    if SYNCING["on"] or not color.shared or color.shared == color.label:
        return
    SYNCING["on"] = True
    try:
        for other in color_partners(color):
            other.label, other.shared = color.label, color.label
        color.shared = color.label
    finally:
        SYNCING["on"] = False


class CP77Color(bpy.types.PropertyGroup):
    label: StringProperty(name="Name", update=sync_label,
                          description="Name of the colour in the game; the same colour on the other "
                                      "garments of the set is renamed too")
    use: BoolProperty(name="Export", default=True, update=sync_use,
                      description="Put this colour in the mod; the same colour on the other garments of "
                                  "the set follows")
    shared: StringProperty()  # the name it shares with its partners
    lonely: BoolProperty()  # no matching colour on every garment of its set
    origin: StringProperty()
    also: StringProperty()  # names of presets that look the same
    plain: StringProperty()  # the DAZ name, such as 'Black'; the item ID comes from it
    sources: StringProperty()  # DAZ presets this colour came from, separated by |
    swatch: FloatVectorProperty(
        name="Average colour", subtype="COLOR", size=3, min=0, max=1, default=(0.5, 0.5, 0.5))
    parts: CollectionProperty(type=CP77ColorPart)


def garment_index(settings):
    return next((n for n, c in enumerate(bpy.data.collections) if c == settings.garment), -1)


def pick_garment(settings, number):
    """Click on a garment in the list: work on it and select it in the viewport."""
    if not 0 <= number < len(bpy.data.collections):
        return
    settings.garment = garment = bpy.data.collections[number]
    layer = bpy.context.view_layer
    if bpy.context.mode != "OBJECT" or not layer:
        return
    for obj in list(layer.objects.selected):
        obj.select_set(False)
    for obj in body_meshes(garment):
        if obj.name in layer.objects:
            obj.select_set(True)
            layer.objects.active = obj


COLOR_SET_ITEMS = []  # Blender needs the strings of dynamic enum items to stay alive


def color_set_items():
    names, seen = [], set()
    for garment in my_garments():
        for color in getattr(garment, "cp77_colors", ()):
            key = color.label.strip().lower()
            if key and key not in seen:
                seen.add(key)
                count = sum(1 for g in my_garments() for c in getattr(g, "cp77_colors", ())
                            if c.label.strip().lower() == key)
                names.append((key, color.label, f"Show {color.label} on every garment that has it ({count})"))
    COLOR_SET_ITEMS[:] = names or [("none", "No colours", "")]
    return COLOR_SET_ITEMS


def apply_color_set(settings, key=None):
    key = key or settings.color_set
    for garment in my_garments():
        colors = list(getattr(garment, "cp77_colors", ()))
        for number, color in enumerate(colors):
            if color.label.strip().lower() == key:
                if garment.cp77_color != number:
                    garment.cp77_color = number
                break


class CP77_OT_bridge_color_set(bpy.types.Operator):
    bl_idname = "cp77bridge.color_set"
    bl_label = "Next colour set"
    bl_description = "Show the next or previous colour on every garment at once"
    bl_options = {"REGISTER", "UNDO"}
    step: IntProperty(default=1)

    def execute(self, context):
        settings = context.scene.cp77_bridge
        keys = [item[0] for item in color_set_items() if item[0] != "none"]
        if not keys:
            return {"CANCELLED"}
        now = settings.color_set if settings.color_set in keys else keys[0]
        settings.color_set = keys[(keys.index(now) + self.step) % len(keys)]
        return {"FINISHED"}


def meshes_of(kind, name):
    if kind == "BODY":
        body = bpy.context.scene.cp77_bridge.body
        return [o for o in (body.all_objects if body else ()) if o.type == "MESH"]
    if kind == "OBJECT":
        obj = bpy.data.objects.get(name)
        return [obj] if obj else []
    if kind == "ALL":
        return [o for g in my_garments() for o in body_meshes(g)]
    collection = bpy.data.collections.get(name)
    return body_meshes(collection) if collection else []


def is_hidden(objects):
    layer = bpy.context.view_layer
    return bool(objects) and all(o.name not in layer.objects or o.hide_get() for o in objects)


def set_hidden(objects, hidden):
    layer = bpy.context.view_layer
    for obj in objects:
        if obj.name in layer.objects:
            obj.hide_set(hidden)


class CP77_OT_bridge_visible(bpy.types.Operator):
    bl_idname = "cp77bridge.visible"
    bl_label = "Show or hide"
    bl_options = {"REGISTER", "UNDO"}
    kind: EnumProperty(items=[(k, k, "") for k in ("GARMENT", "OBJECT", "BODY", "ALL", "SOLO")])
    name: StringProperty()

    @classmethod
    def description(cls, _context, properties):
        return {"GARMENT": "Show or hide this garment", "OBJECT": "Show or hide this mesh",
                "BODY": "Show or hide V's body", "ALL": "Show every garment",
                "SOLO": "Show only the chosen garment, or everything again"}[properties.kind]

    def execute(self, context):
        if self.kind == "ALL":
            set_hidden(meshes_of("ALL", ""), False)
        elif self.kind == "SOLO":
            garment = context.scene.cp77_bridge.garment
            others = [o for g in my_garments() if g != garment for o in body_meshes(g)]
            alone = is_hidden(others) and not is_hidden(body_meshes(garment) if garment else [])
            set_hidden(others, not alone)
            if garment:
                set_hidden(body_meshes(garment), False)
        else:
            objects = meshes_of(self.kind, self.name)
            set_hidden(objects, not is_hidden(objects))
        return {"FINISHED"}


class CP77_OT_bridge_clear_times(bpy.types.Operator):
    bl_idname = "cp77bridge.clear_times"
    bl_label = "Clear times"
    bl_description = "Forget the logged import and export times"

    def execute(self, _context):
        (config_folder() / "timings.json").unlink(missing_ok=True)
        return {"FINISHED"}


class CP77BridgeSettings(bpy.types.PropertyGroup):
    loaded: BoolProperty(options={"HIDDEN"})
    tab: EnumProperty(name="Tab", items=TABS)
    garment_index: IntProperty(get=garment_index, set=pick_garment, options={"HIDDEN"})
    color_set: EnumProperty(
        name="Colour set", items=lambda self, context: color_set_items(), update=lambda s, c: apply_color_set(s),
        description="Show this colour on every garment that has it")
    body: PointerProperty(
        name="V body", type=bpy.types.Collection, description="Collection with V's body")
    garment: PointerProperty(
        name="Garment", type=bpy.types.Collection, description="The garment you are working on")
    base: PointerProperty(
        name="Cloth rig", type=bpy.types.Collection,
        description="Cyberpunk skirt or coat that already has physics bones")
    only_selected: BoolProperty(
        name="Selected only",
        description="Transfer and Smooth only change vertices selected in Edit Mode")
    pose: EnumProperty(
        name="Pose", update=change_pose,
        items=[("rest", "Rest", "")] + [(p, p.capitalize(), "") for p in POSES],
        description="Preview the garment in motion. Export always uses the rest pose")

    def active_garment(self):
        if not self.garment or not body_meshes(self.garment):
            raise ValueError("Pick a garment first.")
        return self.garment, body_meshes(self.garment)

    def need_body(self):
        if not self.body:
            raise ValueError("Pick V's body first.")
        return self.body


CP77BridgeSettings.__annotations__.update(saved_props())


class BridgeOperator:
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        context.view_layer.update()
        if not context.scene.cp77_bridge.loaded:  # scene added after the file was opened
            load_settings(context.scene)
        try:
            message = self.work(context, context.scene.cp77_bridge)
        except (ValueError, OSError, json.JSONDecodeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, message)
        return {"FINISHED"}


class CP77_OT_bridge_update(bpy.types.Operator):
    bl_idname = "cp77bridge.update"
    bl_label = "Check for updates"
    bl_description = "Get the latest version from GitHub. The current version is kept as a backup"

    def execute(self, context):
        try:
            if not bpy.app.online_access:
                raise ValueError("Turn on 'Allow Online Access' in Preferences > System first.")
            version, data = fetch_release(context.scene.cp77_bridge.repo)
            if version <= bl_info["version"]:
                self.report({"INFO"}, f"This is the latest version ({version_text(bl_info['version'])}).")
                return {"FINISHED"}
            target = Path(__file__).resolve()
            old = version_text(bl_info["version"])
            shutil.copy2(target, config_folder() / f"backup_{old}.py")
            fresh = target.with_suffix(".new")
            fresh.write_bytes(data)
            os.replace(fresh, target)
        except (ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        UPDATE["installed"] = True
        self.report({"INFO"}, f"Version {version_text(version)} installed. Restart Blender.")
        return {"FINISHED"}


def exported_glb(mesh):
    """WolvenKit's export of this .mesh: in the project's raw folder or next to it."""
    options = [mesh.with_suffix(".glb")]
    parts = list(mesh.parts)
    for n in range(len(parts) - 2, 0, -1):
        if parts[n].lower() == "archive":
            options.insert(0, Path(*parts[:n], "raw", *parts[n + 1:]).with_suffix(".glb"))
            break
    return next((p for p in options if p.is_file()), None)


def wolvenkit_cli(value):
    """Returns (path, problem). A folder that contains WolvenKit.CLI.exe works too."""
    if not value.strip():
        return None, "WolvenKit.CLI.exe is not set. Pick it in Setup > Folders."
    path = Path(bpy.path.abspath(value.strip().strip('"')))
    if path.is_dir():
        path = path / "WolvenKit.CLI.exe"
    if path.name.lower() == "wolvenkit.exe":
        return None, ("WolvenKit.exe is the normal app. You need "
                      "WolvenKit.CLI.exe, a separate download named WolvenKit.Console.")
    if not path.is_file():
        return None, f"WolvenKit.CLI.exe was not found at {path}."
    return path, ""


def game_folder(value):
    """Game folder from the settings, or from the usual Steam, GOG and Epic locations."""
    def root(path):
        return next((p for p in (path, *path.parents)
                     if (p / "bin" / "x64" / "Cyberpunk2077.exe").is_file()), None)

    if value.strip():
        return root(Path(bpy.path.abspath(value.strip().strip('"'))))
    names = ("Program Files (x86)/Steam/steamapps/common", "SteamLibrary/steamapps/common",
             "Steam/steamapps/common", "Program Files (x86)/GOG Galaxy/Games", "GOG Games",
             "Program Files/Epic Games", "Epic Games", "Games")
    for drive in "CDEFGH" if os.name == "nt" else "":
        for name in names:
            found = root(Path(f"{drive}:/{name}/Cyberpunk 2077"))
            if found:
                return found
    return None


def mesh_to_glb(path, settings):
    twin = exported_glb(path)
    if twin:
        return twin
    cli, problem = wolvenkit_cli(settings.cli)
    game = game_folder(settings.game)
    if not problem and not game:
        problem = ("The game folder in Setup > Folders is not right. "
                   "Pick the folder that contains 'bin' and 'archive'.")
    if problem:
        raise ValueError(
            f"You picked '{path.name}', a .mesh file. Pick its .glb instead, usually in "
            f"source/raw of the WolvenKit project. Or: {problem}")
    out = Path(tempfile.mkdtemp(prefix="cp77_bridge_"))
    _failed, said = run_cli(cli, "export", path, "-o", out, "-gp", game)
    found = sorted(out.rglob("*.glb"))
    if not found:
        raise ValueError(f"WolvenKit.CLI failed: {said}")
    return found[0]


def import_body_files(context, chosen, materials=False):
    """Import body, arm and head .glb files into a BODY_ collection (the head kept apart)."""
    paths = chosen = list(chosen)
    if not all(p.is_file() for p in paths):
        raise ValueError("File not found.")
    paths = [mesh_to_glb(p, context.scene.cp77_bridge) if p.suffix.lower() == ".mesh" else p for p in paths]
    paths = list(dict.fromkeys(paths))  # a .mesh and its .glb count once
    before = set(bpy.data.objects)
    folders = set(bpy.data.collections)
    source = {}
    # Materials only when the textures came along (body mods); else the IO Suite warns about them.
    suite = getattr(context.scene, "cp77_panel_props", None)
    before_materials = getattr(suite, "with_materials", None)
    if before_materials is not None:
        suite.with_materials = materials
    try:
        for path in paths:
            known = set(bpy.data.objects)
            if hasattr(bpy.types, "IO_SCENE_GLTF_OT_cp77"):
                bpy.ops.io_scene_gltf.cp77(filepath=str(path))
            else:
                bpy.ops.import_scene.gltf(filepath=str(path))
            source.update({o: path for o in bpy.data.objects if o not in known})
    finally:
        if before_materials is not None:
            suite.with_materials = before_materials
    added = [o for o in bpy.data.objects if o not in before]
    keep = [o for o in added
            if o.type == "ARMATURE" or (o.type == "MESH" and o.vertex_groups)]
    if not any(o.type == "MESH" for o in keep):
        raise ValueError("These files contain no weighted mesh.")
    heads = [o for o in keep if is_head(o)]
    # Seam covers lie on top of the body, which already has that shape.
    covers = [o for o in keep if source.get(o) and "seamfix" in source[o].stem.lower()]
    rest = [p for p in paths if "seamfix" not in p.stem.lower()
            and not any(source.get(o) == p for o in heads)]
    if not rest:
        for obj in added:
            bpy.data.objects.remove(obj)
        raise ValueError("This is only a head. Also pick the .glb files of the body and both arms.")
    main = next((p for p in rest if "base__full" in p.stem), rest[0])
    collection = bpy.data.collections.new(f"BODY_{main.stem}")
    context.scene.collection.children.link(collection)
    if heads:  # kept apart, so clothing still uses the body's rig and weights
        folder = bpy.data.collections.new(f"HEAD_{main.stem}")
        context.scene.collection.children.link(folder)
        collection["cp77_head"] = folder.name
    for obj in added:
        if obj not in keep or obj in covers:
            bpy.data.objects.remove(obj)
            continue
        for old in list(obj.users_collection):
            old.objects.unlink(obj)
        (folder if obj in heads else collection).objects.link(obj)
    for empty in [c for c in bpy.data.collections if c not in folders and c != collection]:
        if not empty.all_objects:
            bpy.data.collections.remove(empty)
    return chosen, collection


class BodyFiles(BridgeOperator):
    """File picker for body meshes, shared by several buttons."""

    filepath: StringProperty(subtype="FILE_PATH")
    directory: StringProperty(subtype="DIR_PATH")
    files: CollectionProperty(type=bpy.types.OperatorFileListElement)
    filter_glob: StringProperty(default="*.glb;*.mesh", options={"HIDDEN"})

    def invoke(self, context, _event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def import_files(self, context):
        chosen = [Path(self.directory) / f.name for f in self.files if f.name]
        return import_body_files(context, chosen or [Path(self.filepath)])


class CP77_OT_bridge_prepare(BodyFiles, bpy.types.Operator):
    bl_idname = "cp77bridge.prepare"
    bl_label = "Create morph from body .glb"
    bl_description = "Pick the body, both arms and optionally the head together. Once per body"

    def work(self, context, settings):
        paths, settings.body = self.import_files(context)
        lines = prepare(settings, paths)
        show_report("Setup finished", lines)
        return (f"Slider 'CP77 {settings.label}' is ready. Restart DAZ Studio, select Genesis and open "
                "Parameters > Actor > CP77.")


class CP77_OT_bridge_open_job(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.open_job"
    bl_label = "Open last sent clothing"
    bl_description = "Open the clothing sent by DAZ Studio with the current settings"

    job: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def work(self, context, settings):
        job = self.job
        if not job:
            jobs = list(Path(read_config().get("jobs", "-")).glob("*/scene.json"))
            if not jobs:
                raise ValueError("Nothing was sent yet. Run CP77 Send in DAZ Studio first.")
            jobs = [p for p in jobs if finished(p)]
            if not jobs:
                raise ValueError("The last job from DAZ was cut off. Run CP77 Send again.")
            job = str(max(jobs, key=lambda p: p.stat().st_mtime).parent)
        keep_copy()
        clear_start_scene()
        garments, _body, lines, failed = open_job(job)
        BACKUP["changed"] = True
        keep_copy()
        show_report("Clothing from DAZ", lines)
        if not garments:
            raise ValueError(next((x.strip() for x in lines if "FAILED" in x), "No garments."))
        for obj in context.selected_objects:
            obj.select_set(False)
        for obj in body_meshes(settings.garment):
            obj.select_set(True)
            context.view_layer.objects.active = obj
        for area in (context.screen.areas if context.screen else ()):
            if area.type == "VIEW_3D":
                area.spaces.active.shading.color_type = "OBJECT"
        return f"{len(garments)} garments ready to tweak" + (f", {failed} failed." if failed else ".")


class CP77_OT_bridge_open_project(bpy.types.Operator):
    bl_idname = "cp77bridge.open_project"
    bl_label = "Open project"
    bl_description = ("Open a WolvenKit project (.cpmodproj) to edit its clothing again, also when the "
                      ".blend file was never saved. Your current work is kept as a safety copy")

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.cpmodproj", options={"HIDDEN"})
    recover: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def description(cls, _context, properties):
        if properties.recover:
            return "Open the safety copy of clothing that was never exported"
        return cls.bl_description

    def invoke(self, context, _event):
        if self.recover:
            return self.execute(context)
        self.filepath = str(projects_folder(read_config())) + os.sep
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        # Nothing of 'self' or 'context' may be used after another file was opened.
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if self.recover:
            copy = config_folder() / "autosave.blend"
            if not copy.is_file():
                self.report({"ERROR"}, "There is no safety copy.")
                return {"CANCELLED"}
            # Moved, so that saving the file later never ends up in the next safety copy.
            folder = result_folder(read_config())
            shutil.move(copy, folder / "recovered.blend")
            if load_blend(folder / "recovered.blend"):
                return {"FINISHED"}
            self.report({"ERROR"}, f"The safety copy is damaged: {folder / 'recovered.blend'}")
            return {"CANCELLED"}
        path = Path(bpy.path.abspath(self.filepath))
        root = path if path.is_dir() else path.parent
        if not any(root.glob("*.cpmodproj")):
            self.report({"ERROR"}, "Pick the .cpmodproj file of a WolvenKit project.")
            return {"CANCELLED"}
        keep_copy()
        folder = root / "blender"
        edit, newer, older = (folder / f"{n}.blend" for n in ("edit", "autosave", "edit_previous"))
        if newer.is_file() and (
                not edit.is_file() or newer.stat().st_mtime >= edit.stat().st_mtime):
            if edit.is_file():
                os.replace(edit, older)
            os.replace(newer, edit)
        for copy in (path for path in (edit, older) if path.is_file()):
            BACKUP["project"] = root
            if load_blend(copy):  # on_load adopts the project
                return {"FINISHED"}
        BACKUP["project"] = None
        try:
            clear_start_scene()
            adopt_project(root)
            garments, lines = rebuild_project(root)
        except (ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        show_report("Opened project", lines)
        if not garments:
            failed = next((x.strip() for x in lines if "FAILED" in x), "")
            self.report({"ERROR"}, failed or "This project contains no clothing.")
            return {"CANCELLED"}
        self.report({"INFO"}, f"{len(garments)} garments opened from the project's meshes")
        return {"FINISHED"}


class CP77_OT_bridge_store(bpy.types.Operator):
    bl_idname = "cp77bridge.store"
    bl_label = "Save store"

    action: EnumProperty(items=[(k, k, "") for k in ("SAVE", "USE", "REMOVE", "JOIN")],
                         options={"HIDDEN", "SKIP_SAVE"})
    name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    words: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    folder: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def description(cls, _context, properties):
        return {"SAVE": "Save this store with its icon, to choose it in other mods",
                "USE": "Put the garments of this mod in this store",
                "REMOVE": "Remove this store from the list. Mods that use it do not change",
                "JOIN": "Put the garments of this mod in this store, which another mod of yours already "
                        "has. This mod does not make the store again",
                }[properties.action]

    def execute(self, context):
        settings = context.scene.cp77_bridge
        if self.action == "SAVE":
            if not settings.store_name.strip():
                self.report({"ERROR"}, "Type a name for the store first.")
                return {"CANCELLED"}
            settings.store_name = save_store(settings.store_name, settings.store_icon)["name"]
            self.report({"INFO"}, f"Store '{settings.store_name}' saved")
        elif self.action == "REMOVE":
            config = read_config()
            config["stores"] = [e for e in saved_stores(config) if e["name"] != self.name]
            write_config(config)
        elif self.action == "JOIN":
            entry = save_store(self.name, "", words=self.words.split("_"), shown=self.name, folder=self.folder,
                               elsewhere=True)
            settings.store_name, settings.store_icon = entry["name"], ""
            settings.store_link = entry.get("link", "")
            settings.store_mode = "JOIN"
            self.report({"INFO"}, f"The items of this mod go in '{entry['name']}'")
        else:
            entry = find_store(read_config(), self.name) or {"name": ""}
            settings.store_name, settings.store_icon = entry["name"], entry.get("icon", "")
            settings.store_link = entry.get("link", "")
            # a store that another mod already has is not made again in this one
            config = read_config()
            try:
                here = str(project_root(config)) if config["settings"].get("mod_name", "").strip() else ""
            except (KeyError, ValueError, OSError):
                here = ""
            elsewhere = entry.get("project") and entry["project"] != here
            settings.store_mode = "JOIN" if entry.get("own_mod") or entry.get("elsewhere") or elsewhere else "OWN"
        return {"FINISHED"}


class CP77_MT_bridge_stores(bpy.types.Menu):
    bl_idname = "CP77_MT_bridge_stores"
    bl_label = "Saved stores"

    def draw(self, context):
        layout, settings = self.layout, context.scene.cp77_bridge
        config = read_config()

        def entry(text, icon, action, name=""):
            button = layout.operator("cp77bridge.store", text=text, icon=icon)
            button.action, button.name = action, name

        stores = sorted(saved_stores(config), key=lambda e: e["name"].casefold())
        for store in stores:
            entry(store["name"], "HOME", "USE", store["name"])
        known = {tuple(e.get("words", ())) for e in stores}
        try:
            here = project_root(config).name if config["settings"].get("mod_name", "").strip() else ""
        except (KeyError, ValueError, OSError):
            here = ""
        own = ()
        if config["settings"].get("mod_name", "").strip():  # the store named after this mod is its own
            plain = {**config, "settings": {**config["settings"], "store_name": ""}}
            own = tuple(store_info({"tag": ""}, plain)["words"])
        others = [f for f in found_stores(config)
                  if tuple(f["words"]) not in known and f["where"] != here and tuple(f["words"]) != own]
        if others:
            layout.separator()
            layout.label(text="In your other mods (add this mod's items to it)")
            for store in others:
                button = layout.operator("cp77bridge.store", text=f"{store['name']}   ({store['where']})",
                                         icon="LINKED")
                button.action, button.name = "JOIN", store["name"]
                button.words, button.folder = "_".join(store["words"]), store["folder"]
        layout.separator()
        entry("Own store for this mod", "FILE_NEW", "USE")
        current = find_store(config, settings.store_name)
        if current:
            layout.separator()
            entry(f"Remove '{current['name']}' from this list", "TRASH", "REMOVE", current["name"])


class CP77_OT_bridge_split(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.split"
    bl_label = "Split off selected part"
    bl_description = ("Make a separate garment, with its own .glb, from the faces selected in "
                      "Edit Mode or the submeshes selected in Object Mode")

    part: StringProperty(name="Selected part", default="bottom")
    rest: StringProperty(name="What remains", default="top")

    def invoke(self, context, _event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        self.by_face = context.mode == "EDIT_MESH"
        return super().execute(context)

    def work(self, context, settings):
        garment, objects = settings.active_garment()
        chosen = {}
        for obj in objects:
            flags = np.zeros(len(obj.data.polygons), dtype=bool)
            if self.by_face:
                obj.data.polygons.foreach_get("select", flags)
            else:
                flags[:] = obj.select_get()
            chosen[obj] = flags
        other = split_garment(garment, chosen, self.part, self.rest)
        return (f"'{garment['cp77_item']}' and '{other['cp77_item']}' are now separate garments. "
                "Each gets its own .glb.")


class ExportOperator(BridgeOperator):
    def garments(self, settings):
        settings.need_body()
        garments = [c for c in bpy.data.collections if c.get("cp77_auto")
                    and not c.hide_viewport and c.cp77_export and body_meshes(c)]
        if not garments:
            raise ValueError("No garments. Click 'Open last sent clothing' first, or tick a garment "
                             "in the list.")
        names = [c.get("cp77_item", "").lower() for c in garments]
        double = next((name for name in names if names.count(name) > 1), None)
        if double:
            raise ValueError(f"Two garments have the file name '{double}'. Change one of them.")
        settings.pose = "rest"
        for garment in garments:
            garment["cp77_body_key"] = garment.get("cp77_body_key") or safe_name(settings.label)
        return garments


class CP77_OT_bridge_finish(ExportOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.finish"
    bl_label = "Finish and export"
    bl_description = "Finish weights, GarmentSupport and textures, then save the .glb files"

    def work(self, _context, settings):
        garments, config = self.garments(settings), read_config()
        started = timing_start()
        folder, lines, done, failed = finish_all(garments, settings.body, config)
        lines += timing_save("export", started, len(garments), 0)
        write_report(folder, lines, done, failed)
        show_report("Export", lines)
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / "edit.blend"), copy=True)
        open_folder(folder)
        if failed:
            raise ValueError(f"{done} done, {failed} failed. See REPORT.txt in {folder}")
        return f"{done} garments saved in {folder}"


class CP77_OT_bridge_build(ExportOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.build"
    bl_label = "Export .archive"
    bl_description = ("Make a WolvenKit project with the garments above, create the textures from their "
                      "Principled BSDF and pack everything to a .archive. Doing it again updates the files made by the add-on and "
                      "keeps files that you changed")

    install: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def description(cls, _context, properties):
        if properties.install:
            return "Export the .archive and copy the mod to the game folder. Close the game first"
        return cls.bl_description

    def work(self, _context, settings):
        garments, config = self.garments(settings), read_config()
        started = timing_start()
        project = open_project(config)
        _raw, lines, done, failed = finish_all(garments, settings.body, config, project)
        state = write_state(project, config)
        if project["cli"] and not project["notes"]:
            try:
                lines += make_store(project, config, state)
            except (ValueError, OSError) as error:
                lines += ["", f"The Virtual Atelier store was not made: {error}"]
        lines += ["", *project["notes"][:1]]
        packed = None
        if not failed and not project["notes"]:
            try:
                packed = pack_mod(project)
                lines += ["Packed mod:", *[f"  {path.relative_to(packed).as_posix()}"
                                           for path in sorted(packed.rglob("*")) if path.is_file()]]
                if self.install:
                    install_mod(project, packed)
                    lines.append("Installed in the game.")
            except (ValueError, OSError) as error:
                project["notes"].append(str(error))
                lines.append(project["notes"][0])
        if project["spawn"]:
            lines += ["", "Cyber Engine Tweaks console:",
                      *[f"  {line}" for line in project["spawn"]]]
        folder = project["root"] / "blender"  # outside 'source', so it is never packed
        folder.mkdir(exist_ok=True)
        lines += timing_save("export", started, len(garments),
                             sum(len(made.get("suffixes", [""])) for made in project["made"].values()))
        write_report(folder, lines, done, failed)
        show_report("Mod project", lines)
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / "edit.blend"), copy=True)
        if not failed:
            for copy in (folder, config_folder()):  # the scene is in the project now
                (copy / "autosave.blend").unlink(missing_ok=True)
        BACKUP["changed"] = False
        now = datetime.datetime.now().strftime("%d %b %H:%M")
        config["last"] = [("Failed" if failed or project["notes"] else
                           "In the game" if self.install else "Packed") + f": {now}",
                          "" if self.install and not failed and not project["notes"]
                          else "The game has an older one."]
        write_config({**read_config(), "last": config["last"]})
        if failed:
            raise ValueError(f"{done} done, {failed} failed. See REPORT.txt in {folder}")
        if project["notes"]:
            raise ValueError(project["notes"][0])
        if self.install:
            return f"{done} garments installed. The console commands are in the report"
        open_folder(packed)
        return f"{done} garments packed in {packed}"


class CP77_OT_bridge_store_only(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.store_only"
    bl_label = "Make only the store"
    bl_description = ("Add or update the Virtual Atelier store of the mod that was exported before and "
                      "install it. The clothing itself is not made again. Close the game first")

    def work(self, _context, settings):
        config = read_config()
        root = project_root(config)
        if not config["settings"].get("mod_name", "").strip() or not root.is_dir():
            raise ValueError("This mod has no project yet. Open a project, or export it once.")
        settings.atelier = config["settings"]["atelier"] = True
        project = open_project(config)
        if project["notes"]:
            raise ValueError(project["notes"][0])
        state = read_state(project["root"])
        state.setdefault("items", {})
        for garment in bpy.data.collections:  # prices that were changed since the export
            info = state["items"].get(garment.get("cp77_item", "").lower())
            if info and garment.get("cp77_auto"):
                info["price"] = garment.cp77_price
        if not store_items(project, state):
            raise ValueError("This project has no items yet. Export the mod once first.")
        lines = make_store(project, config, state)
        packed = pack_mod(project)
        if project["game"]:
            install_mod(project, packed)
            lines.append("  Installed in the game.")
        show_report("Virtual Atelier store", lines)
        return lines[1] + (", installed" if project["game"] else f", packed in {packed}")


def garment_named(name):
    garment = bpy.data.collections.get(name)
    if not garment or not garment.get("cp77_auto"):
        raise ValueError("This garment does not exist any more.")
    return garment


class CP77_UL_bridge_garments(bpy.types.UIList):
    """One line per garment: in the mod or not, its colour and its name."""

    def filter_items(self, _context, data, name):
        shown = [self.bitflag_filter_item if is_garment(c) else 0 for c in getattr(data, name)]
        return shown, []

    def draw_filter(self, _context, _layout):
        pass

    def draw_item(self, _context, layout, _data, garment, _icon, _active, _name):
        layout.use_property_split = False
        row = layout.row(align=True)
        row.prop(garment, "cp77_export", text="")
        if garment.cp77_color < len(garment.cp77_colors):
            draw_swatch(row, garment.cp77_colors[garment.cp77_color])
        row.prop(garment, "cp77_title", text="", emboss=False)
        count = sum(color.use for color in garment.cp77_colors)
        side = row.row(align=True)
        side.alignment, side.enabled = "RIGHT", False
        if count > 1:
            side.label(text=f"{count} colours")
        side.label(text="Dress" if garment_kind(garment) == "DRESS" else "Tight")
        verts = sum(len(o.data.vertices) for o in body_meshes(garment))
        side.label(text=f"{verts / 1000:.1f}k" if verts >= 1000 else str(verts))
        hidden = is_hidden(body_meshes(garment))
        eye = row.operator("cp77bridge.visible", text="", icon="HIDE_ON" if hidden else "HIDE_OFF", emboss=False)
        eye.kind, eye.name = "GARMENT", garment.name


class CP77_UL_bridge_colors(bpy.types.UIList):
    def draw_item(self, _context, layout, _data, color, _icon, _active, _name):
        layout.use_property_split = False
        row = layout.row(align=True)
        row.prop(color, "use", text="")
        draw_swatch(row, color)
        row.prop(color, "label", text="", emboss=False)
        side = row.row(align=True)
        side.alignment = "RIGHT"
        if color.plain and color.plain.lower() != color.label.lower():
            plain = side.row()
            plain.enabled = False
            plain.label(text=color.plain)
        if color.lonely:
            side.label(text="", icon="UNLINKED")


class CP77_MT_bridge_colors(bpy.types.Menu):
    bl_idname = "CP77_MT_bridge_colors"
    bl_label = "More"

    def draw(self, context):
        for action, icon, text in (("FIND", "VIEWZOOM", "Find colours in DAZ library"),
                                   ("RENAME", "FONTPREVIEW", "New catchy names"),
                                   ("PLAIN", "SORTALPHA", "DAZ names"),
                                   ("ALL", "CHECKBOX_HLT", "Tick all"),
                                   ("NONE", "CHECKBOX_DEHLT", "Only the selected one")):
            color_button(self.layout, context.scene.cp77_bridge.garment, action, icon, text)


def is_garment(collection):
    return bool(collection.get("cp77_auto")) and not collection.hide_viewport


def draw_swatch(row, color):
    swatch = row.row(align=True)
    swatch.ui_units_x = 1.2
    swatch.enabled = False
    swatch.prop(color, "swatch", text="")


def color_button(layout, garment, action, icon, text=""):
    made = layout.operator("cp77bridge.color", text=text, icon=icon)
    made.action, made.garment = action, garment.name


class CP77_OT_bridge_color(bpy.types.Operator):
    bl_idname = "cp77bridge.color"
    bl_label = "Colours"
    bl_options = {"REGISTER", "UNDO"}

    action: EnumProperty(items=[(k, k, "") for k in ("START", "ADD", "REMOVE", "ALL", "NONE", "FIND", "RENAME",
                                                     "PLAIN")],
                         options={"HIDDEN", "SKIP_SAVE"})
    garment: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def description(cls, _context, properties):
        return {"START": "Make a list of colours for this garment",
                "ADD": "Make your own colour from the one that is visible now",
                "REMOVE": "Remove the selected colour from this list",
                "ALL": "Put all colours in the mod", "NONE": "Only keep the selected colour in the mod",
                "FIND": "Search the DAZ library for other colours of this garment",
                "RENAME": "New catchy names for the colours of every garment; click again for others",
                "PLAIN": "Use the DAZ names again, such as 'Black' or '02'",
                }[properties.action]

    def execute(self, _context):
        try:
            garment = garment_named(self.garment)
            sync_colors(garment)
            colors, number = garment.cp77_colors, garment.cp77_color
            if self.action in {"START", "FIND"}:
                lines = safe_colors(
                    [c for c in bpy.data.collections
                     if c == garment or (c.get("cp77_auto") and not c.hide_viewport)], read_config())
                for color in colors:
                    refresh_swatch(color)
                show = next((x.strip() for x in lines if garment.get("cp77_item", "") in x), "")
                self.report({"INFO"}, show or "Click + to make a colour")
            elif self.action in {"RENAME", "PLAIN"}:
                garments = [g for g in my_garments() if hasattr(g, "cp77_colors") and len(g.cp77_colors)]
                if self.action == "RENAME":
                    scene = bpy.context.scene
                    scene["cp77_color_turn"] = scene.get("cp77_color_turn", 0) + 1
                    name_colors(garments, scene["cp77_color_turn"])
                    self.report({"INFO"}, f"Colours renamed: {', '.join(c.label for c in colors)}")
                else:
                    SYNCING["on"] = True
                    try:
                        for g in garments:
                            for color in g.cp77_colors:
                                if color.plain:
                                    color.label = color.shared = color.plain
                    finally:
                        SYNCING["on"] = False
            elif self.action == "ADD":
                new_color(garment)
                refresh_swatch(colors[-1])
            elif self.action == "REMOVE":
                if len(colors) < 2:
                    raise ValueError("A garment needs at least one colour.")
                colors.remove(number)
                number = max(0, min(number, len(colors) - 1))
                show_color(garment, colors[number])
                pick_color(garment, number)
            else:
                for place, color in enumerate(colors):
                    color.use = self.action == "ALL" or place == number
        except (ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class CP77_OT_bridge_poster(ExportOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.poster"
    bl_label = "Make poster"
    bl_description = ("Render V's body with the clothing in all colours, 1920 x 1080, for the page of "
                      "your mod. Takes a minute or so")

    def work(self, _context, settings):
        garments, config = self.garments(settings), read_config()
        saved = config["settings"]
        if not saved.get("mod_name", "").strip():
            raise ValueError("Type a mod name first.")
        folder = project_root(config) / "release"
        count = make_poster(garments, settings.body,
                            saved.get("line_name", "").strip() or saved["mod_name"].strip(),
                            saved.get("author", "").strip(), folder / "poster.png")
        open_folder(folder)
        return f"Poster with {count} colours saved in {folder}"


class CP77_OT_bridge_release(bpy.types.Operator):
    bl_idname = "cp77bridge.release"
    bl_label = "Make ZIP for Nexus"
    bl_description = ("Pack the last export to a ZIP that mod managers can install, with a draft of the "
                      "description and the requirements")

    def execute(self, _context):
        try:
            config = read_config()
            root = project_root(config)
            if not config["settings"].get("mod_name", "").strip() or not root.is_dir():
                raise ValueError("Click 'Export .archive' first.")
            target = make_release(open_project(config), config, read_state(root))
        except (ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        open_folder(target.parent)
        self.report({"INFO"}, f"{target.name} and nexus_description.txt saved in {target.parent}")
        return {"FINISHED"}


class CP77_OT_bridge_store_mod(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.store_mod"
    bl_label = "Store as its own mod"
    bl_description = ("Make the store alone as a separate mod (its script and icon, no clothing), as a ZIP "
                      "to put on Nexus Mods. Then your clothing mods only add their items to it "
                      "(Store: Already made). Close the game first")

    def work(self, context, settings):
        target, lines = make_store_mod(read_config())
        settings.store_mode = "JOIN"
        show_report("Store as its own mod", [*lines, f"  ZIP: {target}",
                    "  This mod now only adds its items to the store (Store: Already made)."])
        open_folder(target.parent)
        return f"Store mod ready: {target.name}"


class CP77_OT_bridge_nexus_page(bpy.types.Operator):
    bl_idname = "cp77bridge.nexus_page"
    bl_label = "Make Nexus page"
    bl_description = ("Write the description of the mod for Nexus Mods in BBCode, with a logo, the features "
                      "and every colour with its swatch. Copied to the clipboard; a preview opens in the "
                      "browser")

    def execute(self, context):
        try:
            config = read_config()
            root = project_root(config)
            if not config["settings"].get("mod_name", "").strip() or not root.is_dir():
                raise ValueError("Click 'Export .archive' first.")
            folder, text, _summary = make_nexus_page(open_project(config), config, read_state(root))
        except (ValueError, OSError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        context.window_manager.clipboard = text
        try:
            bpy.ops.wm.url_open(url=(folder / "nexus_preview.html").as_uri())
        except RuntimeError:
            open_folder(folder)
        saved = config["settings"]
        missing = [label for key, label in (("logo_url", "logo.png"), ("poster_url", "poster.png"))
                   if not saved.get(key, "").strip()]
        hint_text = (f" Upload {' and '.join(missing)} to the Images tab of your mod, paste the links under "
                     "Nexus page and click again." if missing else "")
        self.report({"INFO"}, f"BBCode copied to the clipboard, saved in {folder}.{hint_text}")
        return {"FINISHED"}


class WeightOperator(BridgeOperator):
    """Returns to the previous mode (e.g. Weight Paint) afterwards."""

    def execute(self, context):
        mode = context.object.mode if context.object else "OBJECT"
        result = super().execute(context)
        if context.object and context.object.type == "MESH" and mode != "OBJECT":
            bpy.ops.object.mode_set(mode=mode)
        return result


class CP77_OT_bridge_weights(WeightOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.weights"
    bl_label = "Transfer weights from body"
    bl_description = ("Copy the weights of V's body to the garment and smooth them where the "
                      "fabric would crease in motion")

    def work(self, _context, settings):
        collection, objects = settings.active_garment()
        source = settings.need_body()
        skin = skin_source(source, {b.name for b in armature_of(collection).data.bones})
        co, tris, parts, table, names = read_weights(objects)
        mask = chosen_vertices(objects, parts, len(co), settings.only_selected)
        new = garment_weights(co, tris, skin, settings.weight_smooth,
                              80 if settings.weights == "AUTO" else 0)
        new, _changed = settle_weights(co, tris, new, skin.names, source, skin)
        new = SmallParts(co, tris).weights(new)
        order = {n: k for k, n in enumerate(names)}
        for name in skin.names:
            order.setdefault(name, len(order))
        full = np.pad(table, ((0, 0), (0, len(order) - len(names)))) if names else np.zeros(
            (len(co), len(order)))
        full[mask] = 0
        full[np.ix_(mask, [order[n] for n in skin.names])] = new[mask]
        set_weights(objects, parts, full, list(order))
        return f"Weights of {int(mask.sum())} vertices transferred from '{source.name}'."


class CP77_OT_bridge_smooth(WeightOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.smooth_weights"
    bl_label = "Smooth"
    bl_description = "Smooth weights across seams; click again for a stronger effect"

    def work(self, _context, settings):
        _collection, objects = settings.active_garment()
        co, tris, parts, table, names = read_weights(objects)
        mask = chosen_vertices(objects, parts, len(co), settings.only_selected)
        first, inverse = weld(co)
        soft = smooth(table[first], unique_edges(inverse[tris]), 5)[inverse]
        table[mask] = soft[mask]
        set_weights(objects, parts, limit_weights(table), names)
        return f"Weights of {int(mask.sum())} vertices smoothed."


class CP77_OT_bridge_hollows(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.hollows"
    bl_label = "Span hollows"
    bl_description = ("Lift fabric that sinks into the cleavage, the crease under the chest or "
                      "between the buttocks, so it spans them. Strength: 'Span hollows' in Conversion")

    def work(self, _context, settings):
        source = settings.need_body()
        collection, objects = settings.active_garment()
        settings.pose = "rest"
        bpy.context.view_layer.update()
        skin = skin_source(source, {b.name for b in armature_of(collection).data.bones})
        co, tris, parts = pack(objects)
        spanned = span_hollows(co, tris, skin, settings.hollows or 1.0, settings.gap)
        body = body_surface(source)
        spanned = SmallParts(co, tris).keep(spanned, body, settings.gap)
        moved = np.linalg.norm(spanned - co, axis=1)
        move_garment(objects, parts, spanned - co)
        return (f"{int((moved > 0.001).sum())} vertices lifted, at most {moved.max() * 1000:.0f} mm."
                if moved.max() > 0.001 else "Nothing sinks into a hollow.")


class CP77_OT_bridge_nice_name(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.nice_name"
    bl_label = "Suggest a name"
    bl_description = ("A catchy name that says what the item is, for example 'Moonlit Lace Nightgown', "
                      "instead of the product code from DAZ. Click again for another one")

    def work(self, _context, settings):
        garment = settings.garment
        label = garment.get("cp77_daz_label") or garment.get("cp77_item", garment.name)
        garment["cp77_name_turn"] = garment.get("cp77_name_turn", free_turn(label, garment) - 1) + 1
        garment.cp77_title = friendly_title(label, garment, garment["cp77_name_turn"])
        return f"Name: {garment.cp77_title} (click again for another)"


def garment_label(garment):
    return garment.get("cp77_daz_label") or garment.get("cp77_item", garment.name)


def retitle_all(line):
    """Every garment: '<item name> <part>'. Two parts of the same kind also get their fabric or a number."""
    line = " ".join(line.split())
    if not line:
        return
    garments = [g for g in my_garments() if hasattr(g, "cp77_title")]
    described = {g: describe(garment_label(g), g) for g in garments}
    titles = {g: f"{line} {kind or 'Outfit'}" for g, (_picked, kind) in described.items()}
    plain = list(titles.values())
    for g, (picked, kind) in described.items():
        if plain.count(titles[g]) > 1 and picked:
            titles[g] = f"{line} {' '.join(picked[:1])} {kind or 'Outfit'}"
    seen = {}
    for g in garments:
        seen[titles[g]] = seen.get(titles[g], 0) + 1
        g.cp77_title = titles[g] if seen[titles[g]] == 1 else f"{titles[g]} {seen[titles[g]]}"


def saved_line_names():
    try:
        return dict(read_config()["settings"].get("line_names", {}))
    except (ValueError, OSError, KeyError):
        return {}


def give_line_name(garments):
    """Clothing that just arrived: the mod's item name, picked from the first one if there is none yet."""
    if not garments or not hasattr(bpy.context.scene, "cp77_bridge"):
        return
    settings = bpy.context.scene.cp77_bridge
    if not settings.line_name.strip():
        settings.line_name = theme_word(garment_label(garments[0]))  # also renames every garment
    else:
        retitle_all(settings.line_name)


NAME_IDEAS = []  # (first words, name); kept here because Blender needs the strings to live on


def name_idea_items(_self, _context):
    return [(str(n), name, f"Use '{name}'") for n, (_lead, name) in enumerate(NAME_IDEAS)] or [
        ("0", "-", "")]


class CP77_OT_bridge_name_ideas(bpy.types.Operator):
    bl_idname = "cp77bridge.name_ideas"
    bl_label = "Name ideas"
    bl_description = ("Suggest a catchy item name for the whole mod, such as 'Phantom' or 'Sultry': every "
                      "item becomes '<name> <part> <colour>'. Click again for new ideas")
    bl_options = {"REGISTER", "UNDO"}

    choice: EnumProperty(name="Name", items=name_idea_items)

    def invoke(self, context, _event):
        settings = context.scene.cp77_bridge
        garments = my_garments()
        kinds = [describe(garment_label(g), g)[1] or "Outfit" for g in garments] or ["Outfit"]
        lead_kind = max(set(kinds), key=kinds.count)  # the moods follow the most common kind
        label = garment_label(garments[0]) if garments else settings.mod_name
        settings["cp77_idea_round"] = settings.get("cp77_idea_round", -1) + 1
        ideas = name_ideas(label, None, settings["cp77_idea_round"], kind=lead_kind)
        parts = sorted(set(kinds), key=kinds.index)[:3]
        NAME_IDEAS[:] = [(lead, f"{lead}:  " + ", ".join(f"{lead} {kind}" for kind in parts))
                         for lead, _name in ideas]
        return context.window_manager.invoke_props_dialog(self, width=460)

    def draw(self, _context):
        layout = self.layout
        layout.label(text="One name for every item; only the part and the colour differ:")
        layout.column(align=True).prop(self, "choice", expand=True)
        layout.label(text="Click the button again for new ideas.", icon="INFO")

    def execute(self, context):
        if not NAME_IDEAS:
            return {"CANCELLED"}
        lead = NAME_IDEAS[int(self.choice)][0]
        context.scene.cp77_bridge.line_name = lead  # renames every garment
        self.report({"INFO"}, f"Item name: {lead}")
        return {"FINISHED"}


class CP77_OT_bridge_tighten(WeightOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.tighten"
    bl_label = "Tighten"
    bl_description = ("Pull fabric that floats a little off V's skin onto it, keeping the gap: a thong or "
                      "panties that hang loose between the legs. Fabric far from the body stays. "
                      "With 'Selected only' (Weights) only the selected vertices move. Ctrl+Z to undo")

    def work(self, _context, settings):
        source = settings.need_body()
        _collection, objects = settings.active_garment()
        settings.pose = "rest"
        bpy.context.view_layer.update()
        co, tris, parts = pack(objects)
        mask = chosen_vertices(objects, parts, len(co), settings.only_selected)
        body = body_surface(source)
        gap = read_config()["settings"].get("gap", DEFAULTS["gap"])
        moved = tighten(co, tris, body, gap, mask)
        moved, _left = push_out(moved, tris, body, gap)
        moved = SmallParts(co, tris).keep(moved)
        size = np.linalg.norm(moved - co, axis=1)
        move_garment(objects, parts, moved - co)
        return (f"{int((size > 0.0005).sum())} vertices moved up to {size.max() * 1000:.1f} mm "
                f"towards the skin.")


class CP77_OT_bridge_loosen(WeightOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.loosen"
    bl_label = "Loosen"
    bl_description = ("Move fabric near V's skin away from it by 'Loosen by', for example where skin or "
                      "tattoos poke through. Press again for more, Ctrl+Z to undo. With 'Selected only' "
                      "(Weights) only the selected vertices move")

    def work(self, _context, settings):
        source = settings.need_body()
        collection, objects = settings.active_garment()
        settings.pose = "rest"
        bpy.context.view_layer.update()
        co, tris, parts = pack(objects)
        mask = chosen_vertices(objects, parts, len(co), settings.only_selected)
        moved = loosen(co, tris, body_surface(source), settings.loosen_by, mask)
        moved = SmallParts(co, tris).keep(moved)
        size = np.linalg.norm(moved - co, axis=1)
        move_garment(objects, parts, moved - co)
        return (f"{int((size > settings.loosen_by / 2).sum())} vertices moved up to "
                f"{size.max() * 1000:.1f} mm away from the skin.")


class CP77_OT_bridge_tidy(WeightOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.tidy_weights"
    bl_label = "Clean up"
    bl_description = "At most 8 bones per vertex, normalised, empty vertices filled from neighbours"

    def work(self, _context, settings):
        collection, objects = settings.active_garment()
        filled = tidy_weights(objects, {b.name for b in armature_of(collection).data.bones})
        return f"Weights cleaned, {filled} empty vertices filled."


class CP77_OT_bridge_mirror(WeightOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.mirror_weights"
    bl_label = "Mirror weights"
    bl_description = "Copy the weights of one side to the other"

    from_left: BoolProperty(name="Left to right", default=True)

    def work(self, _context, settings):
        settings.need_body()
        _collection, objects = settings.active_garment()
        done = mirror_weights(objects, self.from_left, cyberpunk_joints(settings.body))
        return f"{done} vertices mirrored."


class CP77_OT_bridge_paint(bpy.types.Operator):
    bl_idname = "cp77bridge.paint"
    bl_label = "Paint weights"
    bl_description = "Enter Weight Paint for the selected submesh with Auto Normalize on"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.cp77_bridge
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        try:
            collection, objects = settings.active_garment()
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        target = context.object if context.object in objects else objects[0]
        rig = armature_of(collection)
        for obj in context.selected_objects:
            obj.select_set(False)
        rig.hide_set(False)
        rig.select_set(True)  # so Ctrl+click on a bone selects its group
        rig.show_in_front = True
        target.select_set(True)
        context.view_layer.objects.active = target
        bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        context.scene.tool_settings.use_auto_normalize = True
        return {"FINISHED"}


class CP77_OT_bridge_import_base(BodyFiles, bpy.types.Operator):
    bl_idname = "cp77bridge.import_base"
    bl_label = "Import cloth rig (.glb)"
    bl_description = "A Cyberpunk garment or skirt that already has physics bones"

    def work(self, context, settings):
        _paths, collection = self.import_files(context)
        collection.name = collection.name.replace("BODY_", "RIG_")
        settings.base = collection
        return f"Rig '{collection.name}' is ready. Click 'Use cloth rig'."


class CP77_OT_bridge_drape(WeightOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.drape"
    bl_label = "Use cloth rig"
    bl_description = "Loose parts follow the cloth bones, tight parts keep following the body"

    def work(self, _context, settings):
        if not settings.body or not settings.base:
            raise ValueError("Pick V's body and a cloth rig.")
        garment, _objects = settings.active_garment()
        settings.pose = "rest"
        count, share = use_drape_rig(
            garment, settings.body, settings.base, settings.weight_smooth)
        return f"{count} cloth bones used, {share:.0%} of the vertices mainly follow the cloth."


class CP77_OT_bridge_jade(WeightOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.jade"
    bl_label = "Use JADE cloth physics"
    bl_description = ("The skirt part of the garment follows the bones of the chosen JADE module, so it "
                      "moves in the game; the waist and the rest keep following the body")

    def work(self, _context, settings):
        garment, _objects = settings.active_garment()
        if not settings.body:
            raise ValueError("Pick V's body first.")
        if garment.cp77_jade == "NONE":
            raise ValueError("Choose a JADE module under Cloth physics.")
        settings.pose = "rest"
        if _context.object and _context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")  # takes the painting along
        module = jade_module(read_config(), garment.cp77_jade)
        count, share = use_jade(garment, settings.body, module, settings.weight_smooth)
        painted = " (painted)" if garment.get("cp77_jade_paint") else ""
        return (f"JADE {module['label']}{painted}: {count} cloth bones, {share:.0%} of the vertices mainly "
                "move with the cloth")


class CP77_OT_bridge_jade_paint(WeightOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.jade_paint"
    bl_label = "Paint physics"
    bl_description = ("Paint how much each part moves with the JADE cloth (vertex group cp77_physics): "
                      "1 moves with the cloth, 0 follows the body. Starts from the automatic result; "
                      "click Apply when done")

    def work(self, context, settings):
        garment, _objects = settings.active_garment()
        if garment.cp77_jade == "NONE":
            raise ValueError("Choose a JADE module under Cloth physics.")
        objects = body_meshes(garment)
        if not any(o.vertex_groups.get(PHYSICS) for o in objects):
            if not settings.body:
                raise ValueError("Pick V's body first.")
            use_jade(garment, settings.body, jade_module(read_config(), garment.cp77_jade), settings.weight_smooth)
        garment["cp77_jade_paint"] = True
        if "cp77_jade_done" in garment:
            del garment["cp77_jade_done"]  # the bones' weights follow the painting at Apply or export
        target = max(objects, key=lambda o: len(o.data.vertices))
        if context.object and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for obj in context.selected_objects:
            obj.select_set(False)
        target.hide_set(False)
        target.select_set(True)
        context.view_layer.objects.active = target
        target.vertex_groups.active_index = target.vertex_groups[PHYSICS].index
        bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        return "Paint cp77_physics: 1 moves with the cloth, 0 follows the body. Then click Apply."


class CP77_OT_bridge_jade_auto(WeightOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.jade_auto"
    bl_label = "Automatic physics"
    bl_description = "Forget the painting and let the add-on decide again what moves with the JADE cloth"

    def work(self, context, settings):
        garment, _objects = settings.active_garment()
        if garment.cp77_jade == "NONE" or not settings.body:
            raise ValueError("Pick V's body and a JADE module first.")
        garment["cp77_jade_paint"] = False
        if context.object and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        module = jade_module(read_config(), garment.cp77_jade)
        count, share = use_jade(garment, settings.body, module, settings.weight_smooth)
        return f"Automatic again: {share:.0%} of the vertices mainly move with the cloth"


class CP77_OT_bridge_merge_looks(WeightOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.merge_looks"
    bl_label = "Join same looks"
    bl_description = ("Join the submeshes whose material looks the same in every colour into one: fewer "
                      "submeshes in Blender and in the game. Each submesh still has one material, as the "
                      "game needs")

    def work(self, _context, settings):
        garment, _objects = settings.active_garment()
        gone = merge_same_looks(garment)
        return f"{gone} submeshes joined, {len(body_meshes(garment))} left"


class CP77_OT_bridge_jade_still(bpy.types.Operator):
    bl_idname = "cp77bridge.jade_still"
    bl_label = "Stays on the body"
    bl_description = ("Ticked: this material keeps following the body (garters, belts, straps on the legs) "
                      "instead of moving with the JADE cloth. Click Apply again afterwards")
    bl_options = {"REGISTER", "UNDO"}
    name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        garment = context.scene.cp77_bridge.garment
        if not garment:
            return {"CANCELLED"}
        still = jade_still(garment)
        still ^= {self.name}
        garment["cp77_jade_still"] = json.dumps(sorted(still))
        if "cp77_jade_done" in garment:
            del garment["cp77_jade_done"]  # weights must be made again
        return {"FINISHED"}


class CP77_OT_bridge_reset(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.reset"
    bl_label = "Reset settings"
    bl_description = "Restore the default values. Folders and names are kept"

    def work(self, _context, settings):
        for name, value in DEFAULTS.items():
            setattr(settings, name, value)
        return "Settings are back to their defaults. Folders were kept."


class CP77_OT_bridge_pose(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.pose"
    bl_label = "Test poses"
    bl_description = "Count points that poke through in five poses; an estimate, so still test in game"

    repair: BoolProperty(name="Fix", default=False)

    def work(self, _context, settings):
        settings.need_body()
        _collection, objects = settings.active_garment()
        before, after, moved = pose_test(
            objects, settings.body, self.repair, settings.loosen)
        lines = [f"{label}: {before[label]}" + (f" to {after[label]}" if self.repair else "")
                 for label in before]
        show_report("Points poking through per pose", lines)
        if self.repair:
            return (f"Poking through: {sum(before.values())} to {sum(after.values())} points, "
                    f"garment moved by at most {moved * 1000:.1f} mm.")
        worst = max(before, key=before.get)
        return f"Poking through: {sum(before.values())} points, most in pose {worst}."


# ------------------------------------------------------------------- tools around the garment list

PROBLEM_ATTR, DAZ_ATTR, GAME_VIEW = "cp77_check", "cp77_daz", "CP77 game view"
VIEW = {"color_type": None}


def garment_objects(garment):
    return [o for o in garment.all_objects if o.type == "MESH"] if garment else []


def keep_daz_shape(obj, item, fix):
    """Remember where every vertex was in DAZ Studio, for the problem map."""
    co = daz_to_blender(np.array(item["vertices"], dtype=float).reshape(-1, 3))
    co = fix(co) if fix else co
    if len(co) != len(obj.data.vertices):
        return
    attribute = obj.data.attributes.get(DAZ_ATTR) or obj.data.attributes.new(DAZ_ATTR, "FLOAT_VECTOR", "POINT")
    attribute.data.foreach_set("vector", co.astype(np.float32).ravel())


def problem_values(obj, body):
    """Per vertex: (stretch against the shape from DAZ Studio or None, depth inside the skin)."""
    mesh = obj.data
    co = to_world(obj, rest_coordinates(obj))
    depth = -body.signed(co)[0] if body else np.zeros(len(co))
    stretch = None
    attribute = mesh.attributes.get(DAZ_ATTR)
    if attribute and attribute.domain == "POINT" and len(mesh.edges):
        daz = np.empty(len(co) * 3, dtype=np.float32)
        attribute.data.foreach_get("vector", daz)
        daz = daz.reshape(-1, 3)
        edges = np.empty(len(mesh.edges) * 2, dtype=np.int64)
        mesh.edges.foreach_get("vertices", edges)
        edges = edges.reshape(-1, 2)
        before = np.linalg.norm(daz[edges[:, 0]] - daz[edges[:, 1]], axis=1)
        after = np.linalg.norm(co[edges[:, 0]] - co[edges[:, 1]], axis=1)
        good = before > 1e-7
        if good.any():
            ratio = after[good] / before[good]
            ratio /= max(np.median(ratio), 1e-9)  # the same scale, whatever the units
            change = np.abs(ratio - 1)
            stretch = np.zeros(len(co))
            for k in range(2):
                np.maximum.at(stretch, edges[good, k], change)
    return stretch, depth


def paint_problems(garments, body):
    """Colour each garment: grey = fine, orange to red = stretched or squashed against DAZ Studio,
    purple = inside the skin. Returns (stretched, inside, without a DAZ shape)."""
    stretched = inside = unknown = 0
    surface = body_surface(body) if body else None
    for garment in garments:
        for obj in garment_objects(garment):
            stretch, depth = problem_values(obj, surface)
            color = np.tile(np.array([0.72, 0.72, 0.74, 1.0]), (len(depth), 1))
            if stretch is None:
                unknown += 1
            else:
                heat = np.clip((stretch - 0.08) / 0.27, 0, 1)[:, None]
                color[:, :3] = color[:, :3] * (1 - heat) + np.array([0.95, 0.12, 0.05]) * heat
                stretched += int((stretch > 0.2).sum())
            deep = depth > 0.001
            color[deep, :3] = (0.55, 0.15, 0.9)
            inside += int(deep.sum())
            mesh = obj.data
            layer = mesh.color_attributes.get(PROBLEM_ATTR) or mesh.color_attributes.new(
                PROBLEM_ATTR, "FLOAT_COLOR", "POINT")
            layer.data.foreach_set("color", color.astype(np.float32).ravel())
            mesh.color_attributes.active_color = layer
    return stretched, inside, unknown


def clear_problems():
    for garment in my_garments():
        for obj in garment_objects(garment):
            layer = obj.data.color_attributes.get(PROBLEM_ATTR)
            if layer:
                obj.data.color_attributes.remove(layer)


def problems_shown():
    return any(PROBLEM_ATTR in o.data.color_attributes for g in my_garments() for o in garment_objects(g))


def view_spaces(context):
    screen = context.screen if context else None
    return [a.spaces.active for a in (screen.areas if screen else ()) if a.type == "VIEW_3D"]


class CP77_OT_bridge_problems(bpy.types.Operator):
    bl_idname = "cp77bridge.problems"
    bl_label = "Problem map"
    bl_description = ("Colour the clothing where it went wrong: red = stretched or squashed compared with "
                      "DAZ Studio, purple = inside the skin. Click again to turn it off")

    def execute(self, context):
        if problems_shown():
            clear_problems()
            for space in view_spaces(context):
                space.shading.color_type = VIEW["color_type"] or "MATERIAL"
            return {"FINISHED"}
        settings = context.scene.cp77_bridge
        garments = my_garments()
        if not garments:
            self.report({"ERROR"}, "Open clothing first.")
            return {"CANCELLED"}
        stretched, inside, unknown = paint_problems(garments, settings.body)
        for space in view_spaces(context):
            if space.shading.color_type != "VERTEX":
                VIEW["color_type"] = space.shading.color_type
            space.shading.type, space.shading.color_type = "SOLID", "VERTEX"
        note = " (some parts have no DAZ shape to compare with)" if unknown else ""
        self.report({"INFO"}, f"{stretched} points stretched over 20%, {inside} inside the skin{note}")
        return {"FINISHED"}


def daz_item_of(garment):
    """The garment as DAZ Studio sent it, with its type, or None."""
    job = garment.get("cp77_job") if garment else None
    if not job or not (Path(job) / "scene.json").is_file():
        return None
    data = json.loads((Path(job) / "scene.json").read_text(encoding="utf-8"))
    as_kind(data, options_of(read_config()), {garment["cp77_job_item"]: garment_kind(garment)})
    items, _joined = join_parts(data["items"])
    return next((i for i in items if i["label"] == garment["cp77_job_item"]), None)


def ghosts():
    return [o for o in bpy.data.objects if o.get("cp77_ghost")]


class CP77_OT_bridge_ghost(bpy.types.Operator):
    bl_idname = "cp77bridge.ghost"
    bl_label = "Shape from DAZ"
    bl_description = ("Show the chosen garment as DAZ Studio sent it, as a wire over the fitted one, to "
                      "compare. Click again to hide it")

    def execute(self, context):
        if ghosts():
            for obj in ghosts():
                mesh = obj.data
                bpy.data.objects.remove(obj)
                bpy.data.meshes.remove(mesh)
            return {"FINISHED"}
        settings = context.scene.cp77_bridge
        garment, body = settings.garment, settings.body
        item = daz_item_of(garment) if garment and body else None
        if item is None:
            self.report({"ERROR"}, "Pick a garment that was sent by DAZ Studio (its job folder is needed).")
            return {"CANCELLED"}
        turn = np.linalg.inv(facing_turn(cyberpunk_joints(body)))
        co = daz_to_blender(np.array(item["vertices"], dtype=float).reshape(-1, 3)) @ turn.T
        faces = [face[1:1 + (len(face) - 1) // 2] for face in item["faces"]]
        mesh = bpy.data.meshes.new(f"CP77 DAZ shape {garment.cp77_title or garment.name}")
        mesh.from_pydata(co.tolist(), [], faces)
        obj = bpy.data.objects.new(mesh.name, mesh)
        obj["cp77_ghost"] = garment.name
        obj.display_type, obj.show_in_front, obj.hide_select = "WIRE", True, True
        obj.color = (0.2, 0.8, 1.0, 1.0)
        context.scene.collection.objects.link(obj)
        self.report({"INFO"}, "Wire = the shape from DAZ Studio")
        return {"FINISHED"}


def game_view_on():
    return any(m.name == GAME_VIEW for g in my_garments() for o in garment_objects(g) for m in o.modifiers)


def remove_game_view(objects=None):
    for obj in objects if objects is not None else [o for g in my_garments() for o in garment_objects(g)]:
        for modifier in [m for m in obj.modifiers if m.name == GAME_VIEW]:
            obj.modifiers.remove(modifier)


class CP77_OT_bridge_game_view(bpy.types.Operator):
    bl_idname = "cp77bridge.game_view"
    bl_label = "As in the game"
    bl_description = ("Show the clothing the way Cyberpunk draws it: only the front of each face, plus "
                      "the back side that Both sides adds when exporting. See-through spots show up here")

    def execute(self, context):
        on = not game_view_on()
        remove_game_view()
        double = context.scene.cp77_bridge.double
        for space in view_spaces(context):
            space.shading.show_backface_culling = on
        if on:
            for garment in my_garments():
                for obj in garment_objects(garment):
                    # The marker modifier also tells the panel that the game view is on.
                    modifier = obj.modifiers.new(GAME_VIEW, "SOLIDIFY")
                    modifier.thickness, modifier.offset = 0.0002, -1.0
                    modifier.use_rim, modifier.show_in_editmode = False, False
                    modifier.show_viewport = modifier.show_render = double
        self.report({"INFO"}, ("Game view on" + ("" if double else ": Both sides is off, so see-through "
                                                 "spots stay")) if on else "Game view off")
        return {"FINISHED"}


# ---- checks that can be clicked

def heavy_checks(garment, body):
    """Slow checks, run with Check now; the results are kept on the garment."""
    found = []
    surface = body_surface(body) if body else None
    objects = garment_objects(garment)
    inside = sum(int((problem_values(o, surface)[1] > 0.002).sum()) for o in objects) if surface else 0
    if inside:
        found.append(("ERROR" if inside > 50 else "INFO", f"{inside} points inside the skin at rest"))
    for obj in objects:
        mesh = obj.data
        real = real_vertices(mesh)
        if real > MAX_VERTICES:
            found.append(("ERROR", f"{obj.name}: {real:,} vertices, the game allows {MAX_VERTICES:,}"))
        elif real * 2 > MAX_VERTICES and obj.data.polygons:
            found.append(("INFO", f"{obj.name}: too many vertices for Both sides"))
        if not mesh.uv_layers:
            found.append(("ERROR", f"{obj.name}: no UV map"))
        weights = np.zeros(len(mesh.vertices))
        for vertex in mesh.vertices:
            weights[vertex.index] = sum(g.weight for g in vertex.groups)
        empty = int((weights < 1e-4).sum())
        if empty:
            found.append(("ERROR", f"{obj.name}: {empty} points without weights (they would not move)"))
        stretch = problem_values(obj, None)[0]
        if stretch is not None and (stretch > 0.35).sum() > 20:
            found.append(("INFO", f"{obj.name}: {int((stretch > 0.35).sum())} points stretched over 35%"))
        for slot in obj.material_slots:
            for node in (slot.material.node_tree.nodes if slot.material and slot.material.node_tree else ()):
                image = getattr(node, "image", None)
                if image and not image.packed_file and image.filepath and not Path(
                        bpy.path.abspath(image.filepath)).is_file():
                    found.append(("ERROR", f"{obj.name}: texture missing ({Path(image.filepath).name})"))
    return found


class CP77_OT_bridge_check(bpy.types.Operator):
    bl_idname = "cp77bridge.check"
    bl_label = "Check now"
    bl_description = ("Look for points inside the skin, missing weights, UV maps and textures, and vertex "
                      "limits on every garment of the mod")

    def execute(self, context):
        body = context.scene.cp77_bridge.body
        total = 0
        for garment in my_garments():
            found = heavy_checks(garment, body)
            garment["cp77_issues"] = json.dumps(found)
            total += sum(icon == "ERROR" for icon, _text in found)
        self.report({"INFO"} if not total else {"WARNING"},
                    "No problems found" if not total else f"{total} problems: click one to go to it")
        return {"FINISHED"}


class CP77_OT_bridge_pick(bpy.types.Operator):
    bl_idname = "cp77bridge.pick"
    bl_label = "Go to garment"
    bl_description = "Choose this garment and select it in the viewport"
    name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        garment = bpy.data.collections.get(self.name)
        if not garment:
            return {"CANCELLED"}
        settings = context.scene.cp77_bridge
        settings.garment = garment
        settings.tab = "CLOTHES"
        for obj in context.selected_objects:
            obj.select_set(False)
        for obj in garment_objects(garment):
            if obj.name in context.view_layer.objects:
                obj.hide_set(False)
                obj.select_set(True)
                context.view_layer.objects.active = obj
        return {"FINISHED"}


# ---- presets

PRESET_KEYS = ("kind", "auto_fit", "push", "hug", "gap", "hollows", "shape", "split", "budget", "weights",
               "weight_smooth", "repair", "loosen", "loosen_by", "double")
BUILT_IN_PRESETS = {
    "Bikini / tight": {"kind": "TIGHT", "push": True, "hug": True, "double": True},
    "Dress / loose": {"kind": "DRESS", "push": True, "hug": False, "double": True},
    "Shoes and hard parts": {"kind": "TIGHT", "push": True, "hug": False, "split": True, "double": False},
}


def all_presets():
    return {**BUILT_IN_PRESETS, **read_config().get("presets", {})}


class CP77_OT_bridge_preset(bpy.types.Operator):
    bl_idname = "cp77bridge.preset"
    bl_label = "Preset"
    bl_options = {"REGISTER"}
    action: EnumProperty(items=[(k, k, "") for k in ("LOAD", "SAVE", "REMOVE")], options={"HIDDEN", "SKIP_SAVE"})
    name: StringProperty(name="Name")

    @classmethod
    def description(cls, _context, properties):
        return {"LOAD": f"Use the settings of '{properties.name}'",
                "SAVE": "Save the current settings under a name",
                "REMOVE": f"Forget the preset '{properties.name}'"}[properties.action]

    def invoke(self, context, event):
        if self.action == "SAVE":
            return context.window_manager.invoke_props_dialog(self)
        return self.execute(context)

    def execute(self, context):
        settings = context.scene.cp77_bridge
        config = read_config()
        saved = config.setdefault("presets", {})
        if self.action == "SAVE":
            name = self.name.strip()
            if not name:
                self.report({"ERROR"}, "Type a name.")
                return {"CANCELLED"}
            saved[name] = {key: getattr(settings, key) for key in PRESET_KEYS if hasattr(settings, key)}
            write_config(config)
            self.report({"INFO"}, f"Preset '{name}' saved")
        elif self.action == "REMOVE":
            saved.pop(self.name, None)
            write_config(config)
        else:
            values = all_presets().get(self.name, {})
            for key, value in values.items():
                if hasattr(settings, key):
                    try:
                        setattr(settings, key, value)
                    except (TypeError, ValueError):
                        pass
            settings.preset = self.name
            self.report({"INFO"}, f"Preset '{self.name}'")
        return {"FINISHED"}


class CP77_MT_bridge_presets(bpy.types.Menu):
    bl_label = "Presets"

    def draw(self, _context):
        layout = self.layout
        own = read_config().get("presets", {})
        for name in BUILT_IN_PRESETS:
            op = layout.operator("cp77bridge.preset", text=name, icon="PRESET")
            op.action, op.name = "LOAD", name
        if own:
            layout.separator()
            for name in own:
                row = layout.row(align=True)
                op = row.operator("cp77bridge.preset", text=name, icon="USER")
                op.action, op.name = "LOAD", name
                op = row.operator("cp77bridge.preset", text="", icon="X")
                op.action, op.name = "REMOVE", name
        layout.separator()
        layout.operator("cp77bridge.preset", text="Save current…", icon="ADD").action = "SAVE"


# ---- snapshots

SNAPSHOTS_KEPT = 6


def snapshots(garment):
    try:
        return json.loads(garment.get("cp77_snaps", "[]")) if garment else []
    except (TypeError, ValueError):
        return []


def take_snapshot(garment, label):
    """Copies of the garment's meshes (shape, weights, shape keys), to go back to later."""
    if not garment:
        return None
    meshes = {}
    for obj in garment_objects(garment):
        copy = obj.data.copy()
        copy.name = f"CP77 snapshot {obj.name}"
        copy.use_fake_user = True
        meshes[obj.name] = copy.name
    kept = snapshots(garment) + [{"label": label, "time": time.strftime("%H:%M:%S"), "meshes": meshes}]
    while len(kept) > SNAPSHOTS_KEPT:
        for name in kept.pop(0)["meshes"].values():
            old = bpy.data.meshes.get(name)
            if old:
                bpy.data.meshes.remove(old)
    garment["cp77_snaps"] = json.dumps(kept)
    return kept[-1]


def restore_snapshot(garment, number):
    snap = snapshots(garment)[number]
    done = 0
    for obj_name, mesh_name in snap["meshes"].items():
        obj, saved = bpy.data.objects.get(obj_name), bpy.data.meshes.get(mesh_name)
        if not obj or not saved:
            continue
        old, copy = obj.data, saved.copy()
        copy.use_fake_user = False
        copy.name = old.name
        obj.data = copy
        if old.users == 0:
            bpy.data.meshes.remove(old)
        done += 1
    return done


class CP77_OT_bridge_snapshot(bpy.types.Operator):
    bl_idname = "cp77bridge.snapshot"
    bl_label = "Snapshot"
    bl_options = {"REGISTER", "UNDO"}
    number: IntProperty(default=-1, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def description(cls, _context, properties):
        if properties.number < 0:
            return ("Keep the chosen garment as it is now (shape and weights), to go back to it later. "
                    "Tighten, Loosen, weights and Test and fix take one by themselves")
        return "Go back to this snapshot (the current state is kept as a snapshot first)"

    def execute(self, context):
        garment = context.scene.cp77_bridge.garment
        if not garment:
            self.report({"ERROR"}, "Choose a garment first.")
            return {"CANCELLED"}
        if self.number < 0:
            take_snapshot(garment, "By hand")
            self.report({"INFO"}, "Snapshot taken")
            return {"FINISHED"}
        if self.number >= len(snapshots(garment)):
            return {"CANCELLED"}
        snap = snapshots(garment)[self.number]
        take_snapshot(garment, "Before going back")
        done = restore_snapshot(garment, self.number)
        self.report({"INFO"}, f"Back to {snap['label']} ({snap['time']}), {done} meshes")
        return {"FINISHED"}


class CP77_MT_bridge_snapshots(bpy.types.Menu):
    bl_label = "Snapshots"

    def draw(self, context):
        layout = self.layout
        garment = context.scene.cp77_bridge.garment
        kept = snapshots(garment)
        for number in range(len(kept) - 1, -1, -1):
            layout.operator("cp77bridge.snapshot", text=f"{kept[number]['time']}  {kept[number]['label']}",
                            icon="LOOP_BACK").number = number
        if not kept:
            layout.label(text="No snapshots yet")
        layout.separator()
        layout.operator("cp77bridge.snapshot", text="Take snapshot", icon="ADD").number = -1


SNAPSHOT_BEFORE = {"cp77bridge.tighten": "Tighten", "cp77bridge.loosen": "Loosen",
                   "cp77bridge.hollows": "Span hollows", "cp77bridge.weights": "Transfer weights",
                   "cp77bridge.smooth_weights": "Smooth weights", "cp77bridge.tidy_weights": "Clean up weights",
                   "cp77bridge.mirror_weights": "Mirror weights", "cp77bridge.pose": "Test and fix",
                   "cp77bridge.jade": "JADE physics"}


def snapshot_first(cls):
    """Take a snapshot of the chosen garment before an operator that changes it."""
    label, plain = SNAPSHOT_BEFORE[cls.bl_idname], cls.execute

    def execute(self, context):
        if cls.bl_idname != "cp77bridge.pose" or getattr(self, "repair", False):
            try:
                take_snapshot(context.scene.cp77_bridge.garment, label)
            except (RuntimeError, ReferenceError, AttributeError) as error:
                print(f"[CP77] no snapshot: {error}")
        return plain(self, context)
    cls.execute = execute
    return cls


# ---- save project

def save_project(context):
    """Save the work into the mod's WolvenKit project, also before it was ever exported."""
    settings = context.scene.cp77_bridge
    if not re.search("[A-Za-z0-9]", settings.mod_name):
        first = next((g for g in my_garments()), None)
        name = (getattr(first, "cp77_title", "") or (first.name if first else "")).strip()
        settings.mod_name = re.sub(r"_CP77.*$", "", name) or "My clothing"
    config = read_config()
    root = open_project(config)["root"]
    folder = root / "blender"
    folder.mkdir(parents=True, exist_ok=True)
    edit, older = folder / "edit.blend", folder / "edit_previous.blend"
    fresh = folder / "edit_new.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(fresh), copy=True, check_existing=False)
    if edit.is_file():
        os.replace(edit, older)
    os.replace(fresh, edit)
    (folder / "autosave.blend").unlink(missing_ok=True)
    BACKUP["project"], BACKUP["changed"] = root, False
    return edit


class CP77_OT_bridge_save_project(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.save_project"
    bl_label = "Save project"
    bl_description = ("Save everything into the mod's WolvenKit project (blender/edit.blend), so Open "
                      "project brings it back. Works before the first export too")

    def work(self, context, settings):
        if not my_garments():
            raise ValueError("There is no clothing to save yet.")
        path = save_project(context)
        return f"Saved: {path}"


# ---- pie menu

class CP77_MT_bridge_pie(bpy.types.Menu):
    bl_idname = "CP77_MT_bridge_pie"
    bl_label = "CP77 DAZ Bridge"

    def draw(self, _context):
        pie = self.layout.menu_pie()
        pie.operator("cp77bridge.open_job", text="Open last Send", icon="IMPORT")  # left
        pie.operator("cp77bridge.build", text="Export and install", icon="PLAY").install = True  # right
        pie.operator("cp77bridge.save_project", icon="FILE_TICK")  # bottom
        pie.operator("cp77bridge.pose", text="Test and fix", icon="ARMATURE_DATA").repair = True  # top
        pie.operator("cp77bridge.visible", text="Solo", icon="SOLO_ON").kind = "SOLO"
        pie.operator("cp77bridge.problems", icon="ERROR")
        pie.operator("cp77bridge.game_view", icon="HIDE_OFF")
        pie.operator("cp77bridge.snapshot", text="Snapshot", icon="CAMERA_DATA").number = -1


KEYMAPS = []


def add_keymap():
    keys = bpy.context.window_manager.keyconfigs.addon if bpy.context.window_manager else None
    if not keys:
        return
    keymap = keys.keymaps.new(name="3D View", space_type="VIEW_3D")
    item = keymap.keymap_items.new("wm.call_menu_pie", "C", "PRESS", shift=True, alt=True)
    item.properties.name = "CP77_MT_bridge_pie"
    KEYMAPS.append((keymap, item))


def remove_keymap():
    for keymap, item in KEYMAPS:
        try:
            keymap.keymap_items.remove(item)
        except (RuntimeError, ReferenceError):
            pass
    KEYMAPS.clear()


# ------------------------------------------------------------------- body mods

# Female V body mods that register an ArchiveXL body tag (redmodding wiki, "ArchiveXL: body mods and
# refits"). {body} in a mesh path becomes the value in snake case; without a body mod it is base_body.
BODY_MODS = (
    ("Angel", "Hyst Angel", "nexusmods.com/cyberpunk2077/mods/14896"),
    ("EBB", "Hyst Enhanced Big Breasts", "nexusmods.com/cyberpunk2077/mods/4654"),
    ("EBBP", "Hyst EBB Push Up", "nexusmods.com/cyberpunk2077/mods/9083"),
    ("EBBRB", "Hyst EBB + Realistic Butt", "nexusmods.com/cyberpunk2077/mods/4654"),
    ("EBBPRB", "Hyst EBB Push Up + Realistic Butt", "nexusmods.com/cyberpunk2077/mods/9083"),
    ("RB", "Hyst Realistic Butt", "nexusmods.com/cyberpunk2077/mods/4420"),
    ("EVE", "Hyst EVE", "nexusmods.com/cyberpunk2077/mods/29810"),
    ("EVB", "Hyst Enhanced Vanilla Body", "nexusmods.com/cyberpunk2077/mods/11489"),
    ("VHD", "Vanilla HD Body", "nexusmods.com/cyberpunk2077/mods/7054"),
    ("Lush", "Lush / SoLush", "nexusmods.com/cyberpunk2077/mods/4901"),
    ("Ult", "Solo Ultimate", "nexusmods.com/cyberpunk2077/mods/6944"),
    ("Solo_OG", "Solo 2.0", "nexusmods.com/cyberpunk2077/mods/15869"),
    ("SoloArms", "Solo Arms", "nexusmods.com/cyberpunk2077/mods/7148"),
    ("Song2", "Songbird 2.0", "nexusmods.com/cyberpunk2077/mods/12898"),
    ("Flat", "Na's Flat Chest", "nexusmods.com/cyberpunk2077/mods/6883"),
    ("ELEGY", "Elegy", "nexusmods.com/cyberpunk2077/mods/19821"),
    ("Ishtar", "Ishtar", "nexusmods.com/cyberpunk2077/mods/24846"),
    ("Small", "FemV Small Body", "nexusmods.com/cyberpunk2077/mods/19286"),
    ("Big", "FemV Big Body", "nexusmods.com/cyberpunk2077/mods/19286"),
)
MALE_BODY_TAGS = {"Adonis", "Atlas", "Gymfiend"}
BODY_FOUND = {"list": None, "game": None}  # the last scan, so drawing never reads the disk


def snake(tag):
    """BoobsForBackProblems -> boobs_for_back_problems, EBBP -> ebbp, Solo_OG -> solo_og."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", tag.strip())
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def xl_body_tags(text):
    """Body tags registered in an ArchiveXL .xl file (bodyTypes: [A, B] or a - list)."""
    found = []
    for match in re.finditer(r"bodyTypes\s*:\s*\[([^\]]*)\]", text):
        found += [t.strip().strip("'\"") for t in match[1].split(",")]
    for match in re.finditer(r"bodyTypes\s*:\s*\n((?:[ \t]*-[^\n]*\n?)+)", text):
        found += [line.strip()[1:].split("#")[0].strip().strip("'\"") for line in match[1].splitlines()]
    return [t for t in found if t]


def find_body_mods(game):
    """Body mods installed in the game: [{tag, code, label, archives}] (female V only)."""
    folder = game / "archive" / "pc" / "mod" if game else None
    if not folder or not folder.is_dir():
        return []
    known = {tag.lower(): label for tag, label, _link in BODY_MODS}
    found = {}
    archives = sorted(folder.rglob("*.archive"))
    for xl in sorted(folder.rglob("*.xl")):
        try:
            text = xl.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for tag in xl_body_tags(text):
            if tag in MALE_BODY_TAGS:
                continue
            stem = xl.name.split(".")[0].lower()
            own = [a for a in archives if a.parent == xl.parent and a.name.split(".")[0].lower() == stem]
            own = own or [a for a in archives if a.parent == xl.parent and
                          re.split(r"[^a-z0-9]", a.name.lower())[0] == re.split(r"[^a-z0-9]", stem)[0]]
            entry = found.setdefault(snake(tag), {"tag": tag, "code": snake(tag),
                                                  "label": known.get(tag.lower(), tag), "archives": []})
            entry["archives"] += [str(a) for a in own if str(a) not in entry["archives"]]
    return sorted(found.values(), key=lambda e: e["label"].lower())


def scan_body_mods(settings, force=False):
    game = game_folder(settings.game)
    if force or BODY_FOUND["list"] is None or BODY_FOUND["game"] != str(game):
        try:
            BODY_FOUND["list"] = find_body_mods(game)
        except OSError as error:
            print(f"[CP77] body mods not read: {error}")
            BODY_FOUND["list"] = []
        BODY_FOUND["game"] = str(game)
    return BODY_FOUND["list"]


BODY_PARTS = {  # part -> pattern of the file name (female V)
    "body": r"^t0_\d{3}_pwa.*\.mesh$",
    "arms": r"^a0_\d{3}_pwa.*\.mesh$",
    "head": r"^h0_\d{3}_pwa_c__basehead.*\.mesh$",
}
NOT_BODY = re.compile(r"fpp|cyber|mantis|monowire|launcher|blade|nail|tattoo|scar|hair|_shadow", re.I)


def pick_parts(meshes):
    """{part: [meshes]} out of extracted .mesh files: the full body, both arms, the head."""
    chosen = {}
    for part, pattern in BODY_PARTS.items():
        hits = [m for m in meshes if re.match(pattern, m.name, re.I) and not NOT_BODY.search(m.stem)]
        if part == "body":
            hits = sorted(hits, key=lambda m: ("full" not in m.stem, "base" not in m.stem, -m.stat().st_size))[:1]
        elif part == "arms":
            sides = {}
            for mesh in sorted(hits, key=lambda m: ("base" not in m.stem, -m.stat().st_size)):
                side = "l" if re.search(r"_l$|_l_|left", mesh.stem, re.I) else (
                    "r" if re.search(r"_r$|_r_|right", mesh.stem, re.I) else "both")
                sides.setdefault(side, mesh)
            hits = list(sides.values())
        else:
            hits = hits[:1]
        if hits:
            chosen[part] = hits
    return chosen


def extract_body(cli, game, archives, work):
    """The body, arm and head meshes of a body mod (with their materials and textures), and the
    game's own for the parts the mod does not change. Returns [.mesh files], notes."""
    notes, pattern = [], r"\.(mesh|xbm|mi|mt|mlsetup|mlmask)$"
    own = work / "mod"
    for archive in archives:
        failed, said = run_cli(cli, "unbundle", archive, "-o", own, "-r", pattern)
        if failed:
            notes.append(f"{Path(archive).name}: {said}")
    parts = pick_parts(list(own.rglob("*.mesh")))
    missing = [p for p in BODY_PARTS if p not in parts]
    if missing:
        vanilla = work / "game"
        names = {"body": re.escape(BODY_MESH), "head": re.escape(HEAD_MESH),
                 "arms": r"a0_\d{3}_pwa[^\\/]*\.mesh"}
        run_cli(cli, "unbundle", game / "archive" / "pc" / "content", "-o", vanilla,
                "-r", rf"[\\/]({'|'.join(names[p] for p in missing)})$")
        more = pick_parts(list(vanilla.rglob("*.mesh")))
        for part in missing:
            if part in more:
                parts[part] = more[part]
                notes.append(f"{part}: the game's own (the body mod does not change it)")
    if "body" not in parts:
        raise ValueError("No body mesh (t0_..._pwa) was found in the body mod or the game.")
    return [m for part in ("body", "arms", "head") for m in parts.get(part, ())], notes


def mesh_with_materials(cli, game, mesh, out):
    """.mesh -> .glb with a Material.json and PNG textures for the IO Suite; plain .glb if that fails."""
    out.mkdir(parents=True, exist_ok=True)
    depot = next((p for p in mesh.parents if p.name in ("mod", "game")), mesh.parent)
    failed, said = run_cli(cli, "export", mesh, "-o", out, "-gp", game, "--uext", "png",
                           "--mesh-export-type", "WithMaterials", "--mesh-export-material-repo", depot)
    found = sorted(out.rglob(f"{mesh.stem}*.glb"))
    if failed or not found:
        run_cli(cli, "export", mesh, "-o", out, "-gp", game)
        found = sorted(out.rglob(f"{mesh.stem}*.glb"))
    if not found:
        raise ValueError(f"WolvenKit.CLI could not export {mesh.name}: {said}")
    return found[0]


def keep_textures(collections, key):
    """Copy the body's textures next to the saved body, so they survive the temporary folder."""
    folder = config_folder() / "textures" / key
    folder.mkdir(parents=True, exist_ok=True)
    copied = 0
    images = {node.image for c in collections if c for o in c.all_objects if o.type == "MESH"
              for slot in o.material_slots if slot.material and slot.material.node_tree
              for node in slot.material.node_tree.nodes if getattr(node, "image", None)}
    for image in images:
        source = Path(bpy.path.abspath(image.filepath)) if image.filepath else None
        if source and source.is_file():
            target = folder / source.name
            if source != target:
                shutil.copy2(source, target)
            image.filepath = str(target)
            copied += 1
    return copied


def set_up_body(context, entry):
    """Make one body mod ready, like Setup > Create morph, without picking files. Returns report lines."""
    settings = context.scene.cp77_bridge
    cli, problem = wolvenkit_cli(settings.cli)
    game = game_folder(settings.game)
    if problem or not game:
        raise ValueError(problem or "Set the game folder in Setup > Folders first.")
    work = Path(tempfile.mkdtemp(prefix=f"cp77_body_{entry['code']}_"))
    try:
        meshes, notes = extract_body(cli, game, entry["archives"], work)
        glbs = [mesh_with_materials(cli, game, mesh, work / "glb") for mesh in meshes]
        label, code, body = settings.label, settings.code, settings.body
        settings.label, settings.code = entry["label"].split(" / ")[0].replace("Hyst ", ""), entry["code"]
        try:
            _paths, settings.body = import_body_files(context, glbs, materials=True)
            head = bpy.data.collections.get(settings.body.get("cp77_head", ""))
            textures = keep_textures([settings.body, head], safe_name(settings.label))
            lines = [f"{entry['label']} ({{body}} = {entry['code']})", *[f"  {n}" for n in notes],
                     f"  {len(meshes)} meshes, {textures} textures"]
            lines += [f"  {line}" for line in prepare(settings, glbs)]
        finally:
            settings.label, settings.code = label, code
            if body:
                settings.body = body
        return lines
    finally:
        shutil.rmtree(work, ignore_errors=True)


class CP77_OT_bridge_body_mods(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.body_mods"
    bl_label = "Set up body mods"
    bl_options = {"REGISTER"}
    code: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    scan: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def description(cls, _context, properties):
        if properties.scan:
            return "Look again for body mods in the game's archive/pc/mod folder"
        if properties.code:
            return "Make this body mod ready: its meshes and textures are read from the game, and its DAZ slider is made"
        return ("Make every body mod found in the game ready at once: meshes, textures and DAZ sliders. "
                "Clothing is then exported for each of them, and ArchiveXL picks the right one in the game")

    def work(self, context, settings):
        found = scan_body_mods(settings, force=True)
        if self.scan:
            return f"{len(found)} body mods found"
        chosen = [e for e in found if not self.code or e["code"] == self.code]
        if not chosen:
            raise ValueError("No body mod found in the game's archive/pc/mod folder "
                             "(a body mod registers its body in an ArchiveXL .xl file).")
        lines, done = [], 0
        for entry in chosen:
            try:
                lines += set_up_body(context, entry)
                done += 1
            except (ValueError, OSError, RuntimeError) as error:
                lines += [entry["label"], f"  FAILED: {error}"]
        read_config()  # the new bodies show in the panel
        if done > 1 and not settings.all_bodies:
            settings.all_bodies = True
            lines.append("Export for every prepared body is now on.")
        show_report("Body mods", lines)
        return f"{done} of {len(chosen)} body mods ready. Restart DAZ Studio for the new sliders."


# ------------------------------------------------------------------- panels

PICTURES = {}


def make_logo(size=64):
    """A clothes hanger on a yellow tile with cut corners, drawn here so no file is needed."""
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size
    x, soft = x - 0.5, 1.5 / size

    def line(ax, ay, bx, by, width):
        t = np.clip(((x - ax) * (bx - ax) + (y - ay) * (by - ay))
                    / ((bx - ax) ** 2 + (by - ay) ** 2), 0, 1)
        return np.hypot(x - ax - t * (bx - ax), y - ay - t * (by - ay)) - width

    tile = np.maximum.reduce([np.abs(x) - 0.47, np.abs(y - 0.5) - 0.47, (x + y - 1.27) * 0.707,
                              (-x - y - 0.27) * 0.707])
    hook = np.abs(np.hypot(x, y - 0.735) - 0.075) - 0.035
    hook = np.where((x < 0) & (y < 0.735), 1, hook)
    hanger = np.minimum.reduce([hook, line(0, 0.66, 0, 0.58, 0.035), line(0, 0.58, 0.31, 0.33, 0.04),
                                line(0, 0.58, -0.31, 0.33, 0.04), line(-0.31, 0.33, 0.31, 0.33, 0.04)])
    inside, mark = (np.clip(0.5 - d / soft, 0, 1)[..., None] for d in (tile, hanger))
    color = np.array([0.99, 0.87, 0.05]) * (1 - mark) + np.array([0.05, 0.05, 0.07]) * mark
    return np.concatenate([color, inside], axis=2).astype(np.float32)


def load_pictures():
    try:
        PICTURES["all"] = made = bpy.utils.previews.new()
        logo = made.new("logo")
        logo.icon_size = logo.image_size = (64, 64)
        logo.icon_pixels_float = logo.image_pixels_float = make_logo().ravel()
        PICTURES["logo"] = logo.icon_id
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        print(f"[CP77] No logo: {error}")  # only decoration


def drop_pictures():
    if "all" in PICTURES:
        bpy.utils.previews.remove(PICTURES["all"])
    PICTURES.clear()


def big_button(layout, operator, highlight=True, **options):
    row = layout.row()
    row.scale_y = 1.4
    return row.operator(operator, depress=highlight, **options)


def hint(layout, *lines, icon="INFO"):
    column = layout.column(align=True)
    column.enabled = False
    for number, line in enumerate(lines):
        column.label(text=line, icon=icon if not number else "BLANK1")


def fields(layout, data, *names):
    column = layout.column()
    for name in names:
        column.prop(data, name)
    return column


def side_text(row, text, enabled=False):
    side = row.row()
    side.alignment, side.enabled = "RIGHT", enabled
    side.label(text=text)


def all_checks(s):
    """(icon, text, garment name or '') for the Check panel: quick checks, then those of Check now."""
    found = [(icon, text, "") for icon, text in mod_problems(s)]
    for garment in my_garments():
        try:
            kept = json.loads(garment.get("cp77_issues", "[]"))
        except (TypeError, ValueError):
            kept = []
        title = getattr(garment, "cp77_title", "") or garment.name
        found += [(icon, f"{title}: {text}", garment.name) for icon, text in kept]
    return found


def status_line(s):
    garments = [g for g in bpy.data.collections if is_garment(g)]
    if not garments:
        return ("No clothing open", "BLANK1")
    errors = sum(icon == "ERROR" for icon, _text, _name in all_checks(s))
    count = f"{len(garments)} garment{'s' if len(garments) != 1 else ''}"
    return (f"{count} · {errors} to fix", "ERROR") if errors else (f"{count} · ready", "CHECKMARK")


def draw_top(layout, s, context):
    if not s.loaded:  # drawing may not change settings, so do it right after
        bpy.app.timers.register(on_load)
    row = layout.row(align=True)
    row.label(text="CP77 DAZ Bridge", **(
        {"icon_value": PICTURES["logo"]} if PICTURES.get("logo") else {"icon": "MATCLOTH"}))
    text, icon = status_line(s)
    side = row.row()
    side.alignment = "RIGHT"
    side.label(text=text, icon=icon)
    draw_update(layout)
    row = layout.row(align=True)
    row.scale_y = 1.2
    for key, label, _description in TABS:
        if key == "SETUP":
            row.prop_enum(s, "tab", key, text="", icon="PREFERENCES")
        else:
            row.prop_enum(s, "tab", key, text=label, icon=TAB_ICONS[key])
    if STATUS.get("note"):
        layout.label(text=STATUS["note"], icon="ERROR")
    if s.tab in {"CLOTHES", "MOD"}:  # the part that is always open
        layout.separator(factor=0.4)
        (draw_clothes if s.tab == "CLOTHES" else draw_mod)(layout, s, context)
    elif s.tab == "FIT" and not s.garment:
        hint(layout, "Open clothing first.")


def draw_clothes(layout, s, _context):
    if STATUS["bodies"] == []:
        hint(layout, "First make V's body a slider for DAZ Studio.")
        button = big_button(layout, "wm.context_set_enum", text="Set up V's body", icon="FORWARD")
        button.data_path, button.value = "scene.cp77_bridge.tab", "SETUP"
        return
    garments = [c for c in bpy.data.collections if is_garment(c)]
    row = layout.row(align=True)
    row.scale_y = 1.4
    row.operator("cp77bridge.open_job", text="Open last Send", icon="IMPORT", depress=not garments)
    row.operator("cp77bridge.open_project", text="", icon="FILE_FOLDER")
    row.operator("cp77bridge.save_project", text="", icon="FILE_TICK")
    row.prop(s, "live", text="", icon="PAUSE" if s.live else "PLAY")
    if not garments and (config_folder() / "autosave.blend").is_file():
        layout.operator("cp77bridge.open_project", text="Recover unsaved clothing",
                        icon="RECOVER_LAST").recover = True
    if not garments:
        hint(layout, "Dress Genesis in DAZ Studio, then run", "Scripts > CP77 > Toolkit or Send.")
        return
    layout.template_list("CP77_UL_bridge_garments", "", bpy.data, "collections",
                         s, "garment_index", rows=min(max(len(garments), 3), 7))
    row = layout.row(align=True)
    group = row.row(align=True)
    body = meshes_of("BODY", "")
    group.operator("cp77bridge.visible", text="", icon="HIDE_ON" if is_hidden(body) else "OUTLINER_OB_ARMATURE"
                   ).kind = "BODY"
    group.operator("cp77bridge.visible", text="", icon="SOLO_ON").kind = "SOLO"
    group.operator("cp77bridge.visible", text="", icon="HIDE_OFF").kind = "ALL"
    row.separator(factor=0.6)
    group = row.row(align=True)
    group.operator("cp77bridge.problems", text="", icon="ERROR", depress=problems_shown())
    group.operator("cp77bridge.ghost", text="", icon="MOD_WIREFRAME", depress=bool(ghosts()))
    group.operator("cp77bridge.game_view", text="", icon="HIDE_OFF" if not game_view_on() else "VIS_SEL_11",
                   depress=game_view_on())
    if any(len(getattr(g, "cp77_colors", ())) > 1 for g in garments):
        row.separator(factor=0.6)
        group = row.row(align=True)
        group.operator("cp77bridge.color_set", text="", icon="TRIA_LEFT").step = -1
        group.prop(s, "color_set", text="")
        group.operator("cp77bridge.color_set", text="", icon="TRIA_RIGHT").step = 1
    if problems_shown():
        hint(layout, "Red: stretched · purple: inside the skin", icon="ERROR")
    elif ghosts():
        hint(layout, "Blue wire: the shape from DAZ Studio", icon="MOD_WIREFRAME")


def draw_details(layout, s, _context):
    garment = s.garment
    if s.item_files:
        layout.prop(garment, "cp77_title")
        layout.prop(garment, "cp77_outfit_slot")
    else:
        layout.prop(garment, "cp77_file")
    row = layout.row(align=True)
    row.prop(garment, "cp77_kind", expand=True)
    row = layout.row(heading="See-through")
    row.prop(garment, "cp77_thin", text="")
    sub = row.row(align=True)
    sub.active = garment.cp77_thin
    sub.prop(garment, "cp77_thin_mode", expand=True)
    if garment.cp77_outfit_slot == "Feet":
        fields(layout, garment, "cp77_feet", "cp77_heel")
    meshes = body_meshes(garment)
    if len(meshes) > 1:
        column = layout.column(align=True)
        column.use_property_split = False
        for obj in meshes:
            row = column.row(align=True)
            eye = row.operator("cp77bridge.visible", text="",
                               icon="HIDE_ON" if is_hidden([obj]) else "HIDE_OFF", emboss=False)
            eye.kind, eye.name = "OBJECT", obj.name
            row.label(text=obj.name)
            side_text(row, f"{len(obj.data.vertices):,}")
    row = layout.row(align=True)
    kept = snapshots(garment)
    row.operator("cp77bridge.snapshot", text="Snapshot", icon="CAMERA_DATA").number = -1
    row.menu("CP77_MT_bridge_snapshots", text=f"Back ({len(kept)})" if kept else "Back", icon="LOOP_BACK")


def draw_colors(layout, s, _context):
    garment = s.garment
    if not garment.cp77_colors:
        color_button(layout, garment, "START", "COLOR", "Find or make colours")
        return
    row = layout.row()
    row.template_list("CP77_UL_bridge_colors", garment.name, garment, "cp77_colors",
                      garment, "cp77_color", rows=min(max(len(garment.cp77_colors), 3), 6))
    side = row.column(align=True)
    color_button(side, garment, "ADD", "ADD")
    color_button(side, garment, "REMOVE", "REMOVE")
    side.separator()
    side.menu("CP77_MT_bridge_colors", text="", icon="DOWNARROW_HLT")
    if garment.cp77_color >= len(garment.cp77_colors):
        return
    color = garment.cp77_colors[garment.cp77_color]
    partners = [(c.id_data, c) for c in color_partners(color)] if color.shared else []
    if partners:
        hint(layout, "Same colour on " + ", ".join(g.cp77_title or g.name for g, _c in partners), icon="LINKED")
    elif color.lonely:
        hint(layout, "No matching colour on the other parts", icon="UNLINKED")
    drawn = []
    for part in garment.cp77_colors[garment.cp77_color].parts:
        if not part.material or part.material in drawn:
            continue
        drawn.append(part.material)
        column = layout.column(align=True)
        column.use_property_split = False
        row = column.row(align=True)
        row.prop(part, "recolor", text=part.material.get("cp77_name", part.material.name))
        if part.recolor:
            row.prop(part, "tint", text="")
            column.prop(part, "neutral", slider=True)
            column.prop(part, "light", slider=True)


def draw_garment_more(layout, s, _context):
    garment = s.garment
    if s.item_files:
        fields(layout, garment, "cp77_file", "cp77_icon", *(["cp77_price"] if s.atelier else []))
    fields(layout, garment, *(["cp77_press", "cp77_squeeze"] if s.support else []))
    row = layout.row(align=True)
    row.operator("cp77bridge.merge_looks", icon="AUTOMERGE_ON")
    row.operator("cp77bridge.split", icon="MOD_EXPLODE")


def draw_motion(layout, s, _context):
    layout.prop(s, "pose")
    row = layout.row(align=True)
    row.scale_y = 1.25
    row.operator("cp77bridge.pose", text="Test", icon="PLAY").repair = False
    row.operator("cp77bridge.pose", text="Test and fix", icon="CHECKMARK", depress=True).repair = True
    row = layout.row(align=True)
    row.operator("cp77bridge.tighten", text="Tighten", icon="FULLSCREEN_EXIT")
    row.operator("cp77bridge.loosen", text="Loosen", icon="FULLSCREEN_ENTER")
    row.prop(s, "loosen_by", text="")
    layout.operator("cp77bridge.hollows", icon="MOD_SMOOTH")


def draw_weights(layout, s, _context):
    big_button(layout, "cp77bridge.paint", highlight=False, icon="WPAINT_HLT")
    fields(layout, s, "weights", "weight_smooth", "only_selected")
    column = layout.column(align=True)
    column.operator("cp77bridge.weights", text="Transfer from body", icon="MOD_DATA_TRANSFER")
    row = column.row(align=True)
    row.operator("cp77bridge.smooth_weights", icon="MOD_SMOOTH")
    row.operator("cp77bridge.tidy_weights", icon="BRUSH_DATA")
    row = column.row(align=True)
    row.operator("cp77bridge.mirror_weights", text="Left → right", icon="MOD_MIRROR").from_left = True
    row.operator("cp77bridge.mirror_weights", text="Right → left", icon="MOD_MIRROR").from_left = False


def draw_cloth(layout, s, _context):
    garment = s.garment
    if garment:
        layout.label(text="JADE cloth physics", icon="MOD_CLOTH")
        row = layout.row(align=True)
        row.prop(garment, "cp77_jade", text="")
        row.operator("cp77bridge.jade", text="Apply", icon="CHECKMARK")
        done = garment.get("cp77_jade_done")
        if garment.cp77_jade != "NONE" and done != garment.cp77_jade:
            hint(layout, "Click Apply (export also does it).")
        elif done:
            hint(layout, f"Uses JADE {JADE.get(done, ('?', 0))[0]}.", icon="CHECKMARK")
        if garment.cp77_jade != "NONE":
            row = layout.row(align=True)
            row.operator("cp77bridge.jade_paint", text="Paint", icon="BRUSH_DATA",
                         depress=bool(garment.get("cp77_jade_paint")))
            row.operator("cp77bridge.jade_auto", text="Automatic", icon="LOOP_BACK")
            if garment.get("cp77_jade_paint"):
                hint(layout, "1 moves with the cloth, 0 follows the body.")
            names = garment_materials(garment)
            if len(names) > 1:
                still = jade_still(garment, keep=False)
                column = layout.column(align=True)
                column.label(text="Stays on the body:")
                for name in names:
                    column.operator("cp77bridge.jade_still", text=name,
                                    icon="CHECKBOX_HLT" if name in still else "CHECKBOX_DEHLT").name = name
        layout.separator(factor=0.6)
    layout.label(text="Other cloth rig", icon="ARMATURE_DATA")
    row = layout.row(align=True)
    row.prop(s, "base", text="")
    row.operator("cp77bridge.import_base", text="", icon="IMPORT")
    layout.operator("cp77bridge.drape", icon="MOD_CLOTH")


def draw_conversion(layout, s, _context):
    row = layout.row(align=True)
    row.menu("CP77_MT_bridge_presets", text=s.preset or "Presets", icon="PRESET")
    op = row.operator("cp77bridge.preset", text="", icon="ADD")
    op.action = "SAVE"
    column = layout.column(heading="Clothing")
    column.prop(s, "kind")
    column.prop(s, "body")
    column = layout.column(heading="Fit")
    column.prop(s, "auto_fit")
    if s.auto_fit:
        column.prop(s, "shape")
    column.prop(s, "push")
    column.prop(s, "hug")
    column.prop(s, "gap")
    column = layout.column(heading="Mesh")
    column.prop(s, "budget")
    column.prop(s, "split")
    column.prop(s, "hollows")
    column.prop(s, "double")
    column = layout.column(heading="Repair")
    column.prop(s, "repair")
    column.prop(s, "loosen")
    layout.operator("cp77bridge.reset", icon="LOOP_BACK")


def draw_mod(layout, s, _context):
    layout.use_property_split = True
    garments = any(is_garment(c) for c in bpy.data.collections)
    layout.prop(s, "mod_name")
    row = layout.row(align=True)
    row.prop(s, "line_name")
    row.operator("cp77bridge.name_ideas", text="", icon="FONTPREVIEW")
    layout.prop(s, "author")
    if not wolvenkit_cli(s.cli)[0]:
        row = layout.row(align=True)
        row.alert = True
        row.prop(s, "cli", text="WolvenKit.CLI", icon="ERROR")
    layout.separator(factor=0.4)
    row = layout.row(align=True)
    row.scale_y = 1.4
    row.operator("cp77bridge.build", text="Export and install", icon="PLAY", depress=garments).install = True
    row.operator("cp77bridge.build", text="", icon="PACKAGE").install = False
    if STATUS["last"]:
        done = STATUS["last"][1] == ""
        hint(layout, *filter(None, STATUS["last"]), icon="CHECKMARK" if done else "ERROR")


def draw_check(layout, s, _context):
    found = all_checks(s)
    errors = sum(icon == "ERROR" for icon, _text, _name in found)
    row = layout.row(align=True)
    row.label(text="Ready to export" if not errors else f"{errors} to fix",
              icon="CHECKMARK" if not errors else "ERROR")
    row.operator("cp77bridge.check", text="Check now", icon="VIEWZOOM")
    column = layout.column(align=True)
    shown = sorted(found, key=lambda f: f[0] != "ERROR")
    for icon, text, name in shown[:9]:
        if name:
            column.operator("cp77bridge.pick", text=text, icon=icon, emboss=False).name = name
        else:
            column.label(text=text, icon=icon)
    if len(shown) > 9:
        hint(column, f"and {len(shown) - 9} more")


def draw_store(layout, s, _context):
    layout.active = s.atelier
    row = layout.row(align=True)
    row.prop(s, "store_name", text="Name")
    row.menu("CP77_MT_bridge_stores", text="", icon="DOWNARROW_HLT")
    row.operator("cp77bridge.store", text="", icon="ADD").action = "SAVE"
    layout.row().prop(s, "store_mode", expand=True)
    if s.store_mode == "JOIN":
        hint(layout, "Only the items go in this mod; players need the store's mod.")
        layout.prop(s, "store_link")
    else:
        layout.prop(s, "store_icon")
    row = layout.row(align=True)
    row.operator("cp77bridge.store_only", icon="HOME")
    row.operator("cp77bridge.store_mod", icon="PACKAGE")


def draw_share(layout, s, _context):
    layout.prop(s, "version")
    row = layout.row(align=True)
    row.scale_y = 1.2
    row.operator("cp77bridge.poster", text="Poster", icon="IMAGE_DATA")
    row.operator("cp77bridge.release", text="ZIP", icon="PACKAGE")
    row.operator("cp77bridge.nexus_page", text="Nexus page", icon="TEXT")
    column = layout.column(heading="Nexus page")
    for name in ("logo_url", "poster_url", "nexus_extra", "credits"):
        column.prop(s, name)


def draw_mod_more(layout, s, _context):
    fields(layout, s, "prefix", "appearance", "item_files", "daz_colors",
           *(["match_colors", "fancy_colors"] if s.daz_colors else []), "all_bodies")
    fields(layout, s, "support", *(["support_offset", "presses"] if s.support else []))
    fields(layout, s, "textures", *(["texture_size"] if s.textures else []))


def draw_glb(layout, s, _context):
    hint(layout, "To build the mod in WolvenKit yourself.")
    layout.prop(s, "output")
    layout.operator("cp77bridge.finish", icon="EXPORT")


def draw_body(layout, s, _context):
    layout.use_property_split = False
    prepared = STATUS.get("codes") or {}
    column = layout.column(align=True)
    for key, code in prepared.items():
        row = column.row(align=True)
        row.label(text=key, icon="CHECKMARK")
        side_text(row, f"{{body}} = {code}")
    found = scan_body_mods(s) if game_folder(s.game) else []
    ready = set(prepared.values())
    new = [e for e in found if e["code"] not in ready]
    layout.separator(factor=0.5)
    row = layout.row(align=True)
    row.label(text=f"Body mods in the game: {len(found)}", icon="ARMATURE_DATA")
    row.operator("cp77bridge.body_mods", text="", icon="FILE_REFRESH").scan = True
    if found:
        column = layout.column(align=True)
        for entry in found:
            row = column.row(align=True)
            done = entry["code"] in ready
            row.label(text=entry["label"], icon="CHECKMARK" if done else "DOT")
            op = row.operator("cp77bridge.body_mods", text="Again" if done else "Set up", emboss=not done)
            op.code = entry["code"]
        if new:
            big_button(layout, "cp77bridge.body_mods", text=f"Set up {len(new)} new body mod"
                       f"{'s' if len(new) > 1 else ''}", icon="FORWARD")
    elif not game_folder(s.game):
        hint(layout, "Set the game folder to find body mods.")
    else:
        hint(layout, "None found in archive/pc/mod.")
    layout.separator(factor=0.5)
    layout.use_property_split = True
    column = layout.column(heading="By hand")
    column.prop(s, "figure")
    if s.figure == "CUSTOM":
        column.prop(s, "figure_file")
    column.prop(s, "label")
    column.prop(s, "code")
    layout.operator("cp77bridge.prepare", icon="IMPORT", depress=not STATUS["bodies"])


def draw_folders(layout, s, _context):
    column = layout.column()
    checks = {"library": lambda v: bool(v.strip()) and Path(bpy.path.abspath(v)).is_dir(),
              "game": lambda v: game_folder(v) is not None,
              "cli": lambda v: wolvenkit_cli(v)[0] is not None,
              "jade_folder": lambda v: not v.strip() or Path(bpy.path.abspath(v)).is_dir()}
    for name, label in (("library", "DAZ library"), ("game", "Game"), ("cli", "WolvenKit"),
                        ("projects", "Projects"), ("output", "Output"), ("jade_folder", "JADE")):
        row = column.row(align=True)
        row.prop(s, name, text=label)
        if name in checks:
            try:
                good = checks[name](getattr(s, name))
            except (OSError, ValueError):
                good = False
            row.label(text="", icon="CHECKMARK" if good else "ERROR")


def draw_speed(layout, s, _context):
    layout.use_property_split = False
    grid = layout.grid_flow(columns=2, even_columns=True, align=True)
    for name in ("engine", "hot", "cli_threads", "gpu"):
        grid.prop(s, name)
    notes = []
    if s.engine and ENGINE["tried"]:
        notes.append(f"Engine: {ENGINE['cores']} threads" if ENGINE["lib"] else "Engine not loaded")
    if s.gpu and GPU["device"]:
        notes.append(GPU["name"] if GPU["device"] == "GPU" else "No GPU for Cycles")
    if notes:
        hint(layout, " · ".join(notes), icon="CHECKMARK")
    log = timing_log()
    column = layout.column(align=True)
    for kind in ("import", "export"):
        summary = timing_summary(kind, log)
        last = next((r for r in reversed(log) if r.get("kind") == kind), None)
        row = column.row()
        row.label(text=summary[0].upper() + summary[1:] if summary else f"No {kind} timed yet",
                  icon="IMPORT" if kind == "import" else "EXPORT")
        if last:
            side_text(row, duration(last["seconds"]))
            for name, seconds in list(last.get("phases", {}).items())[:4]:
                sub = column.row()
                sub.enabled = False
                sub.label(text=f"    {name}")
                side_text(sub, duration(seconds))
    if log:
        layout.operator("cp77bridge.clear_times", icon="TRASH")


def draw_about(layout, s, _context):
    layout.use_property_split = False
    layout.prop(s, "auto_check")
    layout.operator("cp77bridge.update", icon="FILE_REFRESH")
    hint(layout, "Shift+Alt+C in the viewport: quick menu", icon="EVENT_C")
    draw_credits(layout)


def mod_problems(s):
    """(icon, text) of what to look at before exporting; cheap, it runs while drawing."""
    found = []
    garments = [g for g in bpy.data.collections if is_garment(g)]
    chosen = [g for g in garments if getattr(g, "cp77_export", True)]
    if not s.mod_name.strip():
        found.append(("ERROR", "Type a mod name"))
    if garments and not chosen:
        found.append(("ERROR", "No garment is ticked for the mod"))
    titles = {}
    for g in chosen:
        titles.setdefault((g.cp77_title or g.name).strip().lower(), []).append(g)
        colors = list(getattr(g, "cp77_colors", ()))
        if colors and not any(c.use for c in colors):
            found.append(("ERROR", f"{g.cp77_title or g.name}: no colour ticked"))
        names = [c.label.strip().lower() for c in colors if c.use]
        if len(names) != len(set(names)):
            found.append(("ERROR", f"{g.cp77_title or g.name}: two colours with one name"))
    for title, same in titles.items():
        if len(same) > 1:
            found.append(("ERROR", f"{len(same)} garments are called '{same[0].cp77_title or same[0].name}'"))
    lonely = sum(1 for g in chosen for c in getattr(g, "cp77_colors", ()) if c.lonely and not c.use)
    if lonely:
        found.append(("INFO", f"{lonely} colours without a partner are left out"))
    looks = sum(max(1, sum(c.use for c in getattr(g, "cp77_colors", ()))) for g in chosen)
    if chosen:
        found.append(("INFO", f"{len(chosen)} garments, {looks} items in the game"))
    return found


def has_garment(s):
    return bool(s.garment) and is_garment(s.garment)


def is_open(s):
    return bool(s.garment)


def is_ready(s):
    return STATUS["bodies"] != []


PANELS = (  # tab, name, label ("" = no header), drawing, options
    ("", "top", "", draw_top, {}),
    ("CLOTHES", "details", "Garment", draw_details, {"when": has_garment}),
    ("CLOTHES", "colors", "Colours", draw_colors, {"when": has_garment}),
    ("CLOTHES", "garment_more", "More", draw_garment_more, {"when": has_garment, "closed": True}),
    ("FIT", "motion", "Motion", draw_motion, {"when": is_open}),
    ("FIT", "weights", "Weights", draw_weights, {"when": is_open}),
    ("FIT", "cloth", "Moving cloth", draw_cloth, {"when": is_open, "closed": True}),
    ("FIT", "conversion", "Conversion", draw_conversion, {"closed": True}),
    ("MOD", "check", "Check", draw_check, {"when": lambda s: any(is_garment(c) for c in bpy.data.collections)}),
    ("MOD", "store", "Virtual Atelier store", draw_store, {
        "toggle": "atelier", "when": lambda s: s.item_files}),
    ("MOD", "share", "Share", draw_share, {}),
    ("MOD", "mod_more", "Options", draw_mod_more, {"closed": True}),
    ("MOD", "glb", "Export .glb only", draw_glb, {"closed": True}),
    ("SETUP", "body", "Bodies", draw_body, {}),
    ("SETUP", "folders", "Folders", draw_folders, {"when": is_ready}),
    ("SETUP", "speed", "Speed", draw_speed, {}),
    ("SETUP", "about", "About", draw_about, {}),
)


def make_panel(order, tab, name, label, drawing, options):
    when, toggle = options.get("when"), options.get("toggle")

    def poll(_cls, context):
        s = context.scene.cp77_bridge
        return not tab or (s.tab == tab and (not when or when(s)))

    def draw(self, context):
        self.layout.use_property_split = bool(label)
        self.layout.use_property_decorate = False
        drawing(self.layout, context.scene.cp77_bridge, context)

    def draw_header(self, context):
        self.layout.prop(context.scene.cp77_bridge, toggle, text="")

    made = f"CP77_PT_bridge_{name}"
    return type(made, (bpy.types.Panel,), {
        "bl_idname": made, "bl_label": label or name, "bl_space_type": "VIEW_3D",
        "bl_region_type": "UI", "bl_category": "CP77 DAZ", "bl_order": order,
        "bl_options": ({"DEFAULT_CLOSED"} if options.get("closed") else set()) if label
        else {"HIDE_HEADER"},
        "poll": classmethod(poll), "draw": draw, **({"draw_header": draw_header} if toggle else {})})


CLASSES = [snapshot_first(item) if getattr(item, "bl_idname", "") in SNAPSHOT_BEFORE else item
           for name, item in list(globals().items()) if name.startswith(("CP77_OT_", "CP77_MT_", "CP77_UL_"))]
CLASSES += [make_panel(order, *row) for order, row in enumerate(PANELS)]
CLASSES = [CP77ColorPart, CP77Color, CP77BridgePreferences, CP77BridgeSettings, *CLASSES]


def garment_props():
    """Settings of each garment, stored in its collection."""
    def rename(garment, value):
        if re.search("[A-Za-z0-9]", value):
            garment["cp77_item"] = safe_name(value)

    def get_kind(garment):
        return 1 if garment_kind(garment) == "DRESS" else 0

    def set_kind(garment, value):
        kind = "DRESS" if value == 1 else "TIGHT"
        if kind == garment_kind(garment):
            return
        garment["cp77_kind_set"] = kind
        if garment.get("cp77_job"):
            KIND_CHANGE["name"] = garment.name
            if bpy.app.timers.is_registered(rebuild_kind):
                bpy.app.timers.unregister(rebuild_kind)
            bpy.app.timers.register(rebuild_kind, first_interval=0.2)

    return {
        "cp77_kind": EnumProperty(
            name="Type", get=get_kind, set=set_kind,
            description="How this garment is read from DAZ Studio. Changing it builds the garment again "
                        "from what DAZ Studio sent (hand edits on it are lost; take a snapshot first)",
            items=[("TIGHT", "Tight", "Bikini, lingerie and other clothing close to the skin: the shape "
                                      "from DAZ Studio is kept and only fitted to the skin"),
                   ("DRESS", "Dress", "Dresses and skirts draped with dForce: simulation result, refit "
                                      "from plain Genesis, frills follow the dress")]),
        "cp77_export": BoolProperty(
            name="Export", default=True, description="Put this garment in the mod"),
        "cp77_title": StringProperty(name="Name", description="Name of the item in the game"),
        "cp77_file": StringProperty(
            name="File name", get=lambda garment: garment.get("cp77_item", ""), set=rename,
            description="Name of the folder and files, and the last part of the item ID"),
        "cp77_icon": StringProperty(
            name="Icon", subtype="FILE_PATH",
            description="Picture for the inventory and the shop. Empty = rendered automatically"),
        "cp77_price": IntProperty(
            name="Price", default=1000, min=0, soft_max=100000,
            description="Price in the Virtual Atelier store"),
        "cp77_press": EnumProperty(
            name="Below", description="What happens to the clothing under this garment", items=[
                ("AUTO", "Automatic", "Pressed down, except under see-through fabric"),
                ("ON", "Press down", "Nothing pokes through, but tight layers may sink into the skin"),
                ("OFF", "Leave as it is", "For see-through or very open clothing")]),
        "cp77_jade": EnumProperty(
            name="Cloth physics", description="Moving cloth in the game with JADE cloth physics. Players need "
                                              "the JADE mod of the same name", items=[
                ("NONE", "None", "No moving cloth"),
                *((key, f"JADE {label}", f"Follows the bones of JADE {label}")
                  for key, (label, _page) in JADE.items())]),
        "cp77_squeeze": EnumProperty(
            name="Under clothing", description="Its shape while another garment is worn over it", items=[
                ("AUTO", "Automatic", "Cloth lying on the skin is pressed onto it, loose parts stay; "
                                      "hard garments (bones, horns, armour, metal) keep their shape"),
                ("ON", "Pressed flat", "All of it is pressed onto the skin, so nothing pokes through "
                                       "(loose parts may stretch)"),
                ("OFF", "Keep shape", "Never squeezed or stretched. Something worn over it may cut into it")]),
        "cp77_colors": CollectionProperty(type=CP77Color),
        "cp77_color": IntProperty(update=change_color),
        "cp77_thin": BoolProperty(
            name="See-through", default=True, update=look_changed,
            description="Keep half see-through fabric, such as lace and net, see-through in the "
                        "game. Off: thin fabric becomes solid, only real holes stay"),
        "cp77_thin_mode": EnumProperty(
            name="Look", description="How see-through fabric is made", update=look_changed, items=[
                ("SOFT", "Soft", "As in Blender: the fabric fades as much as its opacity texture says"),
                ("CUTOUT", "Cutout", "Sharp: more than about 40% opaque becomes solid, the rest a hole. "
                                     "For lace with a clear pattern"),
                ("FILM", "Film", "A see-through layer tinted in the fabric's colour, as sheer chiffon, "
                                 "latex or wet fabric; it shows loose skirts from every side")]),
        "cp77_feet": EnumProperty(
            name="Feet", description="Feet that V gets with these shoes", items=[
                ("AUTO", "Automatic", "Chosen from the name"),
                ("NORMAL", "Normal", "V's normal feet, slightly on tiptoe"),
                ("HIGH", "High heels", "ArchiveXL's high heels feet"),
                ("FLAT", "Flat", "ArchiveXL's flat feet, for sneakers")]),
        "cp77_heel": FloatProperty(
            name="Angle", min=0, max=45, precision=0,
            description="Extra degrees to turn the shoes. 0 = measured from the game"),
        "cp77_outfit_slot": EnumProperty(
            name="Slot", description="Slot in the Equipment-EX wardrobe",
            items=[("AUTO", "Automatic", "Chosen from the name, or the height on the body"),
                   *(("", slot, "") if isinstance(slot, str) else (slot[0], slot[1], slot[4])
                     for slot in OUTFIT_SLOTS)]),
    }


HANDLERS = (("load_post", on_load), ("load_pre", before_leaving), ("exit_pre", before_leaving),
            ("depsgraph_update_post", note_change))


# ------------------------------------------------------------ hot Blender
# An open Blender tells DAZ Studio that it is ready (a file with the time, renewed every second)
# and takes the clothing DAZ sends: no new Blender has to start, and the body, its poses and the
# engine trees are already loaded.
WATCH = {"jobs": None, "busy": False}


def ready_file(jobs):
    return Path(jobs) / "blender_ready.txt"


def watch_jobs():
    if WATCH["busy"]:
        return 1.0
    try:
        config = read_config()
        jobs = Path(config.get("jobs", ""))
        if not config.get("jobs") or not jobs.is_dir() or not config["settings"].get("hot", True):
            return 2.0
        WATCH["jobs"] = jobs
        ready_file(jobs).write_text(f"{time.time():.0f}\n{os.getpid()}\n", encoding="utf-8")
        for request in sorted(jobs.glob("inbox_*.txt")):
            taken = request.with_suffix(f".{os.getpid()}.taken")
            try:
                os.replace(request, taken)  # only one Blender gets it
            except OSError:
                continue
            lines = taken.read_text(encoding="utf-8").splitlines() + ["", ""]
            taken.unlink(missing_ok=True)
            job, mode = lines[0].strip(), lines[1].strip() or "tweak"
            if Path(job, "scene.json").is_file():
                WATCH["busy"] = True
                bpy.app.timers.register(lambda: take_job(job, mode), first_interval=0.05)
                break
    except Exception as error:  # watching must never stop Blender
        print(f"[CP77] watching for DAZ: {error}")
    return 1.0


def take_job(job, mode):
    """Open clothing that DAZ Studio sent to this Blender; 'auto' also exports it."""
    try:
        windows = bpy.context.window_manager.windows
        place = {"window": windows[0], "screen": windows[0].screen} if len(windows) else {}
        with bpy.context.temp_override(**place):
            if mode == "auto":
                keep_copy()
                clear_start_scene()
                folder, _done, _failed = run_job(job)
                open_folder(folder)
            else:
                bpy.ops.cp77bridge.open_job(job=job)
    except Exception as error:
        print(f"[CP77] clothing from DAZ: {error}")
    finally:
        WATCH["busy"] = False
    return None


def stop_watching():
    try:
        if WATCH["jobs"]:
            ready_file(WATCH["jobs"]).unlink(missing_ok=True)
    except OSError:
        pass


atexit.register(stop_watching)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.cp77_bridge = PointerProperty(type=CP77BridgeSettings)
    for name, prop in garment_props().items():
        setattr(bpy.types.Collection, name, prop)
    load_pictures()
    for name, handler in HANDLERS:
        if hasattr(bpy.app.handlers, name):
            getattr(bpy.app.handlers, name).append(handler)
    bpy.app.timers.register(first_load, first_interval=0.1)
    if not bpy.app.background:
        add_keymap()
        bpy.app.timers.register(backup_timer, first_interval=BACKUP_SECONDS, persistent=True)
        bpy.app.timers.register(watch_jobs, first_interval=2.0, persistent=True)


def unregister():
    for name, handler in HANDLERS:
        if handler in getattr(bpy.app.handlers, name, ()):
            getattr(bpy.app.handlers, name).remove(handler)
    if bpy.app.timers.is_registered(backup_timer):
        bpy.app.timers.unregister(backup_timer)
    if bpy.app.timers.is_registered(watch_jobs):
        bpy.app.timers.unregister(watch_jobs)
    stop_watching()
    remove_keymap()
    drop_pictures()
    del bpy.types.Scene.cp77_bridge
    for name in garment_props():
        delattr(bpy.types.Collection, name)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__" and not command_line():
    register()
