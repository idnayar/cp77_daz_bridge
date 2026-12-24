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
    "version": (6, 4, 0),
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
    "budget": 16000, "split": True, "push": True, "hug": True, "gap": 0.001, "hollows": 1.0, "auto_fit": False, "loosen_by": 0.002, "weights": "AUTO",
    "weight_smooth": 3, "support": True, "support_offset": 0.0005, "presses": True,
    "repair": True, "loosen": 0.003, "shape": "BLENDER", "textures": True, "texture_size": "2048",
    "all_bodies": False, "atelier": True, "daz_colors": True, "match_colors": True, "fancy_colors": True,
    "live": False, "gpu": True, "engine": True, "hot": True,
}
# Folders and names. Remembered too, and never touched by "Reset settings".
PLACES = ("library", "figure", "figure_file", "label", "code", "output", "cli", "game", "head",
          "repo", "auto_check", "mod_name", "line_name", "author", "appearance", "projects", "item_files",
          "store_name", "store_icon", "prefix", "version")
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
TG/Sz9rjVbrxcFrWpW7Oy+ceM/TL2Rd6dr1Q92HbMHduWkINPBmzrGd//3TZ0oPSc9458Y3H7E+zvfYRtjvTpF+3yIz0kX+JHl+v
f5nOz733Bv1YZLJ7kGfd8x/2YFSb8c/D16rEV88Xvkkf1NfVPsKdbtSt15nq17TN5uZUvJ6WaPqEf7E9aW+4v2CvpFVLAJN/Ju+n
jtpE31RJRaz9nr5YKH08nEg7T8+pyfwhiT2vF9I5PWO/Od9SnVhT4ryGHkzk1RYbO8+a+lqqSf9bmvRPZdqu4Dnf7l710r1vVhu/
J34eHmk3P8obO2ahx4j0rzqY9TjgsexUeN5HFyJm2aZMfH5Wf0/a4R2zf8zSPJ43P6KikY3XQ+knY7/9+Elz64Zx2+e/fG/aY6n9
0pHiE2c/jb2z7dmBbkMqpNe7/9h93uAfK+qPiEndc7pK6rn+d6s5D1bendij4saz0ufS29Y15dcb7IVEwSO0Br38tFpT8z0K73XL
Aa4+NIyvdcqp75mr8gOkYPE0+Rvs/+1bLC6Lsd/jTy3TH8f3ct+Nkzsm46dRP/9T79NAB0N2oc4W65r2wYm0/k3H9D/6j13dPIzl
8F953xivxOR9ppro6/S+jfu3Iq3m+LAm7acFyjCf25M9Ok3LmjFqyRqPZ7rxDLdY+wmHg/xik9C6N7QS8Bjp6HVuDm8nNxfwJmkP
96USY3zGq/Xlscb400QTfEb05/Coau6rbb+Z2GdsvtyoGL+vMv59rvTMPfbute4dVmr4+6tGu/S8aO/7nublsu68Xl5I7z1t3tAF
/e+73XXP3nYiNnxgmMeDObmnZMePnuhxvdP3s8c3lK49fgKfPCzNo6Ydb3gP/+n4uFWEXr8V1+3dxFqO9Zvwn3833lQTN6rGlWri
RtV4Ei+Ppd2j9HrLaL0+C9s8O/rfhR/ppcdj9HpPxNoAixOWv4rnvAqn/tfwprJXtVslXP/P4d+vxrcP4LOGIhY3ErHFYiN80XS8
q+U/tIg1I/FPyava/W2qT0v/5P30wj3/qj+HCT4k/avypPaQbjhPuGViTR2J11P+fH/W/PdafevN9kTt/lbVpU+Y9N+r++v1/cuu
Z6rvmPTfn+mvWjRj+j6kr+8Ppie+wp7TGN2rgtte8oruVRnrF/x5tfznXkPfqrro0fT+ps+neZO+Z9of+hoFKUa3BBfMYC9fxboY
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
BYZwFX8NQfz3Lf/txf9fP/8PzYAO2w==
""",
    "linux": """
eNrtfA1UVFeWblVRmFKxzsVHZujEJMx0JV0mBkFJQnWbkQtVeisWSiIkYIiIBUQ6CDQWarr9iwWYm7LUzLM76TU9r53+G+etmUk6
k8yk53U6FCjib4CoMVETjVGrEH+CkaAi9b597r1FVbWke7311nqz3uKyqs7v/jnn7LP3PvsUd73DNceg1+u0J0H3N7qRkk6Xo6Yb
noyuy9ZNxPcU3d28r1E3+rPaFJvqBCUhuMSocnz6Vw/GptFwxmjG4lJXYmwaDTcOn8F8pTz4XGxabFDSJYZYOIMKZ5qvlE2LY9NW
fWyqDdOofnaq+OLTNF1sGg/XqfaLTy262FSb+4VnPRX/J/QKVLgmdf7i03/WxaYavScBN0735z/a8j6l0httHUyG2FQfRVdQZWbu
/CJal1Yjl9eR9hS1TO2/EWwn9/mmmZe9+i+9RXfqi6t/4jmmU9vNUfKQ8RRk23p6g1nFPxmfB38Q/vk7vzzXV/VX42uWr/3Fq0lD
ppp1S4+8+R/51x8dbXxtKuztxp12m/qiUfr/YpT6N0ep14+Cv2+U/v80Sn3VKPUbR6mfNgrdxlH6z8Hnr29T/wrvb9ZtmKaUJ6j1
r6n129T6e1Rhe0+tf3OGUi5R+x/W8MxU5Vetv6rW16sr9ytVYE6p9UKWKs+qvO3R6lU8yzVGy8qeX15XW7bCU97gKSvTlTkL88sq
Khsqn69e4alsKMzPq6mrrSwsX1pTqbTdvqXMvbq8rKq6trym+odUBDr3C2XuZS+UVZVX1+jqPcsaKssrytz49lRGit+vq67VrXhx
hbuutkrnrn/ssbKVlQ0rqutqlcLSxuqaCp27vKamzq1briRlZcsrl7vrXyTcSq+qhspKJVdbWd5QucKjVpe7q2ufV/IrltfVeZbp
FEi1ubqmRldTvdSdvqIu/VHdXJczN69sRvrMrEg2cyQ7M30kP5Kbkf6Iokn12H0G7FQ9drEBu49qlO/oP02uE3W3ovTG26/+ZBzt
2Dv0St12Xk7UTVbLnm9VjyctcI9aTqmunkS7fapabryL2g26mfo4faPtU01oF8fWdyUrqbQktl4rd5Yp6TjVVmhPV1R9tJ48FlU/
Mar+VFT9pOgNotK5I0oXcj6i6hOi9U1UfbRdTo2qT4yqT4uqvyOq3hpVb4qqz4iqHx9Vnx1VPyHaf4iqT9KNPWPP2DP2jD1jz9jz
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
U3l3rmE+pe738tVx0H5Hn8W8e5tGN3kOujNhMj7j1WmD4BTv69dmlL6cpvgmyRTyD4/4f8+I/ytB8QP/QG6+Qz5GDqFTHiqyk+V7
qe9lNPsWpML2GVXb12RZjToocNi7Cpd/s+UKrbW8xlJPxi+NquvJS9pjt6wmGvJmywYOaLdIL11Pg0/KtrwBkMy9kv9tDtx8kTWR
DnPCqljlGkuGy19jWe2Sj9sBk6WYWTc2jTHHJZdasqXAKSNlciQ54PQbEyLWt1ixvjLZQ2V8TrcD7pfHYnLBgfWtNYm+IiPAE8ky
p3GT7PJnjYPRg0U32uVbLnkgcPG+YOJAOGzX34I1ltxo4LZ2WfctxSb71lhyNKtcwa1vKbfKxZpVrtGs8hK4iIpV3ksNm6m3fXOx
k4grZvlVOWSXb5BhlrztGU7v7tRg9VdwC3xFQdHn6JNfOOWS3V3+H+r9Sd9HDoqmdo8870oV++5ft+r1QXHPHG615byv0B3VR/OO
TQ2K8vxUOW+QbLQg2dpZ84BiwyGVmBm7j+YUc5Lt8mEO9Re9100NEyWMSgqEEq5Kvxa9Qb1nvoi+qepybX1ymLziS/BW9I2PZfZk
DmA6g12YJMmnSMOIK9AovbSLZCbKG8D5A8CO5gFPl+T/GV/xfHeHy19hqZ/vnwZf6KTL/0jP13Tec8mnJfmyS+7PHAjW9wO/d7fJ
6d2V6rRdbDwDPJLve5kDmCpTsAGtTtvJxouh1XBMgle/JJmGPDvlj8Sn8+UOVYwl+esiLsZYOsjFtFg5NpAcN+9dt0DupIWehpF7
BxNW3gWp6ibN5Z1mJJfeuM1pCzDvfUbSl8Kk99MIjO93cY+xBeTDtLOSAhKOEZKtqzEkkmQ1Q/O9TVvDDe8NW7AVG6KeVut3tNNQ
4HewTl+hxQoL1+P02wODQD8bH/hJkORs5OqETDguwj0LQTPUr9POnYrtv7wX/uuipUnQgkMrcQawwqqVkgncS7ud+vB2I9rPsU0K
tFqH3tO/WplCZryD1PkuMvLkkBd3RvrAakw/yzZ9Eg2XQhpXgdv9R3A4cWWIvoYpOLI09wLKe3Pt+keg5WufSMUBN1FyH8cEkex2
4vuo62f1/hJ983HWtEXHJ1YZOR+0Py8sfyy9jqlrqqf9SmP1l4Rd/hQDsTEBtD5gLQPcxpV+EDtSbfysxRzm7VRDrsmBuJG1PKC0
n9XaQzZ+MqZzn0+Rjohcs+bHINQk24Y42eZ6xuHLTWVbMgBOOiwHysme7z7mxKZLy8eXRCcGiatH7h9maOffXF/p39N5SpiOeRSe
IfMiLBD8Kc/ixAV9x49bTj9+7aBoeaHcRM4NWf3PueOFGjLT5CcVw3WbDk8x2WJhXgc/fbqInPAYOQ1zaV7XC5Iey2Q9hF4eSyqG
biJrAjXBXWaOm9wK+Bely8jalPQCL2y19TLVcEohpWZ6N/PSJWs+VzL+XIPTl2URfUkbIPobhkRfyjYXFHIBVLY/ySm9jrOp5Ia+
N3bwgSUdgu47KsltwZtXVTcF3AgWC20EZFyWAmKaMwZPb0k/eT1kyg7xvsW0I8R7SGhKL5O7dUVZ85KL+AyAwUMqky5LxqpH0Pnh
Kbzzk3uh9nIA1McdKGY9a/NYprGtc/hsYcMBxMo2nlcXlETZ6W3Xi35jht12jG2dT3oUS9vPz2oSdq4UmkWuRXokngElkgk/eiVG
MXnST6CcA70GREOMmr1lySnjSFeI+HKJAjSGQBrjPNBOk495Tw0NtCewpt/f5LMyqQgI5DYomZ+QksGc/VgJIiVp5/DkpG5/gd72
IdsiA0TcY3/USD29rQZqdI03Qf1vqVWbTJqmco0XQiU3Sd/6nw5L7rbmnvX3XLDy86+vsGWIuiCeI6e0SFCICEPZSEKhnTA9u1ad
kPwpuzXylmRRntISOjSs7hvEiPqxxyHoORd+A30MW9F64WiwqE9tJ/180ynvhVoWn3bKR0lLc/0sGWjOfxTrZ2Rz/exoDrOmi6SI
fQutmJUHMlvF9/lQmPD4zLu5Ks2I6NV8+SAdHEncuZc0yxKiY0DEX1R0ppP038dcZ16APIQU2SneHWknDbGPbVpkiIIh3dfNYXpj
YaYbseW2gLro+8EUh+/JVFKAHwOUtB4dBckuuBHoO5co6Y9eZYvG0UyyTf9DxU5dUDufFPlpKFdmxTm3NEBNZDdAhOepC2m4/WyT
S+MLVd80FDSrIzFEQYwyEKe7n3qMsGnmx7hNb3D3nc5gHLyW2DzL2YQCIlf+8kVV5/I8dSE2L7BNz6mQVEVsnuREcW4svabtVK2Z
2Oxlm/5bFASxeYRD9EdDiN6hNev/hqwNa/mVgZ8wa9vy3V8oTlFVLjtq/1WG3V+up4Bm012GiOB8B58yEoxnBBHKCYGQ04qJyVBN
TCugYGOSuI3Rc2mvjawPSUDUAqFugBZJXaCOiJQoK9Tyt7e4bdmvzkwgTrJafqO079PaQ++gYhtqCHNYxbrnwk7F3qO+V12mg6Gb
I/476i9E6n8bU39AxUPYPwi5eZsuhmJSTP8Ip6G2W9H1MfyEPLwNHvzPAWyXKyxJTncvqXpBCpw1bHP68mDw3ILTN9M3xeo3PosJ
9hcYRJ+xCcZhO9TL9iHFJpBFeJ1sgmYPUo5Cv3UEey/yja2o/kJupO7A5xkTNwuwZ6ULqGWWRWGJh2L28uMin+Tpg6ueFX3iFBGR
SzFBTIUDabTbuthWuk+w+8AvSUVz7y0lPpUvhxyyjax9dqy1p0A2rL0Ua+0xvhwKRtVlEH7C7ZTnCNCDj3KaoCfa2tbOgNoxWkT5
s9BFTS/Cb28lERUho22ajIae4cdSauecRcDybinxBpY8g8INkpwrhIrIy510HgAj1ka5HyEN6nI/n2b/3vMW5v8nrjtvuuSzkm+F
aZ4/BRo1zwoTlODy5SEy+T1sbYlcUz5C9zycAp7NkPRtLt+8HKe8z8neONCfh3j+mXx/0t58v/Flu9wd/DXOJH4HdFjQlmdZ55Tc
edmSb2GG5Pcs1xEgRx04h5NYQGJv7Mb6GHvRwUrkvLv1kr5fSlhhAsYAMG4IPg10thcs6//j2cxWTG77yIjm+ZN2SAkLBQAFu67z
Xus+wQFAH0rn90HKfQW3GPS7H8mbZMEy9QlGWrwoy2FK4SdUBHHla809bMsUqJWXhsN30GFmEH3eJ1MhcoOBiX6OvoqEfPcRHC5w
QqGf+qAmHyfE53JwCETekeGUT0jyx9o9jnzFpT/Kkp1pdHUg/dQll+RI3oAkfR1mySXvsuQnOxFYDsriMbrg+SmqZfGEw9a5pkP0
XtezpgMcxxmce74LEcEpaD9OQdhXMeefs5Hzj3Sb889Z9fxDwkvDHTmCrYfgCikjghs1v+/SmcPWxua3Se5B3POEhhW98H4h6oNm
4BRfusWnacvHaIGgUPxSJwGguXXd9v/k4F1sfhcuRAj8/WFlH0nyZ8F6CqrUkphWfaHJNcnnuxRgaB8pI+Ygf/2HAiXqQLF2Oqgd
LnqPCC2E6PK1oZh7MB14cGz8XSq/lNptl1fjAmDBJbtcn+p074HKyCG5hn8gsQX7yMXOkOQP+PE/+G2ASu5rLv+slU7ZwYMPaU/4
je9xhzpwHpK6R5I9FCxAcCF47QwdZVFEX3izs97RqQELIfgJmvxrHtb/IY0z4UiT3GF+OAtuQ4tLDqPOGnw7ks+W5N3BX0eKOTwk
EdzOCYAxchrB5adokujMneaU9wSfRqvT3UEdEKg4xweGNoGu0WhYpmDWGT4TbMsvIemif06Y8JjoAJ/qHTRQICObtbxjpPj9l1Ws
LrFwMumcujtLkbrk1kAITuhpo0sfiPhBdZ3ke1ax4TbEhK5Its7GC3b5ChxQcaAjwTNVcneKsvFlqGQ/9fdLuGk5tG4yHEtRdmUY
RVvHukRRtmfQlc2df0FU9J9fZeseuYkf1CEkT46L8Pi/JisR0sR/QSb0vIE3TT/BNv19AjfbVkiFdT9lcPwqO00OhRJFFmoSoO8X
4fKzsAMxE5x1FmETlrQhf0q5GlgET4SOuIUdI23JlZCv4gAyDhhqK4/ZU0StlEL5iNUjR5Hj0olkgmE2F+8hFzaBrM1ME2t5mXtI
04+xlktKJJqOSmd5oB6gZUPE53kaWw+NqSaBriEWIa5ceOgqMPcoPJXso0K34hst+gL8fE49ohqTixBP4ke3ipkCeM0nB+cgj5wj
josUoTpcErDFHxB387jdmyhQIDPEWn6vRPoPsJYbSky1DwxZjxCTQzg7lt2g4kfE5ABxdw20LxFDcKAWwacq6aXCNRpJL7ov6kGx
uIc6RbUnN9JdmXKtwW8lcLGWvDyF38uAvRAduIjfPsqcVaKl6IURLabDWPILqita0he5MzhBXXuV4ERpuxotP0nXDUqMv/gE3dQg
f4ryOKgdp2sDrMTb3AeBBmMpcFMn769ii4l+8lwyutOhGZOc3j1k5FNxUEOU6DBrepH74TCk2E24ekbsz+5PyrHjcjnfvTff3QqN
0J/LhCn7++fgux3bGXrhIHd2sKyWm0/4k3Yrp6ysW3yrgJPjbFMu2WqRSy/9eJnW4zgJGWt5SLnlsO4PzYjYc+eeufynrQ6WzLjp
1vadnQLWm95R8fLT9kXW8qXSZO0OzVD0MdY4uOop8phJOFjLH/ietZ4JLb+ltltDfOVD+uHo86fClsj9UyvOCfQ7gNDOoRH6CkYu
2av+NZR+K+KfYB+iLjRJxa+hCC0eisHPmdbEjm2aS/j9I/4i7g6DO0Nkt3ZJLjkY5Tpx7G8M8fuP/SETZTj/4i26DAxtvsnp8vvC
5rBnARkCuiuc+Ckpzh8JQYOSSQteP8kz1uAVJZMdPK9kcoKfKhkpeIQy8mfPhg6cVOxT9O8fYFqKcanP77XlK3AbZqluwxoK0ZyX
j9rlfUrMWYvRueQUC5kVwUXKnE2lG1h8ZQSXf00EEdceMb6JGHpxe9B9cmQ830xPIQUkS+xyB6EVOIHIRfIysgBWqPt6TpPqczSG
Muz4yg6eGxiNjRMnYhxGxV98xuUOi0+75EHF9B6AO+X+1OWfdpIbR/hvZHxhHLO4kSxEoJzsHZESePSKByetwdYTRHUNbBos3r+h
4JTbJArln9bzX6+QqsXmoztw1nRQDUhZeeQZPg5Hp4xd3sdvylKD80+Qj07zTNbN0byXbZHU0Ewax5aaLw/P9896l4ICMIZ0yYTu
WS65h/qa9MrVvEB2ERP4kVMOyvzWvVObAIdvodHpnmmXe5zyl/n+rLen9svdkv5Lpz9rc+beC7ifSU76AI4cwrj7Pev5L0k6m3s8
dJ/b48LNBLTxgz0O2751T+bL12hFI/cMRTpE743wfj+U9BhPsf2IzmW71IjY4+I29ZzYTkcUcvIjFFIVCkC4/g3CdqFb20cIGsLx
a4fJvpyvD+bbPmPNOfynKQEflwuMEo6naAt47qEZwIRK8hFJvoF52Do4TBEgvR02/YxTxs8Ugi75CC0OhZppxTD/l1zcr+j7hDbK
5eCvPlHW0hR7kR/a/AlHRXTeleRejqcntH6Y3BvAX2iPEi7tvp9+Q8ED8C73Ze6ruz9F4I8LFwRrGXeruJTRryggZnCRdnNJS7K4
SKa5jFntmO20YKnCn+KlLVAKTupLTtVsKnvBNPyyXWx7az4CRdvbTF2suR8GPL/5CzsGnMYPk1YSiQzWxIMyfJxyiI9ngC6SQKxQ
i8wG935MVCKt4eC7H5NUbrbsIPkhOfMaaIEIjPBLYLSAB+kB7cJ4iuWOef7Ce3SE1M7dn383kQ4ptUjkFP3WpOj6Thp/KvlMe0wa
U7SsFP3wz0mgeAFd1SDY+CBdBpN5fBCuAewfe+4sqWAHTnFbmtR9lU3qJC1fPp0vD4KHDK4OcP4BmuMuHNOtLn+1sWqbw1eJPVA0
BIgch3zGMfVDGhAFPDdkQ4j7+eLksO17HM3Hubyz7YHxH0g+LI0/67d2xOT1X0qI9LpwqvFnbcGWSVXiExSK3KuKNWvarIQHIdo5
TeHGzx2wy1u6uf/cwX8ZEZGZfHe609thdLE3Ljj1B3HwLDZedtkGGs8rFxxW3MOWFh4kXA/CdSs5gvHvUn97of7agvtanSP04czg
pruMfjbxCfHS7MG24duJ34c59d1O/EhMf4TuaviOtZFKbz5DoV0+b2voYhAT5u3QkzXdv2qG7W2+9p61kjwIgciXz0PeQoX8fhmj
CRXQ0RTzrEGsPCSBXoEL+IppWUyygoCL1DmX/HWw8SN+Pgg+zNPzwfs/Urdf8G7kcKDj3b27lkUZ0DicF37rIgBaWxPxm3phh4Lh
46MK7u6jCu69SB2ZPXZ5O8d64R8ivwmN/Ap07Bl7xp6xZ+z5/+0Jh9evVz9h+ii1V2aH+XN5vfrfibNj/8velLOj7cLwPOlt24SP
fln/+ITLsw8eoKdvtvY/yQb1/xKNcR8Fb3i9Rv+9x1oe0d+d8L2d6v9v/+yDcHgX0lld4TD9D7MLqREIf9YdDlOM9vf4N4NSpP98
OBwm12boSDh8GOkUGLE+6nc8HCbiNTgN0u8FkxDm24G0FGfOK+SW9YbDaWBs6EI4XIM0CRePG5BOw69FupBuRtpH7UhNYHgzrp8t
SPuuhcMeo8IjH+MPn9LpVwv6u5PuMG3TK/+PT7+06ToEetTBLMwxpz7BJq4ybdDNvsv24EwL//dngreT7cY4hah1oPpSmmDUb4uq
n0V+BT6rMQ930cTmmoUthlxzqj8h15y22egwW1sSRXOGd5zhygSzVTSnoQ19cs0mcaL6ngCKkRR3K/OjM2w2Cy0G0ZzqTUi4V28W
RHRs79C50HSC/h/0QzgFKp2tRGdLgsOc5ic6mxPt5oyWcXnmbO8ddvMGfcK39RPM2aAtmq258XRpPNOAJw3rlMY9e7PwjNnE/xfX
jnor6l/U3tVA/KFuO/zogwaNtkS05xHt3AhtO9Gea269IyHLcFva9okqvp3Al4LT4t8lavgckbFwfHMJn6jiS0xw3h6fpOEbBL6K
0+FwXgTfvFh8YhS+DYkJrxlviy93ovq/83RvVHEuHL5EEzDHLGymJWlJwPp5jYZ3J5hT83j/edRfovVHfwsud/7nbWRAjMjAXPOb
aS5zqzVhMpaGaEfLA8dF878LuF4OhsPa/+nS+I6hrgl1/P/s59D4nogdH5//OTQ+F639+4kYn/32a0/ReCv2UOGlcJj/f/4TZsFr
MDjasf7UZkfb62hbrsjFEkPZBA5JbUvQ1oe2Jq1tpdJGPK5B25LL4TD/X/05t1lTe2QNFhKPN28vnw5tTQ8AXz1+FsbfCTDnNvI+
sqYLzDv0CQ8njC7vY8/YM/aMPWPP2DP2jD3/1R/tfTfa+220d8vcUtOkuBd3ae+kSfmukn5LF/senbt1se/HuUsX+z6dKXHt14bD
dfykqb40R3snjTVx5D049GQkxL4XarbKqOZzpeq099YpT7Bs5L1t9ByLOl/pot5x85dquuOO2PrBcbF87lTT8XH0ENvl/L8+TjtH
K2VtHq+o5WVq+3W1nPD/aL2199XFPxnq+uaoaYGaLlHTejXdoKbb1HSHmr4pxL4PaW5e3nfTrEVLG2s9jWmZM/FKqIyHH23kxRnr
ZmSlZ2SlZ05VG3S69BXLVngaPOVLdem1dZ7K9OdrG9PrG+rqKxs8L0ZV8RdcPVxdoeOlZeUrlunSK16sXfHiciX1NCgt2luxogtl
aGuorCmnjmquvsajS6+urcY3sunP16mZFZVuXbqncjWKeEVXNXrXVZR7ynXplcvw9qzy5ZVlyyoaRkoKjrLyhobyFxUILQ9S5cur
gQyoFWoKnqUrVujS3XXLl1fWev4vretEVXY1eR/tvX+6uP2nPffGwY/2vkFd3Pv/tCcTH1wu12nw2n7W0pw4uHj631PHYIjb71o6
qB/RD/ooeG0f5ql7yhCnP7R0tl73R+/Li37mqXtXg9f2q5Y+GMe/IS4tVnWBVtb0gZaq2+KP+Nee51Xchjj9o6U7R5k/bfw/UNty
4/SZlh6Lgv/L28D/KOpdiLd7D+fdf2L9V8bBpwmx6Y5R3gOppS/FwbcKsanwJ+BfiYPvEmLTbX8C/r/HwS9Jjk3ftt4eXnt+Ggev
2UctnfQn5u/nUfHS273PtEn3zfT/MQ5+tPd3jkb/nTj4DDE2nWL8Zv3xvvo+zYQ4f0B7v6dpFP2jpfvxYdF2UbNT8/88+I/UuU+I
s3Pa+1pb9bH+RdxraHXN6vg1eO19fp0Lvll/aumpOHjN/wguiN3/o8GH4uA1OyoVfPP4teeyWqfBF6jwBaPAx+u/r9S6jLh6Df7h
UeCj09v5NGsLYv3J0ej/b+5krXw=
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
        if lib.cp77_version() != 3:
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

class SmallParts:
    """Chain links, beads, buttons, cords and other parts that are not fabric.

    Fabric may bend at every vertex. These parts have to keep their shape, and a chain has to
    move as one piece, or its links fall apart.
    """
    LINK, CORD, NEAR = 0.05, 0.05, 0.02  # metres: longest link, girth of a cord, reach
    SOLID = 0.45  # longest solid ornament, such as a bone, a horn or a thick choker

    def __init__(self, co, tris):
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
        edge, uses = np.unique(np.sort(np.concatenate(
            [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0, return_counts=True)
        open_part = np.zeros(len(names), bool)
        open_part[self.part[edge[uses == 1, 0]]] = True
        self.rigid = (long < self.LINK) & ~open_part | (long < 0.02)
        cord = ~self.rigid & ~open_part & (area < self.CORD * long)
        # Closed, not wrapped around the body: a carved piece, not fabric. It may bend a little
        # with the body, but must not stretch where the body changes shape under it.
        solid = ~self.rigid & ~open_part & (long < self.SOLID) & (area < 0.2 * long)
        self.solid = int(solid.sum())
        self.mine = np.flatnonzero((self.rigid | cord | solid)[self.part])
        if not len(self.mine):
            return
        # Everything is averaged over cells of a few millimetres, across the gaps between links.
        cell = np.round(self.start[self.mine] / 0.004).astype(np.int64)
        _, self.cell = np.unique(cell, axis=0, return_inverse=True)
        self.cell = self.cell.reshape(-1)
        self.count = np.bincount(self.cell)
        centre = self.mean(self.start[self.mine])
        tree = KDTree(len(centre))
        for number, place in enumerate(centre):
            tree.insert(Vector(place), number)
        tree.balance()
        pairs = [(number, other, 1 - (away / self.NEAR) ** 2) for number, place in enumerate(centre)
                 for _co, other, away in tree.find_range(Vector(place), self.NEAR * 0.999)]
        self.a, self.b = (np.array([p[k] for p in pairs]) for k in (0, 1))
        self.share = np.array([p[2] for p in pairs]) ** 2
        self.reach = []  # the cells around every vertex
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
        total = np.bincount(self.a, self.share, minlength=len(cells))[:, None]
        for _ in range(rounds):
            cells = np.stack([np.bincount(self.a, self.share * cells[self.b, k], minlength=len(cells))
                              for k in range(cells.shape[1])], axis=1) / total
        return (cells[self.reach[0]] * self.reach[1][..., None]).sum(1)

    def links(self):
        """The vertices of every rigid part."""
        here = self.mine[self.rigid[self.part[self.mine]]]
        order = here[np.argsort(self.part[here], kind="stable")]
        return np.split(order, np.flatnonzero(np.diff(self.part[order])) + 1) if len(order) else []

    def stiff(self, place):
        """Put the links back in shape: each one is only moved and turned."""
        for link in self.links():
            old, new = self.start[link], place[link]
            middle, now = old.mean(0), new.mean(0)
            u, size, v = np.linalg.svd((old - middle).T @ (new - now))
            turn = np.eye(3)
            if size[1] > 1e-12:
                flip = np.diag([1, 1, np.sign(np.linalg.det(u @ v))])
                turn = u @ flip @ v
            place[link] = (old - middle) @ turn + now
        return place

    def keep(self, moved, body=None, gap=0.0):
        """Correct a change of shape. body: lift the parts that ended up below gap."""
        if not len(self.mine):
            return moved
        place = moved[self.first].copy()
        place[self.mine] = self.start[self.mine] + self.spread((place - self.start)[self.mine])
        place = self.stiff(place)
        for _ in range(3 if body else 0):
            away, _hit, outward = body.signed(place[self.mine])
            short = np.clip(gap - away, 0, 0.02)
            if short.max() < 2e-4:
                break
            need = np.zeros(len(self.count))
            np.maximum.at(need, self.cell, short)
            wide = np.zeros_like(need)
            np.maximum.at(wide, self.a, need[self.b] * np.minimum(1, 1.6 * self.share))
            lift = self.spread(outward * wide[self.cell][:, None], 3)
            place[self.mine] += lift
            place = self.stiff(place)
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


@phase("weights and support")
def add_garment_support(objects, body_collection, offset, presses):
    """Create the GarmentSupport shape key and its colour attributes.

    The shape key is the garment while other clothing is worn over it. It stays outside the
    skin, and also outside the skin that is squeezed itself, because bodies like Angel shrink
    at the chest. 'presses': AUTO (not under see-through fabric), ON or OFF.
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
    moved = smooth(hit + inward + normal * lift[:, None] - start, edges, 3)
    final = start + moved
    # Closer than this, skin shows through between the vertices and when V moves.
    keep = np.minimum(np.maximum(body.signed(start)[0], offset), max(offset, 0.0015))
    for _ in range(3):
        for skin, gap in ((squeezed, offset), (body, keep)):
            away, _hit, normal = skin.signed(final)
            final = final + normal * np.maximum(gap - away, 0)[:, None]
    final = cover_tips(final[inverse], tris, body, 0.0005)
    final = SmallParts(co, tris).keep(final, body, offset)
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
        add_garment_support(objects, target_collection,
                            settings["support_offset"], presses_of(collection, settings))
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
    try:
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

    function writeItem(oFile, oNode, sBase, nOwner, sEnd) {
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
        oFile.writeLine("\"base\":" + sBase + ",\"dforce\":" + hasDForce(oObject) + ",");
        writeVertices(oFile, oGeom);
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

        // ---- base resolution first: every update after this is much faster, and it is put back afterwards
        for (i = 0; i <= aItems.length; i++) {
            oObject = meshOf(i < aItems.length ? aItems[i] : oFigure);
            try {
                setFor(oObject ? oObject.getCurrentShape().getLODControl() : null, 0);
            } catch (oError) {}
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
            writeItem(oFile, aItems[i], aBase[i], nOwner, i < aItems.length - 1 ? "," : "");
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

    // ---- the window
    function toolkit() {
        var i, oFound, oFigure, oWorn, aRows = [], aLoose, sNew, oChoice = {send: false};
        var wDlg, wBox, lBox, wList, oRow, oLine, wMode, wShape, wNews, wUpdate, oMorph;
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
        wList.addColumn("Vertices");
        wList.addColumn("Notes");
        wList.allColumnsShowFocus = true;
        try {
            wList.setSorting(-1);
        } catch (ignore) {}
        wList.setColumnWidth(0, 230);
        wList.setColumnWidth(1, 70);
        wList.setColumnWidth(2, 300);
        wList.minHeight = 220;
        oWorn = wornItems(oFigure);
        for (i = oWorn.all.length - 1; i >= 0; i--) { // each new row goes on top
            oRow = new DzCheckListItem(wList, DzCheckListItem.CheckBox, i);
            oRow.setText(0, oWorn.all[i].getLabel());
            oRow.setText(1, String(meshOf(oWorn.all[i]).getCurrentShape().getGeometry().getNumVertices()));
            oRow.setText(2, notesOf(oWorn.all[i]));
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
        oLine = row(wBox);
        wMode = new DzComboBox(oLine.widget);
        wMode.addItem("Open in Blender to tweak");
        wMode.addItem("Export the mod right away");
        wMode.currentItem = oSettings.getIntValue("mode", bTweak ? 0 : 1);
        oLine.layout.addWidget(wMode);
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
    folder = Path(bpy.utils.user_resource("CONFIG", path="cp77_bridge", create=True))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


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
    return config


def write_config(config):
    path = config_folder() / "config.json"
    fresh = path.with_suffix(".new")
    fresh.write_text(json.dumps(config, indent=1), encoding="utf-8")
    STATUS["bodies"], STATUS["last"] = list(config["bodies"]), config.get("last")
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
    bpy.data.libraries.write(str(path), {collection}, compress=True)
    return {"file": str(path), "collection": collection.name}


def body_profile(config, name):
    profile = config.get("bodies", {}).get(name)
    if not profile:
        raise ValueError(f"Body '{name}' is not prepared yet. Open Setup in the CP77 DAZ tab first.")
    return profile


def load_body(entry):
    stamp = f"{entry['file']}|{Path(entry['file']).stat().st_mtime}"
    for collection in bpy.context.scene.collection.children:
        if collection.get("cp77_body") == stamp and body_meshes(collection):
            return collection
    with bpy.data.libraries.load(entry["file"], link=False) as (source, target):
        target.collections = [n for n in source.collections if n == entry["collection"]]
    if not target.collections or not target.collections[0]:
        raise ValueError("The saved body is damaged. Create the morph in Setup again.")
    collection = target.collections[0]
    collection["cp77_body"] = stamp
    bpy.context.scene.collection.children.link(collection)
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
    if method == "DIRECT":
        mesh["cp77_fit"] = "kept exactly as it was in DAZ Studio"
    elif item.get("dforce"):
        mesh["cp77_fit"] = "shape of the dForce simulation in DAZ Studio, kept as it is"
        mesh["cp77_dforce"] = True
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
        co = SmallParts(origin, every).keep(co)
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
    a = [w for w in FANCY_COLORS.get(families[0], ["Signature"]) if " " not in w]
    b = [w for w in FANCY_COLORS.get(families[1], ["Signature"]) if " " not in w]
    for k in range(len(a) * len(b)):
        pick = f"{a[(seed + k) % len(a)]} & {b[(seed // 7 + k // len(a)) % len(b)]}"
        if free(pick):
            return pick
    return f"{a[0]} & {b[0]} {len(used)}"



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


XBM_AT_ONCE = 2  # WolvenKit runs at the same time; more would slow Blender down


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
              atlas=None):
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
                                              "store_name", "store_icon")},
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


def save_store(name, icon):
    """Remember a store, so other mods can use it. Returns its entry."""
    config = read_config()
    entry = find_store(config, name)
    if not entry:
        entry = {"name": " ".join(name.split())}
        config["stores"] = [*saved_stores(config), entry]
    entry["icon"] = icon
    write_config(config)
    return entry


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
    return {"name": name, "icon": icon, "words": words,
            "folder": project["tag"] or "atelier_stores"}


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


def make_store(project, config, state):
    """A shop with all garments of the mod for Virtual Atelier. Returns report lines."""
    saved, store = config["settings"], store_info(project, config)
    items = store_items(project, state)
    wanted = saved.get("atelier", DEFAULTS["atelier"]) and items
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
    if saved.get("store_name", "").strip():
        save_store(saved["store_name"], store["icon"])
    script, listed, raw, folder = store_places(project, store)
    atlas = folder / "store_icon.inkatlas"
    project["written"], lines = [], []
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
    for path, text in ((script, made), (listed, tweaks)):
        if may_write(project, path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            project["written"].append(path)
        else:
            lines.append(f"  kept your own changes in {path.name}")
    mark_made(project, project["written"])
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
    mesh, dynamic = meshes[0], len(meshes) > 1
    if dynamic:
        spare = folder / f"{item}_base_body.mesh"
        if not any(m.name == spare.name for m in meshes):
            shutil.copy2(meshes[0], spare)
            project["written"].append(spare)
        mesh = "*" + game_path(project, folder / f"{item}_{{body}}.mesh")
    else:
        mesh = game_path(project, mesh)

    sources = game_files(project, (ROOT_ENTITY, APP_FILE, MESH_ENTITY))
    with tempfile.TemporaryDirectory(prefix="cp77_item_") as work:
        work = Path(work)
        data = item_data(*serialized(project["cli"], sources),
                         paths, key_name, looks, prefix, mesh, dynamic, shown, tags,
                         atlas_chunk(project, folder, f"{item}_icon", [l["appearance"] for l in looks],
                                     ICON))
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
def open_item(item, fix, body, key, options, shapes=None, quick=False):
    """Garment sent by DAZ -> Cyberpunk collection, ready to tweak."""
    turn = facing_turn(cyberpunk_joints(body))
    skin, tris = body_geometry(body)
    obj = build_item(item, fix, Surface(skin @ turn.T, tris), shapes,
                     options["shape"] if options["auto_fit"] else "DIRECT")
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
        add_garment_support(objects, body, options["support_offset"],
                            presses_of(garment, options))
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
        export_garment(bpy.context, collection, path)
        if project:
            project["written"].append(path)
        lines.append(f"  {path.name}")
        if collection is not garment:
            collection.hide_viewport = True
        if project:
            if project["cli"]:
                spare = [b["template"] for b in config["bodies"].values()]  # same skeleton
                container = next((t for t in (template, *spare) if t and Path(t).is_file()), "")
                if not container and project["game"] and not garment.get("cp77_drape"):
                    container = game_files(project, (BODY_MESH,))[0]
                box = "" if garment.get("cp77_drape") else container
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
        if garment.get("cp77_drape"):  # other skeleton, so the body template does not fit
            lines.append("  uses a cloth rig: import it into a copy of that rig's .mesh")
            continue
        result = import_mesh(config, template, path)
        if result:
            lines.append(result)
    if project and garment.get("cp77_drape"):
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
        "press": garment.cp77_press, "code": profile["code"], "materials": looks[0]["chunks"],
        "suffixes": [look["suffix"] for look in looks],
        "colors": [{"label": look["color"].label, "origin": look["color"].origin,
                    "also": look["color"].also,
                    "chunks": look["chunks"]} for look in looks],
        "textures": {m["name"]: {c: p.name for c, p in m["files"].items()} for m in materials},
        "thin": thin_style(garment), "feet": garment.cp77_feet, "angle": garment.cp77_heel,
        "drape": bool(garment.get("cp77_drape")), "neck": garment.get("cp77_neck", 0)}
    return lines


CLI_AT_ONCE = threading.BoundedSemaphore(2)  # garments in WolvenKit at the same time


def start_cli_work(project, garment, body, config, name, title, slot, tags, profile, materials, looks, todo):
    """Run the .mesh imports and the item files of one garment on a thread. Only plain data goes in:
    the thread never touches Blender."""
    part = dict(project)  # its own lists: project["written"] belongs to the next garment soon
    part["meshes"] = []
    work = {"lines": [], "error": None, "retry": False}

    def run():
        with CLI_AT_ONCE:
            try:
                for path, box in todo:
                    try:
                        work["lines"] += project_mesh(part, name, path, box, materials, looks)
                    except ValueError:
                        if garment_drape or not has_upper_neck:
                            raise
                        work["retry"] = True  # needs Blender: done again on the main thread
                        return
                if part["items"]:
                    work["lines"] += make_item(part, name, title, slot, part["meshes"], looks, tags)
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


def open_job(job):
    """Open a DAZ job for tweaking. Returns (garments, body, report, failures)."""
    config = read_config()
    data = json.loads((Path(job) / "scene.json").read_text(encoding="utf-8"))
    morph = decode(data["morph"])
    key = next((k for k, b in config["bodies"].items()
                if b.get("morph", f"CP77_{k}") == morph), morph)
    profile = body_profile(config, key)
    options = options_of(config)
    for old in bpy.data.collections:
        if old.get("cp77_auto") or old.get("cp77_body"):
            old.hide_viewport = True  # hidden, not deleted
    if options["auto_fit"]:
        fix, note, shapes = shape_correction(data["figure"], profile["genesis"], options["shape"],
                                             profile.get("roots", ()))
    else:
        fix, shapes = (lambda co: co), None
        note = "Auto fit is off: clothing keeps its shape from DAZ Studio."
    lines, garments, failed = [note] if note else [], [], 0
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
        if 0 < waiting < 600:
            PHASE_TIME["Blender start"] = waiting
            before = daz + waiting
    except (OSError, TypeError, ValueError):
        pass
    for number, item in enumerate(items, 1):
        label = decode(item["label"])
        print(f"[CP77] {number}/{len(items)} {label} ...", flush=True)
        lines.append(label)
        begun = time.monotonic()
        if item["label"] in joined:
            lines.append(f"  with its loose parts: {', '.join(joined[item['label']])}")
        try:
            garment, notes = open_item(item, fix, body, key, options, shapes)
            garment["cp77_job"], garment["cp77_job_item"] = str(job), item["label"]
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
LIVE_KEYS = ("auto_fit", "push", "hug", "gap", "hollows", "shape", "split", "budget", "weights",
             "weight_smooth", "repair")
LIVE = {"busy": False}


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
    data = json.loads((job / "scene.json").read_text(encoding="utf-8"))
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
    body = settings.body or body_of(profile)
    new, _lines = open_item(item, fix, body, key, options, shapes, quick=True)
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
        project["async_xbm"] = project["async_cli"] = bool(project["cli"])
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
    name = with_prefix(saved, saved["mod_name"].strip())
    store = saved.get("atelier", DEFAULTS["atelier"]) and state.get("stores")
    rows, codes, bodies = [], [], set()
    for item, info in state.get("items", {}).items():
        uid, yaml, _xl = item_id(project, item)
        if not yaml.is_file():
            continue
        colors = [c["label"] for c in info.get("colors", ()) if c["label"] != "Original"]
        slot = SLOTS[info["slot"]][0] if info.get("slot") in SLOTS else ""
        rows.append(f"[*][b]{info.get('title', item)}[/b]" + (f" ({slot})" if slot else "")
                    + (f": {', '.join(colors)}" if len(colors) > 1 else ""))
        codes += [f'Game.AddToInventory("Items.{uid}{f"_{s}" if s else ""}")'
                  for s in info.get("suffixes", [""])]
        bodies.add(info.get("code", ""))
    body = ", ".join(sorted(b["label"] for b in config["bodies"].values() if b["code"] in bodies))
    needs = [*NEEDS, *([("redscript", 1511)] if store else [])]
    extra = [("Equipment-EX", 6945, "to use all clothing slots"),
             *([("Virtual Atelier", 2987, "for the store")] if store else []),
             ("Cyber Engine Tweaks", 107, "for the console commands")]
    break_ = "\n"
    text = f"""[size=5][b]{name}[/b][/size]

Clothing for female V{f", made for the {body} body" if body else ""}.

[size=4][b]Items[/b][/size]
[list]
{break_.join(rows)}
[/list]

[size=4][b]Requirements[/b][/size]
[list]
{break_.join(f"[*][url={NEXUS}{number}]{title}[/url]" for title, number in needs)}
[/list]
Optional:
[list]
{break_.join(f"[*][url={NEXUS}{number}]{title}[/url], {why}" for title, number, why in extra)}
[/list]

[size=4][b]Installation[/b][/size]
Install with a mod manager, or extract the ZIP into the Cyberpunk 2077 folder.

[size=4][b]How to get the items[/b][/size]
{"Buy them in the Virtual Atelier store, or use the Cyber Engine Tweaks console:" if store else "Use the Cyber Engine Tweaks console:"}
[code]{break_.join(codes)}[/code]

[size=4][b]Uninstall[/b][/size]
Delete these files from the Cyberpunk 2077 folder:
[code]{break_.join(path.relative_to(packed).as_posix() for path in files)}[/code]

[size=4][b]Credits[/b][/size]
{saved.get("author", "").strip() or "-"}
"""
    (folder / "nexus_description.txt").write_text(text, encoding="utf-8")
    project_file = next(root.glob("*.cpmodproj"), None)
    if project_file:
        old = project_file.read_text(encoding="utf-8-sig")
        project_file.write_text(re.sub(
            "<Version>.*?</Version>", lambda _m: f"<Version>{escape(version)}</Version>", old, count=1),
            encoding="utf-8")
    return target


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
    keep_copy()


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
    for key in ("appearance", "store_icon"):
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
    for name, allowed in (("press", ("AUTO", "ON", "OFF")), ("feet", ("AUTO", *FEET))):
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
STATUS = {"bodies": None, "last": None}  # prepared bodies, so drawing does not have to read a file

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
        chosen = paths = chosen or [Path(self.filepath)]
        if not all(p.is_file() for p in paths):
            raise ValueError("File not found.")
        paths = [mesh_to_glb(p, context.scene.cp77_bridge) if p.suffix.lower() == ".mesh" else p for p in paths]
        paths = list(dict.fromkeys(paths))  # a .mesh and its .glb count once
        before = set(bpy.data.objects)
        folders = set(bpy.data.collections)
        source = {}
        # Materials are not needed; with them on, the IO Suite warns about missing textures.
        suite = getattr(context.scene, "cp77_panel_props", None)
        materials = getattr(suite, "with_materials", None)
        if materials:
            suite.with_materials = False
        try:
            for path in paths:
                known = set(bpy.data.objects)
                if hasattr(bpy.types, "IO_SCENE_GLTF_OT_cp77"):
                    bpy.ops.io_scene_gltf.cp77(filepath=str(path))
                else:
                    bpy.ops.import_scene.gltf(filepath=str(path))
                source.update({o: path for o in bpy.data.objects if o not in known})
        finally:
            if materials:
                suite.with_materials = True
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

    action: EnumProperty(items=[(k, k, "") for k in ("SAVE", "USE", "REMOVE")],
                         options={"HIDDEN", "SKIP_SAVE"})
    name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def description(cls, _context, properties):
        return {"SAVE": "Save this store with its icon, to choose it in other mods",
                "USE": "Put the garments of this mod in this store",
                "REMOVE": "Remove this store from the list. Mods that use it do not change",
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
        else:
            entry = find_store(read_config(), self.name) or {"name": ""}
            settings.store_name, settings.store_icon = entry["name"], entry.get("icon", "")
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

        for store in sorted(saved_stores(config), key=lambda e: e["name"].casefold()):
            entry(store["name"], "HOME", "USE", store["name"])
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
        if count > 1:
            side = row.row()
            side.alignment = "RIGHT"
            side.enabled = False
            side.label(text=str(count))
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
    row.scale_y = 1.6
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


def draw_top(layout, s, context):
    if not s.loaded:  # drawing may not change settings, so do it right after
        bpy.app.timers.register(on_load)
    row = layout.row()
    row.label(text="CP77 DAZ Bridge", **(
        {"icon_value": PICTURES["logo"]} if PICTURES.get("logo") else {"icon": "MATCLOTH"}))
    version = row.row()
    version.alignment, version.enabled = "RIGHT", False
    version.label(text=version_text(bl_info["version"]))
    draw_update(layout)
    row = layout.row(align=True)
    row.scale_y = 1.3
    for key, label, _description in TABS:
        if key == "SETUP":
            row.prop_enum(s, "tab", key, text="", icon="PREFERENCES")
        else:
            row.prop_enum(s, "tab", key, text=label, icon=TAB_ICONS[key])
    if s.tab in {"CLOTHES", "MOD"}:  # the part that is always open
        layout.separator(factor=0.5)
        (draw_clothes if s.tab == "CLOTHES" else draw_mod)(layout, s, context)
    elif s.tab == "FIT" and not s.garment:
        hint(layout, "Open clothing first.")


def draw_clothes(layout, s, _context):
    if STATUS["bodies"] == []:
        hint(layout, "First turn V's body into", "a slider for DAZ Studio.")
        button = big_button(layout, "wm.context_set_enum", text="Set up V's body", icon="FORWARD")
        button.data_path, button.value = "scene.cp77_bridge.tab", "SETUP"
        return
    garments = [c for c in bpy.data.collections if is_garment(c)]
    big_button(layout, "cp77bridge.open_job", highlight=not garments, icon="IMPORT")
    row = layout.row(align=True)
    row.prop(s, "auto_fit")
    row.prop(s, "push", text="Out of skin")
    row = layout.row(align=True)
    row.prop(s, "live", icon="PLAY" if not s.live else "PAUSE")
    row = layout.row(align=True)
    row.operator("cp77bridge.open_project", icon="FILE_FOLDER")
    if not garments and (config_folder() / "autosave.blend").is_file():
        row.operator("cp77bridge.open_project", text="Recover", icon="RECOVER_LAST").recover = True
    if garments:
        layout.template_list("CP77_UL_bridge_garments", "", bpy.data, "collections",
                             s, "garment_index", rows=min(max(len(garments), 2), 6))
        row = layout.row(align=True)
        body = meshes_of("BODY", "")
        eye = row.operator("cp77bridge.visible", text="Body", icon="HIDE_ON" if is_hidden(body) else "HIDE_OFF")
        eye.kind = "BODY"
        row.operator("cp77bridge.visible", text="Solo", icon="SOLO_ON").kind = "SOLO"
        row.operator("cp77bridge.visible", text="Show all", icon="HIDE_OFF").kind = "ALL"
        if any(len(getattr(g, "cp77_colors", ())) > 1 for g in garments):
            row = layout.row(align=True)
            row.operator("cp77bridge.color_set", text="", icon="TRIA_LEFT").step = -1
            row.prop(s, "color_set", text="")
            row.operator("cp77bridge.color_set", text="", icon="TRIA_RIGHT").step = 1
    else:
        hint(layout, "Dress Genesis in DAZ Studio,", "then run Scripts > CP77 > Send.")


def draw_details(layout, s, _context):
    garment = s.garment
    if s.item_files:
        row = layout.row(align=True)
        row.prop(garment, "cp77_title")
        fields(layout, garment, "cp77_outfit_slot")
    else:
        fields(layout, garment, "cp77_file")
    layout.prop(garment, "cp77_thin")
    if garment.cp77_thin:
        layout.row().prop(garment, "cp77_thin_mode", expand=True)
    if garment.cp77_outfit_slot == "Feet":
        fields(layout, garment, "cp77_feet", "cp77_heel")
    meshes = body_meshes(garment)
    if len(meshes) > 1:
        column = layout.column(align=True)
        for obj in meshes:
            row = column.row(align=True)
            eye = row.operator("cp77bridge.visible", text="",
                               icon="HIDE_ON" if is_hidden([obj]) else "HIDE_OFF", emboss=False)
            eye.kind, eye.name = "OBJECT", obj.name
            row.label(text=obj.name)
            side = row.row()
            side.alignment, side.enabled = "RIGHT", False
            side.label(text=f"{len(obj.data.vertices):,}")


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
        hint(layout, "No matching colour on the other parts of the set", icon="UNLINKED")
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
    fields(layout, garment, *(["cp77_press"] if s.support else []))
    layout.operator("cp77bridge.split", icon="MOD_EXPLODE")


def draw_motion(layout, s, _context):
    layout.prop(s, "pose")
    row = layout.row(align=True)
    row.scale_y = 1.3
    row.operator("cp77bridge.pose", text="Test").repair = False
    row.operator("cp77bridge.pose", text="Test and fix", depress=True).repair = True
    row = layout.row(align=True)
    row.operator("cp77bridge.tighten", icon="FULLSCREEN_EXIT")
    row.operator("cp77bridge.loosen", icon="FULLSCREEN_ENTER")
    row.prop(s, "loosen_by", text="")
    layout.operator("cp77bridge.hollows", icon="MOD_SMOOTH")


def draw_weights(layout, s, _context):
    layout.operator("cp77bridge.paint", icon="WPAINT_HLT")
    fields(layout, s, "weights", "weight_smooth", "only_selected")
    column = layout.column(align=True)
    column.operator("cp77bridge.weights", text="Transfer from body")
    row = column.row(align=True)
    row.operator("cp77bridge.smooth_weights")
    row.operator("cp77bridge.tidy_weights")
    row = column.row(align=True)
    row.operator("cp77bridge.mirror_weights", text="Left to right").from_left = True
    row.operator("cp77bridge.mirror_weights", text="Right to left").from_left = False


def draw_cloth(layout, s, _context):
    layout.operator("cp77bridge.import_base", icon="IMPORT")
    layout.prop(s, "base")
    layout.operator("cp77bridge.drape", icon="MOD_CLOTH")


def draw_conversion(layout, s, _context):
    hint(layout, "Used when clothing is opened.")
    fields(layout, s, "body", "auto_fit", "shape", "budget", "split", "push", "hug", "gap", "hollows", "repair",
           "loosen")
    layout.operator("cp77bridge.reset", icon="LOOP_BACK")


def draw_mod(layout, s, _context):
    layout.use_property_split = True
    garments = any(is_garment(c) for c in bpy.data.collections)
    fields(layout, s, "mod_name")
    row = layout.row(align=True)
    row.prop(s, "line_name")
    row.operator("cp77bridge.name_ideas", text="Ideas", icon="FONTPREVIEW")
    fields(layout, s, "author")
    if not wolvenkit_cli(s.cli)[0]:
        box = layout.box()
        box.label(text="WolvenKit.CLI is needed", icon="ERROR")
        box.prop(s, "cli", text="")
    column = layout.column(align=True)
    big_button(column, "cp77bridge.build", text="Export and install", highlight=garments,
               icon="PLAY").install = True
    column.operator("cp77bridge.build", icon="PACKAGE").install = False
    if STATUS["last"]:
        done = STATUS["last"][1] == ""
        hint(layout, *filter(None, STATUS["last"]), icon="CHECKMARK" if done else "ERROR")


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


def draw_check(layout, s, _context):
    problems = mod_problems(s)
    if not any(icon == "ERROR" for icon, _text in problems):
        layout.label(text="Ready to export", icon="CHECKMARK")
    column = layout.column(align=True)
    for icon, text in problems:
        column.label(text=text, icon=icon)


def draw_store(layout, s, _context):
    layout.active = s.atelier
    row = layout.row(align=True)
    row.prop(s, "store_name", text="Name")
    row.menu("CP77_MT_bridge_stores", text="", icon="DOWNARROW_HLT")
    row.operator("cp77bridge.store", text="", icon="ADD").action = "SAVE"
    layout.prop(s, "store_icon")
    layout.operator("cp77bridge.store_only", icon="HOME")


def draw_share(layout, s, _context):
    layout.prop(s, "version")
    row = layout.row(align=True)
    row.operator("cp77bridge.poster", text="Poster")
    row.operator("cp77bridge.release", text="ZIP for Nexus")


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
    if STATUS["bodies"]:
        hint(layout, f"Ready: {', '.join(STATUS['bodies'])}", icon="CHECKMARK")
    fields(layout, s, "figure", *(["figure_file"] if s.figure == "CUSTOM" else []), "label", "code")
    big_button(layout, "cp77bridge.prepare", highlight=not STATUS["bodies"])


def draw_folders(layout, s, _context):
    column = layout.column()
    for name, label in (("library", "DAZ library"), ("game", "Game"), ("cli", "WolvenKit"),
                        ("projects", "Projects"), ("output", "Output")):
        column.prop(s, name, text=label)


def draw_speed(layout, s, _context):
    layout.use_property_split = False
    layout.prop(s, "engine")
    if s.engine and ENGINE["tried"]:
        hint(layout, f"Engine on, {ENGINE['cores']} processor threads" if ENGINE["lib"] else
             "Engine could not load: Blender's own tools are used", icon="CHECKMARK" if ENGINE["lib"] else "INFO")
    layout.prop(s, "hot")
    layout.prop(s, "gpu")
    if s.gpu and GPU["device"]:
        hint(layout, f"Renders on {GPU['name']}" if GPU["device"] == "GPU" else
             "No graphics card found that Cycles can use", icon="CHECKMARK" if GPU["device"] == "GPU" else "INFO")
    log = timing_log()
    column = layout.column(align=True)
    for kind in ("import", "export"):
        summary = timing_summary(kind, log)
        column.label(text=summary[0].upper() + summary[1:] if summary else f"No {kind} timed yet",
                     icon="IMPORT" if kind == "import" else "EXPORT")
    last = next((r for r in reversed(log)), None)
    if last:
        column.separator()
        column.label(text=f"Last {last['kind']}: {duration(last['seconds'])}")
        for name, seconds in list(last.get("phases", {}).items())[:5]:
            row = column.row()
            row.label(text=f"    {name}")
            side = row.row()
            side.alignment = "RIGHT"
            side.label(text=duration(seconds))
        layout.operator("cp77bridge.clear_times", icon="TRASH")


def draw_about(layout, s, _context):
    layout.use_property_split = False
    layout.prop(s, "auto_check")
    layout.operator("cp77bridge.update", icon="FILE_REFRESH")
    draw_credits(layout)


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
    ("SETUP", "body", "V's body", draw_body, {}),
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


CLASSES = [item for name, item in list(globals().items())
           if name.startswith(("CP77_OT_", "CP77_MT_", "CP77_UL_"))]
CLASSES += [make_panel(order, *row) for order, row in enumerate(PANELS)]
CLASSES = [CP77ColorPart, CP77Color, CP77BridgePreferences, CP77BridgeSettings, *CLASSES]


def garment_props():
    """Settings of each garment, stored in its collection."""
    def rename(garment, value):
        if re.search("[A-Za-z0-9]", value):
            garment["cp77_item"] = safe_name(value)

    return {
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
    drop_pictures()
    del bpy.types.Scene.cp77_bridge
    for name in garment_props():
        delattr(bpy.types.Collection, name)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__" and not command_line():
    register()
