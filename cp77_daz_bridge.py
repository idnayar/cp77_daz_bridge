"""CP77 DAZ Bridge: baju DAZ Studio ke Cyberpunk 2077.

Pasang : Edit > Preferences > Add-ons > Install from Disk > pilih file ini.
Panel  : 3D Viewport > tekan N > tab "CP77 DAZ".

1. Morph   : pilih .glb badan V (Angel, vanilla, atau mod lain). Add-on membuat morph
             Genesis dan script "CP77 Kirim <badan>" di DAZ.
2. Buka    : di DAZ, pakaikan baju lalu jalankan script itu. Blender terbuka dengan baju
             yang sudah pas, lengkap dengan weight dari badan V.
3. Tweak   : ubah bentuk, cat weight, coba pose. Untuk kain, ambil weight dari rangka kain.
4. Export  : weight dirapikan, GarmentSupport dan tekstur dibuat, lalu .glb disimpan.

Tidak ada file DAZ asli yang diubah. Untuk menghapus morph, hapus file .dsf-nya.
"""

bl_info = {
    "name": "CP77 DAZ Bridge",
    "version": (3, 4, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar > CP77 DAZ",
    "description": "Jadikan badan Cyberpunk sebagai morph Genesis, lalu bawa bajunya kembali",
    "category": "Import-Export",
}

import ast
import datetime
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote, unquote

import bmesh
import bpy
import numpy as np
from bpy.props import (
    BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty,
)
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

WELD = 1e-5  # meter; vertex kembar di seam UV dianggap satu titik
GS_KEY = "GarmentSupport"
MAX_VERTICES = 65535  # batas per submesh
MAX_BUFFER = 1_400_000  # byte; WolvenKit 9.1.1 bisa salah menulis mesh yang lebih besar
MAX_INFLUENCES = 8  # batas bobot per vertex di WolvenKit
VENDOR = "CP77 Bridge"
SEND = "_Kirim"  # akhiran nama morph tersembunyi yang dipakai script kirim
HOME = Path.home()


# ---------------------------------------------------------------- geometri

def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def vertex_normals(co, tris):
    """Normal per vertex, berbobot luas segitiga."""
    a, b, c = co[tris[:, 0]], co[tris[:, 1]], co[tris[:, 2]]
    face = np.cross(b - a, c - a)
    out = np.zeros_like(co)
    for i in range(3):
        np.add.at(out, tris[:, i], face)
    return unit(out)


def weld(co):
    """Gabungkan vertex yang posisinya sama. Balikan: (indeks wakil, peta balik)."""
    key = np.round(co / WELD).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return first, inverse.reshape(-1)


def unique_edges(tris):
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.sort(e, axis=1)
    e = e[e[:, 0] != e[:, 1]]
    return np.unique(e, axis=0) if len(e) else e


def smooth(values, edges, rounds, strength=0.5):
    """Haluskan data per vertex di sepanjang edge."""
    if not len(edges) or rounds <= 0:
        return values
    n = len(values)
    i = np.concatenate([edges[:, 0], edges[:, 1]])
    j = np.concatenate([edges[:, 1], edges[:, 0]])
    degree = np.bincount(i, minlength=n).astype(float)
    linked = degree > 0
    values = values.copy()
    for _ in range(rounds):
        mean = np.stack(
            [np.bincount(i, values[j, k], minlength=n) for k in range(values.shape[1])],
            axis=1,
        )
        mean[linked] /= degree[linked, None]
        values[linked] += strength * (mean[linked] - values[linked])
    return values


class Surface:
    """Permukaan segitiga dengan pencarian titik terdekat dan jarak bertanda."""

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
        self.tree = BVHTree.FromPolygons(
            [Vector(p) for p in self.co], self.tris.tolist()
        )

    def closest(self, points):
        """Titik terdekat, segitiganya, bobot barycentric, dan normal halus."""
        hit = np.empty((len(points), 3))
        face = np.empty(len(points), dtype=np.int64)
        find = self.tree.find_nearest
        for n, p in enumerate(points):
            location, _normal, index, _distance = find(Vector(p))
            hit[n] = location
            face[n] = index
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
        """Jarak bertanda: positif = di luar badan."""
        hit, _corner, _bary, normal = self.closest(points)
        offset = points - hit
        length = np.linalg.norm(offset, axis=1)
        side = np.where((offset * normal).sum(1) < 0, -1.0, 1.0)
        return length * side, hit, normal


class Samples:
    """Titik uji: semua vertex, tengah setiap sisi, dan tengah setiap segitiga."""

    def __init__(self, count, edges, faces):
        self.count, self.edges, self.faces = count, edges, faces

    def at(self, co):
        return np.concatenate(
            [co, co[self.edges].mean(1), co[self.faces].mean(1)]
        )

    def to_vertices(self, push, size):
        """Untuk tiap vertex, ambil dorongan terbesar dari titik uji di sekitarnya."""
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
        out[vertex[order]] = push[sample[order]]  # yang terbesar ditulis terakhir
        return out


# ------------------------------------------------------- baca mesh Blender

def rest_coordinates(obj):
    """Koordinat asli (Basis), tanpa shape key dan armature."""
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
    """Mesh badan di sebuah koleksi; kalau ada beberapa LOD, pakai LOD 1 saja."""
    # Tanpa vertex group berarti bukan bagian badan, mis. "Icosphere" penanda tulang.
    meshes = [o for o in collection.all_objects
              if o.type == "MESH" and o.data.polygons and o.vertex_groups]
    lods = {o: re.search(r"LOD_(\d+)", o.name, re.I) for o in meshes}
    if any(lods.values()):
        meshes = [o for o in meshes if not lods[o] or lods[o].group(1) == "1"]
    return sorted(meshes, key=lambda o: o.name)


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
        raise ValueError(f"Koleksi '{collection.name}' tidak berisi mesh.")
    return np.concatenate(points), np.concatenate(faces)


# ------------------------------------------------------------ baca file DAZ

def read_dson(path):
    data = Path(path).read_bytes()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return json.loads(data.decode("utf-8-sig"))


def fragment(url):
    return unquote(url.rsplit("#", 1)[-1])


def point(value):
    """Titik DSON: daftar channel {id, value} atau [x, y, z]."""
    if value and isinstance(value[0], dict):
        axes = {c["id"]: c.get("current_value", c.get("value", 0)) for c in value}
        return np.array([axes.get(a, 0.0) for a in "xyz"], dtype=float)
    return np.array(value, dtype=float)


def daz_to_blender(co):
    """DAZ: cm, Y ke atas, menghadap +Z. Blender: m, Z ke atas, menghadap -Y."""
    co = np.asarray(co, dtype=float)
    return np.stack([co[..., 0], -co[..., 2], co[..., 1]], axis=-1) * 0.01


def blender_to_daz(co):
    return np.stack([co[..., 0], co[..., 2], -co[..., 1]], axis=-1) * 100


def standard_names(nodes):
    """ID tulang di file figure -> nama baku (lShldrBend dst.).

    ID di dalam .dsf tidak selalu sama dengan nama yang tampil di DAZ. Dicocokkan lewat
    ID, nama, dan label; sisanya lewat urutan tulang dari tangan dan betis ke atas.
    """
    def plain(text):
        return re.sub(r"[^a-z0-9]", "", str(text or "").lower())

    ids = {node["id"] for node in nodes}
    if "l_upperarm" in ids:  # Genesis 9 memakai nama baku yang sama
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
    """Mesh dasar, sendi, dan weight dari file figure Genesis."""

    def __init__(self, path):
        data = read_dson(path)
        try:
            shape = max(data["geometry_library"], key=lambda g: g["vertices"]["count"])
            nodes = data["node_library"]
        except (KeyError, ValueError):
            raise ValueError(f"{Path(path).name} bukan file figure Genesis.") from None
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
            raise ValueError("Weight figure ini tidak didukung. Pakai Genesis 3, 8, 8.1, atau 9.")


# ------------------------------------------------- samakan pose dan proporsi

# nama ruas: (Genesis 3/8, Genesis 9, Cyberpunk, induk); "{}" diisi sisi kiri/kanan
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
# ruas berikutnya yang menentukan arah dan panjang sebuah ruas
NEXT = {"upper": "fore", "fore": "hand", "hand": "Mid1", "thigh": "shin", "shin": "foot",
        "foot": "toe", "Thumb1": "Thumb2",
        **{f"{a}{n}": f"{a}{n + 1}" for a, _b, _c in FINGERS for n in (1, 2)}}


def rotation_between(a, b):
    return np.array(Vector(a).rotation_difference(Vector(b)).to_matrix())


def body_frame(joints):
    """Titik tengah dan sumbu badan dari sendi bahu dan pinggul."""
    hip = (joints["L.thigh"] + joints["R.thigh"]) / 2
    chest = (joints["L.upper"] + joints["R.upper"]) / 2
    up = unit(chest - hip)
    side = joints["L.upper"] - joints["R.upper"]
    side = unit(side - up * (side @ up))
    axes = np.stack([side, np.cross(up, side), up], axis=1)
    return hip, axes, np.linalg.norm(chest - hip)


def segment_transforms(source, target):
    """Untuk tiap ruas: matriks A dan titik p, q sehingga x -> A (x - p) + q."""
    hip_a, axes_a, size_a = body_frame(source)
    hip_b, axes_b, size_b = body_frame(target)
    rotation = {"torso": axes_b @ axes_a.T}
    scale = {"torso": size_b / size_a}
    result = {"torso": (rotation["torso"] * scale["torso"], hip_a, hip_b)}
    for name, (_g8, _g9, _cp, parent) in SEGMENTS.items():
        if name == "torso" or name not in source or name not in target:
            continue
        while parent not in rotation:
            parent = SEGMENTS[parent][3]
        side, part = name.split(".")
        after = f"{side}.{NEXT.get(part, '')}"
        r, s = rotation[parent], scale[parent]
        if after in source and after in target:
            a = source[after] - source[name]
            b = target[after] - target[name]
            r = rotation_between(r @ a, b) @ r
            s = np.linalg.norm(b) / max(np.linalg.norm(a), 1e-6)
        rotation[name], scale[name] = r, s
        result[name] = (r * s, source[name], target[name])
    return result


def named_joints(column, positions):
    """Posisi sendi menurut nama ruas. column: 0 = Genesis 3/8, 1 = Genesis 9, 2 = Cyberpunk."""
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
        raise ValueError(f"Sendi tidak lengkap di {label}: {', '.join(missing[:4])}")


def pose_genesis(genesis, target_joints):
    """Tekuk dan skalakan Genesis memakai weight-nya sendiri agar sejajar dengan badan V."""
    column = 1 if "l_upperarm" in genesis.joints else 0
    joints = named_joints(column, genesis.joints)
    try:
        check_joints(joints, "Genesis")
    except ValueError as error:
        show_report("Tulang di file Genesis", [" | ".join(row) for row in genesis.node_names])
        raise ValueError(f"{error}. Daftar tulangnya ada di Text Editor, 'CP77 Laporan'.") from None
    transforms = segment_transforms(joints, target_joints)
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
    """Ruas sebuah tulang; tulang twist, wajah, dan dada ikut induk terdekat yang punya ruas."""
    while bone and bone not in segment_of:
        bone = genesis.parents.get(bone)
    return segment_of.get(bone, "torso")


def own_pose(genesis, target):
    """Sendi dengan proporsi badan V, tetapi arah lengan, kaki, dan jari tetap milik Genesis."""
    source = named_joints(1 if "l_upperarm" in genesis.joints else 0, genesis.joints)
    _hip, axes_a, _size = body_frame(source)
    _hip, axes_b, _size = body_frame(target)
    turn = axes_b @ axes_a.T
    out = {}
    for name, (_g8, _g9, _cp, parent) in SEGMENTS.items():
        if name not in source or name not in target:
            continue
        if parent == "torso" or parent not in out:
            out[name] = target[name]
            continue
        way = source[name] - source[parent]
        length = np.linalg.norm(target[name] - target[parent])
        out[name] = out[parent] + turn @ way * (length / max(np.linalg.norm(way), 1e-6))
    return out


# ---------------------------------------------------- bungkus ke permukaan V

def open_border(surface):
    """Tandai titik di tepi terbuka (mis. leher, karena badan V tidak punya kepala)."""
    e = np.sort(np.concatenate(
        [surface.tris[:, [0, 1]], surface.tris[:, [1, 2]], surface.tris[:, [2, 0]]]), axis=1)
    pairs, count = np.unique(e, axis=0, return_counts=True)
    border = np.zeros(len(surface.co), dtype=bool)
    border[pairs[count == 1].ravel()] = True
    return border


def wrap(co, tris, target, rounds=24, reach=0.06, skip=None, stiff=20, least=1):
    """Tarik mesh ke permukaan tujuan sambil menjaga kehalusannya.

    Bagian tanpa pasangan (kepala, mata, gigi) ikut bergeser bersama tetangganya.
    skip menandai titik yang tidak boleh menempel, misalnya bagian dalam mulut.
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
            raise ValueError("Badan V dan Genesis tidak bertemu. Cek apakah badannya benar.")
        step = np.where(good[:, None], hit - now, 0)
        # Isi bagian tanpa pasangan dari titik terpercaya terdekat, lalu haluskan.
        bad = np.flatnonzero(~good)
        if len(bad):
            step[bad] = fill(start, edges, step, good, bad)
        # Arah sebaliknya: lekuk badan V yang belum tersentuh menarik Genesis ke sana.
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


# ----------------------------------------------------------- badan Cyberpunk

def armature_of(collection):
    """Armature dengan tulang terbanyak: pada badan terpisah, itu armature badannya."""
    rigs = [o for o in collection.all_objects if o.type == "ARMATURE"]
    if not rigs:
        raise ValueError(
            f"Koleksi '{collection.name}' tidak punya armature. Impor .glb dari WolvenKit.")
    return max(rigs, key=lambda o: len(o.data.bones))


def cyberpunk_joints(collection):
    """Gabungkan sendi dari semua armature: badan mod sering memisah lengan kiri dan kanan."""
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
    """Lengan yang lupa diimpor membuat lengan Genesis tidak punya acuan."""
    points = np.array([(joints[f"{s}.{a}"] + joints[f"{s}.{b}"]) / 2
                       for s in "LR" for a, b in (("upper", "fore"), ("fore", "hand"))])
    points = points @ turn.T
    if np.linalg.norm(target.closest(points)[0] - points, axis=1).max() > 0.1:
        raise ValueError("Lengan tidak ditemukan. Impor juga a0_000_..._l.glb dan _r.glb "
                         "bersama badannya (pilih ketiga file sekaligus).")


def facing_turn(joints):
    """Matriks putar agar badan V menghadap -Y seperti impor DAZ."""
    forward = sum(joints[f"{s}.toe"][1] - joints[f"{s}.foot"][1] for s in "LR")
    turn = np.diag([-1.0, -1.0, 1.0]) if forward > 0 else np.eye(3)
    if (turn @ (joints["L.upper"] - joints["R.upper"]))[0] <= 0:
        raise ValueError("Sisi kiri dan kanan badan V tertukar. Impor ulang .glb tanpa mirror.")
    return turn


# ----------------------------------------------------------------- kepala V

JAW = "mid_J_jaw_JNT"  # tulang yang hanya ada di mesh kepala
NOT_SKIN = ("Mouth", "Teeth", "EyeSocket", "Pupils", "Irises", "Sclera", "Cornea",
            "EyeMoisture", "EyeReflection", "Tear", "Lacrimals", "InnerMouth", "Gums", "Tongue")
EYES = ("Pupils", "Irises", "Sclera", "Cornea", "EyeMoisture", "EyeReflection")
TEETH = ("Teeth", "Gums")


def is_head(obj):
    if obj.type == "ARMATURE":
        return JAW in obj.data.bones
    return obj.type == "MESH" and JAW in obj.vertex_groups


def head_of(collection):
    """Koleksi kepala yang diimpor bersama badan ini, kalau ada."""
    folder = bpy.data.collections.get(collection.get("cp77_head", ""))
    return folder if folder and body_meshes(folder) else None


def outer_skin(co, tris):
    """Hanya permukaan yang terlihat dari luar: tanpa rongga mata, mulut, dan hidung."""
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
    """Kedalaman muka (y) di tiap ketinggian, dilihat dari depan. Kosong = nan."""
    out = np.full(len(heights), np.nan)
    for i, z in enumerate(heights):
        hit = tree.ray_cast(Vector((side, -2, z)), Vector((0, 1, 0)))[0]
        if hit is not None:
            out[i] = hit.y
    return out


def deepest(depth, heights, low, high):
    """Titik profil paling masuk dibanding garis lurus antara dua ketinggian."""
    inside = np.flatnonzero((heights > low) & (heights < high) & np.isfinite(depth))
    if len(inside) < 3:
        return None
    z, y = heights[inside], depth[inside]
    line = y[0] + (y[-1] - y[0]) * (z - z[0]) / (z[-1] - z[0])
    k = (y - line).argmax()
    return np.array([0, y[k], z[k]])


def shared_marks(tree, eye, lip_top, lip_bottom):
    """Titik wajah yang dicari dengan cara sama di kedua kepala (menghadap -Y)."""
    marks = {}
    z = np.arange(lip_bottom - 0.06, eye + 0.07, 0.0005)
    y = face_profile(tree, z)
    nose = np.flatnonzero((z > lip_top + 0.006) & (z < eye - 0.004) & np.isfinite(y))
    if not len(nose):
        raise ValueError("hidung tidak terbaca")
    tip = nose[y[nose].argmin()]
    marks["ujung hidung"] = np.array([0, y[tip], z[tip]])
    marks["bawah hidung"] = deepest(y, z, lip_top, z[tip])
    marks["pangkal hidung"] = deepest(y, z, z[tip], eye + 0.035)
    chin = np.flatnonzero((z < lip_bottom - 0.01) & (z > lip_bottom - 0.035) & np.isfinite(y))
    if len(chin):
        k = chin[y[chin].argmin()]
        marks["dagu"] = np.array([0, y[k], z[k]])
        marks["bawah bibir"] = deepest(y, z, z[k], lip_bottom)
        under = tree.ray_cast(Vector((0, y[k] + 0.015, lip_bottom - 0.12)), Vector((0, 0, 1)))[0]
        if under is not None and under.z > lip_bottom - 0.06:
            marks["bawah dagu"] = np.array(under)
    # sayap hidung: tempat kedalaman melompat paling tajam ke samping
    if marks["bawah hidung"] is not None:
        level = (marks["bawah hidung"][2] * 2 + z[tip]) / 3
        x = np.arange(0.006, 0.03, 0.0005)
        for sign in (1, -1):
            row = np.array([face_profile(tree, [level], sign * v)[0] for v in x])
            jump = np.diff(row)
            if np.isfinite(jump).any():
                k = int(np.nanargmax(jump))
                marks[f"sayap hidung {sign}"] = np.array([sign * x[k], row[k], level])
    for name, at, way in (
            ("ubun", (0, marks["ujung hidung"][1] + 0.10, eye + 0.4), (0, 0, -1)),
            ("belakang", (0, 2, eye + 0.02), (0, -1, 0)),
            ("dahi", (0, -2, eye + 0.05), (0, 1, 0)),
            ("pelipis 1", (2, marks["ujung hidung"][1] + 0.07, eye + 0.04), (-1, 0, 0)),
            ("pelipis -1", (-2, marks["ujung hidung"][1] + 0.07, eye + 0.04), (1, 0, 0))):
        hit = tree.ray_cast(Vector(at), Vector(way))[0]
        if hit is not None:
            marks[name] = np.array(hit)
    return {k: v for k, v in marks.items() if v is not None}


def cyberpunk_face(folder, turn, surface):
    """Titik acuan wajah V dari tulang wajahnya. Kiri = sisi +x setelah diputar."""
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
            marks[f"mata dalam {sign}"] = bones[p + "eye_lid_corner_inside_0_JNT"]
            marks[f"mata luar {sign}"] = mean(p + "eye_lid_up_rowA_3_JNT", p + "eye_lid_dn_rowA_3_JNT")
            marks[f"mata atas {sign}"] = mean(p + "eye_lid_up_rowA_1_JNT", p + "eye_lid_up_rowA_2_JNT")
            marks[f"mata bawah {sign}"] = mean(p + "eye_lid_dn_rowA_1_JNT", p + "eye_lid_dn_rowA_2_JNT")
            marks[f"sudut bibir {sign}"] = mean(p + "mug_mouth_rowA_3_JNT", p + "mug_mouth_rowA_4_JNT")
        marks["bibir atas"] = mean("l_J_mug_mouth_rowA_0_JNT", "r_J_mug_mouth_rowA_0_JNT")
        marks["bibir bawah"] = mean("l_J_mug_mouth_rowA_6_JNT", "r_J_mug_mouth_rowA_6_JNT")
        head = bones["Head"]
    except KeyError as error:
        raise ValueError(f"tulang wajah {error} tidak ada") from None
    for sign in (1, -1):  # telinga tidak punya tulang; posisinya tetap terhadap tulang Head
        for name, x, y, z in EARS:
            marks[f"telinga {name} {sign}"] = head + [sign * x, y, z]
    names = list(marks)
    found = surface.closest(np.array([marks[n] for n in names]))[0]
    return dict(zip(names, found))


def genesis_face(genesis, co):
    """Titik acuan wajah Genesis dari batas material: kelopak mata, bibir, dan telinga."""
    index = {name.lower(): n for n, name in enumerate(genesis.surfaces)}
    missing = [n for n in ("Lips", "Ears", "EyeSocket", "Face") if n.lower() not in index]
    if missing:
        raise ValueError("figure ini tidak punya material " + ", ".join(missing))

    def points(name):
        return np.unique(genesis.tris[genesis.tri_surface == index[name.lower()]])

    marks, rims = {}, {}
    rim = np.intersect1d(points("EyeSocket"), points("Face"))
    for sign in (1, -1):
        edge = rim[co[rim, 0] * sign > 0]
        ear = points("Ears")
        ear = ear[co[ear, 0] * sign > 0]
        if len(edge) < 6 or len(ear) < 6:
            raise ValueError("batas kelopak mata atau telinga tidak terbaca")
        rims[sign] = edge
        inner, outer = edge[(co[edge, 0] * sign).argmin()], edge[(co[edge, 0] * sign).argmax()]
        marks[f"mata dalam {sign}"], marks[f"mata luar {sign}"] = co[inner], co[outer]
        middle = np.abs(co[edge, 0] - (co[inner, 0] + co[outer, 0]) / 2)
        near = edge[middle < 0.25 * abs(co[outer, 0] - co[inner, 0])]
        half = np.median(co[near, 2])
        marks[f"mata atas {sign}"] = co[near[co[near, 2] >= half]].mean(0)
        marks[f"mata bawah {sign}"] = co[near[co[near, 2] < half]].mean(0)
        marks[f"telinga atas {sign}"] = co[ear[co[ear, 2].argmax()]]
        marks[f"telinga bawah {sign}"] = co[ear[co[ear, 2].argmin()]]
        marks[f"telinga belakang {sign}"] = co[ear[co[ear, 1].argmax()]]
    lips = points("Lips")
    marks["sudut bibir 1"] = co[lips[co[lips, 0].argmax()]]
    marks["sudut bibir -1"] = co[lips[co[lips, 0].argmin()]]
    centre = lips[np.abs(co[lips, 0]) < 0.004]
    if not len(centre):
        raise ValueError("bibir tidak terbaca")
    marks["bibir atas"] = co[centre[co[centre, 2].argmax()]] * [0, 1, 1]
    marks["bibir bawah"] = co[centre[co[centre, 2].argmin()]] * [0, 1, 1]
    return marks, rims


def ease_up(z, low, high):
    """0 di bawah low, 1 di atas high, peralihan halus di antaranya."""
    t = np.clip((z - low) / max(high - low, 1e-3), 0, 1)
    return t * t * (3 - 2 * t)


def bend_space(source, target, ease=1e-4):
    """Thin-plate spline 3D: fungsi halus yang membawa titik source ke target."""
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
    """Geser, putar, dan skala seragam terbaik dari titik a ke b."""
    ca, cb = a.mean(0), b.mean(0)
    u, d, vt = np.linalg.svd((b - cb).T @ (a - ca))
    flip = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    turn = u @ flip @ vt
    scale = (d * np.diag(flip)).sum() / max(((a - ca) ** 2).sum(), 1e-12)
    return lambda p: scale * (p - ca) @ turn.T + cb


def pieces(tris, chosen):
    """Bagian-bagian terpisah di antara segitiga terpilih."""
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
    """Bentuk kepala V pada mesh Genesis. Balikan posisi semua vertex (badan tidak berubah)."""
    co, tris = body_geometry(folder)
    outer_co, outer_tris = outer_skin(co @ turn.T, tris)
    surface = Surface(outer_co, outer_tris)
    v_marks = cyberpunk_face(folder, turn, surface)
    v_marks.update(shared_marks(surface.tree, v_marks["mata atas 1"][2],
                                v_marks["bibir atas"][2], v_marks["bibir bawah"][2]))
    g_marks, rims = genesis_face(genesis, posed)
    kinds = [str(name).lower() for name in genesis.surfaces]
    inner = np.isin(genesis.tri_surface,
                    [n for n, k in enumerate(kinds) if k in {x.lower() for x in NOT_SKIN}])
    skin = Surface(posed, genesis.tris[~inner])
    g_marks.update(shared_marks(skin.tree, g_marks["mata atas 1"][2],
                                g_marks["bibir atas"][2], g_marks["bibir bawah"][2]))
    names = [n for n in g_marks if n in v_marks]
    a = np.array([g_marks[n] for n in names])
    b = np.array([v_marks[n] for n in names])
    # Leher bawah sudah pas dari tahap badan, jadi menjadi jangkar.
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
    skip = np.zeros(len(posed), dtype=bool)
    skip[np.unique(genesis.tris[inner])] = True
    shape, good = wrap(start, genesis.tris, every, 14, 0.012, skip, 12, 2)
    shape = start + part * (shape - start)
    balls = []
    # Bola mata dan gigi tidak boleh penyok: pindahkan utuh.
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
    note = f"kepala selisih {gap.mean() * 1000:.1f} mm, {len(names)} titik acuan"
    return shape, note


def keep_lids_out(genesis, before, shape, balls):
    """Kelopak dan rongga mata tetap di luar bola mata, sejauh jarak aslinya."""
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


def build_morph(genesis, collection, rounds=24):
    """Bentuk badan V untuk Genesis (frame Blender-DAZ, meter).

    Balikan: delta di pose V (untuk mengirim baju), delta di pose Genesis sendiri (untuk
    slider), pergeseran sendi untuk slider, titik yang cocok, selisihnya, (delta, sendi)
    slider kepala atau None, dan catatan.
    """
    joints = cyberpunk_joints(collection)
    turn = facing_turn(joints)
    co, tris = body_geometry(collection)
    target = Surface(co @ turn.T, tris)
    check_arms(target, joints, turn)
    wanted = {n: turn @ p for n, p in joints.items()}
    posed, bend, _move = pose_genesis(genesis, wanted)
    final, matched = wrap(posed, genesis.tris, target, rounds)
    matched &= posed[:, 2] < target.co[:, 2].max()
    # Badan V berakhir di leher. Di atasnya wajah Genesis dibiarkan utuh, hanya ikut bergeser.
    top = target.co[:, 2].max()
    neck = (top - 0.03, top + 0.03)
    ring = matched & (posed[:, 2] > top - 0.05) & (posed[:, 2] < top) & (np.abs(posed[:, 0]) < 0.1)
    lift = (final[ring] - posed[ring]).mean(0) if ring.any() else np.zeros(3)
    part = ease_up(posed[:, 2], *neck)[:, None]
    final = final * (1 - part) + (posed + lift) * part
    gap = np.linalg.norm(target.closest(final[matched])[0] - final[matched], axis=1)
    # Bentuk yang sama, dikembalikan ke pose asli Genesis.
    rest, plain, move = pose_genesis(genesis, own_pose(genesis, wanted))
    back = plain @ np.linalg.inv(bend)
    rest = rest + np.einsum("nij,nj->ni", back, final - posed)

    def joint(bone, at):
        there = move(bone, at)
        return there + lift * ease_up(there[2], *neck) - at

    shifts = {}
    for bone, at in genesis.joints.items():
        if bone in genesis.parents:  # node figure sendiri tidak digeser
            end = genesis.ends.get(bone)
            shifts[genesis.ids[bone]] = (
                joint(bone, at), None if end is None else joint(bone, end))
    head, note, folder = None, "", head_of(collection)
    if folder:
        try:
            shape, note = fit_head(genesis, posed, final, folder, turn, target, neck)
            change = np.einsum("nij,nj->ni", back, shape - final)
            head = change, face_shifts(genesis, change)
            final = shape
        except ValueError as error:
            note = f"slider kepala dilewati, {error}"
    return final - genesis.co, rest - genesis.co, shifts, matched, gap, head, note


def face_shifts(genesis, change):
    """Sendi wajah (mata, rahang, bibir) ikut bagian wajah yang digerakkannya."""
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
        shifts[genesis.ids[bone]] = (shift, shift if bone in genesis.ends else None)
    return shifts


# telinga V terhadap tulang Head, meter: (nama, ke samping, ke belakang, ke atas)
EARS = (("atas", 0.0753, -0.0071, 0.0628), ("bawah", 0.0666, -0.0183, 0.0074),
        ("belakang", 0.0809, 0.0133, 0.0404))


# ------------------------------------------------------------- tulis ke DAZ

def safe_name(text):
    return re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_") or "V"


def library_root(path):
    """Folder library DAZ = induk dari folder 'data' tempat file figure berada."""
    for parent in Path(path).parents:
        if parent.name.lower() == "data":
            return parent.parent
    raise ValueError("File figure harus berada di dalam folder 'data' pada library DAZ.")


def joint_formulas(genesis, figure, name, shifts):
    """Rumus DSON: geser sendi mengikuti nilai slider, supaya tetap bisa dipose."""
    formulas = []
    for bone, (center, end) in shifts.items():
        for channel, shift in (("center_point", center), ("end_point", end)):
            if shift is None:
                continue
            for axis, value in zip("xyz", blender_to_daz(shift)):
                if abs(value) < 1e-3:
                    continue
                formulas.append({
                    "output": f"{quote(bone)}:{figure}#{quote(bone)}?{channel}/{axis}",
                    "operations": [
                        {"op": "push", "url": f"{quote(genesis.figure_id)}:#{name}?value"},
                        {"op": "push", "val": round(float(value), 5)},
                        {"op": "mult"}]})
    return formulas


def write_morph(figure_path, genesis, delta, label, shifts=None, part=""):
    """shifts diisi: slider untuk dipakai sendiri. Kosong: morph tersembunyi untuk mengirim."""
    figure_path = Path(figure_path)
    root = library_root(figure_path)
    sending = shifts is None
    name = f"CP77_{safe_name(label)}" + (SEND if sending else part and f"_{part}")
    title = f"CP77 {label}" + (" (untuk kirim baju)" if sending else part and f" {part}")
    path = figure_path.parent / "Morphs" / VENDOR / "Body" / f"{name}.dsf"
    asset = "/" + quote(path.relative_to(root).as_posix())
    figure = genesis.url or "/" + quote(figure_path.relative_to(root).as_posix())
    cm = blender_to_daz(delta)
    used = np.flatnonzero(np.abs(cm).max(1) > 1e-4)
    values = [[int(i), *(round(float(v), 5) for v in cm[i])] for i in used]
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    formulas = {} if sending else {"formulas": joint_formulas(genesis, figure, name, shifts)}
    document = {
        "file_version": "0.6.0.0",
        "asset_info": {
            "id": asset, "type": "modifier",
            "contributor": {"author": VENDOR, "email": "", "website": ""},
            "revision": "1.0", "modified": now,
        },
        "modifier_library": [{
            "id": name, "name": name,
            "parent": f"{figure}#{quote(genesis.geometry_id)}",
            "presentation": {
                "type": "Modifier/Shape", "label": title, "description": "",
                "icon_large": "", "colors": [[0.35, 0.35, 0.35], [1, 1, 1]],
            },
            "channel": {
                "id": "value", "type": "float", "name": name, "label": title,
                "visible": not sending, "auto_follow": True, "value": 0, "min": 0, "max": 1, "clamped": True,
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
    if sending:
        return path

    script = root / "Scripts" / "CP77" / f"{name}.dsa"
    script.parent.mkdir(parents=True, exist_ok=True)
    for target, value in ((script, "1"), (script.with_name(f"{name}_Lepas.dsa"), "0")):
        target.write_text(DAZ_SCRIPT.replace("%NAME%", name).replace("%TITLE%", title)
                          .replace("%VALUE%", value), encoding="utf-8")
    return path


DAZ_SCRIPT = """// DAZ Studio version 4.x filetype DAZ Script
// Untuk DAZ Studio 4.x dan 6.x.
// Dibuat oleh CP77 DAZ Bridge. Mengatur morph badan V menjadi %VALUE% dan
// mengatur semua mesh di scene ke Base Resolution.
(function () {
    var sMorph = "%NAME%";
    var sTitle = "%TITLE%";
    var nFound = 0;
    var i, oNode, oObject, oMorph, oShape, oLod;
    try {
    for (i = 0; i < Scene.getNumNodes(); i++) {
        oNode = Scene.getNode(i);
        oObject = oNode.getObject();
        if (!oObject) {
            continue;
        }
        // Baju mengikuti lewat Auto Follow, jadi hanya figure utama yang diatur.
        oMorph = oObject.findModifier(sMorph);
        if (oMorph && oMorph.inherits("DzMorph") &&
            !(oNode.inherits("DzFigure") && oNode.getFollowTarget())) {
            oMorph.getValueChannel().setValue(%VALUE%);
            nFound++;
        }
        oShape = oObject.getCurrentShape();
        if (oShape && oShape.inherits("DzFacetShape")) {
            oLod = oShape.getLODControl();
            if (oLod) {
                oLod.setValue(0);
            }
        }
    }
    if (nFound) {
        MessageBox.information("%VALUE%" == "0" ? "Morph " + sTitle + " dilepas." :
            "Genesis sudah berbentuk " + sTitle + ".\\nCek bajunya, lalu jalankan CP77 Kirim di folder yang sama.", sTitle, "&OK");
    } else {
        MessageBox.information("Morph " + sTitle + " tidak ditemukan.\\n" +
            "Muat figure Genesis yang benar. Kalau figure sudah ada di scene sebelum morph " +
            "dibuat, muat ulang scene-nya.", sTitle, "&OK");
    }
    } catch (oError) {
        MessageBox.warning("Script berhenti: " + oError, sTitle, "&OK");
    }
})();
"""


# ------------------------------------------------------ baju DAZ ke Cyberpunk

def evaluated_copy(obj):
    """Mesh apa adanya di viewport, tetapi tanpa subdivision."""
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
    """Satu mesh per material yang dipakai."""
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


def clean_layers(mesh):
    """Sisakan satu UV map; buang atribut warna dari DAZ."""
    keep = next((layer.name for layer in mesh.uv_layers if layer.active_render), None)
    for name in [layer.name for layer in mesh.uv_layers if layer.name != keep]:
        mesh.uv_layers.remove(mesh.uv_layers[name])
    if keep:
        mesh.uv_layers[keep].name = "UVMap"
    for name in [a.name for a in mesh.color_attributes]:
        mesh.color_attributes.remove(mesh.color_attributes[name])


def push_out(co, tris, body, gap, rounds=10, depth=0.02):
    """Keluarkan baju yang menembus kulit sedikit (maks. depth)."""
    first, inverse = weld(co)
    start = co[first]
    faces = inverse[tris]
    edges = unique_edges(faces)
    samples = Samples(len(start), edges, faces)
    delta = np.zeros_like(start)
    for n in range(rounds):
        distance, _hit, normal = body.signed(samples.at(start + delta))
        short = np.where(distance > -depth, np.maximum(gap - distance, 0), 0)
        if short.max(initial=0) < 1e-5:
            break
        push = samples.to_vertices(normal * short[:, None], short)
        if n < rounds - 2:
            spread = smooth(push, edges, 2)
            longer = np.linalg.norm(spread, axis=1) > np.linalg.norm(push, axis=1)
            push = np.where(longer[:, None], spread, push)
        delta += push
    distance = body.signed(samples.at(start + delta))[0]
    left = int(((distance > -depth) & (distance < -1e-4)).sum())
    return (start + delta)[inverse], left


class SkinSource:
    """Weight dari baju atau badan Cyberpunk, dibaca di titik permukaan mana pun."""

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
            raise ValueError(f"Koleksi '{collection.name}' tidak punya weight yang cocok.")
        co, tris = np.concatenate(points), np.concatenate(faces)
        self.names = list(names)
        table = np.array(rows)
        full = np.zeros((len(co), len(names)))
        full[table[:, 0].astype(int), table[:, 1].astype(int)] = table[:, 2]
        self.surface = Surface(co, tris)
        self.weights = full[weld(co)[0]]

    def at(self, co, normals=None):
        """Weight di tiap titik. Balikan (weight, tanda meragukan).

        Titik terdekat bisa berada di bagian badan yang salah (jari sebelah, lengan ke
        pinggang, paha ke paha). Bila arah permukaannya tidak cocok, cari permukaan lain
        di sekitarnya yang searah dengan baju.
        """
        surface = self.surface
        hit, corner, bary, normal = surface.closest(co)
        w = (self.weights[corner] * bary[:, :, None]).sum(1)
        if normals is None:
            return w, np.zeros(len(co), dtype=bool)
        away = np.linalg.norm(co - hit, axis=1)
        agree = (normals * normal).sum(1)
        a, b, c = (surface.co[surface.tris[:, k]] for k in range(3))
        flat, centre = unit(np.cross(b - a, c - a)), (a + b + c) / 3
        doubt = agree < 0.5
        for n in np.flatnonzero(agree < 0.8):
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
    """Buang bobot kecil, sisakan paling banyak 8 per vertex, jumlahkan jadi 1."""
    w = w.copy()
    if w.shape[1] > MAX_INFLUENCES:
        extra = np.argpartition(w, -MAX_INFLUENCES, axis=1)[:, :-MAX_INFLUENCES]
        np.put_along_axis(w, extra, 0, axis=1)
    w[w < 0.002] = 0
    return w / np.maximum(w.sum(1, keepdims=True), 1e-9)


def garment_weights(co, tris, source, rounds, loose_rounds=0, drape=None):
    """Weight untuk baju, dihaluskan melewati seam dan batas submesh.

    loose_rounds > 0: bagian yang jauh dari kulit (rok, mantel) dihaluskan lebih kuat,
    supaya tidak terbelah mengikuti kaki.
    drape: SkinSource rangka kain; bagian yang jauh dari kulit memakai weight-nya.
    """
    first, inverse = weld(co)
    faces = inverse[tris]
    edges = unique_edges(faces)
    start = co[first]
    w, doubt = source.at(start, vertex_normals(start, faces))
    if doubt.any() and not doubt.all():
        w = spread_into(w, edges, doubt)
    w = smooth(w, edges, rounds)
    if loose_rounds or drape:
        away = np.linalg.norm(source.surface.closest(start)[0] - start, axis=1)
        share = np.clip((away - 0.015) / 0.045, 0, 1)[:, None]
        share = smooth(share * share * (3 - 2 * share), edges, 8)
        other = drape.at(start)[0] if drape else smooth(w, edges, loose_rounds)
        w = w * (1 - share) + other * share
    return limit_weights(w)[inverse]


def spread_into(values, edges, holes, rounds=200):
    """Isi vertex yang meragukan dari tetangganya yang sudah pasti."""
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
    """Satukan semua submesh baju agar perbatasannya tidak retak saat diubah."""
    points, faces, parts, offset = [], [], [], 0
    for obj in objects:
        co = to_world(obj, rest_coordinates(obj))
        points.append(co)
        faces.append(triangles(obj) + offset)
        parts.append(slice(offset, offset + len(co)))
        offset += len(co)
    return np.concatenate(points), np.concatenate(faces), parts


def move_garment(objects, parts, delta):
    """Geser semua shape key sama jauhnya, sehingga GarmentSupport tetap cocok."""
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
    """Badan dan pergeserannya saat tergencet baju (shape key GarmentSupport badan)."""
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


def add_garment_support(objects, body_collection, offset, presses):
    """Buat shape key GarmentSupport dan atribut warnanya.

    Baju dikecilkan ke badan yang SUDAH tergencet, karena badan seperti Angel
    ikut mengecil di dada. Jarak antar-lapisan disisakan sedikit agar urutannya tetap.
    """
    body, shift = squeezed_body(body_collection)
    co, tris, parts = pack(objects)
    first, inverse = weld(co)
    start = co[first]
    edges = unique_edges(inverse[tris])
    hit, corner, bary, normal = body.closest(start)
    distance = np.linalg.norm(start - hit, axis=1)
    inward = (shift[corner] * bary[:, :, None]).sum(1)
    lift = offset + 0.1 * np.minimum(distance, 0.03)
    moved = smooth(hit + inward + normal * lift[:, None] - start, edges, 3)
    squeezed = Surface.__new__(Surface)
    squeezed.co, squeezed.tris = body.co + shift, body.tris
    squeezed.refresh()
    final = start + moved
    for _ in range(3):
        away, _hit, normal = squeezed.signed(final)
        final = final + normal * np.maximum(offset - away, 0)[:, None]
    final = final[inverse]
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
        for name, kind, domain, color in (
            ("Color", "BYTE_COLOR", "CORNER", black),
            ("_GARMENTSUPPORTWEIGHT", "FLOAT_COLOR", "POINT", red),
            ("_GARMENTSUPPORTCAP", "FLOAT_COLOR", "POINT", black if presses else red),
        ):
            layer = mesh.color_attributes.get(name)
            if layer:
                mesh.color_attributes.remove(layer)
            layer = mesh.color_attributes.new(name, kind, domain)
            layer.data.foreach_set("color", np.tile(color, len(layer.data)))
        mesh.update()


# ------------------------------------------------------------------ konversi

def convert_garments(objects, body_collection, base_collection, settings):
    """Balikan (koleksi baru, laporan)."""
    armature = armature_of(base_collection)
    base_meshes = body_meshes(base_collection)
    if not base_meshes:
        raise ValueError(f"Koleksi '{base_collection.name}' tidak berisi mesh baju ber-weight.")
    base_mesh = base_meshes[0]
    turn = np.linalg.inv(facing_turn(cyberpunk_joints(body_collection)))
    body = Surface(*body_geometry(body_collection))
    bones = {b.name for b in armature.data.bones}
    source = base_collection if settings["weights"] == "BASE" else body_collection
    skin = SkinSource(source, bones)

    meshes = [evaluated_copy(o) for o in objects]
    for mesh in meshes:
        mesh.transform(Matrix(turn.tolist()).to_4x4())
    corners = np.array([v.co for m in meshes for v in m.vertices])
    low, high = body.co.min(0) - 0.6, body.co.max(0) + 0.6
    if not len(corners) or ((corners < low) | (corners > high)).any(1).mean() > 0.5:
        for mesh in meshes:
            bpy.data.meshes.remove(mesh)
        raise ValueError("Baju tidak berada di posisi badan V. Cek skala impor DAZ (0,01) "
                         "dan pastikan script CP77 sudah dijalankan di DAZ.")
    total = len(corners)
    if total > settings["budget"]:
        meshes = [decimated(m, settings["budget"] / total) for m in meshes]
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
    left = 0
    if settings["push"]:
        pushed, left = push_out(co, tris, body, settings["gap"])
        move_garment(parts_made, parts, pushed - co)
        co = pushed
    set_weights(parts_made, parts,
                garment_weights(co, tris, skin, settings["weight_smooth"],
                                80 if settings["weights"] == "AUTO" else 0), skin.names)
    if settings["support"]:
        add_garment_support(parts_made, body_collection,
                            settings["support_offset"], settings["presses"])
    return collection, {"before": total, "after": len(co),
                        "parts": len(meshes), "inside": left}


# ------------------------------------------------------------------ uji pose

KEYWORD_PARENTS = (  # tulang bantu -> tulang utama; perkiraan untuk uji saja
    (("calf", "lowleg", "knee"), "Leg"), (("thigh", "leg_", "groin", "buttock"), "UpLeg"),
    (("knuckle", "thumb", "pinky", "ring_", "mid_", "ind_"), "Hand"),
    (("wrist", "elbow"), "ForeArm"), (("biceps", "triceps", "deltoid", "shl"), "Arm"),
)
SPINE = ("Hips", "Spine", "Spine1", "Spine2", "Spine3", "Neck")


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


# (tulang, sumbu, derajat) pada badan yang menghadap -Y dengan sisi kiri di +X
POSES = {
    "lengan ke atas": (("LeftShoulder", "Y", -10), ("RightShoulder", "Y", 10),
                       ("LeftArm", "Y", -55), ("RightArm", "Y", 55)),
    "lengan ke depan": (("LeftArm", "X", -55), ("RightArm", "X", -55)),
    "jongkok": (("LeftUpLeg", "X", -80), ("RightUpLeg", "X", -80), ("LeftLeg", "X", 95),
                ("RightLeg", "X", 95), ("Spine", "X", 15)),
    "melangkah": (("LeftUpLeg", "X", -35), ("RightUpLeg", "X", 20), ("RightLeg", "X", 35)),
    "memutar badan": (("Spine1", "Z", 20), ("Spine2", "Z", 15)),
}


def pose_matrices(names, heads, pose, turn):
    local = {bone: turn.T @ np.array(Matrix.Rotation(np.radians(angle), 3, axis)) @ turn
             for bone, axis, angle in pose}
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
    """Pasang pose pada semua armature, supaya baju dan badan bisa dilihat bergerak."""
    turn = facing_turn(joints)
    heads = {}
    rigs = [o for c in collections for o in c.all_objects if o.type == "ARMATURE"]
    for rig in rigs:
        for bone in rig.data.bones:
            heads.setdefault(bone.name, np.array(rig.matrix_world @ bone.head_local))
    for rig in rigs:
        names = [bone.name for bone in rig.data.bones]
        moves = dict(zip(names, pose_matrices(names, heads, POSES.get(label, ()), turn)))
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


def read_weights(objects):
    co, tris, parts = pack(objects)
    table, names = garment_weight_table(objects, parts, len(co))
    return co, tris, parts, table, names


def chosen_vertices(objects, parts, count, only_selected):
    if not only_selected:
        return np.ones(count, dtype=bool)
    mask = np.zeros(count, dtype=bool)
    for obj, part in zip(objects, parts):
        flags = np.empty(len(obj.data.vertices), dtype=bool)
        obj.data.vertices.foreach_get("select", flags)
        mask[part] = flags
    if not mask.any():
        raise ValueError("Belum ada vertex terpilih. Pilih di Edit Mode, atau matikan "
                         "'Hanya vertex terpilih'.")
    return mask


def tidy_weights(objects, bones):
    """Buang grup asing, isi vertex kosong dari tetangga, maks. 8 tulang, jumlah 1."""
    for obj in objects:
        for group in [g for g in obj.vertex_groups if g.name not in bones]:
            obj.vertex_groups.remove(group)
    co, tris, parts, table, names = read_weights(objects)
    empty = table.sum(1) < 1e-4
    if empty.all():
        raise ValueError("Baju belum punya weight. Klik 'Auto weight dari badan'.")
    first, inverse = weld(co)
    if empty.any():
        edges = unique_edges(inverse[tris])
        filled = spread_into(table[first], edges, empty[first])[inverse]
        table[empty] = filled[empty]
        lonely = np.flatnonzero(table.sum(1) < 1e-4)
        if len(lonely):  # bagian terpisah tanpa weight sama sekali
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
    """Salin weight satu sisi ke sisi lain menurut posisi cerminnya."""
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
        raise ValueError("Baju ini hanya ada di satu sisi.")
    tree = KDTree(len(giver))
    for n, index in enumerate(giver):
        tree.insert(Vector(co[index]), n)
    tree.balance()
    done = 0
    for index in taker:
        _point, n, distance = tree.find(Vector((-co[index][0], co[index][1], co[index][2])))
        if distance < 0.01:  # bagian asimetris dibiarkan
            table[index] = table[giver[n]][swap]
            done += 1
    set_weights(objects, parts, limit_weights(table), list(order))
    return done


def use_drape_rig(garment, body_collection, base_collection, rounds):
    """Ganti armature baju ke rangka kain. Bagian longgar ikut tulang kain, sisanya badan."""
    rig = armature_of(base_collection)
    bones = {b.name for b in rig.data.bones}
    body_bones = {b.name for o in body_collection.all_objects if o.type == "ARMATURE"
                  for b in o.data.bones}
    cloth = sorted(bones - body_bones)
    if not cloth:
        raise ValueError(f"'{base_collection.name}' tidak punya tulang kain tambahan.")
    objects = body_meshes(garment)
    old = armature_of(garment)
    body = SkinSource(body_collection, bones)
    names = body.names + [n for n in sorted(bones) if n not in body.names]
    body.weights = np.pad(body.weights, ((0, 0), (0, len(names) - len(body.names))))
    drape = SkinSource(base_collection, bones, names)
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


def pose_test(objects, body_collection, repair, limit=0.01, rounds=4):
    """Hitung titik yang menembus di tiap pose; bila diminta, longgarkan baju di situ."""
    joints = cyberpunk_joints(body_collection)
    turn = facing_turn(joints)
    heads = {}
    for obj in body_collection.all_objects:
        if obj.type == "ARMATURE":
            for bone in obj.data.bones:
                heads.setdefault(bone.name, np.array(obj.matrix_world @ bone.head_local))
    skin = SkinSource(body_collection)
    co, tris, parts = pack(objects)
    table, names = garment_weight_table(objects, parts, len(co))
    first, inverse = weld(co)
    start, table = co[first], table[first]
    faces = inverse[tris]
    edges = unique_edges(faces)
    samples = Samples(len(start), edges, faces)
    # Hanya titik yang di luar kulit saat diam yang dinilai.
    outside = skin.surface.signed(samples.at(start))[0] > -1e-4

    scenes = []
    for label, pose in POSES.items():
        posed = Surface.__new__(Surface)
        posed.co = transform(skin_matrices(
            skin.weights, pose_matrices(skin.names, heads, pose, turn)), skin.surface.co)
        posed.tris = skin.surface.tris
        posed.refresh()
        scenes.append((label, posed, skin_matrices(
            table, pose_matrices(names, heads, pose, turn))))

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
    for _ in range(rounds):
        best, size = np.zeros_like(start), np.zeros(len(start))
        for _label, posed, matrices in scenes:
            away, _hit, normal = posed.signed(samples.at(transform(matrices, start + delta)))
            short = np.where(outside & (away > -0.03), np.maximum(0.0005 - away, 0), 0)
            push = samples.to_vertices(normal * short[:, None], short)
            push = np.linalg.solve(matrices[:, :3, :3], push[:, :, None])[:, :, 0]
            length = np.linalg.norm(push, axis=1)
            larger = length > size
            best[larger], size[larger] = push[larger], length[larger]
        delta = delta + smooth(best, edges, 2, 0.35)
        length = np.linalg.norm(delta, axis=1, keepdims=True)
        delta *= np.minimum(1, limit / np.maximum(length, 1e-9))
    after = count(delta)
    if sum(after.values()) >= sum(before.values()):
        return before, before, 0.0
    move_garment(objects, parts, delta[inverse])
    return before, after, float(np.linalg.norm(delta, axis=1).max())


# -------------------------------------------------------------- varian badan

def light_body(surface, limit=16000):
    """Salinan ringan badan untuk pencocokan; Angel punya lebih dari 100 ribu vertex."""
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


def make_variant(collection, source_collection, target_collection, label, settings):
    """Salin baju Cyberpunk dan refit dari satu badan V ke badan V lain."""
    target = Surface(*body_geometry(target_collection))
    check_arms(target, cyberpunk_joints(target_collection), np.eye(3))
    light = Surface(*light_body(Surface(*body_geometry(source_collection))))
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
    move_garment(objects, parts, moved - co)
    if any(o.data.shape_keys for o in objects):
        add_garment_support(objects, target_collection,
                            settings["support_offset"], settings["presses"])
    return new, left


# ------------------------------------------------------------------- tekstur

CHANNELS = (  # (nama keluaran, kata pada nama socket, kata pada nama file)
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


def material_textures(material):
    """Kanal -> gambar. Ikuti kabel node dulu, lalu tebak dari nama file."""
    found, unsure = {}, []
    for channel, path in json.loads(material.get("cp77_maps", "{}")).items():
        if Path(path).is_file():
            image = bpy.data.images.load(path, check_existing=True)
            if channel != "BaseColor":
                image.colorspace_settings.name = "Non-Color"
            found[channel] = image
    if found:
        return found
    tree = getattr(material, "node_tree", None)
    if not tree:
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


def save_texture(image, path, size, flip_green):
    copy = image.copy()
    try:
        width, height = copy.size
        if not width or not height:
            return False
        # WolvenKit menolak ukuran ganjil; pangkat dua aman untuk semua kompresi.
        wanted = [min(size, 2 ** round(np.log2(side))) for side in (width, height)]
        if wanted != [width, height]:
            copy.scale(*wanted)
        width, height = copy.size
        pixels = np.empty(width * height * 4, dtype=np.float32)
        copy.pixels.foreach_get(pixels)
        if flip_green:
            pixels[1::4] = 1 - pixels[1::4]
        out = bpy.data.images.new("cp77_tex", width, height, alpha=True)
        try:
            out.colorspace_settings.name = copy.colorspace_settings.name
            out.pixels.foreach_set(pixels)
            out.file_format = "PNG"
            out.filepath_raw = str(path)
            out.save()
        finally:
            bpy.data.images.remove(out)
        return True
    finally:
        bpy.data.images.remove(copy)


def export_textures(objects, folder, size):
    """Simpan tekstur tiap material. Cyberpunk memakai normal DirectX, DAZ memakai OpenGL."""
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
            for channel, image in sorted(textures.items()):
                path = folder / f"{name}_{channel}.png"
                if save_texture(image, path, size, channel == "Normal"):
                    saved += 1
                    lines.append(f"  {channel}: {path.name}")
                else:
                    lines.append(f"  {channel}: GAGAL dibaca ({image.name})")
            missing = [c for c in ("BaseColor", "Normal", "Roughness") if c not in textures]
            if missing:
                lines.append(f"  belum ada: {', '.join(missing)}")
            if "Opacity" in textures:
                lines.append("  memakai transparansi: metal_base.remt saja tidak cukup")
    return saved, lines


# --------------------------------------------------------------- pemeriksaan

def check_garment(collection, body_collection):
    """Balikan (daftar kesalahan, daftar peringatan)."""
    errors, warnings = [], []
    meshes = [o for o in collection.all_objects if o.type == "MESH"]
    rigs = [o for o in collection.all_objects if o.type == "ARMATURE"]
    if not meshes:
        return ["Koleksi tidak berisi mesh."], warnings
    if len(rigs) != 1:
        errors.append(f"Harus ada tepat satu armature, sekarang {len(rigs)}.")
    bones = {b.name for rig in rigs for b in rig.data.bones}
    numbers, support, size = [], [], 0
    for obj in sorted(meshes, key=lambda o: o.name):
        mesh, name = obj.data, obj.name
        match = re.match(r"submesh_(\d+)_LOD_1(\.\d+)?$", name)
        if match:
            numbers.append(int(match[1]))
        else:
            errors.append(f"{name}: nama harus submesh_00_LOD_1, submesh_01_LOD_1, dst.")
        if not mesh.polygons:
            errors.append(f"{name}: tidak punya face.")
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
                errors.append(f"{name}: UV kosong.")
        else:
            errors.append(f"{name}: tidak punya UV map.")
        if real > MAX_VERTICES:
            errors.append(f"{name}: {real} vertex setelah seam UV, batasnya {MAX_VERTICES}.")
        # Perkiraan: 56 byte per vertex (termasuk GarmentSupport) + 2 byte per indeks.
        size += real * 56 + sum(p.loop_total - 2 for p in mesh.polygons) * 6
        totals = [(sum(g.weight for g in v.groups), sum(g.weight > 0 for g in v.groups))
                  for v in mesh.vertices]
        empty = sum(total < 1e-4 for total, _n in totals)
        if empty:
            errors.append(f"{name}: {empty} vertex tanpa weight.")
        if max(n for _t, n in totals) > MAX_INFLUENCES:
            warnings.append(f"{name}: ada vertex dengan lebih dari {MAX_INFLUENCES} weight.")
        alien = [g.name for g in obj.vertex_groups if g.name not in bones]
        if alien:
            errors.append(f"{name}: vertex group tanpa tulang: {', '.join(alien[:3])}.")
        extra = [m.name for m in obj.modifiers if m.type != "ARMATURE"]
        if extra:
            warnings.append(f"{name}: modifier belum di-apply: {', '.join(extra)}.")
        keys = [k.name for k in mesh.shape_keys.key_blocks] if mesh.shape_keys else []
        support.append(GS_KEY in keys)
        strange = [k for k in keys[1:] if k != GS_KEY]
        if strange:
            warnings.append(f"{name}: shape key diabaikan WolvenKit: {', '.join(strange[:3])}.")
    if size > MAX_BUFFER:
        warnings.append(f"Ukuran mesh sekitar {size / 1e6:.1f} MB. Di atas 1,4 MB, WolvenKit 9.1.1 "
                        "bisa menulis file yang tidak terbaca game; kurangi vertex.")
    if numbers and sorted(numbers) != list(range(len(numbers))):
        errors.append("Nomor submesh tidak urut dari 00 atau ada yang kembar.")
    if any(support) and not all(support):
        errors.append("GarmentSupport hanya ada di sebagian submesh; WolvenKit akan membuangnya.")
    elif not any(support):
        warnings.append("Belum ada GarmentSupport.")
    if body_collection:
        body = Surface(*body_geometry(body_collection))
        co, _tris, _parts = pack([o for o in meshes if o.data.polygons])
        away = body.signed(co)[0]
        inside = int(((away < -1e-4) & (away > -0.02)).sum())
        if inside:
            warnings.append(f"{inside} vertex menembus kulit saat diam.")
    return errors, warnings


def show_report(title, lines):
    """Laporan di Text Editor dan konsol."""
    text = bpy.data.texts.get("CP77 Laporan") or bpy.data.texts.new("CP77 Laporan")
    text.clear()
    text.write("\n".join([title, "=" * len(title), *lines, ""]))
    print(text.as_string())


# -------------------------------------------------------------------- export

def export_garment(context, collection, path):
    meshes = [o for o in collection.all_objects if o.type == "MESH"]
    rig = armature_of(collection)
    if path.exists():
        backup = path.with_suffix(".glb.bak")
        if not backup.exists():
            shutil.copy2(path, backup)
    # Blender memberi akhiran .001 bila namanya kembar; kembalikan sementara.
    renamed = []
    for obj in meshes:
        wanted = re.sub(r"\.\d+$", "", obj.name)
        if wanted != obj.name:
            other, own = bpy.data.objects.get(wanted), obj.name
            if other:
                other.name = "cp77_tukar"
            obj.name = wanted
            renamed.append((obj, own, other, wanted))
    selected, active = list(context.selected_objects), context.view_layer.objects.active
    for obj in selected:
        obj.select_set(False)
    for obj in [*meshes, rig]:
        obj.hide_set(False)
        obj.select_set(True)
    context.view_layer.objects.active = meshes[0]
    try:
        if hasattr(bpy.types, "EXPORT_SCENE_OT_cp77_glb"):
            result = bpy.ops.export_scene.cp77_glb(
                filepath=str(path), limit_selected=True, is_skinned=True, export_poses=False)
            tool = "add-on WolvenKit"
        else:
            result = bpy.ops.export_scene.gltf(
                filepath=str(path), export_format="GLB", use_selection=True, export_yup=True,
                export_skins=True, export_all_influences=True, export_morph=True,
                export_morph_normal=False, export_attributes=True, export_animations=False,
                export_tangents=True, export_materials="PLACEHOLDER", export_apply=False)
            tool = "glTF bawaan Blender"
    finally:
        for obj, own, other, wanted in reversed(renamed):
            obj.name = own
            if other:
                other.name = wanted
        for obj in [*meshes, rig]:
            obj.select_set(False)
        for obj in selected:
            obj.select_set(True)
        context.view_layer.objects.active = active
    if "FINISHED" not in result or not path.is_file():
        raise ValueError("Export gagal. Lihat pesan di System Console.")
    return tool


# ------------------------------------------------------------ script DAZ: kirim

SEND_SCRIPT = r"""// DAZ Studio version 4.x filetype DAZ Script
// Untuk DAZ Studio 4.x dan 6.x.
// CP77 Kirim: kirim baju yang dipakai Genesis ke Blender, lalu ke Cyberpunk 2077.
// Kalau ada baju yang sedang dipilih, hanya itu yang dikirim.
(function () {
    var sTitle = "CP77 Kirim " + %LABEL%;
    var sLauncher = %LAUNCHER%; // file .cmd di folder kiriman (Windows)
    var bTweak = %TWEAK%; // true = buka Blender untuk tweak, false = langsung jadi
    var sBlender = %BLENDER%;
    var sAddon = %ADDON%;
    var sJobs = %JOBS%;
    var sMorph = %MORPH%;
    var oSkip = /eyelash|eyebrow|brows|tear|mouth|eyes|hair|scalp|beard|genital|anatom/i;

    function text(sValue) {
        return "\"" + encodeURI(String(sValue)).replace(/"/g, "%22") + "\"";
    }

    function meshOf(oNode) {
        var oObject = oNode.getObject();
        var oShape = oObject ? oObject.getCurrentShape() : null;
        return oShape && oShape.inherits("DzFacetShape") ? oObject : null;
    }

    function writeVertices(oFile, oGeom) {
        var i, v, aLines = [];
        var nCount = oGeom.getNumVertices();
        for (i = 0; i < nCount; i++) {
            v = oGeom.getVertex(i);
            aLines.push(v.x + "," + v.y + "," + v.z);
        }
        oFile.writeLine("\"vertices\":[" + aLines.join(",\n") + "]");
    }

    function baseGeometry(oNode, oObject) {
        var oLod = oObject.getCurrentShape().getLODControl();
        if (oLod) {
            oLod.setValue(0);
        }
        oObject.forceCacheUpdate(oNode, false);
        return oObject.getCachedGeom();
    }

    function groupName(oGroup) {
        return oGroup.name !== undefined ? oGroup.name : oGroup.getName();
    }

    function writeMaterial(oFile, oShape, sName, sEnd) {
        var i, oProperty, oTexture, aMaps = [];
        var oMaterial = oShape.findMaterial(sName);
        for (i = 0; oMaterial && i < oMaterial.getNumProperties(); i++) {
            oProperty = oMaterial.getProperty(i);
            oTexture = null;
            if (oProperty.inherits("DzImageProperty")) {
                oTexture = oProperty.getValue();
            } else if (oProperty.inherits("DzNumericProperty") && oProperty.isMapped()) {
                oTexture = oProperty.getMapValue();
            }
            if (oTexture && oTexture.getFilename()) {
                aMaps.push(text(oProperty.getLabel()) + ":" + text(oTexture.getFilename()));
            }
        }
        oFile.writeLine("{\"name\":" + text(sName) + ",\"maps\":{" + aMaps.join(",") + "}}" + sEnd);
    }

    function writeItem(oFile, oNode, sEnd) {
        var i, uv, f, bQuad;
        var oObject = meshOf(oNode);
        var oGeom = baseGeometry(oNode, oObject);
        var oUVs = oGeom.getUVs();
        var aUVs = [];
        var aFaces = [];
        oFile.writeLine("{\"label\":" + text(oNode.getLabel()) + ",\"materials\":[");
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

    // Kembalikan semua nilai yang diubah, dari yang terakhir.
    function restore(aRestore) {
        while (aRestore.length) {
            var aLast = aRestore.pop();
            aLast[0].setValue(aLast[1]);
        }
    }

    function send(aRestore) {
        var i, oNode, oObject, oFigure = null, oMorph = null;
        var aAll = [], aPicked = [], aItems, aPose = [], lBones, sJob, oFile, oStart;

        function setFor(oControl, nValue) {
            if (oControl && Math.abs(oControl.getValue() - nValue) > 0.0001) {
                aRestore.push([oControl, oControl.getValue()]);
                oControl.setValue(nValue);
            }
        }

        // ---- cari Genesis yang punya morph badan V
        for (i = 0; i < Scene.getNumNodes() && !oFigure; i++) {
            oNode = Scene.getNode(i);
            oObject = oNode.inherits("DzSkeleton") && !oNode.getFollowTarget() ? meshOf(oNode) : null;
            oMorph = oObject ? oObject.findModifier(sMorph) : null;
            if (oMorph && oMorph.inherits("DzMorph")) {
                oFigure = oNode;
            }
        }
        if (!oFigure) {
            MessageBox.information("Genesis dengan morph " + sMorph + " tidak ada di scene.\n" +
                "Muat Genesis, pakaikan bajunya, lalu jalankan lagi. Kalau Genesis sudah ada, " +
                "muat ulang scene-nya.", sTitle, "&OK");
            return;
        }

        // ---- baju yang dikirim
        for (i = 0; i < Scene.getNumNodes(); i++) {
            oNode = Scene.getNode(i);
            if (!oNode.inherits("DzBone") && oNode.elementID !== oFigure.elementID && oNode.isVisible() &&
                meshOf(oNode) && belongsTo(oNode, oFigure)) {
                if (oNode.isSelected()) {
                    aPicked.push(oNode);
                }
                if (!oSkip.test(oNode.getLabel())) {
                    aAll.push(oNode);
                }
            }
        }
        aItems = aPicked.length ? aPicked : aAll;
        if (!aItems.length) {
            MessageBox.information("Genesis belum memakai baju.", sTitle, "&OK");
            return;
        }

        // ---- bentuk badan V, pose nol
        // Di DAZ Studio 6 daftar ini bukan Array sungguhan, jadi disalin satu per satu.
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
        oObject = meshOf(oFigure);
        for (i = 0; i < oObject.getNumModifiers(); i++) { // lepas morph badan V lain
            oNode = oObject.getModifier(i);
            if (oNode.inherits("DzMorph") && oNode.name.indexOf("CP77_") === 0 && oNode.name !== sMorph) {
                setFor(oNode.getValueChannel(), 0);
            }
        }
        setFor(oMorph.getValueChannel(), 1);

        // ---- tulis kiriman
        sJob = sJobs + "/" + (new Date()).getTime();
        new DzDir(sJobs).mkpath(sJob);
        oFile = new DzFile(sJob + "/scene.json");
        if (!oFile.open(DzFile.WriteOnly)) {
            MessageBox.information("Tidak bisa menulis ke " + sJob, sTitle, "&OK");
            return;
        }
        oFile.writeLine("{\"format\":1,\"morph\":" + text(sMorph) + ",\"figure\":{\"label\":" +
            text(oFigure.getLabel()) + ",");
        writeVertices(oFile, baseGeometry(oFigure, oObject));
        oFile.writeLine("},\"items\":[");
        for (i = 0; i < aItems.length; i++) {
            writeItem(oFile, aItems[i], i < aItems.length - 1 ? "," : "");
        }
        oFile.writeLine("]}");
        oFile.close();
        if (sLauncher) {
            oStart = new DzFile(sJob + "/jalankan.cmd");
            if (oStart.open(DzFile.WriteOnly)) {
                oStart.writeLine("@call \"%~dp0..\\" + sLauncher + "\" \"%~dp0.\"");
                oStart.close();
            }
        }
        restore(aRestore);
        launch(sJob);
    }

    // ---- jalankan Blender, terpisah dari DAZ Studio
    function started(aArguments) {
        try {
            oProcess = new DzProcess(aArguments);
            return oProcess.start() !== false;
        } catch (oError) {
            return false;
        }
    }

    function launch(sJob) {
        if (sLauncher && started(["cmd.exe", "/c", (sJob + "/jalankan.cmd").replace(/\//g, "\\")])) {
            return;
        }
        if (started(bTweak ?
            [sBlender, "--python", sAddon, "--", "--job", sJob, "--tweak"] :
            [sBlender, "-b", "--python", sAddon, "--", "--job", sJob])) {
            return;
        }
        MessageBox.information("Baju sudah terkirim, tetapi Blender tidak bisa dijalankan dari sini.\n" +
            "Buka Blender, tab CP77 DAZ, lalu klik Buka kiriman terakhir.", sTitle, "&OK");
    }

    function report(oError) {
        var sText = "Versi DAZ Studio: " + App.versionString + "\n" + oError + "\n" +
            (oError.stack ? oError.stack : "baris " + oError.lineNumber);
        var oLog = new DzFile(sJobs + "/galat_daz.txt");
        if (oLog.open(DzFile.WriteOnly)) {
            oLog.writeLine(sText);
            oLog.close();
        }
        MessageBox.warning("Pengiriman berhenti. Pose dan bentuk sudah dikembalikan.\n\n" + sText +
            "\n\nCatatan: " + sJobs + "/galat_daz.txt", sTitle, "&OK");
    }

    var oProcess = null;
    var aChanged = [];
    try {
        send(aChanged);
        restore(aChanged);
    } catch (oError) {
        restore(aChanged);
        report(oError);
    }
})();
"""


# -------------------------------------------------------------- persiapan sekali

def config_folder():
    folder = Path(bpy.utils.user_resource("CONFIG", path="cp77_bridge", create=True))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def read_config():
    path = config_folder() / "config.json"
    if not path.is_file():
        raise ValueError("Belum disiapkan. Klik 'Siapkan' dulu di Blender.")
    return json.loads(path.read_text(encoding="utf-8"))


def write_config(config):
    (config_folder() / "config.json").write_text(
        json.dumps(config, indent=1), encoding="utf-8")


def default_output():
    documents = HOME / "Documents"
    return (documents if documents.is_dir() else HOME) / "CP77 Baju"


def daz_libraries():
    """Folder library DAZ dari registry Windows dan lokasi bawaan."""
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

        scan(r"Software\DAZ", 3)  # Studio4, Studio6, dan versi berikutnya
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
    """Figure yang akan diberi morph. AUTO = semua Genesis perempuan dan Genesis 9 yang ada."""
    if settings.figure != "AUTO":
        return [find_figure(settings)]
    given = Path(bpy.path.abspath(settings.library)) if settings.library else None
    if given and given.name.lower() == "data":
        given = given.parent
    libraries = [given] if given else daz_libraries()
    out = {}
    for library in libraries:
        for relative, label in FIGURES:
            if label.endswith(" Male"):
                continue
            for vendor in ("DAZ 3D", "Daz 3D"):
                path = library / "data" / vendor / relative
                if path.is_file():
                    out.setdefault(label, path)
    if not out:
        raise ValueError("Genesis tidak ditemukan. Isi 'Library DAZ' dengan folder yang berisi "
                         "'data' dan 'People'.")
    return list(out.values())


def save_body(collection, name):
    path = config_folder() / f"{name}.blend"
    bpy.data.libraries.write(str(path), {collection}, compress=True)
    return {"file": str(path), "collection": collection.name}


def body_profile(config, name):
    profile = config.get("bodies", {}).get(name)
    if not profile:
        raise ValueError(f"Badan '{name}' belum disiapkan. Buka langkah 1 di Blender.")
    return profile


def load_body(entry):
    stamp = f"{entry['file']}|{Path(entry['file']).stat().st_mtime}"
    for collection in bpy.context.scene.collection.children:
        if collection.get("cp77_body") == stamp and body_meshes(collection):
            return collection
    with bpy.data.libraries.load(entry["file"], link=False) as (source, target):
        target.collections = [n for n in source.collections if n == entry["collection"]]
    if not target.collections or not target.collections[0]:
        raise ValueError("Data badan rusak. Klik 'Siapkan' lagi di Blender.")
    collection = target.collections[0]
    collection["cp77_body"] = stamp
    bpy.context.scene.collection.children.link(collection)
    bpy.context.view_layer.update()
    return collection


def template_mesh(paths):
    """Cari .mesh pasangan .glb di proyek WolvenKit (source/raw dan source/archive)."""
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


def prepare(settings, paths, cli):
    """Siapkan satu badan V: morph, data badan, dan script DAZ. Badan lain tidak tersentuh."""
    figures = figure_paths(settings)
    shapes, lines, roots = {}, [], []
    key = safe_name(settings.label)
    for path in figures:
        genesis = Genesis(path)
        delta, own, shifts, matched, gap, head, note = build_morph(genesis, settings.body)
        write_morph(path, genesis, delta, settings.label)
        slider = write_morph(path, genesis, own, settings.label, shifts)
        lines.append(f"Slider 'CP77 {settings.label}': {slider}")
        if head:
            slider = write_morph(path, genesis, head[0], settings.label, head[1], "Kepala")
            lines.append(f"Slider 'CP77 {settings.label} Kepala': {slider}")
        if note:
            lines.append(f"{path.stem}: {note}")
        shapes[path.stem] = (genesis.co + delta).astype(np.float32)
        shapes[path.stem + "_tris"] = genesis.tris.astype(np.int32)
        root = library_root(path)
        if root not in roots:
            roots.append(root)
        lines.append(f"{path.stem}: selisih {gap.mean() * 1000:.1f} mm, {matched.mean():.0%} cocok")
    folder = config_folder()
    np.savez_compressed(folder / f"genesis_{key}.npz", **shapes)
    try:
        config = read_config()
    except ValueError:
        config = {}
    config.setdefault("bodies", {})
    config.update(settings.tuning())
    jobs = folder / "kiriman"
    jobs.mkdir(exist_ok=True)
    twin = template_mesh(paths)
    template = folder / f"template_{key}.mesh"
    if twin:
        shutil.copy2(twin, template)
    config["bodies"][key] = {
        "label": settings.label, "code": safe_name(settings.code).lower(),
        "body": save_body(settings.body, f"badan_{key}"),
        "genesis": str(folder / f"genesis_{key}.npz"), "template": str(template) if twin else "",
        "roots": [str(root) for root in roots], "morph": f"CP77_{key}{SEND}",
    }
    config["script_version"] = list(bl_info["version"])
    config.update({"jobs": str(jobs), "cli": cli})
    write_config(config)
    Path(config["output"]).mkdir(parents=True, exist_ok=True)
    lines += [f"Script DAZ: {p}" for p in write_send_scripts(key, config["bodies"][key], jobs, roots)]
    lines.append(f"Badan yang siap: {', '.join(config['bodies'])}")
    return lines


def write_send_scripts(key, body, jobs, roots):
    """Tulis script CP77 Kirim untuk satu badan ke setiap library DAZ."""
    written = []
    for tweak in (True, False):
        values = {"BLENDER": Path(bpy.app.binary_path).as_posix(),
                  "ADDON": Path(__file__).resolve().as_posix(), "JOBS": Path(jobs).as_posix(),
                  "MORPH": body.get("morph", f"CP77_{key}"), "LABEL": body["label"], "TWEAK": tweak,
                  "LAUNCHER": write_launcher(Path(jobs), tweak) if os.name == "nt" else ""}
        text = SEND_SCRIPT
        for name, value in values.items():
            text = text.replace(f"%{name}%", json.dumps(value))
        for root in roots:
            name = f"CP77 Kirim {key}" + ("" if tweak else " (langsung jadi)")
            target = Path(root) / "Scripts" / "CP77" / f"{name}.dsa"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
            written.append(target)
    return written


def refresh_scripts():
    """Setelah add-on berganti versi, perbarui script DAZ untuk badan yang sudah disiapkan."""
    try:
        config = read_config()
        if config.get("script_version") == list(bl_info["version"]):
            return
        for key, body in config.get("bodies", {}).items():
            roots = [r for r in body.get("roots", []) if Path(r).is_dir()]
            write_send_scripts(key, body, config["jobs"], roots)
        config["script_version"] = list(bl_info["version"])
        write_config(config)
    except (ValueError, OSError, KeyError) as error:
        print(f"[CP77] Script DAZ belum diperbarui: {error}")


def write_launcher(jobs, tweak):
    """File .cmd yang membuka Blender lepas dari proses DAZ Studio."""
    name = "Blender tweak.cmd" if tweak else "Blender langsung.cmd"
    blender, addon = (str(p).replace("%", "%%") for p in (
        Path(bpy.app.binary_path), Path(__file__).resolve()))
    start = f'start "CP77" "{blender}"' if tweak else f'start "CP77" /min "{blender}" -b'
    line = f'{start} --python "{addon}" -- --job "%~1"' + (" --tweak" if tweak else "")
    (jobs / name).write_bytes(f"@echo off\r\nchcp 65001 >nul\r\n{line}\r\n".encode("utf-8"))
    return name


# --------------------------------------------------------------- proses kiriman

MAP_LABELS = (  # label properti material DAZ -> kanal; urutan menentukan prioritas
    ("BaseColor", ("diffuse color", "base color")), ("Normal", ("normal map",)),
    ("Roughness", ("glossy roughness", "lobe 1 roughness", "diffuse roughness")),
    ("Metalness", ("metallic weight", "metallicity")),
    ("Opacity", ("cutout opacity", "opacity strength")),
    ("Bump", ("base bump", "bump strength", "displacement strength")),
)


def decode(value):
    return unquote(value)


def build_item(item, fix):
    """Objek Blender dari satu baju kiriman DAZ, dalam frame menghadap -Y."""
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
        raise ValueError(f"{label}: tidak punya permukaan.")
    mesh.from_pydata(fix(co).tolist(), [], faces)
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
        material["cp77_maps"] = json.dumps(chosen)
        material["cp77_name"] = decode(entry["name"])  # tanpa akhiran .001 dari Blender
        mesh.materials.append(material)
    if mesh.materials:
        mesh.polygons.foreach_set("material_index", np.clip(slots, 0, len(mesh.materials) - 1))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    mesh.update()
    obj = bpy.data.objects.new(label, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def shape_correction(figure, shapes):
    """Bandingkan Genesis kiriman dengan bentuk V yang seharusnya.

    Selisih kecil (karakter atau morph lain masih aktif) dikoreksi ke bajunya juga.
    """
    actual = daz_to_blender(np.array(figure["vertices"], dtype=float).reshape(-1, 3))
    with np.load(shapes, allow_pickle=False) as data:
        options = [k for k in data.files
                   if not k.endswith("_tris") and len(data[k]) == len(actual)]
        if not options:
            raise ValueError("Genesis di scene bukan yang disiapkan, atau tidak di Base "
                             "Resolution. Klik 'Siapkan' lagi bila kamu memakai figure lain.")
        best = min(options, key=lambda k: np.linalg.norm(data[k] - actual, axis=1).mean())
        wanted, tris = data[best].astype(float), data[best + "_tris"].astype(np.int64)
    off = wanted - actual
    size = np.linalg.norm(off, axis=1)
    far = float(np.percentile(size, 95))
    if far > 0.08:
        raise ValueError(f"Bentuk Genesis meleset {far * 100:.0f} cm dari badan V. Lepaskan pose "
                         "dan morph karakter (Zero Figure), lalu kirim lagi.")
    if far < 0.0005:
        return (lambda co: co), None
    surface = Surface(actual, tris)
    off = off[weld(actual)[0]]

    def fix(co):
        _hit, corner, bary, _normal = surface.closest(co)
        return co + (off[corner] * bary[:, :, None]).sum(1)

    return fix, (f"Genesis memakai morph lain (selisih sampai {far * 1000:.0f} mm); "
                 "bajunya sudah dikoreksi.")


def import_mesh(config, template, glb):
    """Isi salinan template .mesh dengan .glb lewat WolvenKit.CLI."""
    if not config.get("cli") or not template:
        return None
    if not Path(config["cli"]).is_file() or not Path(template).is_file():
        return None
    mesh = glb.with_suffix(".mesh")
    shutil.copy2(template, mesh)
    before = mesh.read_bytes()
    run = subprocess.run(
        [config["cli"], "import", str(glb), "-o", str(glb.parent), "--keep"],
        capture_output=True, text=True, errors="replace", check=False)
    if run.returncode or mesh.read_bytes() == before:
        mesh.unlink()
        tail = (run.stdout + run.stderr).strip().splitlines()[-1:] or ["tanpa pesan"]
        return f"  .mesh gagal dibuat otomatis: {tail[0][:200]}"
    return f"  {mesh.name}"


DEFAULTS = {"repair": True, "repair_limit": 0.01, "textures": True, "all_bodies": False}


def open_item(item, fix, body, key, options):
    """Baju kiriman DAZ -> koleksi Cyberpunk yang siap di-tweak."""
    obj = build_item(item, fix)
    name = safe_name(obj.name)
    garment, info = convert_garments([obj], body, body, {**options, "support": False})
    bpy.data.objects.remove(obj)
    garment["cp77_auto"] = True
    garment["cp77_item"] = name
    garment["cp77_body_key"] = key
    before, after, _moved = pose_test(
        body_meshes(garment), body, options["repair"], options["repair_limit"])
    lines = [f"  {info['parts']} submesh, {info['after']} vertex, "
             f"{info['inside']} titik menembus saat diam, {sum(after.values())} saat bergerak "
             f"(tadinya {sum(before.values())})"]
    return garment, lines


def finish_item(garment, body, config, folder):
    """Rapikan, buat GarmentSupport dan tekstur, lalu export. Balikan (laporan, berhasil)."""
    options = {**DEFAULTS, **config["options"]}
    key = garment["cp77_body_key"]
    profile = body_profile(config, key)
    name = garment.get("cp77_item") or re.sub("_CP77.*$", "", garment.name)
    target = folder / name
    target.mkdir(parents=True, exist_ok=True)
    objects = body_meshes(garment)
    lines, good = [], True
    filled = tidy_weights(objects, {b.name for b in armature_of(garment).data.bones})
    if filled:
        lines.append(f"  {filled} vertex tanpa weight diisi dari tetangganya")
    if options["support"]:
        add_garment_support(objects, body, options["support_offset"], options["presses"])
    for number, part in enumerate(objects):
        slots = part.data.materials
        material = slots[0].get("cp77_name", slots[0].name) if slots and slots[0] else "-"
        lines.append(f"  submesh_{number:02d} = material {material}")
    if options["textures"]:
        saved, notes = export_textures(objects, target / "tekstur", config["texture_size"])
        lines.append(f"  {saved} tekstur")
        lines += [f"  {line}" for line in notes if "belum ada" in line or "transparan" in line]
    outputs = [(profile["code"], garment, body, profile["template"])]
    if options["all_bodies"]:
        for other_key, other in config["bodies"].items():
            if other_key == key:
                continue
            other_body = load_body(other["body"])
            made, left = make_variant(garment, body, other_body, other["code"], options)
            made["cp77_variant"] = True
            other_body.hide_viewport = True
            lines.append(f"  versi {other['label']}: {left} titik menembus")
            outputs.append((other["code"], made, other_body, other["template"]))
    for code, collection, shape, template in outputs:
        errors, warnings = check_garment(collection, shape)
        lines += [f"  Peringatan ({code}): {w}" for w in warnings]
        if errors:
            good = False
            lines += [f"  KESALAHAN ({code}): {e}" for e in errors]
            continue
        path = target / f"{name}_{code}.glb"
        export_garment(bpy.context, collection, path)
        lines.append(f"  {path.name}")
        if garment.get("cp77_drape"):  # rangkanya lain, template badan tidak cocok
            lines.append("  memakai rangka kain: impor ke salinan .mesh rangka kainnya")
            continue
        result = import_mesh(config, template, path)
        if result:
            lines.append(result)
        if collection is not garment:
            collection.hide_viewport = True
    return lines, good


def result_folder(config):
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H.%M.%S")
    folder = Path(config["output"]) / stamp
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def clear_start_scene():
    """Buang kubus bawaan bila Blender baru dibuka."""
    cube = bpy.data.objects.get("Cube")
    if cube and not bpy.data.filepath and len(bpy.data.objects) <= 3:
        bpy.data.objects.remove(cube)


def keep_recent(jobs, count=10):
    """Simpan beberapa kiriman terakhir agar bisa diproses ulang tanpa DAZ."""
    found = sorted((p.parent for p in Path(jobs).glob("*/scene.json")),
                   key=lambda p: (p / "scene.json").stat().st_mtime)
    for old in found[:-count]:
        shutil.rmtree(old, ignore_errors=True)


def finished(path):
    """Kiriman yang terputus di tengah tidak berakhir dengan ']}'."""
    with open(path, "rb") as handle:
        handle.seek(max(path.stat().st_size - 16, 0))
        return handle.read().rstrip().endswith(b"]}")


def open_job(job):
    """Buka kiriman DAZ untuk di-tweak. Balikan (koleksi baju, badan, laporan, gagal)."""
    config = read_config()
    data = json.loads((Path(job) / "scene.json").read_text(encoding="utf-8"))
    key = re.sub("^CP77_", "", decode(data["morph"]))
    if key not in config.get("bodies", {}):
        key = key.removesuffix(SEND)
    profile = body_profile(config, key)
    options = {**DEFAULTS, **config["options"]}
    for old in bpy.data.collections:
        if old.get("cp77_auto") or old.get("cp77_body"):
            old.hide_viewport = True  # disembunyikan, tidak dihapus
    fix, note = shape_correction(data["figure"], profile["genesis"])
    lines, garments, failed = [note] if note else [], [], 0
    body = load_body(profile["body"])
    body.hide_viewport = False
    for number, item in enumerate(data["items"], 1):
        label = decode(item["label"])
        print(f"[CP77] {number}/{len(data['items'])} {label} ...", flush=True)
        lines.append(label)
        try:
            garment, notes = open_item(item, fix, body, key, options)
            garments.append(garment)
            lines += notes
        except Exception as error:  # satu baju gagal tidak menghentikan yang lain
            failed += 1
            lines.append(f"  GAGAL: {error}")
            if not isinstance(error, ValueError):
                lines += [f"    {line}" for line in traceback.format_exc().splitlines()]
    if hasattr(bpy.context.scene, "cp77_bridge"):
        settings = bpy.context.scene.cp77_bridge
        settings.body = body
        if garments:
            settings.garment = garments[-1]
    keep_recent(config["jobs"])
    return garments, body, lines, failed


def write_report(folder, lines, done, failed):
    text = "\n".join([f"CP77 DAZ Bridge: {done} berhasil, {failed} gagal", "", *lines, ""])
    (folder / "LAPORAN.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)


def finish_all(garments, body, config):
    folder, lines, done, failed = result_folder(config), [], 0, 0
    for garment in garments:
        lines.append(garment.get("cp77_item", garment.name))
        try:
            notes, good = finish_item(garment, body, config, folder)
            lines += notes
            done, failed = done + good, failed + (not good)
        except Exception as error:
            failed += 1
            lines.append(f"  GAGAL: {error}")
            if not isinstance(error, ValueError):
                lines += [f"    {line}" for line in traceback.format_exc().splitlines()]
    return folder, lines, done, failed


def run_job(job):
    """Jalur langsung jadi: buka, rapikan, export, tanpa jendela Blender."""
    config = read_config()
    try:
        garments, body, opened, failed = open_job(job)
        folder, lines, done, more = finish_all(garments, body, config)
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / "edit.blend"), copy=True)
        lines, failed = opened + ["", "Export"] + lines, failed + more
    except (ValueError, OSError, KeyError) as error:
        folder, lines, done, failed = result_folder(config), [f"GAGAL: {error}"], 0, 1
    write_report(folder, lines, done, failed)
    return folder, done, failed


def open_folder(folder):
    if hasattr(os, "startfile"):
        os.startfile(folder)  # hanya ada di Windows


def command_line():
    """Dipanggil script DAZ: blender [-b] --python file_ini.py -- --job folder [--tweak]"""
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if "--job" not in arguments:
        return False
    job = arguments[arguments.index("--job") + 1]
    if "--tweak" not in arguments:
        folder, _done, _failed = run_job(job)
        open_folder(folder)
        return True
    if not hasattr(bpy.types, "CP77_PT_bridge_morph"):
        register()

    def start():  # tunggu sampai jendela Blender siap
        bpy.ops.cp77bridge.open_job(job=job)

    bpy.app.timers.register(start, first_interval=0.5)
    return True


# ------------------------------------------------------------------ antarmuka

FIGURES = (
    ("Genesis 8/Female/Genesis8Female.dsf", "Genesis 8 Female"),
    ("Genesis 8/Male/Genesis8Male.dsf", "Genesis 8 Male"),
    ("Genesis 8/Female 8_1/Genesis8_1Female.dsf", "Genesis 8.1 Female"),
    ("Genesis 8/Male 8_1/Genesis8_1Male.dsf", "Genesis 8.1 Male"),
    ("Genesis 9/Base/Genesis9.dsf", "Genesis 9"),
    ("Genesis 3/Female/Genesis3Female.dsf", "Genesis 3 Female"),
    ("Genesis 3/Male/Genesis3Male.dsf", "Genesis 3 Male"),
)


def find_figure(settings):
    if settings.figure == "CUSTOM":
        path = Path(bpy.path.abspath(settings.figure_file))
        if not path.is_file():
            raise ValueError("Pilih file figure .dsf.")
        return path
    addon = bpy.context.preferences.addons.get(__name__)
    if addon and not settings.library:
        settings.library = addon.preferences.library
    root = Path(bpy.path.abspath(settings.library)) if settings.library else None
    if not root or not root.is_dir():
        raise ValueError("Isi dulu folder library DAZ.")
    if root.name.lower() == "data":
        root = root.parent
    for vendor in ("Daz 3D", "DAZ 3D", "daz 3d"):
        path = root / "data" / vendor / settings.figure
        if path.is_file():
            if addon:
                addon.preferences.library = settings.library
            return path
    raise ValueError(f"{Path(settings.figure).name} tidak ada di library ini. "
                     "Cek folder library, atau pilih 'File lain'.")


TUNING = ("budget", "split", "push", "gap", "weights", "weight_smooth", "support",
          "support_offset", "presses", "repair", "repair_limit", "textures", "texture_size",
          "output", "all_bodies")
_loading = False


def save_tuning(settings, _context=None):
    """Simpan setelan setiap kali diubah, supaya kiriman DAZ memakai nilai yang sama."""
    if _loading:
        return
    try:
        config = read_config()
    except (ValueError, OSError):
        return  # belum disiapkan; nilainya ikut tersimpan saat Siapkan
    tuning = settings.tuning()
    if not settings.output:
        tuning["output"] = config.get("output") or tuning["output"]
    config.update(tuning)
    write_config(config)


def load_tuning(scene):
    """Isi panel dengan setelan tersimpan."""
    global _loading
    try:
        config = read_config()
    except (ValueError, OSError):
        return
    saved = {**config.get("options", {}), "output": config.get("output", ""),
             "texture_size": str(config.get("texture_size", 2048))}
    _loading = True
    try:
        for name in TUNING:
            if name in saved:
                try:
                    setattr(scene.cp77_bridge, name, saved[name])
                except (TypeError, ValueError):
                    continue  # nilai dari versi lama
    finally:
        _loading = False


@bpy.app.handlers.persistent
def on_load(_file=None):
    for scene in bpy.data.scenes:
        load_tuning(scene)


def first_load():
    on_load()
    if bpy.app.background:
        return
    refresh_scripts()
    preferences = addon_preferences()
    if preferences and preferences.auto_check and preferences.repo and bpy.app.online_access:
        threading.Thread(target=check_quietly, args=(preferences.repo,), daemon=True).start()
        bpy.app.timers.register(show_update, first_interval=2)


# -------------------------------------------------------------------- update

UPDATE = {"version": None, "busy": False, "installed": False}


def repo_name(value):
    """'nama/repo' dari isian atau dari alamat GitHub lengkap."""
    match = re.fullmatch(
        r"(?:https?://)?(?:www\.)?(?:github\.com/)?([\w.-]+)/([\w.-]+?)(?:\.git)?/?",
        value.strip())
    if not match:
        raise ValueError("Isi Repo GitHub di Preferences add-on, misalnya nama/cp77-daz-bridge.")
    return f"{match[1]}/{match[2]}"


def fetch_release(repo):
    """Ambil add-on dari repo dan pastikan isinya utuh. Balikan (versi, isi)."""
    url = f"https://raw.githubusercontent.com/{repo_name(repo)}/HEAD/cp77_daz_bridge.py"
    request = urllib.request.Request(url, headers={"User-Agent": "CP77-DAZ-Bridge"})
    try:
        with urllib.request.urlopen(request, timeout=20) as answer:
            data = answer.read(8_000_000)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise ValueError("cp77_daz_bridge.py tidak ada di repo itu. Pastikan repo-nya publik "
                             "dan file-nya di folder paling atas.") from None
        raise ValueError(f"GitHub menjawab {error.code}. Coba lagi nanti.") from None
    except OSError as error:
        raise ValueError(f"Tidak bisa menghubungi GitHub: {error}") from None
    try:
        tree = ast.parse(data.decode("utf-8"))
        info = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and getattr(n.targets[0], "id", "") == "bl_info")
        if info["name"] != bl_info["name"] or not data.rstrip().endswith(b"register()"):
            raise ValueError
        return tuple(info["version"]), data
    except (ValueError, SyntaxError, StopIteration, KeyError, TypeError):
        raise ValueError("File di repo rusak atau bukan add-on ini. Tidak ada yang diubah.") from None


def check_quietly(repo):  # berjalan di thread lain, jadi tidak menyentuh bpy
    UPDATE["busy"] = True
    try:
        version, _data = fetch_release(repo)
        UPDATE["version"] = version if version > bl_info["version"] else None
    except ValueError as error:
        print(f"[CP77] Cek update: {error}")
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
        layout.label(text="Update terpasang. Mulai ulang Blender.", icon="CHECKMARK")
    elif UPDATE["version"]:
        layout.operator("cp77bridge.update", icon="IMPORT",
                        text=f"Pasang versi {version_text(UPDATE['version'])}")


def addon_preferences():
    addon = bpy.context.preferences.addons.get(__name__)
    return addon.preferences if addon else None


class CP77BridgePreferences(bpy.types.AddonPreferences):
    bl_idname = __name__

    cli: StringProperty(
        name="WolvenKit.CLI.exe", subtype="FILE_PATH",
        description="Opsional: supaya .mesh langsung jadi tanpa klik Import di WolvenKit")
    game: StringProperty(name="Folder Cyberpunk 2077", subtype="DIR_PATH")
    library: StringProperty(
        name="Library DAZ", subtype="DIR_PATH", description="Dipakai otomatis di file baru")
    repo: StringProperty(
        name="Repo GitHub", default="idnayar/cp77_daz_bridge",
        description="Repo publik berisi cp77_daz_bridge.py, misalnya nama/repo")
    auto_check: BoolProperty(
        name="Cek update saat Blender dibuka", default=True,
        description="Hanya memberi tahu. Update baru dipasang setelah tombolnya diklik")

    def draw(self, _context):
        box = self.layout.box()
        box.prop(self, "repo")
        row = box.row()
        row.prop(self, "auto_check")
        row.operator("cp77bridge.update", icon="FILE_REFRESH")
        draw_update(box)
        self.layout.prop(self, "library")
        self.layout.label(text="Opsional: baca dan tulis .mesh secara otomatis")
        self.layout.prop(self, "cli")
        self.layout.prop(self, "game")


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


class CP77BridgeSettings(bpy.types.PropertyGroup):
    body: PointerProperty(
        name="Badan V", type=bpy.types.Collection,
        description="Koleksi badan Cyberpunk: vanilla atau badan mod")
    library: StringProperty(
        name="Library DAZ", subtype="DIR_PATH",
        description="Folder yang berisi 'data', 'People', dan 'Scripts'")
    output: StringProperty(
        name="Folder hasil", subtype="DIR_PATH",
        description="Kosong = Documents/CP77 Baju", update=save_tuning)
    figure: EnumProperty(
        name="Figure",
        items=[("AUTO", "Semua Genesis perempuan", "Termasuk Genesis 9")] + [(path, label, "") for path, label in FIGURES]
        + [("CUSTOM", "File lain", "Pilih .dsf sendiri")],
        default=FIGURES[0][0])
    figure_file: StringProperty(name="File .dsf", subtype="FILE_PATH")
    garment: PointerProperty(
        name="Baju aktif", type=bpy.types.Collection,
        description="Koleksi baju hasil konversi yang sedang dikerjakan")
    other_body: PointerProperty(
        name="Badan lain", type=bpy.types.Collection,
        description="Badan V lain sebagai tujuan varian, mis. vanilla")
    variant: StringProperty(
        name="Nama varian", default="base_body",
        description="Nilai badan untuk ArchiveXL, mis. base_body, ebb, lush")
    separate: BoolProperty(
        name="Tiap objek jadi baju sendiri", default=False,
        description="Aktifkan untuk mengonversi banyak baju sekaligus")
    weights: EnumProperty(name="Weight dari", items=[
        ("AUTO", "Otomatis", "Badan V, dengan bagian longgar dihaluskan seperti rok"),
        ("BASE", "Baju dasar", "Untuk baju yang bentuknya mirip baju dasar, rok, dan mantel"),
        ("BODY", "Badan V", "Untuk baju ketat; mengikuti gerak kulit paling dekat")], update=save_tuning)
    weight_smooth: IntProperty(
        name="Haluskan weight", default=3, min=0, max=200,
        description="3 untuk baju ketat, 40 atau lebih untuk rok", update=save_tuning)
    support: BoolProperty(name="Buat GarmentSupport", default=True, update=save_tuning)
    support_offset: FloatProperty(
        name="Offset GS", default=0.0005, min=0, max=0.01, precision=4, subtype="DISTANCE", update=save_tuning)
    presses: BoolProperty(
        name="Menggencet baju di bawahnya", default=True,
        description="Matikan untuk jaket terbuka agar kulit tidak muncul di baliknya", update=save_tuning)
    texture_size: EnumProperty(name="Ukuran tekstur maks.", default="2048", items=[
        (s, s, "") for s in ("1024", "2048", "4096")], update=save_tuning)
    label: StringProperty(name="Nama morph", default="Angel")
    base: PointerProperty(
        name="Baju dasar", type=bpy.types.Collection,
        description="Opsional. Baju Cyberpunk yang .mesh-nya akan ditimpa; kosong = pakai rangka badan V")
    budget: IntProperty(
        name="Maks. vertex", default=16000, min=1000, max=400000,
        description="Jumlah seluruh baju; kelebihannya dikurangi dengan Decimate", update=save_tuning)
    split: BoolProperty(name="Pisah per material", default=True, update=save_tuning)
    push: BoolProperty(name="Dorong keluar dari kulit", default=True, update=save_tuning)
    gap: FloatProperty(
        name="Jarak minimum", default=0.001, min=0, max=0.02, precision=4, subtype="DISTANCE", update=save_tuning)
    repair: BoolProperty(
        name="Perbaiki clipping saat bergerak", default=True,
        description="Longgarkan baju di titik yang menembus pada lima pose uji", update=save_tuning)
    repair_limit: FloatProperty(
        name="Longgar maks.", default=0.01, min=0.001, max=0.05, precision=4,
        subtype="DISTANCE", description="Batas pergeseran saat memperbaiki clipping", update=save_tuning)
    textures: BoolProperty(name="Simpan tekstur", default=True, update=save_tuning)
    all_bodies: BoolProperty(
        name="Buat untuk semua badan yang disiapkan", default=False, update=save_tuning,
        description="Baju juga di-refit ke setiap badan lain dari langkah 1")
    code: StringProperty(
        name="Kode badan", default="angel",
        description="Nilai {body} ArchiveXL dan akhiran nama file; vanilla = base_body")
    only_selected: BoolProperty(
        name="Hanya vertex terpilih", default=False,
        description="Auto weight dan Haluskan hanya mengubah vertex yang dipilih di Edit Mode")
    pose: EnumProperty(
        name="Pose", update=change_pose,
        items=[("diam", "Diam", "")] + [(p, p.capitalize(), "") for p in POSES],
        description="Lihat baju bergerak. Kembali ke Diam otomatis saat export")

    def options(self):
        return {"budget": self.budget, "split": self.split, "push": self.push, "gap": self.gap,
                "weights": self.weights, "weight_smooth": self.weight_smooth,
                "support": self.support, "support_offset": self.support_offset,
                "presses": self.presses, "repair": self.repair,
                "repair_limit": self.repair_limit, "textures": self.textures,
                "all_bodies": self.all_bodies}

    def tuning(self):
        output = bpy.path.abspath(self.output) if self.output else str(default_output())
        return {"options": self.options(), "texture_size": int(self.texture_size),
                "output": output}

    def active_garment(self):
        if not self.garment or not body_meshes(self.garment):
            raise ValueError("Pilih 'Baju aktif', yaitu koleksi hasil konversi.")
        return self.garment, body_meshes(self.garment)


class BridgeOperator:
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        context.view_layer.update()
        try:
            message = self.work(context, context.scene.cp77_bridge)
        except (ValueError, OSError, json.JSONDecodeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, message)
        return {"FINISHED"}


class CP77_OT_bridge_update(bpy.types.Operator):
    bl_idname = "cp77bridge.update"
    bl_label = "Cek dan pasang update"
    bl_description = "Ambil versi terbaru dari repo GitHub di Preferences. Versi lama disimpan"

    def execute(self, _context):
        preferences = addon_preferences()
        try:
            if not bpy.app.online_access:
                raise ValueError("Aktifkan 'Allow Online Access' di Preferences > System dulu.")
            version, data = fetch_release(preferences.repo if preferences else "")
            if version <= bl_info["version"]:
                self.report({"INFO"}, f"Sudah versi terbaru ({version_text(bl_info['version'])}).")
                return {"FINISHED"}
            target = Path(__file__).resolve()
            old = version_text(bl_info["version"])
            shutil.copy2(target, config_folder() / f"cadangan_{old}.py")
            fresh = target.with_suffix(".baru")
            fresh.write_bytes(data)
            os.replace(fresh, target)
        except (ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        UPDATE["installed"] = True
        self.report({"INFO"}, f"Versi {version_text(version)} terpasang. Mulai ulang Blender.")
        return {"FINISHED"}


def exported_glb(mesh):
    """Hasil export WolvenKit dari .mesh ini: di folder raw proyek atau di sebelahnya."""
    options = [mesh.with_suffix(".glb")]
    parts = list(mesh.parts)
    for n in range(len(parts) - 2, 0, -1):
        if parts[n].lower() == "archive":
            options.insert(0, Path(*parts[:n], "raw", *parts[n + 1:]).with_suffix(".glb"))
            break
    return next((p for p in options if p.is_file()), None)


def wolvenkit_cli(value):
    """Balikan (path, masalah). Folder juga diterima, asal berisi WolvenKit.CLI.exe."""
    if not value.strip():
        return None, "WolvenKit.CLI.exe belum diisi di Preferences add-on."
    path = Path(bpy.path.abspath(value.strip().strip('"')))
    if path.is_dir():
        path = path / "WolvenKit.CLI.exe"
    if path.name.lower() == "wolvenkit.exe":
        return None, ("yang diisi WolvenKit.exe (aplikasi biasa). Yang dibutuhkan "
                      "WolvenKit.CLI.exe, unduhan terpisah bernama WolvenKit.Console.")
    if not path.is_file():
        return None, f"WolvenKit.CLI.exe tidak ditemukan di {path}."
    return path, ""


def game_folder(value):
    """Folder game dari Preferences, atau dicari di lokasi Steam, GOG, dan Epic."""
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


class BodyFiles(BridgeOperator):
    """Pemilih file badan, dipakai bersama oleh beberapa tombol."""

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
            raise ValueError("File tidak ditemukan.")
        paths = [self.to_glb(context, p) if p.suffix.lower() == ".mesh" else p for p in paths]
        paths = list(dict.fromkeys(paths))  # .mesh dan .glb yang sama tidak dobel
        before = set(bpy.data.objects)
        folders = set(bpy.data.collections)
        source = {}
        # Material tidak dipakai; kalau aktif, IO Suite memperingatkan tekstur yang hilang.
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
            raise ValueError("Tidak ada mesh ber-weight di file itu.")
        heads = [o for o in keep if is_head(o)]
        # Penutup sambungan menumpuk di atas badan; bentuknya sudah ada di badan dan kepala.
        covers = [o for o in keep if source.get(o) and "seamfix" in source[o].stem.lower()]
        rest = [p for p in paths if "seamfix" not in p.stem.lower()
                and not any(source.get(o) == p for o in heads)]
        if not rest:
            for obj in added:
                bpy.data.objects.remove(obj)
            raise ValueError("Ini hanya kepala. Pilih juga .glb badan dan kedua lengannya.")
        main = next((p for p in rest if "base__full" in p.stem), rest[0])
        collection = bpy.data.collections.new(f"BADAN_{main.stem}")
        context.scene.collection.children.link(collection)
        if heads:  # terpisah, supaya baju tetap memakai rangka dan weight badan
            folder = bpy.data.collections.new(f"KEPALA_{main.stem}")
            context.scene.collection.children.link(folder)
            collection["cp77_head"] = folder.name
        for obj in added:
            if obj not in keep:
                bpy.data.objects.remove(obj)
                continue
            if obj in covers:
                bpy.data.objects.remove(obj)
                continue
            for old in list(obj.users_collection):
                old.objects.unlink(obj)
            (folder if obj in heads else collection).objects.link(obj)
        for empty in [c for c in bpy.data.collections if c not in folders and c != collection]:
            if not empty.all_objects:
                bpy.data.collections.remove(empty)
        return chosen, collection, len(body_meshes(collection)) + sum(
            o.type == "MESH" for o in heads)

    def to_glb(self, context, path):
        twin = exported_glb(path)
        if twin:
            return twin
        preferences = addon_preferences()
        cli, problem = wolvenkit_cli(preferences.cli if preferences else "")
        game = game_folder(preferences.game if preferences else "")
        if not problem and not game:
            problem = ("Folder Cyberpunk 2077 belum benar di Preferences add-on. "
                       "Pilih folder yang berisi 'bin' dan 'archive'.")
        if problem:
            raise ValueError(
                f"Yang kamu pilih '{path.name}', file .mesh. Pilih file .glb-nya, biasanya di "
                f"folder source/raw proyek WolvenKit. Atau: {problem}")
        out = Path(tempfile.mkdtemp(prefix="cp77_bridge_"))
        run = subprocess.run(
            [str(cli), "export", str(path), "-o", str(out),
             "-gp", str(game)],
            capture_output=True, text=True, errors="replace", check=False)
        found = sorted(out.rglob("*.glb"))
        if not found:
            lines = (run.stdout + run.stderr).strip().splitlines() or ["tanpa pesan"]
            raise ValueError(f"WolvenKit.CLI gagal: {lines[-1][:200]}")
        return found[0]


class CP77_OT_bridge_import_body(BodyFiles, bpy.types.Operator):
    bl_idname = "cp77bridge.import_body"
    bl_label = "Impor badan saja"
    bl_description = "Pilih badan dan kedua lengan sekaligus; file .mesh butuh WolvenKit.CLI di Preferences"

    def work(self, context, settings):
        paths, collection, parts = self.import_files(context)
        settings.body = collection
        return f"'{collection.name}' siap: {len(paths)} file, {parts} mesh."


class CP77_OT_bridge_prepare(BodyFiles, bpy.types.Operator):
    bl_idname = "cp77bridge.prepare"
    bl_label = "Buat morph dari .glb badan"
    bl_description = "Pilih .glb badan, kedua lengan, dan kepala (opsional) sekaligus; sekali untuk tiap badan"

    def work(self, context, settings):
        paths, collection, _parts = self.import_files(context)
        settings.body = collection
        preferences = addon_preferences()
        cli = str(wolvenkit_cli(preferences.cli if preferences else "")[0] or "")
        lines = prepare(settings, paths, cli)
        show_report("Persiapan selesai", lines)
        return (f"Slider 'CP77 {settings.label}' siap. Mulai ulang DAZ, pilih Genesis, lalu buka "
                "Parameters > Actor > CP77.")


class CP77_OT_bridge_open_job(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.open_job"
    bl_label = "Buka kiriman terakhir"
    bl_description = "Buka baju dari DAZ untuk di-tweak, memakai setelan sekarang"

    job: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def work(self, context, settings):
        job = self.job
        if not job:
            jobs = list(Path(read_config()["jobs"]).glob("*/scene.json"))
            if not jobs:
                raise ValueError("Tidak ada kiriman. Jalankan CP77 Kirim di DAZ dulu.")
            jobs = [p for p in jobs if finished(p)]
            if not jobs:
                raise ValueError("Kiriman dari DAZ terputus. Jalankan CP77 Kirim sekali lagi.")
            job = str(max(jobs, key=lambda p: p.stat().st_mtime).parent)
        clear_start_scene()
        garments, _body, lines, failed = open_job(job)
        show_report("Kiriman DAZ", lines)
        if not garments:
            raise ValueError(next((x.strip() for x in lines if "GAGAL" in x), "Tidak ada baju."))
        for obj in context.selected_objects:
            obj.select_set(False)
        for obj in body_meshes(settings.garment):
            obj.select_set(True)
            context.view_layer.objects.active = obj
        for area in (context.screen.areas if context.screen else ()):
            if area.type == "VIEW_3D":
                area.spaces.active.shading.color_type = "OBJECT"
        return f"{len(garments)} baju siap di-tweak" + (f", {failed} gagal." if failed else ".")


class CP77_OT_bridge_finish(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.finish"
    bl_label = "Rapikan dan export"
    bl_description = "Weight dirapikan, GarmentSupport dan tekstur dibuat, lalu .glb disimpan"

    everything: BoolProperty(name="Semua baju", default=True)

    def work(self, _context, settings):
        config = read_config()
        if not settings.body:
            raise ValueError("Pilih koleksi badan V.")
        if self.everything:
            garments = [c for c in bpy.data.collections if c.get("cp77_auto")
                        and not c.hide_viewport and body_meshes(c)]
        else:
            garments = [settings.active_garment()[0]]
        if not garments:
            raise ValueError("Tidak ada baju. Klik 'Buka kiriman terakhir' dulu.")
        settings.pose = "diam"
        for garment in garments:
            garment["cp77_body_key"] = garment.get("cp77_body_key") or safe_name(settings.label)
        folder, lines, done, failed = finish_all(garments, settings.body, config)
        write_report(folder, lines, done, failed)
        show_report("Export", lines)
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / "edit.blend"), copy=True)
        open_folder(folder)
        if failed:
            raise ValueError(f"{done} berhasil, {failed} gagal. Baca LAPORAN.txt di {folder}")
        return f"{done} baju disimpan di {folder}"


class WeightOperator(BridgeOperator):
    """Kembali ke mode semula (mis. Weight Paint) setelah selesai."""

    def execute(self, context):
        mode = context.object.mode if context.object else "OBJECT"
        result = super().execute(context)
        if context.object and context.object.type == "MESH" and mode != "OBJECT":
            bpy.ops.object.mode_set(mode=mode)
        return result


class CP77_OT_bridge_weights(WeightOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.weights"
    bl_label = "Auto weight dari badan"
    bl_description = "Hitung ulang weight dari kulit terdekat yang searah dengan permukaan baju"

    def work(self, _context, settings):
        collection, objects = settings.active_garment()
        source = settings.base if settings.weights == "BASE" else settings.body
        if not source:
            raise ValueError("Pilih koleksi sumber weight.")
        skin = SkinSource(source, {b.name for b in armature_of(collection).data.bones})
        co, tris, parts, table, names = read_weights(objects)
        mask = chosen_vertices(objects, parts, len(co), settings.only_selected)
        new = garment_weights(co, tris, skin, settings.weight_smooth,
                              80 if settings.weights == "AUTO" else 0)
        order = {n: k for k, n in enumerate(names)}
        for name in skin.names:
            order.setdefault(name, len(order))
        full = np.pad(table, ((0, 0), (0, len(order) - len(names)))) if names else np.zeros(
            (len(co), len(order)))
        full[mask] = 0
        full[np.ix_(mask, [order[n] for n in skin.names])] = new[mask]
        set_weights(objects, parts, full, list(order))
        return f"Weight {int(mask.sum())} vertex dihitung dari '{source.name}'."


class CP77_OT_bridge_smooth(WeightOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.smooth_weights"
    bl_label = "Haluskan"
    bl_description = "Haluskan weight melewati seam; klik beberapa kali untuk efek lebih kuat"

    def work(self, _context, settings):
        _collection, objects = settings.active_garment()
        co, tris, parts, table, names = read_weights(objects)
        mask = chosen_vertices(objects, parts, len(co), settings.only_selected)
        first, inverse = weld(co)
        soft = smooth(table[first], unique_edges(inverse[tris]), 5)[inverse]
        table[mask] = soft[mask]
        set_weights(objects, parts, limit_weights(table), names)
        return f"Weight {int(mask.sum())} vertex dihaluskan."


class CP77_OT_bridge_tidy(WeightOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.tidy_weights"
    bl_label = "Rapikan"
    bl_description = "Maks. 8 tulang per vertex, jumlah 1, vertex kosong diisi dari tetangga"

    def work(self, _context, settings):
        collection, objects = settings.active_garment()
        filled = tidy_weights(objects, {b.name for b in armature_of(collection).data.bones})
        return f"Weight rapi, {filled} vertex kosong diisi."


class CP77_OT_bridge_mirror(WeightOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.mirror_weights"
    bl_label = "Cerminkan weight"
    bl_description = "Salin weight satu sisi ke sisi lain"

    from_left: BoolProperty(name="Dari kiri ke kanan", default=True)

    def work(self, _context, settings):
        if not settings.body:
            raise ValueError("Pilih koleksi badan V.")
        _collection, objects = settings.active_garment()
        done = mirror_weights(objects, self.from_left, cyberpunk_joints(settings.body))
        return f"{done} vertex dicerminkan."


class CP77_OT_bridge_paint(bpy.types.Operator):
    bl_idname = "cp77bridge.paint"
    bl_label = "Cat weight"
    bl_description = "Masuk Weight Paint untuk submesh terpilih; Auto Normalize dinyalakan"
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
        rig.select_set(True)  # supaya Ctrl+klik tulang memilih grupnya
        rig.show_in_front = True
        target.select_set(True)
        context.view_layer.objects.active = target
        bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        context.scene.tool_settings.use_auto_normalize = True
        return {"FINISHED"}


class CP77_OT_bridge_import_base(BodyFiles, bpy.types.Operator):
    bl_idname = "cp77bridge.import_base"
    bl_label = "Impor rangka kain (.glb)"
    bl_description = "Baju atau rok Cyberpunk yang sudah punya tulang fisika"

    def work(self, context, settings):
        _paths, collection, _parts = self.import_files(context)
        collection.name = collection.name.replace("BADAN_", "RANGKA_")
        settings.base = collection
        return f"Rangka '{collection.name}' siap. Klik 'Pakai rangka kain'."


class CP77_OT_bridge_drape(WeightOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.drape"
    bl_label = "Pakai rangka kain"
    bl_description = "Bagian longgar ikut tulang kain, bagian ketat tetap ikut badan"

    def work(self, _context, settings):
        if not settings.body or not settings.base:
            raise ValueError("Pilih badan V dan rangka kain.")
        garment, _objects = settings.active_garment()
        settings.pose = "diam"
        count, share = use_drape_rig(
            garment, settings.body, settings.base, settings.weight_smooth)
        return f"{count} tulang kain dipakai, {share:.0%} vertex terutama mengikuti kain."


class CP77_OT_bridge_morph(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.make_morph"
    bl_label = "Buat morph dari koleksi"
    bl_description = "Seperti tombol di atas, untuk badan yang sudah ada di scene"

    def work(self, _context, settings):
        if not settings.body:
            raise ValueError("Pilih koleksi badan V.")
        preferences = addon_preferences()
        cli = str(wolvenkit_cli(preferences.cli if preferences else "")[0] or "")
        lines = prepare(settings, [], cli)
        show_report("Persiapan selesai", lines)
        return f"Morph {settings.label} siap. Mulai ulang DAZ."


class CP77_OT_bridge_reset(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.reset"
    bl_label = "Kembalikan setelan awal"
    bl_description = "Semua setelan kembali ke nilai bawaan; folder hasil tidak berubah"

    def work(self, _context, settings):
        for name in TUNING:
            if name != "output":
                settings.property_unset(name)
        save_tuning(settings)
        return "Setelan kembali ke nilai awal."


class CP77_OT_bridge_convert(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.convert"
    bl_label = "Jadikan baju Cyberpunk"
    bl_description = "Ubah mesh baju DAZ yang dipilih menjadi submesh siap export"

    def work(self, context, settings):
        if not settings.body:
            raise ValueError("Pilih koleksi badan V.")
        base = settings.base or settings.body
        skip = set(settings.body.all_objects) | set(base.all_objects)
        objects = [o for o in context.selected_objects if o.type == "MESH" and o not in skip]
        if not objects:
            raise ValueError("Pilih mesh baju dari DAZ dulu.")
        objects.sort(key=lambda o: o.name)
        batches = [[o] for o in objects] if settings.separate else [objects]
        lines = []
        for batch in batches:
            collection, info = convert_garments(
                batch, settings.body, base, settings.options())
            errors, warnings = check_garment(collection, settings.body)
            settings.garment = collection
            lines += [f"{collection.name}: {info['parts']} submesh, {info['before']} menjadi "
                      f"{info['after']} vertex, {info['inside']} titik menembus"]
            lines += [f"  KESALAHAN: {e}" for e in errors]
            lines += [f"  Peringatan: {w}" for w in warnings]
        show_report("Konversi baju", lines)
        for obj in context.selected_objects:
            obj.select_set(False)
        for obj in settings.garment.objects:
            obj.select_set(obj.type == "MESH")
        if len(batches) > 1:
            return f"{len(batches)} baju selesai. Detail di Text Editor: CP77 Laporan."
        return lines[0] + "."


class CP77_OT_bridge_support(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.support"
    bl_label = "Buat ulang GarmentSupport"
    bl_description = "Pakai setelah kamu mengubah bentuk baju secara manual"

    def work(self, _context, settings):
        if not settings.body:
            raise ValueError("Pilih koleksi badan V.")
        _collection, objects = settings.active_garment()
        add_garment_support(objects, settings.body, settings.support_offset, settings.presses)
        return f"GarmentSupport dibuat di {len(objects)} submesh."


class CP77_OT_bridge_pose(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.pose"
    bl_label = "Uji pose"
    bl_description = "Hitung titik yang menembus di lima pose; perkiraan, bukan pengganti uji di game"

    repair: BoolProperty(name="Perbaiki", default=False)

    def work(self, _context, settings):
        if not settings.body:
            raise ValueError("Pilih koleksi badan V.")
        _collection, objects = settings.active_garment()
        before, after, moved = pose_test(
            objects, settings.body, self.repair, settings.repair_limit)
        lines = [f"{label}: {before[label]}" + (f" menjadi {after[label]}" if self.repair else "")
                 for label in before]
        show_report("Titik menembus per pose", lines)
        if self.repair:
            return (f"Menembus: {sum(before.values())} menjadi {sum(after.values())} titik, "
                    f"baju digeser maks. {moved * 1000:.1f} mm.")
        worst = max(before, key=before.get)
        return f"Menembus: {sum(before.values())} titik, terbanyak di pose {worst}."


class CP77_OT_bridge_variant(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.variant"
    bl_label = "Buat varian badan"
    bl_description = "Salin baju aktif dan refit dari badan V ke badan lain"

    def work(self, _context, settings):
        if not settings.body or not settings.other_body or settings.body == settings.other_body:
            raise ValueError("Pilih badan V dan badan lain yang berbeda.")
        collection, _objects = settings.active_garment()
        new, left = make_variant(collection, settings.body, settings.other_body,
                                 settings.variant, settings.options())
        return f"'{new.name}' dibuat, {left} titik menembus."


class CP77_OT_bridge_textures(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.textures"
    bl_label = "Simpan tekstur"
    bl_description = "Simpan tekstur baju aktif sebagai PNG; normal map diubah ke DirectX"

    directory: StringProperty(subtype="DIR_PATH")
    filter_folder: BoolProperty(default=True, options={"HIDDEN"})

    def invoke(self, context, _event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def work(self, _context, settings):
        collection, objects = settings.active_garment()
        if not self.directory:
            raise ValueError("Pilih folder tujuan.")
        folder = Path(self.directory) / safe_name(collection.name)
        saved, lines = export_textures(objects, folder, int(settings.texture_size))
        show_report("Tekstur", lines)
        return f"{saved} tekstur disimpan di {folder}."


class CP77_OT_bridge_check(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.check"
    bl_label = "Periksa"
    bl_description = "Cari masalah yang membuat import WolvenKit gagal"

    def work(self, _context, settings):
        if not settings.garment:
            raise ValueError("Pilih 'Baju aktif'.")
        errors, warnings = check_garment(settings.garment, settings.body)
        show_report(f"Pemeriksaan {settings.garment.name}",
                    [f"KESALAHAN: {e}" for e in errors]
                    + [f"Peringatan: {w}" for w in warnings] or ["Tidak ada masalah."])
        if errors:
            raise ValueError(f"{len(errors)} kesalahan. Pertama: {errors[0]}")
        return f"Siap export, {len(warnings)} peringatan. Detail: CP77 Laporan."


class CP77_OT_bridge_export(BridgeOperator, bpy.types.Operator):
    bl_idname = "cp77bridge.export"
    bl_label = "Export .glb"
    bl_description = "Periksa lalu export baju aktif; file lama disimpan sebagai .glb.bak"

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.glb", options={"HIDDEN"})
    check_existing: BoolProperty(default=True, options={"HIDDEN"})

    def invoke(self, context, _event):
        garment = context.scene.cp77_bridge.garment
        if garment and not self.filepath:
            self.filepath = f"{garment.name}.glb"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def work(self, context, settings):
        collection, _objects = settings.active_garment()
        errors, _warnings = check_garment(collection, None)
        if errors:
            raise ValueError(f"Export dibatalkan: {errors[0]}")
        path = Path(bpy.path.abspath(self.filepath)).with_suffix(".glb")
        tool = export_garment(context, collection, path)
        return f"Export selesai lewat {tool}: {path.name}"


class BridgePanel:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "CP77 DAZ"


class CP77_PT_bridge_morph(BridgePanel, bpy.types.Panel):
    bl_label = "1. Badan ke morph DAZ"
    bl_idname = "CP77_PT_bridge_morph"

    def draw(self, context):
        s, layout = context.scene.cp77_bridge, self.layout
        draw_update(layout)
        layout.prop(s, "label")
        layout.prop(s, "code")
        layout.prop(s, "figure")
        if s.figure == "CUSTOM":
            layout.prop(s, "figure_file")
        layout.prop(s, "library")
        layout.operator("cp77bridge.prepare", icon="SHAPEKEY_DATA")


class CP77_PT_bridge_open(BridgePanel, bpy.types.Panel):
    bl_label = "2. Buka baju dari DAZ"
    bl_idname = "CP77_PT_bridge_open"

    def draw(self, context):
        s, layout = context.scene.cp77_bridge, self.layout
        layout.operator("cp77bridge.open_job", icon="IMPORT")
        layout.prop(s, "body")
        layout.prop(s, "garment")


class CP77_PT_bridge_shape(BridgePanel, bpy.types.Panel):
    bl_label = "Setelan bentuk"
    bl_idname = "CP77_PT_bridge_shape"
    bl_parent_id = "CP77_PT_bridge_open"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s, layout = context.scene.cp77_bridge, self.layout
        layout.label(text="Dipakai saat membuka kiriman:")
        for name in ("budget", "split", "push", "gap", "repair", "repair_limit"):
            layout.prop(s, name)
        layout.operator("cp77bridge.reset", icon="LOOP_BACK")


class CP77_PT_bridge_weight(BridgePanel, bpy.types.Panel):
    bl_label = "3. Tweak dan weight"
    bl_idname = "CP77_PT_bridge_weight"

    def draw(self, context):
        s, layout = context.scene.cp77_bridge, self.layout
        layout.prop(s, "pose")
        layout.operator("cp77bridge.paint", icon="WPAINT_HLT")
        box = layout.box()
        box.prop(s, "weights")
        box.prop(s, "weight_smooth")
        box.prop(s, "only_selected")
        box.operator("cp77bridge.weights", icon="MOD_VERTEX_WEIGHT")
        row = box.row(align=True)
        row.operator("cp77bridge.smooth_weights")
        row.operator("cp77bridge.tidy_weights")
        row = box.row(align=True)
        row.operator("cp77bridge.mirror_weights", text="Kiri ke kanan").from_left = True
        row.operator("cp77bridge.mirror_weights", text="Kanan ke kiri").from_left = False
        row = layout.row(align=True)
        row.operator("cp77bridge.pose", icon="ARMATURE_DATA").repair = False
        row.operator("cp77bridge.pose", text="Uji dan perbaiki").repair = True


class CP77_PT_bridge_drape(BridgePanel, bpy.types.Panel):
    bl_label = "Kain bergerak (rok, dress)"
    bl_idname = "CP77_PT_bridge_drape"
    bl_parent_id = "CP77_PT_bridge_weight"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s, layout = context.scene.cp77_bridge, self.layout
        layout.operator("cp77bridge.import_base", icon="IMPORT")
        layout.prop(s, "base", text="Rangka kain")
        layout.operator("cp77bridge.drape", icon="MOD_CLOTH")


class CP77_PT_bridge_export(BridgePanel, bpy.types.Panel):
    bl_label = "4. Export"
    bl_idname = "CP77_PT_bridge_export"

    def draw(self, context):
        s, layout = context.scene.cp77_bridge, self.layout
        for name in ("support", "support_offset", "presses", "textures", "texture_size",
                     "all_bodies", "output"):
            layout.prop(s, name)
        row = layout.row()
        row.scale_y = 1.5
        row.operator("cp77bridge.finish", icon="EXPORT")


class CP77_PT_bridge_other(BridgePanel, bpy.types.Panel):
    bl_label = "Alat terpisah"
    bl_idname = "CP77_PT_bridge_other"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s, layout = context.scene.cp77_bridge, self.layout
        box = layout.box()
        box.label(text="Badan")
        box.operator("cp77bridge.import_body", icon="IMPORT")
        box.operator("cp77bridge.make_morph", icon="SHAPEKEY_DATA")
        box = layout.box()
        box.label(text="Baju dari importer lain")
        box.prop(s, "base")
        box.prop(s, "separate")
        box.operator("cp77bridge.convert", icon="MOD_CLOTH")
        box = layout.box()
        box.label(text="Baju aktif")
        box.operator("cp77bridge.support", icon="SHAPEKEY_DATA")
        box.operator("cp77bridge.textures", icon="TEXTURE")
        box.operator("cp77bridge.check", icon="VIEWZOOM")
        box.operator("cp77bridge.export", icon="EXPORT")
        box.prop(s, "other_body")
        box.prop(s, "variant")
        box.operator("cp77bridge.variant", icon="DUPLICATE")


CLASSES = (CP77BridgePreferences, CP77BridgeSettings, CP77_OT_bridge_import_body,
           CP77_OT_bridge_prepare, CP77_OT_bridge_open_job, CP77_OT_bridge_finish,
           CP77_OT_bridge_weights, CP77_OT_bridge_smooth, CP77_OT_bridge_tidy,
           CP77_OT_bridge_mirror, CP77_OT_bridge_paint, CP77_OT_bridge_import_base,
           CP77_OT_bridge_drape, CP77_OT_bridge_morph, CP77_OT_bridge_reset,
           CP77_OT_bridge_convert, CP77_OT_bridge_support, CP77_OT_bridge_pose,
           CP77_OT_bridge_variant, CP77_OT_bridge_textures, CP77_OT_bridge_check,
           CP77_OT_bridge_export, CP77_OT_bridge_update, CP77_PT_bridge_morph, CP77_PT_bridge_open,
           CP77_PT_bridge_shape, CP77_PT_bridge_weight, CP77_PT_bridge_drape,
           CP77_PT_bridge_export, CP77_PT_bridge_other)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.cp77_bridge = PointerProperty(type=CP77BridgeSettings)
    bpy.app.handlers.load_post.append(on_load)
    bpy.app.timers.register(first_load, first_interval=0.1)


def unregister():
    if on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(on_load)
    del bpy.types.Scene.cp77_bridge
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__" and not command_line():
    register()
