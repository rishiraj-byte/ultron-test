"""
brain3d.py -- v2.B's regions and streams where they sit in a real brain, in 3-D.

A VIEW, nothing else: it reads what a percept already recorded (which regions
were live, what each connection carried, which neurons fired) and changes
nothing in the model.

THE SHAPE is a real one: fsaverage5, FreeSurfer's average of 40 people's MRI
scans (brain_surface.py, which also says how the lobes' borders were placed).
Its file ends at the cortex, so the parts below it -- thalamus and its relays,
hippocampus, amygdala, callosum, brainstem, cerebellum -- are ellipsoids and
tubes set at their usual places in the same millimetres.

TWO MODES. "surface" is the brain as glass, lit lobe by lobe. "lines" is the
same brain as a wire mesh with every live region's own network standing open
inside it: units of that network, the real weights between them, and light
where they fired (circuits.py picks them; nothing there is made up).

THE LIGHT IS THE LAST PERCEPT, REPLAYED. A region lights when the signal
reaches it along the wiring ROUTING draws, as brightly as its units fired, and
on each of frontal's three passes with THAT pass's activity. A sense that was
missing, or a cut connection, stays dark. Two things are not the computer's own
timing, and the tab says so: it is slowed (a percept is under a second), and the
sensory lobes light together after their relays. The program runs the lobes one
after another and scales their output by the relays' gains afterwards. While
the model is computing, the lobes flash at the moment each one really runs.

BOTH HALVES show the same networks: v2.B has one of each, and a brain has two
hemispheres.

WHAT IS NOT IN v2.B IS GREY. The postcentral gyrus, cingulate, insula,
callosum, cerebellum and brainstem are there because a brain without them reads
wrong, but no network runs in them, so they are never coloured or lit.

THE RENDERER runs on the CPU: the GPU belongs to the model (and to training).
Its inner loops are compiled by numba and run on threads, one horizontal band
of the picture each.

Axes: x right, y front, z up; the brain is about 1.7 long (1 = 10 cm).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from v2b import brain_surface
from v2b import config_v2b as C
from v2b.brain_surface import ID, REGIONS
from v2b.drawing import _rgb


def mm(*point) -> tuple:
    """fsaverage millimetres (close to MNI) -> this tab's units."""
    return tuple((np.array(point, float) - brain_surface.CENTRE) * brain_surface.SCALE)


#  Where a label points and a stream starts or ends (right hemisphere; the left
#  mirrors it).
ANCHOR = {
    "frontal": mm(42, 30, 26), "motor": mm(46, -6, 44), "parietal": mm(40, -50, 50),
    "dorsal": mm(28, -70, 36), "occipital": mm(26, -90, 6), "ventral": mm(50, -46, -18),
    "temporal": mm(62, -12, 2), "STS": mm(54, -28, -4), "POT": mm(48, -60, 28),
    "pulvinar": mm(15, -30, 7), "LGN": mm(22, -25, -5), "MGN": mm(14, -27, -6),
    "thalamus": mm(11, -16, 9), "hippocampus": mm(29, -21, -16), "amygdala": mm(23, -3, -19),
    "eye": mm(32, 66, -30), "ear": mm(80, -22, -14),
}
#  How far each stream bows away from the straight line, and which way: real
#  tracts arc around the thalamus and ventricles rather than cut through.
BOW = {
    "LGN->occipital": (0.16, 0.0, 0.02), "pulvinar->parietal": (0.06, -0.04, 0.10),
    "MGN->temporal": (0.02, 0.0, -0.06), "occipital->ventral": (0.10, 0.0, -0.16),
    "occipital->dorsal": (0.12, -0.10, 0.10), "parietal->dorsal": (0.08, -0.02, 0.06),
    "ventral->STS": (0.14, 0.0, -0.02), "temporal->STS": (0.06, 0.0, 0.0),
    "temporal->frontal": (0.16, -0.34, 0.26), "dorsal->POT": (0.14, -0.06, 0.0),
    "STS->POT": (0.10, -0.02, 0.0), "POT->frontal": (0.14, 0.0, 0.26),
    "frontal->POT": (0.06, 0.0, 0.40), "frontal->thalamus": (-0.06, 0.02, 0.12),
    "POT->hippocampus": (0.02, -0.08, -0.10), "hippocampus->frontal": (-0.10, 0.04, -0.06),
    "hippocampus->POT": (0.12, -0.02, 0.0), "POT->amygdala": (0.12, 0.10, -0.08),
    "hippocampus->amygdala": (0.05, 0.0, -0.05), "amygdala->frontal": (0.02, 0.08, -0.12),
    "frontal->motor": (0.12, 0.0, 0.14), "amygdala->motor": (0.16, 0.06, 0.10),
    "input->LGN": (-0.10, 0.0, -0.04), "input->pulvinar": (-0.12, 0.0, 0.02),
    "input->MGN": (0.0, -0.06, -0.06),
}
#  Which way signals cross each region's network, first layer to last. Along the
#  real course where there is one: V1 at the back pole to V4, auditory cortex
#  back towards the junction, the ventral stream forwards.
FLOW = {
    "occipital": (0.1, 1.0, 0.05), "ventral": (0.0, 1.0, -0.12), "parietal": (0.1, -1.0, -0.15),
    "temporal": (0.0, -1.0, 0.25), "dorsal": (0.2, 0.75, 0.6), "STS": (0.0, -1.0, 0.35),
    "POT": (0.0, 1.0, 0.35), "frontal": (0.0, 1.0, -0.05), "pulvinar": (0.3, -0.3, 0.9),
    "LGN": (0.4, -0.9, 0.1), "MGN": (0.9, -0.2, 0.2), "thalamus": (0.0, -1.0, -0.1),
    "hippocampus": (0.0, -0.84, 0.54), "amygdala": (0.0, 0.5, 0.85),
}
#  The replay, in seconds: when the signal reaches each region. The first group
#  runs once; the second on every one of frontal's passes, PASS_S apart; then
#  memory, value and the answer. A region's own layers follow each other over
#  SWEEP, and light crosses a connection in TRAVEL.
CYCLE_S, SWEEP, TRAVEL = C.UI_FLOW_S, 0.55, 0.50
ONCE = {"LGN": 0.0, "pulvinar": 0.0, "MGN": 0.0, "occipital": 0.45, "parietal": 0.45, "temporal": 0.45,
        "ventral": 1.00, "hippocampus": 5.75, "amygdala": 6.55, "motor": 7.10}
IN_PASS = {"thalamus": 0.0, "dorsal": 0.35, "STS": 0.35, "POT": 0.70, "frontal": 1.05}
PASS_AT, PASS_S = 1.45, 1.40


def moments(region: str) -> tuple:
    """The seconds of the replay at which the signal reaches a region."""
    if region in ONCE:
        return (ONCE[region],)
    return tuple(PASS_AT + IN_PASS[region] + k * PASS_S for k in range(C.FRONTAL_PASSES))


def pass_at(clock: float) -> int:
    """Which of frontal's passes the replay is in."""
    return int(np.clip((clock - PASS_AT) // PASS_S, 0, C.FRONTAL_PASSES - 1))


def arrivals(name: str) -> tuple:
    """When light lands at the far end of a connection "a->b": each time b runs
    after a has. Feedback from memory comes after b's last run, so it lands
    once, TRAVEL after its source."""
    a, b = name.split("->")
    left = (-TRAVEL,) if a == "input" else moments(a)
    return (tuple(t for t in moments(b) if any(s < t - 0.1 for s in left))
            or (left[-1] + SWEEP + TRAVEL,))


def beat(clock: float) -> np.ndarray:
    """How brightly each region glows at this moment of the replay, 0..1."""
    out = np.zeros(len(REGIONS), np.float32)
    for region in (*ONCE, *IN_PASS):
        since = min((clock - t) % CYCLE_S for t in moments(region))
        out[ID[region]] = min(since / 0.10, 1.0) * np.exp(-max(since - SWEEP, 0.0) / 0.45)
    return out


#  The relays are 7 mm across, a dot on the screen: their networks are drawn
#  this much larger than they are.
SPREAD = {"LGN": 2.3, "MGN": 2.3, "pulvinar": 1.5, "thalamus": 1.25, "amygdala": 1.6}
VIEWS = {"left": (-90.0, 4.0), "right": (90.0, 4.0), "front": (0.0, 6.0), "back": (180.0, 8.0),
         "top": (-90.0, 84.0), "cut": (-90.0, 6.0)}


# ---------------------------------------------------------------------------
# Shape
# ---------------------------------------------------------------------------

def _spline(points, n):
    """A Catmull-Rom curve through the points, n samples."""
    p = np.asarray(points, np.float32)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    s = np.linspace(0, len(p) - 3 - 1e-4, n)
    i, t = s.astype(int), (s % 1)[:, None]
    a, b, c, d = p[i], p[i + 1], p[i + 2], p[i + 3]
    return 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2
                  + (3 * b - a - 3 * c + d) * t ** 3)


def _sheet(rows: int, around: int):
    """Triangles over a rows x around grid that closes on itself around."""
    i, j = np.meshgrid(np.arange(rows - 1), np.arange(around), indexing="ij")
    a, b = i * around + j, i * around + (j + 1) % around
    return np.concatenate([np.stack([a, b, a + around], -1).reshape(-1, 3),
                           np.stack([b, b + around, a + around], -1).reshape(-1, 3)])


def _outward(points, faces, middle):
    """Faces wound so their normals point away from the middle line."""
    normal = brain_surface.normals(points, faces)
    return faces if ((points - middle) * normal).sum() > 0 else faces[:, ::-1]


def _blob(centre, radii, rows=22, around=36):
    """An ellipsoid -> points, faces."""
    polar = np.linspace(0.02, np.pi - 0.02, rows)[:, None]
    turn = np.linspace(0, 2 * np.pi, around, endpoint=False)[None]
    u = np.stack([np.sin(polar) * np.cos(turn), np.sin(polar) * np.sin(turn), np.cos(polar) + 0 * turn], -1)
    points = np.asarray(centre) + u.reshape(-1, 3) * radii
    return points, _outward(points, _sheet(rows, around), np.asarray(centre))


def _tube(points, radii, rows=70, around=26, squash=(1.0, 1.0)):
    """A rounded tube along a curve; `squash` flattens it across and through."""
    curve = _spline(points, rows)
    r = np.interp(np.linspace(0, 1, rows), np.linspace(0, 1, len(radii)), radii)
    r = r * np.sqrt(np.clip(1 - (2 * np.linspace(0, 1, rows) - 1) ** 16, 1e-4, 1.0))
    along = np.gradient(curve, axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    side = np.cross(along, (1.0, 0.0, 0.0))
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(side, along)
    a = np.linspace(0, 2 * np.pi, around, endpoint=False)[None, :, None]
    ring = np.cos(a) * side[:, None] * squash[0] + np.sin(a) * up[:, None] * squash[1]
    p = (curve[:, None] + ring * r[:, None, None]).reshape(-1, 3)
    return p, _outward(p, _sheet(rows, around), np.repeat(curve, around, 0))


#  The deep regions as ellipsoids (centre and radii, mm); the hippocampus is a tube.
NUCLEI = {"thalamus": ((11, -18, 9), (7.5, 14, 8.5)), "pulvinar": ((15.5, -31, 6.5), (7, 7.5, 6.5)),
          "LGN": ((22.5, -25, -5), (3.7, 4.3, 3.3)), "MGN": ((14, -27, -6), (3.5, 3.9, 3.3)),
          "amygdala": ((23, -3, -19), (6.6, 7.2, 6.2))}
HIPPOCAMPUS = ((25, -10, -21), (29, -18, -18), (30, -27, -12), (26, -35, -4), (18, -39, 3))


def _deep(coarse: bool = False):
    """[(region, points, faces, fold depth, mirrored?)]; x = 0 parts are whole.
    coarse: a few large triangles each, for the line mode."""
    unit = brain_surface.SCALE
    ball = {"rows": 7, "around": 10} if coarse else {}
    pipe = {"rows": 12, "around": 7} if coarse else {}
    out = []

    def add(region, shape, mirror=True, depth=None):
        points, faces = shape
        out.append((region, points, faces, np.zeros(len(points)) if depth is None else depth, mirror))
    for name, (centre, radii) in NUCLEI.items():
        add(name, _blob(mm(*centre), np.array(radii) * unit, **ball))
    add("hippocampus", _tube([mm(*p) for p in HIPPOCAMPUS], np.array((5.0, 5.6, 4.7, 3.6, 2.2)) * unit, **pipe))
    #  No network in these: grey, for orientation.
    add("none", _tube([mm(0, *p) for p in ((20, -4), (30, 5), (25, 18), (6, 26), (-14, 26), (-31, 21), (-39, 12),
                                           (-36, 6))],
                      np.array((2.0, 3.0, 2.8, 2.6, 2.6, 2.8, 3.6, 2.4)) * unit, squash=(1.0, 2.6), **pipe), False)
    add("none", _tube([mm(0, *p) for p in ((-20, -5), (-25, -14), (-21, -27), (-28, -40), (-37, -52), (-43, -64))],
                      np.array((8.0, 9.0, 13.5, 9.5, 7.0, 5.5)) * unit, squash=(1.0, 1.1), **pipe), False)
    #  The cerebellum: flat on top, where it lies under the occipital lobe, full
    #  below, with fine leaves that fan out from the brainstem.
    points, faces = _blob((0, 0, 0), (1, 1, 1), *((13, 16) if coarse else (150, 130)))
    x, y, z = points.T
    z = np.where(z > 0, 0.72 * z, z)
    points = np.stack([x, y - 0.10 * z, z], 1)
    leaf = np.cos(62 * np.arctan2(z + 0.1, 1.5 - y)) * (not coarse)
    points *= (1 + 0.012 * leaf)[:, None]
    add("none", (np.asarray(mm(23, -61, -33)) + points * np.array((28, 25, 23)) * unit, faces), True,
        np.clip(0.34 - 0.20 * leaf, 0, 1))
    return out


def _rounder(points, normal, faces, *values):
    """Each triangle cut in four, the new points lifted onto the curve their
    neighbours' normals imply (Phong tessellation): 3.5 mm facets showed along
    the outline."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    pairs, back = np.unique(edges, axis=0, return_inverse=True)
    a, b = pairs[:, 0], pairs[:, 1]
    middle = 0.5 * (points[a] + points[b])
    lift = sum(((points[i] - middle) * normal[i]).sum(1, keepdims=True) * normal[i] for i in (a, b))
    m = back.reshape(3, -1).T + len(points)
    out = [np.concatenate([points, middle + 0.375 * lift]), np.concatenate([normal, normal[a] + normal[b]])]
    out[1] /= np.linalg.norm(out[1], axis=1, keepdims=True) + 1e-9
    cut = np.concatenate([np.stack([faces[:, 0], m[:, 0], m[:, 2]], 1), np.stack([m[:, 0], faces[:, 1], m[:, 1]], 1),
                          np.stack([m[:, 2], m[:, 1], faces[:, 2]], 1), m])
    more = [np.concatenate([v, 0.5 * (v[a] + v[b])]) for v in values]
    return (out[0], out[1], cut, *more)


class Mesh:
    """Triangles with a normal, a fold depth, a region and a side (-1, 0, +1) each."""

    def __init__(self, parts):
        points, normal, faces, fold, region, side, at = [], [], [], [], [], [], 0
        for p, n, f, d, r, s in parts:
            points.append(p), normal.append(n), faces.append(f + at), fold.append(d)
            region.append(r), side.append(np.full(len(f), s, np.int8))
            at += len(p)
        self.points, self.normal = (np.concatenate(a).astype(np.float32) for a in (points, normal))
        self.faces, self.fold = np.concatenate(faces).astype(np.int32), np.concatenate(fold).astype(np.float32)
        self.region, self.side = np.concatenate(region).astype(np.uint8), np.concatenate(side)


class Model:
    """The brain and its fibres; loaded once (~1 s), then only drawn."""

    def __init__(self):
        saved = brain_surface.load()
        cortex, rough, wire = [], [], []
        self.room = {}
        for side, name in ((1, "right"), (-1, "left")):
            points, normal, faces = (saved[k + name] for k in ("points_", "normals_", "faces_"))
            faces, region = faces.astype(np.int64), saved["region_" + name]
            #  FreeSurfer's sulcal depth, about -1.5 (crest) .. 1.8 (floor).
            fold = np.clip(0.30 + 0.55 * saved["sulc_" + name], 0, 1)
            rough.append((points, normal, faces, fold, region, side))
            p, n, f, d, r = _rounder(points, normal, faces, fold, saved["share_" + name].astype(np.float32))
            p, n, f, d, r = _rounder(p, n, f, d, r)
            cortex.append((p, n, f, d, r.argmax(1), side))
            wire.append(self._wire(points, normal, faces, region, side))
            for number in np.unique(saved["room_region_" + name]):
                self.room[REGIONS[number], side] = saved["room_" + name][saved["room_region_" + name] == number]
        #  rough: the file's own triangles, a sixteenth as many, for drawing it
        #  while it turns and for telling what is behind what.
        self.cortex, self.rough = Mesh(cortex), Mesh(rough)
        flip, deep = np.array((-1.0, 1.0, 1.0)), []
        for name, p, f, d, mirror in _deep():
            n = brain_surface.normals(p, f)
            ids = np.full(len(p), ID[name], np.uint8)
            deep.append((p, n, f, d, ids, 1 if mirror else 0))
            if mirror:
                deep.append((p * flip, n * flip, f[:, ::-1], d, ids, -1))
        self.deep = Mesh(deep)
        for name, p, f, _, mirror in _deep(coarse=True):
            n = brain_surface.normals(p, f)
            pairs = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
            a, b = p[pairs[:, 0]], p[pairs[:, 1]]
            for side in (1, -1) if mirror else (0,):
                turn = flip if side < 0 else 1.0
                wire.append(((np.stack([a, 0.5 * (a + b), b], 1) * turn).astype(np.float32),
                             ((n[pairs[:, 0]] + n[pairs[:, 1]]) * 0.5 * turn).astype(np.float32),
                             np.full(len(a), ID[name], np.uint8), np.full(len(a), side, np.int8),
                             np.zeros(len(a), bool)))
        #  The line mode's mesh: (n, 3 points) per line, its normal, region, side,
        #  and whether it runs across a border between two regions.
        self.wire = [np.concatenate(a) for a in zip(*wire)]
        for name, (centre, radii) in NUCLEI.items():
            ball = np.random.default_rng(1).normal(size=(500, 3))
            ball *= np.random.default_rng(2).random((500, 1)) ** (1 / 3) / np.linalg.norm(ball, axis=1, keepdims=True)
            self.room[name, 1] = np.asarray(mm(*centre)) + ball * np.array(radii) * brain_surface.SCALE
            self.room[name, 1] = np.asarray(mm(*centre)) + (self.room[name, 1] - mm(*centre)) * SPREAD[name]
            self.room[name, -1] = self.room[name, 1] * flip
        #  Nine millimetres round the hippocampus's own curve.
        curve = _spline([mm(*p) for p in HIPPOCAMPUS], 60)
        puff = np.random.default_rng(3).normal(size=(60, 12, 3))
        puff *= 0.09 / np.linalg.norm(puff, axis=2, keepdims=True) * np.random.default_rng(4).random((60, 12, 1)) ** 0.5
        self.room["hippocampus", 1] = (curve[:, None] + puff).reshape(-1, 3)
        self.room["hippocampus", -1] = self.room["hippocampus", 1] * flip
        self._slots: dict = {}
        self.curves = {}
        for name, bow in BOW.items():
            a, b = name.split("->")
            a = ("ear" if b == "MGN" else "eye") if a == "input" else a
            a, b = np.array(ANCHOR[a]), np.array(ANCHOR[b])
            self.curves[name] = _spline([a, a + (b - a) * 0.28 + np.array(bow) * 0.8,
                                         a + (b - a) * 0.72 + np.array(bow) * 0.8, b], 220)

    def slots(self, region: str, side: int, sizes: tuple) -> list:
        """Places for a network's units: one sheet per layer, cut across the
        region where the signal has got to, so the network fills its lobe."""
        key = (region, side, sizes)
        if key not in self._slots:
            room = self.room[region, side]
            axis = np.array(FLOW[region], float) * (side, 1, 1)
            axis /= np.linalg.norm(axis)
            along = room @ axis
            low, high = np.quantile(along, (0.07, 0.93))
            half = (high - low) / max(len(sizes) - 1, 1) / 2
            sheets = []
            for at, size in zip(np.linspace(low, high, len(sizes)), sizes):
                near = room[np.argsort(np.abs(along - at))[:max(4 * size, 40)]] if size > 1 else room
                near = near[np.abs(near @ axis - at) < max(half, 0.02)] if size > 1 else near
                near = near + (at - near @ axis)[:, None] * axis          # flat onto the sheet
                if size == 1:
                    sheets.append(near[np.abs(along - at) <= np.quantile(np.abs(along - at), 0.2)].mean(0)[None])
                    continue
                while len(near) < size:                                    # a thin strip: fill in between
                    near = np.concatenate([near, 0.5 * (near + np.roll(near, 1, 0)) + 0.002])
                #  Farthest-point sampling: even, and the same every time.
                taken = [int(np.argmax(np.linalg.norm(near - near.mean(0), axis=1)))]
                gap = np.linalg.norm(near - near[taken[0]], axis=1)
                for _ in range(size - 1):
                    taken.append(int(np.argmax(gap)))
                    gap = np.minimum(gap, np.linalg.norm(near - near[taken[-1]], axis=1))
                spots = near[taken]
                sheets.append(spots[np.argsort(-spots[:, 2])])             # low unit numbers on top
            self._slots[key] = sheets
        return self._slots[key]

    @staticmethod
    def _wire(points, normal, faces, region, side):
        """The next coarser mesh's lines, each bent once so it still follows the
        folds. FreeSurfer's spheres are nested: the first 2,562 points are the
        coarser mesh, and every later point sits on exactly one of its edges."""
        coarse = 2562
        pairs = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1), axis=0)
        pairs = pairs[(pairs[:, 0] < coarse) & (pairs[:, 1] >= coarse)]
        pairs = pairs[np.argsort(pairs[:, 1], kind="stable")]
        middle, ends = pairs[::2, 1], pairs[:, 0].reshape(-1, 2)
        lines = np.stack([points[ends[:, 0]], points[middle], points[ends[:, 1]]], 1)
        return (lines.astype(np.float32), normal[middle], region[middle], np.full(len(middle), side, np.int8),
                region[ends[:, 0]] != region[ends[:, 1]])


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def rotation(yaw: float, pitch: float) -> np.ndarray:
    """Rows: screen right, screen up, towards the viewer. Yaw 0 faces the brain's
    front; +90 looks at its right side."""
    a, b = np.radians(yaw), np.radians(pitch)
    toward = np.array((np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), np.sin(b)))
    right = np.array((-np.cos(a), np.sin(a), 0.0))
    return np.stack([right, np.cross(toward, right), toward]).astype(np.float32)


#  Shades of the palette, so neighbouring lobes stand apart without a new colour:
#  frozen lobes are all cyan, leaned towards the palette's blue or its pale grey.
LEAN = {"occipital": (C.UI_NEG, 0.60), "parietal": (C.UI_FG, 0.28), "ventral": (C.UI_NEG, 0.30),
        "temporal": (C.UI_MID, 0.38), "STS": (C.UI_FG, 0.12), "dorsal": (C.UI_ACCENT_DIM, 0.30),
        "MGN": (C.UI_FG, 0.18), "LGN": (C.UI_FG, 0.18), "pulvinar": (C.UI_ACCENT_DIM, 0.25)}


def tint_of(name: str, kinds: dict) -> np.ndarray:
    """A region's colour, 0..255: its kind's, leaned a little."""
    lean, much = LEAN.get(name, (C.UI_DIM, 0.0))
    return (np.array(_rgb(kinds.get(name, C.UI_DIM)), np.float32) * (1 - much)
            + np.array(_rgb(lean), np.float32) * much)


try:
    from numba import njit
except ImportError:                       # the BRAIN 3D tab says what is missing
    njit = None


def compiled(function):
    return njit(cache=True, fastmath=True, nogil=True)(function) if njit else function


@compiled
def _raster(depth, facing, ids, top, bottom, x, y, far, a, b, c, fold, region, faces, side, drop, sink):
    """The nearest triangle at every pixel of rows top..bottom: how far it is,
    its smoothed normal and fold depth (facing: right, up, towards us, fold)
    and its region + 1. Triangles facing away, or on side `drop`, are skipped;
    midline parts (side 0) are pushed `sink` away from us."""
    w = depth.shape[1]
    depth[top:bottom], ids[top:bottom] = -9.0, 0
    for t in range(len(faces)):
        if side[t] == drop:
            continue
        i, j, k = faces[t]
        y0, y1, y2 = y[i], y[j], y[k]
        low, high = min(y0, y1, y2), max(y0, y1, y2)
        if high < top or low > bottom:
            continue
        x0, x1, x2 = x[i], x[j], x[k]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if area >= 0:                     # facing away (y runs down the screen)
            continue
        left, right = max(int(min(x0, x1, x2)), 0), min(int(max(x0, x1, x2)) + 2, w)
        away = sink if side[t] == 0 else 0.0
        for v in range(max(int(low), top), min(int(high) + 2, bottom)):
            for u in range(left, right):
                px, py = u + 0.5, v + 0.5
                p = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / area
                q = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / area
                r = 1.0 - p - q
                #  A hair of overlap, or seams between triangles show as dots.
                if p < -0.004 or q < -0.004 or r < -0.004:
                    continue
                z = p * far[i] + q * far[j] + r * far[k] - away
                if z > depth[v, u]:
                    depth[v, u] = z
                    m0, m1, m2 = (p * a[i] + q * a[j] + r * a[k], p * b[i] + q * b[j] + r * b[k],
                                  p * c[i] + q * c[j] + r * c[k])
                    size = np.sqrt(m0 * m0 + m1 * m1 + m2 * m2) + 1e-6
                    facing[v, u, 0], facing[v, u, 1], facing[v, u, 2] = m0 / size, m1 / size, m2 / size
                    facing[v, u, 3] = p * fold[i] + q * fold[j] + r * fold[k]
                    ids[v, u] = 1 + (region[i] if p >= q and p >= r else region[j] if q >= r else region[k])


@compiled
def _light(n, tint, glow, grey):
    """-> (r, g, b, facing) of one surface point; facing 1 looks straight at us."""
    a, b, fold = n[0], n[1], n[3]
    c = min(max(n[2], 0.0), 1.0)
    light = max(-0.42 * a + 0.55 * b + 0.72 * c, 0.0)
    gleam = max(-0.22 * a + 0.30 * b + 0.93 * c, 0.0) ** 24
    lit = (0.10 + 0.72 * light + 0.14 * gleam) * (1.0 - 0.72 * fold)
    lit += glow * (0.30 + 0.45 * light) * (1.0 - 0.45 * fold)
    rim = (1.0 - c) ** 3
    return (tint[0] * (lit + 0.12 * rim) + 0.45 * rim * grey[0],
            tint[1] * (lit + 0.12 * rim) + 0.45 * rim * grey[1],
            tint[2] * (lit + 0.12 * rim) + 0.45 * rim * grey[2], c)


@compiled
def _paint(image, ids, top, bottom, facing_d, ids_d, facing_c, ids_c, tint, glow, grey, bg, glass, medial):
    """Both layers to one picture, the cortex over the deep parts as glass."""
    w = ids.shape[1]
    for y in range(top, bottom):
        for x in range(w):
            r, g, b = bg[0], bg[1], bg[2]
            i, j = ids_d[y, x], ids_c[y, x]
            ids[y, x] = 0
            if i:
                r, g, b, _ = _light(facing_d[y, x], tint[i - 1], glow[i - 1], grey)
                ids[y, x] = i - 1
            if j and not (medial and i):
                r2, g2, b2, front = _light(facing_c[y, x], tint[j - 1], glow[j - 1], grey)
                #  A dark line where two lobes meet, as an atlas draws them.
                left = ids_c[y, x - 1] if x else 0
                up = ids_c[y - 1, x] if y else 0
                if (left and left != j) or (up and up != j):
                    r2, g2, b2 = 0.4 * r2, 0.4 * g2, 0.4 * b2
                #  Glass: clear where we look straight in, denser towards the
                #  rim. Cut through (medial), the far inner wall is solid.
                solid = 1.0 if medial else glass + (1.0 - glass) * (1.0 - front) ** 1.5
                r, g, b = (r * (1 - solid) + r2 * solid, g * (1 - solid) + g2 * solid,
                           b * (1 - solid) + b2 * solid)
                if ids[y, x] == 0 or glass > 0.9:
                    ids[y, x] = j - 1
            image[y, x, 0], image[y, x, 1], image[y, x, 2] = r, g, b


@compiled
def _threads(glow, x0, y0, x1, y1, a0, a1, tint):
    """Thin smooth lines of light, added up: strength a0 at one end, a1 at the other."""
    h, w = glow.shape[:2]
    for i in range(len(x0)):
        if a0[i] < 0.002 and a1[i] < 0.002:
            continue
        dx, dy = x1[i] - x0[i], y1[i] - y0[i]
        steps = int(max(abs(dx), abs(dy)) * 1.25) + 1
        if steps > 6000:
            continue
        gap = np.sqrt(dx * dx + dy * dy) / steps
        for s in range(steps):
            t = (s + 0.5) / steps
            x, y = x0[i] + t * dx - 0.5, y0[i] + t * dy - 0.5
            u, v = int(np.floor(x)), int(np.floor(y))
            if u < 0 or v < 0 or u >= w - 1 or v >= h - 1:
                continue
            fx, fy, a = x - u, y - v, (a0[i] + t * (a1[i] - a0[i])) * gap
            for dv, du, part in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)), (1, 0, (1 - fx) * fy),
                                 (1, 1, fx * fy)):
                for k in range(3):
                    glow[v + dv, u + du, k] += a * part * tint[i, k]


@compiled
def _cells(glow, x, y, radius, strength, halo, tint):
    """Neurons: a small solid disc each, in a soft halo as strong as it fired."""
    h, w = glow.shape[:2]
    for i in range(len(x)):
        size = radius[i]
        reach = int(np.ceil(size * (3.2 if halo[i] > 0.02 else 1.0) + 1))
        ix, iy = int(np.floor(x[i])), int(np.floor(y[i]))
        for v in range(max(iy - reach, 0), min(iy + reach + 1, h)):
            for u in range(max(ix - reach, 0), min(ix + reach + 1, w)):
                away = np.sqrt((u + 0.5 - x[i]) ** 2 + (v + 0.5 - y[i]) ** 2)
                a = strength[i] * min(max(size + 0.5 - away, 0.0), 1.0)
                a += halo[i] * np.exp(-(away / (1.25 * size)) ** 2)
                if a > 0.003:
                    for k in range(3):
                        glow[v, u, k] += a * tint[i, k]


@compiled
def _expose(image, glow):
    """Light added over the picture. The brightest channel rolls off and carries
    the other two with it, so crossing lines get brighter without going white."""
    for v in range(image.shape[0]):
        for u in range(image.shape[1]):
            r, g, b = glow[v, u, 0], glow[v, u, 1], glow[v, u, 2]
            m = max(r, g, b)
            if m > 0.001:
                k = (1.0 - np.exp(-m)) / m
                image[v, u, 0] += (255.0 * r / m - image[v, u, 0]) * k * m
                image[v, u, 1] += (255.0 * g / m - image[v, u, 1]) * k * m
                image[v, u, 2] += (255.0 * b / m - image[v, u, 2]) * k * m


@compiled
def _expose_sum(image, a, b, c, d):
    for v in range(image.shape[0]):
        for u in range(image.shape[1]):
            for k in range(3):
                a[v, u, k] += b[v, u, k] + c[v, u, k] + d[v, u, k]
    _expose(image, a)


@compiled
def _pulse(out, image, ids, level, tint):
    """Each region's pixels brighter by its level, with a haze of its colour."""
    for v in range(image.shape[0]):
        for u in range(image.shape[1]):
            i = ids[v, u]
            a = level[i]
            for c in range(3):
                out[v, u, c] = image[v, u, c] * (1.0 + 0.85 * a) + 0.10 * a * tint[i, c]


@compiled
def _trace(cover, hot, x, y, line, bead, size, reach):
    """Soft dots along the streams, the strongest kept at each pixel."""
    h, w = cover.shape
    for i in range(len(x)):
        ix, iy = int(np.round(x[i])), int(np.round(y[i]))
        for v in range(max(iy - reach, 0), min(iy + reach + 1, h)):
            for u in range(max(ix - reach, 0), min(ix + reach + 1, w)):
                away = ((u - x[i]) ** 2 + (v - y[i]) ** 2) / (size * size)
                cover[v, u] = max(cover[v, u], line[i] * np.exp(-away / 0.9))
                if bead[i] > 0.01:
                    hot[v, u] = max(hot[v, u], bead[i] * np.exp(-away / 2.6))


@compiled
def _lay(image, cover, hot, rgb, pale):
    """The streams of one colour over the picture. A bead's heart leans to the
    palette's pale grey, never to white."""
    h, w = cover.shape
    for v in range(h):
        for u in range(w):
            a = cover[v, u] + hot[v, u]
            if a > 0.01:
                a = min(a, 1.0)
                core = 0.75 * min(max(hot[v, u] - 0.35, 0.0), 1.0)
                for c in range(3):
                    image[v, u, c] += a * (rgb[c] * (1 - core) + pale[c] * core - image[v, u, c])


@compiled
def _stroke(image, x0, y0, x1, y1, rgb, strength, half):
    """One smooth line `half` pixels to each side (a dot, if it has no length)."""
    h, w = image.shape[:2]
    dx, dy = x1 - x0, y1 - y0
    length = max(dx * dx + dy * dy, 1e-9)
    pad = half + 1.5
    steep = abs(dy) > abs(dx)
    first, last = (min(y0, y1), max(y0, y1)) if steep else (min(x0, x1), max(x0, x1))
    for a in range(int(np.floor(first - pad)), int(np.ceil(last + pad)) + 1):
        t = ((a - y0) / dy if steep else (a - x0) / dx) if last - first > 0.5 else 0.0
        t = min(max(t, 0.0), 1.0)
        middle = x0 + t * dx if steep else y0 + t * dy
        for b in range(int(np.floor(middle - 1.5 * pad)), int(np.ceil(middle + 1.5 * pad)) + 1):
            u, v = (b, a) if steep else (a, b)
            if u < 0 or v < 0 or u >= w or v >= h:
                continue
            s = min(max(((u - x0) * dx + (v - y0) * dy) / length, 0.0), 1.0)
            away = np.sqrt((u - x0 - s * dx) ** 2 + (v - y0 - s * dy) ** 2)
            cover = strength * min(max(half + 0.5 - away, 0.0), 1.0)
            for c in range(3):
                image[v, u, c] += cover * (rgb[c] - image[v, u, c])


@compiled
def _bytes(image, out):
    for v in range(image.shape[0]):
        for u in range(image.shape[1]):
            for c in range(3):
                out[v, u, c] = np.uint8(min(max(image[v, u, c], 0.0), 255.0))


class Net:
    """The circuits of one pass as flat arrays, on one side of the brain: where
    every unit sits, how lit it is and when; every drawn weight likewise."""

    #  Weights drawn between two layers: the strongest and busiest of them.
    LINES, LINES_OPEN = 60, 320

    def __init__(self, model: Model, circuits: dict, side: int, kinds: dict, opened: str = "",
                 frame: int = C.FRONTAL_PASSES - 1):
        at, tint, lit, when, region, layer = [], [], [], [], [], []
        a, b, size, carried, sign, starts = [], [], [], [], [], {}
        count = 0
        self.sheets = {}
        for name, c in circuits.items():
            sheets = model.slots(name, side, tuple(len(x.units) for x in c.layers))
            colour = tint_of(name, kinds) / 255.0
            for i, (x, spots) in enumerate(zip(c.layers, sheets)):
                starts[name, i] = count
                self.sheets[name, i] = (count, count + len(spots))
                at.append(spots), lit.append(x.lit), tint.append(np.tile(colour, (len(spots), 1)))
                reached = moments(name)[frame if name in IN_PASS else 0]
                when.append(np.full(len(spots), reached + SWEEP * i / max(len(c.layers) - 1, 1)))
                region.append(np.full(len(spots), ID[name])), layer.append(np.full(len(spots), i))
                count += len(spots)
            for link in c.links:
                strong = np.abs(link.weight) / max(float(np.abs(link.weight).max()), 1e-12)
                busy = strong * c.layers[link.a].lit[None]
                busy = busy / max(float(busy.max()), 1e-9) * (c.layers[link.a].lit.max() > 0)
                keep = np.argsort(-(0.35 * strong + busy).ravel())[:self.LINES_OPEN if name == opened else self.LINES]
                to, frm = np.unravel_index(keep, link.weight.shape)
                a.append(starts[name, link.a] + frm), b.append(starts[name, link.b] + to)
                size.append(strong[to, frm]), carried.append(busy[to, frm]), sign.append(link.weight[to, frm] >= 0)
        self.at, self.tint = np.concatenate(at).astype(np.float32), np.concatenate(tint).astype(np.float32)
        self.lit, self.when = np.concatenate(lit).astype(np.float32), np.concatenate(when).astype(np.float32)
        self.region, self.layer = np.concatenate(region), np.concatenate(layer)
        self.a, self.b = np.concatenate(a), np.concatenate(b)
        self.size, self.carried = np.concatenate(size).astype(np.float32), np.concatenate(carried).astype(np.float32)
        #  The WEIGHTS tab's colours: amber for a positive weight, blue for a negative one.
        self.line_tint = np.where(np.concatenate(sign)[:, None], np.array(_rgb(C.UI_ACCENT)),
                                  np.array(_rgb(C.UI_NEG))).astype(np.float32) / 255.0
        self.live = bool(self.lit.any())
        #  Units that also ran one pass earlier: their afterglow is that run's.
        self.again = np.isin(self.region, [ID[n] for n in IN_PASS]) & (frame > 0)

    def since(self, clock: float) -> np.ndarray:
        """Seconds since the signal last reached each unit; never negative (light
        fades as exp(-since): one negative second drew discs 900,000 px wide)."""
        ago = clock - self.when
        return np.where(self.again & (ago < 0) & (ago >= -PASS_S), ago + PASS_S, ago % CYCLE_S)


WORKERS = min(12, os.cpu_count() or 1)


class View:
    """One camera on the model: base() draws the brain, over() the streams on it.
    Apart, so that a resting brain is drawn once while light still runs along
    its streams."""

    def __init__(self, model: Model):
        self.model = model
        self.bg = np.array(_rgb(C.UI_BG), np.float32)
        self.grey = np.array(_rgb(C.UI_DIM), np.float32)
        self.pool = ThreadPoolExecutor(WORKERS, thread_name_prefix="brain3d")
        self.kept: dict = {}

    def _sheet(self, name, *shape, clear=True) -> np.ndarray:
        """A float picture to draw on, the same memory every frame. Asking for
        a new one cost ~6 ms each (Windows hands out its pages one by one),
        half of a frame in lines mode. So what pulse(), neurons() and over()
        return is good until their next call."""
        sheet = self.kept.get(name)
        if sheet is None or sheet.shape != shape:
            sheet = self.kept[name] = np.empty(shape, np.float32)
        if clear:
            sheet[:] = 0.0
        return sheet

    def _bands(self, function, h, before, after):
        """function(*before, first row, last row, *after) over the picture's rows."""
        edges = np.linspace(0, h, WORKERS * 2 + 1).astype(int)
        for job in [self.pool.submit(function, *before, int(a), int(b), *after)
                    for a, b in zip(edges[:-1], edges[1:]) if b > a]:
            job.result()

    def _rows(self, function, h, *arrays):
        """function(rows of each array), on threads: work that is per pixel."""
        self._bands(lambda a, b: function(*(x[a:b] for x in arrays)), h, (), ())

    #  Pixels kept free at each side for the labels.
    margin = 0
    #  The point of the brain kept in the middle of the picture.
    target = np.zeros(3, np.float32)

    def camera(self, w, h, yaw, pitch, zoom=1.0):
        scale = zoom * min(max(w - 2 * self.margin, 200) / 1.80, h / 1.56)
        R = rotation(yaw, pitch)
        right, up, _ = R @ (self.target + np.array((0.0, 0.0, -0.09), np.float32))
        return R, scale, (w / 2 - scale * right, h / 2 + scale * up)

    def _layer(self, mesh: Mesh, w, h, R, scale, centre, cut, sink):
        """One mesh -> (distance, normal + fold, region + 1) at every pixel."""
        q, n = mesh.points @ R.T, mesh.normal @ R.T
        depth, ids = np.empty((h, w), np.float32), np.empty((h, w), np.uint8)
        facing = np.empty((h, w, 4), np.float32)
        self._bands(_raster, h, (depth, facing, ids),
                    ((centre[0] + scale * q[:, 0]).astype(np.float32), (centre[1] - scale * q[:, 1]).astype(np.float32),
                     q[:, 2].copy(), n[:, 0].copy(), n[:, 1].copy(), n[:, 2].copy(), mesh.fold, mesh.region,
                     mesh.faces, mesh.side, cut if cut else 9, sink))
        return depth, facing, ids

    def base(self, w, h, yaw, pitch, zoom=1.0, glass=0.55, cut=0, live=None, focus="", kinds=None,
             sharp=False, rough=False):
        """-> (float image, region id at every pixel).

        live: region -> 0..1. cut: -1 takes the left hemisphere away, as a
        cut-through picture does, +1 the right. sharp: draw at twice the size
        and average down, which smooths the outlines (for a brain at rest). rough: fewer triangles
        (for one that is turning)."""
        if sharp:
            keep, self.margin = self.margin, 2 * self.margin
            try:
                big, ids = self.base(2 * w, 2 * h, yaw, pitch, zoom, glass, cut, live, focus, kinds)
            finally:
                self.margin = keep
            return (big[::2, ::2] + big[1::2, ::2] + big[::2, 1::2] + big[1::2, 1::2]) / 4, ids[::2, ::2].copy()
        R, scale, centre = self.camera(w, h, yaw, pitch, zoom)
        live, kinds = live or {}, kinds or {}
        tint, glow = np.zeros((len(REGIONS), 3), np.float32), np.zeros(len(REGIONS), np.float32)
        slate = 0.72 * self.grey + 0.28 * np.array(_rgb(C.UI_MID), np.float32)
        for name, i in ID.items():
            level = live.get(name, 0.0)
            keep = 0.0 if name == "none" else 0.28 + 0.44 * level
            tint[i] = slate * (1 - keep) + tint_of(name, kinds) * keep
            glow[i] = 0.24 * level + (0.24 if name == focus else 0.0)
        #  Looking at the inner wall of the half that is left. There the midline
        #  parts step back: the brainstem hid the hippocampus behind it.
        medial = bool(cut) and R[2, 0] * cut > 0
        if medial or glass > 0.9:
            glow *= 0.55                     # solid, not glass: the same glow looked neon
        _, facing_d, ids_d = self._layer(self.model.deep, w, h, R, scale, centre, cut, 1.0 if medial else 0.0)
        _, facing_c, ids_c = self._layer(self.model.rough if rough else self.model.cortex, w, h, R, scale, centre,
                                         cut, 0.0)
        image, ids = np.empty((h, w, 3), np.float32), np.empty((h, w), np.uint8)
        self._bands(_paint, h, (image, ids),
                    (facing_d, ids_d, facing_c, ids_c, tint, glow, self.grey, self.bg, np.float32(glass), medial))
        return image, ids

    def lines(self, w, h, yaw, pitch, zoom=1.0, cut=0, live=None, focus="", kinds=None, opened=""):
        """The line mode's still part -> (float image, region id at every pixel):
        the brain as a wire mesh, its near side bright and its far side faint."""
        R, scale, centre = self.camera(w, h, yaw, pitch, zoom)
        live, kinds = live or {}, kinds or {}
        points, normal, region, side, border = self.model.wire
        #  What is in front, from a half-size drawing of the solid surface.
        depth, _, ids = self._layer(self.model.rough, w // 2 + 1, h // 2 + 1, R, scale / 2,
                                    (centre[0] / 2, centre[1] / 2), cut, 0.0)
        q = points @ R.T
        x, y, far = centre[0] + scale * q[..., 0], centre[1] - scale * q[..., 1], q[..., 2]
        front = normal @ R[2]
        u, v = np.clip(x[:, 1] / 2, 0, w // 2).astype(int), np.clip(y[:, 1] / 2, 0, h // 2).astype(int)
        seen = (front > 0.0) & (far[:, 1] > depth[v, u] - 0.035)
        deep = np.isin(region, [ID[n] for n in DEEP])
        level = np.array([live.get(n, 0.0) for n in REGIONS], np.float32)[region]
        strength = np.where(seen, 0.17 + 0.27 * level, 0.045 + 0.055 * level)
        strength = np.where(region == 0, np.where(seen, 0.13, 0.03), strength)
        strength = np.where(deep, 0.10 + 0.16 * level, strength) * np.where(border & seen, 1.5, 1.0)
        strength *= np.clip(0.85 + 0.45 * far[:, 1], 0.35, 1.2) * (side != (cut if cut else 9))
        if focus:
            strength = np.where(region == ID[focus], strength * 1.5, strength)
        if opened:
            strength = np.where(region == ID[opened], strength * 0.75, strength * 0.30)
            #  Close up, the other hemisphere's deep parts would sit on top of this one's.
            near = -cut or (1 if R[2, 0] >= 0 else -1)
            strength = np.where(deep & (side == -near), strength * 0.15, strength)
        tint = np.stack([(0.25 * self.grey + 0.75 * np.array(_rgb(C.UI_MID))) if n == "none" else tint_of(n, kinds)
                         for n in REGIONS]).astype(np.float32)[region] / 255.0
        keep = np.flatnonzero(strength > 0.004)
        s, tint = strength[keep].astype(np.float32), tint[keep]
        x, y = x[keep].astype(np.float32), y[keep].astype(np.float32)

        def part(k, n):
            #  Light only adds up, so threads can each draw a share of the mesh.
            glow = self._sheet(("mesh", k), h, w, 3)
            for i, j in ((0, 1), (1, 2)):
                _threads(glow, x[k::n, i], y[k::n, i], x[k::n, j], y[k::n, j], s[k::n], s[k::n], tint[k::n])
            return glow
        glows = [job.result() for job in [self.pool.submit(part, k, 4) for k in range(4)]]
        image = np.empty((h, w, 3), np.float32)
        image[:] = self.bg
        self._rows(_expose_sum, h, image, *glows)
        ids = np.repeat(np.repeat(np.maximum(ids, 1) - 1, 2, 0), 2, 1)[:h, :w].copy()
        return image, ids

    def frame_of(self, name: str, side: int, nets: dict, w, h, yaw, pitch) -> tuple:
        """-> (target, zoom) that fills the picture with one region's network."""
        net = nets[side]
        at = net.at[net.region == ID[name]]
        middle = 0.5 * (at.min(0) + at.max(0))
        across = (at - middle) @ rotation(yaw, pitch)[:2].T
        reach = np.maximum(np.abs(across).max(0), 0.02)
        fit = min(0.5 * max(w - 2 * self.margin, 200) / reach[0], 0.40 * h / reach[1])
        whole = min(max(w - 2 * self.margin, 200) / 1.80, h / 1.56)
        #  camera() looks a little below its target; take that back out here.
        return (middle + np.array((0.0, 0.0, 0.09))).astype(np.float32), float(np.clip(0.86 * fit / whole, 1.0, 14.0))

    def sides(self, R, cut, near=False) -> list:
        """[(side, how much of it to show)]: both halves, the far one fainter.
        Drawing only the near one read as half a brain. near: that one alone,
        for a region we are inside of, where the other would sit behind it."""
        if cut:
            return [(-cut, 1.0)]
        if near:
            return [(1 if R[2, 0] >= 0 else -1, 1.0)]
        return [(side, float(1.0 + 0.55 * min(side * R[2, 0], 0.0))) for side in (1, -1)]

    def pulse(self, image, ids, level, kinds) -> np.ndarray:
        """The image with every region as much brighter as `level` (one number a
        region) says: a whole lobe glowing as the signal reaches it."""
        tint = np.stack([tint_of(n, kinds or {}) for n in REGIONS]).astype(np.float32)
        out = self._sheet("pulse", *image.shape, clear=False)
        self._rows(lambda o, i, r: _pulse(o, i, r, level.astype(np.float32), tint), len(image), out, image, ids)
        return out

    def neurons(self, image, nets, yaw, pitch, zoom=1.0, cut=0, clock=0.0, opened=""):
        """The image with the networks standing in it. nets: side -> Net, of the
        pass `clock` (seconds into the replay) is in. Light runs from layer to
        layer as the signal does; how far a unit lights up is what it did on
        this percept."""
        h, w = image.shape[:2]
        R, scale, centre = self.camera(w, h, yaw, pitch, zoom)
        pale = np.array(_rgb(C.UI_FG), np.float32) / 255.0

        def half(side, much):
            glow, net = self._sheet(("units", side), h, w, 3), nets[side]
            q = net.at @ R.T
            x, y = (centre[0] + scale * q[:, 0]).astype(np.float32), (centre[1] - scale * q[:, 1]).astype(np.float32)
            here = np.full(len(REGIONS), 0.16 if opened else 1.0, np.float32)
            if opened:
                here[ID[opened]] = 1.0
            here = here[net.region] * much * np.clip(0.95 + 0.5 * q[:, 2], 0.5, 1.2)
            since = net.since(clock)
            flash, after = np.exp(-since / 0.28), np.exp(-since / 1.3)
            a, b = net.a, net.b
            still = 0.035 + 0.070 * net.size + net.carried * (0.08 + 0.24 * after[a])
            strength = ((still + 0.60 * net.carried * flash[a]) * here[a]).astype(np.float32)
            _threads(glow, x[a], y[a], x[b], y[b], strength, strength, net.line_tint)
            #  A bead on every busy weight, between its two layers' moments.
            along = since[a] / np.maximum(net.when[b] - net.when[a], 1e-3)
            run = (along < 1.0) & (net.carried > 0.12)
            if run.any():
                i, j, t = a[run], b[run], along[run].astype(np.float32)
                t0 = np.maximum(t - 0.22, 0.0)
                bead = (1.7 * net.carried[run] * here[i]).astype(np.float32)
                _threads(glow, x[i] + t0 * (x[j] - x[i]), y[i] + t0 * (y[j] - y[i]), x[i] + t * (x[j] - x[i]),
                         y[i] + t * (y[j] - y[i]), 0 * bead, bead, 0.5 * net.line_tint[run] + 0.5 * pale)
            lit = net.lit
            radius = (np.clip(0.0050 * scale, 1.5, 6.5) * (0.62 + lit * (0.25 + 0.55 * flash))
                      * np.clip(1 + 0.5 * q[:, 2], 0.7, 1.4))
            white = (lit * (0.10 + 0.20 * after + 0.70 * flash))[:, None]
            _cells(glow, x, y, radius.astype(np.float32),
                   ((0.18 + lit * (0.30 + 0.45 * after + 1.0 * flash)) * here).astype(np.float32),
                   (lit * (0.05 + 0.12 * after + 0.85 * flash) * here).astype(np.float32),
                   (net.tint * (1 - white) + pale * white).astype(np.float32))
            return glow
        glows = [job.result() for job in [self.pool.submit(half, *s) for s in self.sides(R, cut, bool(opened))]]
        self.placed_at(nets, w, h, yaw, pitch, zoom, cut)
        if len(glows) == 2:
            glows[0] += glows[1]
        out = self._sheet("neurons", h, w, 3, clear=False)
        out[:] = image
        self._rows(_expose, h, out, glows[0])
        return out

    #  Where the units of the last network drawn are: (x, y, Net, side).
    placed = None

    def placed_at(self, nets, w, h, yaw, pitch, zoom=1.0, cut=0) -> tuple:
        """Where every unit lands on the picture, on the side nearest to us."""
        R, scale, centre = self.camera(w, h, yaw, pitch, zoom)
        side = self.sides(R, cut, near=True)[0][0]
        q = nets[side].at @ R.T
        self.placed = (centre[0] + scale * q[:, 0], centre[1] - scale * q[:, 1], nets[side], side)
        return self.placed

    def spots(self, ids, yaw, pitch, zoom=1.0, cut=0) -> dict:
        """Where each region's label should point: name -> (x, y), or None when
        the region cannot be seen from here."""
        h, w = ids.shape
        R, scale, centre = self.camera(w, h, yaw, pitch, zoom)
        side = -cut or (1 if R[2, 0] >= 0 else -1)
        step = 4
        small = ids[::step, ::step]
        count = np.bincount(small.ravel(), minlength=len(REGIONS))
        out = {}
        for name, number in ID.items():
            if name == "none":
                continue
            if count[number] < 6:
                out[name] = None
                continue
            x, y, z = ANCHOR[name]
            q = R @ np.array((x * side, y, z), np.float32)
            px, py = centre[0] + q[0] * scale, centre[1] - q[1] * scale
            if not (0 <= px < w and 0 <= py < h and ids[int(py), int(px)] == number):
                #  Its usual spot is hidden: the visible piece nearest to it.
                rows, cols = np.nonzero(small == number)
                best = np.argmin((cols * step - px) ** 2 + (rows * step - py) ** 2)
                #  A little inwards from that edge, so the dot sits on the region.
                near = (np.abs(cols - cols[best]) < 8) & (np.abs(rows - rows[best]) < 8)
                px, py = cols[near].mean() * step, rows[near].mean() * step
            out[name] = (float(px), float(py))
        return out

    def point(self, name, w, h, yaw, pitch, zoom=1.0, cut=0) -> tuple:
        """Where an anchor (the eye, the ear) lands on the picture."""
        R, scale, centre = self.camera(w, h, yaw, pitch, zoom)
        side = -cut or (1 if R[2, 0] >= 0 else -1)
        q = R @ (np.array(ANCHOR[name], np.float32) * np.array((side, 1, 1), np.float32))
        return centre[0] + q[0] * scale, centre[1] - q[1] * scale, float(q[2])

    def over(self, image, streams, yaw, pitch, zoom=1.0, cut=0, clock=0.0, leaders=()) -> np.ndarray:
        """The image with each connection drawn on it as a line, and light crossing
        it when its source has run and its target is about to (clock: seconds
        into the replay). streams: name -> (level 0..1, colour, is it cut).
        leaders: (points, colour, strength) of the label lines."""
        h, w = image.shape[:2]
        R, scale, centre = self.camera(w, h, yaw, pitch, zoom)
        by_colour: dict = {}
        for side, weight in self.sides(R, cut):
            for name, (level, colour, severed) in streams.items():
                if name not in self.model.curves:
                    continue
                q = (self.model.curves[name] * np.array((side, 1, 1), np.float32)) @ R.T
                t = np.linspace(0, 1, len(q))
                line = np.full(len(q), 0.16 + 0.26 * level)
                bead = np.zeros(len(q))
                if severed:
                    line = np.where((t * 26).astype(int) % 2 == 0, 0.75, 0.0)
                elif level > 0:
                    for lands in arrivals(name):
                        head = 1.25 * ((clock - lands + TRAVEL) % CYCLE_S) / TRAVEL
                        if head < 2.6:       # crossed at 1.25; the rest is its tail leaving
                            behind = head - t
                            bead = np.maximum(bead, level * np.where(behind < 0, np.exp(-(behind / 0.03) ** 2),
                                                                     np.exp(-behind / 0.22)))
                dim = weight * np.clip(0.82 + 0.35 * q[:, 2], 0.5, 1.0)
                by_colour.setdefault(colour, []).append(np.stack(
                    [centre[0] + q[:, 0] * scale, centre[1] - q[:, 1] * scale, line * dim, bead * dim], 1))
        out = self._sheet("over", h, w, 3, clear=False)
        out[:] = image
        size = max(0.9, scale / 400)
        reach = int(np.ceil(2.6 * size))

        def trace(colour, curves):
            x, y, line, bead = np.concatenate(curves).T
            cover, hot = self._sheet(("cover", colour), h, w), self._sheet(("hot", colour), h, w)
            _trace(cover, hot, x, y, line, bead, size, reach)
            return cover, hot
        for colour, job in [(c, self.pool.submit(trace, c, curves)) for c, curves in by_colour.items()]:
            cover, hot = job.result()
            rgb, pale = np.array(_rgb(colour), np.float32), np.array(_rgb(C.UI_FG), np.float32)
            self._rows(lambda o, c, b: _lay(o, c, b, rgb, pale), h, out, cover, hot)
        for corners, colour, strength in leaders:
            rgb = np.array(_rgb(colour), np.float32)
            for (x0, y0), (x1, y1) in zip(corners[:-1], corners[1:]):
                _stroke(out, float(x0), float(y0), float(x1), float(y1), rgb, float(strength), 0.75)
            #  A dot where the line lands.
            x, y = (float(v) for v in corners[-1])
            _stroke(out, x - 0.01, y, x + 0.01, y, rgb, 1.0, 2.2)
        return out


# ---------------------------------------------------------------------------
# The tab
# ---------------------------------------------------------------------------

#  Regions with a label, and what one with no live number says.
LABELLED = ("frontal", "motor", "parietal", "dorsal", "occipital", "ventral", "temporal", "STS",
            "POT", "thalamus", "pulvinar", "LGN", "MGN", "hippocampus", "amygdala")
DEEP = ("thalamus", "pulvinar", "LGN", "MGN", "hippocampus", "amygdala")
SHORT = {"ventral": "ventral stream", "dorsal": "dorsal stream"}
GLASS = (("glass", 0.50), ("clear", 0.22), ("solid", 1.0))
TOP, BOTTOM, COLUMN, STEP = 62, 24, 168, 37


class Tab:
    """The BRAIN 3D tab: camera, labels and buttons on the console's canvas.

    drag turns it, the wheel zooms, a click focuses a region, a double-click
    opens it up -- the same as on ROUTING, and lit by the same numbers.

    Two modes: "surface", and "lines", where a click on a region also flies in
    to the network standing open inside it (a second click flies back out)."""

    def __init__(self, console):
        self.console = console
        self.view = None
        self.failed = ""
        self.yaw, self.pitch, self.zoom, self.cut = -52.0, 24.0, 1.0, 0
        self.goal = None                     # (yaw, pitch) the camera is easing to
        self.mode = "surface"
        self.opened = ""                     # lines: the region we are inside of
        self.aim = None                      # (target, zoom) the camera is easing to
        self.nets: dict = {}                 # side -> Net on the final pass, for net_key
        self.passes: list = []               # the same for each of frontal's passes
        self.turned = None                   # when the spin last moved (monotonic)
        self.clock = None                    # a fixed moment of the replay (screenshots)
        self.net_key = None
        self.glass = 0
        self.show = {"streams": True, "labels": True, "spin": False}
        self.building = self.looping = self.moving = False
        self.grab = None                     # mouse press: (x, y, yaw, pitch, dragged)
        self.key = self.base = self.ids = None
        self.columns = {"left": [], "right": []}
        self.hidden: list = []
        self.hits: list = []                 # (box, action) under the mouse
        self.hover = ""
        self.streams: dict = {}
        self.leaders: list = []
        self.size = (0, 0)

    # -- getting ready ---------------------------------------------------------
    def build(self) -> None:
        """Shape the brain on a thread (~5 s, the first time ~15 s to compile)."""
        import threading
        if self.building or self.view is not None:
            return
        self.building = True

        def work():
            try:
                if njit is None:
                    raise RuntimeError("the 3-D view needs numba: python -m pip install numba")
                view = View(Model())
                view.base(64, 48, 0, 0)
                small, _ = view.lines(64, 48, 0, 0)
                small = view.pulse(small, np.zeros((48, 64), np.uint8), beat(0.0), {})
                small = view.over(small,
                                  {"LGN->occipital": (1, C.UI_COOL, False)}, 0, 0, clock=0.3,
                                  leaders=[(((5, 5), (30, 20)), C.UI_MID, 0.5)])
                _bytes(small, np.empty(small.shape, np.uint8))      # compiled now, not on the first drag
                self.view = view
            except Exception as failure:                      # noqa: BLE001
                self.failed = str(failure)
        threading.Thread(target=work, daemon=True).start()

    # -- what is live ----------------------------------------------------------
    def _live(self) -> dict:
        c = self.console
        if c.thought is None:
            return {}
        live = {name: c._node_live(name) for name in LABELLED if name != "thalamus"}
        live["thalamus"] = max(live[n] for n in ("pulvinar", "LGN", "MGN"))
        return live

    def _streams(self) -> dict:
        """connection -> (level, colour, cut), from what it carried on this pass."""
        c = self.console
        t = c.thought
        cut = c.engine.brain.wiring.cut if c.engine else set()
        carried = dict(t.carried[c.frame]) if t is not None else {}
        out = {}
        for name in self.view.model.curves:
            if name.startswith("input->"):
                level = 1.0 if t is not None and t.gains[c.frame][name[7:]] > 0 else 0.0
            else:
                level = c._level(name, float(carried.get(name, 0.0)))
            colour = C.UI_ACCENT if level > 0.01 else C.UI_DIM
            if name == "amygdala->motor" and level > 0.01 and t.top:
                colour = C.UI_ALERT if t.abstained else C.UI_GOOD
            if name in cut:
                colour = C.UI_ALERT
            out[name] = (level, colour, name in cut)
        return out

    def _circuits(self):
        """{region: Circuit} for each pass; the same networks at rest before the
        first percept; None while the model is still loading."""
        c = self.console
        return getattr(c.thought, "circuits", None) or getattr(c.engine, "resting", None)

    def _build_nets(self, kinds) -> None:
        circuits = self._circuits()
        key = (id(circuits), self.opened)
        if key != self.net_key:
            self.net_key = key
            self.passes = [] if circuits is None else [
                {side: Net(self.view.model, shown, side, kinds, self.opened, frame) for side in (1, -1)}
                for frame, shown in enumerate(circuits)]
            self.nets = self.passes[-1] if self.passes else {}

    # -- the replay ------------------------------------------------------------
    def _now(self) -> float:
        """Seconds into the replay. It starts when a percept arrives. Inside a
        region, its own moment over and over, at half speed."""
        import time
        if self.clock is not None:
            return self.clock
        clock = time.monotonic() - self.console._rag_since
        if self.opened:
            return moments(self.opened)[-1] + 0.5 * (clock % 2.6)
        return clock % CYCLE_S

    def _computing(self) -> dict:
        """region -> how lately the model ran it (1 = this instant), while a
        percept is being computed: this is live, not the replay."""
        import time
        c = self.console
        if c.engine is None or c.status != "thinking...":
            return {}
        now = time.monotonic()
        return {r: float(np.exp(-(now - t) / 0.18)) for r, t in list(c.engine.now.items()) if now - t < 0.7}

    def _caption(self) -> str:
        """What the light is doing, and how long that really took."""
        c = self.console
        live = self._computing()
        if live:
            return "computing now: %s" % max(live, key=live.get)
        if c.thought is None or c.status == "thinking...":
            return ""
        clock, lit = self._now(), self._live()
        reached = [(t, r) for r in (*ONCE, *IN_PASS) if lit.get(r, 0) > 0 for t in moments(r) if t <= clock]
        if not reached:
            return ""
        latest = max(t for t, _ in reached)
        runs, words = getattr(c.thought, "runs", None) or {}, []
        for t, region in reached:
            if t == latest:
                #  The last runs are the ones that answered (a familiar answer is read twice).
                rows = [r for r in runs.get(region, []) if r[1] is not None][-len(moments(region)):]
                k = moments(region).index(t)
                words.append(region + (" %.1f ms" % (rows[k][1] - rows[k][0]) if k < len(rows) else ""))
        where = "pass %d of %d, " % (pass_at(clock) + 1, C.FRONTAL_PASSES) if any(
            r in IN_PASS for t, r in reached if t == latest) else ""
        return "replay, slowed %.0fx:  %s%s" % (1000 * CYCLE_S / max(c.thought.elapsed_ms, 1.0), where,
                                                ", ".join(words))

    def open(self, name: str) -> None:
        """Lines: fly in to a region's network, or back out ("")."""
        if self.mode != "lines" or self.view is None:
            return
        self.opened = name if name in FLOW and self.nets else ""
        #  What opens is the final pass; the replay's own pass is the outside view's.
        self.show["spin"] = self.show["spin"] and not self.opened
        if not self.opened:
            self.aim = (np.zeros(3, np.float32), 1.0)
        else:
            side = -self.cut or (1 if rotation(self.yaw, self.pitch)[2, 0] >= 0 else -1)
            self.aim = self.view.frame_of(self.opened, side, self.nets, *self.size, self.yaw, self.pitch)
        self.console._dirty = True

    # -- drawing -----------------------------------------------------------------
    def draw(self, width: int, height: int) -> None:
        c, canvas = self.console, self.console.canvas
        w, h = width, height - TOP - BOTTOM
        if self.view is None:
            self.build()
            canvas.create_text(width / 2, height / 2, font=C.UI_FONT_SMALL,
                               fill=C.UI_ALERT if self.failed else C.UI_MID,
                               text=self.failed or "shaping the brain...")
            self._loop()
            return
        self.view.margin = COLUMN + 4 if self.show["labels"] or self.opened else 20
        kinds = self.kinds = {n: c.kind_colour(n) for n in LABELLED}
        live = self._live()
        self.size = (w, h)
        lines = self.mode == "lines"
        if lines:
            self._build_nets(kinds)
        camera = (w, h, round(self.yaw, 2), round(self.pitch, 2), round(self.zoom, 3), self.cut,
                  *self.view.target.round(4))
        key = camera + (self.mode, self.opened, self.glass, self.view.margin, c.focus, tuple(live.values()),
                        self.moving)
        if key != self.key:
            self.key = key
            focus = c.focus if c.focus in ID else ""
            if lines:
                self.base, self.ids = self.view.lines(w, h, self.yaw, self.pitch, self.zoom, self.cut, live,
                                                      focus, kinds, self.opened)
            else:
                self.base, self.ids = self.view.base(
                    w, h, self.yaw, self.pitch, self.zoom, GLASS[self.glass][1], self.cut, live, c.focus,
                    kinds, sharp=not self.moving, rough=self.moving)
        #  Inside a region its own weights are the lines to read, not the tracts.
        self.streams = self._streams() if self.show["streams"] and not self.opened else {}
        self.hits = []
        self.leaders = []
        labels = self._place(w, h, kinds, live) if self.show["labels"] and not self.opened else []
        c._image("brain", self._picture(), 0, TOP)
        if self.opened:
            self._inside(w, h, kinds)
        elif lines and not self.nets and c.engine is not None:
            canvas.create_text(width / 2, height - BOTTOM - 14, fill=C.UI_DIM, font=C.UI_FONT_TINY,
                               text="no network to show")
        for name, x, y, anchor, colour, note, dim in labels:
            bright = name in (c.focus, self.hover)
            item = canvas.create_text(x, TOP + y - 7, anchor=anchor, font=C.UI_FONT_LABEL,
                                      fill=C.UI_FG if bright else colour, text=SHORT.get(name, name))
            box = canvas.bbox(item)
            canvas.create_text(x, TOP + y + 8, anchor=anchor, font=C.UI_FONT_TINY,
                               fill=C.UI_DIM if dim else C.UI_MID, text=note)
            self.hits.append(((box[0], box[1], box[2], box[3] + 14), ("region", name, dim)))
        #  Under the brain: beside the buttons, three lobes' times ran into them.
        self.said = canvas.create_text(width / 2, height - BOTTOM - 8, fill=C.UI_COOL, font=C.UI_FONT_TINY,
                                       text=self._caption())
        if self.streams and c.thought is not None:
            for name, sense in (("eye", "LGN"), ("ear", "MGN")):
                if c.thought.gains[c.frame][sense] > 0:
                    x, y, near = self.view.point(name, w, h, self.yaw, self.pitch, self.zoom, self.cut)
                    if near > -0.35:
                        canvas.create_text(x, TOP + y + 12, fill=C.UI_MID, font=C.UI_FONT_TINY, text=name)
        self._buttons(width)
        self._loop()

    said = None                              # the caption's canvas item

    def _picture(self):
        from PIL import Image
        clock, image, live = self._now(), self.base, self._computing()
        level = beat(clock)
        lit = self._live()
        if live:
            level = np.array([live.get(n, 0.0) for n in REGIONS], np.float32)
        elif not lit or self.console.status == "thinking...":
            level[:] = 0.0
        else:
            level *= np.array([lit.get(n, 0.0) for n in REGIONS], np.float32)
        if level.any() and not self.opened:
            image = self.view.pulse(image, self.ids, level, self.kinds)
        if self.mode == "lines" and self.nets:
            nets = self.nets if self.opened else self.passes[pass_at(clock)]
            image = self.view.neurons(image, nets, self.yaw, self.pitch, self.zoom, self.cut, clock, self.opened)
        image = self.view.over(image, self.streams, self.yaw, self.pitch, self.zoom, self.cut,
                               clock=clock, leaders=self.leaders)
        out = np.empty(image.shape, np.uint8)
        self.view._rows(_bytes, len(out), image, out)
        return Image.fromarray(out)

    def _inside(self, w, h, kinds) -> None:
        """The opened region: a number over each layer, what each one is down the
        left, and the names of units that have one."""
        c, canvas, name = self.console, self.console.canvas, self.opened
        circuit = self._circuits()[-1][name]
        x, y, net, side = self.view.placed
        line = c._line_px() + 2
        top = TOP + 14
        canvas.create_text(12, top, anchor="nw", text=SHORT.get(name, name), fill=kinds[name], font=C.UI_FONT_TITLE)
        top += 2 * line
        for i, layer in enumerate(circuit.layers):
            lo, hi = net.sheets[name, i]
            mx, my = float(x[lo:hi].mean()), float(y[lo:hi].min())
            canvas.create_text(mx, TOP + max(my - 14, 8), text=str(i + 1), fill=C.UI_FG, font=C.UI_FONT_LABEL)
            canvas.create_text(12, top, anchor="nw", text=str(i + 1), fill=C.UI_FG, font=C.UI_FONT_DATA)
            words = "%s\n%s of %s units" % (layer.label, len(layer.units), f"{layer.total:,}") \
                if len(layer.units) < layer.total else "%s\n%s" % (
                    layer.label, "all %d units" % layer.total if layer.total > 1 else "1 unit")
            item = canvas.create_text(30, top, anchor="nw", text=words, fill=C.UI_MID, font=C.UI_FONT_TINY,
                                      width=COLUMN + 40)
            top = canvas.bbox(item)[3] + 6
            if layer.names:
                #  Names on the outer side of the layer, spread so none overlap.
                right = mx >= float(x[net.region == ID[name]].mean())
                low = -1e9
                for k in np.argsort(y[lo:hi]):
                    at = max(float(y[lo + k]), low)
                    low = at + line - 2
                    canvas.create_text(float(x[lo + k]) + (9 if right else -9), TOP + at, anchor="w" if right else "e",
                                       text=layer.names[k][:24], font=C.UI_FONT_TINY,
                                       fill=c._blend(C.UI_DIM, C.UI_FG, float(layer.lit[k]) ** 0.5))
        sources = ", ".join(dict.fromkeys(link.source for link in circuit.links if link.source != "vote"))
        if any(link.source == "vote" for link in circuit.links):
            #  Those lines are not weights: say what they are.
            sources += "; a memory's line\nto its name is how strongly it was recalled"
        canvas.create_text(12, top + 4, anchor="nw", fill=C.UI_DIM, font=C.UI_FONT_TINY, width=COLUMN + 60,
                           text="every line is one real weight\n(%s):\namber +, blue -.\na unit is as bright as it\n"
                                "fired on this input." % sources)

    def _place(self, w, h, kinds, live) -> list:
        """Labels in two columns beside the brain, each with a line to its region."""
        c = self.console
        spots = self.view.spots(self.ids, self.yaw, self.pitch, self.zoom, self.cut)
        if self.mode == "lines" and self.nets:
            #  Nothing is hidden in a wire brain: labels point at the networks.
            x, y, net, _ = self.view.placed_at(self.nets, w, h, self.yaw, self.pitch, self.zoom, self.cut)
            for name in FLOW:
                mine = net.region == ID[name]
                spots[name] = (float(x[mine].mean()), float(y[mine].mean()))
            for name in LABELLED:
                if spots.get(name) is None:
                    spots[name] = self.view.point(name, w, h, self.yaw, self.pitch, self.zoom, self.cut)[:2]
        if not self.moving or not (self.columns["left"] or self.columns["right"]):
            #  Which column, and in what order, is decided when the brain rests:
            #  decided while it turned, labels swapped places under the mouse.
            seen = sorted((n for n in LABELLED if spots[n]), key=lambda n: spots[n][0])
            half = (len(LABELLED) + 1) // 2
            left = min(half, max(sum(spots[n][0] < w / 2 for n in seen), len(seen) - half))
            self.columns = {"left": sorted(seen[:left], key=lambda n: spots[n][1]),
                            "right": sorted(seen[left:], key=lambda n: spots[n][1])}
            for name in (n for n in LABELLED if not spots[n]):
                self.columns[min(self.columns, key=lambda k: len(self.columns[k]))].append(name)
        out = []
        for side, names in self.columns.items():
            step = min(STEP, (h - 30) / max(len(names), 1))
            wanted, low = [], 12.0
            for name in names:
                y = max(spots[name][1] if spots[name] else low, low)
                wanted.append(y)
                low = y + step
            limit = h - 24.0
            for i in range(len(names) - 1, -1, -1):
                wanted[i] = min(wanted[i], limit)
                limit = wanted[i] - step
            x, anchor, stub = (COLUMN - 8, "e", 1) if side == "left" else (w - COLUMN + 8, "w", -1)
            for name, y in zip(names, wanted):
                spot, dim = spots[name], spots[name] is None
                note = "out of sight" if dim else c.brain_note(name)
                silent = c.thought is not None and live.get(name, 0.0) == 0
                colour = C.UI_DIM if dim or silent else kinds[name]
                out.append((name, x, y, anchor, colour, note[:20], dim))
                if spot:
                    x0 = x + stub * 7
                    self.leaders.append((((x0, y), (x0 + stub * 16, y), spot),
                                         C.UI_ACCENT if name == c.focus else C.UI_MID,
                                         0.85 if name == c.focus else 0.50))
        return out

    def _buttons(self, width) -> None:
        canvas = self.console.canvas
        x, pad = 12, 8 if width > 760 else 4

        def button(text, action, on):
            nonlocal x
            item = canvas.create_text(x + pad, 43, anchor="w", text=text, font=C.UI_FONT_TINY,
                                      fill=C.UI_ACCENT if on else C.UI_MID)
            box = canvas.bbox(item)
            box = (box[0] - pad, box[1] - 3, box[2] + pad, box[3] + 3)
            canvas.tag_lower(canvas.create_rectangle(*box, fill=C.UI_PANEL, outline=C.UI_ACCENT_DIM
                                                     if on else C.UI_EDGE_IDLE), item)
            self.hits.append((box, action))
            x = box[2] + 4
        for name in ("surface", "lines"):
            button(name, ("mode", name), self.mode == name)
        x += pad
        at = self.goal or (self.yaw, self.pitch)
        for name, spot in VIEWS.items():
            button("cut-through" if name == "cut" else name, ("view", name),
                   at == spot and (name == "cut") == bool(self.cut))
        x += pad
        for name in self.show:
            button(name, ("toggle", name), self.show[name])
        if self.mode == "surface":
            button(GLASS[self.glass][0], ("glass",), False)
        elif self.opened:
            button("back out", ("out",), False)

    # -- the clock -----------------------------------------------------------------
    def _loop(self) -> None:
        if not self.looping:
            self.looping = True
            self.console.root.after(30, self._frame)

    def _frame(self) -> None:
        """Turns, spins, and runs the beads of light; stops when the tab closes."""
        import time
        c = self.console
        if c.tab != "brain":
            self.looping = self.moving = False
            return
        start, wait = time.monotonic(), 66
        if self.view is None:
            if self.failed:
                self.looping = False
                c._dirty = True
                return
            wait = 200
        else:
            turning = self.goal is not None or self.aim is not None or bool(self.grab and self.grab[4])
            if self.aim is not None:
                target, zoom = self.aim
                gap = float(np.abs(target - self.view.target).max()) * zoom + abs(np.log(zoom / self.zoom))
                if gap < 0.01:
                    self.view.target, self.zoom, self.aim = target, zoom, None
                else:
                    self.view.target = self.view.target + 0.26 * (target - self.view.target)
                    self.zoom *= (zoom / self.zoom) ** 0.26
            if self.goal is not None:
                turn = (self.goal[0] - self.yaw + 180) % 360 - 180
                rise = self.goal[1] - self.pitch
                if abs(turn) + abs(rise) < 0.6:
                    self.yaw, self.pitch, self.goal = self.goal[0], self.goal[1], None
                else:
                    self.yaw, self.pitch = self.yaw + 0.22 * turn, self.pitch + 0.22 * rise
            elif self.show["spin"] and self.grab is None:
                #  By the clock, not by the frame: a slow frame turns further.
                self.yaw += C.UI_SPIN_DEG_S * min(start - (self.turned or start), 0.25)
                self.turned = start
                turning = True
            if not self.show["spin"] or self.grab is not None:
                self.turned = None
            self.yaw = (self.yaw + 180) % 360 - 180
            if turning or self.moving or self.key is None:
                self.moving = turning
                c._draw(side=False)
                wait = 33
            elif c.root.state() == "iconic":
                wait = 500
            elif c.thought is not None or self._computing():
                photo = c._photos.get("brain")
                if photo is not None and (photo.width(), photo.height()) == self.size:
                    photo.paste(self._picture())
                    c.canvas.itemconfigure(self.said, text=self._caption())
            else:
                wait = 150
        spent = int(1000 * (time.monotonic() - start))
        c.root.after(max(wait - spent, 4), self._frame)

    # -- the mouse -------------------------------------------------------------------
    def _under(self, event):
        """The button, label or region at the mouse."""
        for (x0, y0, x1, y1), action in self.hits:
            if x0 <= event.x <= x1 and y0 <= event.y <= y1:
                return action
        x, y = event.x, event.y - TOP
        if self.mode == "lines" and self.nets and self.view.placed is not None:
            #  The unit under the mouse says which network is meant.
            px, py, net, _ = self.view.placed
            away = (px - x) ** 2 + (py - y) ** 2
            if self.opened:
                away = np.where(net.region == ID[self.opened], away, 1e9)
            if away.min() < 15 ** 2:
                return ("region", REGIONS[net.region[int(np.argmin(away))]], False)
            if self.opened:
                return ("out",) if 0 <= y < self.size[1] else None
        if self.ids is not None and 0 <= y < self.ids.shape[0] and 0 <= x < self.ids.shape[1]:
            name = REGIONS[self.ids[y, x]]
            if name != "none":
                return ("region", name, False)
        return None

    def press(self, event) -> None:
        self.grab = [event.x, event.y, self.yaw, self.pitch, False]
        self.goal = None

    def drag(self, event) -> None:
        if self.grab is None:
            return
        dx, dy = event.x - self.grab[0], event.y - self.grab[1]
        if self.grab[4] or abs(dx) + abs(dy) > 4:
            self.grab[4] = True
            self.yaw = self.grab[2] + 0.38 * dx
            self.pitch = float(np.clip(self.grab[3] + 0.38 * dy, -88, 88))

    def release(self, event) -> None:
        dragged, self.grab = bool(self.grab and self.grab[4]), None
        if dragged:
            return
        hit = self._under(event)
        if hit is None:
            return
        if hit[0] == "view":
            self.cut = -1 if hit[1] == "cut" else 0
            self.goal = VIEWS[hit[1]]
            self.show["spin"] = False
            self.open("")
        elif hit[0] == "mode":
            self.open("")
            self.mode = hit[1]
            if self.mode == "surface":
                self.opened, self.aim = "", (np.zeros(3, np.float32), 1.0)
        elif hit[0] == "out":
            self.open("")
        elif hit[0] == "toggle":
            self.show[hit[1]] = not self.show[hit[1]]
        elif hit[0] == "glass":
            self.glass = (self.glass + 1) % len(GLASS)
        elif hit[0] == "region":
            c = self.console
            c._set_focus(hit[1] if hit[1] in c.FOCUSABLE else "overview")
            if self.mode == "lines":
                self.open("" if hit[1] == self.opened else hit[1])
            elif hit[2]:
                self.look_at(hit[1])
        self.console._dirty = True

    def look_at(self, name: str) -> None:
        """Turn until a region that is out of sight faces us; for one buried in
        the middle, open the brain."""
        if name in DEEP:
            self.cut, self.goal = -1, VIEWS["cut"]
            return
        x, y, z = ANCHOR[name]
        side = -self.cut or (1 if self.yaw >= 0 else -1)
        self.goal = (float(np.degrees(np.arctan2(side * x, y))),
                     float(np.clip(np.degrees(np.arctan2(z, np.hypot(x, y))), -30, 60)))

    def region_at(self, event) -> str:
        hit = self._under(event)
        return hit[1] if hit and hit[0] == "region" else ""

    def wheel(self, event) -> None:
        self.aim = None
        self.zoom = float(np.clip(self.zoom * (1.12 if event.delta > 0 else 1 / 1.12), 0.6, 16.0))
        self.console._dirty = True

    def move(self, event) -> None:
        name = self.region_at(event) if self.grab is None else self.hover
        if name != self.hover:
            self.hover = name
            self.console._dirty = True
