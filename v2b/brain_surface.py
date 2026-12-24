"""
brain_surface.py -- the real brain BRAIN 3D is drawn on.

    python -m v2b.brain_surface            build data/brain_surface/surface.npz
                                           (fetches 11.5 MB from pypi.org once)

THE SHAPE is fsaverage5: the pial surface of FreeSurfer's average brain, made
from MRI scans of 40 people (Fischl et al. 1999), 10,242 points a hemisphere.
It ships inside the nilearn package; only its surface files are taken out and
nothing is installed. The first version of this tab shaped a brain out of
ellipsoids and random waves instead, and it looked like one.

THE LOBES are not in that file. They are grown here from seeds on known gyri,
in fsaverage's own millimetres (close to MNI): every point joins the seed it
is cheapest to walk to, and walking down into a sulcus is expensive, so the
borders settle in the real sulci. Good to about a gyrus, not an atlas.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import zipfile
import zlib

import numpy as np

from v2b import config_v2b as C

FOLDER = C.ROOT / "data" / "brain_surface"
FILE = FOLDER / "surface.npz"
PACKAGE = "https://pypi.org/pypi/nilearn/0.14.1/json"
PARTS = ("pial_left.gii.gz", "pial_right.gii.gz", "sulc_left.gii.gz", "sulc_right.gii.gz")
VERSION = 2

#  Region ids on the surface. The first is anatomy v2.B has no network for.
REGIONS = ("none", "frontal", "motor", "parietal", "dorsal", "occipital", "ventral", "temporal",
           "STS", "POT", "pulvinar", "LGN", "MGN", "thalamus", "hippocampus", "amygdala")
ID = {name: i for i, name in enumerate(REGIONS)}
#  mm -> the tab's units: 1 = 10 cm, the middle of the brain at the origin.
CENTRE, SCALE = np.array((0.0, -17.0, 15.0)), 0.01

#  Seeds, right hemisphere (x is mirrored for the left), and how far a region
#  may reach (mm of walking): the two streams follow a sulcus, so they are strips.
SEEDS = {
    "frontal": (999, ((50, 25, 10), (42, 35, 28), (40, 15, 45), (20, 30, 50), (12, 50, 35), (22, 62, 5),
                      (25, 35, -15), (12, 25, -20), (45, 38, -10), (5, 50, 10), (5, 42, 35), (6, 12, 58),
                      (25, 8, 58), (52, 12, 5), (5, 40, -12), (45, 8, 30))),
    "motor": (999, ((38, -16, 60), (50, -4, 45), (57, 2, 24), (22, -18, 70), (6, -20, 65))),
    "parietal": (999, ((25, -60, 62), (20, -50, 70), (58, -36, 38), (48, -45, 50), (8, -58, 45), (60, -28, 28),
                       (10, -70, 45), (36, -48, 55))),
    "dorsal": (13, ((28, -78, 28), (26, -70, 38), (28, -62, 46), (34, -52, 46), (40, -44, 44))),
    "occipital": (999, ((28, -90, 5), (15, -96, 0), (8, -80, 5), (38, -82, 0), (10, -75, -5), (12, -88, 22),
                        (30, -84, 18), (25, -85, -12), (45, -74, 2))),
    "ventral": (999, ((38, -50, -20), (38, -30, -24), (32, -10, -34), (55, -35, -24), (52, -15, -34),
                      (50, -58, -12), (40, 10, -36), (45, 5, -36), (62, -38, -12), (62, -20, -20))),
    "temporal": (999, ((62, -10, 0), (62, -25, 8), (56, 6, -10), (45, -22, 10), (62, -36, 14), (48, 14, -18))),
    "STS": (11, ((52, -42, 6), (54, -32, -2), (56, -20, -8), (56, -8, -14), (54, 0, -20))),
    "POT": (999, ((48, -62, 32), (54, -54, 18), (46, -70, 20), (52, -58, 40))),
    "none": (999, ((45, -26, 55), (57, -14, 38), (62, -8, 20), (25, -34, 68), (8, -36, 70), (40, -30, 62),
                   (5, 22, 28), (5, 2, 38), (5, -22, 38), (5, -44, 28), (5, 32, 8), (18, -22, -22), (20, -34, -12),
                   (5, -5, 10), (5, -20, 5), (5, 10, 0), (38, 5, 0), (38, -10, 5), (36, 16, 0))),
}
SULCUS = 5.0                     # how much dearer a step is at the bottom of a sulcus
SMOOTH = 5


def _gifti(path) -> list:
    """The arrays in a .gii.gz (plain XML around compressed numbers)."""
    import xml.etree.ElementTree as ET
    out = []
    for a in ET.fromstring(gzip.open(path).read()).iter("DataArray"):
        kind = {"NIFTI_TYPE_FLOAT32": "f4", "NIFTI_TYPE_INT32": "i4"}[a.get("DataType")]
        raw = base64.b64decode(a.find("Data").text)
        raw = zlib.decompress(raw) if "GZip" in a.get("Encoding") else raw
        shape = [int(a.get("Dim%d" % i)) for i in range(int(a.get("Dimensionality")))]
        out.append(np.frombuffer(raw, ("<" if "Little" in a.get("Endian") else ">") + kind).reshape(shape))
    return out


def fetch() -> None:
    """The four surface files, out of the nilearn wheel, checked by SHA-256."""
    from urllib.request import urlopen
    if all((FOLDER / p).exists() for p in PARTS):
        return
    FOLDER.mkdir(parents=True, exist_ok=True)
    wheel = next(u for u in json.load(urlopen(PACKAGE, timeout=60))["urls"] if u["filename"].endswith(".whl"))
    body = urlopen(wheel["url"], timeout=300).read()
    if hashlib.sha256(body).hexdigest() != wheel["digests"]["sha256"]:
        raise SystemExit("the download is damaged; run it again")
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        for part in PARTS:
            (FOLDER / part).write_bytes(z.read("nilearn/datasets/data/fsaverage5/" + part))


def normals(points, faces) -> np.ndarray:
    a, b, c = (points[faces[:, i]] for i in range(3))
    flat = np.cross(b - a, c - a)                     # length = twice the area: big faces count more
    out = np.zeros_like(points)
    for i in range(3):
        np.add.at(out, faces[:, i], flat)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def _lobes(points, faces, sulc, side: int) -> np.ndarray:
    """points x regions: how much each belongs to each. The seed it is cheapest
    to walk to, with the borders smoothed."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    pairs = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    length = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    deep = np.clip(sulc[pairs].mean(1), 0, None)
    graph = coo_matrix((length * (1 + SULCUS * deep), (pairs[:, 0], pairs[:, 1])), shape=(len(points),) * 2).tocsr()
    plain = coo_matrix((length, (pairs[:, 0], pairs[:, 1])), shape=(len(points),) * 2).tocsr()
    tree = cKDTree(points)
    cost = np.full((len(REGIONS), len(points)), np.inf)
    for name, (reach, seeds) in SEEDS.items():
        at = tree.query(np.array(seeds, float) * (side, 1, 1))[1]
        if reach < 999:
            #  A strip: plain distance, and it wins wherever it reaches.
            far = dijkstra(plain, directed=False, indices=at, min_only=True)
            cost[ID[name]] = np.where(far < reach, far - 1000, np.inf)
        else:
            cost[ID[name]] = dijkstra(graph, directed=False, indices=at, min_only=True)
    #  Walked point by point, borders come out ragged. Each point then votes with
    #  its neighbours, a few times over; the shares are kept, so a border can run
    #  between points instead of along them.
    share = np.eye(len(REGIONS))[cost.argmin(0)]
    near = plain + plain.T
    near.data[:] = 1.0
    near = near.multiply(1.0 / np.asarray(near.sum(1)))
    for _ in range(SMOOTH):
        share = 0.4 * share + 0.6 * (near @ share)
    return share.astype(np.float32)


def _inside(points, normal, region, step: float = 3.0):
    """Points on a grid inside a hemisphere -> (mm, region of the nearest bit of
    cortex): the room each lobe has for its network."""
    from scipy.spatial import cKDTree
    low, high = points.min(0), points.max(0)
    grid = np.stack(np.meshgrid(*[np.arange(low[i], high[i], step) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    far, near = cKDTree(points).query(grid, k=6)
    depth = -np.mean(((grid[:, None] - points[near]) * normal[near]).sum(-1), axis=1)
    keep = (depth > 1.0) & (far[:, 0] > 3.0) & (far[:, 0] < 30.0)
    return grid[keep].astype(np.float32), region[near[keep, 0]]


def build() -> None:
    fetch()
    out = {"version": np.array(VERSION)}
    for side, name in ((1, "right"), (-1, "left")):
        points, faces = _gifti(FOLDER / ("pial_%s.gii.gz" % name))
        points, faces = points.astype(np.float64), faces.astype(np.int64)
        sulc = _gifti(FOLDER / ("sulc_%s.gii.gz" % name))[0].astype(np.float64)
        normal = normals(points, faces)
        if ((points - points.mean(0)) * normal).sum(1).mean() < 0:
            faces, normal = faces[:, ::-1], -normal
        share = _lobes(points, faces, sulc, side)
        region = share.argmax(1).astype(np.uint8)
        room, room_region = _inside(points, normal, region)
        out.update({"points_" + name: ((points - CENTRE) * SCALE).astype(np.float32),
                    "normals_" + name: normal.astype(np.float32), "faces_" + name: faces.astype(np.uint16),
                    "sulc_" + name: sulc.astype(np.float32), "region_" + name: region,
                    "share_" + name: share.astype(np.float16),
                    "room_" + name: ((room - CENTRE) * SCALE).astype(np.float32), "room_region_" + name: room_region})
    np.savez_compressed(FILE, **out)


def load() -> dict:
    if not FILE.exists():
        raise RuntimeError("the brain's shape is missing: python -m v2b.brain_surface")
    with np.load(FILE) as saved:
        out = {k: saved[k] for k in saved.files}
    if int(out["version"]) != VERSION:
        raise RuntimeError("the brain's shape is out of date: python -m v2b.brain_surface")
    return out


if __name__ == "__main__":
    build()
    kept = load()
    for name in ("right", "left"):
        count = np.bincount(kept["region_" + name], minlength=len(REGIONS))
        room = np.bincount(kept["room_region_" + name], minlength=len(REGIONS))
        print(name, "  ".join("%s %d/%d" % (n, count[i], room[i]) for i, n in enumerate(REGIONS) if count[i]))
    print("%s  %.0f KB" % (FILE, FILE.stat().st_size / 1024))
