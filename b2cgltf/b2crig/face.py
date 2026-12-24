"""What animating a rigged subject needs beyond its cage (SPEC 5.4, 5.5): the face rig and the hair shell's swing.

The geometry is the cage's own (SPEC 5.2). These sections hold only what the cage does not say: how the body model's
face was moved onto the splat, where lips, eyes and landmarks are, what follows the jaw, and how the hair swings. As in
rig.py, the caller (b2crig) computes the arrays; nothing here knows how b2crig poses.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..document import UNSIGNED_INT, Document, RuleError, Writer
from . import rig as R

FACE, HAIR = "B2CRIG_face", "B2CRIG_hair"
SIDES = ("r", "l")
SETS = ("upper", "region", "chin")
JAW_LAYERS = ("mouth_lower", "mouth_upper", "socket")


@dataclass
class Face:
    offset: np.ndarray           # [V, 3] body vertex -> the splat's face
    landmarks: np.ndarray        # [L, 3] on the splat
    landmarks_body: np.ndarray   # [L, 3] the same points on the unregistered body
    seam: np.ndarray             # [K, 3] the line between the closed lips, by x
    upper: np.ndarray            # body vertex indices above the seam
    region: np.ndarray           # ... around the mouth, facing forward
    chin: np.ndarray             # ... rigid with the jaw
    eye_centre: dict             # side -> [3]
    eye_radius: dict             # side -> metres
    jaw: dict                    # mouth layer -> [v] 1 moves with the jaw, 0 with the head
    blink: float                 # amplitude of the lid expressions that shuts the eyes


@dataclass
class Hair:
    layer: str                   # the cage layer that is the shell
    theta: np.ndarray            # [v] degrees from the crown
    radius: np.ndarray           # [v] metres from the skull's centre
    params: dict                 # b2crig's simulation settings


def _layers(doc: Document) -> dict:
    rig = doc.extension(R.RIG)
    if rig is None:
        raise ValueError("no B2CRIG_rig: the subject has not been rigged")
    return {m["name"]: m for m in rig["layers"]}


def _checked(a, shape: tuple, what: str) -> np.ndarray:
    a = np.asarray(a, np.float32)
    if a.shape != shape:
        raise ValueError(f"{what} is {a.shape}, expected {shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{what} is not finite")
    return a


def write_face(doc: Document, w: Writer, f: Face) -> None:
    """Append B2CRIG_face to a rigged subject (after rig.enhance, or to a file rigged earlier)."""
    if w.owner != "b2crig":
        raise RuleError("the face rig is b2crig's")
    layers = _layers(doc)
    missing = [n for n in ("face", "lip_lower", "lip_upper", "eye_r", "eye_l", "head", *JAW_LAYERS) if n not in layers]
    if missing:
        raise ValueError(f"the cage has no layer {', '.join(missing)}: this subject's face is not rigged")
    nb, nl = layers["body"]["vertexCount"], len(f.landmarks)
    sets = {k: np.asarray(getattr(f, k)).astype(np.int64).reshape(-1) for k in SETS}
    for k, i in sets.items():
        if not len(i) or i.min() < 0 or i.max() >= nb:
            raise ValueError(f"{k}: empty, or not indices of the body's {nb} vertices")
    offset = _checked(f.offset, (nb, 3), "offset")
    marks = [_checked(a, (nl, 3), "landmarks") for a in (f.landmarks, f.landmarks_body)]
    seam = _checked(f.seam, (len(f.seam), 3), "seam")
    jaw = {n: _checked(f.jaw[n], (layers[n]["vertexCount"],), f"jaw of {n}") for n in JAW_LAYERS}
    w.set_extension(FACE, {
        "version": 1,
        "offset": w.add_accessor(offset, "VEC3"),
        "landmarks": {"splat": w.add_accessor(marks[0], "VEC3"), "body": w.add_accessor(marks[1], "VEC3")},
        "seam": w.add_accessor(seam, "VEC3"),
        **{k: w.add_accessor(i.astype(np.uint32), "SCALAR", component=UNSIGNED_INT) for k, i in sets.items()},
        "eyes": {s: {"centre": [float(x) for x in f.eye_centre[s]], "radius": float(f.eye_radius[s])} for s in SIDES},
        "jaw": {n: w.add_accessor(a, "SCALAR") for n, a in jaw.items()},
        "blink": float(f.blink)})


def read_face(doc: Document) -> Face | None:
    """None: the file has no face rig (no rigged face, or one rigged before SPEC 1.2)."""
    e = doc.extension(FACE)
    if e is None:
        return None
    return Face(offset=doc.accessor(e["offset"]), landmarks=doc.accessor(e["landmarks"]["splat"]),
                landmarks_body=doc.accessor(e["landmarks"]["body"]), seam=doc.accessor(e["seam"]),
                **{k: doc.accessor(e[k]).astype(np.int64) for k in SETS},
                eye_centre={s: np.asarray(e["eyes"][s]["centre"], np.float64) for s in SIDES},
                eye_radius={s: float(e["eyes"][s]["radius"]) for s in SIDES},
                jaw={n: doc.accessor(i) for n, i in e["jaw"].items()}, blink=float(e["blink"]))


def write_hair(doc: Document, w: Writer, h: Hair) -> None:
    """Append B2CRIG_hair to a rigged subject whose cage has a hair shell."""
    if w.owner != "b2crig":
        raise RuleError("the hair shell is b2crig's")
    layers = _layers(doc)
    if h.layer not in layers:
        raise ValueError(f"the cage has no layer {h.layer}")
    n = layers[h.layer]["vertexCount"]
    theta, radius = _checked(h.theta, (n,), "theta"), _checked(h.radius, (n,), "radius")
    w.set_extension(HAIR, {"version": 1, "layer": h.layer, "theta": w.add_accessor(theta, "SCALAR"),
                           "radius": w.add_accessor(radius, "SCALAR"), "params": dict(h.params)})


def read_hair(doc: Document) -> Hair | None:
    e = doc.extension(HAIR)
    return None if e is None else Hair(e["layer"], doc.accessor(e["theta"]), doc.accessor(e["radius"]), dict(e["params"]))
