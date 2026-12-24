"""The face rig and the hair shell in the subject file (SPEC 5.4, 5.5)."""

import numpy as np
import pytest

from b2cgltf import glb, lod, web
from b2cgltf.b2crig import face as FC, rig as R
from b2cgltf.document import Document, RuleError
from b2cgltf.validate import validate, validator

from fixtures import synthetic

OWN = ("face", "lip_lower", "lip_upper", "eye_r", "eye_l", "head", "mouth_lower", "mouth_upper", "socket")


def rig(path, info, names=("hair",) + OWN):
    """The synthetic subject with one small rigid layer per name."""
    doc = Document.load(path)
    w = doc.writer("b2crig", tool="test")
    V, F = info["V"], info["F"]
    tri = lambda k: (np.arange(3 * (k + 1)).reshape(-1, 3), V[:3].repeat(k + 1, 0) + 0.01 * k)
    layers = [R.Layer("body", [], F)]
    for k, n in enumerate(names):
        f, v = tri(k)
        layers.append(R.Layer(n, [k + 1], f, v, np.ones((len(v), 1), int), np.ones((len(v), 1))))
    R.enhance(doc, w, layers, R.Binding(info["fi"], info["b"][:, 1:], np.zeros((len(info["fi"]), 3))), render={"minConf": 0.5})
    w.save(path)
    return Document.load(path)


def a_face(doc, seed=0):
    g = np.random.default_rng(seed)
    n = {m["name"]: m["vertexCount"] for m in doc.extension(R.RIG)["layers"]}
    return FC.Face(offset=g.normal(size=(n["body"], 3)), landmarks=g.normal(size=(478, 3)), landmarks_body=g.normal(size=(478, 3)),
                   seam=np.sort(g.normal(size=(11, 3)), 0), upper=np.array([0, 2]), region=np.array([1]), chin=np.array([3, 1]),
                   eye_centre={"r": [-1, 2, 3], "l": [1, 2, 3]}, eye_radius={"r": 0.01, "l": 0.0125},
                   jaw={k: g.random(n[k]) for k in FC.JAW_LAYERS}, blink=0.9)


@pytest.fixture
def subject(tmp_path):
    _, info = synthetic(tmp_path / "scene.glb")
    return tmp_path / "scene.glb", info


def test_a_face_and_a_hair_shell_come_back_and_nothing_else_changes(subject):
    path, info = subject
    doc = rig(path, info)
    before, hash_, id_ = bytes(doc.bin), R.rig_hash(doc), doc.id
    f, n = a_face(doc), doc.extension(R.RIG)["layers"][1]["vertexCount"]
    h = FC.Hair("hair", np.linspace(0, 160, n), np.full(n, 0.12), {"smooth": 15, "k_tip": 0.012})
    assert FC.read_face(doc) is None and FC.read_hair(doc) is None
    w = doc.writer("b2crig", tool="test")
    FC.write_face(doc, w, f)
    FC.write_hair(doc, w, h)
    w.save(path)
    doc = Document.load(path)
    assert bytes(doc.bin[:len(before)]) == before and R.rig_hash(doc) == hash_ and doc.id == id_
    assert not doc.json.get("extensionsRequired") and {FC.FACE, FC.HAIR} <= set(doc.json["extensionsUsed"])
    got = FC.read_face(doc)
    for k in ("offset", "landmarks", "landmarks_body", "seam"):
        assert np.array_equal(getattr(got, k), np.float32(getattr(f, k)))
    for k in FC.SETS:
        assert np.array_equal(getattr(got, k), getattr(f, k))
    assert all(np.array_equal(got.jaw[k], np.float32(f.jaw[k])) for k in f.jaw) and got.blink == 0.9
    assert got.eye_radius == f.eye_radius and list(got.eye_centre["l"]) == [1, 2, 3]
    g = FC.read_hair(doc)
    assert g.layer == "hair" and g.params == h.params and np.array_equal(g.theta, np.float32(h.theta))
    if validator():
        validate(path)


def test_what_does_not_fit_the_cage_is_refused(subject):
    path, info = subject
    doc = rig(path, info)
    w = doc.writer("b2crig", tool="test")
    for change, why in (({"offset": np.zeros((3, 3))}, "offset"), ({"chin": np.array([10 ** 6])}, "chin"),
                        ({"region": np.array([], int)}, "region"), ({"seam": np.full((4, 3), np.nan)}, "finite"),
                        ({"jaw": {k: np.zeros(1) for k in FC.JAW_LAYERS}}, "jaw")):
        f = a_face(doc)
        for k, v in change.items():
            setattr(f, k, v)
        with pytest.raises(ValueError, match=why):
            FC.write_face(doc, w, f)
    with pytest.raises(ValueError, match="hat"):
        FC.write_hair(doc, w, FC.Hair("hat", np.zeros(3), np.zeros(3), {}))
    with pytest.raises(RuleError):
        FC.write_face(doc, doc.writer("b2crunner", tool="test"), a_face(doc))


def test_a_cage_without_a_rigged_face_is_refused(subject):
    path, info = subject
    doc = rig(path, info, names=("hair", "face"))
    n = {"offset": np.zeros((len(info["V"]), 3))}
    f = FC.Face(**n, landmarks=np.zeros((478, 3)), landmarks_body=np.zeros((478, 3)), seam=np.zeros((3, 3)), upper=[0], region=[0],
                chin=[0], eye_centre={}, eye_radius={}, jaw={}, blink=1)
    with pytest.raises(ValueError, match="lip_lower"):
        FC.write_face(doc, doc.writer("b2crig", tool="test"), f)


def test_an_unknown_version_is_refused(subject):
    path, info = subject
    doc = rig(path, info)
    w = doc.writer("b2crig", tool="test")
    FC.write_face(doc, w, a_face(doc))
    w.save(path)
    js, b = glb.read(path)
    js["extensions"][FC.FACE]["version"] = 2
    glb.write(path, js, b)
    with pytest.raises(RuleError, match="B2CRIG_face"):
        Document.load(path)


def test_the_web_rig_leaves_them_out_and_stripping_levels_keeps_them(subject, tmp_path):
    path, info = subject
    doc = rig(path, info)
    w = doc.writer("b2crig", tool="test")
    FC.write_face(doc, w, a_face(doc))
    c = 40
    lv = R.add_level(doc, w, R.Binding(info["fi"][:c], info["b"][:c, 1:], np.zeros((c, 3))), name="b2crig_splat_lod1",
                     splat_fields={k: v[:c] for k, v in info["fields"].items()})
    lod.add_lods(w, doc.extension(R.RIG)["splatNode"], [{"node": lv}])
    w.save(path)
    doc = Document.load(path)
    js, _ = web._glb_loads(web.rig_glb(doc))
    assert set(js["extensions"]) == {R.RIG} and js["extensionsUsed"] == [R.RIG]
    lod.strip_lods(path, tmp_path / "s.glb")
    a, b = FC.read_face(doc), FC.read_face(Document.load(tmp_path / "s.glb"))
    assert np.array_equal(a.offset, b.offset) and np.array_equal(a.jaw["socket"], b.jaw["socket"]) and np.array_equal(a.chin, b.chin)
