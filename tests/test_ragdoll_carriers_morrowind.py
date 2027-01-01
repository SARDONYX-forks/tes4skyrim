"""A synthetic ragdoll's bodies sit on the bones the clips animate, and no living clip pulls its joints apart.

See: docs/commentary/asset_convert_creature.md#ragdoll-bodies-on-animated-bones
"""

from types import SimpleNamespace

import numpy as np

from asset_convert.havok import hkx_ragdoll_morrowind as rig
from asset_convert.havok import ragdoll_carriers_morrowind as rc
from asset_convert.havok.ragdoll_math import HAVOK_PER_GAME, MIN_GYRATION, capsule_inertia, steady_inertia


def _node(name, spot):
    """A node `spot` away from its parent, unrotated."""
    turn = SimpleNamespace(**{f'm_{r}{c}': float(r == c) for r in (1, 2, 3) for c in (1, 2, 3)})
    return SimpleNamespace(name=name, scale=1.0, rotation=turn,
                           translation=SimpleNamespace(x=spot[0], y=spot[1], z=spot[2]))


def _motion(monkeypatch, bones, slides):
    """The ClipMotion of (name, parent, local spot) `bones` under one walk that slides {name: far along x}."""
    walked = []
    for name, parent, spot in bones:
        base = walked[parent][3] if parent >= 0 else np.zeros(3)
        walked.append((_node(name, spot), parent, np.eye(3), base + np.array(spot, dtype=float)))
    local = {name: np.array(spot, dtype=float) for name, _p, spot in bones}
    tracks = [SimpleNamespace(bone=name, rotations=None,
                              translations=np.stack([local[name], local[name] + (far, 0.0, 0.0)]))
              for name, far in slides.items()]
    clip = SimpleNamespace(name='walkforward', times=[0.0, 1.0], tracks=tracks)
    monkeypatch.setattr(rc, 'folder_clips', lambda _folder: (clip,))
    return rc.ClipMotion(walked, 'rig')


#: A trunk with two limbs, each ending in a helper that carries the skin.
LIMBS = [('Trunk', -1, (0, 0, 0)), ('ArmL', 0, (50, 0, 0)), ('SkinL', 1, (1, 0, 0)),
         ('ArmR', 0, (-50, 0, 0)), ('SkinR', 3, (-1, 0, 0))]


def test_body_moves_from_the_helper_to_the_animated_bone(monkeypatch):
    """SkinL and SkinR hang still from arms the clips move."""
    motion = _motion(monkeypatch, LIMBS, {'Trunk': 0.0, 'ArmL': 1.0, 'ArmR': 1.0})
    assert rc.carriers(motion, {0, 2, 4}) == {0, 1, 3}


def test_a_rig_the_clips_do_not_move_keeps_its_skinned_bones(monkeypatch):
    """Fewer than three carriers make no ragdoll."""
    motion = _motion(monkeypatch, LIMBS, {'Trunk': 1.0})
    assert rc.carriers(motion, {0, 2, 4}) == {0, 2, 4}


#: A spine whose middle bone carries no skin, and a tail.
SPINE = [('Trunk', -1, (0, 0, 0)), ('Middle', 0, (0, 0, 50)), ('Head', 1, (0, 0, 50)), ('Tail', 0, (0, 50, 0))]


def test_a_pulled_joint_gets_a_body_between(monkeypatch):
    """Middle and Head each slide less than the limit, together more."""
    motion = _motion(monkeypatch, SPINE, {'Trunk': 0.0, 'Middle': 6.0, 'Head': 6.0, 'Tail': 0.0})
    assert motion.torn({0, 2, 3}) == [2]
    assert rc.carriers(motion, {0, 2, 3}) == {0, 1, 2, 3}


def test_a_sliding_piece_has_no_body(monkeypatch):
    """A tail the walk slides half the rig's size away stays on its animation."""
    motion = _motion(monkeypatch, SPINE, {'Trunk': 0.0, 'Middle': 1.0, 'Head': 0.0, 'Tail': 50.0})
    assert rc.carriers(motion, {0, 1, 2, 3}) == {0, 1, 2}


def test_a_torso_that_slides_off_its_base_is_the_ragdoll(monkeypatch):
    """The torso with its head and arm outnumbers the ball it rises from."""
    bones = [('Ball', -1, (0, 0, 0)), ('Torso', 0, (0, 0, 50)), ('Head', 1, (0, 0, 50)), ('Arm', 1, (50, 0, 0))]
    motion = _motion(monkeypatch, bones, {'Ball': 0.0, 'Torso': 60.0, 'Head': 0.0, 'Arm': 0.0})
    assert rc.without_sliders(motion, {0, 1, 2, 3}) == {1, 2, 3}


def test_dropping_an_overlap_spares_the_joint_it_would_tear(monkeypatch):
    """The trunk may go when one tree remains; the body two limbs hang from may not."""
    bones = [('Pelvis', -1, (0, 0, 0)), ('Spine', 0, (0, 0, 0)), ('Thigh', 1, (0, 0, 0)), ('Calf', 2, (0, 0, -50)),
             ('Head', 1, (0, 0, 50))]
    motion = _motion(monkeypatch, bones, {'Thigh': 5.0, 'Calf': 5.0})
    keep = {0, 1, 2, 3, 4}
    assert rig._loss(motion, keep, 0) < rig._loss(motion, keep, 2)
    assert rig._loss(motion, keep - {1}, 0)[0]


def test_only_synthesized_bodies_get_steadied_inertia():
    """A Morrowind rig's thin capsule is held to MIN_GYRATION; an authored rig keeps its tensor."""
    shape = (1.0, np.zeros(3), np.array([0.0, 0.0, 4.0]))
    least = MIN_GYRATION * 2.0 / HAVOK_PER_GAME ** 2
    assert min(steady_inertia(shape, 2.0, HAVOK_PER_GAME)) >= least * 0.999
    assert rig.part_inertia(SimpleNamespace(version=0x04000002), shape, 2.0) == steady_inertia(shape, 2.0, HAVOK_PER_GAME)
    assert tuple(rig.part_inertia(SimpleNamespace(version=0x14000005), shape, 2.0)) == tuple(capsule_inertia(shape, 2.0))
