"""Which bones of a Morrowind rig carry its synthetic ragdoll bodies: the ones its clips move.

A Morrowind creature can be rigid pieces skinned to helper bones that hang still from the bones its
clips animate. A body on the helper, joined across bones that do move, is torn from its neighbor by
every step. So each skinned bone's body goes to the nearest ancestor a clip moves, and no joint is
left that a living clip pulls apart.
See: docs/commentary/asset_convert_creature.md#ragdoll-bodies-on-animated-bones
"""

import functools
import os
import re
from collections import Counter

import numpy as np

from asset_convert.havok.kf_decode import decode_kf
from asset_convert.havok.ragdoll_bone_words import is_loose_bone
from asset_convert.havok.ragdoll_math import quat_to_mat_row
from asset_convert.sources import source_files

#: How far a living clip may pull a joint apart, over the rig's size, before a body goes between its ends.
_PULL_LIMIT = 0.08
#: How far over that limit a piece must slide (a tongue, a tail's end) to lose its body and stay animated.
_SLIDE_OVER = 1.2
#: Fewest bodies a rig is cut down to.
_FEWEST = 3
#: A toe or finger bone.
_TOE = re.compile(r'toe|finger', re.IGNORECASE)
#: A clip the creature is not alive and standing in.
_LIMP_CLIP = re.compile(r'death|knock', re.IGNORECASE)


def bone_name(node) -> str:
    """A block's name as text."""
    raw = node.name
    return raw.decode('latin-1') if isinstance(raw, bytes) else str(raw)


def local_rotation(node) -> np.ndarray:
    """A node's own rotation, row convention."""
    m = node.rotation
    return np.array([[m.m_11, m.m_12, m.m_13], [m.m_21, m.m_22, m.m_23],
                     [m.m_31, m.m_32, m.m_33]], dtype=float)


def folder_files(folder: str, suffix: str) -> list:
    """The paths of the files in `folder` ending `suffix`, sorted, real or archived."""
    return [os.path.join(folder, name) for name in source_files.listdir(folder)
            if name.lower().endswith(suffix)]


@functools.lru_cache(maxsize=4)
def folder_clips(folder: str) -> tuple:
    """Every clip of every .kf in `folder`, decoded once per process."""
    return tuple(clip for path in folder_files(folder, '.kf') for clip in decode_kf(path))


def scaled_nodes(walked: list) -> list:
    """Per node, whether it or an ancestor has a non-unit scale: a frame the ragdoll reader cannot invert."""
    out = []
    for node, parent, _R, _t in walked:
        out.append(abs(float(node.scale) - 1.0) > 1e-3 or (parent >= 0 and out[parent]))
    return out


def joint_parent(walked: list, body_of, index: int) -> int:
    """The body `index` joins to, or -1 for the trunk.

    Authored rigs join an arm to the SPINE even where the clavicle hangs off
    the neck, so a living creature's arms stay on its animation while only
    the neck/head/tail chain hangs loose.  A body outside such a chain
    therefore skips ancestors inside one.
    """
    def loose(i):
        """Whether bone `i` is a loose-while-alive chain link."""
        return is_loose_bone(bone_name(walked[i][0]))

    parent, fallback = walked[index][1], -1
    while parent >= 0:
        if parent in body_of:
            if loose(index) or not loose(parent):
                return parent
            fallback = parent if fallback < 0 else fallback
        parent = walked[parent][1]
    return fallback


class ClipMotion:
    """Every frame of every clip in a rig's folder, in world space; a node no clip moves holds its bind pose."""

    def __init__(self, walked: list, folder: str):
        """Pose the `_walk` rows `walked` through the folder's clips."""
        self.walked = walked
        self.names = [bone_name(node) for node, _p, _R, _t in walked]
        spots = np.array([t for _n, _p, _R, t in walked])
        #: The rig's size: the span of its joints at bind.
        self.size = float(np.linalg.norm(spots.max(axis=0) - spots.min(axis=0)))
        index = {}
        for i, name in enumerate(self.names):
            index.setdefault(name, i)
        self.moved, posed, living = set(), [], []
        for clip in folder_clips(folder):
            posed.append(self._pose(clip, index))
            living += [not _LIMP_CLIP.search(clip.name)] * len(clip.times)
            self.moved |= {t.bone for t in clip.tracks if t.rotations is not None or t.translations is not None}
        none = (np.zeros((0, len(walked), 3, 3)), np.zeros((0, len(walked), 3)))
        #: (F, nodes, 3, 3) rotations and (F, nodes, 3) positions.
        self.rotations, self.positions = (np.concatenate(part) for part in zip(none, *posed))
        self.living = np.array(living, dtype=bool)

    def _pose(self, clip, index: dict) -> tuple:
        """(rotations, positions) of one clip."""
        count, walked = len(clip.times), self.walked
        turn = np.repeat(np.stack([local_rotation(n) for n, _p, _R, _t in walked])[None], count, axis=0)
        move = np.repeat(np.array([[n.translation.x, n.translation.y, n.translation.z]
                                   for n, _p, _R, _t in walked], dtype=float)[None], count, axis=0)
        for track in clip.tracks:
            node = index.get(track.bone)
            if node is not None and track.rotations is not None:
                turn[:, node] = quat_to_mat_row(track.rotations[:, [1, 2, 3, 0]])
            if node is not None and track.translations is not None:
                move[:, node] = track.translations
        for i, (_n, parent, _R, _t) in enumerate(walked):
            if parent >= 0:
                move[:, i] = np.einsum('fi,fij->fj', move[:, i], turn[:, parent]) + move[:, parent]
                turn[:, i] = turn[:, i] @ turn[:, parent]
        return turn, move

    def pull(self, child: int, parent: int) -> float:
        """How far the living clips move `child`'s joint off the spot it has on `parent` at bind."""
        turn, move = self.rotations[self.living, parent], self.positions[self.living]
        if not len(turn):
            return 0.0
        seen = np.einsum('fi,fji->fj', move[:, child] - move[:, parent], turn)
        bind = (self.walked[child][3] - self.walked[parent][3]) @ self.walked[parent][2].T
        return float(np.linalg.norm(seen - bind, axis=1).max())

    def joints(self, bodies) -> dict:
        """{body: the body it joins to, or -1}, as the ragdoll is built."""
        order = sorted(bodies)
        return {i: joint_parent(self.walked, set(order[:k]), i) for k, i in enumerate(order)}

    def torn(self, bodies, over: float = 1.0) -> list:
        """Those of `bodies` whose joint a living clip pulls past `over` times the limit."""
        limit = over * _PULL_LIMIT * self.size
        return [i for i, parent in self.joints(bodies).items() if parent >= 0 and self.pull(i, parent) > limit]


def _trunk(walked: list, bodies: set) -> int:
    """The deepest node every one of `bodies` hangs from."""
    count = [int(i in bodies) for i in range(len(walked))]
    for i in range(len(walked) - 1, 0, -1):
        count[walked[i][1]] += count[i]
    return max(i for i, n in enumerate(count) if n == count[0])


def _ancestors(walked: list, index: int):
    """Every node above `index`, nearest first."""
    parent = walked[index][1]
    while parent >= 0:
        yield parent
        parent = walked[parent][1]


def _one_toe_a_foot(motion: ClipMotion, bodies: set) -> set:
    """`bodies` with only the first toe of each foot, and only its first bone."""
    kept = set()
    for i in sorted(bodies):
        extra = bool(_TOE.search(motion.names[i])) and (
            any(_TOE.search(motion.names[a]) for a in _ancestors(motion.walked, i))
            or any(_TOE.search(motion.names[b]) and motion.walked[b][1] == motion.walked[i][1] for b in kept))
        if not extra:
            kept.add(i)
    return kept


def _bridge(motion: ClipMotion, bodies: set, fits) -> set:
    """`bodies` plus one between the ends of each torn joint, where a bone holds both halves."""
    bodies, seen, limit = set(bodies), set(), _PULL_LIMIT * motion.size
    while True:
        child = next((i for i in motion.torn(bodies) if i not in seen), None)
        if child is None:
            return bodies
        seen.add(child)
        joints = motion.joints(bodies)
        for between in _ancestors(motion.walked, child):
            if between == joints[child]:
                break
            if not fits(between) or between in bodies or motion.pull(child, between) > limit:
                continue
            new = motion.joints(bodies | {between})
            if new[child] == between and (new[between] < 0 or motion.pull(between, new[between]) <= limit):
                bodies.add(between)
                break


def _bigger_half(motion: ClipMotion, bodies: set, torn: list) -> set:
    """`bodies`, or only those under the biggest untorn part when that outnumbers the part the trunk is in."""
    joints, part = motion.joints(bodies), {}
    for i, parent in joints.items():
        part[i] = i if parent < 0 or i in torn else part[parent]
    sizes = Counter(part.values())
    top = max(sizes, key=lambda i: (sizes[i], -i))
    if sizes[top] <= sizes[min(bodies)]:
        return bodies
    under = {top}
    for i, parent in joints.items():
        if parent in under:
            under.add(i)
    return under


def without_sliders(motion: ClipMotion, bodies: set) -> set:
    """`bodies` without the pieces that slide off their joint, which stay on their animation."""
    bodies = set(bodies)
    while len(bodies) > _FEWEST:
        torn = motion.torn(bodies, _SLIDE_OVER)
        if not torn:
            break
        half = _bigger_half(motion, bodies, torn)
        bodies = half if len(half) < len(bodies) else bodies - {torn[0]}
    return bodies


def carriers(motion: ClipMotion, skinned: set) -> set:
    """The bones that carry the bodies of the skinned bones `skinned`, by what the clips move.

    `skinned` itself when the clips move fewer than three of them.
    See: docs/commentary/asset_convert_creature.md#ragdoll-bodies-on-animated-bones
    """
    walked = motion.walked
    scaled = scaled_nodes(walked)

    def fits(i):
        """Whether the engine can pair and pose a body on node `i`."""
        return motion.names.count(motion.names[i]) == 1 and not scaled[i]

    bodies = set()
    for i in skinned:
        holder = next((a for a in (i, *_ancestors(walked, i)) if motion.names[a] in motion.moved), None)
        if holder is not None:
            bodies.add(holder if fits(holder) else i)
    if len(bodies) < _FEWEST:
        return skinned
    bodies = _one_toe_a_foot(motion, bodies)
    top = _trunk(walked, bodies)
    if 'nonaccum' in motion.names[top].lower() and top in bodies:
        lower = _trunk(walked, bodies - {top})
        if lower != top and fits(lower):
            bodies.discard(top)
            top = lower
    if fits(top):
        bodies.add(top)
    return without_sliders(motion, _bridge(motion, bodies, fits))
