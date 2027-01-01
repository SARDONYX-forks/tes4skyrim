"""A converted door mesh with its collision grown toward the player, for a placement that hides it.

See: docs/commentary/asset_convert_nif.md#doors-measured-where-they-stand
"""

import io

import numpy as np

from asset_convert.collision.cms import decode_cms_materials
from asset_convert.collision.cms_builder import GAME_UNITS_PER_HAVOK, build_cms_collision
from asset_convert.collision.collision_extract import aabb_tris
from asset_convert.nif.door_anim_morrowind import LOAD_DOOR_REACH, swept
from asset_convert.nif.nif_converter_morrowind import build_collision, recompute_bsx
from asset_convert.nif.sse_nif import NifFormat, read_nif


def grow(tris: np.ndarray, growth) -> np.ndarray:
    """(N, 3, 3) `tris` swept by `growth`: low x, y, z then high x, y, z."""
    for axis in range(3):
        if growth[axis] or growth[axis + 3]:
            tris = swept(tris, axis, growth[axis], growth[axis + 3])
    return tris


def slab(box) -> np.ndarray:
    """The collision of a door authored without any: its bounds, LOAD_DOOR_REACH to either side of its thin axis."""
    low, high = np.array(box[:3], dtype=np.float64), np.array(box[3:], dtype=np.float64)
    axis = int(np.argmin(high - low))
    middle = (low[axis] + high[axis]) / 2.0
    low[axis], high[axis] = min(low[axis], middle - LOAD_DOOR_REACH), max(high[axis], middle + LOAD_DOOR_REACH)
    return np.array(list(aabb_tris(*low, *high)), dtype=np.float64).reshape(-1, 3, 3)


def _compressed_bodies(data) -> list:
    """Every rigid body of the mesh whose shape is a compressed mesh."""
    return [b for b in data.blocks if isinstance(b, NifFormat.bhkRigidBody)
            and isinstance(getattr(b.shape, 'shape', None), NifFormat.bhkCompressedMeshShape)]


def grown_mesh(nif: bytes, growth, bare):
    """`nif` with its door's collision grown, or None when its one body is no compressed mesh.

    `bare` is the collision a mesh that carries none gets.
    """
    data = read_nif(nif)
    bodies = [b for b in data.blocks if isinstance(b, NifFormat.bhkRigidBody)]
    if not bodies:
        root = data.roots[0]
        root.collision_object = build_collision(root, _havok(grow(bare, growth)))
        recompute_bsx(root)
    elif len(bodies) != 1 or not _compressed_bodies(data):
        return None
    else:
        _grow_body(bodies[0], growth)
    out = io.BytesIO()
    data.write(out)
    return out.getvalue()


def _havok(tris: np.ndarray) -> list:
    """Game-unit triangles as the builder's tuples, in havok units."""
    return [tuple(map(tuple, tri)) for tri in (tris / GAME_UNITS_PER_HAVOK).tolist()]


def _grow_body(body, growth) -> None:
    """Rebuild a body's compressed mesh grown, every triangle's material kept."""
    mesh = body.shape.shape
    rows = decode_cms_materials(mesh.data)
    tris = grow(np.array([tri for tri, _m in rows], dtype=np.float64) * GAME_UNITS_PER_HAVOK, growth)
    per = len(tris) // len(rows)
    rebuilt = build_cms_collision(_havok(tris), [m for _t, m in rows for _ in range(per)], NifFormat)
    rebuilt.shape.target = mesh.target
    body.shape = rebuilt
