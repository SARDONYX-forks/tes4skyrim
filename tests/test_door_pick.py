"""A teleport door hidden behind its building's collision is grown until the crosshair ray reaches it.

See: docs/commentary/asset_convert_nif.md#doors-measured-where-they-stand
"""

import numpy as np

from asset_convert.collision.collision_extract import aabb_tris
from asset_convert.nif.door_anim_morrowind import LOAD_DOOR_REACH
from asset_convert.nif.door_pick_mesh import grow, slab
from tes5_import.base import door_pick

DOOR, WALL, LID = 1, 2, 3
#: Where the traveler of the door at the origin lands: 100 units in front of it, 110 over the floor.
LANDING = (0.0, -100.0, 110.0)


def _box(low, high):
    """A box's triangles, (12, 3, 3)."""
    return np.array(list(aabb_tris(*low, *high)), dtype=float).reshape(-1, 3, 3)


def _space(*rows):
    """A Space of (base, tris, landing) rows, all placed at the origin."""
    placed = [door_pick.Placed(base, tris, np.eye(3), 1.0, np.zeros(3)) for base, tris, _l in rows]
    radius = np.array([np.linalg.norm(tris.reshape(-1, 3), axis=1).max() for _b, tris, _l in rows])
    return {'hall': door_pick.Space(np.zeros((len(rows), 3)), radius, placed, [landing for _b, _t, landing in rows])}


PANEL = _box((-50, -2, 0), (50, 2, 200))
FLOOR = _box((-400, -400, -10), (400, 400, 0))


def _wall(front):
    """A facade whose front face stands at y = `front`."""
    return _box((-300, front, 0), (300, 40, 400))


def _extent(tris):
    """(low, high) corners."""
    points = tris.reshape(-1, 3)
    return points.min(axis=0).tolist(), points.max(axis=0).tolist()


def test_grow_moves_only_the_asked_sides():
    """Growth is low x, y, z then high x, y, z."""
    assert _extent(grow(PANEL, (0, 8, 0, 0, 0, 4))) == ([-50, -10, 0], [50, 2, 204])


def test_slab_is_deep_along_the_thin_axis():
    """A door authored without collision gets its bounds, deep enough to pick."""
    assert _extent(slab((-50, -1, 0, 50, 1, 200))) == ([-50, -LOAD_DOOR_REACH, 0], [50, LOAD_DOOR_REACH, 200])


def test_open_door_is_left_alone():
    """A door that already answers keeps its mesh."""
    assert door_pick.plan_growth(_space((DOOR, PANEL, LANDING), (WALL, FLOOR, None)), {}) == {}


def test_door_behind_a_facade_grows_through_it():
    """The wall's face is 12 units out; the door ends at least CLEAR before it, on the player's side only."""
    plan = door_pick.plan_growth(_space((DOOR, PANEL, LANDING), (WALL, FLOOR, None), (WALL, _wall(-12), None)), {})
    low, high = _extent(grow(PANEL, plan[DOOR]))
    assert -12 - door_pick.CLEAR - 2 * door_pick.STEP <= low[1] <= -12 - door_pick.CLEAR
    assert high == [50, 2, 200]


def test_door_sealed_deeper_than_the_limit_stays():
    """A wall farther out than LIMIT hides its door on purpose."""
    rows = (DOOR, PANEL, LANDING), (WALL, FLOOR, None), (WALL, _wall(-60), None)
    assert door_pick.plan_growth(_space(*rows), {}) == {}


def test_door_under_a_lid_stays_under_it():
    """What a quest lays over a door and takes away does not make the door grow."""
    rows = (DOOR, PANEL, LANDING), (WALL, FLOOR, None), (LID, _wall(-12), None)
    assert door_pick.plan_growth(_space(*rows), {LID: 'x/lid.nif'}) == {}


def test_growth_leaves_the_traveler_room():
    """A traveler landing 26 units from the panel is not closed in on."""
    near = door_pick.look_at(_space((DOOR, PANEL, (0.0, -28.0, 110.0)), (WALL, FLOOR, None))['hall'], 0, {})
    low, _high = _extent(grow(PANEL, door_pick._fitted([near], (0, 40, 0, 0, 0, 0))))
    assert low[1] >= -28.0 + door_pick.ROOM
