"""Collision deep enough for Skyrim's crosshair on every teleport door Morrowind content placed.

Skyrim picks with a Havok ray, so a door behind its building's collision never answers. Each
teleport door is looked at from where its traveller stands; one the ray cannot reach gives its
DOOR record a mesh of its own (`Door.PickMesh`) whose collision is grown toward the player by
what the placement needs.
See: docs/commentary/asset_convert_nif.md#doors-measured-where-they-stand
"""

import json
import os
import re
from collections import defaultdict, namedtuple

import numpy as np

from asset_convert.collision.collision_extract import get_collision
from asset_convert.nif.door_plan import places_morrowind_doors
from asset_convert.nif.door_pick_mesh import grow, grown_mesh, slab
from asset_convert.sources import output_files
from core.plugin_masters import master_dirs, masters_from_export_header
from output_layout import paths as plugin_paths

from ..navmesh.door_reach import landing_of_door
from ..navmesh.pool import base_model_key, build_base_model_index, build_door_fid_set
from ..navmesh.world import base_fid, finite_placement, place, rot_matrix
from ..record_types.world import shifted_position
from .master_export import with_masters
from .mesh_bounds import get_mesh_obnd
from .obstacles import is_obstacle
from .text_reader import get_float, get_formid, get_int, get_str

#: Sidecar beside the export's records: {DOOR EditorID: growth}, read by the plugins that depend on it.
PICKS_NAME = 'door_picks.json'
#: Clear distance the door's hit needs before the nearest other hit, game units.
CLEAR = 5.0
#: How many of the rays cast must be that clear, so a player need not hunt for the one spot that answers.
ENOUGH_RAYS = 5
#: Growth is tried in steps of this, up to the limit; a door that needs more is hidden on purpose.
STEP, LIMIT = 4, 40
#: Eye height over the floor, and how far from the door the near eye stands.
EYE_HEIGHT, EYE_NEAR = 120.0, 90.0
#: A landing further than this from its door says nothing about where a player stands.
LANDING_FAR = 600.0
#: How near a grown door may come to the traveller it lands.
ROOM = 8.0
#: How far beyond the door and eyes other collision is gathered.
MARGIN = 60.0
#: The landing of a door no traveller is sent to.
_ELSEWHERE = (1.0e6, 1.0e6, 1.0e6)
#: REFR RecordFlags bit: initially disabled.
_DISABLED = 0x800
#: CELL DATA flag: interior.
_INTERIOR = 0x01

#: Every placed collision of one space, in parallel lists; `radius` bounds each about `pos`.
Space = namedtuple('Space', 'pos radius placed teleport')
#: One placement: the base's FormID, its soup (N, 3, 3), rotation, scale and position.
Placed = namedtuple('Placed', 'base tris rot scale pos')

#: A script moving or removing an object it names.
_MOVES_NAMED = re.compile(r'(?:"([^"]+)"|(\w+))\s*->\s*(?:move|moveworld|setpos|disable)\b', re.IGNORECASE)
#: A door as looked at: its placement, landing, eyes (E, 3), rays (E, K, 3), and each ray's way to other things and lids.
Look = namedtuple('Look', 'door landing eyes rays others lids')


def first_hits(eyes, rays, tris) -> np.ndarray:
    """(E, K) distances of each eye's rays (E, K, 3) to their first hit on `tris`, inf where they miss."""
    far = np.full(rays.shape[:2], np.inf)
    if not len(tris):
        return far
    edge1, edge2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    facing = np.cross(edge2, edge1)
    for i, eye in enumerate(eyes):
        start = eye - tris[:, 0]
        turn = np.cross(start, edge1)
        det = rays[i] @ facing.T
        with np.errstate(divide='ignore', invalid='ignore'):
            inv = np.where(np.abs(det) > 1e-9, 1.0 / det, np.nan)
            u = rays[i] @ np.cross(edge2, start).T * inv
            v = rays[i] @ turn.T * inv
            at = (edge2 * turn).sum(axis=1) * inv
            hit = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6) & (at > 1e-3)
        far[i] = np.where(hit, at, np.inf).min(axis=1)
    return far


def _soup(key):
    """A model's collision as (N, 3, 3), or None when it has none."""
    got = get_collision(key) if key else None
    parts = [np.asarray(got[k], dtype=np.float64).reshape(-1, 3, 3) for k in ('w', 'b')
             if got.get(k) is not None and len(got[k])] if got else []
    return np.concatenate(parts) if parts else None


def door_soup(key):
    """A door model's collision, or the slab it gets when it was authored without any."""
    tris = _soup(key)
    box = get_mesh_obnd(key) if tris is None and key else None
    return tris if box is None else slab(box)


def _space_of(cell: dict) -> str:
    """Where a cell's contents see each other: the interior itself, or its worldspace."""
    inside = get_int(cell, 'DATA.Flags') & _INTERIOR
    return get_str(cell, 'FormID' if inside else 'ParentWRLD') or get_str(cell, 'FormID')


def _placed(refr, soups) -> Placed | None:
    """A reference's placement, or None when it places no usable collision."""
    base = base_fid(refr)
    tris = soups.get(base)
    scale = get_float(refr, 'XSCL.Scale', 1.0) or 1.0
    if tris is None or get_int(refr, 'RecordFlags') & _DISABLED:
        return None
    pos = np.array(shifted_position(refr, scale), dtype=np.float64)
    if not finite_placement(pos, scale):
        return None
    return Placed(base, tris, rot_matrix(*(get_float(refr, f'Rot{a}') for a in 'XYZ')), scale, pos)


def _gather(refrs, space_of_cell, soups, doors, landings) -> dict:
    """{space: Space} of the spaces a teleport door stands in."""
    wanted = {space_of_cell.get(r.get('ParentCELL')) for r in refrs
              if r.get('XTEL.Door') and base_fid(r) in doors}
    reach = {base: float(np.linalg.norm(t.reshape(-1, 3), axis=1).max()) for base, t in soups.items()}
    rows, spots = defaultdict(list), {}
    for refr in refrs:
        space = space_of_cell.get(refr.get('ParentCELL'))
        got = _placed(refr, soups) if space in wanted else None
        if got is not None:
            door = got.base in doors and refr.get('XTEL.Door')
            rows[space].append((got, (landings.get(get_formid(refr, 'FormID')) or _ELSEWHERE) if door else None))
            if door and rows[space][-1][1] is not _ELSEWHERE:
                spots[space, tuple(got.pos.round())] = rows[space][-1][1]
    return {space: Space(np.array([p.pos for p, _l in got]), np.array([reach[p.base] * p.scale for p, _l in got]),
                         [p for p, _l in got],
                         [spots.get((space, tuple(p.pos.round())), landing) if landing is _ELSEWHERE else landing
                          for p, landing in got]) for space, got in rows.items()}


def _world(placed: Placed, tris) -> np.ndarray:
    """`tris` of a placement's model where it stands."""
    return place(tris.reshape(-1), placed.rot, placed.scale, placed.pos)


def _around(space: Space, own: int, low, high, lids) -> tuple:
    """(others, lids): every other triangle of the space touching the box `low`..`high`, those of `lids` apart.

    A second teleport door at the same spot is another quest stage's copy of it.
    """
    near = np.maximum(np.maximum(low - space.pos, space.pos - high), 0.0)
    found = ([np.zeros((0, 3, 3))], [np.zeros((0, 3, 3))])
    for i in np.flatnonzero(np.linalg.norm(near, axis=1) <= space.radius):
        twin = space.teleport[i] is not None and np.linalg.norm(space.pos[i] - space.pos[own]) < 2.0
        if i != own and not twin:
            tris = _world(space.placed[i], space.placed[i].tris)
            touching = tris[((tris.max(axis=1) >= low) & (tris.min(axis=1) <= high)).all(axis=1)]
            found[space.placed[i].base in lids].append(touching)
    return tuple(map(np.concatenate, found))


def _eyes(landing, center, bottom: float, floor: float) -> np.ndarray:
    """Where the door is looked at from: the landing and a step from the door, or all round it when the
    landing is elsewhere."""
    if np.linalg.norm(landing - center) > LANDING_FAR:
        turn = np.arange(8) * np.pi / 4.0
        return np.stack([center[0] + EYE_NEAR * np.cos(turn), center[1] + EYE_NEAR * np.sin(turn),
                         np.full(8, bottom + EYE_HEIGHT)], axis=1)
    away = landing[:2] - center[:2]
    step = center[:2] + away * min(1.0, EYE_NEAR / max(1.0, float(np.linalg.norm(away))))
    height = floor + EYE_HEIGHT
    return np.array([[*landing[:2], height], [*step, height]])


def look_at(space: Space, own: int, lids) -> Look:
    """The rays a player standing before the door casts at it, and what else each one meets."""
    door, landing = space.placed[own], np.asarray(space.teleport[own], dtype=np.float64)
    points = _world(door, door.tris).reshape(-1, 3)
    low, high = points.min(axis=0), points.max(axis=0)
    far = np.linalg.norm(landing - (low + high) / 2.0) > LANDING_FAR
    reach = [low, high] if far else [low, high, landing, landing - (0.0, 0.0, 400.0)]
    pad = MARGIN + (EYE_NEAR if far else 0.0)
    others, covers = _around(space, own, np.min(reach, axis=0) - pad,
                             np.max(reach, axis=0) + (pad, pad, pad + EYE_HEIGHT), lids)
    down = float(first_hits(landing[None] + (0.0, 0.0, 10.0), np.array([[[0.0, 0.0, -1.0]]]), others)[0, 0])
    floor = landing[2] + 10.0 - down if down < 400.0 else landing[2] - 110.0
    eyes = _eyes(landing, (low + high) / 2.0, low[2], floor)
    grid = np.array([(x, y, z) for x in (.15, .5, .85) for y in (.15, .5, .85) for z in (.1, .3, .5, .7, .9)])
    rays = (low + (high - low) * grid)[None] - eyes[:, None]
    rays = rays / np.maximum(np.linalg.norm(rays, axis=2, keepdims=True), 1e-6)
    return Look(door, None if far else landing, eyes, rays,
                first_hits(eyes, rays, others), first_hits(eyes, rays, covers))


def clear_by(look: Look, growth, others=None) -> float:
    """How far before `others` (everything but lids) the door grown by `growth` is hit, on ENOUGH_RAYS of the
    rays; -inf when fewer hit it."""
    own = first_hits(look.eyes, look.rays, _world(look.door, grow(look.door.tris, growth)))
    hit = np.isfinite(own)
    behind = look.others if others is None else others
    return float(np.sort(behind[hit] - own[hit])[-ENOUGH_RAYS]) if hit.sum() >= ENOUGH_RAYS else -np.inf


def needed_growth(look: Look) -> tuple:
    """The least growth, (low x, y, z, high x, y, z), that lets the door be picked; zeros when none is needed
    or none within LIMIT is enough. A door under a quest's lid stays under it."""
    none = (0,) * 6
    if clear_by(look, none) >= CLEAR or clear_by(look, none, look.lids) < CLEAR:
        return none
    points = look.door.tris.reshape(-1, 3)
    for axis in np.argsort(points.max(axis=0) - points.min(axis=0), kind='stable'):
        for size in range(STEP, LIMIT + 1, STEP):
            for side in (axis, axis + 3):
                growth = tuple(size if i == side else 0 for i in range(6))
                if clear_by(look, growth) >= CLEAR:
                    return growth
    return none


def _room(look: Look, growth) -> float:
    """How near the door grown by `growth` comes to the traveller it lands; inf when that is elsewhere."""
    if look.landing is None:
        return np.inf
    body = look.landing - np.array([[0.0, 0.0, 80.0], [0.0, 0.0, 50.0], [0.0, 0.0, 20.0]])
    local = (body - look.door.pos) @ look.door.rot / look.door.scale
    points = look.door.tris.reshape(-1, 3)
    low, high = points.min(axis=0) - growth[:3], points.max(axis=0) + growth[3:]
    return float(np.linalg.norm(np.maximum(0.0, np.maximum(low - local, local - high)), axis=1).min())


def _fitted(seen: list, growth: tuple) -> tuple:
    """`growth` cut back in steps until no traveller landing beside one of the placements `seen` is closed in on."""
    while any(growth) and any(_room(look, growth) < min(ROOM, _room(look, (0,) * 6)) for look in seen):
        growth = tuple(max(0, v - STEP) for v in growth)
    return growth


def plan_growth(spaces: dict, lids) -> dict:
    """{DOOR base FormID: growth} that lets every placement of the base be picked, as far as its landings allow."""
    looks = defaultdict(list)
    for space in spaces.values():
        for own, landing in enumerate(space.teleport):
            if landing is not None:
                looks[space.placed[own].base].append(look_at(space, own, lids))
    wanted = {base: np.max([needed_growth(look) for look in seen], axis=0).tolist() for base, seen in looks.items()}
    fitted = {base: _fitted(looks[base], tuple(growth)) for base, growth in wanted.items()}
    return {base: growth for base, growth in fitted.items() if any(growth)}


def _master_growth(export_dir) -> dict:
    """{DOOR EditorID: growth} the masters' own placements asked for."""
    out = {}
    for folder in master_dirs(export_dir):
        path = os.path.join(folder, PICKS_NAME)
        if os.path.isfile(path):
            with open(path, encoding='utf-8') as fh:
                out.update({edid: tuple(growth) for edid, growth in json.load(fh).items()})
    return out


def _write_mesh(key: str, growth, roots) -> str:
    """Ship the grown copy of the model `key` in the first of `roots`; its MODL, or '' when there is no source."""
    source = next((p for p in (os.path.join(r, 'meshes', key) for r in roots) if output_files.exists(p)), None)
    data = grown_mesh(output_files.read_bytes(source), growth, door_soup(key)) if source else None
    if data is None:
        return ''
    name = f"{key[:-len('.nif')]}_pick{'_'.join(map(str, growth))}.nif"
    output_files.write_output(os.path.join(roots[0], 'meshes', name), data)
    return name.replace('/', '\\')


def find_lids(by_type: dict, master_export, doors: dict) -> dict:
    """{base FormID: model key} of what a quest lays over a door and takes away: an activator whose script only
    removes it, a scripted one wearing a door's model, and any a script moves or disables by name."""
    named = {(m.group(1) or m.group(2)).lower() for rec in with_masters(by_type, master_export, 'SCPT').values()
             for m in _MOVES_NAMED.finditer(get_str(rec, 'SCTX'))}
    panels = set(doors.values())
    return {get_formid(rec, 'FormID'): base_model_key(rec)
            for rec in with_masters(by_type, master_export, 'ACTI').values()
            if is_obstacle(rec, 'ACTI') or get_str(rec, 'EditorID').lower() in named
            or (get_str(rec, 'SCRI') and base_model_key(rec) in panels)}


def _base_soups(by_type: dict, master_export, doors: dict, lids: dict) -> dict:
    """{base FormID: collision} of every base that can hide a door, and of every door."""
    models = {**build_base_model_index(by_type, master_export), **lids}
    cache = {key: _soup(key) for key in set(models.values())}
    soups = {base: cache[key] for base, key in models.items()}
    soups.update({base: door_soup(key) for base, key in doors.items()})
    return {base: tris for base, tris in soups.items() if tris is not None}


def plan_door_picks(by_type: dict, master_export, export_dir, plugin_out_dir) -> int:
    """Give each DOOR this plugin's placements hide a mesh it can be picked by; how many.

    A master's door this plugin hides becomes an override of it.
    See: docs/commentary/asset_convert_nif.md#doors-measured-where-they-stand
    """
    if not places_morrowind_doors(export_dir):
        return 0
    refrs = by_type.get('REFR', [])
    doors = build_door_fid_set(by_type, master_export)
    cells = {key: _space_of(rec) for key, rec in with_masters(by_type, master_export, 'CELL').items()}
    lids = find_lids(by_type, master_export, doors)
    soups = _base_soups(by_type, master_export, doors, lids)
    plan = plan_growth(_gather(refrs, cells, soups, doors, landing_of_door(refrs)), lids)
    bare = {base for base, key in doors.items() if base in soups and _soup(key) is None}
    roots = [str(plugin_out_dir)] + [str(plugin_paths(name, out_root=os.path.dirname(str(plugin_out_dir))).out)
                                     for name in reversed(masters_from_export_header(str(export_dir)))]
    own = {rec['FormID'] for rec in by_type.get('DOOR', ())}
    before, picks = _master_growth(export_dir), {}
    for key, rec in with_masters(by_type, master_export, 'DOOR').items():
        base, edid = get_formid(rec, 'FormID'), get_str(rec, 'EditorID')
        if base not in plan and not (key in own and base in bare):
            continue
        growth = tuple(map(max, plan.get(base, (0,) * 6), before.get(edid, (0,) * 6)))
        mesh = '' if growth == before.get(edid) else _write_mesh(doors[base], growth, roots)
        if mesh:
            picks[edid], rec['Door.PickMesh'] = growth, mesh
            if key not in own:
                by_type.setdefault('DOOR', []).append(rec)
    with open(os.path.join(str(export_dir), PICKS_NAME), 'w', encoding='utf-8') as fh:
        json.dump(picks, fh, indent=1, sort_keys=True)
    return len(picks)
