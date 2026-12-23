"""One occupancy grid, with portals, landmarks, frontiers and room nodes on it."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFont

from geonav._bootstrap import install

install()

from extract_portals import PortalConfig  # noqa: E402
from portal_map import ACTIVE, MapConfig, PortalMap  # noqa: E402
from semantic_map import SemanticConfig, SemanticMap, mask_points, pose_separated  # noqa: E402

from geonav.geom import INFLATE_M, frontiers as find_frontiers, planner_codes  # noqa: E402

DOOR_WORDS = {"door", "doors", "doorway", "doorways", "arch", "archway"}
MARK_M = 0.5
START_COLOR = (30, 90, 230)
GOAL_COLOR = (220, 30, 30)
DOOR_COLOR = (156, 72, 196)
DOOR_WEAK = (190, 150, 210)
SCORE_BEST = (220, 20, 20)
SCORE_HIGH = (230, 110, 20)
SCORE_MID = (200, 170, 20)
SCORE_LOW = (110, 110, 110)
SCORE_KEEP = 3


class Marker:
    def __init__(self, index, xz, portal_id=None, trace=None, length=0.0, area=0.0):
        self.id = int(index)
        self.xz = np.asarray(xz, dtype=np.float64)
        self.portal_id = portal_id
        self.trace = None if trace is None else np.atleast_2d(np.asarray(trace, dtype=np.float64))
        self.length = float(length)
        self.area = float(area)


class World:
    def __init__(self, sam3=None, key_move_m=0.5, key_turn_deg=30.0):
        self.portals = PortalMap(MapConfig(), PortalConfig())
        self.semantic = SemanticMap(SemanticConfig(), self.portals.portal_config, self.portals.config)
        self.sam3 = sam3
        self.key_move_m = key_move_m
        self.key_turn_deg = key_turn_deg
        self.frontiers = []
        self.frontiers_ready = False
        self.frontier_vis = False
        self.frontier_log = []
        self.nodes = []
        self.new_traversals = []
        self.sam3_calls = 0
        self.sam3_failures = 0
        self.frame_masks = []
        self.frame_boxes = []
        self.frame_shape = (0, 0)
        self.sam3_visual = False
        self.mark_start = None
        self.mark_goal = None
        self.waypoint_scores = []
        self._last_sam_pose = None
        self._frontier_seq = 1
        self._node_seq = 1

    @property
    def grid(self):
        return self.portals.grid

    def update(self, depth_m, pose, rgb, step, prompts, looking=False):
        self.frame_masks = []
        self.sam3_visual = False
        before = {track.id for track in self.portals.tracks if track.traversed}
        self.portals.update(depth_m, pose, step, frame=f"{step:04d}")
        self.frame_boxes = list(self.portals.frame_boxes)
        self.frame_shape = self.portals.frame_shape
        if self.semantic.grid is None and self.portals.grid is not None:
            self.semantic.attach_grid(self.portals.grid)
        self.semantic.note_agent(pose)
        after = {track.id for track in self.portals.tracks if track.traversed}
        self.new_traversals = sorted(after - before)
        self._add_nodes(pose, step)
        if prompts and self._due(pose, looking):
            self._segment(rgb, depth_m, pose, step, prompts)

    def active_portals(self):
        hidden = self.portals._hidden_ids()
        return [
            track
            for track in self.portals.tracks
            if track.state in ACTIVE and track.id not in hidden
        ]

    def link_doors(self):
        for instance in self.semantic.instances:
            if not _is_door(instance.label):
                continue
            best, best_dist = None, 1.2
            for track in self.portals.tracks:
                if track.state in ("invalid", "abandoned"):
                    continue
                dist = float(np.hypot(track.center[0] - instance.x, track.center[1] - instance.z))
                if dist < best_dist:
                    best, best_dist = track, dist
            instance.portal_id = None if best is None else best.id

    def render(self, path=None, waypoint=None, coarse=False, inflate_m=INFLATE_M, coarse_m=0.2, start=None, goal=None):
        if self.portals.pose is None or self.portals.grid is None:
            return None
        codes_of = None
        if coarse:
            grid = self.portals.grid

            def codes_of(points, grid=grid, inflate_m=inflate_m, coarse_m=coarse_m):
                return planner_codes(grid, points, inflate_m, coarse_m)

        start_xz = _mark_xz(self.mark_start if start is None else start)
        goal_xz = _mark_xz(self.mark_goal if goal is None else goal)
        image = self.portals.render(
            egocentric=False,
            px=640,
            codes_of=codes_of,
            include=[point for point in (start_xz, goal_xz) if point is not None],
            overlay=lambda draw, to_px: _overlay(draw, to_px, self, path, waypoint, start_xz, goal_xz),
        )
        return image

    def _due(self, pose, looking=False):
        if self._last_sam_pose is None:
            return True
        # A look turns 15 degrees each step. Sampling every step gives a second
        # view of anything that stayed in sight, without a separate recheck.
        turn = 15.0 if looking else self.key_turn_deg
        return pose_separated(self._last_sam_pose, pose, self.key_move_m, turn)

    def _segment(self, rgb, depth_m, pose, step, prompts):
        if self.sam3 is None:
            return
        result = self.sam3.segment(rgb, prompts)
        if result is None:
            self.sam3_failures += 1
            # A failed call still counts as the sample at this pose. Retrying on
            # every following step turns one 180s timeout into a stall.
            self._last_sam_pose = np.asarray(pose, dtype=np.float64).copy()
            detail = getattr(self.sam3, "last_error", "") or "no detail"
            print(f"SAM3 request failed ({detail}); the map keeps running without new landmarks", flush=True)
            return
        self._last_sam_pose = np.asarray(pose, dtype=np.float64).copy()
        self.sam3_calls += 1
        frame = f"{step:04d}"
        drawn = []
        for item in result:
            for mask, score in zip(item["masks"], item["scores"]):
                if mask.shape != depth_m.shape:
                    mask = np.array(
                        Image.fromarray(mask.astype(np.uint8) * 255).resize(
                            (depth_m.shape[1], depth_m.shape[0]), Image.NEAREST
                        )
                    ) > 0
                # A window sits in the wall plane. An archway opens onto farther depth.
                if _is_door(item["prompt"]) and not opens_past_wall(mask, depth_m):
                    continue
                drawn.append((item["prompt"], mask, float(score)))
                points = mask_points(mask, depth_m, self.semantic.config)
                self.semantic.observe_camera(item["prompt"], points, pose, score, frame)
        self.frame_masks = drawn
        self.sam3_visual = bool(drawn)
        self.semantic.merge_overlapping()
        self.link_doors()

    def _add_nodes(self, pose, step):
        xz = np.asarray(pose, dtype=np.float64)[[0, 2], 3].copy()
        crossed = self.new_traversals[0] if self.new_traversals else None
        if not self.nodes:
            self.nodes.append(Marker(self._node_seq, xz, crossed))
            self._node_seq += 1
            return
        previous = self.nodes[-1]
        moved = float(np.hypot(xz[0] - previous.xz[0], xz[1] - previous.xz[1]))
        if crossed is None and moved < 2.0:
            return
        self.nodes.append(Marker(self._node_seq, xz, crossed))
        self._node_seq += 1

    def refresh_frontiers(self, pose):
        """Replace the frontier list from the explored boundary at this pose.

        The previous points are dropped. Ids are not reused, so a frontier
        locked during the last step cannot stick to a new opening.
        """
        agent = np.asarray(pose, dtype=np.float64)[[0, 2], 3]
        self.frontiers = [
            Marker(self._next_frontier_id(), item.xz, trace=item.trace, length=item.length, area=item.area)
            for item in find_frontiers(self.grid, agent)
        ]
        self.frontiers_ready = True
        self.frontier_vis = True
        self.frontier_log.append({
            "frame": int(self.portals.step),
            "agent": [round(float(agent[0]), 3), round(float(agent[1]), 3)],
            "frontiers": [
                {
                    "id": item.id,
                    "xz": [round(float(item.xz[0]), 3), round(float(item.xz[1]), 3)],
                    "length_m": round(item.length, 2),
                    "area_m2": round(item.area, 2),
                }
                for item in self.frontiers
            ],
        })

    def _next_frontier_id(self):
        value = self._frontier_seq
        self._frontier_seq += 1
        return value


def _is_door(label):
    return bool(set(str(label).split()) & DOOR_WORDS)


def opens_past_wall(mask, depth, gap_m=0.6):
    """True when the mask looks through an opening instead of lying on the wall.

    The wall depth is the ring just outside the mask. The opening depth is the
    middle of the mask, so the frame itself does not hide a farther room.
    """
    mask = np.asarray(mask, dtype=bool)
    depth = np.squeeze(np.asarray(depth, dtype=np.float32))
    if mask.shape != depth.shape or not mask.any():
        return False
    ring = _dilate(mask, 4) & ~mask
    wall = depth[ring & np.isfinite(depth) & (depth > 0.2)]
    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    inner = np.zeros_like(mask)
    inner[y0 + (y1 - y0) // 4:y1 - (y1 - y0) // 4, x0 + (x1 - x0) // 4:x1 - (x1 - x0) // 4] = True
    inside = depth[inner & mask & np.isfinite(depth) & (depth > 0.2)]
    if wall.size < 8 or inside.size < 8:
        return False
    return float(np.median(inside)) >= float(np.median(wall)) + gap_m


def _dilate(mask, radius):
    grown = np.asarray(mask, dtype=bool).copy()
    for _ in range(radius):
        nxt = grown.copy()
        nxt[1:, :] |= grown[:-1, :]
        nxt[:-1, :] |= grown[1:, :]
        nxt[:, 1:] |= grown[:, :-1]
        nxt[:, :-1] |= grown[:, 1:]
        grown = nxt
    return grown


def _on_obstacle(world, x, z):
    grid = world.grid
    if grid is None:
        return False
    point = np.array([[x, z]], dtype=np.float64)
    return int(grid.codes(point)[0]) == 2


def _mark_xz(point):
    """Ground ``(x, z)`` of a 2D point or a Habitat ``(x, y, z)`` position."""
    if point is None:
        return None
    arr = np.asarray(point, dtype=np.float64).reshape(-1)
    if arr.size < 2 or not np.all(np.isfinite(arr)):
        return None
    return arr[[0, 2]] if arr.size >= 3 else arr[:2]


def _filled_square(draw, to_px, xz, color, side_m=MARK_M):
    if xz is None:
        return
    half = side_m / 2.0
    x0, y0 = to_px([xz[0] - half, xz[1] - half])
    x1, y1 = to_px([xz[0] + half, xz[1] + half])
    draw.rectangle((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), fill=color)


def _overlay(draw, to_px, world, path, waypoint, start=None, goal=None):
    if path and len(path) > 1:
        draw.line([to_px(point) for point in path], fill=(255, 220, 0), width=2)
    scores = _shown_scores(world)
    best = max((item["score"] for item in scores.values()), default=0.0)
    font = _score_font()
    for frontier in world.frontiers:
        x, y = to_px(frontier.xz)
        item = scores.get(f"F{frontier.id}")
        color = _score_color(item["score"], best) if item is not None else (0, 180, 180)
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline=(0, 220, 220))
        label = f"F{frontier.id}" if item is None else f"F{frontier.id} {item['score']:.2f}"
        _draw_score(draw, x + 4, y - 10, label, color, font)
        if item is not None and item.get("best"):
            draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline=SCORE_BEST, width=2)
    for track in world.active_portals():
        item = scores.get(f"P{track.id}")
        if item is None:
            continue
        x, y = to_px(item["xz"])
        color = _score_color(item["score"], best)
        _draw_score(draw, x + 6, y + 4, f"{item['score']:.2f}", color, font)
        if item.get("best"):
            draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline=SCORE_BEST, width=2)
    for instance in world.semantic.instances:
        door = _is_door(instance.label)
        # A door mask often lands on the frame. Hiding it would drop the mark the stop needs.
        if not door and _on_obstacle(world, instance.x, instance.z):
            continue
        x, y = to_px([instance.x, instance.z])
        confirmed = instance.hits >= world.semantic.config.confirm_hits
        radius = 5 if confirmed else 3
        if door:
            color = DOOR_COLOR if confirmed else DOOR_WEAK
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=(90, 30, 120))
        else:
            color = (0, 180, 70) if confirmed else (160, 160, 60)
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=2)
        draw.text((x + 4, y - 8), f"L{instance.id}", fill=color)
    for node in world.nodes:
        x, y = to_px(node.xz)
        draw.rectangle((x - 3, y - 3, x + 3, y + 3), outline=(80, 80, 255))
    if waypoint is not None and waypoint.stages:
        x, y = to_px(waypoint.stages[-1].xz)
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=(220, 30, 30), width=2)
        draw.text((x + 6, y - 10), waypoint.name, fill=(220, 30, 30))
    _filled_square(draw, to_px, start, START_COLOR)
    _filled_square(draw, to_px, goal, GOAL_COLOR)


def _live_scores(world):
    """Scores whose waypoint is still on this frame. Stale names are dropped."""
    live = {f"F{frontier.id}" for frontier in world.frontiers}
    live.update(f"P{track.id}" for track in world.active_portals())
    found = {}
    for item in getattr(world, "waypoint_scores", None) or []:
        name = item.get("name")
        if name in live and "score" in item and "xz" in item:
            found[name] = item
    return found


def _shown_scores(world):
    """The highest scores still on this frame. At most ``SCORE_KEEP`` are drawn."""
    ranked = sorted(
        _live_scores(world).values(),
        key=lambda item: (-float(item["score"]), str(item.get("name") or "")),
    )
    return {item["name"]: item for item in ranked[:SCORE_KEEP]}


def _score_color(score, best):
    if best <= 1e-9:
        return SCORE_LOW
    ratio = float(score) / float(best)
    if ratio >= 0.999:
        return SCORE_BEST
    if ratio >= 0.7:
        return SCORE_HIGH
    if ratio >= 0.4:
        return SCORE_MID
    return SCORE_LOW


def _score_font():
    try:
        return ImageFont.load_default(size=14)
    except TypeError:
        return ImageFont.load_default()


def _draw_score(draw, x, y, text, color, font):
    stroke = (0, 0, 0) if sum(color) > 380 else (255, 255, 255)
    draw.text((x, y), text, fill=color, font=font, stroke_width=2, stroke_fill=stroke)
