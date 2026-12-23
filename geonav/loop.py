"""Habitat loop. Imports the simulator only when an episode is actually run."""

from __future__ import annotations

import copy
import json
import traceback
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geonav._bootstrap import ROOT, ignore_hangup, install_habitat, redirect_stdio
from geonav.episodes import episode_key, load_rows
from geonav.executor import Executor
from geonav.policy import Policy
from geonav.sam3_client import Sam3Client
from geonav.video import clear_vis, vis_video_name, write_vis_video
from geonav.world import World
from parse_instructions import fill_along  # noqa: E402
from portal_map import _agent_axes  # noqa: E402

LOOK_TURNS = 24
ENTRY_LOOK_M = 0.5
ENTRY_NUDGES = 4


def frontier_refresh_due(look_finished, ready):
    """Extract frontiers after a look, and once before the first choice."""
    return bool(look_finished or not ready)


def budget_step(step, looking, charged):
    """A whole look counts as one budget step, charged on its first turn."""
    if looking:
        if charged:
            return step, True
        return step + 1, True
    return step + 1, False


def entry_look_due(anchor, forward, xz, distance=ENTRY_LOOK_M):
    """True once the agent has walked ``distance`` meters through the doorway, not back."""
    if anchor is None or forward is None:
        return False
    delta = np.asarray(xz, dtype=np.float64) - np.asarray(anchor, dtype=np.float64)
    return float(np.dot(delta, np.asarray(forward, dtype=np.float64))) >= distance


def look_covers_entry(look_xz, anchor_xz, radius=0.8):
    """True when a full turn already happened at this doorway.

    The 0.5 m survey is a second lap if the agent just spun on the threshold.
    """
    if look_xz is None or anchor_xz is None:
        return False
    delta = np.asarray(look_xz, dtype=np.float64) - np.asarray(anchor_xz, dtype=np.float64)
    return float(np.hypot(delta[0], delta[1])) <= radius


def entry_look_skipped(look_kind, look_xz, anchor_xz):
    """A survey before the door does not stand in for the one beyond it."""
    return look_kind == "entry" and look_covers_entry(look_xz, anchor_xz)


def _crossed_portal(world, agent_xz, portal_ids):
    """The newly crossed doorway closest to the agent."""
    best_id, best_dist = None, None
    for portal_id in portal_ids:
        track = world.portals.track(portal_id)
        if track is None:
            continue
        dist = float(np.hypot(track.center[0] - agent_xz[0], track.center[1] - agent_xz[1]))
        if best_dist is None or dist < best_dist:
            best_id, best_dist = portal_id, dist
    return best_id


def _entry_room_seen(policy, world, portal_id, outward):
    """True when the room beyond this door is already known and its objects are confirmed."""
    track = world.portals.track(portal_id) if portal_id is not None else None
    if track is None or outward is None or policy.room_needs_look(world, track, outward):
        return False
    area = getattr(policy, "look_unknown_m2", None)
    shown = "n/a" if area is None else f"{area:.1f}"
    print(f"  进门环视跳过，门后可到未知 {shown} m²", flush=True)
    return True


def run_episodes(args):
    redirect_stdio(Path(args.output) / "run.log")
    rows = load_rows(args.parsed)
    if args.limit:
        rows = rows[: args.limit]
    by_key = {episode_key(row["scene_id"], row["episode_id"]): row for row in rows}
    install_habitat()
    env = _make_env(args, sorted({key[0] for key in by_key}))
    ignore_hangup()
    try:
        found = {}
        for episode in env.episodes:
            key = episode_key(episode.scene_id, episode.episode_id)
            if key in by_key:
                found[key] = episode
        missing = [key for key in by_key if key not in found]
        if missing:
            print("missing from dataset:", ", ".join(f"{scene}/{eid}" for scene, eid in missing), flush=True)
        if not found:
            raise SystemExit("数据集里没有对上解析结果。检查 --data-path、--split 和 --scenes-dir。")
        client = _sam3(args)
        summary = []
        ordered = sorted(found, key=lambda key: (key[0], _episode_order(key[1])))
        for index, key in enumerate(ordered, start=1):
            row = by_key[key]
            print(f"[{index}/{len(ordered)}] {key[0]} {key[1]} mode={args.mode}", flush=True)
            try:
                result = run_one(env, found[key], row, args, client)
            except Exception:
                traceback.print_exc()
                print(f"  [{index}/{len(ordered)}] 这一条中断了，继续下一条", flush=True)
                continue
            summary.append(result)
            print(
                f"  steps={result['steps']} env_steps={result.get('env_steps')} stop={result['stop_reason']} "
                f"success={result['metrics'].get('success')} spl={result['metrics'].get('spl')} "
                f"ne={result['metrics'].get('distance_to_goal')} sam3={result['sam3_calls']}",
                flush=True,
            )
        out = Path(args.output) / args.mode
        out.mkdir(parents=True, exist_ok=True)
        report = {"mode": args.mode, "episodes": summary, "means": _means(summary)}
        (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        means = report["means"]
        print(
            f"episodes={len(summary)} SR={_fmt(means.get('success'))} SPL={_fmt(means.get('spl'))} "
            f"NE={_fmt(means.get('distance_to_goal'))} OSR={_fmt(means.get('oracle_success'))}",
            flush=True,
        )
        print(f"wrote {out / 'summary.json'}", flush=True)
    finally:
        env.close()


def run_one(env, episode, row, args, client):
    actions = _action_ids()
    env.current_episode = episode
    observation = env.reset()
    goal = _goal(episode)
    parsed = fill_along(copy.deepcopy(row.get("parsed")), row.get("instruction") or "")
    mode = args.mode
    if mode == "landmark" and not parsed:
        print(f"  {episode.episode_id} 没有解析结果，这一条按 explore 走", flush=True)
        mode = "explore"
    policy = Policy(mode, parsed, goal, allow_look=not args.no_look)
    policy.instruction = row.get("instruction") or ""
    world = World(sam3=client)
    world.mark_goal = goal
    executor = Executor()
    scene, episode_id = episode_key(episode.scene_id, episode.episode_id)
    out_dir = Path(args.output) / args.mode / f"{scene}_{episode_id}"
    vis_dir = out_dir / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)
    clear_vis(vis_dir)
    step = 0
    tick = 0
    exhausted = False
    spin_left = 0 if args.mode == "goal" or args.no_look else LOOK_TURNS
    look_charged = False
    spin_done = False
    entry_look_at = None
    entry_forward = None
    entry_portal_id = None
    entry_nudges = 0
    look_at = None
    look_kind = "opening" if spin_left else ""
    stop_reason = "max_steps"
    last_reason = None
    start_xz = None
    action_counts = {"move_forward": 0, "turn_left": 0, "turn_right": 0}
    while not env.episode_over and (step < args.max_steps or spin_left > 0):
        pose = _pose(env.sim)
        agent_xz = np.asarray(pose, dtype=np.float64)[[0, 2], 3]
        if start_xz is None:
            start_xz = agent_xz.copy()
            world.mark_start = start_xz
        rgb = _rgb(observation)
        depth = _depth_meters(observation["depth"])
        world.update(depth, pose, rgb, tick, policy.prompts(), looking=spin_left > 0)
        if spin_left > 0 and look_at is None:
            look_at = agent_xz.copy()
        if world.new_traversals and mode != "goal" and not args.no_look:
            entry_look_at = agent_xz.copy()
            entry_forward = np.asarray(_agent_axes(pose)[0], dtype=np.float64).copy()
            entry_portal_id = _crossed_portal(world, agent_xz, world.new_traversals)
            entry_nudges = 0
            policy.allow_look = True
        if spin_done:
            policy.note_look(agent_xz)
            policy.allow_look = False
            world.refresh_frontiers(pose)
            spin_done = False
        if entry_look_at is not None and spin_left == 0 and entry_look_due(entry_look_at, entry_forward, agent_xz):
            # A look before the door does not replace the survey of the room beyond it.
            if entry_look_skipped(look_kind, look_at, entry_look_at):
                entry_look_at = None
                policy.allow_look = False
            elif _entry_room_seen(policy, world, entry_portal_id, entry_forward):
                entry_look_at = None
                policy.allow_look = False
            else:
                entry_look_at = None
                spin_left = LOOK_TURNS
                look_charged = False
                look_at = agent_xz.copy()
                look_kind = "entry"
        if spin_left == 0:
            if frontier_refresh_due(False, world.frontiers_ready):
                world.refresh_frontiers(pose)
            action, decision_reason, stop = _decide(policy, executor, world, pose, step)
            if decision_reason == "look" and entry_look_at is not None and entry_nudges < ENTRY_NUDGES:
                action = "move_forward"
                decision_reason = "enter"
                entry_nudges += 1
            elif decision_reason in ("look", "approach", "no candidate"):
                if decision_reason != "approach":
                    entry_look_at = None
                policy.allow_look = False
                spin_left = LOOK_TURNS
                look_charged = False
                look_at = agent_xz.copy()
                look_kind = "approach" if decision_reason == "approach" else "survey"
                action = "turn_left"
            elif _made_progress(decision_reason):
                policy.allow_look = True
            if stop:
                stop_reason = decision_reason
                _save_vis(vis_dir, tick, rgb, world, executor, policy, args.vis_stride, force=True)
                if not env.episode_over:
                    env.step(actions["stop"])
                break
        else:
            action = "turn_left"
            decision_reason = "look"
        if spin_left > 0:
            spin_left -= 1
            spin_done = spin_left == 0
        if decision_reason != last_reason:
            print(f"  step {step:03d} {decision_reason}", flush=True)
            last_reason = decision_reason
        action_counts[action] = action_counts.get(action, 0) + 1
        _save_vis(
            vis_dir,
            tick,
            rgb,
            world,
            executor,
            policy,
            args.vis_stride,
            force=world.frontier_vis or world.sam3_visual,
        )
        world.frontier_vis = False
        world.sam3_visual = False
        if env.episode_over:
            break
        observation = env.step(actions[action])
        step, look_charged = budget_step(step, decision_reason in ("look", "approach", "no candidate"), look_charged)
        tick += 1
    else:
        exhausted = True
        if not env.episode_over:
            env.step(actions["stop"])
            stop_reason = "max_steps"
    end_xz = np.asarray(_pose(env.sim), dtype=np.float64)[[0, 2], 3]
    moved = float(np.hypot(end_xz[0] - start_xz[0], end_xz[1] - start_xz[1])) if start_xz is not None else 0.0
    print(
        f"  moved={moved:.2f}m steps={step} env_steps={tick} forward={action_counts['move_forward']} "
        f"left={action_counts['turn_left']} right={action_counts['turn_right']}",
        flush=True,
    )
    metrics = _plain(env.get_metrics())
    payload = {
        "scene_id": scene,
        "episode_id": episode_id,
        "mode": mode,
        "instruction": row.get("instruction") or "",
        "end_landmark": (parsed or {}).get("end_landmark"),
        "steps": step,
        "env_steps": tick,
        "moved_m": round(moved, 3),
        "actions": action_counts,
        "stop_reason": stop_reason,
        "sam3_calls": world.sam3_calls,
        "sam3_failures": world.sam3_failures,
        "subtask_index": policy.index,
        "metrics": metrics,
        "portals": [
            {"id": track.id, "state": track.state, "center": [round(float(track.center[0]), 3), round(float(track.center[1]), 3)]}
            for track in world.portals.tracks
        ],
        "instances": [item.to_dict(world.semantic.config.confirm_hits) for item in world.semantic.instances],
        "frontier_log": world.frontier_log,
        "waypoint_scores": policy.score_log,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "episode.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _note_waypoint_scores(world, policy)
    final = world.render(executor.path, executor.waypoint, start=start_xz, goal=goal)
    if final is not None:
        final.save(out_dir / f"map_{episode_id}_{mode}.jpg")
    coarse = world.render(
        executor.path,
        executor.waypoint,
        coarse=True,
        inflate_m=executor.inflate_m,
        start=start_xz,
        goal=goal,
    )
    if coarse is not None:
        coarse.save(out_dir / f"map_coarse_{episode_id}_{mode}.jpg")
    if start_xz is not None:
        frame_step = max(tick - 1, 0) if exhausted else tick
        _save_vis(vis_dir, frame_step, rgb, world, executor, policy, args.vis_stride, force=True)
    video = write_vis_video(vis_dir, out_dir / vis_video_name(out_dir), fps=getattr(args, "vis_fps", 5))
    if video is not None:
        print(f"  wrote {video}", flush=True)
    return payload


def _made_progress(reason):
    if reason in ("goal", "backtrack", "R"):
        return True
    return len(reason) > 1 and reason[0] in "PLFN" and reason[1].isdigit()


def _decide(policy, executor, world, pose, step):
    action = None
    decision = None
    for _ in range(4):
        finished = False
        if executor.abandoned and executor.waypoint is not None:
            policy.abandon(executor.waypoint, world)
            executor.clear()
            finished = True
        if executor.reached and executor.waypoint is not None:
            policy.note_reached(executor.waypoint)
            executor.clear()
            finished = True
        if finished:
            world.refresh_frontiers(pose)
        decision = policy.decide(world, pose, step)
        if decision.kind != "waypoint":
            break
        executor.set_waypoint(decision.waypoint)
        action = executor.act(pose, world.grid)
        if action is None and (executor.reached or executor.abandoned):
            continue
        break
    if decision is None:
        return "turn_left", "idle", False
    if decision.kind == "stop":
        return "stop", decision.reason, True
    if decision.kind == "look":
        return "turn_left", decision.reason or "look", False
    if decision.kind == "action":
        return decision.action, decision.reason, False
    if action is None:
        action = "turn_left"
    return action, decision.reason, False


def _sam3(args):
    if args.no_sam3:
        return None
    client = Sam3Client(args.sam3_url)
    if client.healthy():
        print(f"SAM3 {args.sam3_url}", flush=True)
        return client
    message = (
        "SAM3 服务没开。在 sam3 环境里先启动:\n"
        "  conda activate sam3\n"
        "  python -m geonav.sam3_server --checkpoint /root/data1/models/sam3_weights/sam3.pt --port 8001"
    )
    if args.mode == "landmark":
        raise SystemExit(message)
    print(message, flush=True)
    print("这一轮不更新地标，继续跑。", flush=True)
    return None


def _make_env(args, scenes):
    import os

    import habitat
    from habitat.config import read_write
    from habitat_baselines.config.default import get_config as get_habitat_config

    import habitat_extensions.measures as habitat_measures

    loaded = Path(habitat_measures.__file__).resolve()
    expected = (ROOT / "streamvln" / "habitat_extensions" / "measures.py").resolve()
    if loaded != expected:
        raise SystemExit(f"测量扩展加载错了: {loaded}\n需要的是 {expected}")
    print(f"habitat_extensions {loaded}", flush=True)

    config = get_habitat_config(str(args.config))
    with read_write(config):
        config.habitat.dataset.split = args.split
        config.habitat.dataset.data_path = str(args.data_path)
        config.habitat.dataset.scenes_dir = str(args.scenes_dir)
        config.habitat.dataset.content_scenes = scenes
        config.habitat.environment.iterator_options.shuffle = False
        # Look still turns in the simulator, but those turns must not end the episode.
        config.habitat.environment.max_episode_steps = args.max_steps * LOOK_TURNS
        repeat = int(config.habitat.environment.iterator_options.max_scene_repeat_steps)
        config.habitat.environment.iterator_options.max_scene_repeat_steps = max(
            repeat, args.max_steps * LOOK_TURNS * 100
        )
        config.habitat.simulator.habitat_sim_v0.gpu_device_id = args.gpu
    os.environ.setdefault("MAGNUM_LOG", "quiet")
    os.environ.setdefault("HABITAT_SIM_LOG", "quiet")
    return habitat.Env(config=config)


def _action_ids():
    from habitat.sims.habitat_simulator.actions import HabitatSimActions

    names = ("stop", "move_forward", "turn_left", "turn_right")
    mapping = {}
    for name in names:
        if hasattr(HabitatSimActions, name):
            mapping[name] = int(getattr(HabitatSimActions, name))
        else:
            mapping[name] = int(getattr(HabitatSimActions, name.upper()))
    return mapping


def _pose(sim):
    from extract_portals import habitat_agent_matrix

    state = sim.get_agent_state()
    rotation = state.rotation
    if hasattr(rotation, "w"):
        quat = [float(rotation.w), float(rotation.x), float(rotation.y), float(rotation.z)]
    else:
        import quaternion

        quat = [float(value) for value in quaternion.as_float_array(rotation)]
    position = [float(value) for value in state.position]
    return habitat_agent_matrix(position, quat)


def _goal(episode):
    path = list(getattr(episode, "reference_path", None) or [])
    if path:
        return np.asarray(path[-1], dtype=np.float64)
    goals = list(getattr(episode, "goals", None) or [])
    if not goals:
        return None
    position = goals[0].position if hasattr(goals[0], "position") else goals[0]
    return np.asarray(position, dtype=np.float64)


def _rgb(observation):
    image = np.asarray(observation["rgb"])
    if image.ndim == 3 and image.shape[-1] == 4:
        image = image[:, :, :3]
    if image.dtype != np.uint8:
        if image.size and float(np.nanmax(image)) <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def _depth_meters(depth, depth_max=10.0):
    depth = np.squeeze(np.asarray(depth, dtype=np.float32))
    finite = depth[np.isfinite(depth)]
    if finite.size and float(np.max(finite)) <= 1.5:
        depth = depth * depth_max
    return depth


_MASK_COLORS = (
    (255, 80, 80),
    (80, 220, 90),
    (80, 160, 255),
    (255, 200, 40),
    (200, 90, 255),
)


def _note_waypoint_scores(world, policy):
    pose = getattr(getattr(world, "portals", None), "pose", None)
    if pose is None or policy is None:
        world.waypoint_scores = []
        return
    world.waypoint_scores = policy.waypoint_scores(world, pose)


def _save_vis(vis_dir, step, rgb, world, executor, policy, stride, force):
    if not force and step % max(1, stride) != 0:
        return
    _note_waypoint_scores(world, policy)
    rendered = world.render(executor.path, executor.waypoint)
    if rendered is None:
        return
    left = _draw_first_person(_rgb({"rgb": rgb}), world, policy).resize((640, 480))
    right = rendered.convert("RGB").resize((640, 480))
    canvas = Image.new("RGB", (1280, 480))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (640, 0))
    canvas.save(vis_dir / f"{step:04d}.jpg", quality=90)


def _draw_first_person(rgb, world, policy=None):
    """RGB with this frame's SAM3 masks, door boxes, the instruction, and the current subtask."""
    image = Image.fromarray(np.asarray(rgb)).convert("RGBA")
    width, height = image.size
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    placed = []
    _draw_tasks(overlay, _task_lines(policy), placed)
    for index, (prompt, mask, score) in enumerate(getattr(world, "frame_masks", None) or []):
        mask = np.asarray(mask, dtype=bool)
        if mask.shape[:2] != (height, width):
            mask = np.array(Image.fromarray((mask.astype(np.uint8) * 255)).resize((width, height), Image.NEAREST)) > 0
        if not mask.any():
            continue
        color = _MASK_COLORS[index % len(_MASK_COLORS)]
        layer = np.zeros((height, width, 4), dtype=np.uint8)
        layer[mask] = (*color, 120)
        overlay = Image.alpha_composite(overlay, Image.fromarray(layer))
        ys, xs = np.nonzero(mask)
        draw = ImageDraw.Draw(overlay)
        _draw_label(draw, int(xs.min()), max(0, int(ys.min()) - 18), f"{prompt} {score:.2f}", color, placed)
    src_h, src_w = getattr(world, "frame_shape", (height, width)) or (height, width)
    scale_x = width / max(int(src_w), 1)
    scale_y = height / max(int(src_h), 1)
    draw = ImageDraw.Draw(overlay)
    for box, label in getattr(world, "frame_boxes", None) or []:
        x0, y0, x1, y1 = box
        rect = (x0 * scale_x, y0 * scale_y, x1 * scale_x, y1 * scale_y)
        draw.rectangle(rect, outline=(255, 220, 0, 255), width=3)
        _draw_label(draw, int(rect[0] + 4), int(rect[1] + 4), str(label), (255, 220, 0), placed)
    return Image.alpha_composite(image, overlay).convert("RGB")


def _task_lines(policy):
    """The full instruction and the current subtask, or the mode when there is no plan."""
    if policy is None:
        return []
    instruction = str(getattr(policy, "instruction", "") or "").strip() or "-"
    steps = list(getattr(policy, "steps", None) or [])
    if getattr(policy, "mode", "") != "landmark" or not steps:
        current = getattr(policy, "mode", "") or "-"
    else:
        index = int(getattr(policy, "index", 0) or 0)
        step = steps[index] if 0 <= index < len(steps) else None
        current = _subtask_phrase(step) if step is not None else "finished"
    return [f"task  {instruction}", f"now  {current}"]


def _subtask_phrase(step):
    parts = [str(step.get("action") or "").strip()]
    landmark = str(step.get("landmark") or "").strip()
    if landmark:
        parts.append(landmark)
    side = str(step.get("side") or "").strip()
    if side:
        parts.append(side)
    near = str(step.get("near") or "").strip()
    if near:
        parts.append(f"near {near}")
    along = str(step.get("along") or "").strip()
    along_side = str(step.get("along_side") or "").strip()
    if along and along_side:
        parts.append(f"{along} on {along_side}")
    return " ".join(part for part in parts if part) or "-"


def _draw_tasks(overlay, lines, placed):
    if not lines:
        return
    draw = ImageDraw.Draw(overlay)
    font = _label_font()
    width, _height = overlay.size
    pad = 6
    wrapped = []
    for line in lines:
        wrapped.extend(_wrap_text(draw, line, font, max(8, width - pad * 2)))
    sizes = [draw.textbbox((0, 0), line, font=font, stroke_width=2) for line in wrapped]
    heights = [box[3] - box[1] for box in sizes]
    bar_h = pad * 2 + sum(heights) + 3 * max(0, len(wrapped) - 1)
    draw.rectangle((0, 0, width, bar_h), fill=(0, 0, 0, 170))
    y = pad
    for line, box, line_h in zip(wrapped, sizes, heights):
        draw.text((pad, y), line, fill=(255, 255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0, 255))
        placed.append((pad, y, pad + (box[2] - box[0]), y + line_h))
        y += line_h + 3


def _wrap_text(draw, text, font, max_width):
    words = str(text).split()
    if not words:
        return [""]
    lines = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        box = draw.textbbox((0, 0), trial, font=font, stroke_width=2)
        if box[2] - box[0] <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _label_font():
    try:
        return ImageFont.load_default(size=16)
    except TypeError:
        return ImageFont.load_default()


def _draw_label(draw, x, y, text, color, placed):
    """Opaque mask color, with a contrasting stroke so the word stays readable."""
    font = _label_font()
    stroke = (0, 0, 0) if sum(color) > 380 else (255, 255, 255)
    box = draw.textbbox((0, 0), text, font=font, stroke_width=2)
    width, height = box[2] - box[0], box[3] - box[1]
    x = max(0, x)
    y = max(0, y)
    for _ in range(8):
        hit = next((item for item in placed if x < item[2] and x + width > item[0] and y < item[3] and y + height > item[1]), None)
        if hit is None:
            break
        y = hit[3] + 2
    draw.text((x, y), text, fill=color + (255,), font=font, stroke_width=2, stroke_fill=stroke + (255,))
    placed.append((x, y, x + width, y + height))


def _plain(metrics):
    out = {}
    for key, value in dict(metrics).items():
        if isinstance(value, (dict, list)):
            continue
        try:
            out[key] = float(value)
        except (TypeError, ValueError):
            continue
    return out


def _means(rows):
    keys = ("success", "spl", "distance_to_goal", "oracle_success")
    means = {}
    for key in keys:
        values = [row["metrics"][key] for row in rows if key in row.get("metrics", {})]
        if values:
            means[key] = sum(values) / len(values)
    return means


def _fmt(value):
    return "n/a" if value is None else f"{value:.3f}"


def _episode_order(episode_id):
    text = str(episode_id)
    return (0, int(text)) if text.isdigit() else (1, text)


def _config_path():
    return ROOT / "config" / "vln_r2r.yaml"
