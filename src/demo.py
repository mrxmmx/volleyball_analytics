"""
Demo script for volleyball analytics ML Manager.

This script provides two main functions:
1. run_object_detection: Detects and tracks ball with trailing path, detects actions
2. run_video_classification: Classifies game state every 30 frames and visualizes results
"""
import cv2
import numpy as np
import supervision as sv
from pathlib import Path
from rich.progress import Progress

from ml_manager.ml_manager import MLManager
from ml_manager.utils.tools import det2supervision, draw_trajectory

from vb_gui.calibration.database import CalibrationDB
from vb_gui.calibration.calibration_gui import create_gui
from collections import Counter

def court_polygon(court_corners):

    track_seen = {}      # tracker_id -> frames seen
    track_inside = {}    # tracker_id -> frames with feet strictly inside the court
    GRACE_FRAMES = 150   # new tracks are shown this long before being judged
    MIN_INSIDE = 10      # frames a track must spend inside the court to stay

    """Turn the saved court corners into an OpenCV polygon."""
    pts = []
    for p in court_corners:
        if isinstance(p, dict):
            pts.append([p["x"], p["y"]])
        else:
            pts.append([p[0], p[1]])
    pts = np.array(pts, dtype=np.float32)
    return cv2.convexHull(pts)


def players_inside_court(xyxy, court_poly, margin=60):
    """True for each box whose feet (bottom-center) are inside the court,
    or within `margin` pixels outside it."""
    keep = np.zeros(len(xyxy), dtype=bool)
    for i, (x1, y1, x2, y2) in enumerate(xyxy):
        foot = (float((x1 + x2) / 2), float(y2))
        keep[i] = cv2.pointPolygonTest(court_poly, foot, True) >= -margin
    return keep

def find_static_ball_spots(hits, radius=3, min_hits=6, min_span=100):
    """hits: list of (frame, x, y). Returns [(x, y), ...] where 'balls' keep
    reappearing at (almost) the same pixel over a long stretch of the video."""
    spots = []
    remaining = list(hits)
    while remaining:
        best = None
        for _, ax, ay in remaining:
            members = [h for h in remaining
                       if (h[1] - ax) ** 2 + (h[2] - ay) ** 2 <= radius ** 2]
            if best is None or len(members) > len(best[2]):
                best = (ax, ay, members)
        ax, ay, members = best
        if len(members) < min_hits:
            break
        frames = [m[0] for m in members]
        if max(frames) - min(frames) >= min_span:
            spots.append((ax, ay))
        remaining = [h for h in remaining if h not in members]
    return spots


def scan_static_ball_spots(ml_manager, video_path, step=2, conf=0.25):
    """Pre-pass over the video: collect raw ball detections, return fake spots."""
    cap = cv2.VideoCapture(str(video_path))
    hits, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % step:
            continue
        _, ball, _ = ml_manager.detect_all(frame, conf_threshold=conf, iou_threshold=0.45)
        if ball:
            x, y = ball.bbox.center
            hits.append((idx, float(x), float(y)))
    cap.release()
    return find_static_ball_spots(hits)


class BallFilter:
    """Rejects ball detections on known fake spots or after impossible jumps."""

    def __init__(self, static_spots=(), spot_radius=8, max_jump=200, max_lost=25):
        self.static_spots = list(static_spots)
        self.spot_radius = spot_radius
        self.max_jump = max_jump
        self.max_lost = max_lost
        self.last = None
        self.last_frame = -10**9
        self.last_reason = None

    def lost_frames(self, frame_idx):
        return frame_idx - self.last_frame

    def accept(self, center, frame_idx):
        x, y = float(center[0]), float(center[1])
        self.last_reason = None

        for sx, sy in self.static_spots:
            if (x - sx) ** 2 + (y - sy) ** 2 <= self.spot_radius ** 2:
                self.last_reason = "spot"
                return False

        if self.last is not None:
            gap = frame_idx - self.last_frame
            if gap <= self.max_lost:
                dist = ((x - self.last[0]) ** 2 + (y - self.last[1]) ** 2) ** 0.5
                if dist > self.max_jump * gap:
                    self.last_reason = "jump"
                    return False

        self.last = (x, y)
        self.last_frame = frame_idx
        return True

def merge_track_fragments(frames_data, max_gap=40, base_dist=60, speed=25, max_dist=450):
    """Link a track that ends with a new track that starts shortly after, nearby.
    Returns {track_id: canonical_id}. Fixes ID switches caused by jumps/occlusions."""
    info = {}  # tid -> [first_frame, last_frame, first_box, last_box]
    for f, data in enumerate(frames_data):
        p = data["players"]
        if len(p) == 0 or p.tracker_id is None:
            continue
        for tid, box in zip(p.tracker_id, p.xyxy):
            tid = int(tid)
            if tid not in info:
                info[tid] = [f, f, box.copy(), box.copy()]
            else:
                info[tid][1] = f
                info[tid][3] = box.copy()

    def center(b):
        return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)

    candidates = []
    for b_id, (b_first, _, b_box, _) in info.items():
        for a_id, (_, a_last, _, a_box) in info.items():
            gap = b_first - a_last
            if a_id == b_id or gap < 1 or gap > max_gap:
                continue
            (ax, ay), (bx, by) = center(a_box), center(b_box)
            dist = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
            allowed = min(max_dist, base_dist + speed * gap)
            if dist <= allowed:
                candidates.append((dist / allowed, a_id, b_id))

    candidates.sort()
    parent, next_of, prev_of = {}, {}, {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    for _, a_id, b_id in candidates:
        if a_id in next_of or b_id in prev_of:
            continue
        next_of[a_id] = b_id
        prev_of[b_id] = a_id
        parent[b_id] = find(a_id)

    return {tid: find(tid) for tid in info}
from collections import Counter


def find_staff_spots(frames_data, min_hits, radius=25):
    """Feet positions where someone keeps standing for a long time (referees,
    camera operators). Works on detections, so it does not depend on track ids."""
    feet = []
    for data in frames_data:
        for box in data["players"].xyxy:
            feet.append(((box[0] + box[2]) / 2, box[3]))
    pts = np.array(feet, dtype=np.float32).reshape(-1, 2)

    spots = []
    cell = 2 * radius
    while len(pts) >= min_hits:
        cells = np.floor(pts / cell).astype(int)
        (cx, cy), n = Counter(map(tuple, cells)).most_common(1)[0]
        if n < min_hits / 4:
            break
        in_cell = (cells[:, 0] == cx) & (cells[:, 1] == cy)
        center = pts[in_cell].mean(axis=0)
        for _ in range(3):  # refine the center
            near = ((pts - center) ** 2).sum(axis=1) <= radius ** 2
            if not near.any():
                break
            center = pts[near].mean(axis=0)
        near = ((pts - center) ** 2).sum(axis=1) <= radius ** 2
        if near.sum() < min_hits:
            pts = pts[~in_cell]  # dense cell, but not a real spot
            continue
        spots.append((float(center[0]), float(center[1])))
        pts = pts[~near]
    return spots


def near_any_spot(xyxy, spots, radius=35):
    out = np.zeros(len(xyxy), dtype=bool)
    for i, box in enumerate(xyxy):
        fx, fy = (box[0] + box[2]) / 2, box[3]
        out[i] = any((fx - sx) ** 2 + (fy - sy) ** 2 <= radius ** 2 for sx, sy in spots)
    return out
    
def run_object_detection(ml_manager: MLManager,
                         video_path: str,
                         output_path: str,
                         court_calibration_json: dict) -> None:
    """
    Object detection with ball tracking, action detection and player detection.

    Pass 1 detects and tracks every frame and stores the results.
    Broken player tracks are merged, then tracks that never spend time inside
    the court (referees, staff) are dropped from ALL frames. Pass 2 renders.
    """
    print("Initializing ML Manager...")
    ml_manager.check_models()

    print("Opening video...")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    width, height, fps, _, total_frames = [int(cap.get(prop)) for prop in range(3, 8)]
    fps = fps or 30
    print(f"Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    court_poly = court_polygon(court_calibration_json["court_corners"])
    static_spots = scan_static_ball_spots(ml_manager, video_path)
    print(f"Static false-ball spots: {static_spots}")
    ball_filter = BallFilter(static_spots=static_spots)
    tracker = sv.ByteTrack(frame_rate=fps, lost_track_buffer=60)

    DEBUG_DROPPED = True  # True: draw dropped players with red boxes
    MIN_INSIDE = 3         # frames a (merged) track must spend inside the court
    frames_data = []       # per-frame results (lightweight, no images)

    # ---------------- Pass 1: detect + track ----------------
    print("Pass 1/2: detecting and tracking...")
    with Progress() as progress:
        task = progress.add_task("[green]Detecting...", total=total_frames)
        frame_count = 0

        while frame_count < total_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            progress.update(task, advance=1)

            actions, ball, players = ml_manager.detect_all(
                frame,
                conf_threshold=0.25,
                iou_threshold=0.45
            )

            if ball and not ball_filter.accept(ball.bbox.center, frame_count):
                ball = None
            clear_trajectory = ball_filter.lost_frames(frame_count) > 10

            action_sv = det2supervision(detections=actions)
            player_sv = det2supervision(detections=players, tracking_instance=tracker)

            if 18 <= frame_count <= 32:
                print(f"frame {frame_count}: raw players={len(players)}, tracked={len(player_sv)}")

            if len(player_sv) > 0 and len(court_poly) >= 3:
                inside = players_inside_court(player_sv.xyxy, court_poly, margin=0)
            else:
                inside = np.zeros(len(player_sv), dtype=bool)

            frames_data.append({
                "ball_sv": ball.to_supervision() if ball else None,
                "ball_center": ball.bbox.center if ball else None,
                "clear_trajectory": clear_trajectory,
                "actions": action_sv,
                "players": player_sv,
                "inside": inside,
            })

    cap.release()

    # ---------------- Merge fragments, decide who is a player ----------------
    id_map = merge_track_fragments(frames_data)
        # --- debug: big position jumps inside one track (possible ID switch) ---
    last_seen = {}
    for f, data in enumerate(frames_data):
        p = data["players"]
        if len(p) == 0 or p.tracker_id is None:
            continue
        for tid, box in zip(p.tracker_id, p.xyxy):
            tid = int(tid)
            pos = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            if tid in last_seen:
                pf, pp = last_seen[tid]
                d = ((pos[0] - pp[0]) ** 2 + (pos[1] - pp[1]) ** 2) ** 0.5
                if d > 70 and f - pf <= 3:
                    print(f"JUMP id {tid}: frame {pf + 1}->{f + 1}, {d:.0f}px, "
                          f"{tuple(int(v) for v in pp)} -> {tuple(int(v) for v in pos)}")
            last_seen[tid] = (f, pos)
    print("Merge links (fragment -> kept id):", {k: v for k, v in id_map.items() if k != v})
    merged = len({k for k, v in id_map.items() if k != v})

    print("JUMP check finished")

    track_inside = {}
    for data in frames_data:
        p = data["players"]
        if len(p) == 0 or p.tracker_id is None:
            continue
        for tid, is_inside in zip(p.tracker_id, data["inside"]):
            root = id_map.get(int(tid), int(tid))
            track_inside[root] = track_inside.get(root, 0) + int(is_inside)

    keep_ids = {tid for tid, n in track_inside.items() if n >= MIN_INSIDE}
    staff_spots = find_staff_spots(frames_data, min_hits=max(100, int(0.2 * len(frames_data))))
        # staff stand outside the court; a "spot" inside it is a player standing still
    staff_spots = [s for s in staff_spots
                   if cv2.pointPolygonTest(court_poly, (float(s[0]), float(s[1])), True) < 0]
    print("Staff spots:", [(round(x), round(y)) for x, y in staff_spots])
    print(f"Track fragments merged: {merged}")
    print(f"Player tracks kept: {len(keep_ids)}, dropped: {len(track_inside) - len(keep_ids)}")
    # --- debug: merged track table ---
    spans = {}
    for f, data in enumerate(frames_data):
        p = data["players"]
        if len(p) == 0 or p.tracker_id is None:
            continue
        for tid, box, ins in zip(p.tracker_id, p.xyxy, data["inside"]):
            tid = int(tid)
            pos = (int((box[0] + box[2]) / 2), int(box[3]))
            s = spans.setdefault(tid, {"first": f + 1, "last": f + 1, "n": 0, "inside": 0, "start": pos, "end": pos})
            s["last"] = f + 1
            s["n"] += 1
            s["inside"] += int(ins)
            s["end"] = pos
    groups = {}
    for tid, s in spans.items():
        groups.setdefault(id_map.get(tid, tid), []).append((s["first"], tid, s))
    print("\nroot | kept | inside | fragments: id(first-last, n, feet start->end)")
    for root, frs in sorted(groups.items(), key=lambda kv: min(x[0] for x in kv[1])):
        frs.sort(key=lambda x: x[0])
        total_in = sum(s["inside"] for _, _, s in frs)
        text = "  ".join(f"{tid}({s['first']}-{s['last']}, n={s['n']}, {s['start']}->{s['end']})" for _, tid, s in frs)
        print(f"{root:4d} | {'Y' if total_in >= MIN_INSIDE else 'n'} | {total_in:5d} | {text}")
    # ---------------- Pass 2: render ----------------
    print("Pass 2/2: rendering...")
    cap = cv2.VideoCapture(video_path)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    ball_annotator = sv.LabelAnnotator(color=sv.Color.YELLOW, text_thickness=1, text_scale=0.5)
    label_annotator = sv.LabelAnnotator(text_thickness=1, text_scale=0.5)
    triangle_annotator = sv.TriangleAnnotator(color=sv.Color.GREEN)

    COLORS = {
        "ball": sv.Color.RED,
        "block": sv.Color.BLUE,
        "receive": sv.Color.from_hex('#800080'),
        "set": sv.Color.from_hex("#FFA500"),
        "spike": sv.Color.from_hex("#FFC0CB")
    }

    ball_trajectory = []

    with Progress() as progress:
        task = progress.add_task("[green]Rendering...", total=len(frames_data))

        for data in frames_data:
            ret, frame = cap.read()
            if not ret:
                break
            progress.update(task, advance=1)
            annotated_frame = frame.copy()

            if data["clear_trajectory"]:
                ball_trajectory.clear()

            if data["ball_sv"] is not None:
                annotated_frame = ball_annotator.annotate(
                    scene=annotated_frame,
                    detections=data["ball_sv"],
                    labels=["ball"]
                )
                ball_trajectory.append(data["ball_center"])

            action_detections_sv = data["actions"]
            all_players = data["players"]

            # Relabel with merged ids, then keep only confirmed players
            player_detections_sv = all_players
            if len(all_players) > 0 and all_players.tracker_id is not None:
                new_ids = np.array([id_map.get(int(t), int(t)) for t in all_players.tracker_id])
                mask = np.array([int(t) in keep_ids for t in new_ids], dtype=bool)
                mask &= ~near_any_spot(all_players.xyxy, staff_spots)

                if DEBUG_DROPPED:
                    for box, is_kept in zip(all_players.xyxy, mask):
                        if not is_kept:
                            x1, y1, x2, y2 = map(int, box)
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

                player_detections_sv = all_players[mask]
                player_detections_sv.tracker_id = new_ids[mask]

            if ball_trajectory:
                draw_trajectory(annotated_frame, ball_trajectory, 12)

            if len(action_detections_sv) > 0:
                for class_id in np.unique(action_detections_sv.class_id):
                    class_mask = action_detections_sv.class_id == class_id
                    class_detections: sv.Detections = action_detections_sv[class_mask]

                    action = ml_manager.action_detector.yolo_module.id2class(class_id)
                    color = COLORS.get(action, sv.Color.WHITE)

                    class_box_annotator = sv.BoxAnnotator(thickness=2, color=color)
                    annotated_frame = class_box_annotator.annotate(
                        scene=annotated_frame,
                        detections=class_detections
                    )

                    class_labels = [
                        ml_manager.action_detector.action_id2name(det)
                        for det in class_detections.class_id
                    ]
                    annotated_frame = label_annotator.annotate(
                        scene=annotated_frame,
                        detections=class_detections,
                        labels=class_labels
                    )

            if len(player_detections_sv) > 0:
                annotated_frame = triangle_annotator.annotate(
                    scene=annotated_frame,
                    detections=player_detections_sv
                )
                labels = [
                    f"Player #{tracker_id}"
                    for tracker_id in player_detections_sv.tracker_id
                ]
                annotated_frame = label_annotator.annotate(
                    scene=annotated_frame,
                    detections=player_detections_sv,
                    labels=labels
                )

            out.write(annotated_frame)

    cap.release()
    out.release()

    print(f"Object detection completed (ball, actions, players). Output saved to: {output_path}")


def run_video_classification(ml_manager: MLManager, video_path: str, output_path: str) -> None:
    """
    Classify game state every 30 frames and write an annotated video.
    Every frame is written; the latest prediction is shown until the next one.
    """
    print("ENTER run_object_detection:", video_path, flush=True)
    print("Initializing ML Manager...")

    if not ml_manager.is_model_available('game_state_classification'):
        raise RuntimeError("Game state classification model not available")

    print("Opening video...")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    width, height, fps, _, total_frames = [int(cap.get(prop)) for prop in range(3, 8)]
    fps = fps or 30
    print(f"Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not out.isOpened():
        raise RuntimeError(f"Could not create output video: {output_path}")

    classification_interval = 30
    frame_buffer = []
    current_game_state = "Unknown"
    current_confidence = 0.0
    frame_count = 0

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2

    print("Processing video frames...")
    with Progress() as progress:
        task = progress.add_task("[green]Processing video...", total=total_frames)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            progress.update(task, advance=1)

            # Collect frames; classify when the batch is full, then reset
            frame_buffer.append(frame.copy())
            if len(frame_buffer) == classification_interval:
                result = ml_manager.classify_game_state(frame_buffer)
                current_game_state = result.predicted_class
                current_confidence = result.confidence
                frame_buffer = []

                progress.update(
                    task,
                    description=(
                        f"[green]Frame {frame_count} | "
                        f"State: {current_game_state} | "
                        f"Conf: {current_confidence:.3f}"
                    ),
                )

            # Annotate EVERY frame with the latest prediction
            annotated_frame = frame.copy()

            state_text = f"Game State: {current_game_state}"
            confidence_text = f"Confidence: {current_confidence:.3f}"
            frame_text = f"Frame: {frame_count}"

            text_size = cv2.getTextSize(state_text, font, font_scale, thickness)[0]

            s = str(current_game_state).lower().replace("-", " ").replace("_", " ")
            if s == "play":
                color = (0, 255, 0)
            elif s == "no play":
                color = (0, 0, 255)
            elif s == "service":
                color = (255, 0, 255)
            else:
                color = (255, 255, 255)

            cv2.rectangle(annotated_frame, (10, 10), (text_size[0] + 20, 100), (0, 0, 0), -1)
            cv2.rectangle(annotated_frame, (10, 10), (text_size[0] + 20, 100), color, 3)
            cv2.putText(annotated_frame, state_text, (15, 35), font, font_scale, (255, 255, 255), thickness)
            cv2.putText(annotated_frame, confidence_text, (15, 60), font, font_scale, (255, 255, 255), thickness)
            cv2.putText(annotated_frame, frame_text, (15, 85), font, font_scale, (255, 255, 255), thickness)

            out.write(annotated_frame)

    cap.release()
    out.release()
    if hasattr(ml_manager, "cleanup"):
        ml_manager.cleanup()

    print(f"Video classification completed. Frames written: {frame_count}. Output saved to: {output_path}")


def main():
    # TODO:
    #  Design the software based on this: https://chatgpt.com/share/6a6deeb9-ba74-83eb-8290-3a2afbf184f4
    #  Inference:
    #  1. Add supervision tracker to players.
    #  2. Add Heatmap for each player later.
    #  3. Check if there are better and easier to work with 'trackers'.
    #  4. Add court detection to the pipeline and filter the persons outside court.
    #  5. Add integration of video classification and object detection together and API endpoints in
    #     the inference.
    #  6. Update the GIFs and videos on the readme file with the new demos.
    #  7. After the video classification has created the slice, add it to a job queue and process the
    #     slices with object detection.
    #  8. 2D visualization of the court and the ball bounce points.
    #  Front-end:
    #  1. Page 1: Inference page -> Object detection and Video slicing
    #  2. Page 2: Annotation tool -> Being able to annotate and use the models to help out.
    #  3. Page 3: Set the court corners and the 1/3rd line. In order to omit the court detection lines.
    #  4. Page 4: Analysis page -> Shows the court on 2d (or maybe 3d) and plots ball, players locations on the court.
    """
    Example usage of the demo functions.
    """
    # Example video path (update with your actual video path)
    root_path = Path(__file__).resolve().parent.parent
    db_path = root_path.joinpath("db").joinpath('calibration.db').as_posix()
    ml_manager = MLManager()
    # output_classification = "../output/IRN_vs_FRA_video_classification.mp4"


    # Calibration of the video for court points.
    db = CalibrationDB(db_path=db_path)

    # Select video using the GUI.
    result_json, video_path = create_gui(
        video_path=None,
        db_instance=db,
    )

    output_detection = root_path.joinpath("output").joinpath(video_path.stem + '_object_detection.mp4').as_posix()


    print("Runng object detection demo...")

    
    run_object_detection(ml_manager, video_path, output_detection, result_json)

    # print("\nRunning video classification demo...")
    # run_video_classification(ml_manager, video_path, output_classification)

    print("\nDemo completed successfully!")
    print(f"Object detection output: {output_detection}")
    # print(f"Video classification output: {output_classification}")


if __name__ == "__main__":
    main()
