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

    
def run_object_detection(ml_manager: MLManager,
                         video_path: str,
                         output_path: str,
                         court_calibration_json: dict) -> None:
    """
    Run object detection on video with ball tracking, action detection, and player detection.
    
    This function:
    - Loads the ML Manager
    - Detects and tracks ball with 8-frame trailing path
    - Detects actions (no tracking needed for actions)
    - Detects players and visualizes them with triangles
    - Visualizes ball with yellow circles, actions with class-specific colored boxes, and players with green triangles
    - Saves the output video
    
    Args:
        court_calibration_json:
        ml_manager: The MLManager instance.
        video_path: Path to input video file.
        output_path: Path to save output video with visualizations
    """
    print("Initializing ML Manager...")

    ml_manager.check_models()

    print("Opening video...")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    # Get video properties
    width, height, fps, _, total_frames = [int(cap.get(prop)) for prop in range(3, 8)]
    print(f"Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")

    # setup output folder
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Initialize supervision annotators
    ball_annotator = sv.LabelAnnotator(color=sv.Color.YELLOW, text_thickness=1, text_scale=0.5)
    label_annotator = sv.LabelAnnotator(text_thickness=1, text_scale=0.5)
    # Players annotators
    triangle_annotator = sv.TriangleAnnotator(color=sv.Color.GREEN)
    # ellipse_annotator = sv.EllipseAnnotator(color=sv.Color.GREEN)

    # Define colors for different action classes (class_id -> color)
    COLORS = {
        "ball": sv.Color.RED,
        "block": sv.Color.BLUE,
        "receive": sv.Color.from_hex('#800080'),
        "set": sv.Color.from_hex("#FFA500"),
        "spike": sv.Color.from_hex("#FFC0CB")
    }

    # Tracking state
    tracker = sv.ByteTrack()
    ball_trajectory = []
    static_spots = scan_static_ball_spots(ml_manager, video_path)
    print(f"Static false-ball spots: {static_spots}")
    ball_filter = BallFilter(static_spots=static_spots)
    court_poly = court_polygon(court_calibration_json["court_corners"])

    track_seen = {}      # tracker_id -> frames seen
    track_inside = {}    # tracker_id -> frames with feet strictly inside the court
    GRACE_FRAMES = 150   # new tracks are shown this long before being judged
    MIN_INSIDE = 10      # frames a track must spend inside the court to stay,

    print(court_calibration_json["court_corners"])
    frame_count = 0
    print("Processing video frames...")

    with Progress() as progress:
        task = progress.add_task(
            "[green]Processing video...",
            total=total_frames
        )

        while frame_count < total_frames:
            ret, frame = cap.read()
            progress.update(task, advance=1)

            if not ret:
                progress.update(task, advance=30)
                break

            frame_count += 1

            actions, ball, players = ml_manager.detect_all(
            frame,
            conf_threshold=0.25,
            iou_threshold=0.45

            )
            
            # Detect all objects (actions, ball, players) using detect_all
            if ball and not ball_filter.accept(ball.bbox.center, frame_count):
                ball = None
            if ball_filter.lost_frames(frame_count) > 10:
                ball_trajectory.clear()
                

            # Annotate frame
            annotated_frame = frame.copy()

            # Process ball detections
            if ball:
                ball_detections_sv = ball.to_supervision()
                annotated_frame = ball_annotator.annotate(
                    scene=annotated_frame,
                    detections=ball_detections_sv,
                    labels=["ball"]
                )
                # Update ball trajectory for tracking
                ball_trajectory.append(ball.bbox.center)

            # Process action detections
            action_detections_sv = det2supervision(detections=actions)

            # Process player detections
            player_detections_sv = det2supervision(detections=players, tracking_instance=tracker)

            if len(player_detections_sv) > 0 and len(court_poly) >= 3:
                near = players_inside_court(player_detections_sv.xyxy, court_poly, margin=60)
                inside = players_inside_court(player_detections_sv.xyxy, court_poly, margin=0)
                keep = np.zeros(len(player_detections_sv), dtype=bool)
                for i, tid in enumerate(player_detections_sv.tracker_id):
                    tid = int(tid)
                    track_seen[tid] = track_seen.get(tid, 0) + 1
                    track_inside[tid] = track_inside.get(tid, 0) + int(inside[i])
                    confirmed = track_inside[tid] >= MIN_INSIDE
                    in_grace = track_seen[tid] <= GRACE_FRAMES
                    keep[i] = near[i] and (confirmed or in_grace)
                player_detections_sv = player_detections_sv[keep]

            if len(player_detections_sv) > 0 and player_detections_sv.confidence is not None:
                player_detections_sv = player_detections_sv[player_detections_sv.confidence >= 0.6]

            if ball_trajectory:
                draw_trajectory(annotated_frame, ball_trajectory, 12)


            # Draw action detections with class-specific colors
            if len(action_detections_sv) > 0:
                # Group detections by class_id for color-specific annotation
                for class_id in np.unique(action_detections_sv.class_id):
                    # Filter detections for this class
                    class_mask = action_detections_sv.class_id == class_id
                    class_detections: sv.Detections = action_detections_sv[class_mask]

                    # Get color for this class, default to RED if not found
                    action = ml_manager.action_detector.yolo_module.id2class(class_id)
                    color = COLORS.get(action, sv.Color.WHITE)

                    # Create annotator for this specific color
                    class_box_annotator = sv.BoxAnnotator(thickness=2, color=color)

                    # Annotate with class-specific color
                    annotated_frame = class_box_annotator.annotate(
                        scene=annotated_frame,
                        detections=class_detections
                    )

                    # Get labels for this class
                    class_labels = [
                        ml_manager.action_detector.action_id2name(det)
                        for det in class_detections.class_id
                    ]
                    # class_labels = [action_labels[i] for i, mask in enumerate(class_mask) if mask]
                    annotated_frame = label_annotator.annotate(
                        scene=annotated_frame,
                        detections=class_detections,
                        labels=class_labels
                    )

            # Draw player detections with triangles (green)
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

            # Write frame to output video
            out.write(annotated_frame)

        # Cleanup
        cap.release()
        out.release()

        print(f"Object detection completed (ball, actions, players). Output saved to: {output_path}")


def run_video_classification(ml_manager: MLManager, video_path: str, output_path: str) -> None:
    """
    Classify game state every 30 frames and write an annotated video.
    Every frame is written; the latest prediction is shown until the next one.
    """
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


    print("Running object detection demo...")
    run_object_detection(ml_manager, video_path, output_detection, result_json)

    # print("\nRunning video classification demo...")
    # run_video_classification(ml_manager, video_path, output_classification)

    print("\nDemo completed successfully!")
    print(f"Object detection output: {output_detection}")
    # print(f"Video classification output: {output_classification}")


if __name__ == "__main__":
    main()
