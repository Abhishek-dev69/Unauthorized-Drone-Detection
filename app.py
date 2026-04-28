from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw
from ultralytics import YOLO


st.set_page_config(page_title="Unauthorized Drone Detection", layout="wide")

DISPLAY_CLASSES = {"drone", "bird", "airplane"}
CLASS_COLORS = {
    "drone": "#ff5a5f",
    "bird": "#22c55e",
    "airplane": "#38bdf8",
}
FULL_REVIEW_CLASSES = {"drone", "bird", "airplane"}


def find_default_model() -> Path:
    review_models = sorted(
        p
        for p in Path("runs").rglob("weights/best.pt")
        if any(part.startswith("review_ready") for part in p.parts)
    )
    if review_models:
        return review_models[-1]
    fallback = Path("runs/detect/train3/weights/best.pt")
    if fallback.exists():
        return fallback
    return Path("yolov8n.pt")


def find_context_model() -> Path:
    fallback = Path("yolov8n.pt")
    if fallback.exists():
        return fallback
    return find_default_model()


@st.cache_resource
def load_model(model_path: str) -> YOLO:
    return YOLO(model_path)


def model_class_names(model: YOLO) -> set[str]:
    return {str(name) for name in model.names.values()}


def supports_single_model_mode(model: YOLO) -> bool:
    return FULL_REVIEW_CLASSES.issubset(model_class_names(model))


def extract_frame_detections(result, allowed_classes: set[str]) -> list[dict[str, object]]:
    frame_detections: list[dict[str, object]] = []
    if result.boxes is None:
        return frame_detections

    for box, cls_id, conf in zip(
        result.boxes.xyxy.tolist(),
        result.boxes.cls.tolist(),
        result.boxes.conf.tolist(),
    ):
        class_name = result.names[int(cls_id)]
        if class_name not in allowed_classes:
            continue
        frame_detections.append(
            {
                "class_name": class_name,
                "confidence": float(conf),
                "bbox": tuple(float(value) for value in box),
            }
        )
    return frame_detections


def box_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def suppress_overlapping_context_detections(
    detections: list[dict[str, object]],
    overlap_threshold: float = 0.55,
) -> list[dict[str, object]]:
    drone_detections = [d for d in detections if d["class_name"] == "drone"]
    if not drone_detections:
        return detections

    filtered: list[dict[str, object]] = []
    for detection in detections:
        if detection["class_name"] == "drone":
            filtered.append(detection)
            continue

        overlaps_drone = any(
            box_iou(detection["bbox"], drone_detection["bbox"]) >= overlap_threshold
            for drone_detection in drone_detections
        )
        if not overlaps_drone:
            filtered.append(detection)

    return filtered


def single_model_frame_detections(results) -> list[list[dict[str, object]]]:
    return [extract_frame_detections(result, FULL_REVIEW_CLASSES) for result in results]


def merge_frame_detections(
    primary_results,
    context_results,
) -> list[list[dict[str, object]]]:
    total_frames = max(len(primary_results), len(context_results))
    merged: list[list[dict[str, object]]] = []
    for idx in range(total_frames):
        primary = []
        context = []
        if idx < len(primary_results):
            primary = extract_frame_detections(primary_results[idx], {"drone"})
        if idx < len(context_results):
            context = extract_frame_detections(context_results[idx], {"bird", "airplane"})
        merged.append(suppress_overlapping_context_detections(primary + context))
    return merged


def estimate_drone_distance_m(
    bbox: tuple[float, float, float, float],
    real_drone_width_m: float,
    focal_length_px: float,
) -> float | None:
    """Estimate object distance using a simple pinhole-camera approximation."""
    if real_drone_width_m <= 0.0 or focal_length_px <= 0.0:
        return None

    x1, _, x2, _ = bbox
    bbox_width_px = max(1.0, x2 - x1)
    return (real_drone_width_m * focal_length_px) / bbox_width_px


def add_distance_estimates(
    frame_detections: list[list[dict[str, object]]],
    real_drone_width_m: float,
    focal_length_px: float,
) -> list[list[dict[str, object]]]:
    for detections in frame_detections:
        for detection in detections:
            if detection["class_name"] != "drone":
                continue
            distance_m = estimate_drone_distance_m(
                detection["bbox"],
                real_drone_width_m,
                focal_length_px,
            )
            if distance_m is not None:
                detection["distance_m"] = distance_m
    return frame_detections


def summarize_detections(frame_detections: list[list[dict[str, object]]]):
    counts: Counter[str] = Counter()
    top_confidences: dict[str, float] = {}
    frame_drone_confidences: list[float] = []
    frame_context_confidences: list[float] = []
    frame_drone_distances: list[float | None] = []

    for detections in frame_detections:
        best_drone = 0.0
        best_context = 0.0
        closest_drone_distance: float | None = None
        for detection in detections:
            class_name = str(detection["class_name"])
            confidence = float(detection["confidence"])
            counts[class_name] += 1
            top_confidences[class_name] = max(top_confidences.get(class_name, 0.0), confidence)
            if class_name == "drone":
                best_drone = max(best_drone, confidence)
                distance_m = detection.get("distance_m")
                if isinstance(distance_m, (int, float)):
                    distance_value = float(distance_m)
                    closest_drone_distance = (
                        distance_value
                        if closest_drone_distance is None
                        else min(closest_drone_distance, distance_value)
                    )
            elif class_name in {"bird", "airplane"}:
                best_context = max(best_context, confidence)
        frame_drone_confidences.append(best_drone)
        frame_context_confidences.append(best_context)
        frame_drone_distances.append(closest_drone_distance)

    return counts, top_confidences, frame_drone_confidences, frame_context_confidences, frame_drone_distances


def draw_detections(image: Image.Image, detections: list[dict[str, object]]) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)

    for detection in detections:
        class_name = str(detection["class_name"])
        confidence = float(detection["confidence"])
        x1, y1, x2, y2 = detection["bbox"]
        color = CLASS_COLORS.get(class_name, "#f8fafc")
        label = f"{class_name} {confidence:.2f}"
        if class_name == "drone" and isinstance(detection.get("distance_m"), (int, float)):
            label += f" | {float(detection['distance_m']):.1f}m"

        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        text_box = draw.textbbox((x1, y1), label)
        label_height = text_box[3] - text_box[1] + 8
        label_width = text_box[2] - text_box[0] + 10
        label_top = max(0, y1 - label_height)
        draw.rectangle((x1, label_top, x1 + label_width, label_top + label_height), fill=color)
        draw.text((x1 + 5, label_top + 4), label, fill="black")

    return annotated


def max_consecutive_alert_hits(
    drone_values: list[float],
    context_values: list[float],
    drone_distances: list[float | None],
    threshold: float,
    suppression_margin: float,
    distance_alert_enabled: bool,
    restricted_distance_m: float,
) -> int:
    best = 0
    current = 0
    for drone_value, context_value, drone_distance in zip(drone_values, context_values, drone_distances):
        confidence_hit = drone_value >= threshold and drone_value > context_value + suppression_margin
        distance_hit = (
            not distance_alert_enabled
            or (drone_distance is not None and drone_distance <= restricted_distance_m)
        )
        if confidence_hit and distance_hit:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def dominant_context(top_confidences: dict[str, float]) -> tuple[str | None, float]:
    options = [(name, top_confidences.get(name, 0.0)) for name in ("bird", "airplane")]
    name, confidence = max(options, key=lambda item: item[1])
    if confidence <= 0.0:
        return None, 0.0
    return name, confidence


def render_image_result(
    drone_model: YOLO,
    context_model: YOLO | None,
    uploaded_file,
    conf: float,
    alert_conf: float,
    suppression_margin: float,
    distance_alert_enabled: bool,
    restricted_distance_m: float,
    real_drone_width_m: float,
    focal_length_px: float,
) -> None:
    with st.spinner("Running image inference..."):
        image = Image.open(uploaded_file).convert("RGB")
        drone_results = drone_model.predict(image, conf=conf, verbose=False)
        if context_model is None:
            merged_detections = single_model_frame_detections(drone_results)
            caption = "Annotated prediction"
        else:
            context_results = context_model.predict(image, conf=conf, verbose=False)
            merged_detections = merge_frame_detections(drone_results, context_results)
            caption = "Hybrid annotated prediction"
        if distance_alert_enabled:
            merged_detections = add_distance_estimates(
                merged_detections,
                real_drone_width_m,
                focal_length_px,
            )
        (
            counts,
            top_confidences,
            frame_drone_confidences,
            frame_context_confidences,
            frame_drone_distances,
        ) = summarize_detections(
            merged_detections
        )
        annotated = draw_detections(image, merged_detections[0] if merged_detections else [])

    st.image(annotated, caption=caption, use_container_width=True)
    show_alerts(
        counts=counts,
        top_confidences=top_confidences,
        frame_drone_confidences=frame_drone_confidences,
        frame_context_confidences=frame_context_confidences,
        frame_drone_distances=frame_drone_distances,
        alert_conf=alert_conf,
        consecutive_frames=1,
        suppression_margin=suppression_margin,
        distance_alert_enabled=distance_alert_enabled,
        restricted_distance_m=restricted_distance_m,
        is_video=False,
    )


def render_video_result(
    drone_model: YOLO,
    context_model: YOLO | None,
    uploaded_file,
    conf: float,
    alert_conf: float,
    consecutive_frames: int,
    suppression_margin: float,
    distance_alert_enabled: bool,
    restricted_distance_m: float,
    real_drone_width_m: float,
    focal_length_px: float,
) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        source_path = Path(tmp_dir) / uploaded_file.name
        source_path.write_bytes(uploaded_file.getvalue())

        with st.spinner("Processing video. This can take a little time for longer clips..."):
            drone_results = drone_model.predict(
                source=str(source_path),
                conf=conf,
                save=True,
                project=tmp_dir,
                name="predict",
                exist_ok=True,
                verbose=False,
            )
            if context_model is None:
                merged_detections = single_model_frame_detections(drone_results)
            else:
                context_results = context_model.predict(
                    source=str(source_path),
                    conf=conf,
                    save=False,
                    verbose=False,
                )
                merged_detections = merge_frame_detections(drone_results, context_results)
        if distance_alert_enabled:
            merged_detections = add_distance_estimates(
                merged_detections,
                real_drone_width_m,
                focal_length_px,
            )
        (
            counts,
            top_confidences,
            frame_drone_confidences,
            frame_context_confidences,
            frame_drone_distances,
        ) = summarize_detections(
            merged_detections
        )

        output_path = Path(tmp_dir) / "predict" / uploaded_file.name
        if not output_path.exists():
            candidates = sorted((Path(tmp_dir) / "predict").glob(f"{source_path.stem}*"))
            if candidates:
                output_path = candidates[0]

        if output_path.exists():
            st.video(str(output_path))
        else:
            st.warning("The processed video file was not found, but the detections were computed.")

        show_alerts(
            counts=counts,
            top_confidences=top_confidences,
            frame_drone_confidences=frame_drone_confidences,
            frame_context_confidences=frame_context_confidences,
            frame_drone_distances=frame_drone_distances,
            alert_conf=alert_conf,
            consecutive_frames=consecutive_frames,
            suppression_margin=suppression_margin,
            distance_alert_enabled=distance_alert_enabled,
            restricted_distance_m=restricted_distance_m,
            is_video=True,
        )


def show_alerts(
    counts: Counter[str],
    top_confidences: dict[str, float],
    frame_drone_confidences: list[float],
    frame_context_confidences: list[float],
    frame_drone_distances: list[float | None],
    alert_conf: float,
    consecutive_frames: int,
    suppression_margin: float,
    distance_alert_enabled: bool,
    restricted_distance_m: float,
    is_video: bool,
) -> None:
    drone_count = counts.get("drone", 0)
    bird_count = counts.get("bird", 0)
    airplane_count = counts.get("airplane", 0)
    max_drone_conf = top_confidences.get("drone", 0.0)
    context_name, max_context_conf = dominant_context(top_confidences)
    closest_drone_distance = min(
        (distance for distance in frame_drone_distances if distance is not None),
        default=None,
    )
    streak = max_consecutive_alert_hits(
        frame_drone_confidences,
        frame_context_confidences,
        frame_drone_distances,
        alert_conf,
        suppression_margin,
        distance_alert_enabled,
        restricted_distance_m,
    )
    confidence_rule_met = max_drone_conf >= alert_conf and max_drone_conf > max_context_conf + suppression_margin
    distance_rule_met = (
        not distance_alert_enabled
        or (closest_drone_distance is not None and closest_drone_distance <= restricted_distance_m)
    )
    distance_text = "--" if closest_drone_distance is None else f"{closest_drone_distance:.1f} m"
    distance_rule_text = ""
    if distance_alert_enabled:
        distance_rule_text = f" Closest estimated drone distance must be within {restricted_distance_m:.1f} m."

    if is_video:
        alert_triggered = streak >= consecutive_frames
        alert_reason = (
            f"Hybrid alert rule needs {consecutive_frames} consecutive frame(s) where drone confidence is at least "
            f"{alert_conf:.2f} and at least {suppression_margin:.2f} above bird/airplane evidence. "
            f"Current best streak: {streak}.{distance_rule_text}"
        )
    else:
        alert_triggered = confidence_rule_met and distance_rule_met
        alert_reason = (
            f"Highest drone confidence is {max_drone_conf:.2f}. Strongest bird/airplane evidence is "
            f"{max_context_conf:.2f}. Alert needs a margin of {suppression_margin:.2f}.{distance_rule_text}"
        )

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Drone detections", drone_count)
    col2.metric("Bird detections", bird_count)
    col3.metric("Airplane detections", airplane_count)
    col4.metric("Top drone confidence", f"{max_drone_conf:.2f}")
    col5.metric("Top non-drone confidence", f"{max_context_conf:.2f}")
    col6.metric("Closest drone distance", distance_text)

    if alert_triggered:
        if distance_alert_enabled:
            st.error("Unauthorized drone alert triggered: drone is inside the restricted distance.")
        else:
            st.error("Unauthorized drone alert triggered.")
    else:
        if distance_alert_enabled and confidence_rule_met and not distance_rule_met:
            st.warning("Drone detected, but it is estimated to be outside the restricted distance.")
        elif max_drone_conf >= alert_conf and context_name is not None:
            st.warning(
                f"Drone-like evidence was suppressed because `{context_name}` evidence was stronger or too close."
            )
        elif drone_count:
            st.warning("Drone-like object detected, but it did not cross the alert rule.")
        else:
            st.success("No drone alert triggered in this file.")

    context_notes = []
    if bird_count:
        context_notes.append(f"bird top confidence {top_confidences.get('bird', 0.0):.2f}")
    if airplane_count:
        context_notes.append(f"airplane top confidence {top_confidences.get('airplane', 0.0):.2f}")
    if context_notes:
        st.info("Context detections: " + ", ".join(context_notes) + ".")

    st.caption(alert_reason)
    if distance_alert_enabled:
        st.caption(
            "Distance is an approximate frontend estimate using: distance = "
            "(camera focal length in pixels x real drone width in meters) / bounding-box width in pixels."
        )


def main() -> None:
    default_drone_model = find_default_model()
    default_context_model = find_context_model()

    with st.sidebar:
        st.header("Review Controls")
        drone_model_path = st.text_input("Drone model path", value=str(default_drone_model))
        context_model_path = st.text_input("Bird/Airplane model path", value=str(default_context_model))
        conf = st.slider("Confidence threshold", min_value=0.10, max_value=0.90, value=0.35, step=0.05)
        alert_conf = st.slider("Alert confidence", min_value=0.20, max_value=0.95, value=0.45, step=0.05)
        suppression_margin = st.slider(
            "Bird/Airplane suppression margin",
            min_value=0.00,
            max_value=0.30,
            value=0.05,
            step=0.01,
        )
        consecutive_frames = st.slider("Video alert frames", min_value=1, max_value=10, value=3, step=1)
        st.divider()
        st.subheader("Distance Alert")
        distance_alert_enabled = st.checkbox("Use distance-based alert", value=True)
        restricted_distance_m = st.slider(
            "Restricted distance (m)",
            min_value=5.0,
            max_value=200.0,
            value=50.0,
            step=5.0,
        )
        real_drone_width_m = st.number_input(
            "Drone real width (m)",
            min_value=0.10,
            max_value=3.00,
            value=0.40,
            step=0.05,
            format="%.2f",
        )
        focal_length_px = st.number_input(
            "Camera focal length (px)",
            min_value=100.0,
            max_value=5000.0,
            value=900.0,
            step=50.0,
            format="%.0f",
        )
        st.caption(
            "Recommended review settings: confidence 0.35, alert confidence 0.45, suppression margin 0.05, "
            "3 consecutive video frames, and 50 m restricted distance."
        )

    drone_model = load_model(drone_model_path)
    use_single_model = supports_single_model_mode(drone_model)
    context_model = None if use_single_model else load_model(context_model_path)

    st.title("Unauthorized Drone Detection Review Demo")
    if use_single_model:
        st.write(
            "This demo is using your trained 3-class model directly (`drone`, `bird`, `airplane`), so duplicate "
            "hybrid labels are disabled."
        )
        st.success("Single-model mode is active. Overlapping `airplane` labels from the fallback context model are disabled.")
    else:
        st.write(
            "This demo is using the fallback hybrid pipeline: the review-trained model focuses on `drone`, while a "
            "pretrained YOLO model provides `bird` and `airplane` context."
        )
        st.warning(
            "Hybrid mode can still create duplicate labels in edge cases, but overlapping non-drone boxes are now suppressed."
        )
    uploaded_file = st.file_uploader("Upload an image or video", type=["jpg", "jpeg", "png", "mp4", "mov"])

    if uploaded_file is None:
        st.info("Upload a sample image or video to run the review demo.")
        return

    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png"}:
        render_image_result(
            drone_model,
            context_model,
            uploaded_file,
            conf,
            alert_conf,
            suppression_margin,
            distance_alert_enabled,
            restricted_distance_m,
            real_drone_width_m,
            focal_length_px,
        )
    else:
        render_video_result(
            drone_model,
            context_model,
            uploaded_file,
            conf,
            alert_conf,
            consecutive_frames,
            suppression_margin,
            distance_alert_enabled,
            restricted_distance_m,
            real_drone_width_m,
            focal_length_px,
        )


if __name__ == "__main__":
    main()
