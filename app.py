from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path

import streamlit as st
from PIL import Image
from ultralytics import YOLO


st.set_page_config(page_title="Unauthorized Drone Detection", layout="wide")


def find_default_model() -> Path:
    review_models = sorted(
        p
        for p in Path("runs").rglob("weights/best.pt")
        if any(part.startswith("review_ready") for part in p.parts)
    )
    if review_models:
        return review_models[-1]
    review_models = sorted(Path("runs").rglob("drone_bird_hard_negatives/weights/best.pt"))
    if review_models:
        return review_models[-1]
    fallback = Path("runs/detect/train3/weights/best.pt")
    if fallback.exists():
        return fallback
    return Path("yolov8n.pt")


@st.cache_resource
def load_model(model_path: str) -> YOLO:
    return YOLO(model_path)


def summarize_results(results):
    counts: Counter[str] = Counter()
    top_confidences: dict[str, float] = {}
    frame_drone_confidences: list[float] = []

    for result in results:
        frame_best_drone = 0.0
        if result.boxes is None:
            frame_drone_confidences.append(frame_best_drone)
            continue
        for cls_id, conf in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
            class_name = result.names[int(cls_id)]
            confidence = float(conf)
            counts[class_name] += 1
            top_confidences[class_name] = max(top_confidences.get(class_name, 0.0), confidence)
            if class_name == "drone":
                frame_best_drone = max(frame_best_drone, confidence)
        frame_drone_confidences.append(frame_best_drone)

    return counts, top_confidences, frame_drone_confidences


def max_consecutive_hits(values: list[float], threshold: float) -> int:
    best = 0
    current = 0
    for value in values:
        if value >= threshold:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def render_image_result(model: YOLO, uploaded_file, conf: float, alert_conf: float) -> None:
    with st.spinner("Running image inference..."):
        image = Image.open(uploaded_file).convert("RGB")
        results = model.predict(image, conf=conf, verbose=False)
        counts, top_confidences, frame_drone_confidences = summarize_results(results)
        plotted = results[0].plot()

    st.image(plotted, caption="Annotated prediction", use_container_width=True)
    show_alerts(
        counts=counts,
        top_confidences=top_confidences,
        frame_drone_confidences=frame_drone_confidences,
        alert_conf=alert_conf,
        consecutive_frames=1,
        is_video=False,
    )


def render_video_result(
    model: YOLO,
    uploaded_file,
    conf: float,
    alert_conf: float,
    consecutive_frames: int,
) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        source_path = Path(tmp_dir) / uploaded_file.name
        source_path.write_bytes(uploaded_file.getvalue())

        with st.spinner("Processing video. This can take a little time for longer clips..."):
            results = model.predict(
                source=str(source_path),
                conf=conf,
                save=True,
                project=tmp_dir,
                name="predict",
                exist_ok=True,
                verbose=False,
            )
        counts, top_confidences, frame_drone_confidences = summarize_results(results)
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
            alert_conf=alert_conf,
            consecutive_frames=consecutive_frames,
            is_video=True,
        )


def show_alerts(
    counts: Counter[str],
    top_confidences: dict[str, float],
    frame_drone_confidences: list[float],
    alert_conf: float,
    consecutive_frames: int,
    is_video: bool,
) -> None:
    drone_count = counts.get("drone", 0)
    bird_count = counts.get("bird", 0)
    max_drone_conf = top_confidences.get("drone", 0.0)
    max_bird_conf = top_confidences.get("bird", 0.0)
    streak = max_consecutive_hits(frame_drone_confidences, alert_conf)

    if is_video:
        alert_triggered = streak >= consecutive_frames
        alert_reason = (
            f"Drone confidence stayed above {alert_conf:.2f} for {streak} consecutive frame(s). "
            f"Alert rule requires {consecutive_frames}."
        )
    else:
        alert_triggered = max_drone_conf >= alert_conf
        alert_reason = f"Highest drone confidence is {max_drone_conf:.2f}. Alert rule requires {alert_conf:.2f}."

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Drone detections", drone_count)
    col2.metric("Bird detections", bird_count)
    col3.metric("Other detections", sum(v for k, v in counts.items() if k not in {"drone", "bird"}))
    col4.metric("Top drone confidence", f"{max_drone_conf:.2f}")

    if alert_triggered:
        st.error("Unauthorized drone alert triggered.")
    else:
        if drone_count:
            st.warning("Drone-like object detected, but it did not cross the alert rule.")
        else:
            st.success("No drone alert triggered in this file.")

    if bird_count:
        st.info(
            f"Bird detections are shown for context. Top bird confidence: {max_bird_conf:.2f}."
        )

    st.caption(alert_reason)


def main() -> None:
    default_model = find_default_model()

    st.title("Unauthorized Drone Detection Review Demo")
    st.write(
        "This demo is tuned for the project review: the detector learns `drone` and `bird`, while airplane images are used as hard negatives so the system avoids false drone alerts."
    )

    with st.sidebar:
        st.header("Review Controls")
        model_path = st.text_input("Model path", value=str(default_model))
        conf = st.slider("Confidence threshold", min_value=0.10, max_value=0.90, value=0.35, step=0.05)
        alert_conf = st.slider("Alert confidence", min_value=0.20, max_value=0.95, value=0.45, step=0.05)
        consecutive_frames = st.slider("Video alert frames", min_value=1, max_value=10, value=3, step=1)
        st.caption(
            "Recommended review settings: confidence 0.35, alert confidence 0.45, and 3 consecutive video frames."
        )

    model = load_model(model_path)
    uploaded_file = st.file_uploader("Upload an image or video", type=["jpg", "jpeg", "png", "mp4", "mov"])

    if uploaded_file is None:
        st.info("Upload a sample image or video to run the review demo.")
        return

    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png"}:
        render_image_result(model, uploaded_file, conf, alert_conf)
    else:
        render_video_result(model, uploaded_file, conf, alert_conf, consecutive_frames)


if __name__ == "__main__":
    main()
