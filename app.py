"""Streamlit UI for Video Emotion Insights. Presentation only: all logic lives in ``src/``."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from emotion_insights.analyzer import AnalysisConfig, AnalysisResult, EmotionAnalyzer  # noqa: E402
from emotion_insights.emotion_classifier import DEFAULT_MODEL_ID, HFEmotionClassifier  # noqa: E402
from emotion_insights.face_detector import MediaPipeFaceDetector  # noqa: E402
from emotion_insights.insights import (  # noqa: E402
    build_summary,
    detect_change_points,
    detections_csv,
    dominant_emotions,
    overall_distribution,
    summary_json,
)
from emotion_insights.video_io import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, MediaError  # noqa: E402
from emotion_insights.visualize import distribution_figure, timeline_figure  # noqa: E402

SAMPLES_DIR = ROOT / "samples"
UPLOAD_TYPES = sorted(ext.lstrip(".") for ext in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS)

st.set_page_config(page_title="Video Emotion Insights", page_icon="🎞️", layout="wide")


@st.cache_resource(show_spinner="Loading the emotion model (first run downloads ~340 MB)…")
def load_classifier(model_id: str = DEFAULT_MODEL_ID) -> HFEmotionClassifier:
    """Load the Hugging Face model once per server process."""
    return HFEmotionClassifier.from_pretrained(model_id)


def sample_files() -> list[Path]:
    """Demo files shipped in ``samples/``."""
    allowed = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
    return sorted(p for p in SAMPLES_DIR.glob("*") if p.suffix.lower() in allowed)


def sidebar() -> dict[str, Any]:
    """Input source and settings."""
    st.sidebar.header("1. Choose a file")
    source = st.sidebar.radio("Source", ["Sample file", "Upload"], horizontal=True)
    name, data = None, None
    if source == "Sample file":
        samples = sample_files()
        if samples:
            choice = st.sidebar.selectbox("Sample", samples, format_func=lambda p: p.name)
            name, data = choice.name, choice.read_bytes()
        else:
            st.sidebar.warning("No sample files found in samples/.")
    else:
        upload = st.sidebar.file_uploader(
            "Image or short video (≤ 60 s)", type=UPLOAD_TYPES, accept_multiple_files=False
        )
        if upload is not None:
            name, data = upload.name, upload.getvalue()

    st.sidebar.header("2. Settings")
    fps = st.sidebar.slider("Frames analyzed per second", 0.5, 5.0, 2.0, 0.5,
                            help="Higher = finer timeline, slower on CPU.")  # fmt: skip
    confidence = st.sidebar.slider("Face detection confidence", 0.3, 0.9, 0.5, 0.05)
    threshold = st.sidebar.slider(
        "Notable-moment sensitivity (min. change)", 0.2, 0.8, 0.35, 0.05,
        help="How much the emotion distribution must shift.",
    )  # fmt: skip
    smoothing = st.sidebar.slider(
        "Smoothing window (frames)", 1, 5, 1,
        help="Averages over frames to ignore one-frame flicker.",
    )  # fmt: skip
    run = st.sidebar.button("Analyze", type="primary", disabled=data is None, width="stretch")
    return {"name": name, "data": data, "fps": fps, "confidence": confidence,
            "threshold": threshold, "smoothing": smoothing, "run": run}  # fmt: skip


def run_analysis(settings: dict[str, Any]) -> None:
    """Run the pipeline on the selected file and keep the result in the session."""
    try:
        classifier = load_classifier()
    except OSError as error:  # network failure, blocked download, missing cache…
        st.error(
            f"Could not load the emotion model `{DEFAULT_MODEL_ID}` from the Hugging Face Hub. "
            "Check the internet connection (or a pre-downloaded model cache) and try again."
        )
        st.caption(f"Details: {type(error).__name__}: {str(error)[:300]}")
        return
    progress = st.progress(0.0, text="Analyzing frames…")
    config = AnalysisConfig(sample_fps=settings["fps"])
    try:
        with MediaPipeFaceDetector(min_confidence=settings["confidence"]) as detector:
            analyzer = EmotionAnalyzer(detector, classifier, config)
            result = analyzer.analyze_bytes(
                settings["data"], settings["name"],
                progress=lambda p: progress.progress(p, text=f"Analyzing frames… {p:.0%}"),
            )  # fmt: skip
    except MediaError as error:
        progress.empty()
        st.session_state.pop("analysis", None)
        st.error(f"Could not process **{settings['name']}**: {error}")
        return
    progress.empty()
    st.session_state["analysis"] = {
        "result": result,
        "name": settings["name"],
        "fps": settings["fps"],
    }


def show_metrics(result: AnalysisResult) -> None:
    """Headline numbers."""
    cols = st.columns(4)
    cols[0].metric("Faces (tracked)", result.face_count)
    cols[1].metric("Frames analyzed", f"{result.analyzed_frames}")
    cols[2].metric(
        "Duration analyzed", f"{result.duration:.1f} s" if result.media_type == "video" else "—"
    )
    cols[3].metric("Processing time", f"{result.processing_seconds:.1f} s")


def show_media(result: AnalysisResult, name: str) -> None:
    """Annotated image/video with a download button."""
    if result.annotated_bytes is None:
        return
    if result.media_type == "video":
        st.video(result.annotated_bytes)
        file_name = f"{Path(name).stem}_annotated.mp4"
    else:
        st.image(result.annotated_bytes, width="stretch")
        file_name = f"{Path(name).stem}_annotated.png"
    st.download_button("Download annotated " + result.media_type, result.annotated_bytes,
                       file_name=file_name, mime=result.annotated_mime)  # fmt: skip


def show_insights(
    result: AnalysisResult, settings: dict[str, Any], analysis: dict[str, Any]
) -> None:
    """Charts, dominant emotions, notable moments and exports."""
    df = result.detections
    moments = detect_change_points(df, settings["threshold"], settings["smoothing"])

    left, right = st.columns([3, 2])
    with left:
        show_media(result, analysis["name"])
    with right:
        st.plotly_chart(distribution_figure(overall_distribution(df)), width="stretch")
        st.subheader("Dominant emotion per face")
        table = dominant_emotions(df).rename(columns={
            "face_id": "Face", "dominant_emotion": "Dominant", "share": "Share %",
            "detections": "Detections", "first_seen": "First seen (s)",
            "last_seen": "Last seen (s)",
            "mean_confidence": "Avg. confidence",
        })  # fmt: skip
        st.dataframe(table, hide_index=True, width="stretch")

    if result.media_type == "video":
        st.subheader("Emotion timeline")
        face_ids = sorted(int(f) for f in df["face_id"].unique())
        for tab, face_id in zip(st.tabs([f"Face #{f}" for f in face_ids]), face_ids, strict=True):
            with tab:
                st.plotly_chart(timeline_figure(df, face_id), width="stretch")

        st.subheader("Notable moments")
        if not moments:
            st.caption("No sharp emotion changes at the current sensitivity.")
        for row_start in range(0, len(moments), 4):
            cols = st.columns(4)
            for col, moment in zip(cols, moments[row_start : row_start + 4], strict=False):
                with col:
                    thumb = result.thumbnails.get(moment.row_index)
                    if thumb is not None:
                        st.image(thumb, channels="BGR", width=96)
                    st.markdown(
                        f"**{moment.timestamp:.1f} s** · Face #{moment.face_id}  \n"
                        f"{moment.from_emotion} → **{moment.to_emotion}** (Δ {moment.change:.2f})"
                    )

    st.subheader("Export")
    summary = build_summary(result, moments, DEFAULT_MODEL_ID, analysis["fps"])
    stem = Path(analysis["name"]).stem
    c1, c2 = st.columns(2)
    c1.download_button("Per-frame results (CSV)", detections_csv(df), f"{stem}_detections.csv",
                       "text/csv", width="stretch")  # fmt: skip
    c2.download_button("Summary (JSON)", summary_json(summary), f"{stem}_summary.json",
                       "application/json", width="stretch")  # fmt: skip
    with st.expander("Per-frame results table"):
        st.dataframe(df, hide_index=True, width="stretch")


def main() -> None:
    """Page layout."""
    st.title("🎞️ Video Emotion Insights")
    st.markdown(
        "Upload a video or an image: faces are **detected** (MediaPipe), "
        "**tracked** with stable IDs, "
        "their facial **expression is classified** (ViT fine-tuned on FER-2013), and the results "
        "are turned into **insights**."
    )
    st.info(
        "🔒 **Privacy:** files are processed in memory and in a temporary folder that is deleted "
        "right after processing. Nothing is stored or sent to third parties.",
    )
    settings = sidebar()
    if settings["run"]:
        run_analysis(settings)

    analysis = st.session_state.get("analysis")
    if analysis is None:
        st.caption("Choose a sample or upload a file in the sidebar, then press **Analyze**.")
        return
    result: AnalysisResult = analysis["result"]
    st.divider()
    st.subheader(f"Results: {analysis['name']}")
    for warning in result.warnings:
        st.warning(warning)
    show_metrics(result)
    if result.detections.empty:
        show_media(result, analysis["name"])
        return
    show_insights(result, settings, analysis)
    st.caption(
        "Facial expressions are not the same as feelings: the model reads visible expressions only "
        "and can be wrong, especially with poor lighting, side views or under-represented groups."
    )


main()
