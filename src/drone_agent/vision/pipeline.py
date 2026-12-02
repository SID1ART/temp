"""The real-video pipeline: clip in, frames out.

This module is the glue between the pieces that already exist:

``FrameSampler`` -> ``Detector`` -> ``Captioner`` -> ``FrameRecord``

and then into the ordinary ``ingest_frames`` path, so a clip lands in the
same schema, is evaluated by the same rules, is indexed by the same search
and is answered by the same agent as a simulated patrol. The only thing
that differs is the database: a clip uses ``paths.video_db`` so the two
sources never fight over frame ids.

Everything the pipeline needs is injectable. The tests pass a fake detector
and a fake captioner and never load a model, which is what keeps the suite
offline.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..config import AppConfig
from ..db import connect, detect_vector_backend, init_db
from ..embeddings import build_embedder, describe, index_pending
from ..ingest import IngestReport, ingest_frames
from ..models import Detection, FrameRecord
from .annotate import AnnotatedWriter
from .captioner import (
    Caption,
    Captioner,
    CaptionerStats,
    CaptionPlan,
    caption_attributes,
    configure_torch_threads,
)
from .detector import (
    Detector,
    DetectorStats,
    FrameDetections,
    configure_ultralytics_threads,
)
from .sampler import FrameSampler, SampledFrame
from .telemetry import SyntheticTelemetry

logger = logging.getLogger(__name__)

__all__ = [
    "PipelineResult",
    "PipelineStats",
    "VideoRunResult",
    "process_video",
    "run_video_pipeline",
]

#: The caption model name used for the deterministic fallback. A frame whose
#: caption came from the template has no saved image and no VLM attribution.
TEMPLATE_MODEL = "template"


@dataclass
class PipelineStats:
    """The §18.3 gating counters and the resource readings of one run."""

    frames_read: int = 0
    frames_tracked: int = 0
    frames_motion: int = 0
    frames_no_motion: int = 0
    frames_captioned: int = 0
    frames_vlm: int = 0
    frames_template: int = 0
    frames_cached: int = 0
    frames_saved: int = 0
    detections: int = 0
    tracks: int = 0
    events: int = 0
    elapsed_s: float = 0.0
    torch_threads: int = 0
    annotated: bool = False
    annotated_frames: int = 0

    def summary(self) -> str:
        """One-line breakdown for logs and the CLI."""
        return (
            f"read={self.frames_read} tracked={self.frames_tracked} "
            f"motion={self.frames_motion} skipped={self.frames_no_motion} "
            f"vlm={self.frames_vlm} template={self.frames_template} "
            f"cached={self.frames_cached} saved={self.frames_saved}"
        )


@dataclass
class PipelineResult:
    """Everything one pipeline run produced."""

    frames: list[FrameRecord] = field(default_factory=list)
    annotated_video: Path | None = None
    stats: PipelineStats = field(default_factory=PipelineStats)
    caption_plan: CaptionPlan | None = None
    caption_stats: CaptionerStats | None = None
    detector_stats: DetectorStats | None = None


@dataclass
class VideoRunResult:
    """The result of a full clip run: the pipeline plus the database write."""

    pipeline: PipelineResult = field(default_factory=PipelineResult)
    db_path: Path | None = None
    ingest_report: IngestReport | None = None
    vectors_indexed: int = 0
    embedder_description: str = ""
    vector_error: str = ""


class _ZoneLookup:
    """Decide which zone a frame belongs to.

    Priority: the zone of the biggest object (the action is there), then the
    zone whose polygon contains the frame centre, then the configured
    fallback zone.
    """

    def __init__(self, cfg: AppConfig, fallback: str) -> None:
        self._cfg = cfg
        self._fallback = fallback
        self._polygons: dict[str, np.ndarray] = {}

    def _ensure(self, size: tuple[int, int]) -> None:
        if self._polygons:
            return
        width, height = size
        for name, polygon in self._cfg.vision.zones.items():
            self._polygons[name] = np.array(
                [[x * width, y * height] for x, y in polygon], dtype=np.float32
            ).reshape(-1, 1, 2)

    def zone_for(
        self, detections: FrameDetections | None, image: np.ndarray
    ) -> str:
        """Return the zone label for one frame."""
        if detections is not None:
            for obj in detections.objects:
                if obj.zones:
                    return obj.zones[0]
        height, width = image.shape[:2]
        self._ensure((width, height))
        for name, polygon in self._polygons.items():
            if cv2.pointPolygonTest(polygon, (width / 2.0, height / 2.0), False) >= 0:
                return name
        return self._fallback


def _apply_thread_budget(cfg: AppConfig) -> int:
    """Return the effective torch thread count for this run.

    The budget is configured **once**, before the detector and the captioner
    are built: ``torch.set_num_threads`` is documented as unsafe once
    parallel work has started, and calling it between the detection and the
    caption made a caption take half an hour instead of 23 seconds.
    :func:`configure_ultralytics_threads` also aligns Ultralytics' own
    ``NUM_THREADS`` constant, so the detector does not shrink the budget
    behind our back.
    """
    return configure_torch_threads(cfg.vision.captioner.torch_threads)


def _objects_by_size(detections: FrameDetections) -> tuple:
    """Objects of a frame, biggest first. Used to pick the primary object."""
    return sorted(
        detections.objects,
        key=lambda obj: max(0.0, obj.xyxy[2] - obj.xyxy[0])
        * max(0.0, obj.xyxy[3] - obj.xyxy[1]),
        reverse=True,
    )


def _save_frame(
    image: np.ndarray, frames_dir: Path, frame_index: int
) -> Path:
    """Write one frame as a JPEG and return its path."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    target = frames_dir / f"frame_{frame_index:06d}.jpg"
    cv2.imwrite(str(target), image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return target


def _relative_to_data(path: Path, data_dir: Path) -> str:
    """Express ``path`` relative to the data directory, portably."""
    try:
        return path.resolve().relative_to(data_dir.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def run_video_pipeline(
    cfg: AppConfig,
    video: str | Path | None = None,
    *,
    detector: Detector | None = None,
    captioner: Captioner | None = None,
    on_frame: Callable[[int, FrameDetections, Caption], None] | None = None,
    save_frames: bool | None = None,
    annotate: bool = True,
) -> PipelineResult:
    """Run a clip through the pipeline and return the frames it produced.

    Parameters:
        cfg: the resolved application config.
        video: the clip to process. Defaults to ``cfg.vision.video``.
        detector: optional detector. Tests inject a fake; production leaves
            it ``None`` so the configured YOLO model is loaded.
        captioner: optional captioner. Tests inject a fake; production leaves
            it ``None`` so the configured backend is built.
        on_frame: optional callback called as ``(frame_index, detections,
            caption)`` after each frame. Used by the CLI for a progress bar.
        save_frames: whether to save the captioned frames as JPEG files.
            Defaults to ``cfg.vision.output.save_frames``.
        annotate: whether to write the annotated video.

    Returns:
        A :class:`PipelineResult` with the frame records, the statistics and
        the path of the annotated video when one was written.

    Raises:
        FileNotFoundError: the clip does not exist.
        ValueError: OpenCV cannot open the clip.
    """
    video_path = Path(video) if video is not None else cfg.vision.video
    if not video_path.is_file():
        raise FileNotFoundError(f"video not found: {video_path}")

    stats = PipelineStats()
    stats.torch_threads = configure_ultralytics_threads(
        cfg.vision.captioner.torch_threads
    )
    stats.torch_threads = _apply_thread_budget(cfg)

    owns_detector = detector is None
    owns_captioner = captioner is None
    if detector is None:
        detector = Detector(cfg)
    try:
        if captioner is None:
            captioner = Captioner(cfg, video_path=video_path)
    except Exception:
        if owns_detector:
            detector.close()
        raise

    result = PipelineResult(stats=stats)
    result.caption_stats = captioner.stats
    result.detector_stats = detector.stats

    started = time.perf_counter()
    writer: AnnotatedWriter | None = None
    try:
        with FrameSampler(video_path, cfg) as sampler:
            duration_s = sampler.stats.duration_s
            upper_bound = int(duration_s * cfg.vision.tracking_fps) + 1
            plan = captioner.plan(upper_bound)
            result.caption_plan = plan

            telemetry = SyntheticTelemetry(cfg.vision.telemetry, duration_s)
            zones = _ZoneLookup(cfg, cfg.vision.telemetry.fallback_zone)
            should_save = (
                cfg.vision.output.save_frames if save_frames is None else save_frames
            )
            frames_dir = cfg.vision.output.frames_dir

            for frame in sampler:
                detections = detector.process(frame)
                zone = zones.zone_for(detections, frame.image)
                caption = captioner.caption(frame, detections, zone=zone)

                real_caption = caption.vlm_model != TEMPLATE_MODEL
                if real_caption:
                    stats.frames_vlm += 1
                else:
                    stats.frames_template += 1
                if caption.cached:
                    stats.frames_cached += 1
                if frame.motion:
                    stats.frames_motion += 1
                else:
                    stats.frames_no_motion += 1
                stats.frames_captioned += 1
                stats.detections += len(detections.objects)
                stats.tracks = max(stats.tracks, detector.stats.tracks)
                stats.events += len(detections.events)

                image_path: str | None = None
                if should_save and real_caption:
                    saved = _save_frame(frame.image, frames_dir, frame.index)
                    image_path = _relative_to_data(saved, cfg.paths.data_dir)
                    stats.frames_saved += 1

                point = telemetry.at(frame.timestamp_s)
                record = FrameRecord(
                    frame_id=frame.index,
                    timestamp=point.timestamp,
                    zone=zone,
                    lat=point.lat,
                    lon=point.lon,
                    altitude_m=point.altitude_m,
                    battery_pct=point.battery_pct,
                    caption=caption.text,
                    source="video",
                    vlm_model=caption.vlm_model,
                    image_path=image_path,
                    detections=_detections_for(detections, caption, cfg),
                )
                result.frames.append(record)

                if annotate and writer is None:
                    writer = _open_writer(cfg, frame, sampler)
                if writer is not None:
                    writer.write(
                        frame.image,
                        detections,
                        caption=caption.text if real_caption else None,
                        timestamp=point.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                        frame_index=frame.index,
                    )

                if on_frame is not None:
                    on_frame(frame.index, detections, caption)

            stats.frames_read = sampler.stats.frames_read
            stats.frames_tracked = sampler.stats.frames_tracked
    finally:
        if writer is not None:
            stats.annotated = writer.ok
            stats.annotated_frames = writer.frames_written
            result.annotated_video = writer.path
            writer.close()
        if owns_detector:
            detector.close()
        if owns_captioner:
            try:
                captioner.close()
            except Exception:  # pragma: no cover - best-effort cleanup
                logger.debug("captioner close failed", exc_info=True)

    stats.elapsed_s = time.perf_counter() - started
    logger.info("pipeline finished: %s in %.1fs", stats.summary(), stats.elapsed_s)
    return result


def _open_writer(
    cfg: AppConfig, frame: SampledFrame, sampler: FrameSampler
) -> AnnotatedWriter | None:
    """Open the annotated-video writer for the clip's frame size."""
    height, width = frame.image.shape[:2]
    fps = sampler.source_fps / sampler.stride
    return AnnotatedWriter(
        cfg.vision.output.annotated_video, (width, height), fps, cfg
    )


def _detections_for(
    detections: FrameDetections, caption: Caption, cfg: AppConfig
) -> list[Detection]:
    """Convert tracked objects into the project's detection records.

    The pixel-derived colour always wins. Make and type are parsed from the
    caption and attached only to the primary object, and only when that
    object is a vehicle.
    """
    parsed = caption_attributes(
        detections.objects, caption, cfg.vision.captioner.vehicle_labels
    )
    records: list[Detection] = []
    for obj in _objects_by_size(detections):
        records.append(obj.to_detection(parsed.get(obj.track_id, {})))
    return records


def process_video(
    cfg: AppConfig,
    video: str | Path | None = None,
    *,
    ingest: bool = True,
    annotate: bool = True,
    template: bool = False,
    on_frame: Callable[[int, FrameDetections, Caption], None] | None = None,
    save_frames: bool | None = None,
    detector: Detector | None = None,
    captioner: Captioner | None = None,
) -> VideoRunResult:
    """Run a clip through the pipeline and write it to the video database.

    A clip never touches ``paths.db``: it goes into ``paths.video_db``, so a
    simulated patrol and a clip can live side by side without fighting over
    frame ids.

    Parameters:
        cfg: the resolved application config.
        video: the clip to process. Defaults to ``cfg.vision.video``.
        ingest: write the frames to the video database and index them.
        annotate: write the annotated video.
        template: force the deterministic template captions, which needs no
            model and no download. Useful for a fast rehearsal.
        on_frame: optional per-frame callback.
        save_frames: whether to save the captioned frames as JPEG files.
        detector: optional detector. Tests inject a fake.
        captioner: optional captioner. Tests inject a fake.

    Returns:
        A :class:`VideoRunResult`.
    """
    if template:
        captioner_cfg = cfg.vision.captioner.model_copy(update={"backend": "template"})
        cfg = cfg.model_copy(
            update={"vision": cfg.vision.model_copy(update={"captioner": captioner_cfg})}
        )

    run = VideoRunResult()
    run.pipeline = run_video_pipeline(
        cfg,
        video,
        on_frame=on_frame,
        annotate=annotate,
        save_frames=save_frames,
        detector=detector,
        captioner=captioner,
    )
    run.db_path = cfg.paths.video_db

    if not ingest or not run.pipeline.frames:
        return run

    conn = connect(cfg.paths.video_db)
    try:
        init_db(conn)
        run.ingest_report = ingest_frames(run.pipeline.frames, conn, cfg)
        try:
            embedder = build_embedder(cfg)
            backend = detect_vector_backend(conn, cfg.vector.backend)
            run.vectors_indexed = index_pending(conn, cfg, embedder, backend)
            run.embedder_description = describe(cfg, embedder, backend)
        except (ImportError, RuntimeError) as exc:
            # The vector stack is an optional extra; the run still succeeded.
            run.vector_error = str(exc)
            logger.warning("vector indexing skipped: %s", exc)
    finally:
        conn.close()
    return run
