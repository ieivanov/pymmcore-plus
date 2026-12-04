from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from ome_writers import (
    AcquisitionSettings,
    Channel,
    Dimension,
    create_stream,
    useq_frame_index,
    useq_to_acquisition_settings,
)
from pydantic import BaseModel

from pymmcore_plus._logger import logger
from pymmcore_plus.core._constants import Keyword
from pymmcore_plus.mda._generator_sequence import GeneratorMDASequence

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    import numpy as np
    from ome_writers import OMEStream
    from ome_writers._useq import AcquisitionSettingsDict
    from useq import MDAEvent, MDASequence

    from pymmcore_plus.mda._runner import DimensionOverride, SinkView
    from pymmcore_plus.metadata.schema import FrameMetaV1, SummaryMetaV1


class SinkProtocol(Protocol):
    def setup(self, sequence: MDASequence, meta: SummaryMetaV1 | None) -> None: ...
    def append(self, img: np.ndarray, event: MDAEvent, meta: FrameMetaV1) -> None: ...
    def skip(self, *, frames: int = 1, event: MDAEvent | None = None) -> None: ...
    def close(self) -> None: ...
    def get_view(self) -> SinkView | None: ...


class OmeWritersSink(SinkProtocol):
    """Our default built-in data sink.

    uses ome-writers to write to OME-Zarr or OME-TIFF, or scratch (tmp/memory).
    """

    def __init__(
        self,
        settings: AcquisitionSettings,
        dimension_overrides: dict[str, DimensionOverride] | None = None,
    ) -> None:
        self._settings = settings
        self._dimension_overrides = dimension_overrides or {}
        self._stream: OMEStream | None = None
        self._summary_meta: SummaryMetaV1 | None = None
        # stream index of a frame, from its event and camera index; set when the
        # sequence maps onto the stream's dimensions (frames are then written by
        # index, in whatever order they arrive)
        self._frame_index: Callable[[Mapping[str, int], int], dict[str, int]] | None = (
            None
        )
        # camera names of each channel's frames, keyed by (group, config); None: no
        # channels
        self._cameras: dict[tuple[str, str] | None, list[str]] = {}

    @classmethod
    def from_output(
        cls,
        output: str | Path | AcquisitionSettings,
        overwrite: bool = False,
        dimension_overrides: dict[str, DimensionOverride] | None = None,
    ) -> OmeWritersSink:
        if isinstance(output, AcquisitionSettings):
            return cls(output, dimension_overrides=dimension_overrides)
        stripped = str(output).rstrip("/").rstrip(":").lower()
        if stripped in ("memory", "scratch"):
            return cls(
                AcquisitionSettings(format="scratch", overwrite=overwrite),  # pyright: ignore
                dimension_overrides=dimension_overrides,
            )
        return cls(
            AcquisitionSettings(root_path=str(output), overwrite=overwrite),
            dimension_overrides=dimension_overrides,
        )

    def setup(self, sequence: MDASequence, meta: SummaryMetaV1 | None) -> None:
        # FIXME?
        # I'm not sure it's possible to abstract this enough to work with
        # arbitrary engines... this is a tight coupling that will probably just
        # exist for a long time
        if not meta:  # pragma: no cover
            raise NotImplementedError(
                "Cannot use output sinks without summary metadaata "
                "from the engine's setup_sequence method."
            )

        # fixme... image infos might not be locked down enough (it's a list...)
        info = meta["image_infos"][0]
        width, height = info["width"], info["height"]
        pixel_size_um = info["pixel_size_um"]

        useq_settings: Mapping
        mapped = False  # whether the sequence's own axes map onto the stream
        if isinstance(sequence, GeneratorMDASequence):
            useq_settings = _unbounded_3d_settings(width, height, pixel_size_um)
        else:
            try:
                useq_settings = useq_to_acquisition_settings(
                    sequence,
                    image_width=width,
                    image_height=height,
                    pixel_size_um=pixel_size_um,
                )
                mapped = True
            except NotImplementedError as e:
                logger.warning(
                    "Could not convert MDASequence to AcquisitionSettings: %s. "
                    "Falling back to generic unbounded 3D settings.",
                    e,
                )
                useq_settings = _unbounded_3d_settings(width, height, pixel_size_um)

        # Apply dimension overrides (chunk_size, shard_size_chunks) to all paths
        if overrides := self._dimension_overrides:
            dims = list(useq_settings["dimensions"])
            for i, dim in enumerate(dims):
                if dim.name in overrides:
                    dims[i] = dim.model_copy(update=overrides[dim.name])
            useq_settings["dimensions"] = dims

        # multi-camera: every event yields one frame per camera channel. OME allows
        # at most 5 non-position axes (t, c, z, y, x), so instead of a separate camera
        # axis the cameras are folded into the channel axis.
        cameras = cameras_per_channel(sequence, meta)
        keys: list[tuple[str, str] | None] = [
            (ch.group, ch.config) for ch in sequence.channels
        ] or [None]
        self._cameras = dict(zip(keys, cameras, strict=True))
        has_channel_axis = _channel_axis(list(useq_settings["dimensions"])) is not None
        if any(len(cams) > 1 for cams in cameras):
            dims = _fold_cameras_into_channels(
                list(useq_settings["dimensions"]), cameras
            )
            useq_settings = {**useq_settings, "dimensions": dims}

        # Write frames by index when the sequence maps onto the stream: they can then
        # arrive in any order (a Multi Camera's camera-innermost frames) and frames
        # that never arrive leave only their own slots empty. Otherwise (unbounded
        # fallback), frames arrive in storage order and are appended in turn.
        self._frame_index = None
        if mapped:
            self._frame_index = _frame_index(sequence, cameras, has_channel_axis)

        new_settings = {
            **self._settings.model_dump(),
            **useq_settings,
            "dtype": info["dtype"],
        }
        self._settings = AcquisitionSettings.model_validate(new_settings)
        self._stream = create_stream(self._settings)
        self._summary_meta = meta
        self._set_summary_metadata()

    def append(self, img: np.ndarray, event: MDAEvent, meta: FrameMetaV1) -> None:
        frame_meta = _frame_meta_to_ome(meta)
        if self._frame_index is not None:
            index = self._frame_index(event.index, event.index.get("cam", 0))
            self._stream.append(img, frame_metadata=frame_meta, index=index)  # type: ignore[union-attr]
        else:
            self._stream.append(img, frame_metadata=frame_meta)  # type: ignore[union-attr]

    def skip(self, *, frames: int = 1, event: MDAEvent | None = None) -> None:
        """Skip `event`'s frames that were not appended, or the next `frames`.

        With an `event` (a single event, or a sequenced one), every frame it would
        have produced -- one per camera of its channel -- that was not appended is
        skipped: all of them for an event that was skipped, the missing ones for an
        event that delivered only some.
        """
        if self._frame_index is None or event is None:
            self._stream.skip(frames=frames)  # type: ignore[union-attr]
            return
        for sub_event in getattr(event, "events", None) or (event,):
            ch = sub_event.channel
            cams = self._cameras.get((ch.group, ch.config) if ch else None, [""])
            for cam in range(len(cams)):
                index = self._frame_index(sub_event.index, cam)
                self._stream.skip(index=index, ignore_written=True)  # type: ignore[union-attr]

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()  # writes frames still held, leaving the gaps empty

    def get_view(self) -> SinkView | None:
        if self._stream is None:
            return None
        return self._stream.view(dynamic_shape=True, strict=False)

    def _set_summary_metadata(self) -> None:
        """Attach acquisition-level summary metadata to the stream.

        Delegates to `OMEStream.set_global_metadata`. Where the payload
        lands on disk is format-defined: parent root group for OME-Zarr,
        canonical metadata file for single-file / master-tiff / companion-file
        OME-TIFF, or every per-position file for OME-TIFF `redundant` mode.
        """
        if self._stream is None or self._summary_meta is None:
            return

        payload = {"summary_metadata": _serialize_summary_meta(self._summary_meta)}
        try:
            self._stream.set_global_metadata("pymmcore_plus", payload)
        except Exception as e:
            logger.warning("Failed to attach summary metadata: %s", e, exc_info=True)


def _unbounded_3d_settings(
    width: int, height: int, pixel_size_um: float | None = None
) -> AcquisitionSettingsDict:
    """Return generic unbounded 3D acquisition settings (t, y, x).

    Used as a fallback when a sequence can't be converted to ome-writers dimensions.
    """
    return {
        "dimensions": [
            Dimension(name="t", count=None, chunk_size=1, type="time"),
            Dimension(
                name="y",
                count=height,
                chunk_size=height,
                scale=pixel_size_um,
                unit="micrometer",
            ),
            Dimension(
                name="x",
                count=width,
                chunk_size=width,
                scale=pixel_size_um,
                unit="micrometer",
            ),
        ],
        "plate": None,
    }


def _channel_name(coord: Any, idx: int) -> str:
    if isinstance(coord, Channel):
        return coord.name
    return str(coord) if coord is not None else f"c{idx}"


def cameras_per_channel(sequence: MDASequence, meta: SummaryMetaV1) -> list[list[str]]:
    """Return the camera names for each channel of the MDA sequence.

    Returns one list per channel in `sequence`, or a single list if it has no
    channels. Each list names the cameras that channel uses for acquisition: the
    physical cameras of a Multi Camera, or the label of a single camera. For
    example, `[["Camera1", "Camera2"], ["Camera1"]]` means the first channel uses a
    Multi Camera and the second a single camera.

    Raises ValueError if some channel presets set Core-Camera and others do not,
    since the camera of a preset without one depends on the channel before it.
    """
    infos = meta["image_infos"]
    if not infos:
        return []
    by_label = {i["camera_label"]: i for i in infos}

    def _names(label: str) -> list[str]:
        if (info := by_label.get(label)) is None:
            return [label]
        n = info.get("num_camera_adapter_channels", 1)
        if n == 1:
            return [label]
        return list(
            info.get("camera_adapter_channel_names") or [f"cam{i}" for i in range(n)]
        )

    # image_infos[0] is the camera current after setup_sequence applied the first
    # channel: the one every channel uses when no preset sets Core-Camera.
    current = infos[0]["camera_label"]
    if not sequence.channels:
        return [_names(current)]

    presets = {
        (group["name"], preset["name"]): preset["settings"]
        for group in meta.get("config_groups", ())
        for preset in group["presets"]
    }
    cameras: list[str | None] = []
    for ch in sequence.channels:
        settings = presets.get((ch.group, ch.config), ())
        cameras.append(
            next(
                (
                    s["val"]
                    for s in settings
                    if s["dev"] == Keyword.CoreDevice
                    and s["prop"] == Keyword.CoreCamera
                ),
                None,
            )
        )
    if None in cameras and any(cam is not None for cam in cameras):
        raise ValueError(
            "Some channel presets set Core-Camera, so every channel preset must set "
            "it, but these do not: "
            + ", ".join(
                f"{ch.group}/{ch.config}"
                for ch, cam in zip(sequence.channels, cameras, strict=True)
                if cam is None
            )
        )
    return [_names(cam or current) for cam in cameras]


def _channel_axis(index_dims: list[Dimension]) -> int | None:
    """Position of the channel axis among `index_dims`, if there is one."""
    return next(
        (
            i
            for i, d in enumerate(index_dims)
            if d.type == "channel" or (d.type is None and d.name == "c")
        ),
        None,
    )


def _fold_cameras_into_channels(
    dims: list[Dimension], channel_cameras: list[list[str]]
) -> list[Dimension]:
    """Fold the per-event camera axis of a multi-camera run into the channel axis.

    Each event yields one frame per camera of its channel (`channel_cameras`, see
    `cameras_per_channel`). They are stored with a single channel axis holding one
    entry per camera of each channel: named `<channel>-<camera>` as Micro-Manager
    names them, or just `<channel>` for a single-camera channel. It replaces the
    original channel axis -- or, without channels, is a new one named after the
    cameras, placed before the first spatial index axis (z), as OME requires.
    """
    *index_dims, y_dim, x_dim = dims

    c_idx = _channel_axis(index_dims)
    if c_idx is not None:
        c_dim = index_dims[c_idx]
        coords: list[Any] = [None] * (c_dim.count or 1)
        if c_dim.coords:
            coords = list(c_dim.coords)
        names = [_channel_name(c, i) for i, c in enumerate(coords)]
        entries = [
            [f"{ch}-{cam}" for cam in cams] if len(cams) > 1 else [ch]
            for ch, cams in zip(names, channel_cameras, strict=True)
        ]
        folded = c_dim.model_copy(
            update={
                "count": sum(len(e) for e in entries),
                "coords": [Channel(name=n) for e in entries for n in e],
            }
        )
        storage = [*index_dims[:c_idx], folded, *index_dims[c_idx + 1 :]]
    else:
        # no channel axis: a sequence without channels, or one whose channels
        # ome-writers could not map (the unbounded fallback, one event per t)
        cams = channel_cameras[0]
        if any(len(c) != len(cams) for c in channel_cameras):
            raise ValueError(
                "Cannot save channels with different numbers of cameras per channel "
                "when the sequence has no channel axis in the output."
            )
        folded = Dimension(
            name="c",
            count=len(cams),
            type="channel",
            coords=[Channel(name=cam) for cam in cams],
        )
        insert_at = next(
            (i for i, d in enumerate(index_dims) if d.type == "space"), len(index_dims)
        )
        storage = [*index_dims[:insert_at], folded, *index_dims[insert_at:]]
    return [*storage, y_dim, x_dim]


def _frame_index(
    sequence: MDASequence, channel_cameras: list[list[str]], has_channel_axis: bool
) -> Callable[[Mapping[str, int], int], dict[str, int]]:
    """Return a function giving the stream index of an event's frame from a camera.

    The stream's dimensions are those of `useq_to_acquisition_settings(sequence)`,
    with the cameras folded into the channel axis (`_fold_cameras_into_channels`):
    the frame of camera `cam` of channel `c` is at channel `offsets[c] + cam`, where
    `offsets[c]` is the number of cameras of the channels before it.
    """
    to_index = useq_frame_index(sequence)
    n_cams = [len(cams) for cams in channel_cameras]
    offsets = [sum(n_cams[:i]) for i in range(len(n_cams))]
    fold = any(n > 1 for n in n_cams)

    def frame_index(event_index: Mapping[str, int], cam: int) -> dict[str, int]:
        index = to_index({k: v for k, v in event_index.items() if k != "cam"})
        if has_channel_axis:
            index["c"] = offsets[index.get("c", 0)] + cam
        elif fold:
            index["c"] = cam
        return index

    return frame_index


def _frame_meta_to_ome(meta: FrameMetaV1) -> dict:
    """Convert FrameMetaV1 to ome-writers frame_metadata dict."""
    # TODO:
    # decide whether we should be passing *everything* else from FrameMetaV1
    # after converting/popping a few special keys...
    d: dict = {
        "delta_t": meta["runner_time_ms"] / 1000,
        "exposure_time": meta["exposure_ms"] / 1000,
    }
    if pos := meta.get("position"):
        d.update({f"position_{k}": v for k, v in pos.items() if k in "xyz"})
    return d


def _serialize_summary_meta(meta: SummaryMetaV1) -> dict[str, Any]:
    """Convert SummaryMetaV1 to a JSON-serializable dict."""
    d = dict(meta)
    if (seq := meta.get("mda_sequence")) and isinstance(seq, BaseModel):
        d["mda_sequence"] = seq.model_dump(mode="json", exclude_unset=True)
    return d
