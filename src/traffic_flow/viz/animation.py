from __future__ import annotations

from pathlib import Path

from PIL import Image

from traffic_flow.sim.discrete import DiscreteSimulator
from traffic_flow.viz.geo import plot_simulator_state


def record_simulation_frames(
    simulator: DiscreteSimulator,
    frame_dir: str | Path,
    *,
    stride: int = 1,
    include_initial: bool = True,
) -> list[Path]:
    if stride < 1:
        raise ValueError("stride must be at least 1.")

    output_dir = Path(frame_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    simulator.reset()
    frame_paths: list[Path] = []
    frame_index = 0

    def maybe_capture() -> None:
        nonlocal frame_index
        if simulator.time % stride != 0 and not (include_initial and simulator.time == 0):
            return
        frame_path = output_dir / f"frame_{frame_index:04d}.png"
        plot_simulator_state(simulator, frame_path)
        frame_paths.append(frame_path)
        frame_index += 1

    if include_initial:
        maybe_capture()

    while not simulator.done():
        simulator.step()
        maybe_capture()

    return frame_paths


def write_gif_from_frames(
    frame_paths: list[str | Path],
    output_path: str | Path,
    *,
    duration_ms: int = 200,
) -> Path:
    if not frame_paths:
        raise ValueError("frame_paths must contain at least one image.")

    images = [Image.open(path) for path in frame_paths]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        output,
        save_all=True,
        append_images=images[1:],
        optimize=False,
        duration=duration_ms,
        loop=0,
    )
    for image in images:
        image.close()
    return output


def record_simulation_gif(
    simulator: DiscreteSimulator,
    output_path: str | Path,
    *,
    frame_dir: str | Path | None = None,
    stride: int = 1,
    duration_ms: int = 200,
    keep_frames: bool = False,
) -> Path:
    frames_root = Path(frame_dir) if frame_dir is not None else Path(output_path).with_suffix("")
    frame_paths = record_simulation_frames(
        simulator,
        frames_root,
        stride=stride,
        include_initial=True,
    )
    gif_path = write_gif_from_frames(frame_paths, output_path, duration_ms=duration_ms)

    if not keep_frames:
        for frame_path in frame_paths:
            frame_path.unlink(missing_ok=True)
        if frame_dir is None and frames_root.exists() and not any(frames_root.iterdir()):
            frames_root.rmdir()

    return gif_path
