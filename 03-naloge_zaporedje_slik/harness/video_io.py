from __future__ import annotations
from pathlib import Path
import numpy as np
import numpy.typing as npt
import re

BASE = Path(__file__).resolve().parent.parent
INPUT_VIDEO_FOLDER  = BASE / "input-videos"
OUTPUT_VIDEO_FOLDER = BASE / "outputs"


def relative(pot: Path) -> str:
    """The output path, relative to the project's root directory:
    '.../03-image_segmentation_tasks/outputs/x' -> './outputs/x'."""
    try:
        return "./" + Path(pot).resolve().relative_to(BASE).as_posix()
    except ValueError:
        return str(pot)

INPUT_VIDEOS = {
    "vid1":       "synth_vid1",
    "vid2":       "synth_vid2",
    "vid3":       "synth_vid3",
    "vid3-noise": "synth_vid3_noise",
    "vid4":       "synth_vid4",
    "vid5":       "synth_vid5",
}

_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def _image_key(p: Path) -> tuple[int, str]:
    """Sort by the last number in the filename: 'frame.0012.jpg' and '0012.jpg' -> 12."""
    stevila = re.findall(r"\d+", p.stem)
    return (int(stevila[-1]) if stevila else -1, p.name)


def list_frames(folder: Path) -> list[Path]:
    """All images in the folder, sorted by number (works for 'frame.XXXX.jpg' and 'XXXX.jpg')."""
    if not folder.is_dir():
        return []
    datoteke = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in _EXTENSIONS]
    return sorted(datoteke, key=_image_key)


def frame_numbers(folder: Path, max_frames: int | None = None) -> list[int]:
    """Številke sličic iz imen datotek (npr. 'frame.0012.jpg' -> 12), v enakem vrstnem
    redu kot jih vrne read_video. Če imena nimajo številk, se šteje od 1 naprej."""
    poti = list_frames(folder)[:max_frames]
    stevilke = [_image_key(p)[0] for p in poti]
    if any(s < 0 for s in stevilke):
        return list(range(1, len(poti) + 1))
    return stevilke


def video_tag(key: str) -> tuple[str, str]:
    """Clip key -> (folder name, file prefix).

    'vid1' -> ('video-1', '01'),  'vid3-noise' -> ('video-3-noise', '03-noise')
    """
    m = re.fullmatch(r"vid(\d+)(.*)", key)
    if not m:
        return key, key
    st, ostanek = m.groups()
    return f"video-{int(st)}{ostanek}", f"{int(st):02d}{ostanek}"


def read_video(folder: Path, max_frames: int | None = None) -> npt.NDArray[np.uint8]:
    """Reads a folder of images as a uint8 array (N, H, W, 3), RGB, 0–255."""
    poti = list_frames(folder)
    if max_frames is not None:
        poti = poti[:max_frames]
    if not poti:
        raise FileNotFoundError(f"Ni sličic v mapi: {folder}")

    from PIL import Image
    prva = np.asarray(Image.open(poti[0]).convert("RGB"), dtype=np.uint8)
    video = np.empty((len(poti),) + prva.shape, dtype=np.uint8)
    video[0] = prva
    for i, p in enumerate(poti[1:], start=1):
        sl = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        if sl.shape != prva.shape:
            raise ValueError(f"Sličica {p.name} ima obliko {sl.shape}, pričakovano {prva.shape}")
        video[i] = sl
    return video
