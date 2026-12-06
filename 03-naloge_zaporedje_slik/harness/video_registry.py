from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Sequence
import numpy as np

from .video_io import list_frames, read_video


@dataclass
class VideoRegistry():
    folder: Path
    mapping: dict[str, str] # key -> filename
    _images: dict[str, np.ndarray] = field(default_factory=dict, init=False)
    missing: list[str] = field(default_factory=list, init=False)
    _loaded: bool = field(default=False, init=False)
    max_frames: Optional[int] = None
    _available: set[str] = field(default_factory=set, init=False)
    _cache_key: Optional[str] = field(default=None, init=False)
    _cache: Optional[np.ndarray] = field(default=None, init=False)

    def load(self) -> "VideoRegistry":
        self.missing.clear()
        self._available.clear()
        for key, name in self.mapping.items():
            if list_frames(self.folder / name):
                self._available.add(key)
            else:
                self.missing.append(name)
        return self

    def __contains__(self, key: str) -> bool:
        return key in self._available

    def __getitem__(self, key: str) -> np.ndarray:
        if key not in self._available:
            raise KeyError(key)
        if self._cache is None or self._cache_key != key:
            self._cache = None
            self._cache = read_video(self.folder / self.mapping[key], self.max_frames)
            self._cache_key = key
        return self._cache

    def keys(self) -> list[str]:
        return [k for k in self.mapping if k in self._available]

    def has_all(self, keys: Sequence[str]) -> bool:
        return all(k in self._available for k in keys)