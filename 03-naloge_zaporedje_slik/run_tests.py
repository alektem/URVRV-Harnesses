# run_tests.py
"""Testna skripta za naloge z video posnetki (mape sličic v input-videos/).

Primeri:
    python run_tests.py                        # vse naloge na vseh posnetkih (vzporedno)
    python run_tests.py --videos vid1 vid3     # samo izbrani posnetki
    python run_tests.py --tasks 4 6 --max-frames 50
    python run_tests.py --every 5              # shrani vsako 5. sličico (hitreje)
    python run_tests.py --jobs 1               # brez vzporednosti (sproten izpis)
"""

from __future__ import annotations
import argparse
import contextlib
import io
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from harness.task_report import SEPARATOR
from harness.video_io import (
    INPUT_VIDEO_FOLDER, OUTPUT_VIDEO_FOLDER, INPUT_VIDEOS, list_frames, frame_numbers, relative,
)
from harness.video_registry import VideoRegistry
from harness.task_registry import naloge_za


def _opisi_mapo(mapa: Path) -> str:
    if not mapa.is_dir():
        return "MANJKA (mapa ne obstaja)"
    n = len(list_frames(mapa))
    if n:
        return f"OK, {n} sličic"
    datoteke = [p for p in mapa.iterdir() if p.is_file()]
    podmape = [p for p in mapa.iterdir() if p.is_dir()]
    pripone = sorted({p.suffix.lower() or '(brez)' for p in datoteke})
    return (f"MANJKA (ni sličic; datotek: {len(datoteke)}, pripone: {pripone}, "
            f"podmap: {len(podmape)})")


def _obdelaj_posnetek(key: str, naloge: Optional[list[int]], max_frames: Optional[int], vsak: int) -> int:
    """Požene izbrane naloge na enem posnetku. Vrne število napak."""
    reg = VideoRegistry(INPUT_VIDEO_FOLDER, INPUT_VIDEOS, max_frames).load()
    if key not in reg:
        print(f"\n• preskočen posnetek {key} (ni sličic)")
        return 0

    stevilke = frame_numbers(INPUT_VIDEO_FOLDER / INPUT_VIDEOS[key], max_frames)
    print("\n" + SEPARATOR)
    print(f"POSNETEK {key}: {reg[key].shape}")
    print(SEPARATOR)

    napake = 0
    for task in naloge_za(key, stevilke, vsak):
        if naloge and task.n not in naloge:
            continue
        t0 = time.perf_counter()
        try:
            task.run(reg)
            print(f"     ({time.perf_counter() - t0:.2f} s)")
        except Exception:
            napake += 1
            print(f"     [NAPAKA] {task.name}")
            traceback.print_exc()
    return napake


def _delavec(key: str, naloge: Optional[list[int]], max_frames: Optional[int], vsak: int) -> tuple[str, str, int]:
    """Proces v bazenu: izpis zajame v niz, da se bloki različnih posnetkov ne mešajo."""
    import cv2
    cv2.setNumThreads(1)        # vzporednost je med posnetki, ne znotraj OpenCV
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        napake = _obdelaj_posnetek(key, naloge, max_frames, vsak)
    return key, buf.getvalue(), napake


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", help=f"ključi posnetkov ({', '.join(INPUT_VIDEOS)})")
    ap.add_argument("--tasks", nargs="*", type=int, help="številke nalog (1-10)")
    ap.add_argument("--max-frames", type=int, default=None, help="uporabi samo prvih N sličic")
    ap.add_argument("--every", type=int, default=1, help="shrani vsako N-to sličico (privzeto vse)")
    ap.add_argument("--jobs", type=int, default=None,
                    help="število vzporednih procesov (privzeto min(4, jedra, posnetki); 1 = brez)")
    args = ap.parse_args()

    if not INPUT_VIDEO_FOLDER.is_dir():
        print(f"Mapa ne obstaja: {relative(INPUT_VIDEO_FOLDER)}", file=sys.stderr)
        return 1
    OUTPUT_VIDEO_FOLDER.mkdir(parents=True, exist_ok=True)

    print(SEPARATOR)
    print(f"Mapa vhodnih  posnetkov: {relative(INPUT_VIDEO_FOLDER)}")
    print(f"Mapa izhodnih slik:      {relative(OUTPUT_VIDEO_FOLDER)}")
    print(SEPARATOR)

    reg = VideoRegistry(INPUT_VIDEO_FOLDER, INPUT_VIDEOS, args.max_frames).load()

    print("\nPosnetki:")
    for key, name in INPUT_VIDEOS.items():
        print(f"• {key:<11} {name:<18} {_opisi_mapo(INPUT_VIDEO_FOLDER / name)}")

    if not reg.keys():
        print(f"\n[NAPAKA] Nobenega posnetka ni mogoče naložiti iz: {relative(INPUT_VIDEO_FOLDER)}")
        vsebina = sorted(p.name for p in INPUT_VIDEO_FOLDER.iterdir())
        print(f"Vsebina mape: {vsebina[:20]}{' ...' if len(vsebina) > 20 else ''}")
        print("Imena map morajo biti natanko taka kot v INPUT_VIDEOS (harness/video_io.py), "
              "sličice (.jpg/.jpeg/.png/.bmp) pa morajo biti neposredno v njih.")
        return 1
    if reg.missing:
        print("\nManjkajoči posnetki (preskočeni): " + ", ".join(reg.missing))

    keys = args.videos or reg.keys()
    jobs = args.jobs if args.jobs is not None else min(8, os.cpu_count() or 1, len(keys))
    t_vse = time.perf_counter()
    napake = 0

    if jobs <= 1 or len(keys) <= 1:
        for key in keys:
            napake += _obdelaj_posnetek(key, args.tasks, args.max_frames, args.every)
    else:
        print(f"\nVzporedno: {jobs} procesov (izpis posnetka se pokaže, ko je končan)")
        with ProcessPoolExecutor(max_workers=jobs) as bazen:
            prihodnost = {bazen.submit(_delavec, k, args.tasks, args.max_frames, args.every): k for k in keys}
            for f in as_completed(prihodnost):
                try:
                    _, izpis, n = f.result()
                    print(izpis, end="")
                    napake += n
                except Exception:
                    napake += 1
                    print(f"\n[NAPAKA] posnetek {prihodnost[f]} se ni izvedel")
                    traceback.print_exc()
                sys.stdout.flush()

    print("\n" + SEPARATOR)
    print(f"Konec testov.")
    print(f"• Napak: {napake}")
    print(f"• Skupni čas izvedbe: {time.perf_counter() - t_vse:.1f} s")
    print(SEPARATOR)
    return 1 if napake else 0


if __name__ == "__main__":
    raise SystemExit(main())
