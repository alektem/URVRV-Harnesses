"""Naloge za posnetke: ovoji okoli funkcij iz paketa naloge_zaporedje_slik, ki se prilegajo razredu Task.

Izhodna struktura (vse sličice, ne vzorca):

    outputs/
        video-1/
            01/  01-01.png                       (ena slika na nalogo)
            02/  01-02-0001.png, 01-02-0002.png  (<posnetek>-<naloga>-<številka sličice>)
            ...
        video-3-noise/
            02/  03-noise-02-0001.png, ...

Številka sličice je številka iz imena vhodne datoteke (frame.0012.jpg -> 0012).
Pri nalogah, ki delujejo na parih sličic (analiza pretoka), je to številka prve sličice para.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from PIL import Image
from typing import Any, Callable, Optional, Sequence
import colorsys
import csv
import cv2
import numpy as np

from naloge_zaporedje_slik import (
    oceni_ozadje, segmentiraj_ospredje, DetektorGibanja, DetektorRegijGibanja,
    stevilo_gibajocih_objektov, SledilecRegije, hitrost_gibanja,
    UsmerjenDetektorRegijGibanja, trajektorije_objektov, analiziraj_opticni_pretok,
)
from .task import Task
from .task_report import PADDING
from .video_io import OUTPUT_VIDEO_FOLDER, relative, video_tag


@dataclass
class Rezultat:
    """Nosilec rezultata, ki se v poročilu izpiše samo kot kratek povzetek."""
    video: np.ndarray
    podatki: Any
    povzetek: str

    def __repr__(self) -> str:
        return self.povzetek


@dataclass
class Izhod:
    """Kam pišemo izhodne sličice ene naloge ene posnetka."""
    key: str
    n: int                        # številka naloge
    stevilke: Sequence[int]       # številke sličic (iz imen datotek)
    vsak: int = 1                 # shrani vsako vsako-to sličico

    @property
    def mapa(self) -> Path:
        mapa_posnetka, _ = video_tag(self.key)
        return OUTPUT_VIDEO_FOLDER / mapa_posnetka / f"{self.n:02d}"

    @property
    def predpona(self) -> str:
        return f"{video_tag(self.key)[1]}-{self.n:02d}"

    def stevilka(self, i: int) -> int:
        return int(self.stevilke[i]) if i < len(self.stevilke) else i + 1

    def pot_sličice(self, i: int) -> Path:
        return self.mapa / f"{self.predpona}-{self.stevilka(i):04d}.png"

    def pot_ena(self, pripona: str = "png") -> Path:
        return self.mapa / f"{self.predpona}.{pripona}"

    def indeksi(self, n: int) -> range:
        return range(0, n, max(1, self.vsak))


# --------------------------------------------------------------------------
# zapisovanje (hitro: brez ponovnega branja, nizka stopnja stiskanja)
# --------------------------------------------------------------------------
def _v_uint8(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype == np.bool_:
        return a.astype(np.uint8) * 255
    if a.dtype == np.uint8:
        return a
    return (np.clip(a.astype(np.float32), 0.0, 1.0) * 255.0).round().astype(np.uint8)


def _zapisi(pot: Path, slika: np.ndarray) -> None:
    pot.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_v_uint8(slika)).save(pot, compress_level=1)


def _izpis_shranjeno(izhod: Izhod, k: int) -> None:
    print(f"{PADDING}  • shranjenih {k} slik -> {relative(izhod.mapa)}")


# --------------------------------------------------------------------------
# ovoji (razredi -> funkcije nad celotnim posnetkom)
# --------------------------------------------------------------------------
def _maske_detektorja(video: np.ndarray) -> np.ndarray:
    d = DetektorGibanja()
    return np.stack([d.detektiraj(f) for f in video])


def _regije_z_detektorjem(razred) -> Callable[[np.ndarray], Rezultat]:
    def _inner(video: np.ndarray) -> Rezultat:
        d = razred()
        regije = [d.detektiraj(f) for f in video]
        skupaj = sum(len(r) for r in regije)
        najvec = max((len(r) for r in regije), default=0)
        return Rezultat(video, regije,
                        f"{len(regije)} sličic, {skupaj} regij skupaj, največ {najvec} na sličico")
    return _inner


def _regija_pri(maska: np.ndarray, cy: float, cx: float) -> Optional[tuple[int, int, int, int]]:
    """Oklepajoča škatla (y, x, h, w) povezane regije, ki vsebuje točko (cy, cx)."""
    n, oznake, stat, _ = cv2.connectedComponentsWithStats(maska.astype(np.uint8), connectivity=8)
    H, W = maska.shape
    l = int(oznake[min(max(int(round(cy)), 0), H - 1), min(max(int(round(cx)), 0), W - 1)])
    if l == 0:      # težišče leži zunaj regije: vzemi največjo regijo, katere škatla vsebuje točko
        kandidati = [k for k in range(1, n)
                     if stat[k, cv2.CC_STAT_LEFT] <= cx < stat[k, cv2.CC_STAT_LEFT] + stat[k, cv2.CC_STAT_WIDTH]
                     and stat[k, cv2.CC_STAT_TOP] <= cy < stat[k, cv2.CC_STAT_TOP] + stat[k, cv2.CC_STAT_HEIGHT]]
        if not kandidati:
            return None
        l = max(kandidati, key=lambda k: stat[k, cv2.CC_STAT_AREA])
    x, y, w, h = (int(v) for v in stat[l, :4])
    return y, x, h, w


def _zacetna_regija(video: np.ndarray) -> Optional[tuple[int, tuple[int, int, int, int]]]:
    """Začetek sledenja: najdaljša trajektorija (ne zgrešimo se zaradi šuma), prva sličica,
    na kateri regija ne sega na rob slike (objekt, ki šele vstopa, bi bil le delna regija)."""
    trajektorije = trajektorije_objektov(video)
    if not trajektorije:
        return None
    t = max(trajektorije, key=len)
    maske = segmentiraj_ospredje(video)
    H, W = maske.shape[1:]
    prva = None
    for n, cy, cx in t:
        okvir = _regija_pri(maske[int(n)], cy, cx)
        if okvir is None:
            continue
        if prva is None:
            prva = (int(n), okvir)
        y, x, h, w = okvir
        if y > 0 and x > 0 and y + h < H and x + w < W:
            return int(n), okvir
    return prva


def _sledi_najdaljsemu_objektu(video: np.ndarray) -> Rezultat:
    zacetek = _zacetna_regija(video)
    if zacetek is None:
        return Rezultat(video, {}, "ni gibajočega objekta za sledenje")
    i0, (y, x, h, w) = zacetek
    sledilec = SledilecRegije(video[i0], np.array([y, x, h, w]))
    poti = {i0: np.array([[y, x, h, w]])}
    for i in range(i0 + 1, len(video)):
        poti[i] = sledilec.sledi(video[i])[None]
    return Rezultat(video, poti,
                    f"sledenje od sličice #{i0}, začetna regija y={y} x={x} h={h} w={w}, "
                    f"končna {poti[len(video) - 1][0].tolist() if len(video) - 1 in poti else '-'}")


def _analiza_pretoka(video: np.ndarray) -> Rezultat:
    analize = analiziraj_opticni_pretok(video.astype(np.float32))
    return Rezultat(video, analize, f"{len(analize)} analiz, oblika {analize[0].shape if analize else None}")


def _trajektorije(video: np.ndarray) -> Rezultat:
    tr = trajektorije_objektov(video)
    dolzine = [len(t) for t in tr]
    return Rezultat(video, tr, f"{len(tr)} trajektorij, dolžine {dolzine}")


# --------------------------------------------------------------------------
# izpisi in shranjevanje (annotate)
# --------------------------------------------------------------------------
def _shrani_sliko(izhod: Izhod) -> Callable[[np.ndarray], None]:
    def _inner(slika: np.ndarray) -> None:
        _zapisi(izhod.pot_ena(), slika)
        print(f"{PADDING}  • shranjeno -> {relative(izhod.pot_ena())}")
    return _inner


def _shrani_maske(izhod: Izhod) -> Callable[[np.ndarray], None]:
    def _inner(maske: np.ndarray) -> None:
        idx = izhod.indeksi(len(maske))
        for i in idx:
            _zapisi(izhod.pot_sličice(i), maske[i])
        _izpis_shranjeno(izhod, len(idx))
    return _inner


def _narisi_okvirje(izhod: Izhod) -> Callable[[Rezultat], None]:
    def _inner(r: Rezultat) -> None:
        okvirji = r.podatki
        idx = izhod.indeksi(len(r.video))
        for i in idx:
            slika = r.video[i].copy()           # kopija: cv2 riše direktno v tabelo
            boxes = okvirji.get(i) if isinstance(okvirji, dict) else okvirji[i]
            if boxes is not None:
                for y, x, h, w in np.asarray(boxes).reshape(-1, 4):
                    cv2.rectangle(slika, (int(x), int(y)), (int(x + w - 1), int(y + h - 1)), (255, 0, 0), 1)
            _zapisi(izhod.pot_sličice(i), slika)
        _izpis_shranjeno(izhod, len(idx))
    return _inner


def _shrani_vrednosti(izhod: Izhod, label: str, stolpec: str, max_vrednosti: int = 20) -> Callable[[np.ndarray], None]:
    def _inner(v: np.ndarray) -> None:
        pre = ", ".join(f"{x:.2f}" if np.issubdtype(v.dtype, np.floating) else str(x) for x in v[:max_vrednosti])
        print(f"{PADDING}  • {label}: [{pre}{', ...' if len(v) > max_vrednosti else ''}]")
        pot = izhod.pot_ena("csv")
        pot.parent.mkdir(parents=True, exist_ok=True)
        with open(pot, "w", newline="") as f:
            pisec = csv.writer(f)
            pisec.writerow(["slicica", stolpec])
            for i, x in enumerate(v):
                pisec.writerow([izhod.stevilka(i), x.item() if hasattr(x, "item") else x])
        print(f"{PADDING}  • vse vrednosti -> {relative(pot)}")
    return _inner


def _narisi_trajektorije(izhod: Izhod) -> Callable[[Rezultat], None]:
    def _inner(r: Rezultat) -> None:
        slika = oceni_ozadje(r.video).copy()
        for k, t in enumerate(r.podatki):
            r_, g_, b_ = colorsys.hsv_to_rgb(((k * 47) % 180) / 180.0, 1.0, 1.0)
            barva = (int(round(r_ * 255)), int(round(g_ * 255)), int(round(b_ * 255)))
            tocke = np.rint(t[:, [2, 1]]).astype(np.int32).reshape(-1, 1, 2)   # (x, y)
            cv2.polylines(slika, [tocke], False, barva, 2)
            cv2.circle(slika, tuple(int(c) for c in tocke[0, 0]), 4, (255, 255, 255), -1)
        _zapisi(izhod.pot_ena(), slika)
        print(f"{PADDING}  • shranjeno -> {relative(izhod.pot_ena())}")
    return _inner


def _shrani_analize(izhod: Izhod) -> Callable[[Rezultat], None]:
    def _inner(r: Rezultat) -> None:
        idx = izhod.indeksi(len(r.podatki))
        for i in idx:
            _zapisi(izhod.pot_sličice(i), r.podatki[i])
        _izpis_shranjeno(izhod, len(idx))
    return _inner


# --------------------------------------------------------------------------
# seznam nalog za en posnetek
# --------------------------------------------------------------------------
def naloge_za(key: str, stevilke: Sequence[int] = (), vsak: int = 1) -> list[Task]:
    """Naloge za posnetek `key`. `stevilke` so številke sličic (frame_numbers), `vsak` = shrani
    vsako vsako-to sličico (1 = vse)."""
    v = lambda r: (r[key],)
    iz = lambda n: Izhod(key, n, stevilke, vsak)
    return [
        Task(
            1, "oceni_ozadje", [key], oceni_ozadje, v,
            outputs=(), annotate=_shrani_sliko(iz(1))
        ),
        Task(
            2, "segmentiraj_ospredje", [key], segmentiraj_ospredje, v,
            outputs=(), report_label="bool maske", annotate=_shrani_maske(iz(2))
        ),
        Task(
            3, "DetektorGibanja", [key], _maske_detektorja, v,
            outputs=(), report_label="bool maske", annotate=_shrani_maske(iz(3))
        ),
        Task(
            4, "DetektorRegijGibanja", [key], _regije_z_detektorjem(DetektorRegijGibanja), v,
            outputs=(), annotate=_narisi_okvirje(iz(4))
        ),
        Task(
            5, "stevilo_gibajocih_objektov", [key], stevilo_gibajocih_objektov, v,
            outputs=(), annotate=_shrani_vrednosti(iz(5), "število objektov po sličicah", "objekti")
        ),
        Task(
            6, "SledilecRegije", [key], _sledi_najdaljsemu_objektu, v,
            outputs=(), annotate=_narisi_okvirje(iz(6))
        ),
        Task(
            7, "hitrost_gibanja", [key], hitrost_gibanja, v,
            outputs=(), annotate=_shrani_vrednosti(iz(7), "hitrost [px/sličico]", "hitrost")
        ),
        Task(
            8, "UsmerjenDetektorRegijGibanja", [key], _regije_z_detektorjem(UsmerjenDetektorRegijGibanja), v,
            outputs=(), annotate=_narisi_okvirje(iz(8))
        ),
        Task(
            9, "trajektorije_objektov", [key], _trajektorije, v,
            outputs=(), annotate=_narisi_trajektorije(iz(9))
        ),
        Task(
            10, "analiziraj_opticni_pretok", [key], _analiza_pretoka, v,
            outputs=(), annotate=_shrani_analize(iz(10))
        ),
    ]
