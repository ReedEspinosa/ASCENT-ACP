"""Instrument definitions: phase-matrix channels and absorption channels.

Angles are the instrument's full archived grid; each cycle's valid subset is
selected by a mask at retrieval time (archive angle ranges vary by file).
Absorption channels are modelled at their own wavelength (exact size
parameters) with the RI of a named phase-matrix channel ('ri_from'), or with a
weighted mean of several: ri_from = ((name, weight), ...), linear in mr and ln mi.

A phase channel with an empty angle grid is a refractive-index node without
angular data: it carries mr, ln mi and products at its wavelength and adds no
observation. Scattering channels (integrating nephelometer) are modelled as the
full scattering coefficient; they set the level where P11 is shape only.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class PhaseChannel:
    name: str
    wavelength_um: float
    angles_deg: np.ndarray = field(repr=False)


@dataclass(frozen=True)
class AbsChannel:
    name: str
    wavelength_um: float
    ri_from: object                    # channel name, or ((name, weight), ...)


@dataclass(frozen=True)
class ScaChannel:
    name: str
    wavelength_um: float
    ri_from: object


def ri_weights(channel):
    """((phase-channel name, weight), ...) of an absorption or scattering channel."""
    r = channel.ri_from
    return ((r, 1.0),) if isinstance(r, str) else tuple(r)


def between(lam, a, b):
    """ri_from weights at wavelength lam between nodes a = (name, lam_a) and b, linear in ln lam."""
    w = float(np.log(lam / a[1]) / np.log(b[1] / a[1]))
    return ((a[0], 1.0 - w), (b[0], w))


@dataclass(frozen=True)
class Instrument:
    name: str
    phase: tuple
    absorption: tuple
    scattering: tuple = ()

    def phase_index(self, name):
        return [c.name for c in self.phase].index(name)


_A_PINEPH = np.arange(3, 177, dtype=float)

PINEPH2_SEAC4RS = Instrument(
    name="PI-Neph2 SEAC4RS 2013 + LARGE PSAP",
    phase=(PhaseChannel("b473", 0.473, _A_PINEPH),
           PhaseChannel("g532", 0.532, _A_PINEPH),
           PhaseChannel("r671", 0.671, _A_PINEPH)),
    absorption=(AbsChannel("psap470", 0.470, "b473"),
                AbsChannel("psap532", 0.532, "g532")))   # 660 nm empty in the archive

PINEPH1_DAQCA = Instrument(
    name="PI-Neph1 DISCOVER-AQ CA 2013 + LARGE PSAP",
    phase=(PhaseChannel("g532", 0.532, _A_PINEPH),),
    absorption=(AbsChannel("psap532", 0.532, "g532"),))

# NOAA LiNeph, FIREX-AQ 2019: P11 in arbitrary units (shape only) and DoLP at 405 and 660 nm; a 532 nm
# node without angles carries the refractive index between them, where LARGE measures absorption.
# Level: LARGE TSI nephelometer. Absorption: LARGE PSAP.
_A_LINEPH = np.arange(7, 172, dtype=float)
_B, _G, _R = ("b405", 0.405), ("g532", 0.532), ("r660", 0.660)

LINEPH_FIREXAQ = Instrument(
    name="NOAA LiNeph FIREX-AQ 2019 + LARGE nephelometer and PSAP",
    phase=(PhaseChannel("b405", 0.405, _A_LINEPH),
           PhaseChannel("g532", 0.532, np.zeros(0)),
           PhaseChannel("r660", 0.660, _A_LINEPH)),
    absorption=(AbsChannel("psap470", 0.470, between(0.470, _B, _G)),
                AbsChannel("psap532", 0.532, "g532"),
                AbsChannel("psap660", 0.660, "r660")),
    scattering=(ScaChannel("tsi450", 0.450, between(0.450, _B, _G)),
                ScaChannel("tsi550", 0.550, between(0.550, _G, _R)),
                ScaChannel("tsi700", 0.700, "r660")))
