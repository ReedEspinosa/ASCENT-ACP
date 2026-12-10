"""Instrument definitions: phase-matrix channels and absorption channels.

Angles are the instrument's full archived grid; each cycle's valid subset is
selected by a mask at retrieval time (archive angle ranges vary by file).
Absorption channels are modelled at their own wavelength (exact size
parameters) with the RI of a named phase-matrix channel ('ri_from').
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
    ri_from: str


@dataclass(frozen=True)
class Instrument:
    name: str
    phase: tuple
    absorption: tuple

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
