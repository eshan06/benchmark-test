"""The 3W instance schema shared by the loader and the fixture generator."""

from __future__ import annotations

SENSOR_COLUMNS: tuple[str, ...] = (
    "ABER-CKGL",
    "ABER-CKP",
    "ESTADO-DHSV",
    "ESTADO-M1",
    "ESTADO-M2",
    "ESTADO-PXO",
    "ESTADO-SDV-GL",
    "ESTADO-SDV-P",
    "ESTADO-W1",
    "ESTADO-W2",
    "ESTADO-XO",
    "P-ANULAR",
    "P-JUS-BS",
    "P-JUS-CKGL",
    "P-JUS-CKP",
    "P-MON-CKGL",
    "P-MON-CKP",
    "P-MON-SDV-P",
    "P-PDG",
    "PT-P",
    "P-TPT",
    "QBS",
    "QGL",
    "T-JUS-CKP",
    "T-MON-CKP",
    "T-PDG",
    "T-TPT",
)
CLASS_COLUMN = "class"
STATE_COLUMN = "state"
LABEL_COLUMNS: tuple[str, ...] = (CLASS_COLUMN, STATE_COLUMN)
ALL_COLUMNS: tuple[str, ...] = (*SENSOR_COLUMNS, *LABEL_COLUMNS)
INDEX_NAME = "timestamp"

# Steady event codes are 0 (normal) to 9; transient codes are 100 + steady code.
# Classes 3 and 4 have no transient code.
STEADY_CODES: tuple[int, ...] = tuple(range(10))
TRANSIENT_CODES: tuple[int, ...] = (101, 102, 105, 106, 107, 108, 109)

# A transient code is 100 + the steady code; classes 3 and 4 have no transient code.
TRANSIENT_OFFSET = 100
NO_TRANSIENT_CLASSES: frozenset[int] = frozenset({3, 4})
