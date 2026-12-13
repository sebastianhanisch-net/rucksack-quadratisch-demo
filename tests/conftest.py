"""Gemeinsame Fixtures: die Mini-Instanz, an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def mini():
    """Vier Maßnahmen, (P, w, C). Eigenwerte 5, 4, 3, 0; Synergien 0-1: 6, 0-3: 8, 1-2: 2, 2-3: 4 (alle anderen 0); Kosten 2, 2, 3, 1; Budget 5.

    Handrechnung aller zulässigen Auswahlen (Kosten <= 5): {} 0; {0} 5; {1} 4; {2} 3; {3} 0; {0,1} 5+4+6 = 15; {0,2} 5+3 = 8; {0,3} 5+0+8 = 13;
    {1,2} 4+3+2 = 9; {1,3} 4; {2,3} 3+0+4 = 7; {0,1,3} 5+4+0+6+8+0 = 23 (Kosten 5). Optimum 23, eindeutig, Auswahl {0, 1, 3}."""
    P = np.array([[5, 6, 0, 8],
                  [0, 4, 2, 0],
                  [0, 0, 3, 4],
                  [0, 0, 0, 0]], dtype=np.int64)
    return P, np.array([2, 2, 3, 1], dtype=np.int64), 5
