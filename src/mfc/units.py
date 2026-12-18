"""Shared unit-string normalization used by validation, harmonization, and the wide pivot.

Raw units are never modified; these helpers only build lookup keys. Papers write units in two
styles, `mW/m2` and `mW m-2` (negative exponents, often with a Unicode minus). Both must map to
the same key, or values in the second style are silently treated as unrecognized.
"""

from __future__ import annotations

import math
import re
from typing import Any

# Denominator unit symbols that may carry a negative exponent, e.g. "m-2", "L-1", "cm-1", "d-1".
# Longer symbols come first so "cm-2" is not read as "c" + "m-2".
_EXPONENT_UNIT_RE = re.compile(
    r"\s*[.·*]?\s*(cm|mm|ml|ul|m|l|d|h|s)\s*\^?\s*-\s*([1-3])(?![\d.])"
)
_MINUS_LIKE = str.maketrans({"\u2212": "-", "\u2013": "-", "\u2010": "-", "\u2011": "-"})
_MEGA_OHM_FORMS = ("MΩ", "Mohm", "MOhm", "MOHM")


def _slash_form(match: re.Match[str]) -> str:
    symbol, power = match.group(1), match.group(2)
    return f"/{symbol}" if power == "1" else f"/{symbol}{power}"


def normalize_unit_string(unit: Any) -> str:
    """Return a lowercase, whitespace-free lookup key for a raw unit string.

    Examples: "mW m-2", "mW m−2", "mW/m2" and "mW/m²" all give "mw/m2" or "mw/m^2";
    "mg L-1" gives "mg/l"; "MΩ" gives "megaohm" (never confused with milli-ohm).
    """
    if unit is None:
        return ""
    if isinstance(unit, float) and math.isnan(unit):
        return ""
    u = str(unit).strip()
    if not u:
        return ""
    for mega in _MEGA_OHM_FORMS:
        u = u.replace(mega, "megaohm")
    u = u.translate(_MINUS_LIKE).lower()
    u = u.replace("²", "^2").replace("³", "^3").replace("µ", "u").replace("μ", "u")
    u = u.replace("ω", "ohm").replace("°", "")
    u = _EXPONENT_UNIT_RE.sub(_slash_form, u)
    return re.sub(r"\s+", "", u)
