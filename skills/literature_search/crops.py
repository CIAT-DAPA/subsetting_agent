"""Genus of a literature request, read from its (English) keywords.

The model is asked to give ``genus`` for a discovery, but small models often
leave it out. Reading it from the query keeps the accession codes tied to the
right crop: ``G 214`` is a CIAT bean accession, but in a barley paper it is
only the label of a genotype.
"""

from __future__ import annotations

import re

# Common English (and frequent Spanish) crop names -> genus. Multi-word names are
# matched first so that "sweet potato" is not read as "potato".
CROP_GENERA: dict[str, str] = {
    "common bean": "Phaseolus",
    "tepary bean": "Phaseolus",
    "lima bean": "Phaseolus",
    "runner bean": "Phaseolus",
    "faba bean": "Vicia",
    "broad bean": "Vicia",
    "mung bean": "Vigna",
    "sweet potato": "Ipomoea",
    "pearl millet": "Cenchrus",
    "finger millet": "Eleusine",
    "bean": "Phaseolus",
    "beans": "Phaseolus",
    "frijol": "Phaseolus",
    "barley": "Hordeum",
    "cebada": "Hordeum",
    "wheat": "Triticum",
    "trigo": "Triticum",
    "rice": "Oryza",
    "arroz": "Oryza",
    "maize": "Zea",
    "corn": "Zea",
    "cassava": "Manihot",
    "yuca": "Manihot",
    "cowpea": "Vigna",
    "chickpea": "Cicer",
    "lentil": "Lens",
    "pigeonpea": "Cajanus",
    "pigeon pea": "Cajanus",
    "groundnut": "Arachis",
    "peanut": "Arachis",
    "sorghum": "Sorghum",
    "potato": "Solanum",
    "oat": "Avena",
    "oats": "Avena",
    "pea": "Pisum",
    "soybean": "Glycine",
    "quinoa": "Chenopodium",
    "banana": "Musa",
    "yam": "Dioscorea",
}

_KNOWN_GENERA = sorted({genus for genus in CROP_GENERA.values()} | {
    "Aegilops", "Brachiaria", "Urochloa", "Lathyrus", "Pennisetum", "Secale", "Coffea", "Theobroma",
})


def infer_genus(query: str) -> str | None:
    """Genus named by a query, by scientific or common name.

    Args:
        query: Search keywords (English, scientific names preferred).

    Returns:
        The genus (``"Hordeum"``) or ``None`` when the query names no crop or
        names crops of several genera.
    """
    if not query:
        return None

    lowered = query.lower()

    # A scientific name wins: "Hordeum vulgare drought" -> Hordeum.
    for genus in _KNOWN_GENERA:
        if re.search(rf"\b{genus.lower()}\b", lowered):
            return genus

    found: set[str] = set()
    remaining = lowered

    for name in sorted(CROP_GENERA, key=len, reverse=True):
        pattern = rf"\b{re.escape(name)}\b"
        if re.search(pattern, remaining):
            found.add(CROP_GENERA[name])
            remaining = re.sub(pattern, " ", remaining)

    # "wheat and barley" names two crops: no single genus.
    return found.pop() if len(found) == 1 else None
