"""Detection of genebank accession codes in paper text.

Papers name germplasm with the code of the holding genebank (``G 2333`` at
CIAT, ``PI 207262`` at USDA, ``IRGC 117268`` at IRRI...). Each pattern below
knows its prefix, the usual number length, the holder and how Genesys writes
the number, so that every spelling found in a paper (``G2333``, ``G 2333``,
``G-2333``) maps to one key and can be looked up in Genesys.

Breeding lines (``SER 125``, ``BAT 93``...) are detected too but labelled as
such: they are often not genebank accessions.

Accession DOIs (``10.18730/K0ZA~``, the prefix of the DOIs registered for
genebank accessions) are detected for every crop: a DOI names exactly one
accession. The last character may be a check symbol (``* ~ $ =``).

Most prefixes belong to one crop (``G`` is CIAT's bean prefix, ``IRGC`` is
rice). When the genus of the request is known, only the families used for that
genus are searched: barley papers often label their genotypes ``G123, G214``,
which would otherwise be read as bean accessions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Characters of context kept on each side of a code.
SNIPPET_CHARS = 110
# A text that writes the prefix with 1-2 digit numbers this many times uses it as
# an entry label ("G2, G6, G13...") rather than as an accession code.
LABEL_USES = 3
# In such a text, codes with fewer digits than this are treated as labels too.
LABEL_MAX_DIGITS = 3

GENEBANK = "genebank"
BREEDING_LINE = "breeding_line"
DOI_KIND = "doi"
# DOI prefix of the genebank accessions (Genesys / ITPGRFA GLIS).
ACCESSION_DOI_PREFIX = "10.18730/"
DOI_CHECK_SYMBOLS = "*~$="
_DOI = re.compile(
    r"(?<![0-9A-Za-z.])10\.18730/(?P<suffix>[0-9A-Za-z]{4,12})(?P<check>[*~$=]?)(?![0-9A-Za-z])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CodePattern:
    """One family of accession codes.

    Attributes:
        prefixes: Prefixes written before the number (case-sensitive).
        digits: Allowed number length as ``(min, max)``.
        holder: Holding genebank shown to the user.
        kind: ``genebank`` or ``breeding_line``.
        separator: How Genesys writes the code: ``""`` (``G2333``), ``" "``
            (``PI 207262``) or ``"-"`` (``TVu-1234``).
        letter_suffix: Whether a single capital letter may follow (``G4595A``).
        genera: Genera whose accessions use this prefix; empty for genebanks
            that use it for every crop (USDA ``PI``, ICARDA ``IG``...).
    """

    prefixes: tuple[str, ...]
    digits: tuple[int, int]
    holder: str
    kind: str = GENEBANK
    separator: str = " "
    letter_suffix: bool = False
    genera: tuple[str, ...] = ()

    def applies_to(self, genus: str | None) -> bool:
        """Whether codes of this family can name accessions of ``genus`` (any when unknown)."""
        return not genus or not self.genera or genus in self.genera

    def regex(self) -> re.Pattern[str]:
        """Compiled pattern with groups ``prefix``, ``number`` and ``suffix``."""
        prefixes = "|".join(re.escape(prefix) for prefix in sorted(self.prefixes, key=len, reverse=True))
        suffix = "(?P<suffix>[A-Z])?" if self.letter_suffix else "(?P<suffix>)"
        low, high = self.digits
        return re.compile(
            rf"(?<![A-Za-z0-9])(?P<prefix>{prefixes})[ \u00a0\-]?(?P<number>\d{{{low},{high}}}){suffix}(?![A-Za-z0-9])"
        )


# Main genebanks of the CGIAR, USDA and IPK, plus CIAT bean breeding lines.
CODE_PATTERNS: tuple[CodePattern, ...] = (
    CodePattern(("G",), (3, 5), "CIAT (COL003)", separator="", letter_suffix=True, genera=("Phaseolus",)),
    CodePattern(("CIAT",), (3, 6), "CIAT (COL003)"),
    CodePattern(
        ("MCOL", "MBRA", "MPER", "MECU", "MVEN", "MPAN", "MGUA", "MMEX", "MCR", "MARG", "MPAR", "MNGA", "MTAI"),
        (1, 5), "CIAT cassava (COL003)", genera=("Manihot",),
    ),
    CodePattern(("PI",), (5, 6), "USDA-ARS GRIN"),
    CodePattern(("Ames",), (3, 6), "USDA-ARS GRIN"),
    CodePattern(("W6",), (3, 6), "USDA-ARS GRIN"),
    CodePattern(("CIho",), (3, 5), "USDA-ARS GRIN", genera=("Hordeum",)),
    CodePattern(("CItr",), (3, 5), "USDA-ARS GRIN", genera=("Triticum", "Aegilops")),
    CodePattern(("CIav",), (3, 5), "USDA-ARS GRIN", genera=("Avena",)),
    CodePattern(("HOR",), (2, 5), "IPK (DEU146)", genera=("Hordeum",)),
    CodePattern(("IRGC",), (3, 6), "IRRI (PHL001)", genera=("Oryza",)),
    CodePattern(("TVu",), (1, 5), "IITA (NGA039)", separator="-", genera=("Vigna",)),
    CodePattern(("TVnu",), (1, 5), "IITA (NGA039)", separator="-", genera=("Vigna",)),
    CodePattern(("ICP",), (3, 5), "ICRISAT (IND002)", genera=("Cajanus",)),
    CodePattern(("ICC",), (3, 5), "ICRISAT (IND002)", genera=("Cicer",)),
    CodePattern(("ICG",), (3, 5), "ICRISAT (IND002)", genera=("Arachis",)),
    CodePattern(("IS",), (3, 5), "ICRISAT (IND002)", genera=("Sorghum",)),
    CodePattern(("IG",), (3, 6), "ICARDA"),
    CodePattern(("ILC",), (2, 5), "ICARDA", genera=("Cicer",)),
    CodePattern(("ILL",), (2, 5), "ICARDA", genera=("Lens",)),
    CodePattern(("CIP",), (6, 6), "CIP (PER001)", genera=("Solanum", "Ipomoea")),
    CodePattern(
        ("SER", "SEL", "BAT", "SAB", "MIB", "RAB", "DOR", "SXB", "NCB", "ALB", "BFS", "SMC", "SMN", "SMR", "SCR", "INB"),
        (2, 4), "CIAT breeding line", kind=BREEDING_LINE, genera=("Phaseolus",),
    ),
)

_COMPILED: tuple[tuple[CodePattern, re.Pattern[str]], ...] = tuple((pattern, pattern.regex()) for pattern in CODE_PATTERNS)


@dataclass(frozen=True)
class CodeMention:
    """One accession code found in a text.

    Attributes:
        key: Spelling-independent key (``G2333``, ``PI207262``) used to merge mentions.
        code: Code written the way Genesys stores it.
        holder: Holding genebank.
        kind: ``genebank`` or ``breeding_line``.
        snippet: Text around the code.
        prefix: Prefix of the code (``G``, ``PI``...).
        number: Number part including any letter suffix (``2333``, ``4595A``).
        start: Position of the code in the text (``-1`` when unknown).
        end: End of the code in the text.
    """

    key: str
    code: str
    holder: str
    kind: str
    snippet: str
    prefix: str = ""
    number: str = ""
    start: int = -1
    end: int = -1

    @property
    def lookup_variants(self) -> list[str]:
        """Spellings to try in Genesys (``G2333``, ``G 2333``, ``G-2333``), canonical first.

        For a DOI written without its check symbol, every possible symbol is tried.
        """
        if self.kind == DOI_KIND:
            base = doi_search_form(self.code)
            return list(dict.fromkeys([self.code, base, *(f"{base}{symbol}" for symbol in DOI_CHECK_SYMBOLS)]))

        if not self.prefix:
            return [self.code]

        variants = [self.code, f"{self.prefix}{self.number}", f"{self.prefix} {self.number}", f"{self.prefix}-{self.number}"]
        return list(dict.fromkeys(variants))


def normalise_doi(text: str) -> str | None:
    """Accession DOI found in ``text`` (``https://doi.org/10.18730/k0za~`` -> ``10.18730/K0ZA~``)."""
    match = _DOI.search(text or "")
    if not match:
        return None
    return f"{ACCESSION_DOI_PREFIX}{match['suffix'].upper()}{match['check']}"


def doi_search_form(doi: str) -> str:
    """DOI without its check symbol: OpenAlex does not index ``~`` and friends."""
    return doi.rstrip(DOI_CHECK_SYMBOLS)


def doi_key(doi: str) -> str:
    """Merge key of a DOI mention (never equal to an accession number key)."""
    return f"DOI:{doi_search_form(doi).upper()}"


def normalise_key(code: str) -> str:
    """Spelling-independent key of a code (upper case, no spaces, no-break spaces or hyphens)."""
    return re.sub(r"[\s\u00a0\-]", "", code).upper()


def find_codes(text: str, genus: str | None = None) -> list[CodeMention]:
    """Find every accession code in a text.

    Args:
        text: Abstract or full text.
        genus: Genus of the request; only the code families used for it are
            searched. ``None`` searches every family.

    Returns:
        One mention per occurrence, in reading order (duplicates kept so the
        caller can count them; use :attr:`CodeMention.key` to merge).
    """
    if not text:
        return []

    found: list[tuple[int, CodeMention]] = []

    genus = genus.split()[0].capitalize() if genus and genus.strip() else None

    for pattern, regex in _COMPILED:
        if not pattern.applies_to(genus):
            continue

        labelled = _prefixes_used_as_labels(text, pattern)

        for match in regex.finditer(text):
            # "G2, G6, G13 ... G105" numbers the entries of a trial: skip the short ones.
            if match["prefix"] in labelled and len(match["number"]) <= LABEL_MAX_DIGITS:
                continue

            number = f"{match['number']}{match['suffix'] or ''}"
            code = f"{match['prefix']}{pattern.separator}{number}"
            found.append((match.start(), CodeMention(
                key=normalise_key(code),
                code=code,
                holder=pattern.holder,
                kind=pattern.kind,
                snippet=_snippet(text, match.start(), match.end()),
                prefix=match["prefix"],
                number=number,
                start=match.start(),
                end=match.end(),
            )))

    # DOIs name one accession whatever the crop.
    for match in _DOI.finditer(text):
        doi = f"{ACCESSION_DOI_PREFIX}{match['suffix'].upper()}{match['check']}"
        found.append((match.start(), CodeMention(
            key=doi_key(doi), code=doi, holder="accession DOI", kind=DOI_KIND,
            snippet=_snippet(text, match.start(), match.end()),
            start=match.start(), end=match.end(),
        )))

    found.sort(key=lambda item: item[0])
    return [mention for _, mention in found]


def _prefixes_used_as_labels(text: str, pattern: CodePattern) -> set[str]:
    """Prefixes of ``pattern`` that the text uses with 1-2 digit numbers (entry labels)."""
    labelled: set[str] = set()

    for prefix in pattern.prefixes:
        short = re.findall(rf"(?<![A-Za-z0-9]){re.escape(prefix)}[ \u00a0\-]?\d{{1,2}}(?![A-Za-z0-9])", text)

        if len(short) >= LABEL_USES:
            labelled.add(prefix)

    return labelled


def _snippet(text: str, start: int, end: int) -> str:
    """Words around a match, with ellipses where the text was cut."""
    left = max(start - SNIPPET_CHARS, 0)
    right = min(end + SNIPPET_CHARS, len(text))
    piece = text[left:right]

    # Do not start or end in the middle of a word.
    if left > 0 and " " in piece:
        piece = piece.split(" ", 1)[1]
    if right < len(text) and " " in piece:
        piece = piece.rsplit(" ", 1)[0]

    prefix = "..." if left > 0 else ""
    suffix = "..." if right < len(text) else ""
    return f"{prefix}{' '.join(piece.split())}{suffix}"
