"""Does a paper state that an accession is tolerant or resistant to the trait asked?

Rules applied to the sentence that names the accession (no language model):

1. The sentence is cut out of the abstract or full text (abbreviations such as
   ``et al.``, ``cv.`` or ``P. vulgaris`` do not end a sentence) and split into
   clauses at ``;``, ``whereas``, ``while``, ``but``, ``however``, ``although``.
2. Cues are found in the accession's clause: positive (``resistant``,
   ``tolerant``, ``immune``, ``source of resistance``, ``less affected``...),
   negative (``susceptible``, ``sensitive``, ``not resistant``, ``lack of
   tolerance``...) and neutral (``screened for resistance``, ``evaluated for
   tolerance``: the trait was tested, not stated). The cue nearest to the
   accession decides.
3. The trait is read in that sentence, then the sentence before it, then the paper
   title. Trait words come from the request (``drought`` also matches ``water
   deficit``, ``anthracnose`` also ``Colletotrichum``...).

Labels, from strongest to weakest: :data:`STATED`, :data:`STATED_SUSCEPTIBLE`,
:data:`STATED_OTHER_TRAIT`, :data:`MENTIONED`, :data:`NOT_CLASSIFIED` (no text
to read: matches of the OpenAlex full-text index). A paper gets the strongest
label of all its sentences naming the accession.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from skills.literature_search.crops import CROP_GENERA

STATED = "stated tolerant/resistant"
STATED_SUSCEPTIBLE = "stated susceptible"
STATED_OTHER_TRAIT = "tolerant/resistant, other trait"
MENTIONED = "mentioned only"
NOT_CLASSIFIED = "not classified (no text)"
LABELS: tuple[str, ...] = (STATED, STATED_SUSCEPTIBLE, STATED_OTHER_TRAIT, MENTIONED, NOT_CLASSIFIED)
RANK: dict[str, int] = {label: len(LABELS) - index for index, label in enumerate(LABELS)}

# Characters kept around the accession when a sentence is very long (tables).
SENTENCE_CHARS = 250

# Trait words of the request and the words that also express them in papers.
TRAIT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "drought": ("drought", "water deficit", "water-deficit", "water stress", "water-stress", "dry season", "terminal stress"),
    "heat": ("heat", "high temperature", "high-temperature", "thermotoleran"),
    "cold": ("cold", "chilling", "frost", "low temperature", "low-temperature", "freezing"),
    "salinity": ("salinity", "salt", "saline", "sodicity", "nacl"),
    "aluminium": ("aluminium", "aluminum", "acid soil", "soil acidity", "al toxicity"),
    "flooding": ("flooding", "waterlogging", "submergence", "anoxia"),
    "phosphorus": ("phosphorus", "low p ", "p deficiency", "p-deficien"),
    "nitrogen": ("nitrogen", "low n ", "n deficiency"),
    "anthracnose": ("anthracnose", "colletotrichum", "lindemuthianum"),
    "angular leaf spot": ("angular leaf spot", "pseudocercospora", "phaeoisariopsis", "griseola"),
    "rust": ("rust", "uromyces", "puccinia"),
    "bacterial blight": ("bacterial blight", "common bacterial blight", "xanthomonas", "halo blight", "pseudomonas"),
    "mosaic": ("mosaic", "bcmv", "bcmnv", "bgymv", "golden yellow", "potyvirus", "begomovirus"),
    "virus": ("virus", "viral", "mosaic"),
    "root rot": ("root rot", "fusarium", "pythium", "rhizoctonia", "macrophomina"),
    "fusarium": ("fusarium", "wilt"),
    "white mold": ("white mold", "white mould", "sclerotinia"),
    "powdery mildew": ("powdery mildew", "erysiphe", "blumeria"),
    "downy mildew": ("downy mildew", "peronospora", "plasmopara"),
    "blast": ("blast", "magnaporthe", "pyricularia"),
    "late blight": ("late blight", "phytophthora"),
    "bruchid": ("bruchid", "zabrotes", "acanthoscelides", "callosobruchus", "weevil", "storage pest"),
    "whitefly": ("whitefly", "whiteflies", "bemisia"),
    "aphid": ("aphid", "aphis"),
    "insect": ("insect", "pest", "herbivor"),
    "striga": ("striga", "witchweed"),
    "nematode": ("nematode", "meloidogyne", "heterodera"),
    "disease": ("disease", "pathogen", "infection"),
}
# Request words that are not traits.
_NOT_TRAITS = {
    "resistance", "resistant", "tolerance", "tolerant", "tolerate", "stress", "stresses", "accession", "accessions",
    "germplasm", "genotype", "genotypes", "landrace", "landraces", "variety", "varieties", "cultivar", "cultivars",
    "line", "lines", "reported", "report", "study", "studies", "paper", "papers", "screening", "evaluation",
    "response", "responses", "common", "wild", "source", "sources", "improved", "breeding", "genebank", "under",
    "with", "from", "that", "this", "were", "have", "high", "using", "plant", "plants", "crop", "crops", "seed",
    "seeds", "open", "access", "published", "species", "genetic", "diversity",
}
_CROP_WORDS = {word for name in CROP_GENERA for word in name.split()} | {genus.lower() for genus in CROP_GENERA.values()}

# Cues, by priority: an earlier pattern owns its span (a "not resistant" span is
# not read again as "resistant").
_POSITIVE_WORD = r"(?:resistan\w*|toleran\w*|immun\w*)"
_NEGATIVE_WORD = r"(?:susceptib\w*|sensitiv\w*|affected|damaged)"
_GAP = r"(?:[\w()/-]+[\s-]+){0,3}?"
_ADJECTIVE = r"(?:resistant|tolerant|immune|tolerated)"
_NOUN = r"(?:resistance|tolerance|immunity)\w*"
# Words that attribute the trait to the accession: "source of", "carries", "showed high".
_HOLDS = (r"(?:sources?\s+of|show\w*|exhibit\w*|display\w*|carr(?:y|ies|ied|ying|ier|iers)|possess\w*|confer\w*"
          r"|harbou?r\w*|express\w*|ha[ds]|having|have|provid\w*|contribut\w*|good|high|higher|highest|complete"
          r"|strong|durable|broad|excellent|partial|moderate|its|their)")
_CUES: tuple[tuple[str, re.Pattern[str]], ...] = tuple((kind, re.compile(pattern, re.IGNORECASE)) for kind, pattern in (
    # Tested, not stated: "screened for anthracnose resistance".
    ("neutral", rf"\b(?:screen\w*|evaluat\w*|test\w*|assess\w*|phenotyp\w*|inoculat\w*|characteri[sz]\w*|challeng\w*)"
                rf"\s+{_GAP}(?:for|to|against)\s+{_GAP}{_POSITIVE_WORD}"),
    ("neutral", rf"\b{_POSITIVE_WORD}\s+(?:was|were|is|are)\s+(?:evaluat|assess|test|screen|studi|measur)\w*"),
    ("neutral", r"\b(?:variation|segregat\w*|mapping|differ\w*|range[ds]?)\s+(?:\w+\s+){0,2}?in\s+" + _POSITIVE_WORD),
    ("negative", rf"\b(?:not|non|no|nor|never|lack(?:ed|s|ing)?\s+(?:of\s+)?|without|absence\s+of)[\s-]+{_GAP}{_POSITIVE_WORD}"),
    ("negative", r"\bintoleran\w*"),
    ("positive", rf"\b(?:not|non|less|least|lower|lowest|low|reduced|little|un)[\s-]*{_GAP}{_NEGATIVE_WORD}"),
    ("negative", r"\b(?:susceptib\w*|sensitiv\w*|(?:most|highly|severely|strongly|heavily)\s+(?:affected|damaged|infected))"),
    # The noun counts when something holds it: "source of resistance", "carries ... resistance".
    ("positive", rf"\b{_HOLDS}[\s-]+(?:[\w()/-]+[\s-]+){{0,6}}?{_NOUN}"),
    ("positive", rf"\b{_ADJECTIVE}\b"),
    ("positive", r"\b(?:donors?|carriers?)\b"),
    ("positive", r"\b(?:lowest|low|lower)\s+(?:disease\s+)?(?:severity|incidence|scores?|damage|infestation)"),
    # Alone, the noun is the paper's topic ("association with anthracnose resistance").
    ("neutral", rf"\b{_NOUN}"),
))
_CLAUSE_BREAK = re.compile(r";|\b(?:whereas|while|but|however|although|though|unlike|in contrast)\b", re.IGNORECASE)
# Words before a period that do not end a sentence.
_ABBREVIATIONS = {
    "al", "cv", "cvs", "eg", "e.g", "ie", "i.e", "spp", "sp", "ssp", "subsp", "var", "fig", "figs", "vs", "ca",
    "approx", "no", "nos", "acc", "accs", "f", "pv", "tab", "ref", "refs", "resp", "viz", "etc", "c.f", "cf",
}
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


@dataclass(frozen=True)
class TraitTerms:
    """Trait words looked for near the accession.

    Attributes:
        traits: Traits recognised in the request (``drought``, ``anthracnose``).
        terms: Words that express them in papers (empty: any trait counts).
    """

    traits: tuple[str, ...] = ()
    terms: tuple[str, ...] = ()

    def found_in(self, text: str) -> bool:
        """Whether the text names the trait (always true without trait words)."""
        if not self.terms:
            return True
        lowered = f" {text.lower()} "
        return any(re.search(rf"(?<![a-z]){re.escape(term)}", lowered) for term in self.terms)


def trait_terms(query: str | None) -> TraitTerms:
    """Trait words of a request: known traits with their synonyms, else its content words.

    ``"common bean anthracnose resistance"`` -> anthracnose (+ Colletotrichum...);
    ``"Phaseolus vulgaris zinc"`` -> zinc. No trait word: any trait counts.
    """
    text = f" {' '.join(str(query or '').lower().split())} "
    traits: list[str] = []
    terms: list[str] = []

    # Longest names first: "angular leaf spot" before "spot", "root rot" before "rot".
    for trait in sorted(TRAIT_SYNONYMS, key=len, reverse=True):
        words = (trait, *TRAIT_SYNONYMS[trait])
        if any(re.search(rf"(?<![a-z]){re.escape(word.strip())}", text) for word in words):
            if not any(trait in TRAIT_SYNONYMS[known] for known in traits):
                traits.append(trait)
            terms.extend(word for word in words if word not in terms)

    if traits:
        return TraitTerms(tuple(traits), tuple(terms))

    # Unknown trait: the request's own words, minus crops, scientific names and generic words.
    words = re.findall(r"[a-z][a-z-]{3,}", text)
    content = []
    for index, word in enumerate(words):
        after_genus = index > 0 and words[index - 1] in _CROP_WORDS
        if word not in _NOT_TRAITS and word not in _CROP_WORDS and not after_genus:
            content.append(word)
    return TraitTerms(tuple(content), tuple(dict.fromkeys(content)))


def asks_for_trait(query: str | None) -> bool:
    """Whether the request is about tolerance or resistance ("anthracnose resistance")."""
    return bool(re.search(r"resistan|toleran|immun|tolerate", str(query or ""), re.IGNORECASE))


def classify_mention(text: str, start: int, end: int, traits: TraitTerms, title: str = "") -> tuple[str, str]:
    """Label one mention of an accession.

    Args:
        text: Abstract or full text.
        start: Start of the accession in ``text``.
        end: End of the accession in ``text``.
        traits: Trait words of the request.
        title: Title of the paper (may name the trait for the whole paper).

    Returns:
        ``(label, sentence)``: one of :data:`LABELS` (never ``NOT_CLASSIFIED``) and
        the sentence that supports it.
    """
    sentence_start, sentence_end, previous = _sentence_bounds(text, start, end)
    sentence = text[sentence_start:sentence_end]
    clause_start, clause_end = _clause_bounds(sentence, start - sentence_start, end - sentence_start)
    clause = sentence[clause_start:clause_end]
    kind = _nearest_cue(clause, start - sentence_start - clause_start, end - sentence_start - clause_start)
    shown = _trim(sentence, start - sentence_start, end - sentence_start)

    if kind is None or kind == "neutral":
        return MENTIONED, shown

    # The nearest text naming a trait decides: the sentence, the one before, the title.
    # "tolerant to drought" in an anthracnose request is another trait; a bare
    # "was resistant" with no trait anywhere refers to the paper's subject.
    on_trait = True
    for context in (sentence, previous, title):
        if traits.terms and traits.found_in(context):
            break
        if _names_other_trait(context, traits):
            on_trait = False
            break

    if kind == "positive":
        return (STATED if on_trait else STATED_OTHER_TRAIT), shown

    return (STATED_SUSCEPTIBLE if on_trait else MENTIONED), shown


def stronger(first: str, second: str) -> bool:
    """Whether label ``first`` is stronger evidence than ``second``."""
    return RANK.get(first, 0) > RANK.get(second, 0)


def _sentence_bounds(text: str, start: int, end: int) -> tuple[int, int, str]:
    """Start and end of the sentence holding ``text[start:end]``, and the sentence before it."""
    boundaries = [0]
    for match in _SENTENCE_END.finditer(text):
        word = re.search(r"(\S+)[.!?]$", text[:match.start()])
        token = (word.group(1) if word else "").lower().strip("([")
        # "et al.", "cv.", "P. vulgaris", "1." (list numbering inside a table) do not end a sentence.
        if token in _ABBREVIATIONS or len(token) == 1:
            continue
        boundaries.append(match.end())
    boundaries.append(len(text))

    for index in range(len(boundaries) - 1):
        if boundaries[index] <= start < boundaries[index + 1]:
            sentence_end = max(boundaries[index + 1], end)
            previous = text[boundaries[index - 1]:boundaries[index]] if index > 0 else ""
            return boundaries[index], sentence_end, previous

    return 0, len(text), ""


def _names_other_trait(sentence: str, traits: TraitTerms) -> bool:
    """Whether the sentence names a known trait that is not the one asked."""
    if not traits.terms:
        return False
    lowered = f" {sentence.lower()} "
    return any(
        re.search(rf"(?<![a-z]){re.escape(term.strip())}", lowered)
        for trait, words in TRAIT_SYNONYMS.items() if trait not in traits.traits
        for term in (trait, *words) if term not in traits.terms
    )


def _clause_bounds(sentence: str, start: int, end: int) -> tuple[int, int]:
    """Start and end of the clause holding the accession (breaks inside parentheses are ignored)."""
    flat = re.sub(r"\([^()]*\)", lambda match: " " * len(match.group()), sentence)
    clause_start, clause_end = 0, len(sentence)
    for match in _CLAUSE_BREAK.finditer(flat):
        if match.end() <= start:
            clause_start = match.end()
        elif match.start() >= end:
            clause_end = match.start()
            break
    return clause_start, clause_end


def _nearest_cue(clause: str, start: int, end: int) -> str | None:
    """Kind of the cue nearest to the accession in its clause (``None`` without cue)."""
    taken: list[tuple[int, int, str]] = []

    for kind, pattern in _CUES:
        for match in pattern.finditer(clause):
            if any(match.start() < right and left < match.end() for left, right, _ in taken):
                continue
            taken.append((match.start(), match.end(), kind))

    if not taken:
        return None

    def distance(span: tuple[int, int, str]) -> int:
        left, right, _ = span
        return start - right if right <= start else max(left - end, 0)

    return min(taken, key=distance)[2]


def _trim(sentence: str, start: int, end: int) -> str:
    """The sentence, cut around the accession when it is very long."""
    left = max(start - SENTENCE_CHARS, 0)
    right = min(end + SENTENCE_CHARS, len(sentence))
    piece = " ".join(sentence[left:right].split())
    return f"{'...' if left else ''}{piece}{'...' if right < len(sentence) else ''}"
