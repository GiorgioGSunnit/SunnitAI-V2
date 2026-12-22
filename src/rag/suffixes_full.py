"""79.19.40.55.1 (Repair 3, ARTICLE_SUFFIXES_FULL, default false): the one list of an article number's latin suffixes
every reader of article numbers shares with the switch on -- bis to octiesdecies, «novies» and «nonies» both, read as
«nonies» (article_suffix.normalize_number writes it so), longest first in a pattern. On 79.19.40.55 each reader kept a
list of its own, most stopping at «decies» and spelling «novies» only: «art. 21-nonies l. 241/1990» was read as art.
21, «2-undecies» as art. 2. With the switch off each reader keeps its own list, as on .55. The scripts may read the
full list always (FULL, ALT, position, canonical)."""
import re
from typing import Any

FLAG = "ARTICLE_SUFFIXES_FULL"
# in order: bis (2) to octiesdecies (18) -- position 1 for bis
ORDER = ("bis", "ter", "quater", "quinquies", "sexies", "septies", "octies", "nonies", "decies", "undecies",
         "duodecies", "terdecies", "quaterdecies", "quinquiesdecies", "sexiesdecies", "septiesdecies", "octiesdecies")
SPELLINGS = {"novies": "nonies"}            # another spelling: read as the canonical one
FULL = ORDER + tuple(SPELLINGS)
# longest first, so «ter» never wins over «terdecies» nor «quater» over «quaterdecies»
ALT = "|".join(sorted(FULL, key=len, reverse=True))
_NOVIES_RE = re.compile(r"(?<![a-z])novies(?![a-z])", re.IGNORECASE)


def on() -> bool:
    from .feature_flags import enabled
    return enabled(FLAG, False)


def canonical(suffix: Any) -> str:
    """A suffix as the full list reads it: lower case, «novies» -> «nonies»."""
    s = str(suffix or "").strip().lower()
    return SPELLINGS.get(s, s)


def position(suffix: Any) -> int:
    """A suffix's place: 1 for bis ... 17 for octiesdecies («novies» as «nonies»); 0 for none or one not listed."""
    s = canonical(suffix)
    return ORDER.index(s) + 1 if s in ORDER else 0


def canonical_text(text: Any) -> str:
    """A number as text with «novies» written «nonies» («21-novies» -> «21-nonies»)."""
    return _NOVIES_RE.sub("nonies", str(text or ""))
