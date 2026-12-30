"""One article's text, read the same way by every path: the chat's cross-references
(nodes/retrieval.py), issue spotting, the strategy's code lookups (defensive_generation.
_fetch_articles) and the strategy's rows from searches (fill_texts).

The corpus stores an article several ways (scripts/article_sections.py on prod, 1 Nov). The Sections of type "Articolo"
hold the whole article in order, lists included, cut every ~4000 characters: "61"+"61_1", "582_3"+"582_3_1", "177_9". The
others are partial copies: "N.0.0" a list's opening line or only its date in force ("In vigore dal 11 dicembre 2021"),
"N.k.0" its commi or list items, a bare "N" of another type (or "N_j") one item. The rule, for article N (choose_text):
  1. the "Articolo" chunks that open like the article (N.0.0's first words, else its first comma), joined in suffix
     order (chunks are not on NEXT) with any overlap at a join removed, anything before the opening dropped ("casi
     particolari (1) (6) Chiunque...": the end of a rubrica);
  2. with none: N.0.0, then the bare N, N_j and N.k.0 pieces in NEXT order (else in name order), a piece another holds
     left out. N.k, N.k_j, N.k.2019 are notes and duplicates: never read;
  3. PDF page numbers and editorial notes removed, these as blocks (strip_page_numbers, strip_notes); markers alone left: "(abrogato)" if repealed, else the text
     as it stood.
The row returned keeps the canonical Section ("N.0.0", else "N") with that text in plain_text. An article with neither
keeps its dot fragments ("N.1", "N.2"), the first 3.
"""

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

IN_FORCE_RE = re.compile(r"\s*(?:in vigore dal\s+\d{1,2}\s+\w+\s+\d{4}\.?\s*)+", re.IGNORECASE)
CHUNK_MIN = 3900          # the BE cuts at 4000: a shorter Section is not followed by a chunk of its own
OPENING_WORDS = 6
OPENING_WITHIN = 300
_NUMBER_RE = re.compile(r"^(\d+(?:-[a-z]+)?)(?:\.|$)", re.IGNORECASE)
_CHUNK_RE = re.compile(r"^(.*)_(\d+)$")

# How an editorial note opens: "(3) Comma così modificato", "(1) Articolo inserito", "(2) Le parole: ...", "(1) La Corte
# costituzionale". A bare "(2)" proves nothing: art. 589 has "...psicotrope.] (2) Nel caso di morte", real text.
_NOTE_HEAD = (r"(?:(?:Comma|Commi|Articolo|Articoli|Numero|Numeri|Lettera|Lettere|Rubrica|Periodo|Capo|Sezione|Titolo|Libro|"
              r"Alinea|Paragrafo|Intestazione|Denominazione|La\s+punteggiatura)\s+(?:[a-zà-ü]+\s+){0,3}?(?:modificat|aggiunt|inserit|abrogat|sostituit|soppress|rinumerat|"
              r"introdott|dichiarat|corrett)|[Ll][ae]\s+parol[ae]\s*[:«\"“]|Le\s+originarie\s+parole|La\s+Corte\s+[Cc]ost|"
              r"I\s+(?:Capi|Titoli|Commi|Numeri|Articoli)\b[^.]{0,60}?stat[ie]\b|"
              r"Il\s+previgente\s+(?:Capo|Titolo|Libro|Sezione|comma|articolo|testo)|"
              r"(?:(?:Successivamente|Infine),\s+)?(?:[Ii]l\s+presente|[Qq]uesto|[Tt]ale|[Ll]a\s+presente|[Qq]uesta)\s+"
              r"(?:comma|articolo|lettera|numero|rubrica|capo|periodo|sezione|titolo)\s+[^.]{0,40}?"
              r"(?:stat[oa]|modificat|aggiunt|inserit|abrogat|sostituit)|L['’]articolo\s+che\s+recitava|Il\s+comma\s+che\s+recitava|"
              r"A\s+norma\s+dell|Vedi\b)")
# After a "(n)", any subject of an amendment: "(2) La misura è stata così modificata dall'art.".
_NOTE_ACT = r"[A-ZÀ-Ü][^.\n]{0,120}?(?:(?:è|sono)\s+stat[oaie]\s+)?così\s+\w+\s+dal|[A-ZÀ-Ü][^.\n]{0,120}?(?:è|sono)\s+stat[oaie]\s+\w+\s+dal"
# Only after a "(n)": comments on the article rather than amendments (card review 2: 582 c.p., 640 c.p.).
_NOTE_COMMENT = (r"Al\s+reato\s+previsto|La\s+condanna\s+per\s+il\s+delitto|Nel\s+presente\s+articolo|"
                 r"Per\s+l['’]aumento\s+della\s+pena|[A-ZÀ-Ü][^.\n]{0,40}?\s+risulta\s+così|Il\s+precedente\s+comma")
_NOTE_RE = re.compile(rf"(?:(?<=\s)|^)\((\d{{1,3}})\)\s+(?={_NOTE_HEAD}|{_NOTE_ACT}|{_NOTE_COMMENT})|^(?={_NOTE_HEAD})", re.MULTILINE)
# Any "(n) Sentence": a note only if its marker was already used and nothing real follows (_next_note).
_MARKED_RE = re.compile(r"(?:(?<=\s)|^)\((\d{1,3})\)\s+(?=[A-ZÀ-Ü])", re.MULTILINE)
_MARKER_RE = re.compile(r"\((\d{1,3})\)")

# A PDF page number left in the text ("determina i 37 tempi": page 37 fell inside the sentence). A number in a law is
# far likelier to be real, so one goes only with neither side able to take it: never after a word that governs a number
# ("comma 2", "L. 69") nor before a unit, a month or a function word ("30 giorni", "5 ottobre", "12 del"). Some page
# numbers stay, by design: article_text_compare.py lists every one removed. Measured on the PDFs: tests.
_NUMBER_BEFORE = frozenset(
    "art artt articolo articoli comma commi n nn numero numeri lett lettera lettere l legge leggi d dl lgs d.lgs d.l d.p.r "
    "d.m r.d r.d.l dpr decreto legislativo sentenza uff g.u euro lire entro oltre almeno fino sino per di da a al ai dal dai "
    "del dei degli dagli sui su tra fra e o ed od meno più circa pari il la lo l' le gli un una ogni nel nei allegato "
    "tabella pag pagina punto paragrafo capo titolo libro sez sezione cap parte anni anno mesi mese giorni giorno ore".split())
_NUMBER_AFTER = frozenset(
    "giorni giorno mesi mese anni anno ore ora minuti settimane settimana gennaio febbraio marzo aprile maggio giugno luglio "
    "agosto settembre ottobre novembre dicembre euro lire per percento volte bis ter quater quinquies sexies septies octies "
    "novies decies e o ed od a ad al alla allo ai alle del della dello dei delle degli di da dal dalla dai dalle con che non "
    "è sono ha hanno si può possono il la lo i le gli un una uno comma commi articolo articoli art lettera lettere ovvero "
    "oppure ma se in nel nella su sul sulla persone membri metri chilometri ettari grammi litri unità dipendenti lavoratori "
    "soci componenti giudici testimoni parti figli anche quando come c.p c.p.p c.c c.p.c".split())
_PAGE_CANDIDATE_RE = re.compile(r"(?<=\s)\d{1,3}(?=\s)")
_PAGE_LINE_RE = re.compile(r"(?m)^[ \t]*\d{1,3}[ \t]*$")


def _is_page_number(text: str, match: re.Match) -> bool:
    before, after = text[max(0, match.start() - 60):match.start()].split()[-1:], text[match.end():match.end() + 60].split()[:1]
    if not before or not after:
        return False
    word, following = before[0], after[0].strip(",.;:)»”").lower()
    bare = re.split(r"['’]", word.strip("(«“,.;:").lower())[-1]
    if bare in _NUMBER_BEFORE or re.search(r"\d", word) or re.search(r"\d", following):
        return False
    if word[-1] in ".;:" and after[0][0].isupper():            # between two sentences; under 10, a comma without its dot
        return len(bare) > 3 and int(match.group()) >= 10
    return (word[-1].isalpha() and after[0][0].islower() and len(following) > 2 and following.isalpha()
            and following not in _NUMBER_AFTER)


def page_numbers(text: Optional[str]) -> List[Tuple[int, int]]:
    """(start, end) of each page number in the text: alone on a line (a column of numbers is a table), or inside it."""
    text = text or ""
    lines = list(_PAGE_LINE_RE.finditer(text))
    found = [(m.start(), m.end()) for i, m in enumerate(lines)
             if not (i and lines[i - 1].end() + 1 == m.start()) and not (i + 1 < len(lines) and m.end() + 1 == lines[i + 1].start())]
    found += [(m.start(), m.end()) for m in _PAGE_CANDIDATE_RE.finditer(text) if _is_page_number(text, m)
              and not any(a <= m.start() < b for a, b in found)]
    return sorted(found)


def strip_page_numbers(text: Optional[str]) -> str:
    text = text or ""
    for start, end in reversed(page_numbers(text)):
        tail = text[end:].lstrip(" \t") if text[start - 1:start] in (" ", "\t", "\n") else text[end:]
        text = text[:start] + tail
    return re.sub(r"\n{3,}", "\n\n", text)
_ABROGATED_NOTE_RE = re.compile(r"[^.]{0,90}?\babrogat", re.IGNORECASE)
# Nothing but markers: "(1)", "(…) (1) (1)". What is left of an article whose whole body was a note.
_MARKERS_ONLY_RE = re.compile(r"^(?:\(\d{1,3}\)|\((?:…|\.\.\.)\)|[\s\[\].,;:])*$")
_COMMA_NUMBER_RE = re.compile(r"(?:^|(?<=\s))(\d{1,2})\.\s+[A-ZÀ-Ü]")


def in_force_only(text: Optional[str]) -> bool:
    match = IN_FORCE_RE.match(text or "")
    return bool(match) and match.end() == len(text or "")


def clause_cut(text: str, chars: int) -> str:
    """text within chars, ended only where a clause ends and marked "[…]": a quote that stops on "... quando consta
    mediante" says something else, and the writer repeats it. No clause end in reach: on to the next one, past the budget;
    a text with no punctuation left, whole up to twice the budget, else to its last whole word."""
    if len(text) <= chars:
        return text
    head = text[:chars]
    if " " not in head:
        return head
    stops = [m.end() - 1 for m in re.finditer(r"[.;:](?=\s)", head)]
    pauses = [m.start() for m in re.finditer(r",(?=\s)", head)]
    for found in (stops, pauses):
        if found and found[-1] >= chars // 3:
            return f"{text[:found[-1] + (found is stops)].rstrip()} […]"
    ahead = re.search(r"[.;:,](?=\s)", text[chars:])
    if ahead:
        return f"{text[:chars + ahead.end()].rstrip(' ,')} […]"
    if len(text) <= 2 * chars:
        return text
    return head.rsplit(" ", 1)[0].rstrip() + " […]"


# v60c: an article the code no longer has -- its text is the abrogation («(abrogato)», «Articolo abrogato da …»,
# «L'articolo è stato abrogato …»); a comma abrogated inside a live article is not one
_ABROGATED_WHOLE_RE = re.compile(r"^\W*(?:\[\d+\]\s*)*\(?\s*abrogat[oa]\s*\)?\W*$", re.IGNORECASE)
_ABROGATED_ARTICLE_RE = re.compile(r"\b(?:l['’]\s*)?(?:articolo|art\.)\s+(?:è\s+stato\s+|e'\s+stato\s+)?abrogat[oa]\b",
                                   re.IGNORECASE)


# v79.6 (item 3): a repeal stated by the text -- the whole text a repeal reference («abrogato dall'art. 3 della L. 15/1968»,
# «soppresso», «Articolo abrogato da …»), or a repeal note at its head followed by the old text («[Abrogato dall'art. 12
# …] Il testo previgente …»); a comma abrogated inside a live article is neither
_REPEAL_HEAD_RE = re.compile(r"^\W*(?:\[\d+\]\s*)*[\[(]?\s*(?:(?:l['’]\s*)?(?:articolo|art\.)\s+(?:è\s+stato\s+|e'\s+stato\s+|è\s+)?)?"
                             r"(abrogat[oa]|soppress[oa])\b", re.IGNORECASE)
_REPEAL_REF_RE = re.compile(r"\b(?:dal(?:l['’]|la|lo)?|da|ad\s+opera\s+de\w*|per\s+effetto\s+de\w*|a\s+norma\s+de\w*|"
                            r"ai\s+sensi\s+de\w*|con)\b|\bart(?:t|icol[oi])?\.?|\b(?:comma|co\.|n\.|num\.|lett\.)|\b(?:legge|"
                            r"l\.|d\.\s?lgs\.?|d\.\s?l\.|d\.\s?p\.\s?r\.|r\.\s?d\.|decreto(?:\s+legislativo|\s+legge|\s+del\s+"
                            r"presidente\s+della\s+repubblica)?|regio\s+decreto|testo\s+unico)|\b\d+(?:-\w+)?\b|\b(?:gennaio|"
                            r"febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|dicembre)\b|"
                            r"\b(?:del|della|dei|delle|di|il|la|lo|l['’]|e|a\s+decorrere)\b|\bsentenza\s+della\s+corte\s+"
                            r"costituzionale\b", re.IGNORECASE)
_REPEAL_NOTE_RE = re.compile(r"^\W*[\[(]?\s*((?:(?:l['’]\s*)?(?:articolo|art\.)\s+(?:è\s+stato\s+|è\s+)?)?(?:abrogat[oa]|"
                             r"soppress[oa])[^\])\n]{0,160}?)(?:[\])]|\.(?=\s+[A-ZÀ-Ü][a-zà-ü]{2})|\.?\s*$)", re.IGNORECASE)


# 79.19.40.83 (1, REPEAL_READ): a note that repeals the whole article, wherever it sits -- in any stored Section of
# the article, its marker on the heading or nowhere. Its subject is the article itself: «(2) Articolo abrogato dall'…»,
# «Articolo soppresso», «L'articolo è stato abrogato», «L'articolo che recitava: "…" è stato abrogato dal …»,
# «L'articolo: "…" è stato abrogato», «L'art. che recitava …». A note on a part -- «Comma abrogato», «Il comma che
# recitava …», «Le parole … sono state abrogate», «Lettera soppressa», «Articolo così modificato … che ha abrogato il
# comma 2» -- has another subject and is never one; nor is «Articolo abrogato limitatamente al …», nor an old text
# «così sostituito». The note is kept as stored (spacing joined; the quoted old text, if any, shown as «…»).
REPEAL_FLAG = "REPEAL_READ"
REPEAL_STORED_KEY = "repeal_stored"
REPEAL_EVENT = "repeal_read"
_REPEAL_ADVERB = r"(?:(?:successivamente|poi|infine|quindi|espressamente|integralmente|interamente|da\s+ultimo)\s+)?"
_REPEAL_VERB = r"(?:abrogat[oa]|soppress[oa])\b"
_WHOLE_ARTICLE_RE = re.compile(r"(?<![\w'’])(?:Articolo|ARTICOLO)\s+" + _REPEAL_ADVERB + _REPEAL_VERB, re.IGNORECASE)
_WHOLE_SAID_RE = re.compile(r"(?<!\w)[Ll]['’]\s*(?:articolo|art\.)\s+(?:è|e'|fu|venne)\s+(?:stat[oa]\s+)?"
                            + _REPEAL_ADVERB + _REPEAL_VERB, re.IGNORECASE)
_WHOLE_QUOTED_RE = re.compile(r"(?<!\w)[Ll]['’]\s*(?:articolo|art\.)\s*(?:che\s+recitava\s*)?:", re.IGNORECASE)
_QUOTED_VERB_RE = re.compile(r"[”\"»]\s*(?:è|e'|fu|venne)\s+stat[oa]\s+(?:così\s+|successivamente\s+|poi\s+)?(\w+)",
                             re.IGNORECASE)
_BARE_VERB_RE = re.compile(r"\b(?:è|e'|fu|venne)\s+stat[oa]\s+(?:così\s+|successivamente\s+|poi\s+)?(\w+)", re.IGNORECASE)
_PART_ONLY_RE = re.compile(r".{0,40}?\b(?:limitatamente|nella\s+parte\s+in\s+cui|ad\s+eccezione|tranne|salvo\s+il\s+comma)",
                           re.IGNORECASE | re.DOTALL)
# A note ends at the next note, at a full stop before a word with a capital («… 7/2016. Art. 628.», «… 1989. In ogni
# caso …»; never «L. 9», «D.Lgs. 10», «lett. b)», «n. 114»), or at a closing bracket's line.
_NOTE_STOP_RE = re.compile(r"(?<=\s)\(\d{1,3}\)\s*(?=[A-ZÀ-Ü“\"])|\.\s+(?=[A-ZÀ-Ü][a-zà-ü]|[A-ZÀ-Ü]{3,}\b|§)"
                           r"|\][ \t]*\n")
_NOTE_MAX = 700
_ACT_RE = re.compile(r"(?:abrogat[oa]|soppress[oa])\b.*", re.IGNORECASE | re.DOTALL)


def repeal_read() -> bool:
    """79.19.40.83 (1): REPEAL_READ on."""
    from .feature_flags import enabled
    return enabled(REPEAL_FLAG)


def _note_from(text: str, start: int, verb_end: int) -> str:
    """The note opened at `start` (its repeal said by `verb_end`), as stored: to the next note, a line closing a
    sentence before a capital, or the end; at most _NOTE_MAX characters, cut on a word."""
    note = " ".join(text[start:_stop_end(text, verb_end)].split())
    if len(note) > _NOTE_MAX:
        note = note[:_NOTE_MAX].rsplit(" ", 1)[0] + " […]"
    return note.strip(" ]“”\"")


# What may follow an article's own note in its text: other notes, the PDF's page header and number, a heading of the
# code's structure («CAPO II - …», «Sezione III», «§ 3: …»). Anything else is another article's text: the note before it
# is that article's, not this one's (a Section of 628 c.p. holds «Art. 627. … (1) Articolo abrogato … Art. 628. Chiunque…»).
_PAGE_HEADER_RE = re.compile(r"Altalex\s+eBook\s*\|\s*Collana\s+Codici\s+Altalex\s*\d*", re.IGNORECASE)
_STRUCTURE_RE = re.compile(r"(?m)^[ \t]*(?:(?:CAPO|TITOLO|SEZIONE|LIBRO|PARTE|Capo|Titolo|Sezione|Libro|Parte)\b|§).*$")
_FLAT_STRUCTURE_RE = re.compile(r"(?:^|\s)(?:CAPO|TITOLO|SEZIONE|LIBRO|PARTE)\s+[IVXLC]+\b[^a-zà-ü]*")   # «CAPO II - DEL …»
_ARTICLE_HEAD_RE = re.compile(r"(?<![\w'’])Art\.\s*(\d+(?:-[a-z]+)?)\s*\.\s+(?=[A-ZÀ-Ü])")   # «Art. 627. Sottrazione …»
_TAIL_WORDS = 3
_TAIL_NOTE_RE = re.compile(rf"^[\s.\]]*\(\d{{1,3}}\)\s*(?:{_NOTE_HEAD}|{_NOTE_ACT}|{_NOTE_COMMENT}|[“\"])|^[\s.\]]*(?:{_NOTE_HEAD}|"
                           r"Per\s+l['’](?:applicabilità|efficacia|applicazione)|Successivamente|Cfr\.|Si\s+veda)")


def _closes_text(raw: str, end: int) -> bool:
    """Nothing of an article follows the note ending at `end`: what is left once the notes, page headers and the code's
    headings are out holds at most _TAIL_WORDS words."""
    tail = _STRUCTURE_RE.sub(" ", _PAGE_HEADER_RE.sub(" ", raw[end:]))
    tail = _FLAT_STRUCTURE_RE.sub(" ", tail)
    return len(re.findall(r"[A-Za-zÀ-ü]{2,}", " ".join(tail_text(tail)))) <= _TAIL_WORDS


def _stop_end(text: str, pos: int) -> int:
    """Where the note running at `pos` ends: past a full stop, before a «(n)» or a «]»; the text's end with none."""
    stop = _NOTE_STOP_RE.search(text, pos)
    if not stop:
        return len(text)
    return stop.start() + 1 if stop.group(0).startswith(".") else stop.start()


def tail_text(tail: str) -> List[str]:
    """The sentences of `tail` no note opens (_NOTE_STOP_RE's ends)."""
    kept, pos = [], 0
    for stop in list(_NOTE_STOP_RE.finditer(tail)) + [None]:
        end = (stop.start() + 1 if stop.group(0).startswith(".") else stop.start()) if stop else len(tail)
        if end <= pos:
            continue
        piece = tail[pos:end]
        if not _TAIL_NOTE_RE.match(piece):
            kept.append(piece)
        pos = end
    return kept



def _other_article_before(raw: str, start: int, number: str) -> bool:
    """An «Art. M.» heading of another article opens before the note at `start`, with none of this one's after it."""
    if not number:
        return False
    heads = [re.sub(r"[-\s]", "-", m.group(1).lower()) for m in _ARTICLE_HEAD_RE.finditer(raw, 0, start)]
    return bool(heads) and heads[-1] != number.lower()


_ACT_NAMED_RE = re.compile(r"\b(?:1[89]\d{2}|20\d{2})\b|/\d{4}\b|\bn\.\s*\d+")


def whole_repeal(text: Any, number: str = "", opening: Optional[re.Pattern] = None) -> str:
    """79.19.40.83 (1): the note in `text` that repeals the whole article, as stored ("" none) -- the note closes the
    text (_closes_text), names its act whole (a year or a number: a note a Section's cut leaves at «dall'art. 89,» is
    none), sits in no chunk the BE cut (CHUNK_MIN) and, given the article's number, under no other article's heading;
    given `opening` (the first words of the text read), it follows them with no heading of the code between, and a
    note quoting the old text («L'articolo che recitava: "…"») quotes this one's (the opening inside it). Not read on
    the switch: the callers ask under REPEAL_READ."""
    raw = str(text or "")
    if "brogat" not in raw.lower() and "oppress" not in raw.lower():
        return ""
    found: List[str] = []

    def own(start: int, verb_end: int) -> bool:
        end = _stop_end(raw, verb_end)
        if len(raw) >= CHUNK_MIN:       # a chunk the BE cut: what follows its end is unknown, the note may be another's
            return False
        if not _ACT_NAMED_RE.search(raw, verb_end, end) or not _closes_text(raw, end):
            return False
        if opening is not None:
            before = [m.start() for m in opening.finditer(raw) if m.start() <= start]
            if not before or _STRUCTURE_RE.search(raw, before[-1], start) \
                    or _FLAT_STRUCTURE_RE.search(raw, before[-1], start):   # a heading: the next article's note
                return False
        return not _other_article_before(raw, start, number)
    for m in list(_WHOLE_ARTICLE_RE.finditer(raw)) + list(_WHOLE_SAID_RE.finditer(raw)):
        if not _PART_ONLY_RE.match(raw, m.end()) and own(m.start(), m.end()):
            found.append(_note_from(raw, m.start(), m.end()))
    for m in _WHOLE_QUOTED_RE.finditer(raw):
        span = raw[m.end(): m.end() + 6000]
        verb = _QUOTED_VERB_RE.search(span) or (None if re.search(r"[“”\"«»]", span) else _BARE_VERB_RE.search(span))
        quoted_own = opening is None or any(m.start() - 3 <= o.start() <= m.end() + verb.start()
                                            for o in opening.finditer(raw)) if verb else False
        if verb and quoted_own and re.match(_REPEAL_VERB, verb.group(1), re.IGNORECASE) \
                and not _PART_ONLY_RE.match(span, verb.end()) and own(m.start(), m.end() + verb.end()):
            head = " ".join(raw[m.start():m.end()].split())
            tail = _note_from(raw, m.end() + verb.start(), m.end() + verb.end()).lstrip("”\"» ")
            found.append(f"{head} «…» {tail}")
    return _best_note(found)


def _best_note(notes: Sequence[str]) -> str:
    """The most complete of the notes: one naming its act's year or number first, then the longest."""
    notes = [n for n in notes if n]
    if not notes:
        return ""
    return max(notes, key=lambda n: (bool(re.search(r"\b(?:1[89]|20)\d{2}\b|\bn\.\s*\d+", n)), len(n)))


_STUB_WORDS = 25


def read_opening(read: Any) -> Optional[re.Pattern]:
    """79.19.40.83 (1): the first words of the text read, as a pattern -- None when that text cannot speak for the
    article: empty, a stub of at most _STUB_WORDS words, or the old text in square brackets (the publisher's mark of a
    repealed article)."""
    plain = " ".join(str(read or "").split())
    body = re.sub(r"^(?:\(\d{1,3}\)|\((?:…|\.\.\.|…+|\.+)\)|[\s(])*", "", plain)
    if len(re.findall(r"\w+", body)) <= _STUB_WORDS or body.startswith("["):
        return None
    # a note marker between the first words -- «(1)» stored, «(abrogato)» once strip_notes read it -- never counts
    found = re.findall(r"\w+", _OPENING_MARKER_RE.sub(" ", body))[:OPENING_WORDS]
    return re.compile(_OPENING_MARKER_GAP.join(map(re.escape, found)), re.IGNORECASE) if len(found) >= 3 else None


_OPENING_MARKER_RE = re.compile(r"\(\s*(?:\d{1,3}|abrogat[oa]|soppress[oa])\s*\)", re.IGNORECASE)
_OPENING_MARKER_GAP = r"(?:\W*\(\s*(?:\d{1,3}|abrogat[oa]|soppress[oa])\s*\))*\W+"


def stored_repeal(texts: Iterable[Any], number: str = "", read: Any = None) -> str:
    """79.19.40.83 (1): the whole-article repeal note the article's stored Section texts carry ("" none). With the text
    read speaking for the article (read_opening), a note counts only after its first words: a Section of 343 c.c. holds
    the end of 342-ter and its note before 343's own text, one of 2969 c.c. the implementing provisions."""
    opening = read_opening(read) if read is not None else None
    return _best_note([whole_repeal(t, number, opening) for t in texts])


def repeal_act(note: Any) -> str:
    """79.19.40.83 (1): a repeal note's act and date as stored, from its «abrogato»/«soppresso» on («abrogato dall'art.
    1, comma 1, lett. b), L. 9 agosto 2024, n. 114, a decorrere dal 25 agosto 2024»); "" none."""
    m = _ACT_RE.search(" ".join(str(note or "").split()))
    return m.group(0).rstrip(" .;,") if m else ""


def row_repeal_note(row: Dict[str, Any]) -> str:
    """79.19.40.83 (1): the row's repealing act and date -- its stored whole-article note (article_rows under
    REPEAL_READ), else what its text states (repeal_note)."""
    s = (row or {}).get("s") or {}
    if s.get(REPEAL_STORED_KEY):
        return repeal_act(s[REPEAL_STORED_KEY])
    return repeal_note(s.get("plain_text") or s.get("abstract") or "")


def repeal_kind(text: Any) -> str:
    """v79.6: «reference» -- the text is a repeal reference alone; «head_note» -- a repeal note opens a longer text;
    "" otherwise."""
    plain = " ".join(str(text or "").split())
    m = _REPEAL_HEAD_RE.match(plain)
    if not m:
        return ""
    rest = re.sub(r"[^\w\s]", " ", _REPEAL_REF_RE.sub(" ", re.sub(r"\(\d+\)", " ", plain[m.end():])))
    rest = re.sub(r"\b(?:lgs|p|r|d|l|n)\b", " ", rest, flags=re.IGNORECASE)
    return "reference" if len(rest.split()) <= 2 else "head_note"


def repeal_note(text: Any) -> str:
    """v79.6: the repeal as the text states it («abrogato dall'art. 1 del D.Lgs. 15 gennaio 2016, n. 7»), "" when none."""
    if repeal_read():               # 79.19.40.83 (1): a whole-article note's act and date, as stored
        whole = whole_repeal(text, "", read_opening(text))
        if whole:
            return repeal_act(whole)
    m = _REPEAL_NOTE_RE.match(" ".join(str(text or "").split()))
    return " ".join(m.group(1).split()).rstrip(" .;,") if m else ""


# v79.6: a status property that marks the node repealed -- a boolean, or a status naming the repeal
STATUS_PROPERTIES = ("abrogato", "abrogata", "abrogated", "repealed", "soppresso")
STATUS_TEXT_PROPERTIES = ("status", "stato", "vigenza")


def status_repealed(props: Any) -> bool:
    props = props if isinstance(props, dict) else {}
    if any(props.get(k) is True or str(props.get(k)).lower() in ("true", "1", "sì", "si") for k in STATUS_PROPERTIES):
        return True
    return any(re.search(r"\b(?:abrogat|soppress|repeal)", str(props.get(k) or ""), re.IGNORECASE)
               for k in STATUS_TEXT_PROPERTIES)


def is_abrogated(text: Any) -> bool:
    plain = " ".join(str(text or "").split())
    if not plain:
        return False
    if _ABROGATED_WHOLE_RE.match(plain) or _ABROGATED_ARTICLE_RE.search(plain):
        return True
    if repeal_kind(plain):          # v79.6: a repeal reference alone, or a repeal note at its head
        return True
    if repeal_read() and whole_repeal(text, "", read_opening(text)):    # 79.19.40.83 (1): a whole-article note
        return True
    words = re.sub(r"\[[^\]]*\]|\(\d+\)", " ", plain)
    return len(words.split()) <= 6 and bool(re.search(r"\babrogat[oa]\b", words, re.IGNORECASE)) \
        and not re.search(r"\bcomm[ai]\b", words, re.IGNORECASE)


def row_abrogated(row: Dict[str, Any]) -> bool:
    """The row's article is repealed: its text says so (is_abrogated), its rubrica does with no text, or (v79.6) a
    status property of its node does."""
    s = (row or {}).get("s") or {}
    return is_abrogated(s.get("plain_text") or s.get("abstract") or "") or (
        is_abrogated(s.get("titolo_articolo") or "") and not (s.get("plain_text") or "").strip()) or status_repealed(s) \
        or bool(s.get(REPEAL_STORED_KEY))       # 79.19.40.83 (1): set by article_rows under REPEAL_READ only


# v60e (ingestion misalignment: a node whose rubrica belongs to another article's text): the rubrica's content words
# against the first comma, then the whole text, by 4-letter stems. Judged only on a rubrica of two or more words outside
# the generic ones a rubrica of any matter uses; a failing node is logged, never an anchor nor a written article
# (topic_groups._best_rows, interactive_flow.prune_abrogated), and listed per code for ingestion
# (scripts/misaligned_articles.py).
_RUBRICA_GENERIC = set("""disposizioni disposizione generali generale norme norma casi caso particolari particolare effetti
effetto ambito applicazione definizioni oggetto principi principio altri altre altro modalità termini termine procedimento
regole regola misure misura casi ipotesi limiti limite rinvio materia speciali speciale ulteriori tutela diritti diritto
obblighi obbligo""".split())
_FIRST_COMMA_RE = re.compile(r"(?:^|\s)2\.\s+[A-ZÀ-Ü]")


def _stems4(text: str) -> set:
    return {w[:4] for w in re.findall(r"[a-zà-ü]{4,}", (text or "").lower())}


def misaligned(rubrica: Any, text: Any) -> Optional[Dict[str, str]]:
    """{"rubrica", "first_comma"} when the rubrica's words (two or more, generic ones aside) share no stem with the
    article's first comma nor with its whole text; None otherwise, or when there is too little to judge."""
    from .rule_quote import clean_rubrica
    rub = clean_rubrica(rubrica).strip(" .")
    body = " ".join(str(text or "").split())
    words = {w for w in re.findall(r"[a-zà-ü]{4,}", rub.lower()) if w not in _RUBRICA_GENERIC}
    if len(words) < 2 or len(body.split()) < 6 or is_abrogated(body):
        return None
    wanted = {w[:4] for w in words}
    cut = _FIRST_COMMA_RE.search(body)
    first = body[:cut.start()] if cut else body[:600]
    if wanted & _stems4(first) or wanted & _stems4(body):
        return None
    return {"rubrica": rub, "first_comma": first[:160]}


def _fits(rubrica: Any, text: Any) -> bool:
    """The rubrica's content words (generic ones aside) share a stem with the text."""
    from .rule_quote import clean_rubrica
    words = {w[:4] for w in re.findall(r"[a-zà-ü]{4,}", clean_rubrica(rubrica).lower()) if w not in _RUBRICA_GENERIC}
    return bool(words) and bool(words & _stems4(" ".join(str(text or "").split())))


def shifted(rubrica: Any, text: Any, neighbours: Sequence[Tuple[Any, Any]]) -> Optional[str]:
    """v60e: the stem check's suspicion confirmed by an adjacent article (ingestion shifts a run of rubriche onto the next
    or the previous texts): a neighbour that fails the check itself, and whose text this rubrica fits or whose rubrica
    fits this text. The neighbour's rubrica that confirms it, or None. A real article whose rubrica uses words its text
    does not («Circostanze aggravanti», «Favoreggiamento personale») has no such neighbour -- 582 c.p.'s text names the
    «circostanze aggravanti», but its own rubrica fits it -- and is never excluded."""
    if not misaligned(rubrica, text):
        return None
    for n_rubrica, n_text in neighbours:
        if misaligned(n_rubrica, n_text) and (_fits(rubrica, n_text) or _fits(n_rubrica, text)):
            return " ".join(str(n_rubrica or "").split())[:120] or "(senza rubrica)"
    return None


NEIGHBOURS_QUERY = ("UNWIND $items AS it MATCH (d:Document {id: it.doc})-[:CONTAINS]->(s:Section) "
                    "WHERE s.name IN it.names RETURN it.key AS key, s.name AS name, s.titolo_articolo AS rubrica, "
                    "s.plain_text AS text")


def neighbour_numbers(number: str) -> List[str]:
    """The adjacent articles' numbers: N-1 and N+1, and N itself for a «N-bis»."""
    m = re.match(r"(\d+)(.*)$", str(number or ""))
    if not m:
        return []
    base = int(m.group(1))
    out = [str(base - 1), str(base + 1)] + ([str(base)] if m.group(2) else [])
    return [n for n in out if n != number and int(re.match(r"\d+", n).group(0)) > 0]


def confirm_misaligned(session, rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """In place: each row whose rubrica fails the stem check (misaligned) is checked against its neighbours' rubrica
    and text (one query); a confirmed one gets row["_misaligned"] (rubrica, first comma, the neighbour), the others
    row["_misaligned"] = None. The confirmed rows."""
    suspects = []
    for r in rows:
        s, d = r.get("s") or {}, r.get("d") or {}
        number = article_number(s.get("name") or "") or (str(r["_article"][0]) if r.get("_article") else "")
        if "_misaligned" in r or not number or not d.get("id"):
            continue
        r["_misaligned"] = None
        if misaligned(s.get("titolo_articolo") or "", s.get("plain_text") or ""):
            suspects.append((r, d["id"], number))
    if not suspects:
        return []
    items = [{"key": i, "doc": doc, "names": [x for n in neighbour_numbers(num) for x in (n, f"{n}.0.0")]}
             for i, (_, doc, num) in enumerate(suspects)]
    found: Dict[int, List[Tuple[Any, Any]]] = {}
    for rec in session.run(NEIGHBOURS_QUERY, items=items).data():
        found.setdefault(rec["key"], []).append((rec.get("rubrica"), rec.get("text")))
    out = []
    for i, (r, _, _) in enumerate(suspects):
        s = r.get("s") or {}
        hit = shifted(s.get("titolo_articolo") or "", s.get("plain_text") or "", found.get(i) or [])
        if hit:
            r["_misaligned"] = {**misaligned(s.get("titolo_articolo") or "", s.get("plain_text") or ""), "neighbour": hit}
            out.append(r)
    return out


def row_misaligned(row: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """The row's confirmed misalignment (confirm_misaligned set it), else None -- never the stem check alone."""
    return (row or {}).get("_misaligned") if isinstance(row, dict) else None


def heading(section: Optional[Dict[str, Any]]) -> str:
    """The article's rubrica: titolo_articolo, else title. A title is generated by a model within 50 tokens: asked to name
    the institute, it may copy the text instead, and the limit cuts it on a word ("La destinazione del padre di famiglia ha
    luogo quando consta mediante"). One that only repeats the article's own words is no rubrica: it goes to the writer as
    one, and the writer writes it into the answer."""
    section = section or {}
    rubrica = " ".join(str(section.get("titolo_articolo") or "").split())
    if rubrica:
        return rubrica
    title = " ".join(str(section.get("title") or "").split())
    return "" if _copies_text(title, section.get("plain_text")) else title


def _copies_text(title: str, text: Any) -> bool:
    """The title repeats the text, punctuation aside: five words or more from its very start, or seven in a row anywhere. A
    real title may well be a phrase of its article ("Destinazione del padre di famiglia")."""
    found = re.findall(r"\w+", title.lower())
    words = re.findall(r"\w+", str(text or "").lower())
    if len(found) >= 5 and words[:len(found)] == found:
        return True
    return len(found) >= 7 and f" {' '.join(found)} " in f" {' '.join(words)} "


def strip_in_force(text: Optional[str]) -> str:
    return IN_FORCE_RE.sub("", text or "", count=1).strip() if IN_FORCE_RE.match(text or "") else (text or "").strip()


def section_quality(section: Optional[Dict[str, Any]]) -> tuple:
    """Sort key among exact duplicates sharing a name: titolo_articolo set (only on a document's current,
    re-ingested copy) beats plain_text length alone (round 3, 18 Oct: length alone won art. 628 for a stale
    duplicate)."""
    return (1 if ((section or {}).get("titolo_articolo") or "").strip() else 0,
            len((section or {}).get("plain_text") or ""))


def article_number(section_name: str) -> Optional[str]:
    """"135-octiesdecies.0.0" -> "135-octiesdecies"; None for names that are not an article's."""
    m = _NUMBER_RE.match((section_name or "").strip())
    return m.group(1) if m else None


def _words_re(text: str, words: int = OPENING_WORDS) -> Optional[re.Pattern]:
    """Text's first words as a pattern, across any spacing or punctuation; None under 3 words."""
    found = re.findall(r"\w+", text or "")[:words]
    return re.compile(r"\W+".join(map(re.escape, found)), re.IGNORECASE) if len(found) >= 3 else None


def _quoted(text: str, start: int, at: int) -> bool:
    """Is `at` inside a quotation opened after `start`? A note can quote the old wording, numbered commi included."""
    span = text[start:at]
    return span.count("«") > span.count("»") or span.count("“") > span.count("”")


def _note_end(text: str, start: int, kept: str, anchors: Sequence[str]) -> int:
    """Where the note block opened at `start` ends: at the next real comma (a piece's opening, or the number after the
    last one read), never inside a quotation; else the end of the text. Notes in a row are one block."""
    last = 0
    for match in _COMMA_NUMBER_RE.finditer(kept):
        last = int(match.group(1))
    found = []
    for anchor in anchors:
        pattern = _words_re(anchor)
        for match in (pattern.finditer(text, start + 1) if pattern else ()):
            if not _quoted(text, start, match.start()):
                found.append(match.start())
                break
    if last:
        for match in re.finditer(rf"(?<=[.;\]»”)])\s+({last + 1})\.\s+[A-ZÀ-Ü]", text[start:]):
            if not _quoted(text, start, start + match.start(1)):
                found.append(start + match.start(1))
                break
    return min(found, default=len(text))


def _next_note(text: str, pos: int, anchors: Sequence[str], kept: str, rubrica: str) -> Optional[re.Match]:
    """The next note from `pos`: one that opens like a note, or before it a "(n) Sentence" that starts the tail of the
    text: its marker already used (in the text or the rubrica, where 582 c.p. has its (1)) and no real comma after it.
    "...psicotrope.] (2) Nel caso di morte", art. 589 c.p., is that marker's first use: real text."""
    note = _NOTE_RE.search(text, pos)
    used = set(_MARKER_RE.findall(rubrica or ""))
    for match in _MARKED_RE.finditer(text, pos, note.start() if note else len(text)):
        if (match.group(1) in used or f"({match.group(1)})" in text[:match.start()]) \
                and _note_end(text, match.start(), kept + text[pos:match.start()], anchors) == len(text):
            return match
    return note


def strip_notes(text: Optional[str], anchors: Sequence[str] = (), rubrica: str = "") -> str:
    """The text without its editorial notes, removed as blocks: what follows a note survives when it is known to be real
    (`anchors`, the openings of the article's commi; the next comma number). A note saying a comma or number was repealed
    turns its inline marker into "(abrogato)"; a leading "(n)" goes with its note; a text left with markers alone becomes
    "(abrogato)" when a note repealed it. Never empty when the text was not: otherwise it stays as it is."""
    return _clean(text, anchors, rubrica) or (text or "").strip()


def _clean(text: Optional[str], anchors: Sequence[str] = (), rubrica: str = "") -> str:
    """strip_notes and strip_page_numbers, "" when nothing of the article is left and no note repealed it."""
    text = strip_page_numbers(text)
    out: List[str] = []
    pos = 0
    abrogated: List[str] = []
    removed = False
    while True:
        match = _next_note(text, pos, anchors, "".join(out), rubrica)
        if not match:
            out.append(text[pos:])
            break
        out.append(text[pos:match.start()])
        removed = True
        end = _note_end(text, match.start(), "".join(out), anchors)
        for note in _NOTE_RE.finditer(text[:end], match.start()):
            if _ABROGATED_NOTE_RE.match(text, note.end()):
                abrogated.append(note.group(1) or "")
        if re.search(r"\bstat[oa]\s+abrogat", text[match.start():end], re.IGNORECASE):   # "L'articolo che recitava: ..."
            abrogated.append("")
        pos = max(end, match.end() + 1)
    kept = "".join(out)
    for number in abrogated:
        if number:
            kept = re.sub(rf"\({number}\)(?!.*\({number}\))", "(abrogato)", kept, count=1, flags=re.DOTALL)
    kept = re.sub(r"[ \t]+\n", "\n", kept).strip()
    if _MARKERS_ONLY_RE.match(kept):
        return "(abrogato)" if abrogated else ""
    return re.sub(r"^(?:\(\d{1,3}\)\s*)+", "", kept) if removed else kept


def _name_key(name: str) -> list:
    return [(0, int(p), "") if p.isdigit() else (1, 0, p) for p in re.split(r"[._]", name)]


def _join(first: str, second: str) -> str:
    """Two chunks, an overlap at the join kept once."""
    for size in range(min(len(first), len(second), 300), 11, -1):
        if first.endswith(second[:size]):
            return first + second[size:]
    return f"{first} {second}"


def _chunk_groups(number: str, texts: Dict[str, str], kinds: Dict[str, str]) -> List[str]:
    """The article's "Articolo" records, each its chunks joined: "61"+"61_1" one record, "177_9" another. "N_1" follows
    "N" and "N_j_2" follows "N_j_1" only when the one before is full-sized: "N_21" and "N_22" are two records."""
    names = sorted((n for n in texts if kinds.get(n) == "Articolo" and (texts[n] or "").strip()
                    and (n == number or n.startswith((number + "_", number + ".")))), key=_name_key)
    groups: Dict[str, List[str]] = {}
    head = {}
    for name in names:
        match = _CHUNK_RE.match(name)
        before = (match.group(1) if int(match.group(2)) == 1 else f"{match.group(1)}_{int(match.group(2)) - 1}") if match else ""
        if before in head and len(texts[before].strip()) >= CHUNK_MIN:
            head[name] = head[before]
            groups[head[name]].append(name)
        else:
            head[name] = name
            groups[name] = [name]
    out = []
    for chunks in groups.values():
        whole = ""
        for name in chunks:
            part = strip_in_force(texts[name])
            whole = _join(whole, part) if whole else part
        if whole and not in_force_only(whole):
            out.append(whole)
    return out


def _from_opening(group: str, pattern: Optional[re.Pattern]) -> Optional[str]:
    """The record from the article's opening on (a comma's number kept); None when it does not open like the article."""
    match = pattern.search(group[:OPENING_WITHIN]) if pattern else None
    if not match:
        return None
    before = group[:match.start()]
    return group if not re.search(r"[^\W\d]", before) else group[match.start():]


def _reading_order(names: Sequence[str], following: Dict[str, str]) -> List[str]:
    """The names along NEXT, where it links them all; else N and N_j, then N.k.0, in name order."""
    ordered = sorted(names, key=lambda n: ("." in n, _name_key(n)))
    wanted = set(ordered)
    def next_of(name):
        seen = set()
        name = following.get(name)
        while name and name not in wanted and name not in seen:
            seen.add(name)
            name = following.get(name)
        return name
    after = {n: next_of(n) for n in ordered}
    starts = wanted - set(after.values())
    if len(starts) != 1:
        return ordered
    chain = [starts.pop()]
    while after.get(chain[-1]) and after[chain[-1]] not in chain:
        chain.append(after[chain[-1]])
    return chain if len(chain) == len(ordered) else ordered


def _pieces(number: str, texts: Dict[str, str], following: Dict[str, str]) -> List[str]:
    """The article's partial copies in reading order: N.0.0, then N, N_j, N.k.0 (and their chunks)."""
    shape = re.compile(rf"^{re.escape(number)}(?:_\d+|\.[1-9]\d*\.0)?(?:_\d+)*$")
    names = [n for n in texts if shape.match(n) and (texts[n] or "").strip() and not in_force_only(texts[n])]
    ordered = _reading_order(names, following)
    zero = f"{number}.0.0"
    return ([zero] if (texts.get(zero) or "").strip() and not in_force_only(texts[zero]) else []) + ordered


def choose_text(number: str, texts: Dict[str, str], kinds: Optional[Dict[str, str]] = None,
                following: Optional[Dict[str, str]] = None, rubrica: str = "") -> str:
    """The article's whole text from its Sections' {name: plain_text}, {name: type}, {name: the name NEXT leads to} and
    rubrica, by the rule in the module's docstring; "" when none holds more than a date."""
    kinds, following = kinds or {}, following or {}
    pieces = _pieces(number, texts, following)
    anchors = [strip_in_force(texts[n]) for n in pieces if n != f"{number}.0.0" and n != number and "_" not in n]
    zero = strip_notes(strip_in_force(texts.get(f"{number}.0.0")), (), rubrica)
    groups = _chunk_groups(number, texts, kinds)
    has_zero = bool(zero) and not in_force_only(zero)
    opening = _words_re(zero if has_zero else (anchors[0] if anchors else ""))
    matched = [t if has_zero else g for g, t in ((g, _from_opening(g, opening)) for g in groups) if t]  # a comma may be a
    # list item: only N.0.0 proves what comes before it is not the article
    whole = _clean(max(matched, key=len), anchors, rubrica) if matched else ""
    if not whole and not matched and groups and (len(zero) < 60 or not opening):
        whole = _clean(max(groups, key=len), anchors, rubrica)
    if whole:
        return whole
    parts = [_clean(strip_in_force(texts[n]), anchors, rubrica) for n in pieces]
    flat = [" ".join(p.split()) for p in parts]
    kept = []
    for i, part in enumerate(parts):
        if part and flat[i] not in flat[:i] and not any(flat[i] in other and len(other) > len(flat[i]) for other in flat):
            kept.append(part)
    return "\n".join(kept) or _nothing_left(number, texts)


def _nothing_left(number: str, texts: Dict[str, str]) -> str:
    """No text once the notes are out: "(abrogato)" when a Section of the article says so, else what the reader gave
    before notes were removed (N.0.0, else N, else the first comma)."""
    if any(re.search(r"\babrogat", t or "", re.IGNORECASE) for t in texts.values()):
        return "(abrogato)"
    shape = re.compile(rf"^{re.escape(number)}\.[1-9]\d*\.0$")
    for name in [f"{number}.0.0", number] + sorted((n for n in texts if shape.match(n)), key=_name_key):
        text = strip_in_force(texts.get(name))
        if text and not in_force_only(text):
            return text
    return ""


def _best_by_name(rows: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    best: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        name = (row.get("s") or {}).get("name") or ""
        if name and (name not in best or section_quality(row.get("s")) > section_quality(best[name].get("s"))):
            best[name] = row
    return best


def _fields(best: Dict[str, Dict[str, Any]]) -> tuple:
    """choose_text's arguments from {name: row}."""
    sections = {name: row.get("s") or {} for name, row in best.items()}
    return ({n: s.get("plain_text") or "" for n, s in sections.items()},
            {n: s.get("type") or "" for n, s in sections.items()},
            {n: row["next"] for n, row in best.items() if row.get("next")},
            next((s.get("titolo_articolo") for s in sections.values() if (s.get("titolo_articolo") or "").strip()), ""))


_PIECE_RE = re.compile(r"^(?P<num>.+?)(?:_\d+)+$")


def joined_pieces(number: str, best: Dict[str, Dict[str, Any]]) -> Tuple[List[str], str]:
    """79.19.40.7 (item 1): ([names], text) of article N's «N_k» pieces (N_2, N_3, N_10, their chunks N_k_j) in name
    order, each piece's text once: a piece another piece holds whole is left out; ([], "") with none."""
    names = sorted((n for n in best if (m := _PIECE_RE.match(n)) and m.group("num") == number), key=_name_key)
    texts = [(n, strip_in_force((best[n].get("s") or {}).get("plain_text"))) for n in names]
    texts = [(n, t) for n, t in texts if t.strip() and not in_force_only(t)]
    flat = [" ".join(t.split()) for _, t in texts]
    kept = [(n, t) for i, (n, t) in enumerate(texts)
            if flat[i] not in flat[:i] and not any(flat[i] in o and len(o) > len(flat[i]) for o in flat)]
    return [n for n, _ in kept], "\n".join(t.strip() for _, t in kept)


def lookup_fallback(number: str, how: str, names: Sequence[str] = ()) -> None:
    """79.19.40.7 (item 1): logged article_lookup_fallback {article, how: «zero» | «pieces», sections}."""
    from .verbose_logger import vlog
    vlog("article_lookup_fallback", {"article": number, "how": how, "sections": list(names)[:12]})


def mark_repeal(number: str, section: Dict[str, Any], best: Dict[str, Dict[str, Any]],
                canonical: Dict[str, Any]) -> None:
    """79.19.40.83 (1, REPEAL_READ): section[REPEAL_STORED_KEY] = the whole-article repeal note one of the article's
    Sections carries (stored_repeal), the text read left as it is; logged repeal_read {article, document, note, said}
    -- said: the text read already stated the repeal."""
    note = stored_repeal(((r.get("s") or {}).get("plain_text") for r in best.values()), number,
                         section.get("plain_text") or "")
    if not note:
        return
    section[REPEAL_STORED_KEY] = note
    from .verbose_logger import vlog
    vlog(REPEAL_EVENT, {"article": number, "document": str(((canonical or {}).get("d") or {}).get("name") or ""),
                        "note": note[:300], "said": bool(is_abrogated(section.get("plain_text") or ""))})


def article_rows(number: str, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """From one document's {"d", "s"} rows for article N: the canonical row carrying the whole text, else its first 3
    dot fragments in name order, else []. 79.19.40.7 (item 1): no Section named N -- «N.0.0» when there is one (as
    before; logged «zero»); neither N nor N.0.0 but «N_k» pieces (a law flattened with its unnumbered commas, the
    Constitution's «36_3», «114_9»): the row of the first piece with the pieces joined in order as the article's text
    (joined_pieces; logged «pieces»), never another article's sections. Logged article_lookup_fallback."""
    best = _best_by_name(rows)
    if number not in best:
        if f"{number}.0.0" in best:
            lookup_fallback(number, "zero", [f"{number}.0.0"])
        else:
            names, joined = joined_pieces(number, best)
            if joined:
                lookup_fallback(number, "pieces", names)
                return [{**best[names[0]], "s": {**(best[names[0]].get("s") or {}), "plain_text": joined}}]
    text = choose_text(number, *_fields(best))
    names = sorted(best, key=_name_key)
    canonical = best.get(f"{number}.0.0") or best.get(number) or (best[names[0]] if text and names else None)
    if canonical:
        section = dict(canonical.get("s") or {})
        if text:
            section["plain_text"] = text
        if repeal_read():           # 79.19.40.83 (1): a whole-article repeal note in any of its Sections, kept
            mark_repeal(number, section, best, canonical)
        return [{**canonical, "s": section}]
    fragments = sorted((name for name in best if name.startswith(number + ".")))
    return [best[name] for name in fragments[:3]]


# The properties of a Section and of its Document that any reader of these rows uses (article_text, comma_material,
# issue_spotting, fact_resolver, defensive_generation's lookups and citations, answer_processing, source_tiers,
# protected_sources, formatting): returned by name, so a row never carries the vectors (embedding, heading_embedding,
# embedding_v2, vettore) or embedding_text. A property the node lacks is left out of the row, as with the whole node.
# v60h: no "document_title" -- no Document holds it (Neo4j warned on every query: the property key is not in the
# database); the readers that look for it fall back on "name".
SECTION_FIELDS = ("id", "name", "type", "title", "titolo_articolo", "abstract", "plain_text", "text", "document_id",
                  "description")
DOCUMENT_FIELDS = ("id", "name", "document_type", "document_id", "file_name", "document_subtype",
                   "aliases", "valid_from", "valid_until", "description")


def projection(var: str, fields: Sequence[str]) -> str:
    """A Cypher map projection of `fields` of `var`: "s {.id, .name, ...}"."""
    return f"{var} {{{', '.join('.' + f for f in fields)}}}"


def present(props: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """A projected map without the properties the node lacks (a projection gives them as null)."""
    return {k: v for k, v in (props or {}).items() if v is not None}


SECTION_MAP, DOCUMENT_MAP = projection("s", SECTION_FIELDS), projection("d", DOCUMENT_FIELDS)

_SECTIONS_QUERY = (
    "UNWIND $items AS it "
    "MATCH (d:Document {id: it.doc})-[:CONTAINS]->(s:Section) "
    "WHERE (s.name = it.num OR s.name STARTS WITH it.num + '.' OR s.name STARTS WITH it.num + '_') {visibility}"
    "OPTIONAL MATCH (s)-[:NEXT]->(after:Section) "
    f"RETURN it.doc AS doc, it.num AS num, {DOCUMENT_MAP} AS d, {SECTION_MAP} AS s, after.name AS next")


def _sections(session, items: List[Tuple[str, str]], visibility: str = "", **params) -> Dict[tuple, List[Dict]]:
    """{(doc_id, number): [{"d", "s"}...]} for every item, in one query."""
    if not items:
        return {}
    query = _SECTIONS_QUERY.replace("{visibility}", f"AND {visibility} " if visibility else "")
    found = session.run(query, items=[{"doc": doc, "num": num} for doc, num in items], **params).data()
    grouped: Dict[tuple, List[Dict]] = {}
    for row in found:
        grouped.setdefault((row["doc"], row["num"]), []).append(
            {"d": present(row["d"]), "s": present(row["s"]), "next": row.get("next")})
    return grouped


def copy_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """A row of its own: callers tag and rewrite rows (_article, s.plain_text), never the store's."""
    return {**row, "d": dict(row.get("d") or {}), "s": dict(row.get("s") or {})}


_PREFIX_DOCS_QUERY = ("UNWIND $prefixes AS p MATCH (d:Document) WHERE d.document_type = 'primary' AND d.name STARTS WITH p "
                      "RETURN p AS prefix, d.id AS id")


class ArticleStore:
    """One request's Section rows, by (document id, article number as spelt): each read once, with _sections' query
    and rows (every Section matched, in the order it returned them), then handed out as copies. Also the primary
    documents of each code name prefix (defensive_generation._fetch_articles). A query with a visibility filter is
    never cached: its rows are not those of the plain query."""

    def __init__(self):
        self._rows: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        self._prefix_docs: Dict[str, List[str]] = {}
        self.queries = self.asked = self.read = 0

    def sections(self, session, items: Iterable[Tuple[str, str]]) -> Dict[tuple, List[Dict]]:
        """As _sections(session, items), from the store; one query for the items not read yet."""
        items = list(dict.fromkeys(items))
        missing = [item for item in items if item not in self._rows]
        self.asked += len(items)
        if missing:
            found = _sections(session, missing)
            self.queries += 1
            self.read += len(missing)
            for item in missing:
                self._rows[item] = found.get(item, [])
        return {item: [copy_row(r) for r in self._rows[item]] for item in items if self._rows[item]}

    def prefix_docs(self, session, prefixes: Iterable[str]) -> Dict[str, List[str]]:
        """{prefix: the ids of the primary documents whose name starts with it}, one query for those not read. In the
        order the query returns them, never re-sorted: rows of two documents with the same Section name keep the order
        the documents come in (the former query's ORDER BY s.name left ties in that order too)."""
        prefixes = list(dict.fromkeys(prefixes))
        missing = [p for p in prefixes if p not in self._prefix_docs]
        if missing:
            found = session.run(_PREFIX_DOCS_QUERY, prefixes=missing).data()
            self.queries += 1
            for p in missing:
                self._prefix_docs[p] = list(dict.fromkeys(r["id"] for r in found if r["prefix"] == p and r.get("id")))
        return {p: list(self._prefix_docs[p]) for p in prefixes}

    def stats(self) -> Dict[str, int]:
        return {"queries": self.queries, "articles_asked": self.asked, "articles_read": self.read}


def fetch_many(session, items: Sequence[Tuple[str, str]], store: Optional[ArticleStore] = None
               ) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    """{(doc_id, number): fetch_article's rows} for every item, every spelling of every number read at once: per item,
    as fetch_article, the first spelling with rows wins."""
    from .article_suffix import number_variants

    store = store or ArticleStore()
    spellings = {item: number_variants(item[1]) for item in dict.fromkeys(items)}
    grouped = store.sections(session, [(doc, s) for (doc, _), variants in spellings.items() for s in variants])
    out: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for (doc, number), variants in spellings.items():
        out[(doc, number)] = []
        for spelling in variants:
            rows = article_rows(spelling, grouped.get((doc, spelling), []))
            if rows:
                out[(doc, number)] = rows
                break
    return out


def fetch_article(session, doc_id: str, number: str, visibility: str = "", **params) -> List[Dict[str, Any]]:
    """Article N of one document: [the canonical row with its text] (see article_rows), never another article
    that merely starts with the same digits. Any spelling of the suffix: the canonical one first ("21-novies"
    finds "21-nonies.0.0"), then the legacy spellings of Sections ingested before the BE normalised them."""
    from .article_suffix import number_variants

    for spelling in number_variants(number):
        rows = article_rows(spelling, _sections(session, [(doc_id, spelling)], visibility, **params)
                            .get((doc_id, spelling), []))
        if rows:
            return rows
    return []


def fill_texts(session, rows: List[Dict[str, Any]], store: Optional[ArticleStore] = None) -> List[str]:
    """In place, for rows other paths found (searches, votes, tables): a row of an article's canonical Section gets the
    article's whole text by the same rule. Returns the sections changed, "doc_name name". One query for all of them
    (with a store, only for the articles it has not read)."""
    stubs = []
    for row in rows:
        s, d = row.get("s") or {}, row.get("d") or {}
        number = article_number(s.get("name") or "")
        if number and d.get("id") and s.get("name") in (number, f"{number}.0.0"):
            stubs.append((row, d["id"], number))
    if not stubs:
        return []
    wanted = sorted({(doc, num) for _, doc, num in stubs})
    grouped = store.sections(session, wanted) if store is not None else _sections(session, wanted)
    filled = []
    for row, doc, num in stubs:
        text = choose_text(num, *_fields(_best_by_name(grouped.get((doc, num), []))))
        if text and text != row["s"].get("plain_text"):
            row["s"] = {**row["s"], "plain_text": text}
            filled.append(f"{row['d'].get('name', '')} {row['s']['name']}")
    return filled


def fill_from_rows(number: str, rows: List[Dict[str, Any]]) -> List[str]:
    """In place, without a query, for a path that already read article N's Sections (the chat's article_router): a
    canonical row gets the whole text the same rule chooses from the rows of its own document. Returns the sections
    changed."""
    by_doc: Dict[Any, List[Dict[str, Any]]] = {}
    for row in rows:
        by_doc.setdefault((row.get("d") or {}).get("id"), []).append(row)
    changed = []
    for doc_rows in by_doc.values():
        text = choose_text(number, *_fields(_best_by_name(doc_rows)))
        for row in doc_rows:
            s = row.get("s") or {}
            if s.get("name") in (number, f"{number}.0.0") and text and text != s.get("plain_text"):
                row["s"] = {**s, "plain_text": text}
                changed.append(f"{(row.get('d') or {}).get('name', '')} {s.get('name')}")
    return changed


def canonical_only(number: str, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per document, its canonical rows once filled: the whole article, not its partial copies beside it. A document
    without one keeps its rows."""
    by_doc: Dict[Any, List[Dict[str, Any]]] = {}
    for row in rows:
        by_doc.setdefault((row.get("d") or {}).get("id"), []).append(row)
    out: List[Dict[str, Any]] = []
    for doc_rows in by_doc.values():
        zero = [r for r in doc_rows if (r.get("s") or {}).get("name") == f"{number}.0.0"]
        bare = [r for r in doc_rows if (r.get("s") or {}).get("name") == number]
        out += (zero or bare)[:1] or doc_rows
    return out
