"""v79.9 (Block C): the document-level allowlist per matter family -- every candidate source (retrieval, the first
read's institutions, the rules' anchors, the ranked candidates, the riqualificazione, «altri profili») admits a document
only by its family:

  the codes (c.c., c.p., c.p.c., c.p.p., c.p.a., the Constitution, the preleggi and disposizioni di attuazione)  always
  the defaults (strada, stupefacenti, mediazione; consumo with a professional counterparty, Block B3)            always
  a law of the special-law table (data/special_laws.json) with its family's signal in the case's words           no*
  a table law of the frame's verified matter, of a family a first-read institution maps to in the register
  (data/institution_laws.json, the module it names), a law the rulings map points to                              yes*
  an active institution module's laws (data/institution_modules.json «laws», data/corpus_expected.json)          yes
  a law the user names (its number / year or its name in the case), an article the user names                   yes
  anything else -- a banking, finance, antiriciclaggio, data-protection, insurance, DORA, Banca d'Italia, schools,
  nautica or public-contracts document without its signal, another special law no module names                  no

  classify(code, doc)        (family, law id or ""): what the document is
  context(case, read_words, institutions)   the case's family context: its words, its modules' laws, the professional
                             counterparty
  admitted(code, doc, ctx)   (admitted, family, the signal or rule that admitted it)
  gate(rows, ctx, named)     (the rows admitted, the rows dropped -- each {article, doc, family}, the admitted documents
                             outside the codes -- each {doc, family, by})

No case-specific logic: the tables hold the laws, their families and signals.

* v79.19.21 (item 2): a table law's rows pass only by the frame's verified matter (the rito's families), a first-read
institution the register maps to that law (v79.19.22 item 0: the law itself, never another of its family), or the
rulings map pointing to it (a confirmed map row of the law, _map)
-- never on a domain signal word alone: the signals are advisory (they rank -- first_read_documents' order, the case's
families -- they don't admit). A row refused with its signal alone is logged (family_gate «refused_signal_only»), each
admission once (family_gate «admitted_by»: matter | institution | rulings); the special-law gate's door takes the same
institution and rulings admissions (registered_by), and the answer stage's candidates carry them (carried_admission).

v79.10 (A5): the safety valve -- a document the family rules would drop is admitted all the same through one of four
override doors, each logged (the gate's overrides list: {doc, article, door, signal, source}; interactive_flow logs
family_override per gate call, fam["overrides"], the counter family_overrides):

  «istituto»     a first-read institution names the document (its number/year, its code expression, an alias)
  «utente»       the user names the law (today's user_named) -- by stays «nominata dall'utente», as in v79.9
  «articolo»     the user names the article -- by stays «articolo nominato dall'utente»
  «nome intero»  the row is a first-read hit by the institution's whole name in its rubrica (_first_read and not
                 topic_groups.keyword_hit) -- the gate only, it needs the row

A row the family rules admit anyway is never an override. label_admitted (the candidates' last check) honours the
«istituto» and «utente» doors, so a candidate on an overridden document is not dropped later -- and (review) every door
the retrieval gate opened (carried_override: the gate's overrides in the method's ctx, the «nome intero» door and an
institution the method's own read_institutions does not hold included). The alarm: the rows the
gate dropped, graded in shadow after the main grading (FAMILY_GATE_SHADOW_GRADE, interactive_flow.family_shadow_grade;
a proxy count with the flag off) -- alarm() lists the documents with FAMILY_ALARM_MIN or more graded-relevant articles,
for the nightly («legge di disciplina tagliata»).

  decide(code, doc, ctx, row)   {ok, family, by, door, signal}: admitted() with the override door that admitted it
  rescued(row, ctx, named, …)   (review) the doors for a row special_laws.gate drops (a table law without its signal)
  institution_texts(items)      the first read's institutions as words (a read_institutions dict: name, rubricated,
                                claim)
  alarm(dropped_graded)         the documents with FAMILY_ALARM_MIN or more relevant (or, proxy, dropped) articles

v79.10 (A4, archive names): the archive's document names carry no law numbers. A document is a data/corpus_expected.json
law -- or a table entry with archive names (special_laws.exact) -- only by its exact name (corpus_laws.law_for: the
law's «archive_names», whitespace-normalised), or a label's code that is the law's own citation as a whole («l.
241/1990») or the sigla its document is labelled with («c.d.s.»): classify, expected_law, law_module (the table entry's
«expected» law among the module's), carried_override and the document side of user_named never read a number, an
expression or a substring of such a name («Legge 7 agosto 1990, n. 241» is not the L. 241/1990). The user's words are
read as before (the law's number/year, the table's expression, the aliases).

v79.10 (A4, review): a document's name is never read as a citation or a sigla -- a row with its document's name is
classified by that name's equality alone (a document named «Legge 604/1966» is no L. 604/1966, a «Codice della strada
commentato 2024» or a «Regolamento di esecuzione del codice della strada» no d.lgs. 285/1992); the citation and the
sigla «c.d.s.» are read on a bare label's code only (corpus_laws.cited: the abbreviated forms, never a cached
document name).
"""

import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

CODE = "codice"
OTHER = "altra legge speciale"
DEFAULT_FAMILIES = ("strada", "stupefacenti", "mediazione", "consumo")
_ORDINARY_CODES = ("c.c.", "c.p.", "c.p.c.", "c.p.p.", "c.p.a.")
_CODE_TEXT_RE = re.compile(r"^\s*(?:cost\.?|costituzione|disp\.?\s*(?:att|prel|trans)|preleggi|disposizioni\s+(?:sulla\s+legge"
                           r"\s+in\s+generale|di\s+attuazione|transitorie)|codice\s+(?:civile|penale|di\s+procedura|del\s+processo"
                           r"\s+amministrativo))", re.IGNORECASE)
# v79.10 (A4, review): the sigla as the whole code only -- «codice della strada» inside a name is no archive name of it
_STRADA_CODE_RE = re.compile(r"^\s*c\.?\s*d\.?\s*s\.?\s*$", re.IGNORECASE)
OVERRIDE = "override: "                     # v79.10 (A5): by, for the «istituto» and «nome intero» doors
DOOR_INSTITUTION, DOOR_USER, DOOR_ARTICLE, DOOR_WHOLE_NAME = "istituto", "utente", "articolo", "nome intero"
FAMILY_ALARM_MIN = 5                        # v79.10 (A5): graded-relevant articles of one dropped document: the alarm


# v79.14.1 (item 3): the administrative act against the client -- data/administrative_act.json (read once)
ACT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                        "administrative_act.json")
_ACT: Dict[str, Any] = {}
NO_ACT_WHY = "nessun atto amministrativo contro il cliente (provvedimento, diniego, annullamento, ricorso al TAR)"


def act_table() -> Dict[str, Any]:
    """v79.14.1 (item 3): data/administrative_act.json compiled -- {patterns, authority_patterns, authority, favour,
    adverse, negation, negation_after, window, modules, families, codes} («{authority}» and «{title}» in a pattern
    expanded); empty lists when the file is missing (logged): then nothing is gated."""
    if "d" not in _ACT:
        import json
        import logging
        try:
            with open(ACT_FILE, encoding="utf-8") as f:
                raw = json.load(f)
        except (OSError, ValueError) as exc:
            logging.getLogger(__name__).warning("family_gate: %s not read: %s", ACT_FILE, exc)
            raw = {}
        auth, title = str(raw.get("authority") or r"(?!x)x"), str(raw.get("title") or r"(?!x)x")

        def rx(p: Any) -> "re.Pattern":
            return re.compile(str(p).replace("{authority}", auth).replace("{title}", title), re.IGNORECASE)

        def opt(key: str) -> Optional["re.Pattern"]:
            return rx(raw[key]) if raw.get(key) else None
        _ACT["d"] = {"patterns": [rx(p) for p in raw.get("patterns") or []],
                     "authority_patterns": [rx(p) for p in raw.get("authority_patterns") or []],
                     "authority": rx(auth) if raw.get("authority") else None,
                     "favour": opt("favour_pattern"), "adverse": opt("adverse_pattern"),
                     "negation": opt("negation_pattern"), "negation_after": opt("negation_after_pattern"),
                     "window": int(raw.get("negation_window") or 40),
                     "modules": list(raw.get("modules") or []), "families": list(raw.get("families") or []),
                     "codes": list(raw.get("codes") or [])}
    return _ACT["d"]


_ACT_NEGATED_RE = re.compile(r"\b(?:non|nessun\w*|alcun\w*|mai|né)\b", re.IGNORECASE)
_ACT_CLAUSE_END_RE = re.compile(r"(?<!\d)\.|\.(?!\d)|[;:!?\n]")


def _act_sentences(text: str) -> List[str]:
    """The text's sentences (a stop, never a thousands dot or an abbreviation's: «art.», «S.r.l.», «P.A.» keep theirs)."""
    out, start = [], 0
    for m in re.finditer(r"(?<=[.!?;])\s+(?=[A-ZÀ-Ü«\"(])|\n+", text):
        piece = text[start:m.start()]
        if re.search(r"(?:\b(?:art|artt|n|c|p|a|l|d|lgs|s|r|ss|cfr|ecc|P|A)\.)$", piece.rstrip()):
            continue
        out.append(piece)
        start = m.end()
    out.append(text[start:])
    return [x for x in out if x.strip()]


def administrative_act(text: Any) -> List[str]:
    """v79.14.1 (item 3): the words of the text that state an administrative act against the client; [] when none --
    «Comune», «difformità edilizie», «permesso di costruire» alone are no act. Read sentence by sentence
    (data/administrative_act.json): a «patterns» hit, or an «authority_patterns» hit in a sentence naming a public
    authority (a bank's «diniego», a condominium's «delibera», a franchisor's «licenza» are no act); never in a
    sentence that grants (a «favour_pattern» word and no «adverse_pattern» one: the seller's permesso or sanatoria is
    no act against the buyer); never a negated hit -- a negation in it, before it in its clause («nessun
    provvedimento»), or after it («il TAR non è mai stato adito»)."""
    table = act_table()
    text = " ".join(str(text or "").split())
    out: List[str] = []
    for sentence in _act_sentences(text):
        if table["favour"] is not None and table["favour"].search(sentence) and not (
                table["adverse"] is not None and table["adverse"].search(sentence)):
            continue                    # an act that grants -- never one against the client
        public = table["authority"] is not None and bool(table["authority"].search(sentence))
        for rx in table["patterns"] + (table["authority_patterns"] if public else []):
            for m in rx.finditer(sentence):
                before = sentence[max(0, m.start() - table["window"]):m.start()]
                after = sentence[m.end():]
                end = _ACT_CLAUSE_END_RE.search(after)
                after = after[:end.start()] if end else after
                negated = (table["negation"] is not None and table["negation"].search(before)) or (
                    table["negation_after"] is not None and table["negation_after"].search(after))
                if negated or _ACT_NEGATED_RE.search(m.group(0)):
                    continue
                out.append(m.group(0))
                break
    return list(dict.fromkeys(out))


def act_text(case: Any, institutions: Sequence[Any] = ()) -> str:
    """v79.14.1 (item 3): where the act is read -- the case's own words only. v79.14.1 (review): never an institution
    name (the first read's, its alternatives', the frame's): a model's words, which may name an act the case does not
    state or denies; the frame's institution is verified against a sentence of the case, which this reads already.
    «institutions» is kept for the callers and ignored."""
    return str(case or "")


def act_gated_code(code: Any) -> bool:
    """v79.14.1 (item 3): an article of a code that needs the act (data/administrative_act.json «codes»: the c.p.a.)."""
    from .plan_then_write import _code_key
    key = str(_code_key(" ".join(str(code or "").split())) or "").lower()
    if key in act_table()["codes"]:
        return True
    from . import corpus_laws
    return corpus_laws.law_of_name(code) in act_table()["codes"]


def _text(*parts: Any) -> str:
    return " ".join(" ".join(str(p or "").split()) for p in parts if p)


def _by_number(text: str, number: str, year: str) -> bool:
    if not number or not year:
        return False
    low = text.lower()
    return bool(re.search(rf"(?<!\d){re.escape(number)}\s*/\s*{re.escape(year)}(?!\d)", low)) or (
        year in low and bool(re.search(rf"\b(?:n\.?\s*º?\s*|numero\s+){re.escape(number)}\b", low)))


def ordinary_code(code: Any, doc: Any = "") -> bool:
    from .plan_then_write import _code_key
    if _code_key(" ".join(str(code or "").split())) in _ORDINARY_CODES:
        return True
    return any(_CODE_TEXT_RE.search(str(x or "")) for x in (code, doc))


def table_law(text: str, name_only: bool = False, exact_entries: bool = True) -> Optional[Dict[str, Any]]:
    """The special-law table's law the text names -- its code expression, else its number and year. v79.10 (A4): an
    exact entry (special_laws.exact) by its archive names or its citation only, never by a number in a name; a number
    and year a corpus_expected law holds never names a document either (corpus_laws.reserved). v79.10 (A4, review):
    name_only -- the text is a document's name (an exact entry by its archive names only); exact_entries False -- a
    row's code beside its document's name (the name alone says whether the row is an exact entry's)."""
    from . import corpus_laws, special_laws
    law = special_laws.law_of(text, name_only=name_only, exact_entries=exact_entries)
    if law:
        return law
    return next((x for x in special_laws.laws() if not special_laws.exact(x)
                 and not corpus_laws.reserved(str(x.get("number") or ""), str(x.get("year") or ""))
                 and _by_number(text, str(x.get("number") or ""), str(x.get("year") or ""))), None)


def expected_law(text: str) -> str:
    """The data/corpus_expected.json law the text is (a module's law, mediazione), else "". v79.10 (A4): by its
    archive names (exact, whitespace-normalised), or the law's own citation as the whole text (corpus_laws.law_for)."""
    from . import corpus_laws
    return corpus_laws.law_for(text)


def _linked(exp: str) -> Optional[Dict[str, Any]]:
    """v79.10 (A4): the table entry that is the corpus_expected law («expected»), None when none."""
    from . import special_laws
    return next((x for x in special_laws.laws() if exp and x.get("expected") == exp), None)


def classify(code: Any, doc: Any = "") -> Tuple[str, str]:
    """(family, law): CODE for the codes; a table law's family and id; «modulo» / «mediazione» and the expected law
    for corpus_expected's; OTHER for any other special law. v79.10 (A4): the code and the document name each read on
    its own -- a corpus_expected law by its exact archive name (its table entry's family and id when the table has
    one), before the table's expressions. v79.10 (A4, review): a row with its document's name is that document -- a
    corpus_expected law or an exact table entry by the name's equality only (corpus_laws.law_of_document; never a
    citation or a number read on the name, never the code's sigla or citation beside it: «Legge 604/1966» is not the L.
    604/1966, a «c.d.s.» row of «Codice della strada commentato 2024» not the d.lgs. 285/1992); the code alone (a
    label: its archive name, the sigla «c.d.s.» as the whole code, a citation -- corpus_laws.law_for) only without one."""
    from . import corpus_laws
    code_t, doc_t = _text(code), _text(doc)
    if not doc_t and _STRADA_CODE_RE.search(code_t):
        return "strada", "codice_della_strada"
    if ordinary_code(code, doc):
        return CODE, ""
    exp = corpus_laws.law_of_document(doc_t) if doc_t else expected_law(code_t)
    if exp:
        law = _linked(exp)
        if law:
            return str(law.get("family") or OTHER), str(law["id"])
        return ("mediazione" if exp == "d.lgs. 28/2010" else "modulo"), exp
    if doc_t:       # the code beside the name: the table's other entries; the name: an exact entry by itself only
        tries = ([(code_t, False, False)] if code_t and code_t != doc_t else []) + [(doc_t, True, True)] + (
            [(_text(code, doc), True, False)] if code_t and code_t != doc_t else [])
    else:
        tries = [(code_t, False, True)] if code_t else []
    for part, name_only, exact_entries in tries:
        law = table_law(part, name_only=name_only, exact_entries=exact_entries)
        if law:
            return str(law.get("family") or OTHER), str(law["id"])
    return OTHER, ""


def institution_texts(items: Sequence[Any]) -> List[str]:
    """v79.10 (A5): the first read's institutions as words -- a string as it is; a read_institutions dict (interactive_
    flow) by its name, its rubricated name and its claim, each once."""
    out: List[str] = []
    for x in items or []:
        parts = [x.get(k) for k in ("name", "rubricated", "claim")] if isinstance(x, dict) else [x]
        for part in parts:
            text = " ".join(str(part or "").split())
            if text and text not in out:
                out.append(text)
    return out


def institution_laws(institutions: Sequence[Any]) -> Dict[str, str]:
    """v79.19.22 (item 0): {law id: the institution} -- the laws the register maps each first-read institution to: every
    data/institution_laws.json entry naming it (its «law») and the «laws» of every institution module it names
    (data/institution_modules.json), read on its name and rubricated name as lawyer_method.governing_law reads them;
    a code never. Replaces v79.19.21's family map: «permesso di costruire» (the amministrativo module: L. 241/1990,
    d.P.R. 380/2001, d.lgs. 165/2001) admits the TU edilizia, never the Codice dei beni culturali of the same family."""
    from . import lawyer_method
    out: Dict[str, str] = {}
    for inst in institutions or []:
        names = lawyer_method.institution_names([inst])
        text = " ".join(names)
        if not text:
            continue
        laws = [str(e["law"]) for e in lawyer_method.institution_laws() if any(rx.search(text) for rx in e["_rx"])]
        laws += [str(x) for m in lawyer_method.institution_modules().get("modules") or []
                 if lawyer_method.module_hit(m, text, context=False) for x in m.get("laws") or []]
        name = (inst.get("name") or inst.get("rubricated")) if isinstance(inst, dict) else inst
        for law in laws:
            law_id = classify(law, "")[1]
            if law_id and law_id not in out:
                out[law_id] = " ".join(str(name or "").split())
    return out


def mapped_laws(rows: Sequence[Dict[str, Any]]) -> List[str]:
    """v79.19.21 (item 2): the table laws the rulings map points to -- a row the map confirmed (_map), its law's id."""
    out: List[str] = []
    for r in rows or []:
        ref = r.get("_article") if r.get("_map") else None
        if ref and len(ref) == 2:
            law = classify(ref[1], str((r.get("d") or {}).get("name") or ""))[1]
            if law and law not in out:
                out.append(law)
    return sorted(out)


def context(case: str, words: str = "", institutions: Sequence[Any] = (), frame_matter: str = "",
            case_families: Sequence[str] = (), mapped: Sequence[str] = (), frame_parties: Sequence[str] = (),
            consumer_party: str = "") -> Dict[str, Any]:
    """The case's family context: the words the signals are read in (the first read's, else the case's), the active
    modules' laws, the professional counterparty (B3), the case's own text (a law the user names). v79.10 (A5): the
    first read's institutions as words («institutions»: the «istituto» override door; a read_institutions dict is read
    by its name, rubricated name and claim -- v79.9 joined the dicts themselves). v79.12.1: the modules from
    lawyer_method.module_input -- the institutions as given (a dict's claim never switches a module on), the same input
    as the answer stage's; «modules_active» each with the signal that switched it on. v79.19.12 (item 3): a rito that
    takes the case's families (special_laws.takes_case_families: civile) admits case_families too -- the case's
    registered families (interactive_flow.first_read_documents' «families»: the frame's matter and the first read's);
    «frame_sources» {family: «rito» | «caso»}. v79.19.21 (item 2): a table law is admitted by the frame's verified
    matter («frame_families»: the rito's families only -- the case's «caso» families come from the signals and admit
    nothing, kept in «case_families»), by a first-read institution the register maps to the law («institution_laws»:
    v79.19.22 item 0, the law itself), by the rulings map («mapped_laws»: mapped) -- never by its signal («signals»:
    advisory)."""
    from . import lawyer_method, special_laws
    insts = institution_texts(institutions)
    mctx = lawyer_method.module_input(case, institutions)     # v79.12.1: the answer stage's input, institutions whole
    mods = lawyer_method.active_modules(mctx)
    sources = {f: "rito" for f in special_laws.rito_families(frame_matter)}
    if special_laws.takes_case_families(frame_matter):         # v79.19.12 (item 3): civile -- the case's families too
        for f in case_families or ():
            if f and f not in sources:
                sources[f] = "caso"
    return {"case": case or "", "words": words or case or "", "signals": special_laws.signals(words or case or ""),
            "module_laws": sorted({x for m in mods for x in m.get("laws") or []}),
            "modules": [m["id"] for m in mods], "professional": lawyer_method.professional_counterparty(mctx),
            "sale": lawyer_method.sale_contract(case or ""),                   # v79.12.5 (item 10)
            "qualifier": lawyer_method.counterparty_qualifier(mctx),           # v79.12.5 (item 10)
            "modules_active": lawyer_method.modules_active(mods),                  # v79.12.1: each with its signal
            "institutions": insts,
            # v79.14.1 (item 3): the administrative act against the client (its words), the modules it refused
            "admin_act": bool(mctx.get("admin_act_words")), "admin_act_words": list(mctx.get("admin_act_words") or []),
            "modules_refused_no_act": list(mctx.get("modules_refused_no_act") or []),
            # v79.19.11 (item 3): the case frame's verified matter and the register's families for it -- v79.19.21
            # (item 2): the rito's only; the case's (the signals') advisory
            "frame_matter": frame_matter or "", "frame_families": [f for f, x in sources.items() if x == "rito"],
            "frame_sources": sources,                                           # v79.19.12 (item 3)
            "case_families": [f for f, x in sources.items() if x == "caso"],
            "institution_laws": institution_laws(institutions),                # v79.19.22 (item 0)
            "mapped_laws": sorted(set(mapped or ())),
            "frame_parties": [str(x) for x in frame_parties or () if str(x or "").strip()],     # v79.19.29 (E)
            "consumer_party": consumer_party or ""}       # v79.19.32: the frame's consumer (interactive_flow.frame_consumer)


def frame_family(row: Dict[str, Any], ctx: Dict[str, Any]) -> str:
    """v79.19.11 (item 3): the family of a row's law when the case frame's verified matter admits it (ctx
    «frame_families»: special_laws.rito_families), else "" -- a table law's row only (a code, a corpus_expected module
    law: their own rules)."""
    fams = ctx.get("frame_families") or ()
    ref = (row or {}).get("_article")
    if not fams or not ref or len(ref) != 2:
        return ""
    family, law = classify(ref[1], str(((row or {}).get("d") or {}).get("name") or ""))
    is_table = bool(law) and law not in corpus_expected_laws()
    return family if is_table and family in fams else ""


def registered_by(row: Dict[str, Any], ctx: Dict[str, Any]) -> str:
    """v79.19.21 (item 2): a table law's row an institution (the register: «istituto nel registro: «…»») or the rulings
    map («mappa delle sentenze») admits -- its by, else "" (the special-law gate's door: its signal aside)."""
    ref = (row or {}).get("_article")
    if not ref or len(ref) != 2:
        return ""
    family, law = classify(ref[1], str(((row or {}).get("d") or {}).get("name") or ""))
    is_table = bool(law) and law not in corpus_expected_laws()
    if not is_table:
        return ""
    inst = (ctx.get("institution_laws") or {}).get(law)            # v79.19.22 (item 0): the law, not its family
    if inst:
        return f"{INSTITUTION_RULE}: «{inst}»"
    return RULINGS_RULE if law in (ctx.get("mapped_laws") or ()) else ""


def _signal_hit(law_id: str, words: str) -> str:
    """The words of the case that hold the law's signal (the nightly's «admitted by»)."""
    from . import special_laws
    law = next((x for x in special_laws.laws() if x["id"] == law_id), None)
    if not law:
        return ""
    hits = [m.group(0) for m in (r.search(words or "") for r in law["_signals"]) if m]
    if not (law["_signals"] and len(hits) == len(law["_signals"])):       # v79.10 (A4): a family's signal
        hits = next((got for got in (special_laws.family_signal(f, words or "") for f in law.get("_families") or [])
                     if got), [])
    return ", ".join(f"«{h}»" for h in hits)


def user_named(family: str, law_id: str, law: str, ctx: Dict[str, Any]) -> bool:
    return bool(naming(ctx.get("case") or "", law_id, law, ctx.get("_doc") or ""))


def naming(text: str, law_id: str, law: str, doc: str, aliases: bool = False) -> str:
    """v79.10 (A5): the words of the text that name the document, "" when none -- a table law by its code expression or
    its number/year; a corpus_expected law by its number/year; any other by the document's own number/year. aliases:
    a corpus_expected alias too (the law's, or the table law's of the same number/year) -- the «istituto» door."""
    from . import special_laws
    if not text:
        return ""
    number = year = ""
    if law_id:
        entry = next((x for x in special_laws.laws() if x["id"] == law_id), None)
        if entry:
            m = entry["_code"].search(text)
            if m:
                return m.group(0)
            number, year = str(entry.get("number") or ""), str(entry.get("year") or "")
            if _by_number(text, number, year):
                return f"{number}/{year}"
    if law:
        from . import corpus_laws
        spec = (corpus_laws.expected().get("laws") or {}).get(law) or {}
        number, year = str(spec.get("number") or ""), str(spec.get("year") or "")
        if _by_number(text, number, year):
            return f"{number}/{year}"
    else:                                   # v79.9: a table law not named by its entry -- the document's own number
        from . import corpus_laws           # v79.10 (A4): never a corpus_expected law's number in another name
        own, own_year = own_number(doc)
        if corpus_laws.reserved(own, own_year):
            own = own_year = ""
        if _by_number(text, own, own_year):
            return f"{own}/{own_year}"
        number, year = (number, year) if number else (own, own_year)
    if aliases and number and year:
        low = text.lower()
        for alias in _aliases(law, number, year):
            if alias and alias in low:
                return alias
    return ""


def _aliases(law: str, number: str, year: str) -> List[str]:
    """The corpus_expected aliases of the law (or of the expected law with the same number and year), lower case."""
    from . import corpus_laws
    laws = corpus_laws.expected().get("laws") or {}
    specs = [laws[law]] if law in laws else [s for s in laws.values()
                                            if str(s.get("number") or "") == number and str(s.get("year") or "") == year]
    return [str(a).lower() for s in specs for a in s.get("aliases") or []]


_OWN_NUMBER_RE = re.compile(r"\b(\d{1,4})\s*/\s*((?:19|20)\d{2})\b|\bn\.?\s*º?\s*(\d{1,4})\b")
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def own_number(doc: str) -> Tuple[str, str]:
    """A document's own number and year («Legge 4 maggio 1983, n. 184» -> 184, 1983; «D.lgs. 297/1994»)."""
    m = _OWN_NUMBER_RE.search(doc or "")
    if not m:
        return "", ""
    if m.group(1):
        return m.group(1), m.group(2)
    year = _YEAR_RE.search(doc or "")
    return m.group(3), year.group(0) if year else ""


def admitted(code: Any, doc: Any, ctx: Dict[str, Any], number: str = "") -> Tuple[bool, str, str]:
    """(admitted, family, by): by -- «codice», «default», the module, the signal's words, «nominata dall'utente»;
    v79.10 (A5): «override: …» for a first-read institution naming the document (decide). v79.12.5 (item 10): number,
    the article's (the consumer code's scope)."""
    d = decide(code, doc, ctx, number=number)
    return d["ok"], d["family"], d["by"]


# v79.19.32: the Codice del consumo is admitted when the frame names a consumer party (interactive_flow.frame_consumer)
CONSUMER_LAWS = ("codice_del_consumo", "d.lgs. 206/2005")
CONSUMER_RULE = "consumatore nel quadro: "


def decide(code: Any, doc: Any, ctx: Dict[str, Any], row: Optional[Dict[str, Any]] = None,
           number: str = "") -> Dict[str, Any]:
    """v79.10 (A5): {ok, family, by, door, signal} -- the family rules (the codes, the defaults, a module's law, a table
    law's signal); a document they refuse admitted through an override door: the user naming the law («utente», by
    «nominata dall'utente» as in v79.9 -- which also wins the by when the rules admit it, then no override), a first-read
    institution naming it («istituto»: ctx["institutions"]), the row a first-read whole-name hit («nome intero»: row).
    door "" when the family rules admitted it (or nothing did). v79.12.5 (item 10): number (else the row's) -- the
    consumer code's sale block outside a sale is no default (its «why»: consumer_scope's)."""
    family, law = classify(code, doc)
    if not number and row is not None and row.get("_article"):
        number = str(row["_article"][0])
    out = {"ok": True, "family": family, "by": CODE, "door": "", "signal": ""}
    if family == CODE and act_gated_code(code or doc) and not ctx.get("admin_act", True):
        # v79.14.1 (item 3): a c.p.a. article never enters a case with no administrative act against the client -- the
        # user naming the code or the article aside (gate's «articolo» door; the code named in the case's words)
        said = _cpa_named(ctx.get("case") or "")
        if said:
            return {**out, "by": "nominata dall'utente", "door": DOOR_USER, "signal": said}
        return {**out, "ok": False, "family": "amministrativo", "by": "", "why": NO_ACT_WHY}
    if family == CODE:
        return out
    is_table = bool(law) and law not in (corpus_expected_laws())
    law_id, exp_law, text = (law if is_table else ""), ("" if is_table else law), _text(code, doc)
    said = naming(ctx.get("case") or "", law_id, exp_law, text)
    only = special_laws_admitted_only(law_id)
    if only:                # v79.19.29 (E): this law only on its own conditions -- every rule and door aside
        if said and "named" in only:
            return {**out, "by": "nominata dall'utente", "door": DOOR_USER, "signal": said}
        by = restricted_by(law_id, only, ctx)
        return {**out, "by": by} if by else {**out, "ok": False, "by": "", "why": RESTRICTED_WHY}
    if law in CONSUMER_LAWS and ctx.get("consumer_party"):        # v79.19.32: a consumer in the frame
        return {**out, "by": CONSUMER_RULE + ctx["consumer_party"]}
    rule = _family_rule(family, law, is_table, ctx, number)
    if said:
        return {**out, "by": "nominata dall'utente", "door": "" if rule else DOOR_USER, "signal": "" if rule else said}
    if rule:
        return {**out, "by": rule}
    scope = _consumer_scope(family, number, ctx) if ctx.get("professional") else ""
    for inst in ctx.get("institutions") or []:
        got = naming(str(inst), law_id, exp_law, text, aliases=True)
        if got:
            signal = f"«{got}» in «{inst}»" if got != inst else f"«{inst}»"
            return {**out, "by": OVERRIDE + signal, "door": DOOR_INSTITUTION, "signal": signal}
    if row is not None and row.get("_first_read"):
        from . import topic_groups
        if not topic_groups.keyword_hit(row):
            signal = f"«{row['_first_read']}»"
            return {**out, "by": OVERRIDE + signal, "door": DOOR_WHOLE_NAME, "signal": signal}
    if not scope and act_refused(family, law, ctx):     # v79.14.1 (item 3): the family's signal without the act
        scope = NO_ACT_WHY
    signal = signal_only(law, is_table, ctx)            # v79.19.21 (item 2): what the signal alone would have admitted
    if signal and not scope:
        scope = SIGNAL_ONLY_WHY
    return {**out, "ok": False, "by": "", **({"why": scope} if scope else {}), **({"signal_only": signal} if signal else {})}


_CPA_NAMED_RE = re.compile(r"\bc\.\s*p\.\s*a\.|\bcodice\s+del\s+processo\s+amministrativo\b", re.IGNORECASE)


def _cpa_named(case: str) -> str:
    """v79.14.1 (item 3): the words of the case naming the c.p.a. («c.p.a.», «codice del processo amministrativo»)."""
    m = _CPA_NAMED_RE.search(case or "")
    return m.group(0) if m else ""


def act_refused(family: str, law: str, ctx: Dict[str, Any]) -> bool:
    """v79.14.1 (item 3): a document of an act-gated family (data/administrative_act.json «families») the case's words
    would admit by its family signal but for the missing act -- refused for lack of the signal (counted)."""
    from . import special_laws
    if ctx.get("admin_act", True) or family not in act_table()["families"]:
        return False
    return bool(special_laws.family_signal(family, ctx.get("words") or ctx.get("case") or "", act=False))


def _consumer_scope(family: str, number: str, ctx: Dict[str, Any]) -> str:
    """v79.12.5 (item 10): why a consumer-code article is out of the default family's scope (lawyer_method.consumer_scope:
    the sale block only for a sale), "" otherwise."""
    if family != "consumo" or not number:
        return ""
    from . import lawyer_method
    return lawyer_method.consumer_scope(number, bool(ctx.get("sale", True)))


FRAME_RULE = "materia del quadro"         # v79.19.11 (item 3): the family rule's «by» for the frame's families
INSTITUTION_RULE = "istituto nel registro"  # v79.19.21 (item 2): a first-read institution the register maps to the law
RULINGS_RULE = "mappa delle sentenze"       # v79.19.21 (item 2): the rulings map points to the law
SIGNAL_ONLY_WHY = "solo il segnale del dominio: né la materia del quadro, né un istituto, né la mappa delle sentenze"
TENDER_RULE = "gara nel testo"              # v79.19.29 (E): a restricted law's signal (the Codice degli Appalti's: a tender)
PUBLIC_RULE = "parte pubblica nel quadro"   # v79.19.29 (E): a public entity among the verified frame's parties
RESTRICTED_WHY = "ammessa solo con una gara, una parte pubblica nel quadro o il codice nominato"     # v79.19.29 (E)
ADMITTED_BY = ((FRAME_RULE, "matter"), (INSTITUTION_RULE, "institution"), (RULINGS_RULE, "rulings"),
               (TENDER_RULE, "tender"), (PUBLIC_RULE, "public_party"))


def special_laws_admitted_only(law_id: str) -> List[str]:
    from . import special_laws
    return special_laws.admitted_only_by(law_id) if law_id else []


def restricted_by(law_id: str, only: Sequence[str], ctx: Dict[str, Any]) -> str:
    """v79.19.29 (E): the by of a restricted table law (special_laws «admitted_only_by») -- its signal in the words
    (TENDER_RULE), a public entity among the frame's parties (PUBLIC_RULE) -- "" when neither holds (the case naming it
    is decide's)."""
    from . import special_laws
    if "signal" in only and (ctx.get("signals") or {}).get(law_id):
        return f"{TENDER_RULE}: {_signal_hit(law_id, ctx.get('words') or '')}".rstrip(": ")
    party = special_laws.public_party(law_id, ctx.get("frame_parties") or ()) if "public_party" in only else ""
    return f"{PUBLIC_RULE}: «{party}»" if party else ""


def restricted(row: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
    """v79.19.29 (E): for the special-law gate's door -- None when the row's law is no restricted one (the doors as
    before); else its by under decide's restriction ("" refused: no door admits it)."""
    ref = (row or {}).get("_article")
    if not ref or len(ref) != 2:
        return None
    _, law = classify(ref[1], str(((row or {}).get("d") or {}).get("name") or ""))
    is_table = bool(law) and law not in corpus_expected_laws()
    if not is_table or not special_laws_admitted_only(law):
        return None
    d = decide(ref[1], str(((row or {}).get("d") or {}).get("name") or ""), ctx, row, number=str(ref[0]))
    return str(d.get("by") or "") if d.get("ok") else ""


def admitted_by(by: Any) -> str:
    """v79.19.21 (item 2): «matter» | «institution» | «rulings» for a table law's by, "" for any other."""
    return next((tag for rule, tag in ADMITTED_BY if str(by or "").startswith(rule)), "")


def _family_rule(family: str, law: str, is_table: bool, ctx: Dict[str, Any], number: str = "") -> str:
    """The family rule admitting the document (its by), "" when none: a default family (consumo with a professional
    counterparty; v79.12.5 item 10: the sale block only for a sale), an active module's law, a table law's number/year
    among the module's laws. v79.19.21 (item 2): a table law by the frame's verified matter, a first-read institution
    the register maps to the law (v79.19.22 item 0: that law only), the rulings map -- never by its domain signal alone
    (advisory: signal_only)."""
    if family in DEFAULT_FAMILIES:
        if family == "consumo" and (not ctx.get("professional") or _consumer_scope(family, number, ctx)):
            return ""
        return "default"
    if not is_table and law and law in (ctx.get("module_laws") or []):
        return "modulo " + ", ".join(ctx.get("modules") or [])
    if is_table and law_module(law, ctx):
        return "modulo " + ", ".join(ctx.get("modules") or [])
    if is_table and family in (ctx.get("frame_families") or ()):      # v79.19.11 (item 3): the frame's matter
        return f"{FRAME_RULE}: {ctx.get('frame_matter') or ''}"
    inst = (ctx.get("institution_laws") or {}).get(law) if is_table else None     # v79.19.22 (item 0)
    if inst:                                                         # v79.19.21 (item 2)
        return f"{INSTITUTION_RULE}: «{inst}»"
    if is_table and law in (ctx.get("mapped_laws") or ()):
        return RULINGS_RULE
    return ""


def signal_only(law: str, is_table: bool, ctx: Dict[str, Any]) -> str:
    """v79.19.21 (item 2): the words of the case holding a refused table law's domain signal -- what admitted it before
    («segnale …»), "" when it has none."""
    if not is_table or not (ctx.get("signals") or {}).get(law):
        return ""
    return _signal_hit(law, ctx.get("words") or "") or "nei fatti"


def corpus_expected_laws() -> List[str]:
    from . import corpus_laws
    return list((corpus_laws.expected().get("laws") or {}).keys())


def law_module(law_id: str, ctx: Dict[str, Any]) -> bool:
    """A table law that is also an active module's law. v79.10 (A4): the entry's «expected» law (the corpus_expected
    law it is) among the module's laws -- never by number and year."""
    from . import special_laws
    entry = next((x for x in special_laws.laws() if x["id"] == law_id), None)
    return bool(entry and entry.get("expected")) and entry["expected"] in (ctx.get("module_laws") or [])


def gate(rows: Sequence[Dict[str, Any]], ctx: Dict[str, Any], named: set, source: str = "retrieval",
         overrides: Optional[List[Dict[str, Any]]] = None, frame_kept: Optional[List[Dict[str, Any]]] = None
         ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(kept, dropped, admitted outside the codes): a row whose document the case's families do not admit goes, unless
    the user names its article (named: keys). v79.10 (A5): or an override door admits it (decide; the article door
    after the user's and the institution's, the whole-name door last) -- each appended to overrides {doc, article,
    door, signal, source}; a row the family rules admit is never one. v79.19.12 (item 3): frame_kept -- each row the
    frame's families admitted (_family_rule «materia del quadro»), {article, doc, family, from: «rito» | «caso»}."""
    from .interactive_flow import _key, _label
    kept, dropped, outside = [], [], []
    for r in rows or []:
        ref = r.get("_article")
        if not ref or len(ref) != 2:
            kept.append(r)
            continue
        doc = str((r.get("d") or {}).get("name") or "")
        d = decide(ref[1], doc, ctx, None if _key(ref) in named else r, number=str(ref[0]))
        ok, family, by = d["ok"], d["family"], d["by"]
        door, signal = d["door"], d["signal"]
        if not ok and _key(ref) in named:
            ok, by, door, signal = True, "articolo nominato dall'utente", DOOR_ARTICLE, f"«{_label(ref)}»"
        if ok and door and overrides is not None:
            item = {"doc": doc or str(ref[1]), "article": _label(ref), "door": door, "signal": signal, "source": source}
            if item not in overrides:
                overrides.append(item)
        if not ok:
            dropped.append({"article": _label(ref), "doc": doc or str(ref[1]), "family": family, "source": source,
                            **({"why": d["why"]} if d.get("why") else {}),       # v79.12.5 (item 10)
                            **({"signal_only": d["signal_only"]} if d.get("signal_only") else {})})   # v79.19.21
            continue
        if family != CODE:
            item = {"doc": doc or str(ref[1]), "family": family, "by": by,
                    **({"admitted_by": admitted_by(by)} if admitted_by(by) else {})}        # v79.19.21 (item 2)
            if item not in outside:
                outside.append(item)
        if frame_kept is not None and str(by or "").startswith(FRAME_RULE):
            item = {"article": _label(ref), "doc": doc or str(ref[1]), "family": family,
                    "from": (ctx.get("frame_sources") or {}).get(family, "rito"), "source": source}
            if item not in frame_kept:
                frame_kept.append(item)
        kept.append(r)
    return kept, dropped, outside


def rescued(row: Dict[str, Any], ctx: Dict[str, Any], named: set, source: str = "special_law_gate",
            overrides: Optional[List[Dict[str, Any]]] = None) -> bool:
    """v79.10 (A5, review): a row another gate drops (special_laws.gate: a table law without its signal, which runs
    before this gate) kept all the same when an override door admits its document (gate(): decide's doors) -- appended
    to overrides like gate()'s, source the other gate's. A row only the family rules would admit is not rescued: the
    special-law gate's own rule stands, the safety valve is the doors. v79.19.30 (the matter map's register, 1 Dec):
    a first-read institution the register maps to the law («istituto nel registro») is a door here too -- the same
    institution an alias door rescued would otherwise lose its law the day the register lists it."""
    got: List[Dict[str, Any]] = []
    kept, _, _ = gate([row], ctx, named, source, got)
    if kept and not got:
        from .interactive_flow import _label
        ref = row.get("_article")
        doc = str((row.get("d") or {}).get("name") or "")
        if ref and len(ref) == 2:
            d = decide(ref[1], doc, ctx, row, number=str(ref[0]))
            if str(d.get("by") or "").startswith(INSTITUTION_RULE):
                got = [{"doc": doc or str(ref[1]), "article": _label(ref), "door": DOOR_INSTITUTION,
                        "signal": str(d["by"]), "source": source}]
    if not (kept and got):
        return False
    if overrides is not None:
        overrides += [x for x in got if x not in overrides]
    return True


def label_admitted(label: str, ctx: Dict[str, Any], named: Sequence[str] = ()) -> Tuple[bool, str, str]:
    """A candidate's article label («117 d.lgs. 385/1993», «1453 c.c.») -- admitted as gate() would. v79.10 (A5): the
    «utente» and «istituto» override doors included (admitted -> decide): a candidate on an overridden document stays."""
    if label in (named or ()):
        return True, "", "articolo nominato dall'utente"
    number, _, code = str(label or "").partition(" ")
    code = _LABEL_TAIL_RE.sub("", _LABEL_HEAD_RE.sub("", code))     # «61 n. 11 c.p.», «2051 c.c. co. 2»
    got = admitted(code, "", ctx, number)                           # v79.12.5 (item 10): the consumer scope
    if not got[0]:                                                  # v79.10 (A5, review): the retrieval's doors
        carried = carried_override(number, code, ctx)
        if carried:
            return True, got[1], carried
        carried = carried_admission(code, ctx)                      # v79.19.21 (item 2)
        if carried:
            return True, got[1], carried
    return got


def carried_admission(code: str, ctx: Dict[str, Any]) -> str:
    """v79.19.21 (item 2): the retrieval gate's admission of the label's document by the matter, an institution or the
    rulings map (ctx["admitted_by"]: state["family_gate"]["admitted_by"], carried by lawyer_method.family_context) --
    its by, "" when none. Matched by the document's code (its name for a table law's row)."""
    from .topic_step import _code
    want, law = _code(code), classify(code, "")[1]
    for a in ctx.get("admitted_by") or []:
        if want and isinstance(a, dict) and (_code(str(a.get("doc") or "")) == want or (law and a.get("law") == law)):
            return str(a.get("by") or "")
    return ""


def admissions(admitted_docs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """v79.19.21 (item 2): the family_gate log's «admitted_by» -- each table law the gate admitted by the matter, an
    institution or the rulings map, once: {law, doc, family, admitted_by, by}."""
    out: List[Dict[str, Any]] = []
    for x in admitted_docs or []:
        tag = x.get("admitted_by") if isinstance(x, dict) else ""
        if not tag:
            continue
        item = {"law": classify(x.get("doc") or "", x.get("doc") or "")[1], "doc": x.get("doc") or "",
                "family": x.get("family") or "", "admitted_by": tag, "by": x.get("by") or ""}
        if not any(o["doc"] == item["doc"] for o in out):
            out.append(item)
    return out


def carried_override(number: str, code: str, ctx: Dict[str, Any]) -> str:
    """v79.10 (A5, review): the retrieval gate's override that admitted the label's document (ctx["overrides"]: the
    gate's overrides list, state["family_gate"]["overrides"], carried into the method's ctx by lawyer_method.
    family_context) -- its by, "" when none. A candidate on an article the retrieval admitted through a door is not out
    of family: the «nome intero» door (it needs the row, label_admitted has none) and an institution only interactive_
    flow.read_institutions reads (the alternatives, the rubricated names). Matched by the document's code; the «articolo»
    door by the article too (the user named that article only)."""
    from . import corpus_laws
    from .topic_step import _code
    want, own = _code(code), own_number(code)
    law = corpus_laws.law_for(code)         # v79.10 (A4): a corpus_expected law -- by its archive names only
    if law or corpus_laws.reserved(*own):
        own = ("", "")
    for o in ctx.get("overrides") or []:
        if not want or not isinstance(o, dict):
            continue
        num, _, got = str(o.get("article") or "").partition(" ")
        same = _code(got) == want or (all(own) and own_number(str(o.get("doc") or got)) == own)   # «l. 184/1983»
        if not same and law:            # v79.10 (A4, review): the override's document by its name only
            doc = corpus_laws.norm(o.get("doc"))
            same = law == (corpus_laws.law_of_document(doc) if doc else corpus_laws.law_for(got))
        if not same or (o.get("door") == DOOR_ARTICLE and num != str(number)):
            continue
        return {DOOR_USER: "nominata dall'utente", DOOR_ARTICLE: "articolo nominato dall'utente"}.get(
            str(o.get("door") or ""), OVERRIDE + str(o.get("signal") or ""))
    return ""


_LABEL_HEAD_RE = re.compile(r"^(?:(?:n\.|co\.|comma|lett\.)\s*[\w-]+,?\s*)+", re.IGNORECASE)
_LABEL_TAIL_RE = re.compile(r"\s+co\.\s*\d+.*$")


def alarm(dropped_graded: Dict[str, Any], minimum: int = FAMILY_ALARM_MIN) -> List[Dict[str, Any]]:
    """v79.10 (A5): the documents the gate dropped that held minimum or more graded-relevant articles (grade >= 2, the
    shadow grading) -- «we just cut the governing law»; a proxy entry (FAMILY_GATE_SHADOW_GRADE off: the distinct
    dropped articles, never graded) counts its dropped articles, marked proxy. Each {doc, n, articles, proxy}, the
    largest first."""
    out = []
    for doc, x in (dropped_graded or {}).items():
        if not isinstance(x, dict):
            continue
        proxy = bool(x.get("proxy"))
        n = int((x.get("dropped_articles") if proxy else x.get("graded_relevant")) or 0)
        if n >= minimum:
            out.append({"doc": doc, "n": n, "articles": list(x.get("articles") or []), "proxy": proxy})
    return sorted(out, key=lambda a: -a["n"])
