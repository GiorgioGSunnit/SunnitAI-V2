"""INTERACTIVE_CASE_FIRST (A): the first read of a case -- one bounded model call on the case text and the user's message,
before any anchoring: the client and the goal, the facts, what the case does not say, and the hypotheses (the main line,
the subordinate line, the other side's likely line), each naming the legal institutions it rests on (never article
numbers) with the facts it needs proven and the evidence to collect.

It runs beside the analysis and retrieval (start(): a thread), so it adds no wall time; its answer is taken when
retrieval ends, waiting READ_SECONDS from the start; 79.19.40.18 (part 1): a read not back by then is asked once more
and waited for up to twice READ_SECONDS (Pending.result: never dropped silently -- channel_missing). Every list is bounded and every string cut
(clean()); a reply that does not parse is no read. The user's request is never one of the facts (not_request()).

79.19.38 (B, READ_TWICE, default off since the B2 measure): the read is the one judgement with nothing under it -- on
the lent car its hypothesis was theft in 6 of 14 saved runs and appropriazione indebita in 6. It is made twice in
parallel (same prompt, two calls: PairedPending, no wall time beyond the slower) and the two are paired (pair): the
institutions and the hypotheses are the union, each hypothesis only one reading named marked with it («readings»).
posture.choose_charge settles a hypothesis charge only when both readings name the same article; otherwise none, and
each reading's offence is a candidate of the line step (logged first_read_pair). 79.19.38 addendum (Flav, 4 Dec): the
agreement is on the readings' own hypotheses (the articles their own names designate, posture.named_articles), the
scoring after, among the agreed; the institutions both readings name searched first
(interactive_flow.read_institutions); a reading that timed out or failed leaves the other a single read, as before
READ_TWICE. B2 (4 Dec, the lent car's saved prompt): idle the server repeats itself (calls 2-5 of 5 byte-identical),
beside other calls never (5 of 5 distinct), and the main hypothesis was «Furto» in all 10 -- two readings agreeing
confirm the model's pick is stable, not that it is right: READ_TWICE ships off (the flag kept). READ_SECONDS 30 (was
20): the read took 18-25 s.
"""

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

READ_SECONDS = 30.0            # 79.19.38 (Flav, 4 Dec): was 20 -- the read took 18-25 s on the lent car's prompt (B2)
READ_TOKENS = 2200              # v60e: the lines of up to three parties when the client is not known; v60g: four, and
                                # the alternative qualifications
LINES = ("principale", "subordinata", "controparte")
MAX_FACTS, MAX_UNKNOWN, MAX_HYPOTHESES, MAX_ITEMS = 12, 6, 12, 4
MAX_PARTIES, MAX_ALTERNATIVES = 6, 4
TOPUP_MIN_SECONDS = 6.0         # v60g (4): the top-up for the parties left without lines, only with this much budget left
TEXT_CHARS = 220
# 79.19.38 (B): the first read made twice in parallel, the two paired (pair) -- default off (B2, 4 Dec)
READ_TWICE_FLAG = "READ_TWICE"

_SYSTEM = (
    "Sei un avvocato esperto. Leggi il caso e la richiesta dell'utente PRIMA di cercare qualsiasi norma, e rispondi con "
    "un JSON con ESATTAMENTE queste chiavi:\n"
    "- cliente: {nome, ruolo} -- la parte che l'utente assiste se il testo lo dice, altrimenti nome \"\";\n"
    "- clienti: [{nome, ruolo}] -- TUTTE le parti che l'utente assiste se il testo ne indica più d'una (più parti "
    "assistite dallo stesso avvocato), altrimenti la sola del cliente o [];\n"
    "- obiettivo: che cosa vuole ottenere il cliente, in una frase;\n"
    "- fatti: i fatti del caso, uno per voce, come il testo li dice (al massimo 12; mai la domanda o la richiesta "
    "dell'utente);\n"
    "- non_detto: i fatti rilevanti che il caso NON dice (al massimo 6);\n"
    "- parti: ogni persona, società o ente che il caso nomina come parte, {nome, ruolo}, compresa la persona offesa "
    "(la vittima del reato o del danno) anche se non ha un nome (\"la persona offesa\"); mai una persona deceduta;\n"
    "- ipotesi: al massimo 12 voci {parte, linea, tesi, istituti, rubricati, da_provare, prove}: parte è il nome della "
    "parte di cui è la linea; se il testo dice chi l'utente assiste, tutte le linee sono di quella parte; se NON lo "
    "dice, dai le linee di OGNI parte di \"parti\" che l'utente potrebbe assistere, compresa la persona offesa (al "
    "massimo quattro parti, mai una persona deceduta), ognuna con le sue; linea è \"principale\" (la tesi più forte "
    "per quella parte), \"subordinata\" (se la principale cade) o \"controparte\" (la linea che l'altra parte "
    "probabilmente sosterrà contro di lei); tesi in una frase; istituti: gli istituti giuridici su cui si regge, per nome (<nome "
    "dell'istituto>), MAI numeri di articolo; "
    "rubricati: per ciascun istituto, nello stesso ordine, il suo nome come rubricato nel codice (la rubrica "
    "dell'articolo che lo disciplina, <rubrica>), MAI numeri di articolo; "
    "da_provare: i fatti che vanno provati; prove: le prove da raccogliere.\n"
    "- qualificazioni_alternative: al massimo 4 voci {istituto, rubricato, perche, fatti}: le ALTRE qualificazioni "
    "giuridiche degli stessi fatti, diverse da quelle delle ipotesi (due fattispecie vicine per lo stesso fatto), ciascuna con il nome come rubricato nel "
    "codice e in una frase il fatto che la farebbe preferire; fatti: \"sì\" se un fatto che il caso dice la sostiene, "
    "\"no\" se nessun fatto del caso la sostiene; MAI numeri di articolo.\n"
    "Non inventare fatti. Rispondi SOLO con il JSON.")
TOPUP = ("PARTI SENZA LINEE: {parties}. Dai SOLO le ipotesi (principale, subordinata, controparte) di queste parti, "
         "con \"parte\" uguale al loro nome; le altre chiavi possono restare vuote.")


def facts_verdict(value: Any) -> str:
    """v65: the first read's «fatti» of an alternative -- "si", "no", or "" when it gave none."""
    low = " ".join(str(value or "").lower().split())
    if low in ("sì", "si", "yes", "true", "vero"):
        return "si"
    if low in ("no", "false", "falso") or re.match(r"no\b", low):
        return "no"
    return ""


def _cut(value: Any, chars: int = TEXT_CHARS) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= chars else text[:chars].rsplit(" ", 1)[0] + "…"


def _list(value: Any, top: int) -> List[str]:
    items = value if isinstance(value, list) else []
    return [x for x in (_cut(v) for v in items) if x][:top]


_ARTICLE_RE = re.compile(r"\bartt?\.\s*\d+|\b\d+(?:-[a-z]+)?\s+c\.\s*[cp]\.", re.IGNORECASE)


def _words(text: str) -> set:
    return {w[:6] for w in re.findall(r"[a-zà-ü]{4,}", (text or "").lower())}


def not_request(fact: str, request: str) -> bool:
    """A fact that is not the user's request: no question, and not most of the request's words."""
    if not fact or fact.rstrip().endswith("?"):
        return False
    asked = _words(request)
    mine = _words(fact)
    return not (asked and mine and len(mine & asked) >= max(2, int(0.7 * len(mine))))


def _points(value: Any) -> List[str]:
    """v60d: the «non_detto» items however the model writes them -- a list of strings, of objects (their values
    joined), or one string (split at semicolons and new lines)."""
    if isinstance(value, str):
        value = [p for p in re.split(r"\s*(?:;|\n|\s-\s)\s*", value) if p.strip()]
    out = []
    for v in value if isinstance(value, list) else []:
        if isinstance(v, dict):
            v = " ".join(str(x) for x in v.values() if isinstance(x, (str, int, float)) and str(x).strip())
        out.append(v)
    return out


def clean(raw: Any, request: str = "") -> Dict[str, Any]:
    """The model's reply as the read: bounded lists, cut strings, the lines among LINES, institutions without article
    numbers, the request out of the facts. {} when nothing usable."""
    if not isinstance(raw, dict):
        return {}
    client = raw.get("cliente") if isinstance(raw.get("cliente"), dict) else {}
    hypotheses = []
    for h in raw.get("ipotesi") or [] if isinstance(raw.get("ipotesi"), list) else []:
        if not isinstance(h, dict):
            continue
        line = str(h.get("linea") or "").strip().lower()
        claim = _cut(h.get("tesi"))
        if line not in LINES or not claim:
            continue
        institutions = [i for i in _list(h.get("istituti"), MAX_ITEMS) if not _ARTICLE_RE.search(i)]
        rubricated = [i for i in _list(h.get("rubricati"), MAX_ITEMS) if not _ARTICLE_RE.search(i)]    # v60e
        party = _cut(h.get("parte"), 80) or _cut(client.get("nome"), 80)       # v60e: whose line it is
        hypotheses.append({"line": line, "claim": claim, "institutions": institutions, "rubricated": rubricated,
                           "party": party,
                           "to_prove": _list(h.get("da_provare"), MAX_ITEMS), "evidence": _list(h.get("prove"), MAX_ITEMS)})
    parties = []
    for p in raw.get("parti") or [] if isinstance(raw.get("parti"), list) else []:
        name = _cut(p.get("nome"), 80) if isinstance(p, dict) else _cut(p, 80)
        if name and not any(same_party(name, x["name"]) for x in parties):
            parties.append({"name": name, "role": _cut(p.get("ruolo"), 80) if isinstance(p, dict) else ""})
    alternatives = []
    for a in raw.get("qualificazioni_alternative") or [] if isinstance(raw.get("qualificazioni_alternative"), list) else []:
        if not isinstance(a, dict):
            continue
        name, rubricated = _cut(a.get("istituto"), 80), _cut(a.get("rubricato"), 80)
        if name and not _ARTICLE_RE.search(name) and not _ARTICLE_RE.search(rubricated or ""):
            alternatives.append({"name": name, "rubricated": rubricated, "why": _cut(a.get("perche") or a.get("perché")),
                                 "facts": facts_verdict(a.get("fatti"))})      # v65: does a fact of the case hold it
    clients = []                # v79.6 (item 2): every party the user assists; the single client the one-element case
    for c in raw.get("clienti") or [] if isinstance(raw.get("clienti"), list) else []:
        name = _cut(c.get("nome"), 80) if isinstance(c, dict) else _cut(c, 80)
        if name and not any(same_party(name, x["name"]) for x in clients):
            clients.append({"name": name, "role": _cut(c.get("ruolo"), 80) if isinstance(c, dict) else ""})
    if not clients and _cut(client.get("nome"), 80):
        clients = [{"name": _cut(client.get("nome"), 80), "role": _cut(client.get("ruolo"), 80)}]
    out = {"client": {"name": _cut(client.get("nome"), 80), "role": _cut(client.get("ruolo"), 80)},
           "clients": clients[:MAX_PARTIES],
           "parties": parties[:MAX_PARTIES], "alternatives": alternatives[:MAX_ALTERNATIVES],
           "goal": _cut(raw.get("obiettivo")),
           "facts": [f for f in _list(raw.get("fatti"), MAX_FACTS) if not_request(f, request)],
           "unknown": _list(_points(raw.get("non_detto")), MAX_UNKNOWN),
           "unknown_raw": {"type": type(raw.get("non_detto")).__name__,
                           "n": len(raw.get("non_detto")) if isinstance(raw.get("non_detto"), (list, str)) else 0},
           "hypotheses": hypotheses[:MAX_HYPOTHESES]}
    return out if out["hypotheses"] or out["facts"] else {}


CLIENT_SET = ("IL CLIENTE È: {client}. Tutte le linee sono di questa parte: la principale e la subordinata a suo favore, "
              "la controparte quella che l'altra parte sosterrà contro di lei.")


def reading_call(step: str, messages: Any, call) -> Any:
    from . import defensive_generation as dg
    return dg._reading_call(step, messages, call, ok=lambda p: isinstance(p, dict))


def read(text: str, request: str = "", lang: str = "it", client: str = "", parties: Sequence[str] = ()) -> Dict[str, Any]:
    """The first read, one model call (READ_TOKENS); {} on any failure (logged). client (v60e): the party settled, all
    the lines its own (the re-read for the settled client). parties (v60g 4): only these parties' lines (the top-up)."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from . import defensive_generation as dg
    case = dg._case_text(text, request)
    human = f"CASO:\n{case}" + (f"\n\n{CLIENT_SET.format(client=client)}" if client else "") \
        + (f"\n\n{TOPUP.format(parties='; '.join(parties))}" if parties and not client else "")
    messages = [SystemMessage(content=_SYSTEM), HumanMessage(content=human)]
    try:
        # 79.19.40.18: the stored reading of this case, else the call (asked once more on a failure: channel_guard)
        raw = reading_call("first_read_topup" if parties and not client else "first_read", messages,
                           lambda: dg._chat_json(messages, max_tokens=READ_TOKENS, temperature=0))
    except Exception as exc:
        logger.warning("case_read: the first read failed: %s", exc)
        return {}
    out = clean(raw, request)
    if client and out:
        out["client"] = {**(out.get("client") or {}), "name": out.get("client", {}).get("name") or client}
        for h in out.get("hypotheses") or []:
            h["party"] = client
    return out


def same_party(a: Any, b: Any) -> bool:
    """v60e: two ways of naming one party («Mario Rossi» and «Rossi», «la compagnia Alfa» and «Alfa»)."""
    x, y = " ".join(str(a or "").lower().split()), " ".join(str(b or "").lower().split())
    if not x or not y:
        return False
    if x in y or y in x:
        return True
    words = lambda t: {w for w in re.findall(r"[a-zà-ü]{4,}", t)} - {"della", "dello", "delle", "degli", "società"}
    return bool(words(x) & words(y))


def side(hypotheses: List[Dict[str, Any]], client: str) -> List[Dict[str, Any]]:
    """v60e: the settled client's lines -- those whose party is the client; none when no line names its party (whose
    they are is not known: the caller re-reads for the client). No client: every line."""
    if not client:
        return list(hypotheses or [])
    return [h for h in hypotheses or [] if h.get("party") and same_party(h["party"], client)]


def missing_parties(read: Dict[str, Any]) -> List[str]:
    """v60g (4): with the client not known, the named parties (read["parties"]) no line is of."""
    if not read or (read.get("client") or {}).get("name"):
        return []
    hyps = read.get("hypotheses") or []
    return [p["name"] for p in read.get("parties") or []
            if p.get("name") and not any(same_party(h.get("party"), p["name"]) for h in hyps)]


def topped_up(read: Dict[str, Any], more: Dict[str, Any], parties: Sequence[str]) -> Dict[str, Any]:
    """The read with the top-up's lines of the parties asked for (each line's party one of them)."""
    if not more:
        return read
    out = dict(read)
    lines = [h for h in more.get("hypotheses") or [] if any(same_party(h.get("party"), p) for p in parties)]
    out["hypotheses"] = list(read.get("hypotheses") or []) + lines
    out["topped_up"] = {"parties": list(parties), "lines": len(lines)}
    return out


def topup_read(text: str, request: str, lang: str, read_: Dict[str, Any], seconds_left: float,
               reader=None) -> Dict[str, Any]:
    """v60g (4): the parties left without lines asked once more (one call), when TOPUP_MIN_SECONDS are left."""
    parties = missing_parties(read_)
    if not parties or seconds_left < TOPUP_MIN_SECONDS:
        if parties:
            return {**read_, "topped_up": {"parties": parties, "lines": 0, "skipped": f"{seconds_left:.0f}s left"}}
        return read_
    reader = reader or (lambda t, r, l: read(t, r, l, parties=parties))
    return topped_up(read_, reader(text, request, lang), parties)


class Pending:
    """The first read running beside the rest of round 1. 79.19.40.18 (part 1): result() waits for it -- what is left of
    READ_SECONDS from the start; a read not back by then is asked once more (a second call: retried) and the first's
    read taken when it is back by twice READ_SECONDS, else the second's when that one is back by then (a fixed rule,
    never the first to arrive); neither: {} and one channel_missing line (timed_out). A read back with its top-up still
    running waits for the top-up as long; a late top-up leaves the first call's read (channel_missing
    first_read_topup). ms is the call itself (its own thread, start to end; None while it runs), wait_ms what result()
    waited, llm the chat calls it made (its own stage meter)."""

    def __init__(self, text: str, request: str = "", lang: str = "it", reader=None, topup=None):
        from . import stage_meter
        self.t0 = time.time()
        self.ms: Optional[float] = None
        self.wait_ms: Optional[float] = None
        self.timed_out = False
        self.retried = False
        self.first: Dict[str, Any] = {}         # v60g: the first call's read, while a top-up runs
        self.meter = stage_meter.Meter("first_read")
        reader = reader or read

        def run():
            started = time.time()
            try:
                with stage_meter.own(self.meter):
                    self.meter.mark("first_read")
                    out = reader(text, request, lang)
                    if topup is not None and out:
                        self.first = self.first or out
                        self.meter.mark("first_read_topup")
                        out = topup(text, request, lang, out, READ_SECONDS - (time.time() - self.t0))
                    return out
            finally:
                self.meter.ended = time.time()      # 79.19.40.48.1: the stage_calls line's end of the read
                if self.ms is None:
                    self.ms = (time.time() - started) * 1000
        self._run = run
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="case_read")
        self._future = self._pool.submit(run)

    @property
    def llm(self) -> int:
        return int(self.meter.total("llm"))

    def _taken(self, fut) -> Optional[Dict[str, Any]]:
        if not fut.done():
            return None
        try:
            return fut.result() or {}
        except Exception as exc:        # noqa: BLE001 -- a failed read is no read
            logger.warning("case_read: the first read failed: %s", exc)
            return None

    def result(self) -> Dict[str, Any]:
        """The read (cached: v60d takes it before grading, for the first-read search, and again after retrieval)."""
        if getattr(self, "_out", None) is not None:
            return self._out
        from concurrent.futures import wait
        from . import channel_guard
        t_wait = time.time()
        wait([self._future], timeout=max(0.0, READ_SECONDS - (time.time() - self.t0)))
        out = self._taken(self._future)
        end = self.t0 + 2 * READ_SECONDS
        if out is None and not self._future.done() and self.first:
            # the read is back, its top-up is not: the top-up waited for as long again, else the first call's read
            wait([self._future], timeout=max(0.0, end - time.time()))
            out = self._taken(self._future)
            if out is None:
                self.timed_out = True
                out = dict(self.first)          # v60g: the top-up late, the first call's read stands
                out["topped_up"] = {"parties": missing_parties(out), "lines": 0, "skipped": "timeout"}
                channel_guard.missing("first_read_topup", f"oltre {2 * READ_SECONDS:g} s")
        elif out is None:
            # 79.19.40.18 (part 1): not back (or failed) -- asked once more; the second's read, else the first's
            self.retried = True
            logger.info("case_read: the first read not back in %s s, asked once more", READ_SECONDS)
            second = self._pool.submit(self._run)
            if not self._future.done():
                wait([self._future], timeout=max(0.0, end - time.time()))
            out = self._taken(self._future)
            if out is None:
                wait([second], timeout=max(0.0, end - time.time()))
                out = self._taken(second)
            if out is None:
                self.timed_out = True
                out = dict(self.first) if self.first else {}
                if out:
                    out["topped_up"] = {"parties": missing_parties(out), "lines": 0, "skipped": "timeout"}
                channel_guard.missing("first_read", f"oltre {2 * READ_SECONDS:g} s (2 chiamate)" if not (
                    self._future.done() and second.done()) else "fallita due volte")
        self.wait_ms = (time.time() - t_wait) * 1000
        self._pool.shutdown(wait=False)
        self._out = out
        return out


def read_twice() -> bool:
    """79.19.38 (B): READ_TWICE (default off: B2, 4 Dec) -- the first read made twice, in parallel (start:
    PairedPending)."""
    from .feature_flags import enabled
    return enabled(READ_TWICE_FLAG, False)


def _hypothesis_key(h: Dict[str, Any]) -> tuple:
    return (str(h.get("line") or ""), " ".join(str(h.get("party") or "").lower().split()),
            tuple(sorted(" ".join(str(i).lower().split()) for i in h.get("institutions") or [])))


def readings_of(h: Dict[str, Any]) -> List[int]:
    """79.19.38 (B): the readings that named the hypothesis -- its «readings» ([1] or [2]: one only); none written:
    both (pair keeps the key off a hypothesis both name, and off every one of an unpaired read)."""
    got = (h or {}).get("readings")
    return [int(x) for x in got] if isinstance(got, list) and got else [1, 2]


def pair(first: Dict[str, Any], second: Dict[str, Any], missing: Sequence[str] = ("", "")) -> Dict[str, Any]:
    """79.19.38 (B): the two first reads as one -- the first's client, goal, facts and open points; the union of the
    hypotheses (one both name once, with no «readings»; one only a reading names with «readings» [1] or [2]), of the
    alternatives (each once by name, «readings» likewise) and of the parties (same_party); «pair» {n: 2, hypotheses:
    [first's, second's, union's], identical: the two lists the same}. A charge from the read is settled only when both
    readings' own hypotheses name it (posture.choose_charge: first_read_pair). 79.19.38 addendum (B1 (3)): one read
    alone answered (the other timed out or failed: missing, its why) -- that read as a single one, as before
    READ_TWICE: no «readings», «pair» {n: 1, single: True, missing}. {} when neither answered."""
    reads = [r for r in (first, second) if r]
    if not reads:
        return {}
    if len(reads) == 1:                 # 79.19.38 addendum (B1 (3)): the other counts as a single reading
        out = dict(reads[0])
        n = len(out.get("hypotheses") or [])
        out["pair"] = {"n": 1, "single": True, "missing": next((str(w) for r, w in zip((first, second), missing)
                                                                 if not r), "") or "failed",
                       "hypotheses": [n, 0, n] if first else [0, n, n], "identical": False}
        return out
    one, two = first, second
    hyps1, hyps2 = list(one.get("hypotheses") or []), list(two.get("hypotheses") or [])
    keys1, keys2 = [_hypothesis_key(h) for h in hyps1], [_hypothesis_key(h) for h in hyps2]
    hypotheses = [h if k in keys2 else {**h, "readings": [1]} for h, k in zip(hyps1, keys1)]
    hypotheses += [{**h, "readings": [2]} for h, k in zip(hyps2, keys2) if k not in keys1]
    alt_key = lambda a: " ".join(str(a.get("name") or "").lower().split())
    names1, names2 = [alt_key(a) for a in one.get("alternatives") or []], [alt_key(a) for a in two.get("alternatives") or []]
    alternatives = [a if alt_key(a) in names2 else {**a, "readings": [1]} for a in one.get("alternatives") or []]
    alternatives += [{**a, "readings": [2]} for a in two.get("alternatives") or [] if alt_key(a) not in names1]
    parties = list(one.get("parties") or [])
    for p in two.get("parties") or []:
        if len(parties) < MAX_PARTIES and not any(same_party(p.get("name"), x.get("name")) for x in parties):
            parties.append(p)
    out = {**one, "hypotheses": hypotheses, "alternatives": alternatives, "parties": parties}
    out["pair"] = {"n": 2, "hypotheses": [len(hyps1), len(hyps2), len(hypotheses)],
                   "identical": sorted(keys1) == sorted(keys2)}
    return out


class PairedPending:
    """79.19.38 (B): the first read made twice beside round 1 -- two Pending, started together (same prompt, two
    calls, each with its own top-up); result() takes both (each bounded as one: no wall time beyond the slower) and
    pairs them (pair). ms the slower call, wait_ms the wait, llm both calls', timed_out either."""

    def __init__(self, text: str, request: str = "", lang: str = "it", reader=None, topup=None):
        self.t0 = time.time()
        self.reads = (Pending(text, request, lang, reader, topup), Pending(text, request, lang, reader, topup))
        self.wait_ms: Optional[float] = None

    @property
    def ms(self) -> Optional[float]:
        got = [p.ms for p in self.reads]
        return None if any(x is None for x in got) else max(got)

    @property
    def timed_out(self) -> bool:
        return any(p.timed_out for p in self.reads)

    @property
    def llm(self) -> int:
        return sum(p.llm for p in self.reads)

    @property
    def first(self) -> Dict[str, Any]:
        return self.reads[0].first

    def result(self) -> Dict[str, Any]:
        if getattr(self, "_out", None) is not None:
            return self._out
        t_wait = time.time()
        got = [p.result() for p in self.reads]
        # 79.19.38 addendum (B1 (3)): why one is missing, when one is -- the other then a single read
        missing = ["timeout" if p.timed_out else "failed" for p in self.reads]
        self._out = pair(got[0], got[1], missing)
        self.wait_ms = (time.time() - t_wait) * 1000
        return self._out


def start(text: str, request: str = "", lang: str = "it", reader=None, topup=None, twice: Optional[bool] = None):
    """The first read beside round 1; with the default reader, the top-up for the parties left without lines (v60g 4).
    79.19.38 (B): READ_TWICE (twice None: read_twice()) -- made twice, in parallel, and paired (PairedPending)."""
    if reader is None and topup is None:
        topup = topup_read
    if read_twice() if twice is None else twice:
        return PairedPending(text, request, lang, reader, topup)
    return Pending(text, request, lang, reader, topup)
