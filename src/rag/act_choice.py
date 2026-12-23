"""79.19.40.52: an act drafted in one go -- the template picked when several fit, the act picked when none is named.

Part 1, ACT_PICK_TEMPLATE (default off). The act is named (or chosen) and the catalogue search returns more than one
template: the best-scored one is used when its score is at least ACT_PICK_MIN_SCORE (default: the search's own floor,
template_selection.FLOOR) -- no question. The answer's opening adds one line (PICK_LINE, «bozza»): the template used and
the others available. The others are kept with the answer (act_drafting.STAGE_ALTERNATIVES): a next message naming one
of them drafts it from the same brief, as the variants' answer does today; a message naming none goes on as any message.
No template reaching the score: the variants question, as today.

Part 2, ACT_CHOOSE_BY_STAGE (default off). The request asks for an act and names none («l'atto più opportuno»): code picks
the act from data/act_choice.json («bozza», our own guidance -- never the lawyer's) by three things the pipeline already
holds -- the area (the posture's family), the client's side (the posture's role as settle_role left it) and the stage
(stage_reading: the blueprint's stage box, refined by code rules on the words of the case's stated sentences, never a
model judgement). The first row matching on all three wins; its act goes to the catalogue search as if named, and the
answer opens with CHOSEN_LINE («Atto scelto: <atto>. Perché: <parte> — <fase>.»). No row, or the side or the stage not
established: today's choice (act_drafting.choose's own table, else the question). Only on the act path: the opinion's
offer and the opinion's named act are untouched.

Logs (uncut, once per answer): «act_choice» {named_act, candidates [{label, sublabel, score}], picked, why, asked} with
today's fields (source, rows_matched, acts), on the act path when either switch is on (off: today's «act_choice» line);
«act_by_stage» {area, client, stage, how_stage_found, row_id, act, fallback_question} with ACT_CHOOSE_BY_STAGE on.

79.19.40.56 (REMEDY_BY_STAGE, default off; src/rag/remedy_by_stage.py): every row's «remedy» {label, articles} is the
remedy the opinion argues; three rows each read by its own code rule, placed before the more general rule of its area
(stage_reading) -- with REMEDY_BY_STAGE on only, so that the switch off leaves ACT_CHOOSE_BY_STAGE as on .55.1:
«ottemperanza» (amministrativo, the private party: a final judgment and the administration not complying, before the
TAR's judgment and the harmful act), «decreto_penale» (penale, the defence: a decreto penale di condanna served and not
opposed, before the appeal and the conviction), «titolo_esecutivo» (civile, the claimant: an enforceable title and the
debtor not paying, after the execution begun and before the judgment and the payment order).

Every printed line and pattern below is a draft («bozza», docs/copy_review.md).
"""
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
TABLE_FILE = os.path.join(_DATA, "act_choice.json")

PICK_FLAG = "ACT_PICK_TEMPLATE"
STAGE_FLAG = "ACT_CHOOSE_BY_STAGE"
MIN_SCORE_SETTING = "ACT_PICK_MIN_SCORE"
CHOICE_EVENT = "act_choice"
STAGE_EVENT = "act_by_stage"

# --- printed lines («bozza») ---------------------------------------------------------------------------------------------
PICK_LINE = "Modello usato: {used}. Altri modelli disponibili: {others}."
PICK_LINE_ALONE = "Modello usato: {used}."
CHOSEN_LINE = "Atto scelto: {act}. Perché: {client} — {stage}."

# --- the log's «why» («bozza», log only) -----------------------------------------------------------------------------------
WHY_ONE = "un solo modello sopra la soglia della ricerca"
WHY_PICKED = "il punteggio più alto ({score}, soglia {floor})"
WHY_BELOW = "più modelli, il migliore sotto la soglia di scelta ({score} < {floor}): la scelta all'utente"
WHY_VARIANTS = "più modelli: la scelta all'utente"
WHY_NONE = "nessun modello sopra la soglia della ricerca: l'atto sullo schema"
WHY_QUESTION = "nessun atto scelto: la domanda all'utente"
WHY_NOT_DRAFTED = "nessun motivo della difesa: l'atto non è redatto"

# --- why no row («bozza», log only) ----------------------------------------------------------------------------------------
NO_AREA = "area non accertata"
NO_SIDE = "parte assistita non accertata"
NO_STAGE = "fase non accertata"
NO_ROW = "nessuna riga per area, parte e fase"
NAMED = "atto nominato nella richiesta: tabella non usata"


REMEDY_FLAG = "REMEDY_BY_STAGE"          # 79.19.40.56: the three stages below are read with it on


def _on(flag: str) -> bool:
    from .feature_flags import enabled
    return enabled(flag, False)


def pick_on() -> bool:
    return _on(PICK_FLAG)


def by_stage_on() -> bool:
    return _on(STAGE_FLAG)


def remedy_rules_on() -> bool:
    """79.19.40.56: the stages «ottemperanza», «decreto_penale», «titolo_esecutivo» read (REMEDY_BY_STAGE)."""
    return _on(REMEDY_FLAG)


def new_log() -> bool:
    """The act path logs «act_choice» in this build's form (once per answer) when either switch is on."""
    return pick_on() or by_stage_on()


def _vlog(event: str, data: Dict[str, Any]) -> None:
    from .verbose_logger import vlog
    vlog(event, data)


# --- part 1: the template picked ------------------------------------------------------------------------------------------

def search_floor() -> Optional[float]:
    try:
        from .template_selection import FLOOR
        return float(FLOOR)
    except Exception:           # noqa: BLE001
        return None


def min_score() -> Optional[float]:
    """ACT_PICK_MIN_SCORE, else the floor the catalogue search accepts a template at (template_selection.FLOOR)."""
    raw = os.getenv(MIN_SCORE_SETTING)
    if raw is not None and str(raw).strip():
        try:
            return float(str(raw).strip())
        except ValueError:
            logger.warning("act_choice: %s=%r is not a number: the search's floor", MIN_SCORE_SETTING, raw)
    return search_floor()


def _score(c: Dict[str, Any]) -> Optional[float]:
    try:
        return None if c.get("score") is None else float(c["score"])
    except (TypeError, ValueError):
        return None


def picked(cands: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """With the switch on and two or more templates: the best-scored one when its score reaches min_score(); None
    otherwise (one template, none, a score missing or below)."""
    if not pick_on() or len(cands) < 2:
        return None
    best = max(cands, key=lambda c: (_score(c) is not None, _score(c) or 0.0))
    floor = min_score()
    s = _score(best)
    return best if s is not None and floor is not None and s >= floor else None


def _name(c: Dict[str, Any], with_sub: bool) -> str:
    label = str(c.get("label") or c.get("key") or "").strip()
    sub = str(c.get("sublabel") or "").strip()
    return f"{label} ({sub})" if with_sub and sub and sub.lower() != label.lower() else label


def pick_line(used: Dict[str, Any], cands: Sequence[Dict[str, Any]]) -> str:
    """PICK_LINE: the template used with its sublabel, the others by their label -- with their sublabel too when two of
    the listed templates share a label (two «Ricorso al TAR»)."""
    others = [c for c in cands if c is not used and c.get("key") != used.get("key")]
    labels = [str(c.get("label") or c.get("key") or "").strip().lower() for c in [used] + others]
    shared = {x for x in labels if labels.count(x) > 1}
    names = [_name(c, str(c.get("label") or c.get("key") or "").strip().lower() in shared) for c in others]
    if not names:
        return PICK_LINE_ALONE.format(used=_name(used, True))
    return PICK_LINE.format(used=_name(used, True), others=", ".join(names))


def why_of(cands: Sequence[Dict[str, Any]], pick: Optional[Dict[str, Any]], used: str) -> str:
    from . import act_drafting as AD
    if used == AD.USED_SKELETON:
        return WHY_NONE
    if pick is not None:
        return WHY_PICKED.format(score=_score(pick), floor=min_score())
    if len(cands) == 1:
        return WHY_ONE
    best = max((_score(c) for c in cands if _score(c) is not None), default=None)
    floor = min_score()
    if pick_on() and best is not None and floor is not None and best < floor:
        return WHY_BELOW.format(score=best, floor=floor)
    return WHY_VARIANTS


def choice_line(prep: Dict[str, Any], cands: Sequence[Dict[str, Any]], pick: Optional[Dict[str, Any]], used: str,
                why: str = "", asked: Optional[bool] = None) -> Dict[str, Any]:
    """The «act_choice» record of this build: the act searched, the catalogue's candidates, the template used and why,
    whether a question was asked; today's fields (source, rows_matched, acts) kept beside them."""
    from . import act_drafting as AD
    b = prep.get("brief") or {}
    choice = prep.get("choice") or {}
    used_key = (pick or (cands[0] if len(cands) == 1 and used == AD.USED_TEMPLATE else {})).get("key")
    used_c = next((c for c in cands if c.get("key") == used_key), None)
    return {"named_act": str(b.get("atto") or (choice.get("act") or {}).get("name") or "") or None,
            "candidates": [{"label": c.get("label") or c.get("key"), "sublabel": c.get("sublabel") or "",
                            "score": c.get("score")} for c in cands],
            "picked": ({"key": used_c.get("key"), "label": used_c.get("label") or used_c.get("key")}
                       if used_c else None),
            "why": why or why_of(cands, pick, used),
            "asked": bool(used == AD.USED_VARIANTS) if asked is None else bool(asked),
            "source": choice.get("source"), "rows_matched": list(choice.get("rows_matched") or []),
            "acts": [a.get("name") for a in choice.get("acts") or [] if isinstance(a, dict)]}


def log_choice(record: Dict[str, Any]) -> None:
    _vlog(CHOICE_EVENT, record)


# --- part 2: the act by area, side and stage ------------------------------------------------------------------------------

def table() -> Dict[str, Any]:
    """data/act_choice.json, read at each use (a correction needs no build); {} when missing or unreadable."""
    try:
        with open(TABLE_FILE, encoding="utf-8") as fh:
            got = json.load(fh)
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError) as exc:
        logger.warning("act_choice: %s unreadable: %s", TABLE_FILE, exc)
        return {}


AREAS = {"penale": "penale", "penale_gdp": "penale", "amministrativo": "amministrativo", "civile": "civile",
         "lavoro": "civile", "famiglia": "civile", "esecuzione": "civile", "fallimentare": "civile"}


def area_of(posture: Dict[str, Any]) -> str:
    """The table's area from the posture's family (else its rito): penale, civile (the civil riti, lavoro, famiglia,
    esecuzione, fallimentare), amministrativo; "" for any other (tributario, unknown)."""
    p = posture or {}
    family = str(p.get("family") or p.get("rito") or "").lower()
    return AREAS.get(family, "penale" if family.startswith("penale") else "")


DEFENDING = ("imputato", "indagato", "condannato", "convenuto", "resistente", "appellato")
CLAIMING = ("attore", "ricorrente", "persona_offesa", "parte_civile", "appellante")


def side_reading(state: Dict[str, Any], posture: Dict[str, Any]) -> Dict[str, Any]:
    """{role, side («difesa» / «attore» / «terzo» / ""), established, how} -- the posture's role as settle_role left it
    (the side line's own source); established when settled by the case's words, a conviction, the role call, the
    posture or the request's task -- never by settle_role's default reading -- or, with nothing settled, when the
    intake read the role (rule, model or frame; its default is none)."""
    from . import request_blueprint as RB
    role = str((posture or {}).get("role") or "")
    settled = RB.settled_role(state)
    if settled:
        how = str(settled.get("by") or "")
        established = how != RB.BY_READING
    else:
        how = str(((state or {}).get("intake") or {}).get("confidence", {}).get("role") or RB.DEFAULT)
        established = how != RB.DEFAULT
    side = "difesa" if role in DEFENDING else "attore" if role in CLAIMING else "terzo" if role == "terzo" else ""
    if side == "terzo":                 # 79.19.40.61 (A4, CLIENT_POSITION_ALWAYS): a third party's side by stands_with
        from . import client_position
        side = client_position.terzo_side(state) or side
    if not side:
        established = False
    return {"role": role, "side": side, "established": bool(established), "how": how}


# the stage readings: code rules on the words of the case's stated sentences («bozza»)
_I = re.IGNORECASE
TAR = r"(?:T\.?\s?A\.?\s?R\b\.?|tribunale\s+amministrativo(?:\s+regionale)?)"
IRREVOCABLE_RE = re.compile(r"\birrevocabil\w*|\bpassat\w*\s+in\s+giudicato\b|\bdivenut\w*\s+definitiv\w*|"
                            r"\b(?:sentenza|condanna)\s+definitiva\b", _I)
ENFORCEMENT_RE = re.compile(r"\bconfisc\w*|\besecuzion\w*|\bordine\s+di\s+(?:carcerazione|esecuzione)\b|\bcumulo\b|"
                            r"\bindulto\b|\bespiazion\w*|\bpena\s+da\s+(?:espiare|eseguire)\b", _I)
APPEAL_COURT_RE = re.compile(r"\bcorte\s+d['’]\s*appello\b|\bcorte\s+di\s+appello\b|\bin\s+(?:grado\s+di\s+)?appello\b|"
                             r"\bsecondo\s+grado\b|\bsentenza\s+(?:di\s+|d['’]\s*)appello\b", _I)
APPEAL_OUTCOME_RE = re.compile(r"\bconferm\w*|\bcondann\w*|\briform\w*|\brigett\w*|\brespint\w*|"
                               r"\bdichiar\w*\s+inammissibil\w*", _I)
CONVICTED_RE = re.compile(r"\bcondann\w*|\bcolpevol\w*|\bresponsabil\w*", _I)
MEASURE_RE = re.compile(
    r"\bcustodia\s+cautelare\b|\barresti\s+domiciliari\b|\bobbligo\s+di\s+(?:dimora|presentazione\s+alla\s+polizia"
    r"\s+giudiziaria)\b|\bdivieto\s+di\s+(?:dimora|espatrio|avvicinamento)\b|\ballontanamento\s+dalla\s+casa\s+"
    r"familiare\b|\bmisur\w*\s+cautelar\w*\s+personal\w*|\bmisur\w*\s+(?:cautelar|coercitiv|interdittiv)\w*\b[^.]{0,40}?"
    r"\b(?:applicat|dispost|emess)\w*|\b(?:applicat|dispost|emess)\w*\b[^.]{0,40}?\bmisur\w*\s+(?:cautelar|coercitiv|"
    r"interdittiv)\w*|\bordinanza\s+(?:cautelare|applicativa|di\s+custodia)\b", _I)
ARCHIVE_RE = re.compile(r"\brichiesta\s+di\s+archiviazione\b|\b(?:chiest|richiest|chied|domandat|avanzat)\w*\s+"
                        r"(?:l['’]\s*)?archiviazione\b", _I)
NOTICE_415_RE = re.compile(r"\b415[-\s]?bis\b|\bavviso\s+(?:di\s+)?conclusion\w*\s+(?:delle\s+)?indagini\b|"
                           r"\bconclusion\w*\s+delle\s+indagini\s+preliminari\b", _I)
EXECUTION_RE = re.compile(r"\bpignorament\w*|\bpignorat\w*|\batto\s+di\s+precetto\b|\bprecetto\b|\besecuzione\s+forzata\b|"
                          r"\bespropriazion\w*\s+(?:forzata|immobiliare|mobiliare|presso\s+terzi)\b|"
                          r"\bvendita\s+(?:all['’]\s*asta|forzata)\b", _I)
INJUNCTION_RE = re.compile(r"\bdecret\w*\s+ingiuntiv\w*|\bingiunzione\s+di\s+pagamento\b", _I)
OPPOSED_RE = re.compile(r"\b(?:propost|presentat|notificat|depositat|instaurat|propone|proponeva|ha\s+proposto)\w*\s+"
                        r"(?:(?:atto\s+di|giudizio\s+di|la|l['’]|un['’]|una)\s*)?opposizione\b", _I)
INTERIM_RE = re.compile(r"\bprocediment\w*\s+cautelar\w*|\bricors\w*\s+(?:cautelar\w*|d['’]\s*urgenza|ex\s+art\.?\s*"
                        r"(?:700|669|1171|1172)\b)|\bprovvediment\w*\s+d['’]\s*urgenza\b|\bsequestr\w*\s+"
                        r"(?:conservativ|giudiziari)\w*|\bart\.?\s*700\s+c\.?\s*p\.?\s*c\b|\bdenuncia\s+di\s+nuova\s+"
                        r"opera\b", _I)
TAR_JUDGMENT_RE = re.compile(r"\b(?:sentenza|pronuncia)\b[^.]{0,40}?\b(?:del|dal)\s+" + TAR + r"|\b(?:il|del|dal)\s+" +
                             TAR + r"[^.]{0,60}?\b(?:ha|aveva|hanno)\s+(?:respint|rigettat|accolt|dichiarat|annullat)"
                             r"\w*", _I)
TAR_PENDING_RE = re.compile(r"\bricors\w*\b[^.]{0,40}?\b(?:al|innanzi\s+al|davanti\s+al|dinanzi\s+al|presso\s+il)\s+" +
                            TAR + r"|\bimpugnat\w*\s+(?:davanti|innanzi|dinanzi)\s+al\s+" + TAR, _I)
ADMIN_ACT_RE = re.compile(r"\bprovvediment\w*|\bdinieg\w*|\b(?:rigettat|respint)\w*\s+(?:la\s+|l['’]\s*)?(?:istanza|"
                          r"domanda|richiesta)\b|\baggiudica\w*|\besclus\w*\s+dalla\s+(?:gara|procedura)\b|\bordinanz\w*|"
                          r"\brevoc\w*|\bdecadenz\w*|\bsanzion\w*|\bdelibera\w*|\bdecreto\b", _I)
SILENCE_RE = re.compile(r"\bsilenzi\w*|\bnon\s+(?:ha|hanno|aveva|avevano)\s+(?:mai\s+)?(?:risposto|provveduto|dato\s+"
                        r"(?:alcun\s+)?riscontro|concluso)\b|\bnessun\w*\s+(?:risposta|riscontro|provvedimento)\b|"
                        r"\bsenza\s+(?:alcuna\s+)?(?:risposta|riscontro)\b|\binerzi\w*|\brimast\w*\s+inert\w*", _I)
NEGATED_RE = re.compile(r"\b(?:nessun\w*|alcun\w*|senza|non|mai)\b[^.]{0,20}$", _I)
AGAINST_DEFENCE_RE = re.compile(r"\bcondann\w*|\baccolt\w*|\baccoglie\w*|\bannullat\w*|\bcolpevol\w*|"
                                r"\bresponsabil\w*", _I)
AGAINST_CLAIM_RE = re.compile(r"\brigett\w*|\brespint\w*|\binammissibil\w*|\bimprocedibil\w*|\bassol\w*|"
                              r"\bprosciol\w*", _I)


# 79.19.40.56 (REMEDY_BY_STAGE): the three stages' words («bozza»)
FINAL_JUDGMENT_RE = re.compile(r"\b(?:sentenz|pronunc|decision)\w*\b[^.]{0,80}?\b(?:passat\w*\s+in\s+giudicato|"
                               r"divenut\w*\s+(?:definitiv|irrevocabil|inoppugnabil)\w*|definitiv\w*|irrevocabil\w*|"
                               r"inoppugnabil\w*|non\s+(?:impugnat|appellat|gravat)\w*)|\bgiudicato\b", _I)
NOT_COMPLIED_RE = re.compile(r"\bnon\s+(?:ha|hanno|aveva|avevano|abbia|abbiano)\s+(?:ancora\s+|mai\s+)?(?:dato\s+"
                             r"(?:esecuzione|seguito|attuazione|corso)|eseguit\w*|ottemperat\w*|adempiut\w*|provveduto|"
                             r"conformat\w*)|\bnon\s+(?:esegue|ottempera|adempie|d[àa]\s+esecuzione)\b|"
                             r"\binottemperan\w*|\bmancat\w*\s+(?:esecuzione|ottemperanza|attuazione)\b|"
                             r"\b(?:rest|rimast)\w*\s+(?:inert|inadempient|inottemperant)\w*", _I)
PENAL_DECREE_RE = re.compile(r"\bdecret\w*\s+penal\w*(?:\s+di\s+condanna)?\b", _I)
SERVED_RE = re.compile(r"\bnotific\w*|\bricev\w*|\bconsegnat\w*|\brecapitat\w*", _I)
ENFORCEABLE_NOW_RE = re.compile(r"\b(?:divenut|dichiarat|res)\w*\s+esecutiv\w*|\besecutivit\w*", _I)
TITLE_RE = re.compile(r"\btitol\w*\s+esecutiv\w*|\bformula\s+esecutiva\b|\b(?:dichiarat|divenut|munit|res)\w*\s+"
                      r"(?:provvisoriamente\s+)?esecutiv\w*|\bprovvisoriamente\s+esecutiv\w*|\besecutoriet\w*|"
                      r"\bsentenz\w*\b[^.]{0,80}?\b(?:passat\w*\s+in\s+giudicato|definitiv\w*)", _I)
NOT_PAID_RE = re.compile(r"\bnon\s+(?:ha|hanno|aveva|avevano|abbia|abbiano)\s+(?:ancora\s+|mai\s+)?(?:pagat|versat|"
                         r"corrispost|saldat|adempiut|rimborsat|restituit)\w*|\bnon\s+(?:paga|pagano|versa|salda|"
                         r"adempie|restituisce)\b|\b(?:mancat|omess)\w*\s+(?:pagament|versament)\w*|\binadempi\w*|"
                         r"\brifiut\w*\s+di\s+pagare\b|\bnon\s+ha\s+(?:ancora\s+)?provveduto\s+al\s+pagamento\b",
                         _I)


_PIECE_RE = re.compile(r"(?<=\.)\s+(?=[A-ZÀ-Ý][a-zà-ÿ])")


def fact_sentences(case: str) -> List[str]:
    """The case's sentences that state a fact (act_drafting._stated_sentences: the general and conditional ones out),
    without what carries the request (request_blueprint.request_sentences). A request sentence the splitters joined to
    the fact before it -- a code's abbreviation ends that fact («… ex art. 415-bis c.p.p. Il candidato rediga …») -- is
    cut at each full stop before a capitalised word; only its pieces that ask (the file's «request_marker») are left
    out."""
    from . import act_drafting, request_blueprint as RB
    stated = act_drafting._stated_sentences(case or "")
    asked = {" ".join(s["text"].split()) for s in RB.request_sentences(RB.numbered(case or ""))}
    marker = RB._rx(RB.kinds_data().get("request_marker"))
    out: List[str] = []
    for s in stated:
        flat = " ".join(s.split())
        if not any(flat == a or flat in a or a in flat for a in asked):
            out.append(s)
            continue
        out += [x for x in _PIECE_RE.split(flat) if x.strip() and not (marker and marker.search(x))]
    return out


def _found(pattern: "re.Pattern", sentences: Sequence[str], negated: bool = False) -> Optional[tuple]:
    """(the sentence, the words) of the first match that is not a future or hypothetical mention (intake._actual's
    rule) -- with negated, nor one a negation word shortly precedes («nessun provvedimento»)."""
    from . import intake
    for s in sentences:
        for m in pattern.finditer(s):
            if intake.hypothetical(s, m.start(), m.end()):
                continue
            if negated and NEGATED_RE.search(s[max(0, m.start() - 25):m.start()]):
                continue
            return s, " ".join(m.group(0).split())
    return None


def _judgment(sentences: Sequence[str]) -> Optional[tuple]:
    """(the sentence, the words) of a judgment the case states as given (intake's _JUDGMENT_GIVEN_RE, not a decree,
    an earlier conviction or an irrevocable one: _NOT_THIS_JUDGMENT_RE)."""
    from . import intake
    for s in sentences:
        if intake._NOT_THIS_JUDGMENT_RE.search(s):
            continue
        m = intake._actual(intake._JUDGMENT_GIVEN_RE, s)
        if m and not intake._NOT_YET_RE.search(s[:m.start()]):
            return s, " ".join(m.group(0).split())[:80]
    return None


def against_client(sentence: str, side: str) -> Optional[bool]:
    """The judgment in the sentence went against the client: a conviction, an upheld claim or an annulment for the
    defending side; a dismissal, an inadmissibility or an acquittal for the claiming side. None when the words do not
    tell (none of them, or both)."""
    d, c = bool(AGAINST_DEFENCE_RE.search(sentence)), bool(AGAINST_CLAIM_RE.search(sentence))
    if d == c or side not in ("difesa", "attore"):
        return None
    return d if side == "difesa" else c


def blueprint_stage(state: Dict[str, Any], bp: Dict[str, Any], posture: Dict[str, Any]) -> Dict[str, Any]:
    """{value, established, how}: the stage everything after the blueprint reads (request_blueprint.title_stage);
    established when it comes from an act's title, or is the intake's stage read by a rule, the model or the frame
    (request_blueprint.stage_read: the intake's default «pre_filing» is none)."""
    from . import request_blueprint as RB
    value = RB.title_stage(bp, posture)
    res = (state or {}).get("intake") or {}
    title = bool(bp.get("stage_from") == RB.STAGE_FROM_TITLE and bp.get("stage")) or \
        str(((posture or {}).get("stage_reading") or {}).get("from") or "") == RB.STAGE_FROM_TITLE
    how = "titolo" if title else str((res.get("confidence") or {}).get("stage") or RB.DEFAULT)
    established = bool(value) and value != RB.UNKNOWN and (title or (RB.stage_read(bp, res) and
                                                                     value == str(res.get("stage") or "")))
    return {"value": value, "established": established, "how": how}


def _words(code: str, found: tuple, bps: Dict[str, Any]) -> Dict[str, Any]:
    return {"stage": code, "how": f"parole del caso: «{found[1]}»", "sentence": found[0][:200],
            "blueprint": bps["value"]}


def _two(code: str, first: tuple, second: tuple, bps: Dict[str, Any]) -> Dict[str, Any]:
    """79.19.40.56: a stage two readings settle -- both words in «how», each sentence once in «sentence»."""
    sentences = list(dict.fromkeys([first[0][:200], second[0][:200]]))
    return {"stage": code, "how": f"parole del caso: «{first[1]}» e «{second[1]}»", "sentence": " / ".join(sentences),
            "blueprint": bps["value"]}


def ottemperanza_reading(sentences: Sequence[str]) -> Optional[tuple]:
    """79.19.40.56 (amministrativo): (the judgment's reading, the non-compliance's) -- a final judgment the case states
    and the administration not complying with it; None otherwise."""
    judged = _found(FINAL_JUDGMENT_RE, sentences)
    unmet = _found(NOT_COMPLIED_RE, sentences) if judged else None
    return (judged, unmet) if judged and unmet else None


def decree_reading(sentences: Sequence[str]) -> Optional[tuple]:
    """79.19.40.56 (penale): (the sentence, the words) of a decreto penale di condanna the case states as served --
    none when the case states an opposition already proposed or the decree enforceable."""
    if _found(OPPOSED_RE, sentences):
        return None
    from . import intake
    for s in sentences:
        m = PENAL_DECREE_RE.search(s)
        if not m or intake.hypothetical(s, m.start(), m.end()) or not SERVED_RE.search(s) \
                or ENFORCEABLE_NOW_RE.search(s):
            continue
        return s, " ".join(m.group(0).split())
    return None


def title_reading(sentences: Sequence[str]) -> Optional[tuple]:
    """79.19.40.56 (civile): (the title's reading, the non-payment's) -- an enforceable title the case states (a final
    judgment, a payment order declared enforceable, the «formula esecutiva») and the debtor not paying."""
    title = _found(TITLE_RE, sentences)
    unpaid = _found(NOT_PAID_RE, sentences) if title else None
    return (title, unpaid) if title and unpaid else None


def _box(code: str, bps: Dict[str, Any]) -> Dict[str, Any]:
    return {"stage": code, "how": f"fase del blueprint: {bps['value']} ({bps['how']})", "blueprint": bps["value"]}


def stage_reading(area: str, family: str, side: str, sentences: Sequence[str], whole: str,
                  bps: Dict[str, Any]) -> Dict[str, Any]:
    """The table's stage for the case: {stage, how, sentence?, blueprint, against?} -- the most specific reading
    first (per area, below); {stage: "", how: why} when none is established. Code rules only: the words of the
    stated sentences (fact_sentences), the blueprint's stage box when it is established (blueprint_stage)."""
    early = bps["value"] in ("pre_filing", "indagini", "primo_grado", "", "sconosciuto")
    remedy = remedy_rules_on()          # 79.19.40.56: the three stages, each before the more general reading
    if area == "amministrativo" and remedy and side == "attore":
        got2 = ottemperanza_reading(sentences)
        if got2:
            return _two("ottemperanza", got2[0], got2[1], bps)
    if area == "penale":
        got = _found(IRREVOCABLE_RE, sentences)
        if got and ENFORCEMENT_RE.search(whole or ""):
            return _words("irrevocabile_esecuzione", got, bps)
        if got:
            return {"stage": "", "how": NO_STAGE + f": sentenza irrevocabile («{got[1]}») senza una questione "
                                                   "sull'esecuzione o sulla confisca", "blueprint": bps["value"]}
        if remedy and side == "difesa":         # 79.19.40.56: a decree served, before the appeal and the conviction
            got = decree_reading(sentences)
            if got:
                return _words("decreto_penale", got, bps)
        for s in sentences:
            m = APPEAL_COURT_RE.search(s)
            if m and APPEAL_OUTCOME_RE.search(s) and _found(APPEAL_OUTCOME_RE, [s]):
                return _words("sentenza_appello", (s, " ".join(m.group(0).split())), bps)
        got = _judgment(sentences)
        if got and CONVICTED_RE.search(got[1]):
            return _words("condanna_primo_grado", got, bps)
        if early:
            got = _found(MEASURE_RE, sentences)
            if got:
                return _words("misura_cautelare_personale", got, bps)
        if bps["value"] not in ("primo_grado", "impugnazione", "esecuzione"):
            got = _found(ARCHIVE_RE, sentences)
            if got:
                return _words("richiesta_archiviazione", got, bps)
            got = _found(NOTICE_415_RE, sentences)
            if got:
                return _words("avviso_415bis", got, bps)
        if bps["established"] and bps["value"] == "pre_filing":
            return _box("nessun_procedimento", bps)
    elif area == "civile":
        got = _found(EXECUTION_RE, sentences)
        if got:
            return _words("esecuzione_iniziata", got, bps)
        if remedy and side == "attore":         # 79.19.40.56: a title not paid, before the judgment and the decree
            got2 = title_reading(sentences)
            if got2:
                return _two("titolo_esecutivo", got2[0], got2[1], bps)
        got = _judgment(sentences)
        if got:
            if APPEAL_COURT_RE.search(got[0]):
                return _words("sentenza_appello", got, bps)
            return {**_words("sentenza_primo_grado", got, bps), "against": against_client(got[0], side)}
        got = _found(INJUNCTION_RE, sentences)
        if got:
            opposed = _found(OPPOSED_RE, sentences)
            return _words("opposizione_pendente", opposed, bps) if opposed else _words("decreto_ingiuntivo", got, bps)
        got = _found(INTERIM_RE, sentences)
        if got:
            return _words("cautelare_pendente", got, bps)
        if bps["established"] and bps["value"] == "primo_grado":
            return _box("causa_pendente", bps)
        if bps["established"] and bps["value"] == "pre_filing":
            return _box("lavoro_nessuna_causa" if family == "lavoro" else "nessuna_causa", bps)
    elif area == "amministrativo":
        got = _found(TAR_JUDGMENT_RE, sentences)
        if got:
            return {**_words("sentenza_tar", got, bps), "against": against_client(got[0], side)}
        got = _found(TAR_PENDING_RE, sentences)
        if got:
            return _words("ricorso_tar_pendente", got, bps)
        got = _found(ADMIN_ACT_RE, sentences, negated=True)
        if got:
            return _words("atto_lesivo", got, bps)
        got = _found(SILENCE_RE, sentences)
        if got:
            return _words("silenzio", got, bps)
    return {"stage": "", "how": NO_STAGE + f" (fase del blueprint: {bps['value'] or '-'}, {bps['how']})",
            "blueprint": bps["value"]}


def client_fits(code: str, side: Dict[str, Any], family: str, stage: Dict[str, Any]) -> bool:
    """A row's client against the side established (side_reading) -- «qualsiasi» any; «lavoratore_o_datore» any side in
    a labour case; «parte_soccombente» the judgment against the client (stage «against»)."""
    role, est = side["role"], side["established"]
    if code == "qualsiasi":
        return True
    if not est:
        return False
    if code in ("imputato", "indagato"):
        return role in ("imputato", "indagato", "condannato")
    if code == "persona_offesa":
        return role in ("persona_offesa", "parte_civile")
    if code in ("convenuto", "debitore", "amministrazione_o_controinteressato"):
        return side["side"] == "difesa"
    if code == "debitore_o_terzo":
        return side["side"] in ("difesa", "terzo")
    if code in ("attore", "privato", "creditore"):        # 79.19.40.56: «creditore»
        return side["side"] == "attore" and role not in ("persona_offesa", "parte_civile")
    if code == "lavoratore_o_datore":
        return family == "lavoro"
    if code == "parte_soccombente":
        return stage.get("against") is True
    return False


def by_stage(state: Dict[str, Any], bp: Dict[str, Any], posture: Dict[str, Any], case: str) -> Dict[str, Any]:
    """The act the table gives: {area, client, stage, how_stage_found, row_id, act, why, sentence?, role, side_how} --
    act "" with the reason when no row matches or the side or the stage is not established."""
    data = table()
    area = area_of(posture)
    family = str((posture or {}).get("family") or (posture or {}).get("rito") or "").lower()
    side = side_reading(state, posture)
    out: Dict[str, Any] = {"area": area, "client": side["role"] if side["established"] else "",
                           "stage": "", "how_stage_found": "", "row_id": None, "act": "", "why": "",
                           "role": side["role"], "side_how": side["how"]}
    if not area:
        out["why"] = NO_AREA
        return out
    sentences = fact_sentences(case)
    stage = stage_reading(area, family, side["side"], sentences, case, blueprint_stage(state, bp, posture))
    out.update(stage=stage["stage"], how_stage_found=stage["how"])
    if stage.get("sentence"):
        out["sentence"] = stage["sentence"]
    if "against" in stage:
        out["against_client"] = stage["against"]
    if not stage["stage"]:
        out["why"] = NO_STAGE
        return out
    for row in data.get("rows") or []:
        if not isinstance(row, dict) or row.get("area") != area or row.get("stage") != stage["stage"]:
            continue
        if client_fits(str(row.get("client") or ""), side, family, stage):
            clients, stages = data.get("clients") or {}, data.get("stages") or {}
            who = str(row.get("client") or "")
            out.update(row_id=row.get("id"), act=str(row.get("act") or ""),
                       client_label=str(clients.get(who) or who),
                       stage_label=str(stages.get(stage["stage"]) or stage["stage"]))
            return out
    out["why"] = NO_SIDE if not side["established"] else NO_ROW
    return out


def chosen_line(act: Dict[str, Any]) -> str:
    """CHOSEN_LINE for an act the table chose (act_drafting.choose: «client_label», «stage_label»)."""
    return CHOSEN_LINE.format(act=act.get("name") or "", client=act.get("client_label") or "",
                              stage=act.get("stage_label") or "")


def stage_line(got: Dict[str, Any], fallback_question: bool) -> Dict[str, Any]:
    """The «act_by_stage» record (once per answer)."""
    return {"area": got.get("area") or "", "client": got.get("client") or "", "stage": got.get("stage") or "",
            "how_stage_found": got.get("how_stage_found") or "", "row_id": got.get("row_id"),
            "act": got.get("act") or None, "fallback_question": bool(fallback_question),
            **({"why": got["why"]} if got.get("why") else {}),
            **({"sentence": got["sentence"]} if got.get("sentence") else {}),
            **({"against_client": got["against_client"]} if "against_client" in got else {}),
            "role": got.get("role") or "", "side_how": got.get("side_how") or ""}


def log_stage(got: Dict[str, Any], fallback_question: bool) -> None:
    _vlog(STAGE_EVENT, stage_line(got, fallback_question))
