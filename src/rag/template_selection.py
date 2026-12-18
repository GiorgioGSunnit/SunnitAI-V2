"""Choose catalog templates for a generation request by meaning (embeddings).

Every catalog template has a precomputed vector (label + tipo_atto +
description, built by scripts/template_selection/embed_catalog.py and shipped
next to the catalog). A request is embedded on the same server and model, then:

  best score below FLOOR           -> [] ("the catalog has nothing for this")
  best minus second >= MARGIN      -> the best template alone (auto-select)
  otherwise                        -> the templates within WINDOW of the best,
                                      2 to 5 of them (the "Quale variante" picker)

Calibrated on 123 labelled requests against the 5,145-template catalog (Sept
2026): right template in the top 5 for 109/109, no wrong auto-select, 14/14
requests for documents the catalog lacks refused. See
scripts/template_selection/calibrate_v2.py.

select_templates() returns None whenever it cannot decide - vectors missing or
out of step with the catalog, embedding server down, numpy/httpx unavailable -
and the caller then uses the keyword method it always had.

17 Dec 2026, a request that tells its story: the whole message is what gets
embedded, so the offence and the facts pull a request under FLOOR against a
template's short text («scrivi una querela per ... da parte di ... che ha ...»
found nothing while «scrivi una querela» found the template). When the whole
request finds nothing the search runs once more on the request's opening - its
first words as far as some template NAME covers them together, the act asked
without the story (opening) - and what that finds is offered as a list of two
to five, never one template alone: when its best template is above FLOOR, the
ones within WINDOW of it, and the next one even outside WINDOW when it is
alone there (decide with no auto-select). Switch TEMPLATE_SELECT_OPENING
(default on).

18 Dec 2026, a pasted case with the request at its end («... rediga l'atto di appello», «l'atto opportuno»): the
whole request finds nothing and it has no opening. The caller then has the model name the act asked
(document_generation.asked_act) and searches that name with as_list: a list of two to five, never one template alone.
"""
import json
import logging
import os
import re
import threading
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .italian_stem import stem_word

logger = logging.getLogger(__name__)

from .. import state_paths

_DATA_DIR = os.path.dirname(os.getenv(          # v77: the runtime state folder (src/state_paths.py)
    "SYSTEM_TEMPLATES_CATALOG_PATH", state_paths.system_templates_catalog()))
VECTORS_PATH = os.getenv("TEMPLATE_VECTORS_PATH", os.path.join(_DATA_DIR, "template_vectors.npy"))
INDEX_PATH = os.getenv("TEMPLATE_VECTORS_INDEX", os.path.join(_DATA_DIR, "template_index.json"))
FLOOR = float(os.getenv("TEMPLATE_SELECT_FLOOR", "0.62"))
MARGIN = float(os.getenv("TEMPLATE_SELECT_MARGIN", "0.10"))
WINDOW = float(os.getenv("TEMPLATE_SELECT_WINDOW", "0.05"))
MAX_CANDIDATES = 5
# Templates without a vector: above this share of the catalog, selection by
# meaning is switched off rather than silently ignoring part of the catalog.
_MAX_MISSING_SHARE = 0.02

# The query side of the embedding model needs an instruction; without it the
# right template ranked first in 25% of test requests instead of 89%.
INSTRUCT = ("Instruct: Data la richiesta di un avvocato, trova il modello di atto giuridico "
            "italiano che corrisponde al documento richiesto\nQuery: ")

OPENING = os.getenv("TEMPLATE_SELECT_OPENING", "true").strip().lower() not in ("false", "0", "no", "off")
_WORD = re.compile(r"[a-zàèéìòù]+", re.I)
_STOP = frozenset(
    "il lo la i gli le l un uno una di a da in con su per tra fra e o ed del dello della dei degli delle dell al "
    "allo alla ai agli alle all dal dallo dalla dai dagli dalle dall nel nello nella nei negli nelle nell sul sullo "
    "sulla sui sugli sulle sull che non si ex art artt".split())
# words a request starts with before it names its document
_REQUEST = frozenset(
    "scrivi scrivimi scrivere scriva redigi redigimi redigere rediga prepara preparami preparare prepari "
    "predisponi predisporre genera generami generare crea creami creare fammi fai fare serve servirebbe occorre "
    "bisogno vorrei voglio puoi potresti può devo dovrei ho avrei mi me ci favore cortesemente buongiorno "
    "buonasera salve ciao bozza modello documento aiutami stendere compila compilare".split())

_lock = threading.Lock()
_names: Dict[str, Any] = {"key": None, "sets": None}
_cache: Dict[str, Any] = {"key": None, "matrix": None, "rows": None}


def _load(catalog: Sequence[Dict[str, Any]]):
    """(matrix, catalog index per matrix row) for this catalog, or None."""
    catalog_key = (len(catalog), catalog[0].get("filename") if catalog else None,
                   catalog[-1].get("filename") if catalog else None)
    with _lock:
        if _cache["key"] == catalog_key:
            return (_cache["matrix"], _cache["rows"]) if _cache["matrix"] is not None else None
        _cache.update(key=catalog_key, matrix=None, rows=None)
        try:
            import numpy as np
            matrix = np.load(VECTORS_PATH).astype(np.float32)
            with open(INDEX_PATH, encoding="utf-8") as f:
                index = [x["filename"] for x in json.load(f)]
        except Exception as exc:
            logger.warning("template selection by meaning off: cannot load vectors (%s)", exc)
            return None
        if len(index) != matrix.shape[0]:
            logger.warning("template selection by meaning off: %d vectors for %d index rows",
                           matrix.shape[0], len(index))
            return None
        row_of = {fn: r for r, fn in enumerate(index)}
        pos = [(i, row_of.get(e.get("filename"))) for i, e in enumerate(catalog)]
        missing = sum(1 for _, r in pos if r is None)
        if missing > _MAX_MISSING_SHARE * max(1, len(catalog)):
            logger.warning("template selection by meaning off: %d of %d templates have no vector "
                           "(re-run embed_catalog.py after changing the catalog)", missing, len(catalog))
            return None
        if missing:
            logger.warning("template selection: %d templates have no vector and cannot be chosen", missing)
        pos = [(i, r) for i, r in pos if r is not None]
        m = matrix[[r for _, r in pos]]
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        _cache.update(matrix=m, rows=[i for i, _ in pos])
        logger.info("template selection by meaning on: %d templates, %d dims", m.shape[0], m.shape[1])
        return m, _cache["rows"]


def name_sets(catalog: Sequence[Dict[str, Any]]) -> List[frozenset]:
    """Per template, the stems of the words of its name (bracketed references such as «(art. 336)» left out)."""
    return [frozenset(stem_word(w) for w in _WORD.findall(re.sub(r"\([^)]*\)", " ", e.get("label") or "").lower())
                      if w not in _STOP and len(w) > 2) for e in catalog]


def _name_sets(catalog: Sequence[Dict[str, Any]]) -> List[frozenset]:
    key = (len(catalog), catalog[0].get("filename") if catalog else None,
           catalog[-1].get("filename") if catalog else None)
    with _lock:
        if _names["key"] != key:
            _names.update(key=key, sets=name_sets(catalog))
        return _names["sets"]


def opening(message: str, sets: Sequence[frozenset], limit: int = 12) -> Optional[str]:
    """The request from its start to the last word that some template name still covers together with the words
    before it - the act asked, without the story. None when its first word that is no request word is in no name."""
    got: Set[str] = set()
    end, live = 0, sets
    for m in _WORD.finditer(message or ""):
        w = m.group().lower()
        if w in _STOP or len(w) <= 2 or (not got and w in _REQUEST):
            continue
        s = stem_word(w)
        if s in got:
            end = m.end()
            continue
        nxt = [k for k in live if s in k]
        if not nxt or len(got) >= limit:
            break
        got.add(s)
        live = nxt
        end = m.end()
    return " ".join(message[:end].split()) if got else None


def _embed(text: str, dims: int):
    """The request's vector, straight from the embedding server as plain text -
    the same way the template vectors were made. None on any failure."""
    try:
        import httpx
        import numpy as np
        base = (os.getenv("EMBEDDING_BASE_URL") or "").rstrip("/")
        if not base:
            return None
        key = os.getenv("EMBEDDING_API_KEY", os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY")))
        r = httpx.post(base + "/embeddings",
                       json={"model": os.getenv("EMBEDDING_MODEL"), "input": [INSTRUCT + text]},
                       headers={"Authorization": "Bearer " + key} if key else {}, timeout=15)
        r.raise_for_status()
        v = np.asarray(r.json()["data"][0]["embedding"], dtype=np.float32)[:dims]
        return v / np.linalg.norm(v)
    except Exception as exc:
        logger.warning("template selection: embedding the request failed (%s)", exc)
        return None


def decide(scores, floor: float = FLOOR, margin: float = MARGIN,
           window: float = WINDOW) -> List[Tuple[int, float]]:
    """(position, score) of the templates to offer: [] / one / a picker of 2-5."""
    import numpy as np
    order = np.argsort(-scores)
    s1 = float(scores[order[0]])
    if s1 < floor:
        return []
    if len(order) == 1 or s1 - float(scores[order[1]]) >= margin:
        return [(int(order[0]), s1)]
    picked = [int(i) for i in order[:MAX_CANDIDATES] if scores[i] >= s1 - window]
    if len(picked) < 2:
        picked = [int(i) for i in order[:2]]
    return [(i, float(scores[i])) for i in picked]


def select_templates(message: str, catalog: Sequence[Dict[str, Any]],
                     exclude_codici: Optional[Set[str]] = None,
                     as_list: bool = False) -> Optional[List[Tuple[int, float]]]:
    """Catalog indices (with scores) to offer for this request, [] when the
    catalog has nothing close enough, or None when selection by meaning is not
    available and the caller should fall back.

    exclude_codici: areas the request rules out (e.g. civil procedure when it
    names the c.p.p.). Dropped only if something above the floor remains.

    as_list: the text is not the user's own words (the act the model read in the request): what it finds is offered
    as a list of two to five, never one template alone, and no opening is searched.
    """
    loaded = _load(catalog)
    if loaded is None:
        return None
    matrix, rows = loaded
    q = _embed(message, matrix.shape[1])
    if q is None:
        return None
    scores = _without(matrix @ q, catalog, rows, exclude_codici)
    if as_list:
        picked = _list(scores)
    else:
        picked = decide(scores)
        if not picked and OPENING:
            picked = _on_opening(message, catalog, matrix, rows, exclude_codici)
    return [(rows[p], s) for p, s in picked]


def _list(scores) -> List[Tuple[int, float]]:
    """Two to five templates to choose from, never one alone: [] when none reaches the floor or fewer than two are
    left."""
    picked = [(p, s) for p, s in decide(scores, margin=float("inf")) if s > -1.0]
    return picked if len(picked) >= 2 else []


def _without(scores, catalog, rows, exclude_codici):
    """The scores with the excluded areas' templates at -1, as long as something above the floor remains."""
    if exclude_codici:
        keep = [catalog[i].get("codice") not in exclude_codici for i in rows]
        masked = scores.copy()
        masked[[not k for k in keep]] = -1.0
        if masked.max() >= FLOOR:
            return masked
    return scores


def _on_opening(message, catalog, matrix, rows, exclude_codici) -> List[Tuple[int, float]]:
    """The whole request found nothing: its opening searched alone, as a list of two to five matrix positions --
    decide with no auto-select (margin=inf): the best template above FLOOR, the others within WINDOW of it, and, when
    none is, the next one whatever its score (so an opening whose best template is above the floor always offers two).
    [] when the request has no opening shorter than itself, the call fails, the best is below FLOOR, or fewer than two
    templates are left after the excluded areas' (scored -1). 79.19.40.34: as on the live server (79.19.40.33 offered
    nothing when only the best was within WINDOW)."""
    sets = _name_sets(catalog)
    phrase = opening(message, [sets[i] for i in rows])
    if not phrase or phrase == " ".join(message.split()):
        return []
    q = _embed(phrase, matrix.shape[1])
    if q is None:
        return []
    picked = [(p, s) for p, s in decide(_without(matrix @ q, catalog, rows, exclude_codici), margin=float("inf"))
              if s > -1.0]
    picked = picked if len(picked) >= 2 else []
    logger.info("template selection by meaning: nothing on the whole request (%d characters), %d offered on its "
                "opening (%d characters)", len(message), len(picked), len(phrase))
    return picked
