"""v79.19.14 (d): the procedure articles of the case's rito (data/rito_procedure.json) -- round 1 adds them to the
candidates after the gates (interactive_flow._retrieve), graded first and inside the grade cap, so they enter the
records like any graded article; grading decides.

  rito_of(frame_matter, case)                      (rito, "quadro" | "testo" | "") -- the frame's verified rito, else
                                                   intake.rito_rule on the case's text
  articles(rito, case, families=(), accused=False) [(label, why)]: the rito's articles («riti»), then those of each
                                                   procedimento its rito, family or words admit, each label once
"""

import json
import logging
import os
import re
from typing import Any, Dict, List, Sequence, Tuple

logger = logging.getLogger(__name__)

TABLE_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data",
                          "rito_procedure.json")
_TABLE: Dict[str, Any] = {}
UNKNOWN = "sconosciuto"
KEPT = "procedura del rito"


def table() -> Dict[str, Any]:
    """The data, read once: {"riti": {rito: {nome, articles, accused}}, "procedimenti": [... words, unless compiled],
    "riti_da_procedimento": [... the same]}; empty when missing or unreadable (logged), an entry whose words do not
    compile left out (logged)."""
    if "riti" not in _TABLE:
        try:
            with open(TABLE_FILE, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as exc:
            logger.warning("rito_procedure: %s not read: %s", TABLE_FILE, exc)
            data = {}
        def compiled(field: str) -> List[Dict[str, Any]]:
            out = []
            for p in data.get(field) or []:
                try:
                    out.append({**p, "_words": re.compile(p["words"], re.IGNORECASE) if p.get("words") else None,
                                "_unless": re.compile(p["unless"], re.IGNORECASE) if p.get("unless") else None})
                except (re.error, TypeError) as exc:
                    logger.warning("rito_procedure: %s %r left out: %s", field, p.get("id"), exc)
            return out
        _TABLE["riti"] = {str(k): v for k, v in (data.get("riti") or {}).items() if isinstance(v, dict)}
        _TABLE["procedimenti"] = compiled("procedimenti")
        _TABLE["riti_da_procedimento"] = compiled("riti_da_procedimento")      # v79.19.15 (Part A)
    return _TABLE


GDP_LAW = "giudice_pace_penale_274_2000"      # v79.19.15: data/special_laws.json, the d.lgs. 274/2000's entry


def rito_of(frame_matter: str, case: str) -> Tuple[str, str]:
    """(the case's rito, where from): the frame's verified rito («quadro»), else intake.rito_rule on the case's text
    («testo»); ("", "") with neither. v79.19.15: a penal rito whose case text carries the d.lgs. 274/2000's signal
    (special_laws: «giudice di pace», percosse, lesioni lievissime, …) is the giudice di pace's -- «penale_gdp», where
    from «… + d.lgs. 274/2000» (the frame read «penale», the text rule «civile» on a GdP case); a civil rito never.
    v79.19.15 (Part A): a «riti_da_procedimento» entry first -- the rito read one of its «from» ("" none), the text
    matching its «words» and not its «unless»: its «rito», where from «<source> + <nome>» (the opposition to an
    ordinanza-ingiunzione: «civile», art. 6 d.lgs. 150/2011, whatever the frame's «amministrativo»)."""
    matter = str(frame_matter or "").strip()
    if matter and matter != UNKNOWN:
        rito, source = matter, "quadro"
    else:
        from . import intake
        rito = intake.rito_rule(case or "")[0]
        rito, source = (rito, "testo") if rito else ("", "")
    for p in table()["riti_da_procedimento"]:          # v79.19.15 (Part A): a procedure of another rito's judge
        if rito in (p.get("from") or []) and _says(p, case) and p.get("rito"):
            why = str(p.get("nome") or p.get("id") or "")
            return str(p["rito"]), f"{source} + {why}" if source else why
    if rito == "penale":
        from . import special_laws
        if special_laws.signals(case or "").get(GDP_LAW):
            return "penale_gdp", f"{source} + d.lgs. 274/2000"
    return rito, source


def _says(p: Dict[str, Any], case: str) -> bool:
    """v79.19.15 (Part A): the entry's «words» in the case's text and its «unless» not."""
    text = case or ""
    return bool(p.get("_words") and p["_words"].search(text)) and not (p.get("_unless") and p["_unless"].search(text))


def articles(rito: str, case: str, families: Sequence[str] = (), accused: bool = False) -> List[Tuple[str, str]]:
    """[(label, why)]: the rito's articles (an «accused» entry only for an accused), then each procedimento's whose
    «riti» hold the rito and whose «families» meet the case's families or whose «words» the case's text matches -- why
    «<the rito's or the procedimento's nome>»; each label once, in the table's order."""
    t = table()
    out: List[Tuple[str, str]] = []
    seen = set()

    def add(labels: Sequence[str], why: str) -> None:
        for label in labels or []:
            label = " ".join(str(label or "").split())
            if label and label not in seen:
                seen.add(label)
                out.append((label, why))
    entry = t["riti"].get(rito or "") or {}
    if entry and (accused or not entry.get("accused")):
        add(entry.get("articles") or [], str(entry.get("nome") or rito))
    fams = {str(f) for f in families or []}
    for p in t["procedimenti"]:
        if rito not in (p.get("riti") or []):
            continue
        by_family = bool(fams & set(p.get("families") or []))
        by_words = bool(p["_words"]) and _says(p, case)
        if (by_family or by_words) and not (p.get("_unless") and p["_unless"].search(case or "")):
            add(p.get("articles") or [], str(p.get("nome") or p.get("id") or ""))
    return out
