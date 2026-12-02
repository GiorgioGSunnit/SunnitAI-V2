"""v79.19.22 (item 0), on v79.19.21: the family gate's institution path admits only the law(s) the register maps the
first-read institution to (data/institution_laws.json entries naming it, the «laws» of the institution modules it
names), never another law of the same family; the matter and the rulings-map paths unchanged. Synthetic fixtures only
(invented names and facts); no model, no graph, no database.
"""

import os
import sys
from pathlib import Path

for key, value in (("NEO4J_URI", "bolt://x"), ("NEO4J_USER", "n"), ("NEO4J_PASSWORD", "x"), ("LLM_API_KEY", "k"),
                   ("OPENAI_API_KEY", "k"), ("EMBEDDING_PROVIDER", "openai"), ("EMBEDDING_API_KEY", "k")):
    os.environ.setdefault(key, value)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.rag import family_gate as F  # noqa: E402

EDILIZIA = "Testo unico in materia edilizia Edizione 2025"          # d.P.R. 380/2001, family «edilizia»
CULTURALI = "Codice dei beni culturali e del paesaggio 2026"        # d.lgs. 42/2004, family «amministrativo»
CONTABILE = "Codice di giustizia contabile 2026"                    # family «amministrativo»
GDP = "Competenza Penale del Giudice di Pace 2026"                  # d.lgs. 274/2000, family «penale»
SANZIONI = "Depenalizzazione e Sanzioni Amministrative 2026"        # L. 689/1981, family «penale»
CASE = ("Il signor Paolo Riva ha costruito una veranda chiusa sul terrazzo della sua casa senza chiedere il permesso "
        "di costruire. Un vicino lo ha segnalato. Che cosa rischia e come può regolarizzare l'opera?")


def row(number, doc, **tags):
    return {"_article": (number, doc), "d": {"name": doc}, "s": {"name": f"{number}.0.0"}, **tags}


def gate(rows, institutions=(), matter="", case=CASE):
    ctx = F.context(case, case, list(institutions), frame_matter=matter, mapped=F.mapped_laws(rows))
    kept, dropped, admitted = F.gate(list(rows), ctx, set(), "retrieval")
    return [r["_article"][1] for r in kept], dropped, admitted, ctx


def test_permesso_di_costruire_admits_the_tu_edilizia_and_not_the_codice_dei_beni_culturali():
    permesso = [{"name": "permesso di costruire", "rubricated": "", "claim": "una veranda senza titolo"}]
    kept, dropped, admitted, ctx = gate([row("36", EDILIZIA), row("146", CULTURALI), row("2", CONTABILE)], permesso)
    assert ctx["institution_laws"]["testo_unico_edilizia"] == "permesso di costruire"
    assert "beni_culturali" not in ctx["institution_laws"] and "giustizia_contabile" not in ctx["institution_laws"]
    assert kept == [EDILIZIA]
    assert {x["doc"] for x in dropped} == {CULTURALI, CONTABILE}
    assert F.admissions(admitted) == [{"law": "testo_unico_edilizia", "doc": EDILIZIA, "family": "edilizia",
                                       "admitted_by": "institution", "by": "istituto nel registro: «permesso di costruire»"}]
    # the special-law gate's door: the same law only
    assert F.registered_by(row("36", EDILIZIA), ctx).startswith(F.INSTITUTION_RULE)
    assert F.registered_by(row("146", CULTURALI), ctx) == ""


def test_an_institution_admits_its_own_law_never_another_of_its_family():
    """«ordinanza-ingiunzione» is L. 689/1981 in the register: the giudice di pace's penal competence, of the same penal
    family, stays out."""
    inst = [{"name": "ordinanza-ingiunzione", "rubricated": ""}]
    kept, dropped, admitted, ctx = gate([row("22", SANZIONI), row("7", GDP)], inst)
    assert kept == [SANZIONI] and [x["doc"] for x in dropped] == [GDP]
    # v79.19.30: the matter map's approved «sanzioni amministrative» registers its opposition's rite too (d.lgs.
    # 150/2011) -- another family; the GdP's law, of the same penal family, never
    assert ctx["institution_laws"] == {"depenalizzazione_689_1981": "ordinanza-ingiunzione",
                                       "riti_semplificati_150_2011": "ordinanza-ingiunzione"}


def test_the_matter_and_the_rulings_map_paths_are_unchanged():
    # the matter: a penal frame admits the whole penal family, the giudice di pace's competence included
    kept, _, admitted, _ = gate([row("22", SANZIONI), row("7", GDP)], matter="penale")
    assert kept == [SANZIONI, GDP] and {a["admitted_by"] for a in F.admissions(admitted)} == {"matter"}
    # the rulings map: the law it points to, by itself
    kept, dropped, admitted, _ = gate([row("146", CULTURALI, _map=True), row("2", CONTABILE)])
    assert kept == [CULTURALI] and [x["doc"] for x in dropped] == [CONTABILE]
    assert F.admissions(admitted)[0]["admitted_by"] == "rulings"
