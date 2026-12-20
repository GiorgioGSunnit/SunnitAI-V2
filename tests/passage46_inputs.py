"""79.19.40.46.1 (part 4, PASSAGE_BY_NUMBERS): the synthetic rulings record input its tests and its golden file
(tests/fixtures/rulings_build_46.json, written from 79.19.40.46's rulings.py) share. Invented rulings, invented text,
invented names (Alfa, Beta, Gamma S.r.l.); no real matter, no graph, no model. Not a test module."""

from src.rag import rulings

# the principle, in the Court's words -- no verb of rulings._RULE_RE: today's «rule_verb» filter drops it
PRINCIPLE = ("Il silenzio serbato dal venditore su un vizio essenziale della cosa, quando la legge gli impone di "
             "parlarne, vale come raggiro idoneo a trarre in inganno l'acquirente.")
DAMAGED = "Il vendito- re aveva taciuto il difetto del motore all'acquirente Beta."
TEXT = ("Con il primo motivo il ricorrente lamenta la violazione dell'art. 640 c.p. in relazione alla vendita. "
        + DAMAGED + " " + PRINCIPLE + " La Corte d'appello ha confermato la condanna inflitta in primo grado. "
        "Il ricorso va pertanto rigettato e le spese seguono la soccombenza.")
LONG = " ".join(f"La vendita numero {w} è stata conclusa da Gamma S.r.l. con un acquirente diverso, in un giorno "
                f"diverso e per un prezzo diverso da quello degli altri contratti esaminati nel giudizio."
                for w in ("uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove", "dieci"))


class Session:
    """FETCH_QUERY: per (doc, num) the citing sections; TEXT_QUERY: their plain_text."""

    def __init__(self, by_article, texts):
        self.by_article, self.text_of = by_article, texts

    def run(self, query, **kw):
        if query == rulings.FETCH_QUERY:
            rows = self.by_article.get((kw["doc"], kw["num"]), [])
        else:
            rows = [{"section": i, "plain_text": self.text_of.get(i, "")} for i in kw["ids"]]

        class R:
            def data(self_inner):
                return rows
        return R()


def ruling(i, text_id=None):
    return {"ruling": f"R{i}", "file_name": f"snpen@s20@a2025@n{i:05d}@tS.clean.pdf", "name": "",
            "document_number": "1", "date_enacted": f"2025-02-{i:02d}", "linked": True,
            "section": text_id or f"S{i}", "abstract": "truffa contrattuale artifici raggiri vendita"}


def ctx():
    records = {"640 c.p.": {"rubrica": "Truffa", "requisites": [
        {"id": "R1", "text": "artifici o raggiri", "status": "da provare", "kind": "requisito"},
        {"id": "R2", "text": "induzione in errore dell'acquirente", "status": "provato", "kind": "requisito"}]}}
    return {"records": records, "case": "Alfa vende a Beta un'auto tacendo un difetto del motore.",
            "candidates": [{"id": "T1", "contesta": ["R1"]}], "assessment": {},
            "sentences": [{"id": "S1", "text": "Alfa ha venduto a Beta un'auto.", "certainty": "accertato"},
                          {"id": "S2", "text": "Alfa non ha detto a Beta che il motore era difettoso.",
                           "certainty": "allegato"}],
            "asked": ["Alfa risponde di truffa?"]}


ROWS = [{"_article": ("640", "c.p."), "d": {"id": "CP"},
         "s": {"name": "640", "plain_text": "Chiunque, con artifizi o raggiri, inducendo taluno in errore, procura a sé "
                                            "o ad altri un ingiusto profitto con altrui danno, è punito."}}]


def one_ruling():
    return Session({("CP", "640"): [ruling(1)]}, {"S1": TEXT})


def six_long():
    return Session({("CP", "640"): [ruling(i) for i in range(1, 7)]}, {f"S{i}": TEXT + " " + LONG for i in range(1, 7)})


def golden_link(messages, max_tokens):
    """The .46 linking call's reply on these inputs: the first candidate of each ruling, on R1."""
    return {f"P{i}": {"frase": f"P{i}.1", "elemento": "R1", "pertinenza": 2, "verso": "a favore"} for i in range(1, 9)}
