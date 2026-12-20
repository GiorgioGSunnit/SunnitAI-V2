"""79.19.40.45: the synthetic line-step inputs the golden test and its fixture (tests/fixtures/line_candidates_44.json,
written from 79.19.40.44's line_step.py) share. Invented names (Alfa, Beta, Gamma S.r.l.), invented facts; no real
matter. Not a test module: imported by test_v79_19_40_45.py and by the fixture's generator."""

from src.rag import analysis_step as A

FACTS = [{"id": "S1", "text": "Alfa ha venduto a Beta un'auto dichiarandola senza difetti.", "certainty": "accertato",
          "source": "caso"},
         {"id": "S2", "text": "Beta ha pagato il prezzo e dopo un mese il motore si è rotto.", "certainty": "allegato",
          "source": "caso"}]


def norm(article, fit="", check=None, **more):
    n = {"article": article, "rubrica": f"Rubrica {article}", "text": f"Testo sintetico dell'art. {article}.",
         "fit": fit, **more}
    if check:
        n["fit_check"] = {"fit": check, "state": "verified", "cita_fatti": ["S1"], "perche": ""}
    return n


def penal_stated():
    """A penal case with a charge the frame verified (640 c.p.): the client accused."""
    frame = {"rito": {"valore": "penale"}, "ruolo": {"valore": "imputato"}, "cliente": {"nome": "Alfa"}}
    norms = [norm("640 c.p."), norm("646 c.p.", check="si"), norm("483 c.p.", check="dipende"),
             norm("380 c.p.p.", rito_procedure=True), norm("62-bis c.p."), norm("479 c.p.", check="si")]
    inp = A.make_input(frame, norms, FACTS, ["Come può difendersi Alfa?"], "Alfa")
    grades = {"640 c.p.": 3, "646 c.p.": 2, "483 c.p.": 3, "380 c.p.p.": 3, "62-bis c.p.": 2, "479 c.p.": 2}
    inp.update(graded=[{"article": a, "grade": g} for a, g in grades.items()],
               places={"640 c.p.": {"rerank": 1}, "483 c.p.": {"rerank": 2}, "646 c.p.": {"rerank": 4},
                       "479 c.p.": {"rerank": 5}},
               settled_charge="640 c.p.", settled_charge_rule="case_frame", aliases={}, contract_type={},
               frame_charged=["640 c.p."], frame_charge=["640 c.p."], read_charges=[], frame_matters=[],
               rito_procedure=["380 c.p.p."], user_named=[], capi={})
    return inp


def penal_guess():
    """A penal case with no charge stated: the first reading supposed 640 c.p. (its rule «read_hypothesis»)."""
    inp = penal_stated()
    inp.update(frame_charged=[], frame_charge=[], settled_charge_rule="read_hypothesis")
    return inp


def civil():
    """A sale: the buyer (Beta) claims for a defect."""
    frame = {"rito": {"valore": "civile"}, "cliente": {"nome": "Beta"}}
    norms = [norm("1490 c.c.", check="si"), norm("1492 c.c.", check="dipende"), norm("1495 c.c."),
             norm("1453 c.c."), norm("1470 c.c."), norm("2043 c.c.", check="si"), norm("1218 c.c.")]
    inp = A.make_input(frame, norms, FACTS, ["Può Beta ottenere la riduzione del prezzo?"], "Beta")
    grades = {"1490 c.c.": 3, "1492 c.c.": 3, "1495 c.c.": 2, "1453 c.c.": 3, "1470 c.c.": 2, "2043 c.c.": 2,
              "1218 c.c.": 3}
    inp.update(graded=[{"article": a, "grade": g} for a, g in grades.items()],
               places={"1490 c.c.": {"rerank": 2}, "1492 c.c.": {"rerank": 1}, "1453 c.c.": {"rerank": 3},
                       "1218 c.c.": {"rerank": 6}},
               settled_charge="", settled_charge_rule="", aliases={},
               contract_type={"article": "1470 c.c.", "name": "vendita"}, frame_charged=[], frame_charge=[],
               read_charges=[], frame_matters=[], rito_procedure=[], user_named=[], capi={},
               institution_claim={"articles": ["1492 c.c."]})
    return inp


def administrative(fed=()):
    """An administrative case (Gamma S.r.l. challenges a refusal): the only grade-3 record is a procedure article of
    the rito; fed -- articles the fit judged before the line step with no record (the name step's)."""
    frame = {"rito": {"valore": "amministrativo"}, "cliente": {"nome": "Gamma S.r.l."}}
    norms = [norm("29 c.p.a.", rito_procedure=True), norm("30 c.p.a."), norm("97 cost.")]
    inp = A.make_input(frame, norms, FACTS, ["Il diniego si può impugnare?"], "Gamma S.r.l.")
    grades = {"29 c.p.a.": 3, "30 c.p.a.": 2, "97 cost.": 2}
    inp.update(graded=[{"article": a, "grade": g} for a, g in grades.items()],
               places={"29 c.p.a.": {"rerank": 1}, "30 c.p.a.": {"rerank": 2}},
               settled_charge="", settled_charge_rule="", aliases={}, contract_type={}, frame_charged=[],
               frame_charge=[], read_charges=[], frame_matters=[], rito_procedure=["29 c.p.a."], user_named=[],
               capi={}, challenged_act={}, challenged_act_why="not_asked")
    if fed:
        shaped = A.make_input(frame, [norm(a, check=v) for a, v in fed], [])["norms"]
        for n, (_, v) in zip(shaped, fed):     # as analysis_step.fed_input gives them: the verified verdict's fit
            n.update(no_record=True, fed_source="nome_per_significato", fit=v)
        inp["fed"] = shaped
    return inp


GOLDEN = {"penal_stated": penal_stated, "civil": civil,
          "administrative": lambda: administrative(fed=(("24 cost.", "si"), ("113 cost.", "si")))}


def snapshot(L, inp, logs):
    """What the golden compares: the candidates, the listed records, the fixed charge, the message and the log lines
    of line_candidates."""
    logs.clear()
    cands, others = L.line_candidates(inp)
    defences = L.defence_candidates(inp, cands)
    return {"cands": cands, "others": others, "fixed": L.fixed_charge(inp, cands),
            "human": L.human_text(inp, cands, others, defences), "logs": list(logs)}
