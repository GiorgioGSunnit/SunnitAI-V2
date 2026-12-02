# Special-law citations and their archive documents (point D)

89 special laws in the app's registers: 80 have an archive document there, 9 none (the register maps no document to them; some may still be on the graph). Rebuilt by `scripts/special_law_citations.py` (registers only, no graph).

**The citation.** For the laws whose citation comes from `corpus_expected`, it is what the app prints in place of the archive title (`corpus_laws.cite_titles`). For the others it is the register's citation for the law, and the app prints the archive title. «label from» says which.

**What the app looks up today.** A special-law article is labelled «<number> <archive document name>» («34 Locazioni di Immobili Urbani 2026»), so `co_cited.lead_ref` reads it as (article, the archive document's exact name). Today it asks CITES only for the seven codes (`co_cited.CITES_CODES`: c.c., c.p., c.p.c., c.p.p., Cost., c.d.s., c.p.a.). The value that matches with no mapping is that exact name; `CITES_CODES` then needs widening on our side.

| law (register id) | citation | archive document(s) | label from | documents from | rulings (6,000 sample) |
|---|---|---|---|---|---|
| testo_unico_stupefacenti | d.P.R. 309/1990 | Testo Unico sugli Stupefacenti 2026 | corpus_expected | corpus_expected | 2369 |
| legge_fallimentare | R.D. 267/1942 | Legge fallimentare EDIZIONE 2023 | the law's name | special_laws.archive_names | 1366 |
| depenalizzazione_689_1981 | L. 689/1981 | Depenalizzazione e Sanzioni Amministrative 2026 | corpus_expected | corpus_expected | 398 |
| codice_crisi_impresa | d.lgs. 14/2019 | Codice della crisi d'impresa e dell'insolvenza 2026 | the law's name | special_laws.archive_names | 330 |
| testo_unico_bancario | d.lgs. 385/1993 | Testo Unico Bancario 2026 | matter_register.CITATIONS | matter_map statutes | 164 |
| giudice_pace_penale_274_2000 | d.lgs. 274/2000 | Competenza Penale del Giudice di Pace 2026 | corpus_expected | corpus_expected | 56 |
| statuto_lavoratori | L. 300/1970 | Statuto dei Lavoratori 2026 | corpus_expected | corpus_expected | 43 |
| locazioni_urbane_392_1978 | L. 392/1978 | Locazioni di Immobili Urbani 2026 | corpus_expected | corpus_expected | 34 |
| legge_604_1966 | L. 604/1966 | Licenziamenti Individuali L. 604/1966 2026 | corpus_expected | corpus_expected | 26 |
| locazioni_abitative_431_1998 | L. 431/1998 | Legge sulle locazioni abitative 2023; Locazioni Abitative 2026 | corpus_expected | corpus_expected | 10 |
| tutele_crescenti | d.lgs. 23/2015 | Contratto a Tutele Crescenti 2026 | corpus_expected | corpus_expected | 4 |
| legge_108_1990 | L. 108/1990 | Licenziamenti Individuali L. 108/1990 2026 | corpus_expected | corpus_expected |  |
| disciplina_armi_110_1975 | L. 110/1975 | Disciplina delle Armi 2026 | corpus_expected | corpus_expected |  |
| legge_intelligenza_artificiale | L. 132/2025 | LEGGE 23 settembre 2025, n. 132 | the law's name | special_laws.archive_names |  |
| sciopero_servizi_essenziali | L. 146/1990 | Legge sullo sciopero nei servizi pubblici essenziali 2021 | the law's name | special_laws.archive_names |  |
| statuto_contribuente | L. 212/2000 | Statuto dei Diritti del Contribuente 2025 | matter_register.CITATIONS | special_laws.archive_names |  |
| diritto_internazionale_privato | L. 218/1995 | Legge sul diritto internazionale privato 2023 | matter_register.CITATIONS | special_laws.archive_names |  |
| legge_223_1991 | L. 223/1991 | Licenziamenti Collettivi e Cassa Integrazione 2026 | corpus_expected | corpus_expected |  |
| gelli_bianco | L. 24/2017 | Legge Gelli-Bianco Responsabilità Sanitaria 2026 | corpus_expected | corpus_expected |  |
| legge_241_1990 | L. 241/1990 | Legge sul Procedimento Amministrativo 2026 | corpus_expected | corpus_expected |  |
| legge_professionale_forense | L. 247/2012 | Legge Professionale Forense 2026 | the law's name | special_laws.archive_names |  |
| ordinamento_penitenziario | L. 354/1975 | Legge sull'ordinamento penitenziario 2026 | the law's name | special_laws.archive_names |  |
| codice_rosso_69_2019 | L. 69/2019 | Codice Rosso 2026 | corpus_expected | corpus_expected |  |
| unioni_civili_76_2016 | L. 76/2016 | Unioni Civili e Convivenze 2026 | corpus_expected | corpus_expected |  |
| — | L. 898/1970 | Legge sul divorzio 2024 | corpus_expected | corpus_expected |  |
| — | L. 92/2012 | Riforma del Lavoro Fornero 2026 | corpus_expected | corpus_expected |  |
| gdpr | Reg. (UE) 2016/679 | Regolamento generale sulla protezione dei dati 2019 | the law's name | special_laws.archive_names |  |
| ade_modello_rli | — | ISTRUZIONI PER LA RICHIESTA DI REGISTRAZIONE E ADEMPIMENTI SUCCESSIVI CONTRATTI DI LOCAZIONE E AFFITTO DI IMMOBILI (Modello RLI) | none | special_laws.archive_names |  |
| ade_regime_forfetario | — | CIRCOLARE N. 10/E - Regime forfetario; Regime agevolato forfettario - Requisiti | none | special_laws.archive_names |  |
| bdi_adeguata_verifica | — | DISPOSIZIONI IN MATERIA DI ADEGUATA VERIFICA DELLA CLIENTELA PER IL CONTRASTO DEL RICICLAGGIO E DEL FINANZIAMENTO DEL TERRORISMO | none | special_laws.archive_names |  |
| bdi_circolari | — | Circolare n. 285 del 17 dicembre 2013; Circolare n. 286 del 17 dicembre 2013; Circolare n. 286 del 17 dicembre 2013 –11° aggiornamento del 16 gennaio 2018; Circolare n. 286 del 17 dicembre 2013 –13° aggiornamento del 23 luglio 2019; Circolare n. 286 del 17 dicembre 2013 –18° aggiornamento del 3 dicembre 2025; Circolare n. 302 dell’8 giugno 2018 – 1° aggiornamento febbraio 2022; Circolare n. 302 dell’8 giugno 2018 – 2° aggiornamento marzo 2025 | none | special_laws.archive_names |  |
| bdi_istruzioni_tegm | — | Istruzioni per la rilevazione dei tassi effettivi globali medi – luglio 2016 | none | special_laws.archive_names |  |
| bdi_societa_veicolo | — | MANUALE APPLICATIVO PER LE SEGNALAZIONI DELLE SOCIETÀ VEICOLO; Provvedimento della Banca d'Italia Disposizioni in materia di obblighi informativi e statistici delle società veicolo coinvolte in operazioni di cartolarizzazione | none | special_laws.archive_names |  |
| cedu | — | Convenzione per la salvaguardia dei Diritti dell’Uomo e delle Libertà fondamentali | none | special_laws.archive_names |  |
| codice_deontologico_forense | — | Codice deontologico forense 2026 | none | special_laws.archive_names |  |
| contratti_tipo_locazione | — | CONTRATTO DI LOCAZIONE AD USO TRANSITORIO; Contratto di Locazione Abitativa (3+2); LOCAZIONE ABITATIVA DI NATURA TRANSITORIA; LOCAZIONE ABITATIVA PER STUDENTI UNIVERSITARI | none | special_laws.archive_names |  |
| tu_spese_giustizia | d.P.R. 115/2002 | Testo Unico Spese di Giustizia 2026 | corpus_expected | corpus_expected |  |
| casellario_giudiziale | d.P.R. 313/2002 | Testo unico sul casellario giudiziale 2024 | the law's name | special_laws.archive_names |  |
| testo_unico_edilizia | d.P.R. 380/2001 | Testo unico in materia edilizia Edizione 2025 | corpus_expected | corpus_expected |  |
| accertamento_imposte_redditi_600_1973 | d.P.R. 600/1973 | Accertamento delle Imposte sui Redditi 2026 | matter_register.CITATIONS | special_laws.archive_names |  |
| testo_unico_iva | d.P.R. 633/1972 | Testo Unico IVA 2026 | matter_register.CITATIONS | special_laws.archive_names |  |
| testo_unico_imposte_redditi | d.P.R. 917/1986 | Testo unico delle imposte sui redditi 2026 | matter_register.CITATIONS | matter_map statutes |  |
| sicurezza_pubblica_stalking_11_2009 | d.l. 11/2009 | Misure Urgenti Sicurezza Pubblica e Stalking 2026 | corpus_expected | corpus_expected |  |
| negoziazione_assistita | d.l. 132/2014 | Negoziazione Assistita 2026 | corpus_expected | corpus_expected |  |
| sicurezza_urbana | d.l. 14/2017 | Sicurezza Urbana 2026 | the law's name | special_laws.archive_names |  |
| dlgs_11_2010 | d.lgs. 11/2010 | Servizi di Pagamento 2026 | corpus_expected | corpus_expected |  |
| terzo_settore | d.lgs. 117/2017 | Codice del Terzo Settore 2025 | the law's name | special_laws.archive_names |  |
| riti_semplificati_150_2011 | d.lgs. 150/2011 | Riti Civili Semplificati 2026 | corpus_expected | corpus_expected |  |
| testo_unico_maternita | d.lgs. 151/2001 | Testo unico sulla maternità e paternità 2026 | matter_register.CITATIONS | special_laws.archive_names |  |
| codice_antimafia | d.lgs. 159/2011 | Codice antimafia | the law's name | special_laws.archive_names |  |
| tu_pubblico_impiego | d.lgs. 165/2001 | Testo Unico Pubblico Impiego 2026 | corpus_expected | corpus_expected |  |
| giustizia_contabile | d.lgs. 174/2016 | Codice di giustizia contabile 2026 | the law's name | special_laws.archive_names |  |
| societa_partecipate | d.lgs. 175/2016 | Testo unico delle società partecipate 2026 | the law's name | special_laws.archive_names |  |
| tusmar | d.lgs. 177/2005 | Testo Unico della radiotelevisione 2019 | the law's name | special_laws.archive_names |  |
| codice_privacy | d.lgs. 196/2003 | Codice della Privacy 2026 | matter_register.CITATIONS | special_laws.archive_names |  |
| pari_opportunita | d.lgs. 198/2006 | Codice delle Pari Opportunità 2026 | the law's name | special_laws.archive_names |  |
| codice_del_consumo | d.lgs. 206/2005 | Codice del Consumo 2026 | corpus_expected | corpus_expected |  |
| codice_assicurazioni | d.lgs. 209/2005 | Codice delle Assicurazioni Private 2026 | matter_register.CITATIONS | matter_map statutes |  |
| codice_medicinali | d.lgs. 219/2006 | Codice dei medicinali 2025 | the law's name | special_laws.archive_names |  |
| dlgs_231_2001 | d.lgs. 231/2001 | Responsabilità Amministrativa di Società ed Enti 2026 | matter_register.CITATIONS | special_laws.archive_names |  |
| previdenza_complementare | d.lgs. 252/2005 | Testo Unico della Previdenza Complementare 2026 | matter_register.CITATIONS | special_laws.archive_names |  |
| comunicazioni_elettroniche | d.lgs. 259/2003 | Codice delle Comunicazioni Elettroniche 2026 | the law's name | special_laws.archive_names |  |
| mediazione_civile | d.lgs. 28/2010 | Mediazione civile (Decreto Legislativo n. 28/2010) Edizione 2025; Mediazione Civile e Commerciale 2026 | corpus_expected | corpus_expected |  |
| codice_della_strada | d.lgs. 285/1992 | Codice della strada 2026 | corpus_expected | corpus_expected |  |
| testo_unico_foreste | d.lgs. 34/2018 | Testo Unico in materia di foreste e filiere forestali 2025 | the law's name | special_laws.archive_names |  |
| appalti_pubblici | d.lgs. 36/2023 | Codice degli Appalti 2026 | matter_register.CITATIONS | special_laws.archive_names |  |
| beni_culturali | d.lgs. 42/2004 | Codice dei beni culturali e del paesaggio 2026 | the law's name | special_laws.archive_names |  |
| processo_tributario | d.lgs. 546/1992 | Codice del Processo Tributario 2026 | the law's name | special_laws.archive_names |  |
| reati_tributari | d.lgs. 74/2000 | Legge sui Reati Tributari 2024 | matter_register.CITATIONS | special_laws.archive_names |  |
| codice_turismo | d.lgs. 79/2011 | Codice del Turismo 2021 | the law's name | special_laws.archive_names |  |
| testo_unico_sicurezza_lavoro | d.lgs. 81/2008 | Testo Unico sulla Sicurezza del Lavoro 2026 | matter_register.CITATIONS | special_laws.archive_names |  |
| contratti_lavoro_81_2015 | d.lgs. 81/2015 | Disciplina Organica dei Contratti di Lavoro 2026 | corpus_expected | corpus_expected |  |
| cad | d.lgs. 82/2005 | Codice dell'amministrazione digitale 2026 | the law's name | special_laws.archive_names |  |
| decisione_ue_2022_2572 | — | Council Decision (EU) 2022/2572 | none | special_laws.archive_names |  |
| eba_esposizioni_deteriorate | — | RELAZIONE FINALE – ORIENTAMENTI SULLA GESTIONE DI ESPOSIZIONI DETERIORATE E OGGETTO DI MISURE DI CONCESSIONE | none | special_laws.archive_names |  |
| giustizia_sportiva_figc | — | Codice di Giustizia Sportiva della Federazione Italiana Giuoco Calcio 2024 | none | special_laws.archive_names |  |
| testo_unico_enti_locali | — | Testo unico degli enti locali 2026 | none | special_laws.archive_names |  |
| testo_unico_finanza | — | Testo Unico della Finanza 2026 | none | matter_map statutes |  |
| trattati_ue | — | UNIONE EUROPEA TRATTATI CARTA DEI DIRITTI FONDAMENTALI | none | special_laws.archive_names |  |
| uif_indicatori_anomalia | — | Provvedimento della UIF su indicatori di anomalia 2023 | none | special_laws.archive_names |  |
| dir_94_25 | Direttiva 94/25/CE | **none** | the law's name | — |  |
| dora | Reg. (UE) 2022/2554 | **none** | the law's name | — |  |
| reg_692_2014 | Reg. (UE) 692/2014 | **none** | the law's name | — |  |
| bdi_provv_2022_1917 | — | **none** | none | — |  |
| bdi_regolamento_generale | — | **none** | none | — |  |
| codice_nautica | d.lgs. 171/2005 | **none** | the law's name | — |  |
| antiriciclaggio | d.lgs. 231/2007 | **none** | the law's name | — |  |
| testo_unico_istruzione | d.lgs. 297/1994 | **none** | the law's name | — |  |
| testo_unico_immigrazione | — | **none** | none | — |  |

**Two editions in the archive** (each its own document; the register maps the label to both):

- : Circolare n. 285 del 17 dicembre 2013; Circolare n. 286 del 17 dicembre 2013; Circolare n. 286 del 17 dicembre 2013 –11° aggiornamento del 16 gennaio 2018; Circolare n. 286 del 17 dicembre 2013 –13° aggiornamento del 23 luglio 2019; Circolare n. 286 del 17 dicembre 2013 –18° aggiornamento del 3 dicembre 2025; Circolare n. 302 dell’8 giugno 2018 – 1° aggiornamento febbraio 2022; Circolare n. 302 dell’8 giugno 2018 – 2° aggiornamento marzo 2025
- L. 431/1998: Legge sulle locazioni abitative 2023; Locazioni Abitative 2026
- d.lgs. 28/2010: Mediazione civile (Decreto Legislativo n. 28/2010) Edizione 2025; Mediazione Civile e Commerciale 2026
- : MANUALE APPLICATIVO PER LE SEGNALAZIONI DELLE SOCIETÀ VEICOLO; Provvedimento della Banca d'Italia Disposizioni in materia di obblighi informativi e statistici delle società veicolo coinvolte in operazioni di cartolarizzazione
- : CIRCOLARE N. 10/E - Regime forfetario; Regime agevolato forfettario - Requisiti
- : CONTRATTO DI LOCAZIONE AD USO TRANSITORIO; Contratto di Locazione Abitativa (3+2); LOCAZIONE ABITATIVA DI NATURA TRANSITORIA; LOCAZIONE ABITATIVA PER STUDENTI UNIVERSITARI
