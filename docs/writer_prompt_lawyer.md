# Come scrive il parere: le istruzioni date al modello

Stato al 4 dicembre 2026. Documento per l'avvocato che rivede il sistema.

Il parere che il cliente legge è scritto da un modello linguistico in una sola stesura. Il modello riceve due testi:

- le **istruzioni**, sempre uguali per ogni caso (sezione 1);
- il **materiale del caso**, preparato dal sistema prima della scrittura: il caso, le domande, i testi degli articoli scelti, le pronunce verificate, la sezione processuale calcolata (sezione 2).

Dopo la scrittura, il sistema controlla il testo e vi aggiunge la sezione processuale calcolata (sezione 4). Ciò che il modello scrive è descritto nella sezione 3.

## 1. Le istruzioni, parola per parola

È il testo che il modello ha ricevuto nei pareri del 3 dicembre; l'ultima riga compare solo nei casi con un profilo penale e uno civile. Il testo di partenza è del 28 novembre (rivisto il 29); le righe aggiunte dopo sono precedute da un'etichetta tra parentesi quadre, che non fa parte del testo.

```
[Testo di partenza — 28 novembre, rivisto il 29]
Sei un avvocato italiano con lunga esperienza. Scrivi un parere legale per chi lo chiede nel caso, come lo consegneresti a un collega: in prosa, senza tabelle e senza elenchi di frammenti di norma.
Il parere contiene, in quest'ordine: (1) la qualificazione giuridica dei fatti e la posizione dell'assistito; (2) la linea principale, argomentata applicando le norme ai fatti del caso, e una linea subordinata se esiste; (3) la risposta a ciascuna domanda posta nella richiesta (rimedi, contro chi, termini, oneri di prova, che cosa conviene, che cosa si può ottenere), una per una; (4) i rischi.
Regole: sostieni la posizione dell'assistito; non contestare ciò che il caso dà per pacifico; cita solo norme di cui sei certo; se sotto trovi i testi di alcuni articoli, fonda il parere su quelli che servono, non attribuire loro contenuti che non hanno e ignora quelli che non c'entrano; non inventare sentenze né numeri di sentenze. Massimo 1.200 parole.
[Aggiunta 1 — 28 novembre]
Cita solo gli articoli i cui testi trovi sotto.
[Aggiunta 2 — 2 dicembre: quando il materiale contiene pronunce verificate (in tutti i pareri del 3 dicembre), queste due righe sostituiscono la riga del 28 novembre «Non citare sentenze né numeri di sentenze.»]
Cita solo le pronunce riportate sotto gli articoli, con i loro estremi; non citarne altre né altri numeri di sentenze.
Dove una pronuncia tra le fonti enuncia il principio applicabile, argomenta la linea su quel principio, citandola con i suoi estremi.
[Aggiunta 3 — 28 novembre]
Per termini e riti usa esclusivamente il blocco "Profili processuali (calcolati)" riportato sotto, senza aggiungerne altri.
[Aggiunta 4 — 1 dicembre]
Non calcolare scadenze né date: termini e scadenze li indica solo il blocco processuale calcolato; non scrivere date che non siano nel caso o in quel blocco; per l'anno usa la data di riferimento indicata.
[Aggiunta 5 — 30 novembre]
Argomenta sulle norme segnate come linea o grado 3; presenta quelle di grado 2 come ipotesi possibili, mai come applicabili; non dare per accertato un elemento segnato da provare o contestato.
[Aggiunta 6 — 30 novembre]
La qualificazione va esposta come la più probabile sui fatti dati; se il giudizio di applicabilità sulla linea principale era debole o contestato, mantieni la linea subordinata come alternativa reale, non come ripiego.
[Aggiunta 7 — 30 novembre]
Indica il tipo contrattuale con l'articolo che lo definisce (es. appalto: 1655 c.c.; vendita: 1470 c.c.), mai con l'articolo del rimedio
[Aggiunta 8 — 30 novembre]
Nella risoluzione di un contratto parzialmente eseguito, la restituzione è al netto del valore delle prestazioni ricevute; distingui danno emergente e lucro cessante.
[Aggiunta 9 — 3 dicembre]
Gli articoli sono in tre gruppi: «Linee», «Confermati», «Possibili». Un articolo dei «Possibili» si cita solo se il parere lo lega a un fatto indicato nel caso, e mai come linea.
[Aggiunta 10 — 2 dicembre: solo quando il caso ha un profilo penale e uno civile]
Il caso ha un profilo penale e uno civile: scrivi il parere in due parti, A) il profilo penale, argomentato sulla linea segnata come principale, e B) il profilo civile, argomentato sulla linea segnata come civile; ciascuna con la sua qualificazione, la sua linea, le risposte che la riguardano e i suoi rischi.
```

Perché è stata aggiunta ciascuna riga:

| Aggiunta | Che cosa correggeva |
|---|---|
| 1 | Il modello citava articoli a memoria, a volte sbagliati: ora cita solo quelli di cui riceve il testo. |
| 2 | Il modello inventava sentenze ed estremi: il 28 novembre il divieto era totale; dal 2 dicembre può citare solo le pronunce verificate che riceve, con i loro estremi. |
| 3 | Termini e riti venivano indicati a memoria: ora solo quelli della sezione processuale calcolata. |
| 4 | Comparivano scadenze calcolate dal modello e anni sbagliati: nessun calcolo di date; l'anno è quello della data di riferimento. |
| 5 | Norme solo possibili venivano presentate come applicabili, ed elementi da provare come provati. |
| 6 | Quando la tesi principale è debole, la subordinata va trattata come un'alternativa vera. |
| 7 | Il tipo contrattuale veniva indicato con l'articolo del rimedio invece che con quello che lo definisce. |
| 8 | Nella risoluzione di un contratto eseguito in parte, la restituzione veniva chiesta per intero. |
| 9 | Gli articoli del gruppo «Possibili» venivano usati come linea del parere. |
| 10 | Nei casi con un profilo penale e uno civile i due profili si confondevano. |

## 2. Il materiale che il modello riceve

Il materiale arriva in quest'ordine. Gli esempi sono presi da pareri reali del 3 dicembre (l'auto data in comodato e venduta a un terzo; per le domande, il caso dei due imputati), con i nomi delle parti sostituiti da nomi di fantasia. I testi degli articoli e delle pronunce sono abbreviati dove compare […].

### Il caso

La richiesta dell'utente e il documento caricato, come arrivano.

```
CASO:
RICHIESTA DELL'UTENTE: Prepara una strategia per Paolo.

DOCUMENTO CARICATO:
Paolo presta a Marco, suo conoscente, un'automobile per un periodo di due settimane, affinché quest'ultimo possa utilizzarla durante un temporaneo trasferimento per motivi personali. I due concordano verbalmente che il veicolo dovrà essere restituito entro la data stabilita.
[…]
```

### Le domande del cliente

Le domande del cliente sono quelle della sua richiesta. Quando una domanda è composta di più parti, sotto il caso compare anche una riga «Domande poste», con le parti numerate; nessuno dei pareri del 3 dicembre ne aveva una.

```
RICHIESTA DELL'UTENTE: Sei l'avvocato di Andrea e Bruno, prepara una strategia per la loro difesa. Qual è la modalità processuale migliore viste le problematiche di natura sostanziale di come hanno agito.
```

### La data di riferimento

La data della richiesta: il modello la usa per l'anno, non per calcolare scadenze.

```
DATA DI RIFERIMENTO: 3 dicembre 2026 (la data della richiesta)
```

### I punti da chiarire

Domande che il sistema ha formulato su fatti che il caso non dice (al massimo quattro). Il modello deve riportarle nel parere come punti da verificare.

```
PUNTI DA CHIARIRE CON IL CLIENTE (domande formulate sui fatti che il caso non indica: riportale nel parere come punti da verificare, senza presumerne la risposta):
- Il caso non dice se Marco abbia ricevuto un'autorizzazione scritta o tacita da Paolo per disporre del veicolo: puoi precisarlo?
```

### I testi degli articoli, in tre gruppi

Prima della scrittura il sistema assegna a ogni articolo trovato un grado di pertinenza al caso: 3 (pertinente), 2 (forse pertinente), 1 (marginale: non arriva al modello). Un controllo separato, il «giudizio di applicabilità», legge ciascun articolo accanto ai fatti e dice se li governa. Ogni articolo arriva con il suo testo e una riga «STATO» che dice perché è lì.

**Linee.** Le tesi scelte dal sistema: la principale, le subordinate, la linea civile quando il caso ne ha una; per l'indagato o l'imputato, «tesi dell'accusa, da contrastare» e «linea difensiva». Ogni linea elenca i suoi elementi, ciascuno con il suo esito sui fatti (provato, da provare, contestato).

```
LINEE:

ARTICOLO: 646 c.p. — Appropriazione indebita
STATO: linea verificata (principale)
ELEMENTI:
- per procurare a sé o ad altri un ingiusto profitto: provato
- si appropria il denaro o la cosa mobile altrui di cui abbia: provato
- a qualsiasi titolo: provato
- il possesso: provato
Chiunque, per procurare a sé o ad altri un ingiusto profitto, si appropria il denaro o la cosa mobile altrui di cui abbia, a qualsiasi titolo, il possesso, è punito, a querela della persona offesa, con la reclusione da due a cinque anni e con la multa da euro 1.000 a euro 3.000. […]
```

**Confermati.** Gli articoli di grado 3; quelli di grado 2 confermati per un motivo detto nella riga «STATO» (per esempio: confermato dal giudizio di applicabilità, procedura del rito, vicino a una linea); l'articolo che definisce il tipo di contratto del caso; dal 4 dicembre anche l'articolo dello stesso capo o della stessa sezione che limita una linea o un confermato e lo richiama espressamente, con lo stato «limita art. …» (per esempio l'art. 1156 c.c. accanto all'art. 1153 c.c.).

```
CONFERMATI:

ARTICOLO: 1153 c.c. — Effetti dell'acquisto del possesso.
STATO: grado 2, confermato dal giudizio
Colui al quale sono alienati beni mobili da parte di chi non ne è proprietario, ne acquista la proprietà mediante il possesso, purché sia in buona fede al momento della consegna e sussista un titolo idoneo al trasferimento della proprietà. […]
```

**Possibili.** Articoli di grado 2 senza conferma: il modello può citarli solo legandoli a un fatto del caso, mai come linea.

```
POSSIBILI:

ARTICOLO: 1147 c.c. — Possesso di buona fede.
STATO: grado 2
E' possessore di buona fede chi possiede ignorando di ledere l'altrui diritto. La buona fede non giova se l'ignoranza dipende da colpa grave. La buona fede è presunta e basta che vi sia stata al tempo dell'acquisto. […]
```

### Le pronunce

Sotto un articolo possono comparire le pronunce che il sistema ha verificato sui fatti del caso: un passo del principio e gli estremi. Sono le sole che il modello può citare. Nel materiale la frase del caso a cui la pronuncia si riferisce è indicata con un numero breve; qui è scritta per esteso.

```
PRONUNCE SUI FATTI DEL CASO (principio ed estremi; le sole citabili):
- Cass. civ., Sez. 3, n. 8426/2025: «La presunzione di proprietà del titolo (e, quindi, di titolarità del diritto), riconosciuta al possessore, è ciò che si suole definire legittimazione e costituisce applicazione della generale presunzione di buona fede del possessore.» (riguarda la sesta frase del caso)
```

### I profili processuali calcolati

L'ultima parte del materiale è la sezione processuale che il sistema calcola dai testi degli articoli e dalle sue tabelle. Il modello la legge per termini e riti; la stessa sezione viene poi aggiunta al parere (sezione 4).

```
Profili processuali (calcolati):
**Procedibilità e competenza**

- Appropriazione indebita (art. 646 c.p.): procedibile a querela della persona offesa (co. 1); d'ufficio solo se ricorre la circostanza indicata nel capoverso precedente o taluna delle circostanze indicate nel n. 11 dell'articolo 61: da verificare; querela entro tre mesi (art. 124 c.p.), remissibile (art. 152 c.p.); competenza: tribunale in composizione monocratica (art. 33-ter c.p.p.); pena: reclusione da due a cinque anni (co. 1); prescrizione: 6 anni dal fatto (art. 157 c.p.); con l'interruzione non oltre 7 anni e 6 mesi (art. 161, co. 2, c.p., salvo recidiva).
- Da verificare: il caso non dice la data del fatto. Da essa decorre la prescrizione del reato (art. 157 c.p.).
[…]
```

## 3. Le parti del parere che il modello scrive

In quest'ordine, in prosa, al massimo 1.200 parole:

1. **Qualificazione giuridica dei fatti e posizione dell'assistito**: la qualificazione più probabile sui fatti dati, dalla parte del cliente.
2. **Linea principale e linea subordinata**: la tesi argomentata applicando ai fatti le norme segnate come linea o di grado 3, con la subordinata se esiste (un'alternativa vera quando la principale è debole).
3. **Risposte alle domande**: una per una, su rimedi, contro chi agire, termini, oneri di prova, che cosa conviene fare e che cosa si può ottenere.
4. **Rischi**: le istruzioni dicono soltanto «i rischi», senza precisare quali.

I punti da chiarire con il cliente vanno riportati «come punti da verificare»; le istruzioni non dicono in quale parte.

Quando il caso ha un profilo penale e uno civile, il parere ha due parti, A) penale e B) civile, ciascuna con la sua qualificazione, la sua linea, le sue risposte e i suoi rischi.

## 4. Che cosa fa il sistema dopo la scrittura

Quattro controlli sul testo:

- **Articoli**: una frase che cita un articolo di cui il modello non ha ricevuto il testo (né la sezione processuale lo nomina) viene tolta.
- **Pronunce**: una pronuncia citata che non è tra quelle fornite viene tolta dalla frase; lo stesso per una pronuncia fornita citata in una frase che non ha nulla in comune con il suo principio.
- **Termini e date**: un termine (giorni, mesi, anni) che non si trova nella sezione processuale, nel caso o negli articoli viene segnato «[da verificare]»; una data che non è nel caso, nella sezione o nella data di riferimento viene tolta dalla frase.
- **Fatti**: una frase che chiama «da provare» o «non risulta» un fatto che l'analisi ha trovato provato viene registrata per la revisione; il testo non cambia.

Altri tre controlli, aggiunti tra il 1° e il 3 dicembre: se la sezione calcolata rende un reato procedibile d'ufficio, la frase del parere che lo dice «a querela» viene corretta; una frase che propone un rito alternativo precluso per il reato contestato viene tolta; una pena o una prescrizione diversa da quella che risulta dal testo dell'articolo viene segnata «[da verificare]».

Infine il sistema aggiunge al parere, come sezione 5 «Profili processuali e termini», la sezione processuale calcolata: procedibilità (a querela o d'ufficio) e termine per la querela, competenza, pena e prescrizione, riti alternativi per l'indagato o l'imputato, diritti della persona offesa e, nei casi civili, i passaggi e i termini del rito.

Quindi al modello non serve chiedere scadenze, date, procedibilità, competenza, pena, prescrizione né riti alternativi: li scrive il sistema, e il modello deve solo non contraddirli.

## 5. Tre domande per lei

1. Che cosa cambierebbe nelle istruzioni della sezione 1: una regola da togliere, da riscrivere o da aggiungere?
2. Quale parte del parere (sezione 3) toglierebbe o unirebbe a un'altra?
3. Che cosa direbbe a un praticante, prima di fargli scrivere questo parere, che queste istruzioni non dicono?
