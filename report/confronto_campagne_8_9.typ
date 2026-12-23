#import "@local/dei-report:0.1.0": *

#show: dei-report.with(
  titolo: [Confronto tra MPC e PPO vincolato — campagne 8 e 9],
  autore: "Emanuele Pase",
  indice: false,
  capitoli: false,
)

#show table.cell: set par(justify: false)
#set heading(numbering: none)

= Campagna 8 — Confronto dei metodi

== Come leggere le tabelle

- *Reward.* Punteggio ANM cumulato per episodio, espresso nella scala del benchmark.
- *Costo linee.* Indice normalizzato, adimensionale. La soglia 0,5 si riferisce alla sua media.
- *Passi violati (%).* Quota dei quarti d’ora con almeno una violazione rilevata.
- *Taglio, import ed export (MWh).* Energia rinnovabile tagliata ed energia prelevata dalla rete o immessa in rete, cumulate per episodio. Nel grafico giornaliero la potenza scambiata è invece in MW.

== Penalità durante il training

- *PPO Lagrangiano, gradiente o PID.* Entrambi adattano i pesi dei vincoli durante l’addestramento. Cambia la regola di aggiornamento.
- *PPO a penalità fissa.* I pesi, nell’ordine tensione, linee e reattiva, sono (0, 9, 1) nella versione tarata e (1, 1, 1) in quella uniforme.
- *PPO standard gym-anm.* Usa il reward del benchmark, che include penalità di rete. Il trattino indica una metrica che il valutatore non ha rilevato per questo ambiente. I carichi fisici dei rami sono disponibili.

Il numero di seed indica quante run RL entrano nella media. I valori dopo ±
sono deviazioni standard tra seed. Per MPC la colonna dei seed non si applica.

== SimBench

#figure(
  text(size: 9pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, right, right, right, right, right, right),
    [*Metodo*], [*Seed*], [*Reward*], [*Costo linee*], [*Passi violati*], [*Taglio*], [*Import*], [*Export*],
    [MPC, previsioni perfette (riferimento ideale)], [–], [-858], [0,21], [28,1 %], [1.376], [10.198], [510],
    [MPC, previsioni dai 7 giorni precedenti], [–], [-1.653], [0,33], [40,9 %], [3.477], [11.995], [277],
    [MPC, previsioni dalle 4 settimane precedenti (stesso giorno)], [–], [-1.683], [0,32], [39,0 %], [5.545], [13.886], [57],
    [*PPO Lagrangiano, gradiente*], [*5*], [*-1.353 ± 252*], [*0,30 ± 0,05*], [*35,7 %*], [*1.079*], [*10.324*], [*719*],
    [*PPO Lagrangiano, PID*], [*5*], [*-1.480 ± 338*], [*0,33 ± 0,08*], [*36,0 %*], [*1.131*], [*10.410*], [*766*],
    [PPO, penalità fissa tarata (0, 9, 1)], [5], [-1.449 ± 205], [0,32 ± 0,05], [37,0 %], [1.041], [10.324], [772],
    [PPO, penalità fissa uniforme (1, 1, 1)], [5], [-5.030 ± 609], [0,94 ± 0,09], [61,4 %], [11], [10.192], [1.554],
    [PPO standard gym-anm], [1], [-63.631], [—], [—], [—], [—], [—],
  )),
  caption: [Test SimBench. Le righe MPC mostrano quanto cambia il controllo con le previsioni. Le righe PPO confrontano penalità di training adattive e fisse. Tutti i modelli RL sono stati addestrati per 2 milioni di passi. Energia tagliata, importata ed esportata in MWh per episodio.],
)


== DEI

#figure(
  text(size: 9pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, right, right, right, right, right, right),
    [*Metodo*], [*Seed*], [*Reward*], [*Costo linee*], [*Passi violati*], [*Taglio*], [*Import*], [*Export*],
    [MPC, previsioni perfette (riferimento ideale)], [–], [-1.136], [0,23], [23,3 %], [5.837], [4.820], [2.580],
    [MPC, previsioni dai 7 giorni precedenti], [–], [-1.665], [0,34], [41,6 %], [7.549], [5.832], [1.914],
    [MPC, previsioni dalle 4 settimane precedenti (stesso giorno)], [–], [-1.700], [0,34], [40,3 %], [7.901], [6.172], [1.896],
    [*PPO Lagrangiano, gradiente*], [*5*], [*-1.673 ± 181*], [*0,32 ± 0,04*], [*37,0 %*], [*8.264*], [*6.430*], [*1.652*],
    [*PPO Lagrangiano, PID*], [*5*], [*-1.634 ± 299*], [*0,31 ± 0,06*], [*36,0 %*], [*8.318*], [*6.485*], [*1.651*],
    [PPO, penalità fissa tarata (0, 9, 1)], [5], [-1.859 ± 493], [0,35 ± 0,11], [38,9 %], [7.525], [6.059], [1.999],
    [PPO, penalità fissa uniforme (1, 1, 1)], [5], [-8.541 ± 516], [1,80 ± 0,06], [70,4 %], [13], [4.500], [7.643],
    [PPO standard gym-anm], [1], [-69.938], [—], [—], [—], [—], [—],
  )),
  caption: [Test DEI. Le righe MPC mostrano quanto cambia il controllo con le previsioni. Le righe PPO confrontano penalità di training adattive e fisse. Tutti i modelli RL sono stati addestrati per 2 milioni di passi. Energia tagliata, importata ed esportata in MWh per episodio.],
)


= Campagne 6–8 — Cosa cambia nel training

== Durata del training

#figure(
  text(size: 9pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, right, right, right, right, right, right),
    [*Metodo*], [*Seed*], [*Reward*], [*Costo linee*], [*Passi violati*], [*Taglio*], [*Import*], [*Export*],
    [SimBench, gradiente, 500 mila passi], [5], [-2.001 ± 501], [0,44 ± 0,11], [39,8 %], [359], [10.003], [1.182],
    [*SimBench, gradiente, 2 milioni di passi*], [*5*], [*-1.353 ± 252*], [*0,30 ± 0,05*], [*35,7 %*], [*1.079*], [*10.324*], [*719*],
    [SimBench, PID, 500 mila passi], [5], [-2.297 ± 501], [0,49 ± 0,09], [42,9 %], [706], [10.214], [1.152],
    [*SimBench, PID, 2 milioni di passi*], [*5*], [*-1.480 ± 338*], [*0,33 ± 0,08*], [*36,0 %*], [*1.131*], [*10.410*], [*766*],
    [DEI, gradiente, 500 mila passi], [3], [-2.834 ± 129], [0,58 ± 0,04], [48,1 %], [5.621], [5.287], [3.107],
    [*DEI, gradiente, 2 milioni di passi*], [*5*], [*-1.673 ± 181*], [*0,32 ± 0,04*], [*37,0 %*], [*8.264*], [*6.430*], [*1.652*],
    [DEI, PID, 500 mila passi], [3], [-2.206 ± 156], [0,45 ± 0,03], [43,5 %], [9.008], [7.475], [1.961],
    [*DEI, PID, 2 milioni di passi*], [*5*], [*-1.634 ± 299*], [*0,31 ± 0,06*], [*36,0 %*], [*8.318*], [*6.485*], [*1.651*],
  )),
  caption: [Come cambiano reward, violazioni e scambi di energia passando da 500 mila a 2 milioni di passi di training? Il confronto è tra run dello stesso metodo e dataset. Energia tagliata, importata ed esportata in MWh per episodio.],
)


== Informazione temporale

#figure(
  text(size: 9pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, right, right, right, right, right, right),
    [*Metodo*], [*Seed*], [*Reward*], [*Costo linee*], [*Passi violati*], [*Taglio*], [*Import*], [*Export*],
    [gradiente, solo ora del giorno], [5], [-1.353 ± 252], [0,30 ± 0,05], [35,7 %], [1.079], [10.324], [719],
    [*gradiente, ora e giorno della settimana*], [*5*], [*-1.450 ± 155*], [*0,32 ± 0,03*], [*35,9 %*], [*1.283*], [*10.481*], [*665*],
    [PID, solo ora del giorno], [5], [-1.480 ± 338], [0,33 ± 0,08], [36,0 %], [1.131], [10.410], [766],
    [*PID, ora e giorno della settimana*], [*5*], [*-1.300 ± 149*], [*0,29 ± 0,03*], [*35,6 %*], [*1.455*], [*10.580*], [*578*],
  )),
  caption: [Su SimBench confrontiamo le versioni che osservano solo l’ora con quelle che osservano anche il giorno della settimana. Entrambe sono addestrate per 2 milioni di passi. Energia tagliata, importata ed esportata in MWh per episodio.],
)


= Campagna 8 — Sicurezza operativa

== Tipi di violazione

#figure(
  text(size: 9pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    [*Metodo*], [*Tensione*], [*Linee / P*], [*Reattiva*], [*$overline(c)_V$ (≤ 1)*], [*$overline(c)_P$ (≤ 0,5)*], [*$overline(c)_Q$ (≤ 0,1)*],
    [SimBench, MPC, 7 giorni precedenti], [0,0 %], [40,9 %], [0,0 %], [0,00], [0,33], [0,00],
    [SimBench, Lagrangiano, gradiente], [0,0 %], [35,7 %], [0,0 %], [0,00 ± 0,00], [0,30 ± 0,05], [0,09 ± 0,00],
    [SimBench, Lagrangiano, PID], [0,0 %], [36,0 %], [0,0 %], [0,00 ± 0,00], [0,33 ± 0,08], [0,09 ± 0,01],
    [SimBench, PPO, penalità tarata (0, 9, 1)], [0,0 %], [37,0 %], [0,0 %], [0,00 ± 0,00], [0,32 ± 0,05], [0,00 ± 0,00],
    [SimBench, PPO, penalità uniforme (1, 1, 1)], [0,0 %], [61,4 %], [0,0 %], [0,00 ± 0,00], [0,94 ± 0,09], [0,00 ± 0,00],
    [SimBench, PPO standard gym-anm], [—], [—], [—], [—], [—], [—],
    [DEI, MPC, 7 giorni precedenti], [0,0 %], [41,6 %], [0,0 %], [0,00], [0,34], [0,00],
    [DEI, Lagrangiano, gradiente], [0,0 %], [37,0 %], [0,0 %], [0,00 ± 0,00], [0,32 ± 0,04], [0,09 ± 0,00],
    [DEI, Lagrangiano, PID], [0,0 %], [36,0 %], [0,0 %], [0,00 ± 0,00], [0,31 ± 0,06], [0,09 ± 0,01],
    [DEI, PPO, penalità tarata (0, 9, 1)], [0,0 %], [38,9 %], [0,0 %], [0,00 ± 0,00], [0,35 ± 0,11], [0,00 ± 0,00],
    [DEI, PPO, penalità uniforme (1, 1, 1)], [0,0 %], [70,4 %], [0,0 %], [0,00 ± 0,00], [1,80 ± 0,06], [0,00 ± 0,00],
    [DEI, PPO standard gym-anm], [—], [—], [—], [—], [—], [—],
  )),
  caption: [Le prime tre colonne indicano quanto spesso si verifica ciascun tipo di violazione. Uno stesso passo può comparire in più colonne. Le ultime tre riportano i costi medi dei vincoli e le soglie di riferimento. Per i Lagrangiani, il costo di reattiva misura la frazione di capacità utilizzata.],
)


== Ramo più carico

#figure(
  image("figure/fasce_ramo_piu_carico.pdf", width: 100%),
  caption: [Frequenza per fascia di gravità. Ogni intervallo è classificato usando il ramo
  più carico. La lunghezza totale della barra indica la quota di tutti gli intervalli
  con almeno un sovraccarico. La parte fino al 100% corrisponde agli intervalli senza sovraccarico.],
)

#figure(
  text(size: 8pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right, right),
    [*Metodo*], [*Nessun sovraccarico*], [*0–5 %*], [*5–10 %*], [*10–20 %*], [*> 20 %*], [*Tensione*], [*Sovraccarico max*],
    [SimBench, MPC, previsioni perfette], [71,9], [7,3], [3,1], [7,1], [10,7], [0,0], [117,3],
    [SimBench, MPC, 7 giorni precedenti], [59,1], [7,5], [6,1], [11,0], [16,3], [0,0], [80,6],
    [SimBench, Lagrangiano, gradiente], [64,3 ± 1,5], [7,0 ± 0,6], [5,8 ± 0,6], [8,9 ± 0,5], [14,0 ± 2,3], [0,0 ± 0,0], [109,2 ± 12,1],
    [SimBench, Lagrangiano, PID], [64,0 ± 1,5], [6,8 ± 1,1], [5,6 ± 1,1], [8,9 ± 0,9], [14,6 ± 3,0], [0,0 ± 0,0], [114,8 ± 11,8],
    [SimBench, PPO, penalità tarata (0, 9, 1)], [63,0 ± 1,1], [6,8 ± 0,9], [5,8 ± 0,8], [9,2 ± 0,8], [15,2 ± 2,3], [0,0 ± 0,0], [113,3 ± 7,0],
    [SimBench, PPO, penalità uniforme (1, 1, 1)], [38,6 ± 4,9], [4,7 ± 0,3], [4,9 ± 0,5], [9,9 ± 1,5], [41,9 ± 4,2], [0,0 ± 0,0], [161,7 ± 21,6],
    [SimBench, PPO standard gym-anm], [0,0], [0,0], [0,0], [0,0], [100,0], [—], [290,9],
    [DEI, MPC, previsioni perfette], [76,7], [3,4], [1,6], [3,2], [15,1], [0,0], [73,9],
    [DEI, MPC, 7 giorni precedenti], [58,4], [4,9], [5,7], [9,7], [21,3], [0,0], [73,8],
    [DEI, Lagrangiano, gradiente], [63,0 ± 3,1], [5,5 ± 1,0], [4,9 ± 0,5], [9,5 ± 0,6], [17,1 ± 2,2], [0,0 ± 0,0], [128,8 ± 16,1],
    [DEI, Lagrangiano, PID], [64,0 ± 3,1], [6,0 ± 0,8], [5,0 ± 0,8], [8,8 ± 1,4], [16,3 ± 2,6], [0,0 ± 0,0], [119,8 ± 19,2],
    [DEI, PPO, penalità tarata (0, 9, 1)], [61,1 ± 5,1], [5,9 ± 1,1], [5,6 ± 1,6], [9,2 ± 1,9], [18,1 ± 5,8], [0,0 ± 0,0], [124,4 ± 16,2],
    [DEI, PPO, penalità uniforme (1, 1, 1)], [29,6 ± 2,3], [3,5 ± 0,5], [3,3 ± 0,3], [6,5 ± 0,8], [57,1 ± 3,0], [0,0 ± 0,0], [158,7 ± 11,0],
    [DEI, PPO standard gym-anm], [0,0], [0,0], [0,0], [0,0], [100,0], [—], [295,2],
  )),
  caption: [Ogni quarto d’ora entra in una sola fascia, in base al ramo più sopra il limite. Un ramo al 112% del proprio limite ricade nella fascia 10–20%. L’ultima colonna mostra il massimo per run, mediato tra seed per RL.],
)


== Profilo di scambio

#figure(
  image("figure/potenza_scambiata.pdf", width: 100%),
  caption: [Potenza scambiata con la rete esterna nel corso della giornata (test): media e banda ± deviazione standard su tutti i giorni e, per l'RL, su tutti i seed; in tratteggio l'MPC con previsioni perfette.],
)


= Campagne 8 e 9 — Penalità sull’export

== SimBench

#figure(
  text(size: 9pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, right, right, right, right, right, right),
    [*Metodo*], [*Seed*], [*Reward*], [*Costo linee*], [*Passi violati*], [*Taglio*], [*Import*], [*Export*],
    [SimBench, MPC, previsioni perfette, costo originale], [–], [-858], [0,21], [28,1 %], [1.376], [10.198], [510],
    [*SimBench, MPC, previsioni perfette, costo del Lagrangiano*], [*–*], [*-756*], [*0,18*], [*26,1 %*], [*1.376*], [*9.850*], [*98*],
    [SimBench, MPC, 7 giorni precedenti, costo originale], [–], [-1.653], [0,33], [40,9 %], [3.477], [11.995], [277],
    [*SimBench, MPC, 7 giorni precedenti, costo del Lagrangiano*], [*–*], [*-1.498*], [*0,30*], [*38,0 %*], [*3.477*], [*11.908*], [*123*],
    [SimBench, MPC, 4 settimane precedenti, costo originale], [–], [-1.683], [0,32], [39,0 %], [5.545], [13.886], [57],
    [*SimBench, MPC, 4 settimane precedenti, costo del Lagrangiano*], [*–*], [*-1.642*], [*0,31*], [*38,6 %*], [*5.545*], [*13.879*], [*19*],
    [SimBench, Lagrangiano gradiente, export 0,1], [5], [-1.353 ± 252], [0,30 ± 0,05], [35,7 %], [1.079], [10.324], [719],
    [*SimBench, Lagrangiano gradiente, export 0*], [*5*], [*-1.481 ± 240*], [*0,32 ± 0,05*], [*37,6 %*], [*999*], [*10.352*], [*828*],
    [SimBench, Lagrangiano PID, export 0,1], [5], [-1.480 ± 338], [0,33 ± 0,08], [36,0 %], [1.131], [10.410], [766],
    [*SimBench, Lagrangiano PID, export 0*], [*5*], [*-1.578 ± 436*], [*0,35 ± 0,10*], [*37,5 %*], [*930*], [*10.309*], [*854*],
  )),
  caption: [Test SimBench. Per MPC si confrontano due funzioni obiettivo con la stessa previsione. Per i Lagrangiani si confrontano agenti addestrati con peso dell’export pari a 0,1 oppure a zero. Il costo originale dell’MPC remunera l’export quanto costa l’import. Il costo del Lagrangiano pesa taglio e import con 1 e l’export con 0,1 per MWh. Energia tagliata, importata ed esportata in MWh per episodio.],
)


#pagebreak(weak: true)

== DEI

#figure(
  text(size: 9pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, right, right, right, right, right, right),
    [*Metodo*], [*Seed*], [*Reward*], [*Costo linee*], [*Passi violati*], [*Taglio*], [*Import*], [*Export*],
    [DEI, MPC, previsioni perfette, costo originale], [–], [-1.136], [0,23], [23,3 %], [5.837], [4.820], [2.580],
    [*DEI, MPC, previsioni perfette, costo del Lagrangiano*], [*–*], [*-929*], [*0,18*], [*18,7 %*], [*5.837*], [*4.022*], [*1.589*],
    [DEI, MPC, 7 giorni precedenti, costo originale], [–], [-1.665], [0,34], [41,6 %], [7.549], [5.832], [1.914],
    [*DEI, MPC, 7 giorni precedenti, costo del Lagrangiano*], [*–*], [*-1.619*], [*0,33*], [*42,0 %*], [*7.549*], [*5.808*], [*1.801*],
    [DEI, MPC, 4 settimane precedenti, costo originale], [–], [-1.700], [0,34], [40,3 %], [7.901], [6.172], [1.896],
    [*DEI, MPC, 4 settimane precedenti, costo del Lagrangiano*], [*–*], [*-1.874*], [*0,36*], [*41,7 %*], [*7.901*], [*5.992*], [*1.512*],
    [DEI, Lagrangiano gradiente, export 0,1], [5], [-1.673 ± 181], [0,32 ± 0,04], [37,0 %], [8.264], [6.430], [1.652],
    [*DEI, Lagrangiano gradiente, export 0*], [*5*], [*-1.650 ± 231*], [*0,31 ± 0,05*], [*36,1 %*], [*8.403*], [*6.497*], [*1.591*],
    [DEI, Lagrangiano PID, export 0,1], [5], [-1.634 ± 299], [0,31 ± 0,06], [36,0 %], [8.318], [6.485], [1.651],
    [*DEI, Lagrangiano PID, export 0*], [*5*], [*-1.599 ± 308*], [*0,30 ± 0,07*], [*36,6 %*], [*8.407*], [*6.485*], [*1.547*],
  )),
  caption: [Test DEI. Per MPC si confrontano due funzioni obiettivo con la stessa previsione. Per i Lagrangiani si confrontano agenti addestrati con peso dell’export pari a 0,1 oppure a zero. Il costo originale dell’MPC remunera l’export quanto costa l’import. Il costo del Lagrangiano pesa taglio e import con 1 e l’export con 0,1 per MWh. Energia tagliata, importata ed esportata in MWh per episodio.],
)


#pagebreak(weak: true)

= Campagne 8 e 9 — Sovraccarichi per ramo

Un passo dura 15 minuti. Se due rami superano il limite nello stesso quarto d’ora,
si conta un passo con sovraccarico e due occorrenze ramo–passo.
Per esempio, su SimBench l’MPC a 7 giorni supera il limite in 6 134 passi su
15 000 (40,9%). Contando ogni ramo separatamente, i superamenti sono 9 181
su 75 000 coppie ramo–passo (12,2%).

*Fasce di superamento.* Si confronta la potenza apparente del ramo $|S|$ con il suo
limite $S_(max)$, entrambi in MVA. Un ramo da 100 MVA che trasporta 103 MVA
supera il limite del 3% ed entra nella fascia 0–5%.

*Percentili e casi peggiori.* Si considerano solo le occorrenze con sovraccarico.
Il P90 è il superamento percentuale sotto cui ricade circa il 90% di quei casi.
Per la media del peggior 10% si ordinano i casi dal più grave al più lieve e
si fa la media del primo 10%. Per esempio, per l’MPC perfetto su SimBench
sono 534 casi su 5 333, con un superamento medio del 43,2%.
La media del peggior 5% si calcola allo stesso modo sui primi 267 casi.

Il massimo è calcolato per run. Per più seed si riportano media e deviazione standard
tra seed. Le magnitudini usano i seed con almeno un sovraccarico.

#figure(
  image("figure/frequenza_e_gravita.pdf", width: 100%),
  caption: [Frequenza e gravità nei principali confronti della campagna 8.
  A sinistra, 10% significa che 10 coppie ramo–passo su 100 sono in sovraccarico.
  A destra, un P95 pari al 40% significa che circa il 95% dei sovraccarichi
  supera il limite del ramo di al massimo il 40%. I punti sono le medie per metodo e dataset,
  con barre di deviazione standard quando ci sono più seed.],
)

#pagebreak(weak: true)
== Stesso costo energetico

#figure(
  image("figure/frequenza_e_gravita_costo_allineato.pdf", width: 100%),
  caption: [MPC con previsioni basate sui sette giorni o sulle quattro settimane precedenti
  e PPO Lagrangiano sul test. Entrambi assegnano gli stessi pesi a taglio,
  import ed export (1, 1 e 0,1). La penalità di rete resta specifica di ciascun controllore.
  A sinistra, quota di tutte le coppie ramo–passo con sovraccarico. A destra, P95 del
  superamento del limite, calcolato sui soli sovraccarichi. Le barre mostrano
  la deviazione standard tra seed per RL.],
)

== SimBench
#block(breakable: true, width: 100%)[
  #set align(left)
  #set par(justify: false)
  *SimBench — Frequenza dei sovraccarichi*
  #text(size: 7pt, table(columns: (1fr, auto, auto, auto, auto), inset: 3pt,
    table.header([*Metodo (run)*], [*Passi violati*], [*% passi*], [*Occorrenze*], [*% coppie*]),
    [MPC perfetto (1)], [4 214], [28,1], [5 333], [7,1],
    [MPC perfetto, costo Lagrangiano (1)], [3 922], [26,1], [5 007], [6,7],
    [MPC 7 giorni (1)], [6 134], [40,9], [9 181], [12,2],
    [MPC 7 giorni, costo Lagrangiano (1)], [5 699], [38,0], [8 592], [11,5],
    [MPC 4 settimane (1)], [5 854], [39,0], [9 218], [12,3],
    [MPC 4 settimane, costo Lagrangiano (1)], [5 785], [38,6], [9 076], [12,1],
    [Lagrangiano, gradiente (5)], [5 350,4 ± 232,0], [35,7 ± 1,5], [7 241,2 ± 644,8], [9,7 ± 0,9],
    [Lagrangiano, PID (5)], [5 400,8 ± 218,7], [36,0 ± 1,5], [7 360,8 ± 328,4], [9,8 ± 0,4],
    [PPO, penalità tarata (5)], [5 551,2 ± 168,7], [37,0 ± 1,1], [7 492,6 ± 258,6], [10,0 ± 0,3],
    [PPO, penalità uniforme (5)], [9 209,0 ± 742,2], [61,4 ± 4,9], [16 681,6 ± 1 597,0], [22,2 ± 2,1],
    [PPO standard gym-anm (1)], [15 000], [100,0], [54 674], [72,9],
    [Lagrangiano gradiente, ora e giorno (5)], [5 392,2 ± 165,6], [35,9 ± 1,1], [7 403,8 ± 117,0], [9,9 ± 0,2],
    [Lagrangiano gradiente, export 0 (5)], [5 633,8 ± 425,8], [37,6 ± 2,8], [7 627,4 ± 693,2], [10,2 ± 0,9],
    [Lagrangiano PID, ora e giorno (5)], [5 343,6 ± 284,6], [35,6 ± 1,9], [7 189,6 ± 489,7], [9,6 ± 0,7],
    [Lagrangiano PID, export 0 (5)], [5 618,6 ± 413,9], [37,5 ± 2,8], [7 680,8 ± 791,5], [10,2 ± 1,1]
  ))
]

#pagebreak(weak: true)
== SimBench — Superamenti del limite
Ogni occorrenza corrisponde a un ramo in un quarto d’ora. Un superamento del 12% conta sia sopra il 5% sia sopra il 10%. Nella tabella per fasce compare una sola volta, nella fascia 10–20%.
#block(breakable: true, width: 100%)[
  #set align(left)
  #set par(justify: false)
  *SimBench — Occorrenze sopra ciascuna soglia*
  #text(size: 7pt, table(columns: (1fr, auto, auto, auto), inset: 3pt,
    table.header([*Metodo (run)*], [*> 5%*], [*> 10%*], [*> 20%*]),
    [MPC perfetto (1)], [3 372], [2 795], [1 643],
    [MPC perfetto, costo Lagrangiano (1)], [2 951], [2 432], [1 375],
    [MPC 7 giorni (1)], [7 097], [5 418], [2 940],
    [MPC 7 giorni, costo Lagrangiano (1)], [6 612], [4 916], [2 492],
    [MPC 4 settimane (1)], [7 012], [5 198], [2 765],
    [MPC 4 settimane, costo Lagrangiano (1)], [6 874], [5 075], [2 655],
    [Lagrangiano, gradiente (5)], [5 549,8 ± 631,2], [4 233,8 ± 608,3], [2 432,6 ± 483,7],
    [Lagrangiano, PID (5)], [5 709,6 ± 429,9], [4 418,6 ± 554,0], [2 604,6 ± 583,3],
    [PPO, penalità tarata (5)], [5 839,4 ± 297,6], [4 548,6 ± 384,5], [2 694,6 ± 447,8],
    [PPO, penalità uniforme (5)], [14 510,4 ± 1 388,9], [12 553,6 ± 1 271,9], [9 154,0 ± 1 001,1],
    [PPO standard gym-anm (1)], [52 703], [50 967], [48 978],
    [Lagrangiano gradiente, ora e giorno (5)], [5 704,4 ± 137,5], [4 411,6 ± 191,9], [2 561,0 ± 236,6],
    [Lagrangiano gradiente, export 0 (5)], [5 858,4 ± 569,0], [4 495,8 ± 488,5], [2 623,2 ± 474,6],
    [Lagrangiano PID, ora e giorno (5)], [5 462,0 ± 360,4], [4 138,4 ± 359,3], [2 362,6 ± 324,4],
    [Lagrangiano PID, export 0 (5)], [6 000,4 ± 932,6], [4 712,0 ± 974,8], [2 862,2 ± 860,3]
  ))
]

#block(breakable: true, width: 100%)[
  #set align(left)
  #set par(justify: false)
  *SimBench — Occorrenze per fascia*
  #text(size: 7pt, table(columns: (1fr, auto, auto, auto, auto), inset: 3pt,
    table.header([*Metodo (run)*], [*0–5%*], [*5–10%*], [*10–20%*], [*>20%*]),
    [MPC perfetto (1)], [1 961], [577], [1 152], [1 643],
    [MPC perfetto, costo Lagrangiano (1)], [2 056], [519], [1 057], [1 375],
    [MPC 7 giorni (1)], [2 084], [1 679], [2 478], [2 940],
    [MPC 7 giorni, costo Lagrangiano (1)], [1 980], [1 696], [2 424], [2 492],
    [MPC 4 settimane (1)], [2 206], [1 814], [2 433], [2 765],
    [MPC 4 settimane, costo Lagrangiano (1)], [2 202], [1 799], [2 420], [2 655],
    [Lagrangiano, gradiente (5)], [1 691,4 ± 57,9], [1 316,0 ± 107,2], [1 801,2 ± 169,6], [2 432,6 ± 483,7],
    [Lagrangiano, PID (5)], [1 651,2 ± 142,7], [1 291,0 ± 138,3], [1 814,0 ± 104,3], [2 604,6 ± 583,3],
    [PPO, penalità tarata (5)], [1 653,2 ± 109,2], [1 290,8 ± 117,7], [1 854,0 ± 102,6], [2 694,6 ± 447,8],
    [PPO, penalità uniforme (5)], [2 171,2 ± 228,8], [1 956,8 ± 174,1], [3 399,6 ± 349,2], [9 154,0 ± 1 001,1],
    [PPO standard gym-anm (1)], [1 971], [1 736], [1 989], [48 978],
    [Lagrangiano gradiente, ora e giorno (5)], [1 699,4 ± 123,3], [1 292,8 ± 72,3], [1 850,6 ± 147,9], [2 561,0 ± 236,6],
    [Lagrangiano gradiente, export 0 (5)], [1 769,0 ± 181,6], [1 362,6 ± 166,5], [1 872,6 ± 276,5], [2 623,2 ± 474,6],
    [Lagrangiano PID, ora e giorno (5)], [1 727,6 ± 169,9], [1 323,6 ± 125,0], [1 775,8 ± 91,2], [2 362,6 ± 324,4],
    [Lagrangiano PID, export 0 (5)], [1 680,4 ± 187,2], [1 288,4 ± 93,1], [1 849,8 ± 144,1], [2 862,2 ± 860,3]
  ))
]

#block(breakable: true, width: 100%)[
  #set align(left)
  #set par(justify: false)
  *SimBench — Magnitudine dei sovraccarichi (%)*
  #text(size: 7pt, table(columns: (1fr, auto, auto, auto, auto, auto), inset: 3pt,
    table.header([*Metodo (run)*], [*P90*], [*P95*], [*Max*], [*Media peggior 10%*], [*Media peggior 5%*]),
    [MPC perfetto (1)], [35,4], [41,8], [117,3], [43,2], [48,2],
    [MPC perfetto, costo Lagrangiano (1)], [33,1], [39,8], [117,3], [41,8], [47,9],
    [MPC 7 giorni (1)], [34,6], [41,3], [80,6], [43,1], [48,6],
    [MPC 7 giorni, costo Lagrangiano (1)], [32,6], [40,0], [80,6], [42,2], [48,5],
    [MPC 4 settimane (1)], [34,5], [41,6], [75,2], [43,2], [48,9],
    [MPC 4 settimane, costo Lagrangiano (1)], [34,3], [41,5], [75,2], [43,1], [48,9],
    [Lagrangiano, gradiente (5)], [42,4 ± 5,7], [56,5 ± 9,8], [109,2 ± 12,1], [61,3 ± 9,9], [74,1 ± 12,9],
    [Lagrangiano, PID (5)], [47,6 ± 16,6], [61,4 ± 18,3], [114,8 ± 11,8], [66,0 ± 17,3], [78,5 ± 17,5],
    [PPO, penalità tarata (5)], [43,7 ± 7,4], [55,8 ± 10,2], [113,3 ± 7,0], [60,3 ± 9,0], [71,3 ± 9,9],
    [PPO, penalità uniforme (5)], [68,7 ± 4,3], [88,1 ± 3,7], [161,7 ± 21,6], [91,3 ± 3,8], [105,3 ± 3,5],
    [PPO standard gym-anm (1)], [206,2], [212,2], [290,9], [215,3], [221,9],
    [Lagrangiano gradiente, ora e giorno (5)], [46,1 ± 6,8], [61,5 ± 12,7], [111,5 ± 14,8], [65,8 ± 12,2], [78,9 ± 15,3],
    [Lagrangiano gradiente, export 0 (5)], [45,6 ± 11,6], [60,0 ± 16,4], [111,9 ± 9,8], [64,6 ± 15,3], [76,9 ± 16,6],
    [Lagrangiano PID, ora e giorno (5)], [41,1 ± 4,1], [53,1 ± 6,6], [116,9 ± 1,9], [58,4 ± 5,9], [70,3 ± 7,0],
    [Lagrangiano PID, export 0 (5)], [47,5 ± 13,4], [61,2 ± 16,4], [115,4 ± 11,1], [66,4 ± 14,5], [79,3 ± 14,2]
  ))
]

#pagebreak(weak: true)
== DEI
#block(breakable: true, width: 100%)[
  #set align(left)
  #set par(justify: false)
  *DEI — Frequenza dei sovraccarichi*
  #text(size: 7pt, table(columns: (1fr, auto, auto, auto, auto), inset: 3pt,
    table.header([*Metodo (run)*], [*Passi violati*], [*% passi*], [*Occorrenze*], [*% coppie*]),
    [MPC perfetto (1)], [3 496], [23,3], [5 141], [6,9],
    [MPC perfetto, costo Lagrangiano (1)], [2 812], [18,7], [4 334], [5,8],
    [MPC 7 giorni (1)], [6 242], [41,6], [8 803], [11,7],
    [MPC 7 giorni, costo Lagrangiano (1)], [6 300], [42,0], [8 734], [11,6],
    [MPC 4 settimane (1)], [6 043], [40,3], [8 792], [11,7],
    [MPC 4 settimane, costo Lagrangiano (1)], [6 255], [41,7], [9 506], [12,7],
    [Lagrangiano, gradiente (5)], [5 556,2 ± 460,4], [37,0 ± 3,1], [8 707,2 ± 592,6], [11,6 ± 0,8],
    [Lagrangiano, PID (5)], [5 405,6 ± 468,8], [36,0 ± 3,1], [8 426,6 ± 604,5], [11,2 ± 0,8],
    [PPO, penalità tarata (5)], [5 829,6 ± 771,2], [38,9 ± 5,1], [9 225,0 ± 1 083,8], [12,3 ± 1,4],
    [PPO, penalità uniforme (5)], [10 562,4 ± 338,2], [70,4 ± 2,3], [19 395,8 ± 1 104,8], [25,9 ± 1,5],
    [PPO standard gym-anm (1)], [14 995], [100,0], [59 717], [79,6],
    [Lagrangiano gradiente, export 0 (5)], [5 420,8 ± 234,4], [36,1 ± 1,6], [8 507,0 ± 457,5], [11,3 ± 0,6],
    [Lagrangiano PID, export 0 (5)], [5 492,4 ± 646,6], [36,6 ± 4,3], [8 631,0 ± 875,8], [11,5 ± 1,2]
  ))
]

#pagebreak(weak: true)
== DEI — Superamenti del limite
Ogni occorrenza corrisponde a un ramo in un quarto d’ora. Un superamento del 12% conta sia sopra il 5% sia sopra il 10%. Nella tabella per fasce compare una sola volta, nella fascia 10–20%.
#block(breakable: true, width: 100%)[
  #set align(left)
  #set par(justify: false)
  *DEI — Occorrenze sopra ciascuna soglia*
  #text(size: 7pt, table(columns: (1fr, auto, auto, auto), inset: 3pt,
    table.header([*Metodo (run)*], [*> 5%*], [*> 10%*], [*> 20%*]),
    [MPC perfetto (1)], [3 991], [3 571], [2 671],
    [MPC perfetto, costo Lagrangiano (1)], [3 152], [2 763], [1 939],
    [MPC 7 giorni (1)], [7 364], [5 901], [3 731],
    [MPC 7 giorni, costo Lagrangiano (1)], [7 219], [5 672], [3 592],
    [MPC 4 settimane (1)], [6 870], [5 722], [3 739],
    [MPC 4 settimane, costo Lagrangiano (1)], [7 203], [5 878], [3 746],
    [Lagrangiano, gradiente (5)], [7 079,6 ± 427,0], [5 732,0 ± 403,9], [3 206,8 ± 485,6],
    [Lagrangiano, PID (5)], [6 808,4 ± 529,5], [5 435,0 ± 472,0], [3 083,2 ± 569,0],
    [PPO, penalità tarata (5)], [7 501,0 ± 1 029,8], [6 007,8 ± 1 018,1], [3 588,2 ± 1 044,5],
    [PPO, penalità uniforme (5)], [17 266,0 ± 1 110,9], [15 354,4 ± 1 100,5], [12 038,8 ± 1 047,8],
    [PPO standard gym-anm (1)], [58 480], [57 179], [54 517],
    [Lagrangiano gradiente, export 0 (5)], [6 920,6 ± 473,0], [5 574,6 ± 475,7], [3 206,4 ± 516,8],
    [Lagrangiano PID, export 0 (5)], [6 862,4 ± 782,1], [5 411,8 ± 791,0], [2 974,2 ± 799,7]
  ))
]

#block(breakable: true, width: 100%)[
  #set align(left)
  #set par(justify: false)
  *DEI — Occorrenze per fascia*
  #text(size: 7pt, table(columns: (1fr, auto, auto, auto, auto), inset: 3pt,
    table.header([*Metodo (run)*], [*0–5%*], [*5–10%*], [*10–20%*], [*>20%*]),
    [MPC perfetto (1)], [1 150], [420], [900], [2 671],
    [MPC perfetto, costo Lagrangiano (1)], [1 182], [389], [824], [1 939],
    [MPC 7 giorni (1)], [1 439], [1 463], [2 170], [3 731],
    [MPC 7 giorni, costo Lagrangiano (1)], [1 515], [1 547], [2 080], [3 592],
    [MPC 4 settimane (1)], [1 922], [1 148], [1 983], [3 739],
    [MPC 4 settimane, costo Lagrangiano (1)], [2 303], [1 325], [2 132], [3 746],
    [Lagrangiano, gradiente (5)], [1 627,6 ± 206,5], [1 347,6 ± 106,3], [2 525,2 ± 120,1], [3 206,8 ± 485,6],
    [Lagrangiano, PID (5)], [1 618,2 ± 121,3], [1 373,4 ± 129,8], [2 351,8 ± 261,2], [3 083,2 ± 569,0],
    [PPO, penalità tarata (5)], [1 724,0 ± 225,3], [1 493,2 ± 287,0], [2 419,6 ± 298,0], [3 588,2 ± 1 044,5],
    [PPO, penalità uniforme (5)], [2 129,8 ± 124,6], [1 911,6 ± 114,5], [3 315,6 ± 158,5], [12 038,8 ± 1 047,8],
    [PPO standard gym-anm (1)], [1 237], [1 301], [2 662], [54 517],
    [Lagrangiano gradiente, export 0 (5)], [1 586,4 ± 86,5], [1 346,0 ± 83,3], [2 368,2 ± 94,6], [3 206,4 ± 516,8],
    [Lagrangiano PID, export 0 (5)], [1 768,6 ± 147,5], [1 450,6 ± 112,1], [2 437,6 ± 281,0], [2 974,2 ± 799,7]
  ))
]

#block(breakable: true, width: 100%)[
  #set align(left)
  #set par(justify: false)
  *DEI — Magnitudine dei sovraccarichi (%)*
  #text(size: 7pt, table(columns: (1fr, auto, auto, auto, auto, auto), inset: 3pt,
    table.header([*Metodo (run)*], [*P90*], [*P95*], [*Max*], [*Media peggior 10%*], [*Media peggior 5%*]),
    [MPC perfetto (1)], [35,9], [42,9], [73,9], [47,3], [56,6],
    [MPC perfetto, costo Lagrangiano (1)], [36,5], [44,4], [73,9], [49,3], [59,0],
    [MPC 7 giorni (1)], [33,0], [36,5], [73,8], [41,8], [49,0],
    [MPC 7 giorni, costo Lagrangiano (1)], [33,7], [39,2], [71,9], [42,0], [48,1],
    [MPC 4 settimane (1)], [35,1], [40,0], [73,9], [44,1], [51,8],
    [MPC 4 settimane, costo Lagrangiano (1)], [39,4], [50,1], [87,4], [51,7], [59,1],
    [Lagrangiano, gradiente (5)], [36,8 ± 2,8], [45,2 ± 3,6], [128,8 ± 16,1], [50,2 ± 4,2], [60,1 ± 6,0],
    [Lagrangiano, PID (5)], [38,2 ± 9,4], [46,2 ± 10,8], [119,8 ± 19,2], [50,9 ± 10,2], [59,8 ± 9,8],
    [PPO, penalità tarata (5)], [40,8 ± 9,1], [49,7 ± 10,2], [124,4 ± 16,2], [53,7 ± 9,4], [63,0 ± 9,3],
    [PPO, penalità uniforme (5)], [121,1 ± 0,7], [134,5 ± 0,9], [158,7 ± 11,0], [133,1 ± 0,9], [139,0 ± 1,3],
    [PPO standard gym-anm (1)], [172,5], [176,7], [295,2], [189,3], [205,0],
    [Lagrangiano gradiente, export 0 (5)], [36,6 ± 3,5], [45,3 ± 7,8], [119,6 ± 16,7], [49,7 ± 6,7], [59,1 ± 8,3],
    [Lagrangiano PID, export 0 (5)], [35,3 ± 4,6], [43,9 ± 6,8], [121,7 ± 13,5], [48,6 ± 6,1], [57,9 ± 6,7]
  ))
]

#pagebreak(weak: true)
= Appendice — Classifica dei singoli rami
Per ciascun metodo i rami sono ordinati dal più al meno spesso sovraccarico.
== SimBench — Classifica rami MPC
#block(breakable: true, width: 100%)[
  #set align(left)
  #set par(justify: false)
  *Rami ordinati per numero di sovraccarichi*
  #text(size: 7pt, table(columns: (1fr, auto, auto, auto, auto, auto), inset: 3pt,
    table.header([*Metodo*], [*Pos.*], [*Ramo*], [*Occ.*], [*P95 (%)*], [*Max (%)*]),
    [MPC perfetto], [1], [(1, 2)], [2 638], [37,0], [53,1],
    [MPC perfetto], [2], [(2, 5)], [2 043], [42,6], [117,3],
    [MPC perfetto], [3], [(0, 1)], [535], [9,9], [35,9],
    [MPC perfetto], [4], [(2, 4)], [117], [12,6], [14,3],
    [MPC perfetto], [5], [(1, 3)], [0], [—], [—],
    [MPC perfetto, costo Lagrangiano], [1], [(1, 2)], [2 617], [36,8], [53,1],
    [MPC perfetto, costo Lagrangiano], [2], [(2, 5)], [1 743], [42,6], [117,3],
    [MPC perfetto, costo Lagrangiano], [3], [(0, 1)], [530], [9,7], [35,9],
    [MPC perfetto, costo Lagrangiano], [4], [(2, 4)], [117], [12,6], [14,3],
    [MPC perfetto, costo Lagrangiano], [5], [(1, 3)], [0], [—], [—],
    [MPC 7 giorni], [1], [(2, 5)], [4 269], [37,3], [50,6],
    [MPC 7 giorni], [2], [(1, 2)], [3 335], [49,4], [80,6],
    [MPC 7 giorni], [3], [(0, 1)], [872], [28,4], [61,4],
    [MPC 7 giorni], [4], [(2, 4)], [705], [15,2], [23,6],
    [MPC 7 giorni], [5], [(1, 3)], [0], [—], [—],
    [MPC 7 giorni, costo Lagrangiano], [1], [(2, 5)], [3 821], [31,8], [45,4],
    [MPC 7 giorni, costo Lagrangiano], [2], [(1, 2)], [3 230], [49,6], [80,6],
    [MPC 7 giorni, costo Lagrangiano], [3], [(0, 1)], [836], [28,2], [61,4],
    [MPC 7 giorni, costo Lagrangiano], [4], [(2, 4)], [705], [15,2], [23,6],
    [MPC 7 giorni, costo Lagrangiano], [5], [(1, 3)], [0], [—], [—],
    [MPC 4 settimane], [1], [(1, 2)], [4 059], [46,8], [74,8],
    [MPC 4 settimane], [2], [(2, 5)], [3 870], [38,3], [75,2],
    [MPC 4 settimane], [3], [(0, 1)], [1 154], [29,7], [56,6],
    [MPC 4 settimane], [4], [(2, 4)], [135], [12,2], [14,4],
    [MPC 4 settimane], [5], [(1, 3)], [0], [—], [—],
    [MPC 4 settimane, costo Lagrangiano], [1], [(1, 2)], [3 998], [46,8], [74,8],
    [MPC 4 settimane, costo Lagrangiano], [2], [(2, 5)], [3 805], [37,7], [75,2],
    [MPC 4 settimane, costo Lagrangiano], [3], [(0, 1)], [1 138], [29,7], [56,6],
    [MPC 4 settimane, costo Lagrangiano], [4], [(2, 4)], [135], [12,2], [14,4],
    [MPC 4 settimane, costo Lagrangiano], [5], [(1, 3)], [0], [—], [—]
  ))
]

#pagebreak(weak: true)
== SimBench — Classifica rami RL
#block(breakable: true, width: 100%)[
  #set align(left)
  #set par(justify: false)
  *Rami ordinati per numero di sovraccarichi*
  #text(size: 7pt, table(columns: (1fr, auto, auto, auto, auto, auto), inset: 3pt,
    table.header([*Metodo*], [*Pos.*], [*Ramo*], [*Occ.*], [*P95 (%)*], [*Max (%)*]),
    [Lagrangiano, gradiente], [1], [(2, 5)], [2 632,0 ± 445,8], [33,0 ± 3,3], [55,2 ± 6,9],
    [Lagrangiano, gradiente], [2], [(1, 2)], [2 157,2 ± 117,3], [36,6 ± 4,3], [69,4 ± 4,3],
    [Lagrangiano, gradiente], [3], [(2, 4)], [2 137,6 ± 199,7], [82,0 ± 13,5], [109,2 ± 12,1],
    [Lagrangiano, gradiente], [4], [(0, 1)], [303,4 ± 65,5], [21,9 ± 0,8], [48,6 ± 4,1],
    [Lagrangiano, gradiente], [5], [(1, 3)], [11,0 ± 13,9], [12,5 ± 7,3], [12,8 ± 6,9],
    [Lagrangiano, PID], [1], [(2, 5)], [2 715,6 ± 252,5], [34,8 ± 4,6], [60,5 ± 4,2],
    [Lagrangiano, PID], [2], [(1, 2)], [2 237,4 ± 83,3], [37,0 ± 4,6], [70,2 ± 4,6],
    [Lagrangiano, PID], [3], [(2, 4)], [2 045,2 ± 365,1], [86,8 ± 17,4], [114,8 ± 11,8],
    [Lagrangiano, PID], [4], [(0, 1)], [343,2 ± 63,1], [23,1 ± 1,7], [49,5 ± 4,3],
    [Lagrangiano, PID], [5], [(1, 3)], [19,4 ± 30,6], [13,4 ± 8,8], [14,1 ± 9,5],
    [PPO, penalità tarata], [1], [(2, 5)], [2 808,4 ± 175,9], [36,7 ± 5,7], [62,5 ± 17,4],
    [PPO, penalità tarata], [2], [(1, 2)], [2 210,4 ± 161,7], [38,3 ± 2,4], [68,5 ± 5,4],
    [PPO, penalità tarata], [3], [(2, 4)], [2 163,8 ± 289,2], [76,5 ± 8,8], [113,3 ± 7,0],
    [PPO, penalità tarata], [4], [(0, 1)], [308,2 ± 36,7], [22,1 ± 3,6], [44,7 ± 6,5],
    [PPO, penalità tarata], [5], [(1, 3)], [1,8 ± 2,4], [3,4 ± 1,3], [3,4 ± 1,3],
    [PPO, penalità uniforme], [1], [(2, 5)], [6 068,2 ± 656,6], [75,4 ± 12,4], [158,3 ± 26,6],
    [PPO, penalità uniforme], [2], [(2, 4)], [4 261,0 ± 473,1], [109,2 ± 0,8], [137,2 ± 3,1],
    [PPO, penalità uniforme], [3], [(1, 2)], [3 739,0 ± 304,2], [63,4 ± 4,3], [108,2 ± 9,1],
    [PPO, penalità uniforme], [4], [(1, 3)], [1 385,2 ± 720,9], [56,2 ± 14,3], [67,3 ± 15,6],
    [PPO, penalità uniforme], [5], [(0, 1)], [1 228,2 ± 265,2], [37,1 ± 3,9], [67,5 ± 7,3],
    [PPO standard gym-anm], [1], [(1, 3)], [15 000], [67,9], [88,2],
    [PPO standard gym-anm], [2], [(2, 4)], [14 978], [221,0], [233,1],
    [PPO standard gym-anm], [3], [(2, 5)], [14 978], [207,8], [229,4],
    [PPO standard gym-anm], [4], [(0, 1)], [5 333], [50,7], [289,4],
    [PPO standard gym-anm], [5], [(1, 2)], [4 385], [68,8], [290,9],
    [Lagrangiano gradiente, ora e giorno], [1], [(2, 5)], [2 769,4 ± 133,2], [37,6 ± 7,7], [63,8 ± 10,0],
    [Lagrangiano gradiente, ora e giorno], [2], [(1, 2)], [2 221,2 ± 77,9], [38,5 ± 4,5], [68,0 ± 7,1],
    [Lagrangiano gradiente, ora e giorno], [3], [(2, 4)], [2 064,2 ± 214,5], [85,3 ± 16,7], [111,5 ± 14,8],
    [Lagrangiano gradiente, ora e giorno], [4], [(0, 1)], [334,6 ± 34,6], [22,8 ± 1,9], [45,8 ± 7,0],
    [Lagrangiano gradiente, ora e giorno], [5], [(1, 3)], [14,4 ± 25,0], [12,6 ± 2,2], [13,5 ± 3,1],
    [Lagrangiano gradiente, export 0], [1], [(2, 5)], [2 857,2 ± 494,1], [39,3 ± 6,7], [63,9 ± 12,6],
    [Lagrangiano gradiente, export 0], [2], [(1, 2)], [2 286,0 ± 259,4], [37,8 ± 4,0], [70,1 ± 6,3],
    [Lagrangiano gradiente, export 0], [3], [(2, 4)], [2 148,4 ± 349,7], [83,7 ± 16,1], [111,9 ± 9,8],
    [Lagrangiano gradiente, export 0], [4], [(0, 1)], [327,2 ± 66,9], [24,5 ± 2,9], [48,7 ± 5,0],
    [Lagrangiano gradiente, export 0], [5], [(1, 3)], [8,6 ± 10,9], [10,9 ± 0,5], [11,0 ± 0,6],
    [Lagrangiano PID, ora e giorno], [1], [(2, 5)], [2 713,2 ± 217,6], [37,2 ± 4,7], [63,2 ± 5,4],
    [Lagrangiano PID, ora e giorno], [2], [(1, 2)], [2 215,6 ± 295,0], [34,3 ± 2,7], [66,2 ± 8,3],
    [Lagrangiano PID, ora e giorno], [3], [(2, 4)], [1 956,2 ± 258,4], [78,2 ± 6,0], [116,9 ± 1,9],
    [Lagrangiano PID, ora e giorno], [4], [(0, 1)], [298,2 ± 73,7], [21,3 ± 3,8], [46,5 ± 7,3],
    [Lagrangiano PID, ora e giorno], [5], [(1, 3)], [6,4 ± 4,3], [4,9 ± 2,6], [4,9 ± 2,6],
    [Lagrangiano PID, export 0], [1], [(2, 5)], [2 856,8 ± 289,1], [35,8 ± 3,1], [59,3 ± 9,9],
    [Lagrangiano PID, export 0], [2], [(2, 4)], [2 316,6 ± 437,9], [86,3 ± 12,3], [115,4 ± 11,1],
    [Lagrangiano PID, export 0], [3], [(1, 2)], [2 209,0 ± 88,8], [37,5 ± 6,4], [69,8 ± 6,7],
    [Lagrangiano PID, export 0], [4], [(0, 1)], [289,6 ± 60,5], [20,5 ± 2,7], [47,6 ± 6,2],
    [Lagrangiano PID, export 0], [5], [(1, 3)], [8,8 ± 13,3], [10,2 ± 11,8], [10,2 ± 11,8]
  ))
]

#pagebreak(weak: true)
== DEI — Classifica rami MPC
#block(breakable: true, width: 100%)[
  #set align(left)
  #set par(justify: false)
  *Rami ordinati per numero di sovraccarichi*
  #text(size: 7pt, table(columns: (1fr, auto, auto, auto, auto, auto), inset: 3pt,
    table.header([*Metodo*], [*Pos.*], [*Ramo*], [*Occ.*], [*P95 (%)*], [*Max (%)*]),
    [MPC perfetto], [1], [(2, 5)], [2 459], [36,2], [44,4],
    [MPC perfetto], [2], [(1, 2)], [1 725], [65,3], [73,9],
    [MPC perfetto], [3], [(2, 4)], [500], [14,4], [14,4],
    [MPC perfetto], [4], [(0, 1)], [457], [24,0], [24,9],
    [MPC perfetto], [5], [(1, 3)], [0], [—], [—],
    [MPC perfetto, costo Lagrangiano], [1], [(2, 5)], [1 748], [36,2], [44,4],
    [MPC perfetto, costo Lagrangiano], [2], [(1, 2)], [1 632], [66,1], [73,9],
    [MPC perfetto, costo Lagrangiano], [3], [(2, 4)], [500], [14,4], [14,4],
    [MPC perfetto, costo Lagrangiano], [4], [(0, 1)], [454], [24,0], [24,9],
    [MPC perfetto, costo Lagrangiano], [5], [(1, 3)], [0], [—], [—],
    [MPC 7 giorni], [1], [(2, 4)], [3 284], [26,0], [28,5],
    [MPC 7 giorni], [2], [(2, 5)], [3 135], [35,7], [37,2],
    [MPC 7 giorni], [3], [(1, 2)], [1 812], [62,0], [73,8],
    [MPC 7 giorni], [4], [(0, 1)], [496], [23,8], [24,9],
    [MPC 7 giorni], [5], [(1, 3)], [76], [5,0], [5,4],
    [MPC 7 giorni, costo Lagrangiano], [1], [(2, 4)], [3 284], [26,0], [28,5],
    [MPC 7 giorni, costo Lagrangiano], [2], [(2, 5)], [3 137], [39,7], [53,0],
    [MPC 7 giorni, costo Lagrangiano], [3], [(1, 2)], [1 873], [48,6], [71,9],
    [MPC 7 giorni, costo Lagrangiano], [4], [(0, 1)], [364], [21,0], [22,2],
    [MPC 7 giorni, costo Lagrangiano], [5], [(1, 3)], [76], [5,0], [5,4],
    [MPC 4 settimane], [1], [(2, 5)], [3 147], [35,7], [37,2],
    [MPC 4 settimane], [2], [(2, 4)], [2 939], [36,6], [52,1],
    [MPC 4 settimane], [3], [(1, 2)], [2 101], [59,0], [73,9],
    [MPC 4 settimane], [4], [(0, 1)], [527], [24,9], [41,7],
    [MPC 4 settimane], [5], [(1, 3)], [78], [4,9], [5,5],
    [MPC 4 settimane, costo Lagrangiano], [1], [(2, 5)], [3 774], [53,1], [64,4],
    [MPC 4 settimane, costo Lagrangiano], [2], [(2, 4)], [2 939], [36,6], [52,1],
    [MPC 4 settimane, costo Lagrangiano], [3], [(1, 2)], [2 161], [58,5], [87,4],
    [MPC 4 settimane, costo Lagrangiano], [4], [(0, 1)], [554], [28,6], [41,7],
    [MPC 4 settimane, costo Lagrangiano], [5], [(1, 3)], [78], [4,9], [5,5]
  ))
]

#pagebreak(weak: true)
== DEI — Classifica rami RL
#block(breakable: true, width: 100%)[
  #set align(left)
  #set par(justify: false)
  *Rami ordinati per numero di sovraccarichi*
  #text(size: 7pt, table(columns: (1fr, auto, auto, auto, auto, auto), inset: 3pt,
    table.header([*Metodo*], [*Pos.*], [*Ramo*], [*Occ.*], [*P95 (%)*], [*Max (%)*]),
    [Lagrangiano, gradiente], [1], [(2, 5)], [3 741,6 ± 140,6], [37,7 ± 2,9], [51,6 ± 2,4],
    [Lagrangiano, gradiente], [2], [(2, 4)], [2 194,4 ± 326,4], [59,8 ± 12,2], [128,8 ± 16,1],
    [Lagrangiano, gradiente], [3], [(1, 2)], [1 726,6 ± 148,7], [58,2 ± 2,3], [71,7 ± 5,6],
    [Lagrangiano, gradiente], [4], [(1, 3)], [736,0 ± 56,3], [14,9 ± 2,1], [19,4 ± 3,2],
    [Lagrangiano, gradiente], [5], [(0, 1)], [308,6 ± 31,4], [21,4 ± 4,2], [24,6 ± 7,8],
    [Lagrangiano, PID], [1], [(2, 5)], [3 617,8 ± 237,8], [37,4 ± 4,3], [52,7 ± 7,8],
    [Lagrangiano, PID], [2], [(2, 4)], [2 012,2 ± 373,2], [53,0 ± 15,9], [119,8 ± 19,2],
    [Lagrangiano, PID], [3], [(1, 2)], [1 718,8 ± 165,5], [61,9 ± 3,2], [71,7 ± 5,1],
    [Lagrangiano, PID], [4], [(1, 3)], [753,8 ± 55,1], [16,7 ± 2,1], [20,0 ± 2,4],
    [Lagrangiano, PID], [5], [(0, 1)], [324,0 ± 30,8], [19,6 ± 3,9], [22,6 ± 4,2],
    [PPO, penalità tarata], [1], [(2, 5)], [3 716,2 ± 348,3], [40,1 ± 7,4], [61,3 ± 11,6],
    [PPO, penalità tarata], [2], [(2, 4)], [2 709,4 ± 594,6], [55,5 ± 12,8], [124,4 ± 16,2],
    [PPO, penalità tarata], [3], [(1, 2)], [1 657,0 ± 194,5], [61,5 ± 5,9], [74,4 ± 7,8],
    [PPO, penalità tarata], [4], [(1, 3)], [801,6 ± 119,6], [20,7 ± 11,5], [25,4 ± 12,4],
    [PPO, penalità tarata], [5], [(0, 1)], [340,8 ± 40,6], [27,7 ± 6,0], [32,1 ± 6,5],
    [PPO, penalità uniforme], [1], [(2, 4)], [7 919,0 ± 168,1], [138,6 ± 0,9], [155,6 ± 7,7],
    [PPO, penalità uniforme], [2], [(2, 5)], [5 425,0 ± 368,0], [59,4 ± 8,1], [138,5 ± 26,0],
    [PPO, penalità uniforme], [3], [(1, 2)], [3 538,8 ± 374,9], [55,3 ± 3,2], [98,3 ± 15,8],
    [PPO, penalità uniforme], [4], [(1, 3)], [1 291,8 ± 512,1], [32,8 ± 16,2], [41,8 ± 15,2],
    [PPO, penalità uniforme], [5], [(0, 1)], [1 221,2 ± 130,7], [38,4 ± 4,6], [61,3 ± 8,5],
    [PPO standard gym-anm], [1], [(1, 2)], [14 458], [179,1], [259,0],
    [PPO standard gym-anm], [2], [(2, 5)], [14 206], [216,6], [295,2],
    [PPO standard gym-anm], [3], [(0, 1)], [13 461], [175,0], [224,6],
    [PPO standard gym-anm], [4], [(2, 4)], [10 949], [172,2], [221,3],
    [PPO standard gym-anm], [5], [(1, 3)], [6 643], [65,7], [71,7],
    [Lagrangiano gradiente, export 0], [1], [(2, 5)], [3 697,2 ± 252,4], [37,9 ± 1,2], [53,8 ± 3,4],
    [Lagrangiano gradiente, export 0], [2], [(2, 4)], [2 015,6 ± 280,6], [46,0 ± 16,0], [119,6 ± 16,7],
    [Lagrangiano gradiente, export 0], [3], [(1, 2)], [1 752,2 ± 249,9], [62,1 ± 4,5], [75,6 ± 6,5],
    [Lagrangiano gradiente, export 0], [4], [(1, 3)], [733,2 ± 65,9], [15,4 ± 2,2], [18,9 ± 3,8],
    [Lagrangiano gradiente, export 0], [5], [(0, 1)], [308,8 ± 51,0], [23,2 ± 4,8], [26,5 ± 6,8],
    [Lagrangiano PID, export 0], [1], [(2, 5)], [3 860,4 ± 255,4], [36,5 ± 3,6], [49,6 ± 5,3],
    [Lagrangiano PID, export 0], [2], [(2, 4)], [1 935,2 ± 479,9], [48,6 ± 13,2], [121,7 ± 13,5],
    [Lagrangiano PID, export 0], [3], [(1, 2)], [1 749,4 ± 175,6], [62,8 ± 7,5], [76,0 ± 11,4],
    [Lagrangiano PID, export 0], [4], [(1, 3)], [748,0 ± 64,2], [16,7 ± 3,3], [22,3 ± 2,6],
    [Lagrangiano PID, export 0], [5], [(0, 1)], [338,0 ± 77,4], [20,5 ± 4,7], [23,7 ± 7,1]
  ))
]

