#import "@local/dei-report:0.1.0": *

#show: dei-report.with(
  titolo: [Confronto tra MPC e PPO vincolato: campagna 8],
  autore: "Emanuele Pase",
  indice: false,
  capitoli: false,
)

#show table.cell: set par(justify: false)

#figure(
  text(size: 9pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, right, right, center, right, right, right, right),
    [*Metodo*], [*Seed*], [*Reward*], [*$overline(c)_P$*], [*Vincolo*], [*Violazioni*], [*Tagliata*], [*Importata*], [*Esportata*],
    [MPC, previsioni perfette (riferimento ideale)], [–], [-858], [0,21], [sì], [28,1 %], [1.376], [10.198], [510],
    [MPC, previsioni dai 7 giorni precedenti], [–], [-1.653], [0,33], [sì], [40,9 %], [3.477], [11.995], [277],
    [MPC, previsioni dalle 4 settimane precedenti (stesso giorno)], [–], [-1.683], [0,32], [sì], [39,0 %], [5.545], [13.886], [57],
    [*PPO Lagrangiano, gradiente*], [*5*], [*-1.353 ± 252*], [*0,30 ± 0,05*], [*sì*], [*35,7 %*], [*1.079*], [*10.324*], [*719*],
    [*PPO Lagrangiano, PID*], [*5*], [*-1.480 ± 338*], [*0,33 ± 0,08*], [*sì*], [*36,0 %*], [*1.131*], [*10.410*], [*766*],
    [PPO, penalità fissa tarata (0, 9, 1)], [5], [-1.449 ± 205], [0,32 ± 0,05], [sì], [37,0 %], [1.041], [10.324], [772],
    [PPO, penalità fissa non tarata (1, 1, 1)], [5], [-5.030 ± 609], [0,94 ± 0,09], [no], [61,4 %], [11], [10.192], [1.554],
    [PPO originale (senza vincoli)], [1], [-63.631], [0,00], [sì], [0,0 %], [0], [0], [0],
  )),
  caption: [Confronto tra i metodi sul test SimBench (2 milioni di passi per l'RL). Energia tagliata, importata ed esportata in MWh per episodio.],
)


#figure(
  text(size: 9pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, right, right, center, right, right, right, right),
    [*Metodo*], [*Seed*], [*Reward*], [*$overline(c)_P$*], [*Vincolo*], [*Violazioni*], [*Tagliata*], [*Importata*], [*Esportata*],
    [MPC, previsioni perfette (riferimento ideale)], [–], [-1.136], [0,23], [sì], [23,3 %], [5.837], [4.820], [2.580],
    [MPC, previsioni dai 7 giorni precedenti], [–], [-1.665], [0,34], [sì], [41,6 %], [7.549], [5.832], [1.914],
    [MPC, previsioni dalle 4 settimane precedenti (stesso giorno)], [–], [-1.700], [0,34], [sì], [40,3 %], [7.901], [6.172], [1.896],
    [*PPO Lagrangiano, gradiente*], [*5*], [*-1.673 ± 181*], [*0,32 ± 0,04*], [*sì*], [*37,0 %*], [*8.264*], [*6.430*], [*1.652*],
    [*PPO Lagrangiano, PID*], [*5*], [*-1.634 ± 299*], [*0,31 ± 0,06*], [*sì*], [*36,0 %*], [*8.318*], [*6.485*], [*1.651*],
    [PPO, penalità fissa tarata (0, 9, 1)], [5], [-1.859 ± 493], [0,35 ± 0,11], [sì], [38,9 %], [7.525], [6.059], [1.999],
    [PPO, penalità fissa non tarata (1, 1, 1)], [5], [-8.541 ± 516], [1,80 ± 0,06], [no], [70,4 %], [13], [4.500], [7.643],
    [PPO originale (senza vincoli)], [1], [-69.938], [0,00], [sì], [0,0 %], [0], [0], [0],
  )),
  caption: [Confronto tra i metodi sul test DEI (2 milioni di passi per l'RL). Energia tagliata, importata ed esportata in MWh per episodio.],
)


#figure(
  text(size: 9pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, right, right, center, right, right, right, right),
    [*Metodo*], [*Seed*], [*Reward*], [*$overline(c)_P$*], [*Vincolo*], [*Violazioni*], [*Tagliata*], [*Importata*], [*Esportata*],
    [SimBench, gradiente, 500 mila passi], [5], [-2.001 ± 501], [0,44 ± 0,11], [sì], [39,8 %], [359], [10.003], [1.182],
    [*SimBench, gradiente, 2 milioni di passi*], [*5*], [*-1.353 ± 252*], [*0,30 ± 0,05*], [*sì*], [*35,7 %*], [*1.079*], [*10.324*], [*719*],
    [SimBench, PID, 500 mila passi], [5], [-2.297 ± 501], [0,49 ± 0,09], [sì], [42,9 %], [706], [10.214], [1.152],
    [*SimBench, PID, 2 milioni di passi*], [*5*], [*-1.480 ± 338*], [*0,33 ± 0,08*], [*sì*], [*36,0 %*], [*1.131*], [*10.410*], [*766*],
    [DEI, gradiente, 500 mila passi], [3], [-2.834 ± 129], [0,58 ± 0,04], [no], [48,1 %], [5.621], [5.287], [3.107],
    [*DEI, gradiente, 2 milioni di passi*], [*5*], [*-1.673 ± 181*], [*0,32 ± 0,04*], [*sì*], [*37,0 %*], [*8.264*], [*6.430*], [*1.652*],
    [DEI, PID, 500 mila passi], [3], [-2.206 ± 156], [0,45 ± 0,03], [sì], [43,5 %], [9.008], [7.475], [1.961],
    [*DEI, PID, 2 milioni di passi*], [*5*], [*-1.634 ± 299*], [*0,31 ± 0,06*], [*sì*], [*36,0 %*], [*8.318*], [*6.485*], [*1.651*],
  )),
  caption: [Effetto della durata del training sui metodi Lagrangiani (test). Energia tagliata, importata ed esportata in MWh per episodio.],
)


#figure(
  text(size: 9pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, right, right, center, right, right, right, right),
    [*Metodo*], [*Seed*], [*Reward*], [*$overline(c)_P$*], [*Vincolo*], [*Violazioni*], [*Tagliata*], [*Importata*], [*Esportata*],
    [gradiente, solo ora del giorno], [5], [-1.353 ± 252], [0,30 ± 0,05], [sì], [35,7 %], [1.079], [10.324], [719],
    [*gradiente, ora e giorno della settimana*], [*5*], [*-1.450 ± 155*], [*0,32 ± 0,03*], [*sì*], [*35,9 %*], [*1.283*], [*10.481*], [*665*],
    [PID, solo ora del giorno], [5], [-1.480 ± 338], [0,33 ± 0,08], [sì], [36,0 %], [1.131], [10.410], [766],
    [*PID, ora e giorno della settimana*], [*5*], [*-1.300 ± 149*], [*0,29 ± 0,03*], [*sì*], [*35,6 %*], [*1.455*], [*10.580*], [*578*],
  )),
  caption: [Effetto dell'informazione temporale nell'osservazione (test SimBench, 2 milioni di passi). Energia tagliata, importata ed esportata in MWh per episodio.],
)


#figure(
  text(size: 9pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    [*Metodo*], [*Tensione*], [*Linee / P*], [*Reattiva*], [*$overline(c)_V$ (≤ 1)*], [*$overline(c)_P$ (≤ 0,5)*], [*$overline(c)_Q$ (≤ 0,1)*],
    [SimBench, MPC, 7 giorni precedenti], [0,0 %], [40,9 %], [0,0 %], [0,00], [0,33], [0,00],
    [SimBench, Lagrangiano, gradiente], [0,0 %], [35,7 %], [0,0 %], [0,00 ± 0,00], [0,30 ± 0,05], [0,09 ± 0,00],
    [SimBench, Lagrangiano, PID], [0,0 %], [36,0 %], [0,0 %], [0,00 ± 0,00], [0,33 ± 0,08], [0,09 ± 0,01],
    [SimBench, PPO, penalità tarata (0, 9, 1)], [0,0 %], [37,0 %], [0,0 %], [0,00 ± 0,00], [0,32 ± 0,05], [0,00 ± 0,00],
    [SimBench, PPO, penalità non tarata (1, 1, 1)], [0,0 %], [61,4 %], [0,0 %], [0,00 ± 0,00], [0,94 ± 0,09], [0,00 ± 0,00],
    [SimBench, PPO originale], [0,0 %], [0,0 %], [0,0 %], [0,00], [0,00], [0,00],
    [DEI, MPC, 7 giorni precedenti], [0,0 %], [41,6 %], [0,0 %], [0,00], [0,34], [0,00],
    [DEI, Lagrangiano, gradiente], [0,0 %], [37,0 %], [0,0 %], [0,00 ± 0,00], [0,32 ± 0,04], [0,09 ± 0,00],
    [DEI, Lagrangiano, PID], [0,0 %], [36,0 %], [0,0 %], [0,00 ± 0,00], [0,31 ± 0,06], [0,09 ± 0,01],
    [DEI, PPO, penalità tarata (0, 9, 1)], [0,0 %], [38,9 %], [0,0 %], [0,00 ± 0,00], [0,35 ± 0,11], [0,00 ± 0,00],
    [DEI, PPO, penalità non tarata (1, 1, 1)], [0,0 %], [70,4 %], [0,0 %], [0,00 ± 0,00], [1,80 ± 0,06], [0,00 ± 0,00],
    [DEI, PPO originale], [0,0 %], [0,0 %], [0,0 %], [0,00], [0,00], [0,00],
  )),
  caption: [Violazioni per tipo (test): percentuale di passi con violazione di tensione, di potenza attiva o sovraccarico di linea, e di potenza reattiva; costi medi dei tre vincoli con i rispettivi limiti. Per l'RL media ± deviazione standard tra i 5 seed. Per i metodi Lagrangiani $overline(c)_Q$ è la frazione media della capacità reattiva utilizzata.],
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
    [SimBench, PPO, penalità non tarata (1, 1, 1)], [38,6 ± 4,9], [4,7 ± 0,3], [4,9 ± 0,5], [9,9 ± 1,5], [41,9 ± 4,2], [0,0 ± 0,0], [161,7 ± 21,6],
    [SimBench, PPO originale], [0,0], [0,0], [0,0], [0,0], [100,0], [0,0], [290,9],
    [DEI, MPC, previsioni perfette], [76,7], [3,4], [1,6], [3,2], [15,1], [0,0], [73,9],
    [DEI, MPC, 7 giorni precedenti], [58,4], [4,9], [5,7], [9,7], [21,3], [0,0], [73,8],
    [DEI, Lagrangiano, gradiente], [63,0 ± 3,1], [5,5 ± 1,0], [4,9 ± 0,5], [9,5 ± 0,6], [17,1 ± 2,2], [0,0 ± 0,0], [128,8 ± 16,1],
    [DEI, Lagrangiano, PID], [64,0 ± 3,1], [6,0 ± 0,8], [5,0 ± 0,8], [8,8 ± 1,4], [16,3 ± 2,6], [0,0 ± 0,0], [119,8 ± 19,2],
    [DEI, PPO, penalità tarata (0, 9, 1)], [61,1 ± 5,1], [5,9 ± 1,1], [5,6 ± 1,6], [9,2 ± 1,9], [18,1 ± 5,8], [0,0 ± 0,0], [124,4 ± 16,2],
    [DEI, PPO, penalità non tarata (1, 1, 1)], [29,6 ± 2,3], [3,5 ± 0,5], [3,3 ± 0,3], [6,5 ± 0,8], [57,1 ± 3,0], [0,0 ± 0,0], [158,7 ± 11,0],
    [DEI, PPO originale], [0,0], [0,0], [0,0], [0,0], [100,0], [0,0], [295,2],
  )),
  caption: [Gravità delle violazioni (test): percentuale di passi per classe di sovraccarico della linea più carica ($max_b S_b \/ S_(max,b) - 1$), percentuale di passi con violazione di tensione e sovraccarico massimo osservato (%). Per l'RL media ± deviazione standard tra i seed.],
)


#figure(
  image("figure/potenza_scambiata.pdf", width: 100%),
  caption: [Potenza scambiata con la rete esterna nel corso della giornata (test): media e banda ± deviazione standard su tutti i giorni e, per l'RL, su tutti i seed; in tratteggio l'MPC con previsioni perfette.],
)


#figure(
  text(size: 9pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, right, right, center, right, right, right, right),
    [*Metodo*], [*Seed*], [*Reward*], [*$overline(c)_P$*], [*Vincolo*], [*Violazioni*], [*Tagliata*], [*Importata*], [*Esportata*],
    [SimBench, MPC, previsioni perfette, costo originale], [–], [-858], [0,21], [sì], [28,1 %], [1.376], [10.198], [510],
    [*SimBench, MPC, previsioni perfette, costo del Lagrangiano*], [*–*], [*-756*], [*0,18*], [*sì*], [*26,1 %*], [*1.376*], [*9.850*], [*98*],
    [SimBench, MPC, 7 giorni precedenti, costo originale], [–], [-1.653], [0,33], [sì], [40,9 %], [3.477], [11.995], [277],
    [*SimBench, MPC, 7 giorni precedenti, costo del Lagrangiano*], [*–*], [*-1.498*], [*0,30*], [*sì*], [*38,0 %*], [*3.477*], [*11.908*], [*123*],
    [SimBench, MPC, 4 settimane precedenti, costo originale], [–], [-1.683], [0,32], [sì], [39,0 %], [5.545], [13.886], [57],
    [*SimBench, MPC, 4 settimane precedenti, costo del Lagrangiano*], [*–*], [*-1.642*], [*0,31*], [*sì*], [*38,6 %*], [*5.545*], [*13.879*], [*19*],
    [SimBench, Lagrangiano gradiente, export 0,1], [5], [-1.353 ± 252], [0,30 ± 0,05], [sì], [35,7 %], [1.079], [10.324], [719],
    [*SimBench, Lagrangiano gradiente, export 0*], [*5*], [*-1.481 ± 240*], [*0,32 ± 0,05*], [*sì*], [*37,6 %*], [*999*], [*10.352*], [*828*],
    [SimBench, Lagrangiano PID, export 0,1], [5], [-1.480 ± 338], [0,33 ± 0,08], [sì], [36,0 %], [1.131], [10.410], [766],
    [*SimBench, Lagrangiano PID, export 0*], [*5*], [*-1.578 ± 436*], [*0,35 ± 0,10*], [*sì*], [*37,5 %*], [*930*], [*10.309*], [*854*],
    [DEI, MPC, previsioni perfette, costo originale], [–], [-1.136], [0,23], [sì], [23,3 %], [5.837], [4.820], [2.580],
    [*DEI, MPC, previsioni perfette, costo del Lagrangiano*], [*–*], [*-929*], [*0,18*], [*sì*], [*18,7 %*], [*5.837*], [*4.022*], [*1.589*],
    [DEI, MPC, 7 giorni precedenti, costo originale], [–], [-1.665], [0,34], [sì], [41,6 %], [7.549], [5.832], [1.914],
    [*DEI, MPC, 7 giorni precedenti, costo del Lagrangiano*], [*–*], [*-1.619*], [*0,33*], [*sì*], [*42,0 %*], [*7.549*], [*5.808*], [*1.801*],
    [DEI, MPC, 4 settimane precedenti, costo originale], [–], [-1.700], [0,34], [sì], [40,3 %], [7.901], [6.172], [1.896],
    [*DEI, MPC, 4 settimane precedenti, costo del Lagrangiano*], [*–*], [*-1.874*], [*0,36*], [*sì*], [*41,7 %*], [*7.901*], [*5.992*], [*1.512*],
    [DEI, Lagrangiano gradiente, export 0,1], [5], [-1.673 ± 181], [0,32 ± 0,04], [sì], [37,0 %], [8.264], [6.430], [1.652],
    [*DEI, Lagrangiano gradiente, export 0*], [*5*], [*-1.650 ± 231*], [*0,31 ± 0,05*], [*sì*], [*36,1 %*], [*8.403*], [*6.497*], [*1.591*],
    [DEI, Lagrangiano PID, export 0,1], [5], [-1.634 ± 299], [0,31 ± 0,06], [sì], [36,0 %], [8.318], [6.485], [1.651],
    [*DEI, Lagrangiano PID, export 0*], [*5*], [*-1.599 ± 308*], [*0,30 ± 0,07*], [*sì*], [*36,6 %*], [*8.407*], [*6.485*], [*1.547*],
  )),
  caption: [Effetto della penalità sull'energia esportata (test). Il costo originale dell'MPC remunera l'export quanto costa l'import; il costo del Lagrangiano pesa taglio e import con 1 e l'export con 0,1 per MWh. Energia tagliata, importata ed esportata in MWh per episodio.],
)


== Sovraccarichi per ramo sul test

Un'occorrenza indica un ramo sopra il limite nominale in un intervallo di 15 minuti.
Gli istanti contano una volta anche quando sono coinvolti più rami.
Le fasce contano le occorrenze per eccesso percentuale rispetto al limite.
I percentili e le medie di coda usano solo i sovraccarichi.
Per più seed i valori sono media ± deviazione standard tra seed.
Le statistiche di magnitudine usano i seed in cui si verificano sovraccarichi.

#block(breakable: true, width: 100%)[
  #set align(left)
  *SimBench. Frequenza dei sovraccarichi*
  #text(size: 7pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto), inset: 3pt,
    table.header([*Metodo (run)*], [*Istanti*], [*Tot.*], [*%*], [*Occ.*], [*Tot.*], [*%*]),
    [MPC perfetto (1)], [4 214], [15 000], [28,1], [5 333], [75 000], [7,1],
    [MPC perfetto, costo Lagrangiano (1)], [3 922], [15 000], [26,1], [5 007], [75 000], [6,7],
    [MPC 7 giorni (1)], [6 134], [15 000], [40,9], [9 181], [75 000], [12,2],
    [MPC 7 giorni, costo Lagrangiano (1)], [5 699], [15 000], [38,0], [8 592], [75 000], [11,5],
    [MPC 4 settimane (1)], [5 854], [15 000], [39,0], [9 218], [75 000], [12,3],
    [MPC 4 settimane, costo Lagrangiano (1)], [5 785], [15 000], [38,6], [9 076], [75 000], [12,1],
    [Lagrangiano, gradiente (5)], [5 350,4 ± 232,0], [15 000,0 ± 0,0], [35,7 ± 1,5], [7 241,2 ± 644,8], [75 000,0 ± 0,0], [9,7 ± 0,9],
    [Lagrangiano, PID (5)], [5 400,8 ± 218,7], [15 000,0 ± 0,0], [36,0 ± 1,5], [7 360,8 ± 328,4], [75 000,0 ± 0,0], [9,8 ± 0,4],
    [PPO, penalità tarata (5)], [5 551,2 ± 168,7], [15 000,0 ± 0,0], [37,0 ± 1,1], [7 492,6 ± 258,6], [75 000,0 ± 0,0], [10,0 ± 0,3],
    [PPO, penalità non tarata (5)], [9 209,0 ± 742,2], [15 000,0 ± 0,0], [61,4 ± 4,9], [16 681,6 ± 1 597,0], [75 000,0 ± 0,0], [22,2 ± 2,1],
    [PPO originale (1)], [15 000], [15 000], [100,0], [54 674], [75 000], [72,9],
    [Lagrangiano gradiente, ora e giorno (5)], [5 392,2 ± 165,6], [15 000,0 ± 0,0], [35,9 ± 1,1], [7 403,8 ± 117,0], [75 000,0 ± 0,0], [9,9 ± 0,2],
    [Lagrangiano gradiente, export 0 (5)], [5 633,8 ± 425,8], [15 000,0 ± 0,0], [37,6 ± 2,8], [7 627,4 ± 693,2], [75 000,0 ± 0,0], [10,2 ± 0,9],
    [Lagrangiano PID, ora e giorno (5)], [5 343,6 ± 284,6], [15 000,0 ± 0,0], [35,6 ± 1,9], [7 189,6 ± 489,7], [75 000,0 ± 0,0], [9,6 ± 0,7],
    [Lagrangiano PID, export 0 (5)], [5 618,6 ± 413,9], [15 000,0 ± 0,0], [37,5 ± 2,8], [7 680,8 ± 791,5], [75 000,0 ± 0,0], [10,2 ± 1,1]
  ))
]

#block(breakable: true, width: 100%)[
  #set align(left)
  *SimBench. Occorrenze per fascia di sovraccarico*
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
    [PPO, penalità non tarata (5)], [2 171,2 ± 228,8], [1 956,8 ± 174,1], [3 399,6 ± 349,2], [9 154,0 ± 1 001,1],
    [PPO originale (1)], [1 971], [1 736], [1 989], [48 978],
    [Lagrangiano gradiente, ora e giorno (5)], [1 699,4 ± 123,3], [1 292,8 ± 72,3], [1 850,6 ± 147,9], [2 561,0 ± 236,6],
    [Lagrangiano gradiente, export 0 (5)], [1 769,0 ± 181,6], [1 362,6 ± 166,5], [1 872,6 ± 276,5], [2 623,2 ± 474,6],
    [Lagrangiano PID, ora e giorno (5)], [1 727,6 ± 169,9], [1 323,6 ± 125,0], [1 775,8 ± 91,2], [2 362,6 ± 324,4],
    [Lagrangiano PID, export 0 (5)], [1 680,4 ± 187,2], [1 288,4 ± 93,1], [1 849,8 ± 144,1], [2 862,2 ± 860,3]
  ))
]

#block(breakable: true, width: 100%)[
  #set align(left)
  *SimBench. Magnitudine del sovraccarico (%)*
  #text(size: 7pt, table(columns: (1fr, auto, auto, auto, auto, auto), inset: 3pt,
    table.header([*Metodo (run)*], [*P90*], [*P95*], [*Max*], [*Media top 10%*], [*Media top 5%*]),
    [MPC perfetto (1)], [35,4], [41,8], [117,3], [43,2], [48,2],
    [MPC perfetto, costo Lagrangiano (1)], [33,1], [39,8], [117,3], [41,8], [47,9],
    [MPC 7 giorni (1)], [34,6], [41,3], [80,6], [43,1], [48,6],
    [MPC 7 giorni, costo Lagrangiano (1)], [32,6], [40,0], [80,6], [42,2], [48,5],
    [MPC 4 settimane (1)], [34,5], [41,6], [75,2], [43,2], [48,9],
    [MPC 4 settimane, costo Lagrangiano (1)], [34,3], [41,5], [75,2], [43,1], [48,9],
    [Lagrangiano, gradiente (5)], [42,4 ± 5,7], [56,5 ± 9,8], [109,2 ± 12,1], [61,3 ± 9,9], [74,1 ± 12,9],
    [Lagrangiano, PID (5)], [47,6 ± 16,6], [61,4 ± 18,3], [114,8 ± 11,8], [66,0 ± 17,3], [78,5 ± 17,5],
    [PPO, penalità tarata (5)], [43,7 ± 7,4], [55,8 ± 10,2], [113,3 ± 7,0], [60,3 ± 9,0], [71,3 ± 9,9],
    [PPO, penalità non tarata (5)], [68,7 ± 4,3], [88,1 ± 3,7], [161,7 ± 21,6], [91,3 ± 3,8], [105,3 ± 3,5],
    [PPO originale (1)], [206,2], [212,2], [290,9], [215,3], [221,9],
    [Lagrangiano gradiente, ora e giorno (5)], [46,1 ± 6,8], [61,5 ± 12,7], [111,5 ± 14,8], [65,8 ± 12,2], [78,9 ± 15,3],
    [Lagrangiano gradiente, export 0 (5)], [45,6 ± 11,6], [60,0 ± 16,4], [111,9 ± 9,8], [64,6 ± 15,3], [76,9 ± 16,6],
    [Lagrangiano PID, ora e giorno (5)], [41,1 ± 4,1], [53,1 ± 6,6], [116,9 ± 1,9], [58,4 ± 5,9], [70,3 ± 7,0],
    [Lagrangiano PID, export 0 (5)], [47,5 ± 13,4], [61,2 ± 16,4], [115,4 ± 11,1], [66,4 ± 14,5], [79,3 ± 14,2]
  ))
]

#block(breakable: true, width: 100%)[
  #set align(left)
  *SimBench. Classifica dei rami per occorrenze*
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
    [MPC 4 settimane, costo Lagrangiano], [5], [(1, 3)], [0], [—], [—],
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
    [PPO, penalità non tarata], [1], [(2, 5)], [6 068,2 ± 656,6], [75,4 ± 12,4], [158,3 ± 26,6],
    [PPO, penalità non tarata], [2], [(2, 4)], [4 261,0 ± 473,1], [109,2 ± 0,8], [137,2 ± 3,1],
    [PPO, penalità non tarata], [3], [(1, 2)], [3 739,0 ± 304,2], [63,4 ± 4,3], [108,2 ± 9,1],
    [PPO, penalità non tarata], [4], [(1, 3)], [1 385,2 ± 720,9], [56,2 ± 14,3], [67,3 ± 15,6],
    [PPO, penalità non tarata], [5], [(0, 1)], [1 228,2 ± 265,2], [37,1 ± 3,9], [67,5 ± 7,3],
    [PPO originale], [1], [(1, 3)], [15 000], [67,9], [88,2],
    [PPO originale], [2], [(2, 4)], [14 978], [221,0], [233,1],
    [PPO originale], [3], [(2, 5)], [14 978], [207,8], [229,4],
    [PPO originale], [4], [(0, 1)], [5 333], [50,7], [289,4],
    [PPO originale], [5], [(1, 2)], [4 385], [68,8], [290,9],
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

#block(breakable: true, width: 100%)[
  #set align(left)
  *DEI. Frequenza dei sovraccarichi*
  #text(size: 7pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto), inset: 3pt,
    table.header([*Metodo (run)*], [*Istanti*], [*Tot.*], [*%*], [*Occ.*], [*Tot.*], [*%*]),
    [MPC perfetto (1)], [3 496], [15 000], [23,3], [5 141], [75 000], [6,9],
    [MPC perfetto, costo Lagrangiano (1)], [2 812], [15 000], [18,7], [4 334], [75 000], [5,8],
    [MPC 7 giorni (1)], [6 242], [15 000], [41,6], [8 803], [75 000], [11,7],
    [MPC 7 giorni, costo Lagrangiano (1)], [6 300], [15 000], [42,0], [8 734], [75 000], [11,6],
    [MPC 4 settimane (1)], [6 043], [15 000], [40,3], [8 792], [75 000], [11,7],
    [MPC 4 settimane, costo Lagrangiano (1)], [6 255], [15 000], [41,7], [9 506], [75 000], [12,7],
    [Lagrangiano, gradiente (5)], [5 556,2 ± 460,4], [15 000,0 ± 0,0], [37,0 ± 3,1], [8 707,2 ± 592,6], [75 000,0 ± 0,0], [11,6 ± 0,8],
    [Lagrangiano, PID (5)], [5 405,6 ± 468,8], [15 000,0 ± 0,0], [36,0 ± 3,1], [8 426,6 ± 604,5], [75 000,0 ± 0,0], [11,2 ± 0,8],
    [PPO, penalità tarata (5)], [5 829,6 ± 771,2], [15 000,0 ± 0,0], [38,9 ± 5,1], [9 225,0 ± 1 083,8], [75 000,0 ± 0,0], [12,3 ± 1,4],
    [PPO, penalità non tarata (5)], [10 562,4 ± 338,2], [15 000,0 ± 0,0], [70,4 ± 2,3], [19 395,8 ± 1 104,8], [75 000,0 ± 0,0], [25,9 ± 1,5],
    [PPO originale (1)], [14 995], [15 000], [100,0], [59 717], [75 000], [79,6],
    [Lagrangiano gradiente, export 0 (5)], [5 420,8 ± 234,4], [15 000,0 ± 0,0], [36,1 ± 1,6], [8 507,0 ± 457,5], [75 000,0 ± 0,0], [11,3 ± 0,6],
    [Lagrangiano PID, export 0 (5)], [5 492,4 ± 646,6], [15 000,0 ± 0,0], [36,6 ± 4,3], [8 631,0 ± 875,8], [75 000,0 ± 0,0], [11,5 ± 1,2]
  ))
]

#block(breakable: true, width: 100%)[
  #set align(left)
  *DEI. Occorrenze per fascia di sovraccarico*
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
    [PPO, penalità non tarata (5)], [2 129,8 ± 124,6], [1 911,6 ± 114,5], [3 315,6 ± 158,5], [12 038,8 ± 1 047,8],
    [PPO originale (1)], [1 237], [1 301], [2 662], [54 517],
    [Lagrangiano gradiente, export 0 (5)], [1 586,4 ± 86,5], [1 346,0 ± 83,3], [2 368,2 ± 94,6], [3 206,4 ± 516,8],
    [Lagrangiano PID, export 0 (5)], [1 768,6 ± 147,5], [1 450,6 ± 112,1], [2 437,6 ± 281,0], [2 974,2 ± 799,7]
  ))
]

#block(breakable: true, width: 100%)[
  #set align(left)
  *DEI. Magnitudine del sovraccarico (%)*
  #text(size: 7pt, table(columns: (1fr, auto, auto, auto, auto, auto), inset: 3pt,
    table.header([*Metodo (run)*], [*P90*], [*P95*], [*Max*], [*Media top 10%*], [*Media top 5%*]),
    [MPC perfetto (1)], [35,9], [42,9], [73,9], [47,3], [56,6],
    [MPC perfetto, costo Lagrangiano (1)], [36,5], [44,4], [73,9], [49,3], [59,0],
    [MPC 7 giorni (1)], [33,0], [36,5], [73,8], [41,8], [49,0],
    [MPC 7 giorni, costo Lagrangiano (1)], [33,7], [39,2], [71,9], [42,0], [48,1],
    [MPC 4 settimane (1)], [35,1], [40,0], [73,9], [44,1], [51,8],
    [MPC 4 settimane, costo Lagrangiano (1)], [39,4], [50,1], [87,4], [51,7], [59,1],
    [Lagrangiano, gradiente (5)], [36,8 ± 2,8], [45,2 ± 3,6], [128,8 ± 16,1], [50,2 ± 4,2], [60,1 ± 6,0],
    [Lagrangiano, PID (5)], [38,2 ± 9,4], [46,2 ± 10,8], [119,8 ± 19,2], [50,9 ± 10,2], [59,8 ± 9,8],
    [PPO, penalità tarata (5)], [40,8 ± 9,1], [49,7 ± 10,2], [124,4 ± 16,2], [53,7 ± 9,4], [63,0 ± 9,3],
    [PPO, penalità non tarata (5)], [121,1 ± 0,7], [134,5 ± 0,9], [158,7 ± 11,0], [133,1 ± 0,9], [139,0 ± 1,3],
    [PPO originale (1)], [172,5], [176,7], [295,2], [189,3], [205,0],
    [Lagrangiano gradiente, export 0 (5)], [36,6 ± 3,5], [45,3 ± 7,8], [119,6 ± 16,7], [49,7 ± 6,7], [59,1 ± 8,3],
    [Lagrangiano PID, export 0 (5)], [35,3 ± 4,6], [43,9 ± 6,8], [121,7 ± 13,5], [48,6 ± 6,1], [57,9 ± 6,7]
  ))
]

#block(breakable: true, width: 100%)[
  #set align(left)
  *DEI. Classifica dei rami per occorrenze*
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
    [MPC 4 settimane, costo Lagrangiano], [5], [(1, 3)], [78], [4,9], [5,5],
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
    [PPO, penalità non tarata], [1], [(2, 4)], [7 919,0 ± 168,1], [138,6 ± 0,9], [155,6 ± 7,7],
    [PPO, penalità non tarata], [2], [(2, 5)], [5 425,0 ± 368,0], [59,4 ± 8,1], [138,5 ± 26,0],
    [PPO, penalità non tarata], [3], [(1, 2)], [3 538,8 ± 374,9], [55,3 ± 3,2], [98,3 ± 15,8],
    [PPO, penalità non tarata], [4], [(1, 3)], [1 291,8 ± 512,1], [32,8 ± 16,2], [41,8 ± 15,2],
    [PPO, penalità non tarata], [5], [(0, 1)], [1 221,2 ± 130,7], [38,4 ± 4,6], [61,3 ± 8,5],
    [PPO originale], [1], [(1, 2)], [14 458], [179,1], [259,0],
    [PPO originale], [2], [(2, 5)], [14 206], [216,6], [295,2],
    [PPO originale], [3], [(0, 1)], [13 461], [175,0], [224,6],
    [PPO originale], [4], [(2, 4)], [10 949], [172,2], [221,3],
    [PPO originale], [5], [(1, 3)], [6 643], [65,7], [71,7],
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

