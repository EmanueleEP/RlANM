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
    [PPO originale (senza vincoli)], [1], [-63.627], [7,45], [no], [100,0 %], [4.405], [14.305], [661],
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
    [PPO originale (senza vincoli)], [1], [-69.822], [7,16], [no], [100,0 %], [7.317], [7.624], [2.738],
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
    [SimBench, PPO originale], [1,4 %], [100,0 %], [0,0 %], [0,10], [7,45], [0,00],
    [DEI, MPC, 7 giorni precedenti], [0,0 %], [41,6 %], [0,0 %], [0,00], [0,34], [0,00],
    [DEI, Lagrangiano, gradiente], [0,0 %], [37,0 %], [0,0 %], [0,00 ± 0,00], [0,32 ± 0,04], [0,09 ± 0,00],
    [DEI, Lagrangiano, PID], [0,0 %], [36,0 %], [0,0 %], [0,00 ± 0,00], [0,31 ± 0,06], [0,09 ± 0,01],
    [DEI, PPO, penalità tarata (0, 9, 1)], [0,0 %], [38,9 %], [0,0 %], [0,00 ± 0,00], [0,35 ± 0,11], [0,00 ± 0,00],
    [DEI, PPO, penalità non tarata (1, 1, 1)], [0,0 %], [70,4 %], [0,0 %], [0,00 ± 0,00], [1,80 ± 0,06], [0,00 ± 0,00],
    [DEI, PPO originale], [72,6 %], [100,0 %], [0,0 %], [2,26], [7,16], [0,00],
  )),
  caption: [Violazioni per tipo (test): percentuale di passi con violazione di tensione, di potenza attiva o sovraccarico di linea, e di potenza reattiva; costi medi dei tre vincoli con i rispettivi limiti. Per l'RL media ± deviazione standard tra i 5 seed. Per i metodi Lagrangiani $overline(c)_Q$ è la frazione media della capacità reattiva utilizzata.],
)


#figure(
  text(size: 8pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right, right),
    [*Metodo*], [*Nessun sovraccarico*], [*0–5 %*], [*5–10 %*], [*10–20 %*], [*> 20 %*], [*Tensione*], [*Sovraccarico max*],
    [SimBench, MPC, previsioni perfette], [71,9], [7,3], [3,1], [7,1], [10,6], [0,0], [117,3],
    [SimBench, MPC, 7 giorni precedenti], [59,1], [7,5], [6,1], [11,0], [16,3], [0,0], [80,6],
    [SimBench, Lagrangiano, gradiente], [64,3 ± 1,5], [7,0 ± 0,6], [5,8 ± 0,6], [8,9 ± 0,5], [14,0 ± 2,3], [0,0 ± 0,0], [109,2 ± 12,1],
    [SimBench, Lagrangiano, PID], [64,0 ± 1,5], [6,8 ± 1,1], [5,6 ± 1,1], [8,9 ± 0,9], [14,6 ± 3,0], [0,0 ± 0,0], [114,8 ± 11,8],
    [SimBench, PPO, penalità tarata (0, 9, 1)], [63,0 ± 1,1], [6,8 ± 0,9], [5,8 ± 0,8], [9,2 ± 0,8], [15,2 ± 2,3], [0,0 ± 0,0], [113,3 ± 7,0],
    [SimBench, PPO, penalità non tarata (1, 1, 1)], [38,6 ± 4,9], [4,7 ± 0,3], [4,9 ± 0,5], [9,9 ± 1,5], [41,9 ± 4,2], [0,0 ± 0,0], [161,7 ± 21,6],
    [SimBench, PPO originale], [0,0], [0,0], [0,0], [0,0], [100,0], [1,4], [290,9],
    [DEI, MPC, previsioni perfette], [76,7], [3,4], [1,6], [3,2], [15,1], [0,0], [131,4],
    [DEI, MPC, 7 giorni precedenti], [58,4], [4,9], [5,7], [9,7], [21,3], [0,0], [131,4],
    [DEI, Lagrangiano, gradiente], [62,9 ± 3,1], [5,5 ± 1,0], [4,9 ± 0,5], [9,5 ± 0,6], [17,1 ± 2,2], [0,0 ± 0,0], [136,6 ± 4,6],
    [DEI, Lagrangiano, PID], [64,0 ± 3,1], [6,0 ± 0,8], [5,0 ± 0,8], [8,8 ± 1,4], [16,3 ± 2,6], [0,0 ± 0,0], [133,7 ± 2,7],
    [DEI, PPO, penalità tarata (0, 9, 1)], [61,1 ± 5,1], [5,9 ± 1,1], [5,6 ± 1,6], [9,2 ± 1,9], [18,1 ± 5,8], [0,0 ± 0,0], [135,1 ± 4,8],
    [DEI, PPO, penalità non tarata (1, 1, 1)], [29,6 ± 2,3], [3,5 ± 0,5], [3,3 ± 0,3], [6,5 ± 0,8], [57,1 ± 3,0], [0,0 ± 0,0], [158,7 ± 11,0],
    [DEI, PPO originale], [0,0], [0,0], [0,0], [0,0], [100,0], [72,6], [295,2],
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
    [SimBench, Lagrangiano PID, export 0,1], [5], [-1.480 ± 338], [0,33 ± 0,08], [sì], [36,0 %], [1.131], [10.410], [766],
    [DEI, MPC, previsioni perfette, costo originale], [–], [-1.136], [0,23], [sì], [23,3 %], [5.837], [4.820], [2.580],
    [*DEI, MPC, previsioni perfette, costo del Lagrangiano*], [*–*], [*-929*], [*0,18*], [*sì*], [*18,7 %*], [*5.837*], [*4.022*], [*1.589*],
    [DEI, MPC, 7 giorni precedenti, costo originale], [–], [-1.665], [0,34], [sì], [41,6 %], [7.549], [5.832], [1.914],
    [*DEI, MPC, 7 giorni precedenti, costo del Lagrangiano*], [*–*], [*-1.619*], [*0,33*], [*sì*], [*42,0 %*], [*7.549*], [*5.808*], [*1.801*],
    [DEI, MPC, 4 settimane precedenti, costo originale], [–], [-1.700], [0,34], [sì], [40,3 %], [7.901], [6.172], [1.896],
    [*DEI, MPC, 4 settimane precedenti, costo del Lagrangiano*], [*–*], [*-1.874*], [*0,36*], [*sì*], [*41,7 %*], [*7.901*], [*5.992*], [*1.512*],
    [DEI, Lagrangiano gradiente, export 0,1], [5], [-1.673 ± 181], [0,32 ± 0,04], [sì], [37,0 %], [8.264], [6.430], [1.652],
    [DEI, Lagrangiano PID, export 0,1], [5], [-1.634 ± 299], [0,31 ± 0,06], [sì], [36,0 %], [8.318], [6.485], [1.651],
  )),
  caption: [Effetto della penalità sull'energia esportata (test). Il costo originale dell'MPC remunera l'export quanto costa l'import; il costo del Lagrangiano pesa taglio e import con 1 e l'export con 0,1 per MWh. Energia tagliata, importata ed esportata in MWh per episodio.],
)

