#import "@local/dei-report:0.1.0": *

#show: dei-report.with(
  titolo: [Reinforcement learning vincolato per l'Active Network Management],
  sottotitolo: [Lagrangiano a gradiente e PID su ANM6 con profili reali: campagna pilota],
  autore: "Emanuele Pase",
  anno-accademico: "2026-2027",
  data: [Padova, 2 dicembre 2026],
  sommario: [
    Il presente report descrive la campagna pilota condotta per confrontare, sulla rete di distribuzione ANM6 dell'ambiente gym-anm, il controllo predittivo (MPC) e tre varianti di Proximal Policy Optimization: la versione non vincolata, quella con rilassamento Lagrangiano aggiornato per ascesa duale a gradiente e quella con aggiornamento dei moltiplicatori mediante un controllore PID. La valutazione è stata svolta sia sui profili sintetici di ANM6Easy sia su un banco di profili reali costruito a partire da misure di carico, dati PVGIS e dati SCADA eolici. Nel corso di sei iterazioni sono state individuate e corrette tre patologie del metodo Lagrangiano: il collasso deliberato del power flow, la saturazione dei moltiplicatori dovuta a un vincolo irraggiungibile e un PID numericamente equivalente al gradiente. Nella configurazione finale i risultati risultano stabili su tre seed; sui profili reali il PID ottiene una reward di test pari a $-2206$, contro $-2834$ del gradiente e $-62 253$ del PPO non vincolato.
  ],
  parole-chiave: [reinforcement learning vincolato; PID Lagrangiano; Active Network Management; micro-grid; MPC],
  elenco-figure: true,
  elenco-tabelle: true,
  capitoli: false,
)

#show table: set par(justify: false)
#show table: set text(size: 10.5pt)

= Obiettivo e impostazione

L'obiettivo della campagna è stato verificare se un agente di reinforcement learning, addestrato con vincoli espliciti, sia in grado di gestire una rete di distribuzione con forte penetrazione di rinnovabili rispettandone i limiti operativi, e se l'aggiornamento PID dei moltiplicatori di Lagrange @stooke2020pid offra un vantaggio rispetto alla classica ascesa duale. Come riferimento è stato adottato il controllo predittivo dell'ambiente gym-anm @henry2021gymanm, nelle varianti con previsione perfetta e costante.

La rete ANM6 comprende sei bus e sette dispositivi: un generatore di saldo, tre carichi, un impianto fotovoltaico da 30 MW, un impianto eolico da 50 MW e una batteria. L'azione, di dimensione sei, fissa il tetto di potenza attiva e il set-point di potenza reattiva dei due impianti rinnovabili e le potenze attiva e reattiva della batteria; il passo temporale è di 15 minuti e il fattore di sconto $gamma = 0.995$.

== Formulazione vincolata

Il problema è stato formulato come Constrained Markov Decision Process @altman1999cmdp. La reward contiene i soli termini energetici (curtailment, import ed export dalla rete, penalità sullo stato di carica), mentre le violazioni dei limiti di rete sono trattate come costi di vincolo normalizzati: lo sforamento massimo di tensione diviso per 0,01 pu ($c^V$), il sovraccarico massimo di linea diviso per 0,05 pu ($c^P$) e la frazione di capacità reattiva in uso ($c^Q$). Il problema risulta
$ max_pi EE_pi [sum_t gamma^t r_t] quad "s.t." quad EE_pi [overline(c)^k] <= d_k, quad k in {V, P, Q}, $ <eq:cmdp>
con $overline(c)^k$ costo medio sull'episodio e limiti $d = (1; 0.5; 0.1)$.

== Metodi a confronto

Tutti gli agenti di reinforcement learning sono stati addestrati con PPO @schulman2017ppo, con iperparametri comuni e normalizzazione di osservazioni e reward. Nelle varianti vincolate l'agente massimizza la reward penalizzata $tilde(r)_t = r_t - sum_k lambda_k c_t^k$, e i moltiplicatori sono aggiornati sull'errore $e_k = hat(c)_k - d_k$, dove $hat(c)_k$ è il costo medio della finestra di aggiornamento. L'ascesa duale a gradiente, con passo $eta = 0.01$, è definita da
$ lambda_k <- "clip"(lambda_k + eta e_k, 0, lambda_max), $ <eq:grad>
mentre il PID Lagrangiano tratta $lambda$ come uscita di un controllore:
$ I_k &<- "clip"(I_k + K_I e_k, 0, lambda_max), \
  lambda_k &= "clip"(K_P e_k + I_k + K_D max(0, overline(c)_k - overline(c)_k^"prev"), 0, lambda_max). $ <eq:pid>
Con $K_I = eta$ il termine integrale coincide con l'ascesa a gradiente; il PID si distingue quindi soltanto per i termini proporzionale e derivativo. L'integrale è limitato a $[0, lambda_max]$ per evitare il windup, e il termine derivativo è calcolato su una media mobile esponenziale del costo ($alpha = 0.1$), poiché sul costo grezzo di una singola finestra il termine $max(0, dot)$ introdurrebbe una deriva sistematica verso l'alto.

== Profili reali

Il banco di profili reali è stato costruito con passo di 15 minuti per i mesi da luglio a settembre, suddividendo i giorni in insiemi di training (365 giorni), validazione (60) e test (60) senza sovrapposizioni. I carichi derivano dalle misure di potenza attiva dei contatori ipin04, ipin07 e ipin02, riscalate in modo che il 99° percentile del training corrisponda a 5, 20 e 25 MW; il fotovoltaico deriva dai dati PVGIS di Padova (2005--2023), separati per anno; l'eolico dai dati SCADA di una turbina da 3,6 MW, riscalati a 50 MW. Poiché le fonti coprono periodi diversi, ogni giorno di episodio combina un giorno estratto da ciascuna fonte, con la conseguenza che le correlazioni tra condizioni meteorologiche e consumi non sono conservate.

== Protocollo di valutazione

Ciascuna politica è stata valutata in modo deterministico su cinque episodi di test da 3000 passi (circa 31 giorni), con gli stessi seed per tutti i metodi. Il training è stato eseguito sul cluster DEI con 500 000 passi per run. Le metriche riportate sono la reward gym-anm non scontata, comune a tutti i metodi, la frazione di passi con almeno una violazione, il sovraccarico massimo di linea e il curtailment. Si osserva che la soglia di violazione adottata ($10^(-6)$ pu) è molto severa e conta anche sforamenti trascurabili, come quelli dell'MPC dovuti all'approssimazione DC; la frazione di passi con violazioni va pertanto letta insieme al sovraccarico massimo.

= Evoluzione della campagna pilota

La campagna si è articolata in sei piloti, ciascuno dei quali modifica pochi parametri rispetto al precedente (@tab:piloti). Le prime iterazioni hanno messo in luce tre patologie, la cui diagnosi ha guidato le correzioni successive.

#figure(
  table(columns: (auto, 1fr, 1fr), align: (center, left, left),
    [Pilota], [Configurazione], [Esito sul test],
    [1], [$lambda$ a fine episodio; costo efficace $0.8 dot$ media $+ 0.2 dot$ picco; $K_P = 0.1$], [ANM6Easy: Lagrangiano $-318$. Reali: episodi di 1--4 passi (collasso)],
    [2], [$lambda$ ogni 2048 passi; penalità di collasso sull'orizzonte scontato; clip della reward a 1000], [Nessun collasso, ma violazioni nel 100% dei passi; $lambda_V, lambda_P$ saturi],
    [3], [Come 2, con $lambda$ a fine episodio e $lambda_max = 50$], [Peggioramento: $lambda$ saturo a 50],
    [4], [Come 1, con costo efficace pari alla sola media e derivativo su media mobile], [Due run su quattro collassano],
    [5], [Come 4, con fallback anti-collasso; tre seed], [Nessun collasso; risultati stabili; PID equivalente al gradiente],
    [6], [Come 5, con $K_P = 1$ e $lambda$ ogni 2048 passi], [Miglior risultato per entrambe le regole],
  ),
  caption: [Configurazioni ed esiti dei sei piloti (500 000 passi di training ciascuno).],
) <tab:piloti>

== Collasso deliberato del power flow

Quando il power flow non converge, gym-anm termina l'episodio con una penalità fissa. Con moltiplicatori elevati, il costo Lagrangiano atteso dei passi futuri supera tale penalità, e la politica ottima per la reward penalizzata consiste nel far divergere la rete al primo passo: nel pilota 1, sui profili reali, gli episodi di test sono durati da uno a quattro passi. Il tentativo di rendere il collasso più oneroso, imponendo una penalità pari almeno al costo peggiore sull'intero orizzonte scontato (piloti 2 e 3), ha eliminato il comportamento ma ha prodotto reward dell'ordine di $10^5$; si ritiene che tali valori dominino la varianza stimata dalla normalizzazione delle reward, rendendo trascurabili le differenze tra passi ordinari, sebbene questa ipotesi non sia stata verificata con un'ablazione dedicata.

La correzione adottata nel pilota 5 è di natura strutturale. Prima di ogni transizione lo stato del simulatore viene salvato; se l'azione provoca la divergenza del power flow, lo stato viene ripristinato e la transizione ripetuta con un'azione neutra (nessun curtailment, potenza reattiva nulla, batteria inattiva), applicando una penalità fissa. L'episodio prosegue, per cui il collasso non consente più di evitare i costi futuri. Nei piloti 5 e 6 nessun agente ha tentato azioni divergenti in test: il fallback non è intervenuto in alcuno dei 150 episodi valutati.

== Vincolo irraggiungibile e saturazione dei moltiplicatori

Nei primi tre piloti il costo usato per l'aggiornamento includeva per il 20% il picco dell'episodio. Poiché un solo passo con una violazione grave porta il picco a valori di 21--25, il costo efficace superava 4 anche con media nulla, cioè otto volte il limite $d_P = 0.5$. L'errore restava quindi positivo per l'intero training e i moltiplicatori saturavano con qualunque regola di aggiornamento. A ciò si aggiunge che i costi osservati in training risultano molto superiori a quelli di test, a causa dell'esplorazione stocastica di PPO. Dal pilota 4 il costo efficace coincide con la sola media.

== Equivalenza numerica tra PID e gradiente

Nel pilota 5, con $K_P = 0.1$, il termine proporzionale aggiungeva circa 0,1 a moltiplicatori dell'ordine di 5, mentre il termine integrale coincideva con il gradiente: le due regole hanno prodotto dinamiche di training e politiche finali indistinguibili. Nel pilota 6 il guadagno proporzionale è stato portato a 1 e l'aggiornamento è stato reso più frequente (ogni 2048 passi, 245 aggiornamenti in totale contro 100).

= Risultati

I risultati che seguono si riferiscono al pilota 6, con tre seed (1, 12, 123) per ciascuna regola di aggiornamento; il PPO non vincolato è quello del pilota 5, addestrato nelle medesime condizioni.

== Andamento del training

La @fig:reward riporta il return penalizzato per episodio di training. Il return cresce in modo monotono dopo una fase iniziale di peggioramento, durante la quale i moltiplicatori aumentano più rapidamente di quanto la politica riduca le violazioni. Il valore assoluto non è confrontabile tra le due regole, poiché dipende dai moltiplicatori stessi: il PID, che mantiene $lambda_P$ più elevato, presenta un return più basso pur ottenendo, come si vedrà, prestazioni di test migliori sui profili reali.

#figure(
  image("figure/reward_training.pdf", width: 100%),
  caption: [Return penalizzato per episodio di training (5000 passi), media su tre seed; la banda indica minimo e massimo.],
) <fig:reward>

L'evoluzione dei moltiplicatori è riportata in @fig:lambda. Il PID porta $lambda_P$ al valore massimo già nelle prime fasi, per effetto del termine proporzionale, e lo riduce quando il costo diminuisce; il gradiente cresce invece gradualmente. Sui profili ANM6Easy le due regole convergono allo stesso valore ($lambda_P approx 6.7$), mentre sui profili reali entrambe restano prossime al massimo, segno che il vincolo sulle linee rimane attivo per tutto il training. Il vincolo di tensione risulta soddisfatto in entrambi i casi e $lambda_V$ tende a zero.

#figure(
  image("figure/lambda.pdf", width: 100%),
  caption: [Evoluzione dei moltiplicatori di Lagrange nel pilota 6, media su tre seed; la linea punteggiata indica $lambda_max = 10$.],
) <fig:lambda>

La @fig:costo mostra il costo medio sulle linee per finestra di aggiornamento. Sui profili ANM6Easy il costo scende al di sotto del limite dopo circa 200 000 passi; sui profili reali si riduce da circa 9 a circa 1,1 ma resta al di sopra del limite al termine del training, il che indica che 500 000 passi non sono sufficienti a soddisfare il vincolo.

#figure(
  image("figure/costo_training.pdf", width: 100%),
  caption: [Costo medio di sovraccarico delle linee per finestra di 2048 passi durante il training (scala logaritmica), media su tre seed.],
) <fig:costo>

#figure(
  table(columns: 5, align: (left, left, right, right, right),
    [Profili], [Regola], [$overline(c)^P$ medio], [$overline(c)^P$ ultimo quarto], [Eccesso medio V+P+Q],
    [Reali], [Gradiente], [3,09], [1,18], [3,08],
    [Reali], [PID], [*2,87*], [*1,12*], [*2,89*],
    [ANM6Easy], [Gradiente], [*1,84*], [*0,15*], [*1,87*],
    [ANM6Easy], [PID], [1,94], [0,19], [1,97],
  ),
  caption: [Costi di vincolo durante il training (pilota 6, media su tre seed e 245 finestre di aggiornamento).],
) <tab:training>

Come riassunto in @tab:training, sui profili reali il PID viola meno anche durante l'apprendimento, con un eccesso medio sui limiti inferiore di circa il 6%; sui profili ANM6Easy, dove il vincolo viene soddisfatto, il gradiente risulta leggermente migliore.

== Risultati di test

La @fig:test e le @tab:test e @tab:test-anm6 confrontano i cinque metodi sul test. I Lagrangiani riducono la reward negativa di uno o due ordini di grandezza rispetto al PPO non vincolato e azzerano le violazioni di tensione. Sui profili ANM6Easy violano in meno passi di entrambi gli MPC, sebbene con sforamenti più ampi; sui profili reali restano a circa il doppio dei passi con violazioni dell'MPC con previsione perfetta.

#figure(
  image("figure/risultati_test.pdf", width: 100%),
  caption: [Reward gym-anm (in valore assoluto, scala logaritmica) e frazione di passi con violazioni sul test; metodi RL su tre seed per cinque episodi, MPC su cinque episodi.],
) <fig:test>

#figure(
  table(columns: 5, align: (left, right, right, right, right),
    [Metodo], [Reward], [Sovracc. max (pu)], [Viol. tensione], [Curtailment (MWh)],
    [MPC perfect], [$-1136 plus.minus 299$], [0,168], [0%], [5837],
    [MPC constant], [$-1357 plus.minus 345$], [0,170], [0%], [6433],
    [PPO], [$-62 253 plus.minus 4877$], [0,761], [57,5%], [6086],
    [PPO Lag. gradiente], [$-2834 plus.minus 278$], [0,235], [0%], [5621],
    [PPO Lag. PID], [$bold(-2206 plus.minus 358)$], [0,221], [0%], [9008],
  ),
  caption: [Risultati di test del pilota 6 sui profili reali (media e deviazione standard su quindici episodi per i metodi RL, su cinque per l'MPC).],
) <tab:test>

#figure(
  table(columns: 5, align: (left, right, right, right, right),
    [Metodo], [Reward], [Sovracc. max (pu)], [Viol. tensione], [Curtailment (MWh)],
    [MPC perfect], [$-89 plus.minus 0.4$], [0,001], [0%], [6547],
    [MPC constant], [$-1891 plus.minus 8.5$], [0,077], [0%], [7208],
    [PPO], [$-63 519 plus.minus 13 025$], [0,683], [17,9%], [6548],
    [PPO Lag. gradiente], [$bold(-306 plus.minus 9)$], [0,037], [0%], [7898],
    [PPO Lag. PID], [$-325 plus.minus 6$], [0,038], [0%], [8252],
  ),
  caption: [Risultati di test del pilota 6 sui profili ANM6Easy (media e deviazione standard su quindici episodi per i metodi RL, su cinque per l'MPC).],
) <tab:test-anm6>

Il confronto tra le due regole va letto anche seed per seed (@tab:seed). Sui profili reali il peggior seed del PID ottiene una reward superiore al miglior seed del gradiente, per cui la differenza non è attribuibile alla variabilità dell'addestramento; si nota tuttavia che il PID ottiene tale risultato tagliando una quantità maggiore di produzione rinnovabile (9008 MWh contro 5621). Sui profili ANM6Easy l'ordine si inverte, con un margine più contenuto.

#figure(
  table(columns: 5, align: (left, left, right, right, right),
    [Profili], [Regola], [Seed 1], [Seed 12], [Seed 123],
    [Reali], [Gradiente], [$-2656$], [$-2954$], [$-2892$],
    [Reali], [PID], [$-2292$], [$-2339$], [$-1986$],
    [ANM6Easy], [Gradiente], [$-297$], [$-312$], [$-308$],
    [ANM6Easy], [PID], [$-330$], [$-318$], [$-326$],
  ),
  caption: [Reward di test per seed (media su cinque episodi), pilota 6.],
) <tab:seed>

= Discussione e sviluppi

I risultati indicano che il PID Lagrangiano offre un vantaggio solo quando il vincolo rimane attivo durante l'addestramento. Le due regole tendono infatti allo stesso equilibrio, il moltiplicatore per cui il costo atteso eguaglia il limite, e se entrambe lo raggiungono producono la stessa politica; il PID ne modifica il percorso, reagendo immediatamente all'errore anziché attenderne l'accumulo. Sui profili reali, dove il costo sulle linee resta al di sopra del limite per l'intero training, questa reattività si traduce in un miglioramento coerente su tutti i seed; sui profili ANM6Easy, dove il vincolo viene soddisfatto, la stessa reattività porta il moltiplicatore al massimo nelle fasi iniziali e rende la politica lievemente più conservativa del necessario.

Il divario rispetto all'MPC con previsione perfetta resta significativo sui profili reali (circa 1,9 volte in termini di reward). Va tuttavia considerato che tale controllore dispone di un modello esatto della rete e della conoscenza esatta del futuro, e rappresenta pertanto un limite superiore; rispetto all'MPC con previsione costante, sui profili ANM6Easy, i Lagrangiani risultano migliori sia in reward sia in frequenza delle violazioni.

Le principali limitazioni sono la durata ridotta del training, il numero contenuto di seed, l'ampiezza limitata del banco di carichi di test (tre--cinque giorni per nodo) e la severità della metrica di violazione. Gli sviluppi previsti sono:
+ una campagna completa con la configurazione del pilota 6, con cinque seed per metodo e 3 milioni di passi di training su entrambi gli insiemi di profili;
+ un'ablazione dei guadagni del PID e della frequenza di aggiornamento dei moltiplicatori;
+ la verifica, mediante reward non normalizzata, dell'ipotesi formulata sui piloti 2 e 3;
+ l'introduzione di una metrica di violazione con tolleranza, da affiancare a quella attuale.

#bibliography("riferimenti.bib")
