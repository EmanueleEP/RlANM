"""Generate the comparison report for campaigns 8 and 9.

The DEI template always adds a title page: compile with --pages 2- to drop it.

Run from gym-anm-exp: ../.env/bin/python ../report/confronto_campagna8.py
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from branch_overload import overload_report

RESULTS = Path("results")
OUT = Path(__file__).resolve().parent / "confronto_campagne_8_9.typ"
FIGURE = OUT.parent / "figure" / "potenza_scambiata.pdf"
STEPS_PER_DAY = 96
# Line loading classes (max over lines of S/S_max - 1) for the severity ranking.
LOADING_EDGES = (0.0, 0.05, 0.10, 0.20)
DATASETS = {
    "simbench": {"mpc": "mpc/simbench_profiles", "old": "pilot7/simbench_profiles",
                 "a": "pilot8/pilot8_simbench", "noexp": "pilot9/pilot9_simbench_noexp", "b": "pilot8/pilot8_simbench_tf",
                 "c": "pilot8/pilot8_bcp_w1", "d": "pilot8/pilot8_bcp_wlam"},
    "dei": {"mpc": "mpc/real_profiles", "old": "pilot6/real_profiles",
            "a": "pilot8/pilot8_dei", "noexp": "pilot9/pilot9_dei_noexp", "c": "pilot8/pilot8_dei_bcp_w1", "d": "pilot8/pilot8_dei_bcp_wlam"},
}


def stats(pattern):
    seeds = []
    for path in sorted(glob.glob(str(RESULTS / pattern / "evaluation/eval_results.json"))):
        ep = json.load(open(path))["episodes"]
        seeds.append([np.mean([e["reward"] for e in ep]),
                      np.mean([e["p_constraint_cost_mean"] for e in ep]),
                      100 * np.mean([e["any_violation_frac"] for e in ep]),
                      np.mean([e["curtailment_total_mwh"] for e in ep]),
                      np.mean([e["slack_import_total_mwh"] for e in ep]),
                      np.mean([e["slack_export_total_mwh"] for e in ep])])
    if not seeds:
        raise FileNotFoundError(pattern)
    seeds = np.array(seeds)
    return {"n": len(seeds), "mean": seeds.mean(0), "std": seeds.std(0)}


def type_stats(pattern):
    seeds = []
    for path in sorted(glob.glob(str(RESULTS / pattern / "evaluation/eval_results.json"))):
        ep = json.load(open(path))["episodes"]
        seeds.append([100 * np.mean([e[k] for e in ep]) for k in
                      ("v_violation_frac", "p_violation_frac", "q_violation_frac")]
                     + [np.mean([e[k] for e in ep]) for k in
                        ("v_constraint_cost_mean", "p_constraint_cost_mean", "q_constraint_cost_mean")])
    seeds = np.array(seeds)
    return {"n": len(seeds), "mean": seeds.mean(0), "std": seeds.std(0)}


def type_table():
    rows = []
    for key, name in (("simbench", "SimBench"), ("dei", "DEI")):
        d = DATASETS[key]
        for label, pattern in (("MPC, 7 giorni precedenti", f"{d['mpc']}/daily_D7_N32"),
                               ("Lagrangiano, gradiente", f"{d['a']}/lagrangian/seed_*"),
                               ("Lagrangiano, PID", f"{d['a']}/lagrangian_pid/seed_*"),
                               ("PPO, penalità tarata (0, 9, 1)", f"{d['d']}/bcp/seed_*"),
                               ("PPO, penalità uniforme (1, 1, 1)", f"{d['c']}/bcp/seed_*"),
                               ("PPO standard gym-anm", f"{d['a']}/original/seed_*")):
            t = type_stats(pattern)
            pm = lambda i, digits: fmt(t["mean"][i], digits) + (
                f" ± {fmt(t['std'][i], digits)}" if t["n"] > 1 else "")
            cells = [f"{name}, {label}", fmt(t["mean"][0], 1) + " %", fmt(t["mean"][1], 1) + " %",
                     fmt(t["mean"][2], 1) + " %", pm(3, 2), pm(4, 2), pm(5, 2)]
            if label == "PPO standard gym-anm":
                cells[1:] = ["—"] * 6
            rows.append(", ".join(f"[{c}]" for c in cells))
    header = ("[*Metodo*], [*Tensione*], [*Linee / P*], [*Reattiva*], "
              "[*$overline(c)_V$ (≤ 1)*], [*$overline(c)_P$ (≤ 0,5)*], [*$overline(c)_Q$ (≤ 0,1)*]")
    body = ",\n    ".join(rows)
    return f"""#figure(
  text(size: 9pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    {header},
    {body},
  )),
  caption: [Le prime tre colonne indicano quanto spesso si verifica ciascun tipo di violazione. Uno stesso passo può comparire in più colonne. Le ultime tre riportano i costi medi dei vincoli e le soglie di riferimento. Per i Lagrangiani, il costo di reattiva misura la frazione di capacità utilizzata.],
)
"""


def load_steps(pattern):
    """Per-step series (evaluation/steps.npz) of every run matching pattern."""
    paths = sorted(glob.glob(str(RESULTS / pattern / "evaluation/steps.npz")))
    if not paths:
        raise FileNotFoundError(pattern)
    return [dict(np.load(p)) for p in paths]


def severity_stats(pattern):
    seeds = []
    for s in load_steps(pattern):
        over = s["branch_loading_max"] - 1.0
        edges = (-np.inf,) + LOADING_EDGES + (np.inf,)
        seeds.append([100 * np.mean((over > lo) & (over <= hi)) for lo, hi in zip(edges[:-1], edges[1:])]
                     + [100 * np.mean(s["v_violation_pu"] > 1e-6), 100 * max(0.0, over.max())])
    seeds = np.array(seeds)
    return {"n": len(seeds), "mean": seeds.mean(0), "std": seeds.std(0)}


def plot_loading_bands(by_dataset):
    """Show the fraction of all intervals in each band of worst-branch loading."""
    fig, axes = plt.subplots(2, 1, figsize=(7.3, 5), sharex=True, layout="constrained")
    colors = ("#efcf80", "#e79a45", "#c95735", "#8e2742")
    labels = ("0–5%", "5–10%", "10–20%", ">20%")
    for ax, (dataset, rows) in zip(axes, by_dataset.items()):
        methods, bins = zip(*rows)
        offsets = np.zeros(len(rows))
        for band, color, values in zip(labels, colors, np.asarray(bins).T):
            ax.barh(methods, values, height=0.65, left=offsets, color=color, label=band)
            offsets += values
        ax.set_title(dataset, loc="left")
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.25)
        ax.tick_params(labelsize=9)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=4,
                   frameon=False, title="Superamento del limite")
    axes[-1].set_xlabel("% di tutti gli intervalli da 15 minuti")
    fig.savefig(FIGURE.parent / "fasce_ramo_piu_carico.pdf")
    plt.close(fig)


def severity_table():
    by_dataset = {}
    rows = []
    for key, name in (("simbench", "SimBench"), ("dei", "DEI")):
        d = DATASETS[key]
        bands = []
        by_dataset[name] = bands
        for label, pattern in (("MPC, previsioni perfette", f"{d['mpc']}/perfect_N32"),
                               ("MPC, 7 giorni precedenti", f"{d['mpc']}/daily_D7_N32"),
                               ("Lagrangiano, gradiente", f"{d['a']}/lagrangian/seed_*"),
                               ("Lagrangiano, PID", f"{d['a']}/lagrangian_pid/seed_*"),
                               ("PPO, penalità tarata (0, 9, 1)", f"{d['d']}/bcp/seed_*"),
                               ("PPO, penalità uniforme (1, 1, 1)", f"{d['c']}/bcp/seed_*"),
                               ("PPO standard gym-anm", f"{d['a']}/original/seed_*")):
            t = severity_stats(pattern)
            bands.append((label, t["mean"][1:5]))
            pm = lambda i: fmt(t["mean"][i], 1) + (f" ± {fmt(t['std'][i], 1)}" if t["n"] > 1 else "")
            values = [pm(i) for i in range(7)]
            if label == "PPO standard gym-anm":
                values[5] = "—"
            rows.append(", ".join(f"[{c}]" for c in [f"{name}, {label}", *values]))
    plot_loading_bands(by_dataset)
    header = ("[*Metodo*], [*Nessun sovraccarico*], [*0–5 %*], [*5–10 %*], [*10–20 %*], [*> 20 %*], "
              "[*Tensione*], [*Sovraccarico max*]")
    body = ",\n    ".join(rows)
    return f"""#figure(
  text(size: 8pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right, right),
    {header},
    {body},
  )),
  caption: [Ogni quarto d’ora entra in una sola fascia, in base al ramo più sopra il limite. Un ramo al 112% del proprio limite ricade nella fascia 10–20%. L’ultima colonna mostra il massimo per run, mediato tra seed per RL.],
)
"""


def branch_overload_section():
    groups = []
    for key, name in (("simbench", "SimBench"), ("dei", "DEI")):
        d = DATASETS[key]
        patterns = []
        for tag, label in (("perfect_N32", "perfetto"), ("daily_D7_N32", "7 giorni"),
                           ("weekday_D4_N32", "4 settimane")):
            patterns.extend(((f"MPC {label}", f"{d['mpc']}/{tag}", 1),
                             (f"MPC {label}, costo Lagrangiano", f"{d['mpc']}/{tag}_lagcost", 1)))
        patterns.extend((
            ("Lagrangiano, gradiente", f"{d['a']}/lagrangian/seed_*", 5),
            ("Lagrangiano, PID", f"{d['a']}/lagrangian_pid/seed_*", 5),
            ("PPO, penalità tarata", f"{d['d']}/bcp/seed_*", 5),
            ("PPO, penalità uniforme", f"{d['c']}/bcp/seed_*", 5),
            ("PPO standard gym-anm", f"{d['a']}/original/seed_*", 1),
        ))
        reference_starts = None
        for method, label in (("lagrangian", "gradiente"), ("lagrangian_pid", "PID")):
            if "b" in d:
                patterns.append((f"Lagrangiano {label}, ora e giorno", f"{d['b']}/{method}/seed_*", 5))
            patterns.append((f"Lagrangiano {label}, export 0", f"{d['noexp']}/{method}/seed_*", 5))
        for label, pattern, expected in patterns:
            paths = sorted(RESULTS.glob(f"{pattern}/evaluation/steps.npz"))
            detailed = []
            for path in paths:
                with np.load(path, allow_pickle=False) as archive:
                    if "branch_loading" in archive.files:
                        episode = archive["episode"]
                        starts = archive["profile_t"][np.r_[True, episode[1:] != episode[:-1]]]
                        if reference_starts is None:
                            reference_starts = starts
                        elif not np.array_equal(starts, reference_starts):
                            raise ValueError(f"{path}: gli inizi degli episodi non coincidono per {name}")
                        detailed.append(path)
            if len(detailed) == expected:
                groups.append((name, label, detailed))
            else:
                print(f"Branch overload: {name}, {label}: {len(detailed)}/{expected} run disponibili")
    if not groups:
        return ""
    return overload_report(groups, OUT.parent / "sovraccarichi_top10.csv")


def lagcost_table(key, name):
    rows = []
    d = DATASETS[key]
    for tag, label in (("perfect_N32", "previsioni perfette"), ("daily_D7_N32", "7 giorni precedenti"),
                       ("weekday_D4_N32", "4 settimane precedenti")):
        rows.append(row(f"{name}, MPC, {label}, costo originale", stats(f"{d['mpc']}/{tag}"), mpc=True))
        rows.append(row(f"{name}, MPC, {label}, costo del Lagrangiano", stats(f"{d['mpc']}/{tag}_lagcost"),
                        bold=True, mpc=True))
    for method, label in (("lagrangian", "gradiente"), ("lagrangian_pid", "PID")):
        rows.append(row(f"{name}, Lagrangiano {label}, export 0,1", stats(f"{d['a']}/{method}/seed_*")))
        if glob.glob(str(RESULTS / d["noexp"] / method / "seed_*/evaluation/eval_results.json")):
            rows.append(row(f"{name}, Lagrangiano {label}, export 0", stats(f"{d['noexp']}/{method}/seed_*"),
                            bold=True))
    return table(rows, f"Test {name}. Per MPC si confrontano due funzioni obiettivo con la stessa previsione. "
                       "Per i Lagrangiani si confrontano agenti addestrati con peso dell’export pari a 0,1 oppure a zero. "
                       "Il costo originale dell’MPC remunera l’export quanto costa l’import. "
                       "Il costo del Lagrangiano pesa taglio e import con 1 e l’export con 0,1 per MWh.")


def power_figure():
    methods = (("MPC, 7 giorni precedenti", "{mpc}/daily_D7_N32", "#257de0"),
               ("Lagrangiano, gradiente", "{a}/lagrangian/seed_*", "#f47230"),
               ("Lagrangiano, PID", "{a}/lagrangian_pid/seed_*", "#00b894"),
               ("PPO, penalità tarata", "{d}/bcp/seed_*", "#f2a600"))
    fig, axes = plt.subplots(2, len(methods), figsize=(11, 5.2), sharex=True, sharey=True)
    hours = np.arange(STEPS_PER_DAY) / 4

    def profile(pattern):
        steps = load_steps(pattern)
        tod = np.concatenate([s["profile_t"] for s in steps]) % STEPS_PER_DAY
        p = np.concatenate([s["slack_p_mw"] for s in steps])
        return (np.array([p[tod == k].mean() for k in range(STEPS_PER_DAY)]),
                np.array([p[tod == k].std() for k in range(STEPS_PER_DAY)]))

    for r, (key, name) in enumerate((("simbench", "SimBench"), ("dei", "DEI"))):
        ref, _ = profile(DATASETS[key]["mpc"] + "/perfect_N32")
        for c, (label, pattern, color) in enumerate(methods):
            ax = axes[r, c]
            mean, std = profile(pattern.format(**DATASETS[key]))
            ax.axhline(0, color="#666666", lw=0.8)
            ax.fill_between(hours, mean - std, mean + std, color=color, alpha=0.25, lw=0)
            ax.plot(hours, ref, color="#191919", lw=1.2, ls="--", label="MPC, previsioni perfette")
            ax.plot(hours, mean, color=color, lw=2, label="media ± dev. std")
            ax.set_xticks([0, 6, 12, 18, 24])
            ax.grid(alpha=0.25, lw=0.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if r == 0:
                ax.set_title(label, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{name}\nP scambiata (MW)")
            if r == 1:
                ax.set_xlabel("ora del giorno")
    axes[0, 0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.text(0.995, 0.5, "> 0 import, < 0 export", rotation=90, va="center", ha="right", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0, 0.985, 1))
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE)
    return f"""#figure(
  image("figure/{FIGURE.name}", width: 100%),
  caption: [Potenza scambiata con la rete esterna nel corso della giornata (test): media e banda ± deviazione standard su tutti i giorni e, per l'RL, su tutti i seed; in tratteggio l'MPC con previsioni perfette.],
)
"""


def fmt(x, digits=0):
    return f"{x:,.{digits}f}".replace(",", ".") if digits == 0 else f"{x:.{digits}f}".replace(".", ",")


def row(label, s, bold=False, mpc=False, standard=False):
    reward, cp, viol, curtail, imported, exported = s["mean"]
    rew = fmt(reward) + (f" ± {fmt(s['std'][0])}" if s["n"] > 1 else "")
    cp_txt = fmt(cp, 2) + (f" ± {fmt(s['std'][1], 2)}" if s["n"] > 1 else "")
    metrics = [cp_txt, fmt(viol, 1) + " %", fmt(curtail), fmt(imported), fmt(exported)]
    if standard:
        metrics = ["—"] * len(metrics)
    cells = [label, "–" if mpc else str(s["n"]), rew, *metrics]
    if bold:
        cells = [f"*{c}*" for c in cells]
    return ", ".join(f"[{c}]" for c in cells)


def table(rows, caption):
    header = ("[*Metodo*], [*Seed*], [*Reward*], [*Costo linee*], "
              "[*Passi violati*], [*Taglio*], [*Import*], [*Export*]")
    body = ",\n    ".join(rows)
    return f"""#figure(
  text(size: 9pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, right, right, right, right, right, right),
    {header},
    {body},
  )),
  caption: [{caption} Energia tagliata, importata ed esportata in MWh per episodio.],
)
"""


def main_table(key, name):
    d = DATASETS[key]
    rows = [row("MPC, previsioni perfette (riferimento ideale)", stats(f"{d['mpc']}/perfect_N32"), mpc=True),
            row("MPC, previsioni dai 7 giorni precedenti", stats(f"{d['mpc']}/daily_D7_N32"), mpc=True),
            row("MPC, previsioni dalle 4 settimane precedenti (stesso giorno)",
                stats(f"{d['mpc']}/weekday_D4_N32"), mpc=True),
            row("PPO Lagrangiano, gradiente", stats(f"{d['a']}/lagrangian/seed_*"), bold=True),
            row("PPO Lagrangiano, PID", stats(f"{d['a']}/lagrangian_pid/seed_*"), bold=True),
            row("PPO, penalità fissa tarata (0, 9, 1)", stats(f"{d['d']}/bcp/seed_*")),
            row("PPO, penalità fissa uniforme (1, 1, 1)", stats(f"{d['c']}/bcp/seed_*")),
            row("PPO standard gym-anm", stats(f"{d['a']}/original/seed_*"), standard=True)]
    return table(rows, f"Test {name}. Le righe MPC mostrano quanto cambia il controllo con le previsioni. "
                       "Le righe PPO confrontano penalità di training adattive e fisse. "
                       "Tutti i modelli RL sono stati addestrati per 2 milioni di passi.")


def length_table():
    rows = []
    for key, name in (("simbench", "SimBench"), ("dei", "DEI")):
        d = DATASETS[key]
        for method, label in (("lagrangian", "gradiente"), ("lagrangian_pid", "PID")):
            rows.append(row(f"{name}, {label}, 500 mila passi", stats(f"{d['old']}/{method}/seed_*")))
            rows.append(row(f"{name}, {label}, 2 milioni di passi", stats(f"{d['a']}/{method}/seed_*"), bold=True))
    return table(rows, "Come cambiano reward, violazioni e scambi di energia passando da 500 mila a 2 milioni di passi di training? Il confronto è tra run dello stesso metodo e dataset.")


def time_table():
    d = DATASETS["simbench"]
    rows = []
    for method, label in (("lagrangian", "gradiente"), ("lagrangian_pid", "PID")):
        rows.append(row(f"{label}, solo ora del giorno", stats(f"{d['a']}/{method}/seed_*")))
        rows.append(row(f"{label}, ora e giorno della settimana", stats(f"{d['b']}/{method}/seed_*"), bold=True))
    return table(rows, "Su SimBench confrontiamo le versioni che osservano solo l’ora con quelle che osservano anche il giorno della settimana. Entrambe sono addestrate per 2 milioni di passi.")


DOC = """#import "@local/dei-report:0.1.0": *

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

{simbench}

== DEI

{dei}

= Campagne 6–8 — Cosa cambia nel training

== Durata del training

{length}

== Informazione temporale

{time}

= Campagna 8 — Sicurezza operativa

== Tipi di violazione

{types}

== Ramo più carico

#figure(
  image("figure/fasce_ramo_piu_carico.pdf", width: 100%),
  caption: [Frequenza per fascia di gravità. Ogni intervallo è classificato usando il ramo
  più carico. La lunghezza totale della barra indica la quota di tutti gli intervalli
  con almeno un sovraccarico. La parte fino al 100% corrisponde agli intervalli senza sovraccarico.],
)

{severity}

== Profilo di scambio

{power}

= Campagne 8 e 9 — Penalità sull’export

== SimBench

{lagcost_simbench}

#pagebreak(weak: true)

== DEI

{lagcost_dei}

#pagebreak(weak: true)

{branch_overload}
"""


if __name__ == "__main__":
    OUT.write_text(DOC.format(simbench=main_table("simbench", "SimBench"), dei=main_table("dei", "DEI"),
                              length=length_table(), time=time_table(),
                              types=type_table(), severity=severity_table(),
                              power=power_figure(),
                              lagcost_simbench=lagcost_table("simbench", "SimBench"),
                              lagcost_dei=lagcost_table("dei", "DEI"),
                              branch_overload=branch_overload_section()))
    print(f"Written {OUT}; compile with: typst compile --pages 2- {OUT.name}")
