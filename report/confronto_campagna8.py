"""Write report/confronto_campagna8.typ with the comparison tables of campaign 8.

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
OUT = Path(__file__).resolve().parent / "confronto_campagna8.typ"
FIGURE = OUT.parent / "figure" / "potenza_scambiata.pdf"
STEPS_PER_DAY = 96
# Line loading classes (max over lines of S/S_max - 1) for the severity ranking.
LOADING_EDGES = (0.0, 0.05, 0.10, 0.20)
P_LIMIT = 0.5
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
                               ("PPO, penalità non tarata (1, 1, 1)", f"{d['c']}/bcp/seed_*"),
                               ("PPO originale", f"{d['a']}/original/seed_*")):
            t = type_stats(pattern)
            pm = lambda i, digits: fmt(t["mean"][i], digits) + (
                f" ± {fmt(t['std'][i], digits)}" if t["n"] > 1 else "")
            cells = [f"{name}, {label}", fmt(t["mean"][0], 1) + " %", fmt(t["mean"][1], 1) + " %",
                     fmt(t["mean"][2], 1) + " %", pm(3, 2), pm(4, 2), pm(5, 2)]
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
  caption: [Violazioni per tipo (test): percentuale di passi con violazione di tensione, di potenza attiva o sovraccarico di linea, e di potenza reattiva; costi medi dei tre vincoli con i rispettivi limiti. Per l'RL media ± deviazione standard tra i 5 seed. Per i metodi Lagrangiani $overline(c)_Q$ è la frazione media della capacità reattiva utilizzata.],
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
                     + [100 * np.mean(s["v_violation_pu"] > 1e-6), 100 * over.max()])
    seeds = np.array(seeds)
    return {"n": len(seeds), "mean": seeds.mean(0), "std": seeds.std(0)}


def severity_table():
    rows = []
    for key, name in (("simbench", "SimBench"), ("dei", "DEI")):
        d = DATASETS[key]
        for label, pattern in (("MPC, previsioni perfette", f"{d['mpc']}/perfect_N32"),
                               ("MPC, 7 giorni precedenti", f"{d['mpc']}/daily_D7_N32"),
                               ("Lagrangiano, gradiente", f"{d['a']}/lagrangian/seed_*"),
                               ("Lagrangiano, PID", f"{d['a']}/lagrangian_pid/seed_*"),
                               ("PPO, penalità tarata (0, 9, 1)", f"{d['d']}/bcp/seed_*"),
                               ("PPO, penalità non tarata (1, 1, 1)", f"{d['c']}/bcp/seed_*"),
                               ("PPO originale", f"{d['a']}/original/seed_*")):
            t = severity_stats(pattern)
            pm = lambda i: fmt(t["mean"][i], 1) + (f" ± {fmt(t['std'][i], 1)}" if t["n"] > 1 else "")
            rows.append(", ".join(f"[{c}]" for c in [f"{name}, {label}"] + [pm(i) for i in range(7)]))
    header = ("[*Metodo*], [*Nessun sovraccarico*], [*0–5 %*], [*5–10 %*], [*10–20 %*], [*> 20 %*], "
              "[*Tensione*], [*Sovraccarico max*]")
    body = ",\n    ".join(rows)
    return f"""#figure(
  text(size: 8pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right, right),
    {header},
    {body},
  )),
  caption: [Gravità delle violazioni (test): percentuale di passi per classe di sovraccarico della linea più carica ($max_b S_b \\/ S_(max,b) - 1$), percentuale di passi con violazione di tensione e sovraccarico massimo osservato (%). Per l'RL media ± deviazione standard tra i seed.],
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
            ("PPO, penalità non tarata", f"{d['c']}/bcp/seed_*", 5),
            ("PPO originale", f"{d['a']}/original/seed_*", 1),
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


def lagcost_table():
    rows = []
    for key, name in (("simbench", "SimBench"), ("dei", "DEI")):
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
    return table(rows, "Effetto della penalità sull'energia esportata (test). Il costo originale dell'MPC "
                       "remunera l'export quanto costa l'import; il costo del Lagrangiano pesa taglio e import "
                       "con 1 e l'export con 0,1 per MWh.")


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


def row(label, s, bold=False, mpc=False):
    reward, cp, viol, curtail, imported, exported = s["mean"]
    rew = fmt(reward) + (f" ± {fmt(s['std'][0])}" if s["n"] > 1 else "")
    ok = "sì" if cp <= P_LIMIT else "no"
    cp_txt = fmt(cp, 2) + (f" ± {fmt(s['std'][1], 2)}" if s["n"] > 1 else "")
    cells = [label, "–" if mpc else str(s["n"]), rew, cp_txt, ok, fmt(viol, 1) + " %", fmt(curtail), fmt(imported), fmt(exported)]
    if bold:
        cells = [f"*{c}*" for c in cells]
    return ", ".join(f"[{c}]" for c in cells)


def table(rows, caption):
    header = ("[*Metodo*], [*Seed*], [*Reward*], [*$overline(c)_P$*], [*Vincolo*], "
              "[*Violazioni*], [*Tagliata*], [*Importata*], [*Esportata*]")
    body = ",\n    ".join(rows)
    return f"""#figure(
  text(size: 9pt, table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, right, right, center, right, right, right, right),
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
            row("PPO, penalità fissa non tarata (1, 1, 1)", stats(f"{d['c']}/bcp/seed_*")),
            row("PPO originale (senza vincoli)", stats(f"{d['a']}/original/seed_*"))]
    return table(rows, f"Confronto tra i metodi sul test {name} (2 milioni di passi per l'RL).")


def length_table():
    rows = []
    for key, name in (("simbench", "SimBench"), ("dei", "DEI")):
        d = DATASETS[key]
        for method, label in (("lagrangian", "gradiente"), ("lagrangian_pid", "PID")):
            rows.append(row(f"{name}, {label}, 500 mila passi", stats(f"{d['old']}/{method}/seed_*")))
            rows.append(row(f"{name}, {label}, 2 milioni di passi", stats(f"{d['a']}/{method}/seed_*"), bold=True))
    return table(rows, "Effetto della durata del training sui metodi Lagrangiani (test).")


def time_table():
    d = DATASETS["simbench"]
    rows = []
    for method, label in (("lagrangian", "gradiente"), ("lagrangian_pid", "PID")):
        rows.append(row(f"{label}, solo ora del giorno", stats(f"{d['a']}/{method}/seed_*")))
        rows.append(row(f"{label}, ora e giorno della settimana", stats(f"{d['b']}/{method}/seed_*"), bold=True))
    return table(rows, "Effetto dell'informazione temporale nell'osservazione (test SimBench, 2 milioni di passi).")


DOC = """#import "@local/dei-report:0.1.0": *

#show: dei-report.with(
  titolo: [Confronto tra MPC e PPO vincolato: campagna 8],
  autore: "Emanuele Pase",
  indice: false,
  capitoli: false,
)

#show table.cell: set par(justify: false)

{simbench}

{dei}

{length}

{time}

{types}

{severity}

{power}

{lagcost}

{branch_overload}
"""


if __name__ == "__main__":
    OUT.write_text(DOC.format(simbench=main_table("simbench", "SimBench"), dei=main_table("dei", "DEI"),
                              length=length_table(), time=time_table(),
                              types=type_table(), severity=severity_table(),
                              power=power_figure(), lagcost=lagcost_table(),
                              branch_overload=branch_overload_section()))
    print(f"Written {OUT}; compile with: typst compile --pages 2- {OUT.name}")
