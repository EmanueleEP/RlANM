"""Summarize physical branch overloads from the shared evaluation step archives."""

import csv
from pathlib import Path

import numpy as np


LOADING_BOUNDS = (1.0, 1.05, 1.10, 1.20, np.inf)
CSV_COLUMNS = (
    "dataset", "method", "seed_or_run", "rank", "episode", "episode_step",
    "profile_t", "branch", "overload_pct", "top_5_pct",
)


def _severity(values):
    if not values.size:
        return [np.nan] * 5
    p90, p95 = np.percentile(values, [90, 95])
    top_10 = (len(values) + 9) // 10
    top_5 = (len(values) + 19) // 20
    return [p90, p95, values[0], values[:top_10].mean(), values[:top_5].mean()]


def read_run(path):
    """Return one run's counts, severity, branch summaries and worst events."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        ids = archive["branch_ids"]
        loading = archive["branch_loading"]
        maximum = archive["branch_loading_max"]
        episode = archive["episode"]
        profile = archive["profile_t"]
    if (
        loading.ndim != 2 or not loading.size
        or ids.shape != (loading.shape[1],) or len(np.unique(ids)) != len(ids)
        or any(x.shape != (len(loading),) for x in (maximum, episode, profile))
        or not np.isfinite(loading).all() or (loading < 0).any()
        or not np.allclose(loading.max(axis=1), maximum, atol=1e-10, rtol=1e-8)
    ):
        raise ValueError(f"{path}: inconsistent per-branch step data")
    overloaded = loading > 1
    time_count = np.count_nonzero(overloaded.any(axis=1))
    count = np.count_nonzero(overloaded)
    bins = [
        np.count_nonzero((loading > lo) & (loading <= hi))
        for lo, hi in zip(LOADING_BOUNDS, LOADING_BOUNDS[1:])
    ]
    if sum(bins) != count:
        raise ValueError(f"{path}: overload classes do not sum to the occurrence count")
    rows, cols = np.nonzero(overloaded)
    magnitude = 100 * (loading[rows, cols] - 1)
    order = np.argsort(-magnitude, kind="stable")
    severity = _severity(magnitude[order])

    branches = {}
    for col, branch in enumerate(ids.astype(str)):
        values = magnitude[order[cols[order] == col]]
        branches[branch] = [len(values), *_severity(values)[1:3]]

    episode_starts = np.maximum.accumulate(np.where(
        np.r_[True, episode[1:] != episode[:-1]], np.arange(len(episode)), 0
    ))
    run = path.parents[1].name
    events = [
        (run, rank, int(episode[rows[i]]), int(rows[i] - episode_starts[rows[i]] + 1),
         int(profile[rows[i]]), str(ids[cols[i]]), float(magnitude[i]),
         rank <= (count + 19) // 20)
        for rank, i in enumerate(order[:(count + 9) // 10], start=1)
    ]
    counts = [time_count, len(loading), 100 * time_count / len(loading),
              count, loading.size, 100 * count / loading.size, *bins]
    return counts, severity, branches, events


def _format(values, decimals=1):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return "—"
    result = f"{finite.mean():,.{decimals}f}"
    if finite.size > 1:
        result += f" ± {finite.std():,.{decimals}f}"
    return result.replace(",", " ").replace(".", ",")


def _table(headers, rows, caption):
    columns = ", ".join(["1fr", *["auto"] * (len(headers) - 1)])
    header = ", ".join(f"[*{name}*]" for name in headers)
    body = ",\n    ".join(
        "[" + "], [".join(map(str, row)) + "]" for row in rows
    )
    return f"""#block(breakable: true, width: 100%)[
  #set align(left)
  #set par(justify: false)
  *{caption}*
  #text(size: 7pt, table(columns: ({columns}), inset: 3pt,
    table.header({header}),
    {body}
  ))
]
"""


def overload_overview(values, output, labels):
    """Plot incidence and conditional severity on separate, aligned scales."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    height = 1.65 + 0.27 * len(labels)
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.3, height), layout="constrained")
    positions = np.arange(len(labels))
    for ax, metric, title, xlabel in zip(
        axes, (0, 1), ("Frequenza", "Gravità"),
        ("Coppie ramo–passo in sovraccarico\n(% di tutte le coppie)",
         "Superamento al P95\n(% del limite del ramo)"),
    ):
        for dataset, color, marker, offset in (
            ("SimBench", "#0072B2", "o", -0.15), ("DEI", "#D55E00", "D", 0.15)
        ):
            for y, method in enumerate(labels):
                observations = np.asarray(values.get((dataset, method), ([], []))[metric])
                observations = observations[np.isfinite(observations)]
                if observations.size:
                    uncertainty = observations.std() if observations.size > 1 else None
                    ax.errorbar(observations.mean(), y + offset, xerr=uncertainty,
                                fmt=marker, color=color, markersize=4, capsize=2)
            ax.plot([], [], marker, color=color, label=dataset, markersize=4)
        ax.set(title=title, xlabel=xlabel, xlim=(0, None))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.grid(axis="x", alpha=0.25)
        ax.tick_params(labelsize=9)
    axes[0].set_yticks(positions, list(labels.values()))
    axes[0].invert_yaxis()
    axes[1].legend(loc="upper right", frameon=False, fontsize=9)
    fig.savefig(output)
    plt.close(fig)


def overload_report(groups, csv_path):
    """Write worst events and return Typst tables for dataset/method groups."""
    sections = []
    csv_rows = []
    threshold_counts = {}
    overview_values = {}
    for dataset, method, paths in groups:
        paths = sorted(paths)
        if not paths:
            raise ValueError(f"No per-branch evaluation data for {dataset}, {method}")
        counts, severity, branches, events = zip(*(read_run(path) for path in paths))
        overview_values[dataset, method] = ([row[5] for row in counts], [row[1] for row in severity])
        for run_events in events:
            csv_rows.extend((dataset, method, *event) for event in run_events)
        # Sum disjoint bins within each run before calculating variability across seeds.
        threshold_counts[dataset, method] = [
            _format([sum(row[start:]) for row in counts], int(len(paths) > 1))
            for start in (7, 8, 9)
        ]
        count_cells = [
            _format(values, int(index in (2, 5) or len(paths) > 1))
            for index, values in enumerate(zip(*counts))
        ]
        if any(set(branches[0]) != set(run) for run in branches[1:]):
            raise ValueError(f"Branch IDs differ between runs for {dataset}, {method}")
        summaries = {branch: [run[branch] for run in branches] for branch in branches[0]}
        ranked = sorted(summaries, key=lambda branch: (
            -np.mean([row[0] for row in summaries[branch]]), branch
        ))
        sections.append((dataset, method, len(paths), count_cells, severity, ranked, summaries))

    with Path(csv_path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(csv_rows)

    figure = Path(csv_path).parent / "figure" / "frequenza_e_gravita.pdf"
    labels = {
        "MPC perfetto": "MPC perfetto",
        "MPC 7 giorni": "MPC · 7 giorni",
        "MPC 4 settimane": "MPC · 4 settimane",
        "Lagrangiano, gradiente": "Lagrangiano · gradiente",
        "Lagrangiano, PID": "Lagrangiano · PID",
        "PPO, penalità tarata": "PPO · penalità tarata",
        "PPO, penalità uniforme": "PPO · penalità uniforme",
        "PPO standard gym-anm": "PPO standard gym-anm",
    }
    overload_overview(overview_values, figure, labels)

    tables = ["""= Campagne 8 e 9 — Sovraccarichi per ramo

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
"""]
    aligned_labels = {
        "MPC 7 giorni, costo Lagrangiano": "MPC · 7 giorni",
        "MPC 4 settimane, costo Lagrangiano": "MPC · 4 settimane",
        "Lagrangiano, gradiente": "Lagrangiano · gradiente",
        "Lagrangiano, PID": "Lagrangiano · PID",
    }
    datasets = {dataset for dataset, _ in overview_values}
    if all((dataset, method) in overview_values for dataset in datasets for method in aligned_labels):
        aligned_figure = figure.with_name("frequenza_e_gravita_costo_allineato.pdf")
        overload_overview(overview_values, aligned_figure, aligned_labels)
        tables.append("""#pagebreak(weak: true)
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
""")
    rankings = []
    for dataset in dict.fromkeys(section[0] for section in sections):
        tables.append(f"== {dataset}")
        cumulative_rows = []
        counts_rows, bins_rows, severity_rows = [], [], []
        branch_rows = {"MPC": [], "RL": []}
        for name, method, n, counts, severity, ranked, summaries in sections:
            if name != dataset:
                continue
            label = f"{method} ({n})"
            counts_rows.append([label, counts[0], counts[2], counts[3], counts[5]])
            bins_rows.append([label, *counts[6:]])
            cumulative_rows.append([label, *threshold_counts[name, method]])
            severity_rows.append([label, *(_format(values) for values in zip(*severity))])
            for rank, branch in enumerate(ranked, start=1):
                count, p95, maximum = zip(*summaries[branch])
                family = "MPC" if method.startswith("MPC ") else "RL"
                branch_rows[family].append([
                    method, rank, branch, _format(count, int(n > 1)), _format(p95), _format(maximum)
                ])
        tables.extend([
            _table(["Metodo (run)", "Passi violati", "% passi", "Occorrenze", "% coppie"],
                   counts_rows, f"{dataset} — Frequenza dei sovraccarichi"),
            "#pagebreak(weak: true)",
            f"== {dataset} — Superamenti del limite",
            "Ogni occorrenza corrisponde a un ramo in un quarto d’ora. "
            "Un superamento del 12% conta sia sopra il 5% sia sopra il 10%. "
            "Nella tabella per fasce compare una sola volta, nella fascia 10–20%.",
            _table(["Metodo (run)", "> 5%", "> 10%", "> 20%"],
                   cumulative_rows, f"{dataset} — Occorrenze sopra ciascuna soglia"),
            _table(["Metodo (run)", "0–5%", "5–10%", "10–20%", ">20%"],
                   bins_rows, f"{dataset} — Occorrenze per fascia"),
            _table(["Metodo (run)", "P90", "P95", "Max", "Media peggior 10%", "Media peggior 5%"],
                   severity_rows, f"{dataset} — Magnitudine dei sovraccarichi (%)"),
        ])
        for family, rows in branch_rows.items():
            if rows:
                rankings.extend([
                    "#pagebreak(weak: true)",
                    f"== {dataset} — Classifica rami {family}",
                    _table(["Metodo", "Pos.", "Ramo", "Occ.", "P95 (%)", "Max (%)"],
                           rows, "Rami ordinati per numero di sovraccarichi"),
                ])
        tables.append("#pagebreak(weak: true)")
    return "\n".join([
        *tables[:-1],
        "#pagebreak(weak: true)",
        "= Appendice — Classifica dei singoli rami",
        "Per ciascun metodo i rami sono ordinati dal più al meno spesso sovraccarico.",
        *rankings[1:],
    ])
