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
  *{caption}*
  #text(size: 7pt, table(columns: ({columns}), inset: 3pt,
    table.header({header}),
    {body}
  ))
]
"""


def overload_report(groups, csv_path):
    """Write worst events and return Typst tables for dataset/method groups."""
    sections = []
    csv_rows = []
    for dataset, method, paths in groups:
        paths = sorted(paths)
        if not paths:
            raise ValueError(f"No per-branch evaluation data for {dataset}, {method}")
        counts, severity, branches, events = zip(*(read_run(path) for path in paths))
        for run_events in events:
            csv_rows.extend((dataset, method, *event) for event in run_events)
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

    tables = ["""== Sovraccarichi per ramo sul test

Un'occorrenza indica un ramo sopra il limite nominale in un intervallo di 15 minuti.
Gli istanti contano una volta anche quando sono coinvolti più rami.
Le fasce contano le occorrenze per eccesso percentuale rispetto al limite.
I percentili e le medie di coda usano solo i sovraccarichi.
Per più seed i valori sono media ± deviazione standard tra seed.
Le statistiche di magnitudine usano i seed in cui si verificano sovraccarichi.
"""]
    for dataset in dict.fromkeys(section[0] for section in sections):
        counts_rows, bins_rows, severity_rows, branch_rows = [], [], [], []
        for name, method, n, counts, severity, ranked, summaries in sections:
            if name != dataset:
                continue
            label = f"{method} ({n})"
            counts_rows.append([label, *counts[:6]])
            bins_rows.append([label, *counts[6:]])
            severity_rows.append([label, *(_format(values) for values in zip(*severity))])
            for rank, branch in enumerate(ranked, start=1):
                count, p95, maximum = zip(*summaries[branch])
                branch_rows.append([
                    method, rank, branch, _format(count, int(n > 1)), _format(p95), _format(maximum)
                ])
        tables.extend([
            _table(["Metodo (run)", "Istanti", "Tot.", "%", "Occ.", "Tot.", "%"],
                   counts_rows, f"{dataset}. Frequenza dei sovraccarichi"),
            _table(["Metodo (run)", "0–5%", "5–10%", "10–20%", ">20%"],
                   bins_rows, f"{dataset}. Occorrenze per fascia di sovraccarico"),
            _table(["Metodo (run)", "P90", "P95", "Max", "Media top 10%", "Media top 5%"],
                   severity_rows, f"{dataset}. Magnitudine del sovraccarico (%)"),
            _table(["Metodo", "Pos.", "Ramo", "Occ.", "P95 (%)", "Max (%)"], branch_rows,
                   f"{dataset}. Classifica dei rami per occorrenze"),
        ])
    return "\n".join(tables)
