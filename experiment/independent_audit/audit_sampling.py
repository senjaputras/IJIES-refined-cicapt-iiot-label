#!/usr/bin/env python3
"""Reproduce the final 64-case MOE 20% audit sample (IJIES Section 5.3).

The historical largest draw and shuffle are retained internally to preserve
archived case IDs and selections. Only the MOE 20% map is written.
Uses the process-level outputs of tree_reconstruction.py. Python 3.10+;
standard library only. Specific to the reported CICAPT-IIoT capture.
"""
import argparse
import bisect
import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261201
Z = 1.645
FIELDS = ["case_id", "group", "construct", "pid", "ppid", "reference_pid",
          "selection_unit", "official_label", "refined_label", "sampling_rank"]


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        dialect = csv.Sniffer().sniff(f.readline(), delimiters=",;")
        f.seek(0)
        return list(csv.DictReader(f, delimiter=dialect.delimiter))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cochran(population, moe):
    n0 = Z**2 * 0.5 * 0.5 / moe**2
    return math.ceil(population * n0 / (population + n0 - 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--reconstruction-dir", type=Path, default=here.parent / "tree-out")
    parser.add_argument("--out", type=Path, default=here / "sampling_results")
    args = parser.parse_args()
    base = args.reconstruction_dir
    processes = read_rows(base / "process_labels.csv")
    promoted = read_rows(base / "promoted_processes.csv")
    ghosts = read_rows(base / "ghost_decisions.csv")
    # Preserve historical input ordering. The seeded sample depends on it.
    by_pid = {int(row["pid"]): row for row in processes}
    pid_counts = Counter(int(row["pid"]) for row in processes)
    require(len(processes) == 12444, "Unexpected process frame.")
    anchors = sorted(int(row["pid"]) for row in processes if row["label_official"] == "1")
    rejected_parents = {int(row["ghost_pid"]) for row in ghosts
                        if row["accepted"].lower() == "false"}
    benign = [row for row in processes if row["label_official"] == row["label_corrected"] == "0"]
    rejected = defaultdict(list)
    for row in benign:
        if int(row["ppid"]) in rejected_parents:
            rejected[int(row["ppid"])].append(int(row["pid"]))
    matched_exe = {row["exe"] for row in promoted}
    controls = [int(row["pid"]) for row in benign if row["exe"] in matched_exe
                and int(row["ppid"]) not in rejected]
    pools = {
        "P1": [int(row["pid"]) for row in promoted if row["exe"] == "/usr/bin/base64"],
        "P2a": [int(row["pid"]) for row in promoted if int(row["ppid"]) == 59438],
        "P2b": [int(row["pid"]) for row in promoted if int(row["ppid"]) == 64561],
    }
    used = set(sum(pools.values(), []))
    rare = [row for row in promoted if int(row["pid"]) not in used]
    for construct, executable in [("P3", "/usr/bin/cp"), ("P4", "/usr/bin/grep"),
                                  ("P5", "/usr/bin/uname")]:
        pools[construct] = [int(row["pid"]) for row in rare if row["exe"] == executable]
    require([len(pools[k]) for k in ("P1","P2a","P2b","P3","P4","P5")] ==
            [45,2554,4449,2,1,1], "Unexpected recovered populations.")
    require(len(promoted) == 7052 and len(set(sum(pools.values(), []))) == 7052,
            "Recovered process frame mismatch.")
    require(len(rejected) == 433 and sum(map(len, rejected.values())) == 1139
            and len(controls) == 159, "Unexpected rejected/control populations.")
    sizes = {}
    for moe in (10, 20):
        n2 = cochran(7003, moe/100)
        n2a = round(n2 * len(pools["P2a"]) / 7003)
        sizes[moe] = dict(P1=10, P2a=n2a, P2b=n2-n2a, P3=2, P4=1, P5=1,
                          REJECTED=cochran(len(rejected), moe/100),
                          BENIGN_CONTROL=cochran(len(controls), moe/100))
    rng = random.Random(SEED)
    cases = []

    def add(pid, stratum, rank, unit=None):
        require(pid_counts[pid] == 1, f"Ambiguous selected PID: {pid}")
        row = by_pid[pid]
        ppid = int(row["ppid"])
        i = bisect.bisect_left(anchors, ppid)
        cases.append(dict(group="RECOVERED" if stratum.startswith("P") else stratum,
                          construct=("P2" if stratum.startswith("P2") else stratum)
                          if stratum.startswith("P") else "-",
                          pid=pid, ppid=ppid, reference_pid=anchors[i-1] if i else "",
                          selection_unit=pid if unit is None else unit,
                          official_label=row["label_official"],
                          refined_label=row["label_corrected"],
                          moe20=rank<=sizes[20][stratum], sampling_rank=rank))

    # Draw the largest scenario first; smaller scenarios use nested prefixes.
    for stratum in ("P1","P2a","P2b","P3","P4","P5"):
        selected = (rng.sample(pools[stratum], sizes[10][stratum])
                    if stratum in ("P1","P2a","P2b") else pools[stratum])
        for rank, pid in enumerate(selected, 1):
            add(pid, stratum, rank)
    families = rng.sample(sorted(rejected), sizes[10]["REJECTED"])
    for rank, family in enumerate(families, 1):
        add(rng.choice(rejected[family]), "REJECTED", rank, family)
    for rank, pid in enumerate(rng.sample(controls, sizes[10]["BENIGN_CONTROL"]), 1):
        add(pid, "BENIGN_CONTROL", rank)
    require(len(cases) == len({row["pid"] for row in cases}) == 189,
            "Duplicate or missing targets.")
    rng.shuffle(cases)
    for i, row in enumerate(cases, 1):
        row["case_id"] = f"CASE-{i:03d}"
    chosen = [row for row in cases if row["moe20"]]
    require(len(chosen) == 64, "Sample-size mismatch.")
    require(Counter(row["group"] for row in chosen) ==
            {"RECOVERED": 31, "REJECTED": 17, "BENIGN_CONTROL": 16},
            "Unexpected group allocation.")
    folder = args.out / "MOE_20"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "PRIVATE_CASE_MAP.csv"
    # Keep the submitted auditor responses and case map untouched.
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(chosen)
    print(f"MOE 20%: {len(chosen)} cases; {dict(Counter(r['group'] for r in chosen))}")
    print(f"Output: {target}")


if __name__ == "__main__":
    main()
