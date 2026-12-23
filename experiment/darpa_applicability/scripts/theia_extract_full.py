#!/usr/bin/env python3
"""theia_extract_full.py (v2, fixes '_Stream' has no attribute 'seekable')
usage: python3 theia_extract_full.py out.csv ta1-theia-e3-official-6r.json.tar.gz
Streams the .tar.gz without unpacking; one CSV row per SUBJECT_* record."""
import sys, tarfile, json, csv
out, arc = sys.argv[1], sys.argv[2]
def un(x):
    while isinstance(x, dict) and len(x) == 1: x = next(iter(x.values()))
    return x
cols = ["uuid","type","cid","parentSubject","ppid","startTimestampNanos","cmdLine","name","path","cwd","member","line_no"]
n = k = 0
with open(out, "w", newline="") as fo, tarfile.open(arc, "r|gz") as tf:
    w = csv.writer(fo); w.writerow(cols)
    for m in tf:
        if not m.isfile(): continue
        f = tf.extractfile(m); ln = 0
        for rb in f:                                   # iterate raw bytes, no TextIOWrapper
            ln += 1; n += 1
            if b"Subject" not in rb: continue
            try: rec = json.loads(rb.decode("utf-8", "replace"))
            except Exception: continue
            dat = rec.get("datum", {}); key = next((x for x in dat if x.endswith(".Subject")), None)
            if key is None: continue
            s = dat[key]; pr = un(s.get("properties")); pr = pr if isinstance(pr, dict) else {}
            w.writerow([un(s.get("uuid")), un(s.get("type")), un(s.get("cid")), un(s.get("parentSubject")),
                        pr.get("ppid"), un(s.get("startTimestampNanos")), un(s.get("cmdLine")),
                        pr.get("name"), pr.get("path"), pr.get("cwd"), m.name, ln]); k += 1
        print(f"done {m.name}: {n:,} lines read, {k:,} subjects", flush=True)
print("TOTAL subjects", k)
