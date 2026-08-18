"""
One-time discovery script: connect to WRDS and list what TAQ-like
libraries/tables you actually have access to.

Run this FIRST, before prepare_wrds_data.py. WRDS's TAQ product has
changed names/schemas over the years:
  - Classic TAQ (through ~2014): library 'taq', quote table 'cq_YYYYMMDD'
  - TAQ Millisecond (2015+): library 'taqmsec' or per-year 'taqm_YYYY',
    quote table 'complete_nbbo_YYYYMMDD'
Exact entitlements depend on your institution's subscription, so this
prints what's actually there instead of assuming.

Requires your own WRDS account. Running this prompts interactively for
your WRDS username and password (or uses a cached ~/.pgpass if you've set
one up before) — that login step has to happen on your end, not mine.

Usage:
  python wrds_explore.py
"""

import wrds

db = wrds.Connection()

print("=== Libraries with 'taq' in the name ===")
libs = [l for l in db.list_libraries() if "taq" in l.lower()]
for l in libs:
    print(" ", l)

if libs:
    for l in libs[:3]:
        print(f"\n=== Tables in '{l}' (first 20) ===")
        tables = db.list_tables(library=l)
        for t in tables[:20]:
            print(" ", t)

    for l in libs:
        tables = db.list_tables(library=l)
        candidates = [t for t in tables if "nbbo" in t.lower() or t.lower().startswith("cq_")]
        if candidates:
            print(f"\n=== Columns of {l}.{candidates[0]} ===")
            print(db.describe_table(library=l, table=candidates[0]))
            break
else:
    print("No 'taq' library found — list_libraries() output:")
    for l in db.list_libraries():
        print(" ", l)

db.close()
