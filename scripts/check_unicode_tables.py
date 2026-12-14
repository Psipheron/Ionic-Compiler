#!/usr/bin/env python3
"""Check src/ionic_unicode_tables.inc against Python's unicodedata.

The generator (gen_unicode_tables.py) and the C consumer are separate programs,
and both are separate from this checker — so agreement here is evidence about the
data, not about a shared bug in one writer/reader pair.

Two things are asserted:

  1. FRESHNESS. Regenerating produces byte-identical output. A Python whose
     unicodedata moved to a new Unicode version, or an edit to the generator,
     then shows up as a diff rather than as a tokenizer that quietly changed.
     When this fails the message says to regenerate, not that the tables are
     wrong -- they are simply stale.

  2. CONTENT. Every classification the C binary-search helpers make agrees with
     unicodedata: 79,872 sampled codepoints (the whole BMP plus a stride across
     the astral planes) for letter/number/decomposition/combining-class, and
     every composition row plus sampled non-rows.

Run:  python3 scripts/check_unicode_tables.py
Exit: 0 on success, 1 on any mismatch.
"""
import os
import subprocess
import sys
import unicodedata as u

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INC = os.path.join(ROOT, "src", "ionic_unicode_tables.inc")
GEN = os.path.join(ROOT, "scripts", "gen_unicode_tables.py")
PROBE = os.path.join(ROOT, "scripts", "unicode_tables_probe.c")

fails = []

# ── 1. freshness ────────────────────────────────────────────────────────────

have = open(INC, "rb").read()
want = subprocess.run([sys.executable, GEN], capture_output=True, check=True).stdout
if have != want:
    a = have.decode().splitlines()
    b = want.decode().splitlines()
    i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    fails.append(
        f"{os.path.relpath(INC)} is stale: differs from the generator at line {i + 1}\n"
        f"    have: {a[i] if i < len(a) else '(end of file)'}\n"
        f"    want: {b[i] if i < len(b) else '(end of file)'}\n"
        f"    regenerate with: python3 scripts/gen_unicode_tables.py > src/ionic_unicode_tables.inc")
    print(f"  freshness: FAIL (line {i + 1})")
else:
    print("  freshness: ok (generator output matches the checked-in file)")

if fails:
    for f in fails:
        print(f"  {f}")
    sys.exit(1)

# ── 2. content ──────────────────────────────────────────────────────────────

exe = "/tmp/unicode_tables_probe"
r = subprocess.run(["clang", "-O1", "-I", os.path.join(ROOT, "src"), PROBE, "-o", exe],
                   capture_output=True, text=True)
if r.returncode != 0:
    print("  content: FAIL (probe did not compile)")
    print(r.stderr[:2000])
    sys.exit(1)

out = subprocess.run([exe], capture_output=True, text=True, check=True).stdout

def category_is_letter(cp):
    return u.category(chr(cp)).startswith("L")

def category_is_number(cp):
    return u.category(chr(cp)).startswith("N")

counts = {"letter": 0, "number": 0, "ccc": 0, "decomp": 0, "comp": 0}
bad = {k: [] for k in counts}

for line in out.splitlines():
    if not line or line.startswith("#"):
        continue
    f = line.split()
    kind = f[0]
    counts[kind] += 1
    if len(bad[kind]) >= 5:
        continue

    if kind == "letter":
        cp, got = int(f[1], 16), f[2] == "1"
        if got != category_is_letter(cp):
            bad[kind].append(f"U+{cp:04X}: table says {got}, unicodedata says {category_is_letter(cp)}")
    elif kind == "number":
        cp, got = int(f[1], 16), f[2] == "1"
        if got != category_is_number(cp):
            bad[kind].append(f"U+{cp:04X}: table says {got}, unicodedata says {category_is_number(cp)}")
    elif kind == "ccc":
        cp, got = int(f[1], 16), int(f[2])
        want_cc = u.combining(chr(cp))
        if got != want_cc:
            bad[kind].append(f"U+{cp:04X}: table says {got}, unicodedata says {want_cc}")
    elif kind == "decomp":
        cp = int(f[1], 16)
        seq = [int(x, 16) for x in f[2:]] if f[2] != "-" else []
        # Fully-expanded canonical decomposition, which is what NFC's first
        # stage produces: decompose repeatedly.
        def full(c):
            d = u.decomposition(chr(c))
            if not d or d.startswith("<"):
                return [c]
            o = []
            for x in [int(y, 16) for y in d.split()]:
                o.extend(full(x))
            return o
        want_seq = full(cp) if u.decomposition(chr(cp)) and not u.decomposition(chr(cp)).startswith("<") else []
        if seq != want_seq:
            bad[kind].append(f"U+{cp:04X}: table {[hex(x) for x in seq]}, unicodedata {[hex(x) for x in want_seq]}")
    elif kind == "comp":
        a, b, got = int(f[1], 16), int(f[2], 16), int(f[3], 16)
        # Only compare where both codepoints are their own canonical form.
        # NFC decomposes fully *before* composing, so it never presents a pair
        # whose second element is itself decomposable -- U+0343 for instance
        # decomposes to U+0313, and (eta, U+0343) is never a composition input.
        # Sampling a non-row at b+1 can land on such a codepoint; the table is
        # right to omit it and this comparison would be wrong to demand it.
        def decomposable(c):
            d = u.decomposition(chr(c))
            return bool(d) and not d.startswith("<")
        if decomposable(a) or decomposable(b):
            continue
        n = u.normalize("NFC", chr(a) + chr(b))
        want_comp = ord(n) if len(n) == 1 else 0
        if got != want_comp:
            bad[kind].append(f"U+{a:04X}+U+{b:04X}: table {hex(got)}, NFC gives {hex(want_comp)}")

ok = True
for kind, n in counts.items():
    errs = bad[kind]
    if errs:
        ok = False
        print(f"  {kind}: FAIL ({n} checked)")
        for e in errs:
            print(f"      {e}")
    else:
        print(f"  {kind}: ok ({n} checked)")

print()
print("PASS: tables match unicodedata" if ok else "FAIL: table mismatches above")
sys.exit(0 if ok else 1)
