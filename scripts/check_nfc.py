#!/usr/bin/env python3
"""Check the runtime's NFC against Python's unicodedata.

Compares `u_nfc` (via scripts/nfc_probe.c, which includes the runtime TU) with
`unicodedata.normalize('NFC', ...)` over a corpus built to hit each branch:

  * already-normal text (must be identity -- the common case, and the one where
    a wrong implementation is invisible)
  * precomposed forms that must stay put
  * base + one combining mark (composition)
  * base + several marks (ordering + the "blocked" composition rule)
  * marks deliberately out of canonical order (the ordering pass)
  * Hangul jamo (algorithmic composition, no table)
  * singleton decompositions and composition exclusions (must NOT recompose)
  * random sequences over the whole combining-class range
  * astral-plane codepoints

Comparing *bytes* rather than codepoints matters: a result that is
codepoint-equal but encoded differently would still break the byte-level BPE.

Run:  python3 scripts/check_nfc.py
Exit: 0 on success, 1 on any difference.
"""
import os
import random
import subprocess
import sys
import unicodedata as u

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBE = os.path.join(ROOT, "scripts", "nfc_probe.c")

# ── corpus ──────────────────────────────────────────────────────────────────

corpus = [
    "",
    "plain ascii",
    "café", "naïve", "Über", "résumé",
    "日本語", "中文测试", "한국어",
    "Привет", "αβγδε",
    "\U0001F600 emoji",
    # precomposed: must be identity
    "\u00e9", "\u00c5", "\u1e69", "\u212b",     # U+212B ANGSTROM SIGN -> NFC is U+00C5
    # base + mark
    "cafe\u0301", "n\u0308", "A\u030a",
    # base + several marks, in canonical order
    "a\u0301\u0302\u0303",
    "\u03b1\u0301\u0303\u0345",
    # marks out of canonical order (class 220 below, 230 above)
    "s\u0307\u0323", "s\u0323\u0307",
    "a\u0323\u0301", "a\u0301\u0323",
    # the blocked case: a mark that cannot compose because one before it stayed
    "\u0041\u030a\u0301",
    # Hangul: jamo must compose to syllables, and syllables stay put
    "\u1100\u1161", "\u1100\u1161\u11a8", "\uac00", "\ud55c\uad6d\uc5b4",
    # composition exclusions: U+0344 and the Hebrew presentation forms must not
    # be produced from their decompositions
    "\u0308\u0301", "\u05d0\u05b7", "\u05d0\u05b8",
    # singleton decomposition (U+2126 OHM SIGN -> U+03A9)
    "\u2126",
    # a realistic sentence mixing several cases
    "The café\u0301 menu — naïve résumé, 日本語 and 한국어.",
]

random.seed(20241214)
bases = [ord(c) for c in "aeiouncsAEIOU"]
# one mark from each interesting combining class
marks = [0x300, 0x301, 0x302, 0x303, 0x304, 0x307, 0x308, 0x30A,
         0x323, 0x327, 0x328, 0x32D, 0x345]
for _ in range(600):
    s = ""
    for _ in range(random.randint(1, 3)):
        s += chr(random.choice(bases))
        for _ in range(random.randint(1, 3)):
            s += chr(random.choice(marks))
    corpus.append(s)
# astral plane, including codepoints with decompositions (mathematical alphanumerics
# are *compatibility* only, so those must NOT decompose under NFC)
corpus += [chr(cp) for cp in (0x1D400, 0x1D7CE, 0x1F600, 0x20000, 0x2F800)]
corpus.append("\U0001D400\U0001F600 mixed")

# ── run the probe ───────────────────────────────────────────────────────────

exe = "/tmp/nfc_probe"
r = subprocess.run(["clang", "-O1", "-I", os.path.join(ROOT, "src"), PROBE,
                    "-o", exe, "-lm"], capture_output=True, text=True)
if r.returncode != 0:
    print("FAIL: probe did not compile")
    print(r.stderr[:4000])
    sys.exit(1)

# A newline in the corpus would desync the line-oriented probe. The probe
# escapes results, so compare on escaped forms consistently.
def esc(s):
    return (s.replace("\\", "\\\\").replace("\n", "\\n")
             .replace("\t", "\\t").replace("\r", "\\r"))

payload = "".join(line + "\n" for line in corpus)
out = subprocess.run([exe], input=payload, capture_output=True, text=True).stdout
got = out.split("\n")
if got and got[-1] == "":
    got.pop()
if len(got) != len(corpus):
    print(f"FAIL: probe returned {len(got)} lines for {len(corpus)} inputs")
    sys.exit(1)

bad = 0
for src, g in zip(corpus, got):
    want = esc(u.normalize("NFC", src))
    if g != want:
        bad += 1
        if bad <= 10:
            print(f"  MISMATCH {src!r}")
            print(f"    want {want!r}")
            print(f"    got  {g!r}")

print()
if bad:
    print(f"FAIL: {bad}/{len(corpus)} differ from unicodedata.normalize('NFC')")
    sys.exit(1)
print(f"PASS: {len(corpus)} strings match unicodedata.normalize('NFC')")
sys.exit(0)
