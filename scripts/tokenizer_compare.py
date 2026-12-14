#!/usr/bin/env python3
"""Compare the runtime's tokenizer against Hugging Face's, string by string.

Called by scripts/tokenizer_check.sh with the tokenizer.json and the compiled
Ionic probe. For each corpus string this prints one line:

    OK   <repr>
    DIFF <repr> ids: ref=... got=...
    DIFF <repr> decode: ref=... got=...

so the shell can report a count without parsing anything richer.

Why the corpus looks the way it does
------------------------------------
The two pipelines (SentencePiece vs byte-level) differ on exactly the inputs
that are easy to generate by accident and hard to notice:

  * runs of spaces and indentation -- the split regex's whitespace branches
  * a newline inside a whitespace run -- branch 5's greedy `\\s*`
  * tabs -- whitespace that is not a space, so branch 2's optional prefix
    (`[^\\r\\n\\p{L}\\p{N}]`) matches it and branch 4 does not
  * contractions -- the only case-insensitive branch
  * digits, one at a time -- `\\p{N}`, not `\\p{N}+`
  * CJK / Cyrillic / Greek -- multi-byte UTF-8, so the byte map matters
  * emoji -- astral plane, four UTF-8 bytes per character
  * decomposed vs precomposed accents -- identical only if NFC runs

Random strings are included as well, because hand-picked cases test the cases
the author thought of, and the random ones test the rest.
"""
import json
import random
import string
import subprocess
import sys
import unicodedata as u

from tokenizers import Tokenizer

TOK_PATH = sys.argv[1]
PROBE = sys.argv[2]

REF = Tokenizer.from_file(TOK_PATH)
# Decoding through the reference is the only way to know what the *expected*
# text is: NFC is applied on the way in, so "e + combining acute" comes back as
# "é" and comparing against the raw input would report a false difference.
ref_decoder = Tokenizer.from_file(TOK_PATH)

CORPUS = [
    "Hello world",
    "hello",
    "The quick brown fox jumps over the lazy dog.",
    "def f(x):\n    return x + 1\n",
    "class A:\n\n    def b(self):\n        pass\n",
    "a  b   c    d",
    "     ",
    "\n\n\n",
    " \n \n ",
    "  leading and trailing   ",
    "tab\tseparated\tvalues",
    "mixed  \t \n  whitespace",
    "don't won't can't it's they're we've I'm I'll I'd",
    "I'M HERE AND THEY'LL KNOW",
    "12345 3.14159 -42 1e10",
    '{"json": [1, 2, 3], "nested": {"a": true}}',
    "https://example.com/a/b?c=d&e=f#frag",
    "# Markdown\n\n- a\n- b\n\n## Heading\n\ntext\n",
    "caf\u00e9 na\u00efve r\u00e9sum\u00e9",
    "cafe\u0301" " na" "i\u0308ve",          # decomposed: only equal if NFC runs
    "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8\u3067\u3059\u3002",
    "\u4e2d\u6587\u6d4b\u8bd5",
    "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440!",
    "\u03b1\u03b2\u03b3\u03b4\u03b5",
    "\u05e9\u05dc\u05d5\u05dd",
    "emoji \U0001F600 \U0001F4A9 test",
    "a" * 100,
    ("word " * 40).strip(),
    "  " + "x" * 50 + "  ",
    "What is 84 * 3 / 2?",
    "Tell me an interesting fact about the universe!",
    "Explain quantum computing in simple terms.",
    "Write a Python function that reverses a linked list.",
    "\u4f60\u597d\uff0c\u4e16\u754c\uff01",
    "\u3053\u3093\u306b\u3061\u306f",
    "print('hello')\n",
    "\n",
    " \n",
    "\t\n\t",
    "",
]

random.seed(20241214)
alphabet = (string.ascii_letters + string.digits +
            "  \n\t.,!?-_/()[]{}\"'`@#$%^&*+=<>|\\~:;" +
            "\u00e9\u00e8\u00fc\u00f1\u00e5\u00f8\u65e5\u672c\u8a9e\u4e2d\u6587" +
            "\u043f\u0440\u0438\u0432\u0435\u0442\u03b1\u03b2\u03b3\U0001F600")
for _ in range(250):
    CORPUS.append("".join(random.choice(alphabet)
                          for _ in range(random.randint(1, 100))))

fails = 0
checked = 0


def unescape(line: str) -> str:
    """Reverse the probe's escaping of backslash, newline, CR and tab.

    The probe emits `decoded=` on a single line, so it escapes those four
    characters; this undoes it. Order matters and mirrors the probe: the
    backslash escape is undone first (it was applied first), which is what
    makes a literal "\\n" in the text distinguishable from an escaped newline.
    """
    out = []
    i = 0
    while i < len(line):
        c = line[i]
        if c == "\\" and i + 1 < len(line):
            n = line[i + 1]
            if n == "n":
                out.append("\n"); i += 2; continue
            if n == "r":
                out.append("\r"); i += 2; continue
            if n == "t":
                out.append("\t"); i += 2; continue
            if n == "\\":
                out.append("\\"); i += 2; continue
        out.append(c)
        i += 1
    return "".join(out)


for text in CORPUS:
    expected = REF.encode(text).ids
    # What the reference says the decoded text is (NFC applied).
    expected_text = ref_decoder.decode(expected, skip_special_tokens=False)

    r = subprocess.run([PROBE, TOK_PATH, text], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"DIFF {text!r} probe exited {r.returncode}")
        fails += 1
        continue
    got_ids = None
    got_text = None
    for line in r.stdout.splitlines():
        if line.startswith("ids="):
            body = line[4:].strip()
            got_ids = [int(x) for x in body.split()] if body else []
        elif line.startswith("decoded="):
            got_text = unescape(line[8:])
    checked += 1

    if got_ids != expected:
        fails += 1
        # Show the first divergence, which is more useful than two full lists.
        d = next((k for k in range(min(len(got_ids or []), len(expected)))
                  if got_ids[k] != expected[k]), None)
        print(f"DIFF {text!r} ids: ref={expected[:12]} got={(got_ids or [])[:12]}"
              + (f" first-diff@{d}" if d is not None else ""))
        continue

    if got_text != expected_text:
        fails += 1
        print(f"DIFF {text!r} decode: ref={expected_text!r} got={got_text!r}")
        continue

    print(f"OK {text!r}")

sys.exit(0 if fails == 0 else 1)
