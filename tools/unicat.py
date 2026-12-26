#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser
"""unicat.py: writes src/unicat.h, the character classes Qwen's pretokenizer splits by,
and the tables of the NFC that comes before it.

    python3 tools/unicat.py > src/unicat.h

Letters (\\p{L}), marks (\\p{M}), numbers (\\p{N}) and white space (\\s) as Hugging Face's
tokenizers sees them. Its regex engine runs on Unicode 14.0: probing tokenizers 0.21 with
every code point (2026-12-23) gave Python's unicodedata 14.0.0 classes exactly, except that
U+001C..U+001F are not white space there.

Its NFC (the normalizer of every Qwen tokenizer) runs on Unicode 9.0's tables, its
unicode-normalization-alignments crate's: probing it with every mark and every character
with canonical parts (2026-12-24) gave unicodedata 14.0.0's data exactly but for the marks
in LATE, added in 10.0 to 14.0 and class 0 there, and U+11938 (13.0), which it does not
compose. Pure stdlib; refuses another Unicode version, since the tables would then cut or
compose some text unlike Hugging Face."""
import sys
import unicodedata

if unicodedata.unidata_version != "14.0.0":
    raise SystemExit(f"unicodedata is {unicodedata.unidata_version}: run this with a Python on Unicode 14.0.0 (3.11)")

def cls(cp):
    c = chr(cp)
    cat = unicodedata.category(c)[0]
    if cat in "LMN":
        return cat
    if c.isspace() and not 0x1C <= cp <= 0x1F:
        return "S"
    return None

ranges = []
for cp in range(0x110000):
    if 0xD800 <= cp <= 0xDFFF:
        continue
    k = cls(cp)
    if not k:
        continue
    if ranges and ranges[-1][1] == cp - 1 and ranges[-1][2] == k:
        ranges[-1][1] = cp
    else:
        ranges.append([cp, cp, k])

out = sys.stdout
out.write("/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */\n")
out.write("/* unicat.h: written by tools/unicat.py, do not edit. The classes Qwen's pretokenizer splits\n"
          " * by, as Hugging Face's tokenizers sees them (Unicode 14.0): one entry a range of code points,\n"
          " * {first, last << 2 | class}, sorted. A code point in no range is UC_O, other. */\n")
out.write("#pragma once\n#include <stdint.h>\n\n")
out.write("enum { UC_L, UC_M, UC_N, UC_S, UC_O };   /* letter, mark, number, white space, other */\n\n")
out.write(f"static const uint32_t uc_ranges[{len(ranges)}][2] = {{\n")
names = {"L": "UC_L", "M": "UC_M", "N": "UC_N", "S": "UC_S"}
line = "\t"
for lo, hi, k in ranges:
    item = f"{{0x{lo:x}, 0x{hi:x} << 2 | {names[k]}}}, "
    if len(line) + len(item) > 116:
        out.write(line.rstrip() + "\n")
        line = "\t"
    line += item
out.write(line.rstrip() + "\n};\n")

# ── NFC ──────────────────────────────────────────────────────────────────────
LATE = [(0x07FD, 0x07FD), (0x0898, 0x089F), (0x08CA, 0x08D3), (0x09FE, 0x09FE), (0x0C3C, 0x0C3C),
        (0x0D3B, 0x0D3C), (0x0EBA, 0x0EBA), (0x1715, 0x1715), (0x1ABF, 0x1ACE), (0x1DF6, 0x1DFA),
        (0xA82C, 0xA82C), (0x10D24, 0x10D27), (0x10EAB, 0x10EAC), (0x10F46, 0x10F50), (0x10F82, 0x10F85),
        (0x11070, 0x11070), (0x1133B, 0x1133B), (0x1145E, 0x1145E), (0x11839, 0x1183A), (0x1193D, 0x1193E),
        (0x11943, 0x11943), (0x119E0, 0x119E0), (0x11A34, 0x11A34), (0x11A47, 0x11A47), (0x11A99, 0x11A99),
        (0x11D42, 0x11D42), (0x11D44, 0x11D45), (0x11D97, 0x11D97), (0x16FF0, 0x16FF1), (0x1E130, 0x1E136),
        (0x1E2AE, 0x1E2AE), (0x1E2EC, 0x1E2EF)]
LATE_PARTS = {0x11938}

def ccc(cp):
    return 0 if any(lo <= cp <= hi for lo, hi in LATE) else unicodedata.combining(chr(cp))

def u8(cp):
    return len(chr(cp).encode("utf-8"))

dec = {}   # code point -> (first part, second part or 0, 1 if NFC leaves it in parts)
for cp in range(0x110000):
    if 0xD800 <= cp <= 0xDFFF or cp in LATE_PARTS:
        continue
    d = unicodedata.decomposition(chr(cp))
    if not d or d.startswith("<"):
        continue
    p = [int(x, 16) for x in d.split()]
    apart = len(p) == 1 or unicodedata.normalize("NFC", "".join(map(chr, p))) != chr(cp)
    dec[cp] = (p[0], p[1] if len(p) > 1 else 0, int(apart))

# what the C side counts on: parts and code points in 18 bits, second parts never in parts
# themselves, composites and their first parts starters, a composite no longer than its
# parts, a character's full parts at most 3 code points from 2 bytes (U+01D5) and 3x its
# bytes (U+1D1C0), Hangul reckoned, not listed
for cp, (a, b, apart) in dec.items():
    assert cp < 1 << 18 and a < 1 << 18 and b not in dec and not 0xAC00 <= cp <= 0xD7A3
    full = unicodedata.normalize("NFD", chr(cp))
    assert len(full) * 2 <= u8(cp) * 3 and len(full.encode("utf-8")) <= 3 * u8(cp)
    if b and not apart:
        assert ccc(cp) == 0 and ccc(a) == 0 and u8(cp) <= u8(a) + u8(b)

cps = sorted(dec)
runs = []   # (first code point, its first entry)
for k, cp in enumerate(cps):
    if not k or cps[k - 1] != cp - 1:
        runs.append((cp, k))
seconds = [0] + sorted({b for _, b, _ in dec.values() if b})
slot = {b: i for i, b in enumerate(seconds)}
assert len(seconds) < 128 and len(cps) < 1 << 12
composed = sorted((k for k, cp in enumerate(cps) if dec[cp][1] and not dec[cp][2]),
                  key=lambda k: (dec[cps[k]][0], slot[dec[cps[k]][1]]))
keys = [(dec[cps[k]][0], dec[cps[k]][1]) for k in composed]
assert len(set(keys)) == len(keys)

classes = []   # [first, last, class]
for cp in range(0x110000):
    c = 0 if 0xD800 <= cp <= 0xDFFF else ccc(cp)
    if not c:
        continue
    if classes and classes[-1][1] == cp - 1 and classes[-1][2] == c:
        classes[-1][1] = cp
    else:
        classes.append([cp, cp, c])
assert all(lo < 1 << 17 and hi - lo < 128 for lo, hi, _ in classes)

def table(decl, items):
    out.write(f"{decl} = {{\n")
    line = "\t"
    for item in items:
        if len(line) + len(item) + 2 > 116:
            out.write(line.rstrip() + "\n")
            line = "\t"
        line += item + ", "
    out.write(line.rstrip() + "\n};\n")

out.write("\n/* NFC as Hugging Face runs it before a Qwen model's cut, on Unicode 9.0's tables. uc_ccc: the\n"
          " * combining classes, {first | (last - first) << 17 | class << 24}, sorted; a code point in none\n"
          " * is 0. uc_nfd: each character's canonical parts, one level, in code point order: {first part\n"
          " * | the second's slot in uc_nfd_b << 18 (0: none) | 1 << 25 if NFC leaves it in parts};\n"
          " * uc_nfd_runs, a run of consecutive code points each: {first | its first entry << 18}.\n"
          " * uc_nfc: the entries NFC composes, by first part, then second. Hangul is reckoned, not listed */\n")
table(f"static const uint32_t uc_ccc[{len(classes)}]",
      [f"0x{lo | (hi - lo) << 17 | c << 24:x}" for lo, hi, c in classes])
table(f"static const uint32_t uc_nfd_runs[{len(runs)}]", [f"0x{cp | k << 18:x}" for cp, k in runs])
table(f"static const uint32_t uc_nfd[{len(cps)}]",
      [f"0x{dec[cp][0] | slot[dec[cp][1]] << 18 | dec[cp][2] << 25:x}" for cp in cps])
table(f"static const uint32_t uc_nfd_b[{len(seconds)}]", [f"0x{b:x}" for b in seconds])
table(f"static const uint16_t uc_nfc[{len(composed)}]", [str(k) for k in composed])
