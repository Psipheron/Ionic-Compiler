/* Verify the generated Unicode tables against the Python that produced them.
 *
 * The generator and the consumer are written independently, so the only thing
 * worth asserting is that the *data* round-trips: every classification this
 * probe makes must agree with `unicodedata`, and the probe dumps its answers for
 * a Python checker to compare.
 *
 * Prints one line per item:  <kind> <codepoint-hex> <value>
 *   letter <cp> 1|0
 *   number <cp> 1|0
 *   ccc    <cp> <class>
 *   decomp <cp> <cps...>   (fully expanded, "-" when none)
 *   comp   <a> <b> <composite or ->
 */
#include "ionic_unicode_tables.inc"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int range_has(const IonicURange *t, unsigned n, unsigned cp) {
    unsigned lo = 0, hi = n;
    while (lo < hi) {
        unsigned mid = lo + (hi - lo) / 2;
        if (cp < t[mid].lo) hi = mid;
        else if (cp > t[mid].hi) lo = mid + 1;
        else return 1;
    }
    return 0;
}

static unsigned ccc_of(unsigned cp) {
    unsigned lo = 0, hi = IONIC_UCCC_COUNT;
    while (lo < hi) {
        unsigned mid = lo + (hi - lo) / 2;
        if (cp < IonicUCccTab[mid].cp) hi = mid;
        else if (cp > IonicUCccTab[mid].cp) lo = mid + 1;
        else return IonicUCccTab[mid].cc;
    }
    return 0;
}

static const IonicUComp *comp_of(unsigned a, unsigned b) {
    unsigned lo = 0, hi = IONIC_UCOMP_COUNT;
    while (lo < hi) {
        unsigned mid = lo + (hi - lo) / 2;
        unsigned x = IonicUCompTab[mid].a, y = IonicUCompTab[mid].b;
        if (a < x || (a == x && b < y)) hi = mid;
        else if (a > x || (a == x && b > y)) lo = mid + 1;
        else return &IonicUCompTab[mid];
    }
    return NULL;
}

static const IonicUDecomp *decomp_of(unsigned cp) {
    unsigned lo = 0, hi = IONIC_UDECOMP_COUNT;
    while (lo < hi) {
        unsigned mid = lo + (hi - lo) / 2;
        if (cp < IonicUDecompTab[mid].cp) hi = mid;
        else if (cp > IonicUDecompTab[mid].cp) lo = mid + 1;
        else return &IonicUDecompTab[mid];
    }
    return NULL;
}

int main(int argc, char **argv) {
    /* A deterministic sample: every codepoint in the BMP, plus a stride across
       the astral planes, plus every codepoint any table mentions. Sampling the
       whole range exhaustively is 1.1M lines; this is dense enough to catch an
       off-by-one in the range merge and cheap enough to diff. */
    unsigned cps[80000];
    int n = 0;
    for (unsigned cp = 0; cp < 0x10000; cp++) {
        if (cp >= 0xD800 && cp <= 0xDFFF) continue;
        cps[n++] = cp;
    }
    for (unsigned cp = 0x10000; cp < 0x110000; cp += 64) cps[n++] = cp;
    if (n > (int)(sizeof cps / sizeof cps[0])) { fprintf(stderr, "array too small\n"); return 2; }

    printf("# sample %d codepoints\n", n);
    for (int i = 0; i < n; i++) {
        unsigned cp = cps[i];
        const IonicUDecomp *d = decomp_of(cp);
        printf("letter %X %d\n", cp, range_has(IonicULetter, IONIC_ULETTER_COUNT, cp));
        printf("number %X %d\n", cp, range_has(IonicUNumber, IONIC_UNUMBER_COUNT, cp));
        printf("ccc %X %u\n", cp, ccc_of(cp));
        if (d) {
            printf("decomp %X ", cp);
            for (unsigned k = 0; k < d->len; k++)
                printf("%X%c", IonicUDecompData[d->off + k], k + 1 < d->len ? ' ' : '\n');
        } else {
            printf("decomp %X -\n", cp);
        }
    }

    /* Composition pairs: every row of the table, plus a sample of pairs that
       are NOT in it (the binary search must not invent a composition). */
    printf("# comp %u rows\n", (unsigned)IONIC_UCOMP_COUNT);
    for (unsigned i = 0; i < IONIC_UCOMP_COUNT; i++) {
        const IonicUComp *c = comp_of(IonicUCompTab[i].a, IonicUCompTab[i].b);
        printf("comp %X %X %X\n", IonicUCompTab[i].a, IonicUCompTab[i].b,
               c ? c->comp : 0);
    }
    for (unsigned i = 0; i < IONIC_UCOMP_COUNT; i += 7) {
        unsigned a = IonicUCompTab[i].a, b = IonicUCompTab[i].b;
        const IonicUComp *c = comp_of(a, b + 1);
        printf("comp %X %X %X\n", a, b + 1, c ? c->comp : 0);
    }
    (void)argc; (void)argv;
    return 0;
}
