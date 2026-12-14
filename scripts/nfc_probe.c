/* NFC normalisation probe. Dumps `u_nfc` output for every line of the input file
 * so scripts/tokenizer_check.sh can compare it against Python's unicodedata.
 *
 * Why a probe and not an Ionic program: `u_nfc` is `static` inside the runtime
 * TU, reachable only by including that file (the same route scripts/rcprobe.c
 * and scripts/lowrankprobe.c take). The tokenizer is a C component, and testing
 * it through a language that cannot call it directly would test the wrong layer.
 *
 * Input:  one test string per line, as UTF-8, on stdin.
 * Output: one line per input, as UTF-8, the normalised form. A literal newline
 *         inside a result would be ambiguous, so results are escaped:
 *           \\  -> \\\\      \n -> \\n      \t -> \\t      \r -> \\r
 *         and a leading "U+" is impossible in real text, so the Python side
 *         unescapes rather than the C side printing raw bytes.
 */
#include "ionic_model_runtime.c"

#include <stdio.h>
#include <string.h>

int main(void) {
    char line[4096];
    while (fgets(line, sizeof(line), stdin)) {
        size_t n = strlen(line);
        if (n && line[n - 1] == '\n') line[--n] = '\0';
        char *out = u_nfc(line);
        for (const char *p = out; *p; p++) {
            switch (*p) {
                case '\\': fputs("\\\\", stdout); break;
                case '\n': fputs("\\n", stdout); break;
                case '\t': fputs("\\t", stdout); break;
                case '\r': fputs("\\r", stdout); break;
                default:   fputc(*p, stdout); break;
            }
        }
        fputc('\n', stdout);
        free(out);
    }
    return 0;
}
