# Ionic Language Reference

Ionic is a statically-typed, curly-brace language for data science and AI workloads. It compiles to native ARM64 machine code for macOS (Mach-O) and Linux (ELF) — emitting object files directly, with no LLVM at runtime (an LLVM path exists as a legacy/debug backend) — and supports explicit hardware placement (`@cpu` / `@gpu`).

---

## Types

| Type | Description |
|------|-------------|
| `int64` | 64-bit signed integer |
| `float64` | 64-bit IEEE 754 double |
| `bool` | Boolean (`true` / `false`) |
| `string` | UTF-8 string (immutable value) |
| `tensor@cpu` | Tensor in the host memory pool (SRAM) |
| `tensor@gpu` | Tensor in the accelerator memory pool (VRAM) |
| `model` | Opaque ML model handle |
| `[T]` | Dynamic array of element type T |
| `void` | No return value |
| `StructName` | User-defined struct |

---

## Variables

```ionic
let x = 42;               // immutable int64 (type inferred)
mut y = 3.14;             // mutable float64
let name: string = "hi";  // explicit type annotation
```

`let` variables cannot be reassigned. `mut` variables can.

A name may be bound again in the *same* scope: the later binding takes over and
the earlier value is no longer reachable by that name.

```ionic
let a = f();
println(a);   // the first value
let a = g();
println(a);   // the second one, in the same slot
```

It may **not** be bound again in a nested scope. A local's storage is not
released at `}`, so the inner binding would make the outer one unreachable for
the rest of the function — the old value would silently never be readable again.
This is a compile error:

```ionic
let a = 11;
if (c) {
    let a = 22;   // error: 'a' is already declared in an enclosing scope
}
println(a);       // would print 22, not 11
```

The same rule rejects redeclaring a `for` loop variable
(`for (i in 0..3) { let i = 42; }`), a declaration whose initialiser reads the
name being declared (`let a = a * 2;`), a duplicated parameter name
(`fn g(int64 a, int64 a)`), and a duplicate top-level `let`.

A local that reuses a *global*'s name is fine, including from a top-level block:
globals live in their own storage, so the two bindings are distinct values.

---

## Functions

```ionic
fn add(int64 a, int64 b) -> int64 {
    return a + b;
}

fn greet(string name) -> string {
    return str_concat("Hello, ", name);
}
```

Parameters are typed before their name. Return type follows `->`. Recursion is fully supported.

A function may take at most **8 parameters**. The native calling convention
passes arguments in `X0`..`X7`, and the call emitter evaluates exactly eight;
a ninth was previously dropped without a word, so the checker now rejects it at
compile time. Group related values into a struct, or pass a `[tensor]` / `[int64]`
array, when a signature would exceed the limit.

---

## Control flow

```ionic
if (x > 0) {
    print("positive");
} else {
    print("non-positive");
}

while (x > 0) {
    x = x - 1;
}

for (i in 0..10) {        // exclusive upper bound
    print(int64_to_str(i));
}

break;     // exits the nearest loop
continue;  // skips to the next iteration
```

---

## Structs

```ionic
struct Point { x: float64, y: float64 }

let p = Point { x: 1.0, y: 2.0 };
print(float64_to_str(p.x));
p.y = 3.0;               // field assignment
```

Structs are heap-allocated. All fields are mutable regardless of whether the binding is `let` or `mut`.

---

## Arrays

```ionic
mut nums = [1, 2, 3];     // [int64]
nums.push(4);
let n = nums.len;          // int64
let first = nums[0];       // element access
nums[0] = 99;              // element assignment
```

Arrays grow dynamically. Element type is inferred from the first literal.

Elements may be structs, and fields are reachable through a subscript, including
as an assignment target:

```ionic
struct P { a: int64, b: int64 }
mut ps: [P] = [P { a: 1, b: 2 }];
ps.push(P { a: 3, b: 4 });
print(int64_to_str(ps[1].b));   // 4
ps[0].b = 20;                   // field assignment through an element
```

The element struct type is taken from the binding's annotation, from the first
element of a literal, or from an array parameter's declared type. See
`examples/mastery/02_array_of_structs.ionic`.

---

## Hardware placement

`@cpu` and `@gpu` name **memory pools**, not devices:

| Placement | Pool | Capacity |
|---|---|---|
| `tensor@cpu` | SRAM — host memory | the machine's RAM |
| `tensor@gpu` | VRAM — accelerator memory | the card's memory |

The two pools have **different capacities**, and VRAM is usually the smaller
of the two. A `tensor@gpu` value means "its bytes live in the accelerator's
memory pool" — a statement about *where the bytes are*, not about which chip
will eventually touch them.

```ionic
let vram = 25769803776;                 // bytes of accelerator memory

@gpu fn train_step(...) -> ... { ... }   // may use the whole pool
@cpu fn load_data(...) -> ...  { ... }  // host memory

@gpu(0.25) fn partial(...) -> ... { ... } // at most a quarter of the pool

let weights: tensor@gpu = ...;
gpu {
    // Only tensor@gpu variables and compute are allowed here.
    // CPU I/O (print, file_read, file_write) is forbidden.
}
```

An `@gpu fn` body is itself a GPU context: it is checked with the same rules
as a `gpu { ... }` block. Inside it,

- `tensor@cpu` values are rejected (use `.toGpu()` first),
- CPU-only I/O (`print`, `file_read`, `file_write`, …) is rejected,
- calling an `@cpu`-annotated function is rejected.

A parameter annotated with a placement that contradicts its function
(`@gpu fn f(@cpu tensor@cpu x)`) is also rejected — no call site could ever
satisfy it. `@cpu fn` bodies and unannotated functions run in CPU context.

### Transfers move

`.toGpu()` and `.toCpu()` move a value between pools. The source is
**consumed**: after `let g = x.toGpu();`, `x` is dead and using it is an
error. This is what makes a pool's occupancy meaningful — a value occupies
exactly one pool at a time, so the compiler can check that the GPU pool is
not oversubscribed. A copy is available as a separate, explicitly-named
operation for when the source must stay usable.

### Capacity is checked at compile time and enforced at run time

The compiler sums the sizes of the `tensor@gpu` values live in a scope and
rejects the program if the total exceeds that scope's share of the pool. A value
whose size cannot be determined statically is exempt rather than rejected — a
tensor *parameter*, or the result of an op the size pass does not model — and the
exemption is reported as a warning, because rejecting it would make every
function that takes a tensor uncompilable.

What the compiler cannot prove is caught at the allocation instead. The declared
pool size is published to the runtime at startup, and a request that would not
fit aborts with a message naming the request, the pool, its occupancy, and the
declared capacity. So "the values fit" is a claim the two halves establish
together: the checker rejects what it can prove, the allocator rejects the rest.

### Unified memory

On Apple silicon the CPU and GPU address the same physical memory, so a
transfer there is free — the bytes do not move. The type still changes,
because the value is now accounted against the accelerator pool, and that
accounting is what the budget checks. Everywhere else the pools are separate
and a transfer really does copy.

### Backends

The pools are a language-level concept; the implementation is a backend.
MLX is the backend that ships today, and on Apple silicon it provides the
unified-memory case. A portable backend (threaded host execution) or a
hardware one (CUDA, ROCm) implements the same interface.

A GPU scope on a machine with **no** accelerator backend refuses to run
rather than silently executing on the host. Everything the compiler can check
— pool separation, budget, move semantics — is checked statically, so the
refusal is only ever reached for what genuinely cannot be known at build time.

---

## Imports

```ionic
import std.math.*;                    // glob — all symbols, only used ones compiled
import std.str.{contains, trim};      // named — exactly these two symbols
import std.io;                        // module — all symbols (same as glob for now)
```

Dotted paths resolve against project-local packages (`.ionic/packages/`),
then user-central (`$HOME/.ionic/packages/`), then the bundled stdlib
(`lib/`, only for the `std.` prefix).

String-literal (path) imports resolve against the directory of the importing
file — the mechanism the compiler uses to assemble its own source tree from a
single entry point:

```ionic
import "imports.ionic";            // same directory as this file
import "lexer/tokens.ionic";       // subdirectory
import "../diagnostics.ionic";     // parent directory
```

`.` and `..` are collapsed during resolution so a module reached by two
different paths is loaded exactly once.

**Selective compilation:** when using wildcards, the compiler walks the AST and determines which library symbols are actually referenced — including transitive dependencies — and only emits IR for those. Unused library functions add zero overhead.

---

## Doc comments

```ionic
/// Returns the absolute value of x.
fn abs64(int64 x) -> int64 {
    if (x < 0) { return 0 - x; }
    return x;
}
```

`///` lines immediately before a `fn` or `struct` definition are attached to that definition as its documentation, so they travel with it in tooling that reads the AST.

---

## Built-in functions

### Printing
| Function | Description |
|----------|-------------|
| `print(s)` | Write `s` to stdout with **no** trailing newline |
| `println(s)` | Write `s` to stdout followed by a newline |

Both accept a `string` or an `int64`; the integer form is formatted for you.

```ionic
print("A");
print("B");
println("");      // "AB" then a newline
println(42);      // "42"
```

### String operations
| Function | Description |
|----------|-------------|
| `str_concat(string a, string b) -> string` | Concatenate two strings |
| `str_len(string s) -> int64` | Length in bytes |
| `str_eq(string a, string b) -> bool` | Equality test |
| `str_index(string s, int64 i) -> int64` | ASCII code of character at index i |
| `int64_to_str(int64 n) -> string` | Format integer as string |
| `float64_to_str(float64 x) -> string` | Format float as string |
| `char_to_str(int64 code) -> string` | One-**byte** string from a code in `0`-`255` |

String literals support the escapes `\n`, `\t`, `\r`, `\"`, `\\`, `\e` (ESC,
0x1B), and `\xHH` (a raw byte from two hex digits):

```ionic
print("\e[31mred\e[0m");    // ANSI color
print("\x41\x42");           // "AB"
```

`char_to_str` emits exactly one **raw byte** from the low 8 bits of the code, so
it is byte-identity for `0`-`255` and cannot represent a codepoint above that —
`char_to_str(0x2500)` returns an empty string, not `─`. It exists so the lexer
and JSON reader can rebuild string literals byte by byte without corrupting
non-ASCII source. UTF-8 *encoding* lives in Ionic (`lib/std/utf8.ionic`), which
builds the multi-byte sequence from `char_to_str` calls.

### Conversion
| Function | Description |
|----------|-------------|
| `int64_to_float64(int64 n) -> float64` | Widen integer to float |
| `float64_to_int64(float64 x) -> int64` | Truncate float to integer |

### Math
| Function | Description |
|----------|-------------|
| `sqrt(float64 x) -> float64` | Square root |
| `fabs(float64 x) -> float64` | Absolute value of a **float** |
| `abs(int64 n) -> int64` | Absolute value of an **integer** |
| `pow(float64 a, float64 b) -> float64` | `a` raised to `b` |
| `floor(float64 x) -> float64` | Round down |
| `ceil(float64 x) -> float64` | Round up |
| `min(int64 a, int64 b) -> int64` | Smaller of two integers |
| `max(int64 a, int64 b) -> int64` | Larger of two integers |

`abs` and `fabs` are separate functions with different parameter types — this is
not an overload. `abs(-5.0)` is a **type error** ("expected int64, got
float64"); write `fabs(-5.0)`. Likewise `min`/`max` are `int64`-only; there is
no float or array overload.

### File I/O
| Function | Description |
|----------|-------------|
| `file_read(string path) -> string` | Read entire file; `""` when it cannot be read |
| `file_write(string path, string content) -> int64` | Write/overwrite file; `0` on success, `-1` on failure |
| `file_write_binary(int64[] bytes, string path) -> int64` | Write each **element** as one byte (`0`-`255`); bytes written, or `-1` |
| `file_size(string path) -> int64` | Byte length, or `-1` if missing / not a regular file |
| `file_exists(string path) -> bool` | `true` when a regular file is at the path |

The write functions return a **status you can check**, not `void`: `0` means the
file was opened and written, `-1` means it could not be opened. `file_write_binary`
returns the number of bytes written on success instead of `0`, because a caller
streaming a partial buffer wants to know how much landed.

```ionic
if (file_write("/tmp/out.txt", payload) != 0) {
    println("could not write /tmp/out.txt");
}
```

`file_exists` and `file_size` answer different halves of the same question, and
`file_read` alone cannot answer either:

- `file_exists(p)` — is there a regular file at `p`? A directory is `false`.
- `file_size(p)` — how many bytes? `-1` means no regular file (an **empty** file
  is `0`, not `-1`).
- `file_read(p)` returns `""` both for a missing file and for an empty one, so
  pair it with `file_exists` or `file_size` when the difference matters:

```ionic
let cfg = file_read(path);
if (!file_exists(path)) {
    println("no config at that path — not the same as an empty one");
}
```

`file_exists(p)` and `file_size(p) >= 0` always agree: the runtime defines the
predicate in terms of the size probe, so an empty file and a directory are
classified in exactly one place.

### System
| Function | Description |
|----------|-------------|
| `get_arg(int64 n) -> string` | Command-line argument (0-indexed after program name) |
| `cpu_core_count() -> int64` | Number of logical CPU cores |
| `target_is_linux() -> int64` | 1 when the program was compiled for Linux |
| `getenv(string name) -> string` | Environment variable, or `""` when unset |
| `system(string cmd) -> int64` | Run a shell command; returns the raw `system(3)` wait status |
| `exit(int64 code)` | Terminate the process immediately |
| `read_line() -> string` | Read one line from stdin, newline stripped |

### Arrays
| Function | Description |
|----------|-------------|
| `len([T] a) -> int64` | Element count (same as `a.len`) |
| `push([T] a, T v)` | Append one element |
| `arr_reset([T] a)` | Set length to 0, keeping the capacity |
| `arr_push_i64([int64] a, int64 v)` | Append to an `[int64]` (runtime entry point) |

### Strings (additional)
| Function | Description |
|----------|-------------|
| `format(string fmt, ...) -> string` | Replace `{}` placeholders in order |
| `str_contains(string s, string sub) -> bool` | Substring test |
| `str_starts_with(string s, string prefix) -> bool` | Prefix test |
| `str_ends_with(string s, string suffix) -> bool` | Suffix test |
| `str_replace(string s, string from, string to) -> string` | Replace all occurrences |
| `str_slice(string s, int64 start, int64 end) -> string` | Half-open substring `[start, end)` |
| `str_join([string] parts, int64 first, int64 count, string sep) -> string` | Join a run of an array, in one allocation |
| `str_hash(string s) -> int64` | djb2-xor hash |
| `str_to_int64(string s) -> int64` | Parse decimal int, `0` on failure |

```ionic
format("{} has {} items", name, int64_to_str(n));
str_slice("abcdef", 1, 4);        // "bcd"
```

#### Building a long string: use `str_join`

Strings are immutable and `str_concat` allocates a fresh buffer every call, so
accumulating one piece at a time

```ionic
mut acc = "";
for (line in lines) { acc = str_concat(acc, line); }   // O(n^2)
```

re-copies the whole prefix on each iteration. Total allocation is quadratic in
the result length, and nothing frees the intermediates. It is invisible at ten
lines and fatal at ten thousand: this pattern in the compiler's own import
expander made it peak at 798 MB on a 328 KB input.

`str_join` copies each piece exactly once. Collect the pieces in a `[string]`
and join them in one call from index 0:

```ionic
mut parts: [string] = [""];
arr_reset(parts);                  // now genuinely empty
for (line in lines) { push(parts, line); }
let s = str_join(parts, 0, len(parts), "\n");
```

`[""]` is a **one-element** array holding an empty string, not an empty array —
`len([""])` is 1, exactly as `len([0])` is 1. So the seed has to be cleared with
`arr_reset` before pushing, and the join starts at 0. Leaving the seed in and
starting at 1 does *not* work here: `str_join` emits the separator after every
element, so the leading empty string produces a leading `\n` and the result
begins with a blank line. Believing `[0]` (or `[""]`) is empty is exactly what
produced the off-by-one bugs in the bundled stdlib.

The separator goes **after every element, including the last** — it is a
terminator, not a separator — so the example above ends with a trailing `\n`,
matching `line + "\n"` per piece. `first` is a 0-based index into the array and
`count` is clamped to the end, so `str_join(a, 0, len(a), ",")` joins everything.
`std.text`'s `join(parts, sep)` is the separator-*between* form built on
`str_concat`; it indexes from 0 too, and is fine for a handful of pieces but
quadratic for many.

#### Memory: what the compiler reclaims, and what it does not

Strings are reference-counted and the compiler emits the releases. For the
common loop shapes this is complete: a `mut` slot reassigned each iteration
releases the value it is replacing, and a producer result passed straight into a
copying builtin is reclaimed after the call.

Two shapes are **not** reclaimed, and they are worth knowing before you write a
hot loop.

```ionic
for (i in 0..n) {
    let t = int64_to_str(i);   // allocates every iteration, never released
    use(t);
}
```

A `let` inside a loop body leaks one block per iteration. Releasing it on loop
re-entry is unsound under the current single-exit-block design, because the slot
may be holding a value the program never owned — a `getenv` result, for
instance — so the compiler leaves it alone rather than guess. Measured at
~48 bytes per iteration for a small string; a loop of ten million iterations
therefore grows by roughly 480 MB.

The second shape is a producer result handed to a *user* function. The compiler
reclaims an argument temporary only for callees it knows copy their arguments
(`str_concat` and its siblings); a user function may keep the pointer past its
return, so the temporary is left alone. Passing `int64_to_str(i)` straight into
your own helper in a loop grows the same way the `let` form does.

The workaround for both is to bind outside the loop and **assign** inside it,
which the memory model does reclaim:

```ionic
mut t = "";
for (i in 0..n) {
    t = int64_to_str(i);       // previous value released on reassignment
    use(t);
}
```

`scripts/rss_check.sh` asserts both shapes: growth must be flat for the
assignment form, and is capped at a recorded ceiling for the `let` form, so a
regression in either is caught. The design rationale is in
[docs/memory-model.md](memory-model.md) §9.

### ML model
| Function | Description |
|----------|-------------|
| `load_model(string path) -> model` | Load an ONNX model (`model@cpu`) |
| `model_free(model m)` | Release model resources early (optional — RAII does it) |
| `model_forward(model m, tensor t) -> tensor` | Stub: warns and returns `t` unchanged |
| `piper_forward(model m, int64[] phonemes, float64 ns, float64 ls, float64 nw) -> float64[]` | Piper TTS inference |
| `write_wav(string path, float64[] samples, int64 n, int64 rate)` | Write PCM WAV file |

ONNX Runtime is the only model backend. `.gguf` files are still *recognised*
(`detect_format` reads the magic bytes) but there is no runner: GGUF support was
removed along with llama.cpp, because llama.cpp's only placement control is
`n_gpu_layers` — one load-time integer for the whole model. That cannot express
`tensor@cpu` / `tensor@gpu` per value, so it could not back the language's
placement types honestly. Export to ONNX, or wait for a low-level ggml path.

`piper_forward` is the only wired inference entry point today; it is used by
`src/piper_demo.ionic`. `model_forward` is a **stub** — it prints
"model handles are backend-specific; use ionic_piper_forward for ONNX" and
returns its input tensor without running anything.

`load_model` is an RAII resource: the compiler frees it automatically at scope
exit, so you normally **do not** call `model_free` yourself.

```ionic
let mdl = load_model("model.onnx");
let samples = piper_forward(mdl, phonemes, 0.667, 1.0, 0.8);
write_wav("/tmp/out.wav", samples, 0, 16000);
// no model_free — the compiler emits it at scope exit
```

Calling `model_free(m)` yourself is also correct: the explicit call consumes the
local's ownership, so the implicit destructor is suppressed and exactly one
`ionic_model_free` runs. The two forms are mutually exclusive, not additive.

```ionic
let mdl = load_model("model.onnx");
let samples = piper_forward(mdl, phonemes, 0.667, 1.0, 0.8);
write_wav("/tmp/out.wav", samples, 0, 16000);
model_free(mdl);   // released here instead of at scope exit
```

`scripts/model_raii_check.sh` asserts the emitted reference count for each
shape: one for the implicit form, one for the explicit form, and one per model
when several are live.

### BPE tokenizer
| Function | Description |
|----------|-------------|
| `bpe_load(string path) -> int64` | Load a HF `tokenizer.json`; returns vocab size, or `-1` |
| `bpe_encode(string text, int64[] out, int64 add_bos) -> int64` | Encode into `out` (reset first); returns token count |
| `bpe_decode(int64[] ids) -> string` | Decode token ids back to text |
| `bpe_bos() -> int64` | Beginning-of-sequence id |
| `bpe_eos() -> int64` | End-of-sequence id |
| `bpe_mode() -> int64` | `0` = SentencePiece, `1` = byte-level GPT-2 |

A model needs the same tokenization its checkpoint was trained with, and there
are two pipelines in the wild that are *not* variants of one another:

- **SentencePiece** (`bpe_mode() == 0`): a U+2581 word marker, greedy
  longest-match seeding, `<0xNN>` byte fallback. This is the older path.
- **Byte-level** (`bpe_mode() == 1`): NFC, a split regex, a byte→printable
  codepoint map, then BPE over those images. This is every Qwen checkpoint.

`bpe_load` works out which one a file is from its vocabulary — byte-level vocabularies
contain the image of a space byte (`Ġ`, U+0120) and have no U+2581 — so a caller
never passes a mode, and a checkpoint cannot be mislabelled. `bpe_mode` exposes
the decision so a test can assert it.

`bpe_encode` writes into an array the caller owns; reset it first.

```ionic
let n = bpe_load("tokenizer.json");          // -1 if the file cannot be read
let ids: [int64] = [0];
arr_reset(ids);
bpe_encode("Hello, world", ids, 0);          // 0 = no BOS; a generation loop
                                             //   frames its own prompt
println(bpe_decode(ids));                    // "Hello, world"
```

The ids match what Hugging Face's `tokenizers` produces for the same input;
`scripts/tokenizer_check.sh` asserts that against a 290-string corpus for a
real Qwen vocabulary.

### JSON reader

| Function | Description |
|----------|-------------|
| `json_load(string path) -> int64` | Parse a JSON file into a tree; returns an opaque handle (0 on failure) |
| `json_free(int64 h) -> void` | Release the tree |
| `json_get(int64 h, string key) -> int64` | Look up a child by key; returns another opaque handle (0 if absent) |
| `json_int(int64 h, string key, int64 dflt) -> int64` | Read a child as int64; returns `dflt` if the key is missing or the value is not a number |
| `json_str(int64 h, string key, string dflt) -> string` | Read a child as a string; returns `dflt` if missing or not a string |

A handle is just `JVal *` cast to int64. The load function returns 0 on
a missing or unparseable file, and every accessor returns its `dflt`
argument on a 0 handle, so a loader built on top of these is a one-question
per-field check rather than a separate "did it load" branch.

```ionic
let h = json_load("config.json");
let n_layer   = json_int(h, "num_hidden_layers", 0);
let n_head    = json_int(h, "num_attention_heads", 0);
let hidden    = json_int(h, "hidden_size", 0);
json_free(h);
```

This is what `load_config(path)` in `lib/nn.ionic` reads Hugging Face's
`config.json` with. The four accessors are deliberately the whole
surface: a generic JSON-tree walker would need a third parameter per call
(path/index), which the typed accessors avoid by returning `dflt` when
the field is missing or wrong-typed — the caller's question is "what is
`hidden_size`?", not "walk the tree and tell me about every node".

A returned `string` is owned by the runtime, so it has the same lifetime as
the handle: free the handle when you are done with the strings it
produced.

### MLX tensor backend

Apple-silicon array runtime. A handle's type records its **pool**, not a
device: `tensor@cpu` is SRAM-resident and `tensor@gpu` is
accelerator-resident, and the runtime handle carries the same flag, so the
distinction holds at run time and not only in the checker. Builtins are
pool-polymorphic — `mlx_add(cpu_a, cpu_b)` yields `tensor@cpu` and
`mlx_add(gpu_a, gpu_b)` yields `tensor@gpu` — while user functions stay strictly
placement-typed.

A `.toGpu()` / `.toCpu()` transfer **moves**: the source binding is consumed (a
later use is a use-after-move error) and the destination pool is charged for
the bytes. On Apple silicon the CPU and GPU address the same physical memory, so
no data is copied and only the accounting moves; on a discrete backend the value
is copied onto the destination stream and the source's storage is released. That
is why MLX is the *unified memory* backend — it is one implementation of the pool
model, not the model itself.

`mlx_pool(t)` reports which pool a handle lives in, `mlx_pool_bytes(p)` how many
bytes that pool currently holds, `mlx_pool_capacity(p)` what the program declared
for that pool (0 for an unbounded pool, -1 for a pool id that does not exist),
`mlx_pool_count()` how many pools there are, and `mlx_pools_unified()` whether a
transfer between them is free on this backend. They exist so the pool model is
observable, and therefore testable, from Ionic.

`mlx_device_capacity(p)` is the other half of `mlx_pool_capacity(p)`: what the
machine actually offers the pool, rather than what the source asked for. For
VRAM that is Metal's `max_recommended_working_set_size` — deliberately not the
card's nominal memory, because on Apple silicon the GPU may address only a slice
of the unified RAM and that slice is the number an allocator will honour (8 GiB
of physical memory generally reports about 5.3 GiB here). For SRAM it is physical
host memory. It returns 0 when the answer cannot be determined, which on a build
with no accelerator linked in is the honest VRAM answer rather than a guess.

The declared capacity is not merely reported: the runtime is told it at startup
and **enforces it at each allocation**. A request that would not fit aborts the
process with `ionic: accelerator pool exhausted: …`, naming the request, the
pool, its current occupancy, and the declared capacity. That is `exit(1)` rather
than a NULL handle because Ionic has no way to observe NULL from an `mlx_*` call
— returning one would turn an over-budget program into a segfault at an unrelated
line. `mlx_pool_capacity()` exists so a program can compare its declaration
against the device *before* allocating.

Unlike `load_model`, **handles are not RAII-freed**: call `mlx_free()`
explicitly. A handle does not release its bytes when the name that owns it goes
out of scope — not at the end of a `{ }` block, not on `return`. That is why the
static budget check counts a `let` inside an `if`/`while`/`for`/`gpu { }` block
against the enclosing scope *even after the block closes*: the bytes are still
held at run time, so releasing the charge would let an over-budget program
compile and then abort at an unrelated line. `mlx_free(x)` and `x.toCpu()` are
the two operations the checker models as giving bytes back; everything else is a
borrow. See `docs/plan-placement.md` §D.0 for why the over-approximation is the
deliberate direction.

A handle is **reference counted**, so naming one twice is safe:

```ionic
let a = mlx_zeros([2, 2], 0);
let b = a;          // a second name for one allocation, not a copy of it
mlx_free(a);        // the bytes are still live: `b` holds the other reference
println(mlx_size(b));   // 4
mlx_free(b);        // last reference: the bytes are released here
```

There is exactly one place that creates a second reference — `let b = a` — and
the compiler emits a retain there. Everything else either *creates* a reference
(a constructor, a `@gpu` transfer, which returns a fresh handle) or *borrows* one:

- Passing a tensor to a function borrows it. The callee must not `mlx_free` its
  parameter, because the caller still owns that reference and goes on using it;
  the checker rejects such a free. A `let b = p` *inside* the callee does retain,
  since that new local really does own a reference.
- `return x` is a move. Ownership leaves with the value and the source local is
  not released, so no retain is emitted and none is needed.

The pool charge follows the reference, not the name: five names for one 256 MiB
buffer are 256 MiB, and the bytes come back on the *last* free rather than the
first. That is what the checker's alias accounting models statically (see
`scripts/placement_check.sh`, "handle reference counting"), and what the handle's
own count enforces at run time.

One consequence worth knowing: because a transfer moves a *reference*, a handle
with more than one reference cannot be moved. `let b = a; let g = a.toGpu();`
is therefore not a shape to rely on — the transfer consumes `a` while `b` still
names the same struct.

Backend selection is automatic and per-program: the compiler links `mlx-c` only
when the source mentions `mlx_*`. On Intel Macs and Linux every function below
still exists, so a program links — it reports "MLX backend not compiled in" at
runtime.

The native ARM64 codegen passes `float64` as an IEEE-754 bit pattern in a
general-purpose register, not in `D0`-`D7`. Every `ionic_mlx_*` entry point is
therefore declared with `int64_t` in place of `double` for float parameters and
converts with `i642d()`/`d2i64()`. This is invisible from Ionic — you still pass
and receive ordinary `float64` values — but it matters if you ever add a new
entry point: a `double` parameter would read the wrong register bank and receive
garbage.

Construction (shapes are `[int64]`; dtype is `0`=f32, `1`=f16, `2`=bf16,
`3`=f64, `4`=i32, `5`=i64, `6`=bool, `7`=u8). Note that **MLX's GPU does not
support `f64`** — a `3` dtype fails with "float64 is not supported on the GPU"
and yields a NULL handle. Use `0` (f32) for GPU math; `f64` only works if the
tensor is never evaluated on Metal.

| Function | Description |
|----------|-------------|
| `mlx_zeros(int64[] shape, int64 dtype) -> tensor` | Zero tensor |
| `mlx_ones(int64[] shape, int64 dtype) -> tensor` | Ones tensor |
| `mlx_full(int64[] shape, float64 val, int64 dtype) -> tensor` | Filled tensor |
| `mlx_arange(float64 start, float64 stop, float64 step, int64 dtype) -> tensor` | Range vector |
| `mlx_eye(int64 n, int64 m, int64 dtype) -> tensor` | Identity matrix |
| `mlx_random_normal(int64[] shape, float64 loc, float64 scale, int64 dtype) -> tensor` | Normal init |
| `mlx_random_uniform(int64[] shape, float64 lo, float64 hi, int64 dtype) -> tensor` | Uniform init |
| `mlx_from_array(float64[] flat, int64[] shape, int64 dtype) -> tensor` | Tensor from an Ionic array |

Lifetime and inspection:

| Function | Description |
|----------|-------------|
| `mlx_eval(tensor t) -> int64` | Force the lazy graph to run (0 ok, -1 error) |
| `mlx_eval_many(tensor[] batch) -> int64` | Run a whole batch with one device sync (0 ok, -1 error) |
| `mlx_free(tensor t)` | Release the handle |
| `mlx_to_array(tensor t) -> float64[]` | Copy out as a flat row-major array (evaluates) |
| `mlx_item(tensor t) -> float64` | Scalar value of a 1-element tensor (any dtype, converted) |
| `mlx_ndim(tensor t) -> int64` | Rank |
| `mlx_size(tensor t) -> int64` | Element count |
| `mlx_dim(tensor t, int64 i) -> int64` | Size of dimension `i` |
| `mlx_shape(tensor t) -> int64[]` | Shape as an `[int64]` (feeds back into `reshape`) |
| `mlx_dtype(tensor t) -> int64` | Element dtype code |

Elementwise and linear algebra:

| Function | Description |
|----------|-------------|
| `mlx_add` / `mlx_subtract` / `mlx_multiply` / `mlx_divide` | `(tensor, tensor) -> tensor` |
| `mlx_power` / `mlx_maximum` / `mlx_minimum` | `(tensor, tensor) -> tensor` |
| `mlx_matmul(tensor a, tensor b) -> tensor` | Matrix multiply |
| `mlx_negative` / `mlx_square` / `mlx_sqrt` / `mlx_exp` / `mlx_log` | `(tensor) -> tensor` |
| `mlx_abs` / `mlx_tanh` / `mlx_erf` | `(tensor) -> tensor` |
| `mlx_contiguous(tensor t) -> tensor` | Materialised contiguous copy |
| `mlx_concatenate(tensor a, tensor b, int64 axis) -> tensor` | Join along an axis |

Reductions (the `keepdims` argument is `0` or `1`):

| Function | Description |
|----------|-------------|
| `mlx_sum` / `mlx_mean` / `mlx_max` / `mlx_min` `(tensor, int64 keepdims)` | Reduce everything |
| `mlx_sum_axis` / `mlx_mean_axis` / `mlx_argmax` `(tensor, int64 axis, int64 keepdims)` | Reduce one axis (negative = from end) |
| `mlx_argpartition(tensor t, int64 kth, int64 axis) -> tensor` | Indices of a partial sort: element `kth` is in its final position, everything before it is `<=` |
| `mlx_softmax(tensor t, int64 axis) -> tensor` | Softmax |
| `mlx_log_softmax(tensor t, int64 axis) -> tensor` | `log(softmax(t))` |

Shape manipulation:

| Function | Description |
|----------|-------------|
| `mlx_reshape(tensor t, int64[] shape) -> tensor` | Reshape |
| `mlx_transpose(tensor t, int64[] axes) -> tensor` | Permute dims (`[]` = reverse) |
| `mlx_astype(tensor t, int64 dtype) -> tensor` | Cast element type |
| `mlx_slice(tensor t, int64 start, int64 stop, int64 axis) -> tensor` | Half-open slice |
| `mlx_take(tensor t, int64[] indices, int64 axis) -> tensor` | Gather by index (whole slices, one flat index list) |
| `mlx_take_along_axis(tensor t, tensor indices, int64 axis) -> tensor` | Gather with a *tensor* of indices, paired elementwise along `axis` |

NN primitives (fused Metal kernels — building blocks, not a layer stack):

| Function | Description |
|----------|-------------|
| `mlx_sdpa(tensor q, tensor k, tensor v, float64 scale, int64 causal) -> tensor` | Scaled dot-product attention |
| `mlx_rms_norm(tensor x, tensor weight, float64 eps) -> tensor` | RMSNorm |
| `mlx_layer_norm(tensor x, tensor weight, tensor bias, float64 eps) -> tensor` | LayerNorm |
| `mlx_rope(tensor x, int64 dims, float64 base, int64 traditional, int64 offset) -> tensor` | Rotary embedding |

Diagnostics and memory:

| Function | Description |
|----------|-------------|
| `mlx_available() -> int64` | 1 if the backend is compiled in |
| `mlx_metal_available() -> int64` | 1 if a Metal device is present |
| `mlx_last_error() -> string` | Message from the last failed op |
| `mlx_clear_error()` | Reset the stored error |
| `mlx_active_memory() -> int64` / `mlx_peak_memory() -> int64` | Live / high-water bytes |
| `mlx_reset_peak_memory()` / `mlx_clear_cache()` | Reset stats / release cached buffers |
| `mlx_set_memory_limit(int64 bytes) -> int64` | Cap MLX allocation (0 = no limit) |

Safetensors weights (handles are plain `int64`, not tensors):

| Function | Description |
|----------|-------------|
| `mlx_load_safetensors(string path) -> int64` | Load a `.safetensors` file |
| `mlx_weights_count(int64 w) -> int64` | Number of tensors |
| `mlx_weights_at(int64 w, int64 i) -> tensor` | Tensor by index (iteration order is MLX's) |
| `mlx_weights_key_at(int64 w, int64 i) -> string` | Key by index |
| `mlx_weights_get(int64 w, string name) -> tensor` | Tensor by name |
| `mlx_save_safetensors(tensor t, string path, string key) -> int64` | Save one tensor |
| `mlx_weights_free(int64 w)` | Release the weight handle |

Custom Metal kernels (hand a kernel to MLX and let it compile and dispatch it;
`k` is a plain `int64` handle):

| Function | Description |
|----------|-------------|
| `mlx_kernel_new(string name, string in_names, string out_names, string body, string header) -> int64` | Build a kernel from an MSL *body*; names are newline-separated. Returns a handle, or `0` on failure |
| `mlx_kernel_set_output(int64 k, int64[] shape, int64 dtype) -> int64` | Declare the output shape/dtype (required before `apply`) |
| `mlx_kernel_apply(int64 k, int64[] handles, int64 grid, int64 tg) -> tensor` | Queue one dispatch (lazy; returns a `tensor@cpu` handle) |
| `mlx_eval_many(tensor[] batch) -> int64` | Synchronise the device once for a whole batch of queued dispatches |
| `mlx_kernel_free(int64 k)` | Release the compiled kernel |

Only the kernel *body* is written — `mlx_kernel_new` synthesises the signature
from the input/output name lists, so `buffer(0..N-1)` are the inputs in
declaration order and `buffer(N)` is the output. Writing a full
`[[kernel]] void f(...)` signature fails with "function definition is not allowed
here". The compile happens once at `mlx_kernel_new`; repeated `apply` calls do
not recompile. `apply` is lazy — queue N dispatches and evaluate them with one
`mlx_eval_many` rather than evaluating per dispatch, which serialises a device
round trip each time. At 2048x512 f16 that is ~0.17 ms/apply against ~0.019
ms/apply when batched.

Quantisation (host-side pack/unpack plus AWQ calibration; see
`examples/fused_gemv_2bit.ionic` and `examples/fused_gemv_3bit.ionic`):

| Function | Description |
|----------|-------------|
| `mlx_quantize_2bit(float64[] w, int64 dout, int64 din, int64 group) -> int64[]` | Pack a row-major DOUT×DIN matrix into `{codes, scales, zeros}` |
| `mlx_dequantize_2bit(tensor codes, tensor scales, tensor zeros, int64 dout, int64 din, int64 group) -> float64[]` | Reconstruct the 2-bit matrix |
| `mlx_quantize_3bit(float64[] w, int64 dout, int64 din, int64 group) -> int64[]` | Same, 3 bits per weight (`group` a multiple of 32 dividing `din`) |
| `mlx_dequantize_3bit(tensor codes, tensor scales, tensor zeros, int64 dout, int64 din, int64 group) -> float64[]` | Reconstruct the 3-bit matrix |
| `mlx_quantize_awq_lowrank(float64[] w, float64[] x_sample, int64 dout, int64 din, int64 group, int64 rank, int64 batch, float64 alpha) -> int64[]` | AWQ-scale, quantise, and fit a rank-`rank` residual: `{codes, scales, zeros, U, V, s}` |
| `mlx_awq_scale_input(float64[] x, tensor s) -> float64[]` | Divide `x` by the per-channel scales `s`, in place; returns `x` |

AWQ's identity is `W x = (W * s)(x / s)` with `s` diagonal: `mlx_quantize_awq_lowrank`
multiplies W's input-channel columns by `s_j` and fits the residual of the scaled
matrix; `mlx_awq_scale_input` divides `x` by the same `s_j` at run time, so the
scale cancels exactly. `alpha = 0` makes every `s_j` exactly `1.0`, so the same
call is plain min/max quantisation — the bundled example measures both and prints
the errors rather than asserting the benefit.

The six-tensor return of `mlx_quantize_awq_lowrank` travels as one `[int64]`
array because a call passes at most eight arguments (see *Functions*); packing the
quantised representation, which is one value to a caller, is the natural way to
stay under that.

> **No training algorithms.** There is no optimizer, loss function, or backward
> pass in this API — deliberately. What ships is the set of primitives a
> training loop is assembled *from*, so the algorithm belongs in `.ionic`
> source rather than baked into the runtime. Gradient computation would need
> MLX's C closures (`mlx_value_and_grad`), which require first-class function
> values; Ionic has none yet, so autodiff is a language-surface change rather
> than a backend gap.

---

## CLI flags

```
ionic <file.ionic> [more.ionic ...] -o <output> [--target <triple>] [--print-link]

  -o <name>         Output binary name (default: a.out)
  --target <triple> Object format to emit (default: the host's)
  --print-link      Print the link command and exit, without linking
  --help            Print usage and exit
  --version         Print the compiler version and exit
```

`-h` and `-V` are aliases for `--help` and `--version`. Both exit 0, and
`--version` prints the bare number alone (`1.0.0`, or `1.1.0-beta.1` for a
prerelease) so that `ionic --version | cut -d' ' -f2`-style probes still work.

The two compilers in this repository do not accept the same set of flags: the
self-hosted `ionic_new` has `--target` and `--print-link`, while the Rust
bootstrap (`target/release/ionic`) has `--run`, `--emit-ir`, `--dump-ast` and
`--dump-tokens` instead. `ionic --help` describes the binary you are holding —
which is the only reliable way to ask. `scripts/cli_check.sh` asserts that each
backend's help mentions every flag that backend honours, so neither list can
drift from its own implementation.

An unrecognised option is an error naming the option, not a "cannot read" file
error: flags are matched before any path is opened.

`ionic_new` compiles the source file(s) to a native binary: it emits a Mach-O
object as `<output>.o` (next to the executable) and then links it with the
runtime. Passing several source files concatenates them in order, but the usual
mechanism for multi-file programs is `import` rather than listing files.

### Cross-compiling to Linux ARM64

By default the object format follows the machine you are running on. `--target`
overrides that, so a macOS host can emit a Linux object:

```sh
ionic app.ionic -o app --target aarch64-linux
```

Recognised triples (aliases in parentheses):

- `aarch64-linux` (`aarch64-unknown-linux-gnu`, `aarch64-linux-gnu`, `linux`)
- `aarch64-macos` (`aarch64-apple-darwin`, `macos`)

An unrecognised triple is an error, not a silent fallback — emitting the wrong
object format produces a file that fails to link with a misleading error.

When the target differs from the host, the compiler stops after writing
`<output>.o` and prints the link commands to run on the target machine. It does
**not** invoke the host linker: a Mach-O `ld` cannot consume an ELF object, and
failing there would look like a codegen bug rather than an unsupported action.
Linking needs a C compiler for the target plus that target's libc, and any
backend libraries must be present on the machine that links — which is also
where backend discovery runs.

```sh
# on the build machine
ionic app.ionic -o app --target aarch64-linux
scp app.o src/ionic_model_runtime.c src/ionic_runtime_ort.inc \
    src/ionic_runtime_mlx.inc target:

# on the Linux ARM64 target
clang app.o ionic_model_runtime.c -o app -lm
```

All three runtime files have to travel together and stay in the same directory:
`ionic_model_runtime.c` is the core, and it `#include`s the two `.inc` backends,
so a target holding only the `.c` fails with `'ionic_runtime_ort.inc' file not
found`. Only the `.c` is named on the `clang` line — the preprocessor resolves
the includes relative to it.

`--print-link` prints the exact `clang` command line (including any detected
`-DIONIC_HAVE_*`, `-I`, `-L` and `-l` backend flags) and exits without linking.
It is how CI asserts that a plain program links no ML dependencies.
