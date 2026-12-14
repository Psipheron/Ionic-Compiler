

/* ════════════════════════════════════════════════════════════════════════════
 * MLX tensor backend
 *
 * This is the *brick*: a stable, thin, over-complete surface over Apple's MLX
 * array runtime so an Ionic program can build and run model math on the GPU.
 * It deliberately contains NO training algorithm — no SGD, no Adam, no loss
 * functions, no backward pass. What it does contain is every primitive such a
 * loop is assembled from, so the algorithm can live in ordinary `.ionic`
 * source instead of being baked into the runtime.
 *
 * Design contract
 * ---------------
 *  - A tensor is an opaque `MlxTensor*` handle, never a raw `mlx_array`. The
 *    handle owns exactly one array; `mlx_array` is refcounted, so copies made
 *    with `mlx_array_set` are cheap and safe.
 *  - Every op returns a *new* handle. Ops never mutate their inputs, so an
 *    expression graph is built by chaining. This matches MLX's functional
 *    model: `c = mlx_matmul(a, b)` leaves `a` and `b` valid and unchanged.
 *  - MLX is lazy. Nothing is computed until `mlx_eval` (or an op that must
 *    materialise, like `mlx_to_array`). Chaining 50 ops and evaluating once
 *    is the fast path; calling `mlx_eval` after every op is correct but slow.
 *  - Errors do NOT unwind. MLX reports via a callback and returns non-zero,
 *    leaving the output array *empty*; touching an empty array segfaults. So
 *    every entry point below funnels through `mlx_ck()`, which turns a failed
 *    call into a NULL handle (or a 0/NaN return) and never yields a
 *    half-built tensor that would crash later.
 *
 * Availability
 * ------------
 * Compiled only when IONIC_HAVE_MLX is defined AND we're on Apple (Metal).
 * On Linux every entry point is present but returns the "unavailable" value,
 * so an Ionic program that mentions mlx_* still *links* — it just reports at
 * runtime that the backend isn't compiled in.
 * ════════════════════════════════════════════════════════════════════════════ */

#if IONIC_MLX_ACTIVE

/* ── dtype mapping: Ionic int <-> mlx_dtype ───────────────────────────────────
 * Exposed to Ionic as small integers so dtype can be an int64 argument.
 * The numbers are our own (stable) ABI; mapping to the real enum happens here.
 * Do NOT pass mlx_dtype ordinals across the boundary — the enum ordering is
 * an MLX implementation detail and has already changed between releases. */
typedef enum {
    IONIC_DT_F32 = 0,
    IONIC_DT_F16 = 1,
    IONIC_DT_BF16 = 2,
    IONIC_DT_F64 = 3,
    IONIC_DT_I32 = 4,
    IONIC_DT_I64 = 5,
    IONIC_DT_BOOL = 6,
    IONIC_DT_U8 = 7,
    IONIC_DT_U32 = 8,   /* packed 2-bit code words */
    IONIC_DT_I16 = 9,
} IonicDtype;

static mlx_dtype ionic_dtype_to_mlx(int64_t d) {
    switch (d) {
        case IONIC_DT_F16:  return MLX_FLOAT16;
        case IONIC_DT_BF16: return MLX_BFLOAT16;
        case IONIC_DT_F64:  return MLX_FLOAT64;
        case IONIC_DT_I32:  return MLX_INT32;
        case IONIC_DT_I64:  return MLX_INT64;
        case IONIC_DT_BOOL: return MLX_BOOL;
        case IONIC_DT_U8:   return MLX_UINT8;
        case IONIC_DT_U32:  return MLX_UINT32;
        case IONIC_DT_I16:  return MLX_INT16;
        case IONIC_DT_F32:
        default:            return MLX_FLOAT32;
    }
}

static int64_t mlx_dtype_to_ionic(mlx_dtype d) {
    switch (d) {
        case MLX_FLOAT16:   return IONIC_DT_F16;
        case MLX_BFLOAT16:  return IONIC_DT_BF16;
        case MLX_FLOAT64:   return IONIC_DT_F64;
        case MLX_INT32:     return IONIC_DT_I32;
        case MLX_INT64:     return IONIC_DT_I64;
        case MLX_BOOL:      return IONIC_DT_BOOL;
        case MLX_UINT8:     return IONIC_DT_U8;
        case MLX_UINT32:    return IONIC_DT_U32;
        case MLX_INT16:     return IONIC_DT_I16;
        case MLX_FLOAT32:
        default:            return IONIC_DT_F32;
    }
}

/* ── Error plumbing ─────────────────────────────────────────────────────────
 * MLX's default handler aborts the process. We install our own once, record
 * the last message, and let the calling entry point decide what to return.
 * `g_mlx_err` is sticky-until-read so a failure is diagnosable from Ionic via
 * mlx_last_error(). */
static char  g_mlx_err[512] = {0};
static int   g_mlx_inited = 0;

/* ── Memory pools: MLX-side state ─────────────────────────────────────────────
 * Pool ids and declared capacity live near the top of this file, outside the
 * MLX conditional, because the pool model is a *language* concept: it is checked
 * and enforced whether or not a backend is linked in. What remains here is the
 * MLX half — the per-pool streams and the live byte accounting.
 *
 * On Apple silicon (unified memory) both pools address the same physical bytes:
 * a transfer changes which pool the value is *charged to* and moves no data.
 * On a discrete backend the streams differ and the transfer copies. Keeping the
 * pool in the handle is what makes those two cases distinguishable at all.
 */
static mlx_stream g_mlx_cpu_stream;   /* SRAM stream; created at init */
static mlx_stream g_mlx_gpu_stream;   /* VRAM stream; created at init */

/* Bytes currently charged to each pool, maintained by mlx_tensor_new/free.
 * This is *our* accounting, deliberately independent of mlx_get_active_memory:
 * MLX's number is process-global and includes intermediate graph buffers, so it
 * cannot answer "how much is in VRAM" once the pools are meant to be separate. */
static int64_t g_pool_bytes[IONIC_POOL_COUNT] = {0, 0};

static int pool_valid(int64_t p) { return p == IONIC_POOL_CPU || p == IONIC_POOL_GPU; }

static const char *pool_name(int64_t p) {
    return p == IONIC_POOL_GPU ? "VRAM" : (p == IONIC_POOL_CPU ? "SRAM" : "none");
}

static void ionic_mlx_error_handler(const char *msg, void *data) {
    (void)data;
    snprintf(g_mlx_err, sizeof(g_mlx_err), "%s", msg ? msg : "(unknown MLX error)");
    /* Trim MLX's build-path suffix so messages read cleanly in Ionic output. */
    char *at = strstr(g_mlx_err, " at /private/tmp/");
    if (at) *at = '\0';
    fprintf(stderr, "[ionic/mlx] %s\n", g_mlx_err);
}

static void ionic_mlx_init(void) {
    if (g_mlx_inited) return;
    mlx_set_error_handler(ionic_mlx_error_handler, NULL, NULL);
    g_mlx_cpu_stream = mlx_default_cpu_stream_new();
    g_mlx_gpu_stream = mlx_default_gpu_stream_new();
    g_mlx_inited = 1;
}

/* Run an MLX call, normalising failure. Returns 0 on success, -1 on error.
 * On error the caller must NOT use `*out` — MLX leaves it empty/dirty. */
#define mlx_ck(expr) ( (expr) == 0 ? 0 : -1 )

/* ── Tensor handle ──────────────────────────────────────────────────────────
 * The first field is NOT ModelFormat: tensors are not models, and keeping the
 * layouts distinct means a tensor can never be passed to model_free() by
 * accident (handle_fmt would read garbage). Tensors use their own magic. */
#define IONIC_MLX_MAGIC 0x4D4C5854  /* "MLXT" */

typedef struct {
    uint32_t   magic;
    uint32_t   alive;      /* 0 once freed or moved away from             */
    mlx_array  a;
    int64_t    pool;       /* IONIC_POOL_CPU / IONIC_POOL_GPU / _NONE      */
    int64_t    bytes;      /* charged against `pool` while this is alive  */
    uint32_t   owns_array; /* 0 after a move: another handle holds `a`    */
    /* How many handles name this allocation. `let b = a` makes this 2, and
     * `ionic_mlx_free` releases only when the last one goes. */
    uint32_t   rc;
    /* A number that is never reused, assigned once at construction.
     *
     * Handle *addresses* are not identities: `mlx_free(a)` returns the 40-byte
     * struct to the heap, and the next `calloc` for a same-sized handle
     * usually hands the same address back. Anything that compares raw
     * `MlxTensor*` values to answer "is this still the value I cached?" is
     * therefore comparing allocations, not values, and will silently accept a
     * stale one. That is exactly the question `ionic_mlx_kernel_apply` asks
     * before reusing its input descriptor, so the answer has to be something
     * the allocator cannot recycle. */
    uint64_t   id;
} MlxTensor;

/* Source of `MlxTensor.id`. Monotonic, process-lifetime, never reused. */
static uint64_t g_mlx_tensor_ids = 0;

/* The stream an op on this pool must run on. Keeping the pool in the handle —
 * rather than one process-global stream — is what makes `tensor@cpu` and
 * `tensor@gpu` distinguishable at runtime at all. Before this, all 36 call
 * sites hardcoded the GPU stream, so `tensor@cpu` was already VRAM and a
 * transfer could not have meant anything even if it had been implemented. */
static mlx_stream pool_stream(int64_t pool) {
    return pool == IONIC_POOL_GPU ? g_mlx_gpu_stream : g_mlx_cpu_stream;
}

/* 1 when a transfer between the pools moves no bytes: on Apple silicon both
 * pools address the same physical memory, so only the accountancy changes.
 * A discrete backend would define IONIC_POOLS_DISCRETE and pay the copy. */
static int pools_unified(void) {
#if defined(IONIC_POOLS_DISCRETE)
    return 0;
#else
    bool metal = false;
    if (mlx_ck(mlx_metal_is_available(&metal)) != 0) return 1;
    return metal ? 1 : 0;
#endif
}

/* Report and abort when `bytes` would not fit in `pool`.
 *
 * This is Stage D's backstop. The static checker rejects what it can *prove* is
 * over budget and exempts the rest with a warning (see budget_end() in
 * src/semantic/checker.ionic), so the exemptions must be caught here or the
 * declaration is a fiction: a 64 MiB `vram` happily charged 16 GiB and the
 * program exited 0. Failing at the allocation is the point — the alternative is
 * an OOM hours later, or silent overcommit on a device that has one.
 *
 * exit(1) rather than a NULL handle: Ionic has no way to observe NULL from an
 * mlx_* call (every one returns a tensor or a scalar), so returning NULL would
 * turn an over-budget program into a segfault at an unrelated line — exactly
 * the "corrupt memory later" this exists to prevent. `ionic_bounds_panic`
 * makes the same choice for the same reason.
 *
 * Refusing rather than falling back is also decision §4.4a of the plan: a
 * program that believes it ran on the accelerator must never silently not have.
 */
static void pool_capacity_panic(int64_t pool, int64_t bytes) {
    fprintf(stderr,
        "ionic: accelerator pool exhausted: a %lld-byte allocation does not fit "
        "%s (%lld of %lld bytes in use)\n"
        "       the declared budget came from `let vram = %lld;`; the static "
        "checker could not size this value, so what it measured was a lower "
        "bound. Raise the pool, narrow the scope's fraction, or free what is no "
        "longer live.\n",
        (long long)bytes, pool_name(pool),
        (long long)g_pool_bytes[pool], (long long)g_pool_capacity[pool],
        (long long)g_pool_capacity[pool]);
    exit(1);
}

/* How many bytes the device backing `pool` can actually hold, or 0 if unknown.
 *
 * For VRAM this is Metal's `max_recommended_working_set_size`, not the card's
 * nominal memory: on Apple silicon the GPU may address only a slice of the
 * unified RAM, and that slice is the number an allocator will honour. Asking
 * for `memory_size` instead would report 8 GiB on a machine that Metal caps at
 * 5.3 GiB, and the whole point of the comparison is to catch exactly that gap.
 *
 * For SRAM it is physical host memory — the pool has no other limit, because
 * `vram` names the accelerator pool (see g_pool_capacity above). */
static int64_t mlx_device_capacity(int64_t pool) {
    if (pool == IONIC_POOL_CPU) return host_ram_bytes();
    if (pool != IONIC_POOL_GPU) return 0;

    ionic_mlx_init();
    mlx_device      dev  = mlx_device_new_type(MLX_GPU, 0);
    mlx_device_info info = mlx_device_info_new();   /* empty; get() fills it */
    int64_t         out  = 0;

    if (mlx_ck(mlx_device_info_get(&info, dev)) == 0) {
        size_t v = 0;
        if (mlx_ck(mlx_device_info_get_size(
                &v, info, "max_recommended_working_set_size")) == 0) {
            out = (int64_t)v;
        }
    }
    mlx_device_info_free(info);
    mlx_device_free(dev);
    return out;
}

/* Ionic-facing: how many bytes pool `p` really holds, or 0 when unknown.
 *
 * `mlx_pool_capacity(p)` answers "how much did the program say it may use",
 * this answers "how much is there". A program (or a test) needs both to reason
 * about whether its declaration is honest on the machine it is running on. */
int64_t ionic_mlx_device_capacity(int64_t pool) { return mlx_device_capacity(pool); }

/* Pools whose declaration has already been compared against the hardware.
 *
 * The comparison is a warning, and a warning printed once per pool is a
 * diagnostic; one printed per allocation is noise the user will scroll past. */
static int g_pool_checked[IONIC_POOL_COUNT] = {0, 0};

/* Format a byte count as GiB with one decimal, for diagnostics.
 *
 * Byte counts are unreadable at ten digits and the question this answers is
 * "which of these two numbers is bigger", so the comparison is shown in the
 * units it is actually made in. Integer arithmetic on tenths avoids rounding
 * surprises; `bytes * 10` cannot overflow for any plausible capacity. */
static void fmt_gib(char *buf, size_t cap, int64_t bytes) {
    int64_t tenths = (bytes * 10) / (int64_t)(1024 * 1024 * 1024);
    snprintf(buf, cap, "%lld.%lld GiB",
             (long long)(tenths / 10), (long long)(tenths % 10));
}

/* Report, once, when a declared pool is larger than the device backing it.
 *
 * Deliberately a warning and not a refusal. The declaration is a budget the
 * program promises to stay under, and a budget larger than today's device is
 * a program that will run on a bigger machine — refusing that would make the
 * declaration a hardware requirement it was never documented to be. What is
 * not acceptable is silence: `let vram = 25769803776;` on an 8 GiB laptop is a
 * number that can never be honoured here, and an author who wrote it deserves
 * to be told which two numbers disagree.
 *
 * Called from pool_charge() rather than ionic_pool_set_capacity(). Setting the
 * capacity happens before any user code runs, and this repo's own `vram`
 * examples are compile-only references that declare 24 GiB and never allocate;
 * comparing at startup would warn on programs that are simply not running yet.
 * The declaration only becomes a claim about this machine when the program asks
 * this machine for accelerator bytes. */
static void pool_check_declaration(int64_t pool) {
    if (!pool_valid(pool) || g_pool_checked[pool]) return;
    g_pool_checked[pool] = 1;

    int64_t declared = g_pool_capacity[pool];
    int64_t device   = mlx_device_capacity(pool);
    if (declared <= 0 || device <= 0 || declared <= device) return;

    char want[32], have[32];
    fmt_gib(want, sizeof(want), declared);
    fmt_gib(have, sizeof(have), device);
    fprintf(stderr,
        "ionic: warning: %s is declared as %s but this device offers %s\n"
        "       the first allocation will be charged against the %s figure, so "
        "this program cannot use the budget it declares on this machine. The "
        "declaration is legal (it will fit a larger device); lower `let vram` to "
        "match if this program is meant to run here.\n",
        pool_name(pool), want, have, have);
}

/* Charge `bytes` to `pool`, refusing the allocation if it would not fit.
 *
 * Release is unconditional: giving bytes back can never over-fill. The
 * comparison avoids `used + bytes` so a huge request cannot overflow into a
 * negative sum and slip past the check. */
static void pool_charge(int64_t pool, int64_t bytes) {
    if (!pool_valid(pool)) return;
    if (bytes > 0) pool_check_declaration(pool);
    if (bytes > 0 && g_pool_capacity[pool] > 0
        && bytes > g_pool_capacity[pool] - g_pool_bytes[pool]) {
        pool_capacity_panic(pool, bytes);
    }
    g_pool_bytes[pool] += bytes;
    if (g_pool_bytes[pool] < 0) g_pool_bytes[pool] = 0;  /* defensive */
}

/* Construct a handle in a given pool. Sizes the array so the pool's occupancy
 * is answerable from Ionic (`mlx_pool_bytes`). Constructors charge SRAM; only a
 * transfer charges VRAM, which is the operation a capacity budget bounds. */
static MlxTensor *mlx_tensor_new_at(mlx_array a, int64_t pool) {
    MlxTensor *t = (MlxTensor *)calloc(1, sizeof(MlxTensor));
    if (!t) return NULL;
    t->magic      = IONIC_MLX_MAGIC;
    t->alive      = 1;
    t->a          = a;
    t->pool       = pool;
    t->bytes      = (int64_t)mlx_array_nbytes(a);
    t->owns_array = 1;
    t->rc         = 1;
    t->id         = ++g_mlx_tensor_ids;
    pool_charge(pool, t->bytes);
    return t;
}

/* Default: SRAM. Every constructor and every safetensors lookup lands here,
 * matching the checker's rule that constructors take no tensor operand and so
 * have no pool to infer one from (docs/plan-placement.md §3.3a). */
static MlxTensor *mlx_tensor_new(mlx_array a) {
    return mlx_tensor_new_at(a, IONIC_POOL_CPU);
}

/* Validate a handle coming from Ionic. A dangling/NULL/mistyped pointer is a
 * hard programmer error, so we report and return NULL rather than crash. */
static MlxTensor *mlx_tensor_of(void *h) {
    if (!h) { fprintf(stderr, "[ionic/mlx] null tensor handle\n"); return NULL; }
    MlxTensor *t = (MlxTensor *)h;
    if (t->magic != IONIC_MLX_MAGIC) {
        fprintf(stderr, "[ionic/mlx] bad tensor handle (not an mlx tensor)\n");
        return NULL;
    }
    if (!t->alive) {
        fprintf(stderr, "[ionic/mlx] use of a freed tensor\n");
        return NULL;
    }
    return t;
}

/* Unwrap for ops: returns the mlx_array, or bails out of the enclosing
 * function with NULL. Every op below is a `void *`-returning entry point, so
 * this is safe to use uniformly. */
#define MLX_ARG(h) \
    MlxTensor *_t = mlx_tensor_of(h); \
    if (!_t) return NULL; \
    mlx_array  _a    = _t->a; \
    int64_t    _pool = _t->pool; \
    mlx_stream _s    = pool_stream(_pool); \
    (void)_a; (void)_s

/* ── Shape helper ───────────────────────────────────────────────────────────
 * Ionic passes shapes as an `[int64]` array. MLX wants `const int*`. Convert
 * into a caller-provided stack buffer (capped so a malformed input can't
 * overflow). Returns the number of dims, or -1 on error. */
#define IONIC_MLX_MAX_DIMS 8

static int mlx_shape_from_arr(void *shape_arr, int *out, size_t *n_out) {
    if (!shape_arr) { *n_out = 0; return 0; }
    IonicArray *sa = (IonicArray *)shape_arr;
    if (sa->len > IONIC_MLX_MAX_DIMS) {
        fprintf(stderr, "[ionic/mlx] shape has %lld dims, max is %d\n",
                (long long)sa->len, IONIC_MLX_MAX_DIMS);
        return -1;
    }
    int64_t *slots = (int64_t *)sa->data;
    for (int64_t i = 0; i < sa->len; i++) out[i] = (int)slots[i];
    *n_out = (size_t)sa->len;
    return 0;
}

/* ── Construction ─────────────────────────────────────────────────────────── */

void *ionic_mlx_zeros(void *shape_arr, int64_t dtype) {
    ionic_mlx_init();
    int shape[IONIC_MLX_MAX_DIMS]; size_t n = 0;
    if (mlx_shape_from_arr(shape_arr, shape, &n) != 0) return NULL;
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_zeros(&r, shape, n, ionic_dtype_to_mlx(dtype), g_mlx_cpu_stream)) != 0) return NULL;
    return mlx_tensor_new(r);
}

void *ionic_mlx_ones(void *shape_arr, int64_t dtype) {
    ionic_mlx_init();
    int shape[IONIC_MLX_MAX_DIMS]; size_t n = 0;
    if (mlx_shape_from_arr(shape_arr, shape, &n) != 0) return NULL;
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_ones(&r, shape, n, ionic_dtype_to_mlx(dtype), g_mlx_cpu_stream)) != 0) return NULL;
    return mlx_tensor_new(r);
}

/* Float arguments arrive as int64 IEEE-754 bit patterns in GP registers, not in
 * D0-D7: the native codegen has no float register ABI and every other float
 * builtin in this runtime uses the same convention (see d2i64/i642d above).
 * Declaring these parameters `double` would read the wrong register bank — the
 * compiler would pass 4.0 in X1 while the callee looked in D1. */
void *ionic_mlx_full(void *shape_arr, int64_t val_bits, int64_t dtype) {
    ionic_mlx_init();
    int shape[IONIC_MLX_MAX_DIMS]; size_t n = 0;
    if (mlx_shape_from_arr(shape_arr, shape, &n) != 0) return NULL;
    mlx_array s = mlx_array_new_float32((float)i642d(val_bits));
    mlx_array r = mlx_array_new();
    int rc = mlx_ck(mlx_full(&r, shape, n, s, ionic_dtype_to_mlx(dtype), g_mlx_cpu_stream));
    mlx_array_free(s);
    if (rc != 0) return NULL;
    return mlx_tensor_new(r);
}

void *ionic_mlx_arange(int64_t start_b, int64_t stop_b, int64_t step_b, int64_t dtype) {
    ionic_mlx_init();
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_arange(&r, i642d(start_b), i642d(stop_b), i642d(step_b),
                          ionic_dtype_to_mlx(dtype), g_mlx_cpu_stream)) != 0) return NULL;
    return mlx_tensor_new(r);
}

void *ionic_mlx_eye(int64_t n, int64_t m, int64_t dtype) {
    ionic_mlx_init();
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_eye(&r, (int)n, (int)m, 0, ionic_dtype_to_mlx(dtype), g_mlx_cpu_stream)) != 0) return NULL;
    return mlx_tensor_new(r);
}

/* Random init — what parameter tensors are seeded with. This is a primitive,
 * not an initialisation policy: no Xavier/He scaling rule is applied here. */
void *ionic_mlx_random_normal(void *shape_arr, int64_t loc_b, int64_t scale_b, int64_t dtype) {
    ionic_mlx_init();
    int shape[IONIC_MLX_MAX_DIMS]; size_t n = 0;
    if (mlx_shape_from_arr(shape_arr, shape, &n) != 0) return NULL;
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_random_normal(&r, shape, n, ionic_dtype_to_mlx(dtype),
                                 (float)i642d(loc_b), (float)i642d(scale_b), mlx_array_empty,
                                 g_mlx_cpu_stream)) != 0) return NULL;
    return mlx_tensor_new(r);
}

void *ionic_mlx_random_uniform(void *shape_arr, int64_t lo_b, int64_t hi_b, int64_t dtype) {
    ionic_mlx_init();
    int shape[IONIC_MLX_MAX_DIMS]; size_t n = 0;
    if (mlx_shape_from_arr(shape_arr, shape, &n) != 0) return NULL;
    mlx_array low  = mlx_array_new_float32((float)i642d(lo_b));
    mlx_array high = mlx_array_new_float32((float)i642d(hi_b));
    mlx_array r    = mlx_array_new();
    int rc = mlx_ck(mlx_random_uniform(&r, low, high, shape, n,
                                       ionic_dtype_to_mlx(dtype), mlx_array_empty,
                                       g_mlx_cpu_stream));
    mlx_array_free(low);
    mlx_array_free(high);
    if (rc != 0) return NULL;
    return mlx_tensor_new(r);
}

/* Build a tensor from a flat [float64] Ionic array plus a shape. This is the
 * bridge from ordinary Ionic data into GPU math. Values are copied, so the
 * caller may free/mutate the source array afterwards. */
void *ionic_mlx_from_array(void *flat_arr, void *shape_arr, int64_t dtype) {
    ionic_mlx_init();
    if (!flat_arr) { fprintf(stderr, "[ionic/mlx] from_array: null array\n"); return NULL; }
    int shape[IONIC_MLX_MAX_DIMS]; size_t n = 0;
    if (mlx_shape_from_arr(shape_arr, shape, &n) != 0) return NULL;

    IonicArray *fa = (IonicArray *)flat_arr;
    size_t total = 1;
    for (size_t i = 0; i < n; i++) total *= (size_t)(shape[i] > 0 ? shape[i] : 0);
    if ((int64_t)total != fa->len) {
        fprintf(stderr, "[ionic/mlx] from_array: shape implies %zu elements, array has %lld\n",
                total, (long long)fa->len);
        return NULL;
    }

    int64_t *slots = (int64_t *)fa->data;
    mlx_dtype mdt = ionic_dtype_to_mlx(dtype);
    int rc;

    /* Fast path: f32/f64 buffer straight in. Ionic stores float64s as their
     * bit pattern in i64 slots, so f64 needs no conversion at all. */
    if (mdt == MLX_FLOAT64) {
        mlx_array r = mlx_array_new_data(slots, shape, (int)n, MLX_FLOAT64);
        return mlx_tensor_new(r);
    }
    if (mdt == MLX_FLOAT32) {
        float *buf = (float *)malloc(total * sizeof(float));
        if (!buf) return NULL;
        for (size_t i = 0; i < total; i++) {
            double d; memcpy(&d, &slots[i], 8);
            buf[i] = (float)d;
        }
        mlx_array r = mlx_array_new_data(buf, shape, (int)n, MLX_FLOAT32);
        free(buf);              /* mlx_array_new_data copies the buffer */
        return mlx_tensor_new(r);
    }
    if (mdt == MLX_INT32 || mdt == MLX_INT64) {
        /* Integers arrive as plain i64 values (not bit patterns). */
        if (mdt == MLX_INT64) {
            mlx_array r = mlx_array_new_data(slots, shape, (int)n, MLX_INT64);
            return mlx_tensor_new(r);
        }
        int32_t *buf = (int32_t *)malloc(total * sizeof(int32_t));
        if (!buf) return NULL;
        for (size_t i = 0; i < total; i++) buf[i] = (int32_t)slots[i];
        mlx_array r = mlx_array_new_data(buf, shape, (int)n, MLX_INT32);
        free(buf);
        return mlx_tensor_new(r);
    }

    /* Generic path: build as f64 then cast. */
    mlx_array base = mlx_array_new_data(slots, shape, (int)n, MLX_FLOAT64);
    mlx_array r    = mlx_array_new();
    rc = mlx_ck(mlx_astype(&r, base, mdt, g_mlx_cpu_stream));
    mlx_array_free(base);
    if (rc != 0) return NULL;
    return mlx_tensor_new(r);
}

/* ── Materialisation and inspection ───────────────────────────────────────── */

/* Force the graph to run. Idempotent; safe on already-evaluated tensors. */
int64_t ionic_mlx_eval(void *h) {
    MlxTensor *t = mlx_tensor_of(h);
    if (!t) return -1;
    if (mlx_ck(mlx_array_eval(t->a)) != 0) return -1;
    return 0;
}

int64_t ionic_mlx_ndim(void *h) {
    MlxTensor *t = mlx_tensor_of(h);
    if (!t) return -1;
    return (int64_t)mlx_array_ndim(t->a);
}

/* Element count (product of dims), i.e. what a flattened [float64] needs. */
int64_t ionic_mlx_size(void *h) {
    MlxTensor *t = mlx_tensor_of(h);
    if (!t) return -1;
    return (int64_t)mlx_array_size(t->a);
}

/* Dimension `i`, or -1 if out of range. */
int64_t ionic_mlx_dim(void *h, int64_t i) {
    MlxTensor *t = mlx_tensor_of(h);
    if (!t) return -1;
    int nd = (int)mlx_array_ndim(t->a);
    if (i < 0 || i >= nd) return -1;
    return (int64_t)mlx_array_shape(t->a)[i];
}

/* Shape as an [int64] Ionic array, so the same value can be fed back into
 * reshape/zeros — the shapes compose. */
void *ionic_mlx_shape(void *h) {
    MlxTensor *t = mlx_tensor_of(h);
    if (!t) return ionic_array_alloc(1);
    int nd = (int)mlx_array_ndim(t->a);
    const int *sh = mlx_array_shape(t->a);
    IonicArray *out = ionic_array_alloc(nd > 0 ? nd : 1);
    for (int i = 0; i < nd; i++) ionic_array_push_i64(out, (int64_t)sh[i]);
    return out;
}

int64_t ionic_mlx_dtype(void *h) {
    MlxTensor *t = mlx_tensor_of(h);
    if (!t) return -1;
    return mlx_dtype_to_ionic(mlx_array_dtype(t->a));
}

/* Copy the tensor out into a flat [float64] Ionic array (row-major).
 * Evaluates first. Any dtype is converted to float64; use mlx_dtype() if you
 * need to know what it was. Note the element order is MLX's row-major order.
 *
 * ── Materialise before reading, or a transposed view reads out wrong ────────
 *
 * `mlx_array_data_<dtype>` returns a pointer to the array's *storage*, not to
 * its logical element order. For an array that is a non-materialised view — a
 * transpose, a strided slice, the `[B,H,T,D]`/`[B,T,H,D]` reshuffles an attention
 * block does constantly — those two orders differ, and the raw pointer hands
 * back the storage order. Measured directly: transposing [[1,2,3],[4,5,6]]
 * gives shape 3x2 but the raw pointer still reads 1 2 3 4 5 6, not 1 4 2 5 3 6.
 * Nothing errors; the program just computes on the wrong numbers, which is the
 * worst failure mode there is.
 *
 * (MLX's own `_mlx_array_is_row_contiguous` even reports such a transposed
 * array as contiguous, so that predicate cannot be used to decide this.)
 *
 * `mlx_contiguous` materialises a row-major copy and is a no-op on an array that
 * already is one, so doing it unconditionally costs nothing in the common case
 * and is correct in every case. The copy is freed before returning.
 */
void *ionic_mlx_to_array(void *h) {
    MlxTensor *t = mlx_tensor_of(h);
    if (!t) return ionic_array_alloc(1);

    /* Materialise a row-major copy so the element pointer below reads in
     * logical order. Freeing it at the end is handled by the single `goto out`
     * path so every early return still releases it. */
    mlx_array src = mlx_array_new();
    if (mlx_ck(mlx_contiguous(&src, t->a, /*allow_col_major*/ false,
                              pool_stream(t->pool))) != 0) {
        mlx_array_free(src);
        return ionic_array_alloc(1);
    }
    if (mlx_ck(mlx_array_eval(src)) != 0) {
        mlx_array_free(src);
        return ionic_array_alloc(1);
    }

    size_t total = mlx_array_size(src);
    IonicArray *out = ionic_array_alloc((int64_t)(total > 0 ? total : 1));
    mlx_dtype dt = mlx_array_dtype(src);

    /* Read natively where possible, then widen to double bit patterns. */
    switch (dt) {
        case MLX_FLOAT32: {
            const float *p = mlx_array_data_float32(src);
            if (!p) break;
            for (size_t i = 0; i < total; i++) ionic_array_push_i64(out, d2i64((double)p[i]));
            mlx_array_free(src);
            return out;
        }
        case MLX_FLOAT64: {
            const double *p = mlx_array_data_float64(src);
            if (!p) break;
            for (size_t i = 0; i < total; i++) ionic_array_push_i64(out, d2i64(p[i]));
            mlx_array_free(src);
            return out;
        }
        case MLX_INT64: {
            const int64_t *p = mlx_array_data_int64(src);
            if (!p) break;
            for (size_t i = 0; i < total; i++) ionic_array_push_i64(out, d2i64((double)p[i]));
            mlx_array_free(src);
            return out;
        }
        case MLX_INT32: {
            const int32_t *p = mlx_array_data_int32(src);
            if (!p) break;
            for (size_t i = 0; i < total; i++) ionic_array_push_i64(out, d2i64((double)p[i]));
            mlx_array_free(src);
            return out;
        }
        case MLX_UINT8: {
            const uint8_t *p = mlx_array_data_uint8(src);
            if (!p) break;
            for (size_t i = 0; i < total; i++) ionic_array_push_i64(out, d2i64((double)p[i]));
            mlx_array_free(src);
            return out;
        }
        case MLX_BOOL: {
            const bool *p = mlx_array_data_bool(src);
            if (!p) break;
            for (size_t i = 0; i < total; i++) ionic_array_push_i64(out, d2i64(p[i] ? 1.0 : 0.0));
            mlx_array_free(src);
            return out;
        }
        default: break;   /* f16/bf16: go through a cast below */
    }

    /* Fallback: cast to f32 in-graph, then read. */
    mlx_array c = mlx_array_new();
    if (mlx_ck(mlx_astype(&c, src, MLX_FLOAT32, pool_stream(t->pool))) == 0
        && mlx_ck(mlx_array_eval(c)) == 0) {
        const float *p = mlx_array_data_float32(c);
        if (p) {
            for (size_t i = 0; i < total; i++) ionic_array_push_i64(out, d2i64((double)p[i]));
        }
    }
    mlx_array_free(c);
    mlx_array_free(src);
    return out;
}

/* Scalar extraction for size-1 tensors (a "loss value" read-out). Returns the
 * float64 bit pattern, matching every other float builtin in this runtime.
 * Returns 0 for non-scalar input; check mlx_size() first if that matters.
 *
 * The dtype must be dispatched on: mlx_array_item_float32() reinterprets the
 * stored bytes rather than converting, so reading an int32 tensor through it
 * yields the float whose bit pattern happens to match (argmax's 1 becomes
 * 1.4e-45) instead of 1.0. */
int64_t ionic_mlx_item(void *h) {
    MlxTensor *t = mlx_tensor_of(h);
    if (!t) return 0;
    if (mlx_array_size(t->a) != 1) {
        fprintf(stderr, "[ionic/mlx] item: tensor has %zu elements, not 1\n",
                mlx_array_size(t->a));
        return 0;
    }
    if (mlx_ck(mlx_array_eval(t->a)) != 0) return 0;

    switch (mlx_array_dtype(t->a)) {
        case MLX_INT64:  { int64_t v = 0; if (mlx_ck(mlx_array_item_int64(&v, t->a))   != 0) return 0; return d2i64((double)v); }
        case MLX_INT32:  { int32_t v = 0; if (mlx_ck(mlx_array_item_int32(&v, t->a))   != 0) return 0; return d2i64((double)v); }
        case MLX_INT16:  { int16_t v = 0; if (mlx_ck(mlx_array_item_int16(&v, t->a))   != 0) return 0; return d2i64((double)v); }
        case MLX_UINT32: { uint32_t v = 0; if (mlx_ck(mlx_array_item_uint32(&v, t->a)) != 0) return 0; return d2i64((double)v); }
        case MLX_UINT8:  { uint8_t v = 0; if (mlx_ck(mlx_array_item_uint8(&v, t->a))   != 0) return 0; return d2i64((double)v); }
        case MLX_BOOL:   { bool v = false; if (mlx_ck(mlx_array_item_bool(&v, t->a))   != 0) return 0; return d2i64(v ? 1.0 : 0.0); }
        case MLX_FLOAT64: { double v = 0.0; if (mlx_ck(mlx_array_item_float64(&v, t->a)) != 0) return 0; return d2i64(v); }
        case MLX_FLOAT32: default: {
            float v = 0.0f;
            if (mlx_ck(mlx_array_item_float32(&v, t->a)) != 0) return 0;
            return d2i64((double)v);
        }
    }
}

/* ── Lifetime ─────────────────────────────────────────────────────────────── */

/* Take another reference to a handle. Emitted by codegen wherever a handle
 * value is *copied* rather than moved: `let b = a;`, passing a tensor to a
 * function, and `return x`. Returns the handle so the caller can use the result
 * as a value.
 *
 * This is what makes `let b = a` mean what the docs say it means. Before it,
 * both names held the same `MlxTensor*`, so `mlx_free(a)` freed the struct and
 * left `b` dangling: `mlx_tensor_of(b)` then read `magic` out of reclaimed
 * memory, printed "bad tensor handle", and returned -1. Because the handle is
 * 40 bytes — the same size class as much of the rest of the heap — the free
 * usually *succeeded* and the program exited 0 with a wrong answer. */
void *ionic_mlx_retain(void *h) {
    MlxTensor *t = mlx_tensor_of(h);
    if (!t) return h;
    t->rc += 1;
    return h;
}

/* Free a tensor reference. Null-tolerant.
 *
 * The handle is reference counted: `let b = a` and a tensor argument each add a
 * reference, so this releases the allocation only when the last name for it
 * goes. A second `mlx_free` on a name that is already dead is caught by the
 * `alive` flag (the checker rejects it statically; this is the backstop).
 *
 * A handle that no longer owns its array (it was moved away from) releases
 * nothing: the bytes belong to the handle the transfer produced. Releasing the
 * array twice would be a double free of the same refcount, which MLX turns
 * into a use-after-free the moment either handle is read. */
void ionic_mlx_free(void *h) {
    MlxTensor *t = mlx_tensor_of(h);
    if (!t) return;
    if (t->owns_array) {
        /* A live owner. Drop this reference; the last one releases the bytes. */
        if (t->rc > 1) { t->rc -= 1; return; }
        pool_charge(t->pool, -t->bytes);
        mlx_array_free(t->a);
    }
    /* Either the last owner, or a tombstone left by a move. Neither has bytes
     * left to give back, so both just retire the struct. */
    t->alive = 0;
    free(t);
}

/* ── Transfers between pools ─────────────────────────────────────────────────
 * `.toGpu()` / `.toCpu()` compile to these. Before them, codegen emitted the
 * operand's value unchanged (`native.ionic:1539`), so a "transfer" was a no-op
 * and `tensor@cpu`/`tensor@gpu` were the same pool at runtime no matter what
 * the checker proved about them.
 *
 * The semantics are the ones docs/plan-placement.md §4.3 settled on: a
 * transfer is a MOVE. The destination handle takes the array reference over
 * and the source is left not owning it, so the checker's use-after-move rule
 * has something real behind it — the source's bytes are unaccounted from its
 * pool and accounted to the destination's.
 *
 * On unified memory (Apple silicon) both pools address the same physical bytes,
 * so no data is copied and the array reference is handed over as-is. On a
 * discrete backend the value is copied onto the destination stream and the
 * source's storage is released; that is what `pools_unified()` distinguishes.
 * `mlx_copy` is the primitive either way, so the two paths differ only in
 * whether the source is reclaimed.
 */
static void *mlx_transfer(void *h, int64_t to_pool) {
    MlxTensor *t = mlx_tensor_of(h);
    if (!t) return NULL;

    if (t->pool == to_pool) {
        /* Already there. Returning a *new* handle rather than `h` keeps the
         * move contract uniform: the caller always ends up owning the result,
         * and the source is always dead afterwards. */
        t->alive      = 0;
        t->owns_array = 0;
        pool_charge(t->pool, -t->bytes);
        return mlx_tensor_new_at(t->a, to_pool);
    }

    int64_t from_pool = t->pool;
    mlx_array moved;

    if (pools_unified()) {
        /* Same physical bytes, different accountancy. Bump the refcount so the
         * destination handle owns a reference of its own, then drop the
         * source's. */
        moved = mlx_array_new();
        if (mlx_ck(mlx_array_set(&moved, t->a)) != 0) return NULL;
    } else {
        /* Discrete pools: the value must physically land on the destination
         * stream before the source storage can be reclaimed. */
        moved = mlx_array_new();
        if (mlx_ck(mlx_copy(&moved, t->a, pool_stream(to_pool))) != 0) return NULL;
        if (mlx_ck(mlx_array_eval(moved)) != 0) {
            mlx_array_free(moved);
            return NULL;
        }
    }

    /* Move, not copy: the source stops owning its array and its bytes leave the
     * source pool. The checker already rejects reading the source afterwards;
     * this makes the runtime agree instead of leaving two handles over one
     * allocation. */
    t->alive      = 0;
    t->owns_array = 0;
    pool_charge(from_pool, -t->bytes);
    mlx_array_free(t->a);

    return mlx_tensor_new_at(moved, to_pool);
}

/* Ionic-facing: `.toGpu()` / `.toCpu()`. Both take the source handle and return
 * the destination handle; codegen reassigns the slot to the result. */
void *ionic_mlx_to_gpu(void *h) { return mlx_transfer(h, IONIC_POOL_GPU); }
void *ionic_mlx_to_cpu(void *h) { return mlx_transfer(h, IONIC_POOL_CPU); }

/* ── Pool introspection ──────────────────────────────────────────────────────
 * These are what make the pool model observable from Ionic, and therefore
 * testable. Without them a transfer that silently did nothing would look
 * exactly like one that worked: the existing master test only ever checked
 * that the *types* line up.
 *
 *   mlx_pool(h)         -> IONIC_POOL_CPU (0) / IONIC_POOL_GPU (1) / -1
 *   mlx_pool_bytes(p)   -> bytes currently charged to pool p, or -1
 *   mlx_pool_count()    -> number of pools (2)
 */
int64_t ionic_mlx_pool(void *h) {
    MlxTensor *t = mlx_tensor_of(h);
    if (!t) return -1;
    return t->pool;
}

int64_t ionic_mlx_pool_bytes(int64_t pool) {
    if (!pool_valid(pool)) return -1;
    return g_pool_bytes[pool];
}

int64_t ionic_mlx_pool_count(void) { return IONIC_POOL_COUNT; }

/* Whether a transfer between the two pools is free on this backend. Ionic uses
 * this to assert "unified memory means the byte count does not move" without
 * hard-coding the answer per platform. */
int64_t ionic_mlx_pools_unified(void) { return pools_unified(); }

/* ── Elementwise binary ops ───────────────────────────────────────────────── */

#define MLX_BINOP_IMPL(fname, mlxfn)                                       \
    void *fname(void *ha, void *hb) {                                      \
        ionic_mlx_init();                                                  \
        MLX_ARG(ha);                                                       \
        MlxTensor *_tb = mlx_tensor_of(hb);                                \
        if (!_tb) return NULL;                                             \
        mlx_array _r = mlx_array_new();                                    \
        if (mlx_ck(mlxfn(&_r, _a, _tb->a,                                  \
                         _s)) != 0) return NULL;             \
        return mlx_tensor_new_at(_r, _pool);                                         \
    }

MLX_BINOP_IMPL(ionic_mlx_add,      mlx_add)
MLX_BINOP_IMPL(ionic_mlx_subtract, mlx_subtract)
MLX_BINOP_IMPL(ionic_mlx_multiply, mlx_multiply)
MLX_BINOP_IMPL(ionic_mlx_divide,   mlx_divide)
MLX_BINOP_IMPL(ionic_mlx_power,    mlx_power)
MLX_BINOP_IMPL(ionic_mlx_maximum,  mlx_maximum)
MLX_BINOP_IMPL(ionic_mlx_minimum,  mlx_minimum)
MLX_BINOP_IMPL(ionic_mlx_matmul,   mlx_matmul)

#undef MLX_BINOP_IMPL

/* ── Elementwise unary ops ────────────────────────────────────────────────── */

#define MLX_UNOP_IMPL(fname, mlxfn)                                        \
    void *fname(void *h) {                                                 \
        ionic_mlx_init();                                                  \
        MLX_ARG(h);                                                        \
        mlx_array _r = mlx_array_new();                                    \
        if (mlx_ck(mlxfn(&_r, _a, _s)) != 0) return NULL;     \
        return mlx_tensor_new_at(_r, _pool);                                         \
    }

MLX_UNOP_IMPL(ionic_mlx_negative, mlx_negative)
MLX_UNOP_IMPL(ionic_mlx_square,   mlx_square)
MLX_UNOP_IMPL(ionic_mlx_sqrt,     mlx_sqrt)
MLX_UNOP_IMPL(ionic_mlx_exp,      mlx_exp)
MLX_UNOP_IMPL(ionic_mlx_log,      mlx_log)
MLX_UNOP_IMPL(ionic_mlx_abs,      mlx_abs)
MLX_UNOP_IMPL(ionic_mlx_tanh,     mlx_tanh)
MLX_UNOP_IMPL(ionic_mlx_erf,      mlx_erf)

#undef MLX_UNOP_IMPL

/* contiguous takes an extra bool in MLX; wrap it so the Ionic surface stays
 * uniform (one argument). */
void *ionic_mlx_contiguous(void *h) {
    ionic_mlx_init();
    MLX_ARG(h);
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_contiguous(&r, _a, false, _s)) != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

/* ── Reductions ───────────────────────────────────────────────────────────── */

/* Sum of every element (optionally keeping dims). The classic
 * "sum the squared errors" ingredient. */
void *ionic_mlx_sum(void *h, int64_t keepdims) {
    ionic_mlx_init();
    MLX_ARG(h);
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_sum(&r, _a, keepdims != 0, _s)) != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

void *ionic_mlx_mean(void *h, int64_t keepdims) {
    ionic_mlx_init();
    MLX_ARG(h);
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_mean(&r, _a, keepdims != 0, _s)) != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

void *ionic_mlx_max(void *h, int64_t keepdims) {
    ionic_mlx_init();
    MLX_ARG(h);
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_max(&r, _a, keepdims != 0, _s)) != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

void *ionic_mlx_min(void *h, int64_t keepdims) {
    ionic_mlx_init();
    MLX_ARG(h);
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_min(&r, _a, keepdims != 0, _s)) != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

/* Reduction along one axis. axis may be negative (Python-style from the end),
 * which is what softmax over the last axis needs. */
void *ionic_mlx_sum_axis(void *h, int64_t axis, int64_t keepdims) {
    ionic_mlx_init();
    MLX_ARG(h);
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_sum_axis(&r, _a, (int)axis, keepdims != 0, _s)) != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

void *ionic_mlx_mean_axis(void *h, int64_t axis, int64_t keepdims) {
    ionic_mlx_init();
    MLX_ARG(h);
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_mean_axis(&r, _a, (int)axis, keepdims != 0, _s)) != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

void *ionic_mlx_argmax(void *h, int64_t axis, int64_t keepdims) {
    ionic_mlx_init();
    MLX_ARG(h);
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_argmax_axis(&r, _a, (int)axis, keepdims != 0, _s)) != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

/* Partial sort along an axis: element `kth` is in its sorted position and
 * everything before it is <= it. That is the whole of top-k *selection* — the k
 * expert indices a router needs — without paying for a full sort of 128 experts.
 *
 * Returns indices (int32), same shape as the input, so a caller indexes with
 * `take`/`slice`. Used by lib/nn.ionic's MoE router; the alternative was a full
 * argsort, which is strictly more work for the same answer. */
void *ionic_mlx_argpartition(void *h, int64_t kth, int64_t axis) {
    ionic_mlx_init();
    MLX_ARG(h);
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_argpartition_axis(&r, _a, (int)kth, (int)axis, _s)) != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

/* Softmax over an axis — the sampling/logits step of any generator. */
void *ionic_mlx_softmax(void *h, int64_t axis) {
    ionic_mlx_init();
    MLX_ARG(h);
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_softmax_axis(&r, _a, (int)axis, false, _s)) != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

/* Log-softmax along an axis. MLX has no fused log_softmax, so this composes
 * softmax -> log on the graph (still lazy, still one eval at the end). Kept as
 * a named primitive because cross-entropy code reads better for it; it is not
 * the numerically-stable logsumexp form, which callers can build by hand from
 * mlx_max / mlx_exp / mlx_sum_axis. */
void *ionic_mlx_log_softmax(void *h, int64_t axis) {
    ionic_mlx_init();
    MLX_ARG(h);
    mlx_array sm = mlx_array_new();
    if (mlx_ck(mlx_softmax_axis(&sm, _a, (int)axis, false, _s)) != 0) return NULL;
    mlx_array r = mlx_array_new();
    int rc = mlx_ck(mlx_log(&r, sm, _s));
    mlx_array_free(sm);
    if (rc != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

/* ── Shape manipulation ───────────────────────────────────────────────────── */

void *ionic_mlx_reshape(void *h, void *shape_arr) {
    ionic_mlx_init();
    MLX_ARG(h);
    int shape[IONIC_MLX_MAX_DIMS]; size_t n = 0;
    if (mlx_shape_from_arr(shape_arr, shape, &n) != 0) return NULL;
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_reshape(&r, _a, shape, n, _s)) != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

/* Transpose given an explicit permutation of dims ([1,0] for a 2-D matrix).
 * MLX rejects an empty axis list, so a full reversal is the sensible default
 * when the caller passes no permutation. */
void *ionic_mlx_transpose(void *h, void *axes_arr) {
    ionic_mlx_init();
    MLX_ARG(h);
    int axes[IONIC_MLX_MAX_DIMS]; size_t n = 0;
    if (mlx_shape_from_arr(axes_arr, axes, &n) != 0) return NULL;

    int nd = (int)mlx_array_ndim(_a);
    int rev[IONIC_MLX_MAX_DIMS];
    if (n == 0) {
        if (nd <= 0 || nd > IONIC_MLX_MAX_DIMS) {
            fprintf(stderr, "[ionic/mlx] transpose: bad rank %d\n", nd);
            return NULL;
        }
        for (int i = 0; i < nd; i++) rev[i] = nd - 1 - i;
        mlx_array r = mlx_array_new();
        if (mlx_ck(mlx_transpose_axes(&r, _a, rev, (size_t)nd, _s)) != 0) return NULL;
        return mlx_tensor_new_at(r, _pool);
    }

    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_transpose_axes(&r, _a, axes, n, _s)) != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

/* Cast element dtype. Kept separate from construction so precision can be
 * chosen per-step (e.g. f32 activations, bf16 weights). */
void *ionic_mlx_astype(void *h, int64_t dtype) {
    ionic_mlx_init();
    MLX_ARG(h);
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_astype(&r, _a, ionic_dtype_to_mlx(dtype), _s)) != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

/* Slice: take elements [start, stop) along `axis`, leaving other dims whole.
 * MLX's raw mlx_slice takes full-rank start/stop/strides vectors, so we build
 * them here from the single-axis form the Ionic side exposes. */
void *ionic_mlx_slice(void *h, int64_t start, int64_t stop, int64_t axis) {
    ionic_mlx_init();
    MLX_ARG(h);
    int nd = (int)mlx_array_ndim(_a);
    if (nd <= 0 || nd > IONIC_MLX_MAX_DIMS) {
        fprintf(stderr, "[ionic/mlx] slice: bad rank %d\n", nd);
        return NULL;
    }
    int ax = (int)axis;
    if (ax < 0) ax += nd;
    if (ax < 0 || ax >= nd) {
        fprintf(stderr, "[ionic/mlx] slice: axis %lld out of range for rank %d\n",
                (long long)axis, nd);
        return NULL;
    }

    const int *shape = mlx_array_shape(_a);
    int st[IONIC_MLX_MAX_DIMS], sp[IONIC_MLX_MAX_DIMS], sd[IONIC_MLX_MAX_DIMS];
    for (int i = 0; i < nd; i++) { st[i] = 0; sp[i] = shape[i]; sd[i] = 1; }
    st[ax] = (int)start;
    sp[ax] = (int)stop;

    /* strides must have the same length as start/stop; passing NULL with
     * strides_num 0 makes MLX reject the call as a rank mismatch. */
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_slice(&r, _a, st, (size_t)nd, sp, (size_t)nd, sd, (size_t)nd,
                         _s)) != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

/* Gather with a *tensor* of indices, broadcast elementwise along `axis`.
 *
 * Different from `ionic_mlx_take`, which takes a flat `[int64]` and selects whole
 * slices. This one pairs index-by-index, so `probs [T,E]` gathered with
 * `idx [T,K]` on axis 1 yields the `[T,K]` routing weights of the selected
 * experts — the step a top-k router needs and `take` cannot express, because
 * each row of a routed batch selects *different* columns.
 *
 * Both operands are handles. Index dtype must be an integer type; `argpartition`
 * already returns int32, so the common path needs no cast. */
void *ionic_mlx_take_along_axis(void *h, void *idx_h, int64_t axis) {
    ionic_mlx_init();
    MlxTensor *a = mlx_tensor_of(h);
    MlxTensor *ix = mlx_tensor_of(idx_h);
    if (!a || !ix) return NULL;
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_take_along_axis(&r, a->a, ix->a, (int)axis,
                                   pool_stream(a->pool))) != 0) {
        mlx_array_free(r);
        return NULL;
    }
    return mlx_tensor_new_at(r, a->pool);
}

/* Gather rows by index along an axis (embedding lookup / token selection). */
void *ionic_mlx_take(void *h, void *idx_arr, int64_t axis) {
    ionic_mlx_init();
    MLX_ARG(h);
    if (!idx_arr) { fprintf(stderr, "[ionic/mlx] take: null indices\n"); return NULL; }
    IonicArray *ia = (IonicArray *)idx_arr;
    int32_t *buf = (int32_t *)malloc((size_t)(ia->len > 0 ? ia->len : 1) * sizeof(int32_t));
    if (!buf) return NULL;
    int64_t *slots = (int64_t *)ia->data;
    for (int64_t i = 0; i < ia->len; i++) buf[i] = (int32_t)slots[i];
    int ish[1] = { (int)ia->len };
    mlx_array idx = mlx_array_new_data(buf, ish, 1, MLX_INT32);
    free(buf);

    mlx_array r = mlx_array_new();
    int rc = mlx_ck(mlx_take_axis(&r, _a, idx, (int)axis, _s));
    mlx_array_free(idx);
    if (rc != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

/* Concatenate two tensors along an axis. mlx_concatenate() only exists as the
 * flat (axis 0) convenience form; the explicit-axis variant is a separate
 * symbol, so don't silently drop the argument. */
void *ionic_mlx_concatenate(void *ha, void *hb, int64_t axis) {
    ionic_mlx_init();
    MLX_ARG(ha);
    MlxTensor *tb = mlx_tensor_of(hb);
    if (!tb) return NULL;
    mlx_array pair[2] = { _a, tb->a };
    mlx_vector_array va = mlx_vector_array_new_data(pair, 2);
    mlx_array r = mlx_array_new();
    int rc = mlx_ck(mlx_concatenate_axis(&r, va, (int)axis, _s));
    mlx_vector_array_free(va);
    if (rc != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

/* ── NN primitives ──────────────────────────────────────────────────────────
 * These are the fused Metal kernels a transformer needs. They are building
 * blocks: no attention mask policy, no layer stack, no initialisation scheme.
 * ------------------------------------------------------------------------ */

/* Scaled dot-product attention. `causal` selects MLX's "causal" mask mode,
 * which is the only mask policy exposed — anything finer-grained should be
 * built from the tensor ops above. */
void *ionic_mlx_sdpa(void *q, void *k, void *v, int64_t scale_b, int64_t causal) {
    ionic_mlx_init();
    MlxTensor *tq = mlx_tensor_of(q);
    MlxTensor *tk = mlx_tensor_of(k);
    MlxTensor *tv = mlx_tensor_of(v);
    if (!tq || !tk || !tv) return NULL;
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_fast_scaled_dot_product_attention(
            &r, tq->a, tk->a, tv->a, (float)i642d(scale_b),
            causal ? "causal" : "", mlx_array_empty, mlx_array_empty,
            pool_stream(tq->pool))) != 0) return NULL;
    return mlx_tensor_new_at(r, tq->pool);
}

/* RMSNorm. `weight` may be NULL for the weightless form. */
void *ionic_mlx_rms_norm(void *h, void *weight, int64_t eps_b) {
    ionic_mlx_init();
    MLX_ARG(h);
    mlx_array w = mlx_array_empty;
    MlxTensor *tw = NULL;
    if (weight) {
        tw = mlx_tensor_of(weight);
        if (!tw) return NULL;
        w = tw->a;
    }
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_fast_rms_norm(&r, _a, w, (float)i642d(eps_b), _s)) != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

/* LayerNorm. weight and bias may both be NULL. */
void *ionic_mlx_layer_norm(void *h, void *weight, void *bias, int64_t eps_b) {
    ionic_mlx_init();
    MLX_ARG(h);
    mlx_array w = mlx_array_empty, b = mlx_array_empty;
    if (weight) { MlxTensor *t = mlx_tensor_of(weight); if (!t) return NULL; w = t->a; }
    if (bias)   { MlxTensor *t = mlx_tensor_of(bias);   if (!t) return NULL; b = t->a; }
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_fast_layer_norm(&r, _a, w, b, (float)i642d(eps_b), _s)) != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

/* Rotary position embedding. `dims` is the number of dimensions to rotate;
 * `traditional` picks the GPT-NeoX vs. original sign convention. */
void *ionic_mlx_rope(void *h, int64_t dims, int64_t base_b, int64_t traditional, int64_t offset) {
    ionic_mlx_init();
    MLX_ARG(h);
    mlx_optional_float opt;
    opt.value = (float)i642d(base_b);
    opt.has_value = true;
    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_fast_rope(&r, _a, (int)dims, traditional != 0, opt, 1.0f,
                             (int)offset, mlx_array_empty, _s)) != 0) return NULL;
    return mlx_tensor_new_at(r, _pool);
}

/* ── Autodiff seam (documented, not yet wired) ──────────────────────────────
 * MLX computes gradients through C closures:
 *
 *     mlx_closure loss = mlx_closure_new_func(loss_fn);
 *     mlx_value_and_grad(&vg, loss, argnums, n);
 *
 * `loss_fn` is a C function pointer called by MLX. Ionic has no function
 * values, so exposing mlx_value_and_grad directly requires teaching codegen to
 * take the address of a user function (it already emits one defined symbol per
 * `fn`, so this is mechanical: ADRP+ADD over the existing symbol).
 *
 * That bridge is intentionally NOT built here: it changes the language surface
 * (a new "function reference" value) and deserves its own design pass. Until
 * then gradient support is absent by design, not by accident — the primitives
 * above are exactly the set a hand-written forward/backward would use.
 * ------------------------------------------------------------------------- */

/* ── Diagnostics & memory ─────────────────────────────────────────────────── */

/* Last MLX error message (empty when the last op succeeded). */
const char *ionic_mlx_last_error(void) { return g_mlx_err; }

int64_t ionic_mlx_clear_error(void) { g_mlx_err[0] = '\0'; return 0; }

/* 1 when the backend is compiled in, 0 otherwise. Lets a program branch
 * instead of hard-failing on a platform without MLX. */
int64_t ionic_mlx_available(void) {
    return 1;
}

/* 1 when a Metal device is actually present (e.g. 0 under Rosetta / CI). */
int64_t ionic_mlx_metal_available(void) {
    ionic_mlx_init();
    bool avail = false;
    if (mlx_ck(mlx_metal_is_available(&avail)) != 0) return 0;
    return avail ? 1 : 0;
}

/* Bytes of live array memory, and the high-water mark since process start. */
int64_t ionic_mlx_active_memory(void) {
    ionic_mlx_init();
    size_t v = 0;
    if (mlx_ck(mlx_get_active_memory(&v)) != 0) return -1;
    return (int64_t)v;
}

int64_t ionic_mlx_peak_memory(void) {
    ionic_mlx_init();
    size_t v = 0;
    if (mlx_ck(mlx_get_peak_memory(&v)) != 0) return -1;
    return (int64_t)v;
}

int64_t ionic_mlx_reset_peak_memory(void) {
    ionic_mlx_init();
    return mlx_ck(mlx_reset_peak_memory());
}

/* Release cached buffers back to the OS. Useful in a loop so the allocator's
 * cache does not grow without bound (this repo gates on RSS). */
int64_t ionic_mlx_clear_cache(void) {
    ionic_mlx_init();
    return mlx_ck(mlx_clear_cache());
}

/* Cap how much memory MLX may allocate. 0 means "no limit". */
int64_t ionic_mlx_set_memory_limit(int64_t bytes) {
    ionic_mlx_init();
    size_t prev = 0;
    return mlx_ck(mlx_set_memory_limit(&prev, (size_t)bytes));
}

/* ── Safetensors I/O ────────────────────────────────────────────────────────
 * Load a .safetensors file and expose (a) the number of tensors and (b) the
 * Nth tensor by index, so Ionic can walk the whole dict without a hash map
 * crossing the FFI boundary. A named lookup is also provided for the common
 * "fetch this one weight" case.
 *
 * Handles own the underlying map; mlx_weights_free releases everything.
 * ------------------------------------------------------------------------ */

typedef struct {
    uint32_t                 magic;
    mlx_map_string_to_array  params;
    mlx_map_string_to_string meta;
} MlxWeights;

#define IONIC_MLX_WEIGHTS_MAGIC 0x4D4C5857  /* "MLXW" */

static MlxWeights *mlx_weights_of(void *h) {
    if (!h) { fprintf(stderr, "[ionic/mlx] null weights handle\n"); return NULL; }
    MlxWeights *w = (MlxWeights *)h;
    if (w->magic != IONIC_MLX_WEIGHTS_MAGIC) {
        fprintf(stderr, "[ionic/mlx] bad weights handle\n");
        return NULL;
    }
    return w;
}

void *ionic_mlx_load_safetensors(const char *path) {
    ionic_mlx_init();
    MlxWeights *w = (MlxWeights *)calloc(1, sizeof(MlxWeights));
    w->magic  = IONIC_MLX_WEIGHTS_MAGIC;
    w->params = mlx_map_string_to_array_new();
    w->meta   = mlx_map_string_to_string_new();

    if (mlx_ck(mlx_load_safetensors(&w->params, &w->meta, path, g_mlx_cpu_stream)) != 0) {
        mlx_map_string_to_array_free(w->params);
        mlx_map_string_to_string_free(w->meta);
        free(w);
        return NULL;
    }
    fprintf(stderr, "[ionic/mlx] loaded safetensors: %s\n", path);
    return w;
}

/* Number of tensors in the file. mlx-c exposes no map size, so we count by
 * walking the iterator (cheap: it only visits keys, does not materialise
 * data). */
static int64_t mlx_weights_count_impl(MlxWeights *w) {
    mlx_map_string_to_array_iterator it =
        mlx_map_string_to_array_iterator_new(w->params);
    const char *key = NULL;
    mlx_array   val = mlx_array_new();
    int64_t     n   = 0;
    while (mlx_map_string_to_array_iterator_next(&key, &val, it) == 0) {
        mlx_array_free(val);
        val = mlx_array_new();
        n++;
    }
    mlx_array_free(val);
    mlx_map_string_to_array_iterator_free(it);
    return n;
}

int64_t ionic_mlx_weights_count(void *h) {
    MlxWeights *w = mlx_weights_of(h);
    if (!w) return -1;
    return mlx_weights_count_impl(w);
}

/* Tensor at index i, or NULL. Iteration order is MLX's map order. */
void *ionic_mlx_weights_at(void *h, int64_t i) {
    MlxWeights *w = mlx_weights_of(h);
    if (!w) return NULL;

    mlx_map_string_to_array_iterator it = mlx_map_string_to_array_iterator_new(w->params);
    const char *key = NULL;
    mlx_array   val = mlx_array_new();
    void       *result = NULL;
    int64_t     idx = 0;

    while (mlx_map_string_to_array_iterator_next(&key, &val, it) == 0) {
        if (idx == i) {
            /* val owns a reference from the iterator; wrap it in a tensor.
             * The tensor takes the reference over, so it stays valid after
             * the iterator is freed. */
            result = mlx_tensor_new(val);
            val = mlx_array_new();   /* don't free the one we handed off */
            break;
        }
        mlx_array_free(val);
        val = mlx_array_new();
        idx++;
    }

    mlx_array_free(val);
    mlx_map_string_to_array_iterator_free(it);
    if (!result) {
        fprintf(stderr, "[ionic/mlx] weights_at: index %lld out of range (%lld tensors)\n",
                (long long)i, (long long)mlx_weights_count_impl(w));
    }
    return result;
}

/* Key at index i, or "" — pair with weights_at to walk the dict.
 *
 * Returns a fresh copy, not `keybuf`. A static buffer would be clobbered by
 * the next call, so `a = key_at(w, 0); b = key_at(w, 1)` left `a` reading as
 * `b` — and the caller owns a TY_STR, so there is nothing else it could hold.
 * See docs/memory-model.md §11.2. */
char *ionic_mlx_weights_key_at(void *h, int64_t i) {
    MlxWeights *w = mlx_weights_of(h);
    if (!w) return rt_empty_str();

    static char keybuf[512];
    keybuf[0] = '\0';
    mlx_map_string_to_array_iterator it = mlx_map_string_to_array_iterator_new(w->params);
    const char *key = NULL;
    mlx_array   val = mlx_array_new();
    int64_t     idx = 0;

    while (mlx_map_string_to_array_iterator_next(&key, &val, it) == 0) {
        if (idx == i) {
            snprintf(keybuf, sizeof(keybuf), "%s", key ? key : "");
            break;
        }
        mlx_array_free(val);
        val = mlx_array_new();
        idx++;
    }

    mlx_array_free(val);
    mlx_map_string_to_array_iterator_free(it);
    return rt_dup_str(keybuf);
}

/* Look up one tensor by name, or NULL when absent. */
void *ionic_mlx_weights_get(void *h, const char *name) {
    MlxWeights *w = mlx_weights_of(h);
    if (!w) return NULL;
    mlx_array v = mlx_array_new();
    if (mlx_ck(mlx_map_string_to_array_get(&v, w->params, name)) != 0) return NULL;
    return mlx_tensor_new(v);
}

void ionic_mlx_weights_free(void *h) {
    MlxWeights *w = mlx_weights_of(h);
    if (!w) return;
    mlx_map_string_to_array_free(w->params);
    mlx_map_string_to_string_free(w->meta);
    w->magic = 0;
    free(w);
}

/* Save a single tensor as .safetensors under one key. */
int64_t ionic_mlx_save_safetensors(void *h, const char *path, const char *key) {
    ionic_mlx_init();
    MlxTensor *t = mlx_tensor_of(h);
    if (!t) return -1;
    mlx_map_string_to_array  params = mlx_map_string_to_array_new();
    mlx_map_string_to_string meta   = mlx_map_string_to_string_new();
    mlx_map_string_to_array_insert(params, key ? key : "tensor", t->a);
    int rc = mlx_ck(mlx_save_safetensors(path, params, meta));
    mlx_map_string_to_array_free(params);
    mlx_map_string_to_string_free(meta);
    return rc;
}


/* ── Fused quantised GEMV: custom Metal kernels from Ionic ───────────────────
 *
 * This is the layer above the op-by-op tensor surface. Where `mlx_matmul` asks
 * MLX to pick a kernel, these entry points hand MLX *source text* for a kernel
 * this program owns, and let it compile and dispatch that. It is the same
 * mechanism MLX's own fast primitives use internally.
 *
 * The shape of the API, and why:
 *
 *  - `mlx_kernel_new` takes a Metal *body*. mlx-c synthesises the signature
 *    from the input/output name lists, so buffer(0..N-1) are the inputs in
 *    declaration order and buffer(N) is the output. Writing a full
 *    `[[kernel]] void f(...)` signature fails with "function definition is not
 *    allowed here" — the body is spliced inside a definition MLX writes.
 *
 *  - Arguments cross as an `[int64]` array of tensor handles rather than a
 *    `[tensor]`, because a kernel takes a *list* of tensors whose count varies
 *    per kernel, and an Ionic array is the only variadic-shaped value the
 *    language has.
 *
 *  - The compile happens once, at `mlx_kernel_new`, and the resulting
 *    pipeline state is cached by MLX keyed on (name, source, header). Repeated
 *    `mlx_kernel_apply` calls do not re-compile.
 * ------------------------------------------------------------------------- */

/* Handles are plain int64 in Ionic so they can live in an array. Magic keeps
 * a tensor handle from being passed here by mistake (and vice versa). */
#define IONIC_MLX_KERNEL_MAGIC 0x4D4C584B  /* "MLXK" */

/* Most inputs a kernel may take. The apply path gathers handles into a fixed
 * array, so this is also the bound on that array. */
#define IONIC_MLX_MAX_INPUTS 64

typedef struct {
    uint32_t magic;
    mlx_fast_metal_kernel k;
    int      n_in;
    int      n_out;
    /* Output specs, one per output. A kernel cannot allocate its own result:
     * MLX needs the shape and dtype up front to size the buffer. */
    int      out_shape[IONIC_MLX_MAX_DIMS];
    int      out_ndim;
    mlx_dtype out_dtype;
    char     name[64];

    /* ── Reused per-call descriptors ──────────────────────────────────────
     *
     * Building the config and the input vector fresh on every dispatch cost
     * more than the dispatch itself at these sizes: a 2048x512 f16 GEMV moves
     * 2 MB, which a GB/s-class loop drains in ~10 us, while six small
     * allocations plus two frees ran to ~200 us. The measured per-iteration
     * time was 0.23 ms against a ~0.01 ms transfer floor.
     *
     * Both are safe to reuse because `mlx_fast_metal_kernel_apply` takes the
     * inputs and the config as `const`: it reads them and neither is consumed.
     * The output vector is still built per call, because each call produces a
     * distinct array.
     *
     * The input handles are compared before the vector is reused, and the
     * comparison is on `MlxTensor.id`, not on the pointer. A pointer is an
     * *allocation*, and the allocator recycles: free two inputs and allocate a
     * structurally different pair and `calloc` will usually hand back the same
     * addresses, which a pointer comparison reads as "unchanged" and then
     * dispatches over the cached — now dangling — `mlx_array`s. The id is
     * assigned once at construction and never reused, so it answers the
     * question actually being asked. A caller that dispatches over different
     * tensors gets a rebuilt vector; one that dispatches over the same tensors
     * — the benchmark loop, and any real decode step reusing its weights —
     * pays nothing.
     */
    mlx_fast_metal_kernel_config cfg;
    int      cfg_grid;
    int      cfg_tg;
    int      cfg_valid;

    mlx_vector_array va;
    uint64_t va_ids[IONIC_MLX_MAX_INPUTS];
    int      va_valid;
} MlxKernel;

static MlxKernel *mlx_kernel_of(void *h) {
    if (!h) return NULL;
    MlxKernel *k = (MlxKernel *)h;
    if (k->magic != IONIC_MLX_KERNEL_MAGIC) {
        fprintf(stderr, "[ionic/mlx] bad kernel handle\n");
        return NULL;
    }
    return k;
}

/* Build a kernel from MSL body + header. `in_names` and `out_names` are
 * newline-separated lists: "x\nU\nV". Newline rather than comma so a name can
 * never be ambiguous with a separator.
 *
 * Returns an opaque handle, or 0 on failure (compile error, bad names). */
int64_t ionic_mlx_kernel_new(const char *name, const char *in_names,
                             const char *out_names, const char *body,
                             const char *header) {
    ionic_mlx_init();
    if (!name || !in_names || !out_names || !body) return 0;

    /* Split on '\n'. mlx-c wants a vector_string of names. */
    mlx_vector_string vin  = mlx_vector_string_new();
    mlx_vector_string vout = mlx_vector_string_new();
    char buf[256];
    size_t bi = 0;
    int    n_in = 0, n_out = 0;
    const char *p = in_names;
    for (;;) {
        if (*p == '\n' || *p == '\0') {
            if (bi > 0) { buf[bi] = '\0'; mlx_vector_string_append_value(vin, buf); n_in++; bi = 0; }
            if (*p == '\0') break;
        } else if (bi < sizeof(buf) - 1) {
            buf[bi++] = *p;
        }
        p++;
    }
    bi = 0;
    p = out_names;
    for (;;) {
        if (*p == '\n' || *p == '\0') {
            if (bi > 0) { buf[bi] = '\0'; mlx_vector_string_append_value(vout, buf); n_out++; bi = 0; }
            if (*p == '\0') break;
        } else if (bi < sizeof(buf) - 1) {
            buf[bi++] = *p;
        }
        p++;
    }
    if (n_in == 0 || n_out == 0) {
        fprintf(stderr, "[ionic/mlx] kernel_new: need at least one input and one output\n");
        mlx_vector_string_free(vin);
        mlx_vector_string_free(vout);
        return 0;
    }

    MlxKernel *k = (MlxKernel *)calloc(1, sizeof(MlxKernel));
    if (!k) { mlx_vector_string_free(vin); mlx_vector_string_free(vout); return 0; }
    k->magic = IONIC_MLX_KERNEL_MAGIC;
    k->n_in  = n_in;
    k->n_out = n_out;
    snprintf(k->name, sizeof(k->name), "%s", name);

    /* ensure_row_contiguous=true: the kernel indexes flat, so MLX must
     * materialise an actually-contiguous buffer before handing it over.
     * atomic_outputs=false: every lane writes a distinct element in the shapes
     * this API targets, so no atomics are needed. */
    k->k = mlx_fast_metal_kernel_new(name, vin, vout, body,
                                     header ? header : "",
                                     /*ensure_row_contiguous*/ true,
                                     /*atomic_outputs*/ false);
    mlx_vector_string_free(vin);
    mlx_vector_string_free(vout);

    if (!k->k.ctx) {
        fprintf(stderr, "[ionic/mlx] kernel '%s' failed to build (see MLX error above)\n", name);
        free(k);
        return 0;
    }
    return (int64_t)(intptr_t)k;
}

/* Declare the output the kernel will produce. Call once per apply-config.
 * `shape` is an [int64] Ionic array; `dtype` uses the same small-integer ABI as
 * the rest of the MLX surface (0=f32, 1=f16, 2=bf16, ...). */
int64_t ionic_mlx_kernel_set_output(void *h, void *shape_arr, int64_t dtype) {
    MlxKernel *k = mlx_kernel_of(h);
    if (!k) return -1;
    IonicArray *sh = (IonicArray *)shape_arr;
    if (!sh || sh->len < 1 || sh->len > IONIC_MLX_MAX_DIMS) {
        fprintf(stderr, "[ionic/mlx] kernel_set_output: bad shape\n");
        return -1;
    }
    k->out_ndim = (int)sh->len;
    for (int64_t i = 0; i < sh->len; i++)
        k->out_shape[i] = (int)((int64_t *)sh->data)[i];
    k->out_dtype = ionic_dtype_to_mlx(dtype);
    return 0;
}

/* Dispatch. `tensors` is an [int64] array of tensor handles, one per input name
 * in the order the kernel declared them. Returns a tensor handle (in the GPU
 * pool) or NULL.
 *
 * `grid` is the number of threads to launch; `tg` the threadgroup size. For a
 * GEMV-shaped kernel these are usually grid = number of output rows and
 * tg = the SIMD width times however many rows a threadgroup owns.
 *
 * The dispatch is LAZY: this only queues the node onto `g_mlx_gpu_stream`. It
 * does not evaluate, so a caller that wants throughput should apply N times and
 * then evaluate the N results in one call (`mlx_eval_many`). Evaluating here
 * would force a device sync per apply and throw away MLX's ability to overlap
 * the N dispatches — the per-apply cost was ~0.23 ms against a ~0.01 ms
 * transfer floor, and most of that was the sync, not the work.
 *
 * The input vector and the apply config are cached on the handle (see the
 * MlxKernel comment); only a dispatch over *different* tensors or a different
 * grid rebuilds them. */
void *ionic_mlx_kernel_apply(void *h, void *tensors, int64_t grid, int64_t tg) {
    ionic_mlx_init();
    MlxKernel *k = mlx_kernel_of(h);
    if (!k) return NULL;
    IonicArray *ta = (IonicArray *)tensors;
    if (!ta || ta->len != k->n_in) {
        fprintf(stderr, "[ionic/mlx] kernel_apply: expected %d inputs, got %lld\n",
                k->n_in, (long long)(ta ? ta->len : 0));
        return NULL;
    }
    if (k->out_ndim < 1) {
        fprintf(stderr, "[ionic/mlx] kernel_apply: call mlx_kernel_set_output first\n");
        return NULL;
    }
    if (grid < 1 || tg < 1) {
        fprintf(stderr, "[ionic/mlx] kernel_apply: bad grid (%lld) or threadgroup (%lld)\n",
                (long long)grid, (long long)tg);
        return NULL;
    }
    if (k->n_in > IONIC_MLX_MAX_INPUTS) {
        fprintf(stderr, "[ionic/mlx] kernel_apply: too many inputs\n");
        return NULL;
    }

    /* Reuse the input vector when the tensors are the same ones. `id` is the
     * identity, not the handle address — see the MlxTensor comment and the
     * MlxKernel one. Validating each handle as we compare also means a stale
     * vector can never be dispatched over: a freed handle fails mlx_tensor_of
     * here rather than silently reusing an array that has gone away. */
    int same = k->va_valid;
    MlxTensor *tin[IONIC_MLX_MAX_INPUTS];
    for (int i = 0; i < k->n_in; i++) {
        int64_t hv = ((int64_t *)ta->data)[i];
        MlxTensor *t = mlx_tensor_of((void *)(intptr_t)hv);
        if (!t) return NULL;
        tin[i] = t;
        if (same && k->va_ids[i] != t->id) same = 0;
    }
    if (!same) {
        if (k->va_valid) { mlx_vector_array_free(k->va); k->va_valid = 0; }
        mlx_array in[IONIC_MLX_MAX_INPUTS];
        for (int i = 0; i < k->n_in; i++) {
            in[i]        = tin[i]->a;
            k->va_ids[i] = tin[i]->id;
        }
        k->va       = mlx_vector_array_new_data(in, (size_t)k->n_in);
        k->va_valid = 1;
    }

    /* Reuse the config unless the shape of the launch changed. */
    if (!k->cfg_valid || k->cfg_grid != (int)grid || k->cfg_tg != (int)tg) {
        if (k->cfg_valid) {
            mlx_fast_metal_kernel_config_free(k->cfg);
            k->cfg_valid = 0;
        }
        k->cfg = mlx_fast_metal_kernel_config_new();
        int crc = mlx_ck(mlx_fast_metal_kernel_config_add_output_arg(
                    k->cfg, k->out_shape, (size_t)k->out_ndim, k->out_dtype));
        if (crc == 0) crc = mlx_ck(mlx_fast_metal_kernel_config_set_grid(
                    k->cfg, (int)grid, 1, 1));
        if (crc == 0) crc = mlx_ck(mlx_fast_metal_kernel_config_set_thread_group(
                    k->cfg, (int)tg, 1, 1));
        if (crc != 0) {
            mlx_fast_metal_kernel_config_free(k->cfg);
            k->cfg_valid = 0;
            return NULL;
        }
        k->cfg_grid  = (int)grid;
        k->cfg_tg    = (int)tg;
        k->cfg_valid = 1;
    }

    mlx_vector_array outs = mlx_vector_array_new();
    int rc = mlx_ck(mlx_fast_metal_kernel_apply(
                &outs, k->k, k->va, k->cfg, g_mlx_gpu_stream));
    if (rc != 0) { mlx_vector_array_free(outs); return NULL; }

    if (mlx_vector_array_size(outs) != (size_t)k->n_out) {
        fprintf(stderr, "[ionic/mlx] kernel_apply: expected %d outputs, got %zu\n",
                k->n_out, mlx_vector_array_size(outs));
        mlx_vector_array_free(outs);
        return NULL;
    }
    mlx_array out = mlx_array_new();
    rc = mlx_ck(mlx_vector_array_get(&out, outs, 0));
    mlx_vector_array_free(outs);
    if (rc != 0) return NULL;
    /* SRAM, matching the `tensor@cpu` this is declared as on the Ionic side.
     * The kernel still *runs* on the GPU; the pool says where the result's
     * bytes are accounted. Declaring one pool while charging another would make
     * mlx_pool_bytes() disagree with the checker's own bookkeeping. Use
     * .toGpu() when the result is to be consumed inside a `gpu { }` block. */
    return mlx_tensor_new_at(out, IONIC_POOL_CPU);
}

void ionic_mlx_kernel_free(void *h) {
    MlxKernel *k = mlx_kernel_of(h);
    if (!k) return;
    if (k->va_valid)  mlx_vector_array_free(k->va);
    if (k->cfg_valid) mlx_fast_metal_kernel_config_free(k->cfg);
    mlx_fast_metal_kernel_free(k->k);
    k->magic = 0;
    free(k);
}

/* Evaluate a whole `[tensor]` batch with ONE device synchronisation.
 *
 * `mlx_kernel_apply` queues a node and returns; N applies followed by this is
 * the throughput path, and it is the reason `apply` is lazy. `mlx_array_eval`
 * per element would serialise N device round trips — measured 0.23 ms per
 * iteration against a ~0.01 ms transfer floor at DIN=512, so the sync dwarfed
 * the arithmetic. `mlx_eval(vector)` hands MLX the whole set, and it is free to
 * schedule them across the GPU as it sees fit before waiting once.
 *
 * The batch size is bounded by what one stack array can hold; callers driving
 * a longer loop chunk it themselves (the fused GEMV example does exactly that).
 *
 * Returns 0 on success, -1 on any failure. Every element is evicted from the
 * lazy graph by the time this returns, so the results are safe to read. */
#define IONIC_MLX_MAX_EVAL_BATCH 256

int64_t ionic_mlx_eval_many(void *tensors) {
    ionic_mlx_init();
    IonicArray *ta = (IonicArray *)tensors;
    if (!ta || ta->len < 1) {
        fprintf(stderr, "[ionic/mlx] eval_many: empty batch\n");
        return -1;
    }
    if (ta->len > IONIC_MLX_MAX_EVAL_BATCH) {
        fprintf(stderr, "[ionic/mlx] eval_many: batch of %lld exceeds the %d limit\n",
                (long long)ta->len, IONIC_MLX_MAX_EVAL_BATCH);
        return -1;
    }

    mlx_array arr[IONIC_MLX_MAX_EVAL_BATCH];
    for (int64_t i = 0; i < ta->len; i++) {
        int64_t hv = ((int64_t *)ta->data)[i];
        MlxTensor *t = mlx_tensor_of((void *)(intptr_t)hv);
        if (!t) return -1;
        arr[i] = t->a;
    }

    /* mlx_vector_array_new_data copies the descriptor list, not the arrays:
     * each mlx_array in the vector is the same refcounted handle. So freeing
     * `va` afterwards releases only the vector, never a live tensor. */
    mlx_vector_array va = mlx_vector_array_new_data(arr, (size_t)ta->len);
    int rc = mlx_ck(mlx_eval(va));
    mlx_vector_array_free(va);
    return rc;
}

/* ── 2-bit affine quantisation: pack / unpack, host side ─────────────────────
 *
 * Layout is the one the fused kernel indexes, so packing and reading agree by
 * construction:
 *
 *   codes:  shape [DIN/16, DOUT], codes[w][row], one uint32 per (word, row)
 *           16 consecutive 2-bit codes live in one uint32, code k at bits 2k.
 *           `row` is the outer index in the array's *second* dimension, so a
 *           32-lane threadgroup walking `row` reads 128 contiguous bytes.
 *   scales: shape [DIN/32, DOUT], scales[g][row]      (one per 32 weights)
 *   zeros:  shape [DIN/32, DOUT], zeros[g][row]
 *
 * Both transposed forms put `row` last, which is what makes the loads
 * coalesced. Writing them row-major is the natural thing to do and is silently
 * 2.2x slower — verified by measurement, not assumed.
 *
 * All values cross as [float64] / [int64]; f16 conversion happens here.
 * ------------------------------------------------------------------------- */

/* Quantise a row-major [float64] weight matrix (DOUT rows x DIN cols) into
 * packed 2-bit codes + per-group affine params.
 *
 * Returns a 3-element [int64] array: {codes_handle, scales_handle, zeros_handle}
 * where the first is a uint32 tensor and the last two are f16 tensors, all in
 * SRAM. The caller owns all three.
 *
 * `group` must be a multiple of 16 and divide DIN. 32 is the usual choice
 * (one SIMD-group worth of weights shares a scale). */
void *ionic_mlx_quantize_2bit(void *w_arr, int64_t dout, int64_t din, int64_t group) {
    ionic_mlx_init();
    IonicArray *wa = (IonicArray *)w_arr;
    if (!wa || dout < 1 || din < 1) {
        fprintf(stderr, "[ionic/mlx] quantize_2bit: bad args\n");
        return NULL;
    }
    if ((int64_t)wa->len != dout * din) {
        fprintf(stderr, "[ionic/mlx] quantize_2bit: expected %lld values, got %lld\n",
                (long long)(dout * din), (long long)wa->len);
        return NULL;
    }
    if (group < 16 || (group % 16) != 0 || (din % group) != 0) {
        fprintf(stderr, "[ionic/mlx] quantize_2bit: group must be a multiple of 16 "
                        "that divides din (got %lld, din %lld)\n",
                (long long)group, (long long)din);
        return NULL;
    }

    int64_t nw = din / 16;        /* words per row        */
    int64_t ng = din / group;     /* scale groups per row */
    int64_t nvals = nw * dout;
    int64_t ngv   = ng * dout;

    uint32_t *codes  = (uint32_t *)calloc((size_t)nvals, 4);
    _Float16 *scales = (_Float16 *)calloc((size_t)ngv, 2);
    _Float16 *zeros  = (_Float16 *)calloc((size_t)ngv, 2);
    if (!codes || !scales || !zeros) { free(codes); free(scales); free(zeros); return NULL; }

    const int64_t *src = (const int64_t *)wa->data;
    for (int64_t row = 0; row < dout; row++) {
        for (int64_t g = 0; g < ng; g++) {
            double mn = 1e30, mx = -1e30;
            for (int64_t k = 0; k < group; k++) {
                double v; memcpy(&v, &src[row * din + g * group + k], 8);
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            /* 2 bits give levels 0..3, so step = range/3. A flat group would
             * divide by zero; guard and store the group verbatim. */
            double step = (mx - mn) / 3.0;
            if (!(step > 1e-30)) { step = 1e-30; }
            scales[g * dout + row] = (_Float16)step;
            zeros [g * dout + row] = (_Float16)mn;
            for (int64_t k = 0; k < group; k++) {
                double v; memcpy(&v, &src[row * din + g * group + k], 8);
                double q = (v - mn) / step;
                long qi = lround(q);
                if (qi < 0) qi = 0;
                if (qi > 3) qi = 3;
                int64_t d = g * group + k;
                codes[(d / 16) * dout + row] |= ((uint32_t)qi) << ((d % 16) * 2);
            }
        }
    }

    int cs[2]  = {(int)nw, (int)dout};
    int ss[2]  = {(int)ng, (int)dout};
    mlx_array ac = mlx_array_new_data(codes,  cs, 2, MLX_UINT32);
    mlx_array as = mlx_array_new_data(scales, ss, 2, MLX_FLOAT16);
    mlx_array az = mlx_array_new_data(zeros,  ss, 2, MLX_FLOAT16);
    free(codes); free(scales); free(zeros);

    void *hc = mlx_tensor_new(ac);
    void *hs = mlx_tensor_new(as);
    void *hz = mlx_tensor_new(az);
    if (!hc || !hs || !hz) return NULL;

    IonicArray *out = ionic_array_alloc(3);
    ionic_array_push_i64(out, (int64_t)(intptr_t)hc);
    ionic_array_push_i64(out, (int64_t)(intptr_t)hs);
    ionic_array_push_i64(out, (int64_t)(intptr_t)hz);
    return out;
}

/* Reconstruct a row-major [float64] matrix from packed codes + params. This is
 * the reference path: it is what the fused kernel's output is checked against,
 * and it is also how you get a dense matrix back for a dense fallback. */
void *ionic_mlx_dequantize_2bit(void *codes, void *scales, void *zeros,
                               int64_t dout, int64_t din, int64_t group) {
    MlxTensor *tc = mlx_tensor_of(codes);
    MlxTensor *ts = mlx_tensor_of(scales);
    MlxTensor *tz = mlx_tensor_of(zeros);
    if (!tc || !ts || !tz) return NULL;
    if (mlx_ck(mlx_array_eval(tc->a)) != 0) return NULL;
    if (mlx_ck(mlx_array_eval(ts->a)) != 0) return NULL;
    if (mlx_ck(mlx_array_eval(tz->a)) != 0) return NULL;

    const uint32_t *pc = mlx_array_data_uint32(tc->a);
    const _Float16 *ps = (const _Float16 *)mlx_array_data_float16(ts->a);
    const _Float16 *pz = (const _Float16 *)mlx_array_data_float16(tz->a);
    if (!pc || !ps || !pz) return NULL;

    int64_t nw = din / 16, ng = din / group;
    IonicArray *out = ionic_array_alloc(dout * din);
    for (int64_t row = 0; row < dout; row++) {
        for (int64_t d = 0; d < din; d++) {
            uint32_t w   = pc[(d / 16) * dout + row];
            uint32_t q   = (w >> ((d % 16) * 2)) & 0x3u;
            double  s    = (double)ps[(d / group) * dout + row];
            double  z    = (double)pz[(d / group) * dout + row];
            double  v    = (double)q * s + z;
            ionic_array_push_i64(out, d2i64(v));
        }
    }
    (void)nw; (void)ng;
    return out;
}

/* ── 3-bit affine quantisation ───────────────────────────────────────────────
 *
 * Why 3 bits and not 2. A 2-bit code has four levels, so a group's residual is
 * forced onto {0, 1/3, 2/3, 1} of its range: the rounding error per weight is
 * up to 1/6 of the group spread, and it is systematic rather than random, so it
 * survives the low-rank correction as a bias. Eight levels cut the worst-case
 * step to 1/14 of the spread, and the error that remains is small enough that
 * the rank-32 correction absorbs what a rank-8 correction could not.
 *
 * Bit layout. 3 bits do not tile a 32-bit word, so the packing is a genuine bit
 * stream rather than the shift-and-mask of the 2-bit form:
 *
 *   codes: shape [NROWS, WORDS_PER_ROW + 1] uint32
 *
 *          The `+1` is a pad word. A 3-bit code can straddle a word boundary
 *          (code 10 starts at bit 30 of word 0 and runs into word 1), so the
 *          unpacker always reads two consecutive words as one 64-bit window and
 *          shifts out 3 bits at a time. Without the pad the last code of every
 *          row would read past the row's end. Padding by a word per row rather
 *          than by a word per tensor keeps the row stride a function of DIN
 *          alone, which is what lets a lane compute its own row address.
 *
 *          Indexing is `codes[row * (WPR+1) + word]` — row-major, not the
 *          transposed form the 2-bit kernel uses. That is deliberate. A 3-bit
 *          stream has no natural alignment with a lane index, so the coalesced
 *          read a transposed layout buys is only available when whole 32-lane
 *          groups read consecutive rows of *different* words; with RK=32 the
 *          correction dominates instruction cost anyway. Measured below.
 *
 *   scales/zeros: shape [DIN/GROUP, DOUT], one affine pair per GROUP weights,
 *          transposed so a threadgroup walking rows reads contiguous f16.
 *
 * GROUP must be a multiple of 32: 32 weights are 96 bits, exactly three words,
 * so only then does one group end on a word boundary. 16 would leave a group
 * mid-word and make the per-group scale lookup a branch per weight.
 *
 * The values crossing are identical in kind to the 2-bit path: a row-major
 * [float64] weight array in, tensors out, all SRAM.
 */

/* How many 32-bit words one row of 3-bit codes occupies, including the pad.
 * Kept as a function so the packer, the unpacker and the header generator in
 * the example cannot drift from each other. */
static int64_t q3_words_per_row(int64_t din) { return din * 3 / 32 + 1; }

/* Pack a row-major [float64] matrix into 3-bit codes + per-group affine params.
 *
 * Returns {codes, scales, zeros} like the 2-bit form. `group` must be a
 * multiple of 32 and divide din.
 */
void *ionic_mlx_quantize_3bit(void *w_arr, int64_t dout, int64_t din, int64_t group) {
    ionic_mlx_init();
    IonicArray *wa = (IonicArray *)w_arr;
    if (!wa || dout < 1 || din < 1) {
        fprintf(stderr, "[ionic/mlx] quantize_3bit: bad args\n");
        return NULL;
    }
    if ((int64_t)wa->len != dout * din) {
        fprintf(stderr, "[ionic/mlx] quantize_3bit: expected %lld values, got %lld\n",
                (long long)(dout * din), (long long)wa->len);
        return NULL;
    }
    if (group < 32 || (group % 32) != 0 || (din % group) != 0) {
        fprintf(stderr, "[ionic/mlx] quantize_3bit: group must be a multiple of 32 "
                        "that divides din (got %lld, din %lld)\n",
                (long long)group, (long long)din);
        return NULL;
    }

    int64_t wpr = q3_words_per_row(din);   /* words per row incl. pad */
    int64_t ng  = din / group;             /* scale groups per row    */
    int64_t ngv = ng * dout;

    uint32_t *codes  = (uint32_t *)calloc((size_t)(wpr * dout), 4);
    _Float16 *scales = (_Float16 *)calloc((size_t)ngv, 2);
    _Float16 *zeros  = (_Float16 *)calloc((size_t)ngv, 2);
    if (!codes || !scales || !zeros) { free(codes); free(scales); free(zeros); return NULL; }

    const int64_t *src = (const int64_t *)wa->data;
    for (int64_t row = 0; row < dout; row++) {
        uint32_t *crow = codes + row * wpr;
        for (int64_t g = 0; g < ng; g++) {
            double mn = 1e30, mx = -1e30;
            for (int64_t k = 0; k < group; k++) {
                double v; memcpy(&v, &src[row * din + g * group + k], 8);
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            /* 3 bits give levels 0..7, so the step is range/7. */
            double step = (mx - mn) / 7.0;
            if (!(step > 1e-30)) { step = 1e-30; }
            scales[g * dout + row] = (_Float16)step;
            zeros [g * dout + row] = (_Float16)mn;

            for (int64_t k = 0; k < group; k++) {
                double v; memcpy(&v, &src[row * din + g * group + k], 8);
                double q = (v - mn) / step;
                long qi = lround(q);
                if (qi < 0) qi = 0;
                if (qi > 7) qi = 7;

                int64_t bit = (g * group + k) * 3;   /* bit offset within row */
                int64_t w   = bit >> 5;              /* word index            */
                int64_t sh  = bit & 31;              /* shift within word     */
                /* The code may straddle: write the low part, then whatever
                 * does not fit into the next word. `crow[w+1]` is safe because
                 * every row is padded by one word. */
                crow[w] |= (uint32_t)qi << sh;
                if (sh > 29) crow[w + 1] |= (uint32_t)qi >> (32 - sh);
            }
        }
    }

    int cs[2] = {(int)dout, (int)wpr};
    int ss[2] = {(int)ng,   (int)dout};
    mlx_array ac = mlx_array_new_data(codes,  cs, 2, MLX_UINT32);
    mlx_array as = mlx_array_new_data(scales, ss, 2, MLX_FLOAT16);
    mlx_array az = mlx_array_new_data(zeros,  ss, 2, MLX_FLOAT16);
    free(codes); free(scales); free(zeros);

    void *hc = mlx_tensor_new(ac);
    void *hs = mlx_tensor_new(as);
    void *hz = mlx_tensor_new(az);
    if (!hc || !hs || !hz) return NULL;

    IonicArray *out = ionic_array_alloc(3);
    ionic_array_push_i64(out, (int64_t)(intptr_t)hc);
    ionic_array_push_i64(out, (int64_t)(intptr_t)hs);
    ionic_array_push_i64(out, (int64_t)(intptr_t)hz);
    return out;
}

/* Read one 3-bit code out of a packed row. Shared by the host unpacker and by
 * the generated MSL, so the two cannot disagree about the layout. */
static uint32_t q3_code_at(const uint32_t *row, int64_t idx) {
    int64_t bit = idx * 3;
    int64_t w   = bit >> 5;
    int64_t sh  = bit & 31;
    uint64_t win = (uint64_t)row[w] | ((uint64_t)row[w + 1] << 32);
    return (uint32_t)((win >> sh) & 0x7u);
}

/* Reconstruct a row-major [float64] matrix from 3-bit codes + params. */
void *ionic_mlx_dequantize_3bit(void *codes, void *scales, void *zeros,
                               int64_t dout, int64_t din, int64_t group) {
    MlxTensor *tc = mlx_tensor_of(codes);
    MlxTensor *ts = mlx_tensor_of(scales);
    MlxTensor *tz = mlx_tensor_of(zeros);
    if (!tc || !ts || !tz) return NULL;
    if (mlx_ck(mlx_array_eval(tc->a)) != 0) return NULL;
    if (mlx_ck(mlx_array_eval(ts->a)) != 0) return NULL;
    if (mlx_ck(mlx_array_eval(tz->a)) != 0) return NULL;

    const uint32_t *pc = mlx_array_data_uint32(tc->a);
    const _Float16 *ps = (const _Float16 *)mlx_array_data_float16(ts->a);
    const _Float16 *pz = (const _Float16 *)mlx_array_data_float16(tz->a);
    if (!pc || !ps || !pz) return NULL;

    int64_t wpr = q3_words_per_row(din);
    IonicArray *out = ionic_array_alloc(dout * din);
    for (int64_t row = 0; row < dout; row++) {
        for (int64_t d = 0; d < din; d++) {
            uint32_t q = q3_code_at(pc + row * wpr, d);
            double   s = (double)ps[(d / group) * dout + row];
            double   z = (double)pz[(d / group) * dout + row];
            ionic_array_push_i64(out, d2i64((double)q * s + z));
        }
    }
    return out;
}

/* ── 3-bit quantisation in 256-weight super-blocks (Q3_K/Q4_K shape) ─────────
 *
 * Why a second entry point and not a change to `ionic_mlx_quantize_3bit`. The
 * existing one keeps an f16 (scale, zero) pair per GROUP weights — 32 bits per
 * 32 weights, i.e. 1.0 bit/weight of metadata. That is half again the size of
 * the codes themselves, so a "3-bit" tensor is really 4.06 bits/weight before
 * the low-rank side channel. Nothing about the *codes* is wrong; the metadata
 * is simply stored at a precision the codes cannot use.
 *
 * The fix is the two-level scheme every production 3- and 4-bit format uses:
 * one f16 anchor pair per SUPER-BLOCK of 256 weights, and each sub-group's
 * scale/zero stored as a 6-bit integer relative to that anchor.
 *
 *   offset  size  field
 *   ------  ----  -----
 *        0    96  payload: 256 weights x 3 bits, sub-group aligned
 *       96     2  d    f16  — super-block scale  (scale   = d    * qs_g)
 *       98     2  dmin f16  — super-block min    (zero    = dmin * qm_g)
 *      100     6  8 x 6-bit sub-scales qs[0..7]
 *      106     6  8 x 6-bit sub-mins   qm[0..7]
 *      ---   ---
 *      112 bytes per 256 weights = 3.5000 bits/weight
 *
 * 112 = 7 x 16, so every super-block is 16-byte aligned and a 32-lane SIMD
 * group reading a whole block issues seven aligned 16-byte loads. That is the
 * only reason to prefer 256 over, say, 192: the stride stays a multiple of 16.
 *
 * ## The payload has no pad word, unlike the row-major layout
 *
 * `q3_words_per_row` adds a word per ROW because the unpacker reads a 64-bit
 * window and the last code of a row could otherwise read past the end. Under
 * super-blocks that padding is unnecessary and is dropped: sub-group g starts
 * at bit 96g, and 96 is a multiple of 32, so every sub-group begins and ends on
 * a word boundary. Measured on the shipped example (DIN=512, DOUT=2048), the
 * pad word alone was 4 B x 2048 = 0.0625 bits/weight.
 *
 * ## Why two anchors and not one
 *
 * One f16 pair per sub-group is exact but costs 1.0 bit/weight. Q4_K's answer is
 * to keep TWO super-block anchors, d and dmin, because a sub-group's two
 * degrees of freedom are a step and an offset, and one shared anchor cannot
 * scale both. With them the reconstruction is
 *
 *     w ~= d * qs_g * q_k  -  dmin * qm_g          q_k in 0..7
 *
 * i.e. the step is quantised to 1/63 relative and the offset to dmin/2
 * absolute. The 6-bit fields are far below the 3-bit rounding step, which is why
 * this is a storage change and not an accuracy change. Measured against the
 * existing per-group f16 path (scripts/qsbprobe.c, which runs both packers over
 * the same weights): the super-block MSE is +0.1% (uniform), +0.2% (gaussian) and
 * +0.9% (all-positive) — i.e. within one percent, sometimes slightly better,
 * depending on the distribution.
 *
 * ## The offset needs a SIGN, and llama.cpp's Q4_K convention does not have one
 *
 * Upstream Q4_K reconstructs `w = d*qs*q - dmin*qm` with `qm` unsigned, which
 * can only express an offset at or below zero. That is fine for weights whose
 * sub-groups straddle zero — the common case — but it clips any sub-group whose
 * minimum is *positive*: measured, 20000 of 20000 sub-groups of N(5,1) weights
 * have min > 0, and every one of them would be reconstructed too low by up to
 * `dmin*63`.
 *
 * So `qm` here is SIGNED, stored biased: field = qm + 32, qm in [-32, 31].
 *
 *     step_g = d    * qs_g      qs unsigned 0..63
 *     zero_g = dmin * qm_g      qm signed  -32..31
 *
 * Both anchors are chosen as the super-block maximum of what they scale, so
 * every sub-group's field is an integer the whole block shares:
 *
 *     d    = max_g(step_g) / 63
 *     dmin = max_g(|zero_g|) / 31
 *
 * The decoder needs only `{d, dmin, qs_g, qm_g}` — all four are in the block.
 * An earlier draft of this code stored the offset as a fraction of the
 * sub-group's own min/max and did not store min/max, which made the block
 * undecodable; the fields below are the complete set, and that property is what
 * the round-trip check in scripts/qsbprobe.c exists to hold.
 *
 * Returns {blocks} — one uint8 tensor, shape [DOUT, DIN/256 * 112].
 */

#define QSB_WEIGHTS   256
#define QSB_SUBGROUP   32
#define QSB_NSUB        8
#define QSB_BLOCK     112   /* total bytes per super-block */

/* Byte offset of sub-group g's payload inside a super-block. */
static int64_t qsb_payload_off(int64_t g) { return g * (QSB_SUBGROUP * 3 / 8); }

/* Read a 6-bit field from a packed byte array. `idx` counts 6-bit units.
 *
 * The second byte is loaded ONLY when the field actually straddles a byte
 * boundary. Unconditionally reading it would run one byte past a 6-byte region:
 * field 7 occupies bits 42..47, entirely inside byte 5, so the 2-byte window
 * would touch byte 6 — harmless for the scales at offset 100 (byte 112 is still
 * inside the block) but a real overrun for the mins at offset 106, whose byte 6
 * is the byte after the super-block. `sh + 6 > 8` is exactly "straddles". */
static uint32_t qsb_get6(const uint8_t *p, int64_t idx) {
    int64_t  bit = idx * 6;
    int64_t  by  = bit >> 3;
    int64_t  sh  = bit & 7;
    uint32_t w   = (uint32_t)p[by];
    if (sh + 6 > 8) w |= (uint32_t)p[by + 1] << 8;
    return (w >> sh) & 0x3Fu;
}

/* Write a 6-bit field into a packed byte array. Same straddle guard as above,
 * and it matters in both directions: writing the high byte unconditionally put
 * an out-of-range zero after the last min field, and it put it into the byte
 * that belongs to whatever follows the 6-byte region. */
static void qsb_put6(uint8_t *p, int64_t idx, uint32_t v) {
    int64_t   bit = idx * 6;
    int64_t   by  = bit >> 3;
    int64_t   sh  = bit & 7;
    int       hi  = (sh + 6 > 8);
    uint32_t  w   = (uint32_t)p[by];
    if (hi) w |= (uint32_t)p[by + 1] << 8;
    w &= ~(0x3Fu << sh);
    w |= (v & 0x3Fu) << sh;
    p[by] = (uint8_t)(w & 0xFF);
    if (hi) p[by + 1] = (uint8_t)((w >> 8) & 0xFF);
}

/* Signed 6-bit field: store qm + bias, read back by removing it.
 *
 * A signed field is what lets the offset work whatever the sign of the weights.
 * Six bits have no spare sign, so one bit's worth of range is spent on the bias:
 * qm ranges over [-32, 31] — 64 distinct values, encoded 0..63. */
#define QSB_QM_BIAS 32

static uint32_t qsb_enc_qm(long qm) {
    long v = qm + QSB_QM_BIAS;
    if (v < 0)  v = 0;
    if (v > 63) v = 63;
    return (uint32_t)v;
}

static long qsb_dec_qm(uint32_t field) { return (long)field - QSB_QM_BIAS; }

/* Pack a row-major [float64] matrix into 112-byte super-blocks.
 *
 * `group` is not a parameter: the super-block IS the grouping, and `din` must
 * be a multiple of 256 so that every row is a whole number of super-blocks.
 * 1408 and other widths not divisible by 256 are rejected rather than padded
 * with a partial block, because a half-filled block would report a bits/weight
 * figure it does not achieve.
 */
void *ionic_mlx_quantize_3bit_super(void *w_arr, int64_t dout, int64_t din) {
    ionic_mlx_init();
    IonicArray *wa = (IonicArray *)w_arr;
    if (!wa || dout < 1 || din < 1) {
        fprintf(stderr, "[ionic/mlx] quantize_3bit_super: bad args\n");
        return NULL;
    }
    if ((int64_t)wa->len != dout * din) {
        fprintf(stderr, "[ionic/mlx] quantize_3bit_super: expected %lld values, got %lld\n",
                (long long)(dout * din), (long long)wa->len);
        return NULL;
    }
    if (din % QSB_WEIGHTS != 0) {
        fprintf(stderr, "[ionic/mlx] quantize_3bit_super: din must be a multiple of %d "
                        "(got %lld)\n", QSB_WEIGHTS, (long long)din);
        return NULL;
    }

    int64_t nsb   = din / QSB_WEIGHTS;   /* super-blocks per row */
    int64_t bpr   = nsb * QSB_BLOCK;     /* bytes per row       */
    uint8_t *blk  = (uint8_t *)calloc((size_t)(bpr * dout), 1);
    if (!blk) return NULL;

    const int64_t *src = (const int64_t *)wa->data;
    for (int64_t row = 0; row < dout; row++) {
        for (int64_t s = 0; s < nsb; s++) {
            uint8_t *b = blk + row * bpr + s * QSB_BLOCK;
            int64_t base = row * din + s * QSB_WEIGHTS;

            /* Pass 1: per-sub-group min/max, so the step anchors can be chosen
             * from the whole super-block. Two passes over 256 weights is
             * nothing next to the dequantisation cost, and one pass cannot
             * compute a super-block-wide maximum before emitting codes. */
            double mn[QSB_NSUB], step[QSB_NSUB];
            double max_step = 0.0, max_min = 0.0;
            for (int64_t g = 0; g < QSB_NSUB; g++) {
                double lo = 1e30, hi = -1e30;
                for (int64_t k = 0; k < QSB_SUBGROUP; k++) {
                    double v; memcpy(&v, &src[base + g * QSB_SUBGROUP + k], 8);
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
                mn[g] = lo;
                double st = (hi - lo) / 7.0;
                if (!(st > 1e-30)) st = 1e-30;
                step[g] = st;
                if (st > max_step) max_step = st;
                /* The offset anchor scales the sub-group MINIMUM, which is
                 * where the grid starts. Taking the block's largest |min| is
                 * what keeps every qm inside the signed 6-bit range. */
                if (fabs(lo) > max_min) max_min = fabs(lo);
            }
            if (!(max_step > 1e-30)) max_step = 1e-30;
            if (!(max_min  > 1e-30)) max_min  = 1e-30;

            /* The STORED anchors are the block-wide maximum of what they scale,
             * divided by the field's top value, so the largest sub-group uses
             * the full 0..63 / -32..31 range and the rest are exact integers.
             *
             * That division has to live in the anchor, because the decoder
             * reconstructs `step = d * qs` with the `d` it reads from the block.
             * So `d` IS max_step/63, and each field is the raw ratio
             * `step_g / d`. An earlier version stored `d = max_step` and divided
             * at the field as well — the same division twice — which saturated
             * every `qs` to 63 and decoded every block a factor of 63 too large
             * (measured: the whole matrix came back as max_step * 63). */
            double d    = max_step / 63.0;
            double dmin = max_min  / 31.0;
            for (int64_t g = 0; g < QSB_NSUB; g++) {
                uint32_t qs = (uint32_t)lround(step[g] / d);
                if (qs > 63) qs = 63;
                long     qm = lround(mn[g] / dmin);
                if (qm >  31) qm =  31;
                if (qm < -32) qm = -32;
                qsb_put6(b + 100, g, qs);
                qsb_put6(b + 106, g, qsb_enc_qm(qm));
            }

            /* Write the anchors. These are the f16 the *encoder* used, not a
             * re-derivation: rounding d through f16 changes every reconstructed
             * step, so the codes below must be quantised against the rounded
             * value or the decoder disagrees with the encoder by up to one
             * f16 ulp per sub-group. */
            _Float16 hd   = (_Float16)d;
            _Float16 hdmn = (_Float16)dmin;
            memcpy(b + 96, &hd,   2);
            memcpy(b + 98, &hdmn, 2);
            double d_r    = (double)hd;
            double dmin_r = (double)hdmn;

            /* Pass 2: emit the codes. The packed stream is 24 whole words per
             * super-block, so a code never straddles a word except at the top
             * of one — handled by the `sh > 29` carry below, which stays inside
             * the block because the last code sits at bit 29 of the last word. */
            for (int64_t g = 0; g < QSB_NSUB; g++) {
                uint32_t qs = qsb_get6(b + 100, g);
                long     qm = qsb_dec_qm(qsb_get6(b + 106, g));
                double   st = d_r * (double)qs;
                if (!(st > 1e-30)) st = 1e-30;
                double   ze = dmin_r * (double)qm;

                uint32_t *w32 = (uint32_t *)(void *)(b + qsb_payload_off(g));
                for (int64_t k = 0; k < QSB_SUBGROUP; k++) {
                    double v; memcpy(&v, &src[base + g * QSB_SUBGROUP + k], 8);
                    double q = (v - ze) / st;
                    long qi = lround(q);
                    if (qi < 0) qi = 0;
                    if (qi > 7) qi = 7;
                    int64_t bit = k * 3;          /* within the 96-bit sub-group */
                    int64_t w   = bit >> 5;
                    int64_t sh  = bit & 31;
                    w32[w] |= (uint32_t)qi << sh;
                    if (sh > 29) {
                        /* Sub-group payload is 3 words and code 31 ends at bit
                         * 93, so the carry lands in word 3's low bits — which is
                         * the NEXT sub-group's word 0 only if we let it. It
                         * cannot: bit 93 + 3 = 96, so shifts 30 and 31 belong to
                         * codes 10 and 21 and their carry is word w+1 = 1 and 2,
                         * both inside this sub-group. */
                        w32[w + 1] |= (uint32_t)qi >> (32 - sh);
                    }
                }
            }
        }
    }

    int shape[2] = {(int)dout, (int)bpr};
    mlx_array ab = mlx_array_new_data(blk, shape, 2, MLX_UINT8);
    free(blk);
    void *hb = mlx_tensor_new(ab);
    if (!hb) return NULL;

    IonicArray *out = ionic_array_alloc(1);
    ionic_array_push_i64(out, (int64_t)(intptr_t)hb);
    return out;
}

/* Reconstruct a row-major [float64] matrix from super-blocks. */
void *ionic_mlx_dequantize_3bit_super(void *blocks, int64_t dout, int64_t din) {
    MlxTensor *tb = mlx_tensor_of(blocks);
    if (!tb) return NULL;
    if (mlx_ck(mlx_array_eval(tb->a)) != 0) return NULL;
    const uint8_t *pb = mlx_array_data_uint8(tb->a);
    if (!pb) return NULL;
    if (din % QSB_WEIGHTS != 0) return NULL;

    int64_t nsb = din / QSB_WEIGHTS;
    int64_t bpr = nsb * QSB_BLOCK;
    IonicArray *out = ionic_array_alloc(dout * din);
    for (int64_t row = 0; row < dout; row++) {
        for (int64_t s = 0; s < nsb; s++) {
            const uint8_t *b = pb + row * bpr + s * QSB_BLOCK;
            _Float16 hd, hdmn;
            memcpy(&hd,   b + 96, 2);
            memcpy(&hdmn, b + 98, 2);
            double d    = (double)hd;
            double dmin = (double)hdmn;
            for (int64_t g = 0; g < QSB_NSUB; g++) {
                uint32_t qs = qsb_get6(b + 100, g);
                long     qm = qsb_dec_qm(qsb_get6(b + 106, g));
                const uint32_t *w32 = (const uint32_t *)(const void *)(b + qsb_payload_off(g));
                /* Both per-sub-group parameters come from fields that ARE
                 * stored: the step from the 6-bit unsigned qs, the offset from
                 * the 6-bit signed qm. That is the whole decode:
                 *     w = d * qs * q_k  -  dmin * qm
                 * Nothing here depends on a value the encoder saw and did not
                 * write down, which is what makes the block decodable at all. */
                double st = d    * (double)qs;
                double ze = dmin * (double)qm;
                for (int64_t k = 0; k < QSB_SUBGROUP; k++) {
                    int64_t bit = k * 3;
                    int64_t w   = bit >> 5;
                    int64_t sh  = bit & 31;
                    /* Read the neighbouring word only when the code straddles.
                     * The last code of a sub-group starts at bit 29, so it is
                     * wholly inside its own word; but the unconditional 64-bit
                     * window would still touch the word after the payload, which
                     * for the last sub-group is the `d` anchor. In bounds, but
                     * reading an anchor to mask it away is a bug waiting for
                     * someone to change the offsets. */
                    uint64_t win = (uint64_t)w32[w];
                    if (sh > 29) win |= (uint64_t)w32[w + 1] << 32;
                    double q = (double)((win >> sh) & 0x7u);
                    ionic_array_push_i64(out, d2i64(q * st + ze));
                }
            }
        }
    }
    return out;
}

/* ── Activation-aware scaling + low-rank residual fit ────────────────────────
 *
 * Two separate ideas that share one entry point because they are always used
 * together and both need the same inputs (the weights and a sample of the
 * activations that will meet them).
 *
 * ## AWQ-style channel scaling
 *
 * Quantising W directly is the obvious thing and it is not the best thing,
 * because not every input channel matters equally. A channel j whose
 * activations are always ~0 can be quantised into the ground and nothing is
 * lost; a channel with one large outlier activation needs its resolution where
 * the outlier is. Activating-aware quantisation (AWQ) uses that: pick a
 * per-input-channel scale
 *
 *      s_j = mean_over_batch(|X[:, j]|) ^ alpha          (alpha ~ 0.5)
 *
 * and quantise the *scaled* matrix W[:, j] * s_j instead. Multiplying a channel
 * up by its own activation magnitude puts every column at a comparable scale, so
 * a group's min/max span is not spent on the wide columns at the expense of the
 * narrow ones. At runtime the input is divided by the same s_j before the
 * product:
 *
 *      y = (W * s) (x / s)   =   W x
 *
 * which is exact in real arithmetic: the scale cancels. The trick is *where* it
 * cancels. s is diagonal, so it can be folded into whatever produces x — the
 * preceding LayerNorm/RMSNorm weight — for free, and the GEMV never pays for it.
 * This example does not have a preceding norm to fold into, so it applies the
 * division to x explicitly and the timing includes that; a real transformer
 * layer folds it and pays nothing (see docs/guide.md).
 *
 * alpha = 0 is exactly the unscaled case, and alpha = 1 fully equalises the
 * channels, which throws away the relative importance information that made
 * the measurement worth taking. 0.5 is the value the AWQ paper lands on and the
 * one this implementation defaults to; it is a parameter rather than a constant
 * so the example can measure 0 vs 0.5 and show the difference rather than assert
 * it.
 *
 * ## Rank-R residual
 *
 * Quantisation leaves a residual R = W - dequant(codes). R is low-rank in
 * practice: a weight matrix's energy concentrates in a few directions, and the
 * part quantisation could not represent is mostly the tail of that spectrum.
 * Fit U (DOUT x R), V (DIN x R) minimising ||R - U V^T||_F and carry them
 * alongside the codes; the GEMV adds U (V^T x).
 *
 * The fit is the truncated SVD of R. Rather than ask MLX for a full SVD — which
 * for a 2048x512 R allocates a 2048x2048 U and throws away all but 32 columns —
 * this forms the smaller Gram matrix and diagonalises it. With DOUT >= DIN:
 *
 *      G = R^T R          (DIN x DIN, here 512x512 = 1 MB)
 *      G = Q L Q^T        (eigh; L ascending)
 *      V = Q[:, -R:]      (top-R right singular vectors)
 *      U = R V            (DOUT x R)
 *
 * which is exact — the top-R triples of R^T R *are* the top-R squared singular
 * values and right singular vectors of R — and allocates DIN^2 instead of
 * DOUT^2. When DOUT < DIN the factors swap around the other Gram matrix R R^T.
 * Only the product U V^T matters, so the signs of the singular vectors are free;
 * no sign convention is imposed.
 *
 * Returns {U, V, s} as f16 tensors (V is DIN x R, U is DOUT x R, s is the DIN-
 * long per-channel scale). f16 because these are 0.1%-of-total-bytes side
 * channels and the precision is not the binding constraint; the codes are.
 */

/* Mean of |column j| over the `batch` rows of `x` (row-major, batch x din),
 * raised to `alpha`, floored so a dead channel cannot produce a division by
 * zero. Written out rather than using MLX because the result is needed on the
 * host to scale W before quantising it, and a round trip through the GPU for a
 * DIN-long vector is not worth the code. */
static void awq_channel_scale(const double *x, int64_t batch, int64_t din,
                             double alpha, double *s_out) {
    for (int64_t j = 0; j < din; j++) {
        double acc = 0.0;
        for (int64_t i = 0; i < batch; i++) acc += fabs(x[i * din + j]);
        double mean = batch > 0 ? acc / (double)batch : 0.0;
        double s = pow(mean > 0.0 ? mean : 0.0, alpha);
        if (!(s > 1e-8)) s = 1e-8;      /* a channel with no activation at all */
        s_out[j] = s;
    }
}

/* Fit W ~= U V^T by truncated SVD, working through whichever Gram matrix is
 * smaller. W is dout x din, row-major. U_out is dout x r, V_out is din x r,
 * both row-major, and both must be preallocated by the caller. Returns 0 on
 * success. */
static int lowrank_fit(const double *w, int64_t dout, int64_t din, int64_t r,
                       double *u_out, double *v_out) {
    if (r < 1 || r > (dout < din ? dout : din)) return -1;

    mlx_stream s = g_mlx_cpu_stream;
    int rc = 0;
    mlx_array W = mlx_array_new(), WT = mlx_array_new(), G = mlx_array_new();
    mlx_array evals = mlx_array_new(), evecs = mlx_array_new();
    mlx_array Q = mlx_array_new(), Uarr = mlx_array_new(), Varr = mlx_array_new();
    /* Declared here, not at first use, because every early exit below jumps to
     * `done` and `done` frees them. A declaration further down would leave them
     * uninitialised on that path — a free() of stack garbage, which MLX turns
     * into a crash some distance away from the actual error. */
    mlx_array Uc = mlx_array_new(), Vc = mlx_array_new();

    mlx_array a_f64 = mlx_array_new_data((void *)w, (int[]){ (int)dout, (int)din },
                                         2, MLX_FLOAT64);
    if (mlx_ck(mlx_astype(&W, a_f64, MLX_FLOAT32, s)) != 0) { rc = -1; goto done; }
    if (mlx_ck(mlx_transpose_axes(&WT, W, (int[]){ 1, 0 }, 2, s)) != 0) { rc = -1; goto done; }

    if (dout >= din) {
        /* G = W^T W, din x din. */
        if (mlx_ck(mlx_matmul(&G, WT, W, s)) != 0) { rc = -1; goto done; }
        if (mlx_ck(mlx_linalg_eigh(&evals, &evecs, G, "L", s)) != 0) { rc = -1; goto done; }
        /* eigh returns ascending eigenvalues with the eigenvectors in the
         * *columns* of `evecs`. The top-r are therefore the last r columns.
         *
         * Verified rather than assumed, because the first probe said "rows"
         * and was wrong: it read `mlx_array_data_float32` on a slice, which
         * returns storage order, so a non-contiguous view read out transposed
         * and made columns look like rows. Checked instead against the
         * theoretical optimum — for a 32x10 matrix with r=3, taking the last r
         * columns as-is reproduces sqrt(sum of the 7 smallest eigenvalues of
         * X^T X) = 3.535426 exactly, while the transpose reads 4.389675. The
         * SVD is optimal only in the column reading, which settles it. */
        int nd = (int)mlx_array_ndim(evecs);
        int dim = mlx_array_shape(evecs)[0];
        if (nd != 2) { rc = -1; goto done; }
        int st[2] = { 0, dim - (int)r };
        int sp[2] = { dim, dim };
        int sd[2] = { 1, 1 };
        if (mlx_ck(mlx_slice(&Q, evecs, st, 2, sp, 2, sd, 2, s)) != 0) { rc = -1; goto done; }
        if (mlx_ck(mlx_matmul(&Uarr, W, Q, s)) != 0) { rc = -1; goto done; }
        if (mlx_ck(mlx_array_set(&Varr, Q)) != 0) { rc = -1; goto done; }
    } else {
        /* G = W W^T, dout x dout. Then U = top-r left singular vectors and
         * V = W^T U. */
        if (mlx_ck(mlx_matmul(&G, W, WT, s)) != 0) { rc = -1; goto done; }
        if (mlx_ck(mlx_linalg_eigh(&evals, &evecs, G, "L", s)) != 0) { rc = -1; goto done; }
        int nd = (int)mlx_array_ndim(evecs);
        int dim = mlx_array_shape(evecs)[0];
        if (nd != 2) { rc = -1; goto done; }
        int st[2] = { 0, dim - (int)r };
        int sp[2] = { dim, dim };
        int sd[2] = { 1, 1 };
        if (mlx_ck(mlx_slice(&Q, evecs, st, 2, sp, 2, sd, 2, s)) != 0) { rc = -1; goto done; }
        if (mlx_ck(mlx_array_set(&Uarr, Q)) != 0) { rc = -1; goto done; }
        if (mlx_ck(mlx_matmul(&Varr, WT, Q, s)) != 0) { rc = -1; goto done; }
    }

    if (mlx_ck(mlx_array_eval(Uarr)) != 0) { rc = -1; goto done; }
    if (mlx_ck(mlx_array_eval(Varr)) != 0) { rc = -1; goto done; }

    /* Copy out.
     *
     * ── Materialise first; `data_float32` reads storage order ──────────────
     *
     * `Varr` is `Q`, and `Q` is a slice of `evecs` — a strided view, not a
     * materialised array. `mlx_array_data_float32` hands back the underlying
     * storage, so reading `din * r` floats from it walks the parent matrix's
     * layout and returns the wrong numbers. Measured: the slice's columns came
     * out with norms 0.868 / 1.108 / 1.010 instead of 1.0 / 1.0 / 1.0.
     *
     * The symptom was not a crash but a correction that was *orthogonal* to the
     * residual it was supposed to approximate: cos(resid, U V^T) = -0.0006, so
     * the rank-32 term added noise and the weight-space Frobenius error rose
     * (39.4 -> 41.4). A truncated SVD cannot do that; only a misread SVD can.
     *
     * The same hazard is documented at length on `ionic_mlx_to_array` above;
     * this function read the pointer directly and so missed it. `mlx_contiguous`
     * is a no-op on an already-materialised array. */
    if (mlx_ck(mlx_contiguous(&Uc, Uarr, /*allow_col_major*/ false, s)) != 0) { rc = -1; goto done; }
    if (mlx_ck(mlx_contiguous(&Vc, Varr, /*allow_col_major*/ false, s)) != 0) { rc = -1; goto done; }
    if (mlx_ck(mlx_array_eval(Uc)) != 0) { rc = -1; goto done; }
    if (mlx_ck(mlx_array_eval(Vc)) != 0) { rc = -1; goto done; }

    {
        const float *pu = mlx_array_data_float32(Uc);
        const float *pv = mlx_array_data_float32(Vc);
        if (!pu || !pv) { rc = -1; goto done; }
        for (int64_t i = 0; i < dout * r; i++) u_out[i] = (double)pu[i];
        for (int64_t i = 0; i < din  * r; i++) v_out[i] = (double)pv[i];
    }

done:
    mlx_array_free(a_f64);
    mlx_array_free(W); mlx_array_free(WT); mlx_array_free(G);
    mlx_array_free(evals); mlx_array_free(evecs);
    mlx_array_free(Q); mlx_array_free(Uarr); mlx_array_free(Varr);
    mlx_array_free(Uc); mlx_array_free(Vc);
    return rc;
}

/* Scale W's input channels by `s`, quantise the scaled matrix, dequantise it and
 * fit the low-rank residual of *(scaled)* W. Returns {codes, scales, zeros, U,
 * V, s} — six tensors in one array, so a caller gets the whole quantised
 * representation in one allocation.
 *
 * The returned U/V/s are for the scaled problem. The GEMV computes
 * (dequant + U V^T) (x / s), which equals W x exactly: see the scale-cancelling
 * argument in the comment above.
 *
 * `x_sample` is a [float64] array holding `batch` rows of DIN activations; it is
 * what the channel scales are measured from. Pass alpha = 0 to skip the
 * calibration entirely and recover plain min/max quantisation, which is what
 * makes the effect measurable rather than asserted.
 */
void *ionic_mlx_quantize_awq_lowrank(void *w_arr, void *x_sample,
                                    int64_t dout, int64_t din, int64_t group,
                                    int64_t rank, int64_t batch, int64_t alpha_bits) {
    ionic_mlx_init();
    IonicArray *wa = (IonicArray *)w_arr;
    IonicArray *xa = (IonicArray *)x_sample;
    if (!wa || dout < 1 || din < 1 || rank < 1) {
        fprintf(stderr, "[ionic/mlx] awq_lowrank: bad args\n");
        return NULL;
    }
    if ((int64_t)wa->len != dout * din) {
        fprintf(stderr, "[ionic/mlx] awq_lowrank: expected %lld weights, got %lld\n",
                (long long)(dout * din), (long long)wa->len);
        return NULL;
    }
    double alpha = i642d(alpha_bits);
    int64_t use_batch = 0;
    if (xa && alpha > 0.0) {
        if ((int64_t)xa->len == batch * din && batch > 0) {
            use_batch = batch;
        } else {
            fprintf(stderr, "[ionic/mlx] awq_lowrank: sample is %lld values, "
                            "expected %lld (batch %lld x din %lld)\n",
                    (long long)xa->len, (long long)(batch * din),
                    (long long)batch, (long long)din);
            return NULL;
        }
    }

    /* 1. Per-channel scales. Identity when uncalibrated, so the same code path
     *    covers both and there is no second quantiser to drift from this one. */
    double *s = (double *)malloc((size_t)din * sizeof(double));
    double *ws = (double *)malloc((size_t)(dout * din) * sizeof(double));
    if (!s || !ws) { free(s); free(ws); return NULL; }
    for (int64_t j = 0; j < din; j++) s[j] = 1.0;
    if (use_batch > 0) {
        const int64_t *xs = (const int64_t *)xa->data;
        double *xd = (double *)malloc((size_t)(use_batch * din) * sizeof(double));
        if (!xd) { free(s); free(ws); return NULL; }
        for (int64_t i = 0; i < use_batch * din; i++) {
            double d; memcpy(&d, &xs[i], 8);
            xd[i] = d;
        }
        awq_channel_scale(xd, use_batch, din, alpha, s);
        free(xd);
    }

    /* 2. W scaled per input channel: ws[row][j] = w[row][j] * s[j].
     *
     * Multiply, not divide — and this is the half that has to agree with
     * `ionic_mlx_awq_scale_input`. AWQ's identity is
     *
     *     W x = (W * s)(x / s)
     *
     * with s a diagonal matrix, so scaling a column of W up by s_j and dividing
     * the matching element of x by s_j leaves the product unchanged. This
     * function does the `* s` half; the caller does the `/ s` half at run time.
     *
     * The first version divided here while the input half also divided, so the
     * pipeline computed W x / s^2: on the bundled example (activations spanning
     * 0.02 .. 4.0) alpha=0.5 measured 0.091 relative error against alpha=0's
     * 0.0139 — AWQ made it seven times worse, which is what a scale that does
     * not cancel looks like. */
    {
        const int64_t *src = (const int64_t *)wa->data;
        for (int64_t row = 0; row < dout; row++) {
            for (int64_t j = 0; j < din; j++) {
                double d; memcpy(&d, &src[row * din + j], 8);
                ws[row * din + j] = d * s[j];
            }
        }
    }

    /* 3. Quantise the scaled matrix with the existing 3-bit path, so there is
     *    exactly one definition of the packing. */
    /* The packer takes an Ionic [float64], so build one over `ws`. */
    IonicArray *packed_in = ionic_array_alloc(dout * din);
    for (int64_t i = 0; i < dout * din; i++) {
        ionic_array_push_i64(packed_in, d2i64(ws[i]));
    }
    void *triple = ionic_mlx_quantize_3bit(packed_in, dout, din, group);
    ionic_array_release(packed_in);
    if (!triple) { free(s); free(ws); return NULL; }
    IonicArray *t3 = (IonicArray *)triple;
    if (t3->len != 3) { ionic_array_release(t3); free(s); free(ws); return NULL; }
    int64_t hc = ((int64_t *)t3->data)[0];
    int64_t hs = ((int64_t *)t3->data)[1];
    int64_t hz = ((int64_t *)t3->data)[2];

    /* 4. Read the dequantised scaled matrix back, so the residual is measured
     *    against what the kernel will actually reconstruct rather than against
     *    a re-derivation that could disagree with it. */
    double *ws_dq = (double *)malloc((size_t)(dout * din) * sizeof(double));
    if (!ws_dq) {
        ionic_array_release(t3);
        ionic_mlx_free((void *)(intptr_t)hc);
        ionic_mlx_free((void *)(intptr_t)hs);
        ionic_mlx_free((void *)(intptr_t)hz);
        free(s); free(ws);
        return NULL;
    }
    {
        void *dq = ionic_mlx_dequantize_3bit((void *)(intptr_t)hc,
                                             (void *)(intptr_t)hs,
                                             (void *)(intptr_t)hz,
                                             dout, din, group);
        if (!dq) {
            ionic_array_release(t3);
            ionic_mlx_free((void *)(intptr_t)hc);
            ionic_mlx_free((void *)(intptr_t)hs);
            ionic_mlx_free((void *)(intptr_t)hz);
            free(s); free(ws); free(ws_dq);
            return NULL;
        }
        IonicArray *dqa = (IonicArray *)dq;
        for (int64_t i = 0; i < dout * din; i++) {
            double d; memcpy(&d, &((int64_t *)dqa->data)[i], 8);
            ws_dq[i] = d;
        }
        ionic_array_release(dqa);
    }

    /* 5. Residual and its truncated SVD. */
    double *resid = (double *)malloc((size_t)(dout * din) * sizeof(double));
    double *U = (double *)malloc((size_t)(dout * rank) * sizeof(double));
    double *V = (double *)malloc((size_t)(din  * rank) * sizeof(double));
    if (!resid || !U || !V) {
        ionic_array_release(t3);
        ionic_mlx_free((void *)(intptr_t)hc);
        ionic_mlx_free((void *)(intptr_t)hs);
        ionic_mlx_free((void *)(intptr_t)hz);
        free(s); free(ws); free(ws_dq); free(resid); free(U); free(V);
        return NULL;
    }
    for (int64_t i = 0; i < dout * din; i++) resid[i] = ws[i] - ws_dq[i];
    if (lowrank_fit(resid, dout, din, rank, U, V) != 0) {
        fprintf(stderr, "[ionic/mlx] awq_lowrank: SVD fit failed\n");
        ionic_array_release(t3);
        ionic_mlx_free((void *)(intptr_t)hc);
        ionic_mlx_free((void *)(intptr_t)hs);
        ionic_mlx_free((void *)(intptr_t)hz);
        free(s); free(ws); free(ws_dq); free(resid); free(U); free(V);
        return NULL;
    }

    /* 6. Hand U, V and s out as f16 tensors. */
    float *uf = (float *)malloc((size_t)(dout * rank) * sizeof(float));
    float *vf = (float *)malloc((size_t)(din  * rank) * sizeof(float));
    float *sf = (float *)malloc((size_t)din * sizeof(float));
    void *hU = NULL, *hV = NULL, *hS = NULL;
    if (uf && vf && sf) {
        for (int64_t i = 0; i < dout * rank; i++) uf[i] = (float)U[i];
        for (int64_t i = 0; i < din  * rank; i++) vf[i] = (float)V[i];
        for (int64_t i = 0; i < din; i++)        sf[i] = (float)s[i];
        mlx_array au = mlx_array_new_data(uf, (int[]){ (int)dout, (int)rank }, 2, MLX_FLOAT32);
        mlx_array av = mlx_array_new_data(vf, (int[]){ (int)din,  (int)rank }, 2, MLX_FLOAT32);
        mlx_array as = mlx_array_new_data(sf, (int[]){ (int)din }, 1, MLX_FLOAT32);
        mlx_array au16 = mlx_array_new(), av16 = mlx_array_new(), as16 = mlx_array_new();
        int ok = mlx_ck(mlx_astype(&au16, au, MLX_FLOAT16, g_mlx_cpu_stream)) == 0
              && mlx_ck(mlx_astype(&av16, av, MLX_FLOAT16, g_mlx_cpu_stream)) == 0
              && mlx_ck(mlx_astype(&as16, as, MLX_FLOAT16, g_mlx_cpu_stream)) == 0;
        if (ok) {
            hU = mlx_tensor_new(au16);
            hV = mlx_tensor_new(av16);
            hS = mlx_tensor_new(as16);
        } else {
            mlx_array_free(au16); mlx_array_free(av16); mlx_array_free(as16);
        }
        mlx_array_free(au); mlx_array_free(av); mlx_array_free(as);
    }
    free(uf); free(vf); free(sf);

    if (!hU || !hV || !hS) {
        ionic_array_release(t3);
        ionic_mlx_free((void *)(intptr_t)hc);
        ionic_mlx_free((void *)(intptr_t)hs);
        ionic_mlx_free((void *)(intptr_t)hz);
        if (hU) ionic_mlx_free(hU);
        if (hV) ionic_mlx_free(hV);
        if (hS) ionic_mlx_free(hS);
        free(s); free(ws); free(ws_dq); free(resid); free(U); free(V);
        return NULL;
    }

    IonicArray *out = ionic_array_alloc(6);
    ionic_array_push_i64(out, hc);
    ionic_array_push_i64(out, hs);
    ionic_array_push_i64(out, hz);
    ionic_array_push_i64(out, (int64_t)(intptr_t)hU);
    ionic_array_push_i64(out, (int64_t)(intptr_t)hV);
    ionic_array_push_i64(out, (int64_t)(intptr_t)hS);

    free(s); free(ws); free(ws_dq); free(resid); free(U); free(V);
    return out;
}

/* Apply the per-channel inverse scale to an input vector, in place:
 * x[j] <- x[j] / s[j]. Exposed so an example (or a real decode path with no
 * LayerNorm to fold into) can do the runtime half of AWQ without reimplementing
 * the scaling rule. Returns 0 on success. */
void *ionic_mlx_awq_scale_input(void *x_arr, void *s_tensor) {
    MlxTensor *ts = mlx_tensor_of(s_tensor);
    IonicArray *xa = (IonicArray *)x_arr;
    if (!ts || !xa) return x_arr;
    if (mlx_ck(mlx_array_eval(ts->a)) != 0) return x_arr;
    int64_t n = (int64_t)xa->len;
    if ((int64_t)mlx_array_size(ts->a) != n) {
        fprintf(stderr, "[ionic/mlx] awq_scale_input: %lld channels vs %lld scales\n",
                (long long)n, (long long)mlx_array_size(ts->a));
        return x_arr;
    }
    const _Float16 *ps = (const _Float16 *)mlx_array_data_float16(ts->a);
    if (!ps) return x_arr;
    int64_t *slots = (int64_t *)xa->data;
    for (int64_t j = 0; j < n; j++) {
        double v; memcpy(&v, &slots[j], 8);
        double sc = (double)ps[j];
        if (!(fabs(sc) > 1e-12)) sc = 1e-12;
        slots[j] = d2i64(v / sc);
    }
    return x_arr;
}

/* ── MLX's own quantisation format (quantize / dequantize / qmm / gather_qmm) ──
 *
 * The functions above are this project's own packers: 2-bit words, a 3-bit bit
 * stream, and the 112-byte super-block. They exist because the question "what
 * does 3 bits actually cost you" needed an answer this repo could measure on its
 * own terms, and because a custom Metal kernel is easier to reason about when it
 * owns its layout end to end.
 *
 * They are NOT the format a quantised checkpoint ships in. MLX has its own:
 * `w` is packed uint32, plus a per-group `scales` and `biases` tensor, with
 * `bits` in {2,3,4,6,8} and `group_size` typically 32 or 64. The
 * `mlx-community` conversions of every Qwen model are in exactly this format —
 * `model.layers.0.mlp.gate_proj.weight` is uint32 `[8960, 1120]` and
 * `...gate_proj.scales` is f16 `[8960, 24]` for a 1536-wide model at group 64.
 *
 * So these five entry points matter for a different reason than the packers
 * above: they are what lets a program *read a real checkpoint* instead of
 * re-quantising float weights it happened to have. Reimplementing this format in
 * Ionic would be both pointless and subtly wrong; MLX already computes it, and
 * `mlx_gather_qmm` in particular is the fused quantised MoE matmul, which is the
 * one piece of mixture-of-experts that is genuinely hard to write by hand.
 *
 * Argument conventions, which the header shapes make easy to get wrong:
 *
 *   - `group_size` and `bits` are `mlx_optional_int`. Ionic has no option type,
 *     so they cross as plain int64 and are always "has_value". A caller that
 *     wants MLX's default passes 0, which is mapped to "unset" here.
 *
 *   - `mode` is a string: "affine" (scales + biases) or "mxfp4". Only "affine"
 *     is exercised by the example and the gate.
 *
 *   - `quantize` returns a *vector* of arrays — {w, scales, biases} — and Ionic
 *     has no vector type, so it comes back as an `[int64]` of handles exactly
 *     like `ionic_mlx_quantize_3bit`. The caller owns them.
 *
 *   - `gather_qmm` takes optional `lhs_indices` / `rhs_indices`. MoE needs
 *     `rhs_indices` (which expert each token routes to); passing NULL means
 *     "no gather", i.e. a plain quantised matmul.
 *
 * Everything is evaluated before returning where the result is read on the host,
 * because `mlx_array_data_*` reads storage order and a lazy graph has none yet.
 */

/* Build `tokens` as an int32 index tensor from an `[int64]` Ionic array, or
 * return `mlx_array_empty` for a NULL/empty input (MLX reads that as "no
 * indices"). Caller must free a non-empty result. */
static mlx_array mlx_indices_from_arr(void *idx_arr, int *out_is_empty) {
    *out_is_empty = 1;
    if (!idx_arr) return mlx_array_empty;
    IonicArray *ia = (IonicArray *)idx_arr;
    if (ia->len < 1) return mlx_array_empty;

    int32_t *buf = (int32_t *)malloc((size_t)ia->len * sizeof(int32_t));
    if (!buf) return mlx_array_empty;
    int64_t *slots = (int64_t *)ia->data;
    for (int64_t i = 0; i < ia->len; i++) buf[i] = (int32_t)slots[i];
    int sh[1] = { (int)ia->len };
    mlx_array r = mlx_array_new_data(buf, sh, 1, MLX_INT32);
    free(buf);
    *out_is_empty = 0;
    return r;
}

/* Quantise `w` into MLX's packed format. Returns an `[int64]` of tensor handles
 * {w_q, scales, biases} — three for "affine", two for "mxfp4" (no biases). The
 * caller owns every handle. Returns NULL on failure. */
void *ionic_mlx_quantize(void *w_h, int64_t group_size, int64_t bits, const char *mode) {
    ionic_mlx_init();
    MlxTensor *t = mlx_tensor_of(w_h);
    if (!t) return NULL;

    mlx_optional_int gs;
    gs.value = (int)group_size;
    gs.has_value = group_size > 0;
    mlx_optional_int b;
    b.value = (int)bits;
    b.has_value = bits > 0;

    mlx_vector_array out = mlx_vector_array_new();
    int rc = mlx_ck(mlx_quantize(&out, t->a, gs, b,
                                 (mode && *mode) ? mode : "affine",
                                 mlx_array_empty, pool_stream(t->pool)));
    if (rc != 0) { mlx_vector_array_free(out); return NULL; }

    size_t n = mlx_vector_array_size(out);
    if (n < 1) { mlx_vector_array_free(out); return NULL; }

    IonicArray *res = ionic_array_alloc((int64_t)n);
    for (size_t i = 0; i < n; i++) {
        mlx_array a = mlx_array_new();
        if (mlx_ck(mlx_vector_array_get(&a, out, i)) != 0) {
            mlx_array_free(a);
            continue;
        }
        void *h = mlx_tensor_new_at(a, t->pool);
        if (h) ionic_array_push_i64(res, (int64_t)(intptr_t)h);
    }
    mlx_vector_array_free(out);
    return res;
}

/* Dequantise a packed matrix back to a dense tensor of `dtype` (IONIC_DT_*).
 * `biases` may be NULL. Returns a tensor handle or NULL. */
void *ionic_mlx_dequantize(void *w_h, void *scales_h, void *biases_h,
                           int64_t group_size, int64_t bits, const char *mode,
                           int64_t dtype) {
    ionic_mlx_init();
    MlxTensor *tw = mlx_tensor_of(w_h);
    MlxTensor *ts = mlx_tensor_of(scales_h);
    if (!tw || !ts) return NULL;
    mlx_array tb = mlx_array_empty;
    MlxTensor *tbf = NULL;
    if (biases_h) {
        tbf = mlx_tensor_of(biases_h);
        if (!tbf) return NULL;
        tb = tbf->a;
    }

    mlx_optional_int gs;
    gs.value = (int)group_size;
    gs.has_value = group_size > 0;
    mlx_optional_int b;
    b.value = (int)bits;
    b.has_value = bits > 0;
    mlx_optional_dtype dt;
    dt.value = ionic_dtype_to_mlx(dtype);
    dt.has_value = 1;

    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_dequantize(&r, tw->a, ts->a, tb, gs, b,
                              (mode && *mode) ? mode : "affine",
                              mlx_array_empty, dt, pool_stream(tw->pool))) != 0) {
        mlx_array_free(r);
        return NULL;
    }
    return mlx_tensor_new_at(r, tw->pool);
}

/* Quantised matmul: y = x @ dequant(w) (or wᵀ), without materialising w.
 *
 * `transpose` follows MLX: true means w is `[out, in]` (the usual checkpoint
 * layout, so y = x·wᵀ), false means `[in, out]`. */
void *ionic_mlx_quantized_matmul(void *x_h, void *w_h, void *scales_h, void *biases_h,
                                 int64_t transpose, int64_t group_size, int64_t bits,
                                 const char *mode) {
    ionic_mlx_init();
    MlxTensor *tx = mlx_tensor_of(x_h);
    MlxTensor *tw = mlx_tensor_of(w_h);
    MlxTensor *ts = mlx_tensor_of(scales_h);
    if (!tx || !tw || !ts) return NULL;
    mlx_array tb = mlx_array_empty;
    if (biases_h) {
        MlxTensor *tbf = mlx_tensor_of(biases_h);
        if (!tbf) return NULL;
        tb = tbf->a;
    }

    mlx_optional_int gs;
    gs.value = (int)group_size;
    gs.has_value = group_size > 0;
    mlx_optional_int b;
    b.value = (int)bits;
    b.has_value = bits > 0;

    mlx_array r = mlx_array_new();
    if (mlx_ck(mlx_quantized_matmul(&r, tx->a, tw->a, ts->a, tb,
                                    transpose != 0, gs, b,
                                    (mode && *mode) ? mode : "affine",
                                    pool_stream(tx->pool))) != 0) {
        mlx_array_free(r);
        return NULL;
    }
    return mlx_tensor_new_at(r, tx->pool);
}

/* Plain matmul with an optional gather on either side.
 *
 * `lhs_idx` / `rhs_idx` are `[int64]` arrays of int32 indices, or 0 for none.
 * This is the unquantised half of `gather_qmm`; MoE routing uses it when the
 * experts are dense. */
void *ionic_mlx_gather_mm(void *x_h, void *w_h, void *lhs_idx, void *rhs_idx,
                          int64_t sorted) {
    ionic_mlx_init();
    MlxTensor *tx = mlx_tensor_of(x_h);
    MlxTensor *tw = mlx_tensor_of(w_h);
    if (!tx || !tw) return NULL;

    int le = 1, re = 1;
    mlx_array li = mlx_indices_from_arr(lhs_idx, &le);
    mlx_array ri = mlx_indices_from_arr(rhs_idx, &re);

    mlx_array r = mlx_array_new();
    int rc = mlx_ck(mlx_gather_mm(&r, tx->a, tw->a,
                                  le ? mlx_array_empty : li,
                                  re ? mlx_array_empty : ri,
                                  sorted != 0, pool_stream(tx->pool)));
    if (!le) mlx_array_free(li);
    if (!re) mlx_array_free(ri);
    if (rc != 0) { mlx_array_free(r); return NULL; }
    return mlx_tensor_new_at(r, tx->pool);
}

/* The fused quantised MoE matmul: y = gather(x @ dequant(w)ᵀ) selected per token.
 *
 * `rhs_idx` says which expert (i.e. which slice of `w`) each token routes to.
 * This is the single most important op for mixture-of-experts: doing it by hand
 * means a gather, a per-expert loop and a scatter-add, and the selection-matrix
 * construction that works for a small test costs O(experts) dense compute at 128
 * experts, which is exactly what MoE exists to avoid. */
void *ionic_mlx_gather_qmm(void *x_h, void *w_h, void *scales_h, void *biases_h,
                           void *lhs_idx, void *rhs_idx,
                           int64_t transpose, int64_t group_size, int64_t bits,
                           const char *mode, int64_t sorted) {
    ionic_mlx_init();
    MlxTensor *tx = mlx_tensor_of(x_h);
    MlxTensor *tw = mlx_tensor_of(w_h);
    MlxTensor *ts = mlx_tensor_of(scales_h);
    if (!tx || !tw || !ts) return NULL;
    mlx_array tb = mlx_array_empty;
    if (biases_h) {
        MlxTensor *tbf = mlx_tensor_of(biases_h);
        if (!tbf) return NULL;
        tb = tbf->a;
    }

    int le = 1, re = 1;
    mlx_array li = mlx_indices_from_arr(lhs_idx, &le);
    mlx_array ri = mlx_indices_from_arr(rhs_idx, &re);

    mlx_optional_int gs;
    gs.value = (int)group_size;
    gs.has_value = group_size > 0;
    mlx_optional_int b;
    b.value = (int)bits;
    b.has_value = bits > 0;

    mlx_array r = mlx_array_new();
    int rc = mlx_ck(mlx_gather_qmm(&r, tx->a, tw->a, ts->a, tb,
                                   le ? mlx_array_empty : li,
                                   re ? mlx_array_empty : ri,
                                   transpose != 0, gs, b,
                                   (mode && *mode) ? mode : "affine",
                                   sorted != 0, pool_stream(tx->pool)));
    if (!le) mlx_array_free(li);
    if (!re) mlx_array_free(ri);
    if (rc != 0) { mlx_array_free(r); return NULL; }
    return mlx_tensor_new_at(r, tx->pool);
}

#else  /* !IONIC_MLX_ACTIVE — Linux / non-Apple, or MLX not requested */

/* Every MLX entry point exists on every platform so Ionic programs that use
 * mlx_* still *link* — it just reports at runtime that the backend isn't
 * compiled in.
 *
 * The stub set is generated by hand from the real definitions above; keep the
 * two in sync when adding an op. A missing stub is a LINK error on Linux, not a
 * runtime error, which is why this list is exhaustive rather than minimal.
 *
 * Return conventions follow the real implementations so callers behave the same
 * way: `void *` ops yield NULL, count/length ops yield -1, predicates yield 0.
 */
static void mlx_unavailable(void) {
    static int warned = 0;
    if (warned) return;
    warned = 1;
    fprintf(stderr, "[ionic/mlx] MLX backend not compiled in on this platform "
                    "(Apple silicon + mlx-c required)\n");
}

/* ── Predicates / diagnostics ─────────────────────────────────────────────── */
int64_t ionic_mlx_available(void) { return 0; }
int64_t ionic_mlx_metal_available(void) { return 0; }
const char *ionic_mlx_last_error(void) { return "MLX backend not compiled in"; }
int64_t ionic_mlx_clear_error(void) { return 0; }
int64_t ionic_mlx_active_memory(void) { return -1; }
int64_t ionic_mlx_peak_memory(void) { return -1; }
int64_t ionic_mlx_reset_peak_memory(void) { return -1; }
int64_t ionic_mlx_clear_cache(void) { return 0; }
int64_t ionic_mlx_set_memory_limit(int64_t b) { (void)b; return -1; }

/* ── Lifetime / inspection ────────────────────────────────────────────────── */
void    ionic_mlx_free(void *h) { (void)h; }
/* No handles exist without a backend, so there is nothing to count. Returns the
 * argument unchanged so the emitted `retain(h)` call is still a no-op value
 * expression rather than a NULL that would poison a subsequent assignment. */
void   *ionic_mlx_retain(void *h) { return h; }
int64_t ionic_mlx_eval(void *h) { (void)h; mlx_unavailable(); return -1; }
int64_t ionic_mlx_ndim(void *h) { (void)h; return -1; }
int64_t ionic_mlx_size(void *h) { (void)h; return -1; }
int64_t ionic_mlx_dim(void *h, int64_t i) { (void)h; (void)i; return -1; }
int64_t ionic_mlx_dtype(void *h) { (void)h; return -1; }
int64_t ionic_mlx_item(void *h) { (void)h; return 0; }
void   *ionic_mlx_shape(void *h) { (void)h; return ionic_array_alloc(1); }
void   *ionic_mlx_to_array(void *h) { (void)h; return ionic_array_alloc(1); }

/* ── Pools (Stage C) ─────────────────────────────────────────────────────────
 * The pool model is language-level, so its *introspection* must exist even
 * where no backend does: a program can ask whether transfers are free and how
 * much is charged to each pool on any platform. What it cannot do without a
 * backend is transfer anything — hence NULL from to_gpu/to_cpu, which the
 * checker's placement rules have already made unreachable in practice. */
void   *ionic_mlx_to_gpu(void *h) { (void)h; mlx_unavailable(); return NULL; }
void   *ionic_mlx_to_cpu(void *h) { (void)h; mlx_unavailable(); return NULL; }
int64_t ionic_mlx_pool(void *h) { (void)h; return -1; }
int64_t ionic_mlx_pool_bytes(int64_t p) { (void)p; return -1; }
/* The host pool's real size is a fact about the machine, so it is answerable
 * here too; VRAM is 0 because without an accelerator there is no such device
 * to report, and 0 means "unknown", not "empty". */
int64_t ionic_mlx_device_capacity(int64_t p) {
    return p == IONIC_POOL_CPU ? host_ram_bytes() : 0;
}
/* No ionic_mlx_pool_capacity stub is needed here: capacity is a language-level
 * fact, so it lives outside the MLX conditional with ionic_pool_set_capacity and
 * answers correctly on every platform. A program that declares `vram` can read
 * it back even where the backend is absent. */
int64_t ionic_mlx_pool_count(void) { return IONIC_POOL_COUNT; }
int64_t ionic_mlx_pools_unified(void) { return 0; }

/* ── Construction ─────────────────────────────────────────────────────────── */
void *ionic_mlx_zeros(void *shape, int64_t dt)               { (void)shape; (void)dt; mlx_unavailable(); return NULL; }
void *ionic_mlx_ones(void *shape, int64_t dt)                { (void)shape; (void)dt; mlx_unavailable(); return NULL; }
void *ionic_mlx_full(void *shape, int64_t v, int64_t dt)     { (void)shape; (void)v; (void)dt; mlx_unavailable(); return NULL; }
void *ionic_mlx_arange(int64_t a, int64_t b, int64_t c, int64_t dt) { (void)a;(void)b;(void)c;(void)dt; mlx_unavailable(); return NULL; }
void *ionic_mlx_eye(int64_t n, int64_t m, int64_t dt)        { (void)n; (void)m; (void)dt; mlx_unavailable(); return NULL; }
void *ionic_mlx_random_normal(void *shape, int64_t l, int64_t s, int64_t dt)  { (void)shape;(void)l;(void)s;(void)dt; mlx_unavailable(); return NULL; }
void *ionic_mlx_random_uniform(void *shape, int64_t lo, int64_t hi, int64_t dt) { (void)shape;(void)lo;(void)hi;(void)dt; mlx_unavailable(); return NULL; }
void *ionic_mlx_from_array(void *flat, void *shape, int64_t dt) { (void)flat; (void)shape; (void)dt; mlx_unavailable(); return NULL; }

/* ── Elementwise / linear algebra ─────────────────────────────────────────── */
void *ionic_mlx_add(void *a, void *b)          { (void)a; (void)b; mlx_unavailable(); return NULL; }
void *ionic_mlx_subtract(void *a, void *b)     { (void)a; (void)b; mlx_unavailable(); return NULL; }
void *ionic_mlx_multiply(void *a, void *b)     { (void)a; (void)b; mlx_unavailable(); return NULL; }
void *ionic_mlx_divide(void *a, void *b)       { (void)a; (void)b; mlx_unavailable(); return NULL; }
void *ionic_mlx_power(void *a, void *b)        { (void)a; (void)b; mlx_unavailable(); return NULL; }
void *ionic_mlx_maximum(void *a, void *b)      { (void)a; (void)b; mlx_unavailable(); return NULL; }
void *ionic_mlx_minimum(void *a, void *b)      { (void)a; (void)b; mlx_unavailable(); return NULL; }
void *ionic_mlx_matmul(void *a, void *b)       { (void)a; (void)b; mlx_unavailable(); return NULL; }
void *ionic_mlx_concatenate(void *a, void *b, int64_t ax) { (void)a; (void)b; (void)ax; mlx_unavailable(); return NULL; }

void *ionic_mlx_negative(void *h)   { (void)h; mlx_unavailable(); return NULL; }
void *ionic_mlx_square(void *h)     { (void)h; mlx_unavailable(); return NULL; }
void *ionic_mlx_sqrt(void *h)       { (void)h; mlx_unavailable(); return NULL; }
void *ionic_mlx_exp(void *h)        { (void)h; mlx_unavailable(); return NULL; }
void *ionic_mlx_log(void *h)        { (void)h; mlx_unavailable(); return NULL; }
void *ionic_mlx_abs(void *h)        { (void)h; mlx_unavailable(); return NULL; }
void *ionic_mlx_tanh(void *h)       { (void)h; mlx_unavailable(); return NULL; }
void *ionic_mlx_erf(void *h)        { (void)h; mlx_unavailable(); return NULL; }
void *ionic_mlx_contiguous(void *h) { (void)h; mlx_unavailable(); return NULL; }

/* ── Reductions ───────────────────────────────────────────────────────────── */
void *ionic_mlx_sum(void *h, int64_t kd)   { (void)h; (void)kd; mlx_unavailable(); return NULL; }
void *ionic_mlx_mean(void *h, int64_t kd)  { (void)h; (void)kd; mlx_unavailable(); return NULL; }
void *ionic_mlx_max(void *h, int64_t kd)   { (void)h; (void)kd; mlx_unavailable(); return NULL; }
void *ionic_mlx_min(void *h, int64_t kd)   { (void)h; (void)kd; mlx_unavailable(); return NULL; }
void *ionic_mlx_sum_axis(void *h, int64_t ax, int64_t kd)  { (void)h;(void)ax;(void)kd; mlx_unavailable(); return NULL; }
void *ionic_mlx_mean_axis(void *h, int64_t ax, int64_t kd) { (void)h;(void)ax;(void)kd; mlx_unavailable(); return NULL; }
void *ionic_mlx_argmax(void *h, int64_t ax, int64_t kd)    { (void)h;(void)ax;(void)kd; mlx_unavailable(); return NULL; }
void *ionic_mlx_argpartition(void *h, int64_t k, int64_t ax) { (void)h;(void)k;(void)ax; mlx_unavailable(); return NULL; }
void *ionic_mlx_softmax(void *h, int64_t ax)      { (void)h; (void)ax; mlx_unavailable(); return NULL; }
void *ionic_mlx_log_softmax(void *h, int64_t ax)  { (void)h; (void)ax; mlx_unavailable(); return NULL; }

/* ── Shape ────────────────────────────────────────────────────────────────── */
void *ionic_mlx_reshape(void *h, void *shape)   { (void)h; (void)shape; mlx_unavailable(); return NULL; }
void *ionic_mlx_transpose(void *h, void *axes)  { (void)h; (void)axes; mlx_unavailable(); return NULL; }
void *ionic_mlx_astype(void *h, int64_t dt)     { (void)h; (void)dt; mlx_unavailable(); return NULL; }
void *ionic_mlx_slice(void *h, int64_t a, int64_t b, int64_t ax) { (void)h;(void)a;(void)b;(void)ax; mlx_unavailable(); return NULL; }
void *ionic_mlx_take(void *h, void *idx, int64_t ax) { (void)h; (void)idx; (void)ax; mlx_unavailable(); return NULL; }
void *ionic_mlx_take_along_axis(void *h, void *ix, int64_t ax) { (void)h; (void)ix; (void)ax; mlx_unavailable(); return NULL; }

/* ── NN primitives ────────────────────────────────────────────────────────── */
void *ionic_mlx_sdpa(void *q, void *k, void *v, int64_t sc, int64_t causal) {
    (void)q; (void)k; (void)v; (void)sc; (void)causal; mlx_unavailable(); return NULL;
}
void *ionic_mlx_rms_norm(void *h, void *w, int64_t eps)          { (void)h;(void)w;(void)eps; mlx_unavailable(); return NULL; }
void *ionic_mlx_layer_norm(void *h, void *w, void *b, int64_t eps) { (void)h;(void)w;(void)b;(void)eps; mlx_unavailable(); return NULL; }
void *ionic_mlx_rope(void *h, int64_t d, int64_t base, int64_t trad, int64_t off) {
    (void)h; (void)d; (void)base; (void)trad; (void)off; mlx_unavailable(); return NULL;
}

/* ── Safetensors ──────────────────────────────────────────────────────────── */
void      *ionic_mlx_load_safetensors(const char *path) { (void)path; mlx_unavailable(); return NULL; }
void       ionic_mlx_weights_free(void *h)              { (void)h; }
int64_t    ionic_mlx_weights_count(void *h)             { (void)h; return -1; }
void      *ionic_mlx_weights_at(void *h, int64_t i)     { (void)h; (void)i; return NULL; }
char       *ionic_mlx_weights_key_at(void *h, int64_t i) { (void)h; (void)i; return rt_empty_str(); }
void      *ionic_mlx_weights_get(void *h, const char *n) { (void)h; (void)n; return NULL; }
int64_t    ionic_mlx_save_safetensors(void *h, const char *p, const char *k) {
    (void)h; (void)p; (void)k; return -1;
}

#endif /* IONIC_MLX_ACTIVE */


/* ── Fused-kernel API: non-backend stubs ────────────────────────────────────
 * These exist so a program that uses the custom-kernel entry points still
 * *links* on a platform without MLX; each reports itself unavailable at run
 * time. The `ionic_now_ns` half is the deliberate exception — a benchmark
 * harness has to time correctly on a machine with no GPU, or the "backend
 * absent" path is unmeasurable.
 *
 * NOTE the #if: the real definitions above already exist when the backend is
 * compiled in, so these are only compiled on the other side. They were
 * previously unconditional and every Ionic program that linked MLX failed with
 * "redefinition of ionic_mlx_kernel_new".
 */
#if !IONIC_MLX_ACTIVE

static void mlx_kernel_unavailable(void) {
    static int warned = 0;
    if (warned) return;
    warned = 1;
    fprintf(stderr, "[ionic/mlx] custom Metal kernels need the MLX backend "
                    "(Apple silicon + mlx-c)\n");
}

int64_t ionic_mlx_kernel_new(const char *n, const char *i, const char *o,
                             const char *b, const char *h) {
    (void)n; (void)i; (void)o; (void)b; (void)h;
    mlx_kernel_unavailable(); return 0;
}
int64_t ionic_mlx_kernel_set_output(void *h, void *sh, int64_t dt) {
    (void)h; (void)sh; (void)dt; mlx_kernel_unavailable(); return -1;
}
void   *ionic_mlx_kernel_apply(void *h, void *t, int64_t g, int64_t tg) {
    (void)h; (void)t; (void)g; (void)tg; mlx_kernel_unavailable(); return NULL;
}
void    ionic_mlx_kernel_free(void *h) { (void)h; }
int64_t ionic_mlx_eval_many(void *t) {
    (void)t; mlx_kernel_unavailable(); return -1;
}
void   *ionic_mlx_quantize_2bit(void *w, int64_t dout, int64_t din, int64_t g) {
    (void)w; (void)dout; (void)din; (void)g; mlx_kernel_unavailable(); return NULL;
}
void   *ionic_mlx_dequantize_2bit(void *c, void *s, void *z,
                                  int64_t dout, int64_t din, int64_t g) {
    (void)c; (void)s; (void)z; (void)dout; (void)din; (void)g;
    mlx_kernel_unavailable(); return NULL;
}
void   *ionic_mlx_quantize_3bit(void *w, int64_t dout, int64_t din, int64_t g) {
    (void)w; (void)dout; (void)din; (void)g; mlx_kernel_unavailable(); return NULL;
}
void   *ionic_mlx_dequantize_3bit(void *c, void *s, void *z,
                                  int64_t dout, int64_t din, int64_t g) {
    (void)c; (void)s; (void)z; (void)dout; (void)din; (void)g;
    mlx_kernel_unavailable(); return NULL;
}
void   *ionic_mlx_quantize_3bit_super(void *w, int64_t dout, int64_t din) {
    (void)w; (void)dout; (void)din; mlx_kernel_unavailable(); return NULL;
}
void   *ionic_mlx_dequantize_3bit_super(void *b, int64_t dout, int64_t din) {
    (void)b; (void)dout; (void)din; mlx_kernel_unavailable(); return NULL;
}
void   *ionic_mlx_quantize_awq_lowrank(void *w, void *xs, int64_t dout,
                                       int64_t din, int64_t g, int64_t r,
                                       int64_t b, int64_t a) {
    (void)w; (void)xs; (void)dout; (void)din; (void)g; (void)r; (void)b; (void)a;
    mlx_kernel_unavailable(); return NULL;
}
void   *ionic_mlx_awq_scale_input(void *x, void *s) {
    (void)s; return x;   /* identity: no scales exist without a backend */
}

/* MLX's native quantisation surface. Same "present but unavailable" contract as
 * everything else here, so a program that names these still links on a platform
 * without MLX and reports at runtime instead of failing to link. */
void   *ionic_mlx_quantize(void *w, int64_t gs, int64_t bits, const char *mode) {
    (void)w; (void)gs; (void)bits; (void)mode; mlx_kernel_unavailable(); return NULL;
}
void   *ionic_mlx_dequantize(void *w, void *sc, void *bi,
                             int64_t gs, int64_t bits, const char *mode, int64_t dt) {
    (void)w; (void)sc; (void)bi; (void)gs; (void)bits; (void)mode; (void)dt;
    mlx_kernel_unavailable(); return NULL;
}
void   *ionic_mlx_quantized_matmul(void *x, void *w, void *sc, void *bi,
                                   int64_t tr, int64_t gs, int64_t bits, const char *mode) {
    (void)x; (void)w; (void)sc; (void)bi; (void)tr; (void)gs; (void)bits; (void)mode;
    mlx_kernel_unavailable(); return NULL;
}
void   *ionic_mlx_gather_mm(void *x, void *w, void *li, void *ri, int64_t sorted) {
    (void)x; (void)w; (void)li; (void)ri; (void)sorted;
    mlx_kernel_unavailable(); return NULL;
}
void   *ionic_mlx_gather_qmm(void *x, void *w, void *sc, void *bi,
                             void *li, void *ri, int64_t tr, int64_t gs,
                             int64_t bits, const char *mode, int64_t sorted) {
    (void)x; (void)w; (void)sc; (void)bi; (void)li; (void)ri;
    (void)tr; (void)gs; (void)bits; (void)mode; (void)sorted;
    mlx_kernel_unavailable(); return NULL;
}

#endif /* !IONIC_MLX_ACTIVE */

int64_t ionic_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}
