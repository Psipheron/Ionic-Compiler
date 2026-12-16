use std::collections::{HashMap, HashSet};
use crate::ast::*;

/// Struct layout: field names in order (all fields are i64-sized for simplicity in Phase 1)
#[derive(Debug, Clone)]
pub struct StructLayout {
    pub fields: Vec<(String, Type)>, // ordered field list
}

pub struct Codegen {
    out: String,
    reg: usize,
    slot_id: usize,                                 // unique alloca suffix
    str_lits: Vec<(String, usize)>,                 // (escaped, raw_byte_count)
    vars: Vec<HashMap<String, (String, Type)>>,     // name -> (alloca_ptr, type)
    fns: HashMap<String, (Vec<Type>, Type)>,
    /// Built-in signatures (currently the MLX surface). Shared with the checker
    /// via `semantic::mlx_builtins` so both phases agree on return types.
    builtins: HashMap<String, (Vec<Type>, Type)>,
    structs: HashMap<String, StructLayout>,
    current_fn_ret: Type,
    label: usize,
    // Break/continue target label stacks
    break_labels: Vec<String>,
    continue_labels: Vec<String>,
    // Top-level variable names declared as LLVM globals (accessible from functions)
    global_var_names: HashSet<String>,
}

impl Codegen {
    pub fn new() -> Self {
        Codegen {
            out: String::new(),
            reg: 0,
            slot_id: 0,
            str_lits: Vec::new(),
            vars: vec![HashMap::new()],
            fns: HashMap::new(),
            builtins: HashMap::new(),
            structs: HashMap::new(),
            current_fn_ret: Type::Void,
            label: 0,
            break_labels: Vec::new(),
            continue_labels: Vec::new(),
            global_var_names: HashSet::new(),
        }
    }

    fn fresh_slot(&mut self, name: &str) -> String {
        self.slot_id += 1;
        format!("%{}.s{}", name, self.slot_id)
    }

    // ── Output ────────────────────────────────────────────────────────────────

    fn emit(&mut self, line: &str) {
        self.out.push_str(line);
        self.out.push('\n');
    }

    fn fresh_reg(&mut self) -> String {
        self.reg += 1;
        format!("%r{}", self.reg)
    }

    fn fresh_label(&mut self) -> String {
        self.label += 1;
        format!("lbl{}", self.label)
    }

    fn intern_str(&mut self, s: &str) -> usize {
        let escaped = s
            .replace('\\', "\\5C")
            .replace('\n', "\\0A")
            .replace('\t', "\\09")
            .replace('"', "\\22");
        let bc = raw_byte_count(&escaped);
        self.str_lits.push((escaped, bc));
        self.str_lits.len() - 1
    }

    // ── Type system ───────────────────────────────────────────────────────────

    fn llvm_ty(ty: &Type) -> &'static str {
        match ty {
            Type::Int64 | Type::Bool => "i64",
            Type::Float64 => "double",
            Type::Str | Type::Array(_) | Type::Tensor(_) | Type::Model(_) | Type::Struct(_) => "ptr",
            Type::Void | Type::Unknown => "void",
        }
    }

    fn struct_field_offset(layout: &StructLayout, field: &str) -> Option<usize> {
        layout.fields.iter().position(|(f, _)| f == field)
    }

    fn struct_size(layout: &StructLayout) -> usize {
        layout.fields.len() // each field is 8 bytes (i64/ptr)
    }

    // ── Ptr ↔ i64 coercions for array element storage ────────────────────────
    //
    // An array's backing store is `i64` slots whatever the element type, so
    // every value that goes in or comes out has to be converted at the boundary.
    // Three kinds need it: pointers (ptrtoint/inttoptr), and floats, whose bit
    // pattern travels in the slot (bitcast). Only integers need nothing.
    //
    // The float half was missing, and the failure was loud rather than silent
    // only by luck: `let a = [1.5, 2.5]` emitted
    // `call void @ionic_array_push(ptr %r1, i64 1.50000000000000000)`, which
    // clang rejects with "floating point constant invalid for type". The same
    // omission on the way back out would have been worse — `let d = a[0]` for a
    // `[float64]` yields the i64 slot loaded straight into a `double` slot,
    // which is a type error clang happens to report. A float array therefore
    // did not work at all on this backend, which is why five stdlib statistics
    // functions failed to compile the moment they were written 0-based.

    fn is_ptr_ty(ty: &Type) -> bool {
        matches!(ty, Type::Str | Type::Array(_) | Type::Struct(_) | Type::Tensor(_) | Type::Model(_))
    }

    fn ptr_to_i64(&mut self, val: &str, ty: &Type) -> String {
        if Self::is_ptr_ty(ty) {
            let r = self.fresh_reg();
            self.emit(&format!("  {} = ptrtoint ptr {} to i64", r, val));
            r
        } else if *ty == Type::Float64 {
            let r = self.fresh_reg();
            self.emit(&format!("  {} = bitcast double {} to i64", r, val));
            r
        } else {
            val.to_string()
        }
    }

    fn i64_to_elem(&mut self, val: &str, ty: &Type) -> String {
        if Self::is_ptr_ty(ty) {
            let r = self.fresh_reg();
            self.emit(&format!("  {} = inttoptr i64 {} to ptr", r, val));
            r
        } else if *ty == Type::Float64 {
            let r = self.fresh_reg();
            self.emit(&format!("  {} = bitcast i64 {} to double", r, val));
            r
        } else {
            val.to_string()
        }
    }

    // ── Global variable type inference ───────────────────────────────────────
    // Returns (llvm_ty_str, zero_init_str, ast_Type) for a top-level variable.
    //
    // The final `_` arm returns `ptr`, so any initializer this match does not
    // recognise is declared as an LLVM *pointer*. `mut x = -1` is a
    // UnOp(Neg, IntLit), not an IntLit, so it became `ptr` — and every later
    // `x >= 0` then emitted `icmp sge ptr %r1, 0`, which is not valid IR. The
    // whole module failed with "integer constant must have integer type",
    // reported at the comparison rather than at the declaration. That is what
    // stopped the Rust backend from compiling the self-hosted sources
    // (`mut cur_ret_slot = -1` in src/codegen/native.ionic).
    //
    // Stripping unary operators before matching covers the constant expressions
    // that appear here. Anything still unrecognised keeps the old `ptr`
    // default, which is what every non-numeric global relies on.
    fn infer_global_ty(init: &Expr) -> (&'static str, String, Type) {
        // Peel operators that preserve both the value's type and its constness.
        fn strip(init: &Expr) -> &Expr {
            match init {
                Expr::UnOp { op: UnOp::Neg | UnOp::BitNot, expr } => strip(expr),
                other => other,
            }
        }

        match strip(init) {
            Expr::IntLit(n)   => ("i64",  n.to_string(),    Type::Int64),
            Expr::BoolLit(b)  => ("i64",  if *b {"1"} else {"0"}.to_string(), Type::Int64),
            Expr::FloatLit(f) => ("double", format!("{:.17e}", f), Type::Float64),
            Expr::StringLit(_) => ("ptr", "null".to_string(), Type::Str),
            Expr::ArrayLit(elems) => {
                let inner = match elems.first() {
                    Some(Expr::IntLit(_)) | Some(Expr::BoolLit(_)) => Type::Int64,
                    Some(Expr::FloatLit(_)) => Type::Float64,
                    Some(Expr::StringLit(_)) => Type::Str,
                    _ => Type::Int64, // conservative default
                };
                ("ptr", "null".to_string(), Type::Array(Box::new(inner)))
            }
            // A struct literal is a pointer at the LLVM level, but its *type* has
            // to stay `Struct` rather than falling through to the `Str` default.
            // The fallback is what made `let t = T { ... };` a global: the
            // pre-pass declared `t` as `Str`, so inside any function `t.a` hit the
            // `FieldAccess` arm with a `Str` receiver, skipped the struct branch,
            // and produced the literal `0`. Only the top-level scope recovered the
            // real type, because `emit_stmt` refreshes it after storing the value.
            Expr::StructLit { name, .. } => ("ptr", "null".to_string(), Type::Struct(name.clone())),
            _ => ("ptr", "null".to_string(), Type::Str),
        }
    }

    // ── Scope helpers ─────────────────────────────────────────────────────────

    fn push_scope(&mut self) { self.vars.push(HashMap::new()); }
    fn pop_scope(&mut self)  { self.vars.pop(); }

    fn declare_var(&mut self, name: &str, slot: String, ty: Type) {
        if let Some(scope) = self.vars.last_mut() {
            scope.insert(name.to_string(), (slot, ty));
        }
    }

    fn lookup_var(&self, name: &str) -> Option<(String, Type)> {
        for scope in self.vars.iter().rev() {
            if let Some(v) = scope.get(name) {
                return Some(v.clone());
            }
        }
        None
    }

    // ── Public entry ──────────────────────────────────────────────────────────

    pub fn generate(&mut self, program: &Program) -> String {
        // Register struct layouts
        for s in &program.structs {
            let fields: Vec<(String, Type)> = s.fields.iter()
                .map(|f| (f.name.clone(), f.ty.to_type()))
                .collect();
            self.structs.insert(s.name.clone(), StructLayout { fields });
        }

        crate::semantic::mlx_builtins(&mut self.builtins);

        // Register function signatures
        for f in &program.fns {
            let pt: Vec<Type> = f.params.iter().map(|p| p.ty.to_type()).collect();
            self.fns.insert(f.name.clone(), (pt, f.ret_ty.to_type()));
        }

        self.emit("; Ionic compiled output — LLVM 15+ opaque pointers");
        // Taken from the crate's VERSION rather than written out, so the banner
        // cannot disagree with `--version`. It was a literal until the 0.3.0
        // bump, and it was the one copy scripts/cli_check.sh did not read.
        self.emit(&format!("; Generated by ionic v{}", crate::VERSION));
        self.emit("");

        // `print` / `println` route through the C runtime so there is one
        // definition of the newline rule. `ionic_print` uses fputs (no newline),
        // `ionic_println` uses puts (newline); the *_int64 / *_float64 variants
        // format the value. These are what the native backend calls, so both
        // compilers now print the same bytes.
        self.emit("declare i64  @ionic_print(ptr)");
        self.emit("declare i64  @ionic_print_int64(i64)");
        self.emit("declare i64  @ionic_print_float64(i64)");
        self.emit("declare i64  @ionic_println(ptr)");
        self.emit("declare i64  @ionic_println_int64(i64)");
        self.emit("declare i64  @ionic_println_float64(i64)");
        self.emit("");

        // External declarations
        self.emit("declare ptr  @malloc(i64)");
        self.emit("declare void @free(ptr)");
        self.emit("declare ptr  @realloc(ptr, i64)");
        self.emit("declare ptr  @memcpy(ptr, ptr, i64)");
        self.emit("declare i64  @strlen(ptr)");
        self.emit("declare ptr  @strcat(ptr, ptr)");
        self.emit("declare ptr  @strcpy(ptr, ptr)");
        self.emit("declare i32  @strcmp(ptr, ptr)");
        self.emit("declare ptr  @strdup(ptr)");
        self.emit("declare i32  @sprintf(ptr, ptr, ...)");
        self.emit("declare i32  @snprintf(ptr, i64, ptr, ...)"); // size_t ABI issues; use sprintf where possible
        self.emit("declare double @sqrt(double)");
        self.emit("declare double @fabs(double)");
        self.emit("declare void @exit(i32)");
        // File I/O
        self.emit("declare ptr  @fopen(ptr, ptr)");
        self.emit("declare i32  @fclose(ptr)");
        self.emit("declare ptr  @fgets(ptr, i32, ptr)");
        self.emit("declare i32  @fputs(ptr, ptr)");
        self.emit("declare i32  @feof(ptr)");
        self.emit("declare i32  @fseek(ptr, i64, i32)");
        self.emit("declare i64  @ftell(ptr)");
        self.emit("declare i64  @fread(ptr, i64, i64, ptr)");
        // ML model runtime (ionic_model_runtime.c)
        self.emit("declare ptr  @ionic_load_model(ptr)");
        self.emit("declare ptr  @ionic_model_forward(ptr, ptr)");
        self.emit("declare void @ionic_model_free(ptr)");
        self.emit("declare ptr  @ionic_piper_forward(ptr, ptr, double, double, double)");
        self.emit("declare void @ionic_write_wav(ptr, ptr, i64, i64)");
        self.emit("declare ptr  @ionic_fgets_stdin(ptr, i32)");
        // MLX backend declarations, derived from the shared signature table so
        // a builtin added there is declared here automatically.
        let mut mlx_decls: Vec<String> = Vec::new();
        let mut mlx_names: Vec<String> = self.builtins.keys().cloned().collect();
        mlx_names.sort();
        for name in &mlx_names {
            let (params, ret) = &self.builtins[name];
            // `mlx_last_error` returns ptr, and a float64 return is actually an
            // i64 bit pattern that the caller bitcasts back to double.
            let lret = match ret {
                Type::Void => "void",
                Type::Str => "ptr",
                _ => "i64",
            };
            let plist: Vec<&str> = params.iter().map(|p| match p {
                // float64 crosses the FFI boundary as an IEEE-754 bit pattern in
                // a GP register (see the same note in ionic_model_runtime.c), so
                // the declaration must say i64, not double. Declaring `double`
                // would place the value in a D register while the C side reads
                // X — the call succeeds and silently returns garbage.
                Type::Float64 => "i64",
                Type::Str | Type::Array(_) | Type::Tensor(_) | Type::Model(_) => "ptr",
                _ => "i64",
            }).collect();
            mlx_decls.push(format!("declare {} @ionic_{}({})", lret, name, plist.join(", ")));
        }
        for d in &mlx_decls {
            self.emit(d);
        }
        self.emit("declare i64  @ionic_file_write_binary(ptr, ptr)");
        self.emit("declare i64  @ionic_file_write(ptr, ptr)");
        self.emit("declare i64  @ionic_file_size(ptr)");
        // Ionic's `file_exists` is "a regular file is here", not "the path
        // resolves". Defined in terms of ionic_file_size in the runtime so an
        // empty file and a directory are answered the same way the native
        // backend answers them.
        self.emit("declare i64  @ionic_file_exists(ptr)");
        self.emit("declare i64  @ionic_arr_reset(ptr)");
        // Transfers between memory pools. Unlike the mlx_* surface these are not
        // in the builtin signature table — Ionic spells them as methods
        // (`.toGpu()` / `.toCpu()`), so nothing derives their declarations.
        self.emit("declare ptr  @ionic_mlx_to_gpu(ptr)");
        self.emit("declare ptr  @ionic_mlx_to_cpu(ptr)");
        self.emit("declare i64  @str_to_float64_bits(ptr)");  // float literal parser helper
        // IEEE-754 bit-pattern float helpers (used by the self-hosted optimizer
        // for compile-time float folding); defined unprefixed in the runtime C.
        self.emit("declare i64  @fadd_bits(i64, i64)");
        self.emit("declare i64  @fsub_bits(i64, i64)");
        self.emit("declare i64  @fmul_bits(i64, i64)");
        self.emit("declare i64  @fdiv_bits(i64, i64)");
        self.emit("declare i64  @sqrt_bits(i64)");
        self.emit("declare i64  @fabs_bits(i64)");
        self.emit("declare i64  @floor_bits(i64)");
        self.emit("declare i64  @ceil_bits(i64)");
        self.emit("declare i64  @pow_bits(i64, i64)");
        self.emit("declare i64  @int_to_fbits(i64)");
        // System runtime
        self.emit("declare void @ionic_runtime_init(i32, ptr)");
        self.emit("declare ptr  @ionic_get_arg(i64)");
        self.emit("declare i64  @ionic_cpu_core_count()");
        self.emit("declare i64  @ionic_system(ptr)");
        // String / system builtins used by the self-hosted compiler sources.
        // These map plain Ionic names onto their ionic_* runtime symbols.
        self.emit("declare ptr  @ionic_getenv(ptr)");
        self.emit("declare ptr  @ionic_read_line()");
        self.emit("declare ptr  @ionic_str_slice(ptr, i64, i64)");
        self.emit("declare ptr  @ionic_str_replace(ptr, ptr, ptr)");
        self.emit("declare i64  @ionic_str_contains(ptr, ptr)");
        self.emit("declare i64  @ionic_str_starts_with(ptr, ptr)");
        self.emit("declare i64  @ionic_str_ends_with(ptr, ptr)");
        // ionic_format takes the format string plus up to seven variadic string
        // arguments. The declaration has to spell them out: with `(ptr)` alone,
        // LLVM lets the extra arguments through but the call is to a symbol the
        // runtime defines with a different prototype, and `format` had no arm in
        // emit_call at all, so programs using it referenced a bare `@format`.
        self.emit("declare ptr  @ionic_format(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr)");
        self.emit("declare i64  @ionic_str_to_int64(ptr)");
        self.emit("declare i64  @ionic_str_hash(ptr)");
        self.emit("declare i64  @ionic_target_is_linux()");
        self.emit("declare double @ionic_pow(double, double)");
        self.emit("declare double @ionic_floor(double)");
        self.emit("declare double @ionic_ceil(double)");
        self.emit("");

        // Emit Ionic runtime helpers
        self.emit_runtime_helpers();

        // Emit struct type aliases (opaque, all fields are i64)
        let struct_names: Vec<(String, usize)> = self.structs
            .iter()
            .map(|(n, l)| (n.clone(), Self::struct_size(l)))
            .collect();
        for (name, size) in &struct_names {
            // Each field is 8 bytes
            self.emit(&format!(
                "; struct {} : {} fields ({} bytes)",
                name, size, size * 8
            ));
        }
        if !struct_names.is_empty() { self.emit(""); }

        // Pre-emit ALL top-level let/mut variables as LLVM globals so that function
        // bodies can read and write them.  Scalars get their compile-time value;
        // everything else is null-initialized and runtime-assigned in main().
        let mut had_globals = false;
        for stmt in &program.top_level {
            if let Stmt::Let { mutable, name, ty: _, init, hw: _ } = stmt {
                let (llty, zero_init, var_ty) = Self::infer_global_ty(init);
                let vis = if !mutable && llty == "i64" { "private global" } else { "global" };
                self.emit(&format!("@{} = {} {} {}, align 8", name, vis, llty, zero_init));
                self.declare_var(name, format!("@{}", name), var_ty);
                self.global_var_names.insert(name.clone());
                had_globals = true;
            }
        }
        if had_globals { self.emit(""); }

        let has_user_main = program.fns.iter()
            .any(|f| f.name == "main" && f.params.is_empty());

        let fns: Vec<FnDef> = program.fns.clone();
        for f in &fns {
            self.emit_fn(f);
        }

        let top: Vec<Stmt> = program.top_level.clone();
        self.emit_main(&top, has_user_main);

        // Flush interned string literals
        let lits = self.str_lits.clone();
        for (i, (escaped, bc)) in lits.iter().enumerate() {
            self.emit(&format!(
                "@str{} = private constant [{} x i8] c\"{}\\00\"",
                i, bc + 1, escaped
            ));
        }

        self.out.clone()
    }

    fn emit_runtime_helpers(&mut self) {
        // Array layout: 24-byte header [len:i64][cap:i64][data_ptr:ptr] + separate data heap.
        // Keeping the header address stable lets push realloc data without invalidating callers.
        self.emit("; --- Ionic runtime: dynamic array ---");
        self.emit("define ptr @ionic_array_new(i64 %elem_size, i64 %cap) {");
        self.emit("entry:");
        self.emit("  %hdr = call ptr @malloc(i64 24)");       // 3 x i64 header
        self.emit("  %data_size = mul i64 %elem_size, %cap");
        self.emit("  %data = call ptr @malloc(i64 %data_size)");
        self.emit("  store i64 0, ptr %hdr, align 8");                        // len = 0
        self.emit("  %cap_f = getelementptr i64, ptr %hdr, i64 1");
        self.emit("  store i64 %cap, ptr %cap_f, align 8");                   // cap
        self.emit("  %dat_f = getelementptr i64, ptr %hdr, i64 2");
        self.emit("  store ptr %data, ptr %dat_f, align 8");                  // data_ptr
        self.emit("  ret ptr %hdr");
        self.emit("}");
        self.emit("");

        self.emit("define i64 @ionic_array_len(ptr %arr) {");
        self.emit("entry:");
        self.emit("  %len = load i64, ptr %arr, align 8");
        self.emit("  ret i64 %len");
        self.emit("}");
        self.emit("");

        self.emit("define i64 @ionic_array_get(ptr %arr, i64 %idx) {");
        self.emit("entry:");
        self.emit("  %dat_f = getelementptr i64, ptr %arr, i64 2");
        self.emit("  %dp = load ptr, ptr %dat_f, align 8");
        self.emit("  %ep = getelementptr i64, ptr %dp, i64 %idx");
        self.emit("  %val = load i64, ptr %ep, align 8");
        self.emit("  ret i64 %val");
        self.emit("}");
        self.emit("");

        self.emit("define void @ionic_array_set(ptr %arr, i64 %idx, i64 %val) {");
        self.emit("entry:");
        self.emit("  %dat_f = getelementptr i64, ptr %arr, i64 2");
        self.emit("  %dp = load ptr, ptr %dat_f, align 8");
        self.emit("  %ep = getelementptr i64, ptr %dp, i64 %idx");
        self.emit("  store i64 %val, ptr %ep, align 8");
        self.emit("  ret void");
        self.emit("}");
        self.emit("");

        // push: doubles capacity via realloc when full; header address is stable.
        self.emit("define void @ionic_array_push(ptr %arr, i64 %val) {");
        self.emit("entry:");
        self.emit("  %len     = load i64, ptr %arr, align 8");
        self.emit("  %cap_f   = getelementptr i64, ptr %arr, i64 1");
        self.emit("  %cap     = load i64, ptr %cap_f, align 8");
        self.emit("  %dat_f   = getelementptr i64, ptr %arr, i64 2");
        self.emit("  %dp      = load ptr, ptr %dat_f, align 8");
        self.emit("  %full    = icmp sge i64 %len, %cap");
        self.emit("  br i1 %full, label %grow, label %store");
        self.emit("grow:");
        self.emit("  %new_cap  = mul i64 %cap, 2");
        self.emit("  %new_sz   = mul i64 %new_cap, 8");
        self.emit("  %new_dp   = call ptr @realloc(ptr %dp, i64 %new_sz)");
        self.emit("  store i64 %new_cap, ptr %cap_f, align 8");
        self.emit("  store ptr %new_dp, ptr %dat_f, align 8");
        self.emit("  br label %store");
        self.emit("store:");
        self.emit("  %cur_dp  = load ptr, ptr %dat_f, align 8");
        self.emit("  %ep      = getelementptr i64, ptr %cur_dp, i64 %len");
        self.emit("  store i64 %val, ptr %ep, align 8");
        self.emit("  %nlen    = add i64 %len, 1");
        self.emit("  store i64 %nlen, ptr %arr, align 8");
        self.emit("  ret void");
        self.emit("}");
        self.emit("");

        // ── String producers: DELEGATED TO THE C RUNTIME ─────────────────────
        //
        // These five were defined here in IR, each with a raw malloc. That was
        // harmless while nothing read a refcount header — but the moment step 4
        // stage 2 emits a release, an IR-built string would be released eight
        // bytes before the start of a plain malloc block.
        //
        // Re-deriving the header arithmetic in IR was the alternative and was
        // rejected: two copies of one layout is how these two builds drifted in
        // the first place. `ionic_float64_to_str` already proved it — the IR
        // version here formatted with "%lf" and returned 2.500000 while the C
        // runtime formatted with "%g" and returned 2.5, so the same program
        // printed differently depending on which compiler built it.
        //
        // So the IR now only *declares* these, and the calls resolve to the C
        // definitions. Those are marked __attribute__((weak)) precisely so an IR
        // definition could override them; with no override present the weak
        // definition is used. One implementation, one header layout.
        //
        // `ionic_float64_to_str` takes an i64 *bit pattern*, not a double: every
        // float builtin in this runtime passes floats in GP registers (see the
        // note in src/ionic_model_runtime.c), so the call site bitcasts.
        //
        // The runtime object is always linked (src/main.rs), which is what makes
        // this link. See docs/memory-model.md §8 step 4.
        self.emit("declare ptr  @ionic_str_concat(ptr, ptr)");
        self.emit("declare ptr  @ionic_int64_to_str(i64)");
        self.emit("declare ptr  @ionic_float64_to_str(i64)");
        self.emit("declare ptr  @ionic_char_to_str(i64)");
        self.emit("declare ptr  @ionic_file_read(ptr)");
        // Bulk join (memory-model step 3). Without this arm the call fell
        // through to the user-function path and emitted `@str_join`, which no
        // declaration defines — so the Rust bootstrap could not compile the
        // self-hosted sources at all once they started calling `str_join`.
        self.emit("declare ptr  @ionic_str_join(ptr, i64, i64, ptr)");
        self.emit("");

        // File-mode constants. `file_open_read` and `file_open_write` still open
        // streams in IR (they are not string producers, so the refcount question
        // does not reach them), and they reference these globals. `file_write`
        // no longer needs `@mode_w`: it delegates to ionic_file_write, which
        // returns the status rather than the constant 1 the IR version did.
        self.emit("@mode_r = private constant [2 x i8] c\"r\\00\"");
        self.emit("@mode_w = private constant [2 x i8] c\"w\\00\"");
        self.emit("");
    }

    fn emit_fn(&mut self, f: &FnDef) {
        self.reg = 0;
        self.label = 0;
        self.slot_id = 0;
        self.push_scope();
        self.current_fn_ret = f.ret_ty.to_type();

        let params_ir: Vec<String> = f.params.iter().map(|p| {
            let llty = Self::llvm_ty(&p.ty.to_type());
            // Bool params come in as i64 at the boundary for simplicity
            format!("{} %{}", llty, p.name)
        }).collect();

        // Rename user's `fn main()` to avoid collision with the runtime wrapper @main
        let is_user_main = f.name == "main" && f.params.is_empty();
        let emit_name = if is_user_main {
            "ionic_user_main".to_string()
        } else {
            f.name.clone()
        };

        // The wrapper in emit_main calls this as `i64 @ionic_user_main()`, so the
        // definition has to agree. It did not: a `fn main()` with no return type
        // was emitted as `define void @ionic_user_main()` and then called as an
        // i64 function, so every program built by this backend returned whatever
        // happened to be in X0 — `fn main() { println(7); }` printed 7 and exited
        // 2. Programs written as `fn main() -> int64` were unaffected, which is
        // why this survived: the examples that are checked here all return a
        // value, and the smoke tests compare stdout rather than status.
        let ret_ty = f.ret_ty.to_type();
        let ret_llvm = if is_user_main { "i64" } else { Self::llvm_ty(&ret_ty) };

        // Emit hw placement metadata as IR comment on the function
        if let Some(hw) = &f.hw {
            self.emit(&format!("  {}", hw.ir_comment()));
        }
        self.emit(&format!("define {} @{}({}) {{", ret_llvm, emit_name, params_ir.join(", ")));
        self.emit("entry:");

        for p in &f.params {
            let ty = p.ty.to_type();
            let llty = Self::llvm_ty(&ty);
            let slot = self.fresh_slot(&p.name);
            self.emit(&format!("  {} = alloca {}, align 8", slot, llty));
            self.emit(&format!("  store {} %{}, ptr {}, align 8", llty, p.name, slot));
            self.declare_var(&p.name, slot, ty);
        }

        // Body. A user `main` declared `-> int64` returns from its own `return`;
        // one declared without a return type has to fall through with a value,
        // because the wrapper reads i64 out of it. Returning 0 is the same
        // implicit-return-0 the native backend emits.
        for stmt in &f.body.clone() {
            self.emit_stmt(stmt);
        }

        if is_user_main {
            self.emit("  ret i64 0");
        } else if ret_ty == Type::Void {
            self.emit("  ret void");
        }
        self.emit("}");
        self.emit("");
        self.pop_scope();
    }

    fn emit_main(&mut self, stmts: &[Stmt], has_user_main: bool) {
        self.reg = 0;
        self.label = 0;
        self.slot_id = 0;
        self.current_fn_ret = Type::Void;
        self.emit("define i32 @main(i32 %_argc, ptr %_argv) {");
        self.emit("entry:");
        self.emit("  call void @ionic_runtime_init(i32 %_argc, ptr %_argv)");
        for stmt in stmts {
            self.emit_stmt(stmt);
        }
        if has_user_main {
            self.emit("  %_exit = call i64 @ionic_user_main()");
            self.emit("  %_exit32 = trunc i64 %_exit to i32");
            self.emit("  ret i32 %_exit32");
        } else {
            self.emit("  ret i32 0");
        }
        self.emit("}");
        self.emit("");
    }

    // ── Statement codegen ─────────────────────────────────────────────────────

    fn emit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let { mutable: _, name, ty, init, hw: _ } => {
                let (val, vty) = self.emit_expr(init);
                let resolved = ty.as_ref().map(|t| t.to_type()).unwrap_or_else(|| vty.clone());
                let llty = Self::llvm_ty(&resolved);
                if self.global_var_names.contains(name.as_str()) && self.vars.len() == 1 {
                    // Top-level (main scope) global: store init value into the LLVM global.
                    // Only applies at the outermost scope (vars.len()==1); function-local
                    // variables with the same name get their own alloca and shadow the global.
                    self.emit(&format!("  store {} {}, ptr @{}, align 8", llty, val, name));
                    // Refresh scope entry with the resolved (more precise) type.
                    self.declare_var(name, format!("@{}", name), resolved);
                } else {
                    let slot = self.fresh_slot(name);
                    self.emit(&format!("  {} = alloca {}, align 8", slot, llty));
                    self.emit(&format!("  store {} {}, ptr {}, align 8", llty, val, slot));
                    self.declare_var(name, slot, resolved);
                }
            }

            Stmt::Assign { target, value } => {
                let (val, vty) = self.emit_expr(value);
                let llty = Self::llvm_ty(&vty);
                match target {
                    AssignTarget::Ident(name) => {
                        if let Some((slot, _)) = self.lookup_var(name) {
                            self.emit(&format!("  store {} {}, ptr {}, align 8", llty, val, slot));
                        }
                    }
                    AssignTarget::Field(obj, field) => {
                        let (obj_val, obj_ty) = self.emit_expr(obj);
                        if let Type::Struct(sname) = &obj_ty {
                            if let Some(layout) = self.structs.get(sname).cloned() {
                                if let Some(idx) = Self::struct_field_offset(&layout, field) {
                                    let gep = self.fresh_reg();
                                    self.emit(&format!(
                                        "  {} = getelementptr i64, ptr {}, i64 {}",
                                        gep, obj_val, idx
                                    ));
                                    self.emit(&format!("  store {} {}, ptr {}, align 8", llty, val, gep));
                                }
                            }
                        }
                    }
                    AssignTarget::Index(obj, idx) => {
                        let (obj_val, _) = self.emit_expr(obj);
                        let (idx_val, _) = self.emit_expr(idx);
                        let i64_val = self.ptr_to_i64(&val, &vty);
                        self.emit(&format!(
                            "  call void @ionic_array_set(ptr {}, i64 {}, i64 {})",
                            obj_val, idx_val, i64_val
                        ));
                    }
                }
            }

            Stmt::ExprStmt(e) => { self.emit_expr(e); }

            Stmt::Return(expr) => {
                if let Some(e) = expr {
                    let (v, ty) = self.emit_expr(e);
                    self.emit(&format!("  ret {} {}", Self::llvm_ty(&ty), v));
                } else {
                    self.emit("  ret void");
                }
            }

            Stmt::If { cond, then_block, else_block } => {
                let (cond_v, cond_ty) = self.emit_expr(cond);
                // Condition might be i64 (bool as i64) — truncate to i1
                let cond_i1 = self.coerce_to_i1(&cond_v, &cond_ty);

                let then_lbl  = self.fresh_label();
                let merge_lbl = self.fresh_label();

                if else_block.is_some() {
                    let else_lbl = self.fresh_label();
                    self.emit(&format!("  br i1 {}, label %{}, label %{}", cond_i1, then_lbl, else_lbl));
                    self.emit(&format!("{}:", then_lbl));
                    self.push_scope();
                    for s in then_block { self.emit_stmt(s); }
                    self.pop_scope();
                    self.emit(&format!("  br label %{}", merge_lbl));
                    self.emit(&format!("{}:", else_lbl));
                    self.push_scope();
                    for s in else_block.as_ref().unwrap() { self.emit_stmt(s); }
                    self.pop_scope();
                    self.emit(&format!("  br label %{}", merge_lbl));
                } else {
                    self.emit(&format!("  br i1 {}, label %{}, label %{}", cond_i1, then_lbl, merge_lbl));
                    self.emit(&format!("{}:", then_lbl));
                    self.push_scope();
                    for s in then_block { self.emit_stmt(s); }
                    self.pop_scope();
                    self.emit(&format!("  br label %{}", merge_lbl));
                }
                self.emit(&format!("{}:", merge_lbl));
            }

            Stmt::While { cond, body } => {
                let cond_lbl = self.fresh_label();
                let body_lbl = self.fresh_label();
                let exit_lbl = self.fresh_label();

                self.break_labels.push(exit_lbl.clone());
                self.continue_labels.push(cond_lbl.clone());

                self.emit(&format!("  br label %{}", cond_lbl));
                self.emit(&format!("{}:", cond_lbl));
                let (cv, cty) = self.emit_expr(cond);
                let ci1 = self.coerce_to_i1(&cv, &cty);
                self.emit(&format!("  br i1 {}, label %{}, label %{}", ci1, body_lbl, exit_lbl));

                self.emit(&format!("{}:", body_lbl));
                self.push_scope();
                for s in body { self.emit_stmt(s); }
                self.pop_scope();
                self.emit(&format!("  br label %{}", cond_lbl));

                self.emit(&format!("{}:", exit_lbl));
                self.break_labels.pop();
                self.continue_labels.pop();
            }

            Stmt::For { var, start, end, body } => {
                let (sv, _) = self.emit_expr(start);
                let (ev, _) = self.emit_expr(end);

                let slot = self.fresh_slot(var);
                self.emit(&format!("  {} = alloca i64, align 8", slot));
                self.emit(&format!("  store i64 {}, ptr {}, align 8", sv, slot));

                let cond_lbl = self.fresh_label();
                let body_lbl = self.fresh_label();
                let incr_lbl = self.fresh_label();
                let exit_lbl = self.fresh_label();

                self.break_labels.push(exit_lbl.clone());
                self.continue_labels.push(incr_lbl.clone());

                self.emit(&format!("  br label %{}", cond_lbl));
                self.emit(&format!("{}:", cond_lbl));
                let cur = self.fresh_reg();
                self.emit(&format!("  {} = load i64, ptr {}, align 8", cur, slot));
                let cmp_i1 = self.fresh_reg();
                let cmp    = self.fresh_reg();
                self.emit(&format!("  {} = icmp slt i64 {}, {}", cmp_i1, cur, ev));
                self.emit(&format!("  {} = zext i1 {} to i64", cmp, cmp_i1));
                let br = self.fresh_reg();
                self.emit(&format!("  {} = trunc i64 {} to i1", br, cmp));
                self.emit(&format!("  br i1 {}, label %{}, label %{}", br, body_lbl, exit_lbl));

                self.emit(&format!("{}:", body_lbl));
                self.push_scope();
                self.declare_var(var, slot.clone(), Type::Int64);
                for s in body { self.emit_stmt(s); }
                self.pop_scope();
                self.emit(&format!("  br label %{}", incr_lbl));

                self.emit(&format!("{}:", incr_lbl));
                let cur2 = self.fresh_reg();
                let inc  = self.fresh_reg();
                self.emit(&format!("  {} = load i64, ptr {}, align 8", cur2, slot));
                self.emit(&format!("  {} = add i64 {}, 1", inc, cur2));
                self.emit(&format!("  store i64 {}, ptr {}, align 8", inc, slot));
                self.emit(&format!("  br label %{}", cond_lbl));

                self.emit(&format!("{}:", exit_lbl));
                self.break_labels.pop();
                self.continue_labels.pop();
            }

            Stmt::GpuBlock(body) => {
                self.emit("  ; === gpu block begin ===");
                self.push_scope();
                for s in body { self.emit_stmt(s); }
                self.pop_scope();
                self.emit("  ; === gpu block end ===");
            }

            Stmt::Break => {
                if let Some(lbl) = self.break_labels.last().cloned() {
                    self.emit(&format!("  br label %{}", lbl));
                    // Emit a dead block so LLVM doesn't complain about missing terminator
                    let dead = self.fresh_label();
                    self.emit(&format!("{}:", dead));
                }
            }

            Stmt::Continue => {
                if let Some(lbl) = self.continue_labels.last().cloned() {
                    self.emit(&format!("  br label %{}", lbl));
                    let dead = self.fresh_label();
                    self.emit(&format!("{}:", dead));
                }
            }

            Stmt::Import(_) => {}
        }
    }

    // ── Condition coercion ─────────────────────────────────────────────────────

    fn coerce_to_i1(&mut self, val: &str, ty: &Type) -> String {
        // All bools and ints are uniformly i64; truncate to i1 for branching
        let r = self.fresh_reg();
        self.emit(&format!("  {} = trunc i64 {} to i1", r, val));
        r
    }

    // ── Expression codegen ─────────────────────────────────────────────────────

    fn emit_expr(&mut self, expr: &Expr) -> (String, Type) {
        match expr {
            Expr::IntLit(n)    => (n.to_string(), Type::Int64),
            Expr::FloatLit(f)  => (format!("{:.17}", f), Type::Float64),
            Expr::BoolLit(b)   => (if *b { "1" } else { "0" }.to_string(), Type::Int64),

            Expr::StringLit(s) => {
                let idx = self.intern_str(s);
                let bc  = self.str_lits[idx].1;
                let reg = self.fresh_reg();
                self.emit(&format!(
                    "  {} = getelementptr [{} x i8], ptr @str{}, i32 0, i32 0",
                    reg, bc + 1, idx
                ));
                (reg, Type::Str)
            }

            Expr::Ident(name) => {
                if let Some((slot, ty)) = self.lookup_var(name) {
                    let llty = Self::llvm_ty(&ty);
                    if llty == "void" {
                        return ("0".to_string(), Type::Unknown);
                    }
                    let reg = self.fresh_reg();
                    self.emit(&format!("  {} = load {}, ptr {}, align 8", reg, llty, slot));
                    (reg, ty)
                } else {
                    (format!("0 ; undef:{}", name), Type::Unknown)
                }
            }

            Expr::BinOp { op, lhs, rhs } => {
                let (lv, lt) = self.emit_expr(lhs);
                let (rv, _rt) = self.emit_expr(rhs);
                let reg = self.fresh_reg();
                let is_float = lt == Type::Float64;
                let llty = Self::llvm_ty(&lt);

                let (instr, out_ty) = match op {
                    BinOp::Add   => (if is_float { format!("fadd {} {}, {}", llty, lv, rv) } else { format!("add {} {}, {}", llty, lv, rv) }, lt.clone()),
                    BinOp::Sub   => (if is_float { format!("fsub {} {}, {}", llty, lv, rv) } else { format!("sub {} {}, {}", llty, lv, rv) }, lt.clone()),
                    BinOp::Mul   => (if is_float { format!("fmul {} {}, {}", llty, lv, rv) } else { format!("mul {} {}, {}", llty, lv, rv) }, lt.clone()),
                    BinOp::Div   => (if is_float { format!("fdiv {} {}, {}", llty, lv, rv) } else { format!("sdiv {} {}, {}", llty, lv, rv) }, lt.clone()),
                    BinOp::Mod   => (if is_float { format!("frem {} {}, {}", llty, lv, rv) } else { format!("srem {} {}, {}", llty, lv, rv) }, lt.clone()),
                    // Comparisons: emit icmp (returns i1), then zext to i64
                    BinOp::EqEq  | BinOp::NotEq |
                    BinOp::Lt    | BinOp::Gt    |
                    BinOp::LtEq  | BinOp::GtEq  => {
                        let cmp_instr = match op {
                            BinOp::EqEq  => if is_float { format!("fcmp oeq {} {}, {}", llty, lv, rv) } else { format!("icmp eq {} {}, {}", llty, lv, rv) },
                            BinOp::NotEq => if is_float { format!("fcmp une {} {}, {}", llty, lv, rv) } else { format!("icmp ne {} {}, {}", llty, lv, rv) },
                            BinOp::Lt    => if is_float { format!("fcmp olt {} {}, {}", llty, lv, rv) } else { format!("icmp slt {} {}, {}", llty, lv, rv) },
                            BinOp::Gt    => if is_float { format!("fcmp ogt {} {}, {}", llty, lv, rv) } else { format!("icmp sgt {} {}, {}", llty, lv, rv) },
                            BinOp::LtEq  => if is_float { format!("fcmp ole {} {}, {}", llty, lv, rv) } else { format!("icmp sle {} {}, {}", llty, lv, rv) },
                            BinOp::GtEq  => if is_float { format!("fcmp oge {} {}, {}", llty, lv, rv) } else { format!("icmp sge {} {}, {}", llty, lv, rv) },
                            _ => unreachable!(),
                        };
                        // i1 result -> zext to i64 so everything stays uniformly i64
                        let i1_reg = self.fresh_reg();
                        self.emit(&format!("  {} = {}", i1_reg, cmp_instr));
                        self.emit(&format!("  {} = zext i1 {} to i64", reg, i1_reg));
                        return (reg, Type::Int64);
                    }
                    BinOp::And    => (format!("and i64 {}, {}", lv, rv), Type::Bool),
                    BinOp::Or     => (format!("or i64 {}, {}", lv, rv), Type::Bool),
                    BinOp::BitAnd => (format!("and i64 {}, {}", lv, rv), Type::Int64),
                    BinOp::BitOr  => (format!("or i64 {}, {}", lv, rv),  Type::Int64),
                    BinOp::BitXor => (format!("xor i64 {}, {}", lv, rv), Type::Int64),
                    BinOp::Shl    => (format!("shl i64 {}, {}", lv, rv),  Type::Int64),
                    BinOp::Shr    => (format!("ashr i64 {}, {}", lv, rv), Type::Int64),
                    _ => unreachable!(),
                };
                self.emit(&format!("  {} = {}", reg, instr));
                (reg, out_ty)
            }

            Expr::UnOp { op, expr } => {
                let (v, ty) = self.emit_expr(expr);
                let reg = self.fresh_reg();
                match op {
                    UnOp::Neg => {
                        if ty == Type::Float64 {
                            self.emit(&format!("  {} = fneg double {}", reg, v));
                        } else {
                            self.emit(&format!("  {} = sub i64 0, {}", reg, v));
                        }
                        (reg, ty)
                    }
                    UnOp::Not => {
                        self.emit(&format!("  {} = xor i64 {}, 1", reg, v));
                        (reg, Type::Bool)
                    }
                    UnOp::BitNot => {
                        self.emit(&format!("  {} = xor i64 {}, -1", reg, v));
                        (reg, Type::Int64)
                    }
                }
            }

            Expr::Call { callee, args } => {
                let arg_vals: Vec<(String, Type)> = args.iter().map(|a| self.emit_expr(a)).collect();
                self.emit_call(callee, &arg_vals)
            }

            Expr::MethodCall { obj, method, args } => {
                let (obj_val, obj_ty) = self.emit_expr(obj);
                let arg_vals: Vec<(String, Type)> = args.iter().map(|a| self.emit_expr(a)).collect();
                match (&obj_ty, method.as_str()) {
                    (Type::Array(_), "len") => {
                        let r = self.fresh_reg();
                        self.emit(&format!("  {} = call i64 @ionic_array_len(ptr {})", r, obj_val));
                        (r, Type::Int64)
                    }
                    (Type::Array(_), "push") => {
                        let (v, vt) = arg_vals[0].clone();
                        let i64_v = self.ptr_to_i64(&v, &vt);
                        self.emit(&format!("  call void @ionic_array_push(ptr {}, i64 {})", obj_val, i64_v));
                        ("0".to_string(), Type::Void)
                    }
                    (Type::Str, "len") => {
                        let r = self.fresh_reg();
                        self.emit(&format!("  {} = call i64 @strlen(ptr {})", r, obj_val));
                        (r, Type::Int64)
                    }
                    (Type::Model(hw), "forward") => {
                        let (tensor_v, _) = arg_vals.into_iter().next()
                            .unwrap_or_else(|| ("null".to_string(), Type::Unknown));
                        let r = self.fresh_reg();
                        self.emit(&format!(
                            "  {} = call ptr @ionic_model_forward(ptr {}, ptr {})",
                            r, obj_val, tensor_v
                        ));
                        (r, Type::Tensor(hw.clone()))
                    }
                    (Type::Model(_), "to_gpu") => {
                        self.emit("  ; model.to_gpu() — stub: Phase 1 returns same handle");
                        (obj_val, Type::Model(Box::new(HwTarget::Gpu)))
                    }
                    (Type::Model(_), "to_cpu") => {
                        self.emit("  ; model.to_cpu() — stub");
                        (obj_val, Type::Model(Box::new(HwTarget::Cpu)))
                    }
                    _ => {
                        // Generic dispatch
                        let r = self.fresh_reg();
                        self.emit(&format!("  {} = add i64 0, 0 ; stub method .{}", r, method));
                        (r, Type::Int64)
                    }
                }
            }

            Expr::StructLit { name, fields } => {
                let layout = self.structs.get(name).cloned();
                if let Some(layout) = layout {
                    let size = Self::struct_size(&layout);
                    let byte_size = (size * 8) as i64;
                    let ptr = self.fresh_reg();
                    self.emit(&format!("  {} = call ptr @malloc(i64 {})", ptr, byte_size));
                    // Store each field
                    for (fname, val_expr) in fields {
                        let (val, vty) = self.emit_expr(val_expr);
                        if let Some(idx) = Self::struct_field_offset(&layout, fname) {
                            let gep = self.fresh_reg();
                            let llty = Self::llvm_ty(&vty);
                            self.emit(&format!(
                                "  {} = getelementptr i64, ptr {}, i64 {}",
                                gep, ptr, idx
                            ));
                            self.emit(&format!("  store {} {}, ptr {}, align 8", llty, val, gep));
                        }
                    }
                    (ptr, Type::Struct(name.clone()))
                } else {
                    ("null".to_string(), Type::Unknown)
                }
            }

            Expr::FieldAccess { obj, field } => {
                let (obj_val, obj_ty) = self.emit_expr(obj);
                // .len on arrays and strings
                if field == "len" {
                    match &obj_ty {
                        Type::Array(_) => {
                            let r = self.fresh_reg();
                            self.emit(&format!("  {} = call i64 @ionic_array_len(ptr {})", r, obj_val));
                            return (r, Type::Int64);
                        }
                        Type::Str => {
                            let r = self.fresh_reg();
                            self.emit(&format!("  {} = call i64 @strlen(ptr {})", r, obj_val));
                            return (r, Type::Int64);
                        }
                        _ => {}
                    }
                }
                if let Type::Struct(sname) = &obj_ty {
                    if let Some(layout) = self.structs.get(sname).cloned() {
                        if let Some(idx) = Self::struct_field_offset(&layout, field) {
                            let field_ty = layout.fields[idx].1.clone();
                            let llty = Self::llvm_ty(&field_ty);
                            let gep = self.fresh_reg();
                            let reg = self.fresh_reg();
                            self.emit(&format!(
                                "  {} = getelementptr i64, ptr {}, i64 {}",
                                gep, obj_val, idx
                            ));
                            self.emit(&format!("  {} = load {}, ptr {}, align 8", reg, llty, gep));
                            return (reg, field_ty);
                        }
                    }
                }
                ("0".to_string(), Type::Unknown)
            }

            Expr::Index { obj, idx } => {
                let (obj_val, obj_ty) = self.emit_expr(obj);
                let (idx_val, _)      = self.emit_expr(idx);
                let elem_ty = match &obj_ty {
                    Type::Array(inner) => *inner.clone(),
                    Type::Str => Type::Int64,
                    _ => Type::Unknown,
                };
                let raw = self.fresh_reg();
                self.emit(&format!(
                    "  {} = call i64 @ionic_array_get(ptr {}, i64 {})",
                    raw, obj_val, idx_val
                ));
                let reg = self.i64_to_elem(&raw, &elem_ty);
                (reg, elem_ty)
            }

            Expr::ArrayLit(elems) => {
                let cap = elems.len().max(8) as i64;
                let ptr = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @ionic_array_new(i64 8, i64 {})", ptr, cap));
                let mut elem_ty = Type::Unknown;
                for elem in elems {
                    let (v, ty) = self.emit_expr(elem);
                    if matches!(elem_ty, Type::Unknown) { elem_ty = ty.clone(); }
                    let i64_v = self.ptr_to_i64(&v, &ty);
                    self.emit(&format!("  call void @ionic_array_push(ptr {}, i64 {})", ptr, i64_v));
                }
                (ptr, Type::Array(Box::new(elem_ty)))
            }

            Expr::ToGpu(inner) => {
                let (reg, _) = self.emit_expr(inner);
                let out = self.fresh_reg();
                // A transfer is a real move between memory pools, not a retype:
                // the runtime hands back a new handle charged to the
                // accelerator pool. See ionic_mlx_to_gpu in the C runtime.
                self.emit(&format!("  {} = call ptr @ionic_mlx_to_gpu(ptr {})", out, reg));
                (out, Type::Tensor(Box::new(HwTarget::Gpu)))
            }

            Expr::ToCpu(inner) => {
                let (reg, _) = self.emit_expr(inner);
                let out = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @ionic_mlx_to_cpu(ptr {})", out, reg));
                (out, Type::Tensor(Box::new(HwTarget::Cpu)))
            }
        }
    }

    fn emit_call(&mut self, callee: &str, args: &[(String, Type)]) -> (String, Type) {
        match callee {
            "print" | "println" => {
                let newline = callee == "println";
                for (val, ty) in args {
                    self.emit_print_val(val, ty, newline);
                }
                ("0".to_string(), Type::Void)
            }
            "exit" => {
                let (v, _) = &args[0];
                let t = self.fresh_reg();
                self.emit(&format!("  {} = trunc i64 {} to i32", t, v));
                self.emit(&format!("  call void @exit(i32 {})", t));
                ("0".to_string(), Type::Void)
            }
            "sqrt" => {
                let (v, _) = &args[0];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call double @sqrt(double {})", r, v));
                (r, Type::Float64)
            }
            "abs" => {
                let (v, _) = &args[0];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call double @fabs(double {})", r, v));
                (r, Type::Float64)
            }
            "int64_to_float64" => {
                let (v, _) = &args[0];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = sitofp i64 {} to double", r, v));
                (r, Type::Float64)
            }
            "float64_to_int64" => {
                let (v, _) = &args[0];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = fptosi double {} to i64", r, v));
                (r, Type::Int64)
            }
            "len" => {
                let (v, ty) = &args[0];
                let r = self.fresh_reg();
                match ty {
                    Type::Array(_) => self.emit(&format!("  {} = call i64 @ionic_array_len(ptr {})", r, v)),
                    Type::Str      => self.emit(&format!("  {} = call i64 @strlen(ptr {})", r, v)),
                    _ => self.emit(&format!("  {} = add i64 0, 0 ; len unsupported type", r)),
                }
                (r, Type::Int64)
            }
            "push" => {
                let (arr, _) = args[0].clone();
                let (val, vt) = args[1].clone();
                let i64_val = self.ptr_to_i64(&val, &vt);
                self.emit(&format!("  call void @ionic_array_push(ptr {}, i64 {})", arr, i64_val));
                ("0".to_string(), Type::Void)
            }
            "str_len" => {
                let (v, _) = &args[0];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call i64 @strlen(ptr {})", r, v));
                (r, Type::Int64)
            }
            "str_concat" => {
                let (a, _) = &args[0];
                let (b, _) = &args[1];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @ionic_str_concat(ptr {}, ptr {})", r, a, b));
                (r, Type::Str)
            }
            "str_eq" => {
                let (a, _) = &args[0];
                let (b, _) = &args[1];
                let cmp = self.fresh_reg();
                let r   = self.fresh_reg();
                self.emit(&format!("  {} = call i32 @strcmp(ptr {}, ptr {})", cmp, a, b));
                self.emit(&format!("  {} = icmp eq i32 {}, 0", r, cmp));
                let ext = self.fresh_reg();
                self.emit(&format!("  {} = zext i1 {} to i64", ext, r));
                (ext, Type::Int64)
            }
            "str_index" => {
                let (s, _) = &args[0];
                let (i, _) = &args[1];
                let r = self.fresh_reg();
                let gep = self.fresh_reg();
                self.emit(&format!("  {} = getelementptr i8, ptr {}, i64 {}", gep, s, i));
                let byte = self.fresh_reg();
                self.emit(&format!("  {} = load i8, ptr {}, align 1", byte, gep));
                self.emit(&format!("  {} = sext i8 {} to i64", r, byte));
                (r, Type::Int64)
            }
            "int64_to_str" => {
                let (v, _) = &args[0];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @ionic_int64_to_str(i64 {})", r, v));
                (r, Type::Str)
            }
            "float64_to_str" => {
                // The runtime takes the IEEE-754 *bit pattern* in an i64, not a
                // double: every float builtin crosses this boundary in a GP
                // register (same convention as the mlx_* arm below and as
                // i642d()/d2i64() in src/ionic_model_runtime.c).
                let (v, _) = &args[0];
                let bits = self.fresh_reg();
                self.emit(&format!("  {} = bitcast double {} to i64", bits, v));
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @ionic_float64_to_str(i64 {})", r, bits));
                (r, Type::Str)
            }
            "char_to_str" => {
                let (v, _) = &args[0];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @ionic_char_to_str(i64 {})", r, v));
                (r, Type::Str)
            }
            "get_arg" => {
                let (idx, _) = &args[0];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @ionic_get_arg(i64 {})", r, idx));
                (r, Type::Str)
            }
            "cpu_core_count" => {
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call i64 @ionic_cpu_core_count()", r));
                (r, Type::Int64)
            }
            "file_exists" => {
                // Ionic's `file_exists` means "a regular file is here", not
                // "the path resolves": `access(..., F_OK)` returns 0 for a
                // directory, and the native backend says 0 for one. Both
                // backends now call the same runtime predicate, which is
                // defined in terms of ionic_file_size, so they cannot disagree
                // about an empty file or a directory either.
                let (path, _) = &args[0];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call i64 @ionic_file_exists(ptr {})", r, path));
                (r, Type::Int64)
            }
            "load_model" => {
                let (v, _) = &args[0];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @ionic_load_model(ptr {})", r, v));
                (r, Type::Model(Box::new(HwTarget::Cpu)))
            }
            "model_free" => {
                let (v, _) = &args[0];
                self.emit(&format!("  call void @ionic_model_free(ptr {})", v));
                ("0".to_string(), Type::Void)
            }
            // model_forward(model, tensor) -> tensor. Without this arm the call
            // fell through to the user-function path, which defaults an unknown
            // callee to `i64` and emits `@model_forward` — a symbol nothing
            // defines, typed as an integer where the binding expects a pointer.
            // Both the link and the LLVM type check failed, so any program doing
            // placement work (every one of them loads a model first) could not
            // be built by this backend.
            "model_forward" => {
                let (mdl, _) = &args[0];
                let (t, _)   = &args[1];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @ionic_model_forward(ptr {}, ptr {})", r, mdl, t));
                (r, Type::Tensor(Box::new(HwTarget::Cpu)))
            }
            "piper_forward" => {
                let (mdl, _) = &args[0];
                let (ph, _)  = &args[1];
                let (ns, _)  = &args[2];
                let (ls, _)  = &args[3];
                let (nw, _)  = &args[4];
                let r = self.fresh_reg();
                self.emit(&format!(
                    "  {} = call ptr @ionic_piper_forward(ptr {}, ptr {}, double {}, double {}, double {})",
                    r, mdl, ph, ns, ls, nw));
                (r, Type::Array(Box::new(Type::Float64)))
            }
            "write_wav" => {
                let (path, _) = &args[0];
                let (arr, _)  = &args[1];
                let (ns, _)   = &args[2];
                let (sr, _)   = &args[3];
                self.emit(&format!(
                    "  call void @ionic_write_wav(ptr {}, ptr {}, i64 {}, i64 {})",
                    path, arr, ns, sr));
                ("0".to_string(), Type::Void)
            }
            // ── MLX tensor backend ────────────────────────────────────────────
            // Every mlx_* entry point takes only i64/ptr and returns i64/ptr,
            // so a single data-driven arm covers the whole surface. The return
            // type comes from the signature table (src/semantic.rs) rather than
            // a second hard-coded list, so adding a builtin there is enough to
            // make it callable here too.
            //
            // float64 crosses this boundary as an IEEE-754 *bit pattern* in an
            // i64 register, matching the native ARM64 codegen and the C
            // runtime's i642d()/d2i64() helpers. Emitting `double` instead
            // would put the value in a D register while the callee reads X —
            // the call returns garbage rather than failing, so the bitcast is
            // mandatory in both directions.
            name if name.starts_with("mlx_") => {
                // Signatures live in one place: semantic::mlx_builtins(). Both
                // this arm and the checker read that table, so a builtin cannot
                // be typed in one phase and unknown in the other.
                let ret_ty = self.builtins.get(name)
                    .map(|(_, r)| r.clone())
                    .unwrap_or(Type::Int64);
                let ret_is_void = ret_ty == Type::Void;
                let callee = format!("ionic_{}", name);

                let mut args_ir: Vec<String> = Vec::new();
                for (v, t) in args {
                    if *t == Type::Float64 {
                        // double -> i64 bit pattern
                        let bits = self.fresh_reg();
                        self.emit(&format!("  {} = bitcast double {} to i64", bits, v));
                        args_ir.push(format!("i64 {}", bits));
                    } else {
                        let llty = match t {
                            Type::Str | Type::Array(_) | Type::Tensor(_) | Type::Model(_) => "ptr",
                            _ => "i64",
                        };
                        args_ir.push(format!("{} {}", llty, v));
                    }
                }

                if ret_is_void {
                    self.emit(&format!("  call void @{}({})", callee, args_ir.join(", ")));
                    ("0".to_string(), Type::Void)
                } else if ret_ty == Type::Float64 {
                    // i64 bit pattern -> double, so the rest of codegen sees a
                    // normal float value.
                    let raw = self.fresh_reg();
                    self.emit(&format!("  {} = call i64 @{}({})", raw, callee, args_ir.join(", ")));
                    let r = self.fresh_reg();
                    self.emit(&format!("  {} = bitcast i64 {} to double", r, raw));
                    (r, ret_ty)
                } else {
                    let llret = Self::llvm_ty(&ret_ty).to_string();
                    let r = self.fresh_reg();
                    self.emit(&format!("  {} = call {} @{}({})", r, llret, callee, args_ir.join(", ")));
                    (r, ret_ty)
                }
            }
            "fgets_stdin" => {
                let (max_bytes, _) = &args[0];
                let buf = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @malloc(i64 {})", buf, max_bytes));
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @ionic_fgets_stdin(ptr {}, i32 {})", r, buf, max_bytes));
                (r, Type::Str)
            }
            "file_write_binary" => {
                let (arr, _) = &args[0];
                let (path, _) = &args[1];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call i64 @ionic_file_write_binary(ptr {}, ptr {})", r, arr, path));
                (r, Type::Int64)
            }
            "arr_reset" => {
                let (arr, _) = &args[0];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call i64 @ionic_arr_reset(ptr {})", r, arr));
                (r, Type::Int64)
            }
            "file_read" => {
                let (v, _) = &args[0];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @ionic_file_read(ptr {})", r, v));
                (r, Type::Str)
            }
            "file_write" => {
                // Delegated to the runtime rather than emitted as fopen/fputs/
                // fclose. The IR version returned a constant `1` on every path,
                // including the one where fopen failed and the stream was NULL —
                // so a write to an unwritable path looked like success to the
                // Rust backend while the native backend reported -1 for the same
                // program. ionic_file_write returns 0 on success and -1 when the
                // file cannot be opened; one implementation, one answer.
                let (path, _)    = &args[0];
                let (content, _) = &args[1];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call i64 @ionic_file_write(ptr {}, ptr {})", r, path, content));
                (r, Type::Int64)
            }
            // Byte length of a regular file, or -1 when missing / not a regular
            // file. The native backend maps this to ionic_file_size; without it
            // here the call fell through to the generic arm and referenced an
            // undefined `@file_size`, which stopped the Rust bootstrap from
            // compiling the self-hosted sources (backend probing uses it).
            "file_size" => {
                let (path, _) = &args[0];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call i64 @ionic_file_size(ptr {})", r, path));
                (r, Type::Int64)
            }
            "file_open_read" => {
                let (path, _) = &args[0];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @fopen(ptr {}, ptr @mode_r)", r, path));
                // Store ptr as i64 via ptrtoint
                let ri = self.fresh_reg();
                self.emit(&format!("  {} = ptrtoint ptr {} to i64", ri, r));
                (ri, Type::Int64)
            }
            "file_open_write" => {
                let (path, _) = &args[0];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @fopen(ptr {}, ptr @mode_w)", r, path));
                let ri = self.fresh_reg();
                self.emit(&format!("  {} = ptrtoint ptr {} to i64", ri, r));
                (ri, Type::Int64)
            }
            "file_close" => {
                let (fd, _) = &args[0];
                let fp = self.fresh_reg();
                self.emit(&format!("  {} = inttoptr i64 {} to ptr", fp, fd));
                self.emit(&format!("  call i32 @fclose(ptr {})", fp));
                ("0".to_string(), Type::Void)
            }
            "file_read_line" => {
                let (fd, _) = &args[0];
                let fp = self.fresh_reg();
                self.emit(&format!("  {} = inttoptr i64 {} to ptr", fp, fd));
                let buf = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @malloc(i64 4096)", buf));
                let ret = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @fgets(ptr {}, i32 4096, ptr {})", ret, buf, fp));
                (buf, Type::Str)
            }
            "file_write_line" => {
                let (fd, _)   = &args[0];
                let (line, _) = &args[1];
                let fp = self.fresh_reg();
                self.emit(&format!("  {} = inttoptr i64 {} to ptr", fp, fd));
                self.emit(&format!("  call i32 @fputs(ptr {}, ptr {})", line, fp));
                ("0".to_string(), Type::Void)
            }
            "file_eof" => {
                let (fd, _) = &args[0];
                let fp = self.fresh_reg();
                self.emit(&format!("  {} = inttoptr i64 {} to ptr", fp, fd));
                let r32 = self.fresh_reg();
                self.emit(&format!("  {} = call i32 @feof(ptr {})", r32, fp));
                let r = self.fresh_reg();
                self.emit(&format!("  {} = sext i32 {} to i64", r, r32));
                (r, Type::Int64)
            }
            "system" => {
                let (cmd, _) = &args[0];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call i64 @ionic_system(ptr {})", r, cmd));
                (r, Type::Int64)
            }
            // String / system builtins whose Ionic name maps to an `ionic_*`
            // runtime symbol. Needed to compile the self-hosted sources, which
            // use str_slice, getenv and target_is_linux internally.
            "str_slice" => {
                let (s, _) = &args[0];
                let (a, _) = &args[1];
                let (b, _) = &args[2];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @ionic_str_slice(ptr {}, i64 {}, i64 {})", r, s, a, b));
                (r, Type::Str)
            }
            "str_replace" => {
                let (s, _)     = &args[0];
                let (from, _)  = &args[1];
                let (to, _)    = &args[2];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @ionic_str_replace(ptr {}, ptr {}, ptr {})", r, s, from, to));
                (r, Type::Str)
            }
            // str_join(parts, first, count, sep) -> string. Four arguments, and
            // the array crosses as a ptr (it is an opaque IonicArray*), so no
            // coercion is needed the way array *elements* need one.
            "str_join" => {
                let (arr, _) = &args[0];
                let (first, _) = &args[1];
                let (count, _) = &args[2];
                let (sep, _) = &args[3];
                let r = self.fresh_reg();
                self.emit(&format!(
                    "  {} = call ptr @ionic_str_join(ptr {}, i64 {}, i64 {}, ptr {})",
                    r, arr, first, count, sep));
                (r, Type::Str)
            }
            "str_contains" => {
                let (s, _) = &args[0];
                let (sub, _) = &args[1];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call i64 @ionic_str_contains(ptr {}, ptr {})", r, s, sub));
                (r, Type::Int64)
            }
            // format(fmt, ...) -> string. The runtime takes seven variadic string
            // pointers after the format; this arm fills them positionally.
            //
            // Without it the call fell through to the generic user-function path
            // and emitted `@format`, which nothing defines — so every program
            // using format (including the README's front-page fib example)
            // failed to link on this backend. The native backend maps the name
            // to ionic_format, which is why the gap was invisible there.
            "format" => {
                let (fmt, _) = &args[0];
                // Each slot must carry its own type in the IR (`ptr %r7`), not
                // just the value name: LLVM arguments are typed individually.
                let mut slots: Vec<String> = Vec::with_capacity(7);
                for (v, t) in args.iter().skip(1) {
                    if *t != Type::Str {
                        // A non-string argument would be a checker error upstream;
                        // passing null keeps the declaration well-typed rather
                        // than putting an i64 where a ptr belongs.
                        slots.push("ptr null".to_string());
                    } else {
                        slots.push(format!("ptr {}", v));
                    }
                }
                while slots.len() < 7 { slots.push("ptr null".to_string()); }
                let r = self.fresh_reg();
                self.emit(&format!(
                    "  {} = call ptr @ionic_format(ptr {}, {})",
                    r, fmt, slots.join(", ")));
                (r, Type::Str)
            }
            "str_starts_with" => {
                let (s, _) = &args[0];
                let (p, _) = &args[1];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call i64 @ionic_str_starts_with(ptr {}, ptr {})", r, s, p));
                (r, Type::Int64)
            }
            "str_ends_with" => {
                let (s, _) = &args[0];
                let (p, _) = &args[1];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call i64 @ionic_str_ends_with(ptr {}, ptr {})", r, s, p));
                (r, Type::Int64)
            }
            "getenv" => {
                let (name, _) = &args[0];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @ionic_getenv(ptr {})", r, name));
                (r, Type::Str)
            }
            "read_line" => {
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call ptr @ionic_read_line()", r));
                (r, Type::Str)
            }
            "str_to_int64" => {
                // Only rewrite to the runtime symbol when the program does not
                // define its own `str_to_int64` (the compiler sources do).
                if self.fns.contains_key("str_to_int64") {
                    let ret_ty = self.fns.get("str_to_int64").map(|(_, r)| r.clone()).unwrap();
                    let llret = Self::llvm_ty(&ret_ty).to_string();
                    let args_ir: Vec<String> = args.iter()
                        .map(|(v, t)| format!("{} {}", Self::llvm_ty(t), v)).collect();
                    let r = self.fresh_reg();
                    self.emit(&format!("  {} = call {} @str_to_int64({})", r, llret, args_ir.join(", ")));
                    (r, ret_ty)
                } else {
                    let (s, _) = &args[0];
                    let r = self.fresh_reg();
                    self.emit(&format!("  {} = call i64 @ionic_str_to_int64(ptr {})", r, s));
                    (r, Type::Int64)
                }
            }
            "str_hash" => {
                // Map to ionic_str_hash so the C runtime owns the only definition.
                // Without this arm the bare `str_hash` symbol fell through to the
                // default path, which emitted `@str_hash` with no definition —
                // clang's link stage tries to resolve that name against the
                // libc/libsystem symbols and silently picks something that isn't
                // the FNV-1a the Ion `fn str_hash` in common.ionic documents, so
                // hashes produced by this backend disagreed with hashes produced by
                // the self-hosted backend for the same string.
                let (s, _) = &args[0];
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call i64 @ionic_str_hash(ptr {})", r, s));
                (r, Type::Int64)
            }
            "target_is_linux" => {
                let r = self.fresh_reg();
                self.emit(&format!("  {} = call i64 @ionic_target_is_linux()", r));
                (r, Type::Int64)
            }
            other => {
                // User-defined or extern C function.
                // Unknown functions default to returning i64 so they can be used as arguments.
                let ret_ty = self.fns.get(other).map(|(_, r)| r.clone()).unwrap_or(Type::Int64);
                let llret  = Self::llvm_ty(&ret_ty).to_string();
                let args_ir: Vec<String> = args.iter().map(|(v, t)| {
                    format!("{} {}", Self::llvm_ty(t), v)
                }).collect();
                if ret_ty == Type::Void {
                    self.emit(&format!("  call void @{}({})", other, args_ir.join(", ")));
                    ("0".to_string(), Type::Void)
                } else {
                    let r = self.fresh_reg();
                    self.emit(&format!("  {} = call {} @{}({})", r, llret, other, args_ir.join(", ")));
                    (r, ret_ty)
                }
            }
        }
    }

    fn emit_print_val(&mut self, val: &str, ty: &Type, newline: bool) {
        // Delegated to the C runtime so there is one definition of what `print`
        // does. This used to emit `printf` against a shared format table whose
        // every entry ended in "\n", which meant `print` appended a newline it
        // does not have: every example's output ran together on this backend
        // while the native one printed it correctly. `println` was right by
        // accident, because the newline happened to be in the format string.
        //
        // The native backend maps the same two names onto ionic_print (fputs)
        // and ionic_println (puts), so routing here makes the two agree by
        // construction rather than by two format tables happening to match.
        // Same reasoning as the string producers and file I/O: one observable
        // behaviour, one implementation.
        //
        // Float arguments cross as an IEEE-754 bit pattern in an i64, matching
        // every other float builtin (see the note in src/ionic_model_runtime.c);
        // the runtime's *_float64 helpers reinterpret it with i642d().
        let callee = match (newline, ty) {
            (true,  Type::Str)     => "ionic_println",
            (true,  Type::Float64) => "ionic_println_float64",
            (true,  _)             => "ionic_println_int64",
            (false, Type::Str)     => "ionic_print",
            (false, Type::Float64) => "ionic_print_float64",
            (false, _)             => "ionic_print_int64",
        };
        if *ty == Type::Float64 {
            let bits = self.fresh_reg();
            self.emit(&format!("  {} = bitcast double {} to i64", bits, val));
            self.emit(&format!("  call i64 @{}(i64 {})", callee, bits));
        } else if *ty == Type::Str {
            self.emit(&format!("  call i64 @{}(ptr {})", callee, val));
        } else {
            // int64, bool and unknown all print as an integer, which is what the
            // native backend does: its type oracle maps anything that is not a
            // string or a float to ionic_println_int64.
            self.emit(&format!("  call i64 @{}(i64 {})", callee, val));
        }
    }
}

fn raw_byte_count(escaped: &str) -> usize {
    let mut count = 0;
    let bytes = escaped.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 2 < bytes.len() {
            count += 1;
            i += 3;
        } else {
            count += 1;
            i += 1;
        }
    }
    count
}
