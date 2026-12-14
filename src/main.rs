mod lexer;
mod ast;
mod parser;
mod imports;
mod resolve;
mod semantic;
mod codegen;

use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

/// The compiler version, printed by `--version`.
///
/// Three things have to agree: this constant, the same string in
/// src/main.ionic (the self-hosted `--version`), and Cargo.toml. They are
/// duplicated rather than shared because neither compiler can import the
/// other's source, and there is no build step that could generate one from the
/// other. scripts/cli_check.sh reads all three and fails if they disagree, so
/// the duplication is checked rather than merely noted.
const VERSION: &str = "1.1.0-beta.1";

fn print_usage() {
    println!("ionic — Ionic compiler v{}", VERSION);
    println!();
    println!("Usage: ionic <file.ionic> [options]");
    println!();
    println!("Options:");
    println!("  -o <name>      Output binary name");
    println!("  --run          Compile and immediately execute");
    println!("  --emit-ir      Print LLVM IR to stdout, do not compile");
    println!("  --dump-ast     Print AST to stderr, do not compile");
    println!("  --dump-tokens  Print token stream to stderr, do not compile");
    println!("  --help         Print this message and exit");
    println!("  --version      Print the compiler version and exit");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let (source_path, flags) = parse_args(&args);

    let mut source = fs::read_to_string(&source_path)
        .unwrap_or_else(|e| die(&format!("Cannot read '{}': {}", source_path, e)));

    // ── Relative-import splicing ──────────────────────────────────────────────
    // A source built from a tree of modules (`import "path.ionic";`) is
    // assembled depth-first into one buffer before lexing — the same way the
    // self-hosted compiler's `imp_expand` preprocesses its own sources. Plain
    // single-file programs are passed through untouched so their line numbers
    // stay intact for diagnostics.
    if resolve::has_relative_import(&source) {
        source = resolve::expand_entry(&source_path)
            .unwrap_or_else(|e| die(&format!("[Import Error] {}", e)));
    }

    // ── Lex ──────────────────────────────────────────────────────────────────
    let mut lexer = lexer::Lexer::new(&source);
    let tokens = lexer.tokenize().unwrap_or_else(|e| die(&format!("[Lex Error] {}", e)));

    if flags.dump_tokens {
        for t in &tokens {
            eprintln!("  [{:>3}:{:<3}] {:?}", t.line, t.col, t.node);
        }
        return;
    }

    // ── Parse ─────────────────────────────────────────────────────────────────
    let mut parser = parser::Parser::new(tokens);
    let mut program = parser.parse().unwrap_or_else(|e| die(&format!("[Parse Error] {}", e)));

    // ── Import resolution (selective compilation) ─────────────────────────────
    if !program.imports.is_empty() {
        let pool = imports::build_lib_pool(&program.imports)
            .unwrap_or_else(|e| die(&format!("[Import Error] {}", e)));
        let (lib_fns, lib_structs, lib_globals) = imports::bfs_reachable(&program, &pool);
        // Prepend library symbols so they appear before user code
        let mut merged_fns = lib_fns;
        merged_fns.extend(program.fns);
        program.fns = merged_fns;
        let mut merged_structs = lib_structs;
        merged_structs.extend(program.structs);
        program.structs = merged_structs;
        let mut merged_top = lib_globals;
        merged_top.extend(program.top_level);
        program.top_level = merged_top;
    }

    if flags.dump_ast {
        eprintln!("{:#?}", program);
        return;
    }

    // ── Semantic analysis ────────────────────────────────────────────────────
    let mut sem = semantic::SemanticAnalyzer::new();
    let errors = sem.analyze(&program);
    if !errors.is_empty() {
        for e in &errors {
            eprintln!("[Type Error] {}", e);
        }
        std::process::exit(1);
    }

    // ── Codegen ───────────────────────────────────────────────────────────────
    let mut cg = codegen::Codegen::new();
    let ir = cg.generate(&program);

    if flags.emit_ir {
        print!("{}", ir);
        return;
    }

    // ── Compile IR → native binary ────────────────────────────────────────────
    let stem = Path::new(&source_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("out");

    let out_bin = flags.output.clone().unwrap_or_else(|| stem.to_string());
    let ir_path = format!("/tmp/{}.ll", stem);

    fs::write(&ir_path, &ir)
        .unwrap_or_else(|e| die(&format!("Cannot write IR: {}", e)));

    let clang = find_clang();

    // Compile the model runtime C file if present
    let runtime_c   = runtime_c_path();
    let runtime_obj  = "/tmp/ionic_model_runtime.o";

    // Backend detection. Only link a backend the program actually references:
    // linking unconditionally would make every Ionic binary (including
    // hello-world) depend on mlx/onnx and pay their init cost at startup.
    // Mirrors the same usage gate in src/main.ionic.
    let src = fs::read_to_string(&source_path).unwrap_or_default();
    let uses_mlx   = src.contains("mlx_");
    let uses_ort   = src.contains("piper_forward")
                     || src.contains("model_forward")
                     || src.contains("load_model");

    // IONIC_NO_ORT=1 forces ONNX off, mirroring IONIC_NO_MLX. build.sh sets
    // both when it builds the compiler, because the compiler's own source
    // contains every builtin name ("mlx_add", ...) and so trips the usage gate
    // above -- which made the compiler itself depend on mlxc/onnxruntime at
    // load time and refuse to start on a machine without them.
    let ort_allowed = std::env::var("IONIC_NO_ORT").map(|v| v != "1").unwrap_or(true);
    let ort_inc  = if uses_ort && ort_allowed { ort_include_path() } else { None };
    let ort_lib  = if uses_ort && ort_allowed { ort_lib_path() } else { None };
    let has_ort  = ort_inc.is_some() && ort_lib.is_some();

    // MLX is Apple-silicon only. IONIC_NO_MLX=1 forces it off for a
    // half-installed mlx-c that would otherwise fail the link.
    let mlx_allowed = cfg!(target_os = "macos")
        && std::env::var("IONIC_NO_MLX").map(|v| v != "1").unwrap_or(true);
    let mlx_inc = if uses_mlx && mlx_allowed { mlx_include_path() } else { None };
    let mlx_lib = if uses_mlx && mlx_allowed { mlx_lib_path() } else { None };
    let has_mlx = mlx_inc.is_some() && mlx_lib.is_some();

    // The runtime is mandatory: every generated module defines a `main` that
    // calls ionic_runtime_init, and the runtime also supplies the string/array
    // helpers, `str_to_float64_bits` for float literals, and every builtin.
    // Linking without it can only fail, so say what is actually wrong.
    let rc_path = match runtime_c {
        Some(p) => p,
        None => die(
            "Cannot find ionic_model_runtime.c.\n\
             \x20 Looked in IONIC_ROOT, beside the compiler binary, each ancestor of it,\n\
             \x20 and the current directory. Set IONIC_ROOT to the directory containing\n\
             \x20 it and re-run."),
    };

    let has_runtime = {
        let rc = &rc_path;
        let mut compile_args: Vec<String> = vec![
            "-c".to_string(), rc.clone(), "-o".to_string(), runtime_obj.to_string(),
        ];
        if has_ort {
            compile_args.push(format!("-DIONIC_HAVE_ORT"));
            if let Some(ref inc) = ort_inc {
                compile_args.push(format!("-I{}", inc));
            }
        }
        if has_mlx {
            compile_args.push(format!("-DIONIC_HAVE_MLX"));
            if let Some(ref inc) = mlx_inc {
                compile_args.push(format!("-I{}", inc));
            }
        }
        let st = Command::new(&clang)
            .args(&compile_args)
            .status()
            .unwrap_or_else(|e| die(&format!("Cannot compile model runtime ({}): {}", rc, e)));
        if !st.success() {
            die(&format!("[Link Error] compiling the model runtime failed: {}", rc));
        }
        true
    };

    let mut clang_args: Vec<String> = vec![
        ir_path.clone(), "-o".to_string(), out_bin.clone(), "-lm".to_string(),
    ];
    // The IR this backend emits carries no `target triple`, and that is not an
    // omission to be filled in: the module is host-agnostic (it calls
    // `ionic_target_is_linux()` and lets the runtime decide), so clang is the
    // one that knows which machine this binary is for.
    //
    // On Darwin clang reports that as `warning: overriding the module target
    // triple with arm64-apple-macosx<os version> [-Woverride-module]`, on every
    // compile, because the triple it overrides with is versioned by the host
    // OS. Pinning one into the IR is not a fix: a triple that matches this
    // machine (macosx27.0.0 here) is simply wrong on the next macOS, and a
    // wrong one warns just the same (macosx14.0.0 warns on macosx27.0.0).
    // Retargeting is exactly what we want clang to do, so the diagnostic is
    // turned off at the one site that asks for it.
    clang_args.push("-Wno-override-module".to_string());
    if has_runtime {
        clang_args.push(runtime_obj.to_string());
    }
    if has_ort {
        if let Some(ref lib) = ort_lib {
            clang_args.push(format!("-L{}", lib));
            clang_args.push("-lonnxruntime".to_string());
            clang_args.push(format!("-Wl,-rpath,{}", lib));
        }
    }
    if has_mlx {
        if let Some(ref lib) = mlx_lib {
            // libmlxc records its own dependencies by absolute path, so no
            // rpath entry is needed here.
            clang_args.push(format!("-L{}", lib));
            clang_args.push("-lmlxc".to_string());
        }
    }

    let status = Command::new(&clang)
        .args(&clang_args)
        .status()
        .unwrap_or_else(|e| die(&format!("Cannot run clang ({}): {}", clang, e)));

    if !status.success() {
        eprintln!("[Link Error] clang failed. IR saved at {}", ir_path);
        std::process::exit(1);
    }

    if flags.run {
        // Run the path we were given. Prefixing "./" unconditionally broke
        // `-o /tmp/x`, which became ".//tmp/x" and could not be executed; a
        // bare name like "x" still needs the prefix to mean "in the cwd"
        // rather than "somewhere on PATH".
        let exe = if Path::new(&out_bin).is_absolute() || out_bin.contains('/') {
            out_bin.clone()
        } else {
            format!("./{}", out_bin)
        };
        let status = Command::new(&exe)
            .status()
            .unwrap_or_else(|e| die(&format!("Cannot run binary '{}': {}", exe, e)));
        std::process::exit(status.code().unwrap_or(0));
    }

    eprintln!("Compiled: {} -> {}", source_path, out_bin);
}

struct Flags {
    dump_tokens: bool,
    dump_ast: bool,
    emit_ir: bool,
    run: bool,
    output: Option<String>,
}

fn parse_args(args: &[String]) -> (String, Flags) {
    // `--help` / `--version` are answered before anything is read, and exit 0.
    // They must be recognised *here*: this frontend used to treat argv[1] as the
    // source path unconditionally, so `ionic --version` died with
    // "Cannot read '--version': No such file or directory" — a missing-file
    // error for a flag.
    //
    // The text lists what *this* binary accepts. src/main.ionic has
    // --target/--print-link and none of the --dump-*/--emit-ir/--run options, so
    // a single shared text would describe options one of the two would reject.
    // scripts/cli_check.sh checks each backend's help against the flags that
    // backend actually honours, which is what keeps this honest.
    for a in args.iter().skip(1) {
        match a.as_str() {
            "--help" | "-h" => { print_usage(); std::process::exit(0); }
            "--version" | "-V" => { println!("{}", VERSION); std::process::exit(0); }
            _ => {}
        }
    }

    if args.len() < 2 {
        // No arguments is a usage error, not a request for help: exit 2 so a
        // script can tell "invoked wrongly" from "asked for help" (exit 0).
        print_usage();
        std::process::exit(2);
    }

    let source = args[1].clone();

    // A flag where a source file belongs. Without this, `ionic --no-such-flag`
    // falls through to `fs::read_to_string` and reports
    // "Cannot read '--no-such-flag': No such file or directory" — the same
    // missing-file diagnostic a genuinely absent .ionic file produces, so the
    // user is told to check a path that was never meant to be a path.
    //
    // Only when no source is given: `ionic file.ionic --weird` is caught by the
    // unknown-flag arm below, and a leading '-' on argv[1] can never be a valid
    // source here because the flag loop would have rejected it downstream.
    if source.starts_with('-') && source != "-" {
        eprintln!("Unknown flag: {}", source);
        std::process::exit(1);
    }
    let mut flags = Flags {
        dump_tokens: false,
        dump_ast: false,
        emit_ir: false,
        run: false,
        output: None,
    };

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--dump-tokens" => flags.dump_tokens = true,
            "--dump-ast"    => flags.dump_ast = true,
            "--emit-ir"     => flags.emit_ir = true,
            "--run"         => flags.run = true,
            "-o" => {
                i += 1;
                flags.output = args.get(i).cloned();
            }
            unknown => {
                eprintln!("Unknown flag: {}", unknown);
                std::process::exit(1);
            }
        }
        i += 1;
    }

    (source, flags)
}

/// Find ionic_model_runtime.c relative to the compiler binary.
///
/// The runtime is not optional: the generated `main` wrapper always calls
/// `ionic_runtime_init`. Resolving it relative to the *current working
/// directory* was the real problem — `target/release/ionic` has no runtime
/// beside it (it sits two directories below the repo root), so every
/// invocation from anywhere except the repo root silently dropped the
/// runtime from the link and produced
/// `ld: symbol(s) not found: _ionic_runtime_init`, which looks like a code
/// generator bug rather than a missing file. Walking the executable's
/// ancestors finds the source checkout regardless of CWD.
fn runtime_c_path() -> Option<String> {
    /// `<dir>/ionic_model_runtime.c` (installed layout: runtime beside the
    /// binary) and `<dir>/src/ionic_model_runtime.c` (source checkout: runtime
    /// in `src/`, binary in `target/<profile>/`).
    fn probe(dir: &Path) -> Option<String> {
        for rel in ["ionic_model_runtime.c", "src/ionic_model_runtime.c"] {
            let candidate = dir.join(rel);
            if candidate.is_file() {
                return Some(candidate.to_string_lossy().into_owned());
            }
        }
        None
    }

    // 1. IONIC_ROOT, matching the native compiler's override.
    if let Ok(root) = std::env::var("IONIC_ROOT") {
        if !root.is_empty() {
            if let Some(p) = probe(Path::new(&root)) {
                return Some(p);
            }
        }
    }

    // 2. The executable's own directory, then each ancestor.
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe) = exe.canonicalize().ok().as_deref() {
            for dir in exe.ancestors().skip(1) {
                if let Some(p) = probe(dir) {
                    return Some(p);
                }
            }
        }
    }

    // 3. The working directory, last.
    probe(Path::new("."))
}

fn find_clang() -> String {
    for candidate in &[
        "/opt/homebrew/opt/llvm/bin/clang",
        "/usr/local/opt/llvm/bin/clang",
        "clang",
    ] {
        if Command::new(candidate).arg("--version").output().is_ok() {
            return candidate.to_string();
        }
    }
    "clang".to_string()
}

fn die(msg: &str) -> ! {
    eprintln!("{}", msg);
    std::process::exit(1);
}

/// Return the MLX (C API) include directory if found. `#include "mlx/c/mlx.h"`
/// resolves from the prefix root, not from a `mlx/` subdirectory.
fn mlx_include_path() -> Option<String> {
    let candidates = [
        "/opt/homebrew/include",
        "/usr/local/include",
    ];
    for c in &candidates {
        if Path::new(c).join("mlx/c/mlx.h").exists() {
            return Some(c.to_string());
        }
    }
    None
}

/// Return the MLX (C API) library directory if found.
fn mlx_lib_path() -> Option<String> {
    let candidates = [
        "/opt/homebrew/lib",
        "/usr/local/lib",
    ];
    for c in &candidates {
        if Path::new(c).join("libmlxc.dylib").exists() {
            return Some(c.to_string());
        }
    }
    None
}

/// Return the ONNX Runtime include directory if found.
fn ort_include_path() -> Option<String> {
    let candidates = [
        "/opt/homebrew/include/onnxruntime",
        "/opt/homebrew/Cellar/onnxruntime/1.26.0/include/onnxruntime",
        "/usr/local/include/onnxruntime",
    ];
    for c in &candidates {
        if Path::new(c).exists() {
            return Some(c.to_string());
        }
    }
    None
}

/// Return the ONNX Runtime library directory if found.
fn ort_lib_path() -> Option<String> {
    let candidates = [
        "/opt/homebrew/lib",
        "/opt/homebrew/Cellar/onnxruntime/1.26.0/lib",
        "/usr/local/lib",
    ];
    for c in &candidates {
        let lib = Path::new(c).join("libonnxruntime.dylib");
        if lib.exists() {
            return Some(c.to_string());
        }
    }
    None
}
