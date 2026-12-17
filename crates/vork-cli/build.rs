use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

mod std_help;

fn embed_skill() {
    use std::fmt::Write;

    fn collect_files(dir: &Path, files: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(dir).unwrap_or_else(|err| panic!("read {}: {err}", dir.display()))
        {
            let entry = entry.unwrap();
            let path = entry.path();
            let kind = entry.file_type().unwrap();
            if kind.is_dir() {
                collect_files(&path, files);
            } else {
                assert!(
                    kind.is_file(),
                    "expected a regular skill file: {}",
                    path.display()
                );
                files.push(path);
            }
        }
    }

    let root = "../../skills/vork";
    // Cargo scans the directory recursively, including additions and removals.
    println!("cargo:rerun-if-changed={root}");
    let mut files = Vec::new();
    collect_files(Path::new(root), &mut files);
    files.sort();

    let mut source = String::from("&[\n");
    for file in files {
        let name = file
            .strip_prefix(root)
            .unwrap()
            .iter()
            .map(|part| part.to_str().expect("UTF-8 skill filename"))
            .collect::<Vec<_>>()
            .join("/");
        let include_path = format!("/{root}/{name}");
        writeln!(
            source,
            "    ({name:?}, include_bytes!(concat!(env!(\"CARGO_MANIFEST_DIR\"), {include_path:?}))),"
        )
        .unwrap();
    }
    source.push_str("]\n");
    let out = std::env::var_os("OUT_DIR").expect("Cargo build output directory");
    fs::write(Path::new(&out).join("skill-files.rs"), source).expect("write embedded skill list");
}

fn program_input_help() {
    use std::fmt::Write;
    use vork_slang::{Abi, Compiler};
    let abi = Abi::openpbr(0);
    let compiler = Compiler::discover();
    println!("cargo:rerun-if-env-changed=VORK_SLANGC");
    // Includes and imported modules also affect reflection.
    println!("cargo:rerun-if-changed=../../libraries");
    let mut text = String::new();
    for module in vork_scene::libraries::LIBRARIES.iter().flat_map(|library| library.modules).filter(|module| module.material) {
        let program = module.name;
        let filename = format!("../../libraries/{program}.slang");
        let path = Path::new(&filename);
        println!("cargo:rerun-if-changed={}", path.display());
        let source = module.source;
        let inputs = compiler.reflect_inputs(&abi, source, path).expect("reflect bundled program Inputs");
        let declarations = source.split_once("struct Inputs {").unwrap().1.split_once("};").unwrap().0;
        for field in inputs.fields {
            if program == "std/hair" && field.name.starts_with("bound_color_") { continue; }
            // Read initializers from the bundled source rather than duplicating defaults.
            let declaration = declarations.lines().find_map(|line| {
                let (declaration, value) = line.split_once('=')?;
                (declaration.split_whitespace().last()? == field.name)
                    .then(|| (value.split_once(';').expect("bundled input initializer").0.trim(), line))
            });
            let initializer = declaration.map_or("zero (unbound resource)", |(value, _)| value);
            if let (vork_slang::Type::Float, Some(range)) = (&field.ty, &field.range) {
                let value = initializer.parse::<f64>().expect("numeric initializer");
                let valid = (value > range.min || (range.min_closed && value == range.min))
                    && (value < range.max || (range.max_closed && value == range.max));
                if !valid {
                    // Contextual defaults are internal sentinels, not authorable values.
                    let meaning = declaration.unwrap().1.split_once("// Unbound:")
                        .expect("out-of-range initializer needs an Unbound help sentence").1.trim();
                    assert!(!meaning.is_empty());
                    writeln!(text, "{program}.{}: {meaning}", field.name).unwrap();
                    continue;
                }
            }
            let default = if initializer == "zero (unbound resource)" {
                if vork_scene::libraries::LIBRARIES.iter().flat_map(|library| library.images)
                    .any(|data| data.program == program && data.input == field.name) {
                    "bundled image".to_owned()
                } else { "unbound".to_owned() }
            } else if field.enumeration.is_some() {
                initializer.split("::").last().unwrap().rsplit('.').next().unwrap().to_ascii_lowercase()
            } else if let vork_slang::Type::Vector(n) = field.ty {
                let value = initializer.split_once('(').expect("vector initializer").1.trim_end_matches(')');
                let mut values = value.split(',').map(|v| v.trim().parse::<f64>().expect("numeric vector initializer").to_string()).collect::<Vec<_>>();
                if values.len() == 1 { values.resize(n as usize, values[0].clone()); }
                assert_eq!(values.len(), n as usize);
                format!("[{}]", values.join(","))
            } else if matches!(field.ty, vork_slang::Type::Float) {
                initializer.parse::<f64>().expect("numeric initializer").to_string()
            } else { initializer.to_owned() };
            let units = match field.name.as_str() {
                "lens" | "sensor_width" | "sensor_height" => "; mm",
                "ortho_scale" | "clip_start" | "clip_end" | "focus_distance" => "; metres",
                "aperture_rotation" | "sun_elevation" | "sun_rotation" | "offset" => "; radians",
                "altitude" => "; metres",
                "exposure" => "; stops",
                "temperature" => "; kelvin",
                _ => "",
            };
            let range = field.range.as_ref().map_or_else(|| "no declared range".to_owned(), |r|
                format!("range {}{},{}{}", if r.min_closed { '[' } else { '(' }, r.min, r.max, if r.max_closed { ']' } else { ')' }));
            if let Some(enumeration) = field.enumeration {
                let tokens = enumeration
                    .cases
                    .iter()
                    .map(|case| case.to_ascii_lowercase())
                    .collect::<Vec<_>>()
                    .join("|");
                writeln!(
                    text,
                    "{program}.{}: enum {tokens}; {} (JSON tokens); default {default}; {range}.",
                    field.name, enumeration.ty
                )
                .unwrap();
            } else {
                let ty = match field.ty {
                    vork_slang::Type::Float => "number".to_owned(),
                    vork_slang::Type::Uint => "uint".to_owned(),
                    vork_slang::Type::Bool => "bool".to_owned(),
                    vork_slang::Type::Vector(n) => format!("vec{n}"),
                    ty => format!("{ty:?}"),
                };
                let binding = if vork_scene::libraries::attribute_input_switch(source, &field.name).is_some() {
                    r#"|{"attribute":name}"#
                } else { "" };
                writeln!(text, "{program}.{}: {ty}{binding}{units}; default {default}; {range}.", field.name).unwrap();
            }
        }
    }
    std::fs::write(
        Path::new(&std::env::var("OUT_DIR").unwrap()).join("program-inputs.txt"),
        text,
    )
    .unwrap();
}

fn bloom_recipe_help(out: &Path) {
    use std::fmt::Write;

    const EXAMPLE: &str = "../../examples/compositor-bloom.json";
    println!("cargo:rerun-if-changed={EXAMPLE}");
    let example: serde_json::Value =
        serde_json::from_slice(&fs::read(EXAMPLE).expect("read bloom example"))
            .expect("parse bloom example");
    let composition = &example["composition"];
    let space = composition["space"].as_str().expect("bloom composition space");
    let steps = composition["compositor"].as_array().expect("bloom compositor steps");
    // The recipe ends when std/bloom combines the pyramid with beauty.
    let combine = steps
        .iter()
        .position(|step| {
            let material = &step["material"];
            let stage = material["inputs"].get("stage");
            material["program"] == "std/bloom"
                && stage.is_none_or(|stage| stage.as_str() == Some("combine"))
        })
        .expect("std/bloom combine step");
    let mut text = format!("{{\"composition\":{{\"space\":{space:?},\"compositor\":[\n");
    for (index, step) in steps[..=combine].iter().enumerate() {
        let comma = if index == combine { "" } else { "," };
        writeln!(text, "  {step}{comma}").unwrap();
    }
    text.push_str("]}}\n");
    fs::write(out.join("bloom-recipe.txt"), text).expect("write bloom recipe help");
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(vork_private_tests)");
    println!("cargo:rerun-if-env-changed=VORK_PRIVATE_TESTS");
    if std::env::var("VORK_PRIVATE_TESTS").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=vork_private_tests");
    }
    // The native cache reads the executable's linker ID from the loaded image.
    // Apple ld emits a content-based LC_UUID by default.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-arg-bin=vork=-Wl,--build-id=sha1");
    }
    program_input_help();
    println!("cargo:rerun-if-changed=std_help.rs");
    let out = std::env::var_os("OUT_DIR").expect("Cargo build output directory");
    std_help::generate(Path::new(&out));
    bloom_recipe_help(Path::new(&out));
    embed_skill();
    // Version follows this worktree. Ref updates in other worktrees do not change its help.
    println!("cargo:rerun-if-changed=build.rs");
    let git = |args: &[&str]| {
        let output = Command::new("git").args(args).output().ok()?;
        output.status.success().then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
    };
    if std::env::var("VORK_BUILD_COMMIT").unwrap_or_default().trim().is_empty() {
        let git_path = |name: &str| git(&["rev-parse", "--git-path", name]);
        if let Some(head) = git_path("HEAD") {
            println!("cargo:rerun-if-changed={head}");
        }
        if let Some(branch) = git(&["symbolic-ref", "-q", "HEAD"])
            && let Some(reference) = git_path(&branch)
        {
            if Path::new(&reference).is_file() {
                println!("cargo:rerun-if-changed={reference}");
            } else if let Some(log) = git_path(&format!("logs/{branch}"))
                && Path::new(&log).is_file()
            {
                // Updates to a packed branch append to its reflog even when they
                // create a loose ref. Watching the absent ref makes every build dirty.
                println!("cargo:rerun-if-changed={log}");
            } else {
                // Reflogs can be disabled. Still catch the first loose update.
                println!("cargo:rerun-if-changed={reference}");
                if let Some(packed) = git_path("packed-refs") {
                    println!("cargo:rerun-if-changed={packed}");
                }
            }
        }
    }
    println!("cargo:rerun-if-env-changed=VORK_BUILD_COMMIT");
    let commit = std::env::var("VORK_BUILD_COMMIT")
        .ok()
        .filter(|commit| !commit.trim().is_empty())
        .map(|commit| commit.trim().to_owned())
        .or_else(|| {
            Command::new("git")
                .args(["rev-parse", "--short=12", "HEAD"])
                .output()
                .ok()
                .filter(|output| output.status.success())
                .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        })
        .unwrap_or_else(|| "source-archive".into());
    println!(
        "cargo:rustc-env=VORK_VERSION={} (commit {}; API v2)",
        std::env::var("CARGO_PKG_VERSION").expect("Cargo package version"),
        commit
    );
}
