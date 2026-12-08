// SPDX-License-Identifier: MIT OR Apache-2.0

//! `cargo tessera new` (#351, #628, SPEC 10.2, ADR-0032): renders the
//! embedded templates of one kind into a new directory, never overwriting
//! anything. `--kind host` (the default) writes a `HostEnvironment` crate
//! and its wheel; `--kind env` a Rust-only `Environment` crate.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::args::{Kind, NewArgs, Turns};
use crate::error::ToolError;
use crate::names;
use crate::render::{Vars, render};

/// This tool's version: exact pin before 1.0; `major.minor` caret
/// requirement from 1.0 (#386, #860).
pub const TOOL_VERSION: &str = env!("CARGO_PKG_VERSION");

/// A tool version as Cargo gives it: the full version and its major and
/// minor parts.
#[derive(Debug, Clone, Copy)]
struct ToolVersion {
    full: &'static str,
    major: &'static str,
    minor: &'static str,
}

/// This tool's version.
const THIS_VERSION: ToolVersion = ToolVersion {
    full: TOOL_VERSION,
    major: env!("CARGO_PKG_VERSION_MAJOR"),
    minor: env!("CARGO_PKG_VERSION_MINOR"),
};

impl ToolVersion {
    /// Whether a scaffolded crate, env or host, depends on Tessera with a
    /// caret requirement: from 1.0 (ADR-0094, #386). Before 1.0 it is
    /// pinned exactly. The host kind follows the env kind (owner decision,
    /// 2026-12-02), although its Rust API is excluded from the 1.x promise
    /// (ADR-0094 item 3): its templates say so.
    #[must_use]
    fn caret(self) -> bool {
        self.major != "0"
    }

    /// The version requirement of the Tessera crates: a caret on
    /// `major.minor` from 1.0, otherwise exactly this version.
    #[must_use]
    fn requirement(self) -> String {
        if self.caret() {
            format!("{}.{}", self.major, self.minor)
        } else {
            format!("={}", self.full)
        }
    }

    /// The `tessera-rl` requirement of a host crate's wheel: from 1.0 the
    /// compatible release `~=major.minor` (PEP 440, the caret's match),
    /// otherwise exactly this version.
    #[must_use]
    fn python_requirement(self) -> String {
        if self.caret() {
            format!("tessera-rl~={}.{}", self.major, self.minor)
        } else {
            format!("tessera-rl=={}", self.full)
        }
    }
}

/// The `--kind host` templates: the path each renders to (itself a
/// template) and the template's name and text.
const TEMPLATES: &[(&str, &str, &str)] = &[
    (
        "Cargo.toml",
        "Cargo.toml.tpl",
        include_str!("templates/Cargo.toml.tpl"),
    ),
    (
        "src/lib.rs",
        "lib.rs.tpl",
        include_str!("templates/lib.rs.tpl"),
    ),
    (
        "tests/check.rs",
        "check.rs.tpl",
        include_str!("templates/check.rs.tpl"),
    ),
    (
        "tests/test_adapters.py",
        "test_adapters.py.tpl",
        include_str!("templates/test_adapters.py.tpl"),
    ),
    (
        "benches/step.rs",
        "step.rs.tpl",
        include_str!("templates/step.rs.tpl"),
    ),
    (
        "pyproject.toml",
        "pyproject.toml.tpl",
        include_str!("templates/pyproject.toml.tpl"),
    ),
    (
        "python/{{py_package}}/__init__.py",
        "__init__.py.tpl",
        include_str!("templates/__init__.py.tpl"),
    ),
    (
        "README.md",
        "README.md.tpl",
        include_str!("templates/README.md.tpl"),
    ),
    (
        ".gitignore",
        "gitignore.tpl",
        include_str!("templates/gitignore.tpl"),
    ),
];

/// The `--kind env` templates (#628), as [`TEMPLATES`]. The `.gitignore`
/// is shared; everything else is the env kind's own.
const ENV_TEMPLATES: &[(&str, &str, &str)] = &[
    (
        "Cargo.toml",
        "env/Cargo.toml.tpl",
        include_str!("templates/env/Cargo.toml.tpl"),
    ),
    (
        "clippy.toml",
        "env/clippy.toml.tpl",
        include_str!("templates/env/clippy.toml.tpl"),
    ),
    (
        "src/lib.rs",
        "env/lib.rs.tpl",
        include_str!("templates/env/lib.rs.tpl"),
    ),
    (
        "tests/check.rs",
        "env/check.rs.tpl",
        include_str!("templates/env/check.rs.tpl"),
    ),
    (
        "benches/step.rs",
        "env/step.rs.tpl",
        include_str!("templates/env/step.rs.tpl"),
    ),
    (
        "README.md",
        "env/README.md.tpl",
        include_str!("templates/env/README.md.tpl"),
    ),
    (
        ".gitignore",
        "gitignore.tpl",
        include_str!("templates/gitignore.tpl"),
    ),
];

/// The templates of `kind`.
const fn templates(kind: Kind) -> &'static [(&'static str, &'static str, &'static str)] {
    match kind {
        Kind::Host => TEMPLATES,
        Kind::Env => ENV_TEMPLATES,
    }
}

/// What `new` will write: the crate's directory and each file, rendered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// The directory to create.
    pub root: PathBuf,
    /// Each file, relative to `root`, with its text.
    pub files: Vec<(PathBuf, String)>,
}

/// Validates `args` and renders every template; writes nothing.
///
/// # Errors
///
/// [`ToolError::Name`] for a name or id, [`ToolError::TesseraPath`] for a
/// checkout that is not one, or [`ToolError::Render`] for a template bug.
pub fn plan(args: &NewArgs, cwd: &Path) -> Result<Plan, ToolError> {
    plan_for(args, cwd, THIS_VERSION)
}

/// [`plan`] as the tool of `version` would render it.
fn plan_for(args: &NewArgs, cwd: &Path, version: ToolVersion) -> Result<Plan, ToolError> {
    names::check_crate(&args.name)?;
    let package = names::package(&args.name);
    names::check_package(&package)?;
    let id = match &args.id {
        Some(id) => names::check_id(id)?,
        None => names::check_id(&names::default_id(&args.name))?,
    };
    let source = match &args.tessera_path {
        Some(path) => Source::Path(checkout(path, cwd)?),
        None => Source::Version,
    };
    let turns = args.turns;
    let req = version.requirement();
    let vars = Vars::default()
        .value("crate_name", args.name.clone())
        .value("py_package", package.clone())
        .value("env_id", id.id.clone())
        .value("env_version", id.version.to_string())
        .value("agents", args.agents.to_string())
        .value("turns", turns.name())
        .value("tool_version", version.full)
        .value("tessera_req", req.clone())
        .value("dep_core", source.dep(&req, "tessera-rl-core", ""))
        .value("dep_macros", source.dep(&req, "tessera-rl-macros", ""))
        .value(
            "dep_pyffi",
            source.dep(
                &req,
                "tessera-rl-pyffi",
                ", features = [\"host\"], optional = true",
            ),
        )
        .value(
            "dep_engine",
            source.dep(&req, "tessera-rl-engine", ", features = [\"testing\"]"),
        )
        .value("dep_num", source.dep(&req, "tessera-rl-num", ""))
        .value("dep_engine_env", source.dep(&req, "tessera-rl-engine", ""))
        .value("py_tessera_req", source.python_requirement(version))
        .flag("snapshots", args.snapshots)
        .flag("path_deps", matches!(source, Source::Path(_)))
        .flag("caret", version.caret())
        .flag("simultaneous", turns == Turns::Simultaneous)
        .flag("sequential", turns == Turns::Sequential)
        .flag("mixed", turns == Turns::Mixed)
        // The Gymnasium adapter takes one agent acting every step.
        .flag("gym", args.agents == 1 && turns == Turns::Simultaneous)
        // PettingZoo interfaces by turns (ADR-0013, ADR-0065 item 6).
        .flag("parallel", turns != Turns::Sequential)
        .flag("aec", turns != Turns::Mixed);
    let templates = templates(args.kind);
    let mut files = Vec::with_capacity(templates.len());
    for &(dest, name, text) in templates {
        let dest = render(name, dest, &vars)?;
        files.push((PathBuf::from(dest), render(name, text, &vars)?));
    }
    let root = args
        .path
        .clone()
        .unwrap_or_else(|| PathBuf::from(&args.name));
    let root = if root.is_absolute() {
        root
    } else {
        cwd.join(root)
    };
    Ok(Plan { root, files })
}

/// Where the Tessera crates come from.
enum Source {
    /// From the registry, with the requirement `dep` is given.
    Version,
    /// A checkout, as a TOML literal string body (no `'`).
    Path(String),
}

impl Source {
    /// The dependency table of `krate`, with `extra` keys; `req` is the
    /// version requirement of a registry source.
    fn dep(&self, req: &str, krate: &str, extra: &str) -> String {
        match self {
            Self::Version => format!("{{ version = \"{req}\"{extra} }}"),
            Self::Path(root) => format!("{{ path = '{root}/crates/{krate}'{extra} }}"),
        }
    }

    /// The `tessera-rl` requirement of the wheel, as `version` gives it.
    fn python_requirement(&self, version: ToolVersion) -> String {
        match self {
            Self::Version => version.python_requirement(),
            Self::Path(_) => "tessera-rl".to_owned(),
        }
    }
}

/// The checkout `path` (relative to `cwd`), checked and made absolute.
fn checkout(path: &Path, cwd: &Path) -> Result<String, ToolError> {
    let fail = |reason| ToolError::TesseraPath {
        path: path.to_path_buf(),
        reason,
    };
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    };
    if !abs.join("crates/tessera-rl-core/Cargo.toml").is_file() {
        return Err(fail(
            "not a Tessera checkout (no crates/tessera-rl-core/Cargo.toml)",
        ));
    }
    let text = abs
        .to_str()
        .ok_or_else(|| fail("not valid UTF-8"))?
        .trim_end_matches(['/', '\\'])
        .to_owned();
    if text.contains('\'') || text.chars().any(char::is_control) {
        return Err(fail("contains a quote or a control character"));
    }
    Ok(text)
}

/// Creates `plan.root` and writes every file; refuses an existing path.
///
/// # Errors
///
/// [`ToolError::Exists`] if the directory or a file exists, or
/// [`ToolError::Io`].
pub fn write(plan: &Plan) -> Result<(), ToolError> {
    if fs::symlink_metadata(&plan.root).is_ok() {
        return Err(ToolError::Exists {
            path: plan.root.clone(),
        });
    }
    let io = |action, path: &Path| {
        let path = path.to_path_buf();
        move |source| ToolError::Io {
            action,
            path,
            source,
        }
    };
    if let Some(parent) = plan.root.parent() {
        fs::create_dir_all(parent).map_err(io("creating", parent))?;
    }
    // `create_dir`, not `create_dir_all`: fails if the directory appeared.
    fs::create_dir(&plan.root).map_err(|source| {
        if source.kind() == std::io::ErrorKind::AlreadyExists {
            ToolError::Exists {
                path: plan.root.clone(),
            }
        } else {
            ToolError::Io {
                action: "creating",
                path: plan.root.clone(),
                source,
            }
        }
    })?;
    for (rel, text) in &plan.files {
        let path = plan.root.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(io("creating", parent))?;
        }
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(io("creating", &path))?;
        file.write_all(text.as_bytes())
            .map_err(io("writing", &path))?;
    }
    Ok(())
}

/// `cargo tessera new`: plans, writes, and reports what it wrote to `out`.
///
/// # Errors
///
/// The errors of [`plan`] and [`write`](fn@write).
pub fn run(args: &NewArgs, cwd: &Path, out: &mut impl Write) -> Result<(), ToolError> {
    let plan = plan(args, cwd)?;
    write(&plan)?;
    let shown = plan.root.display();
    let next = match args.kind {
        Kind::Host => "  with Python: cargo tessera check --python (maturin on the PATH)",
        Kind::Env => "  Rust only: for Python access, scaffold with --kind host (ADR-0062)",
    };
    let lines = [
        format!("created {shown}"),
        format!("  then: cd {shown} && cargo tessera check --bless && cargo tessera check"),
        next.to_owned(),
    ];
    for line in lines {
        // Output to a closed stdout is not an error of `new`.
        let _ = writeln!(out, "{line}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::{THIS_VERSION, TOOL_VERSION, ToolVersion, plan, plan_for, run, write};
    use crate::args::{Kind, NewArgs, Turns};
    use crate::error::ToolError;

    static NEXT: AtomicU32 = AtomicU32::new(0);

    /// A path under the temporary directory that does not exist yet.
    fn scratch(tag: &str) -> PathBuf {
        let k = NEXT.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("cargo-tessera-{tag}-{}-{k}", std::process::id()))
    }

    fn args(name: &str) -> NewArgs {
        NewArgs {
            name: name.to_owned(),
            kind: Kind::Host,
            path: None,
            id: None,
            agents: 1,
            turns: Turns::Simultaneous,
            snapshots: false,
            tessera_path: None,
        }
    }

    /// A fake checkout: just the file `new` looks for.
    fn fake_checkout() -> PathBuf {
        let root = scratch("checkout");
        std::fs::create_dir_all(root.join("crates/tessera-rl-core")).unwrap();
        std::fs::write(root.join("crates/tessera-rl-core/Cargo.toml"), "").unwrap();
        root
    }

    fn file<'a>(plan: &'a super::Plan, rel: &str) -> &'a str {
        plan.files
            .iter()
            .find(|(p, _)| p == Path::new(rel))
            .map(|(_, t)| t.as_str())
            .unwrap()
    }

    #[test]
    fn test_plan_every_variant_renders_without_placeholders() {
        let checkout = fake_checkout();
        for turns in [Turns::Simultaneous, Turns::Sequential, Turns::Mixed] {
            for snapshots in [false, true] {
                for agents in [1, 3] {
                    for path in [None, Some(checkout.clone())] {
                        let mut a = args("my-env");
                        a.turns = turns;
                        a.snapshots = snapshots;
                        a.agents = agents;
                        a.tessera_path = path;
                        let plan = plan(&a, Path::new("/work")).unwrap();
                        assert_eq!(plan.files.len(), 9);
                        for (rel, text) in &plan.files {
                            assert!(!text.contains("{{"), "{rel:?} {turns:?} {snapshots}");
                            assert!(!rel.to_string_lossy().contains("{{"));
                        }
                        let lib = file(&plan, "src/lib.rs");
                        assert_eq!(lib.contains("impl HostSnapshot"), snapshots);
                        assert_eq!(lib.contains("fn acting"), turns != Turns::Simultaneous);
                        assert!(lib.contains("\"my-env/MyEnv-v1\""));
                        let py = file(&plan, "tests/test_adapters.py");
                        assert_eq!(
                            py.contains("check_env"),
                            agents == 1 && turns == Turns::Simultaneous
                        );
                        assert_eq!(py.contains("parallel_api_test"), turns != Turns::Sequential);
                        assert_eq!(
                            py.contains("def test_pettingzoo_aec_api"),
                            turns != Turns::Mixed
                        );
                    }
                }
            }
        }
        std::fs::remove_dir_all(checkout).unwrap();
    }

    #[test]
    fn test_plan_default_uses_caret_from_1_0() {
        let plan = plan(&args("grid"), Path::new("/work")).unwrap();
        assert_eq!(plan.root, Path::new("/work/grid"));
        let toml = file(&plan, "Cargo.toml");
        // core, macros, pyffi, engine and num.
        assert_eq!(toml.matches("version = \"1.0\"").count(), 5, "{toml}");
        assert!(!toml.contains("=\""));
        assert!(!toml.contains("path = "));
        assert!(file(&plan, "pyproject.toml").contains("\"tessera-rl~=1.0\""));
        assert!(file(&plan, "python/grid/__init__.py").contains("grid/Grid-v1"));
    }

    #[test]
    fn test_plan_tessera_path_uses_path_dependencies() {
        let checkout = fake_checkout();
        let mut a = args("grid");
        a.tessera_path = Some(checkout.clone());
        let plan = plan(&a, Path::new("/work")).unwrap();
        let toml = file(&plan, "Cargo.toml");
        assert_eq!(toml.matches("path = '").count(), 5, "{toml}");
        assert!(!toml.contains("version = \"1.0\""));
        assert!(!toml.contains(&format!("\"={TOOL_VERSION}\"")));
        std::fs::remove_dir_all(checkout).unwrap();
    }

    #[test]
    fn test_plan_bad_names_and_paths_refused() {
        assert!(matches!(
            plan(&args("Bad"), Path::new("/w")),
            Err(ToolError::Name(_))
        ));
        let mut a = args("grid");
        a.id = Some("tessera/Grid-v1".to_owned());
        assert!(matches!(plan(&a, Path::new("/w")), Err(ToolError::Name(_))));
        let mut a = args("grid");
        a.tessera_path = Some(scratch("missing"));
        assert!(matches!(
            plan(&a, Path::new("/w")),
            Err(ToolError::TesseraPath { .. })
        ));
    }

    #[test]
    fn test_write_creates_every_file() {
        let root = scratch("write");
        let mut a = args("grid");
        a.path = Some(root.clone());
        a.snapshots = true;
        let mut out = Vec::new();
        run(&a, Path::new("/unused"), &mut out).unwrap();
        for rel in [
            "Cargo.toml",
            "src/lib.rs",
            "tests/check.rs",
            "tests/test_adapters.py",
            "benches/step.rs",
            "pyproject.toml",
            "python/grid/__init__.py",
            "README.md",
            ".gitignore",
        ] {
            assert!(root.join(rel).is_file(), "{rel}");
        }
        assert!(String::from_utf8(out).unwrap().starts_with("created "));
        std::fs::remove_dir_all(root).unwrap();
    }

    fn env_args(name: &str) -> NewArgs {
        NewArgs {
            kind: Kind::Env,
            ..args(name)
        }
    }

    #[test]
    fn test_plan_env_every_variant_renders_without_placeholders() {
        let checkout = fake_checkout();
        for turns in [Turns::Simultaneous, Turns::Sequential, Turns::Mixed] {
            for agents in [1, 3] {
                for path in [None, Some(checkout.clone())] {
                    let mut a = env_args("my-env");
                    a.turns = turns;
                    a.agents = agents;
                    a.tessera_path = path;
                    let plan = plan(&a, Path::new("/work")).unwrap();
                    assert_eq!(plan.files.len(), 7);
                    for (rel, text) in &plan.files {
                        assert!(!text.contains("{{"), "{rel:?} {turns:?}");
                        assert!(!rel.to_string_lossy().contains("{{"));
                    }
                    let lib = file(&plan, "src/lib.rs");
                    assert!(lib.contains("impl Environment for Counter"));
                    assert!(!lib.contains("HostEnvironment"));
                    assert_eq!(lib.contains("fn acting"), turns != Turns::Simultaneous);
                    assert!(lib.contains("\"my-env/MyEnv-v1\""));
                    assert!(lib.contains(&format!("pub const AGENTS: usize = {agents};")));
                    let toml = file(&plan, "Cargo.toml");
                    assert!(toml.contains("[package.metadata.tessera]\nkind = \"env\""));
                    assert!(!toml.contains("pyo3") && !toml.contains("pyffi"));
                    for missing in ["pyproject.toml", "tests/test_adapters.py"] {
                        assert!(plan.files.iter().all(|(p, _)| p != Path::new(missing)));
                    }
                }
            }
        }
        std::fs::remove_dir_all(checkout).unwrap();
    }

    #[test]
    fn test_plan_env_check_reports_first_divergence_by_kind() {
        let plan = plan(&env_args("my-env"), Path::new("/work")).unwrap();
        let check = file(&plan, "tests/check.rs");
        assert!(check.contains("fn first_divergence("));
        for kind in [
            "Inline vs Inline (same process)",
            "Inline vs 4 workers at chunk size",
            "vs the uninterrupted run",
            "first divergence at call {call}",
        ] {
            assert!(check.contains(kind), "{kind}");
        }
        for comparison in [
            "compare!(Kind::InlineInline",
            "compare!(Kind::Workers(chunk)",
            "compare!(Kind::Resume(at)",
            "compare!(Kind::Snapshot",
        ] {
            assert!(check.contains(comparison), "{comparison}");
        }
        assert!(!check.contains("assert_eq!(replay("), "no vector dumps");
        assert!(
            check.contains("fn first_call(self)"),
            "absolute call numbers"
        );
        assert!(check.contains("fn test_report_numbers_calls_as_in_golden_for_every_kind"));
        assert!(!check.contains("two Inline pools disagree"));
    }

    #[test]
    fn test_plan_env_default_uses_caret_from_1_0() {
        let plan = plan(&env_args("grid"), Path::new("/work")).unwrap();
        let toml = file(&plan, "Cargo.toml");
        // core, macros, num and engine.
        assert_eq!(toml.matches("version = \"1.0\"").count(), 4, "{toml}");
        assert!(!toml.contains("=\""));
        assert!(!toml.contains("path = "));
        let checkout = fake_checkout();
        let mut a = env_args("grid");
        a.tessera_path = Some(checkout.clone());
        let plan = super::plan(&a, Path::new("/work")).unwrap();
        let toml = file(&plan, "Cargo.toml");
        assert_eq!(toml.matches("path = '").count(), 4, "{toml}");
        std::fs::remove_dir_all(checkout).unwrap();
    }

    const V0: ToolVersion = ToolVersion {
        full: "0.3.0",
        major: "0",
        minor: "3",
    };
    const V1: ToolVersion = ToolVersion {
        full: "1.0.2",
        major: "1",
        minor: "0",
    };

    #[test]
    fn test_tool_version_requirement_zero_major_is_exact() {
        assert_eq!(V0.requirement(), "=0.3.0");
        assert_eq!(V0.python_requirement(), "tessera-rl==0.3.0");
        assert!(!V0.caret());
    }

    #[test]
    fn test_tool_version_requirement_one_major_is_caret_on_major_minor() {
        assert_eq!(V1.requirement(), "1.0");
        assert_eq!(V1.python_requirement(), "tessera-rl~=1.0");
        assert!(V1.caret());
        let v14 = ToolVersion {
            full: "1.4.0",
            major: "1",
            minor: "4",
        };
        assert_eq!(v14.requirement(), "1.4");
        assert_eq!(v14.python_requirement(), "tessera-rl~=1.4");
    }

    #[test]
    fn test_plan_this_version_is_plan_for_this_version() {
        for a in [args("grid"), env_args("grid")] {
            assert_eq!(
                plan(&a, Path::new("/work")).unwrap(),
                plan_for(&a, Path::new("/work"), THIS_VERSION).unwrap()
            );
        }
    }

    /// Before 1.0 the env scaffold is today's, text included.
    #[test]
    fn test_plan_env_zero_major_keeps_the_exact_pin_and_text() {
        let plan = plan_for(&env_args("grid"), Path::new("/work"), V0).unwrap();
        let toml = file(&plan, "Cargo.toml");
        assert_eq!(toml.matches("version = \"=0.3.0\"").count(), 4, "{toml}");
        assert!(toml.contains(
            "# The Tessera crates at exactly the version of the cargo-tessera that\n\
             # scaffolded this crate: the API is not stable before 1.0 and may change in\n\
             # a minor release. Raise all of them together.\n"
        ));
        assert!(!toml.contains("caret"));
        let readme = file(&plan, "README.md");
        assert!(readme.contains(
            "The Tessera crates are pinned to exactly `=0.3.0`, the version\n\
             of the `cargo-tessera` that scaffolded this crate. The API is not stable\n\
             before 1.0 and a minor release may change it, so move every `tessera-rl*`\n\
             dependency to a new version together, and run `cargo tessera check` after.\n"
        ));
        assert!(!readme.contains("caret"));
    }

    /// From 1.0 the env scaffold takes a caret on `major.minor` (#386).
    #[test]
    fn test_plan_env_one_major_uses_a_caret_on_major_minor() {
        let plan = plan_for(&env_args("grid"), Path::new("/work"), V1).unwrap();
        let toml = file(&plan, "Cargo.toml");
        assert_eq!(toml.matches("version = \"1.0\"").count(), 4, "{toml}");
        assert!(!toml.contains("\"="), "{toml}");
        assert!(!toml.contains("at exactly the version"), "{toml}");
        let readme = file(&plan, "README.md");
        assert!(readme.contains("required as `\"1.0\"`"), "{readme}");
        assert!(!readme.contains("pinned to exactly"), "{readme}");
    }

    /// Before 1.0 the host scaffold is today's, text included.
    #[test]
    fn test_plan_host_zero_major_keeps_the_exact_pin_and_text() {
        let plan = plan_for(&args("grid"), Path::new("/work"), V0).unwrap();
        let toml = file(&plan, "Cargo.toml");
        assert_eq!(toml.matches("version = \"=0.3.0\"").count(), 5, "{toml}");
        assert!(toml.contains(
            "# The Tessera crates at exactly the version of the cargo-tessera that\n\
             # scaffolded this crate: the host Rust API is excluded from the 1.x\n\
             # stability promise (ADR-0094 item 3) and may change in a minor release.\n\
             # Raise all of them together.\n"
        ));
        assert!(!toml.contains("caret"));
        let readme = file(&plan, "README.md");
        assert!(
            readme.contains("The Tessera crates are pinned to exactly `=0.3.0`, the version\n")
        );
        assert!(!readme.contains("caret"));
        assert!(file(&plan, "pyproject.toml").contains("\"tessera-rl==0.3.0\""));
    }

    /// From 1.0 the host scaffold follows the env one, a caret on
    /// `major.minor`, and says that its Rust API may still change in a minor
    /// release (#386).
    #[test]
    fn test_plan_host_one_major_uses_a_caret_on_major_minor() {
        let plan = plan_for(&args("grid"), Path::new("/work"), V1).unwrap();
        let toml = file(&plan, "Cargo.toml");
        assert_eq!(toml.matches("version = \"1.0\"").count(), 5, "{toml}");
        assert!(!toml.contains("\"="), "{toml}");
        assert!(!toml.contains("at exactly the version"), "{toml}");
        assert!(toml.contains("(ADR-0094 item 3)"), "{toml}");
        let readme = file(&plan, "README.md");
        assert!(readme.contains("required as `\"1.0\"`"), "{readme}");
        assert!(readme.contains("(ADR-0094 item 3)"), "{readme}");
        assert!(!readme.contains("pinned to exactly"), "{readme}");
        let pyproject = file(&plan, "pyproject.toml");
        assert!(pyproject.contains("\"tessera-rl~=1.0\""), "{pyproject}");
        assert!(!pyproject.contains("=="), "{pyproject}");
    }

    /// The env kind's lints are the workspace's (REVIEW-design-r1): every
    /// clippy lint the workspace denies is denied in the scaffold, and its
    /// clippy.toml bans exactly the workspace's ADR-0008 methods.
    #[test]
    fn test_plan_env_lints_match_the_workspace() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let plan = plan(&env_args("grid"), Path::new("/work")).unwrap();
        let toml = file(&plan, "Cargo.toml");
        let workspace = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
        let section = |text: &str, head: &str| -> Vec<String> {
            text.split(head)
                .nth(1)
                .unwrap_or("")
                .lines()
                .skip(1)
                .take_while(|l| !l.starts_with('['))
                .filter(|l| l.contains("\"deny\""))
                .map(|l| l.trim().to_owned())
                .collect()
        };
        let want = section(&workspace, "[workspace.lints.clippy]");
        assert!(want.len() > 5, "{want:?}");
        let got = section(toml, "[lints.clippy]");
        for lint in &want {
            // The scaffold forbids unsafe code outright.
            let unsafe_only = lint.starts_with("multiple_unsafe_ops_per_block")
                || lint.starts_with("undocumented_unsafe_blocks");
            assert!(
                unsafe_only || got.contains(lint),
                "{lint} missing from the scaffold"
            );
        }
        assert!(toml.contains("unsafe_code = \"forbid\""));
        assert!(toml.contains("missing_docs = \"deny\""));
        let methods = |text: &str| -> Vec<String> {
            text.lines()
                .filter(|l| l.trim_start().starts_with("{ path = "))
                .map(|l| l.trim().to_owned())
                .collect()
        };
        let clippy = std::fs::read_to_string(root.join("clippy.toml")).unwrap();
        let want = methods(&clippy);
        assert!(want.len() > 50, "{}", want.len());
        assert_eq!(methods(file(&plan, "clippy.toml")), want);
    }

    /// `--kind host` is the default, and the host files carry no kind
    /// marker: their output is what it was before #628.
    #[test]
    fn test_plan_host_kind_is_the_default_and_unmarked() {
        let a = args("grid");
        assert_eq!(a.kind, Kind::default());
        let plan = plan(&a, Path::new("/work")).unwrap();
        assert_eq!(plan.files.len(), 9);
        for (rel, text) in &plan.files {
            assert!(!text.contains("metadata.tessera"), "{rel:?}");
        }
        assert!(
            plan.files
                .iter()
                .all(|(p, _)| p != Path::new("clippy.toml"))
        );
    }

    #[test]
    fn test_write_env_creates_every_file() {
        let root = scratch("write-env");
        let mut a = env_args("grid");
        a.path = Some(root.clone());
        let mut out = Vec::new();
        run(&a, Path::new("/unused"), &mut out).unwrap();
        for rel in [
            "Cargo.toml",
            "clippy.toml",
            "src/lib.rs",
            "tests/check.rs",
            "benches/step.rs",
            "README.md",
            ".gitignore",
        ] {
            assert!(root.join(rel).is_file(), "{rel}");
        }
        assert!(!root.join("pyproject.toml").exists());
        let out = String::from_utf8(out).unwrap();
        assert!(out.contains("--kind host"), "{out}");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn test_write_existing_directory_refused_and_untouched() {
        let root = scratch("exists");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("keep.txt"), "mine").unwrap();
        let mut a = args("grid");
        a.path = Some(root.clone());
        let p = plan(&a, Path::new("/unused")).unwrap();
        assert!(matches!(write(&p), Err(ToolError::Exists { .. })));
        let mut out = Vec::new();
        assert!(matches!(
            run(&a, Path::new("/unused"), &mut out),
            Err(ToolError::Exists { .. })
        ));
        let entries: Vec<_> = std::fs::read_dir(&root).unwrap().collect();
        assert_eq!(entries.len(), 1, "nothing written");
        assert_eq!(
            std::fs::read_to_string(root.join("keep.txt")).unwrap(),
            "mine"
        );
        std::fs::remove_dir_all(root).unwrap();
    }
}
