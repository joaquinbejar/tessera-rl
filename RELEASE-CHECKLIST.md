<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->

# Release checklist

The maintainer runs these steps in order. A step that fails stops the
release. The tag, the published packages and the release all identify one
reviewed tree: the frozen SHA.

## 1. Freeze

- [ ] All release PRs are merged: the facade prelude and `debug-checks`, the
      README, the CI fork guard, and this CHANGELOG and checklist.
- [ ] `python3 scripts/changelog_draft.py --check CHANGELOG.md <last tag>`
      exits 0: every feat, fix, perf, deprecate, breaking and
      non-conventional commit since the last tag is mentioned (by its PR or
      issue number) in `[Unreleased]`. Add an entry for each listed commit,
      or justify its omission in the release PR. `python3
      scripts/changelog_draft.py <last tag>` prints a draft to start from
      (SPEC 20.1, #350).
- [ ] Breaking changes since the last release (ADR-0094 item 7): none to
      the stable surface, or this is a major release. `make facade-api` is
      green, and `git diff <last tag> -- api/tessera-rl.api` lists what the
      facade's public API changed since then: every removed or changed line
      is a candidate break, to name in the CHANGELOG. The same for Python:
      `make py-api` is green, and `git diff <last tag> --
      api/tessera-rl-py.api` lists the stable Python surface's changes.
- [ ] MSRV and Python floor (ADR-0094 item 6): the workspace `rust-version`
      is at most 4 stable Rust releases behind the newest stable, and CI's
      `msrv` job is green on the frozen SHA. A raise since the last tag is
      allowed only in a minor or major release, with a CHANGELOG entry;
      likewise a raise of the Python floor (`requires-python`, abi3).
- [ ] Host protocols (ADR-0094 item 4): `PROTOCOLS` in
      `python/tessera_rl/_host.py` still accepts every protocol a 1.x release
      has supported (1 and 2 at 1.0), and `tests/format_fixtures.toml`'s host
      protocol tests are green. Dropping one needs a major release.
- [ ] The CHANGELOG heading carries the actual release date
      (`## [<version>] - <YYYY-MM-DD>`). If the release slips, the last PR before
      the freeze corrects it. Nothing changes the tree after the freeze.
- [ ] Record the frozen `main` SHA. Nothing merges after it until the tag.
- [ ] `make pre-push` is green on a clean checkout of that SHA.
- [ ] The full CI matrix is green on that SHA.
- [ ] Dispatch `wheels.yml` on the frozen SHA (with the coordinator's
      approved window) and require every leg green, the Windows leg
      (`W0 (x86_64-pc-windows-msvc)`, #350) included: its first run must not
      be the release's. Record the run id; `pypi.yml` takes it as
      `wheels_run_id`.
- [ ] Replay format: any addition after the first release bumps the replay
      version (`crates/tessera-rl-engine/src/replay/format.rs`). Fields
      reserved in version 1 before that release (ADR-0075, ADR-0079,
      ADR-0081, ADR-0088) are part of version 1.
- [ ] Issue #40's evidence (the downstream test selection on an immutable
      commit) is recorded against that SHA.
- [ ] External consumer check: a throwaway crate outside the repository,
      with `tessera-rl = { git = "<repo>", rev = "<frozen SHA>" }` and no
      lockfile, builds and runs the downstream toy environment.

## 2. Scans, on the frozen SHA, before any publication

- [ ] Secret scan of the full history of every ref, including the pull
      request refs, which become public with the repository:
      `git clone --mirror <repo>`, then
      `git fetch origin '+refs/pull/*:refs/remotes/pull/*'`, then gitleaks
      over all refs. No findings. (The earlier audit scanned the local and
      `origin` refs only.)
- [ ] Scan of the tracked files and the history for internal hostnames, IP
      addresses, local paths and private service names, each finding
      classified. Decided for 0.1.0: the short runner and machine names
      (the self-hosted runner labels and short host names) stay; they
      carry no domain or address. Anything else found stops the release.

## 3. Packages

The publishable crates (every member of `crates/` except `tessera-rl-py`,
which has `publish = false`; 18 crates) depend on each other at the release
version, which is not on crates.io yet, so a single crate cannot be packaged or dry-run on its own before the
ones it depends on are published (`cargo package -p tessera-rl-core` alone
fails: `tessera-rl-num ^<version>` is not on the registry). They are packaged,
verified and published together, in one cargo invocation: cargo orders them
by dependency (for example `tessera-rl-num` before `tessera-rl-core`,
`tessera-rl-core` before `tessera-rl-engine`, and the facade `tessera-rl`
after every crate it re-exports), verifies each against the others
through a local overlay registry, and on a real publish waits for each to
appear in the index before the next.

Always from a fresh clone of the frozen SHA, with a fresh target directory
and a **writable Cargo home** (`$CARGO_HOME`, by default `~/.cargo`).
Verification unpacks the overlay packages into the Cargo home's
registry. When the Cargo home cannot be written (a sandbox, or read-only
permissions), cargo 1.99.1 fails while verifying `tessera-rl-core` with the
misleading internal error "no hash listed for tessera-rl-num v0.1.0". This
was reproduced with a read-only copy of a Cargo home, and the same command
passes with a writable one; it is what failed in one review run.

```text
git clone <repo> release && cd release && git checkout <frozen SHA>
export CARGO_TARGET_DIR="$PWD/../release-target"
test -w "${CARGO_HOME:-$HOME/.cargo}"   # must succeed
cargo package --locked \
  -p tessera-rl-num -p tessera-rl-macros -p tessera-rl-simd \
  -p tessera-rl-core -p tessera-rl-engine -p tessera-rl-classic \
  -p tessera-rl-games -p tessera-rl-ops -p tessera-rl-world \
  -p tessera-rl-render -p tessera-rl-search -p tessera-rl-markets \
  -p tessera-rl-rts -p tessera-rl-league -p tessera-rl-onnx \
  -p tessera-rl -p cargo-tessera-rl
cargo publish --dry-run --locked <the same 17 -p flags>
# Dry-run tessera-rl-pyffi against the local overlay using its 7-crate closure:
cargo package --locked \
  -p tessera-rl-num -p tessera-rl-macros -p tessera-rl-simd \
  -p tessera-rl-core -p tessera-rl-engine -p tessera-rl-classic \
  -p tessera-rl-pyffi --features pyo3/extension-module
cargo publish --dry-run --locked <the same 7 -p flags and --features pyo3/extension-module>
# Real publish: publish the 17 -p crates above first, then dry-run and publish
# -p tessera-rl-pyffi --features pyo3/extension-module against the live index.
```

- [ ] Manifest metadata meets the crates.io server-side limits, which
      neither `cargo package` nor `cargo publish --dry-run` checks: at most
      5 keywords, each at most 20 characters, ASCII letters, digits, `_`,
      `-` or `+`, starting with a letter or digit; every category a valid
      crates.io slug (`https://crates.io/api/v1/categories/<slug>`);
      `description` and `license` present in every crate; each `.crate`
      file under 10 MB. (The first real publish of 0.1.0 was refused for a
      22-character keyword.)
- [ ] `cargo package` packages all 18 and prints `Verifying` for each,
      with no error (not `--no-verify`).
- [ ] `cargo publish --dry-run` ends with "aborting upload due to dry run"
      for each of the 18.
- [ ] Package contents (`tar -tzf
      $CARGO_TARGET_DIR/package/<crate>-<version>.crate`): the crate's `src/`,
      `tests/`, `benches/`, `README.md`, the normalized `Cargo.toml`,
      `Cargo.toml.orig`, `Cargo.lock` and `.cargo_vcs_info.json`, plus the
      expected assets: the golden and reference data under `tests/` of
      `tessera-rl-classic` and `tessera-rl-games`, the Grid layouts under
      `src/grid/layouts/` of `tessera-rl-classic`, the trybuild cases under
      `tests/ui/` of `tessera-rl-macros`, and the vendored math source and
      its licence in `tessera-rl-num`. Nothing from the repository's
      `examples/`, `results/`, `tools/`, `docs/`, `compat/` or `.github/`
      (crate-local Rust examples and reference scripts inside individual
      crates are expected).
- [ ] Path-only dev-dependencies (`tessera-rl-connect4-ref`, and the facade
      and core in `tessera-rl-macros`) are absent from the normalized
      manifests.
- [ ] The facade's package `README.md` is byte-identical to the repository
      README.
- [ ] The same `cargo publish` command without `--dry-run` publishes the
      18 crates. Every crate already on crates.io is owned by the
      maintainer; a crate published for the first time is a new name, free
      on crates.io before the publish.
- [ ] After publishing: a throwaway crate with `tessera-rl = "<version>"`
      resolves from crates.io and builds the downstream toy environment.

## 4. Tag and release

- [ ] Create the annotated tag `v<version>` on the frozen SHA and push it.
- [ ] Create the GitHub release from the CHANGELOG section.
- [ ] docs.rs builds every crate.
- [ ] Upload no file named `SHA256SUMS-assets` or `*.cyclonedx.json` to the
      release by hand: `pypi.yml`'s `release-assets` job adds them, and it
      never replaces an existing asset.

- [ ] After `pypi.yml` finishes: download one wheel and one SBOM from the
      GitHub release and run
      `gh attestation verify <file> -R joaquinbejar/tessera-rl` on each; both
      pass. PyPI's page lists an attestation for every file (see "Verifying
      a release" below).

### Verifying a release (signing, attestations, SBOMs; #350)

Signing is keyless: Sigstore, through GitHub's OIDC identity of the workflow
that built or published the file. There is no key to keep, rotate or lose.
Offline signing keys would need an ADR.

- **PyPI.** `pypi.yml` publishes by trusted publishing, and
  `gh-action-pypi-publish` uploads a PEP 740 attestation with every file.
  The `release-assets` job checks that PyPI lists one per wheel, from
  `joaquinbejar/tessera-rl`, workflow `pypi.yml`
  (`scripts/pypi_attestations.py`). PyPI's project page shows them per file.
- **GitHub.** `release-assets` attests the six wheels and every SBOM with
  `actions/attest-build-provenance`. Verify a downloaded file with
  `gh attestation verify <file> -R joaquinbejar/tessera-rl`.
- **SBOMs.** Every wheel carries a CycloneDX SBOM of its Rust dependencies
  at `<dist>.dist-info/sboms/tessera-rl-py.cyclonedx.json`, checked by the
  wheel job (`tools/sbom_check.py`). The release also carries the following
  (`scripts/crates_sbom.py`, from Cargo.lock), and `SHA256SUMS-assets` holds
  the sums of the wheels and SBOMs:
  - each wheel's SBOM, as `<wheel name>.cyclonedx.json`;
  - `tessera-rl-<version>-crates.cyclonedx.json`, for the crates published
    to crates.io.
- **If `release-assets` fails after the upload.** PyPI is already published,
  and its files cannot be uploaded again. Fix the cause, then rerun only the
  failed job of that `pypi.yml` run ("Re-run failed jobs"). It reuses the
  run's `pypi-dist-<run>` artifact, which is kept for 7 days. The upload
  never clobbers: if some assets were already uploaded, delete only those
  from the release before the rerun.

## 5. Public repository

Before the repository is made public:

- [ ] The CI guard is merged: the self-hosted jobs are skipped for a pull
      request from a fork that leaves the workflow unchanged (see the CI
      note below).
- [ ] The persistence and host credentials of the three self-hosted
      runners (the x86-64 one and the two M4 ones) have been reviewed: what a job
      can reach on each host, and what it can leave behind.
- [ ] Decided for 0.1.0: the specification, the ADRs and the agent notes
      stay out of the repository. The CHANGELOG states that code, comments
      and documents cite them.

The flip, by the coordinator, in this order:

1. [ ] Disable GitHub Actions on the repository, and confirm that no
       workflow run is queued or running.
2. [ ] Make the repository public.
3. [ ] Set workflow approval to **all outside contributors** (not only
       first-time contributors).
4. [ ] Read the setting back and confirm it.
5. [ ] Re-enable GitHub Actions.
6. [ ] If a fork is available, test once with an unmodified fork pull
       request: no self-hosted job may run.

Fallback, if GitHub refuses step 3 while Actions are disabled:

1. Take the three self-hosted runners offline.
2. Enable Actions, set the approval to all outside contributors, and read
   it back.
3. Cancel every workflow run created while Actions were enabled without
   that setting, and confirm that no run is queued, waiting or in
   progress. The new setting does not gate a run queued before it was
   set.
4. Only then bring the runners back online.

Approver rule: by default a workflow run from a fork is never approved. A
maintainer reads the contribution and pushes it to a branch of this
repository, where CI runs.

CI note: every job of `ci.yml` runs on self-hosted runners, except the two
GitHub-hosted Windows jobs (`windows-python`, `windows-native-wait`, #358),
which run only on pushes to `main` and on `workflow_dispatch` in this
repository, never for a pull request. The self-hosted jobs' guard only
skips them for a fork pull request that leaves the workflow unchanged: a
fork's pull request runs the workflow files of its own head, so it can edit
the guard or add a workflow. The approval setting is the control that must
stay on.

## 6. After the release

- [ ] Announce the release with its stated limits (CHANGELOG, "Not
      included" and "Known deviations").
- [ ] Open the next development section in the CHANGELOG.
- [ ] Follow-up: a GitHub-hosted CI job for pull requests from forks, once
      hosted runners can be tested on the public repository.

## Docs site (owner's step, #375)

`site.yml` builds and checks the site on every push to `main` and uploads it
as the `site` artifact; it deploys nothing. To publish:

- [ ] Download the newest `site` artifact of `main`, or run `make site`
      locally (`target/site`), and look at the index, Getting started, the
      Python API and the benchmarks page.
- [ ] In the repository settings, set GitHub Pages' source to GitHub Actions.
- [ ] Add a deploy job to `site.yml` (`actions/configure-pages`,
      `actions/upload-pages-artifact`, `actions/deploy-pages`, pinned by
      SHA, with `pages: write` and `id-token: write` on that job only), or
      deploy the artifact by hand.
- [ ] Any custom domain: the DNS record and the Pages setting.

