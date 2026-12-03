# SPDX-License-Identifier: MIT OR Apache-2.0
"""Which CI jobs may run on either Linux x86-64 host, and which stay on xaskar."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
CI = (WORKFLOWS / "ci.yml").read_text()
WHEELS = (WORKFLOWS / "wheels.yml").read_text()

FORK_GUARD = (
    "if: github.event_name == 'push' || "
    "github.event.pull_request.head.repo.full_name == github.repository"
)
HOST_PRINT = "- run: hostname && grep -m1 'model name' /proc/cpuinfo"
MOVED = [
    "fmt",
    "fuzz-check",
    "build-id",
    "loom",
    "msrv",
    "docs",
    "readme",
    "pufferlib",
    "python",
    "facade-features",
    "burn-check",
]
ON_XASKAR = ["gungraun", "deny"]


def _jobs(text):
    body = text.split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([A-Za-z0-9_-]+):\n", body, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))


JOBS = _jobs(CI)


def _runs_on(job):
    return re.search(r"^    runs-on: (.*)$", JOBS[job], re.M).group(1)


@pytest.mark.parametrize("job", MOVED)
def test_ci_moved_job_runs_on_either_linux_host_and_names_it(job):
    assert _runs_on(job) == "[self-hosted, linux-x64]"
    steps = JOBS[job].split("    steps:\n", 1)[1]
    first = re.search(r"^      - .*$", steps, re.M).group(0)
    assert first == "      " + HOST_PRINT


@pytest.mark.parametrize("job", ON_XASKAR)
def test_ci_pinned_job_stays_on_xaskar(job):
    assert _runs_on(job) == "[self-hosted, xaskar]"


def test_ci_only_the_moved_jobs_use_linux_x64():
    assert sorted(j for j in JOBS if "linux-x64" in _runs_on(j)) == sorted(MOVED)
    assert "linux-x64" not in WHEELS


@pytest.mark.parametrize(
    "job,entries",
    [
        ("clippy-test", ["os: [xaskar, m4-linux-arm64, m4]"]),
        ("math-diff", ["os: [xaskar, m4-linux-arm64]"]),
        ("musl", ["- os: xaskar\n            target: x86_64-unknown-linux-musl"]),
    ],
)
def test_ci_matrix_job_keeps_its_xaskar_entry(job, entries):
    assert _runs_on(job) == '[self-hosted, "${{ matrix.os }}"]'
    for entry in entries:
        assert entry in JOBS[job]


def test_ci_merge_condition_job_names_are_unchanged():
    assert "name: clippy and test (${{ matrix.os }})" in JOBS["clippy-test"]
    assert "name: math differential (${{ matrix.os }})" in JOBS["math-diff"]


def test_ci_wheels_linux_x86_64_stays_on_xaskar():
    assert "- runner: xaskar" in WHEELS


@pytest.mark.parametrize("job", sorted(JOBS))
def test_ci_self_hosted_job_keeps_the_fork_guard(job):
    if "self-hosted" in _runs_on(job):
        assert FORK_GUARD in JOBS[job]


def test_ci_python_job_expects_fp_traps():
    # #225: on x86-64 the unmasked FP boundary test must not skip.
    assert re.search(r'^    env:\n(?:      .*\n)*?      TESSERA_EXPECT_FP_TRAPS: "1"$', JOBS["python"], re.M)


def test_ci_python_job_requires_dash():
    # The bless workflow's run blocks are checked under dash there, never skipped.
    assert re.search(r'^    env:\n(?:      .*\n)*?      TESSERA_REQUIRE_DASH: "1"$', JOBS["python"], re.M)


def test_ci_only_the_python_job_requires_dash():
    assert [j for j, body in JOBS.items() if "TESSERA_REQUIRE_DASH" in body] == ["python"]
    assert "TESSERA_REQUIRE_DASH" not in WHEELS


def test_ci_only_the_python_jobs_expect_fp_traps():
    # The Linux suite and the Windows suite (#358): both on x86-64.
    assert sorted(j for j, body in JOBS.items() if "TESSERA_EXPECT_FP_TRAPS" in body) == ["python", "windows-python"]


MAKEFILE = (ROOT / "Makefile").read_text()
EXAMPLE = ROOT / "examples" / "host_orderbook"


def test_ci_python_job_runs_the_host_example_after_the_test_host_wheel():
    steps = JOBS["python"]
    assert "run: make py-test-orderbook" in steps
    assert steps.index("run: make py-test-host") < steps.index("run: make py-test-orderbook")


def test_ci_host_example_target_checks_installs_and_tests_the_example():
    target = MAKEFILE.split("\npy-test-orderbook:\n", 1)[1].split("\n\n", 1)[0]
    assert "cargo fmt --manifest-path $(ORDERBOOK) --check" in target
    assert "cargo clippy --manifest-path $(ORDERBOOK) --all-targets --locked -- -D warnings" in target
    assert "--reinstall ./examples/host_orderbook" in target
    assert "--group torch pytest -q tests/python/test_host_orderbook.py" in target
    assert target.rstrip().endswith("uv sync --locked --python 3.11 || status=1; exit $$status")
    assert "ORDERBOOK = examples/host_orderbook/Cargo.toml" in MAKEFILE


def test_ci_host_example_is_its_own_unpublished_workspace_with_a_lockfile():
    manifest = (EXAMPLE / "Cargo.toml").read_text()
    assert "\n[workspace]\n" in manifest and "publish = false" in manifest
    assert (EXAMPLE / "Cargo.lock").is_file()
    assert '"examples/host_orderbook"' in (ROOT / "Cargo.toml").read_text().split("default-members", 1)[0]
    pyproject = (EXAMPLE / "pyproject.toml").read_text()
    assert '"example/OrderBook-v1" = "tessera_example_orderbook._tessera_host:make"' in pyproject


# Windows CI (#358): GitHub-hosted windows-2025, never the owner's box.
WINDOWS_JOBS = ["windows-python", "windows-native-wait"]


def _wheels_job(name):
    return _jobs(WHEELS)[name]


WINDOWS_IF = (
    "if: github.repository == 'joaquinbejar/tessera-rl' && "
    "(github.event_name == 'workflow_dispatch' || "
    "(github.event_name == 'push' && github.ref == 'refs/heads/main'))"
)


@pytest.mark.parametrize("job", WINDOWS_JOBS)
def test_ci_windows_job_is_hosted_guarded_and_timed(job):
    assert re.fullmatch(r"windows-\d{4}", _runs_on(job)), _runs_on(job)
    # Main pushes and dispatch only, never per pull request (#358).
    assert WINDOWS_IF in JOBS[job]
    assert FORK_GUARD not in JOBS[job]
    assert "if: false" not in JOBS[job]
    assert re.search(r"^    timeout-minutes: \d+$", JOBS[job], re.M)
    assert re.search(r"^    defaults:\n      run:\n(?:        #.*\n)*        shell: bash$", JOBS[job], re.M)


def test_ci_windows_python_job_is_the_wheels_windows_call():
    # One source of truth: the same wheel_job.sh call, with the same pinned
    # rustup-init and uv sha256, as wheels.yml's Windows leg (#350).
    call = re.compile(r'scripts/wheel_job\.sh x86_64-pc-windows-msvc "" ([0-9a-f]{64}) ([0-9a-f]{64}) release')
    ci = call.search(JOBS["windows-python"])
    wheels = call.search(_wheels_job("windows"))
    assert ci and wheels and ci.groups() == wheels.groups()
    # The workflow-level RUSTFLAGS would be refused by wheel_job.sh (#874).
    assert "RUSTFLAGS: -D warnings" in CI.split("\njobs:", 1)[0]
    assert "      - run: env -u RUSTFLAGS scripts/wheel_job.sh x86_64-pc-windows-msvc " in JOBS["windows-python"]
    assert re.search(r"^    timeout-minutes: 120$", JOBS["windows-python"], re.M)
    assert "if: always()" in JOBS["windows-python"] and "checks.json" in JOBS["windows-python"]



def _env_names(block):
    # The keys of every `env:` mapping in a YAML text block, by indentation.
    names, indent = set(), None
    for line in block.splitlines():
        stripped = line.lstrip()
        depth = len(line) - len(stripped)
        if indent is not None and stripped and not stripped.startswith("#"):
            if depth > indent:
                names.add(stripped.split(":", 1)[0])
                continue
            indent = None
        if stripped == "env:":
            indent = depth
    return names


def test_ci_windows_python_env_carries_no_other_refused_build_variable():
    # #874: the Windows job never runs per pull request, so pin here that
    # RUSTFLAGS (removed by `env -u`) is the only name of wheel_job.sh's
    # refused set the step can inherit.
    script = (ROOT / "scripts" / "wheel_job.sh").read_text()
    refused = set(re.search(r'^BUILD_VARS="([^"]*)"', script, re.M).group(1).split())
    assert "RUSTFLAGS" in refused and "RUSTC_WRAPPER" in refused
    job = JOBS["windows-python"]
    names = _env_names(CI.split("\njobs:", 1)[0]) | _env_names(job)
    names |= set(re.findall(r'echo "([A-Z_][A-Z0-9_]*)=.*>> "\$GITHUB_ENV"', job))
    assert {"RUSTFLAGS", "WHEEL_RUN", "WHEEL_COMMIT"} <= names
    assert names & refused == {"RUSTFLAGS"}
    assert not [n for n in names if n.startswith(("CARGO_PROFILE_", "CARGO_TARGET_"))]


def test_ci_windows_native_wait_runs_the_backend_test_with_a_verified_rustup():
    job = JOBS["windows-native-wait"]
    assert re.search(r"^    timeout-minutes: 45$", job, re.M)
    assert "cargo test -p tessera-rl-engine --test sync --locked test_every_wait_backend_matches_inline -- --exact" in job
    install = re.search(r"scripts/install_rustup\.sh x86_64-pc-windows-msvc ([0-9a-f]{64}) ", job)
    wheels = re.search(r'scripts/wheel_job\.sh x86_64-pc-windows-msvc "" ([0-9a-f]{64}) ', _wheels_job("windows"))
    assert install and wheels and install.group(1) == wheels.group(1)
    # The verified install comes before any cargo step.
    assert job.index("install_rustup.sh") < job.index("cargo test")


INSTALL = (ROOT / "scripts" / "install_rustup.sh").read_text()
WHEEL_JOB = (ROOT / "scripts" / "wheel_job.sh").read_text()


def test_install_rustup_verifies_the_sha_before_running_rustup_init():
    check = INSTALL.index('if [ "$got" != "$rustup_sha" ]; then')
    run = INSTALL.index('"$init" -y --no-modify-path --profile minimal --default-toolchain none')
    assert INSTALL.index("curl --proto '=https' --tlsv1.2") < check < run
    assert "RUSTUP_VERSION=1.29.3" in INSTALL


def test_every_wheel_leg_installs_rustup_through_the_verified_script():
    # wheel_job.sh runs no rustup-init of its own: every leg (each wheels.yml
    # matrix entry and the Windows leg) goes through install_rustup.sh with
    # its own pinned sha256.
    assert 'bash "$(dirname "$0")/install_rustup.sh" "$target" "$rustup_sha" "$WHEEL_RUN"' in WHEEL_JOB
    assert "rustup-init" not in WHEEL_JOB.replace("install_rustup.sh", "")
    assert "RUSTUP_VERSION" not in WHEEL_JOB


def test_ci_workflow_can_be_dispatched_for_the_windows_jobs():
    head = CI.split("\njobs:\n", 1)[0]
    assert re.search(r"^on:\n(?:.*\n)*?  workflow_dispatch:$", head, re.M)


def test_ci_only_the_windows_jobs_are_hosted():
    hosted = sorted(j for j in JOBS if "self-hosted" not in _runs_on(j))
    assert hosted == sorted(WINDOWS_JOBS), hosted


def test_ci_windows_python_computes_the_sbom_inputs_with_git_before_the_wheel_job():
    # #654: wheel_job.sh needs the commit and its time; the hosted checkout has .git.
    job = JOBS["windows-python"]
    step = re.search(r"^      - name: The commit and its time\n        run: \|\n((?:          .*\n)+)", job, re.M)
    assert step, job
    assert 'echo "WHEEL_COMMIT=$(git rev-parse HEAD)" >> "$GITHUB_ENV"' in step.group(1)
    assert 'echo "SOURCE_DATE_EPOCH=$(git log -1 --format=%ct HEAD)" >> "$GITHUB_ENV"' in step.group(1)
    assert job.index("actions/checkout@") < job.index("The commit and its time") < job.index("scripts/wheel_job.sh")
