# SPDX-License-Identifier: MIT OR Apache-2.0
"""The CI steps that load the real ONNX Runtime (ADR-0057): pinned wheels,
no installed tools, telemetry off, and a no-network ephemeral container on
Linux hosts with Docker."""

import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CI = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
FETCH = (ROOT / "scripts" / "fetch_onnxruntime.py").read_text()
RUNNER = (ROOT / "scripts" / "onnx_test.sh").read_text()

# The wheels whose library spike S1 examined (ADR-0057), and that library:
# (wheel, wheel sha256 = PyPI's digest, library, library sha256).
PINNED = [
    (
        "onnxruntime-1.31.1-cp313-cp313-manylinux_2_28_x86_64.whl",
        "74a6a52994616c4d18b33db1e13c226333a70a6ba07480a5cab9c2a50dff1430",
        "libonnxruntime.so.1.31.1",
        "fc44112fbe06d7d689c57e11d3862031f64711007e4ee020f8eed5185fd2c1d3",
    ),
    (
        "onnxruntime-1.31.1-cp313-cp313-manylinux_2_28_aarch64.whl",
        "dcaedc50333876f3829ab966b242147f0e548229e29c36fe44622ecf748c25ee",
        "libonnxruntime.so.1.31.1",
        "8aa3b76b28c778a2b1dd660d34161adb1d508c9ccd04ff9dc80e26eca5df8467",
    ),
    (
        "onnxruntime-1.31.1-cp312-cp312-macosx_14_0_arm64.whl",
        "96dd2564b10ea7153ad9c207e7cd8e5917cb3ba521e0e0a62ac03486fdc8d56c",
        "libonnxruntime.1.31.1.dylib",
        "d586cbe89effc085a09d3341b3cfbd5c322517f9d397aeb20814af21433f2b36",
    ),
]
HEX64 = re.compile(r"\b[0-9a-f]{64}\b")


def _job(name):
    body = CI.split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([A-Za-z0-9_-]+):\n", body, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))[name]


CLIPPY_TEST = _job("clippy-test")


def _onnx_steps():
    steps = CLIPPY_TEST.split("    steps:\n", 1)[1]
    # A step's own first line (its run command) names onnx; comments that
    # precede a step belong to the previous chunk and are not counted.
    return [s for s in re.split(r"^      - ", steps, flags=re.M) if "onnx" in s.split("\n", 1)[0]]


def test_onnx_wheels_and_libraries_are_pinned_by_sha256():
    for wheel, sha, library, library_sha in PINNED:
        assert re.search(
            rf'{re.escape(wheel)}",\n\s+"{sha}",\n\s+"{re.escape(library)}",\n\s+"{library_sha}"',
            FETCH,
        ), wheel
    assert "if got != sha256:" in FETCH
    assert "if got != library_sha256:" in FETCH
    # The library is checked before it is written.
    assert FETCH.index("if got != library_sha256:") < FETCH.index("path.write_bytes(payload)")


def test_onnx_pins_live_only_in_the_fetch_script():
    pinned = {h for _, sha, _, lib in PINNED for h in (sha, lib)}
    assert set(HEX64.findall(FETCH)) == pinned
    for text in (CI, RUNNER):
        assert not pinned & set(HEX64.findall(text))
    assert "python3 scripts/fetch_onnxruntime.py" in CLIPPY_TEST


def test_onnx_fetch_version_matches_compat_targets():
    targets = tomllib.loads((ROOT / "compat" / "targets.toml").read_text())
    pinned = targets["env"]["main"]["onnxruntime"]
    assert f'VERSION = "{pinned}"' in FETCH
    assert all(f"onnxruntime-{pinned}-" in wheel for wheel, *_ in PINNED)


def test_onnx_fetch_installs_and_imports_nothing():
    imports = set(re.findall(r"^import (\w+)|^from (\w+)", FETCH, re.M))
    names = {a or b for a, b in imports}
    assert names <= {"hashlib", "platform", "sys", "urllib", "zipfile", "pathlib"}


def test_onnx_container_has_no_network_and_is_ephemeral():
    run = RUNNER.split("docker run", 1)[1]
    for flag in ("--rm", "--pull never", "--network none", "--read-only"):
        assert flag in run, flag
    assert '--user "$(id -u):$(id -g)"' in run
    assert "-e ORT_DISABLE_TELEMETRY=1" in run
    assert '"$PWD":/w:ro' in run
    assert 'docker image inspect "$image"' in RUNNER


def test_onnx_clippy_test_installs_no_tool():
    for tool in ("pipx", "uv ", "uv\n", "pip install", "setup-python"):
        assert tool not in CLIPPY_TEST, tool


def test_onnx_telemetry_disabled_at_job_level():
    env = CLIPPY_TEST.split("    steps:\n", 1)[0]
    assert re.search(r'^    env:\n(?:      .*\n)*?      ORT_DISABLE_TELEMETRY: "1"$', env, re.M)


def test_onnx_steps_have_no_expressions_in_run():
    # The fetch, the image pull (#888) and the container test.
    steps = _onnx_steps()
    assert len(steps) == 3
    for step in steps:
        run = step.split("env:", 1)[0]
        assert "${{" not in run, step


def test_onnx_container_image_is_gungraun_digest():
    image = re.search(r"ONNX_TEST_IMAGE: (\S+)", CLIPPY_TEST).group(1)
    assert "@sha256:" in image
    assert f"image: {image}" in _job("gungraun")


def test_onnx_container_toolchain_is_the_image_tag():
    # The container runs the image's own toolchain, not rust-toolchain.toml's
    # (the container is offline): it must name the tag of the pinned image (#828).
    image = re.search(r"ONNX_TEST_IMAGE: rust:([0-9.]+)@", CLIPPY_TEST).group(1)
    toolchain = re.search(r'^toolchain="([0-9.]+)-\$\(uname -m\)-unknown-linux-gnu"$', RUNNER, re.M).group(1)
    assert toolchain == image


def test_onnx_native_mode_per_runner():
    legs = dict(re.findall(r"- os: (\S+)\n\s+onnx_native: (\S+)", CLIPPY_TEST))
    assert legs == {"xaskar": "forbid", "m4-linux-arm64": "if-no-docker", "m4": "always"}
    assert "ONNX_TEST_NATIVE: ${{ matrix.onnx_native }}" in CLIPPY_TEST


def test_onnx_runner_defaults_to_forbid_and_caps_the_container():
    assert "mode=${ONNX_TEST_NATIVE:-forbid}" in RUNNER
    run = RUNNER.split("docker run", 1)[1]
    for flag in ("--cpus 2", "--memory 4g", "--memory-swap 4g", "size=2g"):
        assert flag in run, flag


PY_RUNNER = (ROOT / "scripts" / "py_onnx_test.sh").read_text()


def test_onnx_python_job_is_pinned_to_xaskar_with_telemetry_off():
    job = _job("python-onnx")
    assert re.search(r"^    runs-on: \[self-hosted, xaskar\]$", job, re.M)
    env = job.split("    steps:\n", 1)[0]
    assert re.search(r'^    env:\n(?:      .*\n)*?      ORT_DISABLE_TELEMETRY: "1"$', env, re.M)


def test_onnx_python_job_uses_the_pinned_library_and_no_package():
    job = _job("python-onnx")
    assert 'python3 scripts/fetch_onnxruntime.py "$RUNNER_TEMP/onnxruntime"' in job
    assert 'MATURIN_PEP517_ARGS="--features onnx" uv sync --locked' in job
    assert "--extra onnx" not in job
    assert "onnxruntime==" not in job
    image = re.search(r"ONNX_TEST_IMAGE: (\S+)", job).group(1)
    assert f"image: {image}" in _job("gungraun")


def test_onnx_python_job_runs_have_no_expressions():
    steps = _job("python-onnx").split("    steps:\n", 1)[1]
    for step in re.split(r"^      - ", steps, flags=re.M):
        run = step.split("run:", 1)[1].split("env:", 1)[0] if "run:" in step else ""
        assert "${{" not in run, step


def test_onnx_python_container_is_ephemeral_offline_read_only_and_capped():
    run = PY_RUNNER.split("docker run", 1)[1]
    for flag in ("--rm", "--pull never", "--network none", "--read-only", "--cpus 2",
                 "--memory 4g", "--memory-swap 4g", "-e ORT_DISABLE_TELEMETRY=1"):
        assert flag in run, flag
    assert '--user "$(id -u):$(id -g)"' in run
    assert '-v "$PWD":"$PWD":ro' in run
    assert 'docker image inspect "$image"' in PY_RUNNER


def test_onnx_python_container_checks_the_skips():
    run = PY_RUNNER.split("docker run", 1)[1]
    assert "--junitxml=/tmp/onnx-junit.xml" in run
    assert "scripts/check_onnx_skips.py /tmp/onnx-junit.xml" in run


def _junit(tmp_path, cases):
    body = "".join(
        f'<testcase classname="t" name="{n}">'
        + (f'<skipped type="pytest.skip" message="{m}"/>' if m is not None else "")
        + "</testcase>"
        for n, m in cases
    )
    p = tmp_path / "junit.xml"
    p.write_text(f'<testsuites><testsuite name="pytest">{body}</testsuite></testsuites>')
    return p


def _check(path):
    import subprocess
    import sys

    return subprocess.run(
        [sys.executable, "-I", str(ROOT / "scripts" / "check_onnx_skips.py"), str(path)],
        capture_output=True,
        text=True,
        check=False,
    )


def _expected():
    import importlib.util

    spec = importlib.util.spec_from_file_location("c", ROOT / "scripts" / "check_onnx_skips.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.EXPECTED


EXPECTED_SKIPS = [
    "test_onnx_default_library_lookup_never_imports_onnxruntime",
    "test_onnx_works_next_to_the_onnxruntime_package",
    # Windows only: it skips on the Linux job (#648).
    "test_onnx_on_windows_raises_the_typed_errors_of_a_build_without_onnx",
]


def test_check_onnx_skips_expected_names_are_the_list():
    assert sorted(_expected()) == sorted(EXPECTED_SKIPS)


def test_check_onnx_skips_exactly_the_expected_passes(tmp_path):
    e = _expected()
    cases = [("test_a", None)] + [(n, e[n]) for n in EXPECTED_SKIPS]
    assert _check(_junit(tmp_path, cases)).returncode == 0


def test_check_onnx_skips_an_extra_skip_fails(tmp_path):
    e = _expected()
    cases = [("test_a", "opens the real ONNX Runtime")] + [(n, e[n]) for n in EXPECTED_SKIPS]
    out = _check(_junit(tmp_path, cases))
    assert out.returncode == 1 and "unexpected skip: test_a" in out.stderr


def test_check_onnx_skips_a_missing_skip_fails(tmp_path):
    e = _expected()
    for missing in EXPECTED_SKIPS:
        cases = [("test_a", None)] + [(n, None if n == missing else e[n]) for n in EXPECTED_SKIPS]
        out = _check(_junit(tmp_path, cases))
        assert out.returncode == 1 and f"expected skip missing: {missing}" in out.stderr


def test_check_onnx_skips_another_reason_fails(tmp_path):
    cases = [(n, "something else") for n in EXPECTED_SKIPS]
    assert _check(_junit(tmp_path, cases)).returncode == 1


def test_check_onnx_skips_reason_matches_the_test_file():
    text = (ROOT / "tests" / "python" / "test_onnx_evaluator.py").read_text()
    flat = " ".join(text.split())
    assert '"needs the onnxruntime package ([onnx] extra); CI pins the library only, by sha256, "' in flat
    assert '"through scripts/fetch_onnxruntime.py"' in flat


# The pinned image is pulled by the workflow, only if it is absent, right
# before the container step; the scripts check it and never pull (#888).
PULL_LINES = (
    'if docker image inspect "$ONNX_TEST_IMAGE" >/dev/null 2>&1; then',
    'docker pull "$ONNX_TEST_IMAGE"',
)


def _steps(job):
    return re.split(r"^      - ", job.split("    steps:\n", 1)[1], flags=re.M)


def _step_before(job, first_line):
    steps = _steps(job)
    i = next(k for k, s in enumerate(steps) if s.split("\n", 1)[0] == first_line)
    return steps[i - 1]


def _job_env_image(job):
    env = job.split("    steps:\n", 1)[0]
    images = re.findall(r"^      ONNX_TEST_IMAGE: (\S+)$", env, re.M)
    assert len(images) == 1 and "@sha256:" in images[0], images
    assert job.count("ONNX_TEST_IMAGE: ") == 1
    return images[0]


def test_onnx_clippy_test_pulls_the_pinned_image_right_before_the_container_step():
    pull = _step_before(CLIPPY_TEST, 'run: scripts/onnx_test.sh "$(cat "$RUNNER_TEMP/onnxruntime.path")" "$ONNX_TEST_IMAGE"')
    assert pull.split("\n", 1)[0] == "if: matrix.onnx_native == 'forbid'"
    assert re.search(r"^ *timeout-minutes: \d+$", pull, re.M)
    for line in PULL_LINES:
        assert line in pull, line
    assert "${{" not in pull
    assert f"image: {_job_env_image(CLIPPY_TEST)}" in _job("gungraun")


def test_onnx_python_job_pulls_the_pinned_image_right_before_the_container_step():
    job = _job("python-onnx")
    pull = _step_before(job, 'run: scripts/py_onnx_test.sh "$(cat "$RUNNER_TEMP/onnxruntime.path")" "$ONNX_TEST_IMAGE"')
    assert "if:" not in pull
    assert re.search(r"^ *timeout-minutes: \d+$", pull, re.M)
    for line in PULL_LINES:
        assert line in pull, line
    assert f"image: {_job_env_image(job)}" in _job("gungraun")


def test_onnx_scripts_never_pull():
    for script in (RUNNER, PY_RUNNER):
        assert "docker pull" not in script
        assert "--pull never" in script


_RUNS_SCRIPTS = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="runs a bash script with a fake docker"
)


def _refuse_with_fake_docker(tmp_path, args, env):
    """Runs a script with a docker on PATH whose `image inspect` fails; returns
    (process, the docker calls it recorded)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    fake = bin_dir / "docker"
    fake.write_text(f'#!/bin/sh\necho "$*" >> "{calls}"\necho "Error: No such image: $3" >&2\nexit 1\n')
    fake.chmod(0o755)
    run_env = {k: v for k, v in os.environ.items() if k != "ONNX_TEST_NATIVE"}
    run_env.update(env, PATH=f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    out = subprocess.run(
        ["bash", *args], cwd=tmp_path, env=run_env, capture_output=True, text=True, check=False
    )
    return out, calls.read_text().splitlines() if calls.exists() else []


@_RUNS_SCRIPTS
@pytest.mark.skipif(sys.platform != "linux", reason="onnx_test.sh takes the container path on Linux only")
def test_onnx_runner_refusal_prints_the_inspect_error(tmp_path):
    image = "example.invalid/img@sha256:" + "0" * 64
    out, calls = _refuse_with_fake_docker(
        tmp_path, [str(ROOT / "scripts" / "onnx_test.sh"), str(tmp_path / "libonnxruntime.so"), image], {}
    )
    assert out.returncode == 1
    assert f"docker image inspect: Error: No such image: {image}" in out.stderr
    assert calls == [f"image inspect {image}"]


@_RUNS_SCRIPTS
def test_py_onnx_runner_refusal_prints_the_inspect_error(tmp_path):
    image = "example.invalid/img@sha256:" + "0" * 64
    out, calls = _refuse_with_fake_docker(
        tmp_path, [str(ROOT / "scripts" / "py_onnx_test.sh"), str(tmp_path / "libonnxruntime.so"), image], {}
    )
    assert out.returncode == 1
    assert f"docker image inspect: Error: No such image: {image}" in out.stderr
    assert calls == [f"image inspect {image}"]
