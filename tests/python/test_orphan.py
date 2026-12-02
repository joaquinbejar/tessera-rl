# SPDX-License-Identifier: MIT OR Apache-2.0
"""The supervised child's orphan check and the shared group kill
(examples/alphazero_connect4/orphan.py; issues #207 and #202)."""

import ast
import os
import pathlib
import signal
import subprocess
import sys
import time

import pytest

EXAMPLE = pathlib.Path(__file__).resolve().parents[2] / "examples" / "alphazero_connect4"
sys.path.insert(0, str(EXAMPLE))

import orphan  # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(os, "killpg"), reason="POSIX process groups")

# The scripts a supervisor runs as its child, and the modules whose import
# is heavy: the early check must come before the first of them.
TOOLS = ("gate.py", "group_bench.py", "h2h.py", "look.py", "pilot.py", "selfplay.py", "train_step.py")
STDLIB_OK = {"__future__", "os", "sys", "signal", "orphan"}


def _is_early_check(node) -> bool:
    return (
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "__name__"
        and any(
            isinstance(s, ast.Expr)
            and isinstance(s.value, ast.Call)
            and ast.unparse(s.value.func) == "orphan.check_argv"
            for s in node.body
        )
    )


@pytest.mark.parametrize("tool", TOOLS)
def test_orphan_early_check_comes_before_every_heavy_import(tool):
    """#207, part 1, statically: in each supervised tool the
    ``if __name__ == "__main__": orphan.check_argv()`` block precedes every
    module-level import other than a few standard modules, so a supervisor
    that died during start-up is seen before torch or the native module
    load."""
    tree = ast.parse((EXAMPLE / tool).read_text(encoding="utf-8"))
    seen_check = False
    for node in tree.body:
        if _is_early_check(node):
            seen_check = True
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            heavy = [n for n in names if n.split(".")[0] not in STDLIB_OK]
            assert seen_check or not heavy, f"{tool}: {heavy} imported before the early orphan check"
    assert seen_check, f"{tool} has no early orphan check"


EARLY_CHILD = """
import pathlib, sys
sys.path.insert(0, {example!r})
import orphan
if __name__ == "__main__":
    orphan.check_argv()
# Stands for the heavy imports: reached only by a child whose supervisor lives.
pathlib.Path({marker!r}).write_text("imported")
"""


def _wait(condition, bound_s):
    end = time.monotonic() + bound_s
    while not condition():
        if time.monotonic() >= end:
            return False
        time.sleep(0.02)
    return True


def test_orphan_early_check_kills_the_child_before_its_imports(tmp_path):
    """#207, part 1, dynamically: a child started with a supervisor pid that
    is not its parent (as after the supervisor's death) dies at the early
    check and never reaches the line after it."""
    marker = tmp_path / "imported"
    script = tmp_path / "child.py"
    script.write_text(EARLY_CHILD.format(example=str(EXAMPLE), marker=str(marker)))
    # pid 1 is never this child's parent here: the check sees an orphan.
    child = subprocess.Popen([sys.executable, str(script), orphan.FLAG, "1"], start_new_session=True)
    assert child.wait(timeout=60) == -signal.SIGKILL
    assert not marker.exists(), "the orphaned child ran past its early check"
    # Control: with its real parent as the supervisor pid it runs on.
    ok = subprocess.Popen([sys.executable, str(script), orphan.FLAG, str(os.getpid())], start_new_session=True)
    assert ok.wait(timeout=60) == 0 and marker.exists()


HOST = """
import os, subprocess, sys, time
sys.path.insert(0, {example!r})
sibling = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
# The checker shares this host's group (no new session) and is not its leader.
checker = subprocess.Popen([sys.executable, "-c",
    "import sys; sys.path.insert(0, {example!r}); import orphan; orphan.check(1)"])
rc = checker.wait()
time.sleep(0.3)
alive = sibling.poll() is None
sibling.kill()
print(rc, alive)
"""


def test_orphan_check_outside_a_led_group_kills_only_itself(tmp_path):
    """#207, part 2: a process that does not lead its group (started with
    the flag by hand, or without a new session) kills only itself on an
    orphan check, never its caller's group. The host runs in its own
    session, so a broken check would take only the host and its sibling."""
    script = tmp_path / "host.py"
    script.write_text(HOST.format(example=str(EXAMPLE)))
    host = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=60,
                          start_new_session=True)  # fmt: skip
    assert host.returncode == 0, "the host survived the checker"
    assert host.stdout.split() == [str(-signal.SIGKILL), "True"], host.stdout


def _group(tmp_path):
    """A leader in its own session with one descendant, as a supervisor's
    child and its worker."""
    pidfile = tmp_path / "descendant.pid"
    code = (
        "import pathlib, subprocess, sys, time; "
        "d = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"pathlib.Path({str(pidfile)!r}).write_text(str(d.pid)); time.sleep(60)"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    assert _wait(pidfile.exists, 30)
    return proc, int(pidfile.read_text())


def _gone(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    stat = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return not stat or stat.startswith("Z")


@pytest.mark.parametrize("refusals", [0, 3])
def test_orphan_kill_group_survives_transient_eperm(tmp_path, monkeypatch, refusals):
    """#202: macOS's EPERM for an exiting group is retried until ESRCH; the
    leader and its descendant are both gone and the kill is confirmed."""
    proc, descendant = _group(tmp_path)
    real, left = os.killpg, [refusals]

    def killpg(pgid, sig):
        if left[0] > 0:
            left[0] -= 1
            raise PermissionError(1, "Operation not permitted")
        return real(pgid, sig)

    monkeypatch.setattr(orphan.os, "killpg", killpg)
    try:
        assert orphan.kill_group(proc, confirm_s=10.0)
        proc.wait(timeout=30)
        assert _wait(lambda: _gone(descendant), 10)
    finally:
        monkeypatch.undo()
        for pid in (proc.pid, descendant):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_orphan_kill_group_reports_a_persistent_eperm(tmp_path, monkeypatch):
    """A group kill refused for the whole confirmation window returns False,
    so the caller fails closed; the leader is still killed directly."""
    proc, descendant = _group(tmp_path)

    def killpg(pgid, sig):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(orphan.os, "killpg", killpg)
    try:
        assert not orphan.kill_group(proc, confirm_s=0.5)
        assert proc.wait(timeout=30) == -signal.SIGKILL
    finally:
        monkeypatch.undo()
        for pid in (proc.pid, descendant):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_orphan_members_running_tells_a_running_member_from_a_zombie(tmp_path):
    """#807: a leader in its own session counts as running; once SIGKILLed
    and not yet reaped it is a zombie, and its group counts as not running.
    Real processes and the real ``ps``."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        assert orphan.members_running(proc.pid) is True
        os.kill(proc.pid, signal.SIGKILL)
        # Not reaped: no wait() yet, so the leader stays a zombie.
        assert _wait(lambda: orphan.members_running(proc.pid) is False, 10)
    finally:
        try:
            os.kill(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=30)
    assert orphan.members_running(proc.pid) is False


@pytest.mark.parametrize("ps_says, confirmed", [(False, True), (True, False), (None, False)])
def test_orphan_kill_group_with_persistent_eperm_trusts_only_a_ps_without_running_members(
    tmp_path, monkeypatch, ps_says, confirmed
):
    """#807: a group kill refused with EPERM for the whole window is
    confirmed gone once the leader is reaped and ``ps`` shows no member still
    running (killed members waiting to be reaped keep macOS's EPERM). A
    running member, or a ``ps`` that cannot be read, keeps it unconfirmed, so
    the caller still fails closed."""
    proc, descendant = _group(tmp_path)

    def killpg(pgid, sig):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(orphan.os, "killpg", killpg)
    monkeypatch.setattr(orphan, "members_running", lambda pgid: ps_says)
    try:
        assert orphan.kill_group(proc, confirm_s=0.5) is confirmed
        assert proc.wait(timeout=30) == -signal.SIGKILL
    finally:
        monkeypatch.undo()
        for pid in (proc.pid, descendant):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_orphan_kill_group_confirms_a_group_left_with_only_zombies(tmp_path, monkeypatch):
    """#807, the wheels-runner failure: after the real SIGKILL reaches the
    group, a member killed but not yet reaped keeps killpg at EPERM. Here
    every killpg after the first real one is refused, as on a loaded macOS
    host, and the real ``ps`` decides: the kill is confirmed once the killed
    descendant is no longer running."""
    proc, descendant = _group(tmp_path)
    real, state = os.killpg, {"killed": False}

    def killpg(pgid, sig):
        if not state["killed"]:
            state["killed"] = True
            real(pgid, sig)
            raise PermissionError(1, "Operation not permitted")
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(orphan.os, "killpg", killpg)
    try:
        assert orphan.kill_group(proc, confirm_s=10.0)
        assert _wait(lambda: _gone(descendant), 10)
    finally:
        monkeypatch.undo()
        for pid in (proc.pid, descendant):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.parametrize(
    "stat, running",
    [("S", True), ("R", True), ("U", True), ("Ss", True), ("Z", False), ("?Es", False), ("?E", False),
     ("UE", False), ("RE", False)],
)
def test_orphan_parse_group_counts_zombie_and_exiting_members_as_not_running(stat, running):
    """#807 head 2: macOS's ps shows a SIGKILLed process with the ``E`` flag
    ("trying to exit"), as ``?E`` or ``?Es`` and the like, until it is a
    zombie; it runs nothing, like ``Z``. Other groups' rows do not count."""
    out = f"  10    10 S\n  11    77 {stat}\n  12    99 R\n"
    assert orphan.parse_group(out, 77) == (running, [f"11:{stat}"])


def test_orphan_parse_group_reads_no_members_as_not_running_and_garbage_as_unreadable():
    assert orphan.parse_group("  10    10 S\n", 77) == (False, [])
    assert orphan.parse_group("", 77) == (None, [])
    assert orphan.parse_group("garbage\n", 77) == (None, [])


def test_orphan_kill_group_checks_once_more_when_the_window_ends(tmp_path, monkeypatch):
    """#807 head 2: with no time left in the window (``confirm_s=0``), the
    loop never runs; the leader is already reaped and ps shows no member
    running, so the final check alone confirms the kill."""
    proc, descendant = _group(tmp_path)
    proc.kill()
    proc.wait(timeout=30)

    def killpg(pgid, sig):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(orphan.os, "killpg", killpg)
    monkeypatch.setattr(orphan, "members_running", lambda pgid: False)
    try:
        assert orphan.kill_group(proc, confirm_s=0.0)
    finally:
        monkeypatch.undo()
        try:
            os.kill(descendant, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_orphan_kill_group_unconfirmed_says_what_was_left(tmp_path, monkeypatch, capsys):
    """#807 head 2: an unconfirmed kill writes the leader's exit status and
    the group's members with their ps state to stderr; here the descendant
    still runs, so it is listed with a running state."""
    proc, descendant = _group(tmp_path)

    def killpg(pgid, sig):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(orphan.os, "killpg", killpg)
    try:
        assert not orphan.kill_group(proc, confirm_s=0.3)
        err = capsys.readouterr().err
        assert orphan.NOT_CONFIRMED in err
        assert f"leader {proc.pid} poll=-{int(signal.SIGKILL)}" in err
        assert f"{descendant}:" in err
    finally:
        monkeypatch.undo()
        for pid in (proc.pid, descendant):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.wait(timeout=30)


def test_orphan_pilot_uses_the_shared_group_kill():
    """#202: pilot.py kills its child's group through orphan.kill_group (the
    EPERM path above) and fails closed when it returns False, like
    supervisor.py."""
    src = (EXAMPLE / "pilot.py").read_text(encoding="utf-8")
    assert "orphan.kill_group(proc)" in src
    assert "os.killpg(proc.pid" not in src
    assert 'f"failed: {orphan.NOT_CONFIRMED}"' in src


# pilot.py's supervisor, driven with a trivial child: pilot.__file__ points at
# a script that exits at once, so the supervise path runs without the bot or
# a model, and os.killpg refuses every group kill (#202, TR on #210). Since
# #808/#809 (#807) a refused group whose members ps shows are all gone,
# zombies or exiting counts as gone, which is the truth for these children,
# so ps is also pinned to show a running member: the case #202 fails closed
# on, a refused kill while a member still runs. orphan.members_running reads
# group_view, so both see it.
PILOT_SUPERVISED = """
import argparse, os, sys, time
sys.path.insert(0, {example!r})
import orphan
import pilot

def eperm(pgid, sig):
    raise PermissionError(1, "Operation not permitted")

def still_running(pgid):
    return True, [f"{{pgid}}:S"]

os.killpg = eperm
orphan.group_view = still_running
pilot.__file__ = {child!r}
args = argparse.Namespace(out={out!r}, ledger={ledger!r}, budget_core_hours=1.0, cores=1, wall_cap_s=30.0,
                          command="infer")
sys.exit(pilot.supervise(args, []))
"""

QUICK_CHILD = "import sys; sys.exit(0)\n"
SLEEPY_CHILD = "import os, time; os.killpg = lambda *a: None; time.sleep(60)\n"


def _pilot_supervised(tmp_path, child_code):
    child = tmp_path / "child.py"
    child.write_text(child_code)
    sup = tmp_path / "supervised.py"
    ledger = tmp_path / "ledger.json"
    sup.write_text(PILOT_SUPERVISED.format(example=str(EXAMPLE), child=str(child), out=str(tmp_path / "out"),
                                           ledger=str(ledger)))  # fmt: skip
    return sup, ledger


def _status(ledger):
    import json

    (entry,) = json.loads(ledger.read_text())["entries"]
    return entry["status"]


@pytest.mark.torch
def test_orphan_pilot_fails_closed_when_the_group_kill_is_refused(tmp_path):
    """#202: a child that returned 0, then a group kill refused for the whole
    confirmation window: pilot exits 1 and settles "failed: ... not
    confirmed gone", never "ok"."""
    pytest.importorskip("torch")  # pilot.py imports it at module level
    sup, ledger = _pilot_supervised(tmp_path, QUICK_CHILD)
    p = subprocess.run([sys.executable, str(sup)], capture_output=True, text=True, timeout=120)
    assert p.returncode == 1, p.stderr
    assert _status(ledger) == f"failed: {orphan.NOT_CONFIRMED}"


@pytest.mark.torch
def test_orphan_pilot_sigterm_with_a_refused_kill_says_so_in_the_status(tmp_path):
    """#202: SIGTERM while the child runs, with every group kill refused: the
    settled status keeps "interrupted by signal" and names the refusal."""
    pytest.importorskip("torch")  # pilot.py imports it at module level
    sup, ledger = _pilot_supervised(tmp_path, SLEEPY_CHILD)
    p = subprocess.Popen([sys.executable, str(sup)])
    try:
        # The reservation is written before the child starts.
        assert _wait(lambda: ledger.exists() and '"entries"' in ledger.read_text(), 60)
        time.sleep(1.0)
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=60) == 128 + signal.SIGTERM
        assert _status(ledger) == f"interrupted by signal {signal.SIGTERM} ({orphan.NOT_CONFIRMED})"
    finally:
        if p.poll() is None:
            p.kill()
