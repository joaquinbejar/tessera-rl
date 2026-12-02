# SPDX-License-Identifier: MIT OR Apache-2.0

# Wheels target the macOS support floor (SPEC 7.1: macOS 13), not
# maturin's default of macOS 11. Ignored on other platforms.
export MACOSX_DEPLOYMENT_TARGET := 13.0

.PHONY: study-acceptance onnx-test py-test-onnx fuzz-check simd-disasm dashboard dashboard-check site site-check check-build-id gungraun-threaded fmt fmt-check clippy test doc doc-private readme readme-check pre-push deny check-targets wheel-golden py-test-wheels puffer-test py-test-jax py-typecheck pre-push-jax compat-test py-entries pyffi-api pyffi-api-if-nightly facade-api facade-api-bless py-api py-api-bless py-callouts py-test py-test-hooks py-test-host py-test-orderbook cargo-tessera-e2e burn-check burn-gate py-test-torch pre-push-torch gym-equivalence reference-training reference-sb3 reference-tianshou reference-rllib reference-rllib-tag learning-test learning-calibrate bench bench-quick bench-kernels gungraun gungraun-bless connect4-calibration search-strength

fmt:
	cargo fmt --all

fmt-check:
	cargo fmt --all -- --check

clippy:
	cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
	# The engine alone with default features (no host): the workspace run
	# above unifies the host feature into it (tests/host-glue).
	cargo clippy -p tessera-rl-engine --all-targets --locked -- -D warnings

test:
	cargo test --workspace --all-features --locked
	cargo test --workspace --locked
	# The engine alone with default features, the shipped configuration:
	# tests/host-glue enables the engine's host feature, and workspace
	# feature unification would otherwise build every run above with it.
	cargo test -p tessera-rl-engine --locked
	# pyffi alone with default features (no host): tests/host-wheel enables
	# its host feature, and workspace feature unification would otherwise
	# build every run with it.
	cargo test -p tessera-rl-pyffi --features pyo3/extension-module --locked
	# Release with every feature: strict checks without debug assertions.
	cargo test --workspace --release --all-features --locked

doc:
	RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features --locked

# The private-item docs of the crates with audited `unsafe`: their SAFETY
# arguments sit in private modules, which `doc` never renders, so a broken
# link there would go unnoticed.
doc-private:
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features --locked --document-private-items \
		-p tessera-rl-simd -p tessera-rl-num -p tessera-rl-core -p tessera-rl-engine -p tessera-rl-pyffi -p tessera-rl-onnx

readme:
	cargo readme -r crates/tessera-rl -t $(CURDIR)/README.tpl --no-title --no-license --no-indent-headings > README.md

readme-check:
	cargo readme -r crates/tessera-rl -t $(CURDIR)/README.tpl --no-title --no-license --no-indent-headings | diff -u README.md -

pre-push: fmt-check clippy test doc doc-private readme-check compat-test py-entries pyffi-api-if-nightly facade-api py-api py-callouts py-test py-test-hooks py-test-host py-test-orderbook py-test-wheels py-typecheck dashboard-check simd-disasm fuzz-check

# The audited ONNX Runtime version read against the real library (ADR-0057).
# ONNXRUNTIME_LIB is the libonnxruntime of onnxruntime==1.31.1. Telemetry is
# off and HOME is a fresh scratch directory under target/: no test loads the
# runtime with telemetry enabled. CARGO_HOME and RUSTUP_HOME keep their real
# locations.
ONNX_TEST_HOME := $(CURDIR)/target/onnx-test-home
onnx-test:
	@test -n "$(ONNXRUNTIME_LIB)" || { echo "onnx-test: set ONNXRUNTIME_LIB to libonnxruntime 1.31.1" >&2; exit 2; }
	rm -rf $(CURDIR)/target/onnx-test-home
	mkdir -p $(CURDIR)/target/onnx-test-home
	CARGO_HOME=$${CARGO_HOME:-$$HOME/.cargo} RUSTUP_HOME=$${RUSTUP_HOME:-$$HOME/.rustup} \
	HOME=$(ONNX_TEST_HOME) ORT_DISABLE_TELEMETRY=1 TESSERA_ONNXRUNTIME_LIB="$(ONNXRUNTIME_LIB)" \
	cargo test -p tessera-rl-onnx --features onnx --locked -- --include-ignored

check-build-id:
	scripts/check_build_id.sh

deny:
	cargo deny check

# The Python tool environment matches compat/targets.toml for a profile
# (b1, test, torch, jax, conformance or pufferlib; default conformance).
PROFILE ?= conformance
check-targets:
ifeq ($(PROFILE),pufferlib)
	uv sync --locked --python 3.11 --project compat/pufferlib
	uv run --locked --python 3.11 --project compat/pufferlib python scripts/check_targets.py pufferlib
else ifeq ($(PROFILE),b1)
	uv sync --locked --python 3.11 --no-default-groups
	uv run --locked --python 3.11 --no-default-groups python scripts/check_targets.py b1
else ifeq ($(PROFILE),test)
	uv sync --locked --python 3.11 --only-group test
	uv run --locked --python 3.11 --only-group test python scripts/check_targets.py test
else ifeq ($(PROFILE),torch)
	uv sync --locked --python 3.11 --group test --group torch
	uv run --locked --python 3.11 --group test --group torch python scripts/check_targets.py torch
else ifeq ($(PROFILE),jax)
	uv sync --locked --python 3.11 --group test --group jax
	uv run --locked --python 3.11 --group test --group jax python scripts/check_targets.py jax
else
	uv sync --locked --python 3.11 --all-groups
	uv run --locked --python 3.11 --all-groups python scripts/check_targets.py $(PROFILE)
endif

# Tests of the compat tooling (the target checker).
compat-test:
	uv run --locked --python 3.11 --only-group test pytest -q tests/compat

# The fuzz crate is outside the workspace; its lockfile must stay current.
fuzz-check:
	cargo check --manifest-path fuzz/Cargo.toml --locked

# No fused operation in the release lane kernels of this architecture.
simd-disasm:
	python3 scripts/check_simd_disasm.py

# ADR-0041: no raw PyO3 registrations in tessera-rl-py; no public unsafe
# function in tessera-rl-pyffi (a source lint, not a proof).
py-entries:
	python3 scripts/check_py_entries.py

# No public unsafe function in tessera-rl-pyffi, from rustdoc's JSON
# (nightly; #272 step 3; a lint, not a proof).
pyffi-api:
	python3 scripts/check_pyffi_api.py

# pre-push runs pyffi-api only when a nightly toolchain is installed, and
# says so when it skips it.
pyffi-api-if-nightly:
	@if cargo +nightly --version >/dev/null 2>&1; then \
	  $(MAKE) --no-print-directory pyffi-api; \
	else \
	  echo "pyffi-api: skipped (no nightly toolchain)"; \
	fi

# ADR-0094 item 7 (#642): the facade's public API against the committed
# api/tessera-rl.api, from rustdoc's JSON on the pinned toolchain
# (RUSTC_BOOTSTRAP=1 for that rustdoc only). A diff fails: review it, then
# `make facade-api-bless`.
facade-api:
	python3 scripts/check_facade_api.py check

facade-api-bless:
	python3 scripts/check_facade_api.py bless

# #690: the Python package's public API (the stubs and __all__ of ADR-0094
# item 2) against api/tessera-rl-py.api. Parses the stubs with ast, imports
# nothing and builds nothing; Python 3.11 because ast.unparse's text is
# version-dependent. A diff fails: review it, then `make py-api-bless`.
py-api:
	uv run --no-project --python 3.11 python scripts/check_py_api.py check

py-api-bless:
	uv run --no-project --python 3.11 python scripts/check_py_api.py bless

# ADR-0041 callouts: only ffi::capi calls the C API, and every call that
# can run Python code is a callout (a source lint, not a proof).
py-callouts:
	python3 scripts/check_py_callouts.py

# Builds the native package into the uv environment and runs the Python tests.
py-test:
	uv sync --locked --python 3.11
	uv run --locked --python 3.11 pytest -q tests/python

# The ADR-0041 unwind tests against a wheel built with the `test-hooks`
# feature (failure injection), then the default build again.
# The Python ONNX evaluator against the real library (ADR-0057): the
# extension built with the `onnx` feature and the `[onnx]` extra installed;
# the tests run with telemetry off and a scratch HOME (not through uv, which
# keeps its cache under the real HOME), then the default build is restored.
py-test-onnx:
	MATURIN_PEP517_ARGS="--features onnx" uv sync --locked --python 3.11 --extra onnx --reinstall-package tessera-rl; \
	status=$$?; \
	if [ $$status -eq 0 ]; then \
	  rm -rf $(CURDIR)/target/onnx-test-home && mkdir -p $(CURDIR)/target/onnx-test-home && \
	  HOME=$(ONNX_TEST_HOME) ORT_DISABLE_TELEMETRY=1 TESSERA_ONNX_TEST=1 \
	  .venv/bin/python -m pytest -q -rA -p no:cacheprovider tests/python/test_onnx_evaluator.py; status=$$?; \
	  HOME=$(ONNX_TEST_HOME) ORT_DISABLE_TELEMETRY=1 TESSERA_ONNX_TEST=1 \
	  .venv/bin/python -m pytest -q -rA -p no:cacheprovider tests/python/test_onnx_league.py \
	    > $(ONNX_TEST_HOME)/league.out 2>&1 || status=1; \
	  cat $(ONNX_TEST_HOME)/league.out; \
	  if grep -Eq '[0-9]+ skipped' $(ONNX_TEST_HOME)/league.out; then \
	    echo "py-test-onnx: test_onnx_league.py must not skip (#619)"; status=1; \
	  fi; \
	fi; \
	uv sync --locked --python 3.11 --reinstall-package tessera-rl || status=1; \
	exit $$status

py-test-hooks:
	MATURIN_PEP517_ARGS="--features test-hooks" uv sync --locked --python 3.11 --reinstall-package tessera-rl; \
	status=$$?; \
	if [ $$status -eq 0 ]; then uv run --locked --python 3.11 python -c "import tessera_rl._native as n; assert hasattr(n, '_make_panic_counter'), 'not a test-hooks build'"; status=$$?; fi; \
	if [ $$status -eq 0 ]; then uv run --locked --python 3.11 pytest -q tests/python/test_fp_boundary.py tests/python/test_poison_outputs.py tests/python/test_replay_poison.py tests/python/test_continuous_actions.py tests/python/test_action_heads.py tests/python/test_multi_actions.py tests/python/test_gym_equivalence_pendulum.py tests/python/test_pyffi_api.py tests/python/test_int_bounds.py; status=$$?; fi; \
	uv sync --locked --python 3.11 --reinstall-package tessera-rl || status=1; \
	exit $$status

# Host protocol 1 (#272 step 4): builds the test host wheel of
# tests/host-wheel into the uv environment and runs its tests.
py-test-host:
	uv sync --locked --python 3.11
	uv pip install --python .venv/bin/python --no-deps --reinstall ./tests/host-wheel
	uv run --locked --python 3.11 pytest -q tests/python/test_host_factory.py tests/python/test_host_protocol.py tests/python/test_host_wheel_python.py tests/python/test_host_fork_guard.py tests/python/test_pz_respawn.py tests/python/test_pz_multihead.py tests/python/test_host_wheel_refuse.py tests/python/test_registry_shared.py tests/python/test_host_wheel_snapshot.py

# The out-of-tree example wheel (#272 step 6, ADR-0062 item 11): checks the
# example crate on its own (fmt, clippy with its own lockfile), installs it
# next to the first-party wheel, with PyTorch for the flush-to-zero check,
# runs its tests, then the default environment again.
ORDERBOOK = examples/host_orderbook/Cargo.toml
# The Burn integration (#367): its own workspace and lock, never part of the
# root workspace. burn-check: fmt, clippy, tests, cargo deny (licences and
# bans against integrations/burn/deny.toml: the root policy plus one licence
# exception) and the example's smoke run (2 rollouts, finite losses).
# burn-gate: the example sanity gate on 3 seeds (not a SPEC 18 learning test),
# about 5 s of CPU per seed.
BURN = integrations/burn/Cargo.toml
burn-check:
	cargo fmt --manifest-path $(BURN) --all -- --check
	cargo clippy --manifest-path $(BURN) --all-targets --locked -- -D warnings
	cargo test --manifest-path $(BURN) --locked
	cargo deny --manifest-path $(BURN) --config integrations/burn/deny.toml check licenses bans
	cargo run --manifest-path $(BURN) --release --locked -p ppo-cartpole -- --smoke
burn-gate:
	for seed in 1 2 3; do cargo run --manifest-path $(BURN) --release --locked -p ppo-cartpole -- --gate --seed $$seed || exit 1; done
py-test-orderbook:
	cargo fmt --manifest-path $(ORDERBOOK) --check
	cargo clippy --manifest-path $(ORDERBOOK) --all-targets --locked -- -D warnings
	uv sync --locked --python 3.11 --group test --group torch
	uv pip install --python .venv/bin/python --no-deps --reinstall ./examples/host_orderbook
	uv run --locked --python 3.11 --group test --group torch pytest -q tests/python/test_host_orderbook.py; \
	status=$$?; uv sync --locked --python 3.11 || status=1; exit $$status

# The cargo tessera end-to-end test (#351): scaffolds a host environment
# crate with path dependencies on this checkout, runs `check --python
# --bless`, `check --python` and `bench --quick` in it, all cargo calls
# `--locked --offline` against a lock derived from Cargo.lock, and prints
# the wall time of each phase. Not in pre-push: it builds the scaffold in
# debug and release (criterion), minutes of CPU. CI runs it in the python
# job.
cargo-tessera-e2e:
	scripts/cargo_tessera_e2e.sh

# The Python tests with PyTorch (marker `torch`), then the default
# environment again.
py-test-torch:
	uv sync --locked --python 3.11 --group test --group torch
	uv run --locked --python 3.11 --group test --group torch pytest -q tests/python
	uv sync --locked --python 3.11

# The JAX handle tests (marker `jax`, pinned jax and jaxlib), then the
# default environment again.
py-test-jax:
	uv sync --locked --python 3.11 --group test --group jax
	uv run --locked --python 3.11 --group test --group jax pytest -q tests/python/test_jax.py tests/python/test_jax_ffi.py
	uv sync --locked --python 3.11

# The .pyi stubs (issue #348): mypy --strict over the stubs, then stubtest
# against the installed package (the stubs match the runtime). The jax group
# resolves tessera_rl.jax; pufferlib is not in the lock, so
# tessera_rl.puffer is in the allowlist. Then the default environment again.
py-typecheck:
	uv sync --locked --python 3.11 --group test --group jax --group typecheck
	uv run --locked --python 3.11 --group test --group jax --group typecheck mypy python/tessera_rl/*.pyi; \
	status=$$?; \
	if [ $$status -eq 0 ]; then uv run --locked --python 3.11 --group test --group jax --group typecheck python -m mypy.stubtest tessera_rl --mypy-config-file pyproject.toml --allowlist tests/python/stubtest-allowlist.txt; status=$$?; fi; \
	uv sync --locked --python 3.11 || status=1; \
	exit $$status

# The unit tests of tools/wheel_golden.py and the replay tests that need
# xxhash (the tampered-file divergence), then the default environment again.
py-test-wheels:
	uv sync --locked --python 3.11 --group test --group wheels
	uv run --locked --python 3.11 --group test --group wheels pytest -q tests/python/test_wheel_golden.py tests/python/test_replay.py
	uv sync --locked --python 3.11

# The installed wheel against the committed golden fixtures: the Rust golden
# tests write their actions, and the wheel replays whole fixtures. Uses the wheel that
# uv sync builds here; wheels.yml runs the tool on the real artifacts.
GOLDEN_ACTIONS ?= target/golden-actions
wheel-golden:
	TESSERA_GOLDEN_ACTIONS=$(abspath $(GOLDEN_ACTIONS)) cargo test --release --locked -p tessera-rl-classic -p tessera-rl-games --test golden
	uv sync --locked --python 3.11 --group test --group wheels
	uv run --locked --python 3.11 --group test --group wheels python tools/wheel_golden.py --actions $(GOLDEN_ACTIONS) --out $(GOLDEN_ACTIONS)/report.json
	uv sync --locked --python 3.11

# The PufferLib adapter at the pins of compat/pufferlib, from a temporary
# directory: importing PufferLib creates a `resources` symlink in the cwd.
puffer-test:
	python3 scripts/puffer_test.py

# SPEC 18 CartPole and mountain car equivalence with the pinned Gymnasium:
# JSON report for CartPole, exit status for both
# (the gate itself runs in py-test, tests/python/test_gym_equivalence.py).
gym-equivalence:
	uv sync --locked --python 3.11
	uv run --locked --python 3.11 python tools/gym_equivalence.py
	uv run --locked --python 3.11 python tools/gym_equivalence_mountaincar.py > /dev/null
	uv run --locked --python 3.11 python tools/gym_equivalence_acrobot.py > /dev/null

# SPEC 14.2 reference training: PPO on tessera/CartPole-v1 through the
# Gymnasium adapter, Gymnasium's CartPole-v1 as the control and broken
# adapters as negative controls (nightly CI,
# about 15 minutes; not in pre-push). JSON report in reference-training.json.
# Reference training with Stable-Baselines3 (#368): its own uv project and
# lock (compat/training/sb3); report-only in the nightly until gated (#501). JSON report in reference-sb3.json.
reference-sb3:
	uv run --locked --project compat/training/sb3 --python 3.11 python tools/reference/sb3_cartpole.py --out reference-sb3.json

# Reference training with Tianshou (#368): its own uv project and lock
# (compat/training/tianshou); report-only in the nightly until gated (#501). JSON report in reference-tianshou.json.
reference-tianshou:
	uv run --locked --project compat/training/tianshou --python 3.11 python tools/reference/tianshou_cartpole.py --out reference-tianshou.json

# Reference training with RLlib (#447): its own uv project and lock
# (compat/training/rllib, Gymnasium 1.2.2, RLlib's pin); report-only.
# JSON report in reference-rllib.json.
reference-rllib:
	uv run --locked --project compat/training/rllib --python 3.11 python tools/reference/rllib_cartpole.py --out reference-rllib.json

# RLlib multi-agent smoke run on tessera/Tag-v1 through the PettingZoo
# adapter (#447): wiring only, no learning claim. JSON in reference-rllib-tag.json.
reference-rllib-tag:
	uv run --locked --project compat/training/rllib --python 3.11 python tools/reference/rllib_tag_smoke.py --out reference-rllib-tag.json

reference-training:
	uv sync --locked --python 3.11 --group test --group torch
	uv run --locked --python 3.11 --group test --group torch python tools/reference_training.py --out reference-training.json

# SPEC 18 learning test (nightly): the reference PPO on seeds 1-5 against
# the calibrated threshold (compat/learning/cartpole.json); red only after
# two consecutive failing nights (PREVIOUS names last night's result).
PREVIOUS ?=
# ENV names the protocol (tools/learning_protocols.py); cartpole by default.
ENV ?= cartpole
learning-test:
	uv sync --locked --python 3.11 --group test --group torch
	uv run --locked --python 3.11 --group test --group torch python tools/learning_test.py night --env $(ENV) --calibration compat/learning/$(ENV).json $(if $(PREVIOUS),--previous $(PREVIOUS)) --out learning-test.json

# Re-calibrates the learning test (a reviewed re-bless, like gungraun):
# seeds 101-140 in 4 single-threaded shards, on Linux x86-64. TOTAL_STEPS is
# the protocol's calibration budget (compat/learning/protocols.toml).
TOTAL_STEPS ?= 150000
learning-calibrate:
	uv sync --locked --python 3.11 --group test --group torch
	rm -f learning-cal-*.json
	pids=""; for k in 0 1 2 3; do a=$$((101 + k * 10)); \
	  uv run --locked --python 3.11 --group test --group torch python tools/learning_test.py scores --env $(ENV) --total-steps $(TOTAL_STEPS) --seeds $$(seq $$a $$((a + 9))) --out learning-cal-$$k.json & \
	  pids="$$pids $$!"; \
	done; status=0; for p in $$pids; do wait $$p || status=1; done; \
	if [ $$status -ne 0 ]; then echo "a calibration shard failed" >&2; exit 1; fi
	uv run --locked --python 3.11 --group test --group torch python tools/learning_test.py calibrate --env $(ENV) --out compat/learning/$(ENV).json learning-cal-0.json learning-cal-1.json learning-cal-2.json learning-cal-3.json

# Benchmark harness (ADR-0025, tools/bench): the full method, a JSON
# report per machine; `MACHINE` names a compat/machines.toml entry.
MACHINE ?=
RUNS ?= 1
bench:
	uv sync --locked --python 3.11
	mkdir -p target/bench
	uv run --locked --python 3.11 python tools/bench/bench.py $(if $(MACHINE),--machine $(MACHINE)) --runs $(RUNS) --out target/bench/report.json

# The static page from the committed results; runs no benchmark.
dashboard:
	uv run --locked --python 3.11 python tools/dashboard/build.py

# Every committed result file parses and is admissible (in pre-push).
dashboard-check:
	uv run --locked --python 3.11 python tools/dashboard/build.py --check

# The docs site (SPEC 20.1, #375): MkDocs pages, the Python API (pdoc) and
# the dashboard into target/site. It publishes nothing (RELEASE-CHECKLIST.md).
site:
	uv run --locked --python 3.11 --group site python tools/site/build.py

# The authoring study kit's self-check (SPEC 10.3, #386): Linux, offline,
# about 5 minutes. CARGO_TARGET_DIR is unset because grade.sh grades fresh
# temporary copies and a shared target reuses stale test binaries. Not in pre-push.
study-acceptance:
	env -u CARGO_TARGET_DIR study/grading/acceptance.sh

# Builds the site into a temporary directory and checks it, plus the Rust
# API docs as a -D warnings build (the site links docs.rs). Not in pre-push.
site-check: doc
	uv run --locked --python 3.11 --group site python tools/site/build.py --check

# A short smoke run of every configuration (never valid for claims).
bench-quick:
	uv sync --locked --python 3.11
	uv run --locked --python 3.11 python tools/bench/bench.py --quick

# The full ADR-0042 calibration of the ported P2-G1 bot, including the
# games against the perfect solver (about a minute with 14 threads,
# a few minutes on the x86-64 CI host). Not in pre-push; run it on any change to
# tessera-rl-games/src/connect4/bot.rs or board.rs.
connect4-calibration:
	cargo test --release --locked -p tessera-rl-games --test bot -- --include-ignored

# MCTS strength and tactics on Connect Four (P2-M2): the ignored tests of
# tessera-rl-search/tests/strength.rs, in release (about 20 s).
search-strength:
	cargo test --release --locked -p tessera-rl-search --test strength -- --include-ignored

# Criterion benches of the kernels.
bench-kernels:
	cargo bench -p tessera-rl-classic -p tessera-rl-games -p tessera-rl-search -p tessera-rl-engine --locked

# Instruction-count gate (ADR-0025 level 1, gungraun): compares with the
# committed baseline in benches/gungraun; Linux only (skipped elsewhere).
gungraun:
	scripts/gungraun.sh check

# Threaded Sync instruction counts (#76): a report, not part of the gate.
gungraun-threaded:
	cargo bench --locked -p tessera-rl-engine --bench threaded_instructions

# Records a new instruction-count baseline (benches/gungraun/README.md says
# when and who approves).
gungraun-bless:
	scripts/gungraun.sh bless

# pre-push plus the PyTorch tests (downloads PyTorch on first use).
pre-push-torch: pre-push py-test-torch

# pre-push plus the JAX handle tests (downloads JAX on first use).
pre-push-jax: pre-push py-test-jax
