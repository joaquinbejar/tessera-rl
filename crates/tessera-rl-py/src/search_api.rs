// SPDX-License-Identifier: MIT OR Apache-2.0

//! The entry points of `tessera_rl._native.Search` (ADR-0043 section 3),
//! and the evaluator bridge: each batch calls the Python evaluator through
//! a callout (ADR-0041), as `evaluator(observations, legal, hashes, n)`
//! with `bytes`, `bytes`, `bytes` (`None` under `run(evaluator, False)`,
//! #819) and `int`, and reads back a tuple of two
//! `bytes`, the priors (`n * actions` native-byte-order `f64`) and the
//! values (`n` native-byte-order `f64`). A wrong result type or length is
//! `EvaluatorError::Shape`; a Python exception is `EvaluatorError::Failed`
//! and is kept to be raised again after the tree is rolled back.

use crate::api::Kwargs;
use crate::env::BindError;
use crate::errors::{Kind, error, to_py};
use crate::ffi::capi::{self, CResult, Gil, Mine, Ref};
use crate::ffi::inner::Inner;
use crate::search::{BatchEval, RawBatch, SearchArgs, SearchOps};
use tessera_rl_search::{EvaluatorError, Eviction, ValueMode};

/// The state behind a `Search` object.
pub(crate) type SearchInner = Inner<dyn SearchOps>;

pub(crate) const SEARCH_KEYS: [&str; 19] = [
    "env_id",
    "capacity",
    "batch",
    "eviction",
    "edge_capacity",
    "c_puct",
    "fpu",
    "virtual_loss",
    "batch_size",
    "simulations",
    "noise_alpha",
    "noise_epsilon",
    "seed",
    "root",
    "gumbel_m",
    "c_visit",
    "c_scale",
    "value",
    "discount",
];

/// Applies `value` and `discount` (ADR-0096): `value="terminal"` (the
/// default) or `"returns"`, whose `discount` defaults to 1. A discount
/// without `"returns"` is refused, never ignored; its range is checked by
/// the search (`SearchError`).
fn apply_value(g: Gil, kw: &Kwargs<'_>, args: &mut SearchArgs) -> CResult<()> {
    let discount = kw.f64(g, "discount")?;
    match (kw.string(g, "value")?.as_deref(), discount) {
        (None | Some("terminal"), None) => args.puct.value = ValueMode::Terminal,
        (Some("returns"), d) => {
            args.puct.value = ValueMode::Returns {
                discount: d.unwrap_or(1.0),
            };
        }
        (None | Some("terminal"), Some(_)) => {
            return Err(error(
                g,
                Kind::Argument,
                "discount needs value=\"returns\"".to_owned(),
            ));
        }
        (Some(other), _) => {
            return Err(error(
                g,
                Kind::Argument,
                format!("value must be \"terminal\" or \"returns\", not {other:?}"),
            ));
        }
    }
    Ok(())
}

/// Applies the search options in `kw` to `args`.
pub(crate) fn apply_options(g: Gil, kw: &Kwargs<'_>, args: &mut SearchArgs) -> CResult<()> {
    if let Some(v) = kw.u32(g, "capacity")? {
        args.capacity = v;
    }
    if let Some(v) = kw.u32(g, "batch")? {
        args.batch = v;
    }
    match kw.string(g, "eviction")?.as_deref() {
        None => {}
        Some("strict") => args.eviction = Eviction::Strict,
        Some("oldest") => args.eviction = Eviction::Oldest,
        Some(other) => {
            return Err(error(
                g,
                Kind::Argument,
                format!("eviction must be \"strict\" or \"oldest\", not {other:?}"),
            ));
        }
    }
    if let Some(v) = kw.u32(g, "edge_capacity")? {
        args.edge_capacity = Some(v);
    }
    if let Some(v) = kw.f64(g, "c_puct")? {
        args.puct.c_puct = v;
    }
    if let Some(v) = kw.f64(g, "fpu")? {
        args.puct.fpu = v;
    }
    if let Some(v) = kw.u32(g, "virtual_loss")? {
        args.puct.virtual_loss = v;
    }
    if let Some(v) = kw.u32(g, "batch_size")? {
        args.puct.batch_size = v;
    }
    if let Some(v) = kw.u32(g, "simulations")? {
        args.puct.simulations = v;
    }
    if let Some(v) = kw.u64(g, "seed")? {
        args.seed = v;
    }
    match kw.string(g, "root")?.as_deref() {
        None => {}
        Some("puct") => args.gumbel_root = false,
        Some("gumbel") => args.gumbel_root = true,
        Some(other) => {
            return Err(error(
                g,
                Kind::Argument,
                format!("root must be \"puct\" or \"gumbel\", not {other:?}"),
            ));
        }
    }
    let mut gumbel_keys = false;
    if let Some(v) = kw.u32(g, "gumbel_m")? {
        args.gumbel.m = v;
        gumbel_keys = true;
    }
    if let Some(v) = kw.f64(g, "c_visit")? {
        args.gumbel.c_visit = v;
        gumbel_keys = true;
    }
    if let Some(v) = kw.f64(g, "c_scale")? {
        args.gumbel.c_scale = v;
        gumbel_keys = true;
    }
    if gumbel_keys && !args.gumbel_root {
        // Never silently ignored: the keywords mean the Gumbel root.
        return Err(error(
            g,
            Kind::Argument,
            "gumbel_m, c_visit and c_scale need root=\"gumbel\"".to_owned(),
        ));
    }
    apply_value(g, kw, args)?;
    match (kw.f64(g, "noise_alpha")?, kw.f64(g, "noise_epsilon")?) {
        (Some(alpha), Some(epsilon)) => *args = args.clone().with_noise(alpha, epsilon),
        (None, None) => {}
        _ => {
            return Err(error(
                g,
                Kind::Argument,
                "noise_alpha and noise_epsilon go together".to_owned(),
            ));
        }
    }
    Ok(())
}

/// `make_search(**kwargs)`: a PUCT or Gumbel-root search object.
pub(crate) fn make_search(g: Gil, kwargs: Option<Ref<'_>>) -> CResult<SearchInner> {
    let kw = Kwargs::parse(g, kwargs)?;
    kw.check(g, &[&SEARCH_KEYS])?;
    let mut args = SearchArgs::new();
    apply_options(g, &kw, &mut args)?;
    let env_id = kw
        .string(g, "env_id")?
        .unwrap_or_else(|| "tessera/Connect4-v1".to_owned());
    let ops = match env_id.as_str() {
        "tessera/Connect4-v1" => crate::search::connect4(&args),
        "tessera/Gather-v1" => crate::search::gather(&args),
        other => Err(BindError::Argument(format!(
            "no search for {other:?}; known: [\"tessera/Connect4-v1\", \"tessera/Gather-v1\"]"
        ))),
    }
    .map_err(|e| to_py(g, e))?;
    Ok(Inner::new(ops, false))
}

/// `layout()`: `{"actions": int, "obs_bytes": int}`.
pub(crate) fn layout<'py>(g: Gil<'py>, inner: &SearchInner) -> CResult<Mine<'py>> {
    inner.with(g, |ops| {
        let d = capi::dict(g)?;
        capi::dict_set(g, &d, c"actions", &capi::int_u64(g, ops.actions().into())?)?;
        let ob = u64::try_from(ops.obs_bytes()).unwrap_or(u64::MAX);
        capi::dict_set(g, &d, c"obs_bytes", &capi::int_u64(g, ob)?)?;
        Ok(d)
    })
}

/// `set_root(record: bytes)`.
pub(crate) fn set_root<'py>(g: Gil<'py>, inner: &SearchInner, args: Ref<'_>) -> CResult<Mine<'py>> {
    let [record] = one_arg(g, args, "set_root(record)")?;
    let bytes = capi::bytes_of(g, record, "record")?;
    inner.with(g, |ops| ops.set_root(bytes).map_err(|e| to_py(g, e)))?;
    Ok(capi::none(g))
}

/// The Python evaluator of one `run` call.
pub(crate) struct PyEval<'a> {
    pub(crate) g: Gil<'a>,
    pub(crate) callable: Ref<'a>,
    /// A Python exception raised by the callable, raised again after the
    /// rollback.
    pub(crate) pending: Option<capi::Stashed>,
    /// `run(..., hashes=...)`: whether the callable receives the leaves'
    /// record hashes or `None` (#819).
    pub(crate) hashes: bool,
}

fn shape(what: String) -> EvaluatorError {
    EvaluatorError::Shape { what }
}

/// Reads `n` native-byte-order `f64` from `bytes` into `out`.
fn read_f64(bytes: &[u8], out: &mut [f64], what: &str) -> Result<(), EvaluatorError> {
    if bytes.len() != out.len() * 8 {
        return Err(shape(format!(
            "{what}: {} bytes for {} float64 values",
            bytes.len(),
            out.len()
        )));
    }
    // Native byte order: the adapter sends the evaluator's float64 buffer
    // as it is.
    let (chunks, _) = bytes.as_chunks::<8>();
    for (o, chunk) in out.iter_mut().zip(chunks) {
        *o = f64::from_ne_bytes(*chunk);
    }
    Ok(())
}

impl<'a> PyEval<'a> {
    fn call(&mut self, batch: &RawBatch<'_>) -> CResult<Mine<'a>> {
        let g = self.g;
        let legal: Vec<u8> = batch.legal.iter().map(|&l| u8::from(l)).collect();
        let n = u64::try_from(batch.n).unwrap_or(u64::MAX);
        let args = capi::tuple(
            g,
            vec![
                capi::bytes(g, batch.observations)?,
                capi::bytes(g, &legal)?,
                match &batch.hashes {
                    Some(h) => {
                        let bytes: Vec<u8> = h.iter().flat_map(|h| h.to_le_bytes()).collect();
                        capi::bytes(g, &bytes)?
                    }
                    // `hashes=False` (#819): `None` in the same position.
                    None => capi::none(g),
                },
                capi::int_u64(g, n)?,
            ],
        )?;
        capi::call(g, self.callable, &args)
    }
}

impl BatchEval for PyEval<'_> {
    fn wants_hashes(&self) -> bool {
        self.hashes
    }

    fn check(&mut self) -> Result<(), EvaluatorError> {
        // Pending signals (Ctrl-C) before every batch, including batches
        // of terminal leaves only: a handler that raises aborts the call,
        // which is rolled back, and its exception is raised again.
        if let Err(raised) = capi::check_signals(self.g) {
            capi::stash_first(self.g, &mut self.pending, raised);
            // This reason is never shown in Python: `run` raises the
            // pending exception again instead.
            return Err(EvaluatorError::Failed {
                reason: "a signal handler raised".to_owned(),
            });
        }
        Ok(())
    }

    fn eval(
        &mut self,
        batch: &RawBatch<'_>,
        priors: &mut [f64],
        values: &mut [f64],
    ) -> Result<(), EvaluatorError> {
        let result = match self.call(batch) {
            Ok(result) => result,
            Err(raised) => {
                capi::stash_first(self.g, &mut self.pending, raised);
                return Err(EvaluatorError::Failed {
                    reason: "the Python evaluator raised".to_owned(),
                });
            }
        };
        let g = self.g;
        let Ok(items) = capi::tuple_items(g, result.as_ref(), "evaluator result") else {
            capi::clear_pending(g);
            return Err(shape(
                "the evaluator must return (priors, values)".to_owned(),
            ));
        };
        let [p, v] = items.as_slice() else {
            // The adapter reports a malformed response as a 1-tuple with
            // its reason.
            let reason = match items.as_slice() {
                [only] => capi::bytes_of(g, *only, "reason").map_or_else(
                    |_| {
                        capi::clear_pending(g);
                        "malformed response".to_owned()
                    },
                    |b| String::from_utf8_lossy(b).into_owned(),
                ),
                _ => format!("{} items, not (priors, values)", items.len()),
            };
            return Err(shape(reason));
        };
        let (Ok(p), Ok(v)) = (
            capi::bytes_of(g, *p, "priors"),
            capi::bytes_of(g, *v, "values"),
        ) else {
            capi::clear_pending(g);
            return Err(shape("priors and values must be bytes".to_owned()));
        };
        read_f64(p, priors, "priors")?;
        read_f64(v, values, "values")
    }
}

/// `run(evaluator, hashes=True)`: one search call.
pub(crate) fn run<'py>(g: Gil<'py>, inner: &SearchInner, args: Ref<'_>) -> CResult<Mine<'py>> {
    let (callable, hashes) = run_args(g, args)?;
    let mut eval = PyEval {
        g,
        callable,
        pending: None,
        hashes,
    };
    let result = inner.with(g, |ops| Ok(ops.run(&mut eval)))?;
    match (result, eval.pending.take()) {
        (Ok(()), _) => Ok(capi::none(g)),
        // The callable's own exception: raised again, the tree rolled back.
        (Err(_), Some(pending)) => Err(pending.raise_again(g)),
        (Err(e), None) => Err(to_py(g, e)),
    }
}

/// `root_visits() -> list[int]`.
pub(crate) fn root_visits<'py>(g: Gil<'py>, inner: &SearchInner) -> CResult<Mine<'py>> {
    inner.with(g, |ops| {
        let list = capi::list(g)?;
        for v in ops.root_visits() {
            capi::list_append(g, &list, &capi::int_u64(g, v.into())?)?;
        }
        Ok(list)
    })
}

/// `select_action(temperature: float) -> int`.
pub(crate) fn select_action<'py>(
    g: Gil<'py>,
    inner: &SearchInner,
    args: Ref<'_>,
) -> CResult<Mine<'py>> {
    let [t] = one_arg(g, args, "select_action(temperature)")?;
    let t = capi::to_f64(g, t, "temperature")?;
    let a = inner.with(g, |ops| ops.select_action(t).map_err(|e| to_py(g, e)))?;
    capi::int_u64(g, a.into())
}

/// `improved_policy() -> list[float] | None`.
pub(crate) fn improved_policy<'py>(g: Gil<'py>, inner: &SearchInner) -> CResult<Mine<'py>> {
    inner.with(g, |ops| floats(g, ops.improved_policy()))
}

/// `considered() -> list[int] | None`.
pub(crate) fn considered<'py>(g: Gil<'py>, inner: &SearchInner) -> CResult<Mine<'py>> {
    inner.with(g, |ops| ints(g, ops.considered()))
}

/// `None`, or a list of the floats.
pub(crate) fn floats(g: Gil<'_>, v: Option<Vec<f64>>) -> CResult<Mine<'_>> {
    let Some(v) = v else {
        return Ok(capi::none(g));
    };
    let list = capi::list(g)?;
    for x in v {
        capi::list_append(g, &list, &capi::float(g, x)?)?;
    }
    Ok(list)
}

/// `None`, or a list of the integers.
pub(crate) fn ints(g: Gil<'_>, v: Option<Vec<u32>>) -> CResult<Mine<'_>> {
    let Some(v) = v else {
        return Ok(capi::none(g));
    };
    let list = capi::list(g)?;
    for x in v {
        capi::list_append(g, &list, &capi::int_u64(g, x.into())?)?;
    }
    Ok(list)
}

/// `calls() -> int`.
pub(crate) fn calls<'py>(g: Gil<'py>, inner: &SearchInner) -> CResult<Mine<'py>> {
    let n = inner.with(g, |ops| Ok(ops.calls()))?;
    capi::int_u64(g, n)
}

/// `tree_hash() -> int`.
pub(crate) fn tree_hash<'py>(g: Gil<'py>, inner: &SearchInner) -> CResult<Mine<'py>> {
    let h = inner.with(g, |ops| Ok(ops.tree_hash()))?;
    capi::int_u64(g, h)
}

/// `is_privileged() -> bool`.
pub(crate) fn is_privileged<'py>(g: Gil<'py>, inner: &SearchInner) -> CResult<Mine<'py>> {
    let flag = inner.with(g, |ops| Ok(ops.is_privileged()))?;
    Ok(capi::boolean(g, flag))
}

/// `run`'s positional arguments, `(evaluator, hashes=True)`: the callable
/// and whether it receives the leaves' record hashes (#819).
pub(crate) fn run_args<'a>(g: Gil, args: Ref<'a>) -> CResult<(Ref<'a>, bool)> {
    let signature = "run(evaluator, hashes=True)";
    match capi::tuple_items(g, args, signature)?.as_slice() {
        [callable] => Ok((*callable, true)),
        [callable, flag] => Ok((*callable, capi::to_bool(g, *flag, "hashes")?)),
        _ => Err(error(g, Kind::Argument, format!("expected {signature}"))),
    }
}

/// The single positional argument of `signature`.
pub(crate) fn one_arg<'a>(g: Gil, args: Ref<'a>, signature: &str) -> CResult<[Ref<'a>; 1]> {
    let items = capi::tuple_items(g, args, signature)?;
    <[Ref<'a>; 1]>::try_from(items)
        .map_err(|_| error(g, Kind::Argument, format!("expected {signature}")))
}
