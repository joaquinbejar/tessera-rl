// SPDX-License-Identifier: MIT OR Apache-2.0

//! What a borrowed output view describes: which region of the shared
//! output storage, with which element type and shape (ADR-0003). No
//! `unsafe` here; the view objects live in `ffi::view_type`.

use core::ffi::CStr;
use core::ops::Range;

use tessera_rl_engine::{OutputDtype, OutputField};

use crate::env::Layout;

/// The element type of a view.
pub(crate) type Elem = tessera_rl_pyffi::ffi::buffer::Element;

/// The element type of an observation leaf, from its NumPy dtype name.
pub(crate) fn leaf_elem(dtype: &str) -> Option<Elem> {
    Some(match dtype {
        "bool" => Elem::Bool,
        "int8" => Elem::I8,
        "int16" => Elem::I16,
        "int32" => Elem::I32,
        "int64" => Elem::I64,
        "uint8" => Elem::U8,
        "uint16" => Elem::U16,
        "uint32" => Elem::U32,
        "float32" => Elem::F32,
        "float64" => Elem::F64,
        _ => return None,
    })
}

/// The element type of a non-observation region.
const fn region_elem(dtype: OutputDtype) -> Option<Elem> {
    match dtype {
        OutputDtype::Bool8 => Some(Elem::Bool),
        OutputDtype::F32 => Some(Elem::F32),
        OutputDtype::U32 => Some(Elem::U32),
        OutputDtype::U8 => Some(Elem::U8),
        _ => None,
    }
}

/// One view to export: a region, its element type and its shape.
#[derive(Debug, Clone)]
pub(crate) struct ViewSpec {
    pub(crate) field: OutputField,
    pub(crate) elem: Elem,
    /// The exported rows: `shape[0]` of them from `first_row`, out of the
    /// region's `total_rows` (a half's rows in split-phase modes).
    pub(crate) shape: Vec<usize>,
    pub(crate) first_row: usize,
    pub(crate) total_rows: usize,
}

/// The views of one call's outputs, keyed as the owned dict is.
#[derive(Debug, Clone)]
pub(crate) struct ViewSet {
    pub(crate) observations: Vec<ViewSpec>,
    /// Terminal observation leaves (`same_step` mode only, else empty).
    pub(crate) terminal_observations: Vec<ViewSpec>,
    /// Keyed by C strings, so building the dict per call allocates no key
    /// (#815).
    pub(crate) others: Vec<(&'static CStr, ViewSpec)>,
    /// Privileged state leaves, `[N, ...]` (ADR-0079 item 7); empty without
    /// the opt-in.
    pub(crate) state: Vec<ViewSpec>,
}

/// The privileged state leaves of `layout` as `[n, ...]` views; empty
/// without the opt-in, `None` for a leaf dtype the protocols cannot name.
fn state_views(layout: &Layout, n: usize) -> Option<Vec<ViewSpec>> {
    layout
        .state_leaves
        .iter()
        .enumerate()
        .map(|(i, leaf)| {
            let mut shape = vec![n];
            shape.extend(
                leaf.shape
                    .iter()
                    .map(|&d| usize::try_from(d).unwrap_or(usize::MAX)),
            );
            Some(ViewSpec {
                field: OutputField::PrivilegedState(i),
                elem: leaf_elem(leaf.dtype)?,
                shape,
                first_row: 0,
                total_rows: n,
            })
        })
        .collect()
}

/// The view set of `layout`; `None` for a leaf dtype the protocols cannot
/// name.
pub(crate) fn view_set(layout: &Layout) -> Option<ViewSet> {
    let (n, a) = (layout.num_envs, layout.agents);
    let leaf_views = |field: fn(usize) -> OutputField| {
        layout
            .leaves
            .iter()
            .enumerate()
            .map(|(i, leaf)| {
                let mut shape = vec![n, a];
                shape.extend(
                    leaf.shape
                        .iter()
                        .map(|&d| usize::try_from(d).unwrap_or(usize::MAX)),
                );
                Some(ViewSpec {
                    field: field(i),
                    elem: leaf_elem(leaf.dtype)?,
                    shape,
                    first_row: 0,
                    total_rows: n,
                })
            })
            .collect::<Option<Vec<_>>>()
    };
    let observations = leaf_views(OutputField::Observation)?;
    let terminal_observations = if layout.terminal {
        leaf_views(OutputField::TerminalObservation)?
    } else {
        Vec::new()
    };
    let spec = |field, dtype, shape: &[usize]| {
        Some(ViewSpec {
            field,
            elem: region_elem(dtype)?,
            shape: shape.to_vec(),
            first_row: 0,
            total_rows: n,
        })
    };
    let per_agent = [n, a];
    let others = vec![
        (
            c"rewards",
            spec(OutputField::Rewards, OutputDtype::F32, &per_agent)?,
        ),
        (
            c"agent_terminated",
            spec(OutputField::AgentTerminated, OutputDtype::Bool8, &per_agent)?,
        ),
        (
            c"agent_truncated",
            spec(OutputField::AgentTruncated, OutputDtype::Bool8, &per_agent)?,
        ),
        (
            c"alive",
            spec(OutputField::Alive, OutputDtype::Bool8, &per_agent)?,
        ),
        (
            c"acting",
            spec(OutputField::Acting, OutputDtype::Bool8, &per_agent)?,
        ),
        // ADR-0013 identity: the generation of each slot's occupant, as host
        // protocol 1 exports it (issue #273).
        (
            c"slot_generations",
            spec(OutputField::Generations, OutputDtype::U32, &per_agent)?,
        ),
        (
            c"episode_terminated",
            spec(OutputField::EpisodeTerminated, OutputDtype::Bool8, &[n])?,
        ),
        (
            c"episode_truncated",
            spec(OutputField::EpisodeTruncated, OutputDtype::Bool8, &[n])?,
        ),
        (
            c"episode_return",
            spec(OutputField::EpisodeReturn, OutputDtype::F32, &[n])?,
        ),
        (
            c"episode_length",
            spec(OutputField::EpisodeLength, OutputDtype::F32, &[n])?,
        ),
        (
            c"masks",
            spec(
                OutputField::Masks,
                OutputDtype::Bool8,
                &[n, a, layout.mask_len],
            )?,
        ),
    ];
    let state = state_views(layout, n)?;
    Some(ViewSet {
        observations,
        terminal_observations,
        others,
        state,
    })
}

/// The view set of the rows `rows` of `layout`; `None` as [`view_set`].
pub(crate) fn half_view_set(layout: &Layout, rows: &Range<usize>) -> Option<ViewSet> {
    let mut set = view_set(layout)?;
    let specs = set
        .observations
        .iter_mut()
        .chain(set.terminal_observations.iter_mut())
        .chain(set.others.iter_mut().map(|(_, spec)| spec))
        .chain(set.state.iter_mut());
    for spec in specs {
        spec.first_row = rows.start;
        *spec.shape.first_mut()? = rows.len();
    }
    Some(set)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{Bound, Leaf};

    #[test]
    fn test_view_set_shapes_follow_the_layout() {
        let layout = Layout {
            num_envs: 3,
            agents: 2,
            initial_agents: 2,
            leaves: vec![Leaf {
                name: String::new(),
                dtype: "float32",
                shape: vec![4],
                low: vec![Bound::Float(-1.0); 4],
                high: vec![Bound::Float(1.0); 4],
            }],
            sets: Vec::new(),
            action_choices: 2,
            action_nvec: vec![2],
            action_bounds: None,
            action_continuous: Vec::new(),
            action_tree: crate::action_heads::ActionNode::Discrete(2),
            mask_len: 5,
            mask_heads: vec![(0, vec![], 2)],
            entity_group_heads: 0,
            turns: "simultaneous",
            terminal: true,
            policy_groups: Vec::new(),
            teams: Vec::new(),
            roles: Vec::new(),
            state_leaves: Vec::new(),
        };
        let set = view_set(&layout).unwrap();
        assert_eq!(set.observations[0].shape, vec![3, 2, 4]);
        assert_eq!(set.observations[0].elem.itemsize(), 4);
        let masks = &set.others.iter().find(|(k, _)| *k == c"masks").unwrap().1;
        assert_eq!(masks.shape, vec![3, 2, 5]);
        assert_eq!(set.terminal_observations[0].shape, vec![3, 2, 4]);
        let generations = &set
            .others
            .iter()
            .find(|(k, _)| *k == c"slot_generations")
            .unwrap()
            .1;
        assert_eq!(generations.shape, vec![3, 2]);
        assert_eq!(generations.elem.itemsize(), 4);
        assert_eq!(leaf_elem("complex64"), None);
        let half = half_view_set(&layout, &(1..3)).unwrap();
        assert_eq!(half.observations[0].shape, vec![2, 2, 4]);
        assert_eq!(half.observations[0].first_row, 1);
        assert_eq!(half.observations[0].total_rows, 3);
    }

    #[test]
    fn test_view_set_privileged_state_one_row_per_instance() {
        let leaf = |dtype, shape| Leaf {
            name: String::new(),
            dtype,
            shape,
            low: vec![Bound::Float(0.0)],
            high: vec![Bound::Float(1.0)],
        };
        let layout = Layout {
            num_envs: 3,
            agents: 2,
            initial_agents: 2,
            leaves: vec![leaf("float32", vec![4])],
            sets: Vec::new(),
            action_choices: 2,
            action_nvec: vec![2],
            action_bounds: None,
            action_continuous: Vec::new(),
            action_tree: crate::action_heads::ActionNode::Discrete(2),
            mask_len: 0,
            mask_heads: Vec::new(),
            entity_group_heads: 0,
            turns: "simultaneous",
            terminal: false,
            policy_groups: Vec::new(),
            teams: Vec::new(),
            roles: Vec::new(),
            state_leaves: vec![leaf("uint8", vec![13])],
        };
        let set = view_set(&layout).unwrap();
        assert_eq!(set.state.len(), 1);
        assert_eq!(set.state[0].field, OutputField::PrivilegedState(0));
        assert_eq!(set.state[0].shape, vec![3, 13]);
        assert_eq!(set.state[0].elem.itemsize(), 1);
    }
}
