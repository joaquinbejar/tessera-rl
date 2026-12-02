// SPDX-License-Identifier: MIT OR Apache-2.0

//! The action heads the Python layer drives (#820): every action space the
//! engine accepts (`Space::heads`, ADR-0053, ADR-0062 item 6), with a
//! description of the space for the Gymnasium and PettingZoo adapters.

use tessera_rl_core::space::{BoxBounds, DType, Space};
use tessera_rl_engine::EngineError;

use crate::env::BindError;

/// One node of an action space, in declaration order: `layout()`'s
/// `action_tree`. Discrete heads are the `Discrete`, `MultiDiscrete` and
/// `MultiBinary` nodes, continuous heads the `Box` elements, each in the
/// order `Space::heads` gives them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ActionNode {
    /// `Discrete(n)`: one discrete head.
    Discrete(u32),
    /// `MultiDiscrete(nvec)`: one discrete head per component.
    MultiDiscrete(Vec<u32>),
    /// `MultiBinary(shape)`: one discrete head of 2 per element.
    MultiBinary(Vec<u32>),
    /// An `f32` box: one continuous head per element, in C order; `low` and
    /// `high` hold one value or one per element.
    Box {
        /// The box's shape.
        shape: Vec<u32>,
        /// Inclusive lower bounds.
        low: Vec<f64>,
        /// Inclusive upper bounds.
        high: Vec<f64>,
    },
    /// Entries in declaration order.
    Dict(Vec<(String, ActionNode)>),
    /// Items in order.
    Tuple(Vec<ActionNode>),
}

/// One agent's action heads, as `layout()` reports them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ActionHeads {
    /// Choices of the one discrete head when the agent has no other head;
    /// 0 otherwise.
    pub(crate) choices: u32,
    /// Bounds of the one continuous head when the agent has no other head.
    pub(crate) bounds: Option<(f64, f64)>,
    /// Choices per discrete head, in order.
    pub(crate) nvec: Vec<u32>,
    /// Inclusive bounds per continuous head, in order.
    pub(crate) continuous: Vec<(f64, f64)>,
    /// The space, for the adapters.
    pub(crate) tree: ActionNode,
}

/// The action heads of `space`.
///
/// # Errors
///
/// [`BindError::Engine`] for a space that cannot carry actions (the pool
/// refuses it first), and [`BindError::Argument`] for a space with no head.
pub(crate) fn action_heads(space: &Space) -> Result<ActionHeads, BindError> {
    let (nvec, continuous) = space
        .heads()
        .map_err(|e| BindError::Engine(EngineError::UnsupportedSpace { what: e.what() }))?
        .into_parts();
    if nvec.is_empty() && continuous.is_empty() {
        return Err(BindError::Argument(
            "an action space without heads is not exposed".to_owned(),
        ));
    }
    let tree = node(space)?;
    let choices = match (nvec.as_slice(), continuous.is_empty()) {
        ([n], true) => *n,
        _ => 0,
    };
    let bounds = match (nvec.is_empty(), continuous.as_slice()) {
        (true, [one]) => Some(*one),
        _ => None,
    };
    Ok(ActionHeads {
        choices,
        bounds,
        nvec,
        continuous,
        tree,
    })
}

fn node(space: &Space) -> Result<ActionNode, BindError> {
    Ok(match space {
        Space::Discrete { n } => ActionNode::Discrete(*n),
        Space::MultiDiscrete { nvec } => ActionNode::MultiDiscrete(nvec.clone()),
        Space::MultiBinary { shape } => ActionNode::MultiBinary(shape.clone()),
        Space::Box {
            shape,
            dtype: DType::F32,
            bounds: BoxBounds::Float { low, high },
        } => ActionNode::Box {
            shape: shape.clone(),
            low: low.clone(),
            high: high.clone(),
        },
        Space::Dict(entries) => ActionNode::Dict(
            entries
                .iter()
                .map(|(key, inner)| Ok((key.clone(), node(inner)?)))
                .collect::<Result<_, BindError>>()?,
        ),
        Space::Tuple(items) => ActionNode::Tuple(items.iter().map(node).collect::<Result<_, _>>()?),
        // `Space::heads` refuses every other space before this walk.
        Space::Box { .. } | Space::Set { .. } => {
            return Err(BindError::Engine(EngineError::UnsupportedSpace {
                what: "action space",
            }));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::{ActionHeads, ActionNode, action_heads};
    use crate::env::BindError;
    use tessera_rl_core::space::{BoxBounds, DType, Space};

    fn float(shape: Vec<u32>, low: Vec<f64>, high: Vec<f64>) -> Space {
        Space::Box {
            shape,
            dtype: DType::F32,
            bounds: BoxBounds::Float { low, high },
        }
    }

    fn heads(space: &Space) -> ActionHeads {
        match action_heads(space) {
            Ok(h) => h,
            Err(e) => panic!("{e:?}"),
        }
    }

    #[test]
    fn test_action_heads_discrete_and_multidiscrete_keep_their_choices() {
        let one = heads(&Space::Discrete { n: 4 });
        assert_eq!((one.choices, one.bounds, one.nvec), (4, None, vec![4]));
        assert_eq!(one.tree, ActionNode::Discrete(4));
        let single = heads(&Space::MultiDiscrete { nvec: vec![5] });
        assert_eq!((single.choices, single.nvec), (5, vec![5]));
        let multi = heads(&Space::MultiDiscrete { nvec: vec![3, 5] });
        assert_eq!((multi.choices, multi.nvec), (0, vec![3, 5]));
        assert_eq!(multi.continuous, Vec::new());
    }

    #[test]
    fn test_action_heads_multibinary_is_two_choices_per_element() {
        let h = heads(&Space::MultiBinary { shape: vec![2] });
        assert_eq!((h.choices, h.nvec), (0, vec![2, 2]));
        assert_eq!(h.tree, ActionNode::MultiBinary(vec![2]));
    }

    #[test]
    fn test_action_heads_one_element_box_reports_bounds() {
        let h = heads(&float(vec![1], vec![-1.0], vec![1.0]));
        assert_eq!((h.choices, h.bounds), (0, Some((-1.0, 1.0))));
        assert_eq!(h.continuous, vec![(-1.0, 1.0)]);
        assert_eq!(h.nvec, Vec::<u32>::new());
    }

    #[test]
    fn test_action_heads_multi_element_box_has_one_head_per_element() {
        let h = heads(&float(vec![3], vec![-1.0, 0.0, -2.0], vec![1.0, 4.0, 2.0]));
        assert_eq!(h.bounds, None);
        assert_eq!(h.continuous, vec![(-1.0, 1.0), (0.0, 4.0), (-2.0, 2.0)]);
        let broadcast = heads(&float(vec![2, 2], vec![-1.0], vec![1.0]));
        assert_eq!(broadcast.continuous, vec![(-1.0, 1.0); 4]);
        assert_eq!(
            broadcast.tree,
            ActionNode::Box {
                shape: vec![2, 2],
                low: vec![-1.0],
                high: vec![1.0],
            }
        );
    }

    #[test]
    fn test_action_heads_mixed_dict_and_tuple_in_declaration_order() {
        let leaves = || {
            vec![
                Space::Discrete { n: 3 },
                float(vec![2], vec![-1.0], vec![1.0]),
                Space::MultiBinary { shape: vec![2] },
            ]
        };
        let keys = ["move", "aim", "flags"];
        let dict = Space::Dict(keys.iter().map(|k| (*k).to_owned()).zip(leaves()).collect());
        let tuple = Space::Tuple(leaves());
        for space in [&dict, &tuple] {
            let h = heads(space);
            assert_eq!((h.choices, h.bounds), (0, None));
            assert_eq!(h.nvec, vec![3, 2, 2]);
            assert_eq!(h.continuous, vec![(-1.0, 1.0); 2]);
        }
        let ActionNode::Dict(entries) = heads(&dict).tree else {
            panic!("not a dict");
        };
        let names: Vec<&str> = entries.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(names, keys);
        let nested = Space::Tuple(vec![dict, Space::Discrete { n: 2 }]);
        assert_eq!(heads(&nested).nvec, vec![3, 2, 2, 2]);
    }

    #[test]
    fn test_action_heads_refuses_unsupported_and_empty_spaces() {
        let set = Space::Set {
            inner: Box::new(Space::Discrete { n: 2 }),
            max: 2,
        };
        let f64_box = Space::Box {
            shape: vec![1],
            dtype: DType::F64,
            bounds: BoxBounds::Float {
                low: vec![0.0],
                high: vec![1.0],
            },
        };
        for space in [set, f64_box] {
            assert!(matches!(action_heads(&space), Err(BindError::Engine(_))));
        }
        assert!(matches!(
            action_heads(&Space::Tuple(Vec::new())),
            Err(BindError::Argument(_))
        ));
    }
}
