use super::*;

// Refine a reused operand of a complement where position subdivisions cannot
// resolve a procedural signal. Each run restricts just one scalar lane of
// one emitted value. Every slab must certify; multiple dynamic executions
// invalidate the split because they could occupy different slabs.
#[derive(Clone, Copy)]
struct Operand {
    function: *const naga::Function,
    handle: naga::Handle<E>,
    lanes: [[f64; 2]; 3],
    scalar: bool,
}

#[derive(Default)]
pub(in crate::effects) struct Partition {
    candidate: std::cell::Cell<Option<Operand>>,
    slab: Option<(Operand, usize, [f64; 2])>,
    hits: std::cell::Cell<usize>,
    prefix: Option<std::rc::Rc<RefCell<Vec<CompletedCall>>>>,
    recording: bool,
    cursor: std::cell::Cell<usize>,
}

// Before the chosen expression is first emitted, every slab executes the same
// interpreter prefix on the same arguments and input words. Replay its completed
// calls, including pointer writes and proof diagnostics. The recorded sequence
// keeps only outermost completed calls; their children are subsumed.
struct CompletedCall {
    statement: *const S,
    depth: usize,
    value: Value,
    after: State,
}

impl Partition {
    pub(in crate::effects) fn call(
        &self,
        statement: &S,
        depth: usize,
        function_count: usize,
        evaluate: impl FnOnce() -> (Value, State),
    ) -> (Value, State) {
        let Some(prefix) = &self.prefix else {
            return evaluate();
        };
        if self.hits.get() != 0 {
            return evaluate();
        }
        if !self.recording {
            let cursor = self.cursor.get();
            if let Some(call) = prefix.borrow().get(cursor)
                && call.depth == depth
                && std::ptr::eq(call.statement, statement)
            {
                self.cursor.set(cursor + 1);
                return (call.value.clone(), call.after.clone());
            }
            return evaluate();
        }
        let index = prefix.borrow().len();
        let result = evaluate();
        if self.hits.get() == 0 {
            let mut calls = prefix.borrow_mut();
            calls.truncate(index);
            // Loops can call a helper many times. Bound the retained prefix
            // by the static program size; any remaining calls execute normally.
            if index >= function_count {
                return result;
            }
            calls.push(CompletedCall {
                statement,
                depth,
                value: result.0.clone(),
                after: State {
                    arguments: result.1.arguments.clone(),
                    effects: result.1.effects.clone(),
                    proof_failures: result.1.proof_failures.clone(),
                    ..State::default()
                },
            });
        }
        result
    }

    pub(in crate::effects) fn observe(
        &self,
        evaluation: &Evaluation<'_>,
        function: &naga::Function,
        handle: naga::Handle<E>,
        get: &impl Fn(naga::Handle<E>) -> Value,
        value: &mut Value,
    ) {
        if let Some((source, lane, [lo, hi])) = self.slab {
            if !std::ptr::eq(source.function, function) || source.handle != handle {
                return;
            }
            self.hits.set(self.hits.get() + 1);
            let original = if source.scalar {
                value.clone()
            } else {
                value.part(lane)
            };
            let [a, b] = source.lanes[lane];
            if !bounds(&original)
                .is_some_and(|(x, y)| x.to_bits() == a.to_bits() && y.to_bits() == b.to_bits())
            {
                // The defining expression had a different domain from its use.
                self.hits.set(2);
                return;
            }
            let narrowed = Value::NumberRange(lo, hi);
            let narrowed = if may_be_nan(&original) {
                possibly_nan(narrowed)
            } else {
                narrowed
            };
            if source.scalar {
                *value = narrowed;
            } else {
                assign(value, &[lane], narrowed);
            }
            return;
        }
        let E::Binary {
            op: naga::BinaryOperator::Subtract,
            left,
            right,
        } = function.expressions[handle]
        else {
            return;
        };
        let unit = get(left);
        let weight = get(right);
        let scalar = bounds(&weight).is_some();
        let mut lanes = [[0.; 2]; 3];
        for (i, interval) in lanes.iter_mut().enumerate() {
            let component = |v: &Value| if scalar { v.clone() } else { v.part(i) };
            if !floating(component(&weight)) {
                return;
            }
            if bounds(&component(&unit)) != Some((1., 1.)) {
                return;
            }
            let Some((lo, hi)) = bounds(&component(&weight)) else {
                return;
            };
            if !lo.is_finite() || !hi.is_finite() {
                return;
            }
            *interval = [lo, hi];
        }
        let source = canonical_operand(function, &|| evaluation.places(function), right);
        let width =
            |limits: [[f64; 2]; 3]| limits.iter().map(|[lo, hi]| hi - lo).fold(0., f64::max);
        if width(lanes) == 0. {
            return;
        }
        if self
            .candidate
            .get()
            .is_some_and(|old| width(old.lanes) >= width(lanes))
        {
            return;
        }
        self.candidate.set(Some(Operand {
            function,
            handle: source,
            lanes,
            scalar,
        }));
    }

    pub(super) fn refine(
        &self,
        whole: f32,
        mut certify: impl FnMut(&Self, Option<usize>) -> Result<(f32, bool)>,
    ) -> f32 {
        let Some(source) = self.candidate.get() else {
            return whole;
        };
        let prefix = std::rc::Rc::new(RefCell::new(Vec::new()));
        let mut maximum = 0f32;
        for lane in 0..if source.scalar { 1 } else { 3 } {
            let [lo, hi] = source.lanes[lane];
            let count = if lo == hi {
                1
            } else {
                vork_limits::shader_proof::MAX_CARRIER_SLABS
            };
            let mut lower = lo;
            let mut channel = 0f32;
            for i in 1..=count {
                let upper = if i == count {
                    hi
                } else {
                    f64::from((lo + (hi - lo) * (i as f64 / count as f64)) as f32).clamp(lower, hi)
                };
                let split = Partition {
                    slab: Some((source, lane, [lower, upper])),
                    prefix: Some(prefix.clone()),
                    recording: lane == 0 && i == 1,
                    ..Partition::default()
                };
                let result = certify(&split, (!source.scalar).then_some(lane));
                let Ok((bound, _)) = result else {
                    return whole;
                };
                if split.hits.get() != 1 {
                    return whole;
                }
                channel = channel.max(bound);
                if channel >= whole {
                    return whole;
                }
                lower = upper;
            }
            maximum = maximum.max(channel);
        }
        maximum
    }
}
