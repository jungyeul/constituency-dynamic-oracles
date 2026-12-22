# Dynamic oracles

The experiment identifiers and their order are fixed.

| Identifier | Oracle | Status |
| --- | --- | --- |
| R1 | Reachability | Implemented for paired canonical TD and arity-specific BU |
| R2 | Rollout | Implemented; bounded model rollouts for both parsers |
| R3 | Repair | Implemented; reference-continuation repairs for both parsers |

All conditions share the frozen corpus-specific POS checkpoint and cached
train/dev/test XPOS, supplied sentence/token boundaries, transition inventory
and guards, pretrained resources, architecture, independently trained LoRA
adapters, initialization seed 1111, optimizer, batches, learning rates, ten full
parser passes, development selection, and greedy test decoder. R1 starts from
the same seeded initialization, without loading a trained static parser.
The parser predicts phrases only. Primary test scoring uses EVALB_SPMRL with spmrl.prm; development selection uses JP-EVALB phrase F1. Auxiliary scorers use the same post-decoding exports.

R2 search budgets, approximation, inference isolation and exhaustive audits are
specified in [R2 rollout details](R2.md). Only the oracle callback changes;
the dynamic training loop and completion guard are shared.

R3's validated suffix rewrites, preference and explicit fallback are specified
in [R3 repair details](R3.md) and the executable
[review notebook](../notebooks/repair_dynamic_oracles.ipynb).

## Objective and training

`reachability.py` counts `(raw phrase label, word start, word end)` occurrences
with multiplicity, excluding POS preterminals and the outer root. Function tags
remain part of the raw labels. This is the manuscript's symmetric-difference
loss; it is distinct from either test scorer's normalized F1. The chart minimizes
final loss over completions permitted by the actual inventory and guards.
Impossible completions have infinite value. Constructed occurrences contribute
fixed loss; a future matched occurrence decreases it by one, and an unmatched
occurrence increases it by one.

R1 training uses a deterministic optimal witness as its single cross-entropy
target. `optimal_actions` enumerates the full minimum-cost set through legal
successors for audits. On a reference prefix, the next gold action is already
a zero-loss witness. Off the reference path, ties follow deterministic chart
inventory, partition and closure-group order.

The dynamic training policy is shared by R1, R2 and R3: one identical native
teacher-forcing pass, then nine passes with probability 0.5 of executing the
highest-scoring legal, completable model action and otherwise the oracle
witness. The target always comes from the oracle. The loss remains mean action
cross-entropy. Exploration rejects and counts legal BU actions that strand the
restricted arity inventory. Test decoding is unchanged. An unavailable target
fails the run; training examples are never silently removed.

## Bottom-up chart

Completed stack trees and unread preterminals form opaque frontier atoms.
A new constituent must end at or to the right of the current stack top: an
interval ending below that top can no longer be introduced. Conversely, an
ordered tree over these atoms satisfying this condition admits a postorder
completion from the current stack. The interval/forest chart chooses allowed
label–arity actions and ordered child partitions. Unary closure accounts for
the actual remaining consecutive-unary allowance, including the preterminal's
word edge. Without child-label grammar constraints, unmatched unary wrappers
cannot help, so closure adds the largest available number of unmatched gold
occurrences. A branching node starts a new unary allowance. Final root actions
respect their observed arities and root-specific guard.

For `m` frontier atoms and maximum available arity `K`, the chart takes
O(m^3 K) time and O(m^2 K) space, plus local label scoring. It accounts for
false-positive branching nodes required by the restricted inventory.

## Top-down chart

Existing open frames close from the inside out at nondecreasing word boundaries.
Consecutive frames closing at the same boundary form a group, so equal-span
unary occurrences are matched as multisets without imposing an unscored label
order. Between distinct closure boundaries, new children form a forest inside
the innermost remaining frame. New ancestors cannot surround existing frames
or cross these forest boundaries.

Gold intervals are laminar. A depth-bounded dynamic program selects the largest
representable subset of gold occurrences in each fresh forest. Wrong fresh
nodes cannot help: TD permits every positive child arity and has no child-label
grammar, so their removal preserves the children and lowers loss. Depth is
bounded by the exact remaining open-node allowance. Gold matches assigned to
existing equal-span frames are reserved before adding fresh unary nodes.
A second dynamic program chooses the existing frames' closure groups and
endpoints. An initial empty forest is allowed only if the innermost frame
already has a child. The root closes at the final boundary, then FINISH applies.
This includes incompatible endpoint obligations after erroneous openings.

For `D` existing frames and `n` words, closure grouping takes O(D^2 n^2)
time and O(D n) space, excluding cached forest values and gold depth tables.
An interval count replaces the depth table when the available depth is ample.

## Reproduction and validation

The C++17 chart automatically compiles using
`c++ -O3 -std=c++17 -shared -fPIC`. Select a compiler with `CXX` and optionally
set `STANZA_ORACLE_BUILD` for its cache. The cache is outside Git. R1 does not
use neural rollouts or beam search.

```bash
python -m unittest discover -s tests -p 'test_reachability*.py' -v
python run.py --oracle R1 --stage parse --systems bu td --datasets spmrl --dry-run
python run.py --oracle R1 --stage parse --systems bu td --datasets spmrl
```

These commands reuse the frozen shared POS inputs. The reproduction runner is
sequential; machine-specific scheduling stays outside Git. `--smoke` on the
training wrapper uses twelve cached examples, one pass and immediate exploration
for gradient/checkpoint/export validation, in a separate output directory.
Such runs are explicitly marked and excluded from result aggregation.

Independent exhaustive tests check exact losses and zero-regret witness actions
on short states, including restricted-arity dead ends, unary multiplicity,
equal-span label permutations, conflicting TD endpoint obligations and depth
limits. Other tests exercise the actual Stanza transitions and real SPMRL
gold/error states. Ignored run outputs record per-batch query cost, coverage,
exploration, dead-end rejection and completed-example counts.
