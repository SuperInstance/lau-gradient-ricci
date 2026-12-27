# Report - lau-gradient-ricci

Textbook slice lpf8 (2026-12-27, ProArt WSL x86_64). README rewritten to the
textbook standard (thesis / why + negative space / theory / worked examples /
API + failure modes / limitations / interconnections / references, plus
Not this? Look next / Goes with / Help improve / expand). Prior-art claims
were checked against the crates.io API on 2026-12-27: several generator-named
'alternative' crates do not exist (404) and those sentences were replaced
with the checked result. Version bumped (patch), metadata completed
(repository/documentation/readme, keywords <=20 chars), README included as
crate doctests via #![doc = include_str!], signature/pseudocode blocks
marked text, invariant tests added in tests/textbook_invariants.rs.
Drafting assistance: Thor-local Qwen3-Coder-30B (fleet seat) first pass;
all claims below were verified by the gates and tests, not by the draft.

FisherManifold::categorical takes simplex coordinates theta (length k-1), not probabilities: categorical(vec![0.5, 0.5]) is a boundary point with singular metric (non-finite Ricci, measured). Invariant test corrected to vec![0.5]. Deliberate crate-level allows added for needless_range_loop/type_complexity in the tensor kernels, justified in a comment (index notation mirrors the formulas).
