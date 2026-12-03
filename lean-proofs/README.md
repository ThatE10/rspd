# lean-proofs/ — machine-checked algebra behind the closed-form solve

`RspdLean/Reformulation.lean` formalizes, in Lean 4 over Mathlib, the matrix algebra that
turns the penalised reconstruction problem

    argmin_{A,B,t} ‖WX − ABX‖²_F + λ·rank(AB) + t   s.t.  ‖ABY‖²_F ≤ t

into a closed form: no gradient descent, one projection and one truncated SVD. Everything
is finite matrix algebra over ℝ.

## Read the letters first

The file uses an earlier set of letters than the rest of this package, and it certifies
the **kept map**, not the erased component. In the file:

* samples are **columns** (`W X`, `X Xᵀ`), where the package stores them as rows
  (`X Wᵀ`, `XᵀX`);
* `X` is the set whose response is **reproduced** and `Y` the set whose response is
  **suppressed**.

So the file's `X` is the package's retained set `Y` (transposed) and the file's `Y` is the
package's target set `X` (transposed). The minimiser the file proves optimal is the map
that keeps the retained response, `M_keep` in [`docs/math.md`](../docs/math.md#the-kept-map-and-the-core-table).
The package never writes that map into a model: its edit is `W_new = W − M`, with
`M + M_keep = W P` (`rspd.core.apply_erasure`). The reductions below hold as stated; only
what is written into the model differs.

The comment block at the top of the file cites documents of the RSPD research repository
(a paper draft, its decision log, `CONTRACTS.md`, `rspd/erase.py`). Those are not part of
this package; the file is copied unchanged so it stays identical to the version that was
machine-checked there.

## What is proved

| Statement | Lean theorem |
| --- | --- |
| the slack is tight (epigraph elimination) | `RSPD.epigraph_iff` |
| column augmentation `‖WX−MX‖²+‖MY‖² = ‖[WX 0] − M[X Y]‖²` | `RSPD.augment` |
| orthogonal residual split by the row-space projector | `RSPD.residual_split` |
| the pull-back `N Z⁺` is a global minimizer, with its value | `RSPD.pullback_optimal` |
| every rank-≤-r `M` with `MZ = (TP)_r` is a minimizer | `RSPD.optimal_of_mul_eq` |
| `W(I − Y S) Z = T P`, `S` the `Y`-rows of `Z⁺` | `RSPD.anchored_mul_eq` |
| the Gram-free output `U Uᵀ W (I − Y S)` is optimal | `RSPD.anchored_optimal` |
| the solve-free deflation shortcut is exact when the generators are orthogonal | `RSPD.deflation_exact` |
| the rank penalty is a hard threshold: `r* = #{σ_j² > λ}` | `RSPD.penalty_selection` |
| `Zᵀ (Z Zᵀ)⁻¹` is a pseudoinverse of `Z` when the Gram matrix is invertible | `RSPD.gram_pseudoinverse` |
| the Gram form is the pull-back: `[WX 0] Z⁺ = W G_X (G_X + G_Y)⁻¹`, `G_X = XXᵀ`, `G_Y = YYᵀ` | `RSPD.gram_form_eq_pullback` |
| `W G_X (G_X + G_Y)⁻¹` minimises `‖WX−MX‖²+‖MY‖²` over all `M` (no rank constraint) | `RSPD.gram_form_optimal` |
| anchored minus pull-back is `W` off `span(Z)`: `W(I − Y S) − [WX 0] Z⁺ = W(I − Z Z⁺)` | `RSPD.anchored_sub_pullback` |

Here `Z = [X Y]` and `T = [WX 0]`.

Three conventions keep the statements honest:

* **Eckart–Young is a hypothesis, not a theorem.** Mathlib has no SVD, so each optimality
  theorem that needs a truncated SVD takes `hEY`: "the given `N` (or `U Uᵀ (TP)`) is a best
  rank-≤-r approximation of the projected target". What is verified is the reduction of
  the claim to Eckart–Young: the orthogonal split, the rank bookkeeping, the pull-back and
  anchored identities, the threshold. `gram_form_optimal` has no rank constraint and needs
  no such hypothesis.
* **`rank M ≤ r` is factorability**, `M = A B` with `A : p × r`, `B : r × n`
  (`RSPD.FactorsThrough`); no matrix-rank theory is imported.
* **The pseudoinverse is abstracted to what is used of it**, `Z Z⁺ Z = Z` and
  `(Z⁺ Z)ᵀ = Z⁺ Z`. `gram_pseudoinverse` discharges both from a two-sided inverse of
  `Z Zᵀ`.

A weight on either set (the package's dose) is covered by applying the theorems to a
pre-scaled set, `√μ·Y`. Not formalized: the ridge limit `(G + εI)⁻¹ → G⁺`, the rank
truncation of `M` itself (COALA), and anything about cost.

## Building

```
cd lean-proofs
lake exe cache get    # optional: fetch prebuilt Mathlib instead of compiling it
lake build
```

`lean-toolchain` pins the Lean release and `lake-manifest.json` pins Mathlib and its
dependencies to exact commits. `lake build` of this file against those pins succeeds with
no `sorry`. `.lake/` is build output and is ignored.
