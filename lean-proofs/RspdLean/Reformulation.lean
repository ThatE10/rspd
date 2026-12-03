/-
# RSPD — the penalised erasure reformulation of the central optimisation problem

Statement being formalised (paper/paper.staged.tex, §"The Central Optimization
Problem"; ledger DECISION-0083):

    argmin_{A,B,t}  ‖W X − A B X‖²_F + λ·rank(A B) + t     s.t.  ‖A B Y‖²_F ≤ t

Everything here is elementary matrix algebra over ℝ. The one analytic input —
the Eckart–Young theorem (a truncated SVD is a best rank-r approximation in
Frobenius norm), which Mathlib does not have — enters as an explicit hypothesis
`hEY` wherever it is needed, so each theorem is a verified *reduction* of the
paper's claim to Eckart–Young. "rank ≤ r" is expressed exactly as the paper
does, as factorability through `Fin r` (`A : M × r`, `B : r × N`).

Notation and what is being solved for (DECISION-0170, "erase by subtraction"):
this file keeps the earlier draft's letters — `X` is the set whose response is
REPRODUCED and `Y` the set whose response is SUPPRESSED — and the minimiser it
certifies, `U Uᵀ W (1 − Y S)`, is the KEPT MAP of CONTRACTS.md. In the
repository's fixed notation (X = TARGET, erased; Y = RETAINED, kept) the two
letters are swapped: the map here is `M_keep = U Uᵀ W (1 − X S)`. The method
does NOT write that map into the model; the erasure edit is the subtraction
`W_new = W − M` with `M` the erased component (`M = W − M_keep` at full span,
`M = W X Xᵀ G_mu⁺` in general), see rspd/erase.py. The reductions proved below
hold for the kept-map problem as stated and are unaffected.

Map from the paper to this file:

* Remark (the slack is tight)          → `epigraph_iff`
* Lemma  (column augmentation)         → `augment`
* Proposition (closed form), part 1    → `residual_split`, `pullback_optimal`
* Proposition (closed form), part 2    → `optimal_of_mul_eq`
* Proposition (closed form), part 3    → `penalty_selection`
* Equation (anchored minimiser)        → `anchored_mul_eq`, `anchored_optimal`
* Remark (solve-free shortcut)         → `deflation_exact`
-/
import Mathlib.Data.Matrix.ColumnRowPartitioned
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Order.Interval.Finset.Fin
import Mathlib.Data.Fin.SuccPred
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Abel

open Matrix Finset

noncomputable section

namespace RSPD

/-! ### Squared Frobenius norm and the Frobenius inner product -/

section Fro
variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- Squared Frobenius norm `‖A‖²_F = Σ_{ij} A_{ij}²`. -/
def fro2 (A : Matrix ι κ ℝ) : ℝ := ∑ i, ∑ j, A i j ^ 2

/-- Frobenius inner product `⟨A, B⟩ = Σ_{ij} A_{ij} B_{ij}`. -/
def finner (A B : Matrix ι κ ℝ) : ℝ := ∑ i, ∑ j, A i j * B i j

lemma fro2_nonneg (A : Matrix ι κ ℝ) : 0 ≤ fro2 A :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

lemma fro2_neg (A : Matrix ι κ ℝ) : fro2 (-A) = fro2 A := by
  simp [fro2, Matrix.neg_apply]

lemma fro2_add (A B : Matrix ι κ ℝ) :
    fro2 (A + B) = fro2 A + 2 * finner A B + fro2 B := by
  unfold fro2 finner
  have h : ∀ i j, (A + B) i j ^ 2 = A i j ^ 2 + 2 * (A i j * B i j) + B i j ^ 2 := by
    intro i j; simp only [Matrix.add_apply]; ring
  simp only [h, Finset.sum_add_distrib, Finset.mul_sum]

/-- `⟨A, B⟩ = tr(Aᵀ B)`. -/
lemma finner_eq_trace (A B : Matrix ι κ ℝ) : finner A B = trace (Aᵀ * B) := by
  simp only [finner, Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  exact Finset.sum_comm

/-- Pythagoras: Frobenius-orthogonal summands add in squared norm. -/
lemma fro2_add_of_orth {A B : Matrix ι κ ℝ} (h : finner A B = 0) :
    fro2 (A + B) = fro2 A + fro2 B := by
  rw [fro2_add, h]; ring

end Fro

/-! ### The slack variable is tight (epigraph elimination) -/

section Epigraph
variable {α : Type*}

/-- `x₀` minimises `f + g` iff `(x₀, g x₀)` minimises `f x + t` over the
epigraph `{(x, t) : g x ≤ t}`. Hence the constrained form
`argmin f + λ·rank + t s.t. ‖ABY‖² ≤ t` and the penalised form
`argmin f + λ·rank + ‖ABY‖²` have the same minimisers, with `t = ‖ABY‖²`. -/
theorem epigraph_iff (f g : α → ℝ) (x₀ : α) :
    (∀ x, f x₀ + g x₀ ≤ f x + g x) ↔ (∀ x t, g x ≤ t → f x₀ + g x₀ ≤ f x + t) := by
  constructor
  · intro h x t ht
    exact (h x).trans (by linarith)
  · intro h x
    exact h x (g x) le_rfl

end Epigraph

/-! ### Rank as factorability -/

/-- `rank M ≤ r`, stated as the paper states it: `M = A B` with `A : p × r`, `B : r × n`. -/
def FactorsThrough {p n : Type*} (r : ℕ) (M : Matrix p n ℝ) : Prop :=
  ∃ (A : Matrix p (Fin r) ℝ) (B : Matrix (Fin r) n ℝ), M = A * B

lemma FactorsThrough.mul_right {p n q : Type*} [Fintype n] {r : ℕ} {M : Matrix p n ℝ}
    (h : FactorsThrough r M) (Z : Matrix n q ℝ) : FactorsThrough r (M * Z) := by
  obtain ⟨A, B, rfl⟩ := h
  exact ⟨A, B * Z, Matrix.mul_assoc _ _ _⟩

/-! ### Column augmentation: the erasure term is extra columns -/

section Augment
variable {p n q₁ q₂ : Type*} [Fintype p] [Fintype n] [Fintype q₁] [Fintype q₂]

lemma fro2_fromCols (A : Matrix p q₁ ℝ) (B : Matrix p q₂ ℝ) :
    fro2 (fromCols A B) = fro2 A + fro2 B := by
  simp only [fro2, Fintype.sum_sum_type, fromCols_apply_inl, fromCols_apply_inr,
    Finset.sum_add_distrib]

lemma fromCols_sub_fromCols (A₁ B₁ : Matrix p q₁ ℝ) (A₂ B₂ : Matrix p q₂ ℝ) :
    fromCols A₁ A₂ - fromCols B₁ B₂ = fromCols (A₁ - B₁) (A₂ - B₂) := by
  ext i (j | j) <;> simp

/-- `‖WX − MX‖² + ‖MY‖² = ‖[WX 0] − M [X Y]‖²`. -/
theorem augment (W M : Matrix p n ℝ) (X : Matrix n q₁ ℝ) (Y : Matrix n q₂ ℝ) :
    fro2 (W * X - M * X) + fro2 (M * Y)
      = fro2 (fromCols (W * X) 0 - M * fromCols X Y) := by
  rw [mul_fromCols, fromCols_sub_fromCols, fro2_fromCols, zero_sub, fro2_neg]

end Augment

/-! ### The pull-back is optimal, given Eckart–Young on the projected target -/

section Pullback
variable {p n q : Type*} [Fintype p] [Fintype n] [Fintype q] [DecidableEq q]

/-- With `P = Zp Z` an orthogonal projector satisfying `Z P = Z`, the residual
splits orthogonally: `‖T − MZ‖² = ‖TP − MZ‖² + ‖T(1 − P)‖²`. -/
theorem residual_split (T : Matrix p q ℝ) (Z : Matrix n q ℝ) (Zp : Matrix q n ℝ)
    (hZ : Z * Zp * Z = Z) (hP : (Zp * Z)ᵀ = Zp * Z) (M : Matrix p n ℝ) :
    fro2 (T - M * Z) = fro2 (T * (Zp * Z) - M * Z) + fro2 (T * (1 - Zp * Z)) := by
  have hZP : Z * (Zp * Z) = Z := by rw [← Matrix.mul_assoc, hZ]
  have hPP : Zp * Z * (Zp * Z) = Zp * Z := by
    rw [Matrix.mul_assoc, hZP]
  have hdecomp : T - M * Z = (T * (Zp * Z) - M * Z) + T * (1 - Zp * Z) := by
    rw [Matrix.mul_sub, Matrix.mul_one]; abel
  have hA : (T * (Zp * Z) - M * Z) * (1 - Zp * Z) = 0 := by
    rw [Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mul, Matrix.mul_assoc T, hPP,
      Matrix.mul_assoc M, hZP, sub_self]
  have h1P : (1 - Zp * Z)ᵀ = 1 - Zp * Z := by
    rw [transpose_sub, transpose_one, hP]
  have horth : finner (T * (Zp * Z) - M * Z) (T * (1 - Zp * Z)) = 0 := by
    rw [finner_eq_trace, ← Matrix.mul_assoc _ T (1 - Zp * Z), trace_mul_comm,
      ← Matrix.mul_assoc (1 - Zp * Z) (T * (Zp * Z) - M * Z)ᵀ T, ← h1P,
      ← transpose_mul, hA, transpose_zero, Matrix.zero_mul, trace_zero]
  rw [hdecomp, fro2_add_of_orth horth]

/-- **Pull-back optimality.** Let `N` be a best rank-≤-r approximation of the
projected target `T P` (hypothesis `hEY`, Eckart–Young) whose rows lie in the
row space of `Z` (`N P = N`, true of the truncated SVD). Then `N Zp` has rank
≤ r, minimises `‖T − M Z‖²` over all rank-≤-r `M`, and its value is the
dropped spectral energy `‖TP − N‖²` plus the unreachable energy `‖T(1 − P)‖²`. -/
theorem pullback_optimal (T : Matrix p q ℝ) (Z : Matrix n q ℝ) (Zp : Matrix q n ℝ)
    (hZ : Z * Zp * Z = Z) (hP : (Zp * Z)ᵀ = Zp * Z) (r : ℕ) (N : Matrix p q ℝ)
    (hNr : FactorsThrough r N) (hNP : N * (Zp * Z) = N)
    (hEY : ∀ N' : Matrix p q ℝ, FactorsThrough r N' →
      fro2 (T * (Zp * Z) - N) ≤ fro2 (T * (Zp * Z) - N')) :
    FactorsThrough r (N * Zp) ∧
    (∀ M : Matrix p n ℝ, FactorsThrough r M → fro2 (T - N * Zp * Z) ≤ fro2 (T - M * Z)) ∧
    fro2 (T - N * Zp * Z) = fro2 (T * (Zp * Z) - N) + fro2 (T * (1 - Zp * Z)) := by
  have hNZ : N * Zp * Z = N := by rw [Matrix.mul_assoc, hNP]
  have hval : fro2 (T - N * Zp * Z) = fro2 (T * (Zp * Z) - N) + fro2 (T * (1 - Zp * Z)) := by
    rw [residual_split T Z Zp hZ hP (N * Zp), hNZ]
  refine ⟨hNr.mul_right Zp, ?_, hval⟩
  intro M hM
  rw [hval, residual_split T Z Zp hZ hP M]
  exact add_le_add (hEY (M * Z) (hM.mul_right Z)) le_rfl

/-- **The minimisers are exactly the rank-≤-r `M` with `M Z = N`**: every such
`M` attains the optimum (the converse direction is Eckart–Young's uniqueness
clause and is not needed downstream). -/
theorem optimal_of_mul_eq (T : Matrix p q ℝ) (Z : Matrix n q ℝ) (Zp : Matrix q n ℝ)
    (hZ : Z * Zp * Z = Z) (hP : (Zp * Z)ᵀ = Zp * Z) (r : ℕ) (N : Matrix p q ℝ)
    (hNr : FactorsThrough r N) (hNP : N * (Zp * Z) = N)
    (hEY : ∀ N' : Matrix p q ℝ, FactorsThrough r N' →
      fro2 (T * (Zp * Z) - N) ≤ fro2 (T * (Zp * Z) - N'))
    (M₀ : Matrix p n ℝ) (h₀ : M₀ * Z = N) :
    ∀ M : Matrix p n ℝ, FactorsThrough r M → fro2 (T - M₀ * Z) ≤ fro2 (T - M * Z) := by
  intro M hM
  have h := (pullback_optimal T Z Zp hZ hP r N hNr hNP hEY).2.1 M hM
  rw [Matrix.mul_assoc, hNP] at h
  rw [h₀]
  exact h

end Pullback

/-! ### The anchored (Gram-free) minimiser `U Uᵀ W (1 − Y S)` -/

section Anchored
variable {p n q₁ q₂ : Type*} [Fintype p] [Fintype n] [Fintype q₁] [Fintype q₂]
  [DecidableEq n] [DecidableEq q₁] [DecidableEq q₂]

/-- With `S` the `Y`-rows of `Zp` and `T = [WX 0]`, `Z = [X Y]`:
`W (1 − Y S) Z = T (Zp Z)`. This is the identity that lets the optimum be
computed from `W` and the readout `S` alone, never from `X⁺`. -/
theorem anchored_mul_eq (W : Matrix p n ℝ) (X : Matrix n q₁ ℝ) (Y : Matrix n q₂ ℝ)
    (Zp : Matrix (q₁ ⊕ q₂) n ℝ)
    (hZ : fromCols X Y * Zp * fromCols X Y = fromCols X Y) :
    W * (1 - Y * toRows₂ Zp) * fromCols X Y
      = fromCols (W * X) (0 : Matrix p q₂ ℝ) * (Zp * fromCols X Y) := by
  have hsplit : fromCols X Y * Zp = X * toRows₁ Zp + Y * toRows₂ Zp := by
    conv_lhs => rw [← fromRows_toRows Zp]
    rw [fromCols_mul_fromRows]
  have hT : fromCols (W * X) (0 : Matrix p q₂ ℝ) * Zp = W * (X * toRows₁ Zp) := by
    conv_lhs => rw [← fromRows_toRows Zp]
    rw [fromCols_mul_fromRows, Matrix.zero_mul, add_zero, Matrix.mul_assoc]
  calc W * (1 - Y * toRows₂ Zp) * fromCols X Y
      = W * fromCols X Y - W * (Y * toRows₂ Zp * fromCols X Y) := by
          rw [Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mul,
            Matrix.mul_assoc W (Y * toRows₂ Zp) (fromCols X Y)]
    _ = W * (fromCols X Y * Zp * fromCols X Y) - W * (Y * toRows₂ Zp * fromCols X Y) := by
          rw [hZ]
    _ = W * ((X * toRows₁ Zp + Y * toRows₂ Zp) * fromCols X Y)
          - W * (Y * toRows₂ Zp * fromCols X Y) := by
          rw [hsplit]
    _ = W * (X * toRows₁ Zp * fromCols X Y) := by
          rw [Matrix.add_mul, Matrix.mul_add]; abel
    _ = fromCols (W * X) (0 : Matrix p q₂ ℝ) * (Zp * fromCols X Y) := by
          rw [← Matrix.mul_assoc W (X * toRows₁ Zp) (fromCols X Y), ← hT, Matrix.mul_assoc]

/-- **The algorithm's output is a global minimiser.** For any `U : p × r` whose
projector `U Uᵀ` truncates the projected target optimally (`hEY`: Eckart–Young
for the left singular vectors of `T P`), the matrix
`M = U Uᵀ W (1 − Y S)`, `S` = the `Y`-rows of `Zp`, has rank ≤ r and minimises
`‖WX − MX‖² + ‖MY‖²` over all rank-≤-r matrices. -/
theorem anchored_optimal (W : Matrix p n ℝ) (X : Matrix n q₁ ℝ) (Y : Matrix n q₂ ℝ)
    (Zp : Matrix (q₁ ⊕ q₂) n ℝ)
    (hZ : fromCols X Y * Zp * fromCols X Y = fromCols X Y)
    (hP : (Zp * fromCols X Y)ᵀ = Zp * fromCols X Y)
    (r : ℕ) (U : Matrix p (Fin r) ℝ)
    (hEY : ∀ N' : Matrix p (q₁ ⊕ q₂) ℝ, FactorsThrough r N' →
      fro2 (fromCols (W * X) (0 : Matrix p q₂ ℝ) * (Zp * fromCols X Y)
              - U * Uᵀ * (fromCols (W * X) (0 : Matrix p q₂ ℝ) * (Zp * fromCols X Y)))
        ≤ fro2 (fromCols (W * X) (0 : Matrix p q₂ ℝ) * (Zp * fromCols X Y) - N')) :
    FactorsThrough r (U * Uᵀ * W * (1 - Y * toRows₂ Zp)) ∧
    ∀ M' : Matrix p n ℝ, FactorsThrough r M' →
      fro2 (W * X - U * Uᵀ * W * (1 - Y * toRows₂ Zp) * X)
          + fro2 (U * Uᵀ * W * (1 - Y * toRows₂ Zp) * Y)
        ≤ fro2 (W * X - M' * X) + fro2 (M' * Y) := by
  have hZP : fromCols X Y * (Zp * fromCols X Y) = fromCols X Y := by
    rw [← Matrix.mul_assoc, hZ]
  have hPP : Zp * fromCols X Y * (Zp * fromCols X Y) = Zp * fromCols X Y := by
    rw [Matrix.mul_assoc, hZP]
  refine ⟨⟨U, Uᵀ * W * (1 - Y * toRows₂ Zp), by simp only [Matrix.mul_assoc]⟩, ?_⟩
  intro M' hM'
  rw [augment, augment]
  refine optimal_of_mul_eq (fromCols (W * X) (0 : Matrix p q₂ ℝ)) (fromCols X Y) Zp hZ hP r
    (U * Uᵀ * (fromCols (W * X) (0 : Matrix p q₂ ℝ) * (Zp * fromCols X Y)))
    ⟨U, Uᵀ * (fromCols (W * X) (0 : Matrix p q₂ ℝ) * (Zp * fromCols X Y)), by rw [Matrix.mul_assoc]⟩
    ?_ hEY _ ?_ M' hM'
  · rw [Matrix.mul_assoc (U * Uᵀ), Matrix.mul_assoc (fromCols (W * X) (0 : Matrix p q₂ ℝ)), hPP]
  · rw [Matrix.mul_assoc (U * Uᵀ) W, Matrix.mul_assoc (U * Uᵀ), anchored_mul_eq W X Y Zp hZ]

end Anchored

/-! ### The Gram form `W G_X (G_X + G_Y)⁻¹` is the pull-back, and is a global minimiser

When the Gram matrix `G = Z Zᵀ = X Xᵀ + Y Yᵀ` is invertible, `Zᵀ G⁻¹` is a
pseudoinverse of `Z` in the sense used throughout this file
(`gram_pseudoinverse`), and the pull-back `T Z⁺` collapses to the closed form
`W G_X (G_X + G_Y)⁻¹` with `G_X = X Xᵀ`, `G_Y = Y Yᵀ` (`gram_form_eq_pullback`).
That matrix is a global, rank-unconstrained minimiser of
`‖WX − MX‖² + ‖MY‖²` (`gram_form_optimal`). Finally, the anchored matrix
`W (1 − Y S)` and the pull-back `T Z⁺` differ by exactly `W (1 − Z Z⁺)`, i.e. by
`W` restricted to the complement of `span(Z)` (`anchored_sub_pullback`); the two
agree on `span(Z)` (`anchored_mul_eq`) and hence in objective value.

The μ-weighted objective `‖WX − MX‖² + μ‖MY‖²` is the same statement with `Y`
replaced by `√μ · Y`, exactly as `augment` already treats it; `G_Y` is then
`μ Y Yᵀ`. No extra parameter is introduced here. -/

section Gram
variable {p n q q₁ q₂ : Type*} [Fintype p] [Fintype n] [Fintype q] [Fintype q₁] [Fintype q₂]
  [DecidableEq n] [DecidableEq q₁] [DecidableEq q₂]

/-- A two-sided inverse `Ginv` of the Gram matrix `G = Z Zᵀ` yields the
pseudoinverse `Zp = Zᵀ Ginv`: `Z Zp Z = Z` and `(Zp Z)ᵀ = Zp Z`. (`G` is
symmetric, hence so is `Ginv`.) -/
theorem gram_pseudoinverse (Z : Matrix n q ℝ) (Ginv : Matrix n n ℝ)
    (hG : Z * Zᵀ * Ginv = 1) (hG' : Ginv * (Z * Zᵀ) = 1) :
    Z * (Zᵀ * Ginv) * Z = Z ∧ (Zᵀ * Ginv * Z)ᵀ = Zᵀ * Ginv * Z := by
  have hGT : (Z * Zᵀ)ᵀ = Z * Zᵀ := by rw [transpose_mul, transpose_transpose]
  have hGinvT : Ginvᵀ = Ginv := by
    calc Ginvᵀ = Ginvᵀ * (Z * Zᵀ * Ginv) := by rw [hG, Matrix.mul_one]
      _ = Ginvᵀ * (Z * Zᵀ)ᵀ * Ginv := by rw [hGT, ← Matrix.mul_assoc]
      _ = (Z * Zᵀ * Ginv)ᵀ * Ginv := by rw [transpose_mul (Z * Zᵀ) Ginv]
      _ = Ginv := by rw [hG, transpose_one, Matrix.one_mul]
  constructor
  · rw [← Matrix.mul_assoc, hG, Matrix.one_mul]
  · rw [transpose_mul, transpose_mul, transpose_transpose, hGinvT, Matrix.mul_assoc]

/-- `Z Zᵀ = X Xᵀ + Y Yᵀ` for `Z = [X Y]`. -/
lemma fromCols_mul_transpose (X : Matrix n q₁ ℝ) (Y : Matrix n q₂ ℝ) :
    fromCols X Y * (fromCols X Y)ᵀ = X * Xᵀ + Y * Yᵀ := by
  rw [transpose_fromCols, fromCols_mul_fromRows]

/-- `Z Zp = X S_X + Y S` with `S_X`, `S` the `X`- and `Y`-rows of `Zp`
(the `hsplit` step of `anchored_mul_eq`, as a standalone lemma). -/
lemma fromCols_mul_eq_split (X : Matrix n q₁ ℝ) (Y : Matrix n q₂ ℝ)
    (Zp : Matrix (q₁ ⊕ q₂) n ℝ) :
    fromCols X Y * Zp = X * toRows₁ Zp + Y * toRows₂ Zp := by
  conv_lhs => rw [← fromRows_toRows Zp]
  rw [fromCols_mul_fromRows]

/-- `T Zp = W X S_X` for `T = [WX 0]` (the `hT` step of `anchored_mul_eq`). -/
lemma fromCols_zero_mul_eq (W : Matrix p n ℝ) (X : Matrix n q₁ ℝ)
    (Zp : Matrix (q₁ ⊕ q₂) n ℝ) :
    fromCols (W * X) (0 : Matrix p q₂ ℝ) * Zp = W * (X * toRows₁ Zp) := by
  conv_lhs => rw [← fromRows_toRows Zp]
  rw [fromCols_mul_fromRows, Matrix.zero_mul, add_zero, Matrix.mul_assoc]

/-- **The Gram form is the pull-back.** With `Z = [X Y]`, `T = [WX 0]` and
`Ginv` an inverse of `Z Zᵀ = X Xᵀ + Y Yᵀ`: `T (Zᵀ Ginv) = W (X Xᵀ) Ginv`, i.e.
`T Z⁺ = W G_X (G_X + G_Y)⁻¹`. The μ-weighted version is this theorem applied to
the already-scaled `√μ · Y`, as in `augment`. -/
theorem gram_form_eq_pullback (W : Matrix p n ℝ) (X : Matrix n q₁ ℝ) (Y : Matrix n q₂ ℝ)
    (Ginv : Matrix n n ℝ) :
    fromCols (W * X) (0 : Matrix p q₂ ℝ) * ((fromCols X Y)ᵀ * Ginv)
      = W * (X * Xᵀ) * Ginv := by
  rw [← Matrix.mul_assoc, transpose_fromCols, fromCols_mul_fromRows, Matrix.zero_mul, add_zero,
    Matrix.mul_assoc W X Xᵀ]

/-- **The Gram form is a global minimiser.** If `Ginv` inverts `Z Zᵀ`
(`Z = [X Y]`), then `M_G = W (X Xᵀ) Ginv` satisfies `M_G Z = T (Z⁺ Z)` and
minimises `‖[WX 0] − M Z‖²`, equivalently `‖WX − MX‖² + ‖MY‖²`, over **all**
`M` (no rank constraint). -/
theorem gram_form_optimal (W : Matrix p n ℝ) (X : Matrix n q₁ ℝ) (Y : Matrix n q₂ ℝ)
    (Ginv : Matrix n n ℝ)
    (hG : fromCols X Y * (fromCols X Y)ᵀ * Ginv = 1)
    (hG' : Ginv * (fromCols X Y * (fromCols X Y)ᵀ) = 1) :
    W * (X * Xᵀ) * Ginv * fromCols X Y
      = fromCols (W * X) (0 : Matrix p q₂ ℝ) * ((fromCols X Y)ᵀ * Ginv * fromCols X Y) ∧
    (∀ M : Matrix p n ℝ,
      fro2 (fromCols (W * X) (0 : Matrix p q₂ ℝ) - W * (X * Xᵀ) * Ginv * fromCols X Y)
        ≤ fro2 (fromCols (W * X) (0 : Matrix p q₂ ℝ) - M * fromCols X Y)) ∧
    ∀ M : Matrix p n ℝ,
      fro2 (W * X - W * (X * Xᵀ) * Ginv * X) + fro2 (W * (X * Xᵀ) * Ginv * Y)
        ≤ fro2 (W * X - M * X) + fro2 (M * Y) := by
  obtain ⟨hZ, hP⟩ := gram_pseudoinverse (fromCols X Y) Ginv hG hG'
  have hMZ : W * (X * Xᵀ) * Ginv * fromCols X Y
      = fromCols (W * X) (0 : Matrix p q₂ ℝ) * ((fromCols X Y)ᵀ * Ginv * fromCols X Y) := by
    rw [← gram_form_eq_pullback W X Y Ginv, Matrix.mul_assoc]
  have hopt : ∀ M : Matrix p n ℝ,
      fro2 (fromCols (W * X) (0 : Matrix p q₂ ℝ) - W * (X * Xᵀ) * Ginv * fromCols X Y)
        ≤ fro2 (fromCols (W * X) (0 : Matrix p q₂ ℝ) - M * fromCols X Y) := by
    intro M
    rw [residual_split _ _ _ hZ hP (W * (X * Xᵀ) * Ginv),
      residual_split _ _ _ hZ hP M, hMZ, sub_self]
    have h0 : fro2 (0 : Matrix p (q₁ ⊕ q₂) ℝ) = 0 := by simp [fro2]
    rw [h0]
    exact add_le_add (fro2_nonneg _) le_rfl
  refine ⟨hMZ, hopt, fun M => ?_⟩
  rw [augment, augment]
  exact hopt M

/-- **Anchored minus pull-back is `W` off `span(Z)`.** With `S = toRows₂ Zp`
and `T = [WX 0]`: `W (1 − Y S) − T Zp = W (1 − Z Zp)`. No pseudoinverse
hypothesis is needed; this is the identity `W − W Y S − W X S_X = W (1 − Z Zp)`. -/
theorem anchored_sub_pullback (W : Matrix p n ℝ) (X : Matrix n q₁ ℝ) (Y : Matrix n q₂ ℝ)
    (Zp : Matrix (q₁ ⊕ q₂) n ℝ) :
    W * (1 - Y * toRows₂ Zp) - fromCols (W * X) (0 : Matrix p q₂ ℝ) * Zp
      = W * (1 - fromCols X Y * Zp) := by
  rw [fromCols_zero_mul_eq, fromCols_mul_eq_split]
  simp only [Matrix.mul_sub, Matrix.mul_one, Matrix.mul_add]
  abel

end Gram

/-! ### The solve-free shortcut is exact iff the generators are orthogonal -/

section Deflation
variable {p n q₁ q₂ k : Type*} [Fintype p] [Fintype n] [Fintype q₁] [Fintype q₂] [Fintype k]
  [DecidableEq n]

/-- If `Qy` spans the erasure batch (`Qy Qyᵀ Y = Y`) and is orthogonal to the
retained batch (`Qyᵀ X = 0`), then `U Uᵀ W (1 − Qy Qyᵀ)` erases `Y` exactly,
reproduces the truncated response on `X`, and is a global minimiser of the
penalised objective at rank `r` (given Eckart–Young for `U` on `W X`). -/
theorem deflation_exact (W : Matrix p n ℝ) (X : Matrix n q₁ ℝ) (Y : Matrix n q₂ ℝ)
    (Qy : Matrix n k ℝ) (hXY : Qyᵀ * X = 0) (hY : Qy * Qyᵀ * Y = Y)
    (r : ℕ) (U : Matrix p (Fin r) ℝ)
    (hEY : ∀ N' : Matrix p q₁ ℝ, FactorsThrough r N' →
      fro2 (W * X - U * Uᵀ * (W * X)) ≤ fro2 (W * X - N')) :
    FactorsThrough r (U * Uᵀ * W * (1 - Qy * Qyᵀ)) ∧
    U * Uᵀ * W * (1 - Qy * Qyᵀ) * Y = 0 ∧
    ∀ M' : Matrix p n ℝ, FactorsThrough r M' →
      fro2 (W * X - U * Uᵀ * W * (1 - Qy * Qyᵀ) * X) + fro2 (U * Uᵀ * W * (1 - Qy * Qyᵀ) * Y)
        ≤ fro2 (W * X - M' * X) + fro2 (M' * Y) := by
  have hY' : Qy * (Qyᵀ * Y) = Y := by rw [← Matrix.mul_assoc]; exact hY
  have hMX : U * Uᵀ * W * (1 - Qy * Qyᵀ) * X = U * Uᵀ * (W * X) := by
    simp only [Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mul, Matrix.mul_assoc, hXY,
      Matrix.mul_zero, sub_zero]
  have hMY : U * Uᵀ * W * (1 - Qy * Qyᵀ) * Y = 0 := by
    simp only [Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mul, Matrix.mul_assoc, hY', sub_self]
  refine ⟨⟨U, Uᵀ * W * (1 - Qy * Qyᵀ), by simp only [Matrix.mul_assoc]⟩, hMY, ?_⟩
  intro M' hM'
  have h0 : fro2 (0 : Matrix p q₂ ℝ) = 0 := by simp [fro2]
  rw [hMX, hMY, h0]
  exact add_le_add (hEY (M' * X) (hM'.mul_right X)) (fro2_nonneg _)

end Deflation

/-! ### Rank penalty ⇒ hard threshold on the spectrum -/

section Penalty
variable {m : ℕ}

/-- Penalised cost of keeping the first `r` singular triples of a spectrum `σ`
(indices `0, …, r−1`): the dropped energy `Σ_{j ≥ r} σ_j²` plus `λ r`. -/
def penaltyCost (σ : Fin m → ℝ) (lam : ℝ) (r : ℕ) : ℝ :=
  (∑ j : Fin m, if r ≤ (j : ℕ) then σ j ^ 2 else 0) + lam * r

/-- `#{j : σ_j² > λ}`. -/
def keepCount (σ : Fin m → ℝ) (lam : ℝ) : ℕ :=
  (Finset.univ.filter fun j : Fin m => lam < σ j ^ 2).card

lemma card_filter_val_lt (r : ℕ) (hr : r ≤ m) :
    (Finset.univ.filter fun j : Fin m => (j : ℕ) < r).card = r := by
  have himage : (Finset.univ.filter fun j : Fin m => (j : ℕ) < r)
      = Finset.univ.image (Fin.castLE hr) := by
    ext j
    rw [Finset.mem_filter, Finset.mem_image]
    constructor
    · rintro ⟨-, hj⟩
      exact ⟨⟨j, hj⟩, Finset.mem_univ _, Fin.ext rfl⟩
    · rintro ⟨i, -, rfl⟩
      exact ⟨Finset.mem_univ _, i.isLt⟩
  rw [himage, Finset.card_image_of_injective _ (Fin.castLE_injective hr), Finset.card_univ,
    Fintype.card_fin]

lemma penaltyCost_eq (σ : Fin m → ℝ) (lam : ℝ) (r : ℕ) (hr : r ≤ m) :
    penaltyCost σ lam r = ∑ j : Fin m, if (j : ℕ) < r then lam else σ j ^ 2 := by
  have hlam : lam * r = ∑ j : Fin m, if (j : ℕ) < r then lam else 0 := by
    rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul,
      card_filter_val_lt r hr, mul_comm]
  unfold penaltyCost
  rw [hlam, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  by_cases h : (j : ℕ) < r
  · simp [h, not_le.mpr h]
  · simp [h, not_lt.mp h]

/-- For a descending nonnegative spectrum the kept set `{j : σ_j² > λ}` is an
initial segment, so `j < keepCount ↔ σ_j² > λ`. -/
lemma lt_keepCount_iff (σ : Fin m → ℝ) (hσ : Antitone σ) (h0 : ∀ j, 0 ≤ σ j) (lam : ℝ)
    (j : Fin m) : (j : ℕ) < keepCount σ lam ↔ lam < σ j ^ 2 := by
  unfold keepCount
  set S := Finset.univ.filter fun j : Fin m => lam < σ j ^ 2 with hS
  have hdown : ∀ i j : Fin m, i ≤ j → j ∈ S → i ∈ S := by
    intro i j hij hj
    simp only [hS, Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢
    exact lt_of_lt_of_le hj (pow_le_pow_left₀ (h0 j) (hσ hij) 2)
  constructor
  · intro hlt
    by_contra hj
    have hsub : S ⊆ Finset.Iio j := by
      intro i hi
      rw [Finset.mem_Iio]
      by_contra hji
      have hjS := hdown j i (not_lt.mp hji) hi
      rw [hS, Finset.mem_filter] at hjS
      exact hj hjS.2
    have := Finset.card_le_card hsub
    rw [Fin.card_Iio] at this
    exact absurd hlt (not_lt.mpr this)
  · intro hj
    have hj' : j ∈ S := by simp [hS, hj]
    have hsub : Finset.Iic j ⊆ S := fun i hi => hdown i j (Finset.mem_Iic.mp hi) hj'
    have := Finset.card_le_card hsub
    rw [Fin.card_Iic] at this
    exact this

/-- **Rank selection.** For a descending nonnegative spectrum and `λ ≥ 0`, the
penalised cost is minimised over `0 ≤ r ≤ m` by `r* = #{j : σ_j² > λ}`:
the rank penalty is a hard threshold at `√λ`. -/
theorem penalty_selection (σ : Fin m → ℝ) (hσ : Antitone σ) (h0 : ∀ j, 0 ≤ σ j)
    (lam : ℝ) (r : ℕ) (hr : r ≤ m) :
    penaltyCost σ lam (keepCount σ lam) ≤ penaltyCost σ lam r := by
  have hk : keepCount σ lam ≤ m := by
    unfold keepCount
    exact (Finset.card_le_univ _).trans (by simp)
  rw [penaltyCost_eq σ lam _ hk, penaltyCost_eq σ lam r hr]
  refine Finset.sum_le_sum fun j _ => ?_
  simp only [lt_keepCount_iff σ hσ h0 lam j]
  by_cases h1 : lam < σ j ^ 2 <;> by_cases h2 : (j : ℕ) < r <;> simp [h1, h2] <;> linarith

end Penalty

end RSPD

end
