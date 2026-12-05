-- The step shown in the Short: if a = 2m and b = 2n, then a + b = 2(m + n).
-- Lean 4 core only (no Mathlib needed). Checked on live.lean-lang.org, Lean v4.37.0-rc1, 2026-12-02:
-- the first theorem passes; the second gives the error saved in pares.out.txt.

-- Accepted: it is the distributive law, Nat.mul_add 2 m n : 2 * (m + n) = 2 * m + 2 * n, read backwards.
theorem pares (m n : Nat) : 2 * m + 2 * n = 2 * (m + n) :=
  (Nat.mul_add 2 m n).symm

-- Rejected: the same rule does not give 2 * (m + n + 1), and Lean reports a type mismatch.
theorem pares_mal (m n : Nat) : 2 * m + 2 * n = 2 * (m + n + 1) :=
  (Nat.mul_add 2 m n).symm
