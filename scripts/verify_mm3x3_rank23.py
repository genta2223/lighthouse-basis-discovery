#!/usr/bin/env python3
"""Independent exact integer verification of Rank-23 (3x3) and Rank-7 (2x2) matrix multiplication schemes.

Scope of Verification:
  This zero-dependency script uses explicit `require(cond, msg)` guards raising
  `VerificationError` (zero `assert` statements; fully active under `python -O`) to verify:

  1. SHA-256 Checksum Integrity (`data/CHECKSUMS.sha256`):
     Verifies every archived JSON and PNG artifact in `data/`.
  2. Exact 3x3 Rank-23 Tensor Decomposition (`data/exp4_3x3_rank23_discovery.json`):
     - Loads integer factor matrices U, V, W in {-1, 0, +1}^{9x23}.
     - Verifies exact entrywise equality over Z across all 9 x 9 x 9 = 729 entries of the
       standard 3x3 matrix multiplication tensor T_{MM_3} (27 ones, 702 zeros), proving the
       constructive tensor-rank UPPER BOUND:
           rank(T_{MM_3}) <= 23   (over any commutative ring).
       NOTE: This verifies the upper bound <= 23 only; it does NOT prove minimality / lower bounds.
     - Verifies ternary {-1, 0, +1} entries, NNZ = 147 (49 per factor), naive additions = 92,
       and exact Z/3Z trace-cyclic orbit structure (2 fixed columns + 3 x 7 cyclic 3-orbits).
  3. Companion Exact 2x2 Rank-7 Strassen Scheme (`data/exp3_strassen_7mult_discovery.json`):
     - Parses the archived integer bilinear equations `M_1..M_7` and `c11..c22` into exact
       factor matrices U_2, V_2, W_2 in {-1, 0, +1}^{4x7} and verifies exact equality across
       all 4 x 4 x 4 = 64 entries of T_{MM_2} (8 ones, 56 zeros), establishing the constructive
       upper bound rank(T_{MM_2}) <= 7 (without claiming a lower-bound proof).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
CERT_PATH = DATA_DIR / "mm3x3_rank23_verification_certificate.txt"


class VerificationError(RuntimeError):
    """Raised when an exact tensor, sparsity, or checksum check fails."""


def require(condition: bool, message: str) -> None:
    """Optimization-safe verification guard (active under `python -O`)."""
    if not condition:
        raise VerificationError(message)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums() -> list[str]:
    checksum_file = DATA_DIR / "CHECKSUMS.sha256"
    require(checksum_file.exists(), f"Missing checksum manifest: {checksum_file}")
    verified = []
    for raw in checksum_file.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        expected_hash, rel_path = raw.split(None, 1)
        rel_path = rel_path.lstrip("*").strip()
        target = DATA_DIR / rel_path
        require(target.exists(), f"Missing archived file in CHECKSUMS.sha256: {rel_path}")
        actual_hash = sha256_file(target)
        require(
            actual_hash == expected_hash,
            f"SHA-256 mismatch for {rel_path}: {actual_hash} != {expected_hash}",
        )
        verified.append(f"  [SHA-256 OK] {rel_path} ({actual_hash[:16]}...)")
    require(len(verified) > 0, "CHECKSUMS.sha256 is empty")
    return verified


def parse_linear_form(expr: str, symbol_to_idx: dict[str, int]) -> list[int]:
    """Parse a signed sum of symbols like '-a21+a23' into an exact {-1,0,+1} vector."""
    s = expr.strip()
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    require(len(s) > 0, "Empty linear form")
    if s[0] not in "+-":
        s = "+" + s
    tokens = re.findall(r"([+-])([A-Za-z0-9_]+)", s)
    reconstructed = "".join(sign + sym for sign, sym in tokens)
    require(reconstructed == s, f"Unparsed characters in linear form: {expr!r}")
    vec = [0] * len(symbol_to_idx)
    for sign, sym in tokens:
        require(sym in symbol_to_idx, f"Unknown symbol {sym!r} in {expr!r}")
        idx = symbol_to_idx[sym]
        require(vec[idx] == 0, f"Duplicate symbol {sym!r} in {expr!r}")
        vec[idx] = 1 if sign == "+" else -1
    return vec


def verify_exp3_strassen_64() -> list[str]:
    """[EXACT INTEGER CHECK] Verify all 64/64 Z-tensor entries of 2x2 Rank-7 scheme (rank <= 7)."""
    exp3_path = DATA_DIR / "exp3_strassen_7mult_discovery.json"
    exp3_sha = sha256_file(exp3_path)
    d3 = json.loads(exp3_path.read_text(encoding="utf-8"))

    m_eqs = d3["M_equations"]
    c_eqs = d3["C_equations"]
    require(len(m_eqs) == 7 and len(c_eqs) == 4, "Expected 7 M_equations and 4 C_equations in exp3")

    a_map = {"a11": 0, "a12": 1, "a21": 2, "a22": 3}
    b_map = {"b11": 0, "b12": 1, "b21": 2, "b22": 3}
    m_map = {f"M_{r}": r - 1 for r in range(1, 8)}
    c_map = {"c11": 0, "c12": 1, "c21": 2, "c22": 3}

    U2 = [[0] * 7 for _ in range(4)]
    V2 = [[0] * 7 for _ in range(4)]
    W2 = [[0] * 7 for _ in range(4)]

    for r_idx, line in enumerate(m_eqs):
        lhs, rhs = [p.strip() for p in line.split("=", 1)]
        require(lhs == f"M_{r_idx + 1}", f"Unexpected LHS in M_equations: {lhs}")
        a_part, b_part = [p.strip() for p in rhs.split("*", 1)]
        u_col = parse_linear_form(a_part, a_map)
        v_col = parse_linear_form(b_part, b_map)
        for i in range(4):
            U2[i][r_idx] = u_col[i]
            V2[i][r_idx] = v_col[i]

    for line in c_eqs:
        lhs, rhs = [p.strip() for p in line.split("=", 1)]
        require(lhs in c_map, f"Unexpected LHS in C_equations: {lhs}")
        c_idx = c_map[lhs]
        W2[c_idx] = parse_linear_form(rhs, m_map)

    nnz2 = sum(1 for M in (U2, V2, W2) for row in M for v in row if v != 0)
    adds2 = nnz2 - (7 + 7 + 4)
    require(nnz2 == d3["best_r7_nnz"] == 36, f"2x2 NNZ mismatch: {nnz2}")
    require(adds2 == d3["best_r7_additions"] == 18, f"2x2 additions mismatch: {adds2}")

    T2_std = [[[0 for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for i in range(2):
        for j in range(2):
            for k in range(2):
                T2_std[2 * i + k][2 * k + j][2 * i + j] = 1

    matched = 0
    ones = 0
    zeros = 0
    for a in range(4):
        for b in range(4):
            for c in range(4):
                t_hat = sum(U2[a][r] * V2[b][r] * W2[c][r] for r in range(7))
                require(
                    t_hat == T2_std[a][b][c],
                    f"2x2 tensor mismatch at ({a},{b},{c}): {t_hat} != {T2_std[a][b][c]}",
                )
                matched += 1
                if t_hat == 1:
                    ones += 1
                else:
                    zeros += 1
    require(matched == 64 and ones == 8 and zeros == 56, "Unexpected 2x2 tensor entry counts")

    return [
        "--------------------------------------------------------------------------------",
        "2. COMPANION 2x2 RANK-7 STRASSEN SCHEME AUDIT (EXP3 — UPPER BOUND ONLY)",
        "--------------------------------------------------------------------------------",
        f"  Artifact File        : data/{exp3_path.name} (SHA-256={exp3_sha[:16]}...)",
        f"  Sparsity / Ops       : NNZ={nnz2}, Naive Additions={adds2}, entries in {{-1, 0, +1}}",
        f"  Exact Z-Tensor Check : {matched}/64 entries exact (8/8 ones, 56/56 zeros) [PASSED]",
        "  Proven Claim Scope   : Exact constructive UPPER BOUND rank(T_{MM_2}) <= 7 over Z",
        "                         (does NOT by itself prove minimality / lower bound >= 7).",
    ]


def verify_mm3x3_rank23() -> list[str]:
    """[EXACT INTEGER CHECK] Verify all 729/729 Z-tensor entries of 3x3 Rank-23 scheme (rank <= 23)."""
    exp4_path = DATA_DIR / "exp4_3x3_rank23_discovery.json"
    exp4_sha = sha256_file(exp4_path)
    d4 = json.loads(exp4_path.read_text(encoding="utf-8"))

    best = d4["best_r23"]
    U, V, W = best["U"], best["V"], best["W"]

    require(len(U) == 9 and all(len(row) == 23 for row in U), "Invalid U dimensions (expected 9x23)")
    require(len(V) == 9 and all(len(row) == 23 for row in V), "Invalid V dimensions (expected 9x23)")
    require(len(W) == 9 and all(len(row) == 23 for row in W), "Invalid W dimensions (expected 9x23)")

    for name, M in (("U", U), ("V", V), ("W", W)):
        for i, row in enumerate(M):
            for r, val in enumerate(row):
                require(
                    isinstance(val, int) and val in (-1, 0, 1),
                    f"Invalid non-ternary entry {name}[{i},{r}] = {val}",
                )

    nnz_U = sum(1 for row in U for v in row if v != 0)
    nnz_V = sum(1 for row in V for v in row if v != 0)
    nnz_W = sum(1 for row in W for v in row if v != 0)
    total_nnz = nnz_U + nnz_V + nnz_W
    additions = (nnz_U - 23) + (nnz_V - 23) + (nnz_W - 9)
    require(total_nnz == best["nnz"] == 147, f"3x3 NNZ mismatch: {total_nnz}")
    require(additions == best["additions"] == 92, f"3x3 additions mismatch: {additions}")

    # Standard 3x3 matrix multiplication tensor T_{MM_3} (row-major 3x3: idx = 3*row + col)
    T_std = [[[0 for _ in range(9)] for _ in range(9)] for _ in range(9)]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                T_std[3 * i + k][3 * k + j][3 * i + j] = 1

    matched = 0
    ones = 0
    zeros = 0
    for a in range(9):
        for b in range(9):
            for c in range(9):
                t_hat = sum(U[a][r] * V[b][r] * W[c][r] for r in range(23))
                require(
                    t_hat == T_std[a][b][c],
                    f"3x3 tensor mismatch at ({a},{b},{c}): got {t_hat}, expected {T_std[a][b][c]}",
                )
                matched += 1
                if t_hat == 1:
                    ones += 1
                else:
                    zeros += 1

    require(matched == 729 and ones == 27 and zeros == 702, "Unexpected 3x3 tensor entry counts")

    # Verify Z/3Z trace-cyclic structure (2 fixed + 3 * 7 cyclic orbits)
    transpose_idx = [3 * (idx % 3) + (idx // 3) for idx in range(9)]
    W_cyc = [W[transpose_idx[idx]] for idx in range(9)]
    for i in range(9):
        for r in range(2):
            require(
                U[i][r] == V[i][r] == W_cyc[i][r],
                f"Fixed-column symmetry failed at row {i}, col {r}",
            )
        for r in range(7):
            require(
                U[i][2 + r] == V[i][16 + r] == W_cyc[i][9 + r]
                and V[i][2 + r] == W_cyc[i][16 + r] == U[i][9 + r]
                and W_cyc[i][2 + r] == U[i][16 + r] == V[i][9 + r],
                f"3-cycle orbit symmetry failed at row {i}, orbit {r}",
            )

    a_names = [f"a{i}{j}" for i in range(1, 4) for j in range(1, 4)]
    b_names = [f"b{i}{j}" for i in range(1, 4) for j in range(1, 4)]

    def fmt_lin(coeffs: list[int], names: list[str]) -> str:
        terms = [f"+{nm}" if v == 1 else f"-{nm}" for v, nm in zip(coeffs, names) if v != 0]
        s = "".join(terms)
        return s[1:] if s.startswith("+") else s

    eq_lines = []
    for r in range(23):
        u_col = [U[i][r] for i in range(9)]
        v_col = [V[i][r] for i in range(9)]
        eq_lines.append(f"  M_{r+1:02d} = ({fmt_lin(u_col, a_names)}) * ({fmt_lin(v_col, b_names)})")

    c_lines = []
    m_names = [f"M_{r+1:02d}" for r in range(23)]
    for c_idx in range(9):
        i, j = divmod(c_idx, 3)
        c_lines.append(f"  c{i+1}{j+1} = {fmt_lin(W[c_idx], m_names)}")

    return [
        "--------------------------------------------------------------------------------",
        "1. 3x3 MATRIX MULTIPLICATION RANK-23 SCHEME AUDIT (EXP4 — UPPER BOUND ONLY)",
        "--------------------------------------------------------------------------------",
        f"  Artifact File        : data/{exp4_path.name}",
        f"  Artifact SHA-256     : {exp4_sha}",
        f"  Seed / Sparsity      : seed={best['seed']}, NNZ(U,V,W)=({nnz_U},{nnz_V},{nnz_W}), Total NNZ={total_nnz}, Additions={additions}",
        "  Z/3Z Trace Symmetry  : 2 fixed + 3 x 7 cyclic orbits = 23 multiplications [VERIFIED]",
        f"  Exact Z-Tensor Check : {matched}/729 entries exact (27/27 ones, 702/702 zeros) [PASSED]",
        "  Proven Claim Scope   : Exact constructive UPPER BOUND rank(T_{MM_3}) <= 23 over Z",
        "                         (valid over any commutative ring; NOT a proof of minimality).",
        "",
        "Explicit 23 Bilinear Multiplications:",
        *eq_lines,
        "",
        "Explicit 9 Output Recombinations (C = A B):",
        *c_lines,
    ]


def main() -> int:
    checksum_lines = verify_checksums()
    r23_lines = verify_mm3x3_rank23()
    r7_lines = verify_exp3_strassen_64()

    lines = [
        "================================================================================",
        "INDEPENDENT EXACT Z-TENSOR VERIFICATION CERTIFICATE (EXP4 R<=23 & EXP3 R<=7)",
        "================================================================================",
        f"Python Runtime     : {sys.version.split()[0]} (assert-free `require()` guards; python -O invariant)",
        "Verification Scope : Exact integer entrywise tensor reconstruction establishing",
        "                     constructive upper bounds rank(T_{MM_3}) <= 23 (729/729 entries)",
        "                     and rank(T_{MM_2}) <= 7 (64/64 entries). Does NOT claim lower",
        "                     bounds or rank minimality.",
        f"Artifact Checksums : {len(checksum_lines)}/{len(checksum_lines)} files in data/CHECKSUMS.sha256 verified [OK]",
        "",
        *r23_lines,
        "",
        *r7_lines,
        "================================================================================",
        "FINAL VERDICT: ALL PASSED (729/729 3x3 R<=23 & 64/64 2x2 R<=7 EXACT OVER Z)",
        "================================================================================",
    ]

    report = "\n".join(lines) + "\n"
    CERT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"[Execution Mode Check: __debug__={__debug__}, Certificate Updated: {CERT_PATH.relative_to(REPO_ROOT)}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
