# `lighthouse-basis-discovery`

**Cross-Domain Benchmark Archive: Symmetry-Guided Basis Discovery, Exact Tensor Decompositions, & Structural Obstruction Diagnostics**

This repository archives the experimental datasets (`exp1`–`exp9`), diagnostic figures, chronological execution log (`lighthouse_20261204_log.jsonl`), and exact verification scripts across physics, algebraic complexity, coding theory, combinatorial optimization, arithmetic geometry, and differential topology.

---

## Included Benchmark Suite (`exp1` – `exp9`)

| Experiment | Data Artifact | Domain & Key Result |
|---|---|---|
| **Exp 1** | `data/exp1_special_relativity_rediscovery.json` | Minkowski invariant metric & speed-of-light parameter recovery ($c_{\text{clean}} = 2.99792458$). |
| **Exp 2** | `data/exp2_gr_and_kepler_discovery.json` | Schwarzschild horizon ($r_s \approx 2.0066$) & Kepler orbital invariant spectral gap ($772.1$). |
| **Exp 3** | `data/exp3_strassen_7mult_discovery.json` | $2 \times 2$ matrix multiplication rank scan: $R=7$ Strassen scheme over $\{-1, 0, +1\}$ ($77/128$ exact hits, $\mathrm{NNZ}=36$, $18$ additions). |
| **Exp 4** | `data/exp4_3x3_rank23_discovery.json` | $3 \times 3$ matrix multiplication ($R=23$) via $\mathbb{Z}/3\mathbb{Z}$ trace-cyclic symmetry ($2 + 3 \times 7$): $6/256$ exact hits over $\{-1,0,+1\}$, $\mathrm{NNZ}=147$, $92$ additions, **$729/729$ exact over $\mathbb{Z}$**. |
| **Exp 4b** | `data/exp4b_rank22_wall_observation.json` | $3 \times 3$ $R=22$ barrier & border-rank growth signature ($\min\text{err} = 0.15046$, $0$ exact hits vs $R=23$ baseline $5.81 \times 10^{-4}$). |
| **Exp 5** | `data/exp5_rs_and_pi_lll_discovery.json` | $\mathrm{RS}(16,8)$ over $\mathbb{F}_{17}$ spectral zero-bin discovery ($100/100$ $t=4$ recovery) & exact LLL integer relations for $\pi$ (BBP & Machin, residuals $\sim 10^{-74}$). |
| **Exp 6** | `data/exp6_p_vs_np_3sat_wall.json` | Random vs Planted $3$-SAT ($N=50$) phase transition at $\alpha_c = 4.26$ and Jacobian spectral flattening ($\mathrm{eff\_dim} \approx 29.7$). |
| **Exp 7** | `data/exp7_bsd_euler_and_sha_trap.json` | Birch and Swinnerton-Dyer Euler product log-slope across $17$ elliptic curves ($p \le 2500$) and finite-scale $|\mathrm{Sha}| \in \{4, 9\}$ anomaly (`571a1`, `681b1`). |
| **Exp 8** | `data/exp8_poincare_ricci_and_homology_spheres.json` | $\mathrm{SU}(2)$ Berger Ricci flow isotropization ($32.0 \to 1.0074$), dumbbell neckpinch, and non-abelian representation detection on homology spheres $\Sigma(2,3,5)$, $\Sigma(2,3,7)$, $\Sigma(2,3,11)$. |
| **Exp 9** | `data/exp9_cerf_theory_rediscovery.json` | Cerf 1-parameter Morse theory across $80$ families: Euler preservation ($80/80$), index-adjacent birth-death ($169/169$), and $A_2$ cusp exponents $(0.50001, 1.50003)$. |

---

## Repository Structure

```text
lighthouse-basis-discovery/
├── README.md
├── LICENSE
├── scripts/
│   └── verify_mm3x3_rank23.py
├── data/
│   ├── CHECKSUMS.sha256
│   ├── mm3x3_rank23_verification_certificate.txt
│   ├── exp1_special_relativity_rediscovery.json
│   ├── exp2_gr_and_kepler_discovery.json
│   ├── exp3_strassen_7mult_discovery.json
│   ├── exp4_3x3_rank23_discovery.json
│   ├── exp4b_rank22_wall_observation.json
│   ├── exp5_rs_and_pi_lll_discovery.json
│   ├── exp6_p_vs_np_3sat_wall.json
│   ├── exp7_bsd_euler_and_sha_trap.json
│   ├── exp8_poincare_ricci_and_homology_spheres.json
│   ├── exp9_cerf_theory_rediscovery.json
│   └── figures/
│       └── exp1..exp9 *.png (10 figures)
├── experiments/
│   └── landscape_diagnostics/
│       ├── CHECKSUMS.sha256
│       ├── pilotC_mm3x3_barrier_R23_vs_R22.json
│       ├── pilotC_mm3x3_barrier_R23_vs_R22.png
│       └── run_pilotC_barrier_diagnostics.py
└── logs/
    └── lighthouse_20261204_log.jsonl
```

---

## Optimization Landscape Diagnostics (`experiments/landscape_diagnostics/`)

The directory `experiments/landscape_diagnostics/` contains empirical optimization trajectory diagnostics comparing $R = 23$ vs $R = 22$ across $256$ parallel unconstrained GPU trajectories (`pilotC_mm3x3_barrier_R23_vs_R22.json` / `.png`, reproduced by `run_pilotC_barrier_diagnostics.py`):

- Compares final **squared Frobenius loss** $\|T - \widehat{T}\|_F^2$ ($\min = 0.1396$ at $R = 23$ vs $0.4051$ at $R = 22$, a **$2.90\times$ increase in the smallest observed final loss**), ternary quantization entry mismatches ($\min = 4$ vs $5$), and multi-seed extreme-value scaling exponents ($\alpha \approx 0.236$ vs $0.251$).
- **Scope & Interpretation Caveat**: The verdict string `STRUCTURAL / QUANTIZATION BARRIER` in the diagnostic output is purely an **empirical threshold label**. It **does not constitute a proof of any tensor-rank lower bound, border-rank lower bound, or strictly positive optimal residual**. Notably, even at $R = 23$—where exact integer decompositions exist (cf. Exp 4 via $\mathbb{Z}/3\mathbb{Z}$ symmetry)—this unconstrained $256$-trajectory baseline yielded $0$ exact quantized hits (`exact_hits_0_mismatch = 0`).

---

## Independent Exact Verification of Matrix Multiplication Upper Bounds

To independently verify from pure integer arithmetic (`python -O` safe, zero `assert` statements) that the factor matrices $U, V, W \in \{-1, 0, +1\}^{9 \times 23}$ in `data/exp4_3x3_rank23_discovery.json` reconstruct all $9 \times 9 \times 9 = 729$ entries of $T_{\mathrm{MM}_3}$ over $\mathbb{Z}$ (constructive upper bound $\operatorname{rank}(T_{\mathrm{MM}_3}) \le 23$, not a lower-bound proof), alongside the $64/64$ integer check for `data/exp3_strassen_7mult_discovery.json` ($\operatorname{rank}(T_{\mathrm{MM}_2}) \le 7$) and `data/CHECKSUMS.sha256`:

```bash
python -O scripts/verify_mm3x3_rank23.py
```

This script outputs all $23$ bilinear multiplications and $9$ output combinations explicitly to `data/mm3x3_rank23_verification_certificate.txt` and exits with `FINAL VERDICT: ALL PASSED (729/729 3x3 R<=23 & 64/64 2x2 R<=7 EXACT OVER Z)`.
