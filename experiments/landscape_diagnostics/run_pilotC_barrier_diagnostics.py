#!/usr/bin/env python3
"""Standalone optimization landscape diagnostic (Pilot C): 3x3 Rank-23 vs Rank-22 trajectories.

Scope Note:
  This empirical script evaluates 256 parallel gradient trajectories on the 3x3 matrix
  multiplication tensor T_{MM_3} (shape 9 x 9 x 9) at rank R = 23 and rank R = 22,
  measuring continuous squared Frobenius loss (||T - T_hat||_F^2), ternary {-1, 0, +1}
  quantization mismatches, and multi-seed extreme-value decay exponents.
  The label `STRUCTURAL / QUANTIZATION BARRIER` is purely an empirical threshold
  classification; it does NOT constitute a proof of any tensor-rank lower bound,
  border-rank lower bound, or strictly positive optimal residual (indeed, even at R = 23,
  where exact integer decompositions exist, this unconstrained 256-seed setup yields
  0 exact quantized solutions).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "pilotC_mm3x3_barrier_R23_vs_R22.json"
OUT_PNG = OUT_DIR / "pilotC_mm3x3_barrier_R23_vs_R22.png"


class LandscapeDiagnosticError(RuntimeError):
    """Raised when an internal tensor shape or parameter invariant fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise LandscapeDiagnosticError(message)


def build_mm3_tensor(device: torch.device) -> torch.Tensor:
    tensor = torch.zeros((9, 9, 9), dtype=torch.float32, device=device)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                tensor[3 * i + k, 3 * k + j, 3 * i + j] = 1.0
    require(int(tensor.sum().item()) == 27, "Expected 27 ones in T_{MM_3}")
    return tensor


def run_parallel_rank_scan(
    target_tensor: torch.Tensor,
    rank: int,
    n_seeds: int = 256,
    steps: int = 1200,
    lr: float = 0.04,
) -> dict:
    require(rank >= 1 and n_seeds >= 16 and steps >= 10, "Invalid scan parameters")
    device = target_tensor.device
    torch.manual_seed(20261205 + rank)

    U = (torch.randn((n_seeds, 9, rank), device=device) * 0.4).requires_grad_(True)
    V = (torch.randn((n_seeds, 9, rank), device=device) * 0.4).requires_grad_(True)
    W = (torch.randn((n_seeds, 9, rank), device=device) * 0.4).requires_grad_(True)

    opt = torch.optim.Adam([U, V, W], lr=lr)
    t_start = time.time()

    best_cont_hist: list[float] = []
    p1_end = int(steps * 0.6)

    for step in range(steps):
        opt.zero_grad()
        t_hat = torch.einsum("nar,nbr,ncr->nabc", U, V, W)
        diff = t_hat - target_tensor.unsqueeze(0)
        cont_loss_per_seed = (diff * diff).sum(dim=(1, 2, 3))

        if step < p1_end:
            total_loss = cont_loss_per_seed.sum()
        else:
            prog = (step - p1_end) / max(1, steps - p1_end)
            lam = 0.15 * prog
            q_pen = (
                (U * U * (U * U - 1.0) ** 2).sum(dim=(1, 2))
                + (V * V * (V * V - 1.0) ** 2).sum(dim=(1, 2))
                + (W * W * (W * W - 1.0) ** 2).sum(dim=(1, 2))
            )
            total_loss = (cont_loss_per_seed + lam * q_pen).sum()

        total_loss.backward()
        opt.step()

        if step % 20 == 0 or step == steps - 1:
            best_cont_hist.append(float(cont_loss_per_seed.min().item()))

    with torch.no_grad():
        t_hat = torch.einsum("nar,nbr,ncr->nabc", U, V, W)
        cont_losses = ((t_hat - target_tensor.unsqueeze(0)) ** 2).sum(dim=(1, 2, 3)).cpu().numpy()

        Uq = torch.clamp(torch.round(U), -1, 1)
        Vq = torch.clamp(torch.round(V), -1, 1)
        Wq = torch.clamp(torch.round(W), -1, 1)
        tq = torch.einsum("nar,nbr,ncr->nabc", Uq, Vq, Wq)
        mismatches = (tq != target_tensor.unsqueeze(0)).sum(dim=(1, 2, 3)).cpu().numpy()

    rng = np.random.default_rng(42)
    perm_curves = [
        np.minimum.accumulate(cont_losses[rng.permutation(n_seeds)])
        for _ in range(50)
    ]
    mean_min_curve = np.mean(perm_curves, axis=0)

    ks = np.arange(16, n_seeds + 1, dtype=np.float64)
    ys = np.log(np.maximum(mean_min_curve[15:], 1e-12))
    slope, _ = np.polyfit(np.log(ks), ys, 1)
    alpha = float(-slope)

    elapsed = time.time() - t_start
    return {
        "rank": rank,
        "n_seeds": n_seeds,
        "steps": steps,
        "elapsed_s": round(elapsed, 2),
        "cont_loss_min": float(np.min(cont_losses)),
        "cont_loss_p05": float(np.percentile(cont_losses, 5)),
        "cont_loss_median": float(np.median(cont_losses)),
        "quant_mismatch_min": int(np.min(mismatches)),
        "quant_mismatch_median": float(np.median(mismatches)),
        "exact_hits_0_mismatch": int(np.sum(mismatches == 0)),
        "scaling_exponent_alpha": round(alpha, 4),
        "cont_losses": cont_losses,
        "mismatches": mismatches,
        "mean_min_curve": mean_min_curve,
        "best_cont_hist": best_cont_hist,
    }


def diagnose_barrier(r_ref: dict, r_target: dict) -> str:
    ratio_cont = r_target["cont_loss_min"] / max(r_ref["cont_loss_min"], 1e-9)
    gap_quant = r_target["quant_mismatch_min"] - r_ref["quant_mismatch_min"]
    if r_target["exact_hits_0_mismatch"] > 0:
        return "SOLVED (Exact integer hit found)"
    if r_target["cont_loss_min"] < 0.05 and r_target["quant_mismatch_min"] > 5:
        return "QUANTIZATION WALL (Continuous valley exists, discrete {-1,0,1} snapping fails)"
    if r_target["scaling_exponent_alpha"] > 0.35 and r_target["quant_mismatch_min"] <= 5:
        return "SOLVABLE VALLEY (Fast extreme-value decay; additional seeds recommended)"
    return f"STRUCTURAL / QUANTIZATION BARRIER (cont_ratio={ratio_cont:.2f}x, quant_gap=+{gap_quant})"


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Pilot C] Device: {device}")
    t0 = time.time()

    target_tensor = build_mm3_tensor(device)
    res23 = run_parallel_rank_scan(target_tensor, rank=23, n_seeds=256, steps=1200)
    res22 = run_parallel_rank_scan(target_tensor, rank=22, n_seeds=256, steps=1200)
    verdict = diagnose_barrier(res23, res22)

    print("=" * 80)
    print("OPTIMIZATION LANDSCAPE DIAGNOSTIC (PILOT C): R = 23 VS. R = 22")
    print("=" * 80)
    for r in (res23, res22):
        print(f"[Rank {r['rank']:2d}] ({r['n_seeds']} seeds, {r['elapsed_s']}s)")
        print(f"  Squared Frobenius Loss : min={r['cont_loss_min']:.5f} | p05={r['cont_loss_p05']:.5f} | med={r['cont_loss_median']:.5f}")
        print(f"  Quantized Mismatches   : min={r['quant_mismatch_min']:3d}/729 | med={r['quant_mismatch_median']:.1f}/729 | exact(0)={r['exact_hits_0_mismatch']}")
        print(f"  Extreme Decay Rate a   : {r['scaling_exponent_alpha']:.4f}")
    print(f"EMPIRICAL THRESHOLD LABEL (R=22): {verdict}")

    json_report = {
        "pilot": "C_barrier_vs_valley_detector",
        "verdict_R22": verdict,
        "R23": {k: v for k, v in res23.items() if not isinstance(v, (np.ndarray, list))},
        "R22": {k: v for k, v in res22.items() if not isinstance(v, (np.ndarray, list))},
    }
    OUT_JSON.write_text(json.dumps(json_report, indent=2) + "\n", encoding="utf-8", newline="\n")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    ax = axes[0]
    ax.hist(res23["cont_losses"], bins=30, alpha=0.55, label="R=23 (Ref)", color="#1f77b4")
    ax.hist(res22["cont_losses"], bins=30, alpha=0.55, label="R=22 (Target)", color="#d62728")
    ax.set_title("Squared Frobenius Loss Distribution")
    ax.set_xlabel(r"Final Squared Frobenius Loss $\|T - \widehat{T}\|_F^2$")
    ax.set_ylabel("Seed Count")
    ax.legend()
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.hist(res23["mismatches"], bins=25, alpha=0.55, label=f"R=23 (min={res23['quant_mismatch_min']})", color="#1f77b4")
    ax.hist(res22["mismatches"], bins=25, alpha=0.55, label=f"R=22 (min={res22['quant_mismatch_min']})", color="#d62728")
    ax.set_title("Discrete {-1,0,1} Quantization Mismatches (/729)")
    ax.set_xlabel("Mismatched Entries")
    ax.set_ylabel("Seed Count")
    ax.legend()
    ax.grid(alpha=0.25)

    ax = axes[2]
    ks_all = np.arange(1, res23["n_seeds"] + 1)
    ax.loglog(ks_all, res23["mean_min_curve"], lw=2, label=f"R=23 (alpha={res23['scaling_exponent_alpha']:.2f})", color="#1f77b4")
    ax.loglog(ks_all, res22["mean_min_curve"], lw=2, label=f"R=22 (alpha={res22['scaling_exponent_alpha']:.2f})", color="#d62728")
    ax.set_title("Extreme-Value Scaling: E[min loss] vs Seeds N")
    ax.set_xlabel("Number of Parallel Seeds N")
    ax.set_ylabel("Expected Best Squared Frobenius Loss")
    ax.legend()
    ax.grid(alpha=0.25, which="both")

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"[Saved] {OUT_JSON}\n[Saved] {OUT_PNG}\n[Elapsed] {time.time() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
