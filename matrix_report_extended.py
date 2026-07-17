# -*- coding: utf-8 -*-
"""
# Copyright (c) 2026 David Mulnix
# Licensed under the MIT License. See LICENSE file in the project root for full license text.

"""

import os
import csv
import math
import numpy as np
from collections import Counter
from statistics import mean
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# ============================================================
# 1. Load ±1 matrix from text lines
# ============================================================

def load_pm1_matrix_from_lines(lines):
    rows = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        row = []
        for ch in line:
            if ch == '+':
                row.append(1)
            elif ch == '-':
                row.append(-1)
            else:
                raise ValueError(f"Unexpected character {ch!r} in line: {line}")
        rows.append(row)
    A = np.array(rows, dtype=np.int8)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"Matrix is not square: {A.shape}")
    return A

def generate_random_pm1_matrix(n):
    return np.random.choice([-1, 1], size=(n, n))

# ============================================================
# 2. Fluctuation Gram Δ(A)
# ============================================================

def gram_deviation(A):
    n = A.shape[0]
    G = A @ A.T
    return G - n * np.eye(n, dtype=np.int64)

# ============================================================
# 3. Invariants
# ============================================================

def eigenvalues_delta(Delta):
    return np.linalg.eigvalsh(Delta.astype(float))

def eigenvalue_spread(Delta):
    eigvals = eigenvalues_delta(Delta)
    return float(eigvals.max() - eigvals.min())

def quadratic_trace(Delta):
    eigvals = eigenvalues_delta(Delta)
    return float(np.sum(eigvals**2))

def fourth_moment_trace(Delta):
    eigvals = eigenvalues_delta(Delta)
    return float(np.sum(eigvals**4))

def tier_entropy(Delta):
    n = Delta.shape[0]
    off_diag = []
    for i in range(n):
        for j in range(n):
            if i != j:
                off_diag.append(int(Delta[i, j]))
    counts = Counter(off_diag)
    total = sum(counts.values())
    H = 0.0
    for c in counts.values():
        p = c / total
        H -= p * math.log(p)
    return H, counts

def normalized_determinant_and_loss(A):
    n = A.shape[0]
    detA = float(np.linalg.det(A))
    abs_det = abs(detA)
    bound = n ** (n / 2.0)
    Rdet = abs_det / bound
    L = float('inf') if Rdet <= 0 else -math.log(Rdet)
    return Rdet, L

def spectral_spread(Delta):
    eigvals = eigenvalues_delta(Delta)
    return float(eigvals.max() - eigvals.min())

def collapse_invariant(T2, spread, c_n):
    return T2 + c_n * spread

# ============================================================
# 4. Classification according to your framework
# ============================================================

def classify_matrix(E, T2, H, Rdet, n):
    if E == 0 and T2 == 0 and H == 0 and Rdet == 1:
        return "F0"
    floor_E = 3*n - 20
    floor_T2 = 5*(n**2)
    floor_H = 1.0
    deep = (E > floor_E) and (T2 > floor_T2) and (H > floor_H)
    return "C-phase (deep)" if deep else "C-phase (shallow)"

# ============================================================
# 5. Quantile grouping by U_n
# ============================================================

def assign_un_quantile_groups(results, num_bins=4):
    U_values = [r["U_n"] for r in results]
    sorted_U = sorted(U_values)
    n = len(sorted_U)
    if n == 0:
        return
    edges = []
    for k in range(1, num_bins):
        idx = int(k * n / num_bins)
        edges.append(sorted_U[idx])
    for r in results:
        u = r["U_n"]
        if u <= edges[0]:
            r["U_bin"] = "Bin1 (lowest U_n)"
        elif u <= edges[1]:
            r["U_bin"] = "Bin2"
        elif u <= edges[2]:
            r["U_bin"] = "Bin3"
        else:
            r["U_bin"] = "Bin4 (highest U_n)"

# ============================================================
# 6. Main processing (PatternBoost + random comparison)
# ============================================================

def process_all_matrices(
    input_file="hada.txt",
    lines_per_matrix=140,
    c_n=1.0,
    csv_output="matrix_invariants_extended.csv",
    report_output="matrix_report_extended.txt",
    num_random=41
):

    # Read PatternBoost matrices
    with open(input_file, "r") as f:
        lines = [line.rstrip("\n") for line in f]

    total_lines = len(lines)
    total_matrices = total_lines // lines_per_matrix

    print(f"Total lines: {total_lines}")
    print(f"Total PatternBoost matrices detected: {total_matrices}")

    pattern_results = []
    eigen_spectra_pattern = []
    tier_counts_pattern = []

    for m in range(total_matrices):
        start = m * lines_per_matrix
        end = start + lines_per_matrix
        matrix_lines = lines[start:end]

        A = load_pm1_matrix_from_lines(matrix_lines)
        n = A.shape[0]

        Delta = gram_deviation(A)
        eigvals = eigenvalues_delta(Delta)
        E = eigenvalue_spread(Delta)
        T2 = quadratic_trace(Delta)
        T4 = fourth_moment_trace(Delta)
        H, tier_counts = tier_entropy(Delta)
        Rdet, L = normalized_determinant_and_loss(A)
        spread = spectral_spread(Delta)
        U = collapse_invariant(T2, spread, c_n)
        classification = classify_matrix(E, T2, H, Rdet, n)

        pattern_results.append({
            "index": m,
            "n": n,
            "E": E,
            "T2": T2,
            "T4": T4,
            "H": H,
            "spread": spread,
            "Rdet": Rdet,
            "L": L,
            "U_n": U,
            "classification": classification
        })
        eigen_spectra_pattern.append(eigvals)
        tier_counts_pattern.append(tier_counts)

    assign_un_quantile_groups(pattern_results, num_bins=4)

    # Generate random comparison matrices of same size
    random_results = []
    eigen_spectra_random = []
    tier_counts_random = []

    if total_matrices > 0:
        n = pattern_results[0]["n"]
        for k in range(num_random):
            A_rand = generate_random_pm1_matrix(n)
            Delta_rand = gram_deviation(A_rand)
            eigvals_rand = eigenvalues_delta(Delta_rand)
            E_rand = eigenvalue_spread(Delta_rand)
            T2_rand = quadratic_trace(Delta_rand)
            T4_rand = fourth_moment_trace(Delta_rand)
            H_rand, tier_counts_rand_k = tier_entropy(Delta_rand)
            Rdet_rand, L_rand = normalized_determinant_and_loss(A_rand)
            spread_rand = spectral_spread(Delta_rand)
            U_rand = collapse_invariant(T2_rand, spread_rand, c_n)
            classification_rand = classify_matrix(E_rand, T2_rand, H_rand, Rdet_rand, n)

            random_results.append({
                "index": k,
                "n": n,
                "E": E_rand,
                "T2": T2_rand,
                "T4": T4_rand,
                "H": H_rand,
                "spread": spread_rand,
                "Rdet": Rdet_rand,
                "L": L_rand,
                "U_n": U_rand,
                "classification": classification_rand
            })
            eigen_spectra_random.append(eigvals_rand)
            tier_counts_random.append(tier_counts_rand_k)

    # ============================================================
    # Write CSV (PatternBoost only, extended invariants)
    # ============================================================

    with open(csv_output, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "index", "n", "E", "T2", "T4", "H", "spread",
            "Rdet", "L", "U_n", "classification", "U_bin"
        ])
        for r in pattern_results:
            writer.writerow([
                r["index"], r["n"], r["E"], r["T2"], r["T4"], r["H"],
                r["spread"], r["Rdet"], r["L"], r["U_n"],
                r["classification"], r.get("U_bin", "")
            ])

    # ============================================================
    # Build extended summary report
    # ============================================================

    num_F0 = sum(1 for r in pattern_results if r["classification"] == "F0")
    num_deep = sum(1 for r in pattern_results if r["classification"] == "C-phase (deep)")
    num_shallow = sum(1 for r in pattern_results if r["classification"] == "C-phase (shallow)")

    with open(report_output, "w") as rep:
        rep.write("=== EXTENDED MATRIX INVARIANT REPORT ===\n\n")
        rep.write(f"Total PatternBoost matrices: {total_matrices}\n")
        rep.write(f"Flat family F0: {num_F0}\n")
        rep.write(f"C-phase (deep): {num_deep}\n")
        rep.write(f"C-phase (shallow): {num_shallow}\n\n")

        rep.write("=== Invariant Ranges (PatternBoost) ===\n")
        rep.write(f"E: min={min(r['E'] for r in pattern_results):.3f}, "
                  f"max={max(r['E'] for r in pattern_results):.3f}\n")
        rep.write(f"T2: min={min(r['T2'] for r in pattern_results):.3f}, "
                  f"max={max(r['T2'] for r in pattern_results):.3f}\n")
        rep.write(f"T4: min={min(r['T4'] for r in pattern_results):.3f}, "
                  f"max={max(r['T4'] for r in pattern_results):.3f}\n")
        rep.write(f"H: min={min(r['H'] for r in pattern_results):.3f}, "
                  f"max={max(r['H'] for r in pattern_results):.3f}\n")
        rep.write(f"U_n: min={min(r['U_n'] for r in pattern_results):.3f}, "
                  f"max={max(r['U_n'] for r in pattern_results):.3f}\n\n")

        rep.write("=== U_n Quantile Groups (PatternBoost) ===\n")
        bins = {}
        for r in pattern_results:
            b = r.get("U_bin", "Unknown")
            bins.setdefault(b, []).append(r)
        for b, group in bins.items():
            rep.write(f"{b}: count={len(group)}, "
                      f"mean_E={mean(g['E'] for g in group):.3f}, "
                      f"mean_T2={mean(g['T2'] for g in group):.3f}, "
                      f"mean_T4={mean(g['T4'] for g in group):.3f}, "
                      f"mean_H={mean(g['H'] for g in group):.3f}\n")
        rep.write("\n")

        if random_results:
            rep.write("=== Random Matrix Comparison (same n) ===\n")
            rep.write(f"Random count: {len(random_results)}\n")
            rep.write(f"E (random): min={min(r['E'] for r in random_results):.3f}, "
                      f"max={max(r['E'] for r in random_results):.3f}\n")
            rep.write(f"T2 (random): min={min(r['T2'] for r in random_results):.3f}, "
                      f"max={max(r['T2'] for r in random_results):.3f}\n")
            rep.write(f"H (random): min={min(r['H'] for r in random_results):.3f}, "
                      f"max={max(r['H'] for r in random_results):.3f}\n")
            rep.write(f"U_n (random): min={min(r['U_n'] for r in random_results):.3f}, "
                      f"max={max(r['U_n'] for r in random_results):.3f}\n\n")

        rep.write("=== Notes (Framework Extensions) ===\n")
        rep.write("• T4(A) (fourth spectral moment) is computed to test its negligible role in Lemma 5.\n")
        rep.write("• Random matrices provide a baseline for invariant geometry comparison.\n")
        rep.write("• Eigenvalue spectra and PCA analysis reveal spectral collapse and compression.\n")
        rep.write("• Tier histograms visualize multi-tier correlation structure.\n")
        rep.write("• H vs U_n shows entropy behavior along the collapse direction.\n")

    print(f"\nCSV written to: {csv_output}")
    print(f"Report written to: {report_output}")

    # ============================================================
    # 7. PCA analysis of eigenvalue spectra (PatternBoost vs random)
    # ============================================================

    if eigen_spectra_pattern:
        eig_matrix_pattern = np.vstack(eigen_spectra_pattern)
        pca_pattern = PCA(n_components=2)
        pattern_pca = pca_pattern.fit_transform(eig_matrix_pattern)

        plt.figure(figsize=(6, 5))
        plt.scatter(pattern_pca[:, 0], pattern_pca[:, 1])
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.title("PCA of Δ(A) eigenvalue spectra (PatternBoost)")
        plt.tight_layout()
        plt.savefig("pca_spectra_pattern.png", dpi=200)

    if eigen_spectra_random:
        eig_matrix_random = np.vstack(eigen_spectra_random)
        pca_random = PCA(n_components=2)
        random_pca = pca_random.fit_transform(eig_matrix_random)

        plt.figure(figsize=(6, 5))
        plt.scatter(random_pca[:, 0], random_pca[:, 1])
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.title("PCA of Δ(A) eigenvalue spectra (Random)")
        plt.tight_layout()
        plt.savefig("pca_spectra_random.png", dpi=200)

    # ============================================================
    # 8. Tier distribution histograms (PatternBoost vs random)
    # ============================================================

    # Aggregate tier counts
    def aggregate_tier_counts(tier_counts_list):
        agg = Counter()
        for c in tier_counts_list:
            agg.update(c)
        return agg

    agg_pattern_tiers = aggregate_tier_counts(tier_counts_pattern)
    if tier_counts_random:
        agg_random_tiers = aggregate_tier_counts(tier_counts_random)
    else:
        agg_random_tiers = Counter()

    # PatternBoost tiers
    plt.figure(figsize=(6, 5))
    vals = sorted(agg_pattern_tiers.keys())
    counts = [agg_pattern_tiers[v] for v in vals]
    plt.bar(vals, counts)
    plt.xlabel("Δ(A) off-diagonal value")
    plt.ylabel("Count")
    plt.title("Tier distribution (PatternBoost)")
    plt.tight_layout()
    plt.savefig("tiers_pattern.png", dpi=200)

    # Random tiers
    if agg_random_tiers:
        plt.figure(figsize=(6, 5))
        vals_r = sorted(agg_random_tiers.keys())
        counts_r = [agg_random_tiers[v] for v in vals_r]
        plt.bar(vals_r, counts_r)
        plt.xlabel("Δ(A) off-diagonal value")
        plt.ylabel("Count")
        plt.title("Tier distribution (Random)")
        plt.tight_layout()
        plt.savefig("tiers_random.png", dpi=200)

    # ============================================================
    # 9. H vs U_n (PatternBoost)
    # ============================================================

    H_vals = [r["H"] for r in pattern_results]
    U_vals = [r["U_n"] for r in pattern_results]

    plt.figure(figsize=(6, 5))
    plt.scatter(U_vals, H_vals)
    plt.xlabel("U_n(A) (collapse invariant)")
    plt.ylabel("H(A) (tier entropy)")
    plt.title("H vs U_n (PatternBoost) – entropy along collapse direction")
    plt.tight_layout()
    plt.savefig("plot_H_vs_Un_pattern.png", dpi=200)

    # ============================================================
    # 10. Eigenvalue spectra overlay
    # ============================================================

    if eigen_spectra_pattern:
        plt.figure(figsize=(6, 5))
        for eigvals in eigen_spectra_pattern:
            plt.plot(sorted(eigvals), alpha=0.3, color="blue")
        plt.xlabel("Eigenvalue index (sorted)")
        plt.ylabel("Eigenvalue")
        plt.title("Eigenvalue spectra overlay (PatternBoost)")
        plt.tight_layout()
        plt.savefig("spectra_pattern_overlay.png", dpi=200)

    if eigen_spectra_random:
        plt.figure(figsize=(6, 5))
        for eigvals in eigen_spectra_random:
            plt.plot(sorted(eigvals), alpha=0.3, color="red")
        plt.xlabel("Eigenvalue index (sorted)")
        plt.ylabel("Eigenvalue")
        plt.title("Eigenvalue spectra overlay (Random)")
        plt.tight_layout()
        plt.savefig("spectra_random_overlay.png", dpi=200)

    print("Extended plots saved (PCA, tiers, H vs U_n, spectra overlays).")


# ============================================================
# Run full extended pipeline
# ============================================================

if __name__ == "__main__":
    process_all_matrices(
        input_file="hada.txt",
        lines_per_matrix=140,
        c_n=1.0,
        csv_output="matrix_invariants_extended.csv",
        report_output="matrix_report_extended.txt",
        num_random=41
    )
