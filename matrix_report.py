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

def eigenvalue_spread(Delta):
    eigvals = np.linalg.eigvalsh(Delta.astype(float))
    return float(eigvals.max() - eigvals.min())

def quadratic_trace(Delta):
    eigvals = np.linalg.eigvalsh(Delta.astype(float))
    return float(np.sum(eigvals**2))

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
    return H

def normalized_determinant_and_loss(A):
    n = A.shape[0]
    detA = float(np.linalg.det(A))
    abs_det = abs(detA)
    bound = n ** (n / 2.0)
    Rdet = abs_det / bound
    L = float('inf') if Rdet <= 0 else -math.log(Rdet)
    return Rdet, L

def spectral_spread(Delta):
    eigvals = np.linalg.eigvalsh(Delta.astype(float))
    return float(eigvals.max() - eigvals.min())

def collapse_invariant(T2, spread, c_n):
    return T2 + c_n * spread

# ============================================================
# 4. Classification according to your framework
# ============================================================

def classify_matrix(E, T2, H, Rdet, n):
    # Flat family F0
    if E == 0 and T2 == 0 and H == 0 and Rdet == 1:
        return "F0"

    floor_E = 3*n - 20
    floor_T2 = 5*(n**2)
    floor_H = 1.0

    deep = (E > floor_E) and (T2 > floor_T2) and (H > floor_H)

    if deep:
        return "C-phase (deep)"
    else:
        return "C-phase (shallow)"

# ============================================================
# 5. Quantile grouping by U_n
# ============================================================

def assign_un_quantile_groups(results, num_bins=4):
    """
    Assign each matrix to a U_n quantile bin (e.g., quartiles).
    """
    U_values = [r["U_n"] for r in results]
    sorted_U = sorted(U_values)
    n = len(sorted_U)
    if n == 0:
        return

    # Compute bin edges
    edges = []
    for k in range(1, num_bins):
        idx = int(k * n / num_bins)
        edges.append(sorted_U[idx])
    # edges: [q1, q2, q3] for num_bins=4

    for r in results:
        u = r["U_n"]
        if u <= edges[0]:
            r["U_bin"] = "Bin1 (lowest U_n)"
        elif u <= edges[1]:
            r["U_bin"] = "Bin2"
        elif u <= edges[2]:
            r["U_bin"] = "Bin3"
        else:
            r["U_bin"] = "Bin4 (highest U_n)"  # f-string is fine; no placeholder needed
    

# ============================================================
# 6. Main processing
# ============================================================

def process_all_matrices(
    input_file="hada.txt",
    lines_per_matrix=140,
    c_n=1.0,
    csv_output="matrix_invariants_rich.csv",
    report_output="matrix_report_rich.txt"
):

    # Read entire file
    with open(input_file, "r") as f:
        lines = [line.rstrip("\n") for line in f]

    total_lines = len(lines)
    total_matrices = total_lines // lines_per_matrix

    print(f"Total lines: {total_lines}")
    print(f"Total matrices detected: {total_matrices}")

    results = []

    for m in range(total_matrices):
        start = m * lines_per_matrix
        end = start + lines_per_matrix
        matrix_lines = lines[start:end]

        A = load_pm1_matrix_from_lines(matrix_lines)
        n = A.shape[0]

        Delta = gram_deviation(A)
        E = eigenvalue_spread(Delta)
        T2 = quadratic_trace(Delta)
        H = tier_entropy(Delta)
        Rdet, L = normalized_determinant_and_loss(A)
        spread = spectral_spread(Delta)
        U = collapse_invariant(T2, spread, c_n)

        classification = classify_matrix(E, T2, H, Rdet, n)

        results.append({
            "index": m,
            "n": n,
            "E": E,
            "T2": T2,
            "H": H,
            "spread": spread,
            "Rdet": Rdet,
            "L": L,
            "U_n": U,
            "classification": classification
        })

    # Assign U_n quantile bins
    assign_un_quantile_groups(results, num_bins=4)

    # ============================================================
    # Write CSV
    # ============================================================

    with open(csv_output, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "index", "n", "E", "T2", "H", "spread",
            "Rdet", "L", "U_n", "classification", "U_bin"
        ])
        for r in results:
            writer.writerow([
                r["index"], r["n"], r["E"], r["T2"], r["H"],
                r["spread"], r["Rdet"], r["L"], r["U_n"],
                r["classification"], r.get("U_bin", "")
            ])

    # ============================================================
    # Build richer summary report
    # ============================================================

    num_F0 = sum(1 for r in results if r["classification"] == "F0")
    num_deep = sum(1 for r in results if r["classification"] == "C-phase (deep)")
    num_shallow = sum(1 for r in results if r["classification"] == "C-phase (shallow)")

    with open(report_output, "w") as rep:
        rep.write("=== MATRIX INVARIANT REPORT (RICH) ===\n\n")
        rep.write(f"Total matrices: {total_matrices}\n")
        rep.write(f"Flat family F0: {num_F0}\n")
        rep.write(f"C-phase (deep): {num_deep}\n")
        rep.write(f"C-phase (shallow): {num_shallow}\n\n")

        rep.write("=== Invariant Ranges ===\n")
        rep.write(f"E: min={min(r['E'] for r in results):.3f}, "
                  f"max={max(r['E'] for r in results):.3f}\n")
        rep.write(f"T2: min={min(r['T2'] for r in results):.3f}, "
                  f"max={max(r['T2'] for r in results):.3f}\n")
        rep.write(f"H: min={min(r['H'] for r in results):.3f}, "
                  f"max={max(r['H'] for r in results):.3f}\n")
        rep.write(f"U_n: min={min(r['U_n'] for r in results):.3f}, "
                  f"max={max(r['U_n'] for r in results):.3f}\n\n")

        rep.write("=== U_n Quantile Groups ===\n")
        bins = {}
        for r in results:
            b = r.get("U_bin", "Unknown")
            bins.setdefault(b, []).append(r)
        for b, group in bins.items():
            rep.write(f"{b}: count={len(group)}, "
                      f"mean_E={mean(g['E'] for g in group):.3f}, "
                      f"mean_T2={mean(g['T2'] for g in group):.3f}, "
                      f"mean_H={mean(g['H'] for g in group):.3f}, "
                      f"mean_L={mean(g['L'] for g in group):.3f}\n")
        rep.write("\n")

        rep.write("=== Scientific Interpretation Suggestions ===\n")
        rep.write("• Plot T2 vs E to visualize correlation energy vs spectral spread.\n")
        rep.write("• Plot U_n vs L to test the one-dimensional collapse law.\n")
        rep.write("• Color points by classification (F0 vs deep/shallow C-phase).\n")
        rep.write("• Examine H across U_n bins to see how multi-tier structure stabilizes.\n\n")

        rep.write("=== Notes (Framework) ===\n")
        rep.write("• Deep C-phase matrices exceed analytic floors (Lemma 2).\n")
        rep.write("• Shallow C-phase matrices violate at least one analytic floor.\n")
        rep.write("• F0 matrices have all invariants = 0 and Rdet = 1 (Lemma 1).\n")
        rep.write("• U_n(A) = T2(A) + c_n Spread(A) tracks the collapse direction (Lemma 5).\n")
        rep.write("• Global structure theorem: flat family is extremal; C-phase collapses along U_n.\n")

    print(f"\nCSV written to: {csv_output}")
    print(f"Report written to: {report_output}")

    # ============================================================
    # 7. Plotting (for scientific visualization)
    # ============================================================

    E_vals = [r["E"] for r in results]
    T2_vals = [r["T2"] for r in results]
    L_vals = [r["L"] for r in results]
    U_vals = [r["U_n"] for r in results]

    # Filter out infinite L for plotting
    finite_indices = [i for i, L in enumerate(L_vals) if math.isfinite(L)]

    if finite_indices:
        E_f = [E_vals[i] for i in finite_indices]
        T2_f = [T2_vals[i] for i in finite_indices]
        L_f = [L_vals[i] for i in finite_indices]
        U_f = [U_vals[i] for i in finite_indices]

        # Scatter: T2 vs E colored by L
        plt.figure(figsize=(6, 5))
        plt.scatter(E_f, T2_f, c=L_f, cmap="viridis")
        plt.colorbar(label="L(A) (determinant loss)")
        plt.xlabel("E(A) (Eigenvalue spread)")
        plt.ylabel("T2(A) (Quadratic trace)")
        plt.title("T2 vs E colored by determinant loss L(A)")
        plt.tight_layout()
        plt.savefig("plot_T2_vs_E.png", dpi=200)

        # Scatter: U_n vs L
        plt.figure(figsize=(6, 5))
        plt.scatter(U_f, L_f)
        plt.xlabel("U_n(A) (collapse invariant)")
        plt.ylabel("L(A) (determinant loss)")
        plt.title("U_n vs L(A) – testing one-dimensional collapse")
        plt.tight_layout()
        plt.savefig("plot_Un_vs_L.png", dpi=200)

        print("Plots saved: plot_T2_vs_E.png, plot_Un_vs_L.png")
    else:
        # All L are infinite – use alternative plots
        plt.figure(figsize=(6, 5))
        plt.scatter(E_vals, T2_vals)
        plt.xlabel("E(A) (Eigenvalue spread)")
        plt.ylabel("T2(A) (Quadratic trace)")
        plt.title("T2 vs E (all matrices deep C-phase, L=∞)")
        plt.tight_layout()
        plt.savefig("plot_T2_vs_E_alt.png", dpi=200)

        plt.figure(figsize=(6, 5))
        plt.scatter(U_vals, T2_vals)
        plt.xlabel("U_n(A) (collapse invariant)")
        plt.ylabel("T2(A) (Quadratic trace)")
        plt.title("U_n vs T2(A) – collapse direction vs energy")
        plt.tight_layout()
        plt.savefig("plot_Un_vs_T2_alt.png", dpi=200)

        print("Plots saved: plot_T2_vs_E_alt.png, plot_Un_vs_T2_alt.png")



# ============================================================
# Run full pipeline
# ============================================================

if __name__ == "__main__":
    process_all_matrices(
        input_file="hada.txt",
        lines_per_matrix=140,
        c_n=1.0,
        csv_output="matrix_invariants_rich.csv",
        report_output="matrix_report_rich.txt"
    )
