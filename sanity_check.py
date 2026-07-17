# -*- coding: utf-8 -*-
"""
# Copyright (c) 2026 David Mulnix
# Licensed under the MIT License. See LICENSE file in the project root for full license text.

"""

import numpy as np
from collections import Counter
import math
import random

# ============================================================
#  Core invariant functions (same as your framework)
# ============================================================

def load_pm1_matrix(path):
    rows = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = [1 if ch == '+' else -1 for ch in line]
            rows.append(row)
    A = np.array(rows, dtype=np.int8)
    return A

def gram_deviation(A):
    n = A.shape[0]
    return A @ A.T - n * np.eye(n, dtype=np.int64)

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
                off_diag.append(int(Delta[i,j]))
    counts = Counter(off_diag)
    total = sum(counts.values())
    H = 0.0
    for val, c in counts.items():
        p = c / total
        H -= p * math.log(p)
    return H

def normalized_determinant_and_loss(A):
    n = A.shape[0]
    detA = float(np.linalg.det(A))
    bound = n ** (n/2.0)
    Rdet = abs(detA) / bound
    L = float('inf') if Rdet == 0 else -math.log(Rdet)
    return Rdet, L

def collapse_invariant(T2, spread, c_n=1.0):
    return T2 + c_n * spread

# ============================================================
#  Utility: print invariants cleanly
# ============================================================

def analyze_matrix(A, label):
    print("\n============================================================")
    print(f"=== {label} ===")
    print("============================================================")

    n = A.shape[0]
    print(f"Matrix size: {n}x{n}")

    Delta = gram_deviation(A)
    E = eigenvalue_spread(Delta)
    T2 = quadratic_trace(Delta)
    H = tier_entropy(Delta)
    Rdet, L = normalized_determinant_and_loss(A)
    spread = eigenvalue_spread(Delta)
    U = collapse_invariant(T2, spread)

    print(f"E(A):        {E}")
    print(f"T2(A):       {T2}")
    print(f"H(A):        {H}")
    print(f"Rdet(A):     {Rdet}")
    print(f"L(A):        {L}")
    print(f"Spread(A):   {spread}")
    print(f"U_n(A):      {U}")

# ============================================================
#  Sanity Tests
# ============================================================

def flip_random_signs(A, num_flips=20):
    B = A.copy()
    n = A.shape[0]
    for _ in range(num_flips):
        i = random.randint(0, n-1)
        j = random.randint(0, n-1)
        B[i,j] *= -1
    return B

def hadamard_4x4():
    return np.array([
        [1,  1,  1,  1],
        [1, -1,  1, -1],
        [1,  1, -1, -1],
        [1, -1, -1,  1]
    ], dtype=np.int8)

def break_hadamard(H):
    B = H.copy()
    B[0,0] *= -1
    return B

def random_matrix(n):
    return np.random.choice([-1,1], size=(n,n)).astype(np.int8)

# ============================================================
#  Main sanity suite
# ============================================================

if __name__ == "__main__":

    # 1. Load original matrix
    A = load_pm1_matrix("m1.txt")
    analyze_matrix(A, "Original PatternBoost Matrix (m1.txt)")

    # 2. Flip signs
    A_flipped = flip_random_signs(A, num_flips=20)
    analyze_matrix(A_flipped, "Randomly Perturbed Version of m1.txt")

    # 3. Known Hadamard 4x4
    H4 = hadamard_4x4()
    analyze_matrix(H4, "Known 4x4 Hadamard Matrix")

    # 4. Broken Hadamard
    H4_broken = break_hadamard(H4)
    analyze_matrix(H4_broken, "Broken 4x4 Hadamard (one sign flipped)")

    # 5. Random 140x140 matrices
    R1 = random_matrix(140)
    analyze_matrix(R1, "Random 140x140 Matrix #1")

    R2 = random_matrix(140)
    analyze_matrix(R2, "Random 140x140 Matrix #2")
