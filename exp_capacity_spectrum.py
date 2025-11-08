# exp_capacity_spectrum.py
# Empirical verification for capacity–spectrum (lower) and merging/Ritz (upper) bounds
# - Scale toggle (normalized vs unnormalized) with a single flag
# - Capacity bound constant fixed (k-t)/k^2 for unnormalized, (k-t)/k for normalized
# - Merging bound is an UPPER bound via block-constant Rayleigh–Ritz: s*(1/n1 + 1/n2)
# - RNG usage cleaned (no repeated default_rng construction inside loops)
# - Balanced two-block generator default, with proper --balanced/--no-balanced flags
# - Internal-mode exclusion via R^2 threshold
# - Robust outdir handling

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
import matplotlib.pyplot as plt


# ---------- utils: path ----------
def resolve_outdir(outdir_arg: str | None = None,
                   default: str = "exp_out",
                   relative_to_script: bool = True,
                   script_file: str | None = None) -> Path:
    base = outdir_arg or default
    p = Path(base)
    if not p.is_absolute():
        p = (Path(script_file).parent if (relative_to_script and script_file) else Path.cwd()) / p
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------- generators ----------
def two_block_almost_regular(n, k, s, balance=0.5, rng=None):
    """
    Baseline two-block generator (previous version).
    Returns: G, C1, C2, cross_edges(list)
    """
    rng = np.random.default_rng(rng)
    n1 = int(round(n * balance))
    n2 = n - n1
    C1 = list(range(n1))
    C2 = list(range(n1, n))

    G = nx.Graph()
    G.add_nodes_from(range(n))

    # internal degree heuristic
    k_int = max(2, min(k, k - max(1, (2 * s) // max(1, min(n1, n2)))))
    k_int = min(k_int, (n1 - 1) // 2, (n2 - 1) // 2)

    def random_block(block_nodes, d, rng):
        m = len(block_nodes)
        if 0 <= d < m:
            try:
                seed_val = int(rng.integers(0, 2**32 - 1))
                H = nx.random_regular_graph(d, m, seed=seed_val)
                H = nx.relabel_nodes(H, {i: block_nodes[i] for i in range(m)})
                return H
            except Exception:
                pass
        # fallback: G(n,p) + light scrub
        p = d / max(1, m - 1)
        seed_val = int(rng.integers(0, 2**32 - 1))
        H = nx.gnp_random_graph(m, p, seed=seed_val)
        H = nx.relabel_nodes(H, {i: block_nodes[i] for i in range(m)})
        want = d
        iters = 0
        while iters < 3 * m:
            degs = dict(H.degree(block_nodes))
            lows = [u for u, deg in degs.items() if deg < want]
            if len(lows) < 2:
                break
            u = int(rng.choice(lows))
            cand = [x for x in lows if x != u and not H.has_edge(u, x)]
            if cand:
                v = int(rng.choice(cand))
                H.add_edge(u, v)
            iters += 1
        return H

    H1 = random_block(C1, k_int, rng)
    H2 = random_block(C2, k_int, rng)
    G.update(H1); G.update(H2)

    # add exactly s cross edges
    cross_edges = set()
    tries = 0
    while len(cross_edges) < s and tries < 20 * s:
        u = int(rng.choice(C1)); v = int(rng.choice(C2))
        if not G.has_edge(u, v):
            G.add_edge(u, v)
            cross_edges.add(tuple(sorted((u, v))))
        tries += 1

    return G, C1, C2, list(cross_edges)


def _pairwise_add_edges_balanced(G, A, B, s, rng, max_per_vertex=None):
    """
    Add exactly s cross edges while balancing per-vertex usage to avoid crowding.
    """
    nA, nB = len(A), len(B)
    if max_per_vertex is None:
        max_per_vertex = int(np.ceil(s / max(1, min(nA, nB))))

    def quotas(n, s):
        base = s // n
        rem = s % n
        q = np.full(n, base, dtype=int)
        if rem > 0:
            idx = rng.choice(n, size=rem, replace=False)
            q[idx] += 1
        return q

    qA = quotas(nA, s)
    qB = quotas(nB, s)
    qA[qA > max_per_vertex] = max_per_vertex
    qB[qB > max_per_vertex] = max_per_vertex

    AA = np.repeat(np.array(A, dtype=int), qA)
    BB = np.repeat(np.array(B, dtype=int), qB)
    m = min(len(AA), len(BB), s)
    AA = rng.permutation(AA)[:m]
    BB = rng.permutation(BB)[:m]

    added = 0
    tries = 0
    while added < s and tries < 20 * s:
        u = int(AA[added % m])
        v = int(BB[added % m])
        if u != v and not G.has_edge(u, v):
            G.add_edge(u, v)
            added += 1
        if tries % 7 == 0:
            BB = rng.permutation(BB)
        tries += 1
    return added


def two_block_balanced(n, k, s, balance=0.5, rng=None):
    """
    Outlier-suppressed generator:
      - exact d-regular interiors with degree d = k - r (r≈ ceil(s / min block size))
      - balanced placement of exactly s cross edges
      - light within-block top-up towards degree k (almost-regular)
    Returns: G, C1, C2, cross_edges(list)
    """
    rng = np.random.default_rng(rng)
    n1 = int(round(n * balance))
    n2 = n - n1
    C1 = list(range(n1))
    C2 = list(range(n1, n))

    r = int(np.ceil(s / max(1, min(n1, n2))))
    d_int = max(2, k - r)

    def exact_regular_block(block_nodes, d, rng):
        m = len(block_nodes)
        if d >= m:
            d = m - 1 - (m % 2)
        seed_val = int(rng.integers(0, 2**32 - 1))
        H = nx.random_regular_graph(d, m, seed=seed_val)
        return nx.relabel_nodes(H, {i: block_nodes[i] for i in range(m)})

    G = nx.Graph()
    G.add_nodes_from(range(n))
    H1 = exact_regular_block(C1, d_int, rng)
    H2 = exact_regular_block(C2, d_int, rng)
    G.update(H1); G.update(H2)

    _ = _pairwise_add_edges_balanced(G, C1, C2, s, rng=rng, max_per_vertex=r)

    # optional top-up inside blocks toward degree k (keeps balance)
    def top_up(block_nodes, rng):
        deg = dict(G.degree(block_nodes))
        need = [u for u in block_nodes if deg[u] < k]
        tries = 0
        while len(need) >= 2 and tries < 10 * len(block_nodes):
            u = int(rng.choice(need))
            cand = [x for x in need if x != u and not G.has_edge(u, x)]
            if not cand:
                tries += 1
                continue
            v = int(rng.choice(cand))
            G.add_edge(u, v)
            deg[u] += 1; deg[v] += 1
            need = [w for w in need if deg[w] < k]
            tries += 1

    top_up(C1, rng); top_up(C2, rng)

    cross = [(u, v) for u, v in G.edges()
             if (u in C1 and v in C2) or (u in C2 and v in C1)]
    return G, C1, C2, cross


# ---------- linear algebra ----------
def _ensure_csr_float(L):
    if not isinstance(L, csr_matrix):
        L = csr_matrix(L)
    return L.astype(float)


def laplacian_lambda2(G, normalized=False):
    if normalized:
        L = nx.normalized_laplacian_matrix(G)
    else:
        L = nx.laplacian_matrix(G)
    L = _ensure_csr_float(L)
    try:
        w, _ = eigsh(L, k=2, which="SM", tol=1e-6)
        w = np.sort(np.real(w))
        return float(w[1])
    except Exception:
        W = np.linalg.eigvalsh(L.toarray())
        return float(np.sort(np.real(W))[1])


def fiedler_vector(G, normalized=False):
    if normalized:
        L = nx.normalized_laplacian_matrix(G)
    else:
        L = nx.laplacian_matrix(G)
    L = _ensure_csr_float(L)
    try:
        w, V = eigsh(L, k=2, which="SM", tol=1e-6)
        idx = np.argsort(np.real(w))
        return np.array(V[:, idx[1]]).ravel()
    except Exception:
        W, V = np.linalg.eigh(L.toarray())
        idx = np.argsort(np.real(W))
        return np.array(V[:, idx[1]]).ravel()


def block_constancy_R2(v, blocks):
    n = v.size
    U = np.zeros((n, len(blocks)), dtype=float)
    for j, Bj in enumerate(blocks):
        U[np.array(Bj, dtype=int), j] = 1.0
    UtU = U.T @ U
    Utv = U.T @ v
    mu = np.linalg.solve(UtU, Utv)
    proj = U @ mu
    return float((np.linalg.norm(proj) ** 2) / (np.linalg.norm(v) ** 2 + 1e-12))


# ---------- bounds ----------
def capacity_bound_rhs(k, t, s, n, normalized=False):
    """
    Capacity–spectrum lower bound on chosen scale.
    normalized=False (unnormalized L):  (k-t)/k^2 * s/n
    normalized=True  (normalized  L):  (k-t)/k   * s/n
    """
    return ((k - t) / k) * (s / n) if normalized else ((k - t) / (k**2)) * (s / n)


def merging_rtz_upper(n1, n2, s):
    """
    Rayleigh–Ritz (block-constant subspace) UPPER bound on unnormalized scale:
      λ2(L) <= s*(1/n1 + 1/n2)
    If you run normalized experiments, divide this by k to compare with λ2(𝓛)=λ2(L)/k on k-regular graphs.
    """
    return s * (1.0 / n1 + 1.0 / n2)


# ---------- experiment runners ----------
def run_once(n, k, s, t, reps, seed_base=0,
             use_balanced: bool = True,
             exclude_internal: bool = True,
             r2_thresh: float = 0.5,
             normalized: bool = False):
    """
    Main runner.
    - use_balanced=True: use outlier-suppressed generator
    - exclude_internal=True: resample if R^2 < r2_thresh (max 10 attempts)
    - normalized: if True, compute λ2(𝓛) and use normalized capacity bound; else λ2(L)
    """
    rows = []
    rng0 = np.random.default_rng(seed_base + 104729*n + 1299709*k + 15485863*s)
    for rep in range(reps):
        for attempt in range(10):
            seed = int(rng0.integers(0, 2**32 - 1))
            if use_balanced:
                G, C1, C2, cross = two_block_balanced(n=n, k=k, s=s, balance=0.5, rng=seed)
            else:
                G, C1, C2, cross = two_block_almost_regular(n=n, k=k, s=s, balance=0.5, rng=seed)

            lam2 = laplacian_lambda2(G, normalized=normalized)
            v = fiedler_vector(G, normalized=normalized)
            R2 = block_constancy_R2(v, [C1, C2])

            if exclude_internal and R2 < r2_thresh:
                # discard and resample
                continue

            rhs = capacity_bound_rhs(k=k, t=t, s=len(cross), n=n, normalized=normalized)
            n1, n2 = len(C1), len(C2)
            # merging Ritz upper bound is derived on the UNnormalized scale;
            # convert to normalized if needed by dividing by k (for k-regular graphs).
            merging_ub = merging_rtz_upper(n1, n2, len(cross))
            if normalized:
                merging_ub = merging_ub / k

            rows.append(dict(
                n=n, k=k, s=len(cross), t=t, rep=rep,
                lambda2=lam2, rhs_capacity=rhs, merging_ub=merging_ub, R2_block=R2,
                normalized=normalized
            ))
            break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_list", type=int, nargs="+", default=[200, 400, 800])
    ap.add_argument("--k_list", type=int, nargs="+", default=[6, 10])
    ap.add_argument("--s_list", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--t", type=float, default=2.0, help="threshold t for low-average-degree components")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--outdir", type=str, default="exp_out")

    # Balanced generator toggles (default: True)
    ap.add_argument("--balanced", dest="balanced", action="store_true", help="use outlier-suppressed balanced generator")
    ap.add_argument("--no-balanced", dest="balanced", action="store_false", help="use baseline generator")
    ap.set_defaults(balanced=True)

    # Internal-mode exclusion toggle (default: True)
    ap.add_argument("--no_exclude_internal", action="store_true", help="do NOT exclude internal-mode samples")
    ap.add_argument("--r2_thresh", type=float, default=0.5)

    # Scale toggle
    ap.add_argument("--normalized", action="store_true",
                    help="compute λ2(𝓛) and use normalized bounds; default is unnormalized λ2(L)")

    args = ap.parse_args()

    outdir = resolve_outdir(args.outdir, script_file=__file__)
    use_bal = args.balanced
    excl = not args.no_exclude_internal
    use_norm = args.normalized

    all_rows = []
    for n in args.n_list:
        for k in args.k_list:
            for s in args.s_list:
                all_rows += run_once(
                    n=n, k=k, s=s, t=args.t, reps=args.reps,
                    use_balanced=use_bal,
                    exclude_internal=excl,
                    r2_thresh=args.r2_thresh,
                    normalized=use_norm
                )

    df = pd.DataFrame(all_rows)
    df.to_csv(outdir / "results.csv", index=False)

    # --- Derived columns ---
    df["sn"] = df["s"] / df["n"]
    ylabel = r"$\lambda_2(\mathcal{L})$" if use_norm else r"$\lambda_2(L)$"
    lb_label = r"$(k-t)/k \cdot s/n$" if use_norm else r"$(k-t)/k^2 \cdot s/n$"
    ub_label = r"Ritz upper $s(1/n_1+1/n_2)$" + ("$/k$" if use_norm else "")

    # --- Plots ---
    # 1) lambda2 vs s/n
    plt.figure()
    for k_val, g in df.groupby("k"):
        x = g["sn"].values
        y = g["lambda2"].values
        # origin-constrained slope
        denom = (x @ x)
        c = (x @ y) / denom if denom > 0 else 0.0
        xs = np.linspace(0, max(1e-12, df["sn"].max()*1.05), 120)
        plt.scatter(x, y, s=12, label=f"k={k_val}")
        plt.plot(xs, c*xs, linestyle="--", label=f"k={k_val} fit: c≈{c:.2f}")
    plt.xlabel("s / n"); plt.ylabel(ylabel)
    plt.title(f"Scaling of {ylabel} with s/n (origin-constrained)")
    plt.legend(); plt.tight_layout()
    plt.savefig(outdir / "P1_lambda2_vs_s_over_n.png", dpi=160); plt.close()

    # 2) lambda2 vs capacity RHS (lower bound)
    plt.figure()
    plt.scatter(df["rhs_capacity"], df["lambda2"], s=12)
    lim = float(max(df["rhs_capacity"].max(), df["lambda2"].max()) * 1.05)
    plt.plot([0, lim], [0, lim])
    plt.xlabel(f"Capacity lower bound {lb_label}")
    plt.ylabel(ylabel)
    plt.title("Lower bound validity: measured vs capacity RHS")
    plt.tight_layout()
    plt.savefig(outdir / "P2_lambda2_vs_capacity_rhs.png", dpi=160); plt.close()

    # 3) lambda2 vs merging/Ritz upper bound
    plt.figure()
    plt.scatter(df["merging_ub"], df["lambda2"], s=12)
    lim = float(max(df["merging_ub"].max(), df["lambda2"].max()) * 1.05)
    plt.plot([0, lim], [0, lim])
    plt.xlabel(f"Merging/Ritz upper bound ({ub_label})")
    plt.ylabel(ylabel)
    plt.title("Upper bound validity: measured vs merging/Ritz upper")
    plt.tight_layout()
    plt.savefig(outdir / "P3_lambda2_vs_merging_upper.png", dpi=160); plt.close()

    # 4) R^2 vs s/n
    plt.figure()
    for k_val, g in df.groupby("k"):
        plt.scatter(g["sn"], g["R2_block"], s=12, label=f"k={k_val}")
    plt.xlabel("s / n"); plt.ylabel(r"$R^2$ (block-constancy)")
    plt.title("Block-constancy of the Fiedler vector")
    plt.legend(); plt.tight_layout()
    plt.savefig(outdir / "P4_R2_vs_sn.png", dpi=160); plt.close()

    # 5) constant plot: lambda2/(s/n) vs s/n
    plt.figure()
    df["norm_const"] = df["lambda2"] / df["sn"].replace(0, np.nan)
    for k_val, g in df.groupby("k"):
        plt.scatter(g["sn"], g["norm_const"], s=12, label=f"k={k_val}")
    plt.xlabel("s / n"); plt.ylabel(f"{ylabel} / (s/n)")
    plt.title("Estimated slope c ≈ λ2 / (s/n)")
    plt.legend(); plt.tight_layout()
    plt.savefig(outdir / "P5_constant_vs_sn.png", dpi=160); plt.close()

    # Summary CSV (per n,k,s)
    summary = (
        df.groupby(["n", "k", "s"])
        .agg(lambda2_mean=("lambda2", "mean"),
             lambda2_std=("lambda2", "std"),
             rhs_mean=("rhs_capacity", "mean"),
             R2_mean=("R2_block", "mean"))
        .reset_index()
    )
    summary.to_csv(outdir / "summary.csv", index=False)
    print(summary.head(12).to_string(index=False))
    print("Scale:", "normalized (𝓛)" if use_norm else "unnormalized (L)")
    print("Outputs saved to:", outdir)


if __name__ == "__main__":
    main()
