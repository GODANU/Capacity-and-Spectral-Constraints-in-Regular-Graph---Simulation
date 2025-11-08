# exp_capacity_spectrum.py
# Empirical verification for capacity–spectrum and merging-based lower bounds
# (All fixes merged)
# - numpy seed -> Python int for NetworkX
# - scipy csr_array compatibility (.toarray(), .astype(float))
# - balanced two-block generator to suppress outliers
# - optional internal-mode exclusion via R^2 threshold
# - robust outdir handling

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

    def random_block(block_nodes, d):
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

    H1 = random_block(C1, k_int)
    H2 = random_block(C2, k_int)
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
    rng = np.random.default_rng(rng)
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

    def exact_regular_block(block_nodes, d):
        m = len(block_nodes)
        if d >= m:
            d = m - 1 - (m % 2)
        seed_val = int(rng.integers(0, 2**32 - 1))
        H = nx.random_regular_graph(d, m, seed=seed_val)
        return nx.relabel_nodes(H, {i: block_nodes[i] for i in range(m)})

    G = nx.Graph()
    G.add_nodes_from(range(n))
    H1 = exact_regular_block(C1, d_int)
    H2 = exact_regular_block(C2, d_int)
    G.update(H1); G.update(H2)

    added = _pairwise_add_edges_balanced(G, C1, C2, s, rng=rng, max_per_vertex=r)

    # optional top-up inside blocks toward degree k (keeps balance)
    def top_up(block_nodes):
        deg = dict(G.degree(block_nodes))
        need = [u for u in block_nodes if deg[u] < k]
        tries = 0
        while len(need) >= 2 and tries < 10 * len(block_nodes):
            u = int(np.random.default_rng(rng).choice(need))
            cand = [x for x in need if x != u and not G.has_edge(u, x)]
            if not cand:
                tries += 1
                continue
            v = int(np.random.default_rng(rng).choice(cand))
            G.add_edge(u, v)
            deg[u] += 1; deg[v] += 1
            need = [w for w in need if deg[w] < k]
            tries += 1

    top_up(C1); top_up(C2)

    cross = [(u, v) for u, v in G.edges()
             if (u in C1 and v in C2) or (u in C2 and v in C1)]
    return G, C1, C2, cross


# ---------- linear algebra ----------
def _ensure_csr_float(L):
    if not isinstance(L, csr_matrix):
        L = csr_matrix(L)
    return L.astype(float)


def laplacian_lambda2(G):
    L = nx.laplacian_matrix(G)
    L = _ensure_csr_float(L)
    try:
        w, _ = eigsh(L, k=2, which="SM", tol=1e-6)
        w = np.sort(np.real(w))
        return float(w[1])
    except Exception:
        W = np.linalg.eigvalsh(L.toarray())
        return float(np.sort(np.real(W))[1])


def fiedler_vector(G):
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
def theorem51_rhs(k, t, s, n):
    return (k - t) / k * (s / n)


def generalized_lambda2_two_block(s):
    return 2.0  # generalized eigenvalue for (L(M), D_M) in 2-block case


# ---------- experiment runners ----------
def run_once(n, k, s, t, reps, seed_base=0,
             use_balanced: bool = True,
             exclude_internal: bool = True,
             r2_thresh: float = 0.5):
    """
    Main runner.
    - use_balanced=True: use outlier-suppressed generator
    - exclude_internal=True: resample if R^2 < r2_thresh (max 10 attempts)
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

            lam2 = laplacian_lambda2(G)
            v = fiedler_vector(G)
            R2 = block_constancy_R2(v, [C1, C2])

            if exclude_internal and R2 < r2_thresh:
                # discard and resample
                continue

            rhs = theorem51_rhs(k=k, t=t, s=len(cross), n=n)
            lam_gen = generalized_lambda2_two_block(len(cross))
            merging_lb = k * lam_gen

            rows.append(dict(
                n=n, k=k, s=len(cross), t=t, rep=rep,
                lambda2=lam2, rhs_t51=rhs, merging_lb=merging_lb, R2_block=R2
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
    ap.add_argument("--balanced", action="store_true", help="use outlier-suppressed balanced generator")
    ap.add_argument("--no_exclude_internal", action="store_true", help="do NOT exclude internal-mode samples")
    ap.add_argument("--r2_thresh", type=float, default=0.5)
    args = ap.parse_args()

    outdir = resolve_outdir(args.outdir, script_file=__file__)

    use_bal = args.balanced or True  # default True
    excl = not args.no_exclude_internal

    all_rows = []
    for n in args.n_list:
        for k in args.k_list:
            for s in args.s_list:
                all_rows += run_once(
                    n=n, k=k, s=s, t=args.t, reps=args.reps,
                    use_balanced=use_bal,
                    exclude_internal=excl,
                    r2_thresh=args.r2_thresh
                )

    df = pd.DataFrame(all_rows)
    df.to_csv(outdir / "results.csv", index=False)

    # --- Plots ---
    # 1) lambda2 vs s/n
    plt.figure()
    df["sn"] = df["s"] / df["n"]
    for k, g in df.groupby("k"):
        x = g["sn"].values
        y = g["lambda2"].values
        c = (x @ y) / (x @ x)
        xs = np.linspace(0, max(1e-12, df["sn"].max()*1.05), 120)
        plt.scatter(x, y, s=12, label=f"k={k}")
        plt.plot(xs, c*xs, linestyle="--", label=f"k={k} fit: c≈{c:.2f}")
    plt.xlabel("s / n"); plt.ylabel("lambda2(L)")
    plt.title("Scaling of lambda2(L) with s/n (origin-constrained)")
    plt.legend(); plt.tight_layout()
    plt.savefig(outdir / "P1_lambda2_vs_s_over_n.png", dpi=160); plt.close()

    # 2) lambda2 vs RHS
    plt.figure()
    plt.scatter(df["rhs_t51"], df["lambda2"], s=12)
    lim = float(max(df["rhs_t51"].max(), df["lambda2"].max()) * 1.05)
    plt.plot([0, lim], [0, lim])
    plt.xlabel("Theorem 5.1 RHS (lower bound)")
    plt.ylabel("Measured lambda2(L)")
    plt.title("Lower-bound validity: lambda2(L) vs RHS")
    plt.tight_layout()
    plt.savefig(outdir / "P2_lambda2_vs_rhs.png", dpi=160); plt.close()

    # 3) merging bound comparison
    plt.figure()
    plt.scatter(df["merging_lb"], df["lambda2"], s=12)
    plt.xlabel("Merging-based lower bound (k * lambda2(L(M), D_M))")
    plt.ylabel("Measured lambda2(L)")
    plt.title("Merging bound comparison")
    plt.tight_layout()
    plt.savefig(outdir / "P3_lambda2_vs_merging_lb.png", dpi=160); plt.close()

    # 4) R^2 vs s/n
    plt.figure()
    for k, g in df.groupby("k"):
        plt.scatter(g["sn"], g["R2_block"], s=12, label=f"k={k}")
    plt.xlabel("s / n"); plt.ylabel("R^2 (block-constancy)")
    plt.title("Block-constancy of the Fiedler vector")
    plt.legend(); plt.tight_layout()
    plt.savefig(outdir / "P4_R2_vs_sn.png", dpi=160); plt.close()

    # 5) constant plot: lambda2/(s/n) vs s/n
    plt.figure()
    df["norm_const"] = df["lambda2"] / df["sn"].replace(0, np.nan)
    for k, g in df.groupby("k"):
        plt.scatter(g["sn"], g["norm_const"], s=12, label=f"k={k}")
    plt.xlabel("s / n"); plt.ylabel("lambda2(L) / (s/n)")
    plt.title("Estimated constant c ≈ lambda2 / (s/n)")
    plt.legend(); plt.tight_layout()
    plt.savefig(outdir / "P5_constant_vs_sn.png", dpi=160); plt.close()

    # Summary CSV (per n,k,s)
    summary = (
        df.groupby(["n", "k", "s"])
        .agg(lambda2_mean=("lambda2", "mean"),
             lambda2_std=("lambda2", "std"),
             rhs_mean=("rhs_t51", "mean"),
             R2_mean=("R2_block", "mean"))
        .reset_index()
    )
    summary.to_csv(outdir / "summary.csv", index=False)
    print(summary.head(12).to_string(index=False))
    print("Outputs saved to:", outdir)


if __name__ == "__main__":
    main()
