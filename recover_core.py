"""ReCover: everything the method needs (used by evaluate.py and bench.py).

  tau   = 0.99-quantile of R on CAL patches
  F     = TRAIN patches with R above the 0.99-quantile of R on TRAIN   (normal patches the detector fits worst)
  r     = 0.10-quantile of the distance of CAL patches to F
  M     = greedy set cover of F with radius r
  score = s(x) = min(R(x), tau * d(x, M) / r)            (never above R)

Distances are cosine distances 1 - cos(z, z'), computed in FP32 and clipped to [0, 2].
"""
import torch

DEFAULTS = {"tau_q": 0.99, "f_q": 0.99, "r_q": 0.10}
BLOCK_Q, BLOCK_P = 1024, 131072


# ----------------------------------------------------------------------------- the method
def qt(x, q, n=2 ** 24, seed=1):
    """Quantile of a (possibly huge) tensor, on a fixed random subsample above n values."""
    x = x.flatten().float()
    if len(x) > n:
        x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))[:n]]
    return torch.quantile(x, q).item()


def calibrate(Zp, Rp, Zc, Rc, device, tau_q=0.99, f_q=0.99, r_q=0.10, n_cal=200_000):
    """tau, the candidate set F and the radius r. Zp, Rp: TRAIN patches; Zc, Rc: CAL patches."""
    tau = qt(Rc, tau_q)
    tau_F = qt(Rp, f_q)
    F = torch.nonzero(Rp.flatten() > tau_F).flatten()
    if len(F) == 0:
        return {"tau": tau, "tau_F": tau_F, "F": F, "r": float("nan")}
    sub = torch.randperm(len(Zc), generator=torch.Generator().manual_seed(0))[:n_cal]
    r = max(qt(nearest(Zc[sub], Zp[F], "cos", device), r_q), 1e-6)
    return {"tau": tau, "tau_F": tau_F, "F": F, "r": r}


def cover(Zp, F, r, device, max_links=1e9):
    """Greedy set cover of the patches F (indices into Zp) by patches of F within radius r.
    Returns indices into Zp in selection order (a prefix = the budgeted greedy solution)."""
    if len(F) == 0:
        return F
    ZF = Zp[F]
    q, p = coverage_links(ZF, ZF, torch.full((len(F),), float(r)), device, max_links)
    order, history, _ = greedy_cover(q, p, len(F), len(F), len(F), device)
    assert int(history[-1]) == len(F), "every patch covers itself: the cover must be complete"
    return F[order]


def capped(R, d, tau, r):
    return torch.minimum(R, tau * d / r)


# ----------------------------------------------------------------------------- helpers
def _blocks(Z, size, device):
    """FP32 blocks of Z on the device (features are stored in FP16 and upcast here)."""
    for s in range(0, len(Z), size):
        yield s, Z[s:s + size].to(device, non_blocking=True).float()


def _dist(a, b):
    return (1 - a @ b.T).clamp_(0, 2)


@torch.no_grad()
def nearest(Q, M, metric="cos", device="cuda", return_index=False):
    """Distance from each row of Q to its nearest row of M (cosine distance or L2), FP32.
    Both Q and M are cut into blocks, so the distance table never exceeds BLOCK_Q*4 x BLOCK_P (2 GiB)."""
    out, idx = torch.empty(len(Q)), torch.empty(len(Q), dtype=torch.int64)
    Mg = M.to(device).float() if M.numel() * 4 < 4e9 else None                # memory on the GPU when it fits
    mblocks = lambda: (((t, Mg[t:t + BLOCK_P]) for t in range(0, len(Mg), BLOCK_P)) if Mg is not None
                       else _blocks(M, BLOCK_P, device))
    for s, q in _blocks(Q, BLOCK_Q * 4, device):
        best = torch.full((len(q),), float("inf"), device=device)
        arg = torch.zeros(len(q), dtype=torch.int64, device=device)
        q2 = (q ** 2).sum(1, keepdim=True) if metric == "l2" else None
        for t, m in mblocks():
            d = _dist(q, m) if metric == "cos" else q2 - 2 * q @ m.T + (m ** 2).sum(1)
            v, j = d.min(1)
            better = v < best
            best, arg = torch.where(better, v, best), torch.where(better, j + t, arg)
        out[s:s + len(q)] = (best if metric == "cos" else best.clamp_min(0).sqrt()).cpu()
        idx[s:s + len(q)] = arg.cpu()
    return (out, idx) if return_index else out


@torch.no_grad()
def coverage_links(Zq, Zp, rho, device="cuda", max_links=1e9):
    """All pairs (query q, candidate p) with delta(z_q, p) <= rho_q, as int32, grouped by query.
    Nothing is truncated; an explicit error is raised above `max_links` pairs."""
    qs, ps, total = [], [], 0
    P = Zp.to(device).float() if Zp.numel() * 4 < 6e9 else None          # pool on the GPU when it fits
    for s, q in _blocks(Zq, BLOCK_Q, device):
        r = rho[s:s + len(q)].to(device)[:, None]
        blocks = (((t, P[t:t + BLOCK_P]) for t in range(0, len(P), BLOCK_P)) if P is not None
                  else _blocks(Zp, BLOCK_P, device))
        bq, bp = [], []
        for t, p in blocks:
            i, j = torch.nonzero(_dist(q, p) <= r, as_tuple=True)
            bq.append((i + s).int().cpu())
            bp.append((j + t).int().cpu())
        q_blk, p_blk = torch.cat(bq), torch.cat(bp)
        o = torch.argsort(q_blk, stable=True)
        qs.append(q_blk[o])
        ps.append(p_blk[o])
        total += len(q_blk)
        if total > max_links:
            raise MemoryError(f"coverage graph larger than max_links={max_links:.0e} pairs: "
                              "increase recover.max_links in config.yaml if the machine has the RAM")
    return torch.cat(qs), torch.cat(ps)


def _csr(keys, values, n):
    order = torch.argsort(keys, stable=True)
    ptr = torch.zeros(n + 1, dtype=torch.int64, device=keys.device)
    ptr[1:] = torch.cumsum(torch.bincount(keys, minlength=n), 0)
    return ptr, values[order]


def _gather(ptr, vals, rows):
    """Concatenate vals[ptr[r]:ptr[r+1]] for all rows r (no Python loop)."""
    start, length = ptr[rows], ptr[rows + 1] - ptr[rows]
    n = int(length.sum())
    if n == 0:
        return vals[:0]
    offs = torch.repeat_interleave(start - torch.cumsum(length, 0) + length, length)
    return vals[offs + torch.arange(n, device=vals.device)]


def _greedy_device(n_links, device):
    """Run the greedy on the GPU when the graph (about 24 bytes per pair) fits comfortably."""
    if device == "cuda" and torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if 24 * n_links < 0.6 * free:
            return "cuda"
    return "cpu"


@torch.no_grad()
def greedy_cover(q, p, n_query, n_cand, budget, device="cuda"):
    """Greedy maximum coverage on the exact graph. Each step adds the candidate that covers the most
    uncovered queries (ties: lowest index). Stops when the gain is zero or `budget` candidates are chosen.
    Returns the selection order, the number of covered queries after each step and the stop reason."""
    dev = _greedy_device(len(q), device)
    q, p = q.to(dev), p.to(dev)
    ptr_p, q_of_p = _csr(p, q, n_cand)
    ptr_q, p_of_q = _csr(q, p, n_query)
    gain = torch.bincount(p, minlength=n_cand).to(torch.int64)
    covered = torch.zeros(n_query, dtype=torch.bool, device=dev)
    order, history, total, reason = [], [], 0, "budget"
    while len(order) < budget:
        best = int(torch.argmax(gain))                        # first maximum = lowest index
        if gain[best] <= 0:
            reason = "zero gain"
            break
        new = q_of_p[ptr_p[best]:ptr_p[best + 1]]
        new = new[~covered[new]]
        covered[new] = True
        touched = _gather(ptr_q, p_of_q, new)                 # candidates that lose these queries
        gain.index_add_(0, touched, -torch.ones(len(touched), dtype=gain.dtype, device=dev))
        order.append(best)
        total += len(new)
        history.append(total)
    return torch.tensor(order, dtype=torch.int64), torch.tensor(history, dtype=torch.int64), reason


def kcenter(Z, m, init=None, proj_dim=128, seed=0, device="cuda"):
    """Greedy k-center (PatchCore coreset) on a random projection. Any prefix of the result is itself
    a k-center selection, so one run gives every smaller size."""
    g = torch.Generator().manual_seed(seed)
    W = (torch.randn(Z.shape[1], proj_dim, generator=g) / proj_dim ** 0.5).to(device)
    X = torch.cat([x @ W for _, x in _blocks(Z, BLOCK_P, device)])
    m = min(m, len(X))
    start = [int(torch.randint(len(X), (1,), generator=g))] if init is None else list(map(int, init))
    dmin = torch.full((len(X),), float("inf"), device=device)
    for c in start:
        dmin = torch.minimum(dmin, ((X - X[c]) ** 2).sum(1))
    order = list(start)
    while len(order) < m:
        c = int(torch.argmax(dmin))
        order.append(c)
        dmin = torch.minimum(dmin, ((X - X[c]) ** 2).sum(1))
    return torch.tensor(order[:m], dtype=torch.int64)
