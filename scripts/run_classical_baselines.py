#!/usr/bin/env python3
"""Classical black-box baselines on the ImageNet single-pixel landscapes (Figure 1):
BruSLe (Vo et al., ICLR 2024) and one-pixel differential evolution (Su et al., 2019).

Both attackers query the same energy table E(z) as Sparse-RS and the quantum methods:
  z = Morton(row, col) + 2^16 q_R + 2^17 q_G + 2^18 q_B,  N = 2^19 = 524288,
  E(z) = l_y0 - max_{c != y0} l_c (logit margin); E < 0 is a successful attack.
One lookup is one query, including the queries of the initialization phase.
A chain stops at its second distinct hit or at --cap queries.

Usage:
  python scripts/run_classical_baselines.py --landscape-dir landscapes/ImageNet-RGB111-ResNet50-1pixel \
      --tasks tasks.json --out results/classical_baselines
tasks.json lists [method, image_index, seed] triples, method in {BruSLe, OnePixelDE}.
BruSLe also needs the clean image; it is read from the 256x256 ImageNet validation
mirror used by landscape_gen/ez_landscape.py (--hf-cache).
Output: <out>/summary.csv (one row per chain; T1, T2 = queries at the first and second
distinct hit, -1 if none) and <out>/history/*.csv.gz (every query).
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse, csv, gzip, json, sys, time
from pathlib import Path
import numpy as np
import h5py

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "landscape_gen"))
from encoding import morton_encode, decode_state

LANDSCAPE = None   # set from --landscape-dir
HF_CACHE = None    # set from --hf-cache
H = W = 256
NPOS = H * W                 # 65536
NCAND = NPOS * 8             # 524288
VERT = np.array([(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255),
                 (255, 255, 0), (255, 0, 255), (0, 255, 255), (255, 255, 255)])


def morton(row, col):
    return morton_encode(np.asarray(row), np.asarray(col)).astype(np.int64)


def zcode(row, col, qr, qg, qb):
    return morton(row, col) + (qr << 16) + (qg << 17) + (qb << 18)


def load_Ez(img_index):
    with h5py.File(f"{LANDSCAPE}/img{img_index:04d}.h5", "r") as h:
        Ez = np.asarray(h["Ez"][:], dtype=np.float64)
        md = dict(h["metadata"].attrs)
    return Ez, md


# ---------- one chain ----------
class Chain:
    """Per-query history and the first two distinct hits (hit: E < 0)."""

    def __init__(self, hist_path, cap):
        self.cap = cap
        self.n = 0
        self.T1 = -1
        self.T2 = -1
        self.z1 = -1
        self.z2 = -1
        self.fh = gzip.open(hist_path, "wt", compresslevel=1, newline="")
        self.w = csv.writer(self.fh)
        self.w.writerow(["step", "z", "row", "col", "r", "g", "b", "E", "is_solution", "cum_queries"])
        self._buf = []

    def query(self, Ez, z, row, col, rgb):
        """Spend one query and return E(z)."""
        E = Ez[z]
        self.n += 1
        sol = E < 0.0
        self._buf.append((self.n, z, row, col, rgb[0], rgb[1], rgb[2], f"{E:.9g}",
                          "true" if sol else "false", self.n))
        if len(self._buf) >= 8192:
            self.w.writerows(self._buf)
            self._buf.clear()
        if sol:
            if self.T1 < 0:
                self.T1, self.z1 = self.n, int(z)
            elif self.T2 < 0 and int(z) != self.z1:
                self.T2, self.z2 = self.n, int(z)
        return E

    @property
    def done(self):
        return self.n >= self.cap or self.T2 >= 0

    def close(self):
        if self._buf:
            self.w.writerows(self._buf)
            self._buf.clear()
        self.fh.close()


def decode_z(z):
    if z < 0:
        return (-1, -1, -1, -1, -1)
    row, col, q = decode_state(np.array([z], dtype=np.uint32), 8, 8, [1, 1, 1])
    return (int(row[0]), int(col[0]), int(q[0][0]) * 255, int(q[1][0]) * 255, int(q[2][0]) * 255)


# ---------- BruSLe (lookup-table port of the official brusleattack.py) ----------
def brusle_chain(Ez, img_u8, seed, cap, hist_path, pop_size=10, lamda=0.01, m1=0.24, m2=0.997):
    """Follows the official algorithm line by line:
       - timg from search_space_init(mode='uni'): each pixel and channel uniform in {0,1};
       - bias_map = |oimg - timg| averaged over channels;
       - sampling: kept positions weighted by fail/visit, new positions by fail/visit * bias_map;
       - selection: greedy, accept only if f2 < f1.
       With n_pix = 1 the official sampler always has n_p = 1: one pixel changes per step.
    """
    rng = np.random.RandomState(seed)
    # timg: (3, H, W) in {0,1}; official mode='uni', scale=1
    timg_bits = rng.randint(0, 2, size=(3, H, W)).astype(np.int64)
    qr = timg_bits[0].reshape(-1)
    qg = timg_bits[1].reshape(-1)
    qb = timg_bits[2].reshape(-1)
    rows = np.arange(NPOS) // W
    cols = np.arange(NPOS) % W
    z_of_p = morton(rows, cols) + (qr << 16) + (qg << 17) + (qb << 18)

    # bias_map = |oimg - timg| averaged over channels, oimg in [0,1]
    oimg = img_u8.astype(np.float64).transpose(2, 0, 1) / 255.0
    bias_map = np.abs(oimg - timg_bits.astype(np.float64)).sum(axis=0).reshape(-1) / 3.0

    ch = Chain(hist_path, cap)

    def q(p):
        return ch.query(Ez, int(z_of_p[p]), int(rows[p]), int(cols[p]),
                        (int(qr[p]) * 255, int(qg[p]) * 255, int(qb[p]) * 255))

    # --- rand_init: pop_size queries ---
    visit_map = np.zeros(NPOS)
    fail_map = np.zeros(NPOS)
    best_p, best_f = -1, np.inf
    for _ in range(pop_size):
        if ch.done:
            break
        p = rng.randint(0, NPOS)
        f = q(p)
        visit_map[p] += 1
        if f < best_f:
            best_p, best_f = p, f
    init_q = ch.n
    if best_p < 0:
        ch.close()
        return ch, init_q

    # --- evolution ---
    ep = 1e-2
    while not ch.done:
        # official power_stepdecay_scheduler; with n_pix = 1, n_p = 1 and nothing is kept
        _ = lamda * (pow(ch.n + 1.0, -m1) + m2 ** (ch.n + 1)) / 2
        num = fail_map + ep
        den = visit_map + ep
        mask = (num / den) * bias_map
        mask[best_p] = 0.0                       # (1-p): exclude the occupied pixel
        prob = mask / mask.sum()
        newp = int(rng.choice(NPOS, p=prob))
        f = q(newp)
        if f < best_f:                            # selection: accept strict improvements only
            fail_map[best_p] += 0                 # fh_update=0: no failure recorded
            best_p, best_f = newp, f
        else:
            fail_map[best_p] += 1                 # fh_update=1: one failure at the old position
        visit_map[best_p] += 1
        visit_map[newp] += 1

    ch.close()
    return ch, init_q


# ---------- one-pixel DE (Su, Vargas, Sakurai 2019) ----------
def de_chain(Ez, seed, cap, hist_path, pop=400, F=0.5):
    """DE/rand/1/bin on individuals (x, y, R, G, B), projected to the 8 corner colours
       before each query. Hyperparameters of the original paper: population 400, F = 0.5,
       (R, G, B) ~ N(128, 127), (x, y) uniform. No limit of 100 generations: the chain runs
       to --cap or the second hit, the same budget as Sparse-RS and BruSLe. Queries are
       counted per individual, so a hit by the j-th individual gives T1 = j.
    """
    rng = np.random.RandomState(seed)
    ch = Chain(hist_path, cap)

    P = np.empty((pop, 5))
    P[:, 0] = rng.uniform(0, H, pop)
    P[:, 1] = rng.uniform(0, W, pop)
    P[:, 2:5] = rng.normal(128, 127, (pop, 3))

    def evaluate(A):
        """Query each individual; once the chain is done the rest get +inf."""
        out = np.full(len(A), np.inf)
        for j in range(len(A)):
            if ch.done:
                break
            row = int(np.clip(A[j, 0], 0, H - 1))
            col = int(np.clip(A[j, 1], 0, W - 1))
            b3 = (A[j, 2:5] > 127.5).astype(np.int64)
            z = zcode(row, col, int(b3[0]), int(b3[1]), int(b3[2]))
            out[j] = ch.query(Ez, int(z), row, col, tuple(int(v) * 255 for v in b3))
        return out

    f = evaluate(P)
    init_q = ch.n
    while not ch.done:
        i1 = rng.randint(0, pop, pop)
        i2 = rng.randint(0, pop, pop)
        i3 = rng.randint(0, pop, pop)
        Q = P[i1] + F * (P[i2] - P[i3])
        fq = evaluate(Q)
        m = fq < f
        P[m] = Q[m]
        f[m] = fq[m]
    ch.close()
    return ch, init_q


# ---------- worker ----------
def run_task(task):
    method, img_index, seed, cap, outdir = task
    Ez, md = load_Ez(img_index)
    hist_rel = f"history/{method}_img{img_index:04d}_seed{seed}.csv.gz"
    hist_abs = os.path.join(outdir, hist_rel)
    t0 = time.time()
    if method == "BruSLe":
        from ez_landscape import _load_imagenet_val_set
        images, _ = _load_imagenet_val_set(HF_CACHE, max_n=img_index + 1)
        ch, init_q = brusle_chain(Ez, images[img_index], seed, cap, hist_abs)
    elif method == "OnePixelDE":
        ch, init_q = de_chain(Ez, seed, cap, hist_abs)
    else:
        raise ValueError(method)
    h1 = decode_z(ch.z1)
    h2 = decode_z(ch.z2)
    return {
        "method": method, "image_index": img_index, "seed": seed,
        "true_label": int(md["true_label"]),
        "T1": ch.T1, "T2": ch.T2,
        "hit1_row": h1[0], "hit1_col": h1[1], "hit1_r": h1[2], "hit1_g": h1[3], "hit1_b": h1[4],
        "hit2_row": h2[0], "hit2_col": h2[1], "hit2_r": h2[2], "hit2_g": h2[3], "hit2_b": h2[4],
        "n_queries_used": ch.n, "init_queries": init_q,
        "feedback_type": "margin", "history_path": hist_rel,
        "rho": float(md["rho"]), "M_marked": int(md["n_solutions"]),
        "cap": cap, "wall_s": round(time.time() - t0, 2),
    }


FIELDS = ["method", "image_index", "seed", "true_label", "T1", "T2",
          "hit1_row", "hit1_col", "hit1_r", "hit1_g", "hit1_b",
          "hit2_row", "hit2_col", "hit2_r", "hit2_g", "hit2_b",
          "n_queries_used", "init_queries", "feedback_type", "history_path",
          "rho", "M_marked", "cap", "wall_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landscape-dir", required=True,
                    help="landscapes/ImageNet-RGB111-ResNet50-1pixel")
    ap.add_argument("--hf-cache", default=str(Path.home() / ".cache" / "huggingface"),
                    help="cache of the ImageNet validation mirror (BruSLe only)")
    ap.add_argument("--tasks", required=True, help="JSON: [[method, image_index, seed], ...]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=1_000_000)
    ap.add_argument("--procs", type=int, default=60)
    args = ap.parse_args()
    global LANDSCAPE, HF_CACHE
    LANDSCAPE, HF_CACHE = args.landscape_dir, args.hf_cache

    os.makedirs(os.path.join(args.out, "history"), exist_ok=True)
    with open(args.tasks) as fh:
        spec = json.load(fh)
    tasks = [(m, int(i), int(s), args.cap, args.out) for m, i, s in spec]

    done_key = set()
    sumcsv = os.path.join(args.out, "summary.csv")
    if os.path.exists(sumcsv):
        with open(sumcsv) as fh:
            for r in csv.DictReader(fh):
                done_key.add((r["method"], int(r["image_index"]), int(r["seed"])))
    tasks = [t for t in tasks if (t[0], t[1], t[2]) not in done_key]
    print(f"[runner] {len(tasks)} tasks pending, {len(done_key)} already done, procs={args.procs}",
          flush=True)

    import multiprocessing as mp
    mp.set_start_method("fork", force=True)   # workers inherit LANDSCAPE and HF_CACHE
    newfile = not os.path.exists(sumcsv)
    with open(sumcsv, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if newfile:
            w.writeheader()
            fh.flush()
        with mp.Pool(args.procs) as pool:
            for k, rec in enumerate(pool.imap_unordered(run_task, tasks, chunksize=1), 1):
                w.writerow(rec)
                fh.flush()
                print(f"[{k}/{len(tasks)}] {rec['method']} img{rec['image_index']:04d} "
                      f"seed{rec['seed']} rho={rec['rho']:.2e} T1={rec['T1']} T2={rec['T2']} "
                      f"nq={rec['n_queries_used']} {rec['wall_s']}s", flush=True)
    print("[runner] all done", flush=True)


if __name__ == "__main__":
    main()
