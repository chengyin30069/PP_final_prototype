"""Automatic choice of the number of KV splits N from the context length, the model shape and a short self-calibration on this GPU.

Cost model of one decode-attention call (microseconds), S = context length, N = number of splits, R = thread blocks per split (main: B*Hq, shared-read: B*Hkv):

    T(S, N) = t0 + smoothmax( W(N) * a*S/N ,  s*S ) + m*N         W(N) = max(1, ceil(R*N / K))

    a  time one thread block needs per token            (too few splits: the blocks are the bottleneck)
    K  thread blocks the GPU can hold at the same time; more blocks run in W waves
    s  time per token when memory bandwidth is reached  (more splits do not help)
    m  cost of one more split in the merge              (too many splits)
    t0 launch overhead;  p = smoothness of the corner:  smoothmax(x, y) = (x^p + y^p)^(1/p)

The numbers are fitted to a few short timings of the actual kernel for the actual (B, Hq, Hkv, D) on the actual GPU, so a new model shape or a new GPU needs no
re-tuning by hand. Choosing N afterwards only evaluates the formula for the candidate values."""
import math, time, torch
CAND = (1, 2, 4, 8, 16, 32, 64, 128, 256)
CAL_S, CAL_N = (256, 2048, 16384), (1, 4, 16, 32, 64, 128, 256)
SLOTS = tuple(round(64 * 2 ** (i / 4)) for i in range(25)) + (10 ** 9,)        # 64 .. 4096 blocks, or no limit


def model(th, S, N):
    t0, a, s, m, p, K, R = th
    x, y = max(1, math.ceil(R * N / K)) * a * S / N, s * S; big = max(x, y); return t0 + big * ((x / big) ** p + (y / big) ** p) ** (1 / p) + m * N


def nelder_mead(f, x0, step, iters):
    n = len(x0); X = [list(x0)] + [[x0[j] + (step[j] if i == j else 0.) for j in range(n)] for i in range(n)]; F = [f(x) for x in X]
    for _ in range(iters):
        o = sorted(range(n + 1), key=F.__getitem__); X, F = [X[i] for i in o], [F[i] for i in o]
        c = [sum(x[j] for x in X[:-1]) / n for j in range(n)]; at = lambda t: [c[j] + t * (X[-1][j] - c[j]) for j in range(n)]
        r = at(-1.); fr = f(r)
        if fr < F[0]:
            e = at(-2.); fe = f(e); X[-1], F[-1] = (e, fe) if fe < fr else (r, fr)
        elif fr < F[-2]: X[-1], F[-1] = r, fr
        else:
            k = at(.5) if fr >= F[-1] else at(-.5); fk = f(k)
            if fk < min(fr, F[-1]): X[-1], F[-1] = k, fk
            else:
                X = [X[0]] + [[X[0][j] + .5 * (x[j] - X[0][j]) for j in range(n)] for x in X[1:]]; F = [F[0]] + [f(x) for x in X[1:]]
    i = min(range(n + 1), key=F.__getitem__); return X[i], F[i]


def fit(points, R):
    """points: list of (S, N, microseconds). Least squares of the log time; positive parameters by log, K by search over a small grid."""
    lo = min(t for *_, t in points); S1, _, t1 = max((q for q in points if q[1] == 1), key=lambda q: q[0]); t2 = min(q[2] for q in points if q[0] == S1)
    dec = lambda x, K: (math.exp(x[0]), math.exp(x[1]), math.exp(x[2]), math.exp(x[3]), 1 + math.exp(min(x[4], 3.)), K, R)
    def loss(x, K):
        if any(abs(v) > 40 for v in x): return 1e9
        th = dec(x, K); return sum((math.log(model(th, S, N)) - math.log(t)) ** 2 for S, N, t in points)
    x0 = [math.log(.7 * lo), math.log(t1 / S1), math.log(t2 / S1), math.log(.02), math.log(3.)]; best = []
    for K in SLOTS: x, f = nelder_mead(lambda x: loss(x, K), x0, [.5, .3, .5, 1., .5], 120); best.append((f, K, x))
    fs, K, x = min(best[::-1], key=lambda q: q[0] * (1 if q[1] < 10 ** 9 else .97)); x, f = nelder_mead(lambda x: loss(x, K), x, [.2, .1, .3, .5, .3], 300)
    return dec(x, K), math.sqrt(f / len(points))


class Timer:
    """GPU time of one call with a cold L2 (256 MB are read before every timed call). The timer ticks about every 2 us, so the mean of the middle 80% is used, not the median."""
    def __init__(s): s.buf = torch.zeros(64 << 20, dtype=torch.float32, device='cuda')
    def __call__(s, f, reps):
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
        for a, b in ev: s.buf.amax(); a.record(); f(); b.record()
        torch.cuda.synchronize(); t = sorted(a.elapsed_time(b) * 1000 for a, b in ev); c = len(t) // 10; t = t[c:len(t) - c] if c else t; return sum(t) / len(t)


class AutoN:
    """pick(S) -> N for one kernel and one (B, Hq, Hkv, D). make(q, k, v, N) must return a callable that runs the kernel once; blocks = thread blocks per split."""
    def __init__(s, make, B, Hq, Hkv, D, blocks, reps=10, timer=None):
        t = time.perf_counter(); timer = timer or Timer(); s.points = []
        with torch.inference_mode():
            mk = lambda h, n: torch.randn(B, h, n, D, device='cuda', dtype=torch.float16)
            for S in CAL_S:
                q, k, v = mk(Hq, 1), mk(Hkv, S), mk(Hkv, S)
                for N in CAL_N:
                    if N > S: continue
                    f = make(q, k, v, N); f(); f(); s.points.append((S, N, timer(f, reps)))
        torch.cuda.synchronize(); s.measure_ms = (time.perf_counter() - t) * 1000
        t = time.perf_counter(); s.th, s.fit_error = fit(s.points, blocks); s.fit_ms = (time.perf_counter() - t) * 1000; s.memo = {}

    def predict(s, S, N): return model(s.th, S, N)

    def pick(s, S):
        n = s.memo.get(S)
        if n is None: n = s.memo[S] = min((c for c in CAND if c <= S), key=lambda c: model(s.th, S, c))
        return n
