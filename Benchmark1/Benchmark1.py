#!/usr/bin/env python
# coding: utf-8

# In[1]:


#!/usr/bin/env python
# coding: utf-8
# =============================================================================
# System S2: additive nonlinear influence recovery on the paper's Fig. 1 model.
#
# One model only: the factorized bilinear Koopman architecture
#     y_hat_{t+1} = C A(u_t) E phi(y_t),     A(u) = A0 + sum_i u_i A_i
# with per-variable random-Fourier lift phi (constant coordinate appended),
# encoder E, bilinear operator A(u), decoder C. Every sensitivity is a closed
# form in (E, {A_i}, C). Data come from the S2 generator; the same trained model
# feeds every section: prediction error, error vs N, error vs horizon, the
# error-bound ingredients, deletion cost, and seed stability.
# =============================================================================
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Config. One feature dimension D throughout. L = 1 because S2 is Markov-1.
# (The paper's headline runs use D = 300; D_BLOCK is the single knob to match it.)
# ---------------------------------------------------------------------------
RNG_DATA, RNG_LIFT, RNG_EVAL, RNG_TRAIN = 7, 1, 0, 2024
CFG = dict(
    n_y=10, n_u=3,            # state / control dims
    T=300, T_burn=50,         # kept / discarded steps per trajectory
    sigma_u=0.5, sigma_e=0.03,
    L=1,                      # Markov-1
    D_BLOCK=64,               # RFF features per variable  (paper headline: 300)
    D_Z=40,                   # latent dim d_z
    H_TRAIN=4,                # training / rollout horizon
    lift_sigma=1.0,           # RFF bandwidth
    w_lin=0.3, w_rec=0.1,    # loss weights (paper: pred 1.0, lin 0.05, rec 0.1)
    cap_A0=0.99, cap_Ai=0.30, # spectral caps
)
os.makedirs("figures", exist_ok=True)
plt.rcParams.update({
    "font.size": 13, "font.family": "serif", "mathtext.fontset": "cm",
    "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 10,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "axes.grid": True,
    "grid.alpha": 0.3, "axes.axisbelow": True, "figure.dpi": 110,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
PAL = {"pred": "#7d2e46", "sens": "#14746f", "del": "#442e6b",
       "aux": "#9c4221", "bound": "#22223b", "floor": "#6b7280"}

# =============================================================================
# 1. Ground-truth system S2 and its analytic Jacobians
#    y_{t+1,j} = a_j y_j + sum_l alpha[j,l] tanh(c[j,l] y_l)
#                        + sum_i u_i sum_l beta[i,j,l] sin(d[i,j,l] y_l) + e_t
# =============================================================================
def _support(n_y, size, rng):
    return rng.choice(n_y, size=int(min(size, n_y)), replace=False)

class S2System:
    def __init__(self, n_y, n_u, rng, sj=3, sij=2):
        self.n_y, self.n_u = n_y, n_u
        self.a = rng.uniform(0.3, 0.7, size=n_y)
        self.alpha = np.zeros((n_y, n_y)); self.c = np.zeros((n_y, n_y))
        for j in range(n_y):
            S = _support(n_y, sj, rng)
            self.alpha[j, S] = rng.choice([-1.0, 1.0], len(S)) * rng.uniform(0.15, 0.45, len(S))
            self.c[j, S]     = rng.uniform(0.8, 1.8, len(S))
        self.beta = np.zeros((n_u, n_y, n_y)); self.d = np.zeros((n_u, n_y, n_y))
        for i in range(n_u):
            for j in range(n_y):
                S = _support(n_y, sij, rng)
                self.beta[i, j, S] = rng.choice([-1.0, 1.0], len(S)) * rng.uniform(0.05, 0.20, len(S))
                self.d[i, j, S]    = rng.uniform(0.8, 1.8, len(S))
        self.badd = rng.choice([-1.0, 1.0], (n_u, n_y)) * rng.uniform(0.3, 0.8, (n_u, n_y))
        

    def step(self, y, u, noise=None):
        yn = self.a * y + (self.alpha * np.tanh(self.c * y[..., None, :])).sum(-1)
        contrib = (self.beta * np.sin(self.d * y[..., None, None, :])).sum(-1)
        yn = yn + np.einsum('...i,...ij->...j', u, contrib)
        yn = yn + np.einsum('...i,ij->...j', u, self.badd)   # additive control
        return yn if noise is None else yn + noise

    def jac_y(self, y, u):                                   # d y_{t+1} / d y_t
        diag  = np.eye(self.n_y) * self.a[:, None]
        sech2 = 1.0 - np.tanh(self.c * y[..., None, :]) ** 2
        cosD  = np.cos(self.d * y[..., None, None, :])
        Jctrl = np.einsum('...i,...ijl->...jl', u, self.beta * self.d * cosD)
        return diag + self.alpha * self.c * sech2 + Jctrl

    def jac_u(self, y):                                      # d y_{t+1} / d u   -> (...,j,i)
        Sn = np.sin(self.d * y[..., None, None, :])
        J = np.moveaxis((self.beta * Sn).sum(-1), -2, -1)
        return J + self.badd.T                               # d(u . badd)/du = badd.T

    def jac_uy(self, y):                                     # d2 y /(d u_i d y_l) -> (...,i,j,l)
        cosD = np.cos(self.d * y[..., None, None, :])
        return self.beta * self.d * cosD

# ---- standardized-coordinate conversions of the ground-truth Jacobians ------
def to_std_state_jac(J, s_y):
    return (1.0 / s_y)[..., :, None] * J * s_y[..., None, :]

def to_std_ctrl_jac(Ju, s_y, s_u):
    return (1.0 / s_y)[..., :, None] * Ju * s_u[..., None, :]

def to_std_mixed_jac(Xi, s_y, s_u):
    return (s_u[None, :, None, None] * (1.0 / s_y)[None, None, :, None]
            * Xi * s_y[None, None, None, :])

def true_contributions_std(sys, Y, U, s_y):                 # per-source pieces f_{j<-l}
    n_y, T = sys.n_y, Y.shape[0]
    diag = np.zeros((T, n_y, n_y)); idx = np.arange(n_y)
    diag[:, idx, idx] = Y * sys.a[None, :]
    tanh_term = sys.alpha[None] * np.tanh(sys.c[None] * Y[:, None, :])
    sinD = np.sin(sys.d[None] * Y[:, None, None, :])
    ctrl = np.einsum('ti,tijl->tjl', U, sys.beta[None] * sinD)
    return (diag + tanh_term + ctrl) / s_y[None, :, None]

def deletion_cost_true(sys, Y, U, s_y):
    return true_contributions_std(sys, Y, U, s_y).var(0)

# =============================================================================
# 2. Data generation, windowing, standardization
# =============================================================================
def generate_dataset(n_y, n_u, N, T, T_burn, sigma_u, sigma_e, seed):
    rng = np.random.default_rng(seed)
    sys = S2System(n_y, n_u, rng)
    Ys, Us = [], []
    for _ in range(N):
        u = rng.normal(0, sigma_u, (T + T_burn, n_u))
        Y = np.empty((T + T_burn, n_y)); Y[0] = rng.normal(0, 1, n_y)
        for t in range(T + T_burn - 1):
            Y[t + 1] = sys.step(Y[t], u[t], noise=rng.normal(0, sigma_e, n_y))
        Ys.append(Y[T_burn:]); Us.append(u[T_burn:])
    return sys, np.stack(Ys), np.stack(Us)

def make_windows_H(Y, U, H):
    # (traj, time, dim) -> frames (y0, useq[H], yseq[H], yt)
    y0, us, ys, yt = [], [], [], []
    Tn = Y.shape[1]
    for t in range(0, Tn - H):
        y0.append(Y[:, t]); us.append(U[:, t:t + H])
        ys.append(Y[:, t + 1:t + 1 + H]); yt.append(Y[:, t])
    return (np.concatenate(y0), np.concatenate(us),
            np.concatenate(ys), np.concatenate(yt))

# =============================================================================
# 3. Per-variable RFF lift (constant coordinate appended) and E/A/C model
# =============================================================================
class PerVarRFF:
    def __init__(self, n_y, D, sigma=1.0, seed=0):
        g = np.random.default_rng(seed)
        self.n_y, self.D = n_y, D
        self.W = g.standard_normal((n_y, D)) / sigma
        self.b = g.uniform(0, 2 * np.pi, (n_y, D))
        self.P = n_y * D + 1                                 # paper width L*n_y*D + 1 at L=1
        self._scale = np.sqrt(2.0 / D)
    def phi(self, Y):                                        # (B,n_y) -> (B,P), last col = 1
        pre = Y[..., None] * self.W + self.b
        blk = (self._scale * np.cos(pre)).reshape(Y.shape[0], self.n_y * self.D)
        return np.concatenate([blk, np.ones((Y.shape[0], 1))], axis=1)
    def gslope(self, Y):                                     # (B,n_y,D) feature slopes g^l
        pre = Y[..., None] * self.W + self.b
        return -self._scale * np.sin(pre) * self.W

class KoopmanEAC:
    def __init__(self, P, dz, n_y, n_u, seed=0):
        g = np.random.default_rng(seed)
        self.dz, self.n_y, self.n_u, self.P = dz, n_y, n_u, P
        self.E  = g.standard_normal((dz, P)) / np.sqrt(P)    # (d_z, L*n_y*D+1)
        self.A0 = 0.5 * np.eye(dz) + 0.01 * g.standard_normal((dz, dz))  # (d_z, d_z)
        self.Ai = 0.02 * g.standard_normal((n_u, dz, dz))    # (n_u, d_z, d_z)
        self.C  = g.standard_normal((n_y, dz)) / np.sqrt(dz) # (n_y, d_z)
    def A_of(self, U):
        return self.A0[None] + np.einsum('bi,ipq->bpq', U, self.Ai)
    def params(self):
        return [self.E, self.A0, self.Ai, self.C]

def _forward(m, Phi0, Useq, PhiNext):
    H = Useq.shape[1]; z = [Phi0 @ m.E.T]; As, yhat = [], []
    for s in range(H):
        A = m.A_of(Useq[:, s, :]); As.append(A)
        z.append(np.einsum('bpq,bq->bp', A, z[-1])); yhat.append(z[-1] @ m.C.T)
    Zenc = [PhiNext[:, s, :] @ m.E.T for s in range(H)]
    return z, As, yhat, Zenc, z[0] @ m.C.T

def loss_and_grads(m, Phi0, Useq, PhiNext, Yseq, Yt, w_lin, w_rec):
    B, H = Phi0.shape[0], Useq.shape[1]
    z, As, yhat, Zenc, yrec = _forward(m, Phi0, Useq, PhiNext)
    Lpred = sum(np.mean(np.sum((yhat[s] - Yseq[:, s, :]) ** 2, 1)) for s in range(H)) / H
    Llin  = sum(np.mean(np.sum((z[s + 1] - Zenc[s]) ** 2, 1)) for s in range(H))
    Lrec  = np.mean(np.sum((yrec - Yt) ** 2, 1))
    L = Lpred + w_lin * Llin + w_rec * Lrec
    gE = np.zeros_like(m.E); gA0 = np.zeros_like(m.A0)
    gAi = np.zeros_like(m.Ai); gC = np.zeros_like(m.C)
    adj = [np.zeros((B, m.dz)) for _ in range(H + 1)]
    for s in range(H):
        gy = (2.0 / (H * B)) * (yhat[s] - Yseq[:, s, :]); gC += gy.T @ z[s + 1]; adj[s + 1] += gy @ m.C
        glin = w_lin * (2.0 / B) * (z[s + 1] - Zenc[s]); adj[s + 1] += glin; gE += (-glin).T @ PhiNext[:, s, :]
    gyr = w_rec * (2.0 / B) * (yrec - Yt); gC += gyr.T @ z[0]; adj[0] += gyr @ m.C
    for s in range(H, 0, -1):
        a = adj[s]; dA = np.einsum('bp,bq->bpq', a, z[s - 1]); gA0 += dA.sum(0)
        gAi += np.einsum('bi,bpq->ipq', Useq[:, s - 1, :], dA)
        adj[s - 1] += np.einsum('bpq,bp->bq', As[s - 1], a)
    gE += adj[0].T @ Phi0
    return L, [gE, gA0, gAi, gC], dict(Lpred=Lpred, Llin=Llin, Lrec=Lrec)

def _spec_clip(M, cap):
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    return M if S.max() <= cap else (U * np.minimum(S, cap)) @ Vt

def _project(m, cap_A0, cap_Ai):
    m.A0 = _spec_clip(m.A0, cap_A0)
    for i in range(m.n_u):
        m.Ai[i] = _spec_clip(m.Ai[i], cap_Ai)

def train_eac(m, lift, Y0, Useq, Yseq, Yt, mu_y, s_y, mu_u, s_u, cfg,
              steps=800, bs=1280, lr=3e-3, seed=0, proj_every=5, verbose=False):
    rng = np.random.default_rng(seed)
    Phi0 = lift.phi((Y0 - mu_y) / s_y)
    PhiN = np.stack([lift.phi((Yseq[:, s, :] - mu_y) / s_y) for s in range(Useq.shape[1])], 1)
    Us = (Useq - mu_u) / s_u; Ys = (Yseq - mu_y) / s_y; Yts = (Yt - mu_y) / s_y
    mo = [np.zeros_like(p) for p in m.params()]; ve = [np.zeros_like(p) for p in m.params()]
    b1, b2, eA = 0.9, 0.999, 1e-8; n = Phi0.shape[0]
    for it in range(1, steps + 1):
        idx = rng.choice(n, size=min(bs, n), replace=False)
        L, g, parts = loss_and_grads(m, Phi0[idx], Us[idx], PhiN[idx], Ys[idx], Yts[idx],
                                     cfg["w_lin"], cfg["w_rec"])
        for k, p in enumerate(m.params()):
            mo[k] = b1 * mo[k] + (1 - b1) * g[k]; ve[k] = b2 * ve[k] + (1 - b2) * g[k] ** 2
            p -= lr * (mo[k] / (1 - b1 ** it)) / (np.sqrt(ve[k] / (1 - b2 ** it)) + eA)
        if it % proj_every == 0 or it == steps:
            _project(m, cfg["cap_A0"], cfg["cap_Ai"])
        if verbose and it % 100 == 0:
            print(f"  {it}: L={L:.3f} pred={parts['Lpred']:.3f} lin={parts['Llin']:.3f}")
    return m

# =============================================================================
# 4. Closed-form readouts in (E, {A_i}, C)
# =============================================================================
def predict1(m, lift, Ys, Us):
    return np.einsum('bpq,bq->bp', m.A_of(Us), lift.phi(Ys) @ m.E.T) @ m.C.T

def rollout(m, lift, Ys0, Useq):
    z = lift.phi(Ys0) @ m.E.T; preds, zs = [], [z]
    for s in range(Useq.shape[1]):
        z = np.einsum('bpq,bq->bp', m.A_of(Useq[:, s, :]), z)
        preds.append(z @ m.C.T); zs.append(z)
    return np.stack(preds, 1), zs

def M_readout(m, Useq):                                      # M^(H) = C A(u_{H-1})..A(u_0) E
    B, H = Useq.shape[0], Useq.shape[1]; P = np.repeat(np.eye(m.dz)[None], B, 0)
    for s in range(H):
        P = np.einsum('bpq,bqr->bpr', m.A_of(Useq[:, s, :]), P)
    return np.einsum('jp,bpq,qr->bjr', m.C, P, m.E)

def gamma_arch(m, lift, Ys, Useq):                          # Gamma^(H) = M^(H) g  (Prop. 1)
    B, n_y, D = Ys.shape[0], lift.n_y, lift.D
    Mblk = M_readout(m, Useq)[:, :, :n_y * D].reshape(B, n_y, n_y, D)
    return np.einsum('bjld,bld->bjl', Mblk, lift.gslope(Ys))

def lambda_arch(m, lift, Ys0, Useq):                        # Lambda^(H)_s  (Eq. lambda)
    B, H = Ys0.shape[0], Useq.shape[1]; _, zs = rollout(m, lift, Ys0, Useq)
    Lam = np.zeros((B, H, lift.n_y, m.n_u))
    for s in range(H):
        Suf = np.repeat(m.C[None], B, 0)
        for r in range(H - 1, s, -1):
            Suf = np.einsum('bjp,bpq->bjq', Suf, m.A_of(Useq[:, r, :]))
        for i in range(m.n_u):
            Lam[:, s, :, i] = np.einsum('bjp,pq,bq->bj', Suf, m.Ai[i], zs[s])
    return Lam

def xi_arch(m, lift, Ys):                                   # Xi_i steady, H=1  (Eq. xi)
    B, n_y, D = Ys.shape[0], lift.n_y, lift.D; g = lift.gslope(Ys)
    Eblk = m.E[:, :n_y * D].reshape(m.dz, n_y, D); out = np.zeros((B, m.n_u, n_y, n_y))
    for i in range(m.n_u):
        core = np.einsum('jp,pld->jld', m.C @ m.Ai[i], Eblk)
        out[:, i] = np.einsum('jld,bld->bjl', core, g)
    return out

def contributions_arch(m, lift, Ys, Us):                    # f_{j<-l}  (Prop. 2)
    B, n_y, D = Ys.shape[0], lift.n_y, lift.D
    M = np.einsum('jp,bpq,qr->bjr', m.C, m.A_of(Us), m.E)
    phi = lift.phi(Ys)[:, :n_y * D].reshape(B, n_y, D)
    return np.einsum('bjld,bld->bjl', M[:, :, :n_y * D].reshape(B, n_y, n_y, D), phi)

def deletion_arch(m, lift, Ys, Us):
    return contributions_arch(m, lift, Ys, Us).var(0)

def composed_gammaH(m, lift, Ys0, Useq):                    # product-of-Jacobians  (Cor. 6)
    G = np.repeat(np.eye(lift.n_y)[None], Ys0.shape[0], 0); X = Ys0.copy()
    for s in range(Useq.shape[1]):
        G = np.einsum('nij,njk->nik', gamma_arch(m, lift, X, Useq[:, s:s + 1, :]), G)
        X = predict1(m, lift, X, Useq[:, s, :])
    return G

def gt_composed_gammaH(sys, yseq_raw, useq_raw, s_y):
    N, H, n_y = yseq_raw.shape
    G = np.repeat(np.eye(n_y)[None], N, 0)
    for s in range(H):
        F = to_std_state_jac(sys.jac_y(yseq_raw[:, s], useq_raw[:, s]), s_y)
        G = np.einsum('nij,njk->nik', F, G)
    return G

# =============================================================================
# 5. Metrics
# =============================================================================
def relfrob(A, B, eps=1e-12):
    n = A.shape[0]
    return float(np.mean(np.linalg.norm((A - B).reshape(n, -1), axis=1) /
                         (np.linalg.norm(B.reshape(n, -1), axis=1) + eps)))

def relfrob_mat(A, B, eps=1e-12):
    return float(np.linalg.norm(A - B) / (np.linalg.norm(B) + eps))

def nrmse(Yhat, Ytrue):
    return float(np.sqrt(np.mean((Yhat - Ytrue) ** 2)))

def _rankdata(x):
    x = np.asarray(x, float); order = np.argsort(x, kind='mergesort')
    ranks = np.empty(len(x), float); ranks[order] = np.arange(1, len(x) + 1)
    sx = x[order]; i = 0
    while i < len(sx):
        j = i
        while j + 1 < len(sx) and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return ranks

def entrywise_pearson(A, B):
    return float(np.corrcoef(A.ravel(), B.ravel())[0, 1])

def entrywise_spearman(A, B):
    return float(np.corrcoef(_rankdata(A.ravel()), _rankdata(B.ravel()))[0, 1])

def _auprc(y, s):
    order = np.argsort(-s, kind='mergesort'); y = np.asarray(y)[order]
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    prec = tp / np.maximum(tp + fp, 1e-12); rec = tp / max(int(y.sum()), 1)
    rp = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rp) * prec))

def sign_acc(Gh, Gt, tau):
    mask = np.abs(Gt) > tau
    return float(np.mean(np.sign(Gh[mask]) == np.sign(Gt[mask]))) if mask.sum() else np.nan

def stability_corr(mats):
    vs = [m.ravel() for m in mats]; cs = []
    for a in range(len(vs)):
        for b in range(a + 1, len(vs)):
            cs.append(np.corrcoef(vs[a], vs[b])[0, 1])
    return float(np.mean(cs))

def H_rho(rho, H, mode='geometric'):
    if mode == 'linear':
        return np.arange(1, H + 1, dtype=float)
    return np.array([np.sum(rho ** np.arange(h + 1)) for h in range(H)])

def spec_radius_batch(M):                                   # per-sample spectral radius
    return np.abs(np.linalg.eigvals(M)).max(-1)

# =============================================================================
# 6. Build data once and standardize
# =============================================================================
c = CFG
n_y, n_u, H = c['n_y'], c['n_u'], c['H_TRAIN']
N_POOL, N_TEST = 800, 160

sys, Yall, Uall = generate_dataset(n_y, n_u, N_POOL + N_TEST,
                                   c['T'], c['T_burn'], c['sigma_u'], c['sigma_e'], RNG_DATA)
Ytr, Utr = Yall[:N_POOL], Uall[:N_POOL]
Yte, Ute = Yall[N_POOL:], Uall[N_POOL:]

flatY = Ytr.reshape(-1, n_y); flatU = Utr.reshape(-1, n_u)
mu_y, s_y = flatY.mean(0), flatY.std(0) + 1e-8
mu_u, s_u = flatU.mean(0), flatU.std(0) + 1e-8

# held-out H-step evaluation frames
y0_raw, useqH_raw, tgtH_raw, _ = make_windows_H(Yte, Ute, H)
sel = np.random.default_rng(RNG_EVAL).choice(y0_raw.shape[0], size=min(1200, y0_raw.shape[0]), replace=False)
y0_raw, useqH_raw, tgtH_raw = y0_raw[sel], useqH_raw[sel], tgtH_raw[sel]
yseqH_raw = np.concatenate([y0_raw[:, None, :], tgtH_raw[:, :H - 1, :]], axis=1)

Ys0   = (y0_raw - mu_y) / s_y
useqH = (useqH_raw - mu_u) / s_u
Us0   = useqH[:, 0, :]
tgt1  = (tgtH_raw[:, 0, :] - mu_y) / s_y

Gam1_gt = to_std_state_jac(sys.jac_y(y0_raw, useqH_raw[:, 0, :]), s_y)
GamH_gt = gt_composed_gammaH(sys, yseqH_raw, useqH_raw, s_y)
Lam_gt  = to_std_ctrl_jac(sys.jac_u(y0_raw), s_y, s_u)
Xi_gt   = to_std_mixed_jac(sys.jac_uy(y0_raw), s_y, s_u)
Vstar   = deletion_cost_true(sys, y0_raw, useqH_raw[:, 0, :], s_y)
noise_floor = float(c['sigma_e'] * np.sqrt(np.mean(1.0 / s_y ** 2)))

lift = PerVarRFF(n_y, c['D_BLOCK'], sigma=c['lift_sigma'], seed=RNG_LIFT)

# =============================================================================
# 7. Benchmark sanity: analytic ground-truth Jacobians vs simulator FD
# =============================================================================
Yg, Ug = y0_raw[:64], useqH_raw[:64, 0, :]
e1, e2 = 1e-6, 1e-4
Jy_fd = np.zeros((64, n_y, n_y)); Ju_fd = np.zeros((64, n_y, n_u))
Juy_fd = np.zeros((64, n_u, n_y, n_y))
for l in range(n_y):
    yp = Yg.copy(); yp[:, l] += e1; ym = Yg.copy(); ym[:, l] -= e1
    Jy_fd[:, :, l] = (sys.step(yp, Ug) - sys.step(ym, Ug)) / (2 * e1)
for i in range(n_u):
    up = Ug.copy(); up[:, i] += e1; um = Ug.copy(); um[:, i] -= e1
    Ju_fd[:, :, i] = (sys.step(Yg, up) - sys.step(Yg, um)) / (2 * e1)
    for l in range(n_y):
        up2 = Ug.copy(); up2[:, i] += e2; um2 = Ug.copy(); um2[:, i] -= e2
        yp = Yg.copy(); yp[:, l] += e2; ym = Yg.copy(); ym[:, l] -= e2
        Juy_fd[:, i, :, l] = (sys.step(yp, up2) - sys.step(yp, um2)
                              - sys.step(ym, up2) + sys.step(ym, um2)) / (4 * e2 * e2)
print("benchmark sanity (analytic GT Jacobians vs simulator FD):")
print(f"  jac_y  linf={np.abs(sys.jac_y(Yg, Ug) - Jy_fd).max():.2e}")
print(f"  jac_u  linf={np.abs(sys.jac_u(Yg) - Ju_fd).max():.2e}")
print(f"  jac_uy linf={np.abs(sys.jac_uy(Yg) - Juy_fd).max():.2e}")

# =============================================================================
# 8. Train the full-budget E/A/C model
# =============================================================================
Y0f, Uf_, Yseqf, Ytf = make_windows_H(Ytr, Utr, H)
keep = np.random.default_rng(RNG_TRAIN).choice(Y0f.shape[0], size=min(24000, Y0f.shape[0]), replace=False)
m = KoopmanEAC(lift.P, c['D_Z'], n_y, n_u, seed=11)
print(f"\narchitecture: E{m.E.shape}  A0{m.A0.shape}  Ai{m.Ai.shape}  C{m.C.shape}  "
      f"(P = L*n_y*D+1 = {lift.P})")
m = train_eac(m, lift, Y0f[keep], Uf_[keep], Yseqf[keep], Ytf[keep],
              mu_y, s_y, mu_u, s_u, c, steps=800, bs=1280, lr=3e-3, seed=1, verbose=True)

# =============================================================================
# 9. Closed-form readouts vs finite differences of the trained model
# =============================================================================
nfd = min(300, Ys0.shape[0])
Xc, Uc = Ys0[:nfd], Us0[:nfd]
Gfd = np.zeros((nfd, n_y, n_y)); Lfd = np.zeros((nfd, n_y, n_u))
Xifd = np.zeros((nfd, n_u, n_y, n_y))
for l in range(n_y):
    xp = Xc.copy(); xp[:, l] += e1; xm = Xc.copy(); xm[:, l] -= e1
    Gfd[:, :, l] = (predict1(m, lift, xp, Uc) - predict1(m, lift, xm, Uc)) / (2 * e1)
for i in range(n_u):
    up = Uc.copy(); up[:, i] += e1; um = Uc.copy(); um[:, i] -= e1
    Lfd[:, :, i] = (predict1(m, lift, Xc, up) - predict1(m, lift, Xc, um)) / (2 * e1)
    for l in range(n_y):
        up2 = Uc.copy(); up2[:, i] += e2; um2 = Uc.copy(); um2[:, i] -= e2
        xp = Xc.copy(); xp[:, l] += e2; xm = Xc.copy(); xm[:, l] -= e2
        Xifd[:, i, :, l] = (predict1(m, lift, xp, up2) - predict1(m, lift, xp, um2)
                            - predict1(m, lift, xm, up2) + predict1(m, lift, xm, um2)) / (4 * e2 * e2)
Gcf = gamma_arch(m, lift, Xc, Uc[:, None, :])
Lcf = lambda_arch(m, lift, Xc, Uc[:, None, :])[:, 0]
Xicf = xi_arch(m, lift, Xc)
print("\nclosed-form vs finite-diff of the trained model (expect ~1e-7 or smaller):")
print(f"  Gamma  linf={np.abs(Gcf - Gfd).max():.2e}  rel={np.linalg.norm(Gcf - Gfd) / np.linalg.norm(Gfd):.2e}")
print(f"  Lambda linf={np.abs(Lcf - Lfd).max():.2e}  rel={np.linalg.norm(Lcf - Lfd) / np.linalg.norm(Lfd):.2e}")
print(f"  Xi     linf={np.abs(Xicf - Xifd).max():.2e}  rel={np.linalg.norm(Xicf - Xifd) / np.linalg.norm(Xifd):.2e}")

# =============================================================================
# 10. One-step recovery: prediction, Gamma/Lambda/Xi, support, deletion
# =============================================================================
pred1 = predict1(m, lift, Ys0, Us0)
Gh = gamma_arch(m, lift, Ys0, useqH[:, :1, :])
Lh = lambda_arch(m, lift, Ys0, useqH[:, :1, :])[:, 0]
Xh_ = xi_arch(m, lift, Ys0)
print(f"\none-step prediction nRMSE = {nrmse(pred1, tgt1):.3f}  (noise floor {noise_floor:.3f})")
print(f"Gamma^(1)  relFrob={relfrob(Gh, Gam1_gt):.3f}  Pearson={entrywise_pearson(Gh, Gam1_gt):.3f}  "
      f"Spearman={entrywise_spearman(Gh, Gam1_gt):.3f}")
print(f"Lambda^(1) relFrob={relfrob(Lh, Lam_gt):.3f}  Pearson={entrywise_pearson(Lh, Lam_gt):.3f}")
print(f"Xi         relFrob={relfrob(Xh_, Xi_gt):.3f}  Pearson={entrywise_pearson(Xh_, Xi_gt):.3f}")

Gm_h, Gm_t = Gh.mean(0), Gam1_gt.mean(0)
tau = 0.05 * np.abs(Gm_t).max()
yt = (np.abs(Gm_t).ravel() > tau).astype(int)
print(f"support AUPRC={_auprc(yt, np.abs(Gm_h).ravel()):.3f}  edges={int(yt.sum())}  "
      f"SignAcc={sign_acc(Gm_h, Gm_t, tau):.3f}")

Vhat = deletion_arch(m, lift, Ys0, Us0)
Mfull = np.einsum('jp,bpq,qr->bjr', m.C, m.A_of(Us0), m.E)
addgap = np.abs(contributions_arch(m, lift, Ys0, Us0).sum(-1) + Mfull[:, :, -1] - pred1).max()
print(f"deletion V_hat vs V*: relFrob={relfrob_mat(Vhat, Vstar):.3f}  "
      f"Pearson={entrywise_pearson(Vhat, Vstar):.3f}  Spearman={entrywise_spearman(Vhat, Vstar):.3f}")
print(f"additive identity (sum_l f + const = pred): {addgap:.2e}")

# =============================================================================
# 11. Multi-step: prediction by horizon, latent-closure floor, envelope
# =============================================================================
preds_f, _ = rollout(m, lift, Ys0, useqH)
tg_all = np.stack([(tgtH_raw[:, h, :] - mu_y) / s_y for h in range(H)], 1)
errH = np.linalg.norm(preds_f - tg_all, axis=2).mean(0)
nr_h = [nrmse(preds_f[:, h, :], tg_all[:, h, :]) for h in range(H)]
print("\nmulti-step prediction nRMSE by horizon:")
for h in range(H):
    print(f"  H={h + 1}: {nr_h[h]:.4f}")

z_enc_t = lift.phi(Ys0) @ m.E.T
z_roll = np.einsum('bpq,bq->bp', m.A_of(Us0), z_enc_t)
z_enc_nxt = lift.phi((tgtH_raw[:, 0, :] - mu_y) / s_y) @ m.E.T
eps_proj = np.linalg.norm(z_roll - z_enc_nxt, axis=1)
print(f"eps_proj (latent-closure floor): mean={eps_proj.mean():.3e}  sup={eps_proj.max():.3e}")

GH_direct = gamma_arch(m, lift, Ys0, useqH)
GH_comp = composed_gammaH(m, lift, Ys0, useqH)
print(f"Gamma^(H) direct-vs-composed disagreement: {relfrob(GH_direct, GH_comp):.3f}")
print(f"Gamma^(H) recovery: direct relFrob={relfrob(GH_direct, GamH_gt):.3f}  "
      f"composed relFrob={relfrob(GH_comp, GamH_gt):.3f}")

rho = float(np.max([np.linalg.norm(m.A_of(useqH[:, s, :]), ord=2, axis=(1, 2)) for s in range(H)]))
bound_geo = errH[0] * H_rho(rho, H, 'geometric')
print(f"rho_max=max_t||A(u_t)||_2={rho:.3f}   ||C||~{np.linalg.norm(m.C, ord=2):.3f}")
print("multi-step prediction vs geometric envelope (norm units):")
for h in range(H):
    print(f"  H={h + 1}: err={errH[h]:.3f}  bound={bound_geo[h]:.3f}")

# =============================================================================
# 12. Finite-data sweeps: error vs N
#   12a. Convex STRUCTURED-RIDGE surrogate. This is the estimator Prop 2 /
#        Thm 3 / Prop 4 bound, so this is the one the rate figure must use.
#        F(y,u) = [phi(y), u_1 phi(y), ..., u_nu phi(y)];  W = (F'F + lam n I)^-1 F'Y;
#        readout beta(u) = beta_0 + sum_i u_i beta_i, read off the channel blocks.
#   12b. Trained E/A/C factorization (unchanged) kept as an ABLATION: its error
#        is optimization / rank limited, so it plateaus in N. That is the point.
# =============================================================================
N_GRID = [25, 50, 100, 200, 400, 800]
Ns = np.array(N_GRID, float)
def slope(y):
    A = np.vstack([np.log(Ns), np.ones_like(Ns)]).T
    return float(np.linalg.lstsq(A, np.log(y), rcond=None)[0][0])

# ---- 12a. structured-ridge surrogate readouts (closed form in W) ----
def sr_feat(Ys, Us):
    phi = lift.phi(Ys)
    q = np.concatenate([np.ones((Ys.shape[0], 1)), Us], axis=1)
    return (q[:, :, None] * phi[:, None, :]).reshape(Ys.shape[0], -1)

def sr_fit(Ys, Us, Ytgt, lam, chunk=16000):
    P = lift.P; d = (n_u + 1) * P; n = Ys.shape[0]
    G = np.zeros((d, d)); XtY = np.zeros((d, Ytgt.shape[1]))
    for i in range(0, n, chunk):
        F = sr_feat(Ys[i:i+chunk], Us[i:i+chunk]); G += F.T @ F; XtY += F.T @ Ytgt[i:i+chunk]
    return np.linalg.solve(G + lam * n * np.eye(d), XtY)

def sr_beta(W, Us):
    B = Us.shape[0]; q = np.concatenate([np.ones((B, 1)), Us], axis=1)
    return np.einsum('bc,cpj->bpj', q, W.reshape(n_u + 1, lift.P, -1))

def sr_predict(W, Ys, Us):
    return sr_feat(Ys, Us) @ W

def sr_gamma(W, Ys, Us):
    B, D = Ys.shape[0], lift.D
    Mb = sr_beta(W, Us)[:, :n_y * D, :].reshape(B, n_y, D, n_y)
    return np.einsum('bldj,bld->bjl', Mb, lift.gslope(Ys))

def sr_deletion(W, Ys, Us):
    B, D = Ys.shape[0], lift.D
    Mb = sr_beta(W, Us)[:, :n_y * D, :].reshape(B, n_y, D, n_y)
    phi = lift.phi(Ys)[:, :n_y * D].reshape(B, n_y, D)
    return np.einsum('bldj,bld->bjl', Mb, phi).var(0)

def run_ridge_sweep(r=0.75, gamma=0.25, lam0=0.3):
    lam_exp = 1.0 / (2 * r + gamma)                 # optimal-lambda exponent (Prop 2)
    rows = []
    for N in N_GRID:
        Y0n, Un, Ysn, _ = make_windows_H(Ytr[:N], Utr[:N], 1)
        Y0s = (Y0n - mu_y) / s_y; Us_ = (Un[:, 0, :] - mu_u) / s_u; Yt = (Ysn[:, 0, :] - mu_y) / s_y
        n = Y0s.shape[0]; W = sr_fit(Y0s, Us_, Yt, lam0 * n ** (-lam_exp))
        ep = nrmse(sr_predict(W, Ys0, Us0), tgt1)
        es = relfrob(sr_gamma(W, Ys0, Us0), Gam1_gt)
        ed = relfrob_mat(sr_deletion(W, Ys0, Us0), Vstar)
        rows.append((ep, es, ed))
        print(f"  N={N:>4}: pred={ep:.3f}  sens={es:.3f}  del={ed:.3f}")
    return np.array(rows)

print("\nfinite-data sweep on the convex structured-ridge surrogate (rate figure):")
rows_sr = run_ridge_sweep()
sl_sr = {k: slope(rows_sr[:, i]) for i, k in enumerate(['pred', 'sens', 'del'])}
print("surrogate slopes:", {k: round(v, 3) for k, v in sl_sr.items()})

# ---- 12b. trained E/A/C factorization (ablation: plateaus in N) ----
def run_eac_sweep(steps=800, bs=1280, lr=3e-3):
    rows = []
    for N in N_GRID:
        Y0n, Un, Ysn, Ytn = make_windows_H(Ytr[:N], Utr[:N], H)
        k = np.random.default_rng(RNG_TRAIN).choice(Y0n.shape[0], size=min(24000, Y0n.shape[0]), replace=False)
        mn = KoopmanEAC(lift.P, c['D_Z'], n_y, n_u, seed=11)
        mn = train_eac(mn, lift, Y0n[k], Un[k], Ysn[k], Ytn[k],
                       mu_y, s_y, mu_u, s_u, c, steps=steps, bs=bs, lr=lr, seed=1)
        ep  = nrmse(predict1(mn, lift, Ys0, Us0), tgt1)
        es1 = relfrob(gamma_arch(mn, lift, Ys0, useqH[:, :1, :]), Gam1_gt)
        esH = relfrob(composed_gammaH(mn, lift, Ys0, useqH), GamH_gt)
        ed  = relfrob_mat(deletion_arch(mn, lift, Ys0, Us0), Vstar)
        rows.append((ep, es1, esH, ed))
        print(f"  N={N:>4}: pred={ep:.3f}  sens1={es1:.3f}  sensH={esH:.3f}  del={ed:.3f}")
    return np.array(rows)

print("\nfinite-data sweep on the trained E/A/C model (ablation):")
rows = run_eac_sweep()
sl = {k: slope(rows[:, i]) for i, k in enumerate(['pred', 'sens1', 'sensH', 'del'])}
print("E/A/C slopes:", {k: round(v, 3) for k, v in sl.items()})

# =============================================================================
# 13. Deletion-cost screening: remove low-cost sensors, refit intercept
# =============================================================================
contrib = contributions_arch(m, lift, Ys0, Us0)
importance = Vhat.sum(0)
q_levels = np.linspace(0.0, 0.8, 5)
thresholds = np.quantile(importance, q_levels)
errs, n_removed = [], []
for thr in thresholds:
    mask = importance < thr
    pred_del = pred1.copy()
    for l in np.where(mask)[0]:
        pred_del -= (contrib[:, :, l] - contrib[:, :, l].mean(0))
    errs.append(nrmse(pred_del, tgt1)); n_removed.append(int(mask.sum()))
errs = np.array(errs); n_removed = np.array(n_removed)
print("\ndeletion-cost screening (remove sensors below threshold, low-cost first):")
for t, nrm, e in zip(thresholds, n_removed, errs):
    print(f"  thr={t:.3e}  removed={nrm:>2d}  nRMSE={e:.4f}  d={e - errs[0]:+.4f}")

# =============================================================================
# 14. Seed stability: gauge-invariant block Gamma vs coordinate-level E score
# =============================================================================
K = 4; gammas, feat = [], []
Y0s, Us_s, Yseqs, Yts = make_windows_H(Ytr, Utr, H)
ks = np.random.default_rng(RNG_TRAIN).choice(Y0s.shape[0], size=min(24000, Y0s.shape[0]), replace=False)
for sd in range(K):
    lf = PerVarRFF(n_y, c['D_BLOCK'], sigma=c['lift_sigma'], seed=500 + sd)
    ms = KoopmanEAC(lf.P, c['D_Z'], n_y, n_u, seed=11)
    ms = train_eac(ms, lf, Y0s[ks], Us_s[ks], Yseqs[ks], Yts[ks],
                   mu_y, s_y, mu_u, s_u, c, steps=200, bs=1280, lr=3e-3, seed=1)
    gammas.append(gamma_arch(ms, lf, Ys0, useqH[:, :1, :]).mean(0))
    feat.append(np.linalg.norm(ms.E[:, :n_y * c['D_BLOCK']], axis=0))
g_corr, f_corr = stability_corr(gammas), stability_corr(feat)
print(f"\nseed stability (K={K}): block Gamma corr={g_corr:.3f}  per-feature corr={f_corr:.3f}")

# =============================================================================
# 15. Figures
# =============================================================================
# influence heatmap
vmax = max(np.abs(Gm_t).max(), np.abs(Gm_h).max())
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a, M_, ttl in [(ax[0], Gm_t, r'ground truth $J_y^\star$ (std)'),
                   (ax[1], Gm_h, r'learned $\widehat\Gamma^{(1)}$')]:
    im = a.imshow(M_, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    a.set_title(ttl); a.set_xlabel(r'input $\ell$'); a.set_ylabel(r'output $j$'); a.grid(False)
    fig.colorbar(im, ax=a, fraction=0.046, pad=0.04)
ax[2].scatter(Gm_t.ravel(), Gm_h.ravel(), s=16, alpha=0.7, color=PAL['del'], edgecolor='black', linewidth=0.3)
lim = vmax * 1.05; ax[2].plot([-lim, lim], [-lim, lim], ls='--', lw=1.2, color=PAL['bound'])
ax[2].set_xlim(-lim, lim); ax[2].set_ylim(-lim, lim)
ax[2].set_xlabel('ground truth'); ax[2].set_ylabel('learned'); ax[2].set_title('entrywise')
fig.tight_layout(); fig.savefig('figures/s2_influence_heatmap.pdf'); fig.savefig('figures/s2_influence_heatmap.png')

# horizon: prediction + sensitivity vs H with envelope
hs = np.arange(1, H + 1)
sensH_rel = [relfrob(composed_gammaH(m, lift, Ys0, useqH[:, :h, :]),
                     gt_composed_gammaH(sys, yseqH_raw[:, :h, :], useqH_raw[:, :h, :], s_y))
             for h in hs]
# geometric influence envelope: anchor at H=1, grow by H_rho with the TRUE
# std-Jacobian spectral radius along the recorded rollout (Cor. S9 / Prop. S5)
rho_step = np.stack([spec_radius_batch(
                        to_std_state_jac(sys.jac_y(yseqH_raw[:, s, :], useqH_raw[:, s, :]), s_y))
                     for s in range(H)], axis=1)
rho_max = float(rho_step.max())
sens_bound = sensH_rel[0] * H_rho(rho_max, H, 'geometric')
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.8))
ax[0].plot(hs, errH, 'o-', color=PAL['pred'], lw=2, mec='black', mew=0.6, label=r'empirical $\|\hat y-y\|$')
ax[0].plot(hs, bound_geo, ls='-.', color=PAL['bound'], lw=1, label=r'geo envelope ($\rho_{\max}$)')
ax[0].set_xlabel('horizon $H$'); ax[0].set_ylabel('prediction error (z)')
ax[0].set_title('multi-step prediction vs bound'); ax[0].set_xticks(hs); ax[0].legend(fontsize=9)
ax[1].plot(hs, sensH_rel, 'o-', color=PAL['sens'], lw=2, mec='black', mew=0.6, label='empirical relFrob')
ax[1].plot(hs, sens_bound, ls='--', color=PAL['bound'], lw=1.2, label=r'bound $\propto H_\rho$ ($\rho_{\max}$)')
ax[1].set_xlabel('horizon $H$'); ax[1].set_ylabel('influence error (relFrob)')
ax[1].set_title(r'multi-step $\widehat\Gamma^{(H)}$ recovery'); ax[1].set_xticks(hs); ax[1].legend(fontsize=9)
fig.tight_layout(); fig.savefig('figures/s2_horizon.pdf'); fig.savefig('figures/s2_horizon.png')

# recoverability ordering vs N  (convex structured-ridge surrogate: the
# estimator Prop 2 / Thm 3 / Prop 4 bound, hence the rates appear cleanly)
def _fit_line(N, s, y):                                    # power-law fit, mean-anchored intercept
    inter = (np.log(y) - s * np.log(N)).mean()
    return np.exp(s * np.log(N) + inter)
rate_fun, rate_der = -3.0 / 7.0, -1.0 / 7.0                # Matern nu=3/2, s=3, d=1: -r/(2r+g), -(2r-1)/(2(2r+g))
fig, a = plt.subplots(figsize=(6.2, 4.3))
a.loglog(Ns, rows_sr[:, 0], 'o-', color=PAL['pred'], lw=2, mec='black', mew=0.6,
         label=f"prediction nRMSE  ({sl_sr['pred']:+.2f})")
a.axhline(noise_floor, ls=':', color=PAL['floor'], lw=1.4, label=f'noise floor {noise_floor:.3f}')
a.loglog(Ns, rows_sr[:, 2], 's-', color=PAL['del'], lw=2, mec='black', mew=0.6,
         label=f"deletion $|\\widehat V-V^\\star|$  ({sl_sr['del']:+.2f})")
a.loglog(Ns, rows_sr[:, 1], 'o', color=PAL['sens'], mec='black', mew=0.6,
         label=r"sensitivity $|\widehat\Gamma-\Gamma^\star|$ (data)")
a.loglog(Ns, _fit_line(Ns, sl_sr['sens'], rows_sr[:, 1]), '-', color=PAL['sens'], lw=2,
         label=f"sensitivity fit  ({sl_sr['sens']:+.2f})")
a.loglog(Ns, _fit_line(Ns, rate_der, rows_sr[:, 1]), ':', color=PAL['sens'], lw=1.4,
         label=f"predicted derivative  ({rate_der:+.2f})")
a.set_xlabel('training trajectories $N$'); a.set_ylabel('error')
a.set_title('recoverability ordering on S2 (structured ridge)')
a.legend(fontsize=8.5, frameon=False); a.grid(alpha=0.3, which='both')
fig.tight_layout(); fig.savefig('figures/s2_ordering.pdf'); fig.savefig('figures/s2_ordering.png')

print("\nsaved: figures/s2_influence_heatmap, s2_horizon, s2_ordering, s2_stability (.pdf/.png)")
print("=== S2 final (E/A/C only) complete ===")


# In[2]:


# =============================================================================
# 15b. Figure 2 redrawn to match the manuscript's Left/Right layout and to add
#      the deletion-cost error to the right panel. V* is the population deletion
#      cost from the S2 generator (rows_sr[:, 2] = relFrob(V_hat, V*)), so the
#      three-way ordering is visible: deletion falls faster than signed
#      sensitivity. All variables below are already in scope.
# =============================================================================
fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.2))

# left: prediction converges to the analytic noise floor (rate not identifiable)
ax[0].loglog(Ns, rows_sr[:, 0], 'o-', color=PAL['pred'], lw=2, mec='black', mew=0.6,
             label=f"prediction nRMSE  ({sl_sr['pred']:+.2f})")
ax[0].axhline(noise_floor, ls=':', color=PAL['floor'], lw=1.4,
              label=f'noise floor {noise_floor:.3f}')
ax[0].set_xlabel('training trajectories $N$'); ax[0].set_ylabel('error')
ax[0].set_title('prediction vs noise floor')
ax[0].legend(fontsize=9, frameon=False); ax[0].grid(alpha=0.3, which='both')

# right: deletion |V_hat - V*| (fast) vs signed sensitivity |Gamma_hat - Gamma*| (slow)
ax[1].loglog(Ns, rows_sr[:, 2], 's-', color=PAL['del'], lw=2, mec='black', mew=0.6,
             label=f"deletion $|\\widehat V-V^\\star|$  ({sl_sr['del']:+.2f})")
ax[1].loglog(Ns, rows_sr[:, 1], 'o', color=PAL['sens'], mec='black', mew=0.6,
             label=r"sensitivity $|\widehat\Gamma-\Gamma^\star|$ (data)")
ax[1].loglog(Ns, _fit_line(Ns, sl_sr['sens'], rows_sr[:, 1]), '-', color=PAL['sens'], lw=2,
             label=f"sensitivity fit  ({sl_sr['sens']:+.2f})")
ax[1].loglog(Ns, _fit_line(Ns, rate_der, rows_sr[:, 1]), ':', color=PAL['sens'], lw=1.4,
             label=f"predicted derivative  ({rate_der:+.2f})")
ax[1].set_xlabel('training trajectories $N$'); ax[1].set_ylabel('error')
ax[1].set_title('deletion vs sensitivity')
ax[1].legend(fontsize=8.5, frameon=False); ax[1].grid(alpha=0.3, which='both')

fig.suptitle('recoverability ordering on S2 (structured ridge)')
fig.tight_layout()
fig.savefig('figures/s2_ordering.pdf'); fig.savefig('figures/s2_ordering.png')


# In[4]:


# =============================================================================
# 15c. Combined 2x2 figure: recoverability ordering (TOP row) over horizon
#      diagnostics (BOTTOM row). No suptitle. All four panels share the same
#      legend (frameon=False), grid, and marker styling so the rows match.
#      Every array below is already in scope (sections 11, 12, 15).
# =============================================================================
fig, ax = plt.subplots(2, 2, figsize=(9.6, 8.0))

# --- TOP-LEFT: prediction converges to the analytic noise floor -------------
ax[0, 0].loglog(Ns, rows_sr[:, 0], 'o-', color=PAL['pred'], lw=2, mec='black', mew=0.6,
                label=f"prediction nRMSE  ({sl_sr['pred']:+.2f})")
ax[0, 0].axhline(noise_floor, ls=':', color=PAL['floor'], lw=1.4,
                 label=f'noise floor {noise_floor:.3f}')
ax[0, 0].set_xlabel('training trajectories $N$'); ax[0, 0].set_ylabel('error')
ax[0, 0].set_title('prediction vs noise floor')
ax[0, 0].legend(fontsize=9, frameon=False); ax[0, 0].grid(alpha=0.3, which='both')

# --- TOP-RIGHT: deletion (fast) vs signed sensitivity (slow) ----------------
ax[0, 1].loglog(Ns, rows_sr[:, 2], 's-', color=PAL['del'], lw=2, mec='black', mew=0.6,
                label=f"deletion $|\\widehat V-V^\\star|$  ({sl_sr['del']:+.2f})")
ax[0, 1].loglog(Ns, rows_sr[:, 1], 'o', color=PAL['sens'], mec='black', mew=0.6,
                label=r"sensitivity $|\widehat\Gamma-\Gamma^\star|$ (data)")
ax[0, 1].loglog(Ns, _fit_line(Ns, sl_sr['sens'], rows_sr[:, 1]), '-', color=PAL['sens'], lw=2,
                label=f"sensitivity fit  ({sl_sr['sens']:+.2f})")
ax[0, 1].loglog(Ns, _fit_line(Ns, rate_der, rows_sr[:, 1]), ':', color=PAL['sens'], lw=1.4,
                label=f"predicted derivative  ({rate_der:+.2f})")
ax[0, 1].set_xlabel('training trajectories $N$'); ax[0, 1].set_ylabel('error')
ax[0, 1].set_title('deletion vs sensitivity')
ax[0, 1].legend(fontsize=8.5, frameon=False); ax[0, 1].grid(alpha=0.3, which='both')

# --- BOTTOM-LEFT: multi-step prediction vs geometric envelope ---------------
ax[1, 0].plot(hs, errH, 'o-', color=PAL['pred'], lw=2, mec='black', mew=0.6,
              label=r'empirical $\|\hat y-y\|$')
ax[1, 0].plot(hs, bound_geo, ls='-.', color=PAL['bound'], lw=1,
              label=r'geo envelope ($\rho_{\max}$)')
ax[1, 0].set_xlabel('horizon $H$'); ax[1, 0].set_ylabel('prediction error (z)')
ax[1, 0].set_title('multi-step prediction vs bound'); ax[1, 0].set_xticks(hs)
ax[1, 0].legend(fontsize=9, frameon=False); ax[1, 0].grid(alpha=0.3, which='both')

# --- BOTTOM-RIGHT: multi-step Gamma^(H) recovery vs H_rho bound -------------
ax[1, 1].plot(hs, sensH_rel, 'o-', color=PAL['sens'], lw=2, mec='black', mew=0.6,
              label='empirical relFrob')
ax[1, 1].plot(hs, sens_bound, ls='--', color=PAL['bound'], lw=1.2,
              label=r'bound $\propto H_\rho$ ($\rho_{\max}$)')
ax[1, 1].set_xlabel('horizon $H$'); ax[1, 1].set_ylabel('influence error (relFrob)')
ax[1, 1].set_title(r'multi-step $\widehat\Gamma^{(H)}$ recovery'); ax[1, 1].set_xticks(hs)
ax[1, 1].legend(fontsize=9, frameon=False); ax[1, 1].grid(alpha=0.3, which='both')

fig.tight_layout()
fig.savefig('figures/s2_ordering_horizon.pdf')
fig.savefig('figures/s2_ordering_horizon.png')
print("saved: figures/s2_ordering_horizon (.pdf/.png)")

