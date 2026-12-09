#!/usr/bin/env python
# coding: utf-8

# In[1]:


#!/usr/bin/env python
# coding: utf-8
# =============================================================================
# System S5: correlated-variable stress test for the controlled Koopman model.
# Self-contained and final. Trains the proposed factorized bilinear model
#     y_hat_{t+1} = C A(u) E phi(y),   A(u) = A0 + sum_i u_i A_i
# in three block lifts (singleton / promoted-pair / global) and a matched MLP
# baseline (gradient and integrated-gradients attribution), and reports, across
# a correlation sweep rho, prediction error and the recovered proxy sensitivity
# against the bounded marginal (Stein) scale of the supplement.
#
# Named subsystem (driver=0, proxy=1, target=2), matching the supplement:
#     y_drv,t+1 = 0.8 y_drv + eps
#     y_prx,t+1 = 0.8 y_prx + rho eps + sqrt(1-rho^2) zeta
#     y_tgt,t+1 = 0.5 y_tgt + a tanh(y_drv) + eta
# so d y_tgt/d y_drv = a sech^2(y_drv) and d y_tgt/d y_prx = 0 at every point.
# rho lives only in the innovations, so the ground-truth Jacobian is rho-invariant
# and the sweep isolates rho. Variables 3..n_y-1 are a disjoint controlled
# nonlinear background so the full n_y task is non-degenerate.
# =============================================================================
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Run configuration. FINAL=True reproduces the paper (D=300, ten seeds);
# FINAL=False is a fast preview. S5 is Markov-1, so L=1 and H=1.
# ---------------------------------------------------------------------------
FINAL = True
RNG_DATA, RNG_TRAIN, RNG_EVAL = 7, 2024, 0
CFG = dict(
    n_y=10, n_u=3, T=300, T_burn=50,
    sigma_u=0.5, sigma_e=0.03, sigma_eps=1.0,
    a=0.6, phi_self=0.8, phi_tgt=0.5,
    D_BLOCK=300 if FINAL else 64,   # RFF features per block
    D_Z=40, H=1, lift_sigma=1.0,
    w_lin=0.05, w_rec=0.1, cap_A0=0.99, cap_Ai=0.30,
    N_train=200, N_test=50,
)
RHO_GRID = [0.0, 0.3, 0.6, 0.9, 0.98]
SEEDS = list(range(10)) if FINAL else [0, 1, 2]
TAU_BAND = 1.5                      # accuracy-matched if nRMSE <= TAU_BAND * best

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({
    "font.size": 13, "font.family": "serif", "mathtext.fontset": "cm",
    "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 10,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "axes.grid": True,
    "grid.alpha": 0.3, "axes.axisbelow": True, "figure.dpi": 110,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
PAL = {"pred": "#7d2e46", "sens": "#14746f", "aux": "#9c4221",
       "bound": "#22223b", "floor": "#6b7280", "mlp": "#1f6f8b"}

# =============================================================================
# 1. Factorized bilinear Koopman model E / A(u) / C, with training
# =============================================================================
class KoopmanEAC:
    def __init__(self, P, dz, n_y, n_u, seed=0):
        g = np.random.default_rng(seed)
        self.dz, self.n_y, self.n_u, self.P = dz, n_y, n_u, P
        self.E  = g.standard_normal((dz, P)) / np.sqrt(P)
        self.A0 = 0.5 * np.eye(dz) + 0.01 * g.standard_normal((dz, dz))
        self.Ai = 0.02 * g.standard_normal((n_u, dz, dz))
        self.C  = g.standard_normal((n_y, dz)) / np.sqrt(dz)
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
    return L, [gE, gA0, gAi, gC]

def _spec_clip(M, cap):
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    return M if S.max() <= cap else (U * np.minimum(S, cap)) @ Vt

def _project(m, cap_A0, cap_Ai):
    m.A0 = _spec_clip(m.A0, cap_A0)
    for i in range(m.n_u):
        m.Ai[i] = _spec_clip(m.Ai[i], cap_Ai)

def train_eac(m, lift, Y0, Useq, Yseq, Yt, mu_y, s_y, mu_u, s_u, cfg,
              steps=250, bs=1280, lr=3e-3, seed=0, proj_every=5):
    rng = np.random.default_rng(seed)
    Phi0 = lift.phi((Y0 - mu_y) / s_y)
    PhiN = np.stack([lift.phi((Yseq[:, s, :] - mu_y) / s_y) for s in range(Useq.shape[1])], 1)
    Us = (Useq - mu_u) / s_u; Ys = (Yseq - mu_y) / s_y; Yts = (Yt - mu_y) / s_y
    mo = [np.zeros_like(p) for p in m.params()]; ve = [np.zeros_like(p) for p in m.params()]
    b1, b2, eA = 0.9, 0.999, 1e-8; n = Phi0.shape[0]
    for it in range(1, steps + 1):
        idx = rng.choice(n, size=min(bs, n), replace=False)
        _, g = loss_and_grads(m, Phi0[idx], Us[idx], PhiN[idx], Ys[idx], Yts[idx],
                              cfg["w_lin"], cfg["w_rec"])
        for k, p in enumerate(m.params()):
            mo[k] = b1 * mo[k] + (1 - b1) * g[k]; ve[k] = b2 * ve[k] + (1 - b2) * g[k] ** 2
            p -= lr * (mo[k] / (1 - b1 ** it)) / (np.sqrt(ve[k] / (1 - b2 ** it)) + eA)
        if it % proj_every == 0 or it == steps:
            _project(m, cfg["cap_A0"], cfg["cap_Ai"])
    return m

# =============================================================================
# 2. Block random-feature lift, closed-form state-sensitivity readout, metrics
# =============================================================================
class BlockRFF:
    def __init__(self, blocks, n_y, D, sigma=1.0, seed=0):
        g = np.random.default_rng(seed)
        self.blocks = [tuple(b) for b in blocks]
        self.n_y, self.D, self.nb = n_y, D, len(blocks)
        self.dims = [len(b) for b in self.blocks]
        self._scale = np.sqrt(2.0 / D)
        self.W = [g.standard_normal((d, D)) / sigma for d in self.dims]
        self.b = [g.uniform(0, 2 * np.pi, D) for _ in self.dims]
        self.P = self.nb * D + 1
    def phi(self, Y):
        cols = []
        for bi, blk in enumerate(self.blocks):
            cols.append(self._scale * np.cos(Y[:, list(blk)] @ self.W[bi] + self.b[bi]))
        cols.append(np.ones((Y.shape[0], 1)))
        return np.concatenate(cols, axis=1)
    def gslope(self, Y):
        out = []
        for bi, blk in enumerate(self.blocks):
            s = -self._scale * np.sin(Y[:, list(blk)] @ self.W[bi] + self.b[bi])
            out.append(s[:, None, :] * self.W[bi][None, :, :])
        return out

def gamma_block(m, lift, Ys, Us):                 # closed-form H=1 state sensitivity (B,n_y,n_y)
    B, D, n_y = Ys.shape[0], lift.D, m.n_y
    CA = np.einsum('jp,bpq->bjq', m.C, m.A_of(Us))                 # (B,n_y,dz); avoids the (B,n_y,P) tensor
    gsl = lift.gslope(Ys)
    Gam = np.zeros((B, n_y, n_y))
    for bi, blk in enumerate(lift.blocks):
        Mb = CA @ m.E[:, bi * D:(bi + 1) * D]                      # (B,n_y,D)
        contrib = np.einsum('bjk,bmk->bjm', Mb, gsl[bi])
        for mi, ell in enumerate(blk):
            Gam[:, :, ell] += contrib[:, :, mi]
    return Gam

def make_windows_H(Y, U, H):
    y0, us, ys, yt = [], [], [], []; Tn = Y.shape[1]
    for t in range(0, Tn - H):
        y0.append(Y[:, t]); us.append(U[:, t:t + H])
        ys.append(Y[:, t + 1:t + 1 + H]); yt.append(Y[:, t])
    return (np.concatenate(y0), np.concatenate(us), np.concatenate(ys), np.concatenate(yt))

def predict1(m, lift, Ys, Us):
    return np.einsum('bpq,bq->bp', m.A_of(Us), lift.phi(Ys) @ m.E.T) @ m.C.T

def to_std_state_jac(J, s_y):                     # raw d y/d y -> standardized coordinates
    return (1.0 / s_y)[..., :, None] * J * s_y[..., None, :]

def nrmse(Yhat, Ytrue):
    return float(np.sqrt(np.mean((Yhat - Ytrue) ** 2)))

def relfrob(A, B, eps=1e-12):
    n = A.shape[0]
    return float(np.mean(np.linalg.norm((A - B).reshape(n, -1), axis=1) /
                         (np.linalg.norm(B.reshape(n, -1), axis=1) + eps)))

def signed_f1_mean(Ghat, Jstar, kappa=1e-3):      # top-k signed-F1 on the mean sensitivity
    Gm = np.abs(Ghat).mean(0); Gsgn = np.sign(Ghat.mean(0)); Jm = Jstar.mean(0)
    supp = np.abs(Jm) > kappa; k = int(supp.sum())
    if k == 0:
        return float('nan')
    order = np.argsort(-Gm.ravel())[:k]
    sel = np.zeros(Gm.size, bool); sel[order] = True; sel = sel.reshape(Gm.shape)
    return float((sel & supp & (Gsgn == np.sign(Jm))).sum() / k)

def marginal_scale_std(sys, rho, s_y, n=400000, seed=0):
    # Standardized mean marginal (Stein) slope: E_v d/dv E[y3|y2=v] = a rho E[sech^2(y1)],
    # converted to standardized target/proxy coordinates by (s_prx/s_tgt); bounded by (s_prx/s_tgt) a.
    g = np.random.default_rng(seed)
    y1 = g.normal(0.0, np.sqrt(1.0 / (1.0 - sys.phi_self ** 2)), n)
    conv = s_y[sys.i_prx] / s_y[sys.i_tgt]
    return conv * sys.a * rho * float(np.mean(1.0 - np.tanh(y1) ** 2)), conv * sys.a

# =============================================================================
# 3. MLP baseline with gradient and integrated-gradients attribution
# =============================================================================
class MLP:
    def __init__(self, din, dout, dh=64, seed=0):
        g = np.random.default_rng(seed)
        self.W1 = g.standard_normal((dh, din)) * np.sqrt(2.0 / din); self.b1 = np.zeros(dh)
        self.W2 = g.standard_normal((dout, dh)) * np.sqrt(1.0 / dh); self.b2 = np.zeros(dout)
    def pred(self, X):
        return np.tanh(X @ self.W1.T + self.b1) @ self.W2.T + self.b2
    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

def train_mlp(mlp, X, Y, steps=300, bs=1280, lr=3e-3, seed=0):
    rng = np.random.default_rng(seed); n = X.shape[0]
    mo = [np.zeros_like(p) for p in mlp.params()]; ve = [np.zeros_like(p) for p in mlp.params()]
    b1, b2, e = 0.9, 0.999, 1e-8
    for it in range(1, steps + 1):
        idx = rng.choice(n, size=min(bs, n), replace=False); xb = X[idx]; yb = Y[idx]; B = xb.shape[0]
        Hh = np.tanh(xb @ mlp.W1.T + mlp.b1); O = Hh @ mlp.W2.T + mlp.b2
        d = (2.0 / B) * (O - yb); gW2 = d.T @ Hh; gb2 = d.sum(0)
        dH = (d @ mlp.W2) * (1 - Hh ** 2); gW1 = dH.T @ xb; gb1 = dH.sum(0)
        for k, (p, gk) in enumerate(zip(mlp.params(), [gW1, gb1, gW2, gb2])):
            mo[k] = b1 * mo[k] + (1 - b1) * gk; ve[k] = b2 * ve[k] + (1 - b2) * gk ** 2
            p -= lr * (mo[k] / (1 - b1 ** it)) / (np.sqrt(ve[k] / (1 - b2 ** it)) + e)
    return mlp

def mlp_jac(mlp, X):                              # d yhat / d x  (B,dout,din)
    Hh = np.tanh(X @ mlp.W1.T + mlp.b1)
    return np.einsum('jh,bh,hk->bjk', mlp.W2, 1 - Hh ** 2, mlp.W1)

def mlp_ig(mlp, X, x0=None, steps=32):            # integrated gradients (B,dout,din)
    if x0 is None: x0 = np.zeros(X.shape[1])
    acc = np.zeros((X.shape[0], mlp.W2.shape[0], X.shape[1]))
    for a in (np.arange(steps) + 0.5) / steps:
        acc += mlp_jac(mlp, x0 + a * (X - x0))
    return (X - x0)[:, None, :] * (acc / steps)

# =============================================================================
# 4. S5 ground-truth system and generator
# =============================================================================
class S5System:
    def __init__(self, n_y, n_u, rng, a=0.6, phi_self=0.8, phi_tgt=0.5, s_bg=2):
        assert n_y >= 3
        self.n_y, self.n_u = n_y, n_u
        self.a, self.phi_self, self.phi_tgt = a, phi_self, phi_tgt
        self.i_drv, self.i_prx, self.i_tgt = 0, 1, 2
        self.bg = np.arange(3, n_y)
        self.coef = rng.uniform(0.3, 0.6, n_y)
        self.coef[self.i_drv] = phi_self; self.coef[self.i_prx] = phi_self; self.coef[self.i_tgt] = phi_tgt
        self.Cbg = np.zeros((n_y, n_y)); self.Dbg = np.zeros((n_y, n_y))
        for k in self.bg:
            others = self.bg[self.bg != k]
            if len(others):
                S = rng.choice(others, size=int(min(s_bg, len(others))), replace=False)
                self.Cbg[k, S] = rng.choice([-1., 1.], len(S)) * rng.uniform(0.10, 0.30, len(S))
                self.Dbg[k, S] = rng.uniform(0.8, 1.5, len(S))
        self.Gu = np.zeros((n_u, n_y))
        for i in range(n_u):
            if len(self.bg):
                S = rng.choice(self.bg, size=int(min(2, len(self.bg))), replace=False)
                self.Gu[i, S] = rng.choice([-1., 1.], len(S)) * rng.uniform(0.2, 0.5, len(S))
    def step_mean(self, y, u):
        yn = self.coef * y
        yn[..., self.i_tgt] = yn[..., self.i_tgt] + self.a * np.tanh(y[..., self.i_drv])
        yn = yn + (self.Cbg * np.tanh(self.Dbg * y[..., None, :])).sum(-1)
        yn = yn + np.einsum('...i,ik->...k', u, self.Gu)
        return yn
    def jac_y(self, y, u):
        n_y = self.n_y; idx = np.arange(n_y)
        J = np.zeros(y.shape[:-1] + (n_y, n_y))
        J[..., idx, idx] = self.coef
        J[..., self.i_tgt, self.i_drv] += self.a * (1.0 - np.tanh(y[..., self.i_drv]) ** 2)
        J = J + self.Cbg * self.Dbg * (1.0 - np.tanh(self.Dbg * y[..., None, :]) ** 2)
        return J

def generate_s5(sys, N, T, T_burn, rho, sigma_u, sigma_e, seed, sigma_eps=1.0):
    rng = np.random.default_rng(seed)
    n_y, n_u = sys.n_y, sys.n_u; Tt = T + T_burn
    U = rng.normal(0, sigma_u, (N, Tt, n_u))
    Y = np.empty((N, Tt, n_y)); Y[:, 0, :] = rng.normal(0, 1, (N, n_y))
    mask = np.ones(n_y, bool); mask[sys.i_drv] = False; mask[sys.i_prx] = False
    for t in range(Tt - 1):
        ym = sys.step_mean(Y[:, t, :], U[:, t, :])
        eps = rng.normal(0, sigma_eps, N); zeta = rng.normal(0, sigma_eps, N)
        noise = rng.normal(0, sigma_e, (N, n_y))
        yn = ym.copy()
        yn[:, sys.i_drv] += eps
        yn[:, sys.i_prx] += rho * eps + np.sqrt(1 - rho ** 2) * zeta
        yn[:, mask] += noise[:, mask]
        Y[:, t + 1, :] = yn
    return Y[:, T_burn:, :], U[:, T_burn:, :]

# =============================================================================
# 5. Lift selector and per-method runners
# =============================================================================
def _lift_s5(variant, n_y, D, seed):
    if variant == 'singleton':
        blocks = [(k,) for k in range(n_y)]
    elif variant == 'pair':
        blocks = [(0, 1)] + [(k,) for k in range(2, n_y)]   # promote {driver, proxy}
    elif variant == 'global':
        blocks = [tuple(range(n_y))]                        # single all-variable mixing block
    else:
        raise ValueError(variant)
    return BlockRFF(blocks, n_y, D, sigma=CFG['lift_sigma'], seed=seed)

def _split_std(sys, rho, seed):
    Ytr, Utr = generate_s5(sys, CFG['N_train'], CFG['T'], CFG['T_burn'], rho,
                           CFG['sigma_u'], CFG['sigma_e'], seed=100 + seed, sigma_eps=CFG['sigma_eps'])
    Yte, Ute = generate_s5(sys, CFG['N_test'], CFG['T'], CFG['T_burn'], rho,
                           CFG['sigma_u'], CFG['sigma_e'], seed=900 + seed, sigma_eps=CFG['sigma_eps'])
    fY, fU = Ytr.reshape(-1, sys.n_y), Utr.reshape(-1, sys.n_u)
    mu_y, s_y = fY.mean(0), fY.std(0) + 1e-8
    mu_u, s_u = fU.mean(0), fU.std(0) + 1e-8
    return Ytr, Utr, Yte, Ute, mu_y, s_y, mu_u, s_u

def _eval_grid(sys, Yte, Ute, mu_y, s_y, mu_u, s_u):
    y0, useq, tgt, _ = make_windows_H(Yte, Ute, CFG['H'])
    sel = np.random.default_rng(RNG_EVAL).choice(y0.shape[0], size=min(1500, y0.shape[0]), replace=False)
    y0, useq, tgt = y0[sel], useq[sel], tgt[sel]
    return (y0, useq[:, 0, :], (y0 - mu_y) / s_y, (useq[:, 0, :] - mu_u) / s_u,
            (tgt[:, 0, :] - mu_y) / s_y)

def run_koopman(sys, rho, variant, seed):
    Ytr, Utr, Yte, Ute, mu_y, s_y, mu_u, s_u = _split_std(sys, rho, seed)
    lift = _lift_s5(variant, sys.n_y, CFG['D_BLOCK'], seed=500 + seed)
    Y0f, Uf, Yseqf, Ytf = make_windows_H(Ytr, Utr, CFG['H'])
    keep = np.random.default_rng(RNG_TRAIN).choice(Y0f.shape[0], size=min(20000, Y0f.shape[0]), replace=False)
    m = KoopmanEAC(lift.P, CFG['D_Z'], sys.n_y, sys.n_u, seed=11 + seed)
    m = train_eac(m, lift, Y0f[keep], Uf[keep], Yseqf[keep], Ytf[keep],
                  mu_y, s_y, mu_u, s_u, CFG, steps=250, bs=1280, lr=3e-3, seed=1)
    yraw, uraw, Ys0, Us0, tgt1 = _eval_grid(sys, Yte, Ute, mu_y, s_y, mu_u, s_u)
    G = gamma_block(m, lift, Ys0, Us0)
    Gt = to_std_state_jac(sys.jac_y(yraw, uraw), s_y)
    sm, sb = marginal_scale_std(sys, rho, s_y)
    return dict(nrmse=nrmse(predict1(m, lift, Ys0, Us0), tgt1),
                proxy=float(np.mean(np.abs(G[:, sys.i_tgt, sys.i_prx]))),
                driver=float(np.mean(np.abs(G[:, sys.i_tgt, sys.i_drv]))),
                sf1=signed_f1_mean(G, Gt), scale_mean=sm, scale_bound=sb)

def run_mlp(sys, rho, seed, attr='ig'):
    Ytr, Utr, Yte, Ute, mu_y, s_y, mu_u, s_u = _split_std(sys, rho, seed)
    Y0f, Uf, Yseqf, _ = make_windows_H(Ytr, Utr, CFG['H'])
    keep = np.random.default_rng(RNG_TRAIN).choice(Y0f.shape[0], size=min(20000, Y0f.shape[0]), replace=False)
    Xtr = np.concatenate([(Y0f[keep] - mu_y) / s_y, (Uf[keep, 0, :] - mu_u) / s_u], 1)
    Ttr = (Yseqf[keep, 0, :] - mu_y) / s_y
    mlp = train_mlp(MLP(sys.n_y + sys.n_u, sys.n_y, dh=64, seed=7 + seed), Xtr, Ttr, steps=300, seed=1)
    yraw, uraw, Ys0, Us0, tgt1 = _eval_grid(sys, Yte, Ute, mu_y, s_y, mu_u, s_u)
    X = np.concatenate([Ys0, Us0], 1)
    A = mlp_ig(mlp, X) if attr == 'ig' else mlp_jac(mlp, X)
    sm, sb = marginal_scale_std(sys, rho, s_y)
    Gt = to_std_state_jac(sys.jac_y(yraw, uraw), s_y)[:, :, :sys.n_y]
    return dict(nrmse=nrmse(mlp.pred(X), tgt1),
                proxy=float(np.mean(np.abs(A[:, sys.i_tgt, sys.i_prx]))),
                driver=float(np.mean(np.abs(A[:, sys.i_tgt, sys.i_drv]))),
                sf1=signed_f1_mean(A[:, :, :sys.n_y], Gt), scale_mean=sm, scale_bound=sb)

# =============================================================================
# 6. Sanity checks: analytic Jacobian, closed-form readout, induced correlation
# =============================================================================
c = CFG; n_y, n_u = c['n_y'], c['n_u']
rng0 = np.random.default_rng(RNG_DATA)
sys5 = S5System(n_y, n_u, rng0, a=c['a'], phi_self=c['phi_self'], phi_tgt=c['phi_tgt'])
Yg = rng0.normal(0, 1, (64, n_y)); Ug = rng0.normal(0, c['sigma_u'], (64, n_u))
e1 = 1e-6; Jfd = np.zeros((64, n_y, n_y))
for l in range(n_y):
    yp = Yg.copy(); yp[:, l] += e1; ym = Yg.copy(); ym[:, l] -= e1
    Jfd[:, :, l] = (sys5.step_mean(yp, Ug) - sys5.step_mean(ym, Ug)) / (2 * e1)
print("sanity: analytic jac_y vs FD  linf =", f"{np.abs(sys5.jac_y(Yg, Ug) - Jfd).max():.2e}")
lift_chk = _lift_s5('singleton', n_y, c['D_BLOCK'], seed=1)
m_chk = KoopmanEAC(lift_chk.P, c['D_Z'], n_y, n_u, seed=3)
Gb = gamma_block(m_chk, lift_chk, Yg[:20], Ug[:20]); Gfd = np.zeros((20, n_y, n_y))
for l in range(n_y):
    yp = Yg[:20].copy(); yp[:, l] += e1; ym = Yg[:20].copy(); ym[:, l] -= e1
    Gfd[:, :, l] = (predict1(m_chk, lift_chk, yp, Ug[:20]) - predict1(m_chk, lift_chk, ym, Ug[:20])) / (2 * e1)
print("sanity: closed-form gamma_block vs FD  linf =", f"{np.abs(Gb - Gfd).max():.2e}")
for rho in [0.0, 0.6, 0.98]:
    Yc, _ = generate_s5(sys5, 40, 400, 100, rho, c['sigma_u'], c['sigma_e'], seed=1, sigma_eps=c['sigma_eps'])
    f = Yc.reshape(-1, n_y)
    print(f"sanity: rho={rho:4.2f}  empirical corr(y_drv,y_prx) = {np.corrcoef(f[:,0], f[:,1])[0,1]:.3f}")

# =============================================================================
# 7. Sweep over all methods and seeds
# =============================================================================
METHODS = ['singleton', 'pair', 'global', 'mlp_grad', 'mlp_ig']
LABEL = {'singleton': 'Proposed (singleton)', 'pair': 'Proposed + pairs',
         'global': 'Global RFF + autograd', 'mlp_grad': 'MLP + gradient',
         'mlp_ig': 'MLP + integrated gradients'}
res = {v: {r: [] for r in RHO_GRID} for v in METHODS}
for v in tqdm(METHODS):
    for rho in RHO_GRID:
        for sd in tqdm(SEEDS):
            if v.startswith('mlp'):
                res[v][rho].append(run_mlp(sys5, rho, sd, attr='ig' if v.endswith('ig') else 'grad'))
            else:
                res[v][rho].append(run_koopman(sys5, rho, v, sd))

def mean(v, r, k): return float(np.mean([x[k] for x in res[v][r]]))
def std(v, r, k):  return float(np.std([x[k] for x in res[v][r]]))
best_nrmse = min(mean('singleton', r, 'nrmse') for r in RHO_GRID)

# =============================================================================
# 8. Tables: main-text headline and supplementary correlation table
# =============================================================================
print("\n=== tab:s5_headline  (proxy |Gamma_3,2|; band = matched to best nRMSE) ===")
hdr = f"{'method':28s}{'nRMSE':>8s}{'band':>6s}" + "".join(f"{'r='+str(r):>9s}" for r in RHO_GRID)
print(hdr)
for v in METHODS:
    nr = float(np.mean([mean(v, r, 'nrmse') for r in RHO_GRID]))
    band = 'yes' if nr <= TAU_BAND * best_nrmse else 'NO'
    print(f"{LABEL[v]:28s}{nr:8.3f}{band:>6s}" + "".join(f"{mean(v, r, 'proxy'):9.4f}" for r in RHO_GRID))

print("\n=== tab:s5_correlation  (proposed detail vs the bounded marginal scale) ===")
print(f"{'rho':>5s}{'nRMSE':>8s}{'|G32|sing':>10s}{'|G32|pair':>10s}"
      f"{'m.scale':>9s}{'ratio':>7s}{'SF1sing':>8s}{'SF1glob':>8s}")
for r in RHO_GRID:
    sc = mean('singleton', r, 'scale_mean')
    ratio = mean('singleton', r, 'proxy') / (sc + 1e-9)
    rtxt = '  n/a' if r == 0.0 else f'{ratio:7.3f}'
    print(f"{r:5.2f}{mean('singleton', r, 'nrmse'):8.3f}{mean('singleton', r, 'proxy'):10.4f}"
          f"{mean('pair', r, 'proxy'):10.4f}{sc:9.4f}{rtxt}"
          f"{mean('singleton', r, 'sf1'):8.3f}{mean('global', r, 'sf1'):8.3f}")

# =============================================================================
# 9. Figure: proxy leakage vs the bounded marginal scale
# =============================================================================
rr = np.array(RHO_GRID)
scale_mean = np.array([mean('singleton', r, 'scale_mean') for r in RHO_GRID])
scale_bnd = np.array([mean('singleton', r, 'scale_bound') for r in RHO_GRID])
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.8))
ax[0].fill_between(rr, 0, scale_bnd, color=PAL['floor'], alpha=0.12, label=r'admissible band $[0,\,(s_2/s_3)a]$')
ax[0].plot(rr, scale_mean, '--', color=PAL['bound'], lw=1.6, label=r'marginal scale $(s_2/s_3)a\rho\,\mathbb{E}[\mathrm{sech}^2 y_1]$')
sty = {'singleton': ('o-', PAL['sens'], 'singleton (proposed)'), 'pair': ('s-', PAL['aux'], 'promoted pair'),
       'mlp_ig': ('D-', PAL['mlp'], 'MLP + IG'), 'global': ('^-', PAL['pred'], 'global RFF (out of band)')}
for v, (mk, col, lab) in sty.items():
    ax[0].plot(rr, [mean(v, r, 'proxy') for r in RHO_GRID], mk, color=col, lw=2, mec='black', mew=0.6, label=lab)
ax[0].set_xlabel(r'proxy correlation $\rho$'); ax[0].set_ylabel(r'proxy $|\widehat\Gamma_{3,2}|$ (std.)')
ax[0].set_title('leakage under the bounded scale'); ax[0].legend(fontsize=8)
matched = {'singleton': ('o-', PAL['sens'], 'singleton (proposed)'),
           'pair':      ('s-', PAL['aux'], 'promoted pair'),
           'mlp_ig':    ('D-', PAL['mlp'], 'MLP + IG'),
           'mlp_grad':  ('^-', PAL['pred'], 'MLP + gradient')}
for v, (mk, col, lab) in matched.items():
    ax[1].plot(rr, [mean(v, r, 'proxy') for r in RHO_GRID], mk, color=col, lw=2, mec='black', mew=0.6, label=lab)
ax[1].set_ylim(0, 1.15 * max(mean(v, r, 'proxy') for v in matched for r in RHO_GRID))
ax[1].set_xlabel(r'proxy correlation $\rho$'); ax[1].set_ylabel(r'proxy $|\widehat\Gamma_{3,2}|$ (std.)')
ax[1].set_title('matched models: proposed leaks least'); ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig('figures/s5_leakage_scale.pdf'); fig.savefig('figures/s5_leakage_scale.png')
print("\nsaved: figures/s5_leakage_scale (.pdf/.png)")
print("=== S5 complete ===")

