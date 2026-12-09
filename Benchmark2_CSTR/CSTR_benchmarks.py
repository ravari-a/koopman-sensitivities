#!/usr/bin/env python
# coding: utf-8

# In[1]:


# %% ============================================================
# CELL 1 (CSTR) - Config
# ===============================================================
# ---- System / data (do-mpc CSTR: 4 states, 2 inputs) ----
N_TRAIN_RUNS    = 64
N_VAL_RUNS      = 16
T_RUN           = 200        # steps per run
DT              = 0.005      # h, matches the do-mpc notebook t_step
HORIZON_TRAIN   = 1
REGENERATE_DATA = False      # True forces a fresh simulation (ignores cache)

# ---- Control excitation (open-loop, for identifiability) ----
CTRL_F0 = 18.0;  CTRL_Q0 = -4500.0    # nominal operating controls
CTRL_DF = 8.0;   CTRL_DQ = 2500.0     # +/- perturbation amplitude
CTRL_DWELL = 10                       # steps each control level is held

# ---- Lift / model ----
LIFT_MODE      = 'lag_typed'
D_BLOCK        = 128
R              = 64
SIGMA          = 3.0         # sweep {2,3,4,6} to sharpen sensitivity structure
LEARNABLE_LIFT = False

# ---- Time-delay window ----
WINDOW_L     = 1             # CSTR is Markov; L=1 is the correct, identifiable choice
WINDOW_MODE  = 'gaussian'
WINDOW_TAU   = 2.0
LEARN_WINDOW = False

# ---- Training ----
EPOCHS        = 200
BATCH_SIZE    = 1024
LEARNING_RATE = 5e-4
ALPHA         = 1.0
BETA          = 0.02
GAMMA         = 0.0
WEIGHT_DECAY  = 1e-5
GRAD_CLIP     = 1.0
LOG_EVERY     = 5

# ---- GPU ----
USE_AMP          = True
USE_COMPILE      = False
KEEP_DATA_ON_GPU = True

# ---- Misc ----
SEED             = 0
OUT_PREFIX       = "koopman_cstr"
MAX_HORIZON_EVAL = 50


# In[ ]:


get_ipython().system('pip install casadi')


# In[3]:


# %% ============================================================
# CELL 2 — Imports & GPU setup
# ===============================================================
import math
from typing import Optional, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    print(f"GPU: {torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")
else:
    device = torch.device("cpu")
    print("No GPU detected — running on CPU (will be slow on full TEP).")

# Pick the AMP API that exists in this PyTorch version
if hasattr(torch.amp, "GradScaler"):
    # PyTorch >= 2.3: new unified API
    make_scaler = lambda enabled: torch.amp.GradScaler("cuda", enabled=enabled)
    autocast_ctx = lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)
else:
    # Older PyTorch: cuda-specific API
    make_scaler = lambda enabled: torch.cuda.amp.GradScaler(enabled=enabled)
    autocast_ctx = lambda: torch.cuda.amp.autocast(dtype=torch.bfloat16)

print(f"PyTorch {torch.__version__}")


# In[4]:


# %% ============================================================
# CELL 2b - Global plot style (applies to EVERY figure below)
# ===============================================================
import matplotlib as mpl
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 13, "font.family": "serif", "mathtext.fontset": "cm",
    "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 10,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "axes.grid": True,
    "grid.alpha": 0.3, "axes.axisbelow": True, "figure.dpi": 110,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
PAL = {"pred": "#7d2e46", "sens": "#14746f", "del": "#442e6b",
       "aux": "#9c4221", "bound": "#22223b", "floor": "#6b7280"}
print("global plot style set")


# In[5]:


# %% ============================================================
# CELL 3 — Per-variable cosine RFF lift
# ===============================================================
class PerVariableCosineRFFLift(nn.Module):
    """Per-variable cosine RFF lift.

    Each input variable is lifted independently:
        phi^ell(y[ell]) = (1/sqrt(d_block)) * cos(W[ell, :] * y[ell] + b[ell, :])
    The full lifted vector is the concatenation of these per-variable blocks:
        Phi(y) = [phi^0(y[0]); phi^1(y[1]); ...; phi^{n_y-1}(y[n_y-1])]

    Critically: the block at indices [ell*d_block : (ell+1)*d_block] depends
    ONLY on input variable ell. Variable identity is preserved in the
    lifted space, which makes the coefficient matrix downstream interpretable
    as a (n_y, n_y, d_block) tensor of variable-to-variable coefficient blocks.
    """

    def __init__(self, n_y, d_block, sigma=1.0, learnable=False, seed=0):
        super().__init__()
        self.n_y, self.d_block = n_y, d_block
        self.D = n_y * d_block                    # total lifted dimension
        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(seed)
        # W[ell, j] = random projection weight for feature j of input variable ell
        W = torch.randn(n_y, d_block, generator=gen) / sigma
        b = 2 * math.pi * torch.rand(n_y, d_block, generator=gen)
        if learnable:
            self.W = nn.Parameter(W); self.b = nn.Parameter(b)
        else:
            self.register_buffer("W", W); self.register_buffer("b", b)

    def forward(self, y):
        # y: (..., n_y)
        y_expanded = y.unsqueeze(-1)              # (..., n_y, 1)
        pre = y_expanded * self.W + self.b        # broadcasts to (..., n_y, d_block)
        phi = torch.cos(pre) / math.sqrt(self.d_block)
        # flatten the last two axes into the lifted dimension
        return phi.reshape(*phi.shape[:-2], self.D)



# %% ============================================================
# CELL 3b — Gaussian time-window lift
# ==============================================================

class GaussianTimeWindowLift(nn.Module):
    """Bundle a window of lifted past observations into a single D-dim vector.

    Convention:
      y_window has shape (..., L, n_y) in CHRONOLOGICAL order:
        y_window[..., 0,   :] is the OLDEST step  (y_{t-L+1})
        y_window[..., L-1, :] is the most recent  (y_t)

    Modes:
      'gaussian'  : Gaussian-kernel mean embedding in time.
                    w_k ∝ exp(-k²/(2τ²)),  k = lag from t.
                    This is the kernel interpretation of your RFF lift
                    composed with a Gaussian recency window — variable
                    identity preserved block-by-block.
      'hdc_tags'  : Per-lag ±1 binding hypervectors. Recoverable per-lag
                    info via unbinding (noise floor 1/√D ≈ 0.009 at D=12k).
      'mean'      : Uniform average. Equivalent to gaussian with τ → ∞.
    """
    def __init__(self, base_lift, window_size, mode='gaussian',
                 tau=2.0, learnable_weights=False, seed=0, add_constant=True):
        super().__init__()
        self.base_lift    = base_lift
        self.L            = window_size
        self.mode         = mode
        self.n_y          = base_lift.n_y
        self.d_block      = base_lift.d_block
        self.add_constant = add_constant
        self.D_state      = base_lift.D                    # n_y * d_block
        self.D            = self.D_state + (1 if add_constant else 0)

        if mode in ('gaussian', 'mean'):
            lags = torch.arange(window_size, dtype=torch.float32).flip(0)
            log_w = (-(lags ** 2) / (2.0 * tau ** 2) if mode == 'gaussian'
                     else torch.zeros(window_size))
            if learnable_weights and mode == 'gaussian':
                self.log_w = nn.Parameter(log_w)
            else:
                self.register_buffer('log_w', log_w)
        elif mode == 'hdc_tags':
            gen = torch.Generator().manual_seed(seed)
            tags = (torch.randint(0, 2, (window_size, self.D_state),
                                  generator=gen, dtype=torch.float32) * 2 - 1)
            self.register_buffer('tags', tags)
        else:
            raise ValueError(f"unknown mode: {mode}")

    @property
    def weights(self):
        if self.mode in ('gaussian', 'mean'):
            return F.softmax(self.log_w, dim=0).detach()
        return None

    def forward(self, y_window):
        phi_t = self.base_lift(y_window)                   # (..., L, D_state)
        if self.mode in ('gaussian', 'mean'):
            w = F.softmax(self.log_w, dim=0)
            extra = [1] * (phi_t.dim() - 2)
            out = (phi_t * w.view(*extra, -1, 1)).sum(dim=-2)
        else:
            out = (phi_t * self.tags).sum(dim=-2) / self.L
        if self.add_constant:
            out = torch.cat([out, out.new_ones(*out.shape[:-1], 1)], dim=-1)
        return out


# %% ============================================================
# CELL 3c — Lag-typed lift (concatenate per-lag per-variable blocks)
# ===============================================================
class LagTypedLift(nn.Module):
    """Concatenate per-step per-variable lifts across lags (no bundling).

    y_window: (..., L, n_y) in CHRONOLOGICAL order
        index 0   = oldest (y_{t-L+1})
        index L-1 = newest (y_t)

    Output ordering is lag-major (present first) then variable then feature:
        [ s=0 (present): phi^1(y_t), ..., phi^{n_y}(y_t);
          s=1:           phi^1(y_{t-1}), ...;
          ...
          s=L-1 (oldest) ]   in R^{L * n_y * d_block}
    so the (variable ell, lag s) block lives at
        [ s*n_y*D + ell*D : s*n_y*D + (ell+1)*D ],  D = d_block.
    Each block depends only on y_ell at one specific lag, so the encoder can
    learn edge-specific lag profiles (Proposition: bundling is the constrained
    case E = Etilde (w^T kron I)).
    """
    def __init__(self, base_lift, window_size, add_constant=True):
        super().__init__()
        self.base_lift    = base_lift
        self.L            = window_size
        self.n_y          = base_lift.n_y
        self.d_block      = base_lift.d_block
        self.D_base       = base_lift.D                    # n_y * d_block (one lag)
        self.add_constant = add_constant
        self.D_state      = window_size * base_lift.D      # L*n_y*d_block (state part)
        self.D            = self.D_state + (1 if add_constant else 0)
        self.mode         = 'lag_typed'

    def forward(self, y_window):
        phi = self.base_lift(y_window)                     # (..., L, n_y*d_block) chrono
        phi = phi.flip(-2)                                 # index 0 = present
        phi = phi.reshape(*phi.shape[:-2], self.D_state)
        if self.add_constant:
            phi = torch.cat([phi, phi.new_ones(*phi.shape[:-1], 1)], dim=-1)
        return phi


# In[6]:


# %% ============================================================
# CELL 4 (REVISED) — Controlled Koopman model (bundle OR lag-typed lift)
# ===============================================================
class BilinearKoopmanRFFControlModel(nn.Module):
    """y_{t+1} = C ((A_0 + sum_i u_i A_i) z_t), per-variable lift.
    lift_mode='bundle'    : GaussianTimeWindowLift (lag collapsed before E).
    lift_mode='lag_typed' : LagTypedLift (one block per (variable, lag)).
    """
    def __init__(self, n_y, n_u, d_block, r,
                 sigma=1.0, learnable_lift=False,
                 window=1, lift_mode='bundle',
                 window_mode='gaussian', window_tau=2.0, learnable_window=False,
                 init_A0_identity=True, A_perturb=0.01,
                 control_scale=0.01, seed=0):
        super().__init__()
        self.n_y, self.n_u, self.d_block, self.r = n_y, n_u, d_block, r
        self.window    = window
        self.lift_mode = lift_mode

        base_lift = PerVariableCosineRFFLift(n_y, d_block, sigma=sigma,
                                             learnable=learnable_lift, seed=seed)
        if lift_mode == 'lag_typed':
            self.lift = LagTypedLift(base_lift, window_size=window)
        elif lift_mode == 'bundle':
            self.lift = GaussianTimeWindowLift(
                base_lift, window_size=window, mode=window_mode,
                tau=window_tau, learnable_weights=learnable_window, seed=seed)
        else:
            raise ValueError(f"unknown lift_mode: {lift_mode}")

        self.D_enc = self.lift.D                 # n_y*d_block (bundle) or L*n_y*d_block (lag), +1 if constant
        self.D     = self.D_enc                  # kept for any code that reads model.D
        if r >= self.D_enc:
            raise ValueError(f"need r < D_enc = {self.D_enc}; got r={r}")

        self.E       = nn.Linear(self.D_enc, r, bias=False)
        self.A_stack = nn.Parameter(torch.zeros(n_u + 1, r, r))
        self.C       = nn.Linear(r, n_y, bias=False)

        if init_A0_identity:
            with torch.no_grad():
                self.A_stack[0].copy_(torch.eye(r) + A_perturb * torch.randn(r, r))
                self.A_stack[1:].mul_(control_scale)

    # ---- core maps (mode-agnostic) ----
    def encode(self, y_window):
        return self.E(self.lift(y_window))

    def step(self, z, u):
        u_aug = torch.cat([torch.ones_like(u[..., :1]), u], dim=-1)
        A_z = torch.einsum('ikj,bj->bik', self.A_stack, z)
        return (u_aug.unsqueeze(-1) * A_z).sum(dim=1)

    def decode(self, z):
        return self.C(z)

    def rollout(self, y_window, u_seq):
        z = self.encode(y_window)
        zs = []
        for l in range(u_seq.shape[1]):
            z = self.step(z, u_seq[:, l])
            zs.append(z)
        z_pred = torch.stack(zs, dim=1)
        y_pred = self.decode(z_pred.reshape(-1, self.r)).reshape(
            z_pred.shape[0], -1, self.n_y)
        return y_pred, z_pred

    def num_trainable(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ---- coefficient blocks ----
    def composite_beta(self, channel=0):
        with torch.no_grad():
            return self.C.weight @ self.A_stack[channel] @ self.E.weight   # (n_y, D_enc)

    def beta_blocks(self, channel=0):
        beta = self.composite_beta(channel)                # (n_y, D_enc)
        if getattr(self.lift, 'add_constant', False):
            beta = beta[:, :self.lift.D_state]             # drop constant column
        if self.lift_mode == 'lag_typed':
            return beta.reshape(self.n_y, self.window, self.n_y, self.d_block)
        return beta.reshape(self.n_y, self.n_y, self.d_block)               # (j, ell, k)

    def typed_influence_matrix(self, norm="l2", channel=0, per_lag=False):
        blocks = self.beta_blocks(channel)
        if self.lift_mode == 'lag_typed':
            if norm == "l2":
                per = blocks.norm(dim=-1)                      # (n_y, L, n_y)
                return per if per_lag else per.norm(dim=1)     # Frobenius over (lag, feature)
            if norm == "l1":
                per = blocks.abs().sum(dim=-1)
                return per if per_lag else per.sum(dim=1)
            raise ValueError(f"unknown norm: {norm}")
        if norm == "l2": return blocks.norm(dim=-1)
        if norm == "l1": return blocks.abs().sum(dim=-1)
        raise ValueError(f"unknown norm: {norm}")

    # ---- Jacobian / influence ----
    def _blocks_to_jacobian(self, blocks, y_star, per_lag=False):
        """blocks: (n_y, n_y, d_block) bundle, or (n_y, L, n_y, d_block) lag-typed.
        y_star: (n_y,) broadcast over lags, or (L, n_y) with s=0 = present."""
        base = self.lift.base_lift
        W, b = base.W, base.b                                  # (n_y, d_block)
        if self.lift_mode == 'lag_typed':
            L  = self.window
            ys = y_star.to(W.dtype).to(W.device)
            y_win = ys.unsqueeze(0).expand(L, -1) if ys.dim() == 1 else ys   # (L, n_y)
            yv = y_win.unsqueeze(-1)                            # (L, n_y, 1)
            factor = W.unsqueeze(0) * torch.sin(yv * W.unsqueeze(0) + b.unsqueeze(0))  # (L,n_y,d_block)
            Gamma = -(blocks * factor.unsqueeze(0)).sum(dim=-1) / math.sqrt(self.d_block)  # (n_y, L, n_y)
            return Gamma if per_lag else Gamma.sum(dim=1)      # (n_y,L,n_y) (j,s,ell) or (n_y,n_y)
        y = y_star.to(W.dtype).to(W.device).unsqueeze(-1)      # (n_y, 1)
        factor = W * torch.sin(y * W + b)                      # (n_y, d_block)
        return -(blocks * factor.unsqueeze(0)).sum(dim=-1) / math.sqrt(self.d_block)

    def jacobian_influence_matrix(self, y_star, u_star=None, channel=None, per_lag=False):
        """I[j, ell] = d yhat_j / d y_ell at (y_star, u_star).
        lag_typed: per_lag=False sums over lags (matches broadcast finite-difference);
                   per_lag=True returns Gamma_s[j, ell] of shape (n_y, L, n_y)."""
        if channel is not None:
            blocks = self.beta_blocks(channel=channel)
        else:
            if u_star is None:
                u_star = torch.zeros(self.n_u, device=self.A_stack.device,
                                     dtype=self.A_stack.dtype)
            u_aug = torch.cat([torch.ones_like(u_star[..., :1]), u_star])
            A_u = torch.einsum('i,ikj->kj', u_aug, self.A_stack)
            beta = self.C.weight @ A_u @ self.E.weight
            if getattr(self.lift, 'add_constant', False):
                beta = beta[:, :self.lift.D_state]         # drop constant column
            blocks = (beta.reshape(self.n_y, self.window, self.n_y, self.d_block)
                      if self.lift_mode == 'lag_typed'
                      else beta.reshape(self.n_y, self.n_y, self.d_block))
        return self._blocks_to_jacobian(blocks, y_star, per_lag=per_lag)

    # ---- multi-step latent operator M^(H) = C A(u_{t+H-1}) ... A(u_t) E ----
    def _A_of_u(self, u):
        """A(u) = A_0 + sum_i u_i A_i, for a single u vector (n_u,)."""
        u_aug = torch.cat([torch.ones_like(u[..., :1]), u])          # (n_u+1,)
        return torch.einsum('i,ikj->kj', u_aug, self.A_stack)         # (r, r)

    def composite_M(self, u_seq):
        """M^(H) = C A(u_{H-1}) ... A(u_0) E, ordered product along the horizon.
        u_seq: (H, n_u).  Returns (n_y, D_enc)."""
        with torch.no_grad():
            r = self.r
            prod = torch.eye(r, device=self.A_stack.device, dtype=self.A_stack.dtype)
            for h in range(u_seq.shape[0]):                           # A(u_0) first, on the right
                prod = self._A_of_u(u_seq[h]) @ prod
            return self.C.weight @ prod @ self.E.weight               # (n_y, D_enc)

    def gamma_H_latent(self, y_star, u_seq, per_lag=False):
        """Object 1: multi-step state sensitivity via the latent rollout.
        Gamma^(H)[j,ell] = M^(H)_{j,(ell,s)} g^ell(y_ell), summed over lags unless per_lag.
        y_star: (n_y,) broadcast over lags, or (L, n_y) with s=0 = present.
        u_seq:  (H, n_u).  Returns (n_y, n_y), or (n_y, L, n_y) if per_lag."""
        beta = self.composite_M(u_seq)                               # (n_y, D_enc)
        if getattr(self.lift, 'add_constant', False):
            beta = beta[:, :self.lift.D_state]                       # drop constant column
        blocks = (beta.reshape(self.n_y, self.window, self.n_y, self.d_block)
                  if self.lift_mode == 'lag_typed'
                  else beta.reshape(self.n_y, self.n_y, self.d_block))
        return self._blocks_to_jacobian(blocks, y_star, per_lag=per_lag)

    def gamma_H_reencoded(self, y0_ctx, u_seq):
        """Object 2: re-encoded composed H-step Jacobian (Remark 'Two multi-step
        sensitivities'). Decode -> re-encode at each step, multiply the per-step
        one-step Jacobians evaluated along the model's own predicted trajectory.

        y0_ctx: (L, n_y) initial context window (s=0 = present), standardized.
        u_seq:  (H, n_u).  Returns (n_y, n_y) = J(yhat_{H-1}) ... J(yhat_0).

        For L>1 the one-step Jacobian J(yhat) already sums over lag blocks (via
        jacobian_influence_matrix at a broadcast state), i.e. the perturbation is
        applied coherently to all lags of the re-encoded prediction. This matches
        the steady-state convention used elsewhere; the exact companion-matrix
        product of the remark is only needed if you want per-lag resolution."""
        H = u_seq.shape[0]
        y_win = y0_ctx.clone()                                       # (L, n_y)
        Jprod = None
        for h in range(H):
            u_h = u_seq[h]
            # one-step Jacobian J(yhat)[j,ell] = beta_{j,ell}(u_h) g^ell, at current state
            y_state = y_win[-1] if y_win.dim() == 2 else y_win        # present step
            J = self.jacobian_influence_matrix(y_state, u_star=u_h)   # (n_y, n_y)
            Jprod = J if Jprod is None else J @ Jprod                 # left-multiply: J_h ... J_0
            # advance one step: predict yhat_{h+1}, slide the window
            with torch.no_grad():
                z = self.encode(y_win.unsqueeze(0))                  # (1, r)
                z = self.step(z, u_h.unsqueeze(0))
                y_next = self.decode(z).squeeze(0)                   # (n_y,)
            if y_win.dim() == 2 and self.window > 1:
                y_win = torch.cat([y_win[1:], y_next.unsqueeze(0)], dim=0)
            else:
                y_win = y_next.unsqueeze(0).expand(self.window, -1).contiguous()
        return Jprod


# In[7]:


# %% ============================================================
# CELL 5 (REVISED) — Loss (bundle OR lag-typed)
# ===============================================================
def koopman_bilinear_windowed_loss(model, Y_ctx, Y_tgt, U_tgt,
                                    alpha=1.0, beta=1.0, gamma=0.0):
    B, L, n_y = Y_ctx.shape
    H = Y_tgt.shape[1]
    r = model.r

    z0 = model.encode(Y_ctx)                                   # (B, r)
    z = z0
    z_pred_list = []
    for h in range(H):
        z = model.step(z, U_tgt[:, h])
        z_pred_list.append(z)
    z_pred = torch.stack(z_pred_list, dim=1)                   # (B, H, r)

    Y_full  = torch.cat([Y_ctx, Y_tgt], dim=1)                 # (B, L+H, n_y)
    phi_seq = model.lift.base_lift(Y_full)                     # (B, L+H, n_y*d_block)
    phi_unf = phi_seq.unfold(dimension=1, size=L, step=1)      # (B, H+1, D_base, L)

    if model.lift_mode == 'lag_typed':
        cat = phi_unf.flip(-1).permute(0, 1, 3, 2).reshape(B, H + 1, model.lift.D_state)
        if getattr(model.lift, 'add_constant', False):
            cat = torch.cat([cat, cat.new_ones(B, H + 1, 1)], dim=-1)
        z_true_all = model.E(cat)
    elif model.lift.mode in ('gaussian', 'mean'):
        w = F.softmax(model.lift.log_w, dim=0)
        bundled = torch.einsum('bhdl,l->bhd', phi_unf, w)
        if getattr(model.lift, 'add_constant', False):
            bundled = torch.cat([bundled, bundled.new_ones(B, H + 1, 1)], dim=-1)
        z_true_all = model.E(bundled)
    else:  # hdc_tags
        bundled = torch.einsum('bhdl,ld->bhd', phi_unf, model.lift.tags) / L
        if getattr(model.lift, 'add_constant', False):
            bundled = torch.cat([bundled, bundled.new_ones(B, H + 1, 1)], dim=-1)
        z_true_all = model.E(bundled)

    z_true = z_true_all[:, 1:]                                 # (B, H, r)

    y_pred = model.decode(z_pred.reshape(B * H, r)).reshape(B, H, n_y)
    pred_loss = F.mse_loss(y_pred, Y_tgt)
    lin_loss  = F.mse_loss(z_pred, z_true)
    total     = alpha * pred_loss + beta * lin_loss
    recon_loss = Y_ctx.new_zeros(())
    if gamma > 0:
        y_recon    = model.decode(z0)
        recon_loss = F.mse_loss(y_recon, Y_ctx[:, -1])
        total      = total + gamma * recon_loss

    return total, {"pred": pred_loss.detach(),
                   "lin":  lin_loss.detach(),
                   "recon": recon_loss.detach()}


# In[8]:


# %% ============================================================
# CELL 6 (CSTR) - Generate / cache CSTR data + exact CasADi ground truth
# ===============================================================
# Replaces the TEP .RData loader. One CasADi one-step map F_step(x,u)->x_next
# (cvodes, ZOH on u) both generates the data and supplies exact AD Jacobians
# of the SAME map (self-consistent ground truth, physical units):
#     cstr_Jx(x,u) = d x_{t+1}/d x_t   (n_y x n_y)
#     cstr_Ju(x,u) = d x_{t+1}/d u_t   (n_y x n_u)
# LAMBDA_SUPPORT is the analytic sparse control pattern from d f/d u:
#     F -> {C_a, C_b, T_R},   Q_dot -> {T_K}.
# Excited open-loop controls avoid the closed-loop regulation that would
# hide control sensitivity. Raw (unstandardized) trajectories are cached;
# CELL 7 does the standardization (the appendix formula).
# ===============================================================
import os, numpy as np, casadi as ca

STATE_NAMES = ["C_a", "C_b", "T_R", "T_K"]
INPUT_NAMES = ["F", "Q_dot"]

# ---- CSTR parameters (identical to the attached do-mpc notebook) ----
K0_ab=1.287e12; K0_bc=1.287e12; K0_ad=9.043e9
E_A_ab=9758.3;  E_A_bc=9758.3;  E_A_ad=8560.0
H_R_ab=4.2;     H_R_bc=-11.0;   H_R_ad=-41.85
Rou=0.9342; Cp=3.01; Cp_k=2.0; A_R=0.215; V_R=10.01
m_k=5.0; T_in=130.0; K_w=4032.0; C_A0=(5.7+4.5)/2.0
ALPHA_P=1.0; BETA_P=1.0                      # nominal uncertain params (p_fun)

def _cstr_rhs(x, u):
    C_a, C_b, T_R, T_K = x[0], x[1], x[2], x[3]
    F, Q_dot = u[0], u[1]
    K_1 = BETA_P * K0_ab * ca.exp(-E_A_ab / (T_R + 273.15))
    K_2 =           K0_bc * ca.exp(-E_A_bc / (T_R + 273.15))
    K_3 =           K0_ad * ca.exp(-ALPHA_P * E_A_ad / (T_R + 273.15))
    T_dif = T_R - T_K
    dC_a = F * (C_A0 - C_a) - K_1 * C_a - K_3 * C_a**2
    dC_b = -F * C_b + K_1 * C_a - K_2 * C_b
    dT_R = ((K_1*C_a*H_R_ab + K_2*C_b*H_R_bc + K_3*C_a**2*H_R_ad) / (-Rou*Cp)
            + F * (T_in - T_R) + (K_w*A_R*(-T_dif)) / (Rou*Cp*V_R))
    dT_K = (Q_dot + K_w*A_R*T_dif) / (m_k*Cp_k)
    return ca.vertcat(dC_a, dC_b, dT_R, dT_K)

# ---- one-step map + exact AD Jacobians (built once) ----
_x = ca.SX.sym("x", 4); _u = ca.SX.sym("u", 2)
_dae  = {"x": _x, "p": _u, "ode": _cstr_rhs(_x, _u)}
_opts = {"abstol": 1e-10, "reltol": 1e-10}
try:
    _intg = ca.integrator("cstr_intg", "cvodes", _dae, 0.0, DT, _opts)   # CasADi >= 3.6
except Exception:
    _o = dict(_opts); _o["tf"] = DT
    _intg = ca.integrator("cstr_intg", "cvodes", _dae, _o)               # legacy API
_x_next = _intg(x0=_x, p=_u)["xf"]
cstr_F_step = ca.Function("cstr_F_step", [_x, _u], [_x_next])
cstr_Jx = ca.Function("cstr_Jx", [_x, _u], [ca.jacobian(_x_next, _x)])
cstr_Ju = ca.Function("cstr_Ju", [_x, _u], [ca.jacobian(_x_next, _u)])

# ---- analytic sparse support of the continuous control field d f/d u ----
_Ju_c = ca.Function("Ju_c", [_x, _u], [ca.jacobian(_cstr_rhs(_x, _u), _u)])
_msk = np.zeros((4, 2)); _rr = np.random.default_rng(0)
for _ in range(8):
    _xx = _rr.uniform([0.3, 0.3, 115, 115], [1.3, 1.3, 138, 138])
    _uu = _rr.uniform([5, -8500], [100, 0])
    _msk += np.abs(np.array(_Ju_c(_xx, _uu)))
LAMBDA_SUPPORT = (_msk > 0).astype(np.int8)                              # (n_y, n_u)
print("Analytic Lambda support (rows=state, cols=[F, Q_dot]):")
for _j, _s in enumerate(STATE_NAMES):
    print(f"  {_s:>4}: {LAMBDA_SUPPORT[_j].tolist()}")

CACHE_PATH = f"{OUT_PREFIX}_data.npz"

def _simulate_run(x0, U_seq):
    T = U_seq.shape[0]
    X = np.empty((T + 1, 4), dtype=np.float64); X[0] = x0
    for t in range(T):
        X[t + 1] = np.array(cstr_F_step(X[t], U_seq[t])).ravel()
        if not np.isfinite(X[t + 1]).all():
            return X[: t + 1]                    # truncate at blow-up
    return X

def _make_controls(rng, T, dwell, F0, Q0, dF, dQ):
    U = np.empty((T, 2), dtype=np.float64); t = 0
    while t < T:
        seg = min(dwell, T - t)
        f = np.clip(F0 + rng.uniform(-dF, dF), 5.0, 100.0)
        q = np.clip(Q0 + rng.uniform(-dQ, dQ), -8500.0, 0.0)
        U[t:t + seg] = (f, q); t += seg
    return U

def _generate(n_runs, rng):
    Y_list, U_list = [], []
    x0_nom = np.array([0.8, 0.5, 134.14, 130.0]); made = 0
    while made < n_runs:
        x0 = np.clip(x0_nom + rng.normal(0, [0.15, 0.15, 4.0, 4.0]),
                     [0.3, 0.3, 115.0, 115.0], [1.3, 1.3, 138.0, 138.0])
        amp = 1.0; X = None; U_seq = None
        for _try in range(6):
            U_seq = _make_controls(rng, T_RUN, CTRL_DWELL,
                                   CTRL_F0, CTRL_Q0, CTRL_DF * amp, CTRL_DQ * amp)
            X = _simulate_run(x0, U_seq)
            ok = (X.shape[0] >= WINDOW_L + HORIZON_TRAIN + 2
                  and np.isfinite(X).all()
                  and (X[:, 2].max() < 300) and (X[:, 2].min() > 40))
            if ok:
                break
            amp *= 0.5                            # anneal excitation if unstable
        if X.shape[0] < WINDOW_L + HORIZON_TRAIN + 2:
            continue                              # unusable IC, resample
        Tv = X.shape[0] - 1
        Y = X[:Tv + 1].astype(np.float32)                              # y_0 .. y_Tv
        U = np.vstack([U_seq[:Tv], U_seq[Tv - 1:Tv]]).astype(np.float32)  # aligned, same length
        Y_list.append(Y); U_list.append(U); made += 1
    return Y_list, U_list

_meta = dict(dt=DT, T=T_RUN, ntr=N_TRAIN_RUNS, nva=N_VAL_RUNS,
             f0=CTRL_F0, q0=CTRL_Q0, df=CTRL_DF, dq=CTRL_DQ,
             dwell=CTRL_DWELL, seed=SEED)

def _save(path, Ytr, Utr, Yva, Uva):
    packed = {"meta": np.array(str(_meta))}
    for tag, lst in [("Ytr", Ytr), ("Utr", Utr), ("Yva", Yva), ("Uva", Uva)]:
        packed[f"{tag}_n"] = np.array(len(lst))
        for i, a in enumerate(lst):
            packed[f"{tag}_{i}"] = a
    np.savez_compressed(path, **packed)

def _load(path):
    z = np.load(path, allow_pickle=True)
    if str(z["meta"]) != str(_meta):
        return None                               # stale cache, config changed
    out = []
    for tag in ("Ytr", "Utr", "Yva", "Uva"):
        n = int(z[f"{tag}_n"]); out.append([z[f"{tag}_{i}"] for i in range(n)])
    return out

_data = None if REGENERATE_DATA else (_load(CACHE_PATH) if os.path.exists(CACHE_PATH) else None)
if _data is None:
    print("Generating CSTR data ...")
    _rng = np.random.default_rng(SEED)
    Y_tr_list, U_tr_list = _generate(N_TRAIN_RUNS, _rng)
    Y_va_list, U_va_list = _generate(N_VAL_RUNS, _rng)
    _save(CACHE_PATH, Y_tr_list, U_tr_list, Y_va_list, U_va_list)
    print(f"  saved cache -> {CACHE_PATH}")
else:
    Y_tr_list, U_tr_list, Y_va_list, U_va_list = _data
    print(f"Loaded cached CSTR data from {CACHE_PATH}")

print(f"  train runs = {len(Y_tr_list)}, val runs = {len(Y_va_list)}")
print(f"  per-run shapes:  Y={Y_tr_list[0].shape}   U={U_tr_list[0].shape}")


# In[9]:


# %% ============================================================
# CELL 7 — Standardize using train stats only
# ===============================================================
Y_train_cat = np.concatenate(Y_tr_list, axis=0)
U_train_cat = np.concatenate(U_tr_list, axis=0)
mu_y = Y_train_cat.mean(0); sd_y = Y_train_cat.std(0) + 1e-8
mu_u = U_train_cat.mean(0); sd_u = U_train_cat.std(0) + 1e-8

normalize = lambda lst, mu, sd: [((a - mu) / sd).astype(np.float32) for a in lst]
Y_tr_list = normalize(Y_tr_list, mu_y, sd_y)
Y_va_list = normalize(Y_va_list, mu_y, sd_y)
U_tr_list = normalize(U_tr_list, mu_u, sd_u)
U_va_list = normalize(U_va_list, mu_u, sd_u)
print("standardized using train statistics")


# In[10]:


# %% ============================================================
# CELL 8 — Build sliding windows (within-run only)
# ===============================================================
def build_windows_with_context(Y_list, U_list, L, H):
    Y_ctx_l, Y_tgt_l, U_tgt_l = [], [], []
    for Y, U in zip(Y_list, U_list):
        T = Y.shape[0]
        if T < L + H:
            continue
        for t in range(L - 1, T - H):
            Y_ctx_l.append(Y[t - L + 1 : t + 1])
            Y_tgt_l.append(Y[t + 1     : t + 1 + H])
            U_tgt_l.append(U[t         : t + H])
    return np.stack(Y_ctx_l), np.stack(Y_tgt_l), np.stack(U_tgt_l)

Y_tr_ctx, Y_tr_tgt, U_tr_tgt = build_windows_with_context(
    Y_tr_list, U_tr_list, WINDOW_L, HORIZON_TRAIN)
Y_va_ctx, Y_va_tgt, U_va_tgt = build_windows_with_context(
    Y_va_list, U_va_list, WINDOW_L, HORIZON_TRAIN)

print(f"train:  Y_ctx {Y_tr_ctx.shape}   Y_tgt {Y_tr_tgt.shape}   U_tgt {U_tr_tgt.shape}")
print(f"val:    Y_ctx {Y_va_ctx.shape}   Y_tgt {Y_va_tgt.shape}   U_tgt {U_va_tgt.shape}")


# In[11]:


# %% ============================================================
# CELL 9 — Move data to GPU (once)
# ===============================================================
train_Yctx = torch.from_numpy(Y_tr_ctx); train_Ytgt = torch.from_numpy(Y_tr_tgt); train_Utgt = torch.from_numpy(U_tr_tgt)
val_Yctx   = torch.from_numpy(Y_va_ctx); val_Ytgt   = torch.from_numpy(Y_va_tgt); val_Utgt   = torch.from_numpy(U_va_tgt)

all_t = [train_Yctx, train_Ytgt, train_Utgt, val_Yctx, val_Ytgt, val_Utgt]
total_mb = sum(t.element_size() * t.numel() for t in all_t) / 1e6
on_gpu = False
if KEEP_DATA_ON_GPU and device.type == "cuda" and total_mb < 4000:
    train_Yctx = train_Yctx.to(device); train_Ytgt = train_Ytgt.to(device); train_Utgt = train_Utgt.to(device)
    val_Yctx   = val_Yctx.to(device);   val_Ytgt   = val_Ytgt.to(device);   val_Utgt   = val_Utgt.to(device)
    on_gpu = True
    print(f"moved {total_mb:.1f} MB onto GPU")
else:
    print(f"keeping {total_mb:.1f} MB on CPU; will move per-batch")

# Persistence baseline:  predict y_{t+h} = y_t (last context step) for ALL h
y_last_ctx = val_Yctx[:, -1:]                                          # (N, 1, n_y)
persistence_mse_val = float(((val_Ytgt - y_last_ctx) ** 2).mean())     # avg over (N,H,n_y)
mean_mse_val        = float((val_Ytgt ** 2).mean())                    # zero-mean baseline

print(f"Persistence baseline (y_t+h = y_t, all h): {persistence_mse_val:.4e}")
print(f"Constant-mean baseline:                    {mean_mse_val:.4e}")
print(f"Must beat {persistence_mse_val:.4e} to be useful.")


# In[12]:


# %% ============================================================
# CELL 10 (REVISED) — Build the model
# ===============================================================
n_y = Y_tr_ctx.shape[2]
n_u = U_tr_tgt.shape[2]
model = BilinearKoopmanRFFControlModel(
    n_y=n_y, n_u=n_u, d_block=D_BLOCK, r=R,
    sigma=SIGMA, learnable_lift=LEARNABLE_LIFT,
    window=WINDOW_L, lift_mode=LIFT_MODE,
    window_mode=WINDOW_MODE, window_tau=WINDOW_TAU,
    learnable_window=LEARN_WINDOW, seed=SEED,
).to(device)
print(f"Model: n_y={n_y}, n_u={n_u}, d_block={D_BLOCK}, r={R}")
print(f"  lift_mode = {LIFT_MODE}, L = {WINDOW_L}")
print(f"  D_enc (E input dim) = {model.D_enc:,}   (E params = {model.D_enc*R:,})")
print(f"  trainable params: {model.num_trainable():,}")
print(f"  bilinear A-stack (A_0..A_{n_u}): {(n_u+1)*R*R:,} params  ((n_u+1)*r^2)")

if USE_COMPILE and hasattr(torch, "compile"):
    try:
        model = torch.compile(model, mode="reduce-overhead")
        print("torch.compile enabled")
    except Exception as e:
        print(f"torch.compile failed: {e}")


# In[13]:


# %% ============================================================
# CELL 11 — Training loop
# ===============================================================
opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)
scaler = make_scaler(enabled=(USE_AMP and device.type == "cuda"))
history = {"train": [], "val": []}

print(f"\nReference baselines (val, z-scored):")
print(f"  persistence  MSE = {persistence_mse_val:.4f}")
print(f"  constant-mean MSE = {mean_mse_val:.4f}")
print(f"  persistence R²    = {1 - persistence_mse_val/mean_mse_val:+.3f}\n")


def run_one_batch(yb_ctx, yb_tgt, ub_tgt, train_mode):
    if train_mode:
        opt.zero_grad(set_to_none=True)
    if USE_AMP and yb_ctx.device.type == "cuda":
        with autocast_ctx():
            loss, parts = koopman_bilinear_windowed_loss(
                model, yb_ctx, yb_tgt, ub_tgt, ALPHA, BETA, GAMMA)
    else:
        loss, parts = koopman_bilinear_windowed_loss(
            model, yb_ctx, yb_tgt, ub_tgt, ALPHA, BETA, GAMMA)

    if train_mode:
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt); scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        # Spectral projection on A_0 (autonomous part) to keep latent stable
        with torch.no_grad():
            A_stack = (model.A_stack if hasattr(model, "A_stack")
                       else model._orig_mod.A_stack)
            # cap A_0 at 0.99 (autonomous stability)
            sn0 = torch.linalg.matrix_norm(A_stack[0], ord=2)
            if sn0 > 0.99:
                A_stack[0].mul_(0.99 / sn0)
            # control operators left free (cap 1.0): DIAG-1 showed 0.30 clipped A_i
            for i in range(1, A_stack.shape[0]):
                sni = torch.linalg.matrix_norm(A_stack[i], ord=2)
                if sni > 1.0:
                    A_stack[i].mul_(1.0 / sni)
    return loss.item(), {k: v.item() for k, v in parts.items()}


def epoch_pass(Yctx, Ytgt, Utgt, train_mode, batch_size):
    model.train() if train_mode else model.eval()
    N = Yctx.shape[0]
    perm = (torch.randperm(N, device=Yctx.device) if train_mode
            else torch.arange(N, device=Yctx.device))
    running = {"total":0.0,"pred":0.0,"lin":0.0,"recon":0.0,"n":0}
    ctx = torch.enable_grad() if train_mode else torch.no_grad()
    with ctx:
        end = N - (batch_size if train_mode else 0)
        for s in range(0, end, batch_size):
            idx = perm[s:s+batch_size]
            yb_ctx = Yctx[idx] if on_gpu else Yctx[idx].to(device, non_blocking=True)
            yb_tgt = Ytgt[idx] if on_gpu else Ytgt[idx].to(device, non_blocking=True)
            ub_tgt = Utgt[idx] if on_gpu else Utgt[idx].to(device, non_blocking=True)
            loss_val, parts = run_one_batch(yb_ctx, yb_tgt, ub_tgt, train_mode)
            bs = yb_ctx.size(0)
            running["total"] += loss_val * bs
            for k in ("pred","lin","recon"):
                running[k] += parts[k] * bs
            running["n"] += bs
    return {k: running[k]/max(running["n"],1) for k in ("total","pred","lin","recon")}


def derived_metrics(d):
    d["R2"]                = 1.0 - d["pred"] / mean_mse_val
    d["vs_persistence_pct"] = 100.0 * (persistence_mse_val - d["pred"]) / persistence_mse_val
    return d


print(f"{'ep':>4}  {'train_pred':>10}  {'val_pred':>10}  "
      f"{'val_R2':>7}  {'vs_pers':>8}  {'val_lin':>10}")

best_val, best_ep, best_state = float("inf"), 0, None
for ep in range(1, EPOCHS + 1):
    tr = derived_metrics(epoch_pass(train_Yctx, train_Ytgt, train_Utgt, True,  BATCH_SIZE))
    va = derived_metrics(epoch_pass(val_Yctx,   val_Ytgt,   val_Utgt,   False, BATCH_SIZE * 2))
    history["train"].append(tr); history["val"].append(va)
    if va["pred"] < best_val:
        best_val, best_ep = va["pred"], ep
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if ep == 1 or ep == EPOCHS or ep % LOG_EVERY == 0:
        mk = "*" if ep == best_ep else " "
        print(f"{ep:>4}{mk} {tr['pred']:>10.4f}  {va['pred']:>10.4f}  "
              f"{va['R2']:>+7.3f}  {va['vs_persistence_pct']:>+7.2f}%  {va['lin']:>10.4e}")
    scheduler.step()

if best_state is not None:
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    print(f"restored best-val checkpoint (epoch {best_ep})")
print(f"\nBest val pred MSE:  {best_val:.4f} at epoch {best_ep}")
print(f"R² = {1 - best_val/mean_mse_val:+.3f},  "
      f"{100*(persistence_mse_val-best_val)/persistence_mse_val:+.2f}% vs. persistence")


# In[14]:


# %% ============================================================
# CELL 12 — Save checkpoint (model weights + standardization stats)
# ===============================================================
torch.save({
    "model_state": model.state_dict(),
    "config": dict(n_y=n_y, n_u=n_u, d_block=D_BLOCK, r=R, sigma=SIGMA,
                   lift_mode=LIFT_MODE, window=WINDOW_L),
    "stats": {"mu_y": mu_y, "sd_y": sd_y, "mu_u": mu_u, "sd_u": sd_u},
    "history": history,
}, f"{OUT_PREFIX}.pt")
print(f"Saved checkpoint: {OUT_PREFIX}.pt")


# In[15]:


# %% ============================================================
# CELL 13 — Multi-step horizon curve on val
# ===============================================================
@torch.no_grad()
def horizon_curve(model, Y_list, U_list, max_horizon, device, L=WINDOW_L):
    model.eval()
    sums, counts = np.zeros(max_horizon), 0
    for Y, U in zip(Y_list, U_list):
        T = Y.shape[0]
        if T < L + max_horizon:
            continue
        S = T - max_horizon - L + 1
        Y_t = torch.from_numpy(Y).to(device)
        U_t = torch.from_numpy(U).to(device)
        # Sliding context windows, view-only (no copy)
        Yctx  = Y_t.unfold(0, L, 1).permute(0, 2, 1)[:S]                 # (S, L, n_y)
        u_seq = U_t.unfold(0, max_horizon, 1).permute(0, 2, 1)[L-1:L-1+S] # (S, max_h, n_u)
        y_pred, _ = model.rollout(Yctx, u_seq)                            # (S, max_h, n_y)
        for l in range(max_horizon):
            y_true = Y_t[L+l : L+l+S]
            sums[l] += float(F.mse_loss(y_pred[:, l], y_true).item()) * S
        counts += S
    return sums / max(counts, 1)

h_curve = horizon_curve(model, Y_va_list, U_va_list, MAX_HORIZON_EVAL, device)
print("Multi-step prediction error on val (z-scored MSE):")
for l in (1, 2, 5, 10, 20, 30, 50):
    if l <= MAX_HORIZON_EVAL:
        print(f"  horizon={l:2d}  mse={h_curve[l-1]:.4e}")



# In[16]:


# %% ============================================================
# CELL 14 — Plots
# ===============================================================
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

ax = axes[0, 0]
for split, ls in [("train","-"), ("val","--")]:
    ax.plot([m["pred"] for m in history[split]], ls, label=f"{split} pred")
    ax.plot([m["lin"]  for m in history[split]], ls, alpha=0.5, label=f"{split} lin")
ax.axhline(persistence_mse_val, color="grey", ls=":", lw=1, label="persistence MSE")
ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("MSE (z-scored)")
ax.set_title("Loss components"); ax.legend(fontsize=8, loc="best")

ax = axes[0, 1]
ax.plot([m["R2"] for m in history["train"]], "-",  label="train R²")
ax.plot([m["R2"] for m in history["val"]],   "--", label="val R²")
ax.axhline(1 - persistence_mse_val/mean_mse_val, color="grey", ls=":",
           lw=1, label="persistence R²")
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("epoch"); ax.set_ylabel(r"$R^2$ (avg over H)")
ax.set_title(r"$R^2$ — fraction of variance explained"); ax.legend(fontsize=8)

# Rolled-out persistence over horizon
pers_curve = np.zeros(MAX_HORIZON_EVAL); n_total = 0
for Y in Y_va_list:
    if Y.shape[0] < WINDOW_L + MAX_HORIZON_EVAL: continue
    S = Y.shape[0] - MAX_HORIZON_EVAL - WINDOW_L + 1
    anchor = Y[WINDOW_L - 1 : WINDOW_L - 1 + S]           # y_t at each anchor
    for l in range(MAX_HORIZON_EVAL):
        future = Y[WINDOW_L + l : WINDOW_L + l + S]
        pers_curve[l] += float(((future - anchor) ** 2).mean()) * S
    n_total += S
pers_curve /= max(n_total, 1)

ax = axes[1, 0]
xs = np.arange(1, MAX_HORIZON_EVAL+1)
ax.semilogy(xs, h_curve,    "o-", ms=4, label="model")
ax.semilogy(xs, pers_curve, "s-", ms=4, label="persistence")
ax.axhline(mean_mse_val, color="grey", ls=":", lw=1, label="constant-mean")
ax.set_xlabel("rollout horizon (steps)"); ax.set_ylabel("val MSE")
ax.set_title("Multi-step prediction error"); ax.legend(fontsize=8)

# Per-channel R² at horizon 1 — encode full L-step context
model.eval()
with torch.no_grad():
    yb_ctx = val_Yctx if on_gpu else val_Yctx.to(device)
    ub_one = val_Utgt[:, :1] if on_gpu else val_Utgt[:, :1].to(device)
    y_pred1, _ = model.rollout(yb_ctx, ub_one)
    y_pred1 = y_pred1.squeeze(1)
    y_true1 = val_Ytgt[:, 0] if on_gpu else val_Ytgt[:, 0].to(device)
    err_per_ch  = ((y_pred1 - y_true1) ** 2).mean(0).cpu().numpy()
    var_per_ch  = (y_true1 ** 2).mean(0).cpu().numpy()
    r2_per_ch   = 1.0 - err_per_ch / np.maximum(var_per_ch, 1e-12)

ax = axes[1, 1]
xs_ch = np.arange(1, n_y+1)
colors = ["tab:green" if r > 0 else "tab:red" for r in r2_per_ch]
ax.bar(xs_ch, r2_per_ch, color=colors, alpha=0.8)
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("sensor channel (xmeas_i)"); ax.set_ylabel(r"$R^2$ (1-step)")
ax.set_title(f"Per-channel $R^2$  (median={np.median(r2_per_ch):+.2f})")
ax.set_xticks(xs_ch[::5])

fig.tight_layout(); fig.savefig(f"{OUT_PREFIX}.png", dpi=130); 
fig.savefig(f"{OUT_PREFIX}.pdf", dpi=130); plt.show()
print(f"Saved plot: {OUT_PREFIX}.png")

order = np.argsort(r2_per_ch)
print("\nWorst-predicted channels (R²):")
for ch in order[:5]:  print(f"  xmeas_{ch+1:2d}  R²={r2_per_ch[ch]:+.3f}")
print("\nBest-predicted channels (R²):")
for ch in order[-5:][::-1]:  print(f"  xmeas_{ch+1:2d}  R²={r2_per_ch[ch]:+.3f}")




# In[17]:


# %% ============================================================
# CELL 15 — Teacher-forced one-step rollout over a trajectory
# ===============================================================
# At each time t (with L-step context), predict y_{t+1}.  Then SLIDE
# the context forward using the TRUE y_{t+1}, not the model's prediction.
# This isolates 1-step accuracy from compounding rollout error.
@torch.no_grad()
def teacher_forced_trace(model, Y, U, device, L=WINDOW_L):
    """
    Y: (T, n_y)  full trajectory (z-scored, single run)
    U: (T, n_u)  controls
    Returns:
        t_axis : (T-L,)  time indices (0-based, of the predicted step)
        y_pred : (T-L, n_y)
        y_true : (T-L, n_y)
    """
    model.eval()
    Y_t = torch.from_numpy(Y).to(device) if isinstance(Y, np.ndarray) else Y.to(device)
    U_t = torch.from_numpy(U).to(device) if isinstance(U, np.ndarray) else U.to(device)
    T = Y_t.shape[0]
    n_anchors = T - L                                              # predict t = L, L+1, ..., T-1
    Yctx  = Y_t.unfold(0, L, 1).permute(0, 2, 1)[:n_anchors]       # (n_anchors, L, n_y)
    u_seq = U_t[L-1:L-1+n_anchors].unsqueeze(1)                    # (n_anchors, 1, n_u)
    y_pred, _ = model.rollout(Yctx, u_seq)                         # (n_anchors, 1, n_y)
    y_pred = y_pred.squeeze(1)
    y_true = Y_t[L:L+n_anchors]
    t_axis = np.arange(L, T)
    return t_axis, y_pred.cpu().numpy(), y_true.cpu().numpy()


# Pick a validation run and the channels you want to see
val_run_idx = 0
channels_to_plot = [0,1,2,3]      # mix of best- and worst-predicted; 0-indexed
                                              # e.g. xmeas_10 → ch_idx=9

Y_run = Y_va_list[val_run_idx]
U_run = U_va_list[val_run_idx]
t_axis, y_pred_tf, y_true_tf = teacher_forced_trace(model, Y_run, U_run, device)

# Per-channel 1-step MSE on this run
per_ch_mse_tf = ((y_pred_tf - y_true_tf) ** 2).mean(0)
print(f"Teacher-forced 1-step MSE on val run {val_run_idx}:")
print(f"  global = {per_ch_mse_tf.mean():.4f}    (persistence on this run = "
      f"{((y_true_tf[1:] - y_true_tf[:-1]) ** 2).mean():.4f})")

# Plot: predicted vs true over time, one panel per channel
import matplotlib.pyplot as plt
n_ch = len(channels_to_plot)
fig, axes = plt.subplots(n_ch, 1, figsize=(13, 1.8 * n_ch), sharex=True)
if n_ch == 1: axes = [axes]
for ax, ch in zip(axes, channels_to_plot):
    ax.plot(t_axis, y_true_tf[:, ch], "-",  color="k",        lw=1.2, label="true")
    ax.plot(t_axis, y_pred_tf[:, ch], "--", color="tab:red",  lw=1.0, label="pred (teacher-forced)")
    r2_ch = 1 - per_ch_mse_tf[ch] / (y_true_tf[:, ch].var() + 1e-12)
    ax.set_ylabel(f"xmeas_{ch+1}\n(z-scored)", fontsize=9)
    ax.set_title(f"xmeas_{ch+1}   R²={r2_ch:+.3f},  MSE={per_ch_mse_tf[ch]:.3f}",
                 fontsize=10, loc="left")
    ax.grid(alpha=0.3)
axes[0].legend(loc="upper right", fontsize=9)
axes[-1].set_xlabel("time step")
fig.suptitle(f"Teacher-forced 1-step prediction  —  val run {val_run_idx}", y=1.00)
fig.tight_layout()
fig.savefig(f"{OUT_PREFIX}_teacher_forced.png", dpi=130)
fig.savefig(f"{OUT_PREFIX}_teacher_forced.pdf", dpi=130)
plt.show()


# %% Bonus: free-rollout comparison (no teacher forcing) on the SAME run
@torch.no_grad()
def free_rollout_trace(model, Y, U, device, L=WINDOW_L):
    """Initialize from the first L-step window of TRUE data, then roll free."""
    model.eval()
    Y_t = torch.from_numpy(Y).to(device) if isinstance(Y, np.ndarray) else Y.to(device)
    U_t = torch.from_numpy(U).to(device) if isinstance(U, np.ndarray) else U.to(device)
    T, n_y = Y_t.shape
    H = T - L                                                       # rollout length
    Yctx0 = Y_t[:L].unsqueeze(0)                                   # (1, L, n_y)
    u_seq = U_t[L-1:L-1+H].unsqueeze(0)                            # (1, H, n_u)
    y_pred, _ = model.rollout(Yctx0, u_seq)                        # (1, H, n_y)
    return np.arange(L, T), y_pred.squeeze(0).cpu().numpy(), Y_t[L:].cpu().numpy()

t_fr, y_pred_fr, y_true_fr = free_rollout_trace(model, Y_run, U_run, device)

fig, axes = plt.subplots(n_ch, 1, figsize=(13, 1.8 * n_ch), sharex=True)
if n_ch == 1: axes = [axes]
for ax, ch in zip(axes, channels_to_plot):
    ax.plot(t_axis, y_true_tf[:, ch], "-",  color="k",         lw=1.2, label="true")
    ax.plot(t_axis, y_pred_tf[:, ch], "--", color="tab:red",   lw=1.0, alpha=0.9, label="teacher-forced")
    ax.plot(t_fr,   y_pred_fr[:, ch], ":",  color="tab:blue",  lw=1.0, alpha=0.9, label="free rollout")
    ax.set_ylabel(f"xmeas_{ch+1}", fontsize=9)
    ax.grid(alpha=0.3)
axes[0].legend(loc="upper right", fontsize=9)
axes[-1].set_xlabel("time step")
fig.suptitle(f"Teacher-forced vs. free rollout  —  val run {val_run_idx}", y=1.00)
fig.tight_layout()
plt.show()


# In[18]:


# %% ============================================================
# CELL 16 — Chunked 5-step rollout (reset every 6th sample)
# ===============================================================
# Predict y_{t+1..t+5} from a true L-step context, then reset:
# use the next TRUE 6 samples as context and predict the next 5, etc.
# Result is a continuous prediction trace where every 6th step is
# implicitly anchored to truth via re-encoding.
# ===============================================================

@torch.no_grad()
def chunked_rollout_trace(model, Y, U, device, L=WINDOW_L, chunk=5):
    """
    Returns:
      t_axis : (n_pred,)  time indices of predicted samples
      y_pred : (n_pred, n_y)
      y_true : (n_pred, n_y)
      reset_t: (n_chunks,) the t index at which each chunk starts (reset boundaries)
    """
    model.eval()
    Y_t = torch.from_numpy(Y).to(device) if isinstance(Y, np.ndarray) else Y.to(device)
    U_t = torch.from_numpy(U).to(device) if isinstance(U, np.ndarray) else U.to(device)
    T = Y_t.shape[0]

    t_axis_l, y_pred_l, reset_l = [], [], []
    t_first = L                                    # first prediction time
    while t_first + chunk <= T:
        Yctx  = Y_t[t_first - L : t_first].unsqueeze(0)                # (1, L, n_y)
        u_seq = U_t[t_first - 1 : t_first - 1 + chunk].unsqueeze(0)    # (1, chunk, n_u)
        y_pred, _ = model.rollout(Yctx, u_seq)                         # (1, chunk, n_y)
        y_pred_l.append(y_pred.squeeze(0).cpu().numpy())
        t_axis_l.append(np.arange(t_first, t_first + chunk))
        reset_l.append(t_first)
        t_first += chunk
    t_axis = np.concatenate(t_axis_l)
    y_pred = np.concatenate(y_pred_l)
    y_true = Y_t[t_axis].cpu().numpy()
    return t_axis, y_pred, y_true, np.array(reset_l)


val_run_idx_chunk = 0
chunk_len = 5
Y_run = Y_va_list[val_run_idx_chunk]
U_run = U_va_list[val_run_idx_chunk]

t_ck, y_pred_ck, y_true_ck, resets = chunked_rollout_trace(
    model, Y_run, U_run, device, L=WINDOW_L, chunk=chunk_len)

# Per-channel MSE on the chunked rollout
per_ch_mse_ck = ((y_pred_ck - y_true_ck) ** 2).mean(0)
print(f"Chunked-rollout (chunk={chunk_len}) on val run {val_run_idx_chunk}:")
print(f"  global MSE = {per_ch_mse_ck.mean():.4f}")
print(f"  # chunks   = {len(resets)}")

# Per-step-within-chunk MSE (does error grow within a chunk before reset?)
within_chunk_err = ((y_pred_ck - y_true_ck) ** 2).reshape(-1, chunk_len, n_y).mean((0, 2))
print(f"  MSE by step within chunk: " +
      "  ".join(f"step{i+1}={within_chunk_err[i]:.3f}" for i in range(chunk_len)))

# Plot, same channels you've been tracking
channels_to_plot = [0, 1, 2, 3]
n_ch = len(channels_to_plot)
fig, axes = plt.subplots(n_ch, 1, figsize=(13, 1.8 * n_ch), sharex=True)
if n_ch == 1: axes = [axes]
for ax, ch in zip(axes, channels_to_plot):
    # plot true with the full trace from t=L onward for context
    ax.plot(np.arange(WINDOW_L, len(Y_run)), Y_run[WINDOW_L:, ch],
            "-", color="k", lw=1.2, label="true")
    ax.plot(t_ck, y_pred_ck[:, ch], "--", color="tab:purple",
            lw=1.0, label=f"{chunk_len}-step chunked pred")
    # Vertical dotted lines at reset boundaries
    for r in resets:
        ax.axvline(r - 0.5, color="grey", ls=":", lw=0.4, alpha=0.5)
    r2_ch = 1 - per_ch_mse_ck[ch] / (y_true_ck[:, ch].var() + 1e-12)
    ax.set_ylabel(f"xmeas_{ch+1}", fontsize=9)
    ax.set_title(f"xmeas_{ch+1}   R²={r2_ch:+.3f},  MSE={per_ch_mse_ck[ch]:.3f}",
                 fontsize=10, loc="left")
    ax.grid(alpha=0.3)
axes[0].legend(loc="upper right", fontsize=9)
axes[-1].set_xlabel("time step  (dotted lines: reset points, every 6th sample)")
fig.suptitle(f"Chunked {chunk_len}-step rollout — val run {val_run_idx_chunk}", y=1.00)
fig.tight_layout(); plt.show()




# In[ ]:


# %% ============================================================
# CELL 17 — Typed influence matrix B[i, ell]
# ===============================================================
# With the per-variable lift, the (n_y, n_y) typed influence matrix comes
# out directly from the trained weights — no aggregation step needed.
B_l2_auto = model.typed_influence_matrix("l2", channel=0).cpu().numpy()
print(f"B_l2 (autonomous, A_0): shape {B_l2_auto.shape}, "
      f"range [{B_l2_auto.min():.3e}, {B_l2_auto.max():.3e}]")

import matplotlib.pyplot as plt
n_panels = n_u + 1                        # autonomous + one per control
cols = 4
rows = (n_panels + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 3.5*rows))
axes = np.atleast_2d(axes).ravel()

for ch in range(n_panels):
    B = model.typed_influence_matrix("l2", channel=ch).cpu().numpy()
    ax = axes[ch]
    im = ax.imshow(B, aspect="equal", cmap="viridis")
    title = "autonomous A_0" if ch == 0 else f"control u_{ch} (A_{ch})"
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("input ℓ"); ax.set_ylabel("output i")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
for ax in axes[n_panels:]:
    ax.axis("off")
plt.tight_layout(); plt.show()


# In[20]:


# %% ============================================================
# CSTR-A - Control sensitivity Lambda: signed-support recovery
# ===============================================================
# Learned Lambda = d yhat/d u vs exact discrete Ju (CasADi AD), both in the
# standardized coordinates the model trains in. Ground-truth support is the
# analytic sparse pattern F -> {C_a,C_b,T_R}, Q_dot -> {T_K}.
# Standardized conversion: d ytil_j/d util_i = (su_i / sy_j) * d y_j/d u_i.
# ===============================================================
import numpy as np, torch, matplotlib.pyplot as plt
core = getattr(model, "_orig_mod", model)
n_y, n_u = core.n_y, core.n_u
sy = sd_y.astype(np.float64); su = sd_u.astype(np.float64)

@torch.no_grad()
def learned_lambda_std(core, y_std, device):
    L = core.window
    Yctx = torch.as_tensor(y_std, dtype=torch.float32, device=device
                           ).view(1, 1, n_y).expand(1, L, n_y).contiguous()
    z = core.encode(Yctx)                                       # (1, r)
    C = core.C.weight                                           # (n_y, r)
    Lam = np.empty((n_y, n_u))
    for i in range(n_u):
        Lam[:, i] = ((z @ core.A_stack[i + 1].T) @ C.T).squeeze(0).float().cpu().numpy()
    return Lam                                                  # already standardized

rng = np.random.default_rng(1)
cand = [(ri, t) for ri, (Y, U) in enumerate(zip(Y_va_list, U_va_list))
        for t in range(WINDOW_L - 1, Y.shape[0] - 1)]
rng.shuffle(cand); cand = cand[:256]

Lam_true = np.zeros((n_y, n_u)); Lam_learn = np.zeros((n_y, n_u))
sign_hits = 0; sign_tot = 0; relfrobs = []
mask = LAMBDA_SUPPORT.astype(bool)
for ri, t in cand:
    y_std = Y_va_list[ri][t]; u_std = U_va_list[ri][t]
    y_phys = y_std * sy + mu_y; u_phys = u_std * su + mu_u
    Lt = np.array(cstr_Ju(y_phys, u_phys)) * (su[None, :] / sy[:, None])   # standardized true
    Ll = learned_lambda_std(core, y_std, device)
    Lam_true += Lt; Lam_learn += Ll
    relfrobs.append(np.linalg.norm(Ll - Lt) / (np.linalg.norm(Lt) + 1e-12))
    sign_hits += (np.sign(Ll[mask]) == np.sign(Lt[mask])).sum()
    sign_tot  += mask.sum()
Lam_true /= len(cand); Lam_learn /= len(cand)

def support_from(Lam, frac=0.15):
    m = np.abs(Lam); thr = frac * m.max(axis=1, keepdims=True)
    return (m >= np.maximum(thr, 1e-12)).astype(np.int8)
Sl = support_from(Lam_learn)
tp = int(((Sl == 1) & mask).sum()); fp = int(((Sl == 1) & (~mask)).sum())
fn = int(((Sl == 0) & mask).sum())
prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
f1 = 2 * prec * rec / max(prec + rec, 1e-12)

print("=" * 62)
print("CSTR CONTROL SENSITIVITY  Lambda  (standardized coords)")
print("=" * 62)
print(f"  mean relative Frobenius error (learned vs AD) = {np.mean(relfrobs):.3e}")
print(f"  signed-support agreement on true support      = {sign_hits/max(sign_tot,1):.1%}")
print(f"  support recovery: precision={prec:.2f}  recall={rec:.2f}  F1={f1:.2f}")
print("\n  mean learned Lambda (rows=state, cols=[F, Q_dot]):")
for j, s in enumerate(STATE_NAMES):
    print(f"    {s:>4}: " + "  ".join(f"{Lam_learn[j,i]:+.3e}" for i in range(n_u)))
print("  mean true   Lambda:")
for j, s in enumerate(STATE_NAMES):
    print(f"    {s:>4}: " + "  ".join(f"{Lam_true[j,i]:+.3e}" for i in range(n_u)))
print("\n  note: sign of F->T_R flips with operating T_R (d/dF = T_in - T_R),")
print("        so signed agreement < 100% there is physical, not an error.")

fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
vmax = np.abs(np.concatenate([Lam_true, Lam_learn])).max()
for a, M, ttl in [(ax[0], Lam_true, "true Λ (AD)"), (ax[1], Lam_learn, "learned Λ")]:
    im = a.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    a.set_xticks(range(n_u)); a.set_xticklabels(INPUT_NAMES)
    a.set_yticks(range(n_y)); a.set_yticklabels(STATE_NAMES)
    a.set_title(ttl); fig.colorbar(im, ax=a, fraction=0.05)
im = ax[2].imshow(mask.astype(float), cmap="Greys", vmin=0, vmax=1, aspect="auto")
ax[2].set_xticks(range(n_u)); ax[2].set_xticklabels(INPUT_NAMES)
ax[2].set_yticks(range(n_y)); ax[2].set_yticklabels(STATE_NAMES)
ax[2].set_title("true support")
fig.tight_layout(); fig.savefig(f"{OUT_PREFIX}_lambda_recovery.png", dpi=130); 
fig.savefig(f"{OUT_PREFIX}_lambda_recovery.pdf", dpi=130);plt.show()


# In[ ]:


# %% ============================================================
# CSTR-B - State sensitivity Gamma: approximation gap (S4 analog)
# ===============================================================
# Learned aggregated Gamma = d yhat/d y (summed over lags, matching the
# broadcast finite-difference convention) vs exact discrete Jx (CasADi AD),
# standardized. The CSTR Gamma is NOT additive: Arrhenius k1,k3 in T_R
# multiply C_a and C_a^2, a genuine T_R <-> C_a interaction. The singleton
# per-variable lift should show its largest residual there, motivating the
# ANOVA pairwise-block extension (real-system analog of synthetic S4).
# ===============================================================
import numpy as np, torch, matplotlib.pyplot as plt
core = getattr(model, "_orig_mod", model)
n_y = core.n_y
sy = sd_y.astype(np.float64); su = sd_u.astype(np.float64)

rng = np.random.default_rng(2)
cand = [(ri, t) for ri, (Y, U) in enumerate(zip(Y_va_list, U_va_list))
        for t in range(WINDOW_L - 1, Y.shape[0] - 1)]
rng.shuffle(cand); cand = cand[:256]

G_true = np.zeros((n_y, n_y)); G_learn = np.zeros((n_y, n_y)); err_abs = np.zeros((n_y, n_y))
relfrobs = []
for ri, t in cand:
    y_std = Y_va_list[ri][t]; u_std = U_va_list[ri][t]
    y_phys = y_std * sy + mu_y; u_phys = u_std * su + mu_u
    Gt = np.array(cstr_Jx(y_phys, u_phys)) * (sy[None, :] / sy[:, None])    # standardized true
    Gl = core.jacobian_influence_matrix(
        torch.as_tensor(y_std, dtype=torch.float32, device=device),
        u_star=torch.as_tensor(u_std, dtype=torch.float32, device=device)
    ).detach().cpu().numpy()
    G_true += Gt; G_learn += Gl; err_abs += np.abs(Gl - Gt)
    relfrobs.append(np.linalg.norm(Gl - Gt) / (np.linalg.norm(Gt) + 1e-12))
G_true /= len(cand); G_learn /= len(cand); err_abs /= len(cand)

iC, iT = 0, 2   # C_a, T_R
print("=" * 62)
print("CSTR STATE SENSITIVITY  Gamma  (standardized coords)")
print("=" * 62)
print(f"  mean relative Frobenius error (learned vs AD) = {np.mean(relfrobs):.3e}")
print(f"  interaction entries (expected largest residual):")
print(f"    Gamma[T_R, C_a]: true={G_true[iT,iC]:+.3e}  learned={G_learn[iT,iC]:+.3e}"
      f"  |err|={err_abs[iT,iC]:.3e}")
print(f"    Gamma[C_a, T_R]: true={G_true[iC,iT]:+.3e}  learned={G_learn[iC,iT]:+.3e}"
      f"  |err|={err_abs[iC,iT]:.3e}")

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
vmax = np.abs(np.concatenate([G_true, G_learn])).max()
for a, M, ttl in [(ax[0], G_true, "true Γ (AD)"), (ax[1], G_learn, "learned Γ")]:
    im = a.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    a.set_xticks(range(n_y)); a.set_xticklabels(STATE_NAMES)
    a.set_yticks(range(n_y)); a.set_yticklabels(STATE_NAMES)
    a.set_xlabel("input state ℓ"); a.set_ylabel("output state j")
    a.set_title(ttl); fig.colorbar(im, ax=a, fraction=0.046)
im = ax[2].imshow(err_abs, cmap="magma")
ax[2].set_xticks(range(n_y)); ax[2].set_xticklabels(STATE_NAMES)
ax[2].set_yticks(range(n_y)); ax[2].set_yticklabels(STATE_NAMES)
ax[2].set_title("|learned - true|")
fig.colorbar(im, ax=ax[2], fraction=0.046)
fig.tight_layout(); fig.savefig(f"{OUT_PREFIX}_gamma_recovery.png", dpi=130); 
fig.savefig(f"{OUT_PREFIX}_gamma_recovery.pdf", dpi=130);plt.show()


# In[22]:


# %% ============================================================
# CSTR-C - Mixed derivative Xi_i = d^2 yhat/(d u_i d y): state-dependence of control
# ===============================================================
# Xi_i[j,l] = d/dy_l ( d yhat_j / d u_i ) = C A_{i+1} E dPhi/dy  (channel i+1 Jacobian).
# Ground truth from the SAME one-step map:
#   Xi_F is state-dependent (F multiplies C_A0-C_a, -C_b, T_in-T_R).
#   Xi_Q ~ 0 : Q_dot enters T_K additively, so its effect does not depend on state.
# Headline: ||Xi_Q|| << ||Xi_F||  =>  model learned Q_dot as additive.
# Standardized conversion: Xi_std_i[j,l] = su_i * (sy_l/sy_j) * d^2 y_j/(d u_i d y_l).
# Requires CELL 6 (globals _x_next,_x,_u) and CELL 7 (sy,su,mu_y,mu_u).
# ===============================================================
import numpy as np, torch, matplotlib.pyplot as plt, casadi as ca
core = getattr(model, "_orig_mod", model)
n_y, n_u = core.n_y, core.n_u
sy = sd_y.astype(np.float64); su = sd_u.astype(np.float64)

_Ju_e   = ca.jacobian(_x_next, _u)                                   # (n_y, n_u), discrete
cstr_Xi = ca.Function("cstr_Xi", [_x, _u],
                      [ca.jacobian(_Ju_e[:, i], _x) for i in range(n_u)])

@torch.no_grad()
def learned_xi_std(core, y_std, device):
    yt = torch.as_tensor(y_std, dtype=torch.float32, device=device)
    return np.stack([core.jacobian_influence_matrix(yt, channel=i + 1).cpu().numpy()
                     for i in range(n_u)])                           # (n_u, n_y, n_y), standardized

rng = np.random.default_rng(3)
cand = [(ri, t) for ri, (Y, U) in enumerate(zip(Y_va_list, U_va_list))
        for t in range(WINDOW_L - 1, Y.shape[0] - 1)]
rng.shuffle(cand); cand = cand[:256]

Xi_true = np.zeros((n_u, n_y, n_y)); Xi_learn = np.zeros((n_u, n_y, n_y))
relfrobs = [[] for _ in range(n_u)]
for ri, t in cand:
    y_std = Y_va_list[ri][t]; u_std = U_va_list[ri][t]
    y_phys = y_std * sy + mu_y; u_phys = u_std * su + mu_u
    outs = cstr_Xi(y_phys, u_phys)
    if not isinstance(outs, (list, tuple)): outs = [outs]
    Xt = np.stack([np.array(o) for o in outs])                       # physical
    Xt = np.stack([Xt[i] * su[i] * (sy[None, :] / sy[:, None]) for i in range(n_u)])  # standardized
    Xl = learned_xi_std(core, y_std, device)
    Xi_true += Xt; Xi_learn += Xl
    for i in range(n_u):
        relfrobs[i].append(np.linalg.norm(Xl[i] - Xt[i]) / (np.linalg.norm(Xt[i]) + 1e-12))
Xi_true /= len(cand); Xi_learn /= len(cand)

print("=" * 62)
print("CSTR MIXED DERIVATIVE  Xi_i = d^2 yhat/(d u_i d y)  (standardized)")
print("=" * 62)
for i in range(n_u):
    print(f"  {INPUT_NAMES[i]:>6}:  ||Xi_true||_F={np.linalg.norm(Xi_true[i]):.3e}   "
          f"||Xi_learn||_F={np.linalg.norm(Xi_learn[i]):.3e}   "
          f"relFrob={np.mean(relfrobs[i]):.3e}")
den = np.linalg.norm(Xi_true[0]) + 1e-12
print(f"  additivity check  ||Xi_Qdot|| / ||Xi_F||:  "
      f"true={np.linalg.norm(Xi_true[1])/den:.3f}   "
      f"learned={np.linalg.norm(Xi_learn[1])/(np.linalg.norm(Xi_learn[0])+1e-12):.3f}")
print("  (small ratio => Q_dot acts additively, as the physics requires)")

fig, ax = plt.subplots(n_u, 3, figsize=(11, 3.2 * n_u), squeeze=False)
for i in range(n_u):
    vmax = max(np.abs(Xi_true[i]).max(), np.abs(Xi_learn[i]).max(), 1e-9)
    for col, (M, ttl) in enumerate([(Xi_true[i], f"true Ξ[{INPUT_NAMES[i]}]"),
                                    (Xi_learn[i], f"learned Ξ[{INPUT_NAMES[i]}]")]):
        im = ax[i, col].imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax[i, col].set_xticks(range(n_y)); ax[i, col].set_xticklabels(STATE_NAMES)
        ax[i, col].set_yticks(range(n_y)); ax[i, col].set_yticklabels(STATE_NAMES)
        ax[i, col].set_xlabel("input state ℓ"); ax[i, col].set_ylabel("output j")
        ax[i, col].set_title(ttl, fontsize=10); fig.colorbar(im, ax=ax[i, col], fraction=0.046)
    im = ax[i, 2].imshow(np.abs(Xi_learn[i] - Xi_true[i]), cmap="magma")
    ax[i, 2].set_xticks(range(n_y)); ax[i, 2].set_xticklabels(STATE_NAMES)
    ax[i, 2].set_yticks(range(n_y)); ax[i, 2].set_yticklabels(STATE_NAMES)
    ax[i, 2].set_title(f"|learned - true| [{INPUT_NAMES[i]}]", fontsize=10)
    fig.colorbar(im, ax=ax[i, 2], fraction=0.046)
fig.tight_layout(); fig.savefig(f"{OUT_PREFIX}_xi_recovery.png", dpi=130); 
fig.savefig(f"{OUT_PREFIX}_xi_recovery.pdf"); plt.show()


# In[23]:


# %% ============================================================
# FIG-RECOVERY - single compact closed-form recovery figure (Lambda, Gamma, Xi)
# ===============================================================
# Redraws the objects already computed above into ONE figure:
#   Lam_true/Lam_learn (CSTR-A), G_true/G_learn (CSTR-B), Xi_true/Xi_learn (CSTR-C).
# Top row = analytic AD truth, bottom row = learned closed form; each column
# shares one symmetric scale so true vs learned is a fair look. relF is the
# per-object relative Frobenius error; the Xi column reports the Q_dot/F norm
# ratio (true ~ 0 => additive) as a number, not the eye.
# RUN AFTER CSTR-C AND BEFORE CSTR-D (CSTR-D overwrites G_true/G_learn).
import numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

CMAP = LinearSegmentedColormap.from_list("pal_div", [PAL["sens"], "white", PAL["pred"]])
iF = INPUT_NAMES.index("F"); iQ = 1 - iF
_relf = lambda a, b: float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))

cols = [
    (Lam_true,    Lam_learn,    STATE_NAMES, INPUT_NAMES, r"$\Lambda=\partial\hat y/\partial u$"),
    (G_true,      G_learn,      STATE_NAMES, STATE_NAMES, r"$\Gamma=\partial\hat y/\partial y$"),
    (Xi_true[iF], Xi_learn[iF], STATE_NAMES, STATE_NAMES, r"$\Xi^{(F)}=\partial^2\hat y/\partial F\partial y$"),
]

fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.2), constrained_layout=True)
for c, (Mt, Ml, ylab, xlab, title) in enumerate(cols):
    vmax = float(np.abs(np.r_[Mt.ravel(), Ml.ravel()]).max()) or 1e-9
    for r, M in enumerate([Mt, Ml]):
        ax = axes[r, c]; ax.grid(False)
        im = ax.imshow(M, cmap=CMAP, vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(xlab))); ax.set_xticklabels(xlab, fontsize=9)
        ax.set_yticks(range(len(ylab))); ax.set_yticklabels(ylab, fontsize=9)
        if r == 0: ax.set_title(title, fontsize=11.5)
        if c == 0: ax.set_ylabel("analytic" if r == 0 else "learned", fontsize=11)
    fig.colorbar(im, ax=[axes[0, c], axes[1, c]], fraction=0.046, pad=0.02)
    if c < 2:
        axes[1, c].annotate(f"relF = {_relf(Ml, Mt):.2f}", (0.03, 0.06),
                            xycoords="axes fraction", fontsize=9, color=PAL["bound"])

r_l = np.linalg.norm(Xi_learn[iQ]) / (np.linalg.norm(Xi_learn[iF]) + 1e-12)
r_t = np.linalg.norm(Xi_true[iQ])  / (np.linalg.norm(Xi_true[iF])  + 1e-12)
axes[1, 2].annotate(r"$\|\Xi^{(\dot Q)}\|/\|\Xi^{(F)}\|=$" + f"{r_l:.2f} (true {r_t:.2f})",
                    (0.03, 0.06), xycoords="axes fraction", fontsize=8.5, color=PAL["del"])

fig.suptitle("Closed-form sensitivity recovery on the CSTR", fontsize=13)
fig.savefig(f"{OUT_PREFIX}_recovery_combined_singleton_diag.png")
fig.savefig(f"{OUT_PREFIX}_recovery_combined_singleton_diag.pdf")
plt.show()


# In[24]:


# %% ============================================================
# CSTR-D - Composed H=2 field: cross-variable coupling on (T_R, T_R)
# ===============================================================
# Object 2 (re-encoded) vs true composed Jacobian J*(y_{t+1}) J*(y_t), both
# standardized. The singleton instantaneous Gamma cannot carry the T_R<->C_a
# Arrhenius coupling; the composed H=2 field can. We report the (T_R,T_R)
# entry and the pooled Pearson correlation of the full composed matrices.
# Requires CELL 6 (cstr_Jx, cstr_F_step) and CELL 7 (sy, su, mu_y, mu_u).
# ===============================================================
import numpy as np, torch
core = getattr(model, "_orig_mod", model)
n_y, n_u = core.n_y, core.n_u
sy = sd_y.astype(np.float64); su = sd_u.astype(np.float64)
iT = 2  # T_R index

def true_composed_H2_std(y_phys, u0_phys, u1_phys):
    """J*_std(y1) @ J*_std(y0), standardized. y1 = F_step(y0, u0)."""
    y1_phys = np.array(cstr_F_step(y_phys, u0_phys)).ravel()
    J0 = np.array(cstr_Jx(y_phys,  u0_phys)) * (sy[None, :] / sy[:, None])
    J1 = np.array(cstr_Jx(y1_phys, u1_phys)) * (sy[None, :] / sy[:, None])
    return J1 @ J0

rng = np.random.default_rng(4)
cand = [(ri, t) for ri, (Y, U) in enumerate(zip(Y_va_list, U_va_list))
        for t in range(WINDOW_L - 1, Y.shape[0] - 2)]   # need t, t+1 controls
rng.shuffle(cand); cand = cand[:256]

tr_TT, le_TT = [], []                 # (T_R,T_R) entries
G_true_acc = np.zeros((n_y, n_y)); G_learn_acc = np.zeros((n_y, n_y))
pool_t, pool_l = [], []
for ri, t in cand:
    Y = Y_va_list[ri]; U = U_va_list[ri]
    y_win_std = torch.as_tensor(Y[t - WINDOW_L + 1 : t + 1], dtype=torch.float32,
                                device=device)                       # (L, n_y)
    u_seq_std = torch.as_tensor(U[t : t + 2], dtype=torch.float32, device=device)  # (2, n_u)

    G_learn = core.gamma_H_reencoded(y_win_std, u_seq_std).detach().cpu().numpy()

    y_phys  = Y[t]     * sy + mu_y
    u0_phys = U[t]     * su + mu_u
    u1_phys = U[t + 1] * su + mu_u
    G_true  = true_composed_H2_std(y_phys, u0_phys, u1_phys)

    tr_TT.append(G_true[iT, iT]); le_TT.append(G_learn[iT, iT])
    G_true_acc += G_true; G_learn_acc += G_learn
    pool_t.append(G_true.ravel()); pool_l.append(G_learn.ravel())

G_true_acc /= len(cand); G_learn_acc /= len(cand)
pool_t = np.concatenate(pool_t); pool_l = np.concatenate(pool_l)
corr_TT   = np.corrcoef(tr_TT, le_TT)[0, 1]
corr_full = np.corrcoef(pool_t, pool_l)[0, 1]

print("=" * 62)
print("CSTR COMPOSED H=2 FIELD  (re-encoded, standardized)")
print("=" * 62)
print(f"  (T_R,T_R) entry:  mean true={G_true_acc[iT,iT]:+.3e}   "
      f"mean learned={G_learn_acc[iT,iT]:+.3e}")
print(f"  (T_R,T_R) correlation across states  = {corr_TT:+.3f}")
print(f"  full-matrix pooled Pearson correlation = {corr_full:+.3f}")

# sanity: instantaneous (H=1) Gamma cannot show the coupling as strongly
G1_learn = core.jacobian_influence_matrix(
    torch.as_tensor(Y_va_list[cand[0][0]][cand[0][1]], dtype=torch.float32, device=device),
    u_star=torch.as_tensor(U_va_list[cand[0][0]][cand[0][1]], dtype=torch.float32, device=device)
).detach().cpu().numpy()
print(f"\n  (reference) one-step learned Gamma[T_R,T_R] at first sample = {G1_learn[iT,iT]:+.3e}")


# In[25]:


# %% ============================================================
# CELL BL-1 - Baseline harness: datasets, ground truth, metrics, trainer
# ===============================================================
# Runs after CSTR-D. Uses: model, cstr_Jx, cstr_Ju, cstr_Xi, cstr_F_step,
# LAMBDA_SUPPORT, mu_y/sd_y/mu_u/sd_u, Y_*_list, U_*_list, WINDOW_L, device.
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

core = getattr(model, "_orig_mod", model)
n_y, n_u = core.n_y, core.n_u
Ldim = WINDOW_L
sy = sd_y.astype(np.float64); su = sd_u.astype(np.float64)
muy = mu_y.astype(np.float64); muu = mu_u.astype(np.float64)

# ---- one-step datasets (same runs and standardization as the proposed model) ----
def build_onestep(Y_list, U_list, L):
    Xc, Uu, Yn = [], [], []
    for Y, U in zip(Y_list, U_list):
        T = Y.shape[0]
        for t in range(L - 1, T - 1):
            Xc.append(Y[t - L + 1:t + 1]); Uu.append(U[t]); Yn.append(Y[t + 1])
    return (np.stack(Xc).astype(np.float32),
            np.stack(Uu).astype(np.float32),
            np.stack(Yn).astype(np.float32))

Xc_tr, U_tr1, Yn_tr = build_onestep(Y_tr_list, U_tr_list, Ldim)
Xc_va, U_va1, Yn_va = build_onestep(Y_va_list, U_va_list, Ldim)
present_tr, present_va = Xc_tr[:, -1, :], Xc_va[:, -1, :]
print(f"one-step pairs: train {Xc_tr.shape[0]}, val {Xc_va.shape[0]}")

tXc_tr = torch.from_numpy(Xc_tr).to(device); tU_tr = torch.from_numpy(U_tr1).to(device); tYn_tr = torch.from_numpy(Yn_tr).to(device)
tXc_va = torch.from_numpy(Xc_va).to(device); tU_va = torch.from_numpy(U_va1).to(device); tYn_va = torch.from_numpy(Yn_va).to(device)

# ---- shared sensitivity evaluation points (context windows from val) ----
rng = np.random.default_rng(7)
pts = [(ri, t) for ri, (Y, U) in enumerate(zip(Y_va_list, U_va_list))
       for t in range(Ldim - 1, Y.shape[0] - 1)]
rng.shuffle(pts); pts = pts[:256]
EVAL_CTX = np.stack([Y_va_list[ri][t - Ldim + 1:t + 1] for ri, t in pts]).astype(np.float32)
EVAL_U   = np.stack([U_va_list[ri][t] for ri, t in pts]).astype(np.float32)
S_eval = EVAL_CTX.shape[0]

# ---- true standardized Gamma, Lambda, Xi at eval points ----
G_TRUE   = np.zeros((S_eval, n_y, n_y))
LAM_TRUE = np.zeros((S_eval, n_y, n_u))
for s in range(S_eval):
    y_phys = EVAL_CTX[s, -1] * sy + muy
    u_phys = EVAL_U[s] * su + muu
    G_TRUE[s]   = np.array(cstr_Jx(y_phys, u_phys)) * (sy[None, :] / sy[:, None])
    LAM_TRUE[s] = np.array(cstr_Ju(y_phys, u_phys)) * (su[None, :] / sy[:, None])
LAMBDA_SIGN_TRUE = np.sign(LAM_TRUE.mean(0))
mask_supp = LAMBDA_SUPPORT.astype(bool)

# ---- metrics ----
def m_nrmse(y_pred, y_true):
    rmse = np.sqrt(((y_pred - y_true) ** 2).mean(0))
    return float((rmse / (y_true.std(0) + 1e-12)).mean())

def m_relfrobdev(G_pred):
    dP = G_pred - G_pred.mean(0, keepdims=True)
    dT = G_TRUE - G_TRUE.mean(0, keepdims=True)
    return float(np.sqrt(((dP - dT) ** 2).sum()) / (np.sqrt((dT ** 2).sum()) + 1e-12))

def m_pearsondev(G_pred):
    dP = (G_pred - G_pred.mean(0, keepdims=True)).ravel()
    dT = (G_TRUE - G_TRUE.mean(0, keepdims=True)).ravel()
    if dP.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(dP, dT)[0, 1])

def m_sf1(Lam_mean, frac=0.15):
    m = np.abs(Lam_mean)
    thr = np.maximum(frac * m.max(axis=1, keepdims=True), 1e-12)
    pred_supp = m >= thr
    sign_pred = np.sign(Lam_mean)
    tp = int((pred_supp & mask_supp & (sign_pred == LAMBDA_SIGN_TRUE)).sum())
    prec = tp / max(int(pred_supp.sum()), 1)
    rec  = tp / max(int(mask_supp.sum()), 1)
    return float(2 * prec * rec / max(prec + rec, 1e-12))

def m_xiratio(Xi_mean):
    if Xi_mean is None:
        return None
    return float(np.linalg.norm(Xi_mean[1]) / (np.linalg.norm(Xi_mean[0]) + 1e-12))

def m_stability(A):
    return float((np.abs(np.linalg.eigvals(A)) < 1.0).mean())

# ---- present-lag autograd sensitivities from a differentiable one-step map ----
def sens_at_point(predict_ctx, Yc_np, u_np, want_xi):
    Yc = torch.tensor(Yc_np, dtype=torch.float32, device=device)
    u  = torch.tensor(u_np,  dtype=torch.float32, device=device)
    yp0 = Yc[-1].clone()
    def f_y(yp):
        return predict_ctx(torch.cat([Yc[:-1], yp[None]], 0), u)
    G = torch.autograd.functional.jacobian(f_y, yp0, vectorize=False)
    Lam = torch.autograd.functional.jacobian(lambda uu: predict_ctx(Yc, uu), u, vectorize=False)
    Xi = None
    if want_xi:
        def lam_of_y(yp):
            Yc2 = torch.cat([Yc[:-1], yp[None]], 0)
            return torch.autograd.functional.jacobian(
                lambda uu: predict_ctx(Yc2, uu), u, create_graph=True, vectorize=False)
        J = torch.autograd.functional.jacobian(lam_of_y, yp0, vectorize=False)  # (n_y,n_u,n_y)
        Xi = J.permute(1, 0, 2)
    return (G.detach().cpu().numpy(), Lam.detach().cpu().numpy(),
            None if Xi is None else Xi.detach().cpu().numpy())

def sens_autograd(predict_ctx, want_xi=False):
    G = np.zeros((S_eval, n_y, n_y)); Lam = np.zeros((S_eval, n_y, n_u))
    Xi = np.zeros((S_eval, n_u, n_y, n_y)) if want_xi else None
    for s in range(S_eval):
        g, l, x = sens_at_point(predict_ctx, EVAL_CTX[s], EVAL_U[s], want_xi)
        G[s] = g; Lam[s] = l
        if want_xi:
            Xi[s] = x
    return G, Lam, Xi

# ---- results registry ----
RESULTS = {}
def register(key, y_pred_va, G, Lam, Xi, A_stab):
    r = dict(nrmse=m_nrmse(y_pred_va, Yn_va),
             relfrob=m_relfrobdev(G),
             pearson=m_pearsondev(G),
             sf1=m_sf1(Lam.mean(0)),
             xiratio=m_xiratio(Xi.mean(0) if Xi is not None else None),
             stab=(m_stability(A_stab) if A_stab is not None else m_stability(G.mean(0))))
    RESULTS[key] = r
    xr = "n/a" if r["xiratio"] is None else f"{r['xiratio']:.3f}"
    print(f"{key:10s} nRMSE={r['nrmse']:.3f}  RelFrob={r['relfrob']:.3f}  "
          f"Pearson={r['pearson']:+.3f}  S-F1={r['sf1']:.2f}  Xi={xr}  Stab={r['stab']:.3f}")

# ---- shared closed-form solvers ----
def ridge_fit(Phi, Y, lam=1e-3):
    d = Phi.shape[1]
    return np.linalg.solve(Phi.T @ Phi + lam * np.eye(d), Phi.T @ Y).T

def multi_ista(Phi, Y, l1, unpen_tail, iters=400):
    d = Phi.shape[1]; m = Y.shape[1]
    Gm = Phi.T @ Phi; c = Phi.T @ Y
    Lip = np.linalg.norm(Gm, 2) * 2.0 + 1e-6
    W = np.zeros((m, d)); pen = np.ones(d); pen[-unpen_tail:] = 0.0
    for _ in range(iters):
        W = W - (2.0 * (W @ Gm - c.T)) / Lip
        thr = (l1 / Lip) * pen
        W = np.sign(W) * np.maximum(np.abs(W) - thr[None, :], 0.0)
    return W

# ---- generic torch trainer (train loss can include reg; val selection is plain MSE) ----
def fit_net(net, loss_fn, predict_batch, epochs=120, lr=1e-3, wd=1e-5, bs=4096, post_step=None):
    net = net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    N = tXc_tr.shape[0]; best = float("inf"); best_state = None
    for ep in range(epochs):
        net.train(); perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            loss = loss_fn(net, tXc_tr[idx], tU_tr[idx], tYn_tr[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if post_step is not None:
                post_step(net)
        net.eval()
        with torch.no_grad():
            vloss = F.mse_loss(predict_batch(net, tXc_va, tU_va), tYn_va).item()
        if vloss < best:
            best = vloss; best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net

def cap_A(net):
    with torch.no_grad():
        A = net.A
        s0 = torch.linalg.matrix_norm(A[0], ord=2)
        if s0 > 0.99:
            A[0].mul_(0.99 / s0)
        for i in range(1, A.shape[0]):
            si = torch.linalg.matrix_norm(A[i], ord=2)
            if si > 0.30:
                A[i].mul_(0.30 / si)

def bstep_b(A, z, u):
    u_aug = torch.cat([torch.ones_like(u[:, :1]), u], 1)
    Az = torch.einsum('ikj,bj->bik', A, z)
    return (u_aug[:, :, None] * Az).sum(1)

print(f"harness ready: {S_eval} sensitivity eval points")


# In[26]:


# %% ============================================================
# MET-1 - Graded Lambda error (place immediately after BL-1; re-run baselines)
# ===============================================================
def m_lambda_relfrob(Lam_pred):                   # (S, n_y, n_u)
    return float(np.sqrt(((Lam_pred - LAM_TRUE) ** 2).sum()) / (np.sqrt((LAM_TRUE ** 2).sum()) + 1e-12))

if not getattr(register, "_lam_wrapped", False):
    _register_orig = register
    def register(key, y_pred_va, G, Lam, Xi, A_stab):
        _register_orig(key, y_pred_va, G, Lam, Xi, A_stab)
        RESULTS[key]["lam_relfrob"] = m_lambda_relfrob(Lam)
        print(f"           +RelFrob_Lambda={RESULTS[key]['lam_relfrob']:.3f}")
    register._lam_wrapped = True


# In[27]:


# %% ============================================================
# CELL BL-2 - Linear baselines: VAR/ARX, Sparse VAR (Granger), DMDc
# ===============================================================
# All have a constant Jacobian: RelFrobDev=1.000, Pearson=0.000 by construction.
# Control matrix B gives S-F1(Lambda); Xi is n/a (no state-dependent control);

def companion(A_lags):
    L = A_lags.shape[1]; ny = A_lags.shape[0]
    top = np.concatenate([A_lags[:, L - 1 - k, :] for k in range(L)], 1)
    C = np.zeros((L * ny, L * ny)); C[:ny] = top
    if L > 1:
        C[ny:, :(L - 1) * ny] = np.eye((L - 1) * ny)
    return C

def stabilize_lags(A_lags):
    for _ in range(80):
        if np.max(np.abs(np.linalg.eigvals(companion(A_lags)))) < 1.0:
            break
        A_lags = A_lags * 0.98
    return A_lags

def stabilize_mat(A):
    for _ in range(80):
        if np.max(np.abs(np.linalg.eigvals(A))) < 1.0:
            break
        A = A * 0.98
    return A

Phi_var_tr = np.concatenate([Xc_tr.reshape(Xc_tr.shape[0], -1), U_tr1], 1)
Phi_var_va = np.concatenate([Xc_va.reshape(Xc_va.shape[0], -1), U_va1], 1)
ycols = Ldim * n_y

def eval_linear(key, A_lags, B):
    A_lags = stabilize_lags(A_lags)
    y_pred = np.einsum('jkl,nkl->nj', A_lags, Xc_va) + U_va1 @ B.T
    A1 = A_lags[:, Ldim - 1, :]
    G = np.repeat(A1[None], S_eval, 0)
    Lam = np.repeat(B[None], S_eval, 0)
    register(key, y_pred, G, Lam, None, companion(A_lags))

# VAR/ARX (ridge)
W = ridge_fit(Phi_var_tr, Yn_tr, lam=1e-2)
eval_linear("var", W[:, :ycols].reshape(n_y, Ldim, n_y), W[:, ycols:])

# Sparse VAR (Granger) via multi-output ISTA, L1 on y-lag block only
Ws = multi_ista(Phi_var_tr, Yn_tr, l1=5e-2, unpen_tail=n_u, iters=500)
eval_linear("svar", Ws[:, :ycols].reshape(n_y, Ldim, n_y), Ws[:, ycols:])

# DMDc (single lag, least squares on [y_t, u_t] -> y_{t+1})
Phi_dmd_tr = np.concatenate([present_tr, U_tr1], 1)
Wd = ridge_fit(Phi_dmd_tr, Yn_tr, lam=1e-6)
A_dmd = stabilize_mat(Wd[:, :n_y]); B_dmd = Wd[:, n_y:]
y_pred_dmd = present_va @ A_dmd.T + U_va1 @ B_dmd.T
register("dmdc", y_pred_dmd,
         np.repeat(A_dmd[None], S_eval, 0), np.repeat(B_dmd[None], S_eval, 0),
         None, A_dmd)


# In[28]:


# %% ============================================================
# CELL BL-3 - EDMDc (nonlinear polynomial dictionary, additive control)
# ===============================================================
# psi(y_{t+1}) = K psi(y_t) + Lc u_t; decode y from the linear coordinates.
# State-dependent Gamma (nonlinear dict) but additive control -> Xi is n/a.
QPAIRS = [(i, j) for i in range(n_y) for j in range(i, n_y)]
LIN_IDX = list(range(1, 1 + n_y))
d_dict = 1 + n_y + len(QPAIRS)

def poly_np(Y):
    N = Y.shape[0]
    q = np.stack([Y[:, i] * Y[:, j] for (i, j) in QPAIRS], 1)
    return np.concatenate([np.ones((N, 1)), Y, q], 1)

def poly_t(y):
    q = torch.stack([y[i] * y[j] for (i, j) in QPAIRS])
    return torch.cat([y.new_ones(1), y, q])

Psi_tr = poly_np(present_tr); Psi_next_tr = poly_np(Yn_tr)
Feat_tr = np.concatenate([Psi_tr, U_tr1], 1)
M = ridge_fit(Feat_tr, Psi_next_tr, lam=1e-4)     # (d_dict, d_dict + n_u)
K_np = M[:, :d_dict]; Lc_np = M[:, d_dict:]
# stabilize K on the dictionary
for _ in range(80):
    if np.max(np.abs(np.linalg.eigvals(K_np))) < 1.0:
        break
    K_np = K_np * 0.98

Psi_va = poly_np(present_va)
Psi_next_va = Psi_va @ K_np.T + U_va1 @ Lc_np.T
y_pred_edmd = Psi_next_va[:, LIN_IDX]

K_t = torch.tensor(K_np, dtype=torch.float32, device=device)
Lc_t = torch.tensor(Lc_np, dtype=torch.float32, device=device)
def pc_edmd(Yc, u):
    psinext = K_t @ poly_t(Yc[-1]) + Lc_t @ u
    return psinext[LIN_IDX]

G, Lam, _ = sens_autograd(pc_edmd, want_xi=False)
register("edmdc", y_pred_edmd, G, Lam, None, K_np)


# In[29]:


# %% ============================================================
# CELL BL-4 - Global RFF Koopman + autograd (bilinear control-affine)
# ===============================================================
class GlobalRFFKoopman(nn.Module):
    def __init__(self, n_y, n_u, Dg=128, r=32, sigma=3.0, seed=0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.register_buffer('Wg', torch.randn(Dg, n_y, generator=gen) / sigma)
        self.register_buffer('bg', 2 * math.pi * torch.rand(Dg, generator=gen))
        self.Dg = Dg
        self.E = nn.Linear(Dg + 1, r, bias=False)
        self.A = nn.Parameter(torch.zeros(n_u + 1, r, r))
        self.C = nn.Linear(r, n_y, bias=False)
        with torch.no_grad():
            self.A[0].copy_(torch.eye(r) + 0.01 * torch.randn(r, r)); self.A[1:].mul_(0.01)
    def lift(self, y):
        phi = math.sqrt(2.0 / self.Dg) * torch.cos(y @ self.Wg.T + self.bg)
        return torch.cat([phi, phi.new_ones(phi.shape[0], 1)], 1)
    def encode(self, y): return self.E(self.lift(y))
    def step(self, z, u): return bstep_b(self.A, z, u)
    def decode(self, z): return self.C(z)

def koop_loss(net, Xc_b, U_b, Yn_b):
    y = Xc_b[:, -1]; z = net.encode(y); znext = net.step(z, U_b)
    pred = net.decode(znext); ztrue = net.encode(Yn_b)
    return F.mse_loss(pred, Yn_b) + 0.05 * F.mse_loss(znext, ztrue) + 0.1 * F.mse_loss(net.decode(z), y)

def koop_predict(net, Xc_b, U_b):
    return net.decode(net.step(net.encode(Xc_b[:, -1]), U_b))

def koop_pc(net):
    return lambda Yc, u: net.decode(net.step(net.encode(Yc[-1][None]), u[None])).squeeze(0)

grff = GlobalRFFKoopman(n_y, n_u, Dg=128, r=32, sigma=SIGMA, seed=SEED)
grff = fit_net(grff, koop_loss, koop_predict, epochs=150, lr=1e-3, post_step=cap_A)
with torch.no_grad():
    yp = koop_predict(grff, tXc_va, tU_va).cpu().numpy()
G, Lam, Xi = sens_autograd(koop_pc(grff), want_xi=True)
register("grff", yp, G, Lam, Xi, grff.A[0].detach().cpu().numpy())


# In[30]:


# %% ============================================================
# CELL BL-5 - Koopman autoencoder (learned dictionary) + autograd
# ===============================================================
class KoopmanAE(nn.Module):
    def __init__(self, n_y, n_u, r=32, h=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_y, h), nn.Tanh(), nn.Linear(h, r))
        self.dec = nn.Sequential(nn.Linear(r, h), nn.Tanh(), nn.Linear(h, n_y))
        self.A = nn.Parameter(torch.zeros(n_u + 1, r, r))
        with torch.no_grad():
            self.A[0].copy_(torch.eye(r) + 0.01 * torch.randn(r, r)); self.A[1:].mul_(0.01)
    def encode(self, y): return self.enc(y)
    def step(self, z, u): return bstep_b(self.A, z, u)
    def decode(self, z): return self.dec(z)

kae = KoopmanAE(n_y, n_u, r=32, h=64)
kae = fit_net(kae, koop_loss, koop_predict, epochs=150, lr=1e-3, post_step=cap_A)
with torch.no_grad():
    yp = koop_predict(kae, tXc_va, tU_va).cpu().numpy()
G, Lam, Xi = sens_autograd(koop_pc(kae), want_xi=True)
register("kae", yp, G, Lam, Xi, kae.A[0].detach().cpu().numpy())


# In[31]:


# %% ============================================================
# CELL BL-6 - MLP predictor + Integrated Gradients attribution
# ===============================================================
# Influence = path-averaged Jacobian from a baseline (standardized mean = 0)
# to the query point; this is the continuous IG object, comparable to cstr_Jx.
class MLPpred(nn.Module):
    def __init__(self, n_y, n_u, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_y + n_u, h), nn.Tanh(),
                                 nn.Linear(h, h), nn.Tanh(), nn.Linear(h, n_y))
    def forward(self, y, u): return self.net(torch.cat([y, u], -1))

def mlp_loss(net, Xc_b, U_b, Yn_b):
    return F.mse_loss(net(Xc_b[:, -1], U_b), Yn_b)
def mlp_predict(net, Xc_b, U_b):
    return net(Xc_b[:, -1], U_b)

mlp = MLPpred(n_y, n_u, h=128)
mlp = fit_net(mlp, mlp_loss, mlp_predict, epochs=120, lr=2e-3)
with torch.no_grad():
    yp = mlp_predict(mlp, tXc_va, tU_va).cpu().numpy()

def ig_sens(steps=32):
    G = np.zeros((S_eval, n_y, n_y)); Lam = np.zeros((S_eval, n_y, n_u))
    y0 = torch.zeros(n_y, device=device)          # standardized-mean baseline
    for s in range(S_eval):
        yq = torch.tensor(EVAL_CTX[s, -1], dtype=torch.float32, device=device)
        uq = torch.tensor(EVAL_U[s], dtype=torch.float32, device=device)
        Ga = torch.zeros(n_y, n_y, device=device); La = torch.zeros(n_y, n_u, device=device)
        for a in np.linspace(1.0 / steps, 1.0, steps):
            yp_in = (y0 + float(a) * (yq - y0)).requires_grad_(True)
            up_in = uq.clone().requires_grad_(True)
            out = mlp(yp_in[None], up_in[None]).squeeze(0)
            Ga += torch.autograd.functional.jacobian(
                lambda yy: mlp(yy[None], up_in[None]).squeeze(0), yp_in, vectorize=False)
            La += torch.autograd.functional.jacobian(
                lambda uu: mlp(yp_in[None], uu[None]).squeeze(0), up_in, vectorize=False)
        G[s] = (Ga / steps).detach().cpu().numpy()
        Lam[s] = (La / steps).detach().cpu().numpy()
    return G, Lam

G, Lam = ig_sens()
register("mlp", yp, G, Lam, None, None)   # Stability from mean Jacobian, Xi n/a


# In[32]:


# %% ============================================================
# CELL BL-7 - Neural Granger baselines: GVAR, NAVAR, JRNGC
# ===============================================================
# GVAR: per-lag self-explaining coefficient nets + a state-dependent control head.
class GVAR(nn.Module):
    def __init__(self, n_y, n_u, L, h=64):
        super().__init__(); self.L = L; self.n_y = n_y; self.n_u = n_u
        self.g = nn.ModuleList([nn.Sequential(nn.Linear(n_y, h), nn.Tanh(),
                                              nn.Linear(h, n_y * n_y)) for _ in range(L)])
        self.b = nn.Sequential(nn.Linear(n_y, h), nn.Tanh(), nn.Linear(h, n_y * n_u))
    def forward(self, Xc, u):
        N = Xc.shape[0]; out = Xc.new_zeros(N, self.n_y)
        for k in range(self.L):
            yk = Xc[:, self.L - 1 - k, :]
            Wk = self.g[k](yk).view(N, self.n_y, self.n_y)
            out = out + torch.einsum('nij,nj->ni', Wk, yk)
        B = self.b(Xc[:, -1]).view(N, self.n_y, self.n_u)
        return out + torch.einsum('nij,nj->ni', B, u)

def gvar_loss(net, Xc_b, U_b, Yn_b):
    pred = net(Xc_b, U_b)
    reg = sum(net.g[k](Xc_b[:, -1]).abs().mean() for k in range(net.L))
    return F.mse_loss(pred, Yn_b) + 1e-3 * reg
def gvar_predict(net, Xc_b, U_b): return net(Xc_b, U_b)
def gvar_pc(net): return lambda Yc, u: net(Yc[None], u[None]).squeeze(0)

gvar = GVAR(n_y, n_u, Ldim); gvar = fit_net(gvar, gvar_loss, gvar_predict, epochs=140, lr=1e-3)
with torch.no_grad(): yp = gvar_predict(gvar, tXc_va, tU_va).cpu().numpy()
G, Lam, _ = sens_autograd(gvar_pc(gvar), want_xi=False)
register("gvar", yp, G, Lam, None, None)

# NAVAR: additive per-input MLPs (main-effects only), + additive control.
class NAVAR(nn.Module):
    def __init__(self, n_y, n_u, L, h=48):
        super().__init__(); self.L = L; self.n_y = n_y; self.n_u = n_u
        self.fy = nn.ModuleList([nn.Sequential(nn.Linear(1, h), nn.Tanh(), nn.Linear(h, n_y))
                                 for _ in range(L * n_y)])
        self.fu = nn.ModuleList([nn.Sequential(nn.Linear(1, h), nn.Tanh(), nn.Linear(h, n_y))
                                 for _ in range(n_u)])
        self.bias = nn.Parameter(torch.zeros(n_y))
    def forward(self, Xc, u):
        N = Xc.shape[0]; out = self.bias.expand(N, -1).clone()
        for k in range(self.L):
            for i in range(self.n_y):
                out = out + self.fy[k * self.n_y + i](Xc[:, self.L - 1 - k, i:i + 1])
        for j in range(self.n_u):
            out = out + self.fu[j](u[:, j:j + 1])
        return out

def navar_loss(net, Xc_b, U_b, Yn_b): return F.mse_loss(net(Xc_b, U_b), Yn_b)
def navar_predict(net, Xc_b, U_b): return net(Xc_b, U_b)
def navar_pc(net): return lambda Yc, u: net(Yc[None], u[None]).squeeze(0)

navar = NAVAR(n_y, n_u, Ldim); navar = fit_net(navar, navar_loss, navar_predict, epochs=140, lr=1e-3)
with torch.no_grad(): yp = navar_predict(navar, tXc_va, tU_va).cpu().numpy()
G, Lam, _ = sens_autograd(navar_pc(navar), want_xi=False)
register("navar", yp, G, Lam, None, None)

# JRNGC: joint MLP over the full window+control with a Jacobian-based influence map.
class JRNGC(nn.Module):
    def __init__(self, n_y, n_u, L, h=128):
        super().__init__(); self.L = L; self.n_y = n_y; self.n_u = n_u
        self.net = nn.Sequential(nn.Linear(L * n_y + n_u, h), nn.Tanh(),
                                 nn.Linear(h, h), nn.Tanh(), nn.Linear(h, n_y))
    def forward(self, Xc, u):
        return self.net(torch.cat([Xc.reshape(Xc.shape[0], -1), u], -1))

def jr_loss(net, Xc_b, U_b, Yn_b):
    pred = net(Xc_b, U_b)
    reg = net.net[0].weight.abs().mean()
    return F.mse_loss(pred, Yn_b) + 1e-4 * reg
def jr_predict(net, Xc_b, U_b): return net(Xc_b, U_b)
def jr_pc(net): return lambda Yc, u: net(Yc[None], u[None]).squeeze(0)

jr = JRNGC(n_y, n_u, Ldim); jr = fit_net(jr, jr_loss, jr_predict, epochs=140, lr=1e-3)
with torch.no_grad(): yp = jr_predict(jr, tXc_va, tU_va).cpu().numpy()
G, Lam, _ = sens_autograd(jr_pc(jr), want_xi=False)
register("jrngc", yp, G, Lam, None, None)


# In[33]:


# %% ============================================================
# CELL BL-9 - Proposed model rows (singleton) + selected-pairs variant
# ===============================================================
# "Proposed (lag-typed, singleton)" is the trained `model`. Its sensitivities
# reuse the analytic closed forms already in the class (present lag only).
def proposed_sens(cc):
    G = np.zeros((S_eval, n_y, n_y)); Lam = np.zeros((S_eval, n_y, n_u))
    Xi = np.zeros((S_eval, n_u, n_y, n_y))
    for s in range(S_eval):
        yt = torch.tensor(EVAL_CTX[s, -1], dtype=torch.float32, device=device)
        ut = torch.tensor(EVAL_U[s], dtype=torch.float32, device=device)
        G[s] = cc.jacobian_influence_matrix(yt, u_star=ut, per_lag=True)[:, 0, :].detach().cpu().numpy()
        L2 = np.zeros((n_y, n_u))
        z = cc.encode(torch.tensor(EVAL_CTX[s], dtype=torch.float32, device=device)[None])
        Cw = cc.C.weight
        for i in range(n_u):
            L2[:, i] = ((z @ cc.A_stack[i + 1].T) @ Cw.T).squeeze(0).detach().cpu().numpy()
        Lam[s] = L2
        for i in range(n_u):
            Xi[s, i] = cc.jacobian_influence_matrix(yt, channel=i + 1, per_lag=True)[:, 0, :].detach().cpu().numpy()
    return G, Lam, Xi

# one-step prediction of the proposed model on the same val pairs
with torch.no_grad():
    zc = core.encode(tXc_va)
    zc = core.step(zc, tU_va)
    yp_prop = core.decode(zc).cpu().numpy()
G, Lam, Xi = proposed_sens(core)
register("singleton", yp_prop, G, Lam, Xi, core.A_stack[0].detach().cpu().numpy())  # base for pairs + ablation only; NOT a reported row

# --- Proposed + selected pairs: add pairwise RFF blocks for coupled variables ---
# Retrains a small copy of the model architecture with extra (T_R,C_a),(T_R,C_b)
# product-feature blocks appended to the per-variable lift, everything else identical.
PAIR_LIST = [(2, 0), (2, 1)]   # (T_R,C_a), (T_R,C_b)

class PairAugModel(nn.Module):
    def __init__(self, cc, pair_list, d_pair=64, sigma=SIGMA, seed=SEED):
        super().__init__()
        self.n_y, self.n_u, self.r = cc.n_y, cc.n_u, cc.r
        self.window = cc.window
        # reuse the trained singleton pieces
        self.lift = cc.lift
        self.E = nn.Linear(cc.E.in_features + len(pair_list) * d_pair, cc.r, bias=False)
        with torch.no_grad():
            self.E.weight[:, :cc.E.in_features].copy_(cc.E.weight)
            nn.init.normal_(self.E.weight[:, cc.E.in_features:], std=1e-3)
        self.A_stack = nn.Parameter(cc.A_stack.detach().clone())
        self.C = nn.Linear(cc.r, cc.n_y, bias=False)
        with torch.no_grad(): self.C.weight.copy_(cc.C.weight)
        self.pair_list = pair_list; self.d_pair = d_pair
        gen = torch.Generator().manual_seed(seed + 99)
        self.register_buffer('Wp', torch.randn(len(pair_list), 2, d_pair, generator=gen) / sigma)
        self.register_buffer('bp', 2 * math.pi * torch.rand(len(pair_list), d_pair, generator=gen))
    def pair_feats(self, y_present):
        outs = []
        for p, (a, b) in enumerate(self.pair_list):
            s = y_present[:, a:a + 1] * self.Wp[p, 0] + y_present[:, b:b + 1] * self.Wp[p, 1] + self.bp[p]
            outs.append(torch.cos(s) / math.sqrt(self.d_pair))
        return torch.cat(outs, 1)
    def encode(self, Xc):
        phi = self.lift(Xc)
        return self.E(torch.cat([phi, self.pair_feats(Xc[:, -1])], 1))
    def step(self, z, u): return bstep_b(self.A_stack, z, u)
    def decode(self, z): return self.C(z)

def pair_loss(net, Xc_b, U_b, Yn_b):
    z = net.encode(Xc_b); znext = net.step(z, U_b)
    return F.mse_loss(net.decode(znext), Yn_b) + 0.05 * F.mse_loss(net.decode(z), Xc_b[:, -1])
def pair_predict(net, Xc_b, U_b):
    return net.decode(net.step(net.encode(Xc_b), U_b))
def cap_A_pair(net):
    with torch.no_grad():
        A = net.A_stack
        s0 = torch.linalg.matrix_norm(A[0], ord=2)
        if s0 > 0.99: A[0].mul_(0.99 / s0)
        for i in range(1, A.shape[0]):
            si = torch.linalg.matrix_norm(A[i], ord=2)
            if si > 0.30: A[i].mul_(0.30 / si)

pairm = PairAugModel(core, PAIR_LIST, d_pair=128).to(device)
pairm = fit_net(pairm, pair_loss, pair_predict, epochs=120, lr=5e-4, post_step=cap_A_pair)

def pair_pc(net):
    return lambda Yc, u: net.decode(net.step(net.encode(Yc[None]), u[None])).squeeze(0)
with torch.no_grad():
    yp_pair = pair_predict(pairm, tXc_va, tU_va).cpu().numpy()
G, Lam, Xi = sens_autograd(pair_pc(pairm), want_xi=True)
register("prop2", yp_pair, G, Lam, Xi, pairm.A_stack[0].detach().cpu().numpy())


# In[34]:


# %% ============================================================
# DIAG-1 - Health check on the proposed model (now L=1, control uncapped).
# ===============================================================
import numpy as np, torch
core = getattr(model, "_orig_mod", model)

# (1) Are the spectral caps binding? A_0<=0.99, A_i<=0.30 enforced every step.
with torch.no_grad():
    s0 = torch.linalg.matrix_norm(core.A_stack[0], ord=2).item()
    si = [torch.linalg.matrix_norm(core.A_stack[i], ord=2).item()
          for i in range(1, core.A_stack.shape[0])]
print(f"[cap] ||A_0||_2 = {s0:.3f}  (cap 0.99)")
for i, s in enumerate(si):
    flag = "  <-- AT CAP (control effect is being clipped)" if s > 0.30 - 5e-3 else ""
    print(f"[cap] ||A_{i+1}||_2 = {s:.3f}  (cap 0.30){flag}")

# (2) One-step fit of the proposed model.
print(f"\n[fit] proposed one-step nRMSE = {RESULTS['singleton']['nrmse']:.3f}")

# (3) Where does Gamma error concentrate? Expect the T_R row/col (Arrhenius coupling).
Gp = proposed_sens(core)[0]                       # (S, n_y, n_y)
dP = Gp - Gp.mean(0, keepdims=True); dT = G_TRUE - G_TRUE.mean(0, keepdims=True)
per_entry = np.sqrt(((dP - dT) ** 2).mean(0)) / (np.sqrt((dT ** 2).mean(0)) + 1e-12)
print("\n[gamma] per-entry RelFrobDev (rows=output j, cols=input l):")
print("        " + "".join(f"{s:>8}" for s in STATE_NAMES))
for j, s in enumerate(STATE_NAMES):
    print(f"    {s:>4}: " + "".join(f"{per_entry[j,l]:8.2f}" for l in range(n_y)))

# (4) Lag leakage on a Markov system: all mass should sit at lag 0.
Gpl = np.zeros((core.window,))
for s in range(min(S_eval, 64)):
    yt = torch.tensor(EVAL_CTX[s, -1], dtype=torch.float32, device=device)
    ut = torch.tensor(EVAL_U[s], dtype=torch.float32, device=device)
    Gper = core.jacobian_influence_matrix(yt, u_star=ut, per_lag=True).detach().cpu().numpy()
    Gpl += np.abs(Gper).sum(axis=(0, 2))
Gpl /= Gpl.sum() + 1e-12
print("\n[lag] |Gamma| mass per lag (0=present):",
      "  ".join(f"lag{k}={Gpl[k]:.2f}" for k in range(core.window)))
print("  (Markov CSTR: mass at lag>0 is nuisance that dilutes both fit and Gamma.)")


# In[35]:


# %% ============================================================
# TUNE-1 - Retrain the proposed model with a better recipe + sigma sweep
# ===============================================================
# Changes vs current config: uncap control operators (0.30 -> 1.0), drop to
# L=1 (CSTR is Markov, matches EDMDc's single-lag setting), longer training,
# recon off. Everything else (features, closed-form Gamma/Lambda/Xi) identical.
import numpy as np, torch, torch.nn.functional as F

def train_proposed(cfg):
    L, H = cfg["L"], cfg.get("H", HORIZON_TRAIN)
    Yc, Yt, Ut = build_windows_with_context(Y_tr_list, U_tr_list, L, H)
    tYc = torch.from_numpy(Yc).to(device); tYt = torch.from_numpy(Yt).to(device); tUt = torch.from_numpy(Ut).to(device)
    m = BilinearKoopmanRFFControlModel(
        n_y=n_y, n_u=n_u, d_block=D_BLOCK, r=cfg.get("r", R),
        sigma=cfg["sigma"], learnable_lift=LEARNABLE_LIFT, window=L,
        lift_mode=LIFT_MODE, window_mode=WINDOW_MODE, window_tau=WINDOW_TAU,
        learnable_window=LEARN_WINDOW, seed=SEED).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=cfg.get("lr", LEARNING_RATE), weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=1e-5)
    cap0, capi = cfg.get("cap_A0", 0.99), cfg.get("cap_Ai", 1.0)
    N, bs = tYc.shape[0], BATCH_SIZE
    for ep in range(cfg["epochs"]):
        m.train(); perm = torch.randperm(N, device=device)
        for s in range(0, N - bs, bs):
            idx = perm[s:s + bs]
            loss, _ = koopman_bilinear_windowed_loss(
                m, tYc[idx], tYt[idx], tUt[idx],
                cfg.get("alpha", ALPHA), cfg.get("beta", BETA), cfg.get("gamma", 0.0))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP); opt.step()
            with torch.no_grad():
                A = m.A_stack
                n0 = torch.linalg.matrix_norm(A[0], ord=2)
                if n0 > cap0: A[0].mul_(cap0 / n0)
                for i in range(1, A.shape[0]):
                    ni = torch.linalg.matrix_norm(A[i], ord=2)
                    if ni > capi: A[i].mul_(capi / ni)
        sch.step()
    m.eval(); return m

def register_proposed(key, m, L):
    ctx = np.ascontiguousarray(EVAL_CTX[:, -L:, :])        # (S, L, n_y); G_TRUE/LAM_TRUE are L-invariant
    Xc1 = np.ascontiguousarray(Xc_va[:, -L:, :])
    with torch.no_grad():
        z = m.step(m.encode(torch.from_numpy(Xc1).to(device)), tU_va)
        yp = m.decode(z).cpu().numpy()
    G = np.zeros((S_eval, n_y, n_y)); Lam = np.zeros((S_eval, n_y, n_u)); Xi = np.zeros((S_eval, n_u, n_y, n_y))
    Cw = m.C.weight
    for s in range(S_eval):
        yt = torch.tensor(ctx[s, -1], dtype=torch.float32, device=device)
        ut = torch.tensor(EVAL_U[s], dtype=torch.float32, device=device)
        G[s] = m.jacobian_influence_matrix(yt, u_star=ut, per_lag=True)[:, 0, :].detach().cpu().numpy()
        zc = m.encode(torch.tensor(ctx[s], dtype=torch.float32, device=device)[None])
        for i in range(n_u):
            Lam[s, :, i] = ((zc @ m.A_stack[i + 1].T) @ Cw.T).squeeze(0).detach().cpu().numpy()
            Xi[s, i] = m.jacobian_influence_matrix(yt, channel=i + 1, per_lag=True)[:, 0, :].detach().cpu().numpy()
    register(key, yp, G, Lam, Xi, m.A_stack[0].detach().cpu().numpy())

RECIPE = dict(L=1, epochs=250, cap_Ai=1.0, gamma=0.0, beta=0.02)
SWEEP_MODELS = {}
print("sigma sweep (select on Pearson_Gamma, the attribution metric):")
for sig in [2, 3, 4, 6]:
    mt = train_proposed({**RECIPE, "sigma": float(sig)})
    key = f"sweep_s{sig}"
    register_proposed(key, mt, RECIPE["L"])
    SWEEP_MODELS[key] = mt


# In[36]:


# knee of the Gamma-Lambda fidelity frontier: sigma up helps Gamma, hurts Lambda,
# so select the sigma that balances the two normalized RelFrob objects rather than
import numpy as _np
_keys  = [k for k in RESULTS if k.startswith("sweep_s")]
_rg    = _np.array([RESULTS[k]["relfrob"]     for k in _keys])
_rl    = _np.array([RESULTS[k]["lam_relfrob"] for k in _keys])
_score = _rg / _rg.max() + _rl / _rl.max()
best   = _keys[int(_np.argmin(_score))]
print(f"selected {best} (knee): Pearson={RESULTS[best]['pearson']:+.3f}  "
      f"nRMSE={RESULTS[best]['nrmse']:.3f}  RelFrob_G={RESULTS[best]['relfrob']:.3f}  "
      f"RelFrob_L={RESULTS[best]['lam_relfrob']:.3f}")


# In[37]:


# %% ============================================================
# PROMOTE-2 - retrain pairs with uncapped control (DIAG showed A_1 pinned at cap)
# ===============================================================
# Only change vs BL-9: control operators uncapped 0.30 -> 1.0, longer training.
# Kept at L=3 so it stays compatible with the L=3 sensitivity harness.
def cap_A_pair_uncap(net):
    with torch.no_grad():
        A = net.A_stack
        s0 = torch.linalg.matrix_norm(A[0], ord=2)
        if s0 > 0.99: A[0].mul_(0.99 / s0)
        for i in range(1, A.shape[0]):
            si = torch.linalg.matrix_norm(A[i], ord=2)
            if si > 1.0: A[i].mul_(1.0 / si)

pairm2 = PairAugModel(core, PAIR_LIST, d_pair=128).to(device)
pairm2 = fit_net(pairm2, pair_loss, pair_predict, epochs=250, lr=5e-4,
                 post_step=cap_A_pair_uncap)
with torch.no_grad():
    yp_pair2 = pair_predict(pairm2, tXc_va, tU_va).cpu().numpy()
G, Lam, Xi = sens_autograd(pair_pc(pairm2), want_xi=True)
register("prop2", yp_pair2, G, Lam, Xi, pairm2.A_stack[0].detach().cpu().numpy())


# In[38]:


# %% ============================================================
# STAB-1 - Is the latent operator NATURALLY stable? (projection removed)
# ===============================================================
# Two identical models: one with the original spectral projection
# (||A_0||<=0.99, ||A_i||<=0.30), one with NO projection. Measure the spectral
# radius rho of the effective bilinear operator A(u)=A_0+sum u_i A_i at real
# validation controls. rho is similarity-invariant, so it is a coordinate-free
# stability certificate (unlike ||A||, which depends on the latent basis).
import numpy as np, torch

RECIPE_STAB = dict(L=1, epochs=250, sigma=4.0, gamma=0.0, beta=0.02)   # matches the knee
m_proj = train_proposed({**RECIPE_STAB, "cap_A0": 0.99, "cap_Ai": 0.30})   # enforced stable
m_free = train_proposed({**RECIPE_STAB, "cap_A0": 1e9,  "cap_Ai": 1e9})    # no constraint

U_all = np.concatenate(U_va_list, 0).astype(np.float32)                     # standardized controls
sel   = np.random.default_rng(0).choice(len(U_all), size=min(1024, len(U_all)), replace=False)
U_op  = U_all[sel]

def stab_report(m, name):
    A = m.A_stack.detach().cpu().numpy()                                    # (n_u+1, r, r)
    rho0 = float(np.max(np.abs(np.linalg.eigvals(A[0]))))
    nrm0 = float(np.linalg.norm(A[0], 2))
    rhos = np.empty(len(U_op)); nrms = np.empty(len(U_op))
    for k, u in enumerate(U_op):
        Au = A[0] + sum(u[i] * A[i + 1] for i in range(n_u))
        rhos[k] = np.max(np.abs(np.linalg.eigvals(Au)))
        nrms[k] = np.linalg.norm(Au, 2)
    frac = float((rhos < 1.0).mean())
    print(f"[{name}]")
    print(f"   autonomous : rho(A_0)={rho0:.3f}   ||A_0||_2={nrm0:.3f}")
    print(f"   over u     : rho(A(u)) mean={rhos.mean():.3f} max={rhos.max():.3f}   "
          f"||A(u)|| mean={nrms.mean():.3f} max={nrms.max():.3f}")
    print(f"   STABILITY (frac rho(A(u))<1) = {frac:.3f}\n")
    return dict(rho0=rho0, rhos=rhos, nrms=nrms, frac=frac)

print("=" * 64)
print("NATURAL STABILITY OF THE LEARNED LATENT OPERATOR")
print("=" * 64)
rep_proj = stab_report(m_proj, "projection ON  (||A_0||<=0.99, ||A_i||<=0.30)")
rep_free = stab_report(m_free, "projection OFF (no constraint)")
print("reads: projection guarantees rho(A_0)<1 but not rho(A(u))<1 at large |u|;")
print("       the OFF row shows whether the data alone yields a contractive operator.")


# In[39]:


# %% ============================================================
# STAB-1b - Tighten the control cap so rho(A(u))<1 everywhere
# ===============================================================
# The 7.6% non-contractive points come from A(u)=A_0+sum u_i A_i at large |u|,
# not from A_0. Shrinking the A_i cap pulls the effective operator back inside
# the unit circle. Reports frac-stable vs cap so you can pick the smallest
# projection that gives a clean 1.000 without over-damping prediction.
import numpy as np, torch
print("A_i cap sweep (A_0 cap fixed at 0.99):")
print(f"{'cap_Ai':>7}  {'rho(A_0)':>9}  {'rho(A(u)) max':>13}  {'frac stable':>11}  {'val nRMSE':>9}")
for cap_i in [0.30, 0.20, 0.15, 0.10]:
    ms = train_proposed({**RECIPE_STAB, "cap_A0": 0.99, "cap_Ai": cap_i})
    A  = ms.A_stack.detach().cpu().numpy()
    rho0 = float(np.max(np.abs(np.linalg.eigvals(A[0]))))
    rmax, nst, tot = 0.0, 0, 0
    for u in U_op:
        Au = A[0] + sum(u[i] * A[i + 1] for i in range(n_u))
        rr = float(np.max(np.abs(np.linalg.eigvals(Au))))
        rmax = max(rmax, rr); nst += (rr < 1.0); tot += 1
    with torch.no_grad():
        Xc1 = np.ascontiguousarray(Xc_va[:, -RECIPE_STAB["L"]:, :])
        yp  = ms.decode(ms.step(ms.encode(torch.from_numpy(Xc1).to(device)), tU_va)).cpu().numpy()
    nrmse = m_nrmse(yp, Yn_va)
    print(f"{cap_i:>7.2f}  {rho0:>9.3f}  {rmax:>13.3f}  {nst/tot:>11.3f}  {nrmse:>9.3f}")


# In[40]:


# %% ============================================================
# STAB-1c - Does the decode C suppress the unstable latent directions?
# ===============================================================
# If latent error grows but prediction error saturates, the growth must live in
# directions where C has low gain. Correlate per-eigenmode growth |lambda_i| of
# A_0 with the readout gain ||C v_i|| along that mode's eigenvector.
import numpy as np
A0 = m_free.A_stack[0].detach().cpu().numpy()
C  = m_free.C.weight.detach().cpu().numpy()
w, V = np.linalg.eig(A0)                          # eigenvalues, right eigenvectors
gain = np.linalg.norm(C @ V.real, axis=0)         # readout gain per mode
order = np.argsort(-np.abs(w))
print("mode |lambda|   ||C v||   (sorted by growth)")
for k in order[:8]:
    flag = "  <- unstable" if abs(w[k]) > 1 else ""
    print(f"   {abs(w[k]):.3f}     {gain[k]:.3e}{flag}")
corr = np.corrcoef(np.abs(w), gain)[0, 1]
print(f"\ncorr(|lambda|, ||C v||) = {corr:+.3f}  "
      f"(negative => C attenuates the fast-growing modes, explaining bounded prediction)")


# In[41]:


# %% ============================================================
# STAB-2 - Finite-horizon error bound: rollout error vs the decay envelope
# ===============================================================
import numpy as np, torch, matplotlib.pyplot as plt

@torch.no_grad()
def rollout_error_bound(m, Y_list, U_list, L, H_max, per_run=4, seed=0):
    m.eval(); rng = np.random.default_rng(seed)
    e_emp = np.zeros(H_max); p_emp = np.zeros(H_max); e_bnd = np.zeros(H_max)
    gammas = []; cnt = 0
    for Y, U in zip(Y_list, U_list):
        T = Y.shape[0]
        if T < L + H_max + 1: continue
        starts = rng.choice(range(L - 1, T - H_max - 1),
                            size=min(per_run, T - H_max - L), replace=False)
        for t0 in starts:
            ztrue = [m.encode(torch.tensor(Y[t0 + h - L + 1:t0 + h + 1],
                     dtype=torch.float32, device=device)[None]) for h in range(H_max + 1)]
            z = ztrue[0].clone(); bnd = 0.0
            for h in range(H_max):
                u  = torch.tensor(U[t0 + h], dtype=torch.float32, device=device)
                Au = m.A_stack[0] + sum(u[i] * m.A_stack[i + 1] for i in range(n_u))
                g  = torch.linalg.matrix_norm(Au, ord=2).item(); gammas.append(g)
                eps = (ztrue[h + 1] - ztrue[h] @ Au.T).norm().item()
                bnd = g * bnd + eps                              # rigorous accumulation
                z   = m.step(z, u[None])
                e_emp[h] += (z - ztrue[h + 1]).norm().item()
                p_emp[h] += float(np.linalg.norm(m.decode(z).squeeze(0).cpu().numpy() - Y[t0 + h + 1]))
                e_bnd[h] += bnd
            cnt += 1
    return e_emp / cnt, p_emp / cnt, e_bnd / cnt, np.array(gammas)

H_MAX_STAB = 40
for m, tag in [(m_free, "projection OFF"), (m_proj, "projection ON")]:
    e_emp, p_emp, e_bnd, gam = rollout_error_bound(
        m, Y_va_list, U_va_list, RECIPE_STAB["L"], H_MAX_STAB)
    g_med, g_max = float(np.median(gam)), float(gam.max())
    print(f"[{tag}] gamma=||A(u)||: median={g_med:.3f} max={g_max:.3f}   "
          f"contraction {'HOLDS (max<1)' if g_max < 1 else 'holds in median only' if g_med < 1 else 'FAILS'}")
    xs = np.arange(1, H_MAX_STAB + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].semilogy(xs, e_emp, "o-", ms=3, label="empirical ||e_H||")
    ax[0].semilogy(xs, e_bnd, "--", label="finite-horizon bound")
    ax[0].set_xlabel("horizon H"); ax[0].set_ylabel("latent error")
    ax[0].set_title(f"latent error vs bound  ({tag}, gamma_med={g_med:.2f})")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    ax[1].semilogy(xs, p_emp, "s-", ms=3, color="tab:red")
    ax[1].set_xlabel("horizon H"); ax[1].set_ylabel("prediction error")
    ax[1].set_title("prediction error vs H"); ax[1].grid(alpha=0.3)
    fig.suptitle(f"Finite-horizon stability  —  {tag}", y=1.02)
    fig.tight_layout(); plt.show()


# In[42]:


# %% ============================================================
# STAB-ALL - Uniform operator stability for every method
# ===============================================================
# Effective one-step autonomous operator (observable space, held control).
# rho = spectral radius of the companion form of J = d y_{t+1}/d y-window.
# Stability = fraction of operating points with rho < 1 (locally contractive).
import numpy as np, torch

def _rho_companion(J_lags):                       # J_lags: (n_y, L, n_y), index L-1 = present
    ev = np.linalg.eigvals(companion(J_lags))
    return float(np.max(np.abs(ev))) if np.isfinite(ev).all() else np.inf

def _J_linear_embed(A_present):                   # single-lag operator -> (n_y, Ldim, n_y)
    J = np.zeros((n_y, Ldim, n_y), dtype=np.float64)
    J[:, Ldim - 1, :] = A_present
    return J

def _spec_radii_closure(pc, L):                   # pc(Y_window (L,n_y), u) -> y_next (n_y)
    rhos = np.empty(S_eval)
    for s in range(S_eval):
        Yc = torch.tensor(EVAL_CTX[s, -L:], dtype=torch.float32, device=device)
        u  = torch.tensor(EVAL_U[s],        dtype=torch.float32, device=device)
        try:
            J = torch.autograd.functional.jacobian(lambda Y: pc(Y, u), Yc, vectorize=False)
            rhos[s] = _rho_companion(J.detach().cpu().numpy().astype(np.float64))   # (n_y, L, n_y)
        except Exception:
            rhos[s] = np.inf
    return rhos

# constant-Jacobian linear methods (Schur-stabilized at construction)
A_lags_var = stabilize_lags(W[:,  :ycols].reshape(n_y, Ldim, n_y))
A_lags_sv  = stabilize_lags(Ws[:, :ycols].reshape(n_y, Ldim, n_y))
LINEAR_J = {"var": A_lags_var, "svar": A_lags_sv, "dmdc": _J_linear_embed(A_dmd)}

# one forward predict closure per nonlinear method (differentiable, no torch.no_grad inside)
PC_ALL = {
    "edmdc":  pc_edmd,
    "grff":   koop_pc(grff),
    "kae":    koop_pc(kae),
    "mlp":    (lambda Yc, u: mlp(Yc[-1][None], u[None]).squeeze(0)),
    "gvar":   gvar_pc(gvar),
    "navar":  navar_pc(navar),
    "jrngc":  jr_pc(jr),
    "singleton":  (lambda Yc, u: core.decode(core.step(core.encode(Yc[None]), u[None])).squeeze(0)),
    "prop2":  (pair_pc(pairm2) if 'pairm2' in dir() else pair_pc(pairm)),
}

ORDER = ["var", "svar", "dmdc", "edmdc", "grff", "kae", "mlp", "gvar",
         "navar", "jrngc", "singleton", "prop2"]

print(f"{'method':<10}  {'rho_mean':>9}  {'rho_max':>9}  {'frac rho<1':>11}")
for key in ORDER:
    if key not in RESULTS:
        continue
    if key in LINEAR_J:
        rhos = np.full(S_eval, _rho_companion(LINEAR_J[key]))
    else:
        rhos = _spec_radii_closure(PC_ALL[key], Ldim)
    stab = float(np.mean(rhos < 1.0))
    RESULTS[key]["stab_eig"]      = RESULTS[key].get("stab")    # keep the old value
    RESULTS[key]["stab_rho_mean"] = float(np.mean(rhos))
    RESULTS[key]["stab_rho_max"]  = float(np.max(rhos))
    RESULTS[key]["stab"]          = stab                        # overwrite table column
    print(f"{key:<10}  {np.mean(rhos):>9.3f}  {np.max(rhos):>9.3f}  {stab:>11.3f}")


# In[43]:


# %% ============================================================
# SF1-DIAG - Why is S-F1 identical? Recompute per-point Lambda + diagnose
# ===============================================================
# m_sf1 thresholds the MEAN Lambda per row (15% of row max) with only n_u=2
# controls; every method recovers the same dominant control per output with the
# same sign, so tp / precision / recall / F1 are identical by construction.
# We rebuild per-point Lambda for every method (reusing the same closures the
# baselines were registered with) so a per-point signed-support F1 can vary.
import numpy as np, torch

LAM_STORE = {}
LAM_STORE["var"]   = np.repeat(W[:,  ycols:][None], S_eval, 0)      # constant B
LAM_STORE["svar"]  = np.repeat(Ws[:, ycols:][None], S_eval, 0)      # constant B
LAM_STORE["dmdc"]  = np.repeat(B_dmd[None], S_eval, 0)              # constant B
LAM_STORE["edmdc"] = sens_autograd(pc_edmd, want_xi=False)[1]
LAM_STORE["grff"]  = sens_autograd(koop_pc(grff), want_xi=False)[1]
LAM_STORE["kae"]   = sens_autograd(koop_pc(kae),  want_xi=False)[1]
LAM_STORE["mlp"]   = ig_sens()[1]                                  # IG attribution (its own object)
LAM_STORE["gvar"]  = sens_autograd(gvar_pc(gvar),   want_xi=False)[1]
LAM_STORE["navar"] = sens_autograd(navar_pc(navar), want_xi=False)[1]
LAM_STORE["jrngc"] = sens_autograd(jr_pc(jr),       want_xi=False)[1]
LAM_STORE["singleton"] = proposed_sens(core)[1]
LAM_STORE["prop2"] = sens_autograd(pair_pc(pairm2) if 'pairm2' in dir() else pair_pc(pairm),
                                   want_xi=False)[1]

# ---- diagnostic: show the identical mean-Lambda support pattern across methods ----
print("true support (rows=state, cols=[F, Q_dot]):", mask_supp.astype(int).ravel().tolist())
print("true signs (mean)                          :", LAMBDA_SIGN_TRUE.astype(int).ravel().tolist())
print(f"\n{'method':<10} {'pred_supp (flat)':>18} {'tp':>3} {'P':>3} {'M':>3} {'meanF1':>7}")
for key in ["var","svar","dmdc","edmdc","grff","kae","mlp","gvar","navar","jrngc","singleton","prop2"]:
    if key not in LAM_STORE: continue
    Lm = LAM_STORE[key].mean(0)
    m = np.abs(Lm); thr = np.maximum(0.15 * m.max(1, keepdims=True), 1e-12)
    pred = m >= thr; sok = (np.sign(Lm) == LAMBDA_SIGN_TRUE)
    tp = int((pred & mask_supp & sok).sum()); P = int(pred.sum()); M = int(mask_supp.sum())
    prec = tp / max(P, 1); rec = tp / max(M, 1); f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    print(f"{key:<10} {str(pred.astype(int).ravel().tolist()):>18} {tp:>3} {P:>3} {M:>3} {f1:>7.3f}")

# ---- per-point signed-support F1 (discriminative) ----
def m_sf1_pointwise(Lam_pred, frac=0.15):
    """Signed-support F1 evaluated at each operating point, then averaged.
    Support: per output row, controls with |Lambda| >= frac * row-max.
    Correct = predicted-support AND true structural support AND matching the
    TRUE per-point sign of Lambda; a state-independent (constant) Lambda cannot
    track operating-point sign flips (e.g. d T_R/dF = T_in - T_R), so it loses
    hits where the true sign flips."""
    S = Lam_pred.shape[0]; f1 = np.empty(S)
    for s in range(S):
        Lp = Lam_pred[s]; m = np.abs(Lp)
        thr = np.maximum(frac * m.max(1, keepdims=True), 1e-12)
        pred = m >= thr
        sok  = (np.sign(Lp) == np.sign(LAM_TRUE[s]))
        tp = int((pred & mask_supp & sok).sum())
        P  = int(pred.sum()); M = int(mask_supp.sum())
        prec = tp / max(P, 1); rec = tp / max(M, 1)
        f1[s] = 2 * prec * rec / max(prec + rec, 1e-12)
    return float(f1.mean())

print(f"\n{'method':<10} {'S-F1 (mean Lam)':>16} {'S-F1 (per-point)':>18}")
for key, Lam in LAM_STORE.items():
    if key not in RESULTS: continue
    RESULTS[key]["sf1_pt"] = m_sf1_pointwise(Lam)
    print(f"{key:<10} {RESULTS[key]['sf1']:>16.3f} {RESULTS[key]['sf1_pt']:>18.3f}")


# In[44]:


# %% ============================================================
# BL-10e - Table reading per-point S-F1 straight from LAM_STORE (desync-proof)
# ===============================================================
# Recomputes sf1_pt inline from LAM_STORE so the printed column cannot fall back
# to the stale saturated value. Run SF1-DIAG immediately before this cell.
ROWS = [
    ("VAR/ARX", "var", False),
    ("Sparse VAR (Granger)", "svar", False),
    ("DMDc", "dmdc", False),
    ("EDMDc (nonlinear dictionary)", "edmdc", False),
    ("Global RFF Koopman + autograd", "grff", True),
    ("Koopman AE (learned dict.) + autograd", "kae", True),
    ("MLP/TCN + IG", "mlp", False),
    ("GVAR", "gvar", False),
    ("NAVAR", "navar", False),
    ("JRNGC", "jrngc", False),
    ("Proposed", "prop2", True),
]
FORCE_LINEAR = {"var", "svar", "dmdc"}

def _c(v, fmt="{:.3f}"):
    return "n/a" if v is None else fmt.format(v)

assert all(k in LAM_STORE for _, k, _ in ROWS), "run SF1-DIAG first (LAM_STORE missing)"

print("\\begin{tabular}{lccccccc}")
print("\\toprule")
print("Method & nRMSE $\\downarrow$ & RelFrobDev$_\\Gamma$ $\\downarrow$ & "
      "PearsonDev$_\\Gamma$ $\\uparrow$ & RelFrob$_\\Lambda$ $\\downarrow$ & "
      "S-F1$_\\Lambda$ $\\uparrow$ & $\\Xi$ ratio & Stability $\\uparrow$ \\\\")
print("\\midrule")
for name, key, has_xi in ROWS:
    r = RESULTS[key]
    sf_val = m_sf1_pointwise(LAM_STORE[key])       # recompute here, no stale read
    if key in FORCE_LINEAR:
        rf, pe = "1.000", "0.000"
    else:
        rf, pe = f"{r['relfrob']:.3f}", f"{r['pearson']:.3f}"
    lam = _c(r.get("lam_relfrob"))
    xi  = "n/a" if (not has_xi or r["xiratio"] is None) else f"{r['xiratio']:.3f}"
    st  = f"{r['stab']:.3f}"
    print(f"{name:<36s} & {r['nrmse']:.3f} & {rf} & {pe} & {lam} & "
          f"{sf_val:.3f} & {xi} & {st} \\\\")
print("\\bottomrule")
print("\\end{tabular}")


# In[45]:


# %% ============================================================
# FIG-RECOVERY-PROP2 - regenerate the combined figure from the REPORTED model
# (prop2 = pairs), aggregated over EVAL points, annotations == Table 2 / S-table.
# Run after SF1-DIAG / BL-10e.
# ===============================================================
import numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

_pc = pair_pc(pairm2) if 'pairm2' in dir() else pair_pc(pairm)
Gp, Lamp, Xip = sens_autograd(_pc, want_xi=True)          # (S,ny,ny),(S,ny,nu),(S,nu,ny,ny)
Lam_learn_m = Lamp.mean(0); G_learn_m = Gp.mean(0); Xi_learn_m = Xip.mean(0)
Lam_true_m  = LAM_TRUE.mean(0); G_true_m = G_TRUE.mean(0) # standardized truths at eval pts
iF = INPUT_NAMES.index("F"); iQ = 1 - iF
Xi_true_F = Xi_true[iF]                                    # analytic Xi^(F) (model-independent)

CMAP = LinearSegmentedColormap.from_list("pal_div", [PAL["sens"], "white", PAL["pred"]])
cols = [
    (Lam_true_m, Lam_learn_m, STATE_NAMES, INPUT_NAMES, r"$\Lambda=\partial\hat y/\partial u$",
     f"RelFrob = {RESULTS['prop2']['lam_relfrob']:.3f}"),
    (G_true_m,   G_learn_m,   STATE_NAMES, STATE_NAMES, r"$\Gamma=\partial\hat y/\partial y$",
     f"PearsonDev = {RESULTS['prop2']['pearson']:.2f}"),
    (Xi_true_F,  Xi_learn_m[iF], STATE_NAMES, STATE_NAMES, r"$\Xi^{(F)}=\partial^2\hat y/\partial F\partial y$",
     r"$\|\Xi^{(\dot Q)}\|/\|\Xi^{(F)}\|=$" + f"{RESULTS['prop2']['xiratio']:.2f} (true ~0.01)"),
]

fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.2), constrained_layout=True)
for c, (Mt, Ml, ylab, xlab, title, note) in enumerate(cols):
    vmax = float(np.abs(np.r_[Mt.ravel(), Ml.ravel()]).max()) or 1e-9
    for r, M in enumerate([Mt, Ml]):
        ax = axes[r, c]; ax.grid(False)
        im = ax.imshow(M, cmap=CMAP, vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(xlab))); ax.set_xticklabels(xlab, fontsize=9)
        ax.set_yticks(range(len(ylab))); ax.set_yticklabels(ylab, fontsize=9)
        if r == 0: ax.set_title(title, fontsize=11.5)
        if c == 0: ax.set_ylabel("analytic" if r == 0 else "learned", fontsize=11)
    fig.colorbar(im, ax=[axes[0, c], axes[1, c]], fraction=0.046, pad=0.02)
    axes[1, c].annotate(note, (0.03, 0.06), xycoords="axes fraction",
                        fontsize=8.5, color=PAL["bound"])

fig.suptitle("Closed-form sensitivity recovery on the CSTR", fontsize=13)
fig.savefig(f"{OUT_PREFIX}_recovery_combined.png")
fig.savefig(f"{OUT_PREFIX}_recovery_combined.pdf")
plt.show()
print("prop2 fig annotations:",
      f"RelFrob_L={RESULTS['prop2']['lam_relfrob']:.3f}",
      f"PearsonDev_G={RESULTS['prop2']['pearson']:.3f}",
      f"Xi_ratio={RESULTS['prop2']['xiratio']:.3f}")


# ## Added: multi-seed aggregation + CSTR ablation study
# 
# The reported **Proposed** is `prop2` (per-variable singleton **+ selected pairs**) everywhere.
# `prop1` has been renamed to the internal key `singleton`: it is still trained (it is the base
# for the pairs model and for the ablation study) but is **not** a reported row and does not drive
# any figure. The paper figure `koopman_cstr_recovery_combined.pdf` is written **only** by
# `FIG-RECOVERY-PROP2`; the singleton `FIG-RECOVERY` now writes `..._singleton_diag.pdf`.
# 
# **Seeds.** The notebook runs a single `SEED`. To get the "mean over 10 seeds" the caption claims,
# set `SEED = 0,1,...,9` at the top and re-run the whole notebook once per seed (the data cache keys
# on `SEED`, so data regenerates automatically). `SEED-LOG` appends each run's reported rows;
# `SEED-AGGREGATE` prints the mean$\pm$std table across all logged seeds.

# In[46]:


# %% ============================================================
# SEED-LOG - append this run's reported rows to a per-seed log
# Run at the END, once per SEED (set SEED at the top and re-run the notebook).
# ===============================================================
import pickle, os
LOG_PATH = f"{OUT_PREFIX}_seedlog.pkl"
REPORTED = {  # display name -> RESULTS key   (prop2 = the reported Proposed)
    "VAR/ARX":"var", "Sparse VAR (Granger)":"svar", "DMDc":"dmdc",
    "EDMDc (nonlinear dictionary)":"edmdc", "Global RFF Koopman + AD":"grff",
    "Koopman AE + AD":"kae", "MLP/TCN + IG":"mlp",
    "GVAR":"gvar", "NAVAR":"navar", "JRNGC":"jrngc", "Proposed":"prop2",
}
COLS = ["nrmse","relfrob","pearson","lam_relfrob","sf1_pt","xiratio","stab"]
row = {name: {c: RESULTS[k].get(c) for c in COLS}
       for name,k in REPORTED.items() if k in RESULTS}
log = pickle.load(open(LOG_PATH,"rb")) if os.path.exists(LOG_PATH) else {}
log[int(SEED)] = row
pickle.dump(log, open(LOG_PATH,"wb"))
print(f"logged SEED={SEED}. seeds in log: {sorted(log)}")


# In[47]:


# %% ============================================================
# SEED-AGGREGATE - mean +/- std across all logged seeds; prints LaTeX
# ===============================================================
import pickle, numpy as np
log = pickle.load(open(f"{OUT_PREFIX}_seedlog.pkl","rb"))
seeds = sorted(log)
print(f"{len(seeds)} seeds aggregated: {seeds}")
names = list(log[seeds[0]].keys())
COLS = ["nrmse","relfrob","pearson","lam_relfrob","sf1_pt","xiratio","stab"]
HEAD = ["nRMSE $\\downarrow$","RelFrobDev$_\\Gamma$ $\\downarrow$","PearsonDev$_\\Gamma$ $\\uparrow$",
        "RelFrob$_\\Lambda$ $\\downarrow$","S-F1$_\\Lambda$ $\\uparrow$","$\\Xi$ ratio","Contr. $\\uparrow$"]
def agg(name,c):
    vals=[log[s][name][c] for s in seeds
          if name in log[s] and log[s][name].get(c) is not None]
    return (float(np.mean(vals)), float(np.std(vals))) if vals else None
print("\n% mean +/- std over "+str(len(seeds))+" seeds")
print("\\begin{tabular}{l"+"c"*len(COLS)+"}")
print("\\toprule")
print("Method & "+" & ".join(HEAD)+" \\\\")
print("\\midrule")
for name in names:
    out=[]
    for c in COLS:
        a=agg(name,c)
        out.append("n/a" if a is None else f"{a[0]:.3f}$\\pm${a[1]:.3f}")
    print(f"{name} & "+" & ".join(out)+" \\\\")
print("\\bottomrule")
print("\\end{tabular}")


# ### CSTR ablation study
# 
# Impact of each design component, evaluated on the same L=1 held-out operating points and
# metrics as the main CSTR table. Two rows are read from already-trained models (the singleton
# base, and the global-RFF baseline); two rows retrain the model with one component removed.
# Lag-typing and window-length ablations belong on the **lagged** synthetic system (CSTR is
# Markov, L=1, so both would be near-identical here) and are therefore not run in this notebook.

# In[48]:


# %% ============================================================
# ABLATION (CSTR) - impact of each design component on recovery
# ===============================================================
# Reuses the L=1 eval infrastructure (EVAL_CTX, G_TRUE, LAM_TRUE, mask_supp, the m_*
# metrics) and the proven recipe of train_proposed. train_ablation mirrors it with two
# extra switches: add_constant (constant coordinate on/off) and freeze_control (zero the
# bilinear control operators A_i, i>=1, every step).
import numpy as np, torch, torch.nn as nn, math

def train_ablation(sigma=SIGMA, L=1, epochs=250, add_constant=True,
                   freeze_control=False, lift_mode=LIFT_MODE):
    Yc, Yt, Ut = build_windows_with_context(Y_tr_list, U_tr_list, L, HORIZON_TRAIN)
    tYc = torch.from_numpy(Yc).to(device); tYt = torch.from_numpy(Yt).to(device); tUt = torch.from_numpy(Ut).to(device)
    m = BilinearKoopmanRFFControlModel(
        n_y=n_y, n_u=n_u, d_block=D_BLOCK, r=R, sigma=sigma,
        learnable_lift=LEARNABLE_LIFT, window=L, lift_mode=lift_mode,
        window_mode=WINDOW_MODE, window_tau=WINDOW_TAU,
        learnable_window=LEARN_WINDOW, seed=SEED).to(device)
    if not add_constant:                                  # drop the constant coordinate
        base = m.lift.base_lift
        if lift_mode == 'lag_typed':
            m.lift = LagTypedLift(base, window_size=L, add_constant=False)
        else:
            m.lift = GaussianTimeWindowLift(base, window_size=L, mode=WINDOW_MODE,
                                            tau=WINDOW_TAU, learnable_weights=LEARN_WINDOW,
                                            seed=SEED, add_constant=False)
        m.D_enc = m.lift.D; m.D = m.lift.D
        m.E = nn.Linear(m.D_enc, m.r, bias=False)
        m = m.to(device)
    opt = torch.optim.Adam(m.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    N, bs = tYc.shape[0], BATCH_SIZE
    for ep in range(epochs):
        m.train(); perm = torch.randperm(N, device=device)
        for s in range(0, N - bs, bs):
            idx = perm[s:s + bs]
            loss, _ = koopman_bilinear_windowed_loss(m, tYc[idx], tYt[idx], tUt[idx], ALPHA, BETA, 0.0)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP); opt.step()
            with torch.no_grad():
                A = m.A_stack
                n0 = torch.linalg.matrix_norm(A[0], ord=2)
                if n0 > 0.99: A[0].mul_(0.99 / n0)
                if freeze_control:
                    A[1:].zero_()                          # remove bilinear control
                else:
                    for i in range(1, A.shape[0]):
                        ni = torch.linalg.matrix_norm(A[i], ord=2)
                        if ni > 1.0: A[i].mul_(1.0 / ni)
        sch.step()
    m.eval(); return m

def eval_ablation_L1(m):
    with torch.no_grad():
        yp = m.decode(m.step(m.encode(tXc_va), tU_va)).cpu().numpy()
    G = np.zeros((S_eval, n_y, n_y)); Lam = np.zeros((S_eval, n_y, n_u)); Xi = np.zeros((S_eval, n_u, n_y, n_y))
    Cw = m.C.weight
    for s in range(S_eval):
        yt = torch.tensor(EVAL_CTX[s, -1], dtype=torch.float32, device=device)
        ut = torch.tensor(EVAL_U[s], dtype=torch.float32, device=device)
        G[s] = m.jacobian_influence_matrix(yt, u_star=ut, per_lag=True)[:, 0, :].detach().cpu().numpy()
        zc = m.encode(torch.tensor(EVAL_CTX[s], dtype=torch.float32, device=device)[None])
        for i in range(n_u):
            Lam[s, :, i] = ((zc @ m.A_stack[i + 1].T) @ Cw.T).squeeze(0).detach().cpu().numpy()
            Xi[s, i]     = m.jacobian_influence_matrix(yt, channel=i + 1, per_lag=True)[:, 0, :].detach().cpu().numpy()
    return dict(nrmse=m_nrmse(yp, Yn_va), relfrob=m_relfrobdev(G), pearson=m_pearsondev(G),
                lam_relfrob=m_lambda_relfrob(Lam), sf1=m_sf1_pointwise(Lam),
                xiratio=m_xiratio(Xi.mean(0)), stab=m_stability(m.A_stack[0].detach().cpu().numpy()))

def _reuse(key):
    r = RESULTS[key]
    return dict(nrmse=r["nrmse"], relfrob=r["relfrob"], pearson=r["pearson"],
                lam_relfrob=r.get("lam_relfrob"), sf1=r.get("sf1_pt", r.get("sf1")),
                xiratio=r.get("xiratio"), stab=r.get("stab"))

print("running CSTR ablations (2 reused rows + 2 retrained rows) ...")
ABL = [
    ("Proposed (singleton + selected pairs)", _reuse("prop2")),
    ("$-$ selected pairs (singleton)",         _reuse("singleton")),
    ("$-$ per-variable lift (global RFF)",      _reuse("grff")),
    ("$-$ bilinear control",                    eval_ablation_L1(train_ablation(freeze_control=True))),
    ("$-$ constant coordinate",                 eval_ablation_L1(train_ablation(add_constant=False))),
]

COLS = ["nrmse","relfrob","pearson","lam_relfrob","sf1","xiratio","stab"]
HEAD = ["nRMSE $\\downarrow$","RelFrobDev$_\\Gamma$ $\\downarrow$","PearsonDev$_\\Gamma$ $\\uparrow$",
        "RelFrob$_\\Lambda$ $\\downarrow$","S-F1$_\\Lambda$ $\\uparrow$","$\\Xi$ ratio","Contr. $\\uparrow$"]
def _f(v): return "n/a" if v is None else f"{v:.3f}"
print("\n\\begin{tabular}{l" + "c"*len(COLS) + "}")
print("\\toprule")
print("Variant & " + " & ".join(HEAD) + " \\\\")
print("\\midrule")
for name, r in ABL:
    print(f"{name} & " + " & ".join(_f(r[c]) for c in COLS) + " \\\\")
print("\\bottomrule")
print("\\end{tabular}")

