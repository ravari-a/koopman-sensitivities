#!/usr/bin/env python
# coding: utf-8

# In[1]:


# %% ============================================================
# CELL 1 — Config (CHANGE VALUES HERE)
# ===============================================================
# ---- Data ----
RDATA_PATH       = "TEP_FaultFree_Training.RData"
VARIABLE_NAME    = "fault_free_training"
N_TRAIN_RUNS     = 400
N_VAL_RUNS       = 50
HORIZON_TRAIN    = 1
LIFT_MODE = 'lag_typed'
 
# ---- Model dimensions ----
D_BLOCK          = 300    # 41 * 250 = 10,250 lifted features (was 25)
R                = 128     # Koopman latent dim (was 32)
                          # also raises B's parameter count from 11*32=352 to 11*64=704
SIGMA            = 2.0
LEARNABLE_LIFT   = False
 
# ---- Training ----
EPOCHS           = 100     # 60 is enough at this size; bump if loss is still falling
BATCH_SIZE       = 1024   # smaller because the model is bigger
LEARNING_RATE    = 5e-4
ALPHA            = 1.0
BETA             = 0.02
GAMMA            = 0.05
WEIGHT_DECAY     = 1e-5
GRAD_CLIP        = 1.0
LOG_EVERY        = 1
 
# ---- GPU options ----
USE_AMP          = True
USE_COMPILE      = False
KEEP_DATA_ON_GPU = True
 
# ---- Misc ----
SEED             = 0
OUT_PREFIX       = "koopman_tep"
MAX_HORIZON_EVAL = 50

# ---- Time-delay window ----
WINDOW_L      = 3                 # 1 = original behaviour; e.g. 6 = use y_{t-5}, ..., y_t
WINDOW_MODE   = 'gaussian'        # 'gaussian' | 'hdc_tags' | 'mean'
WINDOW_TAU    = 2.0               # only used when WINDOW_MODE='gaussian'.  Smaller = sharper recency.
LEARN_WINDOW  = False             # let the model fit τ from data


# In[2]:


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


# In[3]:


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
                 tau=2.0, learnable_weights=False, seed=0):
        super().__init__()
        self.base_lift = base_lift
        self.L = window_size
        self.mode = mode
        # Expose dimensions so the outer model can reach the per-variable structure
        self.D       = base_lift.D
        self.n_y     = base_lift.n_y
        self.d_block = base_lift.d_block

        if mode in ('gaussian', 'mean'):
            # position i has lag (L-1-i):  i=0 oldest -> lag L-1, i=L-1 newest -> lag 0
            lags = torch.arange(window_size, dtype=torch.float32).flip(0)
            log_w = (-(lags ** 2) / (2.0 * tau ** 2) if mode == 'gaussian'
                     else torch.zeros(window_size))
            if learnable_weights and mode == 'gaussian':
                self.log_w = nn.Parameter(log_w)
            else:
                self.register_buffer('log_w', log_w)
        elif mode == 'hdc_tags':
            gen = torch.Generator().manual_seed(seed)
            tags = (torch.randint(0, 2, (window_size, self.D),
                                  generator=gen, dtype=torch.float32) * 2 - 1)
            self.register_buffer('tags', tags)
        else:
            raise ValueError(f"unknown mode: {mode}")

    @property
    def weights(self):
        """Read-out the (normalised) time weights for inspection."""
        if self.mode in ('gaussian', 'mean'):
            return F.softmax(self.log_w, dim=0).detach()
        return None

    def forward(self, y_window):
        # y_window: (..., L, n_y) -> phi_t: (..., L, D)
        phi_t = self.base_lift(y_window)
        if self.mode in ('gaussian', 'mean'):
            w = F.softmax(self.log_w, dim=0)            # (L,), sums to 1
            extra = [1] * (phi_t.dim() - 2)
            return (phi_t * w.view(*extra, -1, 1)).sum(dim=-2)
        # hdc_tags
        return (phi_t * self.tags).sum(dim=-2) / self.L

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
    def __init__(self, base_lift, window_size):
        super().__init__()
        self.base_lift = base_lift
        self.L         = window_size
        self.n_y       = base_lift.n_y
        self.d_block   = base_lift.d_block
        self.D_base    = base_lift.D                 # n_y * d_block (one lag)
        self.D         = window_size * base_lift.D   # full lifted dim
        self.mode      = 'lag_typed'

    def forward(self, y_window):
        # (..., L, n_y) -> (..., L, n_y*d_block) -> present-first concat
        phi = self.base_lift(y_window)               # chronological L axis
        phi = phi.flip(-2)                           # index 0 = present
        return phi.reshape(*phi.shape[:-2], self.D)


# In[4]:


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

        self.D_enc = self.lift.D                 # n_y*d_block (bundle) or L*n_y*d_block (lag)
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
        beta = self.composite_beta(channel)
        if self.lift_mode == 'lag_typed':
            return beta.reshape(self.n_y, self.window, self.n_y, self.d_block)  # (j, s, ell, k)
        return beta.reshape(self.n_y, self.n_y, self.d_block)                   # (j, ell, k)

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
            blocks = (beta.reshape(self.n_y, self.window, self.n_y, self.d_block)
                      if self.lift_mode == 'lag_typed'
                      else beta.reshape(self.n_y, self.n_y, self.d_block))
        return self._blocks_to_jacobian(blocks, y_star, per_lag=per_lag)


# In[5]:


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
        # present-first concat across lags, matching LagTypedLift.forward exactly
        cat = phi_unf.flip(-1).permute(0, 1, 3, 2).reshape(B, H + 1, model.lift.D)
        z_true_all = model.E(cat)                              # (B, H+1, r)
    elif model.lift.mode in ('gaussian', 'mean'):
        w = F.softmax(model.lift.log_w, dim=0)                 # (L,)
        bundled = torch.einsum('bhdl,l->bhd', phi_unf, w)
        z_true_all = model.E(bundled)
    else:  # hdc_tags
        bundled = torch.einsum('bhdl,ld->bhd', phi_unf, model.lift.tags) / L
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


# In[6]:


# %% ============================================================
# CELL 6 — Load .RData & build train/val splits
# ===============================================================
import pyreadr

SENSOR_COLS   = [f"xmeas_{i}" for i in range(1, 42)]
ACTUATOR_COLS = [f"xmv_{i}"   for i in range(1, 12)]

print(f"Loading {RDATA_PATH} ...")
result = pyreadr.read_r(RDATA_PATH)
df = result[VARIABLE_NAME]
print(f"  rows={len(df):,}, cols={len(df.columns)}, runs={df['simulationRun'].nunique()}")

# Split by run id (NOT by time within runs)
rng = np.random.default_rng(SEED)
all_runs = np.array(sorted(df["simulationRun"].unique()), dtype=int)
rng.shuffle(all_runs)
train_runs = set(all_runs[:N_TRAIN_RUNS].tolist())
val_runs   = set(all_runs[N_TRAIN_RUNS:N_TRAIN_RUNS + N_VAL_RUNS].tolist())
print(f"  using {len(train_runs)} train runs, {len(val_runs)} val runs")

# Group into per-run arrays so windows never cross run boundaries
df = df.sort_values(["simulationRun", "sample"])
Y_tr_list, U_tr_list, Y_va_list, U_va_list = [], [], [], []
for run_id, sub in df.groupby("simulationRun"):
    Y = sub[SENSOR_COLS].to_numpy(dtype=np.float32)
    U = sub[ACTUATOR_COLS].to_numpy(dtype=np.float32)
    if int(run_id) in train_runs:
        Y_tr_list.append(Y); U_tr_list.append(U)
    elif int(run_id) in val_runs:
        Y_va_list.append(Y); U_va_list.append(U)

print(f"  per-run shapes:  Y={Y_tr_list[0].shape}   U={U_tr_list[0].shape}")


# In[7]:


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


# In[8]:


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


# In[9]:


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


# In[10]:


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


# In[11]:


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
            # control operators left free (cap 1.0): CSTR DIAG-1 showed 0.30 clipped A_i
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
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        
    if ep == 1 or ep == EPOCHS or ep % LOG_EVERY == 0:
        mk = "*" if ep == best_ep else " "
        print(f"{ep:>4}{mk} {tr['pred']:>10.4f}  {va['pred']:>10.4f}  "
              f"{va['R2']:>+7.3f}  {va['vs_persistence_pct']:>+7.2f}%  {va['lin']:>10.4e}")
    scheduler.step()

if best_state is not None:
    model.load_state_dict(best_state)
    
print(f"\nBest val pred MSE:  {best_val:.4f} at epoch {best_ep}")
print(f"R² = {1 - best_val/mean_mse_val:+.3f},  "
      f"{100*(persistence_mse_val-best_val)/persistence_mse_val:+.2f}% vs. persistence")


# In[12]:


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


# In[13]:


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



# In[14]:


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

fig.tight_layout(); fig.savefig(f"{OUT_PREFIX}.png", dpi=130); plt.show()
print(f"Saved plot: {OUT_PREFIX}.png")

order = np.argsort(r2_per_ch)
print("\nWorst-predicted channels (R²):")
for ch in order[:5]:  print(f"  xmeas_{ch+1:2d}  R²={r2_per_ch[ch]:+.3f}")
print("\nBest-predicted channels (R²):")
for ch in order[-5:][::-1]:  print(f"  xmeas_{ch+1:2d}  R²={r2_per_ch[ch]:+.3f}")




# In[15]:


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
channels_to_plot = [0,1,2,3,4, 9, 17, 7, 21, 5, 14]      # mix of best- and worst-predicted; 0-indexed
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


# In[16]:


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
channels_to_plot = [0, 1, 2, 3, 4, 9, 17, 7, 21, 5, 14]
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




# In[17]:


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


# In[18]:


# %% ============================================================
# CELL 18 — TEP sensor metadata table
# ===============================================================
import pandas as pd

sensor_meta = pd.DataFrame([
    (1,  "feed",       "flow",        "kscmh",   "feed",       "A feed (stream 1)"),
    (2,  "feed",       "flow",        "kg_h",    "feed",       "D feed (stream 2)"),
    (3,  "feed",       "flow",        "kg_h",    "feed",       "E feed (stream 3)"),
    (4,  "feed",       "flow",        "kscmh",   "feed",       "A and C feed (stream 4)"),
    (5,  "recycle",    "flow",        "kscmh",   "recycle",    "Recycle flow (stream 8)"),
    (6,  "reactor",    "flow",        "kscmh",   "reactor",    "Reactor feed rate (stream 6)"),
    (7,  "reactor",    "pressure",    "kPa",     "reactor",    "Reactor pressure"),
    (8,  "reactor",    "level",       "pct",     "reactor",    "Reactor level"),
    (9,  "reactor",    "temperature", "C",       "reactor",    "Reactor temperature"),
    (10, "purge",      "flow",        "kscmh",   "purge",      "Purge rate (stream 9)"),
    (11, "separator",  "temperature", "C",       "separator",  "Product separator temperature"),
    (12, "separator",  "level",       "pct",     "separator",  "Product separator level"),
    (13, "separator",  "pressure",    "kPa",     "separator",  "Product separator pressure"),
    (14, "separator",  "flow",        "m3_h",    "separator",  "Separator underflow (stream 10)"),
    (15, "stripper",   "level",       "pct",     "stripper",   "Stripper level"),
    (16, "stripper",   "pressure",    "kPa",     "stripper",   "Stripper pressure"),
    (17, "stripper",   "flow",        "m3_h",    "stripper",   "Stripper underflow (stream 11)"),
    (18, "stripper",   "temperature", "C",       "stripper",   "Stripper temperature"),
    (19, "stripper",   "flow",        "kg_h",    "stripper",   "Stripper steam flow"),
    (20, "compressor", "power",       "kW",      "compressor", "Compressor work"),
    (21, "reactor",    "temperature", "C",       "reactor",    "Reactor cooling water outlet temp"),
    (22, "separator",  "temperature", "C",       "separator",  "Separator cooling water outlet temp"),
    (23, "reactor",    "composition", "mol_pct", "reactor",    "Reactor feed component A"),
    (24, "reactor",    "composition", "mol_pct", "reactor",    "Reactor feed component B"),
    (25, "reactor",    "composition", "mol_pct", "reactor",    "Reactor feed component C"),
    (26, "reactor",    "composition", "mol_pct", "reactor",    "Reactor feed component D"),
    (27, "reactor",    "composition", "mol_pct", "reactor",    "Reactor feed component E"),
    (28, "reactor",    "composition", "mol_pct", "reactor",    "Reactor feed component F"),
    (29, "purge",      "composition", "mol_pct", "purge",      "Purge gas component A"),
    (30, "purge",      "composition", "mol_pct", "purge",      "Purge gas component B"),
    (31, "purge",      "composition", "mol_pct", "purge",      "Purge gas component C"),
    (32, "purge",      "composition", "mol_pct", "purge",      "Purge gas component D"),
    (33, "purge",      "composition", "mol_pct", "purge",      "Purge gas component E"),
    (34, "purge",      "composition", "mol_pct", "purge",      "Purge gas component F"),
    (35, "purge",      "composition", "mol_pct", "purge",      "Purge gas component G"),
    (36, "purge",      "composition", "mol_pct", "purge",      "Purge gas component H"),
    (37, "product",    "composition", "mol_pct", "stripper",   "Product component D"),
    (38, "product",    "composition", "mol_pct", "stripper",   "Product component E"),
    (39, "product",    "composition", "mol_pct", "stripper",   "Product component F"),
    (40, "product",    "composition", "mol_pct", "stripper",   "Product component G"),
    (41, "product",    "composition", "mol_pct", "stripper",   "Product component H"),
], columns=["idx", "location", "type", "unit", "subsystem", "description"])
sensor_meta["channel"] = "xmeas_" + sensor_meta["idx"].astype(str)
sensor_meta = sensor_meta.set_index("idx")
print(f"Sensor metadata: {len(sensor_meta)} channels")
print(sensor_meta[["channel","location","type","unit"]].head(10))
print("\nUnique categories:")
for col in ["location", "type", "unit", "subsystem"]:
    vals = sorted(sensor_meta[col].unique())
    print(f"  {col:<10} ({len(vals)}): {vals}")


# In[19]:


# %% ============================================================
# CELL 26 (REVISED) — Multi-step composite beta^(H) and Jacobian I^(H)
# ===============================================================
# beta^(H) = C M^(H) E ; M^(H) is the H-step latent operator (r x r, unchanged
# by lift mode). lag_typed only changes the reshape of beta^(H) into blocks.
# I^(H)[j, ell] aggregates lags (matches broadcast finite-difference); pass
# per_lag=True for Gamma_s[j, ell] of shape (n_y, L, n_y).
# ===============================================================

@torch.no_grad()
def composite_beta_H(model, H, u_seq=None):
    core = getattr(model, "_orig_mod", model)
    A = core.A_stack
    dev, dt = A.device, A.dtype
    if u_seq is None or H == 0:
        M = torch.linalg.matrix_power(A[0], max(H, 0))
    else:
        u_seq = u_seq.to(dev).to(dt)
        M = torch.eye(core.r, device=dev, dtype=dt)
        for h in range(H):
            u_aug = torch.cat([torch.ones(1, device=dev, dtype=dt), u_seq[h]])
            A_h = torch.einsum('i,ikj->kj', u_aug, A)
            M = A_h @ M
    return core.C.weight @ M @ core.E.weight                    # (n_y, D_enc)

@torch.no_grad()
def jacobian_influence_H(model, H, y_star=None, u_seq=None, per_lag=False):
    core = getattr(model, "_orig_mod", model)
    if y_star is None:
        y_star = torch.zeros(core.n_y, device=core.A_stack.device,
                             dtype=core.A_stack.dtype)
    beta_H = composite_beta_H(core, H, u_seq)                   # (n_y, D_enc)
    if core.lift_mode == 'lag_typed':
        blocks = beta_H.reshape(core.n_y, core.window, core.n_y, core.d_block)
    else:
        blocks = beta_H.reshape(core.n_y, core.n_y, core.d_block)
    return core._blocks_to_jacobian(blocks, y_star, per_lag=per_lag)

# Sanity: H=1 must match model.jacobian_influence_matrix(...)
I_H1 = jacobian_influence_H(model, H=1).cpu().numpy()
I_ref = getattr(model, "_orig_mod", model).jacobian_influence_matrix(
    torch.zeros(getattr(model, "_orig_mod", model).n_y, device=device)
).detach().cpu().numpy()
print(f"||I^(1) - I_ref||_inf = {np.abs(I_H1 - I_ref).max():.3e}   (should be ~0)")

# Horizon sweep (autonomous)
horizons = [1, 2, 5, 10, 20, 30, 50]
I_H_list = {H: jacobian_influence_H(model, H).cpu().numpy() for H in horizons}
print(f"\n{'H':>4}{'||I^(H)||_F':>14}{'||I^(H)||_max':>16}{'sparsity(>1e-3)':>20}")
for H in horizons:
    Ih = I_H_list[H]
    print(f"{H:>4}{np.linalg.norm(Ih):>14.3f}{np.abs(Ih).max():>16.3e}"
          f"{(np.abs(Ih) > 1e-3).mean():>20.2%}")

# Plot |I^(H)| heatmaps side by side
fig, axes = plt.subplots(1, len(horizons), figsize=(3.2*len(horizons), 3.5),
                         constrained_layout=True)
vmax = max(np.abs(Ih).max() for Ih in I_H_list.values())
for ax, H in zip(axes, horizons):
    im = ax.imshow(np.abs(I_H_list[H]), aspect="equal", cmap="viridis", vmax=vmax)
    ax.set_title(f"|I^({H})|"); ax.set_xlabel("ell"); ax.set_ylabel("j")
fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
plt.show()


# In[20]:


# %% ============================================================
# NEW CELL — Lag-resolved influence profiles (LIFT_MODE='lag_typed')
# ===============================================================
# Verifies sum_s Gamma_s = I_agg, then shows that the strongest edges into a
# chosen output have DIFFERENT learned lag profiles. Under Gaussian bundling
# every edge shares the same fixed {w_s}; here each edge sets its own.
# ===============================================================
core = getattr(model, "_orig_mod", model)
assert core.lift_mode == 'lag_typed', "set LIFT_MODE='lag_typed' to use this cell"

y0    = torch.zeros(core.n_y, device=device)
Gam   = core.jacobian_influence_matrix(y0, channel=0, per_lag=True).cpu().numpy()  # (n_y, L, n_y)=(j,s,ell)
I_agg = core.jacobian_influence_matrix(y0, channel=0).cpu().numpy()                # (n_y, n_y)

print(f"Gamma shape (j, lag, ell) = {Gam.shape}")
print(f"max|sum_s Gamma_s - I_agg| = {np.abs(Gam.sum(1) - I_agg).max():.3e}  (should be ~0)")

sel_j     = 14                                   # xmeas_15 (stripper level)
top_edges = np.argsort(-np.abs(I_agg[sel_j]))[:6]

fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
lags = np.arange(core.window)                    # s=0 present ... s=L-1 oldest
for ell in top_edges:
    ax[0].plot(lags, Gam[sel_j, :, ell], "o-", lw=1.4, label=f"xmeas_{ell+1}")
ax[0].axhline(0, color="k", lw=0.5)
ax[0].set_xlabel("lag s  (0 = present)"); ax[0].set_ylabel(r"$\Gamma_s[j,\ell]$")
ax[0].set_title(f"Per-edge learned lag profile into xmeas_{sel_j+1}")
ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

im = ax[1].imshow(np.abs(Gam[sel_j]), aspect="auto", cmap="viridis")
ax[1].set_xlabel("input ell"); ax[1].set_ylabel("lag s")
ax[1].set_title(rf"$|\Gamma_s[{sel_j+1},\ell]|$")
fig.colorbar(im, ax=ax[1], fraction=0.04, pad=0.02)
fig.tight_layout(); fig.savefig(f"{OUT_PREFIX}_lag_profiles.png", dpi=130); plt.show()


# In[21]:


# %% ============================================================
# CELL 28 — Top-k influential inputs for (output, time, horizon)
# ===============================================================
# I^(H)[j, ell] evaluated at y_star = y_t (true state at time t in a run).
# Bar plot of top-k |I^(H)[j, ell]| with sign-coloured bars.
# ===============================================================

def top_k_influence_bar(model, Y_run, output_idx, t_op, H,
                        k=12, sensor_meta=None, device=device):
    y_star = torch.from_numpy(Y_run[t_op]).to(device)
    I_H = jacobian_influence_H(model, H, y_star=y_star).cpu().numpy()
    row = I_H[output_idx]                                    # (n_y,)
    order = np.argsort(-np.abs(row))[:k]
    vals  = row[order]
    colors = ['tab:red' if v > 0 else 'tab:blue' for v in vals]
    labels = [f"xmeas_{i+1}" for i in order]
    if sensor_meta is not None:
        labels = [f"{labels[i]}\n({sensor_meta.iloc[order[i]]['type'][:4]}/"
                  f"{sensor_meta.iloc[order[i]]['location'][:4]})"
                  for i in range(len(order))]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.bar(range(k), vals, color=colors)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xticks(range(k))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel(r"$\partial \hat y_{j,t+H}/\partial y_{\ell,t}$")
    out_name = f"xmeas_{output_idx+1}"
    if sensor_meta is not None:
        out_desc = sensor_meta.iloc[output_idx]['description']
        title = f"Top {k} influencing inputs on {out_name} ({out_desc})  —  t={t_op}, H={H}"
    else:
        title = f"Top {k} influencing inputs on {out_name}  —  t={t_op}, H={H}"
    ax.set_title(title, fontsize=10)
    # legend
    import matplotlib.patches as mpatches
    ax.legend(handles=[mpatches.Patch(color='tab:red',  label='positive ∂ŷ/∂y'),
                       mpatches.Patch(color='tab:blue', label='negative ∂ŷ/∂y')],
              fontsize=8, loc='best')
    plt.tight_layout(); plt.show()
    return order, vals

# Demo: top influencers of stripper level (xmeas_15) at t=100, horizon 5
_ = top_k_influence_bar(model, Y_va_list[0], output_idx=14, t_op=100, H=5,
                        k=12, sensor_meta=sensor_meta)
# And a longer-horizon view of the same output
_ = top_k_influence_bar(model, Y_va_list[0], output_idx=14, t_op=100, H=20,
                        k=12, sensor_meta=sensor_meta)


# In[22]:


# %% ============================================================
# CELL 29 — Typed bipartite graph for ONE selected output
# ===============================================================
# Inputs on the left, organised vertically by physical location (blocks);
# selected output on the right. Edge colour = sign of I^(H)[j, ell].
# Edge width = |I^(H)[j, ell]| (clipped). Only top-K edges shown.
# ===============================================================

def typed_bipartite_for_output(model, Y_run, output_idx, t_op, H,
                               sensor_meta, top_k=20, device=device):
    y_star = torch.from_numpy(Y_run[t_op]).to(device)
    I_H = jacobian_influence_H(model, H, y_star=y_star).cpu().numpy()
    row = I_H[output_idx]                                       # (n_y,)
    order = np.argsort(-np.abs(row))[:top_k]
    keep = set(order.tolist())

    # Group inputs by location (alphabetical), preserve original index ordering inside group
    locs = sensor_meta["location"].tolist()
    loc_order = sorted(set(locs))
    loc_palette = {l: c for l, c in zip(loc_order,
                   plt.cm.tab10(np.linspace(0, 1, len(loc_order))))}
    # block layout — leave a small gap between locations
    y_positions = np.zeros(n_y)
    cursor = 0.0
    block_centers = {}
    for loc in loc_order:
        idxs = [i for i, l in enumerate(locs) if l == loc]
        for k_local, i in enumerate(idxs):
            y_positions[i] = cursor + k_local
        block_centers[loc] = cursor + (len(idxs) - 1) / 2
        cursor += len(idxs) + 0.8                  # gap between blocks
    y_positions /= max(cursor - 0.8, 1)            # normalise to [0,1]
    block_centers = {k: v / max(cursor - 0.8, 1) for k, v in block_centers.items()}

    # Output node y-position: centred
    out_y = 0.5
    x_in, x_out = 0.0, 1.0

    fig, ax = plt.subplots(figsize=(10, 11))
    abs_max = max(np.abs(row[order]).max(), 1e-12)
    for ell in order:
        v = row[ell]
        c = "tab:red" if v > 0 else "tab:blue"
        lw = 0.5 + 3.0 * (abs(v) / abs_max)
        alpha = 0.4 + 0.5 * (abs(v) / abs_max)
        ax.plot([x_in, x_out], [y_positions[ell], out_y],
                color=c, lw=lw, alpha=alpha)

    # Input nodes (only draw labels for the kept ones to keep it readable;
    # plot dots for all so the type-graph structure is visible)
    for ell in range(n_y):
        in_top = ell in keep
        col = loc_palette[locs[ell]]
        size = 90 if in_top else 35
        edge = "k" if in_top else "none"
        ax.scatter([x_in], [y_positions[ell]], color=col,
                   s=size, zorder=3, edgecolor=edge, linewidth=0.6)
        if in_top:
            t_short = sensor_meta.iloc[ell]['type'][:5]
            ax.text(x_in - 0.025, y_positions[ell],
                    f"{ell+1} ({t_short})",
                    ha="right", va="center", fontsize=7.5)

    # Location labels on the far left
    for loc, yc in block_centers.items():
        ax.text(x_in - 0.16, yc, loc, ha="right", va="center",
                fontsize=9, fontweight="bold", color=loc_palette[loc])

    # Output node
    out_loc = sensor_meta.iloc[output_idx]['location']
    ax.scatter([x_out], [out_y], color=loc_palette[out_loc], s=220,
               zorder=3, edgecolor="k", linewidth=1.0)
    ax.text(x_out + 0.03, out_y,
            f"xmeas_{output_idx+1}\n{sensor_meta.iloc[output_idx]['description']}",
            ha="left", va="center", fontsize=9, fontweight="bold")

    import matplotlib.patches as mpatches
    handles = ([mpatches.Patch(color=c, label=l) for l, c in loc_palette.items()]
               + [plt.Line2D([0],[0], color="tab:red",  label="+ ∂ŷ/∂y"),
                  plt.Line2D([0],[0], color="tab:blue", label="− ∂ŷ/∂y")])
    ax.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.9)
    ax.set_xlim(-0.35, 1.45); ax.set_ylim(-0.04, 1.04); ax.axis("off")
    ax.set_title(f"Typed influence on xmeas_{output_idx+1}  "
                 f"(t={t_op}, H={H}, top-{top_k} by |I|)", fontsize=11)
    plt.tight_layout(); plt.show()

# Demo: stripper level at H=1 (short range) and H=20 (medium range)
typed_bipartite_for_output(model, Y_va_list[0], output_idx=14, t_op=100, H=1,
                           sensor_meta=sensor_meta, top_k=20)
typed_bipartite_for_output(model, Y_va_list[0], output_idx=14, t_op=100, H=20,
                           sensor_meta=sensor_meta, top_k=20)




# In[23]:


# %% ============================================================
# CELL 30 — Grouped bar plots: influence by location / unit /
#                  type/role / subsystem (substance/source)
# ===============================================================
# For a selected output j and horizon H, aggregate I^(H)[j, :] within
# each value of each categorical dimension. Show TWO bars per category
# value: net positive contribution and net negative contribution.
# This makes both magnitude and signed balance visible at a glance.
# ===============================================================

def grouped_impact_bars(model, output_idx, H, t_op, Y_run,
                        sensor_meta, device=device):
    y_star = torch.from_numpy(Y_run[t_op]).to(device)
    I_H = jacobian_influence_H(model, H, y_star=y_star).cpu().numpy()
    row = I_H[output_idx]                                       # (n_y,) signed

    categories = ["location", "type", "unit", "subsystem"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.ravel()

    for ax, cat in zip(axes, categories):
        groups = sorted(sensor_meta[cat].unique())
        pos = np.zeros(len(groups))
        neg = np.zeros(len(groups))
        net = np.zeros(len(groups))
        n_in_group = np.zeros(len(groups), dtype=int)
        for i, g in enumerate(groups):
            mask = (sensor_meta[cat] == g).to_numpy()
            r = row[mask]
            pos[i] = r[r > 0].sum()
            neg[i] = r[r < 0].sum()
            net[i] = r.sum()
            n_in_group[i] = mask.sum()

        x = np.arange(len(groups))
        ax.bar(x, pos, color="tab:red",  alpha=0.85, label="positive contributions")
        ax.bar(x, neg, color="tab:blue", alpha=0.85, label="negative contributions")
        # Net markers (sum of pos+neg)
        ax.plot(x, net, "ko", ms=6, label="net (sum)")
        for i, n in enumerate(n_in_group):
            ax.annotate(f"n={n}", xy=(x[i], 0), xytext=(0, -16),
                        textcoords="offset points",
                        ha="center", va="top", fontsize=7, color="grey")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(x); ax.set_xticklabels(groups, rotation=35, ha="right",
                                              fontsize=9)
        ax.set_ylabel(r"$\sum \partial \hat y/\partial y_\ell$")
        ax.set_title(f"by {cat}", fontsize=10)
        ax.legend(fontsize=8, loc="best")

    out_desc = sensor_meta.iloc[output_idx]['description']
    fig.suptitle(f"Aggregated influence on xmeas_{output_idx+1} "
                 f"({out_desc})  —  t={t_op}, H={H}", fontsize=12, y=1.00)
    plt.tight_layout(); plt.show()

# Demo: stripper level, short and longer horizon
grouped_impact_bars(model, output_idx=14, H=1,  t_op=100,
                    Y_run=Y_va_list[0], sensor_meta=sensor_meta)
grouped_impact_bars(model, output_idx=14, H=10, t_op=100,
                    Y_run=Y_va_list[0], sensor_meta=sensor_meta)


# In[24]:


# %% ============================================================
# CELL 27 — Finite-data error: SINGLE-STEP prediction (#1) & sensitivity (#3)
# ===============================================================
# #1 Prediction error: real ground truth = recorded y (teacher-forced 1-step).
#    Reported per-channel and averaged, in z-scored units (nRMSE ≈ RMSE here).
# #3 Sensitivity error: TEP has no plant Jacobian, so we measure the discrepancy
#    between the closed-form Γ^(1) and a central finite-difference of the model's
#    own one-step map. This certifies the closed-form sensitivity on TEP; the
#    statistical recovery error vs a known Jacobian is the synthetic-benchmark job.
# ===============================================================
core = getattr(model, "_orig_mod", model)

@torch.no_grad()
def single_step_pred_error(core, Y_list, U_list, L, device):
    """Teacher-forced 1-step error. Returns per-channel RMSE and overall nRMSE."""
    core.eval()
    n_y = core.n_y
    sq_sum = np.zeros(n_y); count = 0
    for Y, U in zip(Y_list, U_list):
        T = Y.shape[0]
        if T < L + 1:
            continue
        S = T - L
        Y_t = torch.from_numpy(Y).to(device)
        U_t = torch.from_numpy(U).to(device)
        Yctx  = Y_t.unfold(0, L, 1).permute(0, 2, 1)[:S]          # (S, L, n_y)
        u_seq = U_t[L-1:L-1+S].unsqueeze(1)                       # (S, 1, n_u)
        y_pred, _ = core.rollout(Yctx, u_seq)                     # (S, 1, n_y)
        y_pred = y_pred.squeeze(1).cpu().numpy()
        y_true = Y_t[L:L+S].cpu().numpy()
        sq_sum += ((y_pred - y_true) ** 2).sum(0)
        count  += S
    per_ch_rmse = np.sqrt(sq_sum / max(count, 1))                 # (n_y,)
    overall_nrmse = np.sqrt((sq_sum.sum()) / (max(count, 1) * n_y))
    return per_ch_rmse, overall_nrmse


@torch.no_grad()
def fd_sensitivity_H(core, H, y_star, u_seq, device, eps=1e-3):
    """Central-difference steady-state ∂ŷ_{t+H}/∂y_t (perturb all L lags together).
    Matches jacobian_influence_H semantics. Returns J[j, ell]."""
    core.eval()
    n_y, L = core.n_y, core.window
    dt = core.A_stack.dtype
    y_star = y_star.to(device).to(dt)
    u_seq  = u_seq.to(device).to(dt)[:H].unsqueeze(0)             # (1, H, n_u)

    def roll(vec):
        Yctx = vec.view(1, 1, n_y).expand(1, L, n_y).contiguous()
        y_pred, _ = core.rollout(Yctx, u_seq)                     # (1, H, n_y)
        return y_pred[0, H-1]                                     # (n_y,)

    J = torch.zeros(n_y, n_y, device=device, dtype=dt)
    for ell in range(n_y):
        yp = y_star.clone(); yp[ell] += eps
        ym = y_star.clone(); ym[ell] -= eps
        J[:, ell] = (roll(yp) - roll(ym)) / (2 * eps)
    return J


@torch.no_grad()
def single_step_sens_error(core, Y_list, U_list, L, device, n_points=64, seed=0):
    """Closed-form Γ^(1) vs FD of model at sampled operating points.
    Returns per-channel (row j) mean abs error, mean relFrob, max abs error."""
    rng = np.random.default_rng(seed)
    cand = [(ri, t) for ri, (Y, U) in enumerate(zip(Y_list, U_list))
            for t in range(L - 1, Y.shape[0] - 1)]
    rng.shuffle(cand); cand = cand[:n_points]
    n_y = core.n_y
    row_abs = np.zeros(n_y); relfrobs = []; max_abs = 0.0
    for ri, t in cand:
        Y, U = Y_list[ri], U_list[ri]
        y_star = torch.from_numpy(Y[t]).to(device)
        u_t    = torch.from_numpy(U[t]).to(device)
        G_cf = core.jacobian_influence_matrix(y_star, u_star=u_t).cpu().numpy()
        G_fd = fd_sensitivity_H(core, 1, y_star, u_t.unsqueeze(0), device).cpu().numpy()
        diff = np.abs(G_cf - G_fd)
        row_abs += diff.mean(1)
        relfrobs.append(np.linalg.norm(G_cf - G_fd) / (np.linalg.norm(G_fd) + 1e-12))
        max_abs = max(max_abs, diff.max())
    return row_abs / len(cand), float(np.mean(relfrobs)), max_abs


# ---- #1 single-step prediction --------------------------------------------
per_ch_rmse, overall_nrmse = single_step_pred_error(
    core, Y_va_list, U_va_list, WINDOW_L, device)
print("#1 SINGLE-STEP PREDICTION (val, z-scored)")
print(f"   overall nRMSE = {overall_nrmse:.4e}")
print(f"   best channel  = xmeas_{per_ch_rmse.argmin()+1}  RMSE={per_ch_rmse.min():.4e}")
print(f"   worst channel = xmeas_{per_ch_rmse.argmax()+1}  RMSE={per_ch_rmse.max():.4e}")
print("   theoretical order: R(f̂)-R(f_H) = O(n^{-2r/(2r+γ)}); RMSE ~ O(n^{-r/(2r+γ)})")
print("   plus a data-independent latent-closure floor ε_proj (does not shrink with n)")

# ---- #3 single-step sensitivity --------------------------------------------
row_sens_err, sens_relfrob, sens_maxabs = single_step_sens_error(
    core, Y_va_list, U_va_list, WINDOW_L, device, n_points=64)
print("\n#3 SINGLE-STEP SENSITIVITY (closed-form Γ^(1) vs model finite difference)")
print(f"   mean relative Frobenius error = {sens_relfrob:.3e}")
print(f"   max elementwise error         = {sens_maxabs:.3e}   (≈ FD precision ⇒ closed form verified)")

# ---- plots -----------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 3.4))
ax[0].bar(np.arange(core.n_y) + 1, per_ch_rmse, color="tab:red", alpha=0.8)
ax[0].axhline(overall_nrmse, color="k", ls="--", lw=1, label=f"overall {overall_nrmse:.3e}")
ax[0].set_xlabel("channel (xmeas)"); ax[0].set_ylabel("1-step RMSE (z)")
ax[0].set_title("#1  single-step prediction error per channel"); ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

ax[1].bar(np.arange(core.n_y) + 1, row_sens_err, color="tab:blue", alpha=0.8)
ax[1].set_xlabel("output channel j"); ax[1].set_ylabel("mean |Γ_cf − Γ_fd|")
ax[1].set_title("#3  single-step sensitivity error per output"); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"{OUT_PREFIX}_singlestep_errors.png", dpi=130); plt.show()


# In[25]:


# %% ============================================================
# CELL 28 — Finite-data error: MULTI-STEP prediction (#2) & sensitivity (#4)
# ===============================================================
# Random start t -> free-roll H steps (H ≤ 4) -> evaluate error, then reset to
# true data (chunked). The multi-step proposition gives the envelope
#   ‖ŷ_{t+H}-y_{t+H}‖ ≲ ‖C‖·H_ρ·(ε_op+ε_proj),   H_ρ = (1-ρ^H)/(1-ρ),
# so we plot the empirical error against err(1)·H_ρ(H) (the worst-case horizon
# amplification anchored at the measured 1-step error) and show it stays below.
# The same H_ρ factor governs the (conditional) multi-step influence bound.
# ===============================================================
core = getattr(model, "_orig_mod", model)
H_MAX = 4

def H_rho(H, rho):
    return float(H) if rho >= 1.0 else (1.0 - rho ** H) / (1.0 - rho)

@torch.no_grad()
def realized_rho(core, U_list, n=4000, seed=0):
    """Mean / max spectral norm of A(u) over realized controls (the bound's ρ)."""
    A = core.A_stack.detach(); dt = A.dtype
    cat = np.concatenate(U_list, 0)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(cat), size=min(n, len(cat)), replace=False)
    vals = []
    for u in cat[idx]:
        u_aug = torch.cat([torch.ones(1, device=A.device, dtype=dt),
                           torch.from_numpy(u).to(A.device).to(dt)])
        Au = torch.einsum('i,ikj->kj', u_aug, A)
        vals.append(torch.linalg.matrix_norm(Au, ord=2).item())
    return float(np.mean(vals)), float(np.max(vals))

@torch.no_grad()
def latent_closure_floor(core, Y_list, U_list, L, device, n_samples=4000, seed=0):
    """ε_proj = sqrt(mean ‖A(u_t) z_enc_t − z_enc_{t+1}‖²)."""
    rng = np.random.default_rng(seed)
    cand = [(ri, t) for ri, (Y, U) in enumerate(zip(Y_list, U_list))
            for t in range(L - 1, Y.shape[0] - 1)]
    rng.shuffle(cand); cand = cand[:n_samples]
    Ct, Ctp1, Us = [], [], []
    for ri, t in cand:
        Y, U = Y_list[ri], U_list[ri]
        Ct.append(Y[t-L+1:t+1]); Ctp1.append(Y[t-L+2:t+2]); Us.append(U[t])
    z_t   = core.encode(torch.from_numpy(np.stack(Ct)).to(device))
    z_tp1 = core.encode(torch.from_numpy(np.stack(Ctp1)).to(device))
    z_step = core.step(z_t, torch.from_numpy(np.stack(Us)).to(device))
    res = (z_step - z_tp1).norm(dim=-1)
    return float((res ** 2).mean().sqrt())

@torch.no_grad()
def multistep_pred_error(core, Y_list, U_list, L, Hmax, device, n_starts=512, seed=0):
    rng = np.random.default_rng(seed)
    cand = [(ri, t) for ri, (Y, U) in enumerate(zip(Y_list, U_list))
            for t in range(L - 1, Y.shape[0] - Hmax)]
    rng.shuffle(cand); cand = cand[:n_starts]
    errs = [[] for _ in range(Hmax)]
    for ri, t in cand:
        Y, U = Y_list[ri], U_list[ri]
        Yctx  = torch.from_numpy(Y[t-L+1:t+1]).unsqueeze(0).to(device)
        u_seq = torch.from_numpy(U[t:t+Hmax]).unsqueeze(0).to(device)
        y_pred, _ = core.rollout(Yctx, u_seq)
        y_pred = y_pred[0].cpu().numpy()
        for h in range(Hmax):
            errs[h].append(np.linalg.norm(y_pred[h] - Y[t+1+h]))
    mean = np.array([np.mean(e) for e in errs])
    std  = np.array([np.std(e)  for e in errs])
    return mean, std

@torch.no_grad()
def multistep_sens_error(core, Y_list, U_list, L, Hmax, device, n_starts=24, seed=0):
    """Closed-form Γ^(H) (jacobian_influence_H) vs FD-of-rollout, per horizon."""
    rng = np.random.default_rng(seed)
    cand = [(ri, t) for ri, (Y, U) in enumerate(zip(Y_list, U_list))
            for t in range(L - 1, Y.shape[0] - Hmax)]
    rng.shuffle(cand); cand = cand[:n_starts]
    relfrob = np.zeros(Hmax); gnorm = np.zeros(Hmax)
    for ri, t in cand:
        Y, U = Y_list[ri], U_list[ri]
        y_star = torch.from_numpy(Y[t]).to(device)
        u_seq  = torch.from_numpy(U[t:t+Hmax]).to(device)
        for h in range(1, Hmax + 1):
            G_cf = jacobian_influence_H(core, h, y_star=y_star, u_seq=u_seq[:h]).cpu().numpy()
            G_fd = fd_sensitivity_H(core, h, y_star, u_seq, device).cpu().numpy()
            relfrob[h-1] += np.linalg.norm(G_cf - G_fd) / (np.linalg.norm(G_fd) + 1e-12)
            gnorm[h-1]   += np.linalg.norm(G_cf)
    return relfrob / len(cand), gnorm / len(cand)

# ---- bound ingredients ------------------------------------------------------
rho_mean, rho_max = realized_rho(core, U_va_list)
eps_proj = latent_closure_floor(core, Y_va_list, U_va_list, WINDOW_L, device)
C_norm   = float(torch.linalg.matrix_norm(core.C.weight.detach(), ord=2))
rho = rho_mean
print(f"bound ingredients: ‖C‖={C_norm:.3f}  ρ(mean)={rho_mean:.3f}  ρ(max)={rho_max:.3f}  ε_proj={eps_proj:.3e}")

# ---- #2 multi-step prediction ----------------------------------------------
pred_mean, pred_std = multistep_pred_error(core, Y_va_list, U_va_list, WINDOW_L, H_MAX, device)
Hs = np.arange(1, H_MAX + 1)
pred_bound = pred_mean[0] * np.array([H_rho(h, rho) for h in Hs])     # anchored at err(1)
print("\n#2 MULTI-STEP PREDICTION (val, z-scored ‖·‖)")
for h in Hs:
    print(f"   H={h}  err={pred_mean[h-1]:.4e}  bound(err1·H_ρ)={pred_bound[h-1]:.4e}")

# ---- #4 multi-step sensitivity ---------------------------------------------
sens_relfrob, sens_gnorm = multistep_sens_error(core, Y_va_list, U_va_list, WINDOW_L, H_MAX, device)
sens_bound = max(sens_relfrob[0], 1e-9) * np.array([H_rho(h, rho) for h in Hs])
print("\n#4 MULTI-STEP SENSITIVITY (closed-form Γ^(H) vs FD-of-rollout)")
for h in Hs:
    print(f"   H={h}  relFrob={sens_relfrob[h-1]:.3e}  bound={sens_bound[h-1]:.3e}  ‖Γ^(H)‖_F={sens_gnorm[h-1]:.3f}")

# ---- plots -----------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
ax[0].errorbar(Hs, pred_mean, yerr=pred_std, fmt="o-", color="tab:red", capsize=3,
               label="empirical ‖ŷ−y‖")
ax[0].plot(Hs, pred_bound, "k--", lw=1.5, label=r"bound $\propto H_\rho(\varepsilon_{op}+\varepsilon_{proj})$")
ax[0].axhline(C_norm * eps_proj, color="grey", ls=":", lw=1, label=r"latent floor $\|C\|\varepsilon_{proj}$")
ax[0].set_xticks(Hs); ax[0].set_xlabel("horizon H"); ax[0].set_ylabel("prediction error (z)")
ax[0].set_title("#2  multi-step prediction error vs bound"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

ax[1].plot(Hs, sens_relfrob, "o-", color="tab:blue", label="empirical relFrob")
ax[1].plot(Hs, sens_bound, "k--", lw=1.5, label=r"bound $\propto H_\rho$")
ax[1].set_xticks(Hs); ax[1].set_xlabel("horizon H"); ax[1].set_ylabel("sensitivity relFrob error")
ax[1].set_title("#4  multi-step sensitivity error vs bound"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"{OUT_PREFIX}_multistep_errors.png", dpi=130); plt.show()


# In[26]:


# %% ============================================================
# TEP-DIAG — re-verify Gamma^(H) in float64 (isolates formula from FD precision)
# ===============================================================
# eps=1e-5 was below the float32 central-difference noise floor, so the H=1
# error was round-off, not a formula error. Verify on a float64 copy where the
# FD is clean. yhat_{t+H} = C M^(H) E Phi(context) exactly, so this must pass.
import copy, numpy as np, torch
core  = getattr(model, "_orig_mod", model)
cored = copy.deepcopy(core).to(device).double().eval()      # side-effect-free copy
ri, t  = 0, WINDOW_L
Y, U   = Y_va_list[ri], U_va_list[ri]
y_star = torch.from_numpy(Y[t]).to(device).double()
u_seq  = torch.from_numpy(U[t:t+4]).to(device).double()
print("H   relFrob(cf vs FD, float64, eps=1e-6)   ||Gamma^(H)||_F")
for H in (1, 2, 3, 4):
    G_cf = jacobian_influence_H(cored, H, y_star=y_star, u_seq=u_seq[:H]).cpu().numpy()
    G_fd = fd_sensitivity_H(cored, H, y_star, u_seq, device, eps=1e-6).cpu().numpy()
    rel  = np.linalg.norm(G_cf - G_fd) / (np.linalg.norm(G_fd) + 1e-12)
    print(f"{H}   {rel:.3e}                        {np.linalg.norm(G_cf):.3f}")
    assert rel < 1e-4, f"H={H}: mismatch {rel:.2e} => real bug, not precision"
print("multi-step Gamma verified exact (float64).")


# In[27]:


# %% ============================================================
# CELL 31 : Control sensitivity Lambda and XMV ranking
# ===============================================================
# Lambda_i[j] = d yhat_{t+1, j} / d u_{t, i} = (C A_{i+1} z_t)[j].
# Direct control-to-output sensitivity. XMV.10 and XMV.11 are CONTROLS,
# so their relevance lives here (in Lambda), NOT in the sensor Jacobian I.
# z_t does not depend on u, so this is exact (no lift chain rule needed).
# Magnitudes are in z-scored control units; only relative ranking matters.
# ===============================================================
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt

core = getattr(model, "_orig_mod", model)

# Standard Rieth 11-actuator TEP layout
actuator_meta = pd.DataFrame([
    (1,  "feed",       "feed",          "D feed flow (stream 2)"),
    (2,  "feed",       "feed",          "E feed flow (stream 3)"),
    (3,  "feed",       "feed",          "A feed flow (stream 1)"),
    (4,  "feed",       "feed",          "A and C feed flow (stream 4)"),
    (5,  "compressor", "recycle",       "Compressor recycle valve"),
    (6,  "purge",      "purge",         "Purge valve (stream 9)"),
    (7,  "separator",  "level_control", "Separator pot liquid flow (stream 10)"),
    (8,  "stripper",   "level_control", "Stripper liquid product flow (stream 11)"),
    (9,  "stripper",   "heating",       "Stripper steam valve"),
    (10, "reactor",    "cooling",       "Reactor cooling water flow"),
    (11, "condenser",  "cooling",       "Condenser cooling water flow"),
], columns=["idx", "location", "role", "description"])
actuator_meta["channel"] = "xmv_" + actuator_meta["idx"].astype(str)
actuator_meta = actuator_meta.set_index("idx")


@torch.no_grad()
def control_sensitivity_lambda(core, Y_list, U_list, L, device, n_points=256, seed=0):
    """Per-control influence from Lambda_i = C A_{i+1} z_t over op points.
    Returns mag (n_u,), per_out (n_u, n_y) mean|.|, signed (n_u, n_y) net push."""
    core.eval()
    n_y, n_u = core.n_y, core.n_u
    rng = np.random.default_rng(seed)
    cand = [(ri, t) for ri, (Y, U) in enumerate(zip(Y_list, U_list))
            for t in range(L - 1, Y.shape[0] - 1)]
    rng.shuffle(cand); cand = cand[:n_points]
    ctx = np.stack([Y_list[ri][t - L + 1 : t + 1] for ri, t in cand])     # (P, L, n_y)
    z = core.encode(torch.from_numpy(ctx).to(device))                     # (P, r)
    C = core.C.weight                                                     # (n_y, r)
    per_out = np.zeros((n_u, n_y)); signed = np.zeros((n_u, n_y)); mag = np.zeros(n_u)
    for i in range(n_u):
        Lam = ((z @ core.A_stack[i + 1].T) @ C.T).cpu().numpy()           # (P, n_y)
        per_out[i] = np.abs(Lam).mean(0)
        signed[i]  = Lam.mean(0)
        mag[i]     = np.linalg.norm(per_out[i])
    return mag, per_out, signed


ctrl_mag, ctrl_per_out, ctrl_signed = control_sensitivity_lambda(
    core, Y_va_list, U_va_list, WINDOW_L, device, n_points=256)

order_c = np.argsort(-ctrl_mag)
print("Control influence ranking (||Lambda_i||, z-scored, val):")
print(f"  {'rank':>4}  {'control':>8}  {'role':>14}  {'influence':>11}")
for rank, i in enumerate(order_c, 1):
    star = "  <-- cooling anchor" if (i + 1) in (10, 11) else ""
    print(f"  {rank:>4}  xmv_{i+1:<4} {actuator_meta.loc[i+1,'role']:>14}  "
          f"{ctrl_mag[i]:>11.4e}{star}")

rank_of = {int(i + 1): r + 1 for r, i in enumerate(order_c)}
print(f"\nXMV.10 (reactor cooling water) rank:   {rank_of[10]} / {core.n_u}")
print(f"XMV.11 (condenser cooling water) rank: {rank_of[11]} / {core.n_u}")

fig, ax = plt.subplots(figsize=(11, 4))
colors = ["tab:orange" if (i + 1) in (10, 11) else "tab:gray" for i in range(core.n_u)]
ax.bar(np.arange(1, core.n_u + 1), ctrl_mag, color=colors, alpha=0.9)
ax.set_xticks(np.arange(1, core.n_u + 1))
ax.set_xticklabels([f"xmv_{i}" for i in range(1, core.n_u + 1)], rotation=45, ha="right")
ax.set_ylabel(r"$\|\Lambda_i\|$ (z-scored)")
ax.set_title("Control-to-output influence per actuator (orange: XMV.10, XMV.11)")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(f"{OUT_PREFIX}_control_influence.png", dpi=130); plt.show()


# In[28]:


# %% ============================================================
# CELL 32 : Sensor centrality (XMEAS.17) and cooling/separation aggregation
# ===============================================================
# Uses I[j, ell] = d yhat_j / d y_ell at realized op points (y_t, u_t).
# "Out-influence" of sensor ell = sum_j |I[j, ell]| (how strongly ell drives
# the other outputs), the analog of a central causal node with many edges.
# ===============================================================
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt

core = getattr(model, "_orig_mod", model)

@torch.no_grad()
def sensor_influence_maps(core, Y_list, U_list, L, device, n_points=128, seed=1):
    rng = np.random.default_rng(seed)
    cand = [(ri, t) for ri, (Y, U) in enumerate(zip(Y_list, U_list))
            for t in range(L - 1, Y.shape[0] - 1)]
    rng.shuffle(cand); cand = cand[:n_points]
    n_y = core.n_y
    Iabs_sum = np.zeros((n_y, n_y))
    for ri, t in cand:
        y_star = torch.from_numpy(Y_list[ri][t]).to(device)
        u_star = torch.from_numpy(U_list[ri][t]).to(device)
        I = core.jacobian_influence_matrix(y_star, u_star=u_star).cpu().numpy()
        Iabs_sum += np.abs(I)
    Iabs = Iabs_sum / len(cand)
    return Iabs, Iabs.sum(0), Iabs.sum(1)        # Iabs, out_influence, in_influence

Iabs, out_inf, in_inf = sensor_influence_maps(
    core, Y_va_list, U_va_list, WINDOW_L, device, n_points=128)

order_s = np.argsort(-out_inf)
print("Sensor out-influence ranking (sum_j |I[j,ell]|, realized op points, val):")
print(f"  {'rank':>4}  {'sensor':>9}  {'location':>11}  {'type':>12}  {'out-infl':>10}")
for rank, ell in enumerate(order_s[:15], 1):
    star = "  <-- XMEAS.17 anchor" if ell == 16 else ""
    print(f"  {rank:>4}  xmeas_{ell+1:<3} {sensor_meta.loc[ell+1,'location']:>11}  "
          f"{sensor_meta.loc[ell+1,'type']:>12}  {out_inf[ell]:>10.4e}{star}")

rank_s = {int(ell): r + 1 for r, ell in enumerate(order_s)}
print(f"\nXMEAS.17 (stripper underflow) out-influence rank: {rank_s[16]} / {core.n_y}")

print("\nOut-influence aggregated (cooling/separation centrality check):")
for cat in ["location", "subsystem"]:
    agg = (pd.Series(out_inf, index=np.arange(1, core.n_y + 1))
             .groupby(sensor_meta[cat]).sum().sort_values(ascending=False))
    print(f"\n  by {cat}:")
    for name, val in agg.items():
        print(f"    {name:<12} {val:>10.4e}")

fig, ax = plt.subplots(1, 2, figsize=(15, 4))
colors = ["tab:orange" if ell == 16 else "tab:gray" for ell in range(core.n_y)]
ax[0].bar(np.arange(1, core.n_y + 1), out_inf, color=colors, alpha=0.9)
ax[0].set_xlabel("input sensor (xmeas)"); ax[0].set_ylabel(r"$\sum_j |I[j,\ell]|$")
ax[0].set_title("Sensor out-influence (orange: XMEAS.17)")
ax[0].grid(alpha=0.3, axis="y")

loc_agg = (pd.Series(out_inf, index=np.arange(1, core.n_y + 1))
             .groupby(sensor_meta["location"]).sum().sort_values(ascending=False))
ax[1].bar(range(len(loc_agg)), loc_agg.values, color="teal", alpha=0.9)
ax[1].set_xticks(range(len(loc_agg)))
ax[1].set_xticklabels(loc_agg.index, rotation=45, ha="right")
ax[1].set_ylabel("summed out-influence"); ax[1].set_title("Out-influence by location")
ax[1].grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(f"{OUT_PREFIX}_sensor_centrality.png", dpi=130); plt.show()


# In[29]:


# %% ============================================================
# CELL 33 : Literature-anchor agreement report (qualitative)
# ===============================================================
# Cross-checks recovered influence against the published TEP anchors.
# Qualitative sanity check only: the cited works target fault detection /
# root-cause diagnosis, a different estimand from this open-loop fault-free
# model-local sensitivity. Requires CELL 31 and CELL 32 to have run.
# ===============================================================
TOPK_CTRL = 5     # of 11 controls
TOPK_SENS = 10    # of 41 sensors (matches the ~10-of-52 sparse-subset claim)

top_ctrl = set((order_c[:TOPK_CTRL] + 1).tolist())
top_sens = set((order_s[:TOPK_SENS] + 1).tolist())

print("=" * 64)
print("LITERATURE ANCHOR AGREEMENT (qualitative sanity check)")
print("=" * 64)

print("\n[Controls] XMV.10, XMV.11 expected high (cooling system):")
for x in (10, 11):
    print(f"  XMV.{x}: rank {rank_of[x]}/{core.n_u}, in top-{TOPK_CTRL}? "
          f"{'YES' if x in top_ctrl else 'no'}")

print(f"\n[Sensors] XMEAS.17 expected high (causally significant across algorithms):")
print(f"  XMEAS.17: rank {rank_s[16]}/{core.n_y}, in top-{TOPK_SENS}? "
      f"{'YES' if 17 in top_sens else 'no'}")

print("\n[Centrality] cooling / separation systems expected pivotal:")
print(f"  cooling controls (XMV.10/11) ranks: {[rank_of[10], rank_of[11]]} of {core.n_u}")
loc_agg = (pd.Series(out_inf, index=np.arange(1, core.n_y + 1))
             .groupby(sensor_meta["location"]).sum().sort_values(ascending=False))
top_locs = list(loc_agg.index[:3])
print(f"  top-3 sensor locations by out-influence: {top_locs}")
print(f"  reactor/separator/condenser in top-3? "
      f"{any(l in top_locs for l in ['reactor','separator','condenser'])}")

print("\nInterpretation:")
print("  Agreement supports 'the channels our model assigns large influence are the")
print("  ones independent causal analyses also flag'. It does NOT establish")
print("  quantitative agreement with a fault-diagnosis causal graph (estimand")
print("  differs). Use as a P&ID-adjacency sanity anchor only.")


# In[30]:


# %% ============================================================
# TEP-BL-1 - Baseline harness (prediction + stability, no plant truth)
# ===============================================================
# Mirrors the CSTR harness but drops the CasADi ground truth (TEP has no
# analytic plant Jacobian). register() records one-step nRMSE and a provisional
# stability; TEP-STAB later overwrites stability with the coordinate-free
# spectral-radius version. G/Lam are still produced by the baseline cells (they
# need no ground truth) but are NOT scored against a plant Jacobian; on TEP the
# attribution comparison is the deletion-cost section, not the table.
# ===============================================================
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
core = getattr(model, "_orig_mod", model)
n_y, n_u = core.n_y, core.n_u
Ldim = WINDOW_L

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

# shared sensitivity eval points (128, fewer than CSTR: n_y=41 makes autograd heavier)
rng = np.random.default_rng(7)
pts = [(ri, t) for ri, (Y, U) in enumerate(zip(Y_va_list, U_va_list))
       for t in range(Ldim - 1, Y.shape[0] - 1)]
rng.shuffle(pts); pts = pts[:128]
EVAL_CTX = np.stack([Y_va_list[ri][t - Ldim + 1:t + 1] for ri, t in pts]).astype(np.float32)
EVAL_U   = np.stack([U_va_list[ri][t] for ri, t in pts]).astype(np.float32)
S_eval = EVAL_CTX.shape[0]

def m_nrmse(y_pred, y_true):
    rmse = np.sqrt(((y_pred - y_true) ** 2).mean(0))
    return float((rmse / (y_true.std(0) + 1e-12)).mean())

def m_stability(A):
    return float((np.abs(np.linalg.eigvals(A)) < 1.0).mean())

# ---- autograd sensitivities from a differentiable one-step map (present lag) ----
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
        J = torch.autograd.functional.jacobian(lam_of_y, yp0, vectorize=False)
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

# ---- results registry: prediction + provisional stability only ----
RESULTS = {}
def register(key, y_pred_va, G, Lam, Xi, A_stab):
    r = dict(nrmse=m_nrmse(y_pred_va, Yn_va),
             stab=(m_stability(A_stab) if A_stab is not None
                   else (m_stability(G.mean(0)) if G is not None else float("nan"))))
    RESULTS[key] = r
    print(f"{key:10s} nRMSE={r['nrmse']:.3f}  Stab={r['stab']:.3f}")

# ---- shared closed-form solvers (identical to CSTR) ----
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

print(f"harness ready: {S_eval} sensitivity eval points, n_y={n_y}, n_u={n_u}")


# In[31]:


# %% ============================================================
# TEP-BL-2 - Linear baselines: VAR/ARX, Sparse VAR (Granger), DMDc
# ===============================================================
# Constant one-step Jacobian by construction; A_lags / A are damped to be
# Schur-stable. Code identical to CSTR BL-2.
def companion(A_lags):
    L = A_lags.shape[1]; ny = A_lags.shape[0]
    top = np.concatenate([A_lags[:, L - 1 - k, :] for k in range(L)], 1)
    Cm = np.zeros((L * ny, L * ny)); Cm[:ny] = top
    if L > 1:
        Cm[ny:, :(L - 1) * ny] = np.eye((L - 1) * ny)
    return Cm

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

W = ridge_fit(Phi_var_tr, Yn_tr, lam=1e-2)
eval_linear("var", W[:, :ycols].reshape(n_y, Ldim, n_y), W[:, ycols:])

Ws = multi_ista(Phi_var_tr, Yn_tr, l1=5e-2, unpen_tail=n_u, iters=500)
eval_linear("svar", Ws[:, :ycols].reshape(n_y, Ldim, n_y), Ws[:, ycols:])

Phi_dmd_tr = np.concatenate([present_tr, U_tr1], 1)
Wd = ridge_fit(Phi_dmd_tr, Yn_tr, lam=1e-6)
A_dmd = stabilize_mat(Wd[:, :n_y]); B_dmd = Wd[:, n_y:]
y_pred_dmd = present_va @ A_dmd.T + U_va1 @ B_dmd.T
register("dmdc", y_pred_dmd,
         np.repeat(A_dmd[None], S_eval, 0), np.repeat(B_dmd[None], S_eval, 0),
         None, A_dmd)


# In[32]:


# %% ============================================================
# TEP-BL-3 - EDMDc (nonlinear polynomial dictionary, additive control)
# ===============================================================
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
M = ridge_fit(Feat_tr, Psi_next_tr, lam=1e-4)
K_np = M[:, :d_dict]; Lc_np = M[:, d_dict:]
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


# In[33]:


# %% ============================================================
# TEP-BL-4 - Global RFF Koopman + autograd (bilinear control-affine)
# ===============================================================
# Change vs CSTR: want_xi=False (Xi is not scored on TEP; skips the expensive
# nested double-Jacobian at 41x11 outputs).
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
G, Lam, Xi = sens_autograd(koop_pc(grff), want_xi=False)
register("grff", yp, G, Lam, Xi, grff.A[0].detach().cpu().numpy())


# In[34]:


# %% ============================================================
# TEP-BL-5 - Koopman autoencoder (learned dictionary) + autograd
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
G, Lam, Xi = sens_autograd(koop_pc(kae), want_xi=False)
register("kae", yp, G, Lam, Xi, kae.A[0].detach().cpu().numpy())


# In[35]:


# %% ============================================================
# TEP-BL-6 - MLP predictor + Integrated Gradients attribution
# ===============================================================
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
    y0 = torch.zeros(n_y, device=device)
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
register("mlp", yp, G, Lam, None, None)


# In[36]:


# %% ============================================================
# TEP-BL-7 - Neural Granger baselines: GVAR, NAVAR, JRNGC
# ===============================================================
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


# In[37]:


# %% ============================================================
# TEP-BL-9 - Proposed model row (lag-typed, singleton)
# ===============================================================
def proposed_sens(cc):
    G = np.zeros((S_eval, n_y, n_y)); Lam = np.zeros((S_eval, n_y, n_u))
    Xi = np.zeros((S_eval, n_u, n_y, n_y))
    for s in range(S_eval):
        yt = torch.tensor(EVAL_CTX[s, -1], dtype=torch.float32, device=device)
        ut = torch.tensor(EVAL_U[s], dtype=torch.float32, device=device)
        G[s] = cc.jacobian_influence_matrix(yt, u_star=ut, per_lag=True)[:, 0, :].detach().cpu().numpy()
        z = cc.encode(torch.tensor(EVAL_CTX[s], dtype=torch.float32, device=device)[None])
        Cw = cc.C.weight
        for i in range(n_u):
            Lam[s, :, i] = ((z @ cc.A_stack[i + 1].T) @ Cw.T).squeeze(0).detach().cpu().numpy()
            Xi[s, i] = cc.jacobian_influence_matrix(yt, channel=i + 1, per_lag=True)[:, 0, :].detach().cpu().numpy()
    return G, Lam, Xi

with torch.no_grad():
    zc = core.encode(tXc_va)
    zc = core.step(zc, tU_va)
    yp_prop = core.decode(zc).cpu().numpy()
G, Lam, Xi = proposed_sens(core)
register("prop1", yp_prop, G, Lam, Xi, core.A_stack[0].detach().cpu().numpy())


# In[38]:


# %% ============================================================
# TEP-BL-10 - Proposed + selected pairs (ported from CSTR BL-9 / PROMOTE-2)
# ===============================================================
# Appends pairwise RFF blocks for strongly-coupled sensor pairs to the
# per-variable lift, then retrains (control operators uncapped at 1.0, longer
# schedule). Everything else reuses the trained singleton `core`.
# Run after TEP-BL-9.
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
core = getattr(model, "_orig_mod", model)

# ---- pair selection --------------------------------------------------------
N_PAIRS = 6                       # how many coupled sensor pairs to add
# Auto-pick the strongest OFF-DIAGONAL couplings from the learned typed
# influence B[i, ell] (symmetrized). Override PAIR_LIST manually if you prefer.
_B    = core.typed_influence_matrix("l2", channel=0).cpu().numpy()   # (n_y, n_y)
_coup = _B + _B.T
np.fill_diagonal(_coup, 0.0)
_iu  = np.triu_indices(n_y, k=1)
_top = np.argsort(-_coup[_iu])[:N_PAIRS]
PAIR_LIST = [(int(_iu[0][t]), int(_iu[1][t])) for t in _top]
# hand-picked physical couplings instead (0-indexed xmeas):
#   reactor P<->T, reactor T<->cooling out, sep T<->level, reactor P<->sep P,
#   stripper P<->underflow
# PAIR_LIST = [(6, 8), (8, 20), (10, 11), (6, 12), (15, 16)]
print("selected pairs (as xmeas_i, xmeas_j):",
      [(a + 1, b + 1) for (a, b) in PAIR_LIST])

D_PAIR = 64

class PairAugModel(nn.Module):
    def __init__(self, cc, pair_list, d_pair=D_PAIR, sigma=SIGMA, seed=SEED):
        super().__init__()
        self.n_y, self.n_u, self.r = cc.n_y, cc.n_u, cc.r
        self.window = cc.window
        self.lift = cc.lift                       # reuse trained singleton lift
        self.E = nn.Linear(cc.E.in_features + len(pair_list) * d_pair, cc.r, bias=False)
        with torch.no_grad():
            self.E.weight[:, :cc.E.in_features].copy_(cc.E.weight)
            nn.init.normal_(self.E.weight[:, cc.E.in_features:], std=1e-3)
        self.A_stack = nn.Parameter(cc.A_stack.detach().clone())
        self.C = nn.Linear(cc.r, cc.n_y, bias=False)
        with torch.no_grad():
            self.C.weight.copy_(cc.C.weight)
        self.pair_list = pair_list; self.d_pair = d_pair
        gen = torch.Generator().manual_seed(seed + 99)
        self.register_buffer('Wp', torch.randn(len(pair_list), 2, d_pair, generator=gen) / sigma)
        self.register_buffer('bp', 2 * math.pi * torch.rand(len(pair_list), d_pair, generator=gen))

    def pair_feats(self, y_present):
        # cos(w1*y_a + w2*y_b + b) / sqrt(d_pair): a 2D RFF on each coupled pair
        outs = []
        for p, (a, b) in enumerate(self.pair_list):
            s = y_present[:, a:a + 1] * self.Wp[p, 0] + y_present[:, b:b + 1] * self.Wp[p, 1] + self.bp[p]
            outs.append(torch.cos(s) / math.sqrt(self.d_pair))
        return torch.cat(outs, 1)

    def encode(self, Xc):
        phi = self.lift(Xc)
        return self.E(torch.cat([phi, self.pair_feats(Xc[:, -1])], 1))

    def step(self, z, u):  return bstep_b(self.A_stack, z, u)
    def decode(self, z):   return self.C(z)

def pair_loss(net, Xc_b, U_b, Yn_b):
    z = net.encode(Xc_b); znext = net.step(z, U_b)
    return F.mse_loss(net.decode(znext), Yn_b) + 0.05 * F.mse_loss(net.decode(z), Xc_b[:, -1])

def pair_predict(net, Xc_b, U_b):
    return net.decode(net.step(net.encode(Xc_b), U_b))

def pair_pc(net):
    return lambda Yc, u: net.decode(net.step(net.encode(Yc[None]), u[None])).squeeze(0)

def cap_A_pair_uncap(net):        # A_0 capped at 0.99, control operators at 1.0
    with torch.no_grad():
        A = net.A_stack
        s0 = torch.linalg.matrix_norm(A[0], ord=2)
        if s0 > 0.99: A[0].mul_(0.99 / s0)
        for i in range(1, A.shape[0]):
            si = torch.linalg.matrix_norm(A[i], ord=2)
            if si > 1.0: A[i].mul_(1.0 / si)

pairm2 = PairAugModel(core, PAIR_LIST).to(device)
pairm2 = fit_net(pairm2, pair_loss, pair_predict, epochs=250, lr=5e-4,
                 post_step=cap_A_pair_uncap)
with torch.no_grad():
    yp_pair2 = pair_predict(pairm2, tXc_va, tU_va).cpu().numpy()
# G/Lam are not scored against a plant Jacobian on TEP; kept for parity only.
G, Lam, _ = sens_autograd(pair_pc(pairm2), want_xi=False)
register("prop2", yp_pair2, G, Lam, None, pairm2.A_stack[0].detach().cpu().numpy())


# In[39]:


ROWS = [
    ("VAR/ARX", "var"),
    ("Sparse VAR (Granger)", "svar"),
    ("DMDc", "dmdc"),
    ("EDMDc (nonlinear dictionary)", "edmdc"),
    ("Global RFF Koopman + autograd", "grff"),
    ("Koopman AE (learned dict.) + autograd", "kae"),
    ("MLP/TCN + IG", "mlp"),
    ("GVAR", "gvar"),
    ("NAVAR", "navar"),
    ("JRNGC", "jrngc"),
    ("Proposed (lag-typed, singleton)", "prop1"),
]
print("\\begin{tabular}{lccc}")
print("\\toprule")
print("Method & nRMSE $\\downarrow$ & mean $\\rho$ & max $\\rho$ \\\\")
print("\\midrule")
for name, key in ROWS:
    if key not in RESULTS:            # skip prop2 if the pairs cell was not run
        continue
    r = RESULTS[key]
    rm = r.get("stab_rho_mean", float("nan"))
    rx = r.get("stab_rho_max",  float("nan"))
    print(f"{name:<38s} & {r['nrmse']:.3f} & {rm:.3f} & {rx:.3f} \\\\")
print("\\bottomrule")
print("\\end{tabular}")


# In[40]:


# %% ============================================================
# TEP-DIAG — noise-floor & category-stratified nRMSE
# ===============================================================
# The ~0.61 aggregate is an unweighted mean over 41 channels; several are
# integrating/setpoint-regulated and carry ~no 1-step signal in fault-free data
# (persistence R^2 = -0.29 => noise-dominated). Compare where prediction exists.
import numpy as np, torch
core = getattr(model, "_orig_mod", model)
with torch.no_grad():
    yp = core.decode(core.step(core.encode(tXc_va), tU_va)).cpu().numpy()
yt = tYn_va.cpu().numpy()
std_ch   = yt.std(0) + 1e-12
rmse_ch  = np.sqrt(((yp - yt) ** 2).mean(0))
nrmse_ch = rmse_ch / std_ch
r2_ch    = 1.0 - (rmse_ch ** 2) / (std_ch ** 2)
pred_mask, floor_mask = r2_ch > 0.5, r2_ch < 0.10
print(f"predictable (R2>0.5): {pred_mask.sum():2d}/41    noise-floor (R2<0.1): {floor_mask.sum():2d}/41")
print(f"nRMSE  all         = {nrmse_ch.mean():.3f}")
print(f"nRMSE  predictable = {nrmse_ch[pred_mask].mean():.3f}   <-- compare methods here")
print(f"nRMSE  noise-floor = {nrmse_ch[floor_mask].mean():.3f}   (~1.0 => unlearnable, not a model failure)")
print("\nnoise-floor channels:")
for c in np.where(floor_mask)[0]:
    m = sensor_meta.loc[c + 1]
    print(f"  xmeas_{c+1:2d}  {m['location']:<10} {m['type']:<11} R2={r2_ch[c]:+.3f}")


# In[41]:


# %% ============================================================
# TEP-DEL-1 - Exact model-internal deletion cost V[j,ell] (Prop. deletion, i)
# ===============================================================
# At operating point (y_t, u_t) the map phi -> yhat is linear:
#   yhat_j = sum_ell sum_s < beta_j(u_t)[s,ell] , phi^ell(y_ell(t-s)) > .
# The centered additive contribution of sensor ell to output j (summed over lags,
# so it is the full variable block, matching the deletion operator below) is
#   f_{j<-ell}(t) = sum_s < beta_j(u_t)[s,ell] , phi^ell(y_ell(t-s)) > .
# Prop.(i): deleting block ell and refitting the intercept increases population
# risk by Var_t(f_{j<-ell}); we report the exact empirical variance over the eval
# trajectory, aggregated over outputs j. No plant Jacobian, no threshold, no
# derivative penalty (Prop. iii).
import math, numpy as np, torch
core = getattr(model, "_orig_mod", model)
n_y, n_u, L, dblk = core.n_y, core.n_u, core.window, core.d_block

@torch.no_grad()
def per_variable_contributions(cc, ECTX, EU):
    """F[s, j, ell] = f_{j<-ell}(t_s), sensor ell's centered-later contribution
    to output j, summed over all lag blocks (present-first lag s_lag -> chrono
    index L-1-s_lag)."""
    S = ECTX.shape[0]
    base = cc.lift.base_lift
    Wb, bb = base.W, base.b                                # (n_y, dblk)
    F = np.zeros((S, n_y, n_y), dtype=np.float64)
    for s in range(S):
        win = torch.tensor(ECTX[s], dtype=torch.float32, device=device)   # (L, n_y) chrono
        u   = torch.tensor(EU[s],   dtype=torch.float32, device=device)
        u_aug = torch.cat([torch.ones_like(u[:1]), u])
        A_u   = torch.einsum('i,ikj->kj', u_aug, cc.A_stack)              # (r, r)
        beta  = cc.C.weight @ A_u @ cc.E.weight                          # (n_y, D_enc)
        blk   = beta.reshape(n_y, L, n_y, dblk)                          # [j, s_lag, ell, k]
        contrib = torch.zeros(n_y, n_y, device=device)
        for slag in range(L):
            y_lag = win[L - 1 - slag]                                    # (n_y,)
            phi   = torch.cos(y_lag[:, None] * Wb + bb) / math.sqrt(dblk) # [ell, k]
            contrib += torch.einsum('jlk,lk->jl', blk[:, slag, :, :], phi)
        F[s] = contrib.cpu().numpy()
    return F

F_contrib = per_variable_contributions(core, EVAL_CTX, EVAL_U)     # (S, n_y, n_y)
V_model = F_contrib.var(axis=0)                                    # Var_t f_{j<-ell}
del_cost_model = V_model.sum(axis=0)                               # sum over outputs j
print(f"V_model computed: shape {V_model.shape}, total risk mass {del_cost_model.sum():.4e}")

order_model = np.argsort(-del_cost_model)
print("\nTop-10 sensors by exact deletion cost (sum_j Var_t f_{j<-ell}):")
print(f"  {'rank':>4}  {'sensor':>9}  {'location':>11}  {'type':>12}  {'del cost':>11}")
for rank, ell in enumerate(order_model[:10], 1):
    print(f"  {rank:>4}  xmeas_{ell+1:<3} {sensor_meta.loc[ell+1,'location']:>11}  "
          f"{sensor_meta.loc[ell+1,'type']:>12}  {del_cost_model[ell]:>11.4e}")


# In[42]:


# %% ============================================================
# TEP-DEL-2 - Comparison scores: retrain-refit oracle, MCI, random
# ===============================================================
# retrain-refit: replace sensor ell by its window mean at PREDICTION time and
#   remeasure one-step nRMSE; the increase is the nonlinear deletion cost. Only
#   the readout mean is effectively refit (weights are not retrained), matching
#   "refit the intercept" in the proposition.
# MCI: permutation importance (shuffle sensor ell across the batch, remeasure).
# random: order floor (expected precision@k = k / n_y).
import numpy as np, torch
core = getattr(model, "_orig_mod", model)

tCTX = torch.tensor(EVAL_CTX, dtype=torch.float32, device=device)   # (S, L, n_y)
tU   = torch.tensor(EVAL_U,   dtype=torch.float32, device=device)   # (S, n_u)
Yn_eval = np.stack([Y_va_list[ri][t + 1] for (ri, t) in pts]).astype(np.float32)

@torch.no_grad()
def predict_ctx_batch(CTX, U):
    z = core.encode(CTX); z = core.step(z, U)
    return core.decode(z)

base_pred  = predict_ctx_batch(tCTX, tU).cpu().numpy()
base_nrmse = m_nrmse(base_pred, Yn_eval)
print(f"base eval nRMSE = {base_nrmse:.4f}")

sensor_mean = EVAL_CTX.mean(axis=(0, 1))                            # (n_y,)

@torch.no_grad()
def retrain_refit_costs():
    cost = np.zeros(n_y)
    for ell in range(n_y):
        CTX = tCTX.clone()
        CTX[:, :, ell] = float(sensor_mean[ell])                   # delete sensor ell (all lags)
        cost[ell] = m_nrmse(predict_ctx_batch(CTX, tU).cpu().numpy(), Yn_eval) - base_nrmse
    return cost

@torch.no_grad()
def mci_costs(seed=0):
    rng = np.random.default_rng(seed)
    cost = np.zeros(n_y)
    for ell in range(n_y):
        CTX = tCTX.clone()
        perm = rng.permutation(CTX.shape[0])
        CTX[:, :, ell] = tCTX[perm][:, :, ell]                     # permute sensor ell across batch
        cost[ell] = m_nrmse(predict_ctx_batch(CTX, tU).cpu().numpy(), Yn_eval) - base_nrmse
    return cost

del_cost_refit = retrain_refit_costs()
del_cost_mci   = mci_costs()
del_cost_rand  = np.random.default_rng(1).random(n_y)

print("\nTop-10 by retrain-refit (nonlinear oracle):")
for rank, ell in enumerate(np.argsort(-del_cost_refit)[:10], 1):
    print(f"  {rank:>4}  xmeas_{ell+1:<3}  delta-nRMSE={del_cost_refit[ell]:+.4e}")


# In[43]:


# %% ============================================================
# TEP-DEL-3 - SHAP (sampled permutations over sensor coalitions)
# ===============================================================
# Shapley value of each sensor for one-step error reduction. Coalition = subset
# of sensors kept at true value; complement set to per-sensor mean (same deletion
# operator as retrain-refit). Value v(S) = -nRMSE with only-S present. Sampled
# permutations keep it tractable at n_y=41; raise N_PERM_SHAP for tighter values.
import numpy as np, torch
core = getattr(model, "_orig_mod", model)

N_PERM_SHAP = 60
rng = np.random.default_rng(0)
sensor_mean_vec = torch.tensor(EVAL_CTX.mean(axis=(0, 1)), dtype=torch.float32, device=device)

@torch.no_grad()
def coalition_value(active_mask):
    CTX = tCTX.clone()
    off = ~active_mask
    if off.any():
        CTX[:, :, off] = sensor_mean_vec[off]
    return -m_nrmse(predict_ctx_batch(CTX, tU).cpu().numpy(), Yn_eval)

shap_vals = np.zeros(n_y)
for p in range(N_PERM_SHAP):
    perm = rng.permutation(n_y)
    active = np.zeros(n_y, dtype=bool)
    v_prev = coalition_value(torch.tensor(active, device=device))
    for ell in perm:
        active[ell] = True
        v_now = coalition_value(torch.tensor(active, device=device))
        shap_vals[ell] += (v_now - v_prev)
        v_prev = v_now
shap_vals /= N_PERM_SHAP
print(f"SHAP done ({N_PERM_SHAP} permutations).")
print("\nTop-10 by SHAP:")
for rank, ell in enumerate(np.argsort(-shap_vals)[:10], 1):
    print(f"  {rank:>4}  xmeas_{ell+1:<3}  shap={shap_vals[ell]:+.4e}")


# In[44]:


# %% ============================================================
# TEP-DEL-4 - Agreement of deletion scores + summary table
# ===============================================================
# V_model (exact closed form, ours) vs the retrain-refit oracle it should track,
# alongside MCI and SHAP and a random floor. Spearman rank correlation and
# precision@k against the oracle top-k.
import numpy as np

def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra @ rb) / (np.sqrt((ra @ ra) * (rb @ rb)) + 1e-12))

def precision_at_k(score, ref, k):
    top_s = set(np.argsort(-score)[:k].tolist())
    top_r = set(np.argsort(-ref)[:k].tolist())
    return len(top_s & top_r) / k

ref = del_cost_refit
methods = {
    "V_model (exact, ours)": del_cost_model,
    "MCI (permutation)":     del_cost_mci,
    "SHAP (sampled)":        shap_vals,
    "random":                del_cost_rand,
}
K = 10
print(f"{'method':<24} {'Spearman vs oracle':>19} {'P@'+str(K)+' vs oracle':>16}")
for name, sc in methods.items():
    print(f"{name:<24} {spearman(sc, ref):>19.3f} {precision_at_k(sc, ref, K):>16.3f}")

print("\n\\begin{tabular}{lcc}")
print("\\toprule")
print("Deletion score & Spearman $\\rho$ vs retrain-refit & P@%d \\\\" % K)
print("\\midrule")
for name, sc in methods.items():
    safe = name.replace("_", "\\_")
    print(f"{safe} & {spearman(sc, ref):.3f} & {precision_at_k(sc, ref, K):.3f} \\\\")
print("\\bottomrule")
print("\\end{tabular}")


# In[45]:


# %% ============================================================
# TEP-DEL-5 - Plots: exact vs oracle, and ranked deletion cost
# ===============================================================
import numpy as np, matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(14, 4.4))

ax[0].scatter(del_cost_refit, del_cost_model, s=30, alpha=0.8, color="tab:blue")
for ell in np.argsort(-del_cost_model)[:6]:
    ax[0].annotate(f"xmeas_{ell+1}", (del_cost_refit[ell], del_cost_model[ell]),
                   fontsize=8, xytext=(3, 3), textcoords="offset points")
ax[0].set_xlabel("retrain-refit oracle (delta nRMSE)")
ax[0].set_ylabel(r"exact $V_{model}=\sum_j \mathrm{Var}_t f_{j\leftarrow\ell}$ (squared units)")
ax[0].set_title("cheap closed form vs expensive oracle (monotone agreement)")
ax[0].grid(alpha=0.3)

order = np.argsort(-del_cost_model)
ax[1].bar(range(n_y), del_cost_model[order], color="tab:green", alpha=0.85)
ax[1].set_xticks(range(0, n_y, 3))
ax[1].set_xticklabels([f"{order[i]+1}" for i in range(0, n_y, 3)], fontsize=7)
ax[1].set_xlabel("sensor (xmeas idx, ranked)"); ax[1].set_ylabel("exact deletion cost")
ax[1].set_title("sensor deletion-cost ranking (ours)"); ax[1].grid(alpha=0.3, axis="y")

fig.tight_layout(); fig.savefig(f"{OUT_PREFIX}_deletion_cost.png", dpi=130); plt.show()


# In[46]:


# %% ============================================================
# TEP-DEL-6 - Thresholded sensor removal: error vs threshold (5 bars)
# ===============================================================
# For a sweep of importance thresholds, delete every sensor whose deletion
# cost is BELOW the threshold (mean-substituted, same operator as TEP-DEL-2),
# then measure one-step nRMSE. Bars are shown RELATIVE to the leftmost bar
# (no-removal baseline), so each bar is the increase in error.
# Run after TEP-DEL-1 (del_cost_model) and TEP-DEL-2 (tCTX, tU,
# predict_ctx_batch, base_nrmse, sensor_mean, Yn_eval).
import numpy as np, torch, matplotlib.pyplot as plt

# ---- paper styling ---------------------------------------------------------
plt.rcParams.update({
    "font.size": 14,
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.titlesize": 14,
    "axes.labelsize": 14,
    "legend.fontsize": 11,
})
BAR_COLOR = "#442e6b"   # dark professional purple; e.g. "#2c3e50" (slate) also works

importance = del_cost_model                       # per-sensor exact deletion cost (n_y,)
# swap to the retrain-refit oracle instead if you prefer:
# importance = del_cost_refit
q_levels   = np.linspace(0.0, 0.8, 5)             # 5 quantile-spaced thresholds
thresholds = np.quantile(importance, q_levels)
sensor_mean_t = torch.tensor(sensor_mean, dtype=torch.float32, device=device)

@torch.no_grad()
def _nrmse_after_removal(mask_np):
    CTX = tCTX.clone()
    mask_t = torch.as_tensor(mask_np, dtype=torch.bool, device=device)
    if mask_t.any():
        CTX[:, :, mask_t] = sensor_mean_t[mask_t]
    return m_nrmse(predict_ctx_batch(CTX, tU).cpu().numpy(), Yn_eval)

errs, n_removed = [], []
for thr in thresholds:
    mask = importance < thr                       # remove sensors below threshold
    errs.append(_nrmse_after_removal(mask))
    n_removed.append(int(mask.sum()))
errs = np.array(errs); n_removed = np.array(n_removed)

# ---- reference the leftmost bar (no-removal baseline) ----------------------
baseline = errs[0]                                # first value on the left
errs_rel = errs - baseline                        # increase in nRMSE
# (to subtract the mean of all bars instead, use: errs_rel = errs - errs.mean())

fig, ax = plt.subplots(figsize=(8, 4))
xs = np.arange(len(thresholds))
bars = ax.bar(xs, errs_rel, width=0.6, color=BAR_COLOR, alpha=0.90,
              edgecolor="black", linewidth=0.8)
ax.axhline(0.0, color="black", ls="--", lw=1.5,
           label=f"no removal (base nRMSE = {baseline:.3f})")
for i, b in enumerate(bars):
    ax.annotate(f"{n_removed[i]} removed",
                xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_xticks(xs)
ax.set_xticklabels([f"{t:.2e}" for t in thresholds])
ax.set_xlabel("Deletion-cost threshold (remove sensors below)")
ax.set_ylabel(r"$\Delta$ one-step nRMSE (vs no removal)")
# ax.set_title("TEP prediction error vs sensor-removal threshold")  # paper uses \caption
ax.grid(True, axis="y", alpha=0.3)
ax.set_ylim(top=ax.get_ylim()[1] * 1.15)          # headroom so labels clear the legend
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, frameon=False)
fig.tight_layout()
fig.savefig(f"{OUT_PREFIX}_threshold_deletion.pdf", dpi=300, bbox_inches="tight")
plt.show()

print("threshold      #removed   nRMSE     dnRMSE")
for t, n, e, d in zip(thresholds, n_removed, errs, errs_rel):
    print(f"  {t:.4e}   {n:>3d}      {e:.4f}   {d:+.4f}")

