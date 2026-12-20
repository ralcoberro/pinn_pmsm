"""
PANN torque-harmonic surrogate: reusable code extracted from
pinn_torque_femm_pytorch.ipynb, plus cross-validation, phase encodings
and ripple metrics used by the paper experiments.
"""
import os
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from femm_utils import cogging_torque_from_row, cogging_conformal_from_row

DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset')
DATASET_V2_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset_v2')

SELECTED_HARMONICS = [0, 2, 6]

# Cogging design parameters used when the dataset was generated
# (DEFAULT_FIXED_PARAMS in generate_pinn_dataset.ipynb).
DATASET_K1 = 1
DATASET_K2 = 0.02

# Input sets for the ablation study
INPUT_SETS = {
    'NN':     ['b', 'x', 'outer_radius'],
    'PANN-5': ['b', 'x', 'outer_radius', 'phase_current', 'torque'],
    'PANN-6': ['b', 'x', 'outer_radius', 'phase_current', 'torque', 'cogging_zhu'],
}

PHASE_ENCODINGS = ('polar', 'sincos', 'cartesian')


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_dataframe(data_dir=DATASET_DIR, k1=DATASET_K1, k2=DATASET_K2):
    """
    Merge designs.csv and torque_results.csv (valid rows only) and add:
      cogging_zhu     analytical cogging peak with the dataset pole arc (k1, k2)
      cogging_zhu_k0  same with k1 = k2 = 0 (as used by the original notebook)
      cogging_conf    cogging with the conformal-mapping permeance (T6 residual base)
      ripple_fea      peak-to-peak / mean of the full FEA waveform
    """
    designs_csv = os.path.join(data_dir, 'designs.csv')
    torque_csv = os.path.join(data_dir, 'torque_results.csv')
    waveform_dir = os.path.join(data_dir, 'torque_waveforms')
    if not os.path.isdir(waveform_dir):
        waveform_dir = os.path.join(data_dir, 'waveforms')   # dataset_v2 layout
    df_des = pd.read_csv(designs_csv)
    df_des = df_des[df_des['error_code'] == 0]
    df_des = df_des[df_des['fem_file'].notna() & (df_des['fem_file'].str.strip() != '')].copy()

    df_des['cogging_zhu'] = df_des.apply(
        lambda r: cogging_torque_from_row(r, k1=k1, k2=k2), axis=1)
    df_des['cogging_zhu_k0'] = df_des.apply(cogging_torque_from_row, axis=1)
    df_des['cogging_conf'] = df_des.apply(
        lambda r: cogging_conformal_from_row(r, k1=k1, k2=k2), axis=1)

    df_torque = pd.read_csv(torque_csv)
    df = pd.merge(df_des, df_torque, on='sample_id', how='inner').sort_values('sample_id')

    ripple = []
    for fem_file in df['fem_file']:
        wf = pd.read_csv(os.path.join(waveform_dir, fem_file.replace('.fem', '.csv')))
        t = wf['torque'].values
        ripple.append((t.max() - t.min()) / t.mean())
    df['ripple_fea'] = ripple
    return df.reset_index(drop=True)


def encode_targets(df, harmonics=SELECTED_HARMONICS, encoding='polar'):
    """
    Build the target matrix. h0 is always its amplitude (mean torque); its
    phase is zero by definition and is not learned.
      polar     : A_k, phi_k [deg]
      sincos    : A_k, sin(phi_k), cos(phi_k)
      cartesian : A_k cos(phi_k), A_k sin(phi_k)
    """
    cols, data = [], []
    cols.append('h0_amp')
    data.append(df['h0_amp'].values)
    for h in harmonics:
        if h == 0:
            continue
        amp = df[f'h{h}_amp'].values
        phi = np.deg2rad(df[f'h{h}_phase'].values)
        if encoding == 'polar':
            cols += [f'h{h}_amp', f'h{h}_phase']
            data += [amp, np.rad2deg(phi)]
        elif encoding == 'sincos':
            cols += [f'h{h}_amp', f'h{h}_sin', f'h{h}_cos']
            data += [amp, np.sin(phi), np.cos(phi)]
        elif encoding == 'cartesian':
            cols += [f'h{h}_re', f'h{h}_im']
            data += [amp * np.cos(phi), amp * np.sin(phi)]
        else:
            raise ValueError(encoding)
    return np.stack(data, axis=1).astype(np.float32), cols


def decode_targets(Y, harmonics=SELECTED_HARMONICS, encoding='polar'):
    """Inverse of encode_targets: returns dict h -> (amp, phase_deg) arrays."""
    out = {0: (Y[:, 0], np.zeros(len(Y)))}
    j = 1
    for h in harmonics:
        if h == 0:
            continue
        if encoding == 'polar':
            amp, ph = Y[:, j], Y[:, j + 1]
            j += 2
        elif encoding == 'sincos':
            amp, ph = Y[:, j], np.rad2deg(np.arctan2(Y[:, j + 1], Y[:, j + 2]))
            j += 3
        else:
            re, im = Y[:, j], Y[:, j + 1]
            amp, ph = np.hypot(re, im), np.rad2deg(np.arctan2(im, re))
            j += 2
        out[h] = (np.abs(amp), ph)
    return out


def reconstruct_waveform(amps, phases_deg, harmonic_indices, n_points=360):
    """T(theta) = h0_amp + sum_k hk_amp * cos(k*theta + hk_phase)."""
    theta_deg = np.linspace(0, 360, n_points, endpoint=False)
    theta_rad = np.deg2rad(theta_deg)
    torque = np.zeros(n_points)
    for a, p, k in zip(amps, phases_deg, harmonic_indices):
        if k == 0:
            torque += a
        else:
            torque += a * np.cos(k * theta_rad + np.deg2rad(p))
    return theta_deg, torque


def ripple_from_harmonics(harm, n_points=360):
    """Peak-to-peak ripple / mean for each row of a decoded harmonic dict."""
    ks = sorted(harm)
    n = len(harm[0][0])
    r = np.empty(n)
    for i in range(n):
        _, t = reconstruct_waveform([harm[k][0][i] for k in ks],
                                    [harm[k][1][i] for k in ks], ks, n_points)
        r[i] = (t.max() - t.min()) / t.mean()
    return r


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class Normalizer:
    """Min-max scaler to [-1, 1]."""
    def __init__(self, lo, hi, eps=1e-12):
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.eps = eps

    def encode(self, x):
        return (2.0 * (x - self.lo) / (self.hi - self.lo + self.eps) - 1.0).astype(np.float32)

    def decode(self, z):
        return ((z + 1.0) * 0.5 * (self.hi - self.lo) + self.lo).astype(np.float32)

    @classmethod
    def from_data(cls, data):
        return cls(data.min(axis=0), data.max(axis=0))


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, width=64, depth=4, act=nn.Tanh, dropout=0.0):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, width), act()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = width
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


def train_surrogate(Xn_train, Yn_train, Xn_val, Yn_val,
                    width=64, depth=4, epochs=10000, lr=1e-3, batch_size=32,
                    dropout=0.15, weight_decay=5e-4, es_patience=500, seed=42):
    """
    Adam + cosine annealing with warm restarts + early stopping on val loss
    (best weights restored). Same as train_surrogate_v2 in the notebook.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = MLP(Xn_train.shape[1], Yn_train.shape[1], width=width, depth=depth,
                dropout=dropout)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=500, T_mult=2, eta_min=1e-6)
    criterion = nn.MSELoss()

    dl_train = DataLoader(TensorDataset(torch.tensor(Xn_train), torch.tensor(Yn_train)),
                          batch_size=batch_size, shuffle=True)
    X_val_t, Y_val_t = torch.tensor(Xn_val), torch.tensor(Yn_val)

    hist = []
    best_val, best_state, no_improve = float('inf'), None, 0
    for ep in range(1, epochs + 1):
        model.train()
        batch_losses = []
        for Xb, Yb in dl_train:
            optimizer.zero_grad()
            loss = criterion(model(Xb), Yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), Y_val_t).item()
        scheduler.step(ep)

        if val_loss < best_val:
            best_val, best_state, no_improve = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            no_improve += 1
        if ep == 1 or ep % 50 == 0:
            hist.append({'epoch': ep, 'train_loss': np.mean(batch_losses),
                         'val_loss': val_loss, 'lr': optimizer.param_groups[0]['lr']})
        if no_improve >= es_patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    return model, pd.DataFrame(hist)


def predict(model, norm_X, norm_Y, X):
    with torch.no_grad():
        return norm_Y.decode(model(torch.tensor(norm_X.encode(X))).numpy())


# ---------------------------------------------------------------------------
# Experiment helper
# ---------------------------------------------------------------------------
def fit_and_eval(df_train, df_test, input_cols, encoding='polar',
                 val_frac=0.15, seed=42, **train_kw):
    """
    Train on df_train (an inner split of val_frac is used for early stopping)
    and return per-sample predictions and truths on df_test in physical units.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df_train))
    n_val = max(2, int(round(val_frac * len(df_train))))
    d_val, d_fit = df_train.iloc[idx[:n_val]], df_train.iloc[idx[n_val:]]

    X_fit = d_fit[input_cols].values.astype(np.float32)
    X_val = d_val[input_cols].values.astype(np.float32)
    X_test = df_test[input_cols].values.astype(np.float32)
    Y_fit, _ = encode_targets(d_fit, encoding=encoding)
    Y_val, _ = encode_targets(d_val, encoding=encoding)
    Y_test, _ = encode_targets(df_test, encoding=encoding)

    norm_X, norm_Y = Normalizer.from_data(X_fit), Normalizer.from_data(Y_fit)
    model, _ = train_surrogate(norm_X.encode(X_fit), norm_Y.encode(Y_fit),
                               norm_X.encode(X_val), norm_Y.encode(Y_val),
                               seed=seed, **train_kw)
    Y_pred = predict(model, norm_X, norm_Y, X_test)
    return (decode_targets(Y_pred, encoding=encoding),
            decode_targets(Y_test, encoding=encoding))


def phase_error_deg(p_pred, p_true):
    """Absolute angular difference wrapped to [0, 180]."""
    d = (p_pred - p_true + 180.0) % 360.0 - 180.0
    return np.abs(d)
