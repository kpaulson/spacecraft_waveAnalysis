#!/usr/bin/env python3
"""
psp_turbulenceAnalysis_brokenPowerLawFitter.py
=============================================
Multiprocess batch extraction of turbulent magnetic spectral breaks, cascade slopes,
instrument noise floors, and coherent ion-scale wave excess power for Parker Solar Probe.

Statistical Engine:
    Fits the additive linear power model P_model(f) = P_BPL(f) + C_noise via exact
    Whittle / Gamma Maximum Likelihood Estimation (MLE) using per-bin incoherent
    sample counts K_i, followed by SNR regime partitioning (SNR = 10, 1, 0.1).

Pipeline Mapping:
    Input:  DRIVE_ROOT/Research/PSP/WaveAnalysis/WaveAnalysis_Files/v1.X/YYYY/MM/
    Output: DRIVE_ROOT/Research/PSP/TurbulenceAnalysis/TurbulenceAnalysis_Files/v2.X/YYYY/MM/
"""

import os
import sys
import glob
import gc
import socket
import platform
import argparse
import tempfile
import shutil
import time
import warnings
import concurrent.futures
from datetime import datetime, timedelta, timezone
from multiprocessing import Manager
from contextlib import redirect_stdout

# Cross-platform memory guard (POSIX only; skipped cleanly on Windows)
try:
    import resource
except ImportError:
    resource = None

# Rich live terminal dashboard imports
from rich.live import Live
from rich.table import Table
from rich.panel import Panel

import numpy as np
import pandas as pd
import cdflib
from scipy.optimize import minimize, brentq
import matplotlib.pyplot as plt

# Discover central shared repository modules (config.py) one directory level up
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    import config
    CONFIG_AVAILABLE = True
except ImportError:
    CONFIG_AVAILABLE = False

# =============================================================================
# PUBLICATION PLOTTING CONFIGURATION (AGU / GRL / ApJ STANDARDS)
# =============================================================================
plt.rcParams.update({
    'font.size': 12,
    'axes.linewidth': 1.5,
    'axes.labelsize': 13,
    'axes.titlesize': 13,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 6,
    'xtick.major.width': 1.5,
    'ytick.major.size': 6,
    'ytick.major.width': 1.5,
    'xtick.minor.size': 3.5,
    'xtick.minor.width': 1.0,
    'ytick.minor.size': 3.5,
    'ytick.minor.width': 1.0,
    'lines.linewidth': 1.6,
    'figure.autolayout': True
})

# High-contrast, colorblind-safe Okabe-Ito palette
PALETTE = {
    'turb_mean':   '#000000',  # Incoherent ensemble-averaged PSD
    'wave_mean':   '#D55E00',  # Coherent wave emissions (vermillion)
    'model_total': '#0072B2',  # Full additive model: P_BPL(f) + C_noise (royal blue)
    'model_turb':  '#56B4E9',  # Decomposed underlying cascade P_BPL(f) (sky blue)
    'noise_floor': '#666666',  # Fitted instrument noise floor C_noise (slate gray)
    'break_freq':  '#CC79A7',  # Ion-scale spectral break f_b (reddish purple)
    'snr_cross':   '#009E73',  # SNR = 1 crossover frequency f_c (bluish green)
    'snr_bend':    '#E69F00',  # SNR transition bend 0.1 <= SNR <= 10 (amber tint)
    'excess_fill': '#F0E442',  # Continuum-subtracted coherent wave excess (yellow)
    'excluded':    '#EAEAEA'   # Excluded low-frequency FFT edge channels
}

def log_status(message: str) -> None:
    """Outputs execution logs with formatted time-stamps [HH:MM:SS]."""
    timestamp = datetime.now().strftime('%H:%M:%S')
    print(f"[{timestamp}] {message}", flush=True)

# Compatibility shim for NumPy trapezoidal integration across NumPy 1.x and 2.x
_trapezoid = getattr(np, 'trapezoid', getattr(np, 'trapz', None))

# =============================================================================
# MULTIPROCESSING QUEUE LOGGER & SYSTEM CONTROLS
# =============================================================================
class QueueLogger:
    """Redirects print statements from worker processes directly to the Rich console queue."""
    def __init__(self, queue):
        self.queue = queue
    def write(self, msg: str):
        msg_str = msg.strip()
        if msg_str:
            self.queue.put(msg_str)
    def flush(self):
        pass

def limit_memory(max_gb: float = 8.0) -> None:
    """Prevents any single worker process from exceeding virtual memory limits on POSIX."""
    if resource is None:
        return
    try:
        max_bytes = int(max_gb * 1024 * 1024 * 1024)
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        resource.setrlimit(resource.RLIMIT_AS, (max_bytes, hard))
    except Exception:
        pass

def get_peak_ram_str() -> str:
    """Retrieves current resident memory (RSS) across Linux, macOS, and Windows."""
    if resource is not None:
        try:
            peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if platform.system() == 'Darwin':
                peak_kb /= 1024.0
            return f"{peak_kb / (1024.0 * 1024.0):.2f} GB"
        except Exception:
            pass

    if platform.system() == 'Windows':
        try:
            import ctypes
            from ctypes import wintypes
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ('cb', wintypes.DWORD),
                    ('PageFaultCount', wintypes.DWORD),
                    ('PeakWorkingSetSize', ctypes.c_size_t),
                    ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t),
                    ('PeakPagefileUsage', ctypes.c_size_t),
                ]
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return f"{counters.WorkingSetSize / (1024.0**3):.2f} GB"
        except Exception:
            pass

    return "-"

def set_terminal_tab_title(title_text: str) -> None:
    """Writes OSC escape sequences directly to controlling terminal devices."""
    try:
        if os.name == 'posix':
            with open('/dev/tty', 'w') as tty:
                tty.write(f"\033]0;{title_text}\007")
                tty.flush()
        elif os.name == 'nt':
            with open('CON', 'w') as tty:
                tty.write(f"\033]0;{title_text}\007")
                tty.flush()
    except Exception:
        pass

def make_dashboard(worker_states: dict, completed: int, total: int) -> Panel:
    """Renders a dynamic live multi-row UI panel for turbulence fitting workers."""
    table = Table(expand=True)
    table.add_column("Worker", justify="center", style="cyan bold", no_wrap=True)
    table.add_column("Date", justify="center", style="green")
    table.add_column("Chunk", justify="center", style="yellow")
    table.add_column("Status", justify="left", style="white")
    table.add_column("Peak RAM", justify="right", style="magenta")

    for slot_id in sorted(worker_states.keys()):
        state = worker_states[slot_id]
        table.add_row(
            f"Worker {slot_id + 1}",
            state.get('date', 'Idle'),
            state.get('chunk', '-'),
            state.get('status', 'Idle'),
            state.get('ram', '-')
        )
        
    pct = (completed / total * 100) if total > 0 else 0.0
    title_str = f"PSP Turbulence Whittle-MLE Fitter | Progress: {completed}/{total} Days ({pct:.1f}%)"
    return Panel(table, title=title_str, border_style="bold cyan")

# =============================================================================
# ENVIRONMENT & PATH RESOLUTION
# =============================================================================
def resolve_drive_root() -> str:
    """Detects runtime host and resolves normalized Google Drive research root."""
    root = None
    if CONFIG_AVAILABLE:
        try:
            root = config.get_drive_path().rstrip('/\\')
        except Exception:
            pass

    if not root:
        hostname = socket.gethostname().lower()
        if 'fc.cfa.harvard.edu' in hostname or hostname.startswith('fc'):
            root = '/home/kpaulson/MyDrive'
        elif platform.system() == 'Windows':
            root = 'G:/My Drive' if os.path.exists('G:/My Drive') else 'G:\\My Drive'
        else:
            expanded_mydrive = os.path.expanduser('~/MyDrive')
            root = expanded_mydrive if os.path.exists(expanded_mydrive) else os.path.expanduser('~')

    return root.replace('\\', '/')

def derive_output_version(v_in: str) -> str:
    """Maps input waveAnalysis version 1.X to output turbulence version 2.X."""
    minor_parts = v_in.split('.', 1)[-1]
    return f"2.{minor_parts}"

# =============================================================================
# BLOCK 1: DATA LOADING & LOCAL RAM CACHING
# =============================================================================
def load_wave_analysis_cdf(cdf_path: str) -> dict:
    """Extracts spectral matrices and frequencies via a local temp copy to avoid network I/O locks."""
    if not os.path.exists(cdf_path):
        raise FileNotFoundError(f"WaveAnalysis CDF file not found: {cdf_path}")

    fd, temp_file_path = tempfile.mkstemp(suffix='.cdf')
    os.close(fd)
    shutil.copyfile(cdf_path, temp_file_path)

    wave_dict = {}
    try:
        with cdflib.CDF(temp_file_path) as cdf:
            raw_time = cdf.varget('fft_time')
            wave_dict['unix_time_s'] = cdflib.cdfepoch.unixtime(raw_time)

            freqs = cdf.varget('frequencies')
            if freqs.ndim > 1:
                freqs = freqs[0, :]
            wave_dict['frequencies_hz'] = np.ascontiguousarray(freqs, dtype=np.float64)

            power_b = cdf.varget('wave_power_B')
            coherency = cdf.varget('coherency')

            # Mask non-positive fill values (-1e31) and unphysical coherencies outside [0, 1]
            power_b = np.where((power_b <= 1e-12) | (power_b < -1e30), np.nan, power_b)
            coherency = np.where((coherency < 0.0) | (coherency > 1.0), np.nan, coherency)

            wave_dict['power_b_nt2_per_hz'] = np.ascontiguousarray(power_b, dtype=np.float64)
            wave_dict['coherency_unitless'] = np.ascontiguousarray(coherency, dtype=np.float64)
    finally:
        if os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except OSError:
                pass

    return wave_dict

# =============================================================================
# BLOCK 2: PHYSICAL MODELS & WHITTLE / GAMMA MLE OPTIMIZATION
# =============================================================================
def smooth_broken_power_law_linear(
    freqs_hz: np.ndarray,
    fb_hz: float,
    p0_nt2_per_hz: float,
    alpha_inertial: float,
    alpha_kinetic: float,
    delta_decades: float
) -> np.ndarray:
    """
    Evaluates the continuously differentiable broken power law in linear space (nT^2/Hz).
    Uses bounded log10 arguments to eliminate floating-point overflow at sharp transitions.
    """
    log10_ratio = np.log10(np.maximum(freqs_hz, 1e-12) / fb_hz)
    arg = np.clip(log10_ratio / delta_decades, -50.0, 50.0)
    transition = delta_decades * np.log10(0.5 * (1.0 + 10.0**arg))
    log10_p = np.log10(p0_nt2_per_hz) - alpha_inertial * log10_ratio + (alpha_inertial - alpha_kinetic) * transition
    return 10.0**log10_p

def find_snr_transition_freq(
    target_snr: float,
    fb_hz: float,
    p0_nt2_per_hz: float,
    alpha_inertial: float,
    alpha_kinetic: float,
    delta_decades: float,
    c_noise_nt2_per_hz: float
) -> float:
    """
    Solves SNR(f) = P_BPL(f) / C_noise = target_snr via bracketed Brent root finding.
    Returns NaN if the transition lies outside [1e-4, 1e4] Hz.
    """
    if c_noise_nt2_per_hz <= 0.0 or p0_nt2_per_hz <= 0.0:
        return np.nan
    target_power = target_snr * c_noise_nt2_per_hz

    def residual_log10(log10_f: float) -> float:
        p_val = smooth_broken_power_law_linear(
            10.0**log10_f, fb_hz, p0_nt2_per_hz, alpha_inertial, alpha_kinetic, delta_decades
        )
        return np.log10(max(p_val, 1e-30)) - np.log10(target_power)

    try:
        if residual_log10(-4.0) * residual_log10(4.0) > 0.0:
            return np.nan
        return float(10.0**brentq(residual_log10, -4.0, 4.0, xtol=1e-6))
    except Exception:
        return np.nan

def fit_turbulent_whittle_mle(
    freqs_hz: np.ndarray,
    mean_psd_nt2_per_hz: np.ndarray,
    k_eff_bins: np.ndarray,
    f_min: float = 0.40,
    f_max: float = None,
    fb_min: float = 0.10,
    fb_max: float = 5.00
) -> dict:
    """
    Fits the full additive linear power model P_model(f) = P_BPL(f) + C_noise by
    minimizing the exact Whittle / Gamma negative log-likelihood:
        L(theta) = sum_i K_i * [ ln(P_model(f_i)) + P_meas(f_i) / P_model(f_i) ]
    where K_i is the exact count of valid incoherent FFT spectra in frequency bin i.
    """
    fit_mask = (
        np.isfinite(mean_psd_nt2_per_hz) &
        (mean_psd_nt2_per_hz > 0.0) &
        (k_eff_bins >= 1) &
        (freqs_hz >= f_min)
    )
    if f_max is not None:
        fit_mask &= (freqs_hz <= f_max)

    if np.count_nonzero(fit_mask) < 10:
        return None

    f_fit = freqs_hz[fit_mask]
    p_fit = mean_psd_nt2_per_hz[fit_mask]
    k_fit = k_eff_bins[fit_mask].astype(np.float64)

    # Data-driven initialization: estimate noise plateau from top octile of frequencies
    n_tail = max(4, len(p_fit) // 8)
    c_noise_init = max(float(np.nanmedian(p_fit[-n_tail:])), 1e-10)

    fb_init = float(np.clip(1.2, fb_min * 1.1, fb_max * 0.9))
    idx_fb = int(np.argmin(np.abs(f_fit - fb_init)))
    p0_init = max(float(p_fit[idx_fb]) - c_noise_init, float(p_fit[idx_fb]) * 0.5, 1e-8)

    # Parameter vector: [ln(fb_hz), ln(p0), alpha_inertial, alpha_kinetic, delta_decades, ln(c_noise)]
    x0 = np.array([
        np.log(fb_init),
        np.log(p0_init),
        1.67,
        3.20,
        0.20,
        np.log(c_noise_init)
    ], dtype=np.float64)

    bounds = [
        (np.log(fb_min), np.log(fb_max)),   # ln(fb_hz): bounded to physical ion-scale break band
        (np.log(1e-10), np.log(1e5)),       # ln(p0_nt2_per_hz)
        (0.50, 2.50),                       # alpha_inertial: Kolmogorov/IK inertial range
        (1.80, 6.00),                       # alpha_kinetic: steepened kinetic dissipation cascade
        (0.02, 0.80),                       # delta_decades: transition width
        (np.log(1e-12), np.log(1e0))        # ln(c_noise_nt2_per_hz): additive noise floor
    ]

    def neg_log_likelihood(params: np.ndarray) -> float:
        fb_val = np.exp(params[0])
        p0_val = np.exp(params[1])
        a1_val = params[2]
        a2_val = params[3]
        d_val  = params[4]
        cn_val = np.exp(params[5])

        p_turb = smooth_broken_power_law_linear(f_fit, fb_val, p0_val, a1_val, a2_val, d_val)
        p_mod = np.maximum(p_turb + cn_val, 1e-30)
        return float(np.sum(k_fit * (np.log(p_mod) + p_fit / p_mod)))

    res = minimize(
        neg_log_likelihood,
        x0=x0,
        method='L-BFGS-B',
        bounds=bounds,
        options={'maxiter': 1500, 'ftol': 1e-10}
    )

    if not np.all(np.isfinite(res.x)):
        return None

    fb_hz = float(np.exp(res.x[0]))
    p0_nt2_per_hz = float(np.exp(res.x[1]))
    alpha_inertial = float(res.x[2])
    alpha_kinetic = float(res.x[3])
    delta_decades = float(res.x[4])
    c_noise_nt2_per_hz = float(np.exp(res.x[5]))

    # Fisher Information Matrix (FIM) for 1-sigma parameter uncertainties:
    # I_ab = sum_i K_i * (d ln mu_i / d theta_a) * (d ln mu_i / d theta_b)
    eps = 1e-5
    n_params = len(res.x)
    jac_log_mu = np.zeros((len(f_fit), n_params), dtype=np.float64)
    for j in range(n_params):
        p_hi = res.x.copy()
        p_lo = res.x.copy()
        p_hi[j] += eps
        p_lo[j] -= eps
        mu_hi = smooth_broken_power_law_linear(f_fit, np.exp(p_hi[0]), np.exp(p_hi[1]), p_hi[2], p_hi[3], p_hi[4]) + np.exp(p_hi[5])
        mu_lo = smooth_broken_power_law_linear(f_fit, np.exp(p_lo[0]), np.exp(p_lo[1]), p_lo[2], p_lo[3], p_lo[4]) + np.exp(p_lo[5])
        jac_log_mu[:, j] = (np.log(np.maximum(mu_hi, 1e-30)) - np.log(np.maximum(mu_lo, 1e-30))) / (2.0 * eps)

    fim = (jac_log_mu.T * k_fit) @ jac_log_mu
    try:
        cov = np.linalg.pinv(fim)
        perr = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except Exception:
        perr = np.full(n_params, np.nan)

    # Reduced Gamma deviance D / dof (expected ~ 1.0 under true Gamma(K_i, mu_i/K_i) model)
    p_turb_fit = smooth_broken_power_law_linear(f_fit, fb_hz, p0_nt2_per_hz, alpha_inertial, alpha_kinetic, delta_decades)
    p_mod_fit = p_turb_fit + c_noise_nt2_per_hz
    ratio = np.maximum(p_fit / p_mod_fit, 1e-30)
    deviance = 2.0 * np.sum(k_fit * ((ratio - 1.0) - np.log(ratio)))
    dof = max(1, len(f_fit) - n_params)
    reduced_gamma_deviance = float(deviance / dof)

    # SNR Regime Partitioning Frequencies: SNR(f) = P_BPL(f) / C_noise
    f_snr10_hz = find_snr_transition_freq(10.0, fb_hz, p0_nt2_per_hz, alpha_inertial, alpha_kinetic, delta_decades, c_noise_nt2_per_hz)
    f_crossover_hz = find_snr_transition_freq(1.0, fb_hz, p0_nt2_per_hz, alpha_inertial, alpha_kinetic, delta_decades, c_noise_nt2_per_hz)
    f_snr01_hz = find_snr_transition_freq(0.1, fb_hz, p0_nt2_per_hz, alpha_inertial, alpha_kinetic, delta_decades, c_noise_nt2_per_hz)

    return {
        'fb_hz': fb_hz,
        'sigma_fb_hz': float(fb_hz * perr[0]),
        'p0_nt2_per_hz': p0_nt2_per_hz,
        'alpha_inertial': alpha_inertial,
        'sigma_alpha_inertial': float(perr[2]),
        'alpha_kinetic': alpha_kinetic,
        'sigma_alpha_kinetic': float(perr[3]),
        'delta_decades': delta_decades,
        'c_noise_nt2_per_hz': c_noise_nt2_per_hz,
        'sigma_c_noise_nt2_per_hz': float(c_noise_nt2_per_hz * perr[5]),
        'f_snr10_hz': f_snr10_hz,
        'f_crossover_hz': f_crossover_hz,
        'f_snr01_hz': f_snr01_hz,
        'kinetic_resolved': bool(np.isfinite(f_crossover_hz) and (f_crossover_hz > fb_hz)),
        'reduced_gamma_deviance': reduced_gamma_deviance,
        'f_min_fit': f_min,
        'f_max_fit': f_max if f_max is not None else float(freqs_hz[-1]),
        'fit_mask': fit_mask
    }

# =============================================================================