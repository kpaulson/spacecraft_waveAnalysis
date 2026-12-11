import os
import re
import glob
import base64
import urllib.request
from dataclasses import dataclass, field
from typing import Optional, Dict, Tuple, List
import numpy as np
import cdflib

import config
from core_waves import data_loader


@dataclass
class MissionAdapter:
    """Encapsulates mission-specific ingestion, geometry, and CDF metadata."""
    name: str
    code: str                     # Short uppercase prefix (e.g., 'PSP', 'SOLO')
    output_folder: str            # Subdirectory under Research/<output_folder>/WaveAnalysis
    chunk_hours: int              # 6 for PSP, 24 for SolO/Wind
    ref_vector: List[float]       # Transverse alignment reference R (e.g., [0, -1, 0])
    missing_e_axis: Optional[int] # 2 (Ez) for PSP, 0 (Ex) for SolO if 2D, None if 3D/B-only
    antenna_length: float = 3.5   # Mission default effective baseline (meters)
    cdf_meta: Dict[str, str] = field(default_factory=dict)

    def fetch_or_find_files(self, start_dt, auth=None) -> Tuple[Optional[str], Optional[str]]:
        raise NotImplementedError

    def load_mag(self, mag_file: str) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def load_efield(self, ef_file: str, antenna_length: float = 3.5) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


def _get_latest_file(pattern: str) -> Optional[str]:
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


def _download_http_file(remote_dir_url: str, regex_pattern: str, target_dir: str, auth=None) -> Optional[str]:
    """Scrapes an HTTP directory index for the latest matching CDF and caches it locally."""
    os.makedirs(target_dir, exist_ok=True)
    try:
        headers = {}
        if auth:
            user, passwd = auth
            b64_creds = base64.b64encode(f"{user}:{passwd}".encode()).decode()
            headers["Authorization"] = f"Basic {b64_creds}"

        req = urllib.request.Request(remote_dir_url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            html = resp.read().decode("utf-8", errors="ignore")

        matches = sorted(list(set(re.findall(regex_pattern, html))))
        if not matches:
            return None

        latest_filename = matches[-1]
        remote_url = f"{remote_dir_url}{latest_filename}"
        local_path = os.path.join(target_dir, latest_filename)

        dl_req = urllib.request.Request(remote_url, headers=headers)
        with urllib.request.urlopen(dl_req, timeout=60) as resp, open(local_path, "wb") as out_f:
            out_f.write(resp.read())

        return local_path
    except Exception:
        return None


# =============================================================================
# 1. PARKER SOLAR PROBE (PSP) ADAPTER
# =============================================================================
class PSPAdapter(MissionAdapter):
    def __init__(self):
        super().__init__(
            name="Parker Solar Probe",
            code="PSP",
            output_folder="PSP",
            chunk_hours=6,
            ref_vector=[0.0, -1.0, 0.0],
            missing_e_axis=2,  # Reconstruct Ez = -(Ex*Bx + Ey*By) / Bz
            antenna_length=3.5,
            cdf_meta={
                "Project": "PSP>Parker Solar Probe",
                "Source_name": "PSP_FLD>Parker Solar Probe FIELDS",
                "Logical_source": "PSP_WaveAnalysis",
                "PI_name": "S. Bale (UCB FIELDS)",
                "PI_affiliation": "UC Berkeley",
                "Instrument_type": "Fluxgate Magnetometer, SCM, and Electric Field",
            },
        )
        drive_root = config.get_drive_path()
        self.cache_root = os.path.join(
            drive_root, "Research/Data/AutoplotCache/http/research.ssl.berkeley.edu/data/spp/data/sci"
        )
        self.remote_base = "https://research.ssl.berkeley.edu/data/spp/data/sci/"
        self.mag_root = os.path.join(self.cache_root, "fields/l2/mag_SC")
        self.ef_root = os.path.join(self.cache_root, "fields/l2/dfb_wf_dvdc")

    def fetch_or_find_files(self, start_dt, auth=None):
        y, m, d, hr = start_dt.strftime("%Y"), start_dt.strftime("%m"), start_dt.strftime("%d"), start_dt.strftime("%H")
        mag_dir = os.path.join(self.mag_root, y, m)
        ef_dir = os.path.join(self.ef_root, y, m)

        mag_file = _get_latest_file(os.path.join(mag_dir, f"psp_fld_l2_mag_SC_{y}{m}{d}{hr}_v*.cdf"))
        ef_file = _get_latest_file(os.path.join(ef_dir, f"psp_fld_l2_dfb_wf_dvdc_{y}{m}{d}{hr}_v*.cdf"))

        if not mag_file:
            mag_file = _download_http_file(
                f"{self.remote_base}fields/l2/mag_SC/{y}/{m}/",
                rf"psp_fld_l2_mag_SC_{y}{m}{d}{hr}_v\d+\.cdf",
                mag_dir,
                auth=auth,
            )
        if not ef_file:
            ef_file = _download_http_file(
                f"{self.remote_base}fields/l2/dfb_wf_dvdc/{y}/{m}/",
                rf"psp_fld_l2_dfb_wf_dvdc_{y}{m}{d}{hr}_v\d+\.cdf",
                ef_dir,
                auth=auth,
            )
        return mag_file, ef_file

    def load_mag(self, mag_file: str):
        with data_loader.smart_cdf(mag_file) as cdf_b:
            B_raw = cdf_b.varget("psp_fld_l2_mag_SC")
            t_B_unix = cdflib.cdfepoch.unixtime(cdf_b.varget("epoch_mag_SC"))
        return np.atleast_1d(t_B_unix), np.atleast_1d(B_raw)

    def load_efield(self, ef_file: str, antenna_length: float = 3.5):
        with data_loader.smart_cdf(ef_file) as cdf_e:
            E_raw = cdf_e.varget("psp_fld_l2_dfb_wf_dVdc_sc")
            t_E_unix = cdflib.cdfepoch.unixtime(cdf_e.varget("epoch"))
        E_raw = (E_raw * 1000.0) / antenna_length  # Convert V -> mV/m
        return np.atleast_1d(t_E_unix), np.atleast_1d(E_raw)


# =============================================================================
# 2. SOLAR ORBITER (SolO) ADAPTER
# =============================================================================
class SolOAdapter(MissionAdapter):
    def __init__(self):
        super().__init__(
            name="Solar Orbiter",
            code="SOLO",
            output_folder="SolO",
            chunk_hours=24,  # Daily L2/L3 files
            ref_vector=[0.0, -1.0, 0.0],
            missing_e_axis=0,  # RPW measures Y-Z plane; solve Ex if missing
            antenna_length=6.5,
            cdf_meta={
                "Project": "SOLO>Solar Orbiter",
                "Source_name": "SOLO_MAG_RPW>Solar Orbiter MAG and RPW",
                "Logical_source": "SOLO_WaveAnalysis",
                "PI_name": "T. Horbury (Imperial MAG), M. Maksimovic (LESIA RPW)",
                "PI_affiliation": "Imperial College London, LESIA Observatoire de Paris",
                "Instrument_type": "Fluxgate Magnetometer and Radio/Plasma Waves",
            },
        )
        drive_root = config.get_drive_path()
        # Standard Autoplot CDAWeb cache hierarchy
        self.cdaweb_cache = os.path.join(
            drive_root, "Research/Data/AutoplotCache/https/cdaweb.gsfc.nasa.gov/sp_phys/data/solar-orbiter"
        )
        self.cdaweb_base = "https://cdaweb.gsfc.nasa.gov/sp_phys/data/solar-orbiter/"
        self.mag_rel = "mag/science/l2/srf-normal"
        self.ef_rel = "rpw/science/l3/bia-efield"

    def fetch_or_find_files(self, start_dt, auth=None):
        y, m, d = start_dt.strftime("%Y"), start_dt.strftime("%m"), start_dt.strftime("%d")
        mag_dir = os.path.join(self.cdaweb_cache, self.mag_rel, y)
        ef_dir = os.path.join(self.cdaweb_cache, self.ef_rel, y)

        mag_file = _get_latest_file(os.path.join(mag_dir, f"solo_l2_mag-srf-normal_{y}{m}{d}_v*.cdf"))
        ef_file = _get_latest_file(os.path.join(ef_dir, f"solo_l3_rpw-bia-efield_{y}{m}{d}_v*.cdf"))

        if not mag_file:
            mag_file = _download_http_file(
                f"{self.cdaweb_base}{self.mag_rel}/{y}/",
                rf"solo_l2_mag-srf-normal_{y}{m}{d}_v\d+\.cdf",
                mag_dir,
            )
        if not ef_file:
            ef_file = _download_http_file(
                f"{self.cdaweb_base}{self.ef_rel}/{y}/",
                rf"solo_l3_rpw-bia-efield_{y}{m}{d}_v\d+\.cdf",
                ef_dir,
            )
        return mag_file, ef_file

    def fetch_plasma_moments(self, target_unix_time, start_dt, end_dt):
        """Fetches SWA-PAS (N, V_SRF) and RPW-BIA electron density fallback."""
        from scipy.interpolate import interp1d
        y, m, d = start_dt.strftime("%Y"), start_dt.strftime("%m"), start_dt.strftime("%d")

        pas_rel = "swa/science/l2/pas-grnd-mom"
        den_rel = "rpw/science/l3/bia-density"
        pas_dir = os.path.join(self.cdaweb_cache, pas_rel, y)
        den_dir = os.path.join(self.cdaweb_cache, den_rel, y)

        pas_file = _get_latest_file(os.path.join(pas_dir, f"solo_l2_swa-pas-grnd-mom_{y}{m}{d}_v*.cdf"))
        if not pas_file:
            pas_file = _download_http_file(
                f"{self.cdaweb_base}{pas_rel}/{y}/",
                rf"solo_l2_swa-pas-grnd-mom_{y}{m}{d}_v\d+\.cdf",
                pas_dir,
            )

        den_file = _get_latest_file(os.path.join(den_dir, f"solo_l3_rpw-bia-density_{y}{m}{d}_v*.cdf"))
        if not den_file:
            den_file = _download_http_file(
                f"{self.cdaweb_base}{den_rel}/{y}/",
                rf"solo_l3_rpw-bia-density_{y}{m}{d}_v\d+\.cdf",
                den_dir,
            )

        n_pts = len(target_unix_time)
        V_sw = np.full((n_pts, 3), np.nan)
        N_p = np.full(n_pts, np.nan)
        N_alpha = np.zeros(n_pts)
        density_flag = np.full(n_pts, 3, dtype=np.int8)

        if pas_file and os.path.exists(pas_file):
            with data_loader.smart_cdf(pas_file) as cdf_p:
                t_pas = cdflib.cdfepoch.unixtime(cdf_p.varget("Epoch"))
                n_raw = cdf_p.varget("N").astype(float)
                v_raw = cdf_p.varget("V_SRF").astype(float)
                n_raw[(n_raw < 0) | (n_raw > 1e5)] = np.nan
                v_raw[np.abs(v_raw) > 1e4] = np.nan

                if np.any(np.isfinite(n_raw)):
                    N_p = interp1d(t_pas, n_raw, bounds_error=False, fill_value=np.nan)(target_unix_time)
                if np.any(np.isfinite(v_raw)):
                    V_sw = interp1d(t_pas, v_raw, axis=0, bounds_error=False, fill_value=np.nan)(target_unix_time)

        pas_valid = np.isfinite(N_p)
        density_flag[pas_valid] = 1  # Proton density valid, no separate alpha moment

        # Fill PAS density gaps with RPW-BIA electron density
        if den_file and os.path.exists(den_file) and np.any(~pas_valid):
            with data_loader.smart_cdf(den_file) as cdf_d:
                t_den = cdflib.cdfepoch.unixtime(cdf_d.varget("Epoch"))
                ne_raw = cdf_d.varget("DENSITY").astype(float)
                ne_raw[(ne_raw <= 0) | (ne_raw > 1e5)] = np.nan
                if np.any(np.isfinite(ne_raw)):
                    ne_interp = interp1d(t_den, ne_raw, bounds_error=False, fill_value=np.nan)(target_unix_time)
                    fill_mask = ~pas_valid & np.isfinite(ne_interp)
                    N_p[fill_mask] = ne_interp[fill_mask]
                    density_flag[fill_mask] = 2

        return {"V_sw": V_sw, "N_p": N_p, "N_alpha": N_alpha, "Density_Flag": density_flag}

    def load_mag(self, mag_file: str):
        with data_loader.smart_cdf(mag_file) as cdf_b:
            B_raw = cdf_b.varget("B_SRF")
            t_B_unix = cdflib.cdfepoch.unixtime(cdf_b.varget("Epoch"))
        return np.atleast_1d(t_B_unix), np.atleast_1d(B_raw)

    def load_efield(self, ef_file: str, antenna_length: float = 1.0):
        # SOLO_L3_RPW-BIA-EFIELD EDC_SRF is already calibrated in mV/m
        with data_loader.smart_cdf(ef_file) as cdf_e:
            E_raw = cdf_e.varget("EDC_SRF")
            t_E_unix = cdflib.cdfepoch.unixtime(cdf_e.varget("Epoch"))
        return np.atleast_1d(t_E_unix), np.atleast_1d(E_raw)


# =============================================================================
# REGISTRY LOOKUP
# =============================================================================
MISSION_REGISTRY = {
    "psp": PSPAdapter,
    "solo": SolOAdapter,
}


def get_mission(mission_name: str) -> MissionAdapter:
    key = mission_name.strip().lower()
    if key not in MISSION_REGISTRY:
        raise ValueError(f"Unsupported mission '{mission_name}'. Available: {list(MISSION_REGISTRY.keys())}")
    return MISSION_REGISTRY[key]()