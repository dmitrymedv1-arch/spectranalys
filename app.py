import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, peak_widths, savgol_filter
from scipy.integrate import simpson
from io import StringIO, BytesIO
import re
from datetime import datetime
import base64
from scipy.stats import pearsonr
from scipy.optimize import curve_fit
from scipy.ndimage import gaussian_filter1d
import os
import base64
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from matplotlib.ticker import LinearLocator
import matplotlib.colors as mcolors
from matplotlib.collections import PolyCollection
from scipy.special import wofz
from scipy import sparse
from scipy.sparse.linalg import spsolve
import pybaselines
from lmfit import Parameters
from lmfit.models import VoigtModel, ConstantModel, LinearModel, PolynomialModel

st.set_page_config(
    page_title="SpectrAnalys",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

if 'peak_analysis_triggered' not in st.session_state:
    st.session_state.peak_analysis_triggered = False
if 'peak_analysis_results' not in st.session_state:
    st.session_state.peak_analysis_results = None
if 'peak_analysis_x_range' not in st.session_state:
    st.session_state.peak_analysis_x_range = (None, None)
if 'correlation_ready' not in st.session_state:
    st.session_state.correlation_ready = False
if 'last_uploaded_files' not in st.session_state:
    st.session_state.last_uploaded_files = None
if 'spectra_loaded' not in st.session_state:
    st.session_state.spectra_loaded = False
if 'cached_spectra_data' not in st.session_state:
    st.session_state.cached_spectra_data = None
if 'excluded_peaks' not in st.session_state:
    st.session_state.excluded_peaks = set()
if 'uploader_key' not in st.session_state:
    st.session_state.uploader_key = 0

if 'heatmap_params' not in st.session_state:
    st.session_state.heatmap_params = {}
if 'heatmap_param_type' not in st.session_state:
    st.session_state.heatmap_param_type = 'Temperature (°C)'
if 'heatmap_interpolation' not in st.session_state:
    st.session_state.heatmap_interpolation = 'gaussian'
if 'heatmap_colormap' not in st.session_state:
    st.session_state.heatmap_colormap = 'viridis'
if 'heatmap_applied' not in st.session_state:
    st.session_state.heatmap_applied = False
if 'heatmap_spectra_matrix' not in st.session_state:
    st.session_state.heatmap_spectra_matrix = None
if 'heatmap_spectra_norm_matrix' not in st.session_state:
    st.session_state.heatmap_spectra_norm_matrix = None
if 'heatmap_x_grid' not in st.session_state:
    st.session_state.heatmap_x_grid = None
if 'heatmap_y_values' not in st.session_state:
    st.session_state.heatmap_y_values = None
if 'heatmap_ordered_names' not in st.session_state:
    st.session_state.heatmap_ordered_names = []
if 'heatmap_y_label' not in st.session_state:
    st.session_state.heatmap_y_label = 'Temperature (°C)'
if 'heatmap_x_ranges' not in st.session_state:
    st.session_state.heatmap_x_ranges = None

if 'spectral_markers' not in st.session_state:
    st.session_state.spectral_markers = []
if 'spectral_markers_selected_plot' not in st.session_state:
    st.session_state.spectral_markers_selected_plot = 0
if 'spectral_markers_preview_position' not in st.session_state:
    st.session_state.spectral_markers_preview_position = None
if 'spectral_markers_preview_width' not in st.session_state:
    st.session_state.spectral_markers_preview_width = 0
if 'spectral_markers_show_values' not in st.session_state:
    st.session_state.spectral_markers_show_values = True
if 'spectral_markers_line_color' not in st.session_state:
    st.session_state.spectral_markers_line_color = '#000000'
if 'spectral_markers_region_color' not in st.session_state:
    st.session_state.spectral_markers_region_color = '#ff0000'
if 'spectral_markers_temp_name' not in st.session_state:
    st.session_state.spectral_markers_temp_name = ""
if 'spectral_markers_temp_color' not in st.session_state:
    st.session_state.spectral_markers_temp_color = '#000000'
if 'spectral_markers_show_preview' not in st.session_state:
    st.session_state.spectral_markers_show_preview = True
if 'spectral_markers_update_needed' not in st.session_state:
    st.session_state.spectral_markers_update_needed = False
if 'pending_marker_index' not in st.session_state:
    st.session_state.pending_marker_index = None

if 'enable_3d_graphs' not in st.session_state:
    st.session_state.enable_3d_graphs = False
if 'graph3d_x_label' not in st.session_state:
    st.session_state.graph3d_x_label = 'Raman shift (cm⁻¹)'
if 'graph3d_y_label' not in st.session_state:
    st.session_state.graph3d_y_label = 'Parameter'
if 'graph3d_z_label' not in st.session_state:
    st.session_state.graph3d_z_label = 'Intensity (a.u.)'
if 'graph3d_azimuth' not in st.session_state:
    st.session_state.graph3d_azimuth = -60
if 'graph3d_elevation' not in st.session_state:
    st.session_state.graph3d_elevation = 30
if 'graph3d_params' not in st.session_state:
    st.session_state.graph3d_params = {}
if 'graph3d_created' not in st.session_state:
    st.session_state.graph3d_created = False

if 'gradient_palette' not in st.session_state:
    st.session_state.gradient_palette = 'RdYlBu'
if 'gradient_applied' not in st.session_state:
    st.session_state.gradient_applied = False
if 'gradient_colors_cache' not in st.session_state:
    st.session_state.gradient_colors_cache = {}
if 'gradient_version' not in st.session_state:
    st.session_state.gradient_version = 0

if 'active_tab' not in st.session_state:
    st.session_state.active_tab = "Combined Spectra Visualization"

if 'peak_enabled' not in st.session_state:
    st.session_state.peak_enabled = False
if 'correlation_enabled' not in st.session_state:
    st.session_state.correlation_enabled = False

if 'preprocessing_params' not in st.session_state:
    st.session_state.preprocessing_params = {
        'despike_enabled': False,
        'despike_kernel_size': 3,
        'despike_threshold': 8.0,
        'denoise_enabled': False,
        'denoise_method': 'SavGol',
        'denoise_window_length': 9,
        'denoise_polyorder': 3,
        'denoise_sigma': 1.0,
        'denoise_lam': 1e3,
        'denoise_kernel_type': 'hanning',
        'denoise_kernel_size': 11,
        'baseline_enabled': False,
        'baseline_method': 'asPLS',
        'baseline_preset': 'Raman',
        'baseline_lam': 1e5,
        'baseline_p': 1e-2,
        'baseline_diff_order': 2,
        'baseline_poly_order': 3,
        'baseline_max_iter': 50,
        'baseline_tol': 1e-3,
        'show_baseline': False,
    }

if 'voigt_fit_draft' not in st.session_state:
    st.session_state.voigt_fit_draft = {
        'spectrum_name': None,
        'mode': 'Raw (after preprocessing)',
        'profile_type': 'Voigt',
        'threshold': 0.25,
        'min_height': 2.0,
        'min_dist': 2,
        'prominence': None,
        'center_vary': 5.0,
        'max_iterations': 5,
        'reduce_data_points_factor': None,
        'fit_method': 'leastsq',
        'use_global_x_ranges': False,
        'fit_range_left': None,
        'fit_range_right': None,
        'add_baseline_component': False,
        'baseline_component_type': 'Constant',
        'baseline_poly_order': 1,
        'verbose': True,
    }
if 'voigt_fit_result' not in st.session_state:
    st.session_state.voigt_fit_result = None
if 'voigt_fit_result_for' not in st.session_state:
    st.session_state.voigt_fit_result_for = None

def load_instruction_html():
    try:
        if os.path.exists('instruction.html'):
            with open('instruction.html', 'r', encoding='utf-8') as f:
                html_content = f.read()
            if os.path.exists('logo.png'):
                with open('logo.png', 'rb') as f:
                    logo_data = f.read()
                    logo_base64 = base64.b64encode(logo_data).decode('utf-8')
                html_content = html_content.replace('{logo_base64}', logo_base64)
            else:
                html_content = html_content.replace('{logo_base64}', '')
                html_content = html_content.replace('<div style="display: flex; justify-content: center; margin-bottom: 10px;">',
                                                   '<div style="display: flex; justify-content: center; margin-bottom: 10px; font-size: 48px;">🔬')
            return html_content
        else:
            return None
    except Exception as e:
        print(f"Error loading instruction: {e}")
        return None

st.markdown("""
<style>
    :root {
        --primary-color: #2c3e50;
        --secondary-color: #3498db;
        --accent-color: #e74c3c;
        --background-color: #f8f9fa;
        --card-background: #ffffff;
        --text-color: #2c3e50;
        --border-color: #e0e0e0;
    }
    .main .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 1400px; }
    .custom-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem; border-radius: 15px; margin-bottom: 2rem; color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .custom-header h1 { margin: 0; font-size: 2.5rem; font-weight: 700; }
    .custom-header p { margin: 0.5rem 0 0 0; opacity: 0.9; font-size: 1rem; }
    .scientific-card {
        background: var(--card-background); border-radius: 12px; padding: 1.5rem;
        margin-bottom: 1.5rem; box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border: 1px solid var(--border-color); transition: transform 0.2s, box-shadow 0.2s;
    }
    .scientific-card:hover { transform: translateY(-2px); box-shadow: 0 4px 12px rgba(0,0,0,0.12); }
    .card-title {
        font-size: 1.25rem; font-weight: 600; color: var(--primary-color);
        margin-bottom: 1rem; padding-bottom: 0.5rem;
        border-bottom: 2px solid var(--secondary-color); display: inline-block;
    }
    .css-1d391kg { background-color: var(--background-color); }
    .sidebar .sidebar-content { background-color: var(--background-color); }
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white; border: none; border-radius: 8px; padding: 0.5rem 1rem;
        font-weight: 500; transition: all 0.3s;
    }
    .stButton > button:hover { transform: translateY(-1px); box-shadow: 0 4px 8px rgba(0,0,0,0.2); }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px; padding: 1rem; color: white; text-align: center;
    }
    .metric-value { font-size: 2rem; font-weight: 700; }
    .metric-label { font-size: 0.875rem; opacity: 0.9; }
    .stTabs [data-baseweb="tab-list"] { gap: 2rem; background-color: transparent; }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent; border-radius: 8px; padding: 0.5rem 1rem;
        font-weight: 500; transition: all 0.3s;
    }
    .stTabs [data-baseweb="tab"]:hover { background-color: rgba(102, 126, 234, 0.1); }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important;
    }
    .streamlit-expanderHeader { background-color: var(--background-color); border-radius: 8px; font-weight: 500; }
    .dataframe { border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
    .stAlert { border-radius: 8px; border-left: 4px solid; }
    .footer {
        text-align: center; padding: 2rem; margin-top: 2rem;
        border-top: 1px solid var(--border-color); color: #666; font-size: 0.875rem;
    }
    .separator {
        text-align: center; margin: 20px 0; font-size: 20px;
        font-weight: bold; color: #667eea;
    }
    div[data-testid="stPills"] button {
        background: linear-gradient(135deg, #e8f0fe 0%, #d4e4fc 100%);
        color: #2c3e50 !important;
        border: 2px solid #667eea !important;
        border-radius: 10px !important;
        padding: 0.6rem 1.2rem !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        margin: 0.2rem !important;
        transition: all 0.25s !important;
    }
    div[data-testid="stPills"] button:hover {
        background: linear-gradient(135deg, #d4e4fc 0%, #b8d4fa 100%) !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 10px rgba(102,126,234,0.25);
    }
    div[data-testid="stPills"] button[aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: 2px solid #764ba2 !important;
        box-shadow: 0 4px 12px rgba(102,126,234,0.4);
    }
</style>
""", unsafe_allow_html=True)

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 10, 'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'axes.labelsize': 11, 'axes.labelweight': 'bold',
    'axes.titlesize': 12, 'axes.titleweight': 'bold',
    'axes.facecolor': '#f8f9fa', 'axes.edgecolor': '#2c3e50', 'axes.linewidth': 1.2,
    'xtick.color': '#2c3e50', 'ytick.color': '#2c3e50',
    'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.major.size': 6, 'xtick.minor.size': 3,
    'ytick.major.size': 6, 'ytick.minor.size': 3,
    'xtick.major.width': 1, 'ytick.major.width': 1,
    'legend.fontsize': 10, 'legend.frameon': True, 'legend.framealpha': 0.95,
    'legend.edgecolor': '#2c3e50', 'legend.fancybox': False,
    'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05, 'figure.facecolor': 'white',
    'lines.linewidth': 0.6, 'lines.markersize': 5, 'errorbar.capsize': 3,
})

@st.cache_data
def load_spectrum(uploaded_file):
    try:
        content = uploaded_file.getvalue().decode('utf-8')
        data = pd.read_csv(StringIO(content), sep='\s+', header=None, names=['x', 'y'])
        data = data.dropna()
        data = data.replace([np.inf, -np.inf], np.nan).dropna()
        data = data.sort_values('x').reset_index(drop=True)
        return data
    except Exception as e:
        st.error(f"Error loading file {uploaded_file.name}: {e}")
        return None

@st.cache_data
def normalize_spectrum(x, y, norm_method, norm_range=None, x_ranges_for_rest=None):
    if len(y) == 0:
        return y
    y = np.array(y)
    mask = np.isfinite(y)
    if not np.any(mask):
        return y
    y_clean = y[mask]

    if norm_method == "Maximum intensity":
        max_val = y_clean.max()
        if max_val != 0 and np.isfinite(max_val):
            result = y / max_val
            result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
            return result
        return y

    elif norm_method == "Peak intensity (range)":
        if norm_range is not None:
            mask_range = (x >= norm_range[0]) & (x <= norm_range[1])
            if np.any(mask_range):
                y_in_range = y[mask_range]
                y_in_range_clean = y_in_range[np.isfinite(y_in_range)]
                if len(y_in_range_clean) > 0:
                    max_in_range = y_in_range_clean.max()
                    if max_in_range != 0 and np.isfinite(max_in_range):
                        result = y / max_in_range
                        result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
                        return result
        max_val = y_clean.max()
        if max_val != 0 and np.isfinite(max_val):
            result = y / max_val
            result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
            return result
        return y

    elif norm_method == "Maximum rest intensity":
        if x_ranges_for_rest is not None and len(x_ranges_for_rest) > 0:
            y_in_ranges = []
            for start, end in x_ranges_for_rest:
                mask_range = (x >= start) & (x <= end)
                if np.any(mask_range):
                    y_in_range = y[mask_range]
                    y_in_range_clean = y_in_range[np.isfinite(y_in_range)]
                    if len(y_in_range_clean) > 0:
                        y_in_ranges.extend(y_in_range_clean)
            if len(y_in_ranges) > 0:
                max_in_ranges = np.max(y_in_ranges)
                if max_in_ranges != 0 and np.isfinite(max_in_ranges):
                    result = y / max_in_ranges
                    result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
                    return result
            max_val = y_clean.max()
            if max_val != 0 and np.isfinite(max_val):
                result = y / max_val
                result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
                return result
            return y
        else:
            max_val = y_clean.max()
            if max_val != 0 and np.isfinite(max_val):
                result = y / max_val
                result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
                return result
            return y

    return y

@st.cache_data
def align_x_ranges(spectra_dict):
    if not spectra_dict:
        return spectra_dict
    valid_specs = {}
    for name, spec in spectra_dict.items():
        if len(spec['data']['x']) > 0 and len(spec['data']['y']) > 0:
            valid_specs[name] = spec
    if not valid_specs:
        return spectra_dict
    min_x = max([spec['data']['x'].min() for spec in valid_specs.values()])
    max_x = min([spec['data']['x'].max() for spec in valid_specs.values()])
    if min_x >= max_x:
        return spectra_dict
    common_x = np.linspace(min_x, max_x, 1000)
    aligned_spectra = {}
    for name, spec in spectra_dict.items():
        x_orig = spec['data']['x'].values
        y_orig = spec['data']['y'].values
        y_interp = np.interp(common_x, x_orig, y_orig)
        aligned_spectra[name] = {
            'data': pd.DataFrame({'x': common_x, 'y': y_interp}),
            'original_data': spec['data'],
            'color': spec['color']
        }
    return aligned_spectra

def parse_x_ranges(range_str):
    if not range_str or range_str == "":
        return None
    ranges = []
    parts = range_str.split(',')
    for part in parts:
        part = part.strip()
        if '-' in part:
            try:
                start, end = part.split('-')
                ranges.append((float(start), float(end)))
            except:
                continue
    return ranges if ranges else None

def crop_to_ranges_multi(x, y, ranges):
    if ranges is None:
        return [(x, y)]
    segments = []
    for start, end in ranges:
        mask = (x >= start) & (x <= end)
        if np.any(mask):
            segments.append((x[mask], y[mask]))
    return segments

def gradient_fill(ax, x, y, color, offset=0):
    verts = []
    for i in range(len(x)):
        verts.append((x[i], y[i] + offset))
    for i in range(len(x)-1, -1, -1):
        verts.append((x[i], offset))
    poly = plt.Polygon(verts, closed=True, facecolor=color, alpha=0.3, edgecolor='none')
    ax.add_patch(poly)
    n_layers = 20
    for i in range(n_layers):
        alpha_i = 0.3 + (i / n_layers) * 0.6
        y_level = offset + (y + offset - offset) * (i / n_layers)
        for j in range(len(x)-1):
            ax.fill_between(x[j:j+2], offset, y_level[j:j+2],
                           color=color, alpha=0.03, linewidth=0)

# ============================ PREPROCESSING ============================

def _whitaker_hayes_modified_z_score(spectrum):
    mad_term = np.median([np.abs(spectrum - np.median(spectrum))])
    if mad_term == 0:
        return np.zeros_like(spectrum)
    return np.array(0.6745 * (spectrum - np.median(spectrum)) / mad_term)


def _whitaker_hayes_spectrum(intensity_values_array, kernel_size, threshold):
    import copy
    spectrum_array = copy.deepcopy(intensity_values_array)
    if len(spectrum_array) < 2:
        return spectrum_array
    spikes = np.abs(_whitaker_hayes_modified_z_score(np.diff(spectrum_array))) > threshold
    if len(spikes) == 0 or not np.any(spikes):
        return spectrum_array
    spikes = np.concatenate([spikes, [False]])
    guard = 0
    while any(spikes) and guard < 1000:
        guard += 1
        changes = False
        for i in range(len(spikes)):
            if spikes[i]:
                neighbours = np.arange(max(0, i - kernel_size),
                                       min(len(spectrum_array) - 1, i + 1 + kernel_size))
                valid = neighbours[spikes[neighbours] == 0]
                if len(valid) == 0:
                    continue
                fixed_value = np.mean(spectrum_array[valid])
                if np.isnan(fixed_value):
                    continue
                spectrum_array[i] = fixed_value
                spikes[i] = False
                changes = True
        if not changes:
            break
    return spectrum_array


def despike_whitaker_hayes(y, kernel_size=3, threshold=8.0):
    y = np.asarray(y, dtype=float)
    if len(y) < 3:
        return y
    return _whitaker_hayes_spectrum(y, int(kernel_size), float(threshold))

def denoise_wavelet(y, wavelet='db4', level=None, threshold_mode='soft'):
    """Wavelet Shrinkage Denoising (WSD) с адаптивным порогом VisuShrink (MAD)."""
    y = np.asarray(y, dtype=float)
    try:
        import pywt
    except ImportError:
        # Fallback на SavGol, если PyWavelets не установлен
        return savgol_filter(y, window_length=min(9, len(y) if len(y) % 2 == 1 else len(y) - 1), polyorder=3)
    if level is None:
        max_lvl = pywt.dwt_max_level(len(y), pywt.Wavelet(wavelet).dec_len)
        level = max(1, min(4, max_lvl))
    coeffs = pywt.wavedec(y, wavelet, level=level)
    detail_finest = coeffs[-1]
    sigma = np.median(np.abs(detail_finest)) / 0.6745 if len(detail_finest) > 0 else 0.0
    uthresh = sigma * np.sqrt(2.0 * np.log(max(len(y), 2)))
    new_coeffs = [coeffs[0]]
    for c in coeffs[1:]:
        new_coeffs.append(pywt.threshold(c, value=uthresh, mode=threshold_mode))
    rec = pywt.waverec(new_coeffs, wavelet)
    return rec[:len(y)]


def denoise_kalman(y, process_var=1e-4, measurement_var=1e-2):
    """Одномерный адаптивный фильтр Калмана для сглаживания спектров."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 2:
        return y
    x_hat = np.zeros(n)
    p = np.zeros(n)
    x_hat[0] = y[0]
    p[0] = 1.0
    q = float(process_var)
    r = float(measurement_var)
    for k in range(1, n):
        # Predict
        x_pred = x_hat[k - 1]
        p_pred = p[k - 1] + q
        # Update
        k_gain = p_pred / (p_pred + r)
        x_hat[k] = x_pred + k_gain * (y[k] - x_pred)
        p[k] = (1.0 - k_gain) * p_pred
    return x_hat


def auto_estimate_airpls_params(y):
    """
    Быстрая оценка оптимальных параметров (lambda, max_iter, diff_order, tol) для airPLS/arPLS
    на основе статистики шума, динамического диапазона и кривизны фона.
    """
    y = np.asarray(y, dtype=float)
    if len(y) < 10:
        return {'lam': 1e5, 'max_iter': 50, 'diff_order': 2, 'tol': 1e-3}
    y_norm = (y - np.min(y)) / (np.max(y) - np.min(y) + 1e-12)
    diff1 = np.diff(y_norm)
    noise_sigma = np.median(np.abs(diff1 - np.median(diff1))) / 0.6745
    diff2 = np.diff(y_norm, n=2)
    curvature = np.percentile(np.abs(diff2), 50)
    # Адаптивный выбор lambda (чем выше шум и мягче фон, тем больше lambda)
    log_lam = 4.5 + np.clip(noise_sigma * 25.0, 0.0, 2.5) - np.clip(curvature * 15.0, 0.0, 1.0)
    lam = float(10 ** np.clip(log_lam, 3.5, 7.5))
    return {'lam': lam, 'max_iter': 50, 'diff_order': 2, 'tol': 1e-3}


def denoise_spectrum(y, params):
    from scipy.signal import savgol_filter
    from scipy.ndimage import gaussian_filter
    y = np.asarray(y, dtype=float)
    method = params.get('denoise_method', 'SavGol')
    try:
        if method == 'SavGol':
            wl = int(params.get('denoise_window_length', 9))
            po = int(params.get('denoise_polyorder', 3))
            if wl % 2 == 0:
                wl += 1
            if wl <= po:
                wl = po + 1 if (po + 1) % 2 == 1 else po + 2
            if wl >= len(y):
                wl = len(y) - 1 if len(y) % 2 == 0 else len(y)
                if wl % 2 == 0:
                    wl -= 1
            if wl < 3:
                return y
            return savgol_filter(y, window_length=wl, polyorder=min(po, wl - 1))
        elif method == 'Gaussian':
            return gaussian_filter(y, sigma=float(params.get('denoise_sigma', 1.0)))
        elif method == 'Whittaker':
            lam = float(params.get('denoise_lam', 1e3))
            d = 2
            I = np.eye(len(y))
            D = np.diff(I, d).T
            return (y @ np.linalg.inv(I + lam * D.T @ D).T)
        elif method == 'Kernel':
            ktype = params.get('denoise_kernel_type', 'hanning')
            ksize = int(params.get('denoise_kernel_size', 11))
            if ksize % 2 == 0:
                ksize += 1
            if ksize >= len(y):
                return y
            padded = np.r_[y[ksize - 1:0:-1], y, y[-2:-ksize - 1:-1]]
            if ktype == 'flat':
                window = np.ones(ksize, 'd')
            else:
                window = getattr(np, ktype)(ksize)
            smoothed = np.convolve(window / window.sum(), padded, mode='valid')
            return smoothed[int(ksize / 2):-int(ksize / 2)]
        elif method == 'Wavelet (WSD)':
            return denoise_wavelet(
                y,
                wavelet=params.get('denoise_wavelet', 'db4'),
                threshold_mode=params.get('denoise_wavelet_mode', 'soft')
            )
        elif method == 'Kalman':
            return denoise_kalman(
                y,
                process_var=float(params.get('denoise_kalman_q', 1e-4)),
                measurement_var=float(params.get('denoise_kalman_r', 1e-2))
            )
        else:
            return y
    except Exception:
        return y


_BASELINE_METHODS = {
    'AsLS': pybaselines.whittaker.asls,
    'IAsLS': pybaselines.whittaker.iasls,
    'airPLS': pybaselines.whittaker.airpls,
    'arPLS': pybaselines.whittaker.arpls,
    'drPLS': pybaselines.whittaker.drpls,
    'IarPLS': pybaselines.whittaker.iarpls,
    'asPLS': pybaselines.whittaker.aspls,
    'Poly': pybaselines.polynomial.poly,
    'ModPoly': pybaselines.polynomial.modpoly,
    'IModPoly': pybaselines.polynomial.imodpoly,
    'Goldindec': pybaselines.polynomial.goldindec,
    'IRSQR': pybaselines.spline.irsqr,
    'CornerCutting': pybaselines.spline.corner_cutting,
    'FABC': pybaselines.classification.fabc,
}


def _baseline_kwargs(method, params):
    d = int(params.get('baseline_diff_order', 2))
    lam = float(params.get('baseline_lam', 1e5))
    p = float(params.get('baseline_p', 1e-2))
    poly_order = int(params.get('baseline_poly_order', 3))
    max_iter = int(params.get('baseline_max_iter', 50))
    tol = float(params.get('baseline_tol', 1e-3))
    if method in ('AsLS', 'IAsLS', 'airPLS', 'arPLS', 'drPLS', 'IarPLS', 'asPLS'):
        kw = {'lam': lam, 'max_iter': max_iter, 'tol': tol}
        if method in ('AsLS', 'IAsLS'):
            kw['p'] = p
        if method in ('AsLS', 'IAsLS', 'airPLS', 'arPLS', 'drPLS', 'IarPLS', 'asPLS'):
            kw['diff_order'] = d
        return kw
    if method in ('Poly', 'ModPoly', 'IModPoly', 'Goldindec'):
        kw = {'poly_order': poly_order, 'max_iter': max_iter, 'tol': tol}
        return kw
    if method == 'IRSQR':
        return {'lam': lam, 'max_iter': max_iter, 'tol': 1e-6}
    if method == 'CornerCutting':
        return {'max_iter': max_iter}
    if method == 'FABC':
        return {'lam': lam, 'diff_order': d}
    return {}


def baseline_correct_spectrum(x, y, params):
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    method = params.get('baseline_method', 'asPLS')
    if method not in _BASELINE_METHODS:
        return y, np.zeros_like(y)
    try:
        func = _BASELINE_METHODS[method]
        kwargs = _baseline_kwargs(method, params)
        out = func(y, x_data=x, **kwargs)
        baseline = out[0] if isinstance(out, tuple) else out
        baseline = np.asarray(baseline, dtype=float)
        corrected = y - baseline
        return corrected, baseline
    except Exception:
        try:
            func = _BASELINE_METHODS[method]
            kwargs = _baseline_kwargs(method, params)
            out = func(y, **kwargs)
            baseline = out[0] if isinstance(out, tuple) else out
            baseline = np.asarray(baseline, dtype=float)
            return y - baseline, baseline
        except Exception:
            return y, np.zeros_like(y)


@st.cache_data
def preprocess_spectra_cached(x_bytes, y_bytes, params_items):
    x = np.frombuffer(x_bytes, dtype=np.float64)
    y = np.frombuffer(y_bytes, dtype=np.float64)
    params = dict(params_items)
    y_out = y.copy()
    baseline_removed = None
    if params.get('despike_enabled', False):
        y_out = despike_whitaker_hayes(y_out,
                                       kernel_size=params.get('despike_kernel_size', 3),
                                       threshold=params.get('despike_threshold', 8.0))
    if params.get('denoise_enabled', False):
        y_out = denoise_spectrum(y_out, params)
    if params.get('baseline_enabled', False):
        y_out, baseline_removed = baseline_correct_spectrum(x, y_out, params)
    return y_out, baseline_removed


def preprocess_spectra(spectra_dict, params):
    out = {}
    params_items = tuple(sorted((k, v) for k, v in params.items() if not isinstance(v, (list, dict))))
    for name, spec in spectra_dict.items():
        data = spec['data']
        x = data['x'].values.astype(np.float64)
        y = data['y'].values.astype(np.float64)
        mask = np.isfinite(x) & np.isfinite(y)
        if not np.all(mask):
            x = x[mask]
            y = y[mask]
        if len(x) == 0:
            out[name] = spec
            continue
        try:
            y_out, baseline_removed = preprocess_spectra_cached(x.tobytes(), y.tobytes(), params_items)
        except Exception:
            y_out = y.copy()
            baseline_removed = None
        new_spec = {
            'data': pd.DataFrame({'x': x, 'y': y_out}),
            'color': spec['color'],
        }
        if baseline_removed is not None:
            new_spec['baseline_removed'] = baseline_removed
        out[name] = new_spec
    return out

# ============================ VOIGT FITTING ============================

def voigt_amplitude_from_height(height, sigma, gamma):
    denom = np.real(wofz((1j * gamma) / (sigma * np.sqrt(2))))
    if denom == 0:
        return 0.0
    return height * sigma * np.sqrt(2 * np.pi) / denom


def voigt_height(amplitude, sigma, gamma):
    if sigma == 0:
        return 0.0
    return (amplitude / (sigma * np.sqrt(2 * np.pi))) * \
           np.real(wofz((1j * gamma) / (sigma * np.sqrt(2))))


def voigt_fwhm_components(sigma, gamma):
    fg = 2 * np.sqrt(2 * np.log(2)) * sigma
    fl = 2 * gamma
    return 0.5346 * fl + np.sqrt(0.2166 * fl**2 + fg**2)


def lorentz_fraction(sigma, gamma):
    fg = 2 * np.sqrt(2 * np.log(2)) * sigma
    fl = 2 * gamma
    if fg + fl == 0:
        return 0.0
    return fl / (fg + fl)


def _voigt_model_factory(profile_type, prefix):
    if profile_type == 'Voigt':
        return VoigtModel(prefix=prefix)
    from lmfit.models import PseudoVoigtModel, GaussianModel, LorentzianModel
    if profile_type == 'PseudoVoigt':
        return PseudoVoigtModel(prefix=prefix)
    if profile_type == 'Gaussian':
        return GaussianModel(prefix=prefix)
    if profile_type == 'Lorentzian':
        return LorentzianModel(prefix=prefix)
    return VoigtModel(prefix=prefix)


def _set_peak_params(pars, profile_type, prefix, pos, height, sigma_guess, gamma_guess,
                     min_sigma, min_gamma, max_amplitude, max_sigma, max_gamma,
                     min_height, center_vary):
    if profile_type == 'Voigt':
        amplitude_guess = voigt_amplitude_from_height(height, sigma_guess, gamma_guess)
        min_amplitude = voigt_amplitude_from_height(min_height, sigma_guess, gamma_guess)
        amplitude_guess = np.clip(amplitude_guess, min_amplitude, max_amplitude)
        pars[prefix + 'amplitude'].set(value=amplitude_guess, min=min_amplitude, max=max_amplitude, vary=True)
        pars[prefix + 'center'].set(value=pos, min=pos - center_vary, max=pos + center_vary, vary=True)
        pars[prefix + 'sigma'].set(value=sigma_guess, min=min_sigma, max=max_sigma, vary=True)
        pars[prefix + 'gamma'].set(value=gamma_guess, min=min_gamma, max=max_gamma, vary=True)
    else:
        fwhm_guess = 2 * np.sqrt(2 * np.log(2)) * sigma_guess if profile_type == 'Gaussian' else 2 * gamma_guess
        if profile_type == 'PseudoVoigt':
            fwhm_guess = 2 * np.sqrt(2 * np.log(2)) * sigma_guess
            amplitude_guess = height * fwhm_guess * 1.0
            pars[prefix + 'amplitude'].set(value=amplitude_guess, min=0, max=max_amplitude, vary=True)
            pars[prefix + 'center'].set(value=pos, min=pos - center_vary, max=pos + center_vary, vary=True)
            pars[prefix + 'sigma'].set(value=sigma_guess, min=min_sigma, max=max_sigma, vary=True)
            if prefix + 'fraction' in pars:
                pars[prefix + 'fraction'].set(value=0.5, min=0.0, max=1.0, vary=True)
        elif profile_type == 'Gaussian':
            pars[prefix + 'amplitude'].set(value=height * fwhm_guess * 0.5, min=0, max=max_amplitude, vary=True)
            pars[prefix + 'center'].set(value=pos, min=pos - center_vary, max=pos + center_vary, vary=True)
            pars[prefix + 'sigma'].set(value=sigma_guess, min=min_sigma, max=max_sigma, vary=True)
        elif profile_type == 'Lorentzian':
            pars[prefix + 'amplitude'].set(value=height * fwhm_guess * 0.5, min=0, max=max_amplitude, vary=True)
            pars[prefix + 'center'].set(value=pos, min=pos - center_vary, max=pos + center_vary, vary=True)
            pars[prefix + 'sigma'].set(value=gamma_guess, min=min_gamma, max=max_gamma, vary=True)


def create_residual_models_voigt(indices, xs, residuals, iteration, max_amplitude,
                                  max_sigma, max_gamma, center_vary, min_height,
                                  profile_type='Voigt'):
    model = None
    params = Parameters()
    min_sigma = 1e-6
    min_gamma = 1e-6
    try:
        widths, width_heights, left_ips, right_ips = peak_widths(residuals, indices, rel_height=0.5)
    except Exception:
        widths = np.ones(len(indices))
    dx = np.diff(xs).mean() if len(xs) > 1 else 1.0
    fwhms = np.abs(widths) * dx
    for idx, fwhm in zip(indices, fwhms):
        pos = xs[idx]
        height = residuals[idx]
        if height <= 0:
            continue
        if fwhm <= 0:
            fwhm = dx * 5
        sigma_guess = fwhm / (2 * np.sqrt(2 * np.log(2)))
        gamma_guess = fwhm / 2
        sigma_guess = np.clip(sigma_guess, min_sigma, max_sigma)
        gamma_guess = np.clip(gamma_guess, min_gamma, max_gamma)
        prefix = f'iter{iteration}_p{idx}_'
        voigt = _voigt_model_factory(profile_type, prefix)
        pars = voigt.make_params()
        _set_peak_params(pars, profile_type, prefix, pos, height, sigma_guess, gamma_guess,
                         min_sigma, min_gamma, max_amplitude, max_sigma, max_gamma,
                         min_height, center_vary)
        if model is None:
            model = voigt
        else:
            model += voigt
        params.update(pars)
    return model, params


def _add_baseline_component(model, params, xs, ys, baseline_type, poly_order):
    if baseline_type == 'Constant':
        bm = ConstantModel(prefix='base_')
        bp = bm.make_params(c=np.median(ys))
    elif baseline_type == 'Linear':
        bm = LinearModel(prefix='base_')
        bp = bm.make_params(slope=0.0, intercept=np.median(ys))
    elif baseline_type == 'Polynomial':
        bm = PolynomialModel(degree=int(poly_order), prefix='base_')
        bp = bm.make_params()
        for i in range(int(poly_order) + 1):
            key = f'base_c{i}'
            if key in bp:
                bp[key].set(value=0.0 if i > 0 else np.median(ys))
    else:
        return model, params
    if model is None:
        model = bm
    else:
        model = model + bm
    params.update(bp)
    return model, params


def fit_voigts_single(xs, ys, params_dict, progress_callback=None, verbose=False):
    threshold = float(params_dict.get('threshold', 0.25))
    min_dist = int(params_dict.get('min_dist', 2))
    min_height = float(params_dict.get('min_height', 2.0))
    prominence = params_dict.get('prominence', None)
    if prominence is not None and (prominence <= 0):
        prominence = None
    reduce_factor = params_dict.get('reduce_data_points_factor', None)
    max_iterations = int(params_dict.get('max_iterations', 5))
    center_vary = float(params_dict.get('center_vary', 5.0))
    fit_method = params_dict.get('fit_method', 'leastsq')
    profile_type = params_dict.get('profile_type', 'Voigt')
    add_baseline_component = bool(params_dict.get('add_baseline_component', False))
    baseline_component_type = params_dict.get('baseline_component_type', 'Constant')
    baseline_poly_order = int(params_dict.get('baseline_poly_order', 1))

    if reduce_factor is not None and int(reduce_factor) > 1:
        rf = int(reduce_factor)
        xs_fit = xs[::rf]
        ys_fit = ys[::rf]
    else:
        xs_fit = xs
        ys_fit = ys

    if len(xs_fit) < 5:
        return None, "Not enough data points for fitting."

    try:
        peak_indices, properties = find_peaks(
            ys_fit, height=threshold, distance=min_dist, prominence=prominence)
    except Exception as e:
        return None, f"Peak detection failed: {e}"

    num_peaks = len(peak_indices)
    if num_peaks == 0:
        return None, "No peaks detected with the given threshold."

    peak_positions = xs_fit[peak_indices]
    peak_heights = ys_fit[peak_indices]

    try:
        widths, width_heights, left_ips, right_ips = peak_widths(ys_fit, peak_indices, rel_height=0.5)
    except Exception:
        widths = np.ones(len(peak_indices)) * 5
    dx = np.diff(xs_fit).mean()
    fwhms = np.abs(widths) * dx
    sigmas = fwhms / (2 * np.sqrt(2 * np.log(2)))
    gammas = fwhms / 2

    min_sigma = 1e-6
    min_gamma = 1e-6
    max_amplitude = ys_fit.max() * np.pi * (xs_fit.max() - xs_fit.min()) / 2
    max_sigma = (xs_fit.max() - xs_fit.min()) / 10
    max_gamma = (xs_fit.max() - xs_fit.min()) / 10

    model = None
    params = Parameters()

    for i in range(num_peaks):
        prefix = f'p{i}_'
        voigt = _voigt_model_factory(profile_type, prefix)
        pars = voigt.make_params()
        sigma_guess = sigmas[i] if len(sigmas) > i else (xs_fit.max() - xs_fit.min()) / 50
        gamma_guess = gammas[i] if len(gammas) > i else (xs_fit.max() - xs_fit.min()) / 50
        sigma_guess = np.clip(sigma_guess, min_sigma, max_sigma)
        gamma_guess = np.clip(gamma_guess, min_gamma, max_gamma)
        _set_peak_params(pars, profile_type, prefix, peak_positions[i], peak_heights[i],
                         sigma_guess, gamma_guess, min_sigma, min_gamma,
                         max_amplitude, max_sigma, max_gamma, min_height, center_vary)
        if model is None:
            model = voigt
        else:
            model += voigt
        params.update(pars)

    if add_baseline_component:
        model, params = _add_baseline_component(model, params, xs_fit, ys_fit,
                                                baseline_component_type, baseline_poly_order)

    try:
        final_result = model.fit(ys_fit, params, x=xs_fit, method=fit_method)
    except Exception as e:
        return None, f"Initial fit failed: {e}"

    params = final_result.params.copy()

    def _remove_negligible_peaks(res, prms):
        negligible = []
        for param_name in res.params:
            if param_name.endswith('amplitude') and not param_name.startswith('base_'):
                prefix = param_name[:-len('amplitude')]
                if prefix.startswith('iter') or prefix.startswith('p'):
                    try:
                        amplitude = res.params[param_name].value
                        if prefix + 'sigma' in res.params:
                            sigma = res.params[prefix + 'sigma'].value
                        else:
                            sigma = 1e-6
                        if prefix + 'gamma' in res.params:
                            gamma = res.params[prefix + 'gamma'].value
                            h = voigt_height(amplitude, sigma, gamma)
                        else:
                            h = amplitude
                        if h < min_height * 1.1:
                            negligible.append(prefix)
                    except Exception:
                        continue
        if not negligible:
            return res, prms, None
        for pre in negligible:
            for par in list(prms.keys()):
                if par.startswith(pre):
                    try:
                        del prms[par]
                    except KeyError:
                        pass
        return res, prms, negligible

    final_result, params, _ = _remove_negligible_peaks(final_result, params)

    iteration = 0
    while iteration < max_iterations:
        residuals = ys_fit - final_result.best_fit
        try:
            residual_peak_indices, _ = find_peaks(
                residuals, height=threshold, distance=min_dist, prominence=prominence)
        except Exception:
            residual_peak_indices = np.array([])
        if len(residual_peak_indices) == 0:
            break

        new_model, new_params = create_residual_models_voigt(
            residual_peak_indices, xs_fit, residuals, iteration + 1,
            max_amplitude, max_sigma, max_gamma, center_vary, min_height,
            profile_type=profile_type)
        if new_model is None:
            break

        try:
            model = model + new_model
        except Exception:
            break
        params.update(new_params)
        params.update(final_result.params)

        try:
            final_result = model.fit(ys_fit, params, x=xs_fit, method=fit_method)
        except Exception as e:
            break
        params = final_result.params.copy()
        final_result, params, _ = _remove_negligible_peaks(final_result, params)
        if progress_callback is not None:
            progress_callback(iteration + 1, max_iterations)
        iteration += 1

    return final_result, None


def _extract_components_table(result, profile_type, xs_fit, ys_fit):
    comps = []
    if result is None:
        return pd.DataFrame()
    params = result.params
    prefixes = set()
    for name in params:
        for suffix in ['amplitude', 'center', 'sigma', 'gamma', 'fwhm', 'height', 'fraction']:
            if name.endswith(suffix) and not name.startswith('base_'):
                prefixes.add(name[:-len(suffix)])
    for prefix in sorted(prefixes):
        try:
            center = params[prefix + 'center'].value
            center_err = params[prefix + 'center'].stderr if params[prefix + 'center'].stderr else np.nan
            amplitude = params[prefix + 'amplitude'].value if prefix + 'amplitude' in params else np.nan
            amplitude_err = params[prefix + 'amplitude'].stderr if prefix + 'amplitude' in params and params[prefix + 'amplitude'].stderr else np.nan
            sigma = params[prefix + 'sigma'].value if prefix + 'sigma' in params else np.nan
            gamma = params[prefix + 'gamma'].value if prefix + 'gamma' in params else np.nan
            fwhm = np.nan
            height = np.nan
            lf = np.nan
            if prefix + 'fwhm' in params:
                fwhm = params[prefix + 'fwhm'].value
                fwhm_err = params[prefix + 'fwhm'].stderr if params[prefix + 'fwhm'].stderr else np.nan
            else:
                if profile_type == 'Voigt' and not (np.isnan(sigma) or np.isnan(gamma)):
                    fwhm = voigt_fwhm_components(sigma, gamma)
                    fwhm_err = np.nan
                elif not np.isnan(sigma):
                    fwhm = 2 * np.sqrt(2 * np.log(2)) * sigma
                    fwhm_err = np.nan
                else:
                    fwhm_err = np.nan
            if prefix + 'height' in params:
                height = params[prefix + 'height'].value
                height_err = params[prefix + 'height'].stderr if params[prefix + 'height'].stderr else np.nan
            else:
                if profile_type == 'Voigt' and not (np.isnan(amplitude) or np.isnan(sigma) or np.isnan(gamma)):
                    height = voigt_height(amplitude, sigma, gamma)
                    height_err = np.nan
                elif not np.isnan(amplitude) and not np.isnan(sigma):
                    height = amplitude / (sigma * np.sqrt(2 * np.pi))
                    height_err = np.nan
                else:
                    height_err = np.nan
            if profile_type == 'Voigt' and not (np.isnan(sigma) or np.isnan(gamma)):
                lf = lorentz_fraction(sigma, gamma)
            area = np.nan
            if not np.isnan(amplitude):
                area = amplitude
            comps.append({
                'Component': prefix.rstrip('_'),
                'Center': center,
                'Center_err': center_err,
                'Height': height,
                'Height_err': height_err,
                'FWHM': fwhm,
                'FWHM_err': fwhm_err,
                'Area': area,
                'Area_err': amplitude_err,
                'Sigma': sigma,
                'Gamma': gamma,
                'Lorentz_frac': lf,
            })
        except Exception:
            continue
    df = pd.DataFrame(comps)
    if not df.empty:
        df = df.sort_values('Center').reset_index(drop=True)
    return df


def plot_fit_results_streamlit(xs, ys, result, title, components_df, residuals=True):
    if residuals:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8),
                                       gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(12, 6))
        ax2 = None

    ax1.plot(xs, ys, lw=1, label='Data', color='black')
    ax1.plot(xs, result.best_fit, label='Fitted', color='red', lw=1.5, ls='--')
    comps = result.eval_components()
    for key in comps:
        if key.startswith('base_'):
            continue
        ax1.plot(xs, comps[key], ls='-', alpha=0.6, lw=1)
    if 'base_' in ''.join(comps.keys()):
        total_baseline = np.zeros_like(xs)
        for key in comps:
            if key.startswith('base_'):
                total_baseline += comps[key]
        ax1.plot(xs, total_baseline, ls=':', color='gray', lw=1.5, label='Baseline component')
    if not components_df.empty:
        for _, row in components_df.iterrows():
            ax1.axvline(row['Center'], color='green', linestyle=':', alpha=0.4, lw=0.8)
    ax1.set_ylabel("Intensity (a.u.)", fontsize=11, fontweight='bold')
    ax1.set_title(title, fontsize=12, fontweight='bold')
    ax1.legend(loc='best', fontsize=9)
    ax1.tick_params(direction='in', length=5, width=1)
    ax1.grid(True, alpha=0.3, linestyle='--')

    if residuals and ax2 is not None:
        res = ys - result.best_fit
        ax2.plot(xs, res, label='Residuals', color='blue', lw=1)
        ax2.axhline(0, color='black', linestyle='--', lw=0.8)
        ax2.set_xlabel("Raman shift (cm⁻¹)", fontsize=11, fontweight='bold')
        ax2.set_ylabel("Residuals", fontsize=11, fontweight='bold')
        ax2.tick_params(direction='in', length=5, width=1)
        ax2.grid(True, alpha=0.3, linestyle='--')
    else:
        ax1.set_xlabel("Raman shift (cm⁻¹)", fontsize=11, fontweight='bold')
    plt.tight_layout()
    return fig

# ============================ DERIVATIVE SPECTROSCOPY ============================

def compute_derivatives(x, y, window_length=11, polyorder=3):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 5:
        return np.zeros_like(y), np.zeros_like(y)

    wl = int(window_length)
    po = int(polyorder)
    if wl % 2 == 0:
        wl += 1
    if wl <= po:
        wl = po + 1 if (po + 1) % 2 == 1 else po + 2
    if wl >= len(y):
        wl = len(y) - 1 if len(y) % 2 == 0 else len(y)
        if wl % 2 == 0:
            wl -= 1
    po = min(po, wl - 1)
    if wl < 3 or po < 2:
        return np.zeros_like(y), np.zeros_like(y)

    dx = float(np.median(np.diff(x)))
    if dx == 0 or not np.isfinite(dx):
        dx = 1.0

    d1 = savgol_filter(y, window_length=wl, polyorder=po, deriv=1, delta=dx)
    d2 = savgol_filter(y, window_length=wl, polyorder=po, deriv=2, delta=dx)
    return d1, d2


def create_derivative_plot(x, y, d1, d2, name, color, x_label, y_label,
                           show_d1=True, show_d2=True, invert_d2=True,
                           mark_hidden_peaks=True, peak_prominence_pct=5.0,
                           cmap_name='coolwarm', marker_count=120,
                           fig_width=10, fig_height=8, line_width=1.5, show_grid=True):
    from matplotlib.gridspec import GridSpec
    from matplotlib.collections import LineCollection

    n_panels = 1 + int(show_d1) + int(show_d2)
    height_ratios = [1.35] + [1.0] * (n_panels - 1)

    fig = plt.figure(figsize=(fig_width, fig_height), facecolor='white')
    gs = GridSpec(
        n_panels, 2, figure=fig,
        width_ratios=[1.0, 0.028],
        height_ratios=height_ratios,
        hspace=0.14, wspace=0.03
    )

    axes = []
    caxes = []
    for i in range(n_panels):
        ax = fig.add_subplot(gs[i, 0], sharex=axes[0] if i > 0 else None)
        cax = fig.add_subplot(gs[i, 1])
        axes.append(ax)
        caxes.append(cax)

    # Скрываем пустую колонку colorbar для верхнего графика спектра
    caxes[0].axis('off')

    # Поиск скрытых пиков по максимумам -d2
    detected_positions = []
    detected_indices = []
    if mark_hidden_peaks and show_d2 and len(d2) > 5:
        neg_d2 = -d2
        max_neg = float(np.max(neg_d2))
        if max_neg > 0:
            prom = max_neg * (peak_prominence_pct / 100.0)
            p_idx, _ = find_peaks(neg_d2, prominence=prom, distance=5)
            detected_indices = p_idx
            detected_positions = x[p_idx]

    # Вспомогательная функция отрисовки производной в стиле тепловой шкалы
    def _plot_thermal_panel(ax, cax, x_arr, y_arr, ylabel_text, cbar_label, badge_text):
        max_abs = float(np.max(np.abs(y_arr))) if len(y_arr) > 0 else 1.0
        if max_abs == 0 or not np.isfinite(max_abs):
            max_abs = 1.0
        norm = plt.Normalize(vmin=-max_abs, vmax=max_abs)
        cmap = plt.get_cmap(cmap_name)

        # Нулевая ось + градиентная линия (LineCollection)
        ax.axhline(0, color='#2c3e50', linestyle='--', linewidth=1.0, alpha=0.85, zorder=2)
        points = np.array([x_arr, y_arr]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        seg_vals = 0.5 * (y_arr[:-1] + y_arr[1:])
        lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=max(line_width * 1.4, 2.0), zorder=4)
        lc.set_array(seg_vals)
        ax.add_collection(lc)

        # Аккуратная плашка со статистикой в верхнем левом углу
        ax.text(
            0.015, 0.90, badge_text, transform=ax.transAxes,
            fontsize=8.5, fontweight='bold', color='#1a252f',
            va='top', ha='left',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      edgecolor='#7f8c8d', linewidth=0.9, alpha=0.92),
            zorder=6
        )

        ax.set_ylabel(ylabel_text, fontsize=10, fontweight='bold')
        ax.set_ylim(-max_abs * 1.18, max_abs * 1.18)
        ax.tick_params(direction='in', length=5, width=1.0)
        ax.grid(show_grid, alpha=0.25, linestyle='--')
        for sp in ax.spines.values():
            sp.set_edgecolor('#1a252f')
            sp.set_linewidth(1.2)

        # Colorbar справа
        cbar = fig.colorbar(lc, cax=cax)
        cbar.set_label(cbar_label, fontsize=9, fontweight='bold')
        cbar.ax.tick_params(labelsize=8, direction='in', length=3)
        cbar.outline.set_edgecolor('#1a252f')
        cbar.outline.set_linewidth(1.0)

    # --- ПАНЕЛЬ 1: Исходный спектр ---
    ax0 = axes[0]
    ax0.plot(x, y, color=color, linewidth=line_width, label=name, zorder=3)
    y_min_val = float(np.min(y)) if len(y) > 0 else 0.0
    y_max_val = float(np.max(y)) if len(y) > 0 else 1.0
    ax0.fill_between(x, y_min_val, y, color=color, alpha=0.12, zorder=2)
    ax0.set_ylabel(y_label, fontsize=10, fontweight='bold')
    ax0.set_title(f"Derivative Analysis: {name}", fontsize=12, fontweight='bold', pad=8)
    ax0.legend(loc='upper right', fontsize=9, frameon=True, edgecolor='#1a252f', fancybox=False)
    ax0.set_ylim(y_min_val - (y_max_val - y_min_val) * 0.05,
                 y_max_val + (y_max_val - y_min_val) * 0.24)
    ax0.tick_params(direction='in', length=5, width=1.0)
    ax0.grid(show_grid, alpha=0.25, linestyle='--')
    for sp in ax0.spines.values():
        sp.set_edgecolor('#1a252f')
        sp.set_linewidth(1.2)

    # --- ПАНЕЛЬ 2: 1-я производная ---
    panel_idx = 0
    if show_d1:
        panel_idx += 1
        d1_max = float(np.max(np.abs(d1))) if len(d1) > 0 else 0.0
        _plot_thermal_panel(
            axes[panel_idx], caxes[panel_idx], x, d1,
            ylabel_text="dI/dx",
            cbar_label="dI/dx",
            badge_text=f"1st Derivative  |  Max |dI/dx| = {d1_max:.2e}"
        )

    # --- ПАНЕЛЬ 3: 2-я производная ---
    if show_d2:
        panel_idx += 1
        y_d2 = -d2 if invert_d2 else d2
        lbl_d2 = "-d²I/dx²" if invert_d2 else "d²I/dx²"
        d2_max = float(np.max(np.abs(y_d2))) if len(y_d2) > 0 else 0.0
        _plot_thermal_panel(
            axes[panel_idx], caxes[panel_idx], x, y_d2,
            ylabel_text=lbl_d2,
            cbar_label=lbl_d2,
            badge_text=f"2nd Derivative ({lbl_d2})  |  Max = {d2_max:.2e}"
        )

    # Вертикальные маркеры скрытых пиков + подписи с защитой от наложения
    if len(detected_positions) > 0:
        x_span = float(np.max(x) - np.min(x)) if len(x) > 1 else 1.0
        last_label_x = -np.inf
        stagger = False
        for pos, p_i in zip(detected_positions, detected_indices):
            for a in axes:
                a.axvline(pos, color='#2c3e50', linestyle=':', linewidth=0.9, alpha=0.45, zorder=1)
            ax0.scatter([pos], [y[p_i]], color='#c0392b', s=22, zorder=5, edgecolors='white', linewidths=0.5)

            # Чередуем высоту подписи, если пики расположены слишком близко
            if (pos - last_label_x) < x_span * 0.045:
                stagger = not stagger
            else:
                stagger = False
            last_label_x = pos

            y_lbl_pos = y_max_val + (y_max_val - y_min_val) * (0.16 if stagger else 0.05)
            ax0.text(
                pos, y_lbl_pos, f"{pos:.1f}",
                fontsize=7.5, color='#1a252f', fontweight='bold',
                ha='center', va='bottom', rotation=45
            )

    # Скрываем подписи оси X на верхних панелях
    for a in axes[:-1]:
        plt.setp(a.get_xticklabels(), visible=False)
    axes[-1].set_xlabel(x_label, fontsize=10, fontweight='bold')

    fig.subplots_adjust(left=0.10, right=0.90, top=0.93, bottom=0.08)
    return fig, detected_positions
                               
# ============================ PLOTS ============================

def create_individual_plot(spectra_dict, x_label, y_label, title,
                           offset_step, fill_area, normalized, use_offset,
                           x_ranges, subtract_min_intensity, fill_alpha,
                           show_grid, line_width, fig_width, fig_height,
                           legend_fontsize=8, legend_position="right", legend_offset=1.02,
                           show_baseline=False, inset_config=None):
    spectra_items = list(spectra_dict.items())
    handles = []
    labels = []

    # --- РЕЖИМ 1: НАСТОЯЩИЙ BROKEN AXIS (если задано 2 и более диапазонов X) ---
    if x_ranges is not None and len(x_ranges) > 1:
        sorted_ranges = sorted(x_ranges, key=lambda r: r[0])
        width_ratios = [max(end - start, 1e-6) for start, end in sorted_ranges]

        fig, axes = plt.subplots(
            1, len(sorted_ranges),
            sharey=True,
            figsize=(fig_width, fig_height),
            gridspec_kw={'width_ratios': width_ratios, 'wspace': 0.08}
        )

        for range_idx, (ax, (start, end)) in enumerate(zip(axes, sorted_ranges)):
            for idx, (name, spec) in enumerate(spectra_items):
                data = spec['data']
                x_full = data['x'].values
                y_full = data['y'].values
                color = spec['color']
                display_name = name.replace('.txt', '')

                mask = (x_full >= start) & (x_full <= end)
                if not np.any(mask):
                    continue

                x = x_full[mask]
                y = y_full[mask]

                if subtract_min_intensity and normalized and len(y) > 0:
                    y = y - y.min()

                offset = idx * offset_step if use_offset else 0
                y_plot = y + offset

                if fill_area and normalized:
                    ax.fill_between(x, offset, y_plot, alpha=fill_alpha, color=color)

                line_handle = ax.plot(
                    x, y_plot, color=color, linewidth=line_width,
                    label=display_name if range_idx == 0 else ""
                )

                if show_baseline and 'baseline_removed' in spec:
                    br = spec['baseline_removed']
                    if br is not None and len(br) == len(x_full):
                        ax.plot(x, br[mask] + offset, color=color, linewidth=0.8, linestyle=':', alpha=0.6)

                if range_idx == 0:
                    handles.append(line_handle[0])
                    labels.append(display_name)

            ax.set_xlim(start, end)
            total_span = sum(width_ratios)
            n_ticks = max(3, int(round(6 * (end - start) / total_span)) + 1)
            ticks = np.linspace(start, end, n_ticks)
            if range_idx > 0:
                ticks = ticks[1:]
            ax.set_xticks(ticks)
            ax.xaxis.set_major_formatter(plt.FormatStrFormatter('%g'))
            ax.tick_params(direction='in', length=5, width=1)
            ax.grid(show_grid, alpha=0.3, linestyle='--')

            # Скрываем внутренние границы и рисуем штрихи разрыва (//)
            d = 0.015  # размер диагонального штриха
            kwargs = dict(color='#2c3e50', clip_on=False, linewidth=1.2)
            if range_idx > 0:
                ax.spines['left'].set_visible(False)
                ax.tick_params(left=False, labelleft=False)
                ax.plot((-d, +d), (-d, +d), transform=ax.transAxes, **kwargs)
                ax.plot((-d, +d), (1 - d, 1 + d), transform=ax.transAxes, **kwargs)
            if range_idx < len(axes) - 1:
                ax.spines['right'].set_visible(False)
                ax.tick_params(right=False)
                ax.plot((1 - d, 1 + d), (-d, +d), transform=ax.transAxes, **kwargs)
                ax.plot((1 - d, 1 + d), (1 - d, 1 + d), transform=ax.transAxes, **kwargs)

        axes[0].set_ylabel(y_label, fontsize=10, fontweight='bold')
        fig.supxlabel(x_label, fontsize=10, fontweight='bold', y=0.01)

        # Легенда на правом крайнем подграфике
        ax_leg = axes[-1]
        if handles:
            if legend_position == "right":
                bbox_anchor = (legend_offset, 0.5)
                loc = 'center left'
            elif legend_position == "best":
                bbox_anchor = None
                loc = 'best'
            else:
                bbox_anchor = None
                loc = legend_position

            if use_offset and legend_position == "right":
                rev_h, rev_l = list(reversed(handles)), list(reversed(labels))
                legend = ax_leg.legend(rev_h, rev_l, loc=loc, bbox_to_anchor=bbox_anchor,
                                       fontsize=legend_fontsize, frameon=True, edgecolor='black',
                                       prop={'weight': 'bold'})
                for text, handle in zip(legend.get_texts(), rev_h):
                    text.set_color(handle.get_color())
            else:
                legend = ax_leg.legend(handles, labels, loc=loc, bbox_to_anchor=bbox_anchor,
                                       fontsize=legend_fontsize, frameon=True, edgecolor='black',
                                       prop={'weight': 'bold'})
                if legend_position == "right":
                    for text, handle in zip(legend.get_texts(), handles):
                        text.set_color(handle.get_color())

        plt.tight_layout()
        return fig

    # --- РЕЖИМ 2: ОБЫЧНАЯ ОСЬ (полный диапазон или 1 диапазон) + INSET / ZOOM-IN ---
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    single_range = x_ranges[0] if (x_ranges is not None and len(x_ranges) == 1) else None
    plotted_series = []  # сохраняем данные для возможной врезки Inset

    for idx, (name, spec) in enumerate(spectra_items):
        data = spec['data']
        x = data['x'].values
        y = data['y'].values
        color = spec['color']
        display_name = name.replace('.txt', '')

        if single_range is not None:
            mask_r = (x >= single_range[0]) & (x <= single_range[1])
            if not np.any(mask_r):
                continue
            x = x[mask_r]
            y = y[mask_r]

        if subtract_min_intensity and normalized and len(y) > 0:
            y = y - y.min()

        offset = idx * offset_step if use_offset else 0
        y_plot = y + offset
        plotted_series.append((x, y_plot, color, offset))

        if fill_area and normalized:
            mask = np.isfinite(x) & np.isfinite(y_plot) & np.isfinite(offset)
            if np.sum(mask) > 1:
                ax.fill_between(x[mask], offset, y_plot[mask], alpha=fill_alpha, color=color)

        line_handle = ax.plot(x, y_plot, color=color, linewidth=line_width, label=display_name)

        if show_baseline and 'baseline_removed' in spec:
            br = spec['baseline_removed']
            if br is not None and len(br) == len(data['x'].values):
                br_plot = br[mask_r] if single_range is not None else br
                ax.plot(x, br_plot + offset, color=color, linewidth=0.8, linestyle=':', alpha=0.6)

        handles.append(line_handle[0])
        labels.append(display_name)

    ax.set_xlabel(x_label, fontsize=10, fontweight='bold')
    ax.set_ylabel(y_label, fontsize=10, fontweight='bold')

    # --- ВРЕЗКА С УВЕЛИЧЕНИЕМ (INSET / ZOOM-IN) ---
    if inset_config and inset_config.get('enabled', False):
        ix_min = inset_config.get('x_min')
        ix_max = inset_config.get('x_max')
        bounds = inset_config.get('bounds', [0.55, 0.55, 0.40, 0.40])
        show_connectors = inset_config.get('show_connectors', True)

        if ix_min is not None and ix_max is not None and ix_min < ix_max:
            axins = ax.inset_axes(bounds)
            y_ins_all = []
            for x_s, y_s, col_s, off_s in plotted_series:
                m_ins = (x_s >= ix_min) & (x_s <= ix_max)
                if np.any(m_ins):
                    axins.plot(x_s[m_ins], y_s[m_ins], color=col_s, linewidth=max(0.8, line_width * 0.85))
                    if fill_area and normalized:
                        axins.fill_between(x_s[m_ins], off_s, y_s[m_ins], alpha=fill_alpha, color=col_s)
                    y_ins_all.extend(y_s[m_ins][np.isfinite(y_s[m_ins])])

            if y_ins_all:
                axins.set_xlim(ix_min, ix_max)
                ymin_i, ymax_i = float(np.min(y_ins_all)), float(np.max(y_ins_all))
                pad = (ymax_i - ymin_i) * 0.08 if ymax_i > ymin_i else 0.1
                axins.set_ylim(ymin_i - pad, ymax_i + pad)
                axins.tick_params(direction='in', labelsize=7, length=3, width=0.8)
                axins.grid(show_grid, alpha=0.25, linestyle='--')
                axins.set_facecolor('white')
                for spine in axins.spines.values():
                    spine.set_edgecolor('#2c3e50')
                    spine.set_linewidth(0.9)
                if show_connectors:
                    ax.indicate_inset_zoom(axins, edgecolor="#555555", linestyle="--", linewidth=0.8)

    if handles:
        if legend_position == "right":
            bbox_anchor = (legend_offset, 0.5)
            loc = 'center left'
        elif legend_position == "best":
            bbox_anchor = None
            loc = 'best'
        else:
            bbox_anchor = None
            loc = legend_position
        if use_offset and legend_position == "right":
            reversed_handles = list(reversed(handles))
            reversed_labels = list(reversed(labels))
            legend = ax.legend(reversed_handles, reversed_labels,
                               loc=loc, bbox_to_anchor=bbox_anchor,
                               fontsize=legend_fontsize, frameon=True, edgecolor='black',
                               prop={'weight': 'bold'})
            for text, handle in zip(legend.get_texts(), reversed_handles):
                text.set_color(handle.get_color())
        else:
            legend = ax.legend(handles, labels, loc=loc, bbox_to_anchor=bbox_anchor,
                               fontsize=legend_fontsize, frameon=True, edgecolor='black',
                               prop={'weight': 'bold'})
            if legend_position == "right":
                for text, handle in zip(legend.get_texts(), handles):
                    text.set_color(handle.get_color())
        if len(handles) > 10:
            legend._legend_box.align = "left"
            if len(handles) > 15:
                legend._ncol = 2

    ax.tick_params(direction='in', length=5, width=1)
    ax.grid(show_grid, alpha=0.3, linestyle='--')

    if legend_position == "right" and len(handles) > 0:
        estimated_legend_width = min(0.35, 0.15 + (len(handles) * legend_fontsize / 300))
        right_margin = min(0.95, legend_offset + estimated_legend_width)
        plt.tight_layout()
        plt.subplots_adjust(right=right_margin)
    else:
        plt.tight_layout()

    return fig


def create_combined_plot(spectra_dict, x_label, y_label, title,
                         raw_offset_step, norm_offset_step, fill_area,
                         norm_method, x_ranges=None, fill_alpha=0.3,
                         show_grid=True, line_width=1.5,
                         legend_fontsize=8, legend_position="right", legend_offset=1.02):
    normalized_spectra = {}
    for name, spec in spectra_dict.items():
        data = spec['data']
        y_norm = normalize_spectrum(
            data['x'].values, data['y'].values, norm_method, None, x_ranges
        )
        normalized_spectra[name] = {
            'data': pd.DataFrame({'x': data['x'], 'y': y_norm}),
            'color': spec['color']
        }
    fig, axes = plt.subplots(4, 1, figsize=(12, 18))
    viz_configs = [
        (axes[0], spectra_dict, 0, False, False, False, x_label, y_label),
        (axes[1], normalized_spectra, 0, False, True, False, x_label, f"Normalized {y_label}"),
        (axes[2], spectra_dict, raw_offset_step, False, False, True, x_label, y_label),
        (axes[3], normalized_spectra, norm_offset_step, fill_area, True, True, x_label, f"Normalized {y_label}")
    ]
    for ax, spectra, offset_step, fill, normalized, use_offset, xl, yl in viz_configs:
        handles = []
        labels = []
        spectra_items = list(spectra.items())
        if x_ranges is None or len(x_ranges) == 0:
            for idx, (name, spec) in enumerate(spectra_items):
                data = spec['data']
                x = data['x'].values
                y = data['y'].values
                color = spec['color']
                display_name = name.replace('.txt', '')
                if use_offset:
                    offset = idx * offset_step
                else:
                    offset = 0
                y_plot = y + offset
                if fill and normalized:
                    ax.fill_between(x, offset, y_plot, alpha=fill_alpha, color=color)
                    line_handle = ax.plot(x, y_plot, color=color, linewidth=line_width, label=display_name)
                else:
                    line_handle = ax.plot(x, y_plot, color=color, linewidth=line_width, label=display_name)
                handles.append(line_handle[0])
                labels.append(display_name)
            ax.set_xlabel(xl, fontsize=10, fontweight='bold')
            ax.set_ylabel(yl, fontsize=10, fontweight='bold')
        else:
            for range_idx, (start, end) in enumerate(x_ranges):
                for idx, (name, spec) in enumerate(spectra_items):
                    data = spec['data']
                    x_full = data['x'].values
                    y_full = data['y'].values
                    color = spec['color']
                    display_name = name.replace('.txt', '')
                    mask = (x_full >= start) & (x_full <= end)
                    if not np.any(mask):
                        continue
                    x = x_full[mask]
                    y = y_full[mask]
                    if use_offset:
                        offset = idx * offset_step
                    else:
                        offset = 0
                    y_plot = y + offset
                    if fill and normalized and use_offset:
                        if len(x) > 0 and len(y_plot) > 0:
                            mask = np.isfinite(x) & np.isfinite(y_plot) & np.isfinite(offset)
                            x_clean = x[mask]
                            y_clean = y_plot[mask]
                            if len(x_clean) > 1:
                                ax.fill_between(x_clean, offset, y_clean, alpha=fill_alpha, color=color)
                        line_handle = ax.plot(x, y_plot, color=color, linewidth=line_width, label=display_name if range_idx == 0 else "")
                    elif fill and normalized:
                        if len(x) > 0 and len(y_plot) > 0:
                            mask = np.isfinite(x) & np.isfinite(y_plot)
                            x_clean = x[mask]
                            y_clean = y_plot[mask]
                            if len(x_clean) > 1:
                                ax.fill_between(x_clean, 0, y_clean, alpha=fill_alpha, color=color)
                        line_handle = ax.plot(x, y_plot, color=color, linewidth=line_width, label=display_name if range_idx == 0 else "")
                    else:
                        line_handle = ax.plot(x, y_plot, color=color, linewidth=line_width, label=display_name if range_idx == 0 else "")
                    if range_idx == 0:
                        handles.append(line_handle[0])
                        labels.append(display_name)
                ax.axvline(start, color='gray', linestyle='--', alpha=0.3, linewidth=0.8)
                ax.axvline(end, color='gray', linestyle='--', alpha=0.3, linewidth=0.8)
            ax.set_xlabel(xl, fontsize=10, fontweight='bold')
            ax.set_ylabel(yl, fontsize=10, fontweight='bold')
        if handles:
            if legend_position == "right":
                bbox_anchor = (legend_offset, 0.5)
                loc = 'center left'
            elif legend_position == "best":
                bbox_anchor = None
                loc = 'best'
            else:
                bbox_anchor = None
                loc = legend_position
            if use_offset and legend_position == "right":
                reversed_handles = list(reversed(handles))
                reversed_labels = list(reversed(labels))
                legend = ax.legend(reversed_handles, reversed_labels, loc=loc,
                                  bbox_to_anchor=bbox_anchor, fontsize=legend_fontsize,
                                  frameon=True, edgecolor='black', prop={'weight': 'bold'})
                for text, handle in zip(legend.get_texts(), reversed_handles):
                    text.set_color(handle.get_color())
            else:
                legend = ax.legend(handles, labels, loc=loc, bbox_to_anchor=bbox_anchor,
                                  fontsize=legend_fontsize, frameon=True, edgecolor='black',
                                  prop={'weight': 'bold'})
                if legend_position == "right":
                    for text, handle in zip(legend.get_texts(), handles):
                        text.set_color(handle.get_color())
            if len(handles) > 10:
                legend._legend_box.align = "left"
                if len(handles) > 15:
                    legend._ncol = 2
        ax.tick_params(direction='in', length=5, width=1)
        if show_grid:
            ax.grid(True, alpha=0.3, linestyle='--')
        else:
            ax.grid(False)
    if legend_position == "right":
        right_margin = min(0.92, legend_offset + 0.05)
        plt.tight_layout()
        plt.subplots_adjust(top=0.95, hspace=0.4, right=right_margin)
    else:
        plt.tight_layout()
        plt.subplots_adjust(top=0.95, hspace=0.4)
    return fig


def calculate_fwhm(x, y, peak_idx):
    peak_y = y[peak_idx]
    half_max = peak_y / 2
    x_left = x[0]
    x_right = x[-1]
    left_idx = peak_idx
    while left_idx > 0 and y[left_idx] > half_max:
        left_idx -= 1
    if left_idx > 0 and y[left_idx] < half_max:
        x_left = np.interp(half_max, [y[left_idx], y[left_idx+1]], [x[left_idx], x[left_idx+1]])
    elif left_idx == 0:
        if y[0] < half_max:
            x_left = np.interp(half_max, [y[0], y[1]], [x[0], x[1]])
        else:
            x_left = x[0]
    right_idx = peak_idx
    while right_idx < len(y) - 1 and y[right_idx] > half_max:
        right_idx += 1
    if right_idx < len(y) - 1 and y[right_idx] < half_max:
        x_right = np.interp(half_max, [y[right_idx], y[right_idx-1]], [x[right_idx], x[right_idx-1]])
    elif right_idx == len(y) - 1:
        if y[-1] < half_max:
            x_right = np.interp(half_max, [y[-2], y[-1]], [x[-2], x[-1]])
        else:
            x_right = x[-1]
    fwhm = x_right - x_left
    return max(fwhm, 0)


@st.cache_data
def analyze_peaks_manual_range_cached(spectra_key, x_range, peak_width, spectra_data_pickle):
    spectra_dict = spectra_data_pickle
    results = []
    for name, spec in spectra_dict.items():
        data = spec['data']
        x_full = data['x'].values
        y_full = data['y'].values
        if x_range[0] is not None and x_range[1] is not None:
            mask = (x_full >= x_range[0]) & (x_full <= x_range[1])
            x = x_full[mask]
            y = y_full[mask]
        else:
            x = x_full
            y = y_full
        if len(x) == 0:
            continue
        peaks, properties = find_peaks(y, height=np.max(y)*0.05, prominence=np.max(y)*0.03, distance=5)
        for peak_idx in peaks:
            peak_x = x[peak_idx]
            peak_y = y[peak_idx]
            left_idx = max(0, peak_idx - peak_width)
            right_idx = min(len(x), peak_idx + peak_width)
            area = simpson(y[left_idx:right_idx+1], x[left_idx:right_idx+1])
            fwhm = calculate_fwhm(x, y, peak_idx)
            results.append({
                'Spectrum': name.replace('.txt', ''),
                'Peak position': peak_x,
                'Intensity': peak_y,
                'Area': area,
                'FWHM': fwhm,
                'Include': True
            })
    return pd.DataFrame(results) if results else pd.DataFrame()


def analyze_peaks_manual_range(spectra_dict, x_range, peak_width=20):
    results = []
    for name, spec in spectra_dict.items():
        data = spec['data']
        x_full = data['x'].values
        y_full = data['y'].values
        if x_range[0] is not None and x_range[1] is not None:
            mask = (x_full >= x_range[0]) & (x_full <= x_range[1])
            x = x_full[mask]
            y = y_full[mask]
        else:
            x = x_full
            y = y_full
        if len(x) == 0:
            continue
        peaks, properties = find_peaks(y, height=np.max(y)*0.05, prominence=np.max(y)*0.03, distance=5)
        for peak_idx in peaks:
            peak_x = x[peak_idx]
            peak_y = y[peak_idx]
            left_idx = max(0, peak_idx - peak_width)
            right_idx = min(len(x), peak_idx + peak_width)
            area = simpson(y[left_idx:right_idx+1], x[left_idx:right_idx+1])
            fwhm = calculate_fwhm(x, y, peak_idx)
            results.append({
                'Spectrum': name.replace('.txt', ''),
                'Peak position': peak_x,
                'Intensity': peak_y,
                'Area': area,
                'FWHM': fwhm,
                'Include': True
            })
    return pd.DataFrame(results) if results else pd.DataFrame()


def create_peak_visualization(spectra_dict, x_range, peaks_df):
    fig, ax = plt.subplots(figsize=(12, 6))
    included_peaks = peaks_df[peaks_df['Include'] == True]
    for name, spec in spectra_dict.items():
        data = spec['data']
        x = data['x'].values
        y = data['y'].values
        mask = np.isfinite(x) & np.isfinite(y)
        x = x[mask]
        y = y[mask]
        if len(x) == 0:
            continue
        color = spec['color']
        ax.plot(x, y, color=color, linewidth=1.5, label=name.replace('.txt', ''), alpha=0.7)
        spec_peaks = included_peaks[included_peaks['Spectrum'] == name.replace('.txt', '')]
        for _, peak in spec_peaks.iterrows():
            ax.axvline(peak['Peak position'], color=color, linestyle='--', alpha=0.5, linewidth=1)
            ax.text(peak['Peak position'], peak['Intensity']*0.8,
                   f"{peak['Peak position']:.1f}", fontsize=8, ha='center', fontweight='bold')
    if x_range[0] is not None:
        ax.axvline(x_range[0], color='red', linestyle='-', linewidth=2, alpha=0.7, label=f'Left boundary: {x_range[0]:.1f}')
    if x_range[1] is not None:
        ax.axvline(x_range[1], color='blue', linestyle='-', linewidth=2, alpha=0.7, label=f'Right boundary: {x_range[1]:.1f}')
    ax.set_xlabel("Raman shift (cm⁻¹)", fontsize=11, fontweight='bold')
    ax.set_ylabel("Intensity (a.u.)", fontsize=11, fontweight='bold')
    ax.set_title("Peak Analysis with Selected Range", fontsize=12, fontweight='bold')
    ax.legend(loc='best', fontsize=10, frameon=True, edgecolor='black', prop={'weight': 'bold'})
    ax.tick_params(direction='in', length=5, width=1)
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    return fig


def create_comparison_plot(spectrum_a_data, spectrum_b_data, name_a, name_b,
                           x_label, y_label, norm_method, norm_range,
                           offset_step, fill_area, fill_alpha, subtract_min_intensity,
                           show_grid, line_width, fig_width, fig_height,
                           legend_fontsize, legend_position, legend_offset,
                           colormap_name, smooth_difference, smooth_sigma,
                           symmetric_scale, difference_threshold):
    x_a = spectrum_a_data['data']['x'].values
    y_a_raw = spectrum_a_data['data']['y'].values
    x_b = spectrum_b_data['data']['x'].values
    y_b_raw = spectrum_b_data['data']['y'].values
    if not isinstance(x_a, np.ndarray):
        x_a = np.array(x_a)
    if not isinstance(x_b, np.ndarray):
        x_b = np.array(x_b)
    if not isinstance(y_a_raw, np.ndarray):
        y_a_raw = np.array(y_a_raw)
    if not isinstance(y_b_raw, np.ndarray):
        y_b_raw = np.array(y_b_raw)
    y_a_norm = normalize_spectrum(x_a, y_a_raw, norm_method, norm_range)
    y_b_norm = normalize_spectrum(x_b, y_b_raw, norm_method, norm_range)
    common_x_min = max(x_a.min(), x_b.min())
    common_x_max = min(x_a.max(), x_b.max())
    common_x = np.linspace(common_x_min, common_x_max, 2000)
    y_a_interp = np.interp(common_x, x_a, y_a_norm)
    y_b_interp = np.interp(common_x, x_b, y_b_norm)
    if subtract_min_intensity:
        y_a_interp = y_a_interp - y_a_interp.min()
        y_b_interp = y_b_interp - y_b_interp.min()
    y_diff = y_b_interp - y_a_interp
    if smooth_difference:
        y_diff_smoothed = gaussian_filter1d(y_diff, sigma=smooth_sigma)
    else:
        y_diff_smoothed = y_diff
    mean_diff = np.mean(y_diff_smoothed)
    max_abs_diff = np.max(np.abs(y_diff_smoothed))
    rms_diff = np.sqrt(np.mean(y_diff_smoothed**2))
    correlation = pearsonr(y_a_interp, y_b_interp)[0]

    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(fig_width, fig_height * 1.2),
                                             gridspec_kw={'height_ratios': [1, 0.6]})
    offset = 0
    y_a_plot = y_a_interp + offset
    y_b_plot = y_b_interp + offset
    if fill_area:
        ax_top.fill_between(common_x, offset, y_a_plot, alpha=fill_alpha,
                           color=spectrum_a_data['color'], label=f"{name_a} (Reference)")
        ax_top.fill_between(common_x, offset, y_b_plot, alpha=fill_alpha,
                           color=spectrum_b_data['color'], label=f"{name_b} (Sample)")
    ax_top.plot(common_x, y_a_plot, color=spectrum_a_data['color'],
               linewidth=line_width, label=f"{name_a} (Reference)")
    ax_top.plot(common_x, y_b_plot, color=spectrum_b_data['color'],
               linewidth=line_width, label=f"{name_b} (Sample)")
    ax_top.set_xlabel(x_label, fontsize=10, fontweight='bold')
    ax_top.set_ylabel("Norm. Intensity", fontsize=10, fontweight='bold')
    handles = ax_top.get_legend_handles_labels()[0]
    labels = ax_top.get_legend_handles_labels()[1]
    if legend_position == "right":
        bbox_anchor = (legend_offset, 0.5)
        loc = 'center left'
    elif legend_position == "best":
        bbox_anchor = None
        loc = 'best'
    else:
        bbox_anchor = None
        loc = legend_position
    ax_top.legend(handles, labels, loc=loc, bbox_to_anchor=bbox_anchor,
                 fontsize=legend_fontsize, frameon=True, edgecolor='black', prop={'weight': 'bold'})
    ax_top.tick_params(direction='in', length=5, width=1)
    if show_grid:
        ax_top.grid(True, alpha=0.3, linestyle='--')
    else:
        ax_top.grid(False)

    if symmetric_scale:
        y_limit = max_abs_diff * 1.1
        ax_bottom.set_ylim(-y_limit, y_limit)
    else:
        y_min = np.min(y_diff_smoothed)
        y_max = np.max(y_diff_smoothed)
        y_margin = (y_max - y_min) * 0.1
        ax_bottom.set_ylim(y_min - y_margin, y_max + y_margin)
    cmap = plt.get_cmap(colormap_name)
    if symmetric_scale:
        norm = plt.Normalize(vmin=-max_abs_diff, vmax=max_abs_diff)
    else:
        norm = plt.Normalize(vmin=np.min(y_diff_smoothed), vmax=np.max(y_diff_smoothed))
    ax_bottom.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5, zorder=1)

    verts = []
    colors_list = []
    for i in range(len(common_x) - 1):
        y1 = y_diff_smoothed[i]
        y2 = y_diff_smoothed[i+1]
        if y1 * y2 >= 0:
            verts.append([(common_x[i], 0), (common_x[i], y1),
                          (common_x[i+1], y2), (common_x[i+1], 0)])
            colors_list.append(cmap(norm((y1 + y2) / 2)))
        else:
            t = -y1 / (y2 - y1)
            x_zero = common_x[i] + t * (common_x[i+1] - common_x[i])
            verts.append([(common_x[i], 0), (common_x[i], y1), (x_zero, 0)])
            colors_list.append(cmap(norm(y1/2)))
            verts.append([(x_zero, 0), (common_x[i+1], y2), (common_x[i+1], 0)])
            colors_list.append(cmap(norm(y2/2)))
    if len(verts) > 0:
        pc = PolyCollection(verts, facecolors=colors_list, alpha=0.6,
                           edgecolors='none', zorder=2)
        ax_bottom.add_collection(pc)

    ax_bottom.plot(common_x, y_diff_smoothed, color='black', linewidth=1.2,
                  alpha=0.8, zorder=3, label='Difference profile')
    if difference_threshold > 0:
        above_threshold = np.abs(y_diff_smoothed) > difference_threshold
        if np.any(above_threshold):
            diff_indices = np.where(above_threshold)[0]
            regions = []
            start_idx = diff_indices[0]
            for i in range(1, len(diff_indices)):
                if diff_indices[i] > diff_indices[i-1] + 1:
                    regions.append((common_x[start_idx], common_x[diff_indices[i-1]]))
                    start_idx = diff_indices[i]
            regions.append((common_x[start_idx], common_x[diff_indices[-1]]))
            y_min, y_max = ax_bottom.get_ylim()
            for start, end in regions:
                ax_bottom.axvspan(start, end, alpha=0.2, color='yellow', zorder=0)
    ax_bottom.set_xlabel(x_label, fontsize=10, fontweight='bold')
    ax_bottom.set_ylabel('Intensity Diff.', fontsize=10, fontweight='bold')
    ax_bottom.tick_params(direction='in', length=5, width=1)
    if show_grid:
        ax_bottom.grid(True, alpha=0.3, linestyle='--')
    else:
        ax_bottom.grid(False)
    ax_bottom.axhline(y=0, color='gray', linestyle='-', linewidth=0.8, alpha=0.5)

    if symmetric_scale:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=-max_abs_diff, vmax=max_abs_diff))
    else:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=np.min(y_diff_smoothed), vmax=np.max(y_diff_smoothed)))
    sm.set_array([])
    pos = ax_bottom.get_position()
    colorbar_offset = legend_offset + 0.50
    cbar_ax = fig.add_axes([pos.x1 + (colorbar_offset - 1.0) * 0.1, pos.y0, 0.02, pos.height])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label('Amplitude', fontsize=9, fontweight='bold')

    if difference_threshold > 0 and np.any(above_threshold):
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='yellow', alpha=0.3, label=f'|Difference| > {difference_threshold:.3f}')]
        ax_bottom.legend(handles=legend_elements, loc='upper right', fontsize=8)

    plt.subplots_adjust(hspace=0.4)
    if legend_position == "right":
        right_margin = min(0.92, legend_offset + 0.05)
        plt.subplots_adjust(right=right_margin)
    else:
        plt.tight_layout()

    return fig, (mean_diff, max_abs_diff, rms_diff, correlation)


def create_heatmap(spectra_matrix, x_grid, y_values, x_label, y_label,
                   colorbar_label, colormap, interpolation, title,
                   fig_width=10, fig_height=8, log_scale=False, show_grid=True):
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    data_matrix = np.array(spectra_matrix)
    if log_scale:
        data_matrix = np.maximum(data_matrix, 1e-10)
        data_matrix = np.log(data_matrix)
        colorbar_label = f"log ({colorbar_label})"
    extent = [y_values[0], y_values[-1], x_grid[0], x_grid[-1]]
    data_matrix_transposed = data_matrix.T
    data_clean = data_matrix_transposed[np.isfinite(data_matrix_transposed)]
    if len(data_clean) > 0:
        vmin = np.nanmin(data_matrix_transposed)
        vmax = np.nanmax(data_matrix_transposed)
    else:
        vmin = 0
        vmax = 1
    im = ax.imshow(data_matrix_transposed,
                   extent=extent,
                   aspect='auto',
                   origin='lower',
                   cmap=colormap,
                   interpolation=interpolation,
                   interpolation_stage='data' if interpolation != 'none' else None,
                   vmin=vmin,
                   vmax=vmax)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(colorbar_label, fontsize=20, fontweight='bold')
    n_ticks = 6
    tick_positions = np.linspace(vmin, vmax, n_ticks)
    if log_scale:
        tick_labels = [f"{val:.2f}" for val in tick_positions]
    else:
        if abs(vmax - vmin) < 0.01:
            tick_labels = [f"{val:.4f}" for val in tick_positions]
        elif abs(vmax - vmin) < 1:
            tick_labels = [f"{val:.3f}" for val in tick_positions]
        elif abs(vmax - vmin) < 10:
            tick_labels = [f"{val:.2f}" for val in tick_positions]
        elif abs(vmax - vmin) < 1000:
            tick_labels = [f"{val:.1f}" for val in tick_positions]
        else:
            tick_labels = [f"{int(val)}" for val in tick_positions]
    cbar.set_ticks(tick_positions)
    cbar.set_ticklabels(tick_labels)
    cbar.ax.tick_params(labelsize=16)
    cbar.ax.spines['top'].set_visible(True)
    cbar.ax.spines['bottom'].set_visible(True)
    cbar.ax.spines['left'].set_visible(True)
    cbar.ax.spines['right'].set_visible(True)
    cbar.ax.spines['top'].set_color('black')
    cbar.ax.spines['bottom'].set_color('black')
    cbar.ax.spines['left'].set_color('black')
    cbar.ax.spines['right'].set_color('black')
    cbar.ax.spines['top'].set_linewidth(0.5)
    cbar.ax.spines['bottom'].set_linewidth(0.5)
    cbar.ax.spines['left'].set_linewidth(0.5)
    cbar.ax.spines['right'].set_linewidth(0.5)
    ax.set_xlabel(y_label, fontsize=20, fontweight='bold')
    ax.set_ylabel(x_label, fontsize=20, fontweight='bold')
    ax.tick_params(direction='in', length=5, width=1, labelsize=15)
    if show_grid:
        ax.grid(True, alpha=0.3, linestyle='--')
    else:
        ax.grid(False)
    plt.tight_layout()
    return fig


@st.cache_data
def prepare_heatmap_data_cached(spectra_names, spectra_hash, spectra_data_pickle, ordered_spectra, heatmap_params, norm_method, norm_range, x_ranges):
    spectra_dict = spectra_data_pickle
    all_x = []
    for name in ordered_spectra:
        if name in spectra_dict:
            x_vals = spectra_dict[name]['data']['x'].values
            if len(x_vals) > 0:
                all_x.extend(x_vals)
    if not all_x:
        return None, None, None, None
    if x_ranges is not None and len(x_ranges) > 0:
        range_starts = [start for start, end in x_ranges]
        range_ends = [end for start, end in x_ranges]
        x_min = min(range_starts)
        x_max = max(range_ends)
        has_data_in_ranges = True
        for name in ordered_spectra:
            if name in spectra_dict:
                x_vals = spectra_dict[name]['data']['x'].values
                in_range = False
                for start, end in x_ranges:
                    mask = (x_vals >= start) & (x_vals <= end)
                    if np.any(mask):
                        in_range = True
                        break
                if not in_range:
                    has_data_in_ranges = False
                    break
        if not has_data_in_ranges:
            x_min = max([spectra_dict[name]['data']['x'].min() for name in ordered_spectra if name in spectra_dict])
            x_max = min([spectra_dict[name]['data']['x'].max() for name in ordered_spectra if name in spectra_dict])
    else:
        x_min = max([spectra_dict[name]['data']['x'].min() for name in ordered_spectra if name in spectra_dict])
        x_max = min([spectra_dict[name]['data']['x'].max() for name in ordered_spectra if name in spectra_dict])
    if x_min >= x_max:
        return None, None, None, None
    common_x = np.linspace(x_min, x_max, 2000)
    spectra_matrix = []
    spectra_norm_matrix = []
    y_values = []
    for name in ordered_spectra:
        if name not in spectra_dict or name not in heatmap_params:
            continue
        data = spectra_dict[name]['data']
        x_orig = data['x'].values
        y_orig = data['y'].values
        if x_ranges is not None and len(x_ranges) > 0:
            mask_total = np.zeros_like(x_orig, dtype=bool)
            for start, end in x_ranges:
                mask_range = (x_orig >= start) & (x_orig <= end)
                mask_total = mask_total | mask_range
            if np.any(mask_total):
                x_cropped = x_orig[mask_total]
                y_cropped = y_orig[mask_total]
            else:
                x_cropped = x_orig
                y_cropped = y_orig
        else:
            x_cropped = x_orig
            y_cropped = y_orig
        if len(x_cropped) == 0:
            continue
        y_interp = np.interp(common_x, x_cropped, y_cropped)
        y_norm = normalize_spectrum(common_x, y_interp, norm_method, norm_range, x_ranges)
        spectra_matrix.append(y_interp)
        spectra_norm_matrix.append(y_norm)
        param_value = heatmap_params[name]
        y_values.append(param_value)
    if not spectra_matrix:
        return None, None, None, None
    return np.array(spectra_matrix), np.array(spectra_norm_matrix), common_x, np.array(y_values)


def prepare_heatmap_data(spectra_dict, ordered_spectra, heatmap_params, norm_method, norm_range, x_ranges):
    all_x = []
    for name in ordered_spectra:
        if name in spectra_dict:
            x_vals = spectra_dict[name]['data']['x'].values
            if len(x_vals) > 0:
                all_x.extend(x_vals)
    if not all_x:
        return None, None, None, None
    if x_ranges is not None and len(x_ranges) > 0:
        range_starts = [start for start, end in x_ranges]
        range_ends = [end for start, end in x_ranges]
        x_min = min(range_starts)
        x_max = max(range_ends)
        has_data_in_ranges = True
        for name in ordered_spectra:
            if name in spectra_dict:
                x_vals = spectra_dict[name]['data']['x'].values
                in_range = False
                for start, end in x_ranges:
                    mask = (x_vals >= start) & (x_vals <= end)
                    if np.any(mask):
                        in_range = True
                        break
                if not in_range:
                    has_data_in_ranges = False
                    break
        if not has_data_in_ranges:
            x_min = max([spectra_dict[name]['data']['x'].min() for name in ordered_spectra if name in spectra_dict])
            x_max = min([spectra_dict[name]['data']['x'].max() for name in ordered_spectra if name in spectra_dict])
    else:
        x_min = max([spectra_dict[name]['data']['x'].min() for name in ordered_spectra if name in spectra_dict])
        x_max = min([spectra_dict[name]['data']['x'].max() for name in ordered_spectra if name in spectra_dict])
    if x_min >= x_max:
        return None, None, None, None
    common_x = np.linspace(x_min, x_max, 2000)
    spectra_matrix = []
    spectra_norm_matrix = []
    y_values = []
    for name in ordered_spectra:
        if name not in spectra_dict or name not in heatmap_params:
            continue
        data = spectra_dict[name]['data']
        x_orig = data['x'].values
        y_orig = data['y'].values
        if x_ranges is not None and len(x_ranges) > 0:
            mask_total = np.zeros_like(x_orig, dtype=bool)
            for start, end in x_ranges:
                mask_range = (x_orig >= start) & (x_orig <= end)
                mask_total = mask_total | mask_range
            if np.any(mask_total):
                x_cropped = x_orig[mask_total]
                y_cropped = y_orig[mask_total]
            else:
                st.warning(f"No data points found in specified ranges for {name}. Using full spectrum.")
                x_cropped = x_orig
                y_cropped = y_orig
        else:
            x_cropped = x_orig
            y_cropped = y_orig
        if len(x_cropped) == 0:
            st.warning(f"Empty data after cropping for {name}. Skipping.")
            continue
        y_interp = np.interp(common_x, x_cropped, y_cropped)
        y_norm = normalize_spectrum(common_x, y_interp, norm_method, norm_range, x_ranges)
        spectra_matrix.append(y_interp)
        spectra_norm_matrix.append(y_norm)
        param_value = heatmap_params[name]
        y_values.append(param_value)
    if not spectra_matrix:
        return None, None, None, None
    return np.array(spectra_matrix), np.array(spectra_norm_matrix), common_x, np.array(y_values)


@st.fragment
def marker_controls_fragment(global_min_x, global_max_x):
    pending_idx = st.session_state.pending_marker_index
    pending_line = None
    if pending_idx is not None and 0 <= pending_idx < len(st.session_state.spectral_markers):
        candidate = st.session_state.spectral_markers[pending_idx]
        if candidate.get('pending', False):
            pending_line = candidate

    st.markdown("---")
    st.markdown("#### ✏️ Add New Marker")

    if pending_line is None:
        st.info("📍 **Step 1: Add a vertical line**")
        col1, col2 = st.columns(2)
        with col1:
            marker_position = st.slider(
                "Line position (X value)",
                min_value=global_min_x, max_value=global_max_x,
                value=(global_min_x + global_max_x) / 2,
                step=(global_max_x - global_min_x) / 500,
                key="marker_position_slider"
            )
            st.session_state.spectral_markers_preview_position = marker_position
        with col2:
            marker_color = st.color_picker(
                "Marker color",
                value=st.session_state.spectral_markers_temp_color,
                key="marker_color_picker"
            )
            st.session_state.spectral_markers_temp_color = marker_color
        marker_name = st.text_input(
            "Marker name (optional)",
            value=st.session_state.spectral_markers_temp_name,
            placeholder="e.g., I, Peak 1, Marker A",
            key="marker_name_input"
        )
        st.session_state.spectral_markers_temp_name = marker_name

        if st.button("➕ Add Line", use_container_width=True):
            new_marker = {
                'type': 'line',
                'position': marker_position,
                'width': 0,
                'name': marker_name if marker_name else "",
                'color': marker_color,
                'pending': True
            }
            st.session_state.spectral_markers.append(new_marker)
            st.session_state.pending_marker_index = len(st.session_state.spectral_markers) - 1
            st.session_state.spectral_markers_temp_name = ""
            st.session_state.spectral_markers_update_needed = True
            st.success(f"✅ Line added at position {marker_position:.1f}. Now you can expand it to a region!")
            st.rerun(scope="fragment")

        if st.session_state.spectral_markers:
            confirmed_count = len([m for m in st.session_state.spectral_markers if not m.get('pending', False)])
            st.info(f"ℹ️ You have {confirmed_count} confirmed markers. Add a new line above.")
    else:
        st.info(f"📍 **Step 2: Expand line at {pending_line['position']:.1f} to a region**")
        st.markdown("*Use the slider below to set the region width (half-width on each side)*")
        region_width = st.slider(
            "Region half-width",
            min_value=0.1, max_value=(global_max_x - global_min_x) / 4,
            value=min(5.0, (global_max_x - global_min_x) / 20),
            step=0.1,
            key="region_width_slider"
        )
        st.session_state.spectral_markers_preview_width = region_width
        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Confirm Region", use_container_width=True):
                idx = st.session_state.pending_marker_index
                if idx is not None and 0 <= idx < len(st.session_state.spectral_markers):
                    st.session_state.spectral_markers[idx]['type'] = 'region'
                    st.session_state.spectral_markers[idx]['width'] = region_width
                    st.session_state.spectral_markers[idx]['pending'] = False
                    st.session_state.spectral_markers_update_needed = True
                    st.success(f"✅ Region added: center={pending_line['position']:.1f}, half-width={region_width:.1f}")
                    st.session_state.spectral_markers_preview_width = 0
                    st.session_state.pending_marker_index = None
                    st.rerun(scope="fragment")
        with col2:
            if st.button("❌ Cancel Region", use_container_width=True):
                idx = st.session_state.pending_marker_index
                if idx is not None and 0 <= idx < len(st.session_state.spectral_markers):
                    st.session_state.spectral_markers[idx]['pending'] = False
                    st.session_state.spectral_markers[idx]['type'] = 'line'
                    st.session_state.spectral_markers_update_needed = True
                    st.info(f"⏹️ Line kept at position {pending_line['position']:.1f} (not expanded to region)")
                    st.session_state.spectral_markers_preview_width = 0
                    st.session_state.pending_marker_index = None
                    st.rerun(scope="fragment")


def create_spectral_markers_plot(spectra_dict, x_label, y_label, offset_step,
                                  fill_area, normalized, use_offset, x_ranges,
                                  subtract_min_intensity, fill_alpha, show_grid,
                                  line_width, fig_width, fig_height, legend_fontsize,
                                  legend_position, legend_offset, markers,
                                  preview_position, preview_width, show_x_values,
                                  is_region_mode=False, show_preview=True):
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    handles = []
    labels = []
    spectra_items = list(spectra_dict.items())

    if x_ranges is None or len(x_ranges) == 0:
        for idx, (name, spec) in enumerate(spectra_items):
            data = spec['data']
            x = data['x'].values
            y = data['y'].values
            color = spec['color']
            display_name = name.replace('.txt', '')
            if subtract_min_intensity and normalized:
                if len(y) > 0:
                    y = y - y.min()
                else:
                    y = y
            if use_offset:
                offset = idx * offset_step
            else:
                offset = 0
            y_plot = y + offset
            if fill_area and normalized:
                if len(x) > 0 and len(y_plot) > 0:
                    mask = np.isfinite(x) & np.isfinite(y_plot) & np.isfinite(offset)
                    x_clean = x[mask]
                    y_clean = y_plot[mask]
                    if len(x_clean) > 1:
                        ax.fill_between(x_clean, offset, y_clean, alpha=fill_alpha, color=color)
                line_handle = ax.plot(x, y_plot, color=color, linewidth=line_width, label=display_name)
            else:
                line_handle = ax.plot(x, y_plot, color=color, linewidth=line_width, label=display_name)
            handles.append(line_handle[0])
            labels.append(display_name)
        ax.set_xlabel(x_label, fontsize=10, fontweight='bold')
        ax.set_ylabel(y_label, fontsize=10, fontweight='bold')
    else:
        for range_idx, (start, end) in enumerate(x_ranges):
            for idx, (name, spec) in enumerate(spectra_items):
                data = spec['data']
                x_full = data['x'].values
                y_full = data['y'].values
                color = spec['color']
                display_name = name.replace('.txt', '')
                mask = (x_full >= start) & (x_full <= end)
                if not np.any(mask):
                    continue
                x = x_full[mask]
                y = y_full[mask]
                if subtract_min_intensity and normalized:
                    y = y - y.min()
                if use_offset:
                    offset = idx * offset_step
                else:
                    offset = 0
                y_plot = y + offset
                if fill_area and normalized:
                    ax.fill_between(x, offset, y_plot, alpha=fill_alpha, color=color)
                    line_handle = ax.plot(x, y_plot, color=color, linewidth=line_width, label=display_name if range_idx == 0 else "")
                else:
                    line_handle = ax.plot(x, y_plot, color=color, linewidth=line_width, label=display_name if range_idx == 0 else "")
                if range_idx == 0:
                    handles.append(line_handle[0])
                    labels.append(display_name)
            ax.axvline(start, color='gray', linestyle='--', alpha=0.3, linewidth=0.8)
            ax.axvline(end, color='gray', linestyle='--', alpha=0.3, linewidth=0.8)
        ax.set_xlabel(x_label, fontsize=10, fontweight='bold')
        ax.set_ylabel(y_label, fontsize=10, fontweight='bold')

    if handles:
        if legend_position == "right":
            bbox_anchor = (legend_offset, 0.5)
            loc = 'center left'
        elif legend_position == "best":
            bbox_anchor = None
            loc = 'best'
        else:
            bbox_anchor = None
            loc = legend_position
        if use_offset and legend_position == "right":
            reversed_handles = list(reversed(handles))
            reversed_labels = list(reversed(labels))
            legend = ax.legend(reversed_handles, reversed_labels, loc=loc,
                              bbox_to_anchor=bbox_anchor, fontsize=legend_fontsize,
                              frameon=True, edgecolor='black', prop={'weight': 'bold'})
            for text, handle in zip(legend.get_texts(), reversed_handles):
                text.set_color(handle.get_color())
        else:
            legend = ax.legend(handles, labels, loc=loc, bbox_to_anchor=bbox_anchor,
                              fontsize=legend_fontsize, frameon=True, edgecolor='black',
                              prop={'weight': 'bold'})
            if legend_position == "right":
                for text, handle in zip(legend.get_texts(), handles):
                    text.set_color(handle.get_color())
        if len(handles) > 10:
            legend._legend_box.align = "left"
            if len(handles) > 15:
                legend._ncol = 2

    y_min, y_max = ax.get_ylim()
    y_text_position = y_max + (y_max - y_min) * 0.08
    x_visible_min, x_visible_max = ax.get_xlim()

    for marker in markers:
        if marker.get('pending', False):
            continue
        marker_type = marker.get('type', 'line')
        position = marker.get('position')
        width = marker.get('width', 0)
        name = marker.get('name', '')
        color = marker.get('color', '#000000')
        if marker_type == 'line':
            ax.axvline(x=position, color=color, linestyle='--', linewidth=0.6, alpha=1.0)
            if show_x_values and x_visible_min <= position <= x_visible_max:
                label_text = f"{position:.1f}" if not name else f"{name} {position:.1f}"
                ax.text(position, y_text_position, label_text,
                       ha='center', va='bottom', fontsize=8,
                       color=color, fontweight='bold',
                       rotation=45, rotation_mode='anchor')
        elif marker_type == 'region':
            half_width = width / 2
            x_start = position - half_width
            x_end = position + half_width
            ax.axvspan(x_start, x_end, alpha=0.3, color=color)
            ax.axvline(x=x_start, color=color, linestyle='--', linewidth=0.4, alpha=0.7)
            ax.axvline(x=x_end, color=color, linestyle='--', linewidth=0.4, alpha=0.7)
            ax.axvline(x=position, color=color, linestyle='--', linewidth=0.5, alpha=0.5)
            if show_x_values and (x_visible_min <= position <= x_visible_max):
                label_text = f"{position:.1f} ± {half_width:.1f}" if not name else f"{name} {position:.1f} ± {half_width:.1f}"
                ax.text(position, y_text_position, label_text,
                       ha='center', va='bottom', fontsize=8,
                       color=color, fontweight='bold',
                       rotation=45, rotation_mode='anchor')

    if show_preview and preview_position is not None:
        if is_region_mode and preview_width > 0:
            half_width = preview_width / 2
            x_start = preview_position - half_width
            x_end = preview_position + half_width
            ax.axvspan(x_start, x_end, alpha=0.2, color='gray')
            ax.axvline(x=preview_position, color='gray', linestyle='-.', linewidth=1.0, alpha=0.5)
            ax.axvline(x=x_start, color='gray', linestyle='-.', linewidth=0.5, alpha=0.3)
            ax.axvline(x=x_end, color='gray', linestyle='-.', linewidth=0.5, alpha=0.3)
            if show_x_values:
                preview_text = f"Preview: {preview_position:.1f} ± {half_width:.1f}"
                ax.text(preview_position, y_text_position, preview_text,
                       ha='center', va='bottom', fontsize=8,
                       color='gray', fontweight='bold', alpha=0.7,
                       rotation=45, rotation_mode='anchor')
        else:
            ax.axvline(x=preview_position, color='gray', linestyle='-.', linewidth=1.0, alpha=0.5)
            if show_x_values:
                preview_text = f"Preview: {preview_position:.1f}"
                ax.text(preview_position, y_text_position, preview_text,
                       ha='center', va='bottom', fontsize=8,
                       color='gray', fontweight='bold', alpha=0.7,
                       rotation=45, rotation_mode='anchor')

    ax.tick_params(direction='in', length=5, width=1)
    if show_grid:
        ax.grid(True, alpha=0.3, linestyle='--')
    else:
        ax.grid(False)

    if legend_position == "right" and len(handles) > 0:
        estimated_legend_width = min(0.35, 0.15 + (len(handles) * legend_fontsize / 300))
        right_margin = min(0.95, legend_offset + estimated_legend_width)
        plt.tight_layout()
        plt.subplots_adjust(right=right_margin, top=0.92)
    else:
        plt.tight_layout()
        plt.subplots_adjust(top=0.92)

    return fig


@st.cache_data
def prepare_marker_spectra(filtered_spectra, norm_method, norm_range, x_ranges, subtract_min_intensity):
    normalized_spectra = {}
    for name, spec in filtered_spectra.items():
        data = spec['data']
        y_norm = normalize_spectrum(
            data['x'].values, data['y'].values, norm_method, norm_range, x_ranges
        )
        normalized_spectra[name] = {
            'data': pd.DataFrame({'x': data['x'], 'y': y_norm}),
            'color': spec['color']
        }
    if subtract_min_intensity:
        for name in normalized_spectra:
            y_vals = normalized_spectra[name]['data']['y'].values
            if len(y_vals) > 0:
                y_min = y_vals.min()
                normalized_spectra[name]['data']['y'] = y_vals - y_min
            else:
                normalized_spectra[name]['data']['y'] = y_vals
    return normalized_spectra


@st.cache_data
def prepare_3d_data(spectra_dict, ordered_spectra, graph3d_params, x_ranges, norm_method, norm_range):
    all_x = []
    for name in ordered_spectra:
        if name in spectra_dict:
            x_vals = spectra_dict[name]['data']['x'].values
            if len(x_vals) > 0:
                all_x.extend(x_vals)
    if not all_x:
        return None, None, None, None, None
    if x_ranges is not None and len(x_ranges) > 0:
        range_starts = [start for start, end in x_ranges]
        range_ends = [end for start, end in x_ranges]
        x_min = min(range_starts)
        x_max = max(range_ends)
        has_data_in_ranges = True
        for name in ordered_spectra:
            if name in spectra_dict:
                x_vals = spectra_dict[name]['data']['x'].values
                in_range = False
                for start, end in x_ranges:
                    mask = (x_vals >= start) & (x_vals <= end)
                    if np.any(mask):
                        in_range = True
                        break
                if not in_range:
                    has_data_in_ranges = False
                    break
        if not has_data_in_ranges:
            x_min = max([spectra_dict[name]['data']['x'].min() for name in ordered_spectra if name in spectra_dict])
            x_max = min([spectra_dict[name]['data']['x'].max() for name in ordered_spectra if name in spectra_dict])
    else:
        x_min = max([spectra_dict[name]['data']['x'].min() for name in ordered_spectra if name in spectra_dict])
        x_max = min([spectra_dict[name]['data']['x'].max() for name in ordered_spectra if name in spectra_dict])
    if x_min >= x_max:
        return None, None, None, None, None
    common_x = np.linspace(x_min, x_max, 500)
    spectra_matrix = []
    spectra_norm_matrix = []
    y_values = []
    colors = []
    for name in ordered_spectra:
        if name not in spectra_dict or name not in graph3d_params:
            continue
        data = spectra_dict[name]['data']
        x_orig = data['x'].values
        y_orig = data['y'].values
        if x_ranges is not None and len(x_ranges) > 0:
            mask_total = np.zeros_like(x_orig, dtype=bool)
            for start, end in x_ranges:
                mask_range = (x_orig >= start) & (x_orig <= end)
                mask_total = mask_total | mask_range
            if np.any(mask_total):
                x_cropped = x_orig[mask_total]
                y_cropped = y_orig[mask_total]
            else:
                x_cropped = x_orig
                y_cropped = y_orig
        else:
            x_cropped = x_orig
            y_cropped = y_orig
        if len(x_cropped) == 0:
            continue
        y_interp = np.interp(common_x, x_cropped, y_cropped)
        y_norm = normalize_spectrum(common_x, y_interp, norm_method, norm_range, x_ranges)
        spectra_matrix.append(y_interp)
        spectra_norm_matrix.append(y_norm)
        param_value = graph3d_params[name]
        y_values.append(param_value)
        colors.append(spectra_dict[name]['color'])
    if not spectra_matrix:
        return None, None, None, None, None
    return np.array(spectra_matrix), np.array(spectra_norm_matrix), common_x, np.array(y_values), colors

def _style_journal_3d_axes(ax, x_label, y_label, z_label, azimuth, elevation, show_grid=False):
    """Оформление 3D-осей в стиле научных журналов (без тяжелой клетки)."""
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('#d0d7de')
    ax.yaxis.pane.set_edgecolor('#d0d7de')
    ax.zaxis.pane.set_edgecolor('#d0d7de')
    ax.xaxis.pane.set_alpha(0.3)
    ax.yaxis.pane.set_alpha(0.3)
    ax.zaxis.pane.set_alpha(0.3)
    ax.set_xlabel(x_label, fontsize=11, fontweight='bold', labelpad=10)
    ax.set_ylabel(y_label, fontsize=11, fontweight='bold', labelpad=10)
    ax.set_zlabel(z_label, fontsize=11, fontweight='bold', labelpad=10)
    ax.tick_params(axis='both', which='major', labelsize=9)
    ax.view_init(elev=elevation, azim=azimuth)
    ax.grid(show_grid, alpha=0.25, linestyle='--')


def create_3d_surface_plot(X, Y, Z, x_label, y_label, z_label, colormap,
                           azimuth, elevation, show_grid=False, fig_width=10, fig_height=7.5,
                           title="", show_contour_proj=True, shade=True):
    fig = plt.figure(figsize=(fig_width, fig_height), facecolor='white')
    ax = fig.add_subplot(111, projection='3d')
    X_grid, Y_grid = np.meshgrid(X, Y)
    z_min = float(np.nanmin(Z))
    z_max = float(np.nanmax(Z))
    z_span = max(z_max - z_min, 1e-9)
    z_offset = z_min - z_span * 0.28

    surf = ax.plot_surface(
        X_grid, Y_grid, Z, cmap=colormap,
        linewidth=0, antialiased=True, alpha=0.92, shade=shade, rstride=1, cstride=1
    )
    if show_contour_proj:
        ax.contourf(X_grid, Y_grid, Z, zdir='z', offset=z_offset, cmap=colormap, levels=24, alpha=0.85)
        ax.set_zlim(z_offset, z_max + z_span * 0.05)

    _style_journal_3d_axes(ax, x_label, y_label, z_label, azimuth, elevation, show_grid=show_grid)
    cbar = fig.colorbar(surf, ax=ax, shrink=0.55, aspect=20, pad=0.08)
    cbar.set_label(z_label, fontsize=10, fontweight='bold')
    cbar.ax.tick_params(labelsize=8.5)
    if title:
        ax.set_title(title, fontsize=12, fontweight='bold', pad=14)
    plt.tight_layout()
    return fig


def create_3d_line_plot(X, Y, Z, colors, x_label, y_label, z_label,
                        azimuth, elevation, line_width=1.5, show_grid=False,
                        fig_width=10, fig_height=7.5, title=""):
    fig = plt.figure(figsize=(fig_width, fig_height), facecolor='white')
    ax = fig.add_subplot(111, projection='3d')
    for i in range(len(Z)):
        y_pos = np.full_like(X, Y[i])
        ax.plot(X, y_pos, Z[i], color=colors[i], linewidth=line_width, alpha=0.9)
    _style_journal_3d_axes(ax, x_label, y_label, z_label, azimuth, elevation, show_grid=show_grid)
    if title:
        ax.set_title(title, fontsize=12, fontweight='bold', pad=14)
    plt.tight_layout()
    return fig


def create_3d_waterfall_ribbon_plot(X, Y, Z, colors, x_label, y_label, z_label,
                                    azimuth, elevation, line_width=1.4, fill_alpha=0.35,
                                    show_grid=False, fig_width=10, fig_height=7.5, title=""):
    """3D Waterfall с полупрозрачными лентами (Ribbon / Stacked Area) для научных публикаций."""
    fig = plt.figure(figsize=(fig_width, fig_height), facecolor='white')
    ax = fig.add_subplot(111, projection='3d')
    z_floor = float(np.nanmin(Z))
    verts = []
    for i in range(len(Z)):
        xs = X
        zs = np.maximum(Z[i], z_floor)
        poly = [(xs[0], z_floor)] + list(zip(xs, zs)) + [(xs[-1], z_floor)]
        verts.append(poly)
        y_pos = np.full_like(xs, Y[i])
        ax.plot(xs, y_pos, zs, color=colors[i], linewidth=line_width, alpha=0.95)
    poly_col = PolyCollection(verts, facecolors=colors, alpha=fill_alpha, edgecolors='none')
    ax.add_collection3d(poly_col, zs=Y, zdir='y')
    ax.set_xlim(float(X[0]), float(X[-1]))
    ax.set_ylim(float(np.min(Y)), float(np.max(Y)))
    ax.set_zlim(z_floor, float(np.nanmax(Z)) * 1.05)
    _style_journal_3d_axes(ax, x_label, y_label, z_label, azimuth, elevation, show_grid=show_grid)
    if title:
        ax.set_title(title, fontsize=12, fontweight='bold', pad=14)
    plt.tight_layout()
    return fig


def create_3d_surface_plot(X, Y, Z, x_label, y_label, z_label, colormap,
                           azimuth, elevation, show_grid=True, fig_width=10, fig_height=8,
                           title=""):
    fig = plt.figure(figsize=(fig_width, fig_height))
    ax = fig.add_subplot(111, projection='3d')
    X_grid, Y_grid = np.meshgrid(X, Y)
    surf = ax.plot_surface(X_grid, Y_grid, Z, cmap=colormap,
                          linewidth=0, antialiased=True, alpha=0.9)
    ax.set_xlabel(x_label, fontsize=12, fontweight='bold', labelpad=10)
    ax.set_ylabel(y_label, fontsize=12, fontweight='bold', labelpad=10)
    ax.set_zlabel(z_label, fontsize=12, fontweight='bold', labelpad=10)
    ax.view_init(elev=elevation, azim=azimuth)
    if show_grid:
        ax.grid(True, alpha=0.3, linestyle='--')
    else:
        ax.grid(False)
    cbar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=20)
    cbar.set_label(z_label, fontsize=11, fontweight='bold')
    if title:
        ax.set_title(title, fontsize=13, fontweight='bold', pad=20)
    plt.tight_layout()
    return fig


def create_3d_line_plot(X, Y, Z, colors, x_label, y_label, z_label,
                        azimuth, elevation, line_width=1.5, show_grid=True,
                        fig_width=10, fig_height=8, title=""):
    fig = plt.figure(figsize=(fig_width, fig_height))
    ax = fig.add_subplot(111, projection='3d')
    for i in range(len(Z)):
        y_pos = np.full_like(X, Y[i])
        ax.plot(X, y_pos, Z[i], color=colors[i], linewidth=line_width, alpha=0.8)
    ax.set_xlabel(x_label, fontsize=12, fontweight='bold', labelpad=10)
    ax.set_ylabel(y_label, fontsize=12, fontweight='bold', labelpad=10)
    ax.set_zlabel(z_label, fontsize=12, fontweight='bold', labelpad=10)
    ax.view_init(elev=elevation, azim=azimuth)
    if show_grid:
        ax.grid(True, alpha=0.3, linestyle='--')
    else:
        ax.grid(False)
    if title:
        ax.set_title(title, fontsize=13, fontweight='bold', pad=20)
    plt.tight_layout()
    return fig


def apply_gradient_colors(ordered_spectra, palette_name):
    if not ordered_spectra:
        return {}
    gradient_colors = {}
    try:
        cmap = plt.get_cmap(palette_name)
        n_spectra = len(ordered_spectra)
        if n_spectra == 1:
            colors_rgba = [cmap(0.5)]
        else:
            colors_rgba = [cmap(i / (n_spectra - 1)) for i in range(n_spectra)]
        for i, name in enumerate(ordered_spectra):
            rgba = colors_rgba[i % len(colors_rgba)]
            r = int(rgba[0] * 255)
            g = int(rgba[1] * 255)
            b = int(rgba[2] * 255)
            hex_color = f'#{r:02x}{g:02x}{b:02x}'
            gradient_colors[name] = hex_color
        return gradient_colors
    except Exception as e:
        st.error(f"Error applying gradient colors: {e}")
        return {}


def extract_number_from_filename(filename):
    name = filename.replace('.txt', '')
    numbers = re.findall(r'[-+]?\d*\.?\d+', name)
    if numbers:
        return float(numbers[0])
    return None


def _dataframe_hash(df):
    if df is None:
        return 0
    try:
        return hash((tuple(df['x'].values.tobytes()), tuple(df['y'].values.tobytes())))
    except Exception:
        return hash(str(df.shape))


def _spectra_dict_hash(spectra_dict):
    try:
        items = []
        for name in sorted(spectra_dict.keys()):
            spec = spectra_dict[name]
            df = spec['data']
            items.append((name, _dataframe_hash(df), spec.get('color', '')))
        return hash(tuple(items))
    except Exception:
        return hash(str(len(spectra_dict)))


@st.fragment
def render_combined_tab(cached, filtered_spectra, x_ranges):
    st.markdown('<div class="scientific-card">', unsafe_allow_html=True)
    st.subheader("Comprehensive Spectra Analysis")
    st.markdown("*All visualization modes combined for comprehensive spectral comparison*")

    x_label = cached['x_label']
    y_label = cached['y_label']
    norm_method = cached['norm_method']
    norm_range = cached['norm_range']
    raw_offset_step = cached['raw_offset_step']
    norm_offset_step = cached['norm_offset_step']
    fill_area = cached['fill_area']
    fill_alpha = cached['fill_alpha']
    subtract_min_intensity = cached['subtract_min_intensity']
    show_grid = cached['show_grid']
    line_width = cached['line_width']
    fig_width = cached['fig_width']
    fig_height = cached['fig_height']
    preprocessing_params = cached.get('preprocessing_params', st.session_state.preprocessing_params)
    show_baseline = preprocessing_params.get('show_baseline', False)

    normalized_spectra = {}
    for name, spec in filtered_spectra.items():
        data = spec['data']
        y_norm = normalize_spectrum(
            data['x'].values, data['y'].values, norm_method, norm_range, x_ranges
        )
        normalized_spectra[name] = {
            'data': pd.DataFrame({'x': data['x'], 'y': y_norm}),
            'color': spec['color']
        }
    if subtract_min_intensity:
        for name in normalized_spectra:
            y_vals = normalized_spectra[name]['data']['y'].values
            if len(y_vals) > 0:
                y_min = y_vals.min()
                normalized_spectra[name]['data']['y'] = y_vals - y_min
            else:
                normalized_spectra[name]['data']['y'] = y_vals

    viz_configs = [
        (filtered_spectra, 0, False, False, False, y_label),
        (normalized_spectra, 0, False, True, False, f"Normalized {y_label}"),
        (filtered_spectra, raw_offset_step, False, False, True, y_label),
        (normalized_spectra, norm_offset_step, fill_area, True, True, f"Normalized {y_label}")
    ]

    for idx, (spectra, offset_step, fill, normalized, use_offset, yl) in enumerate(viz_configs):
        fig = create_individual_plot(
            spectra, x_label, yl, "",
            offset_step, fill, normalized, use_offset,
            x_ranges, subtract_min_intensity, fill_alpha,
            show_grid, line_width, fig_width, fig_height,
            legend_fontsize=cached['legend_fontsize'],
            legend_position=cached['legend_position'],
            legend_offset=cached['legend_offset'],
            show_baseline=(show_baseline and idx in (0, 2)),
            inset_config=cached.get('inset_config')
        )
        st.pyplot(fig)
        buf = BytesIO()
        fig.savefig(buf, format='png', dpi=600, bbox_inches='tight')
        buf.seek(0)
        b64 = base64.b64encode(buf.getvalue()).decode()
        plot_name = f"spectra_plot_{idx+1}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        st.markdown(f"""
        <div style="text-align: center; margin-top: 0rem; margin-bottom: 1rem;">
            <a href="data:image/png;base64,{b64}" download="{plot_name}">
                <button style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                               color: white; border: none; border-radius: 8px; 
                               padding: 0.3rem 0.8rem; cursor: pointer; font-size: 0.8rem;">
                    📥 Download Plot {idx+1} (PNG, 600 dpi)
                </button>
            </a>
        </div>
        """, unsafe_allow_html=True)
        plt.close()
        if idx < len(viz_configs) - 1:
            st.markdown('<div class="separator">****</div>', unsafe_allow_html=True)

    st.info("💡 For heatmap visualization, use the **Heatmaps** tab.")

    st.markdown('</div>', unsafe_allow_html=True)


@st.fragment
def render_peak_tab(cached, filtered_spectra):
    st.markdown('<div class="scientific-card">', unsafe_allow_html=True)
    st.subheader("Peak Detection and Analysis")
    st.markdown("*Select spectral range manually for precise peak analysis*")

    peak_enabled = st.checkbox(
        "Enable advanced peak analysis",
        value=st.session_state.peak_enabled,
        key="peak_enabled_checkbox"
    )
    st.session_state.peak_enabled = peak_enabled

    if not peak_enabled:
        st.info("🔍 Enable advanced peak analysis above to detect and analyze peaks in your spectra.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    if not filtered_spectra:
        st.warning("No spectra loaded.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    peak_width = st.slider(
        "Peak width for area calculation (points)",
        min_value=5, max_value=100, value=20, step=5,
        key="peak_width_slider"
    )

    x_label = cached['x_label']
    y_label = cached['y_label']

    st.markdown("#### 📊 Select Analysis Range")
    st.markdown("Use the sliders below to select left and right boundaries for peak analysis")

    all_x = []
    for spec in filtered_spectra.values():
        all_x.extend(spec['data']['x'].values)
    global_min_x = float(np.min(all_x))
    global_max_x = float(np.max(all_x))

    col1, col2 = st.columns(2)
    with col1:
        left_boundary = st.slider(
            "Left boundary (cm⁻¹)",
            min_value=global_min_x, max_value=global_max_x,
            value=global_min_x,
            step=(global_max_x - global_min_x) / 100,
            key="left_boundary"
        )
    with col2:
        right_boundary = st.slider(
            "Right boundary (cm⁻¹)",
            min_value=global_min_x, max_value=global_max_x,
            value=global_max_x,
            step=(global_max_x - global_min_x) / 100,
            key="right_boundary"
        )

    if left_boundary >= right_boundary:
        st.warning("⚠️ Left boundary must be less than right boundary")
        manual_range = (None, None)
    else:
        manual_range = (left_boundary, right_boundary)

    fig_range, ax_range = plt.subplots(figsize=(12, 5))
    for name, spec in filtered_spectra.items():
        data = spec['data']
        ax_range.plot(data['x'].values, data['y'].values,
                     color=spec['color'], linewidth=1.5,
                     label=name.replace('.txt', ''), alpha=0.7)
    if left_boundary < right_boundary:
        ax_range.axvline(left_boundary, color='red', linestyle='-', linewidth=2, alpha=0.7, label=f'Left: {left_boundary:.1f}')
        ax_range.axvline(right_boundary, color='blue', linestyle='-', linewidth=2, alpha=0.7, label=f'Right: {right_boundary:.1f}')
        ax_range.axvspan(left_boundary, right_boundary, alpha=0.2, color='gray')
    ax_range.set_xlabel(x_label, fontsize=11, fontweight='bold')
    ax_range.set_ylabel(y_label, fontsize=11, fontweight='bold')
    ax_range.set_title("Full Spectra with Selected Analysis Range", fontsize=12, fontweight='bold')
    ax_range.legend(loc='best', fontsize=9)
    ax_range.tick_params(direction='in', length=5, width=1)
    ax_range.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    st.pyplot(fig_range)
    plt.close()

    if st.button("🚀 Analyze", key="run_peak_analysis"):
        if left_boundary < right_boundary:
            with st.spinner("Analyzing peaks..."):
                peaks_df = analyze_peaks_manual_range(filtered_spectra, manual_range, peak_width)
                st.session_state.peak_analysis_results = peaks_df
                st.session_state.peak_analysis_triggered = True
                st.session_state.peak_analysis_x_range = manual_range
                st.session_state.excluded_peaks = set()
                st.success(f"✅ Peak analysis complete! Found {len(peaks_df)} peaks total.")
        else:
            st.error("Please select a valid range (left < right)")

    if st.session_state.peak_analysis_triggered and st.session_state.peak_analysis_results is not None:
        peaks_df = st.session_state.peak_analysis_results.copy()
        if not peaks_df.empty:
            st.markdown("---")
            st.subheader("📊 Peak Analysis Results")
            st.markdown("*Check/Uncheck peaks to include/exclude them from visualization and correlation analysis*")

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Peaks Detected", len(peaks_df))
            with col2:
                st.metric("Unique Spectra", peaks_df['Spectrum'].nunique())
            with col3:
                st.metric("Avg Peak Intensity", f"{peaks_df['Intensity'].mean():.2f}")
            with col4:
                st.metric("Avg FWHM", f"{peaks_df['FWHM'].mean():.2f}")

            st.markdown("---")
            peaks_df['temp_id'] = range(len(peaks_df))
            edited_df = st.data_editor(
                peaks_df[['Spectrum', 'Peak position', 'Intensity', 'Area', 'FWHM', 'Include', 'temp_id']],
                column_config={
                    'Include': st.column_config.CheckboxColumn(
                        "Include?", help="Check to include this peak in analysis", default=True
                    ),
                    'temp_id': None
                },
                disabled=['Spectrum', 'Peak position', 'Intensity', 'Area', 'FWHM'],
                hide_index=True, use_container_width=True, key="peak_editor"
            )
            if edited_df is not None:
                include_map = dict(zip(edited_df['temp_id'], edited_df['Include']))
                peaks_df['Include'] = peaks_df['temp_id'].map(include_map)
                st.session_state.peak_analysis_results = peaks_df.drop('temp_id', axis=1)
                peaks_df = peaks_df.drop('temp_id', axis=1)
            else:
                peaks_df = peaks_df.drop('temp_id', axis=1)

            csv = peaks_df.to_csv(index=False)
            st.download_button(
                label="📥 Download peak analysis as CSV",
                data=csv,
                file_name=f"peak_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )

            st.markdown("---")
            st.subheader("🔍 Peak Visualization")
            st.markdown("*Only checked peaks are shown*")
            fig_peaks = create_peak_visualization(filtered_spectra, st.session_state.peak_analysis_x_range, peaks_df)
            st.pyplot(fig_peaks)
            buf = BytesIO()
            fig_peaks.savefig(buf, format='png', dpi=300, bbox_inches='tight')
            buf.seek(0)
            b64 = base64.b64encode(buf.getvalue()).decode()
            st.markdown(f"""
            <div style="text-align: center; margin-top: 1rem;">
                <a href="data:image/png;base64,{b64}" download="peak_visualization.png">
                    <button style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                                   color: white; border: none; border-radius: 8px; 
                                   padding: 0.5rem 1rem; cursor: pointer;">
                        📥 Download Peak Visualization (PNG)
                    </button>
                </a>
            </div>
            """, unsafe_allow_html=True)
            plt.close()
            st.session_state.correlation_ready = True
            st.session_state.correlation_peaks_df = peaks_df
        else:
            st.info("ℹ️ No peaks detected in the selected range. Try adjusting the range boundaries.")

    st.markdown('</div>', unsafe_allow_html=True)


@st.fragment
def render_correlation_tab(cached, filtered_spectra, ordered_spectra):
    st.markdown('<div class="scientific-card">', unsafe_allow_html=True)
    st.subheader("Parameter Correlation Analysis")
    st.markdown("*Correlate spectral features (Intensity, Area, Position, FWHM) with experimental parameters*")

    correlation_enabled = st.checkbox(
        "Enable correlation analysis",
        value=st.session_state.correlation_enabled,
        key="correlation_enabled_checkbox"
    )
    st.session_state.correlation_enabled = correlation_enabled

    if not correlation_enabled:
        st.info("📊 Enable correlation analysis above to assign parameter values and analyze correlations.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    if not ordered_spectra:
        st.warning("No spectra loaded.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    st.markdown("#### 📊 Assign parameter values")
    param_values = {}
    for name in ordered_spectra:
        param_values[name] = st.number_input(
            f"Value for {name.replace('.txt', '')}",
            value=float(len(param_values) + 1),
            step=1.0,
            key=f"corr_param_{name}"
        )
    param_label = st.text_input("Parameter label", value="Sample number", key="corr_param_label")

    if not (st.session_state.get('correlation_ready', False) and st.session_state.get('correlation_peaks_df') is not None):
        st.info("📊 Please run peak analysis in the 'Advanced Peak Analysis' tab first to obtain peak data for correlation")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    peaks_df = st.session_state.correlation_peaks_df
    peaks_df = peaks_df[peaks_df['Include'] == True]

    if peaks_df.empty:
        st.warning("⚠️ No peaks are currently included. Please check at least one peak in the Peak Analysis tab.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    param_list = []
    intensity_list = []
    area_list = []
    position_list = []
    fwhm_list = []

    for name in ordered_spectra:
        if name in param_values:
            spec_peaks = peaks_df[peaks_df['Spectrum'] == name.replace('.txt', '')]
            if not spec_peaks.empty:
                main_peak = spec_peaks.loc[spec_peaks['Intensity'].idxmax()]
                param_list.append(param_values[name])
                intensity_list.append(main_peak['Intensity'])
                area_list.append(main_peak['Area'])
                position_list.append(main_peak['Peak position'])
                fwhm_list.append(main_peak['FWHM'])

    if not param_list:
        st.info("ℹ️ No matching peaks found for correlation analysis. Make sure peaks are detected and included.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    corr_intensity = pearsonr(param_list, intensity_list)[0] if len(param_list) > 2 else 0
    corr_area = pearsonr(param_list, area_list)[0] if len(param_list) > 2 else 0
    corr_position = pearsonr(param_list, position_list)[0] if len(param_list) > 2 else 0
    corr_fwhm = pearsonr(param_list, fwhm_list)[0] if len(param_list) > 2 else 0

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Intensity Correlation", f"{corr_intensity:.3f}",
                 delta="strong" if abs(corr_intensity) > 0.7 else "weak")
    with col2:
        st.metric("Area Correlation", f"{corr_area:.3f}",
                 delta="strong" if abs(corr_area) > 0.7 else "weak")
    with col3:
        st.metric("Position Correlation", f"{corr_position:.3f}",
                 delta="strong" if abs(corr_position) > 0.7 else "weak")
    with col4:
        st.metric("FWHM Correlation", f"{corr_fwhm:.3f}",
                 delta="strong" if abs(corr_fwhm) > 0.7 else "weak")

    st.markdown("---")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes[0, 0].scatter(param_list, intensity_list, c='#1f77b4', alpha=0.6, s=80, edgecolors='white', linewidth=2)
    axes[0, 0].set_xlabel(param_label, fontsize=11, fontweight='bold')
    axes[0, 0].set_ylabel("Peak Intensity (a.u.)", fontsize=11, fontweight='bold')
    axes[0, 0].set_title(f"Intensity vs {param_label}\n(r = {corr_intensity:.3f})", fontsize=12, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3, linestyle='--')
    axes[0, 1].scatter(param_list, area_list, c='#2ca02c', alpha=0.6, s=80, edgecolors='white', linewidth=2)
    axes[0, 1].set_xlabel(param_label, fontsize=11, fontweight='bold')
    axes[0, 1].set_ylabel("Peak Area", fontsize=11, fontweight='bold')
    axes[0, 1].set_title(f"Area vs {param_label}\n(r = {corr_area:.3f})", fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, linestyle='--')
    axes[1, 0].scatter(param_list, position_list, c='#d62728', alpha=0.6, s=80, edgecolors='white', linewidth=2)
    axes[1, 0].set_xlabel(param_label, fontsize=11, fontweight='bold')
    axes[1, 0].set_ylabel("Peak Position (cm⁻¹)", fontsize=11, fontweight='bold')
    axes[1, 0].set_title(f"Position vs {param_label}\n(r = {corr_position:.3f})", fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3, linestyle='--')
    axes[1, 1].scatter(param_list, fwhm_list, c='#9467bd', alpha=0.6, s=80, edgecolors='white', linewidth=2)
    axes[1, 1].set_xlabel(param_label, fontsize=11, fontweight='bold')
    axes[1, 1].set_ylabel("FWHM (cm⁻¹)", fontsize=11, fontweight='bold')
    axes[1, 1].set_title(f"FWHM vs {param_label}\n(r = {corr_fwhm:.3f})", fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.subheader("Correlation Data Table")
    corr_data = pd.DataFrame({
        'Spectrum': [name.replace('.txt', '') for name in ordered_spectra if name in param_values and name.replace('.txt', '') in peaks_df['Spectrum'].values],
        param_label: param_list,
        'Intensity': intensity_list,
        'Area': area_list,
        'Position': position_list,
        'FWHM': fwhm_list
    })
    st.dataframe(corr_data, use_container_width=True)
    csv = corr_data.to_csv(index=False)
    st.download_button(
        label="📥 Download correlation data as CSV",
        data=csv,
        file_name=f"correlation_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )

    st.markdown('</div>', unsafe_allow_html=True)


@st.fragment
def render_compare_tab(cached, filtered_spectra, ordered_spectra):
    st.markdown('<div class="scientific-card">', unsafe_allow_html=True)
    st.subheader("🔀 Spectral Difference Analysis")
    st.markdown("*Compare two spectra to identify differences and visualize them with heatmaps*")

    if len(ordered_spectra) < 2:
        st.warning("⚠️ Please load at least 2 spectra to use the comparison feature.")
        st.info("Upload multiple .txt files to compare different samples or treatments.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    col1, col2 = st.columns(2)
    with col1:
        spectrum_a_name = st.selectbox("Reference Spectrum", options=ordered_spectra, index=0, key="ref_spectrum")
    with col2:
        spectrum_b_name = st.selectbox("Sample Spectrum", options=ordered_spectra, index=min(1, len(ordered_spectra)-1), key="sample_spectrum")

    swap_direction = st.checkbox("Swap difference direction (Sample - Reference)", value=True, key="swap_dir")

    st.markdown("---")
    st.markdown("#### 🎨 Difference Plot Settings")

    col1, col2 = st.columns(2)
    with col1:
        colormap_options = {
            'RdBu_r': 'Red-Blue (diverging)',
            'coolwarm': 'Cool-Warm (diverging)',
            'seismic': 'Seismic (diverging)',
            'PiYG': 'Pink-Green (diverging)',
            'BrBG': 'Brown-Blue-Green (diverging)',
            'RdYlBu': 'Red-Yellow-Blue (diverging)',
            'Spectral': 'Spectral (rainbow)',
            'viridis': 'Viridis (perceptual)',
            'plasma': 'Plasma (perceptual)',
            'magma': 'Magma (perceptual)'
        }
        selected_colormap = st.selectbox(
            "Color palette for difference heatmap",
            options=list(colormap_options.keys()),
            format_func=lambda x: colormap_options[x],
            index=0, key="diff_colormap"
        )
    with col2:
        smooth_difference = st.checkbox("Apply smoothing to difference profile", value=False, key="smooth_diff")
        smooth_sigma = 1.0
        if smooth_difference:
            smooth_sigma = st.slider("Smoothing sigma", min_value=0.5, max_value=5.0, value=1.5, step=0.5, key="smooth_sigma")

    col1, col2 = st.columns(2)
    with col1:
        symmetric_scale = st.checkbox("Symmetric color scale (centered at zero)", value=True, key="sym_scale")
    with col2:
        difference_threshold = st.number_input(
            "Significance threshold",
            min_value=0.0, max_value=1.0, value=0.1, step=0.01, format="%.3f",
            help="Regions with absolute difference exceeding this value will be highlighted",
            key="diff_threshold"
        )

    st.markdown("---")

    if spectrum_a_name and spectrum_b_name:
        spectrum_a = filtered_spectra[spectrum_a_name]
        spectrum_b = filtered_spectra[spectrum_b_name]
        name_a = spectrum_a_name.replace('.txt', '')
        name_b = spectrum_b_name.replace('.txt', '')

        with st.spinner("Generating comparison plot..."):
            fig, (mean_diff, max_abs_diff, rms_diff, correlation) = create_comparison_plot(
                spectrum_a, spectrum_b, name_a, name_b,
                cached['x_label'], cached['y_label'], cached['norm_method'], cached['norm_range'],
                cached['norm_offset_step'], cached['fill_area'], cached['fill_alpha'],
                cached['subtract_min_intensity'], cached['show_grid'], cached['line_width'],
                cached['fig_width'], cached['fig_height'],
                cached['legend_fontsize'], cached['legend_position'], cached['legend_offset'],
                selected_colormap, smooth_difference, smooth_sigma,
                symmetric_scale, difference_threshold
            )

            st.markdown("#### 📊 Difference Statistics")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Mean Difference", f"{mean_diff:.4f}")
            with col2:
                st.metric("Max |Difference|", f"{max_abs_diff:.4f}")
            with col3:
                st.metric("RMS Difference", f"{rms_diff:.4f}")
            with col4:
                st.metric("Spectral Correlation", f"{correlation:.4f}",
                         delta="strong" if abs(correlation) > 0.7 else "weak")

            st.pyplot(fig)

            col1, col2 = st.columns(2)
            with col1:
                buf = BytesIO()
                fig.savefig(buf, format='png', dpi=600, bbox_inches='tight')
                buf.seek(0)
                b64 = base64.b64encode(buf.getvalue()).decode()
                st.markdown(f"""
                <div style="text-align: center;">
                    <a href="data:image/png;base64,{b64}" download="comparison_plot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png">
                        <button style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                                       color: white; border: none; border-radius: 8px; 
                                       padding: 0.5rem 1rem; cursor: pointer;">
                            📥 Download Comparison Plot (PNG)
                        </button>
                    </a>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                x_a = spectrum_a['data']['x'].values
                y_a_raw = spectrum_a['data']['y'].values
                y_a_norm = normalize_spectrum(x_a, y_a_raw, cached['norm_method'], cached['norm_range'])
                x_b = spectrum_b['data']['x'].values
                y_b_raw = spectrum_b['data']['y'].values
                y_b_norm = normalize_spectrum(x_b, y_b_raw, cached['norm_method'], cached['norm_range'])
                common_x_min = max(x_a.min(), x_b.min())
                common_x_max = min(x_a.max(), x_b.max())
                common_x_exp = np.linspace(common_x_min, common_x_max, 2000)
                y_a_interp_exp = np.interp(common_x_exp, x_a, y_a_norm)
                y_b_interp_exp = np.interp(common_x_exp, x_b, y_b_norm)
                if cached['subtract_min_intensity']:
                    y_a_interp_exp = y_a_interp_exp - y_a_interp_exp.min()
                    y_b_interp_exp = y_b_interp_exp - y_b_interp_exp.min()
                if swap_direction:
                    y_diff_exp = y_b_interp_exp - y_a_interp_exp
                else:
                    y_diff_exp = y_a_interp_exp - y_b_interp_exp
                diff_df = pd.DataFrame({
                    'x': common_x_exp,
                    f'{name_a}_normalized': y_a_interp_exp,
                    f'{name_b}_normalized': y_b_interp_exp,
                    'difference': y_diff_exp
                })
                csv_diff = diff_df.to_csv(index=False)
                st.download_button(
                    label="📥 Export Difference Data (CSV)",
                    data=csv_diff,
                    file_name=f"difference_data_{name_a}_{name_b}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
            plt.close(fig)

    st.markdown('</div>', unsafe_allow_html=True)


@st.fragment
def render_markers_plot_fragment(spectra, selected_offset_step, selected_fill,
                                  selected_normalized, selected_use_offset, selected_yl,
                                  cached, x_ranges, show_values, show_preview, is_region_mode):
    fig_markers = create_spectral_markers_plot(
        spectra, cached['x_label'], selected_yl,
        selected_offset_step, selected_fill, selected_normalized,
        selected_use_offset, x_ranges, cached['subtract_min_intensity'],
        cached['fill_alpha'], cached['show_grid'], cached['line_width'],
        cached['fig_width'], cached['fig_height'],
        cached['legend_fontsize'], cached['legend_position'], cached['legend_offset'],
        st.session_state.spectral_markers,
        st.session_state.spectral_markers_preview_position,
        st.session_state.spectral_markers_preview_width,
        show_values,
        is_region_mode,
        show_preview
    )
    st.pyplot(fig_markers)
    buf = BytesIO()
    fig_markers.savefig(buf, format='png', dpi=600, bbox_inches='tight')
    buf.seek(0)
    b64 = base64.b64encode(buf.getvalue()).decode()
    st.markdown(f"""
    <div style="text-align: center; margin-top: 0.5rem; margin-bottom: 0.5rem;">
        <a href="data:image/png;base64,{b64}" download="spectral_markers_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png">
            <button style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                           color: white; border: none; border-radius: 8px; 
                           padding: 0.4rem 1rem; cursor: pointer; font-size: 0.9rem;">
                📥 Download Plot with Markers (PNG, 600 dpi)
            </button>
        </a>
    </div>
    """, unsafe_allow_html=True)
    plt.close(fig_markers)


@st.fragment
def render_markers_tab(cached, filtered_spectra):
    st.markdown('<div class="scientific-card">', unsafe_allow_html=True)
    st.subheader("📏 Spectral Markers")
    st.markdown("*Add vertical lines or regions to track spectral features across different conditions*")

    if not filtered_spectra:
        st.warning("⚠️ No spectra loaded. Please load spectra in the sidebar first.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    x_ranges = cached['x_ranges']
    normalized_spectra = prepare_marker_spectra(
        filtered_spectra, cached['norm_method'], cached['norm_range'], x_ranges, cached['subtract_min_intensity']
    )

    viz_configs = [
        (filtered_spectra, 0, False, False, False, cached['y_label']),
        (normalized_spectra, 0, False, True, False, f"Normalized {cached['y_label']}"),
        (filtered_spectra, cached['raw_offset_step'], False, False, True, cached['y_label']),
        (normalized_spectra, cached['norm_offset_step'], cached['fill_area'], True, True, f"Normalized {cached['y_label']}")
    ]

    plot_labels = [
        "1. Raw Spectra (No Offset)",
        "2. Normalized Spectra (No Offset)",
        "3. Raw Spectra (With Offset)",
        "4. Normalized Spectra (With Offset)"
    ]

    st.markdown("#### Select plot for marker placement")
    selected_plot_idx = st.radio(
        "Choose a plot type:",
        options=range(len(plot_labels)),
        format_func=lambda x: plot_labels[x],
        index=st.session_state.spectral_markers_selected_plot,
        key="markers_plot_select"
    )
    st.session_state.spectral_markers_selected_plot = selected_plot_idx

    selected_spectra, selected_offset_step, selected_fill, selected_normalized, selected_use_offset, selected_yl = viz_configs[selected_plot_idx]

    all_x = []
    for spec in selected_spectra.values():
        all_x.extend(spec['data']['x'].values)
    if not all_x:
        st.warning("No data available in selected spectra")
        st.markdown('</div>', unsafe_allow_html=True)
        return
    global_min_x = float(np.min(all_x))
    global_max_x = float(np.max(all_x))

    pending_idx = st.session_state.pending_marker_index
    pending_line = None
    if pending_idx is not None and 0 <= pending_idx < len(st.session_state.spectral_markers):
        candidate = st.session_state.spectral_markers[pending_idx]
        if candidate.get('pending', False):
            pending_line = candidate

    st.markdown("---")
    st.markdown("#### ✏️ Add New Marker")

    if pending_line is None:
        st.info("📍 **Step 1: Add a vertical line** — move the slider to preview the position, then click **Add Line**.")
        col1, col2 = st.columns(2)
        with col1:
            marker_position = st.slider(
                "Line position (X value)",
                min_value=global_min_x, max_value=global_max_x,
                value=(global_min_x + global_max_x) / 2,
                step=(global_max_x - global_min_x) / 500,
                key="marker_position_slider"
            )
            st.session_state.spectral_markers_preview_position = marker_position
            st.session_state.spectral_markers_preview_width = 0
        with col2:
            marker_color = st.color_picker(
                "Marker color",
                value=st.session_state.spectral_markers_temp_color,
                key="marker_color_picker"
            )
            st.session_state.spectral_markers_temp_color = marker_color
        marker_name = st.text_input(
            "Marker name (optional)",
            value=st.session_state.spectral_markers_temp_name,
            placeholder="e.g., I, Peak 1, Marker A",
            key="marker_name_input"
        )
        st.session_state.spectral_markers_temp_name = marker_name

        if st.button("➕ Add Line", use_container_width=True, key="add_line_btn"):
            new_marker = {
                'type': 'line',
                'position': marker_position,
                'width': 0,
                'name': marker_name if marker_name else "",
                'color': marker_color,
                'pending': True
            }
            st.session_state.spectral_markers.append(new_marker)
            st.session_state.pending_marker_index = len(st.session_state.spectral_markers) - 1
            st.session_state.spectral_markers_temp_name = ""
            st.session_state.spectral_markers_update_needed = True
            st.rerun(scope="fragment")

        if st.session_state.spectral_markers:
            confirmed_count = len([m for m in st.session_state.spectral_markers if not m.get('pending', False)])
            st.info(f"ℹ️ You have {confirmed_count} confirmed markers.")
    else:
        st.info(f"📍 **Step 2: Expand line at {pending_line['position']:.1f} to a region** — move the slider to preview the region width.")
        region_width = st.slider(
            "Region half-width",
            min_value=0.1, max_value=(global_max_x - global_min_x) / 4,
            value=min(5.0, (global_max_x - global_min_x) / 20),
            step=0.1,
            key="region_width_slider"
        )
        st.session_state.spectral_markers_preview_position = pending_line['position']
        st.session_state.spectral_markers_preview_width = region_width

        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Confirm Region", use_container_width=True, key="confirm_region_btn"):
                idx = st.session_state.pending_marker_index
                if idx is not None and 0 <= idx < len(st.session_state.spectral_markers):
                    st.session_state.spectral_markers[idx]['type'] = 'region'
                    st.session_state.spectral_markers[idx]['width'] = region_width
                    st.session_state.spectral_markers[idx]['pending'] = False
                    st.session_state.spectral_markers_update_needed = True
                    st.session_state.spectral_markers_preview_width = 0
                    st.session_state.pending_marker_index = None
                    st.rerun(scope="fragment")
        with col2:
            if st.button("❌ Cancel Region", use_container_width=True, key="cancel_region_btn"):
                idx = st.session_state.pending_marker_index
                if idx is not None and 0 <= idx < len(st.session_state.spectral_markers):
                    st.session_state.spectral_markers[idx]['pending'] = False
                    st.session_state.spectral_markers[idx]['type'] = 'line'
                    st.session_state.spectral_markers_update_needed = True
                    st.session_state.spectral_markers_preview_width = 0
                    st.session_state.pending_marker_index = None
                    st.rerun(scope="fragment")

    st.markdown("---")
    st.markdown("#### 📊 Plot with Markers")
    st.markdown("*Preview (gray dashed) updates live as you move the slider. Confirmed markers are shown in their assigned colors.*")

    col1, col2 = st.columns(2)
    with col1:
        show_values = st.checkbox(
            "Show X values on plot",
            value=st.session_state.spectral_markers_show_values,
            key="markers_show_values"
        )
        st.session_state.spectral_markers_show_values = show_values
    with col2:
        show_preview = st.checkbox(
            "Show preview line/region (during editing)",
            value=st.session_state.spectral_markers_show_preview,
            key="markers_show_preview"
        )
        st.session_state.spectral_markers_show_preview = show_preview
        if not show_preview:
            st.caption("🔒 Preview hidden. All markers are confirmed.")

    is_region_mode = pending_line is not None
    preview_position = st.session_state.spectral_markers_preview_position
    preview_width = st.session_state.spectral_markers_preview_width

    if pending_line is not None:
        preview_position = pending_line['position']
    elif preview_position is None:
        preview_position = (global_min_x + global_max_x) / 2

    fig_markers = create_spectral_markers_plot(
        selected_spectra, cached['x_label'], selected_yl,
        selected_offset_step, selected_fill, selected_normalized,
        selected_use_offset, x_ranges, cached['subtract_min_intensity'],
        cached['fill_alpha'], cached['show_grid'], cached['line_width'],
        cached['fig_width'], cached['fig_height'],
        cached['legend_fontsize'], cached['legend_position'], cached['legend_offset'],
        st.session_state.spectral_markers,
        preview_position,
        preview_width,
        show_values,
        is_region_mode,
        show_preview
    )
    st.pyplot(fig_markers)
    buf = BytesIO()
    fig_markers.savefig(buf, format='png', dpi=600, bbox_inches='tight')
    buf.seek(0)
    b64 = base64.b64encode(buf.getvalue()).decode()
    st.markdown(f"""
    <div style="text-align: center; margin-top: 0.5rem; margin-bottom: 0.5rem;">
        <a href="data:image/png;base64,{b64}" download="spectral_markers_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png">
            <button style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                           color: white; border: none; border-radius: 8px; 
                           padding: 0.4rem 1rem; cursor: pointer; font-size: 0.9rem;">
                📥 Download Plot with Markers (PNG, 600 dpi)
            </button>
        </a>
    </div>
    """, unsafe_allow_html=True)
    plt.close(fig_markers)

    if st.session_state.spectral_markers_update_needed:
        st.session_state.spectral_markers_update_needed = False

    if st.session_state.spectral_markers:
        st.markdown("---")
        st.markdown("#### 📋 Existing Markers")
        markers_data = []
        for i, marker in enumerate(st.session_state.spectral_markers):
            if marker.get('pending', False):
                continue
            marker_type = marker['type']
            position = marker['position']
            width = marker['width'] if marker_type == 'region' else '-'
            name = marker['name'] if marker['name'] else ''
            color = marker['color']
            markers_data.append({
                '#': i + 1, 'Name': name, 'Type': marker_type.capitalize(),
                'Position': f"{position:.1f}",
                'Width': f"{width:.1f}" if width != '-' else '-',
                'Color': color, 'index': i
            })
        if markers_data:
            df_markers = pd.DataFrame(markers_data)
            with st.container():
                for idx, row in df_markers.iterrows():
                    col1, col2, col3, col4, col5, col6, col7 = st.columns([1, 1.5, 1, 1, 1.2, 0.8, 0.8])
                    with col1:
                        st.write(f"**{row['#']}**")
                    with col2:
                        st.write(row['Name'] if row['Name'] else "—")
                    with col3:
                        st.write(row['Type'])
                    with col4:
                        st.write(row['Position'])
                    with col5:
                        st.write(row['Width'])
                    with col6:
                        st.markdown(f"<div style='width:20px;height:20px;background-color:{row['Color']};border:1px solid #ccc;border-radius:3px;'></div>", unsafe_allow_html=True)
                    with col7:
                        if st.button("🗑️", key=f"delete_marker_{row['index']}"):
                            st.session_state.spectral_markers.pop(row['index'])
                            st.session_state.pending_marker_index = None
                            st.session_state.spectral_markers_update_needed = True
                            st.rerun(scope="fragment")
                if st.button("🗑️ Clear All Markers", use_container_width=True, key="clear_all_markers_btn"):
                    st.session_state.spectral_markers = []
                    st.session_state.spectral_markers_preview_position = None
                    st.session_state.spectral_markers_preview_width = 0
                    st.session_state.pending_marker_index = None
                    st.session_state.spectral_markers_update_needed = True
                    st.rerun(scope="fragment")
        else:
            st.info("No confirmed markers yet. Use the controls above to add lines or regions.")
    else:
        st.info("No markers added yet. Use the controls above to add lines or regions.")

    st.markdown('</div>', unsafe_allow_html=True)


@st.fragment
@st.fragment
def render_3d_tab(cached, filtered_spectra, ordered_spectra):
    st.markdown('<div class="scientific-card">', unsafe_allow_html=True)
    st.subheader("🎲 3D Visualization (Journal-Ready)")
    st.markdown("*Three-dimensional representation of spectral evolution with contour projections, waterfall ribbons, and vector export*")

    enable_3d = st.checkbox(
        "3D Graphs - Create 3D graphs",
        value=st.session_state.enable_3d_graphs,
        key="enable_3d_checkbox"
    )
    st.session_state.enable_3d_graphs = enable_3d

    if not enable_3d:
        st.info("🎲 Enable 3D graphs above to configure and generate 3D visualizations.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    st.markdown("#### 📐 3D Axis Labels")
    col1, col2, col3 = st.columns(3)
    with col1:
        graph3d_x_label = st.text_input(
            "X-axis label (Raman shift)",
            value=st.session_state.graph3d_x_label,
            key="graph3d_x_label_input"
        )
        st.session_state.graph3d_x_label = graph3d_x_label
    with col2:
        graph3d_y_label = st.text_input(
            "Y-axis label (Parameter)",
            value=st.session_state.graph3d_y_label,
            key="graph3d_y_label_input"
        )
        st.session_state.graph3d_y_label = graph3d_y_label
    with col3:
        graph3d_z_label = st.text_input(
            "Z-axis label (Intensity)",
            value=st.session_state.graph3d_z_label,
            key="graph3d_z_label_input"
        )
        st.session_state.graph3d_z_label = graph3d_z_label

    st.markdown("#### 📍 Parameter Values for Y-axis")
    st.markdown("*Assign numeric values to each spectrum for the Y-axis*")

    use_filename_values_3d = st.checkbox(
        "📄 Extract numbers from filenames for Y-axis",
        value=False,
        key="use_filename_values_3d",
        help="Automatically extract numeric values from filenames"
    )

    if use_filename_values_3d:
        for name in ordered_spectra:
            extracted_value = extract_number_from_filename(name)
            if extracted_value is not None:
                st.session_state.graph3d_params[name] = extracted_value
            elif name not in st.session_state.graph3d_params:
                st.session_state.graph3d_params[name] = 0.0

    graph3d_params_temp = {}
    for name in ordered_spectra:
        display_name = name.replace('.txt', '')
        default_value = st.session_state.graph3d_params.get(name, len(graph3d_params_temp) + 1.0)
        graph3d_params_temp[name] = st.number_input(
            f"{display_name}",
            value=default_value,
            step=0.01,
            format="%.2f",
            key=f"graph3d_{name}"
        )

    if use_filename_values_3d:
        st.markdown("#### 📋 Extracted values from filenames:")
        extracted_data = []
        for name in ordered_spectra:
            value = extract_number_from_filename(name)
            if value is not None:
                extracted_data.append({'Filename': name, 'Extracted Value': value})
            else:
                extracted_data.append({'Filename': name, 'Extracted Value': '❌ No number found'})
        st.dataframe(pd.DataFrame(extracted_data), use_container_width=True, hide_index=True)

    st.session_state.graph3d_params = graph3d_params_temp

    st.markdown("#### 🎨 Journal Style & Camera Settings")
    c_p1, c_p2, c_p3 = st.columns(3)
    with c_p1:
        if st.button("📐 Isometric (-60°, 30°)", use_container_width=True, key="cam_iso"):
            st.session_state.graph3d_azimuth = -60
            st.session_state.graph3d_elevation = 30
    with c_p2:
        if st.button("📏 Side Profile (-90°, 12°)", use_container_width=True, key="cam_side"):
            st.session_state.graph3d_azimuth = -90
            st.session_state.graph3d_elevation = 12
    with c_p3:
        if st.button("🧭 Top View (-90°, 85°)", use_container_width=True, key="cam_top"):
            st.session_state.graph3d_azimuth = -90
            st.session_state.graph3d_elevation = 85

    col1, col2 = st.columns(2)
    with col1:
        graph3d_azimuth = st.slider(
            "Azimuth (rotation)",
            min_value=-180, max_value=180,
            value=int(st.session_state.graph3d_azimuth),
            step=5,
            key="graph3d_azimuth_slider"
        )
        st.session_state.graph3d_azimuth = graph3d_azimuth
    with col2:
        graph3d_elevation = st.slider(
            "Elevation (height)",
            min_value=0, max_value=90,
            value=int(st.session_state.graph3d_elevation),
            step=5,
            key="graph3d_elevation_slider"
        )
        st.session_state.graph3d_elevation = graph3d_elevation

    c_s1, c_s2, c_s3, c_s4 = st.columns(4)
    with c_s1:
        cmap_options = ['viridis', 'inferno', 'magma', 'plasma', 'cividis', 'RdBu_r', 'coolwarm']
        cur_cmap = st.session_state.get('graph3d_colormap', st.session_state.get('heatmap_colormap', 'viridis'))
        graph3d_colormap = st.selectbox(
            "Colormap",
            options=cmap_options,
            index=cmap_options.index(cur_cmap) if cur_cmap in cmap_options else 0,
            key="graph3d_colormap_select"
        )
        st.session_state.graph3d_colormap = graph3d_colormap
    with c_s2:
        show_contour_proj = st.checkbox("2D Contour Projection", value=True, key="graph3d_contour_proj")
    with c_s3:
        surface_shade = st.checkbox("Soft Surface Shading", value=True, key="graph3d_shade")
    with c_s4:
        ribbon_alpha = st.slider("Ribbon fill alpha", 0.10, 0.80, 0.35, 0.05, key="graph3d_ribbon_alpha")

    if st.button("🚀 Create Graphs", use_container_width=True, key="create_3d_graphs_button"):
        with st.spinner("Generating 3D graphs..."):
            spectra_matrix, spectra_norm_matrix, x_grid, y_values, colors = prepare_3d_data(
                filtered_spectra, ordered_spectra, graph3d_params_temp,
                cached['x_ranges'], cached['norm_method'], cached['norm_range']
            )
            if spectra_matrix is not None and len(y_values) > 0:
                sorted_data = sorted(
                    [(y_values[i], i) for i in range(len(y_values))], key=lambda x: x[0]
                )
                sorted_indices = [item[1] for item in sorted_data]
                spectra_matrix = spectra_matrix[sorted_indices]
                spectra_norm_matrix = spectra_norm_matrix[sorted_indices]
                y_values = np.array([y_values[i] for i in sorted_indices])
                colors = [colors[i] for i in sorted_indices]
                st.session_state.graph3d_created = True
                st.session_state.graph3d_spectra_matrix = spectra_matrix
                st.session_state.graph3d_spectra_norm_matrix = spectra_norm_matrix
                st.session_state.graph3d_x_grid = x_grid
                st.session_state.graph3d_y_values = y_values
                st.session_state.graph3d_colors = colors
                st.success(f"✅ 3D graphs generated! {len(y_values)} spectra prepared.")
            else:
                st.error("❌ Failed to prepare data for 3D graphs. Check that all spectra are valid.")
                st.session_state.graph3d_created = False
        st.rerun(scope="fragment")

    def _download_3d_buttons(fig, prefix):
        c_dl1, c_dl2 = st.columns(2)
        with c_dl1:
            buf_png = BytesIO()
            fig.savefig(buf_png, format='png', dpi=600, bbox_inches='tight')
            st.download_button(
                "📥 Download PNG (600 dpi)",
                data=buf_png.getvalue(),
                file_name=f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                mime="image/png",
                use_container_width=True,
                key=f"dl_3d_png_{prefix}"
            )
        with c_dl2:
            buf_svg = BytesIO()
            fig.savefig(buf_svg, format='svg', bbox_inches='tight')
            st.download_button(
                "📥 Download Vector (SVG)",
                data=buf_svg.getvalue(),
                file_name=f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.svg",
                mime="image/svg+xml",
                use_container_width=True,
                key=f"dl_3d_svg_{prefix}"
            )

    if st.session_state.get('graph3d_created', False):
        spectra_matrix = st.session_state.get('graph3d_spectra_matrix')
        spectra_norm_matrix = st.session_state.get('graph3d_spectra_norm_matrix')
        x_grid = st.session_state.get('graph3d_x_grid')
        y_values = st.session_state.get('graph3d_y_values')
        colors = st.session_state.get('graph3d_colors')
        graph3d_x_label = st.session_state.get('graph3d_x_label', 'Raman shift (cm⁻¹)')
        graph3d_y_label = st.session_state.get('graph3d_y_label', 'Parameter')
        graph3d_z_label = st.session_state.get('graph3d_z_label', 'Intensity (a.u.)')
        graph3d_azimuth = st.session_state.get('graph3d_azimuth', -60)
        graph3d_elevation = st.session_state.get('graph3d_elevation', 30)
        graph3d_colormap = st.session_state.get('graph3d_colormap', 'viridis')

        if spectra_matrix is not None and x_grid is not None and y_values is not None:
            st.markdown("#### 1. 3D Surface + Contour Projection (Original Intensity)")
            fig_surface_orig = create_3d_surface_plot(
                x_grid, y_values, spectra_matrix,
                graph3d_x_label, graph3d_y_label, graph3d_z_label,
                graph3d_colormap, graph3d_azimuth, graph3d_elevation,
                show_grid=False,
                fig_width=cached['fig_width'] + 2, fig_height=cached['fig_height'] + 1.5,
                title="3D Surface - Original Intensity",
                show_contour_proj=show_contour_proj,
                shade=surface_shade
            )
            st.pyplot(fig_surface_orig)
            _download_3d_buttons(fig_surface_orig, "3d_surface_original")
            plt.close(fig_surface_orig)

            st.markdown("#### 2. 3D Surface + Contour Projection (Normalized Intensity)")
            fig_surface_norm = create_3d_surface_plot(
                x_grid, y_values, spectra_norm_matrix,
                graph3d_x_label, graph3d_y_label, f"Normalized {graph3d_z_label}",
                graph3d_colormap, graph3d_azimuth, graph3d_elevation,
                show_grid=False,
                fig_width=cached['fig_width'] + 2, fig_height=cached['fig_height'] + 1.5,
                title="3D Surface - Normalized Intensity",
                show_contour_proj=show_contour_proj,
                shade=surface_shade
            )
            st.pyplot(fig_surface_norm)
            _download_3d_buttons(fig_surface_norm, "3d_surface_normalized")
            plt.close(fig_surface_norm)

            st.markdown("#### 3. 3D Waterfall Ribbon (Original Intensity)")
            fig_ribbon_orig = create_3d_waterfall_ribbon_plot(
                x_grid, y_values, spectra_matrix, colors,
                graph3d_x_label, graph3d_y_label, graph3d_z_label,
                graph3d_azimuth, graph3d_elevation,
                line_width=cached['line_width'],
                fill_alpha=ribbon_alpha,
                show_grid=False,
                fig_width=cached['fig_width'] + 2, fig_height=cached['fig_height'] + 1.5,
                title="3D Waterfall Ribbon - Original Intensity"
            )
            st.pyplot(fig_ribbon_orig)
            _download_3d_buttons(fig_ribbon_orig, "3d_waterfall_ribbon_original")
            plt.close(fig_ribbon_orig)

            st.markdown("#### 4. 3D Waterfall Ribbon (Normalized Intensity)")
            fig_ribbon_norm = create_3d_waterfall_ribbon_plot(
                x_grid, y_values, spectra_norm_matrix, colors,
                graph3d_x_label, graph3d_y_label, f"Normalized {graph3d_z_label}",
                graph3d_azimuth, graph3d_elevation,
                line_width=cached['line_width'],
                fill_alpha=ribbon_alpha,
                show_grid=False,
                fig_width=cached['fig_width'] + 2, fig_height=cached['fig_height'] + 1.5,
                title="3D Waterfall Ribbon - Normalized Intensity"
            )
            st.pyplot(fig_ribbon_norm)
            _download_3d_buttons(fig_ribbon_norm, "3d_waterfall_ribbon_normalized")
            plt.close(fig_ribbon_norm)

            st.markdown("#### 5. 3D Line Plot (Original Intensity)")
            fig_line_orig = create_3d_line_plot(
                x_grid, y_values, spectra_matrix, colors,
                graph3d_x_label, graph3d_y_label, graph3d_z_label,
                graph3d_azimuth, graph3d_elevation,
                line_width=cached['line_width'], show_grid=False,
                fig_width=cached['fig_width'] + 2, fig_height=cached['fig_height'] + 1.5,
                title="3D Line Plot - Original Intensity"
            )
            st.pyplot(fig_line_orig)
            _download_3d_buttons(fig_line_orig, "3d_line_original")
            plt.close(fig_line_orig)

            st.markdown("#### 6. 3D Line Plot (Normalized Intensity)")
            fig_line_norm = create_3d_line_plot(
                x_grid, y_values, spectra_norm_matrix, colors,
                graph3d_x_label, graph3d_y_label, f"Normalized {graph3d_z_label}",
                graph3d_azimuth, graph3d_elevation,
                line_width=cached['line_width'], show_grid=False,
                fig_width=cached['fig_width'] + 2, fig_height=cached['fig_height'] + 1.5,
                title="3D Line Plot - Normalized Intensity"
            )
            st.pyplot(fig_line_norm)
            _download_3d_buttons(fig_line_norm, "3d_line_normalized")
            plt.close(fig_line_norm)

            st.markdown("---")
            st.markdown("#### 📊 3D Graph Parameters Used:")
            param_3d_df = pd.DataFrame({
                'Spectrum': [name.replace('.txt', '') for name in ordered_spectra if name in st.session_state.graph3d_params],
                graph3d_y_label: [st.session_state.graph3d_params[name] for name in ordered_spectra if name in st.session_state.graph3d_params]
            })
            st.dataframe(param_3d_df, use_container_width=True, hide_index=True)
            st.caption(f"Viewing angle: Azimuth={graph3d_azimuth}°, Elevation={graph3d_elevation}° | Colormap: {graph3d_colormap}")
        else:
            st.warning("⚠️ 3D graph data not available. Please click 'Create Graphs' above.")

    st.markdown('</div>', unsafe_allow_html=True)


@st.fragment
def render_heatmap_tab(cached, filtered_spectra, ordered_spectra):
    st.markdown('<div class="scientific-card">', unsafe_allow_html=True)
    st.subheader("🔥 Heatmap Visualization")
    st.markdown("*Spectral evolution heatmaps showing intensity distribution as function of parameter*")

    if not ordered_spectra:
        st.warning("No spectra loaded.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    st.markdown("### 📊 Heatmap Parameters")
    st.markdown("*Assign numeric values (temperature, concentration, etc.) to each spectrum for heatmap visualization*")

    heatmap_param_type = st.selectbox(
        "Parameter type",
        options=["Temperature (°C)", "Concentration (x)", "Custom"],
        index=0, key="heatmap_param_type_select"
    )
    heatmap_custom_label = ""
    if heatmap_param_type == "Custom":
        heatmap_custom_label = st.text_input("Custom parameter label", value="Parameter", key="heatmap_custom_label")

    if heatmap_param_type == "Temperature (°C)":
        heatmap_y_label = "Temperature (°C)"
    elif heatmap_param_type == "Concentration (x)":
        heatmap_y_label = "Concentration (x)"
    else:
        heatmap_y_label = heatmap_custom_label if heatmap_custom_label else "Parameter"

    st.markdown("#### Assign values to spectra:")
    use_filename_values = st.checkbox(
        "📄 Assign as the file name (extract numbers from filenames)",
        value=False,
        help="Automatically extract numeric values from filenames (e.g., '0.05.txt' → 0.05, 'temp_100.txt' → 100)"
    )

    if use_filename_values:
        for name in ordered_spectra:
            extracted_value = extract_number_from_filename(name)
            if extracted_value is not None:
                st.session_state.heatmap_params[name] = extracted_value
            elif name not in st.session_state.heatmap_params:
                st.session_state.heatmap_params[name] = 0.0

    heatmap_params_temp = {}
    for name in ordered_spectra:
        display_name = name.replace('.txt', '')
        param_key = f"heatmap_{name}"
        default_value = st.session_state.heatmap_params.get(name, len(heatmap_params_temp) + 1.0)
        heatmap_params_temp[name] = st.number_input(
            f"{display_name}", value=default_value, step=0.01, format="%.2f", key=param_key
        )

    if use_filename_values:
        st.markdown("---")
        st.markdown("#### 📋 Extracted values from filenames:")
        extracted_data = []
        for name in ordered_spectra:
            value = extract_number_from_filename(name)
            if value is not None:
                extracted_data.append({'Filename': name, 'Extracted Value': value})
            else:
                extracted_data.append({'Filename': name, 'Extracted Value': '❌ No number found'})
        extracted_df = pd.DataFrame(extracted_data)
        st.dataframe(extracted_df, use_container_width=True, hide_index=True)

    st.markdown("#### 🎨 Heatmap Settings")
    col1, col2 = st.columns(2)
    with col1:
        interpolation_options = {
            'none': 'None (discrete)',
            'bilinear': 'Bilinear (smooth)',
            'bicubic': 'Bicubic (smooth)',
            'spline16': 'Spline16 (very smooth)',
            'spline36': 'Spline36 (very smooth)',
            'gaussian': 'Gaussian (blur)',
            'lanczos': 'Lanczos (sharp)'
        }
        heatmap_interpolation = st.selectbox(
            "Interpolation method",
            options=list(interpolation_options.keys()),
            format_func=lambda x: interpolation_options[x],
            index=5, key="heatmap_interpolation_select"
        )
    with col2:
        colormap_options = {
            'viridis': 'Viridis (perceptual)',
            'plasma': 'Plasma (perceptual)',
            'inferno': 'Inferno (perceptual)',
            'magma': 'Magma (perceptual)',
            'cividis': 'Cividis (colorblind)',
            'Spectral_r': 'Spectral (rainbow)',
            'coolwarm': 'Cool-Warm (diverging)',
            'RdYlBu_r': 'Red-Yellow-Blue (diverging)',
            'jet': 'Jet (classic)',
            'turbo': 'Turbo (improved jet)'
        }
        heatmap_colormap = st.selectbox(
            "Color palette",
            options=list(colormap_options.keys()),
            format_func=lambda x: colormap_options[x],
            index=0, key="heatmap_colormap_select"
        )

    if st.button("🔄 Apply for heatmaps", use_container_width=True, key="apply_heatmap_button"):
        if use_filename_values:
            for name in ordered_spectra:
                extracted_value = extract_number_from_filename(name)
                if extracted_value is not None:
                    heatmap_params_temp[name] = extracted_value
        st.session_state.heatmap_params = heatmap_params_temp
        st.session_state.heatmap_param_type = heatmap_param_type
        st.session_state.heatmap_interpolation = heatmap_interpolation
        st.session_state.heatmap_colormap = heatmap_colormap
        st.session_state.heatmap_y_label = heatmap_y_label
        st.session_state.heatmap_applied = True
        st.session_state.heatmap_ordered_names = ordered_spectra
        st.session_state.heatmap_x_ranges = cached['x_ranges']

        spectra_matrix, spectra_norm_matrix, x_grid, y_values = prepare_heatmap_data(
            filtered_spectra, ordered_spectra, heatmap_params_temp,
            cached['norm_method'], cached['norm_range'], cached['x_ranges']
        )
        if spectra_matrix is not None and len(y_values) > 0:
            sorted_data = sorted(
                [(y_values[i], i) for i in range(len(y_values))], key=lambda x: x[0]
            )
            sorted_indices = [item[1] for item in sorted_data]
            spectra_matrix = spectra_matrix[sorted_indices]
            spectra_norm_matrix = spectra_norm_matrix[sorted_indices]
            y_values = np.array([y_values[i] for i in sorted_indices])
            st.session_state.heatmap_spectra_matrix = spectra_matrix
            st.session_state.heatmap_spectra_norm_matrix = spectra_norm_matrix
            st.session_state.heatmap_y_values = y_values
        if spectra_matrix is not None:
            st.session_state.heatmap_spectra_matrix = spectra_matrix
            st.session_state.heatmap_spectra_norm_matrix = spectra_norm_matrix
            st.session_state.heatmap_x_grid = x_grid
            st.session_state.heatmap_y_values = y_values
            st.success(f"✅ Heatmap data prepared! {len(y_values)} spectra with {len(x_grid)} points each.")
        else:
            st.error("❌ Failed to prepare heatmap data. Check that all spectra are valid.")
            st.session_state.heatmap_applied = False
        st.rerun(scope="fragment")

    if st.session_state.get('heatmap_applied', False):
        st.markdown('<div class="separator">═══════════════════════════════════════════════════</div>', unsafe_allow_html=True)
        st.markdown("### 🔥 Heatmap Visualization")

        spectra_matrix = st.session_state.get('heatmap_spectra_matrix')
        spectra_norm_matrix = st.session_state.get('heatmap_spectra_norm_matrix')
        x_grid = st.session_state.get('heatmap_x_grid')
        y_values = st.session_state.get('heatmap_y_values')
        heatmap_y_label = st.session_state.get('heatmap_y_label', 'Parameter')
        heatmap_interpolation = st.session_state.get('heatmap_interpolation', 'gaussian')
        heatmap_colormap = st.session_state.get('heatmap_colormap', 'viridis')

        if spectra_matrix is not None and x_grid is not None and y_values is not None:
            min_val = np.min(spectra_matrix[spectra_matrix > 0]) if np.any(spectra_matrix > 0) else 1
            max_val = np.max(spectra_matrix)
            use_log = (max_val / min_val) > 100 if min_val > 0 else False

            fig_heatmap = create_heatmap(
                spectra_matrix, x_grid, y_values,
                cached['x_label'], heatmap_y_label, "Intensity (a.u.)",
                heatmap_colormap, heatmap_interpolation,
                f"Intensity Heatmap: {heatmap_y_label} vs Raman shift",
                fig_width=12, fig_height=8, log_scale=use_log
            )
            st.pyplot(fig_heatmap)
            buf = BytesIO()
            fig_heatmap.savefig(buf, format='png', dpi=600, bbox_inches='tight')
            buf.seek(0)
            b64 = base64.b64encode(buf.getvalue()).decode()
            st.markdown(f"""
            <div style="text-align: center; margin-top: 0rem; margin-bottom: 1rem;">
                <a href="data:image/png;base64,{b64}" download="heatmap_intensity_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png">
                    <button style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                                   color: white; border: none; border-radius: 8px; 
                                   padding: 0.3rem 0.8rem; cursor: pointer; font-size: 0.8rem;">
                        📥 Download Heatmap (Intensity) (PNG, 600 dpi)
                    </button>
                </a>
            </div>
            """, unsafe_allow_html=True)
            plt.close(fig_heatmap)

            fig_heatmap_norm = create_heatmap(
                spectra_norm_matrix, x_grid, y_values,
                cached['x_label'], heatmap_y_label, "Normalized Intensity (a.u.)",
                heatmap_colormap, heatmap_interpolation,
                f"Normalized Intensity Heatmap: {heatmap_y_label} vs Raman shift",
                fig_width=12, fig_height=8, log_scale=True
            )
            st.pyplot(fig_heatmap_norm)
            buf = BytesIO()
            fig_heatmap_norm.savefig(buf, format='png', dpi=600, bbox_inches='tight')
            buf.seek(0)
            b64 = base64.b64encode(buf.getvalue()).decode()
            st.markdown(f"""
            <div style="text-align: center; margin-top: 0rem; margin-bottom: 1rem;">
                <a href="data:image/png;base64,{b64}" download="heatmap_normalized_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png">
                    <button style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                                   color: white; border: none; border-radius: 8px; 
                                   padding: 0.3rem 0.8rem; cursor: pointer; font-size: 0.8rem;">
                        📥 Download Heatmap (Normalized) (PNG, 600 dpi)
                    </button>
                </a>
            </div>
            """, unsafe_allow_html=True)
            plt.close(fig_heatmap_norm)

            st.markdown("#### 📊 Heatmap Parameters Used:")
            param_df = pd.DataFrame({
                'Spectrum': [name.replace('.txt', '') for name in st.session_state.heatmap_ordered_names if name in st.session_state.heatmap_params],
                heatmap_y_label: [st.session_state.heatmap_params[name] for name in st.session_state.heatmap_ordered_names if name in st.session_state.heatmap_params]
            })
            st.dataframe(param_df, use_container_width=True)
            st.caption(f"Interpolation: {heatmap_interpolation} | Colormap: {heatmap_colormap} | Log scale: {'Yes' if use_log else 'No'} for intensity, Yes for normalized")
        else:
            st.warning("⚠️ Heatmap data not available. Please click 'Apply for heatmaps' above.")

    st.markdown('</div>', unsafe_allow_html=True)


# ============================ VOIGT FIT TAB ============================

@st.fragment
def render_voigt_fit_tab(cached, filtered_spectra, ordered_spectra):
    st.markdown('<div class="scientific-card">', unsafe_allow_html=True)
    st.subheader("🧪 Voigt Fitting (Peak Decomposition)")
    st.markdown("*Fit a single spectrum with Voigt/PseudoVoigt/Gaussian/Lorentzian profiles. "
                "Configure parameters first — nothing is computed until you press Apply.*")

    if not ordered_spectra or not filtered_spectra:
        st.warning("⚠️ No spectra loaded. Please upload spectra in the sidebar.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    draft = st.session_state.voigt_fit_draft

    col1, col2 = st.columns(2)
    with col1:
        default_idx = 0
        if draft.get('spectrum_name') in ordered_spectra:
            default_idx = ordered_spectra.index(draft['spectrum_name'])
        spectrum_name = st.selectbox(
            "Select spectrum to fit",
            options=ordered_spectra,
            index=default_idx,
            format_func=lambda x: x.replace('.txt', ''),
            key="voigt_spectrum_select"
        )
    with col2:
        mode_options = ["Raw (after preprocessing)", "Normalized (global norm_method)"]
        default_mode_idx = mode_options.index(draft.get('mode', mode_options[0])) if draft.get('mode') in mode_options else 0
        mode = st.radio(
            "Data mode",
            options=mode_options,
            index=default_mode_idx,
            key="voigt_mode_select",
            horizontal=True
        )

    spec = filtered_spectra.get(spectrum_name)
    if spec is None:
        st.error("Selected spectrum not found.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    x_full = spec['data']['x'].values
    y_raw = spec['data']['y'].values

    if mode.startswith("Normalized"):
        y_base = normalize_spectrum(
            x_full, y_raw, cached['norm_method'], cached['norm_range'], cached['x_ranges']
        )
        norm_descr = f"Global normalization: {cached['norm_method']}"
    else:
        y_base = y_raw
        norm_descr = "Raw intensity (preprocessing applied, no normalization)"
    st.caption(f"ℹ️ {norm_descr}")

    st.markdown("---")
    st.markdown("#### ⚙️ Fit Parameters")

    col1, col2, col3 = st.columns(3)
    with col1:
        profile_options = ['Voigt', 'PseudoVoigt', 'Gaussian', 'Lorentzian']
        default_profile_idx = profile_options.index(draft.get('profile_type', 'Voigt')) if draft.get('profile_type') in profile_options else 0
        profile_type = st.selectbox(
            "Profile type",
            options=profile_options,
            index=default_profile_idx,
            key="voigt_profile_type"
        )
        threshold = st.number_input(
            "Peak detection threshold (min height)",
            min_value=0.0, value=float(draft.get('threshold', 0.25)), step=0.01, format="%.4f",
            key="voigt_threshold"
        )
        min_height = st.number_input(
            "Minimum peak height (keep peaks above)",
            min_value=0.0, value=float(draft.get('min_height', 2.0)), step=0.1, format="%.3f",
            key="voigt_min_height"
        )
    with col2:
        min_dist = st.number_input(
            "Min distance between peaks (points)",
            min_value=1, value=int(draft.get('min_dist', 2)), step=1,
            key="voigt_min_dist"
        )
        prominence_value = st.number_input(
            "Prominence (0 = auto)",
            min_value=0.0, value=float(draft.get('prominence') or 0.0), step=0.01, format="%.3f",
            key="voigt_prominence"
        )
        prominence = None if prominence_value <= 0 else prominence_value
        center_vary = st.number_input(
            "Center variation (±)",
            min_value=0.0, value=float(draft.get('center_vary', 5.0)), step=0.5,
            key="voigt_center_vary"
        )
    with col3:
        max_iterations = st.number_input(
            "Max residual-add iterations",
            min_value=0, max_value=20, value=int(draft.get('max_iterations', 5)), step=1,
            key="voigt_max_iter"
        )
        reduce_factor_default = draft.get('reduce_data_points_factor', None)
        reduce_factor = st.number_input(
            "Reduce data points factor (0 = no reduction)",
            min_value=0, max_value=100, value=int(reduce_factor_default) if reduce_factor_default else 0, step=1,
            key="voigt_reduce_factor"
        )
        reduce_factor = None if reduce_factor == 0 else reduce_factor
        fit_method = st.selectbox(
            "Fit method",
            options=['leastsq', 'least_squares', 'nelder'],
            index=['leastsq', 'least_squares', 'nelder'].index(draft.get('fit_method', 'leastsq')) if draft.get('fit_method', 'leastsq') in ['leastsq', 'least_squares', 'nelder'] else 0,
            key="voigt_fit_method"
        )

    st.markdown("#### 📏 Fit Range")
    use_global_x_ranges = st.checkbox(
        "Use global x_ranges from sidebar",
        value=bool(draft.get('use_global_x_ranges', False)),
        key="voigt_use_global_xranges"
    )
    fit_left = None
    fit_right = None
    if not use_global_x_ranges:
        xmin = float(np.min(x_full))
        xmax = float(np.max(x_full))
        col1, col2 = st.columns(2)
        with col1:
            left_default = draft.get('fit_range_left') if draft.get('fit_range_left') is not None else xmin
            fit_left = st.slider(
                "Fit range: left",
                min_value=xmin, max_value=xmax,
                value=float(np.clip(left_default, xmin, xmax)),
                step=(xmax - xmin) / 500,
                key="voigt_fit_left"
            )
        with col2:
            right_default = draft.get('fit_range_right') if draft.get('fit_range_right') is not None else xmax
            fit_right = st.slider(
                "Fit range: right",
                min_value=xmin, max_value=xmax,
                value=float(np.clip(right_default, xmin, xmax)),
                step=(xmax - xmin) / 500,
                key="voigt_fit_right"
            )
        if fit_left >= fit_right:
            st.warning("⚠️ Left boundary must be < right boundary")

    st.markdown("#### ➕ Baseline component in fit (optional)")
    add_baseline_component = st.checkbox(
        "Add baseline component to model",
        value=bool(draft.get('add_baseline_component', False)),
        key="voigt_add_baseline"
    )
    baseline_component_type = draft.get('baseline_component_type', 'Constant')
    baseline_poly_order = int(draft.get('baseline_poly_order', 1))
    if add_baseline_component:
        bct_options = ['Constant', 'Linear', 'Polynomial']
        bct_idx = bct_options.index(baseline_component_type) if baseline_component_type in bct_options else 0
        baseline_component_type = st.selectbox(
            "Baseline component type",
            options=bct_options,
            index=bct_idx,
            key="voigt_baseline_component_type"
        )
        if baseline_component_type == 'Polynomial':
            baseline_poly_order = st.number_input(
                "Polynomial order",
                min_value=1, max_value=10,
                value=baseline_poly_order,
                step=1,
                key="voigt_baseline_poly_order"
            )

    verbose = st.checkbox(
        "Verbose output (fit log)",
        value=bool(draft.get('verbose', True)),
        key="voigt_verbose"
    )

    st.markdown("---")
    colA, colB = st.columns(2)
    with colA:
        apply_clicked = st.button("🚀 Apply Fit", use_container_width=True, key="voigt_apply_btn")
    with colB:
        clear_clicked = st.button("🗑️ Clear Result", use_container_width=True, key="voigt_clear_btn")

    if clear_clicked:
        st.session_state.voigt_fit_result = None
        st.session_state.voigt_fit_result_for = None
        st.success("Result cleared.")
        st.rerun(scope="fragment")

    st.session_state.voigt_fit_draft = {
        'spectrum_name': spectrum_name,
        'mode': mode,
        'profile_type': profile_type,
        'threshold': threshold,
        'min_height': min_height,
        'min_dist': min_dist,
        'prominence': prominence,
        'center_vary': center_vary,
        'max_iterations': max_iterations,
        'reduce_data_points_factor': reduce_factor,
        'fit_method': fit_method,
        'use_global_x_ranges': use_global_x_ranges,
        'fit_range_left': fit_left,
        'fit_range_right': fit_right,
        'add_baseline_component': add_baseline_component,
        'baseline_component_type': baseline_component_type,
        'baseline_poly_order': baseline_poly_order,
        'verbose': verbose,
    }

    if apply_clicked:
        if use_global_x_ranges and cached['x_ranges'] and len(cached['x_ranges']) > 0:
            rs = min(s for s, e in cached['x_ranges'])
            re_ = max(e for s, e in cached['x_ranges'])
        elif not use_global_x_ranges and fit_left is not None and fit_right is not None:
            rs, re_ = fit_left, fit_right
        else:
            rs, re_ = float(np.min(x_full)), float(np.max(x_full))

        if rs >= re_:
            st.error("Invalid fit range.")
        else:
            mask = (x_full >= rs) & (x_full <= re_)
            if not np.any(mask):
                st.error("No data points in the selected range.")
            else:
                xs_fit_range = x_full[mask]
                ys_fit_range = y_base[mask]
                progress_placeholder = st.empty()
                progress_bar = progress_placeholder.progress(0.0, text="Fitting...")

                def _progress_cb(iteration, total):
                    frac = float(iteration) / float(max(1, total))
                    progress_bar.progress(min(1.0, frac), text=f"Residual iteration {iteration}/{total}")

                with st.spinner("Fitting Voigt profiles..."):
                    result, err = fit_voigts_single(
                        xs_fit_range, ys_fit_range,
                        st.session_state.voigt_fit_draft,
                        progress_callback=_progress_cb,
                        verbose=verbose
                    )
                progress_bar.progress(1.0, text="Done")
                if err is not None or result is None:
                    st.error(f"Fit failed: {err}")
                else:
                    components_df = _extract_components_table(result, profile_type, xs_fit_range, ys_fit_range)
                    st.session_state.voigt_fit_result = {
                        'spectrum_name': spectrum_name,
                        'mode': mode,
                        'profile_type': profile_type,
                        'params': dict(st.session_state.voigt_fit_draft),
                        'xs': xs_fit_range,
                        'ys': ys_fit_range,
                        'best_fit': result.best_fit,
                        'result_obj': result,
                        'components_df': components_df,
                        'fit_report': result.fit_report() if verbose else "",
                        'fit_range': (rs, re_),
                        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    }
                    st.session_state.voigt_fit_result_for = (spectrum_name, mode)
                    st.success(f"✅ Fit complete! {len(components_df)} component(s) found.")
                st.rerun(scope="fragment")

    stored = st.session_state.voigt_fit_result
    stored_for = st.session_state.voigt_fit_result_for
    if stored is not None and stored_for == (spectrum_name, mode):
        st.markdown("---")
        st.subheader("📊 Fit Results")
        result_obj = stored['result_obj']
        xs_plot = stored['xs']
        ys_plot = stored['ys']
        components_df = stored['components_df']
        profile_used = stored['profile_type']

        fig_fit = plot_fit_results_streamlit(
            xs_plot, ys_plot, result_obj,
            title=f"Voigt Decomposition: {spectrum_name.replace('.txt', '')} ({mode})",
            components_df=components_df,
            residuals=True
        )
        st.pyplot(fig_fit)
        buf = BytesIO()
        fig_fit.savefig(buf, format='png', dpi=600, bbox_inches='tight')
        buf.seek(0)
        b64 = base64.b64encode(buf.getvalue()).decode()
        st.markdown(f"""
        <div style="text-align: center; margin-top: 0.5rem; margin-bottom: 1rem;">
            <a href="data:image/png;base64,{b64}" download="voigt_fit_{spectrum_name.replace('.txt','')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png">
                <button style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                               color: white; border: none; border-radius: 8px; 
                               padding: 0.4rem 1rem; cursor: pointer; font-size: 0.9rem;">
                    📥 Download Fit Plot (PNG, 600 dpi)
                </button>
            </a>
        </div>
        """, unsafe_allow_html=True)
        plt.close(fig_fit)

        st.markdown("#### 📋 Component Parameters")
        if not components_df.empty:
            display_df = components_df.copy()
            st.dataframe(display_df, use_container_width=True, hide_index=True)
            csv_components = display_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Components (CSV)",
                data=csv_components,
                file_name=f"voigt_components_{spectrum_name.replace('.txt','')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        else:
            st.info("No components extracted.")

        st.markdown("#### 📈 Fit Quality Metrics")
        try:
            redchi = float(result_obj.redchi)
        except Exception:
            redchi = np.nan
        try:
            chisqr = float(result_obj.chisqr)
        except Exception:
            chisqr = np.nan
        try:
            aic = float(result_obj.aic)
            bic = float(result_obj.bic)
        except Exception:
            aic = np.nan
            bic = np.nan
        try:
            ss_res = np.sum((ys_plot - result_obj.best_fit) ** 2)
            ss_tot = np.sum((ys_plot - np.mean(ys_plot)) ** 2)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        except Exception:
            r2 = np.nan
        n_data = len(xs_plot)
        n_params = len([p for p in result_obj.params.values() if p.vary])
        dof = max(1, n_data - n_params)

        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            st.metric("Reduced χ²", f"{redchi:.6g}")
        with m2:
            st.metric("χ²", f"{chisqr:.6g}")
        with m3:
            st.metric("R²", f"{r2:.6f}")
        with m4:
            st.metric("AIC", f"{aic:.4g}")
        with m5:
            st.metric("BIC", f"{bic:.4g}")
        st.caption(f"N points: {n_data} | Parameters (varying): {n_params} | DOF: {dof} | Fit range: {stored['fit_range'][0]:.2f} – {stored['fit_range'][1]:.2f}")

        if stored.get('fit_report'):
            with st.expander("🧾 Full fit report (lmfit)"):
                st.code(stored['fit_report'], language="text")

        st.caption(f"Result computed at {stored['timestamp']} | Profile: {profile_used}")
    elif stored is not None and stored_for != (spectrum_name, mode):
        st.info("ℹ️ A previous fit result exists for a different spectrum/mode. Press **Apply Fit** to recompute for the current selection, or **Clear Result** to remove it.")
    else:
        st.info("ℹ️ Configure parameters above and press **Apply Fit** to compute the fit.")

    st.markdown('</div>', unsafe_allow_html=True)

@st.fragment
def render_derivative_tab(cached, filtered_spectra, ordered_spectra):
    st.markdown('<div class="scientific-card">', unsafe_allow_html=True)
    st.subheader("📉 Derivative Spectroscopy (1st & 2nd Derivatives)")
    st.markdown("*Reveal hidden shoulders and overlapping peaks using Savitzky–Golay derivatives*")

    if not ordered_spectra or not filtered_spectra:
        st.warning("⚠️ No spectra loaded. Please upload spectra in the sidebar.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    col1, col2 = st.columns(2)
    with col1:
        spec_name = st.selectbox(
            "Select spectrum",
            options=ordered_spectra,
            format_func=lambda x: x.replace('.txt', ''),
            key="deriv_spec_select"
        )
    with col2:
        data_mode = st.radio(
            "Intensity mode",
            options=["Raw (after preprocessing)", "Normalized"],
            horizontal=True,
            key="deriv_data_mode"
        )

    spec = filtered_spectra[spec_name]
    x = spec['data']['x'].values
    y = spec['data']['y'].values
    if data_mode == "Normalized":
        y = normalize_spectrum(x, y, cached['norm_method'], cached['norm_range'], cached['x_ranges'])
        y_lbl = f"Normalized {cached['y_label']}"
    else:
        y_lbl = cached['y_label']

    # Применяем диапазон X, если задан один диапазон
    x_ranges = cached.get('x_ranges')
    if x_ranges and len(x_ranges) > 0:
        x_min_r = min(s for s, _ in x_ranges)
        x_max_r = max(e for _, e in x_ranges)
        mask_r = (x >= x_min_r) & (x <= x_max_r)
        if np.any(mask_r):
            x, y = x[mask_r], y[mask_r]

    st.markdown("#### ⚙️ Savitzky–Golay Derivative Settings")
    c1, c2, c3 = st.columns(3)
    with c1:
        wl = st.slider("Window length (odd)", min_value=5, max_value=51, value=15, step=2, key="deriv_wl")
    with c2:
        po = st.slider("Polynomial order", min_value=2, max_value=6, value=3, step=1, key="deriv_po")
    with c3:
        prom_pct = st.slider("Hidden peak sensitivity (%)", min_value=1.0, max_value=50.0, value=10.0, step=1.0,
                             help="Minimum prominence of -d²I/dx² peaks as % of max", key="deriv_prom")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        show_d1 = st.checkbox("Show 1st derivative", value=True, key="deriv_show_d1")
    with c2:
        show_d2 = st.checkbox("Show 2nd derivative", value=True, key="deriv_show_d2")
    with c3:
        invert_d2 = st.checkbox("Invert 2nd deriv (-d²I/dx²)", value=True,
                                help="Peaks point UP, matching the original spectrum", key="deriv_invert_d2")
    with c4:
        mark_peaks = st.checkbox("Mark hidden peaks", value=True, key="deriv_mark_peaks")

    deriv_cmap = st.selectbox(
        "Thermal color scale",
        options=['coolwarm', 'RdBu_r', 'seismic', 'bwr', 'PiYG', 'Spectral_r'],
        index=0, key="deriv_cmap_sel"
    )
    marker_count = 120

    if not show_d1 and not show_d2:
        st.info("Enable at least 1st or 2nd derivative to display the analysis.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    d1, d2 = compute_derivatives(x, y, window_length=wl, polyorder=po)

    fig_deriv, detected_pos = create_derivative_plot(
        x, y, d1, d2, spec_name.replace('.txt', ''), spec['color'],
        cached['x_label'], y_lbl,
        show_d1=show_d1, show_d2=show_d2, invert_d2=invert_d2,
        mark_hidden_peaks=mark_peaks, peak_prominence_pct=prom_pct,
        cmap_name=deriv_cmap, marker_count=marker_count,
        fig_width=max(cached['fig_width'], 9),
        fig_height=max(cached['fig_height'] * 2.0, 7),
        line_width=cached['line_width'],
        show_grid=cached['show_grid']
    )
    st.pyplot(fig_deriv)

    if len(detected_pos) > 0:
        st.success(f"🎯 Detected {len(detected_pos)} candidate peak center(s) from 2nd derivative: "
                   + ", ".join([f"{p:.1f}" for p in detected_pos]))

    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        buf = BytesIO()
        fig_deriv.savefig(buf, format='png', dpi=600, bbox_inches='tight')
        buf.seek(0)
        st.download_button(
            label="📥 Download Derivative Plot (PNG, 600 dpi)",
            data=buf.getvalue(),
            file_name=f"derivatives_{spec_name.replace('.txt', '')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
            mime="image/png",
            use_container_width=True
        )
    with col_dl2:
        df_deriv = pd.DataFrame({'x': x, 'y': y, 'd1_dy_dx': d1, 'd2_d2y_dx2': d2})
        st.download_button(
            label="📥 Export Derivatives Data (CSV)",
            data=df_deriv.to_csv(index=False),
            file_name=f"derivatives_{spec_name.replace('.txt', '')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )

    plt.close(fig_deriv)
    st.markdown('</div>', unsafe_allow_html=True)

# ============================ PUBLICATION MAPS & 2D-COS ============================

def create_contour_marginal_plot(spectra_matrix, x_grid, y_values, x_label, y_label,
                                 z_label, colormap='viridis', n_levels=20,
                                 show_isolines=True, diff_mode=False,
                                 slice_x=None, fig_width=10, fig_height=7.5):
    from matplotlib.gridspec import GridSpec

    data = np.array(spectra_matrix, dtype=float)
    if diff_mode:
        data = data - data[0:1, :]
        z_label = f"Δ {z_label}"
        max_abs = float(np.nanmax(np.abs(data))) if data.size else 1.0
        if max_abs == 0 or not np.isfinite(max_abs):
            max_abs = 1.0
        vmin, vmax = -max_abs, max_abs
    else:
        vmin = float(np.nanmin(data)) if data.size else 0.0
        vmax = float(np.nanmax(data)) if data.size else 1.0
        if vmin == vmax:
            vmax = vmin + 1.0

    levels = np.linspace(vmin, vmax, int(n_levels))

    fig = plt.figure(figsize=(fig_width, fig_height), facecolor='white')
    gs = GridSpec(
        2, 3, figure=fig,
        width_ratios=[4.0, 1.3, 0.22],
        height_ratios=[1.3, 4.0],
        hspace=0.06, wspace=0.06
    )

    ax_top = fig.add_subplot(gs[0, 0])
    ax_main = fig.add_subplot(gs[1, 0], sharex=ax_top)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax_main)
    cax = fig.add_subplot(gs[1, 2])

    # 1. Основная контурная карта
    X_mesh, Y_mesh = np.meshgrid(x_grid, y_values)
    cf = ax_main.contourf(X_mesh, Y_mesh, data, levels=levels, cmap=colormap, extend='both')
    if show_isolines:
        ax_main.contour(X_mesh, Y_mesh, data, levels=levels[::2],
                        colors='#1a252f', linewidths=0.45, alpha=0.45)

    ax_main.set_xlabel(x_label, fontsize=11, fontweight='bold')
    ax_main.set_ylabel(y_label, fontsize=11, fontweight='bold')
    ax_main.tick_params(direction='in', length=5, width=1.0)

    # 2. Верхняя панель: первый и последний спектры (для привязки к пикам)
    ax_top.plot(x_grid, spectra_matrix[0], color='#2980b9', lw=1.2,
                label=f"{y_values[0]:g}")
    ax_top.plot(x_grid, spectra_matrix[-1], color='#c0392b', lw=1.2,
                label=f"{y_values[-1]:g}")
    ax_top.fill_between(x_grid, np.min(spectra_matrix[0]), spectra_matrix[0],
                        color='#2980b9', alpha=0.10)
    ax_top.set_ylabel("I (a.u.)", fontsize=9, fontweight='bold')
    ax_top.legend(loc='upper right', fontsize=8, frameon=True, edgecolor='#1a252f', title=y_label, title_fontsize=7.5)
    ax_top.tick_params(direction='in', length=4, width=0.9, labelbottom=False)
    ax_top.grid(True, alpha=0.25, linestyle='--')

    # 3. Правая панель: срез интенсивности вдоль параметра на выбранном X
    if slice_x is None:
        slice_idx = int(np.argmax(np.nanmax(np.abs(data), axis=0)))
        slice_x = float(x_grid[slice_idx])
    else:
        slice_idx = int(np.argmin(np.abs(x_grid - slice_x)))
        slice_x = float(x_grid[slice_idx])

    slice_vals = data[:, slice_idx]
    ax_main.axvline(slice_x, color='#ffffff' if not diff_mode else '#1a252f',
                    linestyle='--', linewidth=1.1, alpha=0.85)
    ax_top.axvline(slice_x, color='#2c3e50', linestyle='--', linewidth=0.9, alpha=0.6)

    ax_right.plot(slice_vals, y_values, color='#c0392b', lw=1.5, marker='o',
                  markersize=4, markerfacecolor='white', markeredgewidth=1.1)
    if diff_mode:
        ax_right.axvline(0, color='#2c3e50', linestyle=':', lw=0.9, alpha=0.7)
    ax_right.set_xlabel(f"Slice @ {slice_x:.1f}", fontsize=9, fontweight='bold')
    ax_right.tick_params(direction='in', length=4, width=0.9, labelleft=False)
    ax_right.grid(True, alpha=0.25, linestyle='--')

    # 4. Colorbar
    cbar = fig.colorbar(cf, cax=cax)
    cbar.set_label(z_label, fontsize=10, fontweight='bold')
    cbar.ax.tick_params(labelsize=8.5, direction='in', length=3)

    # Метки панелей (a), (b), (c)
    ax_top.text(0.015, 0.88, "(a)", transform=ax_top.transAxes, fontsize=10, fontweight='bold', va='top')
    ax_main.text(0.015, 0.96, "(b)", transform=ax_main.transAxes, fontsize=10, fontweight='bold',
                 va='top', color='white' if not diff_mode else '#1a252f',
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='black' if not diff_mode else 'white', alpha=0.35, edgecolor='none'))
    ax_right.text(0.06, 0.96, "(c)", transform=ax_right.transAxes, fontsize=10, fontweight='bold', va='top')

    fig.subplots_adjust(left=0.10, right=0.90, top=0.95, bottom=0.10)
    return fig


def create_ridgeline_plot(spectra_matrix, x_grid, y_values, x_label, y_label,
                          colormap='viridis', overlap=0.55, line_width=1.3,
                          fill_opaque=True, fig_width=10, fig_height=7):
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), facecolor='white')
    n = len(y_values)
    cmap = plt.get_cmap(colormap)

    # Нормируем высоту шага относительно максимума матрицы
    max_h = float(np.nanmax(spectra_matrix) - np.nanmin(spectra_matrix))
    if max_h == 0 or not np.isfinite(max_h):
        max_h = 1.0
    step = max_h * max(0.15, (1.0 - overlap))

    yticks = []
    yticklabels = []

    # Рисуем сверху вниз, чтобы нижние (ближние) кривые перекрывали задние
    for idx in range(n - 1, -1, -1):
        y_base = idx * step
        y_vals = spectra_matrix[idx] - np.nanmin(spectra_matrix[idx])
        y_curve = y_base + y_vals
        col = cmap(idx / max(1, n - 1))
        z = (n - idx) * 2

        if fill_opaque:
            ax.fill_between(x_grid, y_base, y_curve, color='white', alpha=1.0, zorder=z)
            ax.fill_between(x_grid, y_base, y_curve, color=col, alpha=0.22, zorder=z + 0.5)
        else:
            ax.fill_between(x_grid, y_base, y_curve, color=col, alpha=0.28, zorder=z)

        ax.plot(x_grid, y_curve, color=col, linewidth=line_width, zorder=z + 1)
        ax.axhline(y_base, color='#bdc3c7', linewidth=0.5, alpha=0.6, zorder=z - 0.5)
        yticks.append(y_base)
        yticklabels.append(f"{y_values[idx]:g}")

    ax.set_yticks(yticks[::-1])
    ax.set_yticklabels(yticklabels[::-1], fontsize=9, fontweight='bold')
    ax.set_xlabel(x_label, fontsize=11, fontweight='bold')
    ax.set_ylabel(y_label, fontsize=11, fontweight='bold')
    ax.set_xlim(x_grid[0], x_grid[-1])
    ax.tick_params(direction='in', length=5, width=1.0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x', alpha=0.25, linestyle='--')
    plt.tight_layout()
    return fig


def create_colormapped_waterfall(spectra_matrix, x_grid, y_values, x_label, y_label,
                                 z_label, colormap='plasma', step_factor=0.6,
                                 line_width=2.0, fig_width=10, fig_height=7):
    from matplotlib.collections import LineCollection

    fig, ax = plt.subplots(figsize=(fig_width, fig_height), facecolor='white')
    n = len(y_values)
    vmin = float(np.nanmin(spectra_matrix))
    vmax = float(np.nanmax(spectra_matrix))
    if vmin == vmax:
        vmax = vmin + 1.0
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(colormap)

    step = (vmax - vmin) * step_factor
    yticks = []
    yticklabels = []

    for idx in range(n):
        y_raw = spectra_matrix[idx]
        y_base = idx * step
        y_plot = y_raw + y_base

        points = np.array([x_grid, y_plot]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        seg_vals = 0.5 * (y_raw[:-1] + y_raw[1:])

        lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=line_width, zorder=idx + 2)
        lc.set_array(seg_vals)
        ax.add_collection(lc)

        yticks.append(y_base + vmin)
        yticklabels.append(f"{y_values[idx]:g}")

    ax.set_xlim(x_grid[0], x_grid[-1])
    ax.set_ylim(vmin - step * 0.2, (n - 1) * step + vmax + step * 0.25)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=9, fontweight='bold')
    ax.set_xlabel(x_label, fontsize=11, fontweight='bold')
    ax.set_ylabel(y_label, fontsize=11, fontweight='bold')
    ax.tick_params(direction='in', length=5, width=1.0)
    ax.grid(True, alpha=0.25, linestyle='--')

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label(z_label, fontsize=10, fontweight='bold')
    cbar.ax.tick_params(labelsize=8.5, direction='in')
    plt.tight_layout()
    return fig


def compute_2d_cos(spectra_matrix, x_grid, max_points=250):
    data = np.array(spectra_matrix, dtype=float)
    m, n = data.shape
    if n > max_points:
        idx = np.linspace(0, n - 1, max_points).astype(int)
        data = data[:, idx]
        x_sub = x_grid[idx]
    else:
        x_sub = x_grid.copy()

    # Динамический спектр (вычитание среднего по серии)
    mean_spec = np.mean(data, axis=0)
    Y_dyn = data - mean_spec

    # Синхронная матрица Φ
    sync = (Y_dyn.T @ Y_dyn) / max(1, m - 1)

    # Матрица преобразования Гильберта–Ноды N
    j_idx = np.arange(m)[:, None]
    k_idx = np.arange(m)[None, :]
    with np.errstate(divide='ignore'):
        N_mat = np.where(j_idx == k_idx, 0.0, 1.0 / (np.pi * (k_idx - j_idx)))

    # Асинхронная матрица Ψ
    async_mat = (Y_dyn.T @ N_mat @ Y_dyn) / max(1, m - 1)
    return x_sub, mean_spec, sync, async_mat


def create_2d_cos_plot(x_sub, mean_spec, matrix_2d, title, x_label,
                       colormap='RdBu_r', n_levels=20, fig_size=7.5):
    from matplotlib.gridspec import GridSpec

    max_abs = float(np.nanmax(np.abs(matrix_2d))) if matrix_2d.size else 1.0
    if max_abs == 0 or not np.isfinite(max_abs):
        max_abs = 1.0
    levels = np.linspace(-max_abs, max_abs, int(n_levels))

    fig = plt.figure(figsize=(fig_size + 1.0, fig_size), facecolor='white')
    gs = GridSpec(
        2, 3, figure=fig,
        width_ratios=[1.1, 4.0, 0.25],
        height_ratios=[1.1, 4.0],
        hspace=0.05, wspace=0.05
    )

    ax_top = fig.add_subplot(gs[0, 1])
    ax_left = fig.add_subplot(gs[1, 0])
    ax_main = fig.add_subplot(gs[1, 1], sharex=ax_top, sharey=ax_left)
    cax = fig.add_subplot(gs[1, 2])

    X_m, Y_m = np.meshgrid(x_sub, x_sub)
    cf = ax_main.contourf(X_m, Y_m, matrix_2d, levels=levels, cmap=colormap, extend='both')
    ax_main.contour(X_m, Y_m, matrix_2d, levels=levels[::2],
                    colors='#1a252f', linewidths=0.4, alpha=0.45)
    ax_main.plot([x_sub[0], x_sub[-1]], [x_sub[0], x_sub[-1]],
                 color='#2c3e50', linestyle='--', linewidth=0.8, alpha=0.6)

    ax_main.set_xlabel(f"ν₁ — {x_label}", fontsize=10, fontweight='bold')
    ax_main.tick_params(direction='in', length=4, width=0.9, labelleft=False)

    # Опорный средний спектр сверху и слева
    ax_top.plot(x_sub, mean_spec, color='#2c3e50', lw=1.2)
    ax_top.fill_between(x_sub, np.min(mean_spec), mean_spec, color='#34495e', alpha=0.12)
    ax_top.set_title(title, fontsize=11, fontweight='bold', pad=8)
    ax_top.tick_params(direction='in', length=3, labelbottom=False, labelleft=False)
    ax_top.grid(True, alpha=0.2, linestyle='--')

    ax_left.plot(mean_spec, x_sub, color='#2c3e50', lw=1.2)
    ax_left.fill_betweenx(x_sub, np.min(mean_spec), mean_spec, color='#34495e', alpha=0.12)
    ax_left.invert_xaxis()
    ax_left.set_ylabel(f"ν₂ — {x_label}", fontsize=10, fontweight='bold')
    ax_left.tick_params(direction='in', length=4, labelbottom=False)
    ax_left.grid(True, alpha=0.2, linestyle='--')

    cbar = fig.colorbar(cf, cax=cax)
    cbar.ax.tick_params(labelsize=8, direction='in')

    fig.subplots_adjust(left=0.12, right=0.90, top=0.92, bottom=0.10)
    return fig


@st.fragment
def render_advanced_maps_tab(cached, filtered_spectra, ordered_spectra):
    st.markdown('<div class="scientific-card">', unsafe_allow_html=True)
    st.subheader("🗺️ Publication Maps, Ridgeline & 2D-COS")
    st.markdown("*Contour/ΔI maps with marginal plots, Ridgeline/Waterfall stacks, and Noda 2D-COS correlation maps*")

    if len(ordered_spectra) < 2:
        st.warning("⚠️ Please load at least 2 spectra to build series maps.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    # 1. Параметры серии (можно взять из Heatmaps или из имен файлов)
    col_p1, col_p2, col_p3 = st.columns(3)
    with col_p1:
        y_axis_label = st.text_input("Parameter axis label", value=st.session_state.get('heatmap_y_label', 'Temperature (°C)'), key="adv_y_label")
    with col_p2:
        data_source = st.radio("Intensity data", ["Normalized", "Raw"], horizontal=True, key="adv_data_src")
    with col_p3:
        auto_from_name = st.checkbox("Extract parameter from filenames", value=True, key="adv_auto_name")

    param_map = {}
    for idx, name in enumerate(ordered_spectra):
        if auto_from_name:
            val = extract_number_from_filename(name)
            param_map[name] = val if val is not None else float(idx + 1)
        elif name in st.session_state.get('heatmap_params', {}):
            param_map[name] = st.session_state.heatmap_params[name]
        else:
            param_map[name] = float(idx + 1)

    spectra_matrix, spectra_norm_matrix, x_grid, y_values = prepare_heatmap_data(
        filtered_spectra, ordered_spectra, param_map,
        cached['norm_method'], cached['norm_range'], cached['x_ranges']
    )
    if spectra_matrix is None or len(y_values) < 2:
        st.error("❌ Failed to prepare spectra matrix. Check X ranges.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    # Сортировка по возрастанию параметра
    order = np.argsort(y_values)
    spectra_matrix = spectra_matrix[order]
    spectra_norm_matrix = spectra_norm_matrix[order]
    y_values = y_values[order]

    active_matrix = spectra_norm_matrix if data_source == "Normalized" else spectra_matrix
    z_label = f"Normalized {cached['y_label']}" if data_source == "Normalized" else cached['y_label']

    st.markdown("---")
    viz_type = st.radio(
        "Select visualization format",
        [
            "1. Contour / ΔI-Map + Marginal Plots",
            "2. Ridgeline (Joyplot) & Color-mapped Waterfall",
            "3. 2D-COS (Synchronous & Asynchronous Maps)"
        ],
        horizontal=True,
        key="adv_viz_type"
    )

    def _download_buttons(fig, prefix):
        c_dl1, c_dl2 = st.columns(2)
        with c_dl1:
            buf_png = BytesIO()
            fig.savefig(buf_png, format='png', dpi=600, bbox_inches='tight')
            st.download_button(
                "📥 Download PNG (600 dpi)", data=buf_png.getvalue(),
                file_name=f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                mime="image/png", use_container_width=True, key=f"dl_png_{prefix}"
            )
        with c_dl2:
            buf_svg = BytesIO()
            fig.savefig(buf_svg, format='svg', bbox_inches='tight')
            st.download_button(
                "📥 Download Vector (SVG)", data=buf_svg.getvalue(),
                file_name=f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.svg",
                mime="image/svg+xml", use_container_width=True, key=f"dl_svg_{prefix}"
            )

    # --- РЕЖИМ 1: CONTOUR / ΔI-MAP + MARGINALS ---
    if viz_type.startswith("1."):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            diff_mode = st.checkbox("Difference map (ΔI = I - I₀)", value=False, key="adv_diff_mode")
        with c2:
            show_iso = st.checkbox("Show contour isolines", value=True, key="adv_show_iso")
        with c3:
            n_levels = st.slider("Contour levels", 8, 40, 20, 2, key="adv_n_levels")
        with c4:
            default_cmap = 'RdBu_r' if diff_mode else 'viridis'
            cmap_list = ['viridis', 'plasma', 'inferno', 'magma', 'RdBu_r', 'coolwarm', 'Spectral_r', 'turbo']
            cmap_sel = st.selectbox("Colormap", cmap_list, index=cmap_list.index(default_cmap), key="adv_cmap1")

        slice_x = st.slider(
            f"Vertical slice position ({cached['x_label']}) for right panel",
            min_value=float(x_grid[0]), max_value=float(x_grid[-1]),
            value=float(x_grid[int(np.argmax(np.nanmax(active_matrix, axis=0)))]),
            key="adv_slice_x"
        )

        fig = create_contour_marginal_plot(
            active_matrix, x_grid, y_values, cached['x_label'], y_axis_label, z_label,
            colormap=cmap_sel, n_levels=n_levels, show_isolines=show_iso,
            diff_mode=diff_mode, slice_x=slice_x
        )
        st.pyplot(fig)
        _download_buttons(fig, "contour_marginal_diff" if diff_mode else "contour_marginal")
        plt.close(fig)

    # --- РЕЖИМ 2: RIDGELINE & WATERFALL ---
    elif viz_type.startswith("2."):
        sub_mode = st.radio("Stack style", ["Ridgeline (Joyplot)", "Color-mapped Waterfall"], horizontal=True, key="adv_stack_style")
        c1, c2, c3 = st.columns(3)
        with c1:
            cmap_sel = st.selectbox("Colormap", ['viridis', 'plasma', 'coolwarm', 'RdYlBu_r', 'Spectral_r', 'turbo'], key="adv_cmap2")
        with c2:
            if sub_mode == "Ridgeline (Joyplot)":
                overlap = st.slider("Overlap factor", 0.0, 0.85, 0.55, 0.05, key="adv_overlap")
            else:
                step_factor = st.slider("Vertical step factor", 0.2, 1.5, 0.6, 0.05, key="adv_wf_step")
        with c3:
            if sub_mode == "Ridgeline (Joyplot)":
                fill_opaque = st.checkbox("Opaque occlusion fill", value=True, key="adv_opaque")
            else:
                wf_lw = st.slider("Line width", 1.0, 4.0, 2.0, 0.2, key="adv_wf_lw")

        if sub_mode == "Ridgeline (Joyplot)":
            fig = create_ridgeline_plot(
                active_matrix, x_grid, y_values, cached['x_label'], y_axis_label,
                colormap=cmap_sel, overlap=overlap, line_width=cached['line_width'],
                fill_opaque=fill_opaque
            )
            st.pyplot(fig)
            _download_buttons(fig, "ridgeline_plot")
            plt.close(fig)
        else:
            fig = create_colormapped_waterfall(
                active_matrix, x_grid, y_values, cached['x_label'], y_axis_label, z_label,
                colormap=cmap_sel, step_factor=step_factor, line_width=wf_lw
            )
            st.pyplot(fig)
            _download_buttons(fig, "colormapped_waterfall")
            plt.close(fig)

    # --- РЕЖИМ 3: 2D-COS ---
    else:
        if len(y_values) < 3:
            st.warning("⚠️ 2D-COS requires at least 3 spectra in the perturbation series.")
            st.markdown('</div>', unsafe_allow_html=True)
            return

        c1, c2, c3 = st.columns(3)
        with c1:
            cos_cmap = st.selectbox("Diverging colormap", ['RdBu_r', 'coolwarm', 'seismic', 'PiYG', 'bwr'], key="adv_cos_cmap")
        with c2:
            cos_levels = st.slider("Contour levels", 10, 40, 20, 2, key="adv_cos_levels")
        with c3:
            cos_res = st.slider("Grid resolution (points)", 100, 350, 200, 25, key="adv_cos_res")

        with st.spinner("Computing Synchronous (Φ) and Asynchronous (Ψ) 2D-COS maps..."):
            x_sub, mean_spec, sync_mat, async_mat = compute_2d_cos(active_matrix, x_grid, max_points=cos_res)

        col_s, col_a = st.columns(2)
        with col_s:
            fig_sync = create_2d_cos_plot(
                x_sub, mean_spec, sync_mat,
                "Synchronous 2D-COS (Φ)", cached['x_label'],
                colormap=cos_cmap, n_levels=cos_levels
            )
            st.pyplot(fig_sync)
            _download_buttons(fig_sync, "2DCOS_synchronous")
            plt.close(fig_sync)

        with col_a:
            fig_async = create_2d_cos_plot(
                x_sub, mean_spec, async_mat,
                "Asynchronous 2D-COS (Ψ)", cached['x_label'],
                colormap=cos_cmap, n_levels=cos_levels
            )
            st.pyplot(fig_async)
            _download_buttons(fig_async, "2DCOS_asynchronous")
            plt.close(fig_async)

    st.markdown('</div>', unsafe_allow_html=True)

# ============================ CUMULATIVE AREA ANALYSIS ============================

def _trapz_area(y_arr, x_arr):
    if len(x_arr) < 2:
        return 0.0
    return float(np.sum(0.5 * (y_arr[:-1] + y_arr[1:]) * np.diff(x_arr)))


def _cumtrapz_area(y_arr, x_arr):
    if len(x_arr) < 2:
        return np.zeros_like(x_arr, dtype=float)
    seg = 0.5 * (y_arr[:-1] + y_arr[1:]) * np.diff(x_arr)
    return np.concatenate([[0.0], np.cumsum(seg)])


def compute_cumulative_area_analysis(x, y, baseline_mode='Auto: asPLS', baseline_lam=1e5,
                                     prominence_pct=3.0, min_distance=5, existing_baseline=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x)
    x = x[order]
    y = y[order]

    # 1. Определение базовой линии и корректированного сигнала
    if baseline_mode == 'Use preprocessed (no extra baseline)':
        if existing_baseline is not None and len(existing_baseline) == len(y):
            b_arr = np.asarray(existing_baseline, dtype=float)[order]
            y_display = y + b_arr
            baseline = b_arr
            y_corr = np.maximum(y, 0.0)
        else:
            y_display = y.copy()
            baseline = np.zeros_like(y)
            y_corr = np.maximum(y, 0.0)
    elif baseline_mode == 'Linear endpoints':
        y_display = y.copy()
        baseline = np.interp(x, [x[0], x[-1]], [y[0], y[-1]])
        y_corr = np.maximum(y - baseline, 0.0)
    else:
        method_map = {
            'Auto: asPLS': 'asPLS',
            'Auto: arPLS': 'arPLS',
            'Auto: airPLS': 'airPLS',
            'Auto: IModPoly': 'IModPoly',
        }
        m_name = method_map.get(baseline_mode, 'asPLS')
        y_display = y.copy()
        _, baseline = baseline_correct_spectrum(
            x, y, {'baseline_method': m_name, 'baseline_lam': baseline_lam, 'baseline_poly_order': 3}
        )
        y_corr = np.maximum(y - baseline, 0.0)

    # 2. Непрерывная кумулятивная площадь вдоль оси X
    cum_area_x = _cumtrapz_area(y_corr, x)
    total_area = float(cum_area_x[-1]) if len(cum_area_x) > 0 else 0.0
    if total_area > 0:
        cum_frac_x = cum_area_x / total_area
    else:
        cum_frac_x = np.zeros_like(cum_area_x)

    x_span = float(x[-1] - x[0]) if len(x) > 1 else 1.0
    x_norm = (x - x[0]) / x_span if x_span > 0 else np.zeros_like(x)
    auc_x = _trapz_area(cum_frac_x, x_norm) if total_area > 0 else 0.0

    # 3. Разбиение спектра на моды (пики) для режима Парето
    max_y = float(np.max(y_corr)) if len(y_corr) > 0 else 0.0
    prom = max_y * (float(prominence_pct) / 100.0) if max_y > 0 else 1e-9
    peaks, _ = find_peaks(y_corr, prominence=prom, distance=int(min_distance))

    modes = []
    point_color_val_pareto = np.ones_like(x, dtype=float)

    if len(peaks) > 0 and total_area > 0:
        # Границы между соседними пиками — локальные минимумы между ними
        boundaries = [0]
        for i in range(len(peaks) - 1):
            p1, p2 = peaks[i], peaks[i + 1]
            valley_rel = int(np.argmin(y_corr[p1:p2 + 1]))
            boundaries.append(p1 + valley_rel)
        boundaries.append(len(x) - 1)

        raw_modes = []
        for idx_p, p_idx in enumerate(peaks):
            l_i = boundaries[idx_p]
            r_i = boundaries[idx_p + 1]
            area_i = _trapz_area(y_corr[l_i:r_i + 1], x[l_i:r_i + 1])
            raw_modes.append({
                'peak_idx': int(p_idx),
                'left_idx': int(l_i),
                'right_idx': int(r_i),
                'position': float(x[p_idx]),
                'x_left': float(x[l_i]),
                'x_right': float(x[r_i]),
                'height': float(y_corr[p_idx]),
                'area': float(area_i),
                'fraction': float(area_i / total_area),
            })

        # Сортировка по убыванию площади (Парето)
        raw_modes.sort(key=lambda m: m['area'], reverse=True)
        cum_a = 0.0
        for rank, m in enumerate(raw_modes, start=1):
            prev_frac = cum_a / total_area
            cum_a += m['area']
            curr_frac = cum_a / total_area
            m['rank'] = rank
            m['cum_area'] = cum_a
            m['cum_fraction'] = curr_frac
            modes.append(m)

            # Плавное значение цвета для сегмента: переход от prev_frac к curr_frac
            l_i, r_i = m['left_idx'], m['right_idx']
            seg_len = r_i - l_i + 1
            if seg_len > 1:
                point_color_val_pareto[l_i:r_i + 1] = np.linspace(prev_frac, curr_frac, seg_len)
            else:
                point_color_val_pareto[l_i] = curr_frac

        pareto_x = np.linspace(0.0, 1.0, len(modes) + 1)
        pareto_y = np.array([0.0] + [m['cum_fraction'] for m in modes], dtype=float)
        pareto_abs = np.array([0.0] + [m['cum_area'] for m in modes], dtype=float)
        auc_pareto = _trapz_area(pareto_y, pareto_x)
    else:
        pareto_x = np.array([0.0, 1.0])
        pareto_y = np.array([0.0, 1.0 if total_area > 0 else 0.0])
        pareto_abs = np.array([0.0, total_area])
        auc_pareto = 0.5 if total_area > 0 else 0.0
        point_color_val_pareto = cum_frac_x.copy()

    return {
        'x': x,
        'y_display': y_display,
        'baseline': baseline,
        'y_corr': y_corr,
        'total_area': total_area,
        'cum_area_x': cum_area_x,
        'cum_frac_x': cum_frac_x,
        'auc_x': auc_x,
        'modes': modes,
        'pareto_x': pareto_x,
        'pareto_y': pareto_y,
        'pareto_abs': pareto_abs,
        'auc_pareto': auc_pareto,
        'point_color_val_pareto': point_color_val_pareto,
    }


def create_cumulative_area_plot(res, name, x_label, y_label,
                                mode='Pareto (by peak rank)',
                                cmap_name='RdYlGn_r', fill_alpha=0.55,
                                show_peak_labels=True, top_n_labels=8,
                                inset_loc='Upper right',
                                fig_width=10, fig_height=6,
                                line_width=1.4, show_grid=True):
    x = res['x']
    y_disp = res['y_display']
    base = res['baseline']
    y_upper = np.maximum(y_disp, base)

    is_pareto = mode.startswith('Pareto')
    color_vals = res['point_color_val_pareto'] if is_pareto else res['cum_frac_x']

    fig, ax = plt.subplots(figsize=(fig_width, fig_height), facecolor='white')
    cmap = plt.get_cmap(cmap_name)
    norm = plt.Normalize(vmin=0.0, vmax=1.0)

    # Полупрозрачная градиентная заливка между спектром и базовой линией
    verts = []
    facecolors = []
    for i in range(len(x) - 1):
        verts.append([
            (x[i], base[i]),
            (x[i], y_upper[i]),
            (x[i + 1], y_upper[i + 1]),
            (x[i + 1], base[i + 1]),
        ])
        c_mid = 0.5 * (color_vals[i] + color_vals[i + 1])
        facecolors.append(cmap(norm(c_mid)))

    if verts:
        pc = PolyCollection(verts, facecolors=facecolors, edgecolors='none', alpha=fill_alpha, zorder=2)
        ax.add_collection(pc)

    # Базовая линия и сам спектр
    ax.plot(x, base, color='#7f8c8d', linestyle='--', linewidth=1.1, label='Baseline', zorder=3)
    ax.plot(x, y_disp, color='#1a252f', linewidth=line_width, label=name, zorder=4)

    # Подписи ведущих мод
    if show_peak_labels and res['modes']:
        y_span = float(np.max(y_disp) - np.min(base)) if len(y_disp) > 0 else 1.0
        for m in res['modes'][:int(top_n_labels)]:
            p_idx = m['peak_idx']
            px = x[p_idx]
            py = y_disp[p_idx]
            ax.scatter([px], [py], color='#1a252f', s=18, zorder=5)
            ax.annotate(
                f"{px:.0f}\n({m['fraction'] * 100:.1f}%)",
                xy=(px, py),
                xytext=(0, 6),
                textcoords='offset points',
                ha='center', va='bottom',
                fontsize=7.5, fontweight='bold', color='#1a252f',
                zorder=6
            )
        ax.set_ylim(float(np.min(base)) - y_span * 0.05, float(np.max(y_disp)) + y_span * 0.18)

    ax.set_xlim(float(x[0]), float(x[-1]))
    ax.set_xlabel(x_label, fontsize=11, fontweight='bold')
    ax.set_ylabel(y_label, fontsize=11, fontweight='bold')
    ax.set_title(f"Cumulative Area Analysis: {name}", fontsize=12, fontweight='bold', pad=10)
    ax.tick_params(direction='in', length=5, width=1.0)
    ax.grid(show_grid, alpha=0.25, linestyle='--')

    # Colorbar справа
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02, aspect=28)
    cbar_lbl = "Cumulative Area Share (Pareto)" if is_pareto else "Cumulative Area Share (along X)"
    cbar.set_label(cbar_lbl, fontsize=9, fontweight='bold')
    cbar.ax.tick_params(labelsize=8, direction='in')

    # Врезка (Inset) с кумулятивной кривой
    bounds_map = {
        'Upper right': [0.56, 0.50, 0.39, 0.43],
        'Upper left': [0.09, 0.50, 0.39, 0.43],
        'Lower right': [0.56, 0.10, 0.39, 0.43],
        'Lower left': [0.09, 0.10, 0.39, 0.43],
    }
    axins = ax.inset_axes(bounds_map.get(inset_loc, [0.56, 0.50, 0.39, 0.43]))
    axins.set_facecolor('white')
    axins.patch.set_alpha(0.94)

    if is_pareto:
        ix = np.arange(len(res['pareto_y']))
        iy = res['pareto_y']
        axins.plot(ix, iy, color='#2c3e50', lw=1.6, marker='o', markersize=3.2, zorder=4)
        axins.fill_between(ix, 0, iy, color=cmap(0.25), alpha=0.25, zorder=2)
        axins.set_xlabel("Peak Rank (by area)", fontsize=8, fontweight='bold')
        axins.set_ylabel("Cum. Share", fontsize=8, fontweight='bold')
        axins.set_xlim(0, max(1, len(ix) - 1))
        axins.set_ylim(0, 1.05)
        auc_txt = f"AUC = {res['auc_pareto']:.3f}\nTotal = {res['total_area']:.2e}"
    else:
        ix = res['x']
        iy = res['cum_frac_x']
        axins.plot(ix, iy, color='#2c3e50', lw=1.6, zorder=4)
        axins.fill_between(ix, 0, iy, color=cmap(0.25), alpha=0.25, zorder=2)
        axins.set_xlabel(x_label, fontsize=7.5, fontweight='bold')
        axins.set_ylabel("Cum. Share", fontsize=8, fontweight='bold')
        axins.set_xlim(float(ix[0]), float(ix[-1]))
        axins.set_ylim(0, 1.05)
        auc_txt = f"AUC = {res['auc_x']:.3f}\nTotal = {res['total_area']:.2e}"

    axins.axhline(0.8, color='#e74c3c', linestyle=':', lw=0.9, alpha=0.75)
    axins.text(
        0.96, 0.08, auc_txt,
        transform=axins.transAxes, ha='right', va='bottom',
        fontsize=7.5, fontweight='bold', color='#1a252f',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#7f8c8d', alpha=0.9)
    )
    axins.tick_params(direction='in', labelsize=7, length=3)
    axins.grid(True, alpha=0.25, linestyle='--')
    for sp in axins.spines.values():
        sp.set_edgecolor('#2c3e50')
        sp.set_linewidth(0.9)

    plt.tight_layout()
    return fig


@st.fragment
def render_cumulative_area_tab(cached, filtered_spectra, ordered_spectra):
    st.markdown('<div class="scientific-card">', unsafe_allow_html=True)
    st.subheader("📈 Cumulative Area Analysis")
    st.markdown("*Evaluate absolute and normalized (0–1) cumulative peak area with baseline subtraction and track mode shares across a series*")

    if not ordered_spectra or not filtered_spectra:
        st.warning("⚠️ No spectra loaded. Please upload spectra in the sidebar.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    # --- 1. Выбор спектра и режима ---
    c1, c2 = st.columns(2)
    with c1:
        spec_name = st.selectbox(
            "Select spectrum for detailed plot",
            options=ordered_spectra,
            format_func=lambda x: x.replace('.txt', ''),
            key="cum_area_spec_select"
        )
    with c2:
        cum_mode = st.radio(
            "Cumulative curve mode (inset & color mapping)",
            options=["Pareto (by peak rank)", "Continuous (along X-axis)"],
            horizontal=True,
            key="cum_area_mode"
        )

    # --- 2. Настройки базовой линии и поиска пиков ---
    st.markdown("#### ⚙️ Baseline & Peak Segmentation Settings")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        baseline_mode = st.selectbox(
            "Baseline method",
            options=[
                "Auto: asPLS",
                "Auto: arPLS",
                "Auto: airPLS",
                "Auto: IModPoly",
                "Linear endpoints",
                "Use preprocessed (no extra baseline)",
            ],
            index=0,
            key="cum_area_bl_mode"
        )
    with c2:
        baseline_lam = st.number_input(
            "Baseline smoothness (λ)",
            min_value=1e2, max_value=1e10, value=1e5, step=1e4,
            format="%.1e", key="cum_area_bl_lam"
        )
    with c3:
        prom_pct = st.slider(
            "Peak prominence (% of max)",
            min_value=0.5, max_value=30.0, value=3.0, step=0.5,
            key="cum_area_prom_pct"
        )
    with c4:
        min_dist = st.slider(
            "Min peak distance (pts)",
            min_value=2, max_value=50, value=8, step=1,
            key="cum_area_min_dist"
        )

    # --- 3. Настройки оформления ---
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        cmap_name = st.selectbox(
            "Gradient colormap",
            options=['RdYlGn_r', 'Spectral_r', 'viridis', 'plasma', 'coolwarm', 'turbo'],
            index=0, key="cum_area_cmap"
        )
    with c2:
        fill_alpha = st.slider("Fill transparency", 0.15, 0.90, 0.55, 0.05, key="cum_area_alpha")
    with c3:
        inset_loc = st.selectbox(
            "Inset position",
            options=['Upper right', 'Upper left', 'Lower right', 'Lower left'],
            index=0, key="cum_area_inset_loc"
        )
    with c4:
        top_n_labels = st.slider("Top peak labels", 0, 15, 6, 1, key="cum_area_top_n")

    # Вспомогательная функция обрезки по X-диапазону из сайдбара
    x_ranges = cached.get('x_ranges')
    def _get_xy(s_name):
        sp = filtered_spectra[s_name]
        xv = sp['data']['x'].values
        yv = sp['data']['y'].values
        bl_rem = sp.get('baseline_removed', None)
        if x_ranges and len(x_ranges) > 0:
            x_min_r = min(s for s, _ in x_ranges)
            x_max_r = max(e for _, e in x_ranges)
            m = (xv >= x_min_r) & (xv <= x_max_r)
            if np.any(m):
                xv = xv[m]
                yv = yv[m]
                if bl_rem is not None and len(bl_rem) == len(m):
                    bl_rem = bl_rem[m]
        return xv, yv, bl_rem

    x_sel, y_sel, bl_sel = _get_xy(spec_name)
    res = compute_cumulative_area_analysis(
        x_sel, y_sel,
        baseline_mode=baseline_mode,
        baseline_lam=baseline_lam,
        prominence_pct=prom_pct,
        min_distance=min_dist,
        existing_baseline=bl_sel
    )

    # Метрики
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total Area (abs.)", f"{res['total_area']:.3e}")
    with m2:
        st.metric("Modes Detected", len(res['modes']))
    with m3:
        top1_share = res['modes'][0]['fraction'] * 100.0 if res['modes'] else 0.0
        st.metric("Top-1 Mode Share", f"{top1_share:.1f}%")
    with m4:
        auc_val = res['auc_pareto'] if cum_mode.startswith("Pareto") else res['auc_x']
        st.metric("Cumulative AUC", f"{auc_val:.4f}")

    # График для выбранного спектра
    fig_cum = create_cumulative_area_plot(
        res, spec_name.replace('.txt', ''),
        cached['x_label'], cached['y_label'],
        mode=cum_mode,
        cmap_name=cmap_name,
        fill_alpha=fill_alpha,
        show_peak_labels=(top_n_labels > 0),
        top_n_labels=top_n_labels,
        inset_loc=inset_loc,
        fig_width=max(cached['fig_width'], 9),
        fig_height=max(cached['fig_height'] * 1.4, 5.5),
        line_width=cached['line_width'],
        show_grid=cached['show_grid']
    )
    st.pyplot(fig_cum)

    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        buf_png = BytesIO()
        fig_cum.savefig(buf_png, format='png', dpi=600, bbox_inches='tight')
        st.download_button(
            "📥 Download Plot (PNG, 600 dpi)",
            data=buf_png.getvalue(),
            file_name=f"cumulative_area_{spec_name.replace('.txt', '')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
            mime="image/png", use_container_width=True, key="dl_cum_png"
        )
    with col_dl2:
        buf_svg = BytesIO()
        fig_cum.savefig(buf_svg, format='svg', bbox_inches='tight')
        st.download_button(
            "📥 Download Vector (SVG)",
            data=buf_svg.getvalue(),
            file_name=f"cumulative_area_{spec_name.replace('.txt', '')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.svg",
            mime="image/svg+xml", use_container_width=True, key="dl_cum_svg"
        )
    plt.close(fig_cum)

    # Таблица мод
    if res['modes']:
        st.markdown("#### 📋 Mode Area Breakdown")
        df_modes = pd.DataFrame([{
            'Rank': m['rank'],
            'Peak Position': round(m['position'], 2),
            'Range': f"{m['x_left']:.1f} – {m['x_right']:.1f}",
            'Area (abs.)': m['area'],
            'Share (%)': round(m['fraction'] * 100.0, 2),
            'Cum. Area (abs.)': m['cum_area'],
            'Cum. Share (0–1)': round(m['cum_fraction'], 4),
        } for m in res['modes']])
        st.dataframe(df_modes, use_container_width=True, hide_index=True)
        st.download_button(
            "📥 Download Mode Table (CSV)",
            data=df_modes.to_csv(index=False),
            file_name=f"mode_shares_{spec_name.replace('.txt', '')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv", key="dl_cum_modes_csv"
        )

    # --- 4. Анализ серии спектров (если загружено > 1 спектра) ---
    if len(ordered_spectra) > 1:
        st.markdown("---")
        st.markdown("### 📊 Series Dependence on Spectrum Parameter")
        st.markdown("*Track how total area, cumulative AUC, and individual mode shares evolve across the series*")

        col_s1, col_s2, col_s3 = st.columns(3)
        with col_s1:
            param_label = st.text_input(
                "Parameter axis label",
                value=st.session_state.get('heatmap_y_label', 'Temperature (°C)'),
                key="cum_series_param_label"
            )
        with col_s2:
            auto_extract = st.checkbox(
                "Extract parameter from filenames",
                value=True, key="cum_series_auto_extract"
            )
        with col_s3:
            n_track_modes = st.slider(
                "Top modes to track",
                min_value=1, max_value=6, value=3, step=1,
                key="cum_series_n_modes"
            )

        # Опорные положения мод берем из выбранного спектра
        ref_modes = res['modes'][:n_track_modes]
        tol_x = st.number_input(
            "Peak matching tolerance (± X units)",
            min_value=1.0, max_value=100.0, value=15.0, step=1.0,
            key="cum_series_tol_x"
        )

        # Параметры для каждого спектра
        series_params = {}
        with st.expander("Assign / edit parameter values for series", expanded=False):
            for idx, s_name in enumerate(ordered_spectra):
                default_val = extract_number_from_filename(s_name) if auto_extract else None
                if default_val is None:
                    default_val = st.session_state.get('heatmap_params', {}).get(s_name, float(idx + 1))
                series_params[s_name] = st.number_input(
                    f"{s_name.replace('.txt', '')}",
                    value=float(default_val), step=0.1, format="%.2f",
                    key=f"cum_param_{s_name}"
                )

        # Расчет для всей серии
        series_rows = []
        for s_name in ordered_spectra:
            xs, ys, bls = _get_xy(s_name)
            r_s = compute_cumulative_area_analysis(
                xs, ys,
                baseline_mode=baseline_mode,
                baseline_lam=baseline_lam,
                prominence_pct=prom_pct,
                min_distance=min_dist,
                existing_baseline=bls
            )
            row = {
                'Spectrum': s_name.replace('.txt', ''),
                'Parameter': series_params[s_name],
                'Total_Area': r_s['total_area'],
                'AUC_Pareto': r_s['auc_pareto'],
                'AUC_X': r_s['auc_x'],
            }
            # Сопоставление долей опорных мод
            for rm in ref_modes:
                ref_pos = rm['position']
                col_name = f"Mode_{ref_pos:.0f}_share_%"
                matched_share = 0.0
                if r_s['modes']:
                    candidates = [m for m in r_s['modes'] if abs(m['position'] - ref_pos) <= tol_x]
                    if candidates:
                        best_m = max(candidates, key=lambda m: m['area'])
                        matched_share = best_m['fraction'] * 100.0
                row[col_name] = matched_share
            series_rows.append(row)

        df_series = pd.DataFrame(series_rows).sort_values('Parameter').reset_index(drop=True)

        fig_ser, axes_ser = plt.subplots(1, 3, figsize=(15, 4.5), facecolor='white')

        # График 1: Полная площадь
        axes_ser[0].plot(df_series['Parameter'], df_series['Total_Area'],
                         marker='o', lw=1.8, color='#2980b9', markerfacecolor='white', markeredgewidth=1.5)
        axes_ser[0].set_xlabel(param_label, fontsize=10, fontweight='bold')
        axes_ser[0].set_ylabel("Total Area (a.u.)", fontsize=10, fontweight='bold')
        axes_ser[0].set_title("Total Integrated Area", fontsize=11, fontweight='bold')
        axes_ser[0].tick_params(direction='in', length=4)
        axes_ser[0].grid(True, alpha=0.25, linestyle='--')

        # График 2: AUC (Парето и X)
        axes_ser[1].plot(df_series['Parameter'], df_series['AUC_Pareto'],
                         marker='s', lw=1.8, color='#c0392b', label='Pareto AUC')
        axes_ser[1].plot(df_series['Parameter'], df_series['AUC_X'],
                         marker='^', lw=1.5, linestyle='--', color='#27ae60', label='X-axis AUC')
        axes_ser[1].set_xlabel(param_label, fontsize=10, fontweight='bold')
        axes_ser[1].set_ylabel("Cumulative AUC (0–1)", fontsize=10, fontweight='bold')
        axes_ser[1].set_title("Cumulative Area AUC", fontsize=11, fontweight='bold')
        axes_ser[1].legend(fontsize=8.5, frameon=True)
        axes_ser[1].tick_params(direction='in', length=4)
        axes_ser[1].grid(True, alpha=0.25, linestyle='--')

        # График 3: Доли ведущих мод (%)
        mode_cols = [c for c in df_series.columns if c.startswith('Mode_')]
        palette_ser = plt.get_cmap('tab10')
        for idx_c, col_c in enumerate(mode_cols):
            lbl_c = col_c.replace('Mode_', '').replace('_share_%', ' cm⁻¹')
            axes_ser[2].plot(df_series['Parameter'], df_series[col_c],
                             marker='o', lw=1.7, color=palette_ser(idx_c % 10), label=lbl_c)
        axes_ser[2].set_xlabel(param_label, fontsize=10, fontweight='bold')
        axes_ser[2].set_ylabel("Mode Area Share (%)", fontsize=10, fontweight='bold')
        axes_ser[2].set_title("Top Mode Shares vs Parameter", fontsize=11, fontweight='bold')
        if mode_cols:
            axes_ser[2].legend(fontsize=8, frameon=True, title="Mode", title_fontsize=8)
        axes_ser[2].tick_params(direction='in', length=4)
        axes_ser[2].grid(True, alpha=0.25, linestyle='--')

        plt.tight_layout()
        st.pyplot(fig_ser)

        c_sdl1, c_sdl2 = st.columns(2)
        with c_sdl1:
            buf_s = BytesIO()
            fig_ser.savefig(buf_s, format='png', dpi=600, bbox_inches='tight')
            st.download_button(
                "📥 Download Series Plot (PNG, 600 dpi)",
                data=buf_s.getvalue(),
                file_name=f"cumulative_series_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                mime="image/png", use_container_width=True, key="dl_cum_series_png"
            )
        with c_sdl2:
            st.download_button(
                "📥 Download Series Data (CSV)",
                data=df_series.to_csv(index=False),
                file_name=f"cumulative_series_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv", use_container_width=True, key="dl_cum_series_csv"
            )
        plt.close(fig_ser)

        st.dataframe(df_series, use_container_width=True, hide_index=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ============================ ML, PCA & MCR-ALS ============================

@st.fragment
def render_ml_insights_tab(cached, filtered_spectra, ordered_spectra):
    st.markdown('<div class="scientific-card">', unsafe_allow_html=True)
    st.subheader("🧠 ML, PCA & MCR-ALS Insights")
    st.markdown("*Interactive PCA (Scores + Loadings), K-Means clustering, and MCR-ALS spectral unmixing*")

    if len(ordered_spectra) < 3:
        st.warning("⚠️ Please load at least 3 spectra to run PCA, Clustering, or MCR-ALS.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    param_map = {name: float(i + 1) for i, name in enumerate(ordered_spectra)}
    spectra_matrix, spectra_norm_matrix, x_grid, _ = prepare_heatmap_data(
        filtered_spectra, ordered_spectra, param_map,
        cached['norm_method'], cached['norm_range'], cached['x_ranges']
    )
    if spectra_matrix is None:
        st.error("❌ Could not align spectra to a common X grid.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    data_mode = st.radio("Data matrix", ["Normalized", "Raw"], horizontal=True, key="ml_data_mode")
    X_mat = spectra_norm_matrix if data_mode == "Normalized" else spectra_matrix
    labels = [n.replace('.txt', '') for n in ordered_spectra]

    sub_tab = st.radio(
        "Select analysis",
        ["1. PCA (Scores & Loadings)", "2. K-Means Clustering", "3. MCR-ALS Unmixing"],
        horizontal=True, key="ml_sub_tab"
    )

    # --- 1. PCA ---
    if sub_tab.startswith("1."):
        X_centered = X_mat - np.mean(X_mat, axis=0, keepdims=True)
        u, s, vt = np.linalg.svd(X_centered, full_matrices=False)
        explained = (s ** 2) / np.sum(s ** 2) * 100.0
        scores = u * s
        loadings = vt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), facecolor='white')
        sc = ax1.scatter(scores[:, 0], scores[:, 1], c=np.arange(len(labels)), cmap='viridis', s=90, edgecolors='white', lw=1.2)
        for i, lbl in enumerate(labels):
            ax1.annotate(lbl, (scores[i, 0], scores[i, 1]), xytext=(5, 4), textcoords='offset points', fontsize=8)
        ax1.set_xlabel(f"PC1 ({explained[0]:.1f}%)", fontweight='bold')
        ax1.set_ylabel(f"PC2 ({explained[1]:.1f}%)", fontweight='bold')
        ax1.set_title("PCA Scores", fontweight='bold')
        ax1.grid(True, alpha=0.25, linestyle='--')

        ax2.plot(x_grid, loadings[0], lw=1.3, color='#2980b9', label=f'PC1 ({explained[0]:.1f}%)')
        ax2.plot(x_grid, loadings[1], lw=1.3, color='#c0392b', label=f'PC2 ({explained[1]:.1f}%)')
        ax2.axhline(0, color='#2c3e50', linestyle='--', lw=0.8)
        ax2.set_xlabel(cached['x_label'], fontweight='bold')
        ax2.set_ylabel("Loading weight", fontweight='bold')
        ax2.set_title("PCA Loadings (Key Peaks)", fontweight='bold')
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.25, linestyle='--')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # --- 2. K-MEANS ---
    elif sub_tab.startswith("2."):
        k = st.slider("Number of clusters (K)", 2, min(8, len(labels) - 1), min(3, len(labels) - 1), key="ml_kmeans_k")
        try:
            from sklearn.cluster import KMeans
            km = KMeans(n_clusters=k, n_init=10, random_state=42)
            c_idx = km.fit_predict(X_mat)
        except ImportError:
            st.error("Install scikit-learn (`pip install scikit-learn`) for K-Means clustering.")
            st.markdown('</div>', unsafe_allow_html=True)
            return

        fig, ax = plt.subplots(figsize=(11, 5), facecolor='white')
        cmap = plt.get_cmap('tab10')
        for cid in range(k):
            mask = c_idx == cid
            mean_s = np.mean(X_mat[mask], axis=0)
            std_s = np.std(X_mat[mask], axis=0)
            col = cmap(cid % 10)
            ax.plot(x_grid, mean_s, lw=1.6, color=col, label=f"Cluster {cid+1} (n={int(np.sum(mask))})")
            ax.fill_between(x_grid, mean_s - std_s, mean_s + std_s, color=col, alpha=0.18)
        ax.set_xlabel(cached['x_label'], fontweight='bold')
        ax.set_ylabel(cached['y_label'], fontweight='bold')
        ax.set_title("Cluster Mean Spectra ± SD", fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.25, linestyle='--')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(pd.DataFrame({'Spectrum': labels, 'Cluster': c_idx + 1}), use_container_width=True, hide_index=True)

    # --- 3. MCR-ALS ---
    else:
        n_comp = st.slider("Number of pure components", 2, min(6, len(labels) - 1), 2, key="ml_mcr_n")
        n_iter = st.slider("Max ALS iterations", 10, 150, 50, 10, key="ml_mcr_iter")
        D = np.maximum(X_mat, 0.0)
        # Инициализация через SVD + неотрицательность
        u, s, vt = np.linalg.svd(D, full_matrices=False)
        C = np.maximum(u[:, :n_comp] * np.sqrt(s[:n_comp]), 1e-6)
        S = np.maximum(vt[:n_comp, :], 1e-6)
        for _ in range(n_iter):
            # Обновление S при фиксированном C
            S = np.maximum(np.linalg.lstsq(C, D, rcond=None)[0], 0.0)
            # Нормировка спектров компонентов
            s_norm = np.max(S, axis=1, keepdims=True) + 1e-12
            S = S / s_norm
            # Обновление C при фиксированном S
            C = np.maximum(np.linalg.lstsq(S.T, D.T, rcond=None)[0].T, 0.0)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), facecolor='white')
        cmap = plt.get_cmap('tab10')
        for i in range(n_comp):
            ax1.plot(x_grid, S[i], lw=1.6, color=cmap(i % 10), label=f"Comp {i+1}")
            ax2.plot(np.arange(1, len(labels) + 1), C[:, i], marker='o', lw=1.6, color=cmap(i % 10), label=f"Comp {i+1}")
        ax1.set_xlabel(cached['x_label'], fontweight='bold')
        ax1.set_ylabel("Pure Component Intensity", fontweight='bold')
        ax1.set_title("MCR-ALS Resolved Spectra (S)", fontweight='bold')
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.25, linestyle='--')

        ax2.set_xlabel("Spectrum Index", fontweight='bold')
        ax2.set_ylabel("Relative Concentration", fontweight='bold')
        ax2.set_title("Concentration Profiles (C)", fontweight='bold')
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.25, linestyle='--')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown('</div>', unsafe_allow_html=True)

# ============================ RAMAN VS PL (ANTI-STOKES & MULTI-LASER) ============================

def _prepare_stokes_antistokes(x_s, y_s, x_as, y_as, zero_shift=0.0, notch_cutoff=50.0,
                               x_max_limit=None, single_file_mode=False):
    x_s = np.asarray(x_s, dtype=float)
    y_s = np.asarray(y_s, dtype=float)

    if single_file_mode:
        x_adj = x_s + float(zero_shift)
        mask_s = x_adj >= float(notch_cutoff)
        mask_as = x_adj <= -float(notch_cutoff)
        xs_out = x_adj[mask_s]
        ys_out = y_s[mask_s]
        xas_out = np.abs(x_adj[mask_as])
        yas_out = y_s[mask_as]
    else:
        x_as = np.asarray(x_as, dtype=float)
        y_as = np.asarray(y_as, dtype=float)
        xs_adj = x_s + float(zero_shift)
        # Если антистокс записан с отрицательными X, отражаем; если уже положительный — оставляем
        if np.median(x_as) < 0:
            xas_adj = np.abs(x_as + float(zero_shift))
        else:
            xas_adj = np.abs(x_as - float(zero_shift))
        mask_s = xs_adj >= float(notch_cutoff)
        mask_as = xas_adj >= float(notch_cutoff)
        xs_out, ys_out = xs_adj[mask_s], y_s[mask_s]
        xas_out, yas_out = xas_adj[mask_as], y_as[mask_as]

    if x_max_limit is not None and x_max_limit > notch_cutoff:
        ms = xs_out <= float(x_max_limit)
        mas = xas_out <= float(x_max_limit)
        xs_out, ys_out = xs_out[ms], ys_out[ms]
        xas_out, yas_out = xas_out[mas], yas_out[mas]

    # Сортировка по возрастанию |Raman shift|
    if len(xs_out) > 0:
        os_idx = np.argsort(xs_out)
        xs_out, ys_out = xs_out[os_idx], ys_out[os_idx]
    if len(xas_out) > 0:
        oas_idx = np.argsort(xas_out)
        xas_out, yas_out = xas_out[oas_idx], yas_out[oas_idx]

    return xs_out, ys_out, xas_out, yas_out


def boltzmann_compensate_antistokes(x_as, y_as, temp_k=300.0, laser_nm=532.0):
    """Умножает антистокс на обратный фактор Больцмана для сопоставления со стоксом."""
    x_as = np.asarray(x_as, dtype=float)
    y_as = np.asarray(y_as, dtype=float)
    hc_kb = 1.438776877  # cm * K
    nu0 = 1e7 / max(float(laser_nm), 1.0)
    t_safe = max(float(temp_k), 10.0)
    exponent = np.clip((hc_kb * x_as) / t_safe, 0.0, 20.0)
    freq_ratio = np.clip((nu0 - x_as) / np.maximum(nu0 + x_as, 1.0), 0.1, 10.0) ** 3
    return y_as * freq_ratio * np.exp(exponent)


def analyze_stokes_antistokes(x_s, y_s, x_as, y_as, prom_s_pct=5.0, prom_as_pct=4.0,
                              tol_cm=8.0, laser_nm=532.0):
    """
    Классифицирует пики стокса на 'Confirmed Raman' и 'PL / Non-Raman',
    строит больцмановский тренд в log10(I_AS) и оценивает локальную температуру T (K).
    """
    hc_kb = 1.438776877
    nu0 = 1e7 / max(float(laser_nm), 1.0)

    # Положительные значения для log10 антистокса
    pos_as = y_as[y_as > 0]
    floor_as = float(np.percentile(pos_as, 1)) if len(pos_as) > 0 else 1e-3
    y_as_pos = np.maximum(y_as, max(floor_as * 0.1, 1e-6))
    log_as = np.log10(y_as_pos)

    # Линейный тренд (больцмановский спад) по нижней огибающей log10(I_AS)
    boltz_trend_y = None
    temp_from_slope = np.nan
    if len(x_as) >= 10:
        # Берём нижние 40% точек по скользящим окнам, чтобы пики не тянули прямую вверх
        n_bins = min(12, max(4, len(x_as) // 15))
        bins = np.array_split(np.arange(len(x_as)), n_bins)
        bx, by = [], []
        for b in bins:
            if len(b) > 0:
                q_idx = b[np.argmin(log_as[b])]
                bx.append(x_as[q_idx])
                by.append(log_as[q_idx])
        if len(bx) >= 2:
            slope, intercept = np.polyfit(bx, by, 1)
            boltz_trend_y = 10.0 ** (slope * x_as + intercept)
            if slope < -1e-6:
                # slope = -hc / (kB * T * ln(10))
                temp_from_slope = -hc_kb / (slope * np.log(10.0))

    # Поиск пиков в антистоксе по детрендированному log10(I_AS)
    if boltz_trend_y is not None:
        log_as_detrend = log_as - np.log10(np.maximum(boltz_trend_y, 1e-12))
    else:
        log_as_detrend = log_as - np.min(log_as)

    max_as_det = float(np.max(log_as_detrend)) if len(log_as_detrend) > 0 else 0.0
    prom_as = max(max_as_det * (float(prom_as_pct) / 100.0), 1e-4)
    as_peaks_idx, _ = find_peaks(log_as_detrend, prominence=prom_as, distance=5)
    as_peak_pos = x_as[as_peaks_idx] if len(as_peaks_idx) > 0 else np.array([])

    # Поиск пиков в стоксе
    y_s_span = float(np.max(y_s) - np.min(y_s)) if len(y_s) > 0 else 0.0
    prom_s = max(y_s_span * (float(prom_s_pct) / 100.0), 1e-6)
    s_peaks_idx, _ = find_peaks(y_s, prominence=prom_s, distance=5)

    as_max_x = float(np.max(x_as)) if len(x_as) > 0 else 0.0
    rows = []
    temps_peaks = []

    for idx_s in s_peaks_idx:
        pos_s = float(x_s[idx_s])
        int_s = float(y_s[idx_s])
        if pos_s > as_max_x + tol_cm:
            classification = "Out of AS range"
            matched_as_pos = np.nan
            ratio_as_s = np.nan
            t_est = np.nan
        elif len(as_peak_pos) > 0:
            diffs = np.abs(as_peak_pos - pos_s)
            best_j = int(np.argmin(diffs))
            if diffs[best_j] <= float(tol_cm):
                classification = "Confirmed Raman"
                matched_as_pos = float(as_peak_pos[best_j])
                int_as = float(y_as[as_peaks_idx[best_j]])
                ratio_as_s = int_as / int_s if int_s > 0 else np.nan
                t_est = np.nan
                if np.isfinite(ratio_as_s) and 0 < ratio_as_s < 1.0:
                    freq_corr = ((nu0 + pos_s) / max(nu0 - pos_s, 1.0)) ** 3
                    denom = np.log((1.0 / ratio_as_s) * freq_corr)
                    if denom > 0:
                        t_val = (hc_kb * pos_s) / denom
                        if 50.0 <= t_val <= 2500.0:
                            t_est = t_val
                            temps_peaks.append(t_val)
            else:
                classification = "PL / Non-Raman"
                matched_as_pos = np.nan
                ratio_as_s = np.nan
                t_est = np.nan
        else:
            classification = "PL / Non-Raman"
            matched_as_pos = np.nan
            ratio_as_s = np.nan
            t_est = np.nan

        rows.append({
            'Stokes Pos (cm⁻¹)': round(pos_s, 1),
            'Anti-Stokes Pos (cm⁻¹)': round(matched_as_pos, 1) if np.isfinite(matched_as_pos) else np.nan,
            'Classification': classification,
            'I_Stokes': int_s,
            'I_AS / I_S': round(ratio_as_s, 4) if np.isfinite(ratio_as_s) else np.nan,
            'T_est (K)': round(t_est, 1) if np.isfinite(t_est) else np.nan,
        })

    peaks_df = pd.DataFrame(rows)
    temp_median = float(np.median(temps_peaks)) if temps_peaks else temp_from_slope
    return {
        'peaks_df': peaks_df,
        'y_as_pos': y_as_pos,
        'boltz_trend_y': boltz_trend_y,
        'temp_from_slope': temp_from_slope,
        'temp_est': temp_median,
    }


def create_dual_y_antistokes_plot(x_s, y_s, x_as, y_as_pos, boltz_trend_y, peaks_df,
                                  name_s, name_as, x_label, show_trend=True,
                                  show_labels=True, fig_width=10.5, fig_height=5.8,
                                  line_width=1.4, show_grid=True):
    """Журнальный график Dual-Y: Anti-Stokes (Log, слева) + Stokes (Linear, справа)."""
    col_as = '#1f4e79'     # глубокий синий для антистокса
    col_s = '#c0392b'      # научный карминовый для стокса
    col_trend = '#7f8c8d'  # нейтральный серый для тренда Больцмана

    fig, ax_as = plt.subplots(figsize=(fig_width, fig_height), facecolor='white')
    ax_s = ax_as.twinx()

    # 1. Антистокс (левая ось, логарифмическая)
    l1, = ax_as.plot(x_as, y_as_pos, color=col_as, lw=line_width, label=f"Anti-Stokes: {name_as}", zorder=4)
    lines = [l1]
    if show_trend and boltz_trend_y is not None:
        l_tr, = ax_as.plot(x_as, boltz_trend_y, color=col_trend, lw=1.1, linestyle='--',
                           label="Boltzmann exponential trend", zorder=3)
        lines.append(l_tr)

    ax_as.set_yscale('log')
    ax_as.set_xlabel(x_label, fontsize=11, fontweight='bold')
    ax_as.set_ylabel("Anti-Stokes Intensity (a.u., log)", fontsize=10.5, fontweight='bold', color=col_as)
    ax_as.tick_params(axis='y', colors=col_as, direction='in', which='both', length=5, width=1.0)
    ax_as.tick_params(axis='x', direction='in', length=5, width=1.0)
    ax_as.spines['left'].set_color(col_as)
    ax_as.spines['left'].set_linewidth(1.3)
    ax_as.grid(show_grid, alpha=0.22, linestyle='--', which='major')

    # 2. Стокс (правая ось, линейная)
    l2, = ax_s.plot(x_s, y_s, color=col_s, lw=line_width, label=f"Stokes: {name_s}", zorder=5)
    ax_s.fill_between(x_s, float(np.min(y_s)), y_s, color=col_s, alpha=0.10, zorder=2)
    lines.append(l2)

    ax_s.set_ylabel("Stokes Intensity (a.u., linear)", fontsize=10.5, fontweight='bold', color=col_s)
    ax_s.tick_params(axis='y', colors=col_s, direction='in', length=5, width=1.0)
    ax_s.spines['right'].set_color(col_s)
    ax_s.spines['right'].set_linewidth(1.3)

    # 3. Маркировка Confirmed Raman и PL / Non-Raman
    if peaks_df is not None and not peaks_df.empty:
        y_s_max = float(np.max(y_s)) if len(y_s) > 0 else 1.0
        y_s_min = float(np.min(y_s)) if len(y_s) > 0 else 0.0
        ax_s.set_ylim(y_s_min - (y_s_max - y_s_min) * 0.05, y_s_max + (y_s_max - y_s_min) * 0.18)

        pl_labeled = False
        for _, row in peaks_df.iterrows():
            pos = row['Stokes Pos (cm⁻¹)']
            cls = row['Classification']
            if cls == "Confirmed Raman":
                ax_as.axvline(pos, color='#1e8449', linestyle=':', lw=1.0, alpha=0.75, zorder=1)
                if show_labels:
                    ax_s.text(pos, y_s_max + (y_s_max - y_s_min) * 0.04, f"{pos:.0f}",
                              fontsize=7.8, fontweight='bold', color='#1e8449',
                              ha='center', va='bottom', rotation=45)
            elif cls == "PL / Non-Raman":
                span_w = max((float(x_s[-1]) - float(x_s[0])) * 0.015, 8.0)
                ax_as.axvspan(pos - span_w, pos + span_w, color='#f39c12', alpha=0.18,
                              label="PL / Non-Raman" if not pl_labeled else None, zorder=1)
                pl_labeled = True
                if show_labels:
                    ax_s.text(pos, y_s_max + (y_s_max - y_s_min) * 0.04, f"PL {pos:.0f}",
                              fontsize=7.5, fontweight='bold', color='#b9770e',
                              ha='center', va='bottom', rotation=45)

    x_lo = min(float(x_s[0]), float(x_as[0]))
    x_hi = max(float(x_s[-1]), float(x_as[-1]))
    ax_as.set_xlim(x_lo, x_hi)

    # Объединенная легенда
    lbls = [l.get_label() for l in lines]
    ax_s.legend(lines, lbls, loc='upper right', fontsize=8.5, frameon=True,
                facecolor='white', edgecolor='#2c3e50', framealpha=0.95)
    ax_as.set_title("Stokes vs. Anti-Stokes Verification (Dual-Y Scale)", fontsize=12, fontweight='bold', pad=10)
    plt.tight_layout()
    return fig


def create_mirror_butterfly_plot(x_s, y_s, x_as, y_as, peaks_df, name_s, name_as, x_label,
                                 apply_boltzmann=True, temp_k=300.0, laser_nm=532.0,
                                 show_labels=True, fig_width=10.5, fig_height=5.8,
                                 line_width=1.4, show_grid=True):
    """Зеркальный график (Butterfly): Stokes вверх (+I), Anti-Stokes вниз (-I)."""
    y_as_proc = boltzmann_compensate_antistokes(x_as, y_as, temp_k=temp_k, laser_nm=laser_nm) if apply_boltzmann else y_as.copy()

    # Нормировка обоих крыльев на [0, 1] для наглядного зеркального сравнения
    ys_n = (y_s - np.min(y_s)) / (np.max(y_s) - np.min(y_s) + 1e-12)
    yas_n = (y_as_proc - np.min(y_as_proc)) / (np.max(y_as_proc) - np.min(y_as_proc) + 1e-12)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height), facecolor='white')
    ax.axhline(0, color='#2c3e50', lw=1.1, zorder=3)

    ax.plot(x_s, ys_n, color='#c0392b', lw=line_width, label=f"Stokes (+): {name_s}", zorder=4)
    ax.fill_between(x_s, 0, ys_n, color='#c0392b', alpha=0.16, zorder=2)

    as_lbl = f"Anti-Stokes (−, Boltzmann {temp_k:.0f} K): {name_as}" if apply_boltzmann else f"Anti-Stokes (−, raw): {name_as}"
    ax.plot(x_as, -yas_n, color='#1f4e79', lw=line_width, label=as_lbl, zorder=4)
    ax.fill_between(x_as, 0, -yas_n, color='#1f4e79', alpha=0.16, zorder=2)

    if peaks_df is not None and not peaks_df.empty:
        for _, row in peaks_df.iterrows():
            pos = row['Stokes Pos (cm⁻¹)']
            cls = row['Classification']
            if cls == "Confirmed Raman":
                ax.axvline(pos, color='#1e8449', linestyle='--', lw=0.9, alpha=0.7, zorder=1)
                if show_labels:
                    ax.text(pos, 1.05, f"{pos:.0f}", fontsize=7.8, fontweight='bold',
                            color='#1e8449', ha='center', va='bottom', rotation=45)
            elif cls == "PL / Non-Raman":
                span_w = max((float(x_s[-1]) - float(x_s[0])) * 0.015, 8.0)
                ax.axvspan(pos - span_w, pos + span_w, color='#f39c12', alpha=0.18, zorder=1)
                if show_labels:
                    ax.text(pos, 1.05, f"PL {pos:.0f}", fontsize=7.5, fontweight='bold',
                            color='#b9770e', ha='center', va='bottom', rotation=45)

    ax.set_ylim(-1.18, 1.24)
    ax.set_xlim(min(float(x_s[0]), float(x_as[0])), max(float(x_s[-1]), float(x_as[-1])))
    ax.set_xlabel(x_label, fontsize=11, fontweight='bold')
    ax.set_ylabel("Normalized Intensity (+Stokes / −Anti-Stokes)", fontsize=10, fontweight='bold')
    ax.set_title("Mirror (Butterfly) Stokes / Anti-Stokes Comparison", fontsize=12, fontweight='bold', pad=10)
    ax.legend(loc='lower right', fontsize=8.5, frameon=True, edgecolor='#2c3e50')
    ax.tick_params(direction='in', length=5, width=1.0)
    ax.grid(show_grid, alpha=0.25, linestyle='--')
    plt.tight_layout()
    return fig


def create_multilaser_dual_domain_plot(laser_series, right_axis_mode='Photon Energy (eV)',
                                       offset_step=0.8, fig_width=13, fig_height=5.5,
                                       line_width=1.4, show_grid=True):
    """
    Двухпанельный график для нескольких лазеров:
    Слева — Raman shift (cm⁻¹), справа — Photon Energy (eV) или Wavelength (nm).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fig_width, fig_height), facecolor='white')

    for idx, item in enumerate(laser_series):
        x_cm = item['x']
        y_raw = item['y']
        lam_exc = float(item['laser_nm'])
        col = item['color']
        lbl = f"{item['name']} ({lam_exc:g} nm)"

        y_n = (y_raw - np.min(y_raw)) / (np.max(y_raw) - np.min(y_raw) + 1e-12)
        y_off = y_n + idx * float(offset_step)

        # Левая панель: Raman shift (cm⁻¹)
        ax1.plot(x_cm, y_off, color=col, lw=line_width, label=lbl)

        # Пересчет в абсолютную длину волны (нм) и энергию (эВ)
        nu_abs = (1e7 / lam_exc) - x_cm
        valid = nu_abs > 100.0
        lam_abs = 1e7 / nu_abs[valid]
        x_right = (1239.84193 / lam_abs) if right_axis_mode.startswith('Photon') else lam_abs

        ax2.plot(x_right, y_off[valid], color=col, lw=line_width, label=lbl)

    ax1.set_xlabel("Raman Shift (cm⁻¹)", fontsize=11, fontweight='bold')
    ax1.set_ylabel("Normalized Intensity + Offset", fontsize=10.5, fontweight='bold')
    ax1.set_title("(a) Raman Domain — Raman peaks stay fixed", fontsize=11, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=8.5, frameon=True, edgecolor='#2c3e50')
    ax1.tick_params(direction='in', length=5, width=1.0)
    ax1.grid(show_grid, alpha=0.25, linestyle='--')

    ax2.set_xlabel(right_axis_mode, fontsize=11, fontweight='bold')
    ax2.set_ylabel("Normalized Intensity + Offset", fontsize=10.5, fontweight='bold')
    ax2.set_title("(b) Absolute Domain — PL bands stay fixed", fontsize=11, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=8.5, frameon=True, edgecolor='#2c3e50')
    ax2.tick_params(direction='in', length=5, width=1.0)
    ax2.grid(show_grid, alpha=0.25, linestyle='--')

    plt.tight_layout()
    return fig


@st.fragment
def render_raman_vs_pl_tab(cached, filtered_spectra, ordered_spectra):
    st.markdown('<div class="scientific-card">', unsafe_allow_html=True)
    st.subheader("🔬 Raman vs. Photoluminescence (Anti-Stokes & Multi-Laser)")
    st.markdown("*Separate true vibrational Raman modes from photoluminescence (PL) using Anti-Stokes symmetry or multi-laser excitation*")

    if not ordered_spectra or not filtered_spectra:
        st.warning("⚠️ No spectra loaded. Please upload spectra in the sidebar.")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    mode = st.radio(
        "Verification Mode",
        [
            "1. Dual-Y Overlay (Log Anti-Stokes + Linear Stokes)",
            "2. Mirror / Butterfly (Boltzmann-Compensated)",
            "3. Multi-Laser Verification (cm⁻¹ vs. eV / nm)"
        ],
        horizontal=True,
        key="rvpl_mode"
    )

    def _dl_buttons(fig, prefix):
        c1, c2 = st.columns(2)
        with c1:
            buf_png = BytesIO()
            fig.savefig(buf_png, format='png', dpi=600, bbox_inches='tight')
            st.download_button(
                "📥 Download PNG (600 dpi)", data=buf_png.getvalue(),
                file_name=f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                mime="image/png", use_container_width=True, key=f"rvpl_png_{prefix}"
            )
        with c2:
            buf_svg = BytesIO()
            fig.savefig(buf_svg, format='svg', bbox_inches='tight')
            st.download_button(
                "📥 Download Vector (SVG)", data=buf_svg.getvalue(),
                file_name=f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.svg",
                mime="image/svg+xml", use_container_width=True, key=f"rvpl_svg_{prefix}"
            )

    # --- РЕЖИМЫ 1 И 2: STOKES + ANTI-STOKES ---
    if mode.startswith("1.") or mode.startswith("2."):
        single_file = st.checkbox(
            "Single combined file (contains both −Δν Anti-Stokes and +Δν Stokes)",
            value=(len(ordered_spectra) == 1),
            key="rvpl_single_file"
        )

        c1, c2 = st.columns(2)
        with c1:
            stokes_name = st.selectbox(
                "Stokes spectrum" if not single_file else "Combined spectrum (−Δν to +Δν)",
                options=ordered_spectra,
                index=0,
                format_func=lambda x: x.replace('.txt', ''),
                key="rvpl_stokes_sel"
            )
        with c2:
            if not single_file:
                default_as_idx = min(1, len(ordered_spectra) - 1)
                antistokes_name = st.selectbox(
                    "Anti-Stokes spectrum",
                    options=ordered_spectra,
                    index=default_as_idx,
                    format_func=lambda x: x.replace('.txt', ''),
                    key="rvpl_antistokes_sel"
                )
            else:
                antistokes_name = stokes_name

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            notch_cutoff = st.number_input("Rayleigh notch cutoff (cm⁻¹)", 0.0, 300.0, 50.0, 5.0, key="rvpl_notch")
        with c2:
            zero_shift = st.number_input("Zero calibration shift (cm⁻¹)", -50.0, 50.0, 0.0, 0.5, key="rvpl_zero_shift")
        with c3:
            laser_nm = st.number_input("Laser wavelength (nm)", 200.0, 1200.0, 532.0, 1.0, key="rvpl_laser_nm")
        with c4:
            tol_cm = st.number_input("Peak match tolerance (±cm⁻¹)", 1.0, 30.0, 8.0, 1.0, key="rvpl_tol")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            x_max_lim = st.number_input("Max |Raman shift| (0 = auto)", 0.0, 5000.0, 1300.0, 50.0, key="rvpl_xmax")
        with c2:
            prom_s_pct = st.slider("Stokes peak sensitivity (%)", 1.0, 30.0, 5.0, 1.0, key="rvpl_prom_s")
        with c3:
            prom_as_pct = st.slider("Anti-Stokes sensitivity (%)", 1.0, 30.0, 5.0, 1.0, key="rvpl_prom_as")
        with c4:
            show_labels = st.checkbox("Show peak labels", value=True, key="rvpl_show_lbl")

        sp_s = filtered_spectra[stokes_name]['data']
        sp_as = filtered_spectra[antistokes_name]['data']

        x_s, y_s, x_as, y_as = _prepare_stokes_antistokes(
            sp_s['x'].values, sp_s['y'].values,
            sp_as['x'].values, sp_as['y'].values,
            zero_shift=zero_shift,
            notch_cutoff=notch_cutoff,
            x_max_limit=(x_max_lim if x_max_lim > 0 else None),
            single_file_mode=single_file
        )

        if len(x_s) < 5 or len(x_as) < 5:
            st.error("❌ Not enough data points in Stokes or Anti-Stokes region. Check notch cutoff, zero shift, or file selection.")
            st.markdown('</div>', unsafe_allow_html=True)
            return

        res = analyze_stokes_antistokes(
            x_s, y_s, x_as, y_as,
            prom_s_pct=prom_s_pct, prom_as_pct=prom_as_pct,
            tol_cm=tol_cm, laser_nm=laser_nm
        )
        peaks_df = res['peaks_df']

        n_raman = int((peaks_df['Classification'] == 'Confirmed Raman').sum()) if not peaks_df.empty else 0
        n_pl = int((peaks_df['Classification'] == 'PL / Non-Raman').sum()) if not peaks_df.empty else 0
        t_est_str = f"{res['temp_est']:.0f} K" if np.isfinite(res['temp_est']) else "N/A"

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Confirmed Raman Peaks", n_raman)
        with m2:
            st.metric("PL / Non-Raman Bands", n_pl)
        with m3:
            st.metric("Estimated Local Temp", t_est_str)

        if mode.startswith("1."):
            show_trend = st.checkbox("Show Boltzmann exponential trend on Anti-Stokes", value=True, key="rvpl_show_trend")
            fig = create_dual_y_antistokes_plot(
                x_s, y_s, x_as, res['y_as_pos'], res['boltz_trend_y'], peaks_df,
                stokes_name.replace('.txt', ''), antistokes_name.replace('.txt', ''),
                cached['x_label'], show_trend=show_trend, show_labels=show_labels,
                fig_width=max(cached['fig_width'], 10), fig_height=max(cached['fig_height'] * 1.4, 5.5),
                line_width=cached['line_width'], show_grid=cached['show_grid']
            )
            st.pyplot(fig)
            _dl_buttons(fig, "stokes_antistokes_dual_y")
            plt.close(fig)
        else:
            cb1, cb2 = st.columns(2)
            with cb1:
                apply_boltz = st.checkbox("Apply Boltzmann compensation to Anti-Stokes", value=True, key="rvpl_apply_boltz")
            with cb2:
                default_t = float(np.clip(res['temp_est'], 100.0, 1000.0)) if np.isfinite(res['temp_est']) else 300.0
                temp_k = st.number_input("Temperature T (K) for compensation", 50.0, 2000.0, default_t, 10.0, key="rvpl_temp_k")
            fig = create_mirror_butterfly_plot(
                x_s, y_s, x_as, y_as, peaks_df,
                stokes_name.replace('.txt', ''), antistokes_name.replace('.txt', ''),
                cached['x_label'], apply_boltzmann=apply_boltz, temp_k=temp_k, laser_nm=laser_nm,
                show_labels=show_labels, fig_width=max(cached['fig_width'], 10),
                fig_height=max(cached['fig_height'] * 1.4, 5.5),
                line_width=cached['line_width'], show_grid=cached['show_grid']
            )
            st.pyplot(fig)
            _dl_buttons(fig, "stokes_antistokes_mirror")
            plt.close(fig)

        if not peaks_df.empty:
            st.markdown("#### 📋 Peak Classification Table (Raman vs. PL)")
            st.dataframe(peaks_df, use_container_width=True, hide_index=True)
            st.download_button(
                "📥 Download Classification Table (CSV)",
                data=peaks_df.to_csv(index=False),
                file_name=f"raman_vs_pl_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv", key="rvpl_csv_dl"
            )

    # --- РЕЖИМ 3: MULTI-LASER VERIFICATION ---
    else:
        if len(ordered_spectra) < 2:
            st.warning("⚠️ Please load at least 2 spectra acquired with different laser wavelengths.")
            st.markdown('</div>', unsafe_allow_html=True)
            return

        c1, c2 = st.columns(2)
        with c1:
            right_axis_mode = st.radio(
                "Right panel X-axis",
                ["Photon Energy (eV)", "Absolute Wavelength (nm)"],
                horizontal=True, key="rvpl_ml_axis"
            )
        with c2:
            offset_step = st.slider("Vertical offset step", 0.0, 2.0, 0.8, 0.1, key="rvpl_ml_offset")

        st.markdown("#### 🔦 Assign Laser Wavelength (nm) to Each Spectrum")
        laser_series = []
        default_lasers = [532.0, 632.8, 785.0, 488.0, 457.0]
        cols_l = st.columns(min(4, len(ordered_spectra)))
        for idx, s_name in enumerate(ordered_spectra):
            with cols_l[idx % len(cols_l)]:
                # Пробуем угадать длину волны из имени файла (например, 532, 633, 785)
                guess = default_lasers[idx % len(default_lasers)]
                for wl_cand in (457, 488, 514, 532, 633, 785, 830, 1064):
                    if str(wl_cand) in s_name:
                        guess = float(wl_cand)
                        break
                lam_val = st.number_input(
                    f"{s_name.replace('.txt', '')} (nm)",
                    min_value=200.0, max_value=1500.0, value=guess, step=1.0,
                    key=f"rvpl_wl_{s_name}"
                )
            sp = filtered_spectra[s_name]
            laser_series.append({
                'name': s_name.replace('.txt', ''),
                'x': sp['data']['x'].values,
                'y': sp['data']['y'].values,
                'laser_nm': lam_val,
                'color': sp['color'],
            })

        fig_ml = create_multilaser_dual_domain_plot(
            laser_series, right_axis_mode=right_axis_mode,
            offset_step=offset_step, line_width=cached['line_width'],
            show_grid=cached['show_grid']
        )
        st.pyplot(fig_ml)
        _dl_buttons(fig_ml, "multilaser_raman_vs_pl")
        plt.close(fig_ml)

    st.markdown('</div>', unsafe_allow_html=True)


# ============================ MAIN ============================

def main():
    import os
    from PIL import Image

    logo_path = "logo.png"
    if os.path.exists(logo_path):
        logo = Image.open(logo_path)
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.image(logo, width=250, use_container_width=False)
            st.markdown("""
            <div style="text-align: center;">
                <h1 style="margin: 0; color: white; font-size: 2rem; font-weight: 700;">SpectrAnalys</h1>
                <p style="margin: 0.5rem 0 0 0; color: white; opacity: 0.9;">Advanced Spectroscopic Data Analysis Platform | High-Precision Peak Detection & Correlation Analysis</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="custom-header">
            <h1>🔬 SpectrAnalys</h1>
            <p>Advanced Spectroscopic Data Analysis Platform | High-Precision Peak Detection & Correlation Analysis</p>
        </div>
        """, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown('<div class="scientific-card">', unsafe_allow_html=True)

        st.markdown("### 📚 Documentation")
        instruction_content = load_instruction_html()
        if instruction_content:
            b64_instruction = base64.b64encode(instruction_content.encode('utf-8')).decode()
            st.markdown(f"""
            <div style="margin-bottom: 0.5rem;">
                <a href="data:text/html;base64,{b64_instruction}" download="SpectrAnalys_Instruction.html" 
                   style="display: inline-block; 
                          background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                          color: white; 
                          padding: 8px 16px; 
                          border-radius: 8px; 
                          text-decoration: none;
                          font-weight: 500;
                          font-size: 0.9rem;
                          width: 100%;
                          text-align: center;
                          transition: all 0.3s;">
                    📖 Download Full Instruction (HTML)
                </a>
            </div>
            """, unsafe_allow_html=True)
            st.caption("💡 Complete user guide with detailed workflow")
        else:
            st.warning("⚠️ Instruction file not found. Please ensure 'instruction.html' is in the root folder.")

        st.markdown("---")
        st.markdown("### 📁 Data Import")
        uploaded_files = st.file_uploader(
            "Upload spectra files (.txt format, tab-separated)",
            type=['txt'],
            accept_multiple_files=True,
            key=f"file_uploader_{st.session_state.uploader_key}"
        )

        if uploaded_files and st.session_state.get('spectra_loaded', False):
            col1, col2 = st.columns([3, 1])
            with col1:
                if st.button("🗑️ Remove all spectra", type="secondary", use_container_width=True):
                    st.session_state.uploader_key = st.session_state.uploader_key + 1
                    keys_to_keep = ['uploader_key']
                    for key in list(st.session_state.keys()):
                        if key not in keys_to_keep:
                            del st.session_state[key]
                    st.rerun()
            with col2:
                st.markdown("")

        if uploaded_files:
            st.success(f"✅ Loaded {len(uploaded_files)} files")

            spectra_data = {}
            for file in uploaded_files:
                data = load_spectrum(file)
                if data is not None:
                    spectra_data[file.name] = {
                        'data': data,
                        'color': None
                    }

            if spectra_data:
                st.markdown("---")
                st.markdown("### 📋 Spectrum Selection")

                selected_spectra = st.multiselect(
                    "Choose spectra to display",
                    options=list(spectra_data.keys()),
                    default=list(spectra_data.keys())
                )

                if selected_spectra:
                    ordered_spectra = []
                    for name in selected_spectra:
                        ordered_spectra.append(name)

                    st.markdown("---")
                    st.markdown("### ⚙️ Processing Options")

                    common_x_range = st.checkbox("Align all spectra to common x range", value=False)

                    st.markdown("#### 📊 X-axis Ranges")
                    x_range_option = st.radio(
                        "Select range mode",
                        ["Full range", "Custom ranges (multiple)"]
                    )

                    x_ranges = None
                    if x_range_option == "Custom ranges (multiple)":
                        range_input = st.text_area(
                            "Enter ranges (e.g., 100-150, 350-450, 600-800)",
                            placeholder="100-150, 350-450, 600-800",
                            help="Each range will be displayed as a separate segment on the same graph"
                        )
                        if range_input:
                            x_ranges = parse_x_ranges(range_input)
                            if x_ranges:
                                st.info(f"📌 Selected {len(x_ranges)} ranges: {', '.join([f'{r[0]:.0f}-{r[1]:.0f}' for r in x_ranges])}")

                    st.markdown("#### 🏷️ Axis Labels")
                    x_label = st.text_input("X-axis label", value="Raman shift (cm⁻¹)")
                    y_label = st.text_input("Y-axis label", value="Intensity (a.u.)")

                    st.markdown("#### 📐 Normalization")

                    if x_range_option == "Custom ranges (multiple)":
                        norm_options = ["Maximum intensity", "Peak intensity (range)", "Maximum rest intensity"]
                    else:
                        norm_options = ["Maximum intensity", "Peak intensity (range)"]

                    norm_method = st.selectbox(
                        "Normalization method",
                        norm_options,
                        index=0
                    )

                    norm_range = None
                    if norm_method == "Peak intensity (range)":
                        norm_range_input = st.text_input(
                            "Peak range for normalization (e.g., 800-1000)",
                            placeholder="800-1000"
                        )
                        if norm_range_input:
                            try:
                                start, end = norm_range_input.split('-')
                                norm_range = (float(start), float(end))
                            except:
                                st.warning("Invalid range format")

                    st.markdown("#### 🧹 Preprocessing")
                    st.markdown("*Applied automatically to all spectra before normalization and display*")

                    with st.expander("Despike (Whitaker–Hayes)", expanded=False):
                        despike_enabled = st.checkbox(
                            "Enable despike",
                            value=st.session_state.preprocessing_params.get('despike_enabled', False),
                            key="pp_despike_enabled"
                        )
                        despike_kernel_size = st.slider(
                            "Kernel size",
                            min_value=1, max_value=15,
                            value=int(st.session_state.preprocessing_params.get('despike_kernel_size', 3)),
                            step=1, key="pp_despike_kernel"
                        )
                        despike_threshold = st.number_input(
                            "Threshold (modified z-score)",
                            min_value=1.0, max_value=30.0,
                            value=float(st.session_state.preprocessing_params.get('despike_threshold', 8.0)),
                            step=0.5, key="pp_despike_threshold"
                        )

                    with st.expander("Denoise", expanded=False):
                        denoise_enabled = st.checkbox(
                            "Enable denoise",
                            value=st.session_state.preprocessing_params.get('denoise_enabled', False),
                            key="pp_denoise_enabled"
                        )
                        denoise_options = ['SavGol', 'Gaussian', 'Whittaker', 'Kernel', 'Wavelet (WSD)', 'Kalman']
                        cur_den = st.session_state.preprocessing_params.get('denoise_method', 'SavGol')
                        denoise_method = st.selectbox(
                            "Denoise method",
                            options=denoise_options,
                            index=denoise_options.index(cur_den) if cur_den in denoise_options else 0,
                            key="pp_denoise_method"
                        )
                        if denoise_method == 'SavGol':
                            denoise_window_length = st.slider(
                                "Window length",
                                min_value=3, max_value=51,
                                value=int(st.session_state.preprocessing_params.get('denoise_window_length', 9)),
                                step=2, key="pp_denoise_wl"
                            )
                            denoise_polyorder = st.slider(
                                "Polyorder",
                                min_value=1, max_value=7,
                                value=int(st.session_state.preprocessing_params.get('denoise_polyorder', 3)),
                                step=1, key="pp_denoise_po"
                            )
                            denoise_sigma = st.session_state.preprocessing_params.get('denoise_sigma', 1.0)
                            denoise_lam = st.session_state.preprocessing_params.get('denoise_lam', 1e3)
                            denoise_kernel_type = st.session_state.preprocessing_params.get('denoise_kernel_type', 'hanning')
                            denoise_kernel_size = st.session_state.preprocessing_params.get('denoise_kernel_size', 11)
                        elif denoise_method == 'Gaussian':
                            denoise_sigma = st.slider(
                                "Sigma",
                                min_value=0.1, max_value=10.0,
                                value=float(st.session_state.preprocessing_params.get('denoise_sigma', 1.0)),
                                step=0.1, key="pp_denoise_sigma"
                            )
                            denoise_window_length = st.session_state.preprocessing_params.get('denoise_window_length', 9)
                            denoise_polyorder = st.session_state.preprocessing_params.get('denoise_polyorder', 3)
                            denoise_lam = st.session_state.preprocessing_params.get('denoise_lam', 1e3)
                            denoise_kernel_type = st.session_state.preprocessing_params.get('denoise_kernel_type', 'hanning')
                            denoise_kernel_size = st.session_state.preprocessing_params.get('denoise_kernel_size', 11)
                        elif denoise_method == 'Whittaker':
                            denoise_lam = st.number_input(
                                "Lambda",
                                min_value=1.0, max_value=1e10,
                                value=float(st.session_state.preprocessing_params.get('denoise_lam', 1e3)),
                                step=100.0, format="%.2e", key="pp_denoise_lam"
                            )
                            denoise_window_length = st.session_state.preprocessing_params.get('denoise_window_length', 9)
                            denoise_polyorder = st.session_state.preprocessing_params.get('denoise_polyorder', 3)
                            denoise_sigma = st.session_state.preprocessing_params.get('denoise_sigma', 1.0)
                            denoise_kernel_type = st.session_state.preprocessing_params.get('denoise_kernel_type', 'hanning')
                            denoise_kernel_size = st.session_state.preprocessing_params.get('denoise_kernel_size', 11)
                        else:
                            denoise_kernel_type = st.selectbox(
                                "Kernel type",
                                options=['flat', 'hanning', 'hamming', 'bartlett', 'blackman'],
                                index=['flat', 'hanning', 'hamming', 'bartlett', 'blackman'].index(
                                    st.session_state.preprocessing_params.get('denoise_kernel_type', 'hanning')),
                                key="pp_denoise_ktype"
                            )
                            denoise_kernel_size = st.slider(
                                "Kernel size",
                                min_value=3, max_value=51,
                                value=int(st.session_state.preprocessing_params.get('denoise_kernel_size', 11)),
                                step=2, key="pp_denoise_ksize"
                            )
                            denoise_window_length = st.session_state.preprocessing_params.get('denoise_window_length', 9)
                            denoise_polyorder = st.session_state.preprocessing_params.get('denoise_polyorder', 3)
                            denoise_sigma = st.session_state.preprocessing_params.get('denoise_sigma', 1.0)
                            denoise_lam = st.session_state.preprocessing_params.get('denoise_lam', 1e3)

                    with st.expander("Baseline correction", expanded=False):
                        baseline_enabled = st.checkbox(
                            "Enable baseline correction",
                            value=st.session_state.preprocessing_params.get('baseline_enabled', False),
                            key="pp_baseline_enabled"
                        )
                        baseline_methods = ['AsLS', 'IAsLS', 'airPLS', 'arPLS', 'drPLS', 'IarPLS', 'asPLS',
                                            'Poly', 'ModPoly', 'IModPoly', 'Goldindec', 'IRSQR', 'CornerCutting', 'FABC']
                        baseline_method = st.selectbox(
                            "Baseline method",
                            options=baseline_methods,
                            index=baseline_methods.index(st.session_state.preprocessing_params.get('baseline_method', 'asPLS')),
                            key="pp_baseline_method"
                        )
                        if st.button("🤖 Auto-estimate λ (airPLS/arPLS)", use_container_width=True, key="pp_auto_bl_btn"):
                            first_name = ordered_spectra[0]
                            y_sample = spectra_data[first_name]['data']['y'].values
                            est = auto_estimate_airpls_params(y_sample)
                            st.session_state.preprocessing_params['baseline_lam'] = est['lam']
                            st.session_state.preprocessing_params['baseline_max_iter'] = est['max_iter']
                            st.session_state.preprocessing_params['baseline_diff_order'] = est['diff_order']
                            st.session_state.preprocessing_params['baseline_tol'] = est['tol']
                            st.success(f"Estimated λ = {est['lam']:.2e}")
                        preset_options = ['Raman', 'Fluorescence', 'Polynomial', 'Aggressive']
                        preset = st.selectbox(
                            "Preset",
                            options=preset_options,
                            index=preset_options.index(st.session_state.preprocessing_params.get('baseline_preset', 'Raman')) if st.session_state.preprocessing_params.get('baseline_preset', 'Raman') in preset_options else 0,
                            key="pp_baseline_preset"
                        )
                        if preset == 'Raman':
                            preset_lam, preset_p, preset_diff, preset_poly = 1e5, 1e-2, 2, 3
                        elif preset == 'Fluorescence':
                            preset_lam, preset_p, preset_diff, preset_poly = 1e6, 1e-3, 2, 3
                        elif preset == 'Polynomial':
                            preset_lam, preset_p, preset_diff, preset_poly = 1e5, 1e-2, 2, 3
                        else:
                            preset_lam, preset_p, preset_diff, preset_poly = 1e7, 1e-4, 3, 2

                        baseline_lam = st.number_input(
                            "Lambda",
                            min_value=1.0, max_value=1e12,
                            value=float(st.session_state.preprocessing_params.get('baseline_lam', preset_lam)),
                            step=1000.0, format="%.2e", key="pp_baseline_lam"
                        )
                        baseline_p = st.number_input(
                            "p (asymmetry)",
                            min_value=0.0, max_value=1.0,
                            value=float(st.session_state.preprocessing_params.get('baseline_p', preset_p)),
                            step=0.001, format="%.4f", key="pp_baseline_p"
                        )
                        baseline_diff_order = st.number_input(
                            "diff_order",
                            min_value=1, max_value=5,
                            value=int(st.session_state.preprocessing_params.get('baseline_diff_order', preset_diff)),
                            step=1, key="pp_baseline_diff"
                        )
                        baseline_poly_order = st.number_input(
                            "poly_order",
                            min_value=1, max_value=15,
                            value=int(st.session_state.preprocessing_params.get('baseline_poly_order', preset_poly)),
                            step=1, key="pp_baseline_poly"
                        )
                        baseline_max_iter = st.number_input(
                            "max_iter",
                            min_value=1, max_value=500,
                            value=int(st.session_state.preprocessing_params.get('baseline_max_iter', 50)),
                            step=1, key="pp_baseline_maxiter"
                        )
                        baseline_tol = st.number_input(
                            "tol",
                            min_value=1e-8, max_value=1.0,
                            value=float(st.session_state.preprocessing_params.get('baseline_tol', 1e-3)),
                            step=1e-4, format="%.6f", key="pp_baseline_tol"
                        )

                    show_baseline = st.checkbox(
                        "Show removed baseline on plots (diagnostics)",
                        value=st.session_state.preprocessing_params.get('show_baseline', False),
                        key="pp_show_baseline"
                    )

                    st.session_state.preprocessing_params = {
                        'despike_enabled': despike_enabled,
                        'despike_kernel_size': despike_kernel_size,
                        'despike_threshold': despike_threshold,
                        'denoise_enabled': denoise_enabled,
                        'denoise_method': denoise_method,
                        'denoise_window_length': denoise_window_length,
                        'denoise_polyorder': denoise_polyorder,
                        'denoise_sigma': denoise_sigma,
                        'denoise_lam': denoise_lam,
                        'denoise_kernel_type': denoise_kernel_type,
                        'denoise_kernel_size': denoise_kernel_size,
                        'baseline_enabled': baseline_enabled,
                        'baseline_method': baseline_method,
                        'baseline_preset': preset,
                        'baseline_lam': baseline_lam,
                        'baseline_p': baseline_p,
                        'baseline_diff_order': baseline_diff_order,
                        'baseline_poly_order': baseline_poly_order,
                        'baseline_max_iter': baseline_max_iter,
                        'baseline_tol': baseline_tol,
                        'show_baseline': show_baseline,
                    }

                    st.markdown("#### 📈 Offset Settings")
                    col1, col2 = st.columns(2)
                    with col1:
                        raw_offset_step = st.slider(
                            "Raw spectra offset step",
                            min_value=0.0, max_value=50000.0, value=1000.0, step=100.0,
                            key="raw_offset_step"
                        )
                    with col2:
                        norm_offset_step = st.slider(
                            "Normalized spectra offset step",
                            min_value=0.0, max_value=5.0, value=0.5, step=0.05,
                            key="norm_offset_step"
                        )

                    fill_area = st.checkbox("Fill area under normalized spectra", value=False)

                    fill_alpha = 0.3
                    if fill_area:
                        fill_alpha = st.slider(
                            "Fill transparency",
                            min_value=0.2, max_value=0.9, value=0.3, step=0.1,
                            help="0.2 = more transparent, 0.9 = more opaque"
                        )

                    subtract_min_intensity = st.checkbox("Subtract minimum intensity (start from zero)", value=False)

                    with st.expander("🔍 Inset / Zoom-in Settings", expanded=False):
                        inset_enabled = st.checkbox("Enable Zoom-in Inset on plots", value=False, key="inset_enabled_cb")
                        inset_config = {'enabled': False}
                        if inset_enabled:
                            if x_ranges is not None and len(x_ranges) > 1:
                                st.info("ℹ️ Inset is disabled when Broken Axis (2+ X ranges) is active.")
                            else:
                                all_x_vals = np.concatenate([spectra_data[n]['data']['x'].values for n in ordered_spectra])
                                g_xmin, g_xmax = float(np.min(all_x_vals)), float(np.max(all_x_vals))
                                c_in1, c_in2 = st.columns(2)
                                with c_in1:
                                    inset_x_min = st.number_input("Zoom X min", value=g_xmin + (g_xmax - g_xmin) * 0.2, key="inset_xmin")
                                with c_in2:
                                    inset_x_max = st.number_input("Zoom X max", value=g_xmin + (g_xmax - g_xmin) * 0.4, key="inset_xmax")
                                inset_pos = st.selectbox(
                                    "Inset position",
                                    ["Upper right", "Upper left", "Lower right", "Lower left"],
                                    index=0, key="inset_pos_sel"
                                )
                                inset_w = st.slider("Inset width", 0.20, 0.55, 0.38, 0.02, key="inset_w")
                                inset_h = st.slider("Inset height", 0.20, 0.55, 0.38, 0.02, key="inset_h")
                                show_conn = st.checkbox("Show connector lines", value=True, key="inset_conn")
                                pos_map = {
                                    "Upper right": [0.96 - inset_w, 0.95 - inset_h, inset_w, inset_h],
                                    "Upper left": [0.06, 0.95 - inset_h, inset_w, inset_h],
                                    "Lower right": [0.96 - inset_w, 0.08, inset_w, inset_h],
                                    "Lower left": [0.06, 0.08, inset_w, inset_h],
                                }
                                inset_config = {
                                    'enabled': True,
                                    'x_min': inset_x_min,
                                    'x_max': inset_x_max,
                                    'bounds': pos_map[inset_pos],
                                    'show_connectors': show_conn
                                }

                    st.markdown("#### 🎨 Plot Settings")
                    col1, col2 = st.columns(2)
                    with col1:
                        show_grid = st.checkbox("Show grid on plots", value=True)
                    with col2:
                        line_width = st.slider(
                            "Spectrum line thickness",
                            min_value=0.5, max_value=3.0, value=1.5, step=0.1
                        )

                    st.markdown("#### 📐 Plot Size (Width × Height)")
                    fig_size_options = {
                        "3×3": (3, 3),
                        "3×4": (4, 3),
                        "3×5": (5, 3),
                        "3×6": (6, 3),
                        "3×7": (7, 3),
                        "3×9": (9, 3)
                    }
                    selected_size = st.selectbox(
                        "Select plot dimensions (width × height in inches)",
                        options=list(fig_size_options.keys()),
                        index=2
                    )
                    fig_width, fig_height = fig_size_options[selected_size]

                    st.markdown("#### 🏷️ Legend Settings")
                    col1, col2 = st.columns(2)
                    with col1:
                        legend_fontsize = st.slider(
                            "Legend font size",
                            min_value=4, max_value=16, value=8, step=1,
                            key="legend_fontsize"
                        )
                    with col2:
                        legend_position = st.selectbox(
                            "Legend position",
                            options=["right", "best", "upper right", "upper left", "lower left", "lower right"],
                            index=0, key="legend_position"
                        )
                    legend_offset = st.slider(
                        "Legend offset from plot (0.5-2.0)",
                        min_value=0.5, max_value=2.0, value=1.02, step=0.02,
                        help="Higher value moves legend further right (for right position)"
                    )

                    st.markdown("---")
                    st.markdown("### 🎨 Gradient Color Assignment")
                    st.markdown("*Automatically assign colors to spectra using a gradient palette*")

                    gradient_palettes = {
                        'Reds_r': 'Red gradient (reversed)',
                        'RdBu_r': 'Red-Blue (diverging, reversed)',
                        'turbo': 'Turbo (improved jet)',
                        'twilight_shifted': 'Twilight Shifted (blue-red-purple)',
                        'Spectral': 'Spectral (rainbow)',
                        'coolwarm': 'Cool-Warm (diverging)',
                        'viridis': 'Viridis (perceptual)',
                        'plasma': 'Plasma (perceptual)',
                        'inferno': 'Inferno (perceptual)',
                        'magma': 'Magma (perceptual)',
                        'BrBG': 'Brown-Blue-Green (diverging)',
                        'twilight_shifted': 'Twilight Shifted (cyclic)'
                    }

                    selected_gradient_palette = st.selectbox(
                        "Select gradient palette",
                        options=list(gradient_palettes.keys()),
                        format_func=lambda x: gradient_palettes[x],
                        index=3, key="gradient_palette_select"
                    )
                    st.session_state.gradient_palette = selected_gradient_palette

                    if st.button("🎨 Apply gradient colors", use_container_width=True, key="apply_gradient_colors"):
                        with st.spinner("Applying gradient colors..."):
                            gradient_colors = apply_gradient_colors(ordered_spectra, selected_gradient_palette)
                            if gradient_colors:
                                st.session_state.gradient_colors_cache = gradient_colors
                                st.session_state.gradient_applied = True
                                st.session_state.gradient_version = st.session_state.get('gradient_version', 0) + 1
                                for name, hex_color in gradient_colors.items():
                                    if name in spectra_data:
                                        spectra_data[name]['color'] = hex_color
                                if st.session_state.cached_spectra_data is not None:
                                    st.session_state.cached_spectra_data['spectra_data'] = spectra_data
                                    st.session_state.cached_spectra_data['gradient_applied'] = True
                                    st.session_state.cached_spectra_data['gradient_palette'] = selected_gradient_palette
                                    st.session_state.cached_spectra_data['gradient_colors_cache'] = gradient_colors
                                    st.session_state.cached_spectra_data['gradient_version'] = st.session_state.gradient_version
                                st.success(f"✅ Gradient colors applied using {gradient_palettes[selected_gradient_palette]}!")
                                st.rerun()
                            else:
                                st.error("❌ Failed to apply gradient colors. Please try again.")

                    default_colors = [
                        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                        '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
                        '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5'
                    ]

                    for i, name in enumerate(ordered_spectra):
                        if name in spectra_data and spectra_data[name].get('color') is None:
                            spectra_data[name]['color'] = default_colors[i % len(default_colors)]

                    if st.session_state.gradient_applied and st.session_state.gradient_colors_cache:
                        for name in ordered_spectra:
                            if name in spectra_data and name in st.session_state.gradient_colors_cache:
                                spectra_data[name]['color'] = st.session_state.gradient_colors_cache[name]

                    st.markdown("---")
                    st.markdown("### 🎨 Color Assignment")
                    st.markdown("*Manually adjust individual spectrum colors (after applying gradient if needed)*")

                    default_colors = [
                        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                        '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
                        '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5'
                    ]

                    if st.session_state.gradient_applied and st.session_state.gradient_colors_cache:
                        for name in ordered_spectra:
                            if name in st.session_state.gradient_colors_cache:
                                spectra_data[name]['color'] = st.session_state.gradient_colors_cache[name]

                    colors = {}
                    gradient_version = st.session_state.get('gradient_version', 0)

                    for i, name in enumerate(ordered_spectra):
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.markdown(f"**{name.replace('.txt', '')}**")
                        with col2:
                            if st.session_state.gradient_applied and name in st.session_state.gradient_colors_cache:
                                current_color = st.session_state.gradient_colors_cache[name]
                            else:
                                current_color = spectra_data.get(name, {}).get('color', default_colors[i % len(default_colors)])
                            color_key = f"color_{name}_v{gradient_version}"
                            colors[name] = st.color_picker(
                                f"Color {i+1}",
                                value=current_color,
                                key=color_key
                            )

                    for i, name in enumerate(ordered_spectra):
                        if name in colors:
                            spectra_data[name]['color'] = colors[name]
                            if name in st.session_state.gradient_colors_cache:
                                st.session_state.gradient_colors_cache[name] = colors[name]
                        else:
                            default_color = default_colors[i % len(default_colors)]
                            spectra_data[name]['color'] = default_color
                            if st.session_state.cached_spectra_data is not None:
                                st.session_state.cached_spectra_data['spectra_data'] = spectra_data
                                if 'gradient_version' not in st.session_state.cached_spectra_data:
                                    st.session_state.cached_spectra_data['gradient_version'] = st.session_state.gradient_version

                    if st.session_state.cached_spectra_data is not None:
                        if st.session_state.gradient_applied and st.session_state.gradient_colors_cache:
                            for name in ordered_spectra:
                                if name in st.session_state.gradient_colors_cache:
                                    spectra_data[name]['color'] = st.session_state.gradient_colors_cache[name]
                                    st.session_state.cached_spectra_data['spectra_data'][name]['color'] = st.session_state.gradient_colors_cache[name]
                        else:
                            st.session_state.cached_spectra_data['spectra_data'] = spectra_data

                    st.session_state.spectra_loaded = True
                    st.session_state.cached_spectra_data = {
                        'spectra_data': spectra_data,
                        'ordered_spectra': ordered_spectra,
                        'x_label': x_label,
                        'y_label': y_label,
                        'norm_method': norm_method,
                        'norm_range': norm_range,
                        'raw_offset_step': raw_offset_step,
                        'norm_offset_step': norm_offset_step,
                        'fill_area': fill_area,
                        'fill_alpha': fill_alpha,
                        'subtract_min_intensity': subtract_min_intensity,
                        'show_grid': show_grid,
                        'line_width': line_width,
                        'x_ranges': x_ranges,
                        'common_x_range': common_x_range,
                        'fig_width': fig_width,
                        'fig_height': fig_height,
                        'legend_fontsize': legend_fontsize,
                        'legend_position': legend_position,
                        'legend_offset': legend_offset,
                        'gradient_palette': st.session_state.gradient_palette,
                        'gradient_applied': st.session_state.gradient_applied,
                        'gradient_colors_cache': st.session_state.gradient_colors_cache,
                        'preprocessing_params': st.session_state.preprocessing_params,
                        'inset_config': inset_config,
                    }

        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("""
        <div style="text-align: center; font-size: 0.8rem; color: #666;">
            <p>🔬 SpectrAnalys v2.0<br>Scientific Spectroscopic Analysis</p>
        </div>
        """, unsafe_allow_html=True)

    if uploaded_files and st.session_state.get('spectra_loaded', False) and st.session_state.cached_spectra_data:
        cached = st.session_state.cached_spectra_data
        spectra_data = cached['spectra_data']
        ordered_spectra = cached['ordered_spectra']
        x_ranges = cached['x_ranges']
        common_x_range = cached['common_x_range']
        norm_method = cached['norm_method']

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{len(ordered_spectra)}</div>
                <div class="metric-label">Spectra Loaded</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            if x_ranges:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{len(x_ranges)}</div>
                    <div class="metric-label">X-axis Ranges</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">Full</div>
                    <div class="metric-label">X-axis Range</div>
                </div>
                """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{norm_method[:10]}</div>
                <div class="metric-label">Normalization</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{'✓' if st.session_state.get('peak_enabled', False) else '✗'}</div>
                <div class="metric-label">Peak Analysis</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        current_spectra = spectra_data
        if common_x_range:
            current_spectra = align_x_ranges(current_spectra)

        preprocessing_params = cached.get('preprocessing_params', st.session_state.preprocessing_params)
        if (preprocessing_params.get('despike_enabled', False) or
                preprocessing_params.get('denoise_enabled', False) or
                preprocessing_params.get('baseline_enabled', False)):
            current_spectra = preprocess_spectra(current_spectra, preprocessing_params)

        filtered_spectra = {name: current_spectra[name] for name in ordered_spectra if name in current_spectra}

        tab_names = [
            "Combined Spectra Visualization",
            "Derivative Spectroscopy",
            "Advanced Peak Analysis",
            "Voigt Fitting",
            "Cumulative Area Analysis",
            "Parameter Correlation",
            "Compare Two Spectra",
            "Spectral Markers",
            "3D Graphs",
            "Heatmaps",
            "Publication Maps & 2D-COS",
            "ML, PCA & MCR-ALS",
            "Raman vs. PL (Anti-Stokes)"
        ]

        current_tab = st.session_state.active_tab
        if current_tab not in tab_names:
            current_tab = tab_names[0]
            st.session_state.active_tab = current_tab

        selected_tab = st.pills(
            "Select analysis view",
            options=tab_names,
            selection_mode="single",
            default=current_tab,
            key="active_tab_pills",
            label_visibility="collapsed"
        )
        if selected_tab is None:
            selected_tab = current_tab
        st.session_state.active_tab = selected_tab

        if selected_tab == "Combined Spectra Visualization":
            render_combined_tab(cached, filtered_spectra, x_ranges)
        elif selected_tab == "Derivative Spectroscopy":
            render_derivative_tab(cached, filtered_spectra, ordered_spectra)
        elif selected_tab == "Advanced Peak Analysis":
            render_peak_tab(cached, filtered_spectra)
        elif selected_tab == "Voigt Fitting":
            render_voigt_fit_tab(cached, filtered_spectra, ordered_spectra)
        elif selected_tab == "Cumulative Area Analysis":
            render_cumulative_area_tab(cached, filtered_spectra, ordered_spectra)
        elif selected_tab == "Parameter Correlation":
            render_correlation_tab(cached, filtered_spectra, ordered_spectra)
        elif selected_tab == "Compare Two Spectra":
            render_compare_tab(cached, filtered_spectra, ordered_spectra)
        elif selected_tab == "Spectral Markers":
            render_markers_tab(cached, filtered_spectra)
        elif selected_tab == "3D Graphs":
            render_3d_tab(cached, filtered_spectra, ordered_spectra)
        elif selected_tab == "Heatmaps":
            render_heatmap_tab(cached, filtered_spectra, ordered_spectra)
        elif selected_tab == "Publication Maps & 2D-COS":
            render_advanced_maps_tab(cached, filtered_spectra, ordered_spectra)
        elif selected_tab == "ML, PCA & MCR-ALS":
            render_ml_insights_tab(cached, filtered_spectra, ordered_spectra)
        elif selected_tab == "Raman vs. PL (Anti-Stokes)":
            render_raman_vs_pl_tab(cached, filtered_spectra, ordered_spectra)




        st.markdown("---")
        st.markdown('<div class="scientific-card">', unsafe_allow_html=True)
        st.subheader("📤 Data Export")

        col1, col2, col3 = st.columns(3)

        with col1:
            if filtered_spectra:
                export_data = pd.DataFrame()
                for name, spec in filtered_spectra.items():
                    data = spec['data']
                    temp_df = pd.DataFrame({
                        f"{name.replace('.txt', '')}_x": data['x'].values,
                        f"{name.replace('.txt', '')}_y": data['y'].values
                    })
                    if export_data.empty:
                        export_data = temp_df
                    else:
                        export_data = pd.concat([export_data, temp_df], axis=1)
                csv = export_data.to_csv(index=False)
                st.download_button(
                    label="📥 Export Raw Data (CSV)",
                    data=csv,
                    file_name=f"raw_spectra_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )

        with col2:
            if filtered_spectra:
                export_norm = pd.DataFrame()
                for name, spec in filtered_spectra.items():
                    data = spec['data']
                    y_norm = normalize_spectrum(
                        data['x'].values, data['y'].values,
                        cached['norm_method'], cached['norm_range'], cached['x_ranges']
                    )
                    temp_df = pd.DataFrame({
                        f"{name.replace('.txt', '')}_x": data['x'].values,
                        f"{name.replace('.txt', '')}_y_norm": y_norm
                    })
                    if export_norm.empty:
                        export_norm = temp_df
                    else:
                        export_norm = pd.concat([export_norm, temp_df], axis=1)
                csv_norm = export_norm.to_csv(index=False)
                st.download_button(
                    label="📥 Export Normalized Data (CSV)",
                    data=csv_norm,
                    file_name=f"normalized_spectra_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )

        with col3:
            session_info = f"""SpectrAnalys Analysis Session
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Spectra Files: {', '.join(ordered_spectra)}
Normalization Method: {cached['norm_method']}
X-axis Ranges: {cached['x_ranges'] if cached['x_ranges'] else 'Full range'}
Raw Offset Step: {cached['raw_offset_step']}
Normalized Offset Step: {cached['norm_offset_step']}
Fill Area: {cached['fill_area']}
Fill Transparency: {cached['fill_alpha']}
Subtract Minimum Intensity: {cached['subtract_min_intensity']}
Grid Enabled: {cached['show_grid']}
Line Width: {cached['line_width']}
Peak Analysis: {st.session_state.get('peak_enabled', False)}
Correlation Analysis: {st.session_state.get('correlation_enabled', False)}
Spectral Markers: {len(st.session_state.spectral_markers)} markers
3D Graphs Enabled: {st.session_state.get('enable_3d_graphs', False)}
3D Graphs Created: {st.session_state.get('graph3d_created', False)}
Gradient Colors Applied: {st.session_state.get('gradient_applied', False)}
Gradient Palette: {st.session_state.get('gradient_palette', 'Not applied')}
Preprocessing: despike={cached.get('preprocessing_params', {}).get('despike_enabled', False)}, denoise={cached.get('preprocessing_params', {}).get('denoise_enabled', False)}, baseline={cached.get('preprocessing_params', {}).get('baseline_enabled', False)} ({cached.get('preprocessing_params', {}).get('baseline_method', '-')})
Voigt Fit Result: {'present' if st.session_state.voigt_fit_result is not None else 'absent'}
"""
            st.download_button(
                label="📄 Export Session Info",
                data=session_info,
                file_name=f"spectranalys_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )

        st.markdown('</div>', unsafe_allow_html=True)

    else:
        st.markdown("## 🎯 Welcome to SpectrAnalys")
        st.markdown("Advanced spectroscopic data analysis platform for researchers and scientists")

        st.markdown("### 📖 Quick Start Guide:")
        st.markdown("""
        1. **Upload Data** - Select one or more .txt files with two columns (x y, tab-separated)
        2. **Configure Analysis** - Choose spectra, assign colors, set normalization and offset parameters
        3. **Preprocessing** - Optionally enable despike, denoise, and baseline correction
        4. **Visualize** - Explore combined spectra visualization with multiple display modes
        5. **Analyze Peaks** - Detect and characterize spectral peaks automatically
        6. **Voigt Fitting** - Decompose a single spectrum into Voigt/PseudoVoigt/Gaussian/Lorentzian profiles
        7. **Correlate Parameters** - Investigate relationships between spectral features and experimental parameters
        8. **Compare Spectra** - Analyze differences between two spectra with heatmap visualization
        9. **Add Markers** - Place vertical lines and regions to track spectral features
        10. **3D Visualization** - Explore spectra in 3D with surface and line plots
        11. **Heatmaps** - Generate heatmaps for temperature/concentration dependence
        12. **Export Results** - Download processed data, plots, and analysis results
        """)

        st.markdown("### ✨ Key Features:")
        st.markdown("""
        - 🔬 **Multi-Mode Visualization** - Raw, normalized, and offset spectra in one comprehensive view
        - 🧹 **Preprocessing Pipeline** - Despike (Whitaker–Hayes), denoise (SavGol/Gaussian/Whittaker/Kernel), and 14 baseline correction methods from pybaselines
        - 🧪 **Voigt Fitting** - Full peak decomposition for a single selected spectrum with iteration and residual analysis
        - 📊 **Broken Axis Support** - Display multiple x-axis ranges with gaps between them
        - 🎨 **Customizable Colors** - Individual color assignment for each spectrum
        - 📈 **Automatic Peak Detection** - Find peaks, calculate areas, and analyze intensities
        - 🔗 **Parameter Correlation** - Correlate spectral features with experimental parameters
        - 🔀 **Spectral Comparison** - Compare two spectra with difference analysis and heatmap visualization
        - 🔥 **Heatmap Generation** - Visualize spectral evolution as function of temperature or concentration
        - 📏 **Spectral Markers** - Add vertical lines and regions to track peak positions across conditions
        - 🎲 **3D Visualization** - Surface and line plots for comprehensive spectral analysis
        - 💾 **Data Export** - Download processed data in CSV format with publication-ready plots
        - 📐 **Multiple Normalization Methods** - Maximum intensity or custom peak range normalization
        - 📏 **Cumulative Offset** - Add offsets to spectra for clear visualization (1st: 0, 2nd: +step, 3rd: +2×step)
        - 🎛️ **Adjustable Transparency** - Control fill opacity from 0.2 to 0.9
        - ⚙️ **Grid & Line Thickness** - Customize plot appearance
        - 🎨 **Gradient Color Assignment** - Automatically assign colors using gradient palettes
        - ⚡ **Fragment Isolation** - Each tab runs independently for fast interactions
        """)

        st.markdown("### 📁 File Format:")
        st.markdown("Your .txt files should contain two columns separated by tabs:")
        st.code("""
100.5    1250.3
101.2    1248.7
102.0    1251.5
...
        """, language="text")

        st.markdown("**Ready to analyze your spectra? 👈 Upload your files using the sidebar to get started!**")

    st.markdown("""
    <div class="footer">
        <p>🔬 SpectrAnalys | Scientific Spectroscopic Analysis Platform | Built with Streamlit & Python</p>
        <p style="font-size: 0.75rem;">© 2026 SpectrAnalys | © developed by daM - Advanced Spectroscopy Data Analysis Tool</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
