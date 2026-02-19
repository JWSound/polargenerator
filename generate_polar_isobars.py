import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import plotly.graph_objects as go


# User-facing defaults
DEFAULT_DATA_DIR = Path("polar_data")
DEFAULT_OUTPUT_DIR = Path("output")
DEFAULT_WIDTH = 1400
DEFAULT_HEIGHT = 800
DEFAULT_MIRROR = True
DEFAULT_SMOOTHING = "1/12"  # Options: none, 1/3, 1/6, 1/12, 1/24, 1/48
DEFAULT_NORMALIZE = True
DEFAULT_NORMALIZE_ANGLE = 10.0
DEFAULT_OMNI_MERGE_CUTOFF_HZ = 80.0

FREQ_MIN = 20.0
FREQ_MAX = 20000.0
ANGLE_MIN = -180
ANGLE_MAX = 180
N_FREQ_POINTS = 900
RELATIVE_DB_MAX = 0.0
RELATIVE_DB_MIN = -30.0
ISOBAR_ZSMOOTH = "best"
CUSTOM_COLORS = [
    "#00008F", "#0000FF", "#006FFF", "#00DFFF", "#4FFFBF",
    "#BFFF4F", "#FFDF00", "#FF6F00", "#FF0000", "#8F0000",
]

SMOOTHING_MAP = {
    "none": None,
    "1/3": 3,
    "1/6": 6,
    "1/12": 12,
    "1/24": 24,
    "1/48": 48,
}


def parse_filename(file_path: Path) -> Tuple[str, float]:
    stem = file_path.stem.strip()
    parts = stem.split()
    if len(parts) != 2:
        raise ValueError(f"Unexpected filename format: {file_path.name}")

    plane = parts[0].upper()
    if plane not in {"H", "V"}:
        raise ValueError(f"Unexpected plane prefix in filename: {file_path.name}")

    angle = float(parts[1])
    return plane, angle


def load_rew_file(file_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    frequency_values: List[float] = []
    spl_values: List[float] = []

    with file_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            parts = line.split("\t")
            if len(parts) < 2:
                parts = line.split()
            if len(parts) < 2:
                continue

            try:
                frequency_hz = float(parts[0])
                spl_db = float(parts[1])
            except ValueError:
                continue

            if np.isfinite(frequency_hz) and np.isfinite(spl_db) and frequency_hz > 0:
                frequency_values.append(frequency_hz)
                spl_values.append(spl_db)

    if not frequency_values:
        raise ValueError(f"No numeric frequency/SPL rows found in: {file_path}")

    frequencies = np.array(frequency_values, dtype=float)
    spl = np.array(spl_values, dtype=float)
    return frequencies, spl


def build_gaussian_kernel(sigma_points: float) -> np.ndarray:
    radius = max(1, int(np.ceil(3 * sigma_points)))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-(x ** 2) / (2 * sigma_points ** 2))
    kernel /= kernel.sum()
    return kernel


def smooth_fractional_octave(
    frequencies: np.ndarray,
    spl: np.ndarray,
    fraction: int | None,
) -> np.ndarray:
    if fraction is None:
        return spl

    total_octaves = np.log2(frequencies[-1] / frequencies[0])
    points_per_octave = len(frequencies) / total_octaves

    fwhm_points = points_per_octave / fraction
    sigma_points = max(0.5, fwhm_points / 2.355)

    kernel = build_gaussian_kernel(sigma_points)
    return np.convolve(spl, kernel, mode="same")


def build_angle_map(data_dir: Path) -> Dict[str, Dict[float, Tuple[np.ndarray, np.ndarray]]]:
    angle_map: Dict[str, Dict[float, Tuple[np.ndarray, np.ndarray]]] = {"H": {}, "V": {}}

    for file_path in sorted(data_dir.glob("*.txt")):
        plane, angle = parse_filename(file_path)
        frequencies, spl = load_rew_file(file_path)
        angle_map[plane][angle] = (frequencies, spl)

    return angle_map


def mirror_angles(
    plane_data: Dict[float, np.ndarray],
    mirror: bool,
) -> Dict[float, np.ndarray]:
    if not mirror:
        return dict(sorted(plane_data.items(), key=lambda item: item[0]))

    mirrored = dict(plane_data)
    for angle, values in list(plane_data.items()):
        mirrored_angle = -angle
        if mirrored_angle not in mirrored:
            mirrored[mirrored_angle] = values

    return dict(sorted(mirrored.items(), key=lambda item: item[0]))


def build_grid_for_plane(
    plane_data_raw: Dict[float, Tuple[np.ndarray, np.ndarray]],
    mirror: bool,
    smoothing_fraction: int | None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    freq_grid = np.logspace(np.log10(FREQ_MIN), np.log10(FREQ_MAX), N_FREQ_POINTS)

    processed_by_angle: Dict[float, np.ndarray] = {}
    for angle, (frequencies, spl) in plane_data_raw.items():
        in_range = (frequencies >= FREQ_MIN) & (frequencies <= FREQ_MAX)
        freq_in = frequencies[in_range]
        spl_in = spl[in_range]

        if len(freq_in) < 2:
            continue

        smoothed = smooth_fractional_octave(freq_in, spl_in, smoothing_fraction)
        interpolated = np.interp(freq_grid, freq_in, smoothed)
        processed_by_angle[angle] = interpolated

    processed_by_angle = mirror_angles(processed_by_angle, mirror)

    if not processed_by_angle:
        raise ValueError("No valid angle data available for grid generation.")

    angles_sorted = np.array(sorted(processed_by_angle.keys()), dtype=float)
    z = np.vstack([processed_by_angle[a] for a in angles_sorted])

    return freq_grid, angles_sorted, z


def normalize_to_reference_angle(
    z: np.ndarray,
    angles: np.ndarray,
    normalize: bool,
    normalize_angle: float,
) -> Tuple[np.ndarray, float]:
    if normalize:
        reference_index = int(np.argmin(np.abs(angles - normalize_angle)))
        reference_angle_used = float(angles[reference_index])
        reference_curve = z[reference_index]
        normalized = z - reference_curve[np.newaxis, :]
        return normalized, reference_angle_used

    peak_value = float(np.nanmax(z))
    normalized = z - peak_value
    return normalized, float("nan")


def clip_relative_range(z: np.ndarray) -> np.ndarray:
    return np.clip(z, RELATIVE_DB_MIN, RELATIVE_DB_MAX)


def merge_omni_below_cutoff(
    z_relative: np.ndarray,
    freq_grid: np.ndarray,
    cutoff_hz: float,
) -> np.ndarray:
    if cutoff_hz <= 0:
        return z_relative

    merged = z_relative.copy()
    below_cutoff = freq_grid < cutoff_hz
    merged[:, below_cutoff] = 0.0
    return merged


def make_discrete_colorscale(
    colors: List[str],
    min_db: float,
    max_db: float,
) -> List[List[float | str]]:
    boundaries = np.linspace(min_db, max_db, len(colors) + 1)
    norm = (boundaries - min_db) / (max_db - min_db)
    scale: List[List[float | str]] = []
    for i, color in enumerate(colors):
        scale.append([float(norm[i]), color])
        scale.append([float(norm[i + 1]), color])
    return scale


def build_overlay_grid_shapes(
    freq_ticks: List[float],
    angle_step: int = 30,
) -> List[dict]:
    shapes: List[dict] = []

    for freq in freq_ticks:
        if FREQ_MIN <= freq <= FREQ_MAX:
            shapes.append(
                dict(
                    type="line",
                    xref="x",
                    yref="y",
                    x0=freq,
                    x1=freq,
                    y0=ANGLE_MIN,
                    y1=ANGLE_MAX,
                    line=dict(color="#A8A8A8", width=.6),
                    layer="above",
                )
            )

    for angle in range(ANGLE_MIN, ANGLE_MAX + 1, angle_step):
        shapes.append(
            dict(
                type="line",
                xref="x",
                yref="y",
                x0=FREQ_MIN,
                x1=FREQ_MAX,
                y0=angle,
                y1=angle,
                line=dict(color="#A8A8A8", width=.6),
                layer="above",
            )
        )

    return shapes


def render_isobar_plot(
    plane: str,
    freq_grid: np.ndarray,
    angles: np.ndarray,
    z: np.ndarray,
    output_path: Path,
    width: int,
    height: int,
) -> None:
    plane_label = {"H": "Horizontal", "V": "Vertical"}.get(plane, plane)

    discrete_colorscale = make_discrete_colorscale(
        CUSTOM_COLORS,
        RELATIVE_DB_MIN,
        RELATIVE_DB_MAX,
    )
    colorbar_ticks = np.arange(RELATIVE_DB_MIN, RELATIVE_DB_MAX + 0.1, 3.0)

    fig = go.Figure(
        data=go.Heatmap(
            x=freq_grid,
            y=angles,
            z=z,
            colorscale=discrete_colorscale,
            zmin=RELATIVE_DB_MIN,
            zmax=RELATIVE_DB_MAX,
            zsmooth=ISOBAR_ZSMOOTH,
            colorbar=dict(title="Relative Level (dB)", tickvals=colorbar_ticks),
        )
    )

    tickvals = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]
    ticktext = ["20", "50", "100", "200", "500", "1k", "2k", "5k", "10k", "20k"]
    overlay_shapes = build_overlay_grid_shapes(tickvals, angle_step=30)

    fig.update_layout(
        title=f"{plane_label} Polar Isobar",
        shapes=overlay_shapes,
        xaxis=dict(
            title="Frequency (Hz)",
            type="log",
            range=[np.log10(FREQ_MIN), np.log10(FREQ_MAX)],
            tickvals=tickvals,
            ticktext=ticktext,
        ),
        yaxis=dict(
            title="Angle (deg)",
            range=[ANGLE_MIN, ANGLE_MAX],
            dtick=30,
            showgrid=True,
            gridcolor="#808080",
            gridwidth=1.5,
            layer="above traces",
        ),
        width=width,
        height=height,
        template="plotly_white",
    )

    fig.write_image(str(output_path), width=width, height=height)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate polar isobar heatmaps from REW-exported loudspeaker polar data."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument(
        "--mirror",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_MIRROR,
        help="Mirror polar data around 0 deg angle.",
    )
    parser.add_argument(
        "--smoothing",
        choices=list(SMOOTHING_MAP.keys()),
        default=DEFAULT_SMOOTHING,
        help="Fractional-octave smoothing.",
    )
    parser.add_argument(
        "--normalize",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_NORMALIZE,
        help="Normalize measurements to a specified reference angle.",
    )
    parser.add_argument(
        "--normalize-angle",
        type=float,
        default=DEFAULT_NORMALIZE_ANGLE,
        help="Reference angle in degrees used for normalization.",
    )
    parser.add_argument(
        "--omni-merge-cutoff-hz",
        type=float,
        default=DEFAULT_OMNI_MERGE_CUTOFF_HZ,
        help="Below this frequency, force all angles to 0 dB relative (set <= 0 to disable).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {args.data_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    angle_map = build_angle_map(args.data_dir)
    smoothing_fraction = SMOOTHING_MAP[args.smoothing]

    generated: List[Path] = []
    for plane in ("H", "V"):
        if not angle_map[plane]:
            continue

        freq_grid, angles, z = build_grid_for_plane(
            angle_map[plane],
            mirror=args.mirror,
            smoothing_fraction=smoothing_fraction,
        )

        z_relative, reference_angle_used = normalize_to_reference_angle(
            z,
            angles,
            normalize=args.normalize,
            normalize_angle=args.normalize_angle,
        )
        z_omni_merged = merge_omni_below_cutoff(
            z_relative,
            freq_grid,
            cutoff_hz=args.omni_merge_cutoff_hz,
        )
        z_clipped = clip_relative_range(z_omni_merged)

        output_path = args.output_dir / f"{plane}_polar_isobar.png"
        render_isobar_plot(
            plane=plane,
            freq_grid=freq_grid,
            angles=angles,
            z=z_clipped,
            output_path=output_path,
            width=args.width,
            height=args.height,
        )
        generated.append(output_path)

        if args.normalize:
            print(
                f"{plane}: normalized to {reference_angle_used:.1f} deg "
                f"(requested {args.normalize_angle:.1f} deg), clipped to "
                f"[{RELATIVE_DB_MIN:.0f}, {RELATIVE_DB_MAX:.0f}] dB, "
                f"omni merge < {args.omni_merge_cutoff_hz:.1f} Hz"
            )
        else:
            print(
                f"{plane}: normalized to global peak, clipped to "
                f"[{RELATIVE_DB_MIN:.0f}, {RELATIVE_DB_MAX:.0f}] dB, "
                f"omni merge < {args.omni_merge_cutoff_hz:.1f} Hz"
            )

    if generated:
        print("Generated:")
        for item in generated:
            print(f"  {item}")
    else:
        print("No output generated. Ensure data files exist for H and/or V planes.")


if __name__ == "__main__":
    main()
