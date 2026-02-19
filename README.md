<p align="center">
  <img src="sample_isobar.png" alt="Sample polar isobar plot" width="700" />
</p>

# Polar Isobar Generator

Lightweight Python utility to generate loudspeaker polar isobar heatmaps from REW-exported measurement text files.

## Features

- Parses REW polar measurement files named like `H 140.txt` or `V 30.txt`
- Supports files with or without REW header metadata
- Generates per-plane PNG heatmaps (horizontal/vertical)
- Fixed plotting ranges:
  - Frequency: 20 Hz to 20 kHz (log axis)
  - Angle: -180° to 180°
  - Relative SPL color range: 0 dB to -30 dB
- Optional mirror mode around 0°
- Fractional-octave smoothing (`none`, `1/3`, `1/6`, `1/12`, `1/24`, `1/48`)
- Optional normalization to a reference angle (nearest measured angle is used)
- Optional low-frequency omni merge below a cutoff frequency

## Input data format

Export off-axis sweeps from REW into .txt files. Ensure smoothing is disabled.
Place measurement files in `polar_data/`.

Expected filename format:

- `H <angle>.txt` for horizontal
- `V <angle>.txt` for vertical

Examples:

- `H 0.txt`
- `H 90.txt`
- `V 10.txt`

File content requirements:

- Column 1: frequency (Hz)
- Column 2: SPL (dB)
- Optional additional columns are ignored
- Optional REW header lines are automatically skipped

## Setup

1. Create/activate a Python environment (Python 3.10+ recommended).
2. Install dependencies:

```bash
pip install numpy plotly kaleido
```

> `kaleido` is required for PNG export with Plotly.

## Usage

Run from the project root:

```bash
python generate_polar_isobars.py
```

Default behavior:

- Input folder: `polar_data`
- Output folder: `output`
- PNG size: `1400x800`
- Mirror: enabled
- Smoothing: `1/12`
- Normalize: enabled
- Normalize angle: `10.0`
- Omni merge cutoff: `80 Hz`

## Command line options

```text
--data-dir PATH
--output-dir PATH
--width INT
--height INT
--mirror / --no-mirror
--smoothing {none,1/3,1/6,1/12,1/24,1/48}
--normalize / --no-normalize
--normalize-angle FLOAT
--omni-merge-cutoff-hz FLOAT
```

### Option notes

- `--normalize-angle`: the nearest available measured angle is used as the reference angle.
- `--omni-merge-cutoff-hz`:
  - frequencies below cutoff are forced to `0 dB` at all angles
  - set `<= 0` to disable

## Examples

Generate both planes with defaults:

```bash
python generate_polar_isobars.py --data-dir polar_data --output-dir output
```

Disable mirroring and normalization:

```bash
python generate_polar_isobars.py --no-mirror --no-normalize
```

Use 1/24 smoothing, normalize to 0°, and merge omni below 100 Hz:

```bash
python generate_polar_isobars.py --smoothing 1/24 --normalize-angle 0 --omni-merge-cutoff-hz 100
```

Export higher resolution images:

```bash
python generate_polar_isobars.py --width 2200 --height 1300
```

## Output

Generated files are written to `output/` as:

- `H_polar_isobar.png`
- `V_polar_isobar.png`

Only planes present in input data are generated.

## Troubleshooting

- **No output generated**: verify `polar_data` contains valid `H *.txt` and/or `V *.txt` files.
- **PNG export fails**: ensure `kaleido` is installed in the active environment.
- **Unexpected reference angle**: normalization uses the nearest measured angle to `--normalize-angle`.
