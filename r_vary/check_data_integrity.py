"""Check the integrity of a single ``r_vary`` particle data file.

The main function is importable from notebooks and analysis pipelines. Running
this module directly checks ``conegen/cone_100000_id02/particles.txt`` by default.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import Any, Union

import numpy as np


DEFAULT_DATA_FILE = (
    Path(__file__).resolve().parents[4]
    / "conegen"
    / "cone_100000_id02"
    / "particles.txt"
)
VALUES_PER_PARTICLE = 8
SECONDS_PER_DAY = 86_400.0
MAX_ALLOWED_VALUE = 2 * 1.496e11  # 2 AU
MAX_ALLOWED_PARTICLES = 1_000_000


def check_data_integrity(
    data_file: Union[str, Path] = DEFAULT_DATA_FILE,
    *,
    max_allowed_value: float = MAX_ALLOWED_VALUE,
    max_allowed_particles: int = MAX_ALLOWED_PARTICLES,
    verbose: bool = True,
) -> dict[str, Any]:
    """Validate every frame in one binary ``r_vary`` particle file.

    Parameters
    ----------
    data_file
        File containing frames with an int32 particle count, float64 time,
        and eight float64 values per particle.
    max_allowed_value
        Largest permitted absolute particle-data value.
    max_allowed_particles
        Largest permitted particle count in a frame.
    verbose
        Print frame progress and any problems found.

    Returns
    -------
    dict
        A summary containing ``ok``, ``file``, ``frames``, ``times_days``,
        and ``issues``. No exception is raised for integrity failures.
    """
    path = Path(data_file).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Particle file not found: {path}")
    if max_allowed_value <= 0 or max_allowed_particles <= 0:
        raise ValueError("Integrity limits must be positive")

    issues: list[str] = []
    times_days: list[float] = []
    frame = 0

    with path.open("rb") as stream:
        while True:
            count_bytes = stream.read(4)
            if not count_bytes:
                break
            if len(count_bytes) != 4:
                issues.append(f"Frame {frame}: incomplete particle-count header")
                break

            time_bytes = stream.read(8)
            if len(time_bytes) != 8:
                issues.append(f"Frame {frame}: incomplete time header")
                break

            particle_count = struct.unpack("<i", count_bytes)[0]
            time_seconds = struct.unpack("<d", time_bytes)[0]
            day = time_seconds / SECONDS_PER_DAY
            times_days.append(day)

            if particle_count < 0 or particle_count > max_allowed_particles:
                issues.append(
                    f"Frame {frame} (day {day:.3f}): invalid particle count "
                    f"{particle_count}"
                )
                break  # An invalid count makes the next frame boundary unknowable.

            expected_values = VALUES_PER_PARTICLE * particle_count
            data = np.fromfile(stream, dtype="<f8", count=expected_values)
            if data.size != expected_values:
                issues.append(
                    f"Frame {frame} (day {day:.3f}): truncated data; expected "
                    f"{expected_values} values, found {data.size}"
                )
                break

            data = data.reshape(particle_count, VALUES_PER_PARTICLE)
            if not np.isfinite(time_seconds):
                issues.append(f"Frame {frame}: non-finite time value")
            if np.isnan(data).any():
                issues.append(f"Frame {frame} (day {day:.3f}): NaN value found")
            if np.isinf(data).any():
                issues.append(f"Frame {frame} (day {day:.3f}): infinity found")

            finite_data = data[np.isfinite(data)]
            if finite_data.size and np.max(np.abs(finite_data)) > max_allowed_value:
                maximum = np.max(np.abs(finite_data))
                issues.append(
                    f"Frame {frame} (day {day:.3f}): absolute value "
                    f"{maximum:.3e} exceeds {max_allowed_value:.3e}"
                )

            if verbose:
                print(
                    f"Frame {frame}: day={day:.3f}, "
                    f"particles={particle_count}, shape={data.shape}"
                )
            frame += 1

    result = {
        "ok": not issues,
        "file": path,
        "frames": frame,
        "times_days": np.asarray(times_days),
        "issues": issues,
    }
    if verbose:
        print(f"Checked {frame} frame(s): {'PASS' if result['ok'] else 'FAIL'}")
        for issue in issues:
            print(f"- {issue}")
    return result


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_file", nargs="?", type=Path, default=DEFAULT_DATA_FILE)
    args = parser.parse_args()
    return 0 if check_data_integrity(args.data_file)["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
