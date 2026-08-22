from pathlib import Path
import argparse

import synthesize_snapshot_hst as synth

DEFAULT_ROOT = Path(
    "/Users/linfel/didymos/conegen/rebound_runs/run_fabio_cone"
)
DEFAULT_DAYS = ("5.70", "11.86")
DEFAULT_RADIUS_MIN_M = 3.55648031e-4
DEFAULT_RADIUS_MAX_M = 1e-1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Synthesize all Fabio cone VSD snapshots.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--days", nargs="+", default=DEFAULT_DAYS)
    parser.add_argument("--radius-min", type=float, default=DEFAULT_RADIUS_MIN_M)
    parser.add_argument("--radius-max", type=float, default=DEFAULT_RADIUS_MAX_M)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    for vsd_id in range(1, 31):
        run_dir = args.root / f"run_fabio_vsd{vsd_id:02d}"
        for day in args.days:
            snapshot = run_dir / f"day_{day}_snapshots.pkl"
            output_dir = run_dir / "synthetic_hst" / f"day_{day}"
            if not snapshot.is_file():
                raise FileNotFoundError(snapshot)
            print(f"VSD {vsd_id:02d}, day {day}: {snapshot}")
            if not args.dry_run:
                synth.main([
                    str(snapshot),
                    "--day-code", f"day_{day}",
                    "--output-dir", str(output_dir),
                    "--radius-min", str(args.radius_min),
                    "--radius-max", str(args.radius_max),
                ])


if __name__ == "__main__":
    main()
