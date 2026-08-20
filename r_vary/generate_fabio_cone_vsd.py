from pathlib import Path
import argparse
import csv

import ejcone_gen as cone

DEFAULT_CSV = Path("/Users/linfel/didymos/conegen/vsd_parameters.csv")
DEFAULT_PARENT = Path("/Users/linfel/didymos/conegen/fabio_cone_vsd")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate every Fabio cone VSD case.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--count", type=int, default=cone.DEFAULT_PARTICLE_COUNT)
    parser.add_argument("--seed", type=int, default=cone.DEFAULT_SEED)
    parser.add_argument("--theta1", type=float, default=cone.DEFAULT_THETA_DEG[0])
    parser.add_argument("--theta2", type=float, default=cone.DEFAULT_THETA_DEG[1])
    parser.add_argument("--escape-speed", type=float,
                        default=cone.DEFAULT_ESCAPE_SPEED_MPS)
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    with args.csv.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            vsd_id = row["vsdID"].zfill(2)
            output = cone.generate_dust_data(
                args.parent / f"vsd_{vsd_id}",
                count=args.count,
                seed=args.seed,
                kappa=float(row["kappa"]),
                gamma=float(row["gamma"]),
                theta_deg=(args.theta1, args.theta2),
                escape_speed_mps=args.escape_speed,
                plot=args.plot,
            )
            print(f"VSD {vsd_id}: {output}")


if __name__ == "__main__":
    main()
