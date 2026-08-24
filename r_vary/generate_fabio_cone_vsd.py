from pathlib import Path
import argparse
import csv

import ejcone_gen as cone
import radius_config as radius_cfg

DEFAULT_CSV = Path("/Users/linfel/didymos/conegen/fabio_vsd_parameters.csv")
DEFAULT_PARENT = Path("/Users/linfel/didymos/conegen/fabio_cone_vsd")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate every Fabio cone VSD case.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    parser.add_argument(
        "--particles-per-radius-set",
        type=int,
        default=radius_cfg.PARTICLES_PER_RADIUS_SET,
    )
    parser.add_argument(
        "--num-radius-sets", type=int, default=radius_cfg.NUM_RADIUS_SETS
    )
    parser.add_argument("--seed", type=int, default=cone.DEFAULT_SEED)
    parser.add_argument("--theta1", type=float, default=cone.DEFAULT_THETA_DEG[0])
    parser.add_argument("--theta2", type=float, default=cone.DEFAULT_THETA_DEG[1])
    parser.add_argument("--escape-speed", type=float,
                        default=cone.DEFAULT_ESCAPE_SPEED_MPS)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument(
        "-id",
        "--vsd-ids",
        nargs="+",
        metavar="ID",
        help="VSD IDs to generate. If omitted, generate all IDs in the CSV.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.particles_per_radius_set <= 0 or args.num_radius_sets <= 0:
        raise ValueError("Particle count and number of radius sets must be positive.")
    selected_ids = (
        {vsd_id.strip().zfill(2) for vsd_id in args.vsd_ids}
        if args.vsd_ids is not None
        else None
    )
    with args.csv.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            raw_vsd_id = row.get("vsdID", "").strip()
            if not raw_vsd_id:
                continue
            vsd_id = raw_vsd_id.zfill(2)
            if selected_ids is not None and vsd_id not in selected_ids:
                continue
            output = cone.generate_dust_data(
                args.parent / f"vsd_{vsd_id}",
                particles_per_radius_set=args.particles_per_radius_set,
                num_radius_sets=args.num_radius_sets,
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
