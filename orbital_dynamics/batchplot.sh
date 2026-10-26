for vsd in 02 06 16 19 21; do
    run_dir="/Users/linfel/um_research/didymos/conegen/fabio_cone_exp4_orient_revised/run_fabio_vsd${vsd}"

    python orbit_analysis2.py \
        "$run_dir/day_0.00_snapshots.pkl" \
        "$run_dir/day_0.34_snapshots.pkl" \
        "$run_dir/day_0.74_snapshots.pkl" \
        "$run_dir/day_1.14_snapshots.pkl" \
        "$run_dir/day_1.74_snapshots.pkl" \
        "$run_dir/day_2.15_snapshots.pkl" \
        --output "$run_dir/analysis_outputs/ea_phase1.png"
done
