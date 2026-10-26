day_list=(11.86  14.91)

group_by_day_list=(03_day_0.74  04_day_1.14  05_day_1.74  06_day_2.15)

for vsd in 02 06 16 19 21; do
	run_dir="/Users/linfel/um_research/didymos/conegen/fabio_cone_exp4_orient_revised/run_fabio_vsd${vsd}"

	for day in "${day_list[@]}"; do
		for group_by_day in "${group_by_day_list[@]}"; do
			groupfile="${group_by_day}_snapshots_particle_groups.npz"
			group_day="${group_by_day#*_day_}"

			python synthesize_snapshot_hst.py \
				"$run_dir/day_${day}_snapshots.pkl" \
				--day-code "day_${day}" \
				--particle-groups "$run_dir/analysis_outputs/particle_groups/$groupfile" \
				--output "$run_dir/analysis_outputs/synthetic_hst/day_${day}_groupby_day${group_day}"
		done
	done
done
