import numpy as np
import struct
import os, pickle

Np_MAX_SAFE = 1000000
TIME_MAX_SAFE = 500 * 86400.

def read_specific_frame(file_particle, target_seconds):
	"""
	Reads a binary particle file and efficiently extracts the data
	for the first time frame that is at or after target_seconds.

	Args:
			file_particle (str): Path to the binary file.
			target_seconds (float or list[float]): One or more target times (seconds).

	Returns:
			dict: {target_time: (Np, time, data)} for each target,
			or None if no suitable frame is found.
	"""
	target_seconds = sorted(target_seconds)  # ensure ascending order

	Np, time, data_p = [], [], []
	tidx = 0
	n_targets = len(target_seconds)

	with open(file_particle, 'rb') as file:
		print(f"Processing particle data:  {file_particle}", flush=True)
		while tidx < n_targets:
			try:
				# Read the metadata for the current frame
				Np_current = struct.unpack('i', file.read(4))[0]
				time_current = struct.unpack('d', file.read(8))[0]
				if Np_current < 0 or Np_current > Np_MAX_SAFE:
					raise ValueError(f"Corrupt Np value ({Np_current}) detected.")
				if time_current < 0 or time_current > TIME_MAX_SAFE:
					raise ValueError(f"Corrupt time value ({time_current:.2f}) detected.")

				# If this frame's time is at or after our target...
				if time_current >= target_seconds[tidx]:
					# This is our frame. Read the rest of its data.
					data_current = np.fromfile(file, dtype=np.double, count=8*Np_current).reshape((Np_current, 8))

					# Save result to lists and move to next target
					Np.append(Np_current)
					time.append(time_current)
					data_p.append(data_current)
					tidx += 1
					print(f"Time frame t={time_current} (day={time_current/86400:.2f}) processed.", flush=True)

				else:
					# Skip the large data block.
					bytes_to_skip = 8 * Np_current * 8
					file.seek(bytes_to_skip, 1) # 1 = seek from current position

			except (struct.error, EOFError, OSError, ValueError) as e:
				# This handles cases where the file ends unexpectedly.
				print(f"Warning: File terminated or seek failed due to truncation. Error: {e}", flush=True)
				break

	Np   = np.array(Np)
	time = np.array(time)
	return Np, time, data_p

def read_meta(file_particle):
	"""
	Read only metadata of the particle binary data.
	"""
	Np, time = [], []
	with open(file_particle, 'rb') as file:
		while True:
			try:
				Np_current = struct.unpack('i', file.read(4))[0]  # Read int
				time_current = struct.unpack('d', file.read(8))[0]  # Read double
				Np.append(Np_current)
				time.append(time_current)

				# skip the data block
				bytes_to_skip = 8 * Np_current * 8
				file.seek(bytes_to_skip, 1) # 1 = seek from current position

			except struct.error:
				break  # Break the loop if we run out of data to read
	
	Np   = np.array(Np)
	time = np.array(time)
	return Np, time

def extract_snapshot(day, data_rootdir, output_dir):
	day = float(day)
	target_seconds = np.array([day * 86400.0])

	os.makedirs(output_dir, exist_ok=True)
	print(f"Output directory: {output_dir}\n")

	input_file = os.path.join(data_rootdir, "particles.txt")
	if not os.path.exists(input_file):
			raise FileNotFoundError(f"File not found: {input_file}")

	Np, time, data_p = read_specific_frame(input_file, target_seconds)

	if len(time) == 0:
			print(f"No frame found at or after day {day:.2f}")
			return

	save_data = {
			"day": time / 86400.0,
			"Np": Np,
			"p_t": data_p,
	}

	output_name = os.path.join(output_dir, f"day_{day:.2f}_snapshots.pkl")
	with open(output_name, "wb") as f:
			pickle.dump(save_data, f)

	print(f"-> Successfully saved to {output_name}\n")


if __name__ == "__main__":
	days = [0.0, 0.34, 0.74, 1.14, 1.74, 2.15, 3.72, 4.72, 5.70, 11.86, 14.91]
	ids = [2,6,16,19,21]
	for day in days:
		for i in ids:
			data_rootdir = f"/Users/linfel/didymos/conegen/fabio_cone_exp4_orient_revised/run_fabio_vsd{i:02d}"
			output_dir = data_rootdir
			extract_snapshot(day, data_rootdir, output_dir)
