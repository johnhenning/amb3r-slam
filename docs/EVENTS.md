# Asynchronous events and IMU

The [UZH Event-Camera Dataset](https://www.ifi.uzh.ch/en/rpg/software_datasets/davis_datasets.html) by Mueggler et al. includes DAVIS240C text sequences. Respect CC BY-NC-SA 3.0. Extract events.txt, imu.txt and calib.txt from [shapes_6dof](https://files.ifi.uzh.ch/rpg/datasets/davis/shapes_6dof.zip) to data/davis. Archive SHA-256 is `a3b7e6f94c8abd6158b14ceaf26522b580dca21eb8d54fb9094cad62a8ff0636`.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --no-sync python scripts/profile_davis.py --data data/davis --output davis-01.json
~~~

This ingestion benchmark times text decoding, validation and merging. It excludes input and source hashing, which reads files before timing. No pose estimator is involved. The script uses identity extrinsics only to count packets without applying a spatial transformation. Supply a measured IMU-from-camera transform to Davis for geometric work. The text calibration contains camera intrinsics and distortion only.

Use Davis.events() and Davis.inertial() as streams for sensors.replay. Events have signed polarities, pixel coordinates and nanosecond offsets relative to the first event of each batch. An IMU sample is delivered before events with the same timestamp. The reader keeps groups of simultaneous events intact across I/O blocks and cuts packets before the next IMU sample. These boundaries apply to a single event camera. Stereo event estimators need synchronised extrinsics and both event streams.
