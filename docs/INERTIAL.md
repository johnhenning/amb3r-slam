# Reference inertial estimation

`amber_slam.inertial` uses a 15-dimensional local error ordered as world position, world velocity, right body attitude perturbation in radians, gyro bias and accelerometer bias. Pass a world gravity vector and SI specific force. Each sample spans the supplied positive interval in seconds. The first-order discretization holds world acceleration at the start attitude and integrates constant body angular rate. White sample errors and independent end-of-step bias increments use continuous noise densities.

`ErrorStateFilter.predict` propagates state and covariance. `update_position` accepts a local ENU measurement with positive definite covariance, returns NIS and acceptance, and uses a Joseph update and attitude reset. Supply an optional body-frame lever_arm from the IMU to the antenna in meters. The attitude Jacobian accounts for rotation of this offset. `preintegrate` returns local increments, full covariance and first-order bias sensitivity. Reintegrate for large bias or sample interval changes.

`consistency` computes the normalized squared error and a central chi-square interval test. Supply independent observable residuals and their covariance, including reference uncertainty. Use innovations for NIS or truth-relative state errors for NEES. The seeded normal test checks the statistic. It does not establish consistency of a particular physical estimator.

## GNSS and IMU replay

Use `gnss.GnssIns` with a rig containing exactly one IMU at the body origin and one GNSS antenna. Initialize an ErrorStateFilter at the first IMU timestamp with an independent navigation prior in the same ENU frame as the GNSS fixes. Configure max_gap_ns for the sensor rate. The filter holds the last IMU reading until the next input, integrates across intermediate fixes and rejects excessive gaps. This approximation treats split propagation increments as independent. Use the GNSS sensor ID as the evaluation anchor and supply world-from-antenna reference poses. The pose orientation follows the inertial state and fixed mount. GNSS does not directly measure attitude.

The online and final trajectories are the same. Predictions persist through gated fixes. Diagnostics count accepted and rejected fixes as well as fixes skipped before IMU startup. Keep the absolute ENU errors separately when relevant, since SE(3) alignment removes global offset and rotation. Real GNSS performance remains unverified.
