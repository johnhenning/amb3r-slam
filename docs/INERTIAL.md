# Reference inertial estimation

`amber_slam.inertial` uses a 15-dimensional local error ordered as world position, world velocity, right body attitude perturbation in radians, gyro bias and accelerometer bias. Pass a world gravity vector and SI specific force. Each sample spans the supplied positive interval in seconds. The first-order discretization holds world acceleration at the start attitude and integrates constant body angular rate. White sample errors and independent end-of-step bias increments use continuous noise densities.

`ErrorStateFilter.predict` propagates state and covariance. `update_position` accepts a co-located local ENU measurement with positive definite covariance, returns NIS and acceptance, and uses a Joseph update and attitude reset. Correct any antenna lever arm before use. `preintegrate` returns local increments, full covariance and first-order bias sensitivity. Reintegrate for large bias or sample interval changes.

`consistency` computes the normalized squared error and a central chi-square interval test. Supply independent observable residuals and their covariance, including reference uncertainty. Use innovations for NIS or truth-relative state errors for NEES. The seeded normal test checks the statistic. It does not establish consistency of a particular physical estimator.
