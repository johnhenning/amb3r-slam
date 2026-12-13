// Offline, synchronous driver for upstream scan-to-scan odometry (no GP map).
#include <fstream>
#include <iomanip>
#include <iostream>
#include "lice/lidar_odometry.h"

struct Output final : LidarOdometryPublisher {
    LidarOdometry* odometry = nullptr;
    int64_t last = -1;
    int64_t target = -1;
    std::ofstream poses{"poses.txt"};
    void publishTransform(int64_t t, const Vec3& p, const Vec3& w) override {
        if (t <= last || !p.allFinite() || !w.allFinite())
            throw std::runtime_error("Invalid upstream pose");
        last = t;
        poses << std::setprecision(17) << t << ' ' << p.transpose() << ' ' << w.transpose() << '\n';
        if (!poses) throw std::runtime_error("Pose write failed");
    }
    void publishGlobalOdom(int64_t, const Vec3&, const Vec3&, const Vec3&, const Vec3&) override {
        // Called outside the pose lock, after both initial transforms have arrived.
        if (last == target) odometry->stop();
    }
    void publishPc(int64_t, const std::vector<Pointd>&) override {}
    void publishPcDense(int64_t, const std::vector<Pointd>&) override {}
    void publishTwist(int64_t, const Vec3&, const Vec3&) override {}
};

int main() try {
    LidarOdometryParams params;
    params.num_threads = 1;
    std::ifstream scans("scans.txt"), imu("imu.txt");
    scans.exceptions(std::ios::failbit | std::ios::badbit);
    scans >> params.calib_px >> params.calib_py >> params.calib_pz
          >> params.calib_rx >> params.calib_ry >> params.calib_rz;
    Output sink;
    LidarOdometry odometry(params, &sink);
    sink.odometry = &odometry;
    int64_t stamp, last_imu = -1;
    Vec3 gyro, acc;
    while (imu >> stamp) {
        if (stamp <= last_imu || !(imu >> gyro.x() >> gyro.y() >> gyro.z()
              >> acc.x() >> acc.y() >> acc.z()))
            throw std::runtime_error("Invalid IMU row");
        odometry.addAccSample(acc, stamp);
        odometry.addGyroSample(gyro, stamp);
        last_imu = stamp;
    }
    if (!imu.eof() || last_imu < 0) throw std::runtime_error("Invalid IMU file");
    int count = 0;
    while (true) {
        scans >> stamp;
        if (stamp == -1) break;
        int n;
        scans >> n;
        if (stamp <= sink.target || n < 3) throw std::runtime_error("Invalid scan header");
        auto cloud = std::make_shared<std::vector<Pointd>>();
        cloud->reserve(n);
        for (int i = 0; i < n; ++i) {
            double x, y, z;
            int64_t dt;
            int ring;
            scans >> x >> y >> z >> dt >> ring;
            if (dt < 0 || dt > last_imu - stamp || ring < 0)
                throw std::runtime_error("Invalid point time or ring");
            cloud->emplace_back(x, y, z, stamp + dt, 0.0f, ring);
        }
        odometry.addPc(cloud, stamp);
        sink.target = stamp;
        ++count;
    }
    if (count < 3) throw std::runtime_error("Need at least three scans");
    odometry.run();
    sink.poses.close();
    return sink.poses && sink.last == sink.target ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << std::endl;
    return 1;
}
