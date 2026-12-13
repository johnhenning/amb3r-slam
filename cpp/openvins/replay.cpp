// Standalone OpenVINS bridge. Only staged, calibrated observations are read.
#include "core/VioManager.h"
#include "core/VioManagerOptions.h"
#include "state/State.h"
#include "types/IMU.h"
#include "utils/sensor_data.h"
#include <Eigen/Geometry>
#include <opencv2/imgcodecs.hpp>
#include <fstream>
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  auto parser = std::make_shared<ov_core::YamlParser>(argv[1]);
  ov_msckf::VioManagerOptions options;
  options.print_and_load(parser);
  if (!parser->successful()) return 3;
  options.use_multi_threading_subs = false;
  options.use_multi_threading_pubs = false;
  options.num_opencv_threads = 1;
  ov_msckf::VioManager vio(options);
  std::ifstream imu("imu.txt"), images("images.txt");
  std::ofstream out("body.tum");
  if (!imu || !images || !out) return 4;
  out << std::setprecision(17);
  double stamp, last = -1;
  std::string name;
  while (images >> stamp >> name) {
    // Supply the right endpoint needed to interpolate the IMU to camera time.
    const double target = stamp + vio.get_state()->_calib_dt_CAMtoIMU->value()(0);
    while (last <= target) {
      ov_core::ImuData m;
      if (!(imu >> m.timestamp >> m.wm.x() >> m.wm.y() >> m.wm.z()
                >> m.am.x() >> m.am.y() >> m.am.z())) {
        if (!imu.eof()) return 5;
        break;
      }
      last = m.timestamp;
      vio.feed_measurement_imu(m);
    }
    if (last < target) break;
    ov_core::CameraData c;
    c.timestamp = stamp;
    for (int i = 0; i < options.state_options.num_cameras; ++i) {
      cv::Mat image = cv::imread("cam" + std::to_string(i) + "/" + name, cv::IMREAD_GRAYSCALE);
      if (image.empty()) return 6;
      c.sensor_ids.push_back(i);
      c.images.push_back(image);
      c.masks.push_back(cv::Mat::zeros(image.size(), CV_8UC1));
    }
    vio.feed_measurement_camera(c);
    auto state = vio.get_state();
    if (!vio.initialized() || state->_timestamp != stamp) continue;
    Eigen::Quaterniond q(state->_imu->Rot().transpose());
    auto p = state->_imu->pos();
    out << stamp << ' ' << p.x() << ' ' << p.y() << ' ' << p.z() << ' '
        << q.x() << ' ' << q.y() << ' ' << q.z() << ' ' << q.w() << '\n';
  }
  out.close();
  return images.eof() && out ? 0 : 7;
}
