// RGB keyframe-to-current tracking. The caller owns all contiguous buffers.
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

// Return inlier count, 0 for lost tracking, -1 for a native failure.
extern "C" int track_rgb(const unsigned char* key, const unsigned char* image,
                         int h, int w, const float* depth, int rows, int cols,
                         const double* intrinsics, double* pose) noexcept {
    try {
        cv::Mat a, b;
        cv::cvtColor(cv::Mat(h, w, CV_8UC3, const_cast<unsigned char*>(key)), a,
                     cv::COLOR_RGB2GRAY);
        cv::cvtColor(cv::Mat(h, w, CV_8UC3, const_cast<unsigned char*>(image)), b,
                     cv::COLOR_RGB2GRAY);
        std::vector<cv::Point2f> p, q, back, pixels;
        cv::goodFeaturesToTrack(a, p, 300, 0.01, 9);
        if (p.size() < 15) return 0;
        std::vector<unsigned char> ok, reverse;
        cv::calcOpticalFlowPyrLK(a, b, p, q, ok, cv::noArray());
        cv::calcOpticalFlowPyrLK(b, a, q, back, reverse, cv::noArray());
        const double sx = double(w) / cols, sy = double(h) / rows;
        const double fx = intrinsics[0] * sx, fy = intrinsics[4] * sy;
        const double cx = (intrinsics[2]+0.5)*sx-0.5, cy = (intrinsics[5]+0.5)*sy-0.5;
        const cv::Matx33d K(fx,0,cx, 0,fy,cy, 0,0,1);
        std::vector<cv::Point3f> xyz;
        for (size_t i = 0; i < p.size(); ++i) {
            if (!ok[i] || !reverse[i] || cv::norm(back[i]-p[i]) > 1.0 ||
                !cv::Rect2f(0,0,w,h).contains(q[i])) continue;
            int x = std::clamp(int((p[i].x+0.5)/sx), 0, cols-1);
            int y = std::clamp(int((p[i].y+0.5)/sy), 0, rows-1);
            double z = depth[y*cols+x];
            if (!(z > 0 && std::isfinite(z))) continue;
            xyz.emplace_back((p[i].x-cx)*z/fx, (p[i].y-cy)*z/fy, z);
            pixels.push_back(q[i]);
        }
        if (xyz.size() < 15) return 0;
        cv::Vec3d r, t;
        std::vector<int> inliers;
        if (!cv::solvePnPRansac(xyz, pixels, K, cv::noArray(), r, t, false, 80,
                                3.0, 0.995, inliers, cv::SOLVEPNP_ITERATIVE) ||
            inliers.size() < 15 || 2*inliers.size() < xyz.size()) return 0;
        cv::Matx33d R;
        cv::Rodrigues(r, R);
        auto center = -(R.t()*t);
        if (!cv::checkRange(R) || !cv::checkRange(center)) return 0;
        int positive = 0;
        for (int i : inliers)
            positive += R(2,0)*xyz[i].x + R(2,1)*xyz[i].y + R(2,2)*xyz[i].z + t[2] > 0;
        if (positive*10 < 9*int(inliers.size())) return 0;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) pose[4*i+j] = R(j,i);
            pose[4*i+3] = center[i];
        }
        return int(inliers.size());
    } catch (...) {
        return -1;
    }
}
