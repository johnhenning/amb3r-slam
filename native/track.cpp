// RGB keyframe-to-current tracking. The caller owns all contiguous buffers.
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

// OpenCV reports the consensus before its final iterative refinement.
// Recheck the actual output against the full set of tracked points.
static int support(const std::vector<cv::Point3f>& xyz,
                   const std::vector<cv::Point2f>& pixels, const cv::Matx33d& K,
                   const cv::Matx33d& R, const cv::Vec3d& t, double tolerance) {
    int valid = 0;
    const double baseline = cv::norm(t);
    for (size_t i = 0; i < xyz.size(); ++i) {
        const auto& p = xyz[i];
        // Sparse motion is local. Reconstruct a new key for large displacements.
        if (baseline > 0.5*p.z) continue;
        auto uv = K*(R*cv::Vec3d(p.x,p.y,p.z) + t);
        if (uv[2] <= 0) continue;
        double dx = uv[0]/uv[2] - pixels[i].x, dy = uv[1]/uv[2] - pixels[i].y;
        if (dx*dx + dy*dy <= tolerance*tolerance) ++valid;
    }
    return valid >= 15 && 2*valid >= int(xyz.size()) ? valid : 0;
}

// Return inlier count, 0 for lost tracking, -1 for a native failure.
static int track_impl(const unsigned char* key, const unsigned char* image,
                         int h, int w, const float* depth, int rows, int cols,
                         const double* intrinsics, double* pose,
                         float* tracks, int* count) noexcept {
    try {
        cv::Mat a, b;
        cv::cvtColor(cv::Mat(h, w, CV_8UC3, const_cast<unsigned char*>(key)), a,
                     cv::COLOR_RGB2GRAY);
        cv::cvtColor(cv::Mat(h, w, CV_8UC3, const_cast<unsigned char*>(image)), b,
                     cv::COLOR_RGB2GRAY);
        double tolerance = 3.0;
        if (w >= 640 && h >= 400) {
            w /= 2;
            h /= 2;
            cv::resize(a, a, cv::Size(w,h), 0, 0, cv::INTER_AREA);
            cv::resize(b, b, cv::Size(w,h), 0, 0, cv::INTER_AREA);
            tolerance = 1.75;
        }
        std::vector<cv::Point2f> p, q, back, pixels;
        // Each track carries its pixel in the original learned depth image
        // and its pixel in the previous RGB. Only the LK reference advances.
        if (count && *count) {
            if (*count < 0 || *count > 300) return -1;
            for (int i=0; i<*count; ++i)
                p.emplace_back(tracks[4*i+2], tracks[4*i+3]);
        } else {
            cv::goodFeaturesToTrack(a, p, 300, 0.01, 9);
        }
        if (p.size() < 15) return 0;
        std::vector<unsigned char> ok, reverse;
        cv::calcOpticalFlowPyrLK(a, b, p, q, ok, cv::noArray());
        cv::calcOpticalFlowPyrLK(b, a, q, back, reverse, cv::noArray());
        const double sx = double(w) / cols, sy = double(h) / rows;
        const double fx = intrinsics[0] * sx, fy = intrinsics[4] * sy;
        const double cx = (intrinsics[2]+0.5)*sx-0.5, cy = (intrinsics[5]+0.5)*sy-0.5;
        const cv::Matx33d K(fx,0,cx, 0,fy,cy, 0,0,1);
        std::vector<cv::Point3f> xyz;
        std::vector<cv::Point2f> roots;
        for (size_t i = 0; i < p.size(); ++i) {
            if (!ok[i] || !reverse[i] || cv::norm(back[i]-p[i]) > 1.0 ||
                !cv::Rect2f(0,0,w,h).contains(q[i])) continue;
            const auto root = (count && *count)
                ? cv::Point2f(tracks[4*i], tracks[4*i+1]) : p[i];
            int x = std::clamp(int((root.x+0.5)/sx), 0, cols-1);
            int y = std::clamp(int((root.y+0.5)/sy), 0, rows-1);
            double z = depth[y*cols+x];
            if (!(z > 0 && std::isfinite(z))) continue;
            xyz.emplace_back((root.x-cx)*z/fx, (root.y-cy)*z/fy, z);
            if (count) roots.push_back(root);
            pixels.push_back(q[i]);
        }
        if (xyz.size() < 15) return 0;
        cv::Vec3d r, t;
        std::vector<int> inliers;
        if (!cv::solvePnPRansac(xyz, pixels, K, cv::noArray(), r, t, false, 80,
                                tolerance, 0.995, inliers, cv::SOLVEPNP_ITERATIVE) ||
            inliers.size() < 15 || 2*inliers.size() < xyz.size()) return 0;
        cv::Matx33d R;
        cv::Rodrigues(r, R);
        auto center = -(R.t()*t);
        if (!cv::checkRange(R) || !cv::checkRange(center)) return 0;
        int valid = support(xyz, pixels, K, R, t, tolerance);
        if (!valid) return 0;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) pose[4*i+j] = R(j,i);
            pose[4*i+3] = center[i];
        }
        if (count) {
            // Commit state only after validating the refined transform.
            *count = int(pixels.size());
            for (int i=0; i<*count; ++i) {
                tracks[4*i] = roots[i].x;
                tracks[4*i+1] = roots[i].y;
                tracks[4*i+2] = pixels[i].x;
                tracks[4*i+3] = pixels[i].y;
            }
        }
        return valid;
    } catch (...) {
        return -1;
    }
}

// The original stateless ABI remains the baseline.
extern "C" int track_rgb(const unsigned char* key, const unsigned char* image,
                         int h, int w, const float* depth, int rows, int cols,
                         const double* intrinsics, double* pose) noexcept {
    return track_impl(key, image, h, w, depth, rows, cols, intrinsics, pose, nullptr, nullptr);
}

// tracks must hold 300 rows of four floats. Start with count=0 at each new key.
extern "C" int track_flow(const unsigned char* previous, const unsigned char* image,
                          int h, int w, const float* depth, int rows, int cols,
                          const double* intrinsics, double* pose,
                          float* tracks, int* count) noexcept {
    if (!tracks || !count) return -1;
    return track_impl(previous, image, h, w, depth, rows, cols, intrinsics, pose, tracks, count);
}
