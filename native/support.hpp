#pragma once
#include <opencv2/core.hpp>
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
