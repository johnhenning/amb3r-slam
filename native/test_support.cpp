// Synthetic regression for a divergent post-RANSAC refinement.
#include "track.cpp"
#include <cassert>

int main() {
    const cv::Matx33d K(100,0,100, 0,100,100, 0,0,1);
    const auto R = cv::Matx33d::eye();
    std::vector<cv::Point3f> points;
    std::vector<cv::Point2f> pixels;
    for (int i = 0; i < 20; ++i) {
        points.emplace_back(i*0.01, 0.1, 1);
        pixels.emplace_back(100+i, 110);
    }
    assert(support(points,pixels,K,R,{0,0,0},3) == 20);
    assert(!support(points,pixels,K,R,{0.1,0,0},3));
    assert(!support(points,pixels,K,R,{0,0,8280795},3));
    assert(!support(points,pixels,K,R,{0,0,-1},3));
}
