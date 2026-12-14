#include "odometry.hpp"
#include <cassert>
int main() {
    cv::setNumThreads(1);
    cv::Mat a(240,320,CV_8UC3),b;
    cv::randu(a,0,256);
    local::Geometry depth{cv::Mat(120,160,CV_32F,cv::Scalar(2)),
                            {100,0,79.5,0,100,59.5,0,0,1}};
    local::Tracker tracker;
    local::Health health;
    assert(tracker.push(a,depth,health));
    for(int i=1;i<=6;++i) {
        cv::Matx23d affine(1,0,4*i,0,1,0);
        cv::warpAffine(a,b,affine,a.size(),cv::INTER_LINEAR,cv::BORDER_WRAP);
        if (i==1) {
            local::Geometry delayed;
            int calls=0;
            assert(tracker.push(b,delayed,health,240,[&]{
                delayed=depth;
                ++calls;
            }));
            assert(calls==1);
        } else {
            assert(tracker.push(b,depth,health));
        }
        assert(health.inliers>=15 && std::abs(tracker.pose(0,3)+0.04*i)<0.012);
        auto before=tracker.pose;
        assert(!tracker.push(cv::Mat::zeros(a.size(),a.type()),depth,health));
        assert(tracker.pose==before);
    }
    local::Refresh policy;
    assert(!policy.due(4,{}));
    assert(policy.due(5,{}));
    policy.submitted();
    assert(!policy.due(6,{120,110,1,.5,.1}));
    assert(policy.due(7,{120,110,1,9,.1}));
    assert(policy.due(16,{120,110,1,.1,.1}));
    depth.depth.setTo(0);
    assert(!tracker.push(a,depth,health));
}
