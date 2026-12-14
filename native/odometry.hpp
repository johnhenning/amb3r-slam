#pragma once

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include "support.hpp"

namespace local {
using Pose = cv::Matx44d;
using K = cv::Matx33d;
using Point = cv::Point2f;

inline Pose transform(const K& R, const cv::Vec3d& t) {
    return {R(0,0),R(0,1),R(0,2),t[0], R(1,0),R(1,1),R(1,2),t[1],
            R(2,0),R(2,1),R(2,2),t[2], 0,0,0,1};
}

struct Geometry {
    cv::Mat depth;
    K camera; // Intrinsics in depth pixels
    Pose at = Pose::eye();
    int index = -1;

    K calibration(cv::Size image) const {
        if (depth.empty() || depth.type()!=CV_32F || !cv::checkRange(camera) ||
            !(camera(0,0)>0 && camera(1,1)>0)) throw std::invalid_argument("invalid geometry");
        const double sx = double(image.width)/depth.cols, sy = double(image.height)/depth.rows;
        return {sx*camera(0,0),0,(camera(0,2)+0.5)*sx-0.5,
                0,sy*camera(1,1),(camera(1,2)+0.5)*sy-0.5,0,0,1};
    }

    // Invert the projection into the last depth raster along a ray in
    // the previous camera. Never pair old depths with unwarped pixels.
    double range(const cv::Vec3d& ray, const Pose& key_from_previous) const {
        cv::Vec4d v=key_from_previous*cv::Vec4d(ray[0],ray[1],1,0);
        if (!(v[2]>0)) return 0;
        double z=1;
        for (int pass=0;pass<3;++pass) {
            const double d=pass?1/z:0;
            double w=v[2]+key_from_previous(2,3)*d;
            if (!(w>0)) return 0;
            double x=camera(0,0)*(v[0]+key_from_previous(0,3)*d)/w+camera(0,2);
            double y=camera(1,1)*(v[1]+key_from_previous(1,3)*d)/w+camera(1,2);
            if (!(x>=-0.5 && x<depth.cols-0.5 && y>=-0.5 && y<depth.rows-0.5)) return 0;
            z=(depth.at<float>(int(y+0.5),int(x+0.5))-key_from_previous(2,3))/v[2];
            if (!(z>0 && std::isfinite(z))) return 0;
        }
        return z;
    }
};

struct Health {
    int tracks=0, inliers=0;
    double coverage=0, motion=0, residual=0;
};

struct Refresh {
    int limit=16, minimum=5;
    double travel=0;
    bool due(int age, const Health& h) {
        if (age<=0) return false;
        travel+=h.motion;
        if (age>=limit) return true;
        if (age<minimum) return false;
        const bool weak=h.inliers<65 || 4*h.inliers<3*h.tracks ||
                        h.coverage<0.5 || h.residual>0.9;
        return weak || travel+3*h.motion>26;
    }
    void submitted() { travel=0; }
};

class Tracker {
    // Own buffers across calls, including the previous LK pyramid.
    std::vector<cv::Mat> previous,current;
    cv::Mat gray,small;
    std::vector<Point> p,q,back,good,next;
    std::vector<cv::Point3f> xyz;
    std::vector<unsigned char> ok,reverse;
    std::vector<int> inliers;
    cv::Size size;
    int budget=240;
    bool solve(const Geometry& anchor, Health& h, std::function<void()>& require_geometry) {
        cv::calcOpticalFlowPyrLK(previous,current,p,q,ok,cv::noArray());
        cv::calcOpticalFlowPyrLK(current,previous,q,back,reverse,cv::noArray());
        // Optical flow is independent of metric scale and depth.
        if (require_geometry) {
            require_geometry();
            require_geometry={};
        }
        const auto k=anchor.calibration(size);
        const auto inverse=k.inv();
        const Pose key_from_previous=anchor.at.inv()*pose;
        xyz.clear();
        good.clear();
        double displacement=0;
        unsigned int grid=0;
        for (size_t i=0;i<p.size();++i) {
            if (!ok[i] || !reverse[i] || cv::norm(p[i]-back[i])>1 ||
                !cv::Rect2f(0,0,size.width,size.height).contains(q[i])) continue;
            auto ray=inverse*cv::Vec3d(p[i].x,p[i].y,1);
            const double z=anchor.range(ray,key_from_previous);
            if (!(z>0)) continue;
            xyz.emplace_back(z*ray[0],z*ray[1],z);
            good.push_back(q[i]);
            displacement+=cv::norm(q[i]-p[i]);
            const int col=std::min(3,int(4*q[i].x/size.width));
            const int row=std::min(2,int(3*q[i].y/size.height));
            grid |= 1u<<(row*4+col);
        }
        if (xyz.size()<15) return false;
        cv::Vec3d rv,t;
        if (!cv::solvePnPRansac(xyz,good,k,cv::noArray(),rv,t,false,80,1.75,0.995,
                                inliers,cv::SOLVEPNP_ITERATIVE)) return false;
        K rotation;
        cv::Rodrigues(rv,rotation);
        if (!cv::checkRange(rotation) || !cv::checkRange(t)) return false;
        const int count=support(xyz,good,k,rotation,t,1.75);
        if (count<15 || 2*inliers.size()<xyz.size()) return false;
        double squared=0;
        next.clear();
        for (int i:inliers) {
            auto uv=k*(rotation*cv::Vec3d(xyz[i].x,xyz[i].y,xyz[i].z)+t);
            if (!(uv[2]>0)) continue;
            double dx=uv[0]/uv[2]-good[i].x,dy=uv[1]/uv[2]-good[i].y;
            if (dx*dx+dy*dy>1.75*1.75) continue;
            squared+=dx*dx+dy*dy;
            next.push_back(good[i]);
        }
        if (next.size()<15) return false;
        h={int(xyz.size()),count,double(__builtin_popcount(grid))/12,
           displacement/xyz.size(),std::sqrt(squared/next.size())};
        pose=pose*transform(rotation.t(),-(rotation.t()*t));
        p.swap(next);
        return true;
    }

public:
    Pose pose=Pose::eye();
    explicit Tracker(int features=240):budget(features) {
        if (budget<32 || budget>1000) throw std::invalid_argument("feature budget");
        for(auto* v:{&p,&q,&back,&good,&next}) v->reserve(budget);
        xyz.reserve(budget);
    }

    bool push(const cv::Mat& image,const Geometry& anchor,Health& h,int cap=240,
              std::function<void()> require_geometry={}) {
        if (image.empty() || image.type()!=CV_8UC3) throw std::invalid_argument("expected BGR8");
        cv::cvtColor(image,gray,cv::COLOR_BGR2GRAY);
        cv::resize(gray,small,{image.cols/2,image.rows/2},0,0,cv::INTER_AREA);
        cv::buildOpticalFlowPyramid(small,current,{21,21},3,true,cv::BORDER_REFLECT_101,
                                    cv::BORDER_CONSTANT,false);
        h={};
        if (previous.empty()) {
            size=small.size();
            previous.swap(current);
            return true;
        }
        if (size!=small.size()) throw std::invalid_argument("image size changed");
        cap=std::clamp(cap,32,budget);
        if (int(p.size())>cap) p.resize(cap);
        for (int attempt=0;attempt<2;++attempt) {
            if (attempt || int(p.size())<cap*2/3)
                cv::goodFeaturesToTrack(previous[0],p,cap,0.01,attempt?5:9);
            if (p.size()>=15 && solve(anchor,h,require_geometry)) {
                previous.swap(current);
                return true;
            }
        }
        // Preserve the previous valid pose and image for geometric recovery.
        p.clear();
        return false;
    }
};
} // namespace local
