#!/bin/sh
set -eu
# Debian/Ubuntu: libopencv-video-dev libopencv-calib3d-dev
"${CXX:-c++}" -O3 -std=c++17 -shared -fPIC -Wall -Wextra \
  -I"${OPENCV_INCLUDE:-/usr/include/opencv4}" native/track.cpp \
  -lopencv_video -lopencv_calib3d -lopencv_imgproc -lopencv_core -o "$1"
check=$(mktemp)
trap 'rm -f "$check"' EXIT
"${CXX:-c++}" -O2 -std=c++17 -I"${OPENCV_INCLUDE:-/usr/include/opencv4}" \
  native/test_support.cpp -lopencv_video -lopencv_calib3d -lopencv_imgproc -lopencv_core -o "$check"
"$check"
"${CXX:-c++}" -O2 -std=c++17 -I"${OPENCV_INCLUDE:-/usr/include/opencv4}" \
  native/test_odometry.cpp -lopencv_video -lopencv_calib3d -lopencv_imgproc -lopencv_core -o "$check"
"$check"
