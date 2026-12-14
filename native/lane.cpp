// Native, source-paced tracking process. Python owns the learned mapper.
#include "odometry.hpp"
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#endif
#ifdef USE_ROBOTICS_RUNTIME
#include <robotics_runtime/scheduler.hpp>
#endif

namespace {
using namespace local;
using Clock=std::chrono::steady_clock;
using Ns=std::chrono::nanoseconds;
using Time=long long;
struct Sample { Time release; std::string file; };
struct Row {
    Time start=0, decoded=0, ready=0, publication=0, monotonic=0;
    int geometry=-1, submitted=0, cap=0, valid=0;
    Health health;
    Pose pose=Pose::eye();
};

// One request in flight. A one-byte socket notification hands exclusive
// ownership of the mapped slot to the other process. No polling on the GPU.
class Bridge {
    int socket;
    size_t size;
    unsigned char* bytes;
    Pose submitted_pose;
    int pending=-1;
public:
    Bridge(int fd,int sock):socket(sock) {
        struct stat st{};
        if (fstat(fd,&st) || st.st_size<64) throw std::runtime_error("shared memory size");
        size=st.st_size;
        auto* ptr=mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
        if (ptr==MAP_FAILED) throw std::runtime_error("shared memory mapping");
        bytes=static_cast<unsigned char*>(ptr);
    }
    ~Bridge() { munmap(bytes,size); }
    bool busy() const {return pending!=-1;}
    void send_key(const cv::Mat& bgr,int index,const Pose& pose) {
        if (busy() || bgr.total()*3+16>size) throw std::runtime_error("invalid RGB slot");
        int32_t fields[]={index,bgr.rows,bgr.cols};
        std::memcpy(bytes,fields,sizeof(fields));
        cv::Mat rgb(bgr.size(),CV_8UC3,bytes+16);
        cv::cvtColor(bgr,rgb,cv::COLOR_BGR2RGB);
        if (send(socket,"K",1,MSG_DONTWAIT)!=1) throw std::runtime_error("key publication");
        submitted_pose=pose;
        pending=index;
    }
    void receive(Geometry& anchor,bool required) {
        if (!busy()) return;
        pollfd item{socket,POLLIN,0};
        int n=poll(&item,1,required?30000:0);
        if (!n && !required) return;
        char code;
        if (n!=1 || recv(socket,&code,1,0)!=1 || code!='D')
            throw std::runtime_error("mapper stopped or timed out");
        int32_t fields[3];
        double k[4];
        std::memcpy(fields,bytes,sizeof(fields));
        std::memcpy(k,bytes+16,sizeof(k));
        const int rows=fields[1], cols=fields[2];
        if (fields[0]!=pending || rows<1 || cols<1 || size_t(rows)*cols>(size-48)/4)
            throw std::runtime_error("invalid geometry response");
        cv::Mat(rows,cols,CV_32F,bytes+48).copyTo(anchor.depth);
        anchor.camera=K(k[0],0,k[2],0,k[1],k[3],0,0,1);
        anchor.at=submitted_pose;
        anchor.index=pending;
        pending=-1;
    }
};

int run(int argc,char** argv) {
    if (argc!=10) throw std::invalid_argument("manifest output fd socket pub limit minimum core policy");
    cv::setNumThreads(1);
    cv::setRNGSeed(0);
    int pub=std::stoi(argv[5]), limit=std::stoi(argv[6]), minimum=std::stoi(argv[7]),cpu=std::stoi(argv[8]);
    std::string policy=argv[9];
    if (limit<2 || minimum<1 || (policy!="adaptive" && policy!="fixed" && policy!="bootstrap"))
        throw std::invalid_argument("policy or intervals");
    if (cpu>=0) {
#ifdef __linux__
        if (cpu>=CPU_SETSIZE) throw std::invalid_argument("CPU index");
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(cpu,&mask);
        if (sched_setaffinity(0,sizeof(mask),&mask)) throw std::runtime_error("affinity unavailable");
#else
        throw std::invalid_argument("affinity requires Linux");
#endif
    }
    std::ifstream in(argv[1]);
    std::vector<Sample> input;
    Sample s;
    while (in>>s.release && in.get()=='\t' && std::getline(in,s.file)) {
        if (s.file.empty() || (input.empty()?s.release!=0:s.release<=input.back().release))
            throw std::invalid_argument("invalid sample order");
        input.push_back(s);
    }
    if (input.empty() || !in.eof()) throw std::invalid_argument("invalid manifest");
    Bridge bridge(std::stoi(argv[3]),std::stoi(argv[4]));
    Tracker tracker;
    Geometry anchor;
    Refresh policy_state{limit,minimum};
    int submitted=-1;
    std::vector<Row> rows(input.size());
#ifdef USE_ROBOTICS_RUNTIME
    robotics::Clock clock;
    auto now=[&](){return clock.now();};
#else
    Clock::time_point origin;
    auto now=[&](){return std::chrono::duration_cast<Ns>(Clock::now()-origin).count();};
#endif
    auto handle=[&](int i){
        auto& row=rows[i];
        row.start=now();
        auto bgr=cv::imread(input[i].file,cv::IMREAD_COLOR);
        if (bgr.empty()) throw std::runtime_error("decode failed");
        row.decoded=now();
        // The first camera defines the local origin. In bootstrap mode its
        // depth is only required at the first relative-motion solve.
        bridge.receive(anchor,false);
        // A reduced feature budget is explicit. Never relax the geometric gate.
        row.cap=policy!="fixed" && row.decoded-input[i].release>18000000?144:240;
        std::function<void()> require_geometry;
        if (i>0 && anchor.index<0)
            require_geometry=[&]{bridge.receive(anchor,true);};
        row.valid=tracker.push(bgr,anchor,row.health,row.cap,std::move(require_geometry));
        row.geometry=anchor.index;
        row.pose=tracker.pose;
        if (row.valid && (i==0 || (policy!="fixed"?
                policy_state.due(i-submitted,row.health):i-submitted>=limit)) && !bridge.busy()) {
            bridge.send_key(bgr,i,row.pose);
            submitted=i;
            policy_state.submitted();
            row.submitted=1;
            if (!i && policy!="bootstrap") bridge.receive(anchor,true);
        }
        // One complete timestamped estimate or explicit loss per stream record.
        double packet[18]={double(i),double(row.valid)};
        if (row.valid) std::copy_n(row.pose.val,16,packet+2);
        timespec stamp{};
        if (clock_gettime(CLOCK_MONOTONIC,&stamp)) throw std::runtime_error("monotonic clock");
        row.monotonic=stamp.tv_sec*1000000000LL+stamp.tv_nsec;
        row.publication=now();
        if (send(pub,packet,sizeof(packet),MSG_DONTWAIT)!=sizeof(packet))
            throw std::runtime_error("pose subscriber fell behind");
        row.ready=now();
    };
#ifdef USE_ROBOTICS_RUNTIME
    std::vector<robotics::Job> jobs;
    for (size_t i=0;i<input.size();++i)
        jobs.push_back({0,i,input[i].release,input[i].release+33333334,19000000});
    robotics::dispatch(std::move(jobs),robotics::Policy::edf,clock,[&](const robotics::Job& j){
        handle(int(j.index));
    });
#else
    origin=Clock::now();
    for (size_t i=0;i<input.size();++i) {
        std::this_thread::sleep_until(origin+Ns(input[i].release));
        handle(int(i));
    }
#endif
    bridge.receive(anchor,true);
    std::ofstream out(argv[2]);
    out<<"index,release_ns,start_ns,decoded_ns,ready_ns,geometry,submitted,cap,valid,tracks,inliers,coverage,motion,residual,publication_ns,monotonic_ns\n";
    for (size_t i=0;i<rows.size();++i) {
        auto& r=rows[i];
        out<<i<<','<<input[i].release<<','<<r.start<<','<<r.decoded<<','<<r.ready<<','
           <<r.geometry<<','<<r.submitted<<','<<r.cap<<','<<r.valid<<','<<r.health.tracks
           <<','<<r.health.inliers<<','<<r.health.coverage<<','<<r.health.motion
           <<','<<r.health.residual<<','<<r.publication<<','<<r.monotonic<<'\n';
    }
    out.close();
    if (!out || send(std::stoi(argv[4]),"E",1,0)!=1) throw std::runtime_error("trace or completion failed");
    return 0;
}
} // namespace
int main(int argc,char** argv) {
    try {return run(argc,argv);}
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
