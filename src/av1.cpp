#include "av1.hpp"
int main(int argc,char**argv) try {
    require(argc==4,"Usage: av1 template.ivf input.luma output.luma (P010 MSB-aligned for 10-bit)");
    Gpu gpu;
    Filter f(gpu,read_file(argv[1]));
    auto raw=read_file(argv[2]);
    size_t n=f.stride*f.h;
    require(raw.size()%n==0,"Wrong luma frame dimensions");
    std::vector<byte> out(n);
    std::ofstream file(argv[3],std::ios::binary);
    require(bool(file),"Failed to open output");
    auto emit=[&](bool key=false) {
        f.read(out.data(),key);
        file.write((const char*)out.data(),n);
        require(bool(file),"Write failed");
    };
    emit(true);
    f.launch(); f.sync(); emit();
    auto t=Clock::now();
    for (size_t i=0;i<raw.size();i+=n) {
        f.replace(raw.data()+i);
        f.launch(); f.sync();
        emit();
    }
    double us=us_since(t);
    t=Clock::now();
    for (int i=0;i<100;i++) { f.launch(); f.sync(); }
    double latency=us_since(t)/100;
    std::cout<<"{\"template\":\""<<argv[1]<<"\",\"width\":"<<f.w<<",\"height\":"<<f.h<<",\"bits\":"<<f.bits
             <<",\"reference\":"<<f.src<<",\"output\":"<<f.dst<<",\"inputs\":"<<raw.size()/n
             <<",\"roundtrip_us\":"<<us/(raw.size()/n)<<",\"resident_submit_sync_us\":"<<latency<<"}\n";
} catch (const std::exception &e) { std::cerr<<e.what()<<"\n"; return 1; }
