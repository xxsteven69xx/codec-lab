// Inspect a parsed AV1 tile, or change its taps repeatedly on a single decoder.
#include "av1.hpp"
#include <iomanip>

static void evaluate(Filter &f,const char *records,const char *results) {
    auto records_in=read_file(records);
    size_t bytes=f.stride*f.h;
    std::vector<byte> out(bytes);
    std::ofstream file(results,std::ios::binary);
    require(bool(file),"Cannot open luma output");
    size_t frames=0, total=0;
    auto start=Clock::now();
    for (size_t at=0; at<records_in.size();) {
        size_t n=records_in[at++];
        require(records_in.size()-at>=n+bytes,"Truncated tile/input pair");
        f.set_tile(records_in.data()+at,n);
        at+=n;
        total+=n;
        f.replace(records_in.data()+at);
        at+=bytes;
        f.launch();
        f.sync();
        f.read(out.data());
        file.write(reinterpret_cast<const char*>(out.data()),bytes);
        require(bool(file),"Failed to write result");
        frames++;
    }
    std::cout << "{\"bits\":" << f.bits << ",\"frames\":" << frames << ",\"decoder_setups\":1"
              << ",\"tile_bytes\":" << total << ",\"pixels\":" << frames*f.w*f.h
              << ",\"elapsed_us\":" << us_since(start) << "}\n";
}

int main(int argc, char **argv) try {
    require(argc>=2, "Usage: tile identity-256-8.ivf ...");
    Gpu gpu;
    if (std::string(argv[1])=="--apply") {
        require(argc==5,"Usage: tile --apply identity-256-8.ivf input.bin output.y");
        Filter f(gpu,read_file(argv[2]));
        evaluate(f,argv[3],argv[4]);
        return 0;
    }
    for (int i=1; i<argc; ++i) {
        auto data=read_file(argv[i]);
        require(data.size()>32 && !std::memcmp(data.data(),"DKIF",4),"Expected IVF input");
        Filter f(gpu,data);
        const auto &p=f.parameters();
        const auto &a=p.CodecSpecific.av1;
        require(p.nNumSlices==1 && p.nBitstreamDataLen<100,"Unexpected tile dimensions");
        std::cout << "{\"bits\":" << f.bits << ",\"payload_bytes\":" << p.nBitstreamDataLen
                  << ",\"offsets\":[" << p.pSliceDataOffsets[0] << "," << p.pSliceDataOffsets[1] << "]"
                  << ",\"type\":" << unsigned(a.lr_type[0]) << ",\"data\":\"" << std::hex << std::setfill('0');
        for (unsigned j=0; j<p.nBitstreamDataLen; ++j)
            std::cout << std::setw(2) << unsigned(p.pBitstreamData[j]);
        std::cout << std::dec << "\"}\n";
    }
} catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
