#include "motion.hpp"
#include <random>
#include <map>

static constexpr int W=512,H=256;
static int satd(const byte *a, const byte *b, int width, int n) {
    int sum=0;
    for (int y0=0;y0<16;y0+=n) for (int x0=0;x0<16;x0+=n) {
        int d[64];
        for (int i=0;i<n*n;i++) {
            int idx=(y0+i/n)*width+x0+i%n;
            d[i]=int(a[idx])-b[idx];
        }
        for (int stride=1;stride<n*n;stride*=2) for (int i=0;i<n*n;i++) if (!(i&stride)) {
            int v=d[i], u=d[i+stride];
            d[i]=v+u; d[i+stride]=v-u;
        }
        for (int i=0;i<n*n;i++) sum+=std::abs(d[i]);
    }
    return sum;
}
int main(int argc, char **argv) try {
    Gpu gpu;
    const bool hevc=argc>1 && std::string(argv[1])=="hevc";
    int preset=argc>2 ? std::stoi(argv[2]) : 3;
    Motion m(gpu,W,H,hevc,preset);
    std::mt19937 rng(4);
    std::vector<byte> ref(W*H), q(W*H);
    for (auto &x:ref) x=32+rng()%192;
    m.copy(m.reference,ref);
    for (int shift : {0,1,-3,8,16,32,48,64,96,128}) {
        for (int y=0;y<H;y++) for (int x=0;x<W;x++) q[y*W+x]=ref[y*W+(x+shift+W)%W];
        m.copy(m.current,q);
        size_t count=0,hits=0,inter=0;
        if (!hevc) m.h264([&](const auto* p,size_t n) {
            for (size_t i=0;i<n;i++) {
                int pos=16*(i%(W/16))+shift;
                if (pos<0||pos+16>W) continue;
                count++;
                inter+=p[i].mbType==1;
                hits+=p[i].mv[0].mvx==4*shift && p[i].mv[0].mvy==0 && p[i].mbType==1;
            }
        });
        else m.execute([&](void *p,size_t len) {
            auto v=static_cast<NV_ENC_HEVC_MV_DATA*>(p);
            int ctb=0;
            for (size_t i=0;i<len/sizeof(*v) && ctb<(W/32)*(H/32);i++) {
                int pos=32*(ctb%(W/32))+shift;
                ctb+=v[i].lastCUInCTB!=0;
                if (pos<0||pos+32>W) continue;
                count++;
                inter+=v[i].cuType==1;
                hits+=v[i].cuType==1 && v[i].mv[0].mvx==4*shift && v[i].mv[0].mvy==0;
            }
            require(ctb==(W/32)*(H/32),"Missing HEVC CTB end marker");
        });
        std::cout << "{\"preset\":"<<preset<<",\"codec\":\""<<(hevc?"hevc":"h264")<<"\",\"shift\":"<<shift
                  <<",\"units\":"<<count<<",\"inter\":"<<inter<<",\"exact\":"<<hits<<"}\n";
    }
    if (hevc) return 0;
    for (int mode=0;mode<6;mode++) {
        for (int i=0;i<W*H;i++) {
            int dx=i%16,dy=(i/W)%16,k=(i/16)%(W/16);
            int diff=0;
            if (mode==0) diff=k;
            if (mode==1) diff=(dx==dy&&dx==0)?k:0;
            if (mode==2) diff=((dx+dy)%2?-k:k);
            if (mode==3) diff=(int(rng()%(2*k+1))-k);
            if (mode==4) diff=(dx<8&&dy<8)?k:0;
            if (mode==5) diff=(dx%4==0&&dy%4==0)?k:0;
            q[i]=ref[i]+diff;
        }
        m.copy(m.current,q);
        m.h264([&](const auto* p,size_t n) {
            int rec=0,eqSad=0,eq4=0,eq8=0;
            std::map<int,int> offsets;
            std::cout<<"{\"mode\":"<<mode<<",\"first_row_costs\":[";
            for (size_t i=0;i<n;i++) {
                if(i<W/16) std::cout<<(i?",":"")<<p[i].mbCost;
                if (p[i].mv[0].mvx||p[i].mv[0].mvy||p[i].partitionType||p[i].mbType!=1) continue;
                int off=(i/(W/16))*16*W+(i%(W/16))*16;
                int sad=satd(q.data()+off,ref.data()+off,W,1);
                int s4=satd(q.data()+off,ref.data()+off,W,4);
                int s8=satd(q.data()+off,ref.data()+off,W,8);
                int cost=int(p[i].mbCost);
                rec++;eqSad+=cost==sad;eq4+=cost*2==s4;eq8+=cost*4==s8;
                offsets[cost-sad]++;
            }
            std::cout<<"],\"zero_mv\":"<<rec<<",\"eq_sad\":"<<eqSad<<",\"eq_satd4\":"<<eq4<<",\"eq_satd8\":"<<eq8;
            if (!offsets.empty()) {
                auto best=std::max_element(offsets.begin(),offsets.end(),[](auto a,auto b){return a.second<b.second;});
                std::cout<<",\"common_sad_offset\":"<<best->first<<",\"offset_count\":"<<best->second;
            }
            std::cout<<"}\n";
        });
    }
} catch (const std::exception &e) { std::cerr<<e.what()<<"\n"; return 1; }
