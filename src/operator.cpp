#include "motion.hpp"
#include <memory>
#include <random>

// Sixteen disjoint 4x4 Walsh-Hadamard transforms per 16x16 macroblock.
// H*H = 16 I. The NVENC cost for aligned blocks is ||H(A-B)||_1 / 2.
// We supply A=anchor+H(x), B=anchor+H(w), yielding 8*||x-w||_1.
// The largest representable symmetric input range has |x| <= 7 (16*7=112).
struct alignas(16) Block { int8_t pixels[16][16]; };
static Block transform(const int8_t *x, int limit) {
    Block b{};
    for (int t=0;t<16;t++) {
        int a[16];
        for (int j=0;j<16;j++) {
            a[j]=x[16*t+j];
            if (std::abs(a[j])>limit) throw std::runtime_error("Vector exceeds selected quantizer range");
        }
        for (int step=1;step<16;step*=2) {
            for (int j=0;j<16;j++) if (!(j&step)) {
                int c=a[j], d=a[j+step];
                a[j]=c+d; a[j+step]=c-d;
            }
        }
        for (int j=0;j<16;j++) b.pixels[(t/4)*4+j/4][(t%4)*4+j%4]=int8_t(a[j]);
    }
    return b;
}
// Layers created on the same thread share one CUDA context. A context per
// layer wastes hundreds of MiB and makes the current-context stack fragile.
static std::shared_ptr<Gpu> acquire_gpu() {
    static thread_local std::weak_ptr<Gpu> cache;
    if (auto g=cache.lock()) return g;
    auto g=std::make_shared<Gpu>();
    cache=g;
    return g;
}
struct Layer {
    std::shared_ptr<Gpu> gpu;
    Motion me;
    int rows, columns, limit;
    std::vector<byte> pattern;
    std::vector<Block> xs, ws;
    bool ready=false;
    Layer(int b,int k,int q,int anchor,int preset):gpu(acquire_gpu()),me(*gpu,k*16,b*16,false,preset),
       rows(b),columns(k),limit(q),pattern(me.w*me.h),xs(b),ws(k) {
        require(q>=1 && q<=7 && anchor>=0 && anchor<=127-q*16,"Invalid quantizer/anchor combination");
        std::mt19937 gen(1411);
        for (auto &v:pattern) v=byte(128+(gen()&1?anchor:-anchor));
    }
    void input(bool weights,const int8_t *p) {
        auto &v=weights ? ws:xs;
        for (size_t i=0;i<v.size();i++) v[i]=transform(p+256*i,limit);
        me.fill(weights?me.reference:me.current,[&](byte *dst,size_t pitch) {
            for (int r=0;r<rows;r++) for (int y=0;y<16;y++) {
                auto d=dst+(16*r+y)*pitch;
                auto a=pattern.data()+(16*r+y)*me.w;
                for (int col=0;col<columns;col++) {
                    const auto *line=v[weights?col:r].pixels[y];
                    for (int i=0;i<16;i++) d[16*col+i]=byte(int(a[16*col+i])+line[i]);
                }
            }
        });
        if (weights) ready=true;
    }
    void score(const int8_t *p,int32_t *cost,byte *flags) {
        require(ready,"Weights have not been set");
        input(false,p);
        me.h264([&](const auto *mv,size_t n) {
            for (size_t i=0;i<n;i++) {
                cost[i]=int32_t(mv[i].mbCost);
                flags[i]=int(mv[i].mv[0].mvx!=0 || mv[i].mv[0].mvy!=0) |
                    (int(mv[i].partitionType!=0 || mv[i].mbType!=1)<<1) | (int(cost[i]%8!=0)<<2);
            }
        });
    }
};

static thread_local std::string error;
extern "C" {
const char *motion_error() { return error.c_str(); }
Layer *motion_create(int b,int k,int q,int anchor,int preset) try {
    require(b>=4 && b<=256 && k>=10 && k<=256, "Layer requires 4..256 rows and 10..256 columns");
    return new Layer(b,k,q,anchor,preset);
} catch (const std::exception &e) { error=e.what(); return nullptr; }
int motion_weights(Layer *l,const int8_t *w) try {
    l->input(true,w); return 0;
} catch (const std::exception &e) { error=e.what(); return -1; }
int motion_score(Layer *l,const int8_t *x,int32_t *cost,byte *flags) try {
    l->score(x,cost,flags); return 0;
} catch (const std::exception &e) { error=e.what(); return -1; }
void motion_times(Layer *l,double *out) {
    out[0]=l->me.upload_us; out[1]=l->me.wait_us; out[2]=double(l->me.calls);
}
void motion_close(Layer *l) { delete l; }
}
