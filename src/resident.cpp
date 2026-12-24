#include "motion.hpp"
#include "av1.hpp"
#include <memory>
#include <cstddef>
static_assert(sizeof(NV_ENC_H264_MV_DATA)==24 && offsetof(NV_ENC_H264_MV_DATA,mbCost)==20);

struct Registered {
    Motion &m;
    DeviceBuffer data;
    NV_ENC_REGISTERED_PTR handle{};
    NV_ENC_INPUT_PTR mapped{};
    Registered(Motion &me,Gpu &gpu,bool output=false):m(me),
      data(gpu,output?m.w*m.h/256*sizeof(NV_ENC_H264_MV_DATA):m.w*m.h*3/2) {
        NV_ENC_REGISTER_RESOURCE r{};
        r.version=NV_ENC_REGISTER_RESOURCE_VER;
        r.resourceType=NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        r.width=output?data.bytes:m.w;
        r.height=output?1:m.h;
        r.pitch=r.width;
        r.resourceToRegister=reinterpret_cast<void*>(data.ptr);
        r.bufferFormat=output?NV_ENC_BUFFER_FORMAT_U8:NV_ENC_BUFFER_FORMAT_NV12;
        r.bufferUsage=output?NV_ENC_OUTPUT_MOTION_VECTOR:NV_ENC_INPUT_IMAGE;
        if (!output) CU(gpu.cu->cuMemsetD8Async(data.ptr,128,data.bytes,nullptr));
        m.check(m.api.nvEncRegisterResource(m.session,&r),"nvEncRegisterResource");
        handle=r.registeredResource;
    }
    void *map() {
        require(!mapped,"Resource mapped twice");
        NV_ENC_MAP_INPUT_RESOURCE p{};
        p.version=NV_ENC_MAP_INPUT_RESOURCE_VER;
        p.registeredResource=handle;
        m.check(m.api.nvEncMapInputResource(m.session,&p),"nvEncMapInputResource");
        return mapped=p.mappedResource;
    }
    void unmap() {
        m.check(m.api.nvEncUnmapInputResource(m.session,mapped),"nvEncUnmapInputResource");
        mapped=nullptr;
    }
    ~Registered() {
        if (mapped) m.api.nvEncUnmapInputResource(m.session,mapped);
        if (handle) m.api.nvEncUnregisterResource(m.session,handle);
    }
};

struct Resident {
    Gpu g{true};
    CUstream stream{};
    Motion me;
    Registered input,weight,mv;
    DeviceBuffer tmp,bias;
    CUmodule module{};
    CUfunction prep{},pack{},fold{};
    int b,k,bits,q,groups;
    bool ready=false;
    Resident(int n,int outputs,int planes,int range,const char *ptx,int sets=1):
      me(g,outputs*16,n*planes*16,false,1,NV_ENC_MV_PRECISION_FULL_PEL,true),
      input(me,g),weight(me,g),mv(me,g,true),
      tmp(g,(n*planes+outputs*sets)*256),bias(g,outputs*sets*sizeof(int)),
      b(n),k(outputs),bits(planes),q(range),groups(sets) {
        auto code=read_file(ptx);
        code.push_back(0);
        CU(g.cu->cuModuleLoadData(&module,code.data()));
        CU(g.cu->cuModuleGetFunction(&prep,module,"prepare"));
        CU(g.cu->cuModuleGetFunction(&pack,module,groups==1?"layout":"layout_grouped"));
        CU(g.cu->cuModuleGetFunction(&fold,module,groups==1?"recover":"recover_grouped"));
    }
    ~Resident() { if(module) g.cu->cuModuleUnload(module); }
    void attach(CUstream io) {
        require(io && !stream && !ready,"Bind a nondefault stream once before submitting work");
        // Registration initialized chroma asynchronously on stream zero.
        CU(g.cu->cuStreamSynchronize(nullptr));
        stream=io;
        me.check(me.api.nvEncSetIOCudaStreams(me.session,&stream,&stream),"nvEncSetIOCudaStreams");
    }
    template<class... Args> void launch(CUfunction fn,int grid,Args... args) {
        void *p[]={static_cast<void*>(&args)...};
        CU(g.cu->cuLaunchKernel(fn,grid,1,1,256,1,1,0,stream,p,nullptr));
    }
    void forward(CUdeviceptr x,CUdeviceptr w, CUdeviceptr y, CUdeviceptr errors, int refresh) {
        require(refresh||ready,"Missing weight surface");
        int rows=b*bits;
        launch(prep,rows+(refresh?k*groups:0),x,w,tmp.ptr,bias.ptr,b,k*groups,q,bits,refresh,errors);
        int grid=(rows*k*64+255)/256;
        if (groups==1)
            launch(pack,grid,tmp.ptr,input.data.ptr,weight.data.ptr,rows,k,q,refresh);
        else
            launch(pack,grid,tmp.ptr,input.data.ptr,weight.data.ptr,rows,k,q,refresh,rows/groups);
        NV_ENC_MEONLY_PARAMS p{};
        p.version=NV_ENC_MEONLY_PARAMS_VER;
        p.inputWidth=me.w; p.inputHeight=me.h;
        p.inputBuffer=input.map();
        p.referenceFrame=weight.map();
        p.mvBuffer=mv.map();
        p.bufferFmt=NV_ENC_BUFFER_FORMAT_NV12;
        me.check(me.api.nvEncRunMotionEstimationOnly(me.session,&p),"nvEncRunMotionEstimationOnly");
        mv.unmap(); weight.unmap(); input.unmap();
        if (groups==1)
            launch(fold,(b*k+255)/256,mv.data.ptr,bias.ptr,y,errors,b*k,k,bits,q);
        else
            launch(fold,(b*k+255)/256,mv.data.ptr,bias.ptr,y,errors,b*k,k,bits,q,b/groups);
        ready=true;
    }
};
struct Decoder {
    Gpu g{true};
    Filter f;
    explicit Decoder(const char *name):f(g,read_file(name)) {
        require(f.w==256 && f.h==256 && f.bits==8,"Resident decoder requires a 256x256 8-bit stream");
    }
};
static thread_local std::string error;
extern "C" {
const char *gpu_error() { return error.c_str(); }
Resident *gpu_new(int n,int outputs,int bits,int q,const char *ptx) try {
    require(n>=1 && bits>=1 && bits<=8 && n<=256/bits && n*bits>=4 &&
            outputs>=10 && outputs<=256 && q>=1 && q<=5,"Invalid matrix geometry");
    return new Resident(n,outputs,bits,q,ptx);
} catch (const std::exception &e) { error=e.what(); return nullptr; }
Resident *gpu_grouped(int n,int outputs,int bits,int q,const char *ptx,int groups) try {
    require(n>=1 && bits>=1 && bits<=8 && n<=256/bits && n*bits>=4 &&
            outputs>=10 && outputs<=256 && q>=1 && q<=5 &&
            groups>=2 && groups<=n && n%groups==0,"Invalid grouped matrix geometry");
    return new Resident(n,outputs,bits,q,ptx,groups);
} catch (const std::exception &e) { error=e.what(); return nullptr; }
int gpu_run(Resident *l, CUdeviceptr x,CUdeviceptr w,CUdeviceptr y,CUdeviceptr errors,int refresh) try {
    l->forward(x,w,y,errors,refresh); return 0;
} catch (const std::exception &e) { error=e.what(); return -1; }
int gpu_attach(Resident *l,CUstream stream) try {
    l->attach(stream); return 0;
} catch (const std::exception &e) { error=e.what(); return -1; }
// Queue a complete matrix on the two streams in alternating digit order.
// The caller fences both producer and consumer streams. Data remain on CUDA.
// x: [input sets, chunks, b, 256]; w: [sets, groups*k, 256];
// y: [2, sets, chunks, b, k]. Grouped single-token inputs are expanded
// to match the padded weight sets. Batched inputs reuse x by tile.
int gpu_pair(Resident *hi,Resident *lo,CUdeviceptr x,CUdeviceptr w0,CUdeviceptr w1,
             CUdeviceptr y,CUdeviceptr e0,CUdeviceptr e1,
             int sets,int inputs,int chunks) try {
    require(hi && lo && hi!=lo && hi->stream && lo->stream && hi->stream!=lo->stream &&
            hi->b==lo->b && hi->k==lo->k && hi->bits==lo->bits &&
            hi->q==lo->q && hi->groups==lo->groups,"Mismatched NVENC sessions");
    require(x && w0 && w1 && y && e0 && e1 && inputs>0 && sets>=inputs && sets%inputs==0 &&
            sets<=4096 && chunks>0 && chunks<=2048,"Bad paired product geometry");
    size_t ws=size_t(hi->k)*hi->groups*256, xs=size_t(hi->b)*256;
    size_t ys=size_t(hi->b)*hi->k*sizeof(int);
    for (int tile=0; tile<sets; tile++) {
        for (int j=0; j<chunks; j++) {
            auto a=x+((tile%inputs)*chunks+j)*xs;
            auto dst=y+(tile*chunks+j)*ys;
            hi->forward(a,w0+tile*ws,dst,e0,j==0);
            lo->forward(a,w1+tile*ws,dst+sets*chunks*ys,e1,j==0);
        }
    }
    return 0;
} catch (const std::exception &e) { error=e.what(); return -1; }
// Copy only requested macroblock rows to a fresh CUDA tensor, after unmap.
// The demo uses this to show mbCost directly, without reconstructing it.
int gpu_records(Resident *l, CUdeviceptr dst, int rows) try {
    require(l->ready && rows>=1 && rows<=l->b*l->bits,"Invalid ME record request");
    CU(l->g.cu->cuMemcpyDtoDAsync(dst,l->mv.data.ptr,rows*l->k*sizeof(NV_ENC_H264_MV_DATA),l->stream));
    return 0;
} catch (const std::exception &e) { error=e.what(); return -1; }
void gpu_free(Resident *l) { delete l; }
Decoder *filter_new(const char *path) try { return new Decoder(path); }
catch (const std::exception &e) { error=e.what(); return nullptr; }
int filter_run(Decoder *d,CUdeviceptr x,CUdeviceptr y) try {
    d->f.resident(x,y);
    return 0;
} catch(const std::exception &e) { error=e.what(); return -1; }
int filter_tile(Decoder *d,const byte *data,int length) try {
    d->f.set_tile(data,length);
    return 0;
} catch(const std::exception &e) { error=e.what(); return -1; }
void filter_free(Decoder *d) { delete d; }
}
