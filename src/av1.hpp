#pragma once
#include "gpu.hpp"
#include <exception>

// Parse a two-frame AV1 IVF or HEVC Annex B template once. Hold the CUDA arrays, key reference
// state and a deep copy of the inter picture. Every application is another
// decode of that inter picture, with new data in the reference array.
class Filter {
    Gpu &g;
    bool hevc=false;
    CUvideodecoder decoder{};
    CUvideoparser parser{};
    CUstream stream{};
    CUevent input_ready{}, output_ready{};
    std::vector<CUarray> arrays, planes;
    CUVIDPICPARAMS inter{};
    std::vector<byte> data;
    std::vector<unsigned> slices;
    std::exception_ptr error;
    int keys=0, predicted=0;
    void sequence(CUVIDEOFORMAT &fmt) {
        require(!decoder && fmt.codec==(hevc?cudaVideoCodec_HEVC:cudaVideoCodec_AV1) &&
                fmt.chroma_format==cudaVideoChromaFormat_420,"Expected one 4:2:0 sequence");
        w=fmt.coded_width; h=fmt.coded_height; bits=fmt.bit_depth_luma_minus8+8;
        require(w>=128 && h>=128 && w<=1024 && h<=1024 && w%16==0 && h%16==0 &&
                (bits==8||bits==10),"Unsupported filter dimensions or depth");
        stride=w*(bits==8?1:2);
        int n=std::max<int>(fmt.min_num_decode_surfaces,10);
        require(n<=16,"Unexpected AV1 surface count");
        CUVIDDECODECREATEINFO setup{};
        setup.ulWidth=setup.ulTargetWidth=setup.ulMaxWidth=w;
        setup.ulHeight=setup.ulTargetHeight=setup.ulMaxHeight=h;
        setup.ulNumDecodeSurfaces=n;
        setup.CodecType=fmt.codec;
        setup.ChromaFormat=fmt.chroma_format;
        setup.bitDepthMinus8=bits-8;
        setup.OutputFormat=bits==8?cudaVideoSurfaceFormat_NV12_Opaque:cudaVideoSurfaceFormat_P016_Opaque;
        setup.DeinterlaceMode=cudaVideoDeinterlaceMode_Weave;
        setup.ulCreationFlags=cudaVideoCreate_PreferCUVID;
        setup.ulNumOutputSurfaces=0;
        CU(g.dec->cuvidCreateDecoder(&decoder,&setup));
        arrays.resize(n); planes.resize(n);
        for (int k=0;k<n;k++) {
            CUDA_ARRAY3D_DESCRIPTOR a{};
            a.Width=w; a.Height=h; a.NumChannels=3;
            a.Format=bits==8?CU_AD_FORMAT_NV12:CU_AD_FORMAT_P016;
            a.Flags=CUDA_ARRAY3D_VIDEO_ENCODE_DECODE | CUDA_ARRAY3D_SURFACE_LDST;
            CU(g.cu->cuArray3DCreate(&arrays[k],&a));
            CU(g.cu->cuArrayGetPlane(&planes[k],arrays[k],0));
        }
        CUVIDREGISTERDECODESURFACESINFO reg{};
        reg.ulNumDecodeSurfaces=n;
        reg.pDecodeSurfaces=arrays.data();
        CU(g.dec->cuvidRegisterDecodeSurfaces(decoder,&reg));
    }
    void picture(CUVIDPICPARAMS &pic) {
        require(pic.CurrPicIdx>=0 && size_t(pic.CurrPicIdx)<arrays.size(),"Invalid decoded picture index");
        if (hevc ? bool(pic.CodecSpecific.hevc.IdrPicFlag) : pic.CodecSpecific.av1.frame_type==0) {
            require(keys++==0 && !predicted,"Unexpected extra key frame");
            src=pic.CurrPicIdx;
            CU(g.dec->cuvidDecodePictureAsync(decoder,&pic,stream));
            sync();
        } else {
            require(keys==1 && predicted++==0,"Expected a single inter picture");
            if (hevc) {
                const auto &h=pic.CodecSpecific.hevc;
                require(h.weighted_pred_flag && h.NumPocStCurrBefore==1 &&
                        h.RefPicSetStCurrBefore[0]<16 && h.RefPicIdx[h.RefPicSetStCurrBefore[0]]==src,
                        "Wrong HEVC weighting/reference");
            } else {
                const auto &av=pic.CodecSpecific.av1;
                require(av.frame_type==1 && av.lr_type[0]!=0 && av.enable_restoration &&
                        av.ref_frame[0].index==src,"Wrong AV1 filter/reference");
            }
            require(pic.nNumSlices>0 && pic.nNumSlices<=64,"Unexpected tile count");
            require(pic.nBitstreamDataLen>0 && pic.nBitstreamDataLen<=1024*1024,"Invalid P payload");
            dst=pic.CurrPicIdx;
            require(dst!=src,"Same input and output referenced");
            inter=pic;
            data.assign(pic.pBitstreamData,pic.pBitstreamData+pic.nBitstreamDataLen);
            data.resize(data.size()+256,0);
            inter.pBitstreamData=data.data();
            // AV1 uses a start and an end offset for each tile. All lab
            // templates use one tile. Fill both explicitly from parser data.
            slices.assign(pic.pSliceDataOffsets,pic.pSliceDataOffsets+(hevc?1:2)*pic.nNumSlices);
            inter.pSliceDataOffsets=slices.data();
        }
    }
    void parse(const std::vector<byte> &ivf) {
        require(ivf.size()>=56,"Missing video template");
        hevc=!std::memcmp(ivf.data(),"\0\0\0\1",4);
        require(hevc || (!std::memcmp(ivf.data(),"DKIF",4) &&
                !std::memcmp(ivf.data()+8,"AV01",4)),"Expected AV1 IVF or HEVC Annex B input");
        CUVIDPARSERPARAMS p{};
        p.CodecType=hevc?cudaVideoCodec_HEVC:cudaVideoCodec_AV1;
        p.ulMaxNumDecodeSurfaces=10;
        p.pUserData=this;
        p.pfnSequenceCallback=[](void *ctx,CUVIDEOFORMAT *s) -> int {
            auto &f=*static_cast<Filter*>(ctx);
            try { f.sequence(*s); return int(f.arrays.size()); }
            catch (...) { f.error=std::current_exception(); return 0; }
        };
        p.pfnDecodePicture=[](void *ctx,CUVIDPICPARAMS *pic) -> int {
            auto &f=*static_cast<Filter*>(ctx);
            try { f.picture(*pic); return 1; }
            catch (...) { f.error=std::current_exception(); return 0; }
        };
        p.pfnDisplayPicture=[](void*,CUVIDPARSERDISPINFO*) -> int { return 1; };
        CU(g.dec->cuvidCreateVideoParser(&parser,&p));
        auto submit=[&](const byte* data, size_t n) {
            CUVIDSOURCEDATAPACKET packet{};
            packet.flags=CUVID_PKT_ENDOFPICTURE;
            packet.payload=data;
            packet.payload_size=n;
            CUresult result=g.dec->cuvidParseVideoData(parser,&packet);
            if (error) std::rethrow_exception(error);
            CU(result);
        };
        if (hevc) {
            // Our HEVC fixtures end with one complete TRAIL_R slice.
            size_t pos=0;
            for (size_t i=4;i+5<ivf.size();i++)
                if (!std::memcmp(ivf.data()+i,"\0\0\1",3) && (ivf[i+3]>>1&63)==1)
                    pos=i-(ivf[i-1]==0);
            require(pos>0,"Missing HEVC P picture");
            submit(ivf.data(),pos);
            submit(ivf.data()+pos,ivf.size()-pos);
        } else for (size_t pos=32;pos<ivf.size();) {
            require(ivf.size()-pos>=12,"Incomplete IVF header");
            uint32_t n;
            std::memcpy(&n,ivf.data()+pos,4);
            pos+=12;
            require(n>0 && n<=ivf.size()-pos,"Invalid IVF frame size");
            submit(ivf.data()+pos,n);
            pos+=n;
        }
        require(keys==1 && predicted==1,"Expected two frames");
    }
    void release() {
        if (stream) g.cu->cuStreamSynchronize(stream);
        if (parser) g.dec->cuvidDestroyVideoParser(parser);
        if (decoder) g.dec->cuvidDestroyDecoder(decoder);
        for (auto a:arrays) if (a) g.cu->cuArrayDestroy(a);
        if (input_ready) g.cu->cuEventDestroy(input_ready);
        if (output_ready) g.cu->cuEventDestroy(output_ready);
        if (stream) g.cu->cuStreamDestroy(stream);
    }
public:
    int w=0,h=0,bits=0,stride=0,src=-1,dst=-1;
    Filter(Gpu &gpu,const std::vector<byte> &ivf):g(gpu) {
        g.load_decode();
        require(g.dec->cuvidRegisterDecodeSurfaces && g.dec->cuvidDecodePictureAsync && g.cu->cuArrayGetPlane,
                "CUDA/NVDEC opaque surface functions unavailable");
        try {
            CU(g.cu->cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
            CU(g.cu->cuEventCreate(&input_ready,CU_EVENT_DISABLE_TIMING));
            CU(g.cu->cuEventCreate(&output_ready,CU_EVENT_DISABLE_TIMING));
            parse(ivf);
        } catch (...) { release(); throw; }
    }
    Filter(const Filter&)=delete;
    void sync() { CU(g.cu->cuStreamSynchronize(stream)); }
    void launch() { CU(g.dec->cuvidDecodePictureAsync(decoder,&inter,stream)); }
    const CUVIDPICPARAMS &parameters() const { return inter; }
    // Only for the validated fixed picture produced by tools/av1_tile.py.
    // CUVID presents the entropy-coded tile without OBU or frame headers.
    // Keep the parsed picture, references and arrays; change just the tile.
    void set_tile(const byte *tile, size_t n) {
        require(!hevc && w==256 && h==256 && inter.nNumSlices==1 && slices.size()==2 &&
                slices[0]==0 && slices[1]==inter.nBitstreamDataLen &&
                inter.CodecSpecific.av1.lr_type[0]==1 &&
                inter.CodecSpecific.av1.lr_unit_size[0]==2 &&
                tile && n>=12 && n<=48, "Expected one fixed AV1 Wiener tile");
        sync(); // No in-flight work can depend on the old packet.
        data.assign(tile,tile+n);
        data.resize(n+256,0);
        inter.pBitstreamData=data.data();
        inter.nBitstreamDataLen=slices[1]=static_cast<unsigned>(n);
    }
    CUarray input_array() const { return arrays[src]; }
    CUarray output_array() const { return arrays[dst]; }
    void resident(CUdeviceptr in, CUdeviceptr out) {
        // The producer and consumer use CUDA's default stream. Hand over
        // ownership in both directions without a CPU wait or host mapping.
        CU(g.cu->cuEventRecord(input_ready,nullptr));
        CU(g.cu->cuStreamWaitEvent(stream,input_ready,0));
        CUDA_MEMCPY2D c{};
        c.srcMemoryType=CU_MEMORYTYPE_DEVICE;
        c.srcDevice=in;
        c.srcPitch=stride;
        c.dstMemoryType=CU_MEMORYTYPE_ARRAY;
        c.dstArray=planes[src];
        c.WidthInBytes=stride; c.Height=h;
        CU(g.cu->cuMemcpy2DAsync(&c,stream));
        launch();
        c={};
        c.srcMemoryType=CU_MEMORYTYPE_ARRAY;
        c.srcArray=planes[dst];
        c.dstMemoryType=CU_MEMORYTYPE_DEVICE;
        c.dstDevice=out;
        c.dstPitch=stride;
        c.WidthInBytes=stride; c.Height=h;
        CU(g.cu->cuMemcpy2DAsync(&c,stream));
        CU(g.cu->cuEventRecord(output_ready,stream));
        CU(g.cu->cuStreamWaitEvent(nullptr,output_ready,0));
    }
    void replace(const void *input) {
        CUDA_MEMCPY2D c{};
        c.srcMemoryType=CU_MEMORYTYPE_HOST;
        c.srcHost=input;
        c.srcPitch=stride;
        c.dstMemoryType=CU_MEMORYTYPE_ARRAY;
        c.dstArray=planes[src];
        c.WidthInBytes=stride; c.Height=h;
        // A host-to-device copy from pageable memory can return once the
        // bytes reach staging memory. Order it on the decoder's own stream.
        CU(g.cu->cuMemcpy2DAsync(&c,stream));
    }
    void read(void *out, bool key=false) {
        CUDA_MEMCPY2D c{};
        c.srcMemoryType=CU_MEMORYTYPE_ARRAY;
        c.srcArray=planes[key?src:dst];
        c.dstMemoryType=CU_MEMORYTYPE_HOST;
        c.dstHost=out;
        c.dstPitch=stride;
        c.WidthInBytes=stride; c.Height=h;
        CU(g.cu->cuMemcpy2D(&c));
    }
    ~Filter() { release(); }
};
