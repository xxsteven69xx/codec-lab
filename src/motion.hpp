#pragma once
#include "gpu.hpp"

// All inputs are luma-only, with neutral chroma, 16x16 full-pixel comparisons.
// HEVC's output is variable length and lacks the H.264 macroblock cost.
struct Motion : Encoder {
    const int w,h;
    const bool hevc;
    NV_ENC_INPUT_PTR current{}, reference{};
    NV_ENC_OUTPUT_PTR vectors{};
    double upload_us=0, wait_us=0;
    uint64_t calls=0;
    Motion(Gpu &gpu, int width, int height, bool h265=false, int preset=3,
           NV_ENC_MV_PRECISION precision=NV_ENC_MV_PRECISION_FULL_PEL, bool vidmem=false)
        : Encoder(gpu), w(width), h(height), hevc(h265) {
        GUID id = hevc ? NV_ENC_CODEC_HEVC_GUID : NV_ENC_CODEC_H264_GUID;
        require(cap(id,NV_ENC_CAPS_SUPPORT_MEONLY_MODE) > 0, "ME-only not supported");
        require(w%16==0 && h%16==0 && w>=cap(id,NV_ENC_CAPS_WIDTH_MIN) && h>=cap(id,NV_ENC_CAPS_HEIGHT_MIN)
                && w<=cap(id,NV_ENC_CAPS_WIDTH_MAX) && h<=cap(id,NV_ENC_CAPS_HEIGHT_MAX),"Invalid shape");
        NV_ENC_INITIALIZE_PARAMS p{};
        p.version = NV_ENC_INITIALIZE_PARAMS_VER;
        p.enableMEOnlyMode = 1;
        p.enableOutputInVidmem=vidmem;
        p.encodeGUID = id;
        const GUID presets[] = {NV_ENC_PRESET_P1_GUID,NV_ENC_PRESET_P2_GUID,NV_ENC_PRESET_P3_GUID,
                                NV_ENC_PRESET_P4_GUID,NV_ENC_PRESET_P5_GUID,NV_ENC_PRESET_P6_GUID,NV_ENC_PRESET_P7_GUID};
        require(preset >= 1 && preset <= 7, "preset outside [1,7]");
        p.presetGUID = presets[preset-1];
        p.encodeWidth=p.darWidth=p.maxEncodeWidth=w;
        p.encodeHeight=p.darHeight=p.maxEncodeHeight=h;
        p.frameRateNum=30;
        p.frameRateDen=1;
        NV_ENC_CONFIG cfg{};
        cfg.version=NV_ENC_CONFIG_VER;
        cfg.mvPrecision=precision;
        cfg.profileGUID=NV_ENC_CODEC_PROFILE_AUTOSELECT_GUID;
        cfg.frameIntervalP=1;
        cfg.frameFieldMode=NV_ENC_PARAMS_FRAME_FIELD_MODE_FRAME;
        cfg.gopLength=NVENC_INFINITE_GOPLENGTH;
        if (!hevc) {
            auto &m=cfg.encodeCodecConfig.h264MeOnlyConfig;
            m.disablePartition16x8=m.disablePartition8x16=m.disablePartition8x8=m.disableIntraSearch=1;
        }
        p.encodeConfig=&cfg;
        EN(api.nvEncInitializeEncoder(session,&p));
        if (vidmem) return;
        for (auto *out : {&current,&reference}) {
            NV_ENC_CREATE_INPUT_BUFFER b{};
            b.version=NV_ENC_CREATE_INPUT_BUFFER_VER;
            b.width=w;
            b.height=h;
            b.bufferFmt=NV_ENC_BUFFER_FORMAT_NV12;
            EN(api.nvEncCreateInputBuffer(session,&b));
            *out=b.inputBuffer;
        }
        NV_ENC_CREATE_MV_BUFFER b{};
        b.version=NV_ENC_CREATE_MV_BUFFER_VER;
        EN(api.nvEncCreateMVBuffer(session,&b));
        vectors=b.mvBuffer;
    }
    template<class F> void fill(NV_ENC_INPUT_PTR input, F fn) {
        const auto start=Clock::now();
        NV_ENC_LOCK_INPUT_BUFFER lock{};
        lock.version=NV_ENC_LOCK_INPUT_BUFFER_VER;
        lock.inputBuffer=input;
        EN(api.nvEncLockInputBuffer(session,&lock));
        auto dst=static_cast<byte*>(lock.bufferDataPtr);
        const size_t pitch=lock.pitch;
        fn(dst,pitch);
        std::memset(dst+pitch*h,128,pitch*h/2);
        EN(api.nvEncUnlockInputBuffer(session,input));
        upload_us+=us_since(start);
    }
    void copy(NV_ENC_INPUT_PTR input, const std::vector<byte> &src) {
        require(src.size()==size_t(w*h),"Unexpected frame size");
        fill(input,[&](byte *dst,size_t pitch) {
            for (int y=0;y<h;y++) std::memcpy(dst+y*pitch,src.data()+w*y,w);
        });
    }
    template<class F> void execute(F read) {
        const auto start=Clock::now();
        NV_ENC_MEONLY_PARAMS p{};
        p.version=NV_ENC_MEONLY_PARAMS_VER;
        p.inputWidth=w;
        p.inputHeight=h;
        p.inputBuffer=current;
        p.referenceFrame=reference;
        p.mvBuffer=vectors;
        p.bufferFmt=NV_ENC_BUFFER_FORMAT_NV12;
        EN(api.nvEncRunMotionEstimationOnly(session,&p));
        NV_ENC_LOCK_BITSTREAM lock{};
        lock.version=NV_ENC_LOCK_BITSTREAM_VER;
        lock.outputBitstream=vectors;
        EN(api.nvEncLockBitstream(session,&lock));
        wait_us+=us_since(start);
        calls++;
        require(lock.bitstreamBufferPtr != nullptr, "Missing ME data");
        read(lock.bitstreamBufferPtr,lock.bitstreamSizeInBytes);
        EN(api.nvEncUnlockBitstream(session,vectors));
    }
    template<class F> void h264(F read) {
        require(!hevc,"H264 motion outputs required");
        execute([&](void* ptr,size_t bytes) {
            const size_t n=w*h/256;
            require(bytes>=n*sizeof(NV_ENC_H264_MV_DATA),"Truncated H264 ME buffer ("+std::to_string(bytes)+" bytes)");
            read(static_cast<const NV_ENC_H264_MV_DATA*>(ptr),n);
        });
    }
    ~Motion() {
        if (vectors) api.nvEncDestroyMVBuffer(session,vectors);
        if (reference) api.nvEncDestroyInputBuffer(session,reference);
        if (current) api.nvEncDestroyInputBuffer(session,current);
    }
};
