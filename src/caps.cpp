#include "gpu.hpp"

int main() try {
    Gpu gpu;
    gpu.load_decode();
    int driver;
    CU(gpu.cu->cuDriverGetVersion(&driver));
    Encoder enc(gpu);
    uint32_t version = 0;
    enc.check(gpu.enc->NvEncodeAPIGetMaxSupportedVersion(&version), "NVENC version");
    std::cout << "{\"device\":\"" << gpu.name << "\",\"cuda_api\":" << driver
              << ",\"nvenc_api\":\"" << (version >> 4) << "." << (version & 15) << "\"}\n";
    struct Codec { const char *name; GUID guid; cudaVideoCodec type; };
    for (auto [name, guid, type] : {
        Codec{"h264",NV_ENC_CODEC_H264_GUID,cudaVideoCodec_H264},
        Codec{"hevc",NV_ENC_CODEC_HEVC_GUID,cudaVideoCodec_HEVC},
        Codec{"av1", NV_ENC_CODEC_AV1_GUID, cudaVideoCodec_AV1}}) {
        struct Cap { const char *name; NV_ENC_CAPS key; };
        std::cout << "{\"encode\":\"" << name << "\"";
        for (auto [key, query] : {
            Cap{"engines",NV_ENC_CAPS_NUM_ENCODER_ENGINES},
            Cap{"me_only",NV_ENC_CAPS_SUPPORT_MEONLY_MODE},
            Cap{"min_w",NV_ENC_CAPS_WIDTH_MIN}, Cap{"min_h",NV_ENC_CAPS_HEIGHT_MIN},
            Cap{"max_w",NV_ENC_CAPS_WIDTH_MAX}, Cap{"max_h",NV_ENC_CAPS_HEIGHT_MAX},
            Cap{"ten_bit",NV_ENC_CAPS_SUPPORT_10BIT_ENCODE},
            Cap{"block_stats",NV_ENC_CAPS_OUTPUT_BLOCK_STATS},
            Cap{"row_stats",NV_ENC_CAPS_OUTPUT_ROW_STATS},
            Cap{"recon",NV_ENC_CAPS_OUTPUT_RECON_SURFACE},
            Cap{"lossless",NV_ENC_CAPS_SUPPORT_LOSSLESS_ENCODE},
            Cap{"weighted",NV_ENC_CAPS_SUPPORT_WEIGHTED_PREDICTION},
            Cap{"yuv444",NV_ENC_CAPS_SUPPORT_YUV444_ENCODE}}) {
            std::cout << ",\"" << key << "\":";
            try { std::cout << enc.cap(guid, query); }
            catch (const std::exception &e) { std::cerr << name << ":" << key << " " << e.what() << "\n"; std::cout << "null"; }
        }
        std::cout << "}\n";
        for (int bits : {8,10,12}) {
            CUVIDDECODECAPS d{};
            d.eCodecType=type;
            d.eChromaFormat=cudaVideoChromaFormat_420;
            d.nBitDepthMinus8=bits-8;
            CU(gpu.dec->cuvidGetDecoderCaps(&d));
            std::cout << "{\"decode\":\"" << name << "\",\"bits\":" << bits
                      << ",\"supported\":" << +d.bIsSupported << ",\"engines\":" << +d.nNumNVDECs
                      << ",\"min_w\":" << d.nMinWidth << ",\"min_h\":" << d.nMinHeight
                      << ",\"max_w\":" << d.nMaxWidth << ",\"max_h\":" << d.nMaxHeight
                      << ",\"histogram\":" << +d.bIsHistogramSupported << ",\"stats\":" << +d.bIsDecodeStatsSupported
                      << ",\"format_mask\":" << d.nOutputFormatMask << "}\n";
        }
    }
} catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
