#pragma once
#include <ffnvcodec/dynlink_loader.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using byte = uint8_t;
using Clock = std::chrono::steady_clock;
inline double us_since(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}
inline void require(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(what);
}
inline void cuda_check(CUresult result, const char *expr) {
    if (result) throw std::runtime_error(std::string(expr) + ": CUDA error " + std::to_string(result));
}
#define CU(call) cuda_check((call), #call)
#define EN(call) check((call), #call)
struct Gpu {
    CudaFunctions *cu = nullptr;
    CuvidFunctions *dec = nullptr;
    NvencFunctions *enc = nullptr;
    CUcontext context{};
    bool borrowed;
    CUdevice device{};
    char name[128]{};
    explicit Gpu(bool use_current=false): borrowed(use_current) {
        require(!cuda_load_functions(&cu, nullptr), "Cannot load the CUDA driver");
        CU(cu->cuInit(0));
        CU(cu->cuDeviceGet(&device, 0));
        CU(cu->cuDeviceGetName(name, sizeof(name), device));
        if (borrowed) {
            CU(cu->cuCtxGetCurrent(&context));
            require(context!=nullptr,"Initialize CUDA before attaching video operators");
            CU(cu->cuCtxGetDevice(&device));
        } else CU(cu->cuCtxCreate(&context, 0, device));
    }
    void load_decode() {
        if (!dec) require(!cuvid_load_functions(&dec, nullptr), "Cannot load libnvcuvid");
    }
    void load_encode() {
        if (!enc) require(!nvenc_load_functions(&enc, nullptr), "Cannot load libnvidia-encode");
    }
    ~Gpu() {
        if (!borrowed) cu->cuCtxDestroy(context);
        if (dec) cuvid_free_functions(&dec);
        if (enc) nvenc_free_functions(&enc);
        cuda_free_functions(&cu);
    }
    Gpu(const Gpu &) = delete;
};
struct DeviceBuffer {
    CudaFunctions *cu;
    CUdeviceptr ptr{};
    size_t bytes;
    DeviceBuffer(Gpu &gpu, size_t sz): cu(gpu.cu), bytes(sz) { CU(cu->cuMemAlloc(&ptr, bytes)); }
    void upload(const void *data) { CU(cu->cuMemcpyHtoD(ptr, data, bytes)); }
    void download(void *data) const { CU(cu->cuMemcpyDtoH(data, ptr, bytes)); }
    ~DeviceBuffer() { cu->cuMemFree(ptr); }
    DeviceBuffer(const DeviceBuffer &) = delete;
};
struct Encoder {
    NV_ENCODE_API_FUNCTION_LIST api{};
    void *session{};
    void check(NVENCSTATUS rc, const char *expr) const {
        if (!rc) return;
        auto detail = session && api.nvEncGetLastErrorString ? api.nvEncGetLastErrorString(session) : nullptr;
        throw std::runtime_error(std::string(expr) + ": NVENC error " + std::to_string(rc) + " " + (detail ? detail : ""));
    }
    explicit Encoder(Gpu &gpu) {
        gpu.load_encode();
        api.version = NV_ENCODE_API_FUNCTION_LIST_VER;
        EN(gpu.enc->NvEncodeAPICreateInstance(&api));
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS params{};
        params.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
        params.apiVersion = NVENCAPI_VERSION;
        params.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
        params.device = gpu.context;
        EN(api.nvEncOpenEncodeSessionEx(&params, &session));
    }
    int cap(GUID codec, NV_ENC_CAPS what) const {
        NV_ENC_CAPS_PARAM p{};
        p.version = NV_ENC_CAPS_PARAM_VER;
        p.capsToQuery = what;
        int value = 0;
        EN(api.nvEncGetEncodeCaps(session, codec, &p, &value));
        return value;
    }
    ~Encoder() { if (session) api.nvEncDestroyEncoder(session); }
    Encoder(const Encoder &) = delete;
};
inline std::vector<byte> read_file(const std::string &name) {
    std::ifstream f(name, std::ios::binary | std::ios::ate);
    require(f.good() && f.tellg() > 0, "Missing or empty input: " + name);
    std::vector<byte> b(f.tellg());
    f.seekg(0);
    require(bool(f.read(reinterpret_cast<char*>(b.data()), b.size())), "Short read: " + name);
    return b;
}
