// SPDX-License-Identifier: Apache-2.0
// FlashProve / KV-Prove Project 2 (P2-M3)
// Reusable CUDA 12.4+ Green Context Runtime (`libkvprove_greenctx.so`)
//
// Exposes a minimal C ABI for SM-partitioned CUDA Green Contexts:
//   - kvp_green_ctx_create(dev, req_dec_sms, &handle)
//   - kvp_green_ctx_destroy(handle)
//   - kvp_green_ctx_get_streams(handle, &dec_st, &prv_st, &dec_sms, &prv_sms)
//   - kvp_device_roofline_info(dev, &sm_count, &ridge_ops_per_byte)
//   - kvp_green_ctx_strerror(err)
//
// Designed for zero-rewrite stream injection into PyTorch (`torch.cuda.ExternalStream`)
// and vLLM decode loops alongside FlashProve ALU-bound ZK prover stages.

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

namespace {

constexpr int KVP_OK = 0;
constexpr int KVP_ERR_INVALID_ARG = -1;
constexpr int KVP_ERR_UNSUPPORTED_CUDA = -2;
constexpr int KVP_ERR_DRIVER_INIT = -3;
constexpr int KVP_ERR_DEVICE_GET = -4;
constexpr int KVP_ERR_PRIMARY_CTX = -5;
constexpr int KVP_ERR_GET_RESOURCE = -6;
constexpr int KVP_ERR_SPLIT_RESOURCE = -7;
constexpr int KVP_ERR_GEN_DESC_DEC = -8;
constexpr int KVP_ERR_GEN_DESC_PRV = -9;
constexpr int KVP_ERR_CREATE_DEC_CTX = -10;
constexpr int KVP_ERR_CREATE_PRV_CTX = -11;
constexpr int KVP_ERR_CREATE_DEC_STREAM = -12;
constexpr int KVP_ERR_CREATE_PRV_STREAM = -13;
constexpr int KVP_ERR_DEVICE_ATTR = -14;

struct KvpGreenCtxHandle {
    CUdevice dev;
    CUcontext primary_ctx;
    bool retained_primary_ctx;
    unsigned int dec_sms;
    unsigned int prv_sms;
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12040)
    CUgreenCtx g_dec;
    CUgreenCtx g_prv;
#endif
    CUstream st_dec;
    CUstream st_prv;
};

int ensure_driver_and_device(int dev_ordinal, CUdevice* out_dev) {
    if (dev_ordinal < 0 || out_dev == nullptr) {
        return KVP_ERR_INVALID_ARG;
    }
    if (cuInit(0) != CUDA_SUCCESS) {
        return KVP_ERR_DRIVER_INIT;
    }
    if (cuDeviceGet(out_dev, dev_ordinal) != CUDA_SUCCESS) {
        return KVP_ERR_DEVICE_GET;
    }
    return KVP_OK;
}

// Compute FP32 CUDA cores per SM from compute capability (major, minor).
int fp32_cores_per_sm(int major, int minor) {
    if (major == 7 && minor == 0) return 64;   // Volta
    if (major == 7 && minor == 5) return 64;   // Turing
    if (major == 8 && minor == 0) return 64;   // Ampere A100
    if (major == 8 && minor >= 6) return 128;  // Ampere GA10x / Ada
    if (major == 9 && minor == 0) return 128;  // Hopper H100/H200
    if (major >= 10) return 128;               // Blackwell (sm_100 / sm_120)
    return 64;
}

// Calibrated sustained ridge points matching `KVProve/CoDesignModel.lean` when the GPU
// matches a profiled microarchitecture; falls back to analytic peak-ALU / DRAM-BW ratio.
double estimate_ridge_ops_per_byte(int major, int minor, int sm_count,
                                   int clock_khz, int mem_clock_khz, int bus_width_bits) {
    // Profiled silicon lookup (matches CoDesignModel.lean)
    if (major == 8 && minor == 9) {
        if (sm_count == 58)  return 115.0;  // NVIDIA L4 (260 GB/s sustained, 30.3 TF)
        if (sm_count == 128) return 101.0;  // NVIDIA RTX 4090 (820 GB/s sustained, 82.6 TF)
    }
    if (major == 12 && minor == 0 && sm_count == 170) {
        return 70.0;  // NVIDIA RTX 5090 (1500 GB/s sustained, 104.8 TF)
    }
    if (major == 9 && minor == 0 && (sm_count == 132 || sm_count == 114)) {
        return 25.0;  // NVIDIA H100 SXM5 / PCIe (HBM3)
    }

    // Analytic roofline fallback:
    //   Peak FP32 GFLOP/s = sm_count * cores_per_sm * 2 (FMA) * (clock_khz * 1e-6 GHz)
    //   Peak DRAM GB/s    = 2 (DDR) * (mem_clock_khz * 1e-6 GHz) * (bus_width_bits / 8)
    //   Sustained decode BW is ~80% of theoretical peak.
    const double cores = static_cast<double>(fp32_cores_per_sm(major, minor));
    const double alu_gflops =
        static_cast<double>(sm_count) * cores * 2.0 * (static_cast<double>(clock_khz) * 1e-6);
    const double peak_bw_gbs =
        2.0 * (static_cast<double>(mem_clock_khz) * 1e-6) * (static_cast<double>(bus_width_bits) / 8.0);
    const double sustained_bw_gbs = peak_bw_gbs * 0.80;
    if (sustained_bw_gbs <= 0.0) {
        return 100.0;
    }
    return alu_gflops / sustained_bw_gbs;
}

}  // namespace

extern "C" {

const char* kvp_green_ctx_strerror(int err) {
    switch (err) {
        case KVP_OK:                    return "KVP_OK";
        case KVP_ERR_INVALID_ARG:       return "KVP_ERR_INVALID_ARG: null or invalid argument";
        case KVP_ERR_UNSUPPORTED_CUDA:  return "KVP_ERR_UNSUPPORTED_CUDA: CUDA 12.4+ required for Green Contexts";
        case KVP_ERR_DRIVER_INIT:       return "KVP_ERR_DRIVER_INIT: cuInit failed";
        case KVP_ERR_DEVICE_GET:        return "KVP_ERR_DEVICE_GET: cuDeviceGet failed";
        case KVP_ERR_PRIMARY_CTX:       return "KVP_ERR_PRIMARY_CTX: cuDevicePrimaryCtxRetain failed";
        case KVP_ERR_GET_RESOURCE:      return "KVP_ERR_GET_RESOURCE: cuDeviceGetDevResource(SM) failed";
        case KVP_ERR_SPLIT_RESOURCE:    return "KVP_ERR_SPLIT_RESOURCE: cuDevSmResourceSplitByCount failed";
        case KVP_ERR_GEN_DESC_DEC:      return "KVP_ERR_GEN_DESC_DEC: cuDevResourceGenerateDesc(dec) failed";
        case KVP_ERR_GEN_DESC_PRV:      return "KVP_ERR_GEN_DESC_PRV: cuDevResourceGenerateDesc(prv) failed";
        case KVP_ERR_CREATE_DEC_CTX:    return "KVP_ERR_CREATE_DEC_CTX: cuGreenCtxCreate(dec) failed";
        case KVP_ERR_CREATE_PRV_CTX:    return "KVP_ERR_CREATE_PRV_CTX: cuGreenCtxCreate(prv) failed";
        case KVP_ERR_CREATE_DEC_STREAM: return "KVP_ERR_CREATE_DEC_STREAM: cuGreenCtxStreamCreate(dec) failed";
        case KVP_ERR_CREATE_PRV_STREAM: return "KVP_ERR_CREATE_PRV_STREAM: cuGreenCtxStreamCreate(prv) failed";
        case KVP_ERR_DEVICE_ATTR:       return "KVP_ERR_DEVICE_ATTR: cuDeviceGetAttribute failed";
        default:                        return "KVP_ERR_UNKNOWN";
    }
}

int kvp_green_ctx_create(int dev_ordinal, unsigned int req_dec_sms, void** out_handle) {
    if (out_handle == nullptr || req_dec_sms == 0) {
        return KVP_ERR_INVALID_ARG;
    }
    *out_handle = nullptr;

#if !defined(CUDA_VERSION) || (CUDA_VERSION < 12040)
    (void)dev_ordinal;
    return KVP_ERR_UNSUPPORTED_CUDA;
#else
    CUdevice dev;
    int rc = ensure_driver_and_device(dev_ordinal, &dev);
    if (rc != KVP_OK) {
        return rc;
    }

    auto* h = new KvpGreenCtxHandle();
    std::memset(h, 0, sizeof(KvpGreenCtxHandle));
    h->dev = dev;

    if (cuDevicePrimaryCtxRetain(&h->primary_ctx, dev) != CUDA_SUCCESS) {
        delete h;
        return KVP_ERR_PRIMARY_CTX;
    }
    h->retained_primary_ctx = true;

    CUdevResource full_res{};
    CUdevResource split_res[2]{};
    CUdevResource rem_res{};
    if (cuDeviceGetDevResource(dev, &full_res, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS) {
        cuDevicePrimaryCtxRelease(dev);
        delete h;
        return KVP_ERR_GET_RESOURCE;
    }

    unsigned int nb_groups = 1;
    if (cuDevSmResourceSplitByCount(split_res, &nb_groups, &full_res, &rem_res, 0, req_dec_sms) != CUDA_SUCCESS ||
        nb_groups < 1 || rem_res.sm.smCount == 0) {
        cuDevicePrimaryCtxRelease(dev);
        delete h;
        return KVP_ERR_SPLIT_RESOURCE;
    }

    CUdevResourceDesc desc_dec{};
    CUdevResourceDesc desc_prv{};
    if (cuDevResourceGenerateDesc(&desc_dec, &split_res[0], 1) != CUDA_SUCCESS) {
        cuDevicePrimaryCtxRelease(dev);
        delete h;
        return KVP_ERR_GEN_DESC_DEC;
    }
    if (cuDevResourceGenerateDesc(&desc_prv, &rem_res, 1) != CUDA_SUCCESS) {
        cuDevicePrimaryCtxRelease(dev);
        delete h;
        return KVP_ERR_GEN_DESC_PRV;
    }

    if (cuGreenCtxCreate(&h->g_dec, desc_dec, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) {
        cuDevicePrimaryCtxRelease(dev);
        delete h;
        return KVP_ERR_CREATE_DEC_CTX;
    }
    if (cuGreenCtxCreate(&h->g_prv, desc_prv, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) {
        cuGreenCtxDestroy(h->g_dec);
        cuDevicePrimaryCtxRelease(dev);
        delete h;
        return KVP_ERR_CREATE_PRV_CTX;
    }

    if (cuGreenCtxStreamCreate(&h->st_dec, h->g_dec, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) {
        cuGreenCtxDestroy(h->g_prv);
        cuGreenCtxDestroy(h->g_dec);
        cuDevicePrimaryCtxRelease(dev);
        delete h;
        return KVP_ERR_CREATE_DEC_STREAM;
    }
    if (cuGreenCtxStreamCreate(&h->st_prv, h->g_prv, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) {
        cuStreamDestroy(h->st_dec);
        cuGreenCtxDestroy(h->g_prv);
        cuGreenCtxDestroy(h->g_dec);
        cuDevicePrimaryCtxRelease(dev);
        delete h;
        return KVP_ERR_CREATE_PRV_STREAM;
    }

    h->dec_sms = split_res[0].sm.smCount;
    h->prv_sms = rem_res.sm.smCount;
    *out_handle = static_cast<void*>(h);
    return KVP_OK;
#endif
}

int kvp_green_ctx_destroy(void* handle) {
    if (handle == nullptr) {
        return KVP_ERR_INVALID_ARG;
    }
    auto* h = static_cast<KvpGreenCtxHandle*>(handle);
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12040)
    if (h->st_prv != nullptr) {
        cuStreamDestroy(h->st_prv);
        h->st_prv = nullptr;
    }
    if (h->st_dec != nullptr) {
        cuStreamDestroy(h->st_dec);
        h->st_dec = nullptr;
    }
    if (h->g_prv != nullptr) {
        cuGreenCtxDestroy(h->g_prv);
        h->g_prv = nullptr;
    }
    if (h->g_dec != nullptr) {
        cuGreenCtxDestroy(h->g_dec);
        h->g_dec = nullptr;
    }
#endif
    if (h->retained_primary_ctx) {
        cuDevicePrimaryCtxRelease(h->dev);
        h->retained_primary_ctx = false;
    }
    delete h;
    return KVP_OK;
}

int kvp_green_ctx_get_streams(void* handle,
                              uint64_t* dec_st,
                              uint64_t* prv_st,
                              unsigned int* dec_sms,
                              unsigned int* prv_sms) {
    if (handle == nullptr || dec_st == nullptr || prv_st == nullptr ||
        dec_sms == nullptr || prv_sms == nullptr) {
        return KVP_ERR_INVALID_ARG;
    }
    auto* h = static_cast<KvpGreenCtxHandle*>(handle);
    *dec_st = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h->st_dec));
    *prv_st = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h->st_prv));
    *dec_sms = h->dec_sms;
    *prv_sms = h->prv_sms;
    return KVP_OK;
}

int kvp_device_roofline_info(int dev_ordinal,
                             unsigned int* sm_count,
                             double* ridge_ops_per_byte) {
    if (sm_count == nullptr || ridge_ops_per_byte == nullptr) {
        return KVP_ERR_INVALID_ARG;
    }

    CUdevice dev;
    int rc = ensure_driver_and_device(dev_ordinal, &dev);
    if (rc != KVP_OK) {
        return rc;
    }

    int sms = 0, major = 0, minor = 0, clock_khz = 0, mem_clock_khz = 0, bus_width = 0;
    if (cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&clock_khz, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&mem_clock_khz, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&bus_width, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, dev) != CUDA_SUCCESS) {
        return KVP_ERR_DEVICE_ATTR;
    }

    *sm_count = static_cast<unsigned int>(sms);
    *ridge_ops_per_byte = estimate_ridge_ops_per_byte(
        major, minor, sms, clock_khz, mem_clock_khz, bus_width);
    return KVP_OK;
}

}  // extern "C"
