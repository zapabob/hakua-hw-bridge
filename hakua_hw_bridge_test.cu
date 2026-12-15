// hakua_hw_bridge_test.cu
//
// RAII, zero-leak security, memory-safety, adversarial edge-case, and real-hardware
// verification suite for:
//   1. Hakua AVX-512 <-> AVX2 <-> Scalar SIMD Bridge (hakua_simd_bridge.hpp)
//   2. Hakua CUDA 13.5 PCIe 3.0 <-> Pseudo-PCIe 4.0 GPU Wire-Conversion Kernel (hakua_pcie34_kernel.cuh)
#include "hakua_pcie34_kernel.cuh"
#include "hakua_simd_bridge.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace {

template <typename T>
struct ScopedDeviceBuf {
    int dev = 0;
    T* ptr = nullptr;
    ScopedDeviceBuf(int d, size_t count) : dev(d) {
        if (count > 0 && cudaSetDevice(dev) == cudaSuccess) {
            if (cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)) != cudaSuccess) {
                ptr = nullptr;
            }
        }
    }
    ~ScopedDeviceBuf() {
        if (ptr != nullptr) {
            (void) cudaSetDevice(dev);
            (void) cudaFree(ptr);
        }
    }
    ScopedDeviceBuf(const ScopedDeviceBuf&) = delete;
    ScopedDeviceBuf& operator=(const ScopedDeviceBuf&) = delete;
};

struct ScopedPinnedBuf {
    void* ptr = nullptr;
    explicit ScopedPinnedBuf(size_t bytes) {
        if (bytes > 0 && cudaHostAlloc(&ptr, bytes, cudaHostAllocPortable) != cudaSuccess) {
            ptr = nullptr;
        }
    }
    ~ScopedPinnedBuf() {
        if (ptr != nullptr) (void) cudaFreeHost(ptr);
    }
    ScopedPinnedBuf(const ScopedPinnedBuf&) = delete;
    ScopedPinnedBuf& operator=(const ScopedPinnedBuf&) = delete;
};

struct ScopedCudaStream {
    int dev = 0;
    cudaStream_t st = nullptr;
    explicit ScopedCudaStream(int d) : dev(d) {
        if (cudaSetDevice(dev) == cudaSuccess) {
            if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) st = nullptr;
        }
    }
    ~ScopedCudaStream() {
        if (st != nullptr) {
            (void) cudaSetDevice(dev);
            (void) cudaStreamDestroy(st);
        }
    }
    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;
};

bool test_simd_bridge_and_security() {
    const auto& caps = hakua::compat::host_simd_caps();
    std::printf("[SIMD Bridge] Host tier: %s (AVX2=%d, FMA=%d, AVX512F=%d, AVX512BW=%d)\n",
                hakua::compat::simd_tier_name(caps.tier),
                caps.avx2 ? 1 : 0, caps.fma ? 1 : 0, caps.avx512f ? 1 : 0, caps.avx512bw ? 1 : 0);

    // Adversarial boundary checks: nullptr, zero length, size_t overflow
    if (hakua::compat::hakua_dot_f32_bridge(nullptr, nullptr, 1024) != 0.0f) return false;
    if (hakua::compat::hakua_dot_f32_bridge(nullptr, nullptr, 0) != 0.0f) return false;
    const float dummy = 1.0f;
    if (hakua::compat::hakua_dot_f32_bridge(&dummy, &dummy, std::numeric_limits<size_t>::max()) != 0.0f) return false;
    if (hakua::compat::HakuaVec512f::loadu(nullptr).reduce_add() != 0.0f) return false;
    hakua::compat::HakuaVec512f::zero().storeu(nullptr);

    // Positive-definite dot product + odd tail (N = 65539)
    constexpr size_t N = 65539;
    std::vector<float> a(N), b(N);
    for (size_t i = 0; i < N; ++i) {
        a[i] = static_cast<float>((i % 97) + 1) * 0.01f;
        b[i] = static_cast<float>(((i * 7) % 89) + 1) * 0.01f;
    }
    double ref = 0.0;
    for (size_t i = 0; i < N; ++i) ref += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    const float got = hakua::compat::hakua_dot_f32_bridge(a.data(), b.data(), N);
    const double rel_err = std::fabs(static_cast<double>(got) - ref) / (std::fabs(ref) + 1e-12);

    // 16-lane AVX-512 opmask blend parity
    alignas(64) float va[16], vb[16];
    for (int i = 0; i < 16; ++i) {
        va[i] = static_cast<float>(i + 1);
        vb[i] = static_cast<float>((i + 1) * 100);
    }
    const uint16_t k16 = 0xA55Au;
    const auto blended = hakua::compat::HakuaVec512f::mask_blend(
        k16, hakua::compat::HakuaVec512f::loadu(va), hakua::compat::HakuaVec512f::loadu(vb));
    float expected_sum = 0.0f;
    for (int i = 0; i < 16; ++i) expected_sum += ((k16 >> i) & 1u) ? vb[i] : va[i];
    const float blend_err = std::fabs(blended.reduce_add() - expected_sum);

    std::printf("[SIMD Bridge] dot(N=%zu): rel_err=%.3e | mask16_blend_err=%.3e | null/overflow=PASS\n",
                N, rel_err, static_cast<double>(blend_err));
    return (rel_err < 1e-5) && (blend_err == 0.0f);
}

bool test_pcie34_gpu_and_security(bool boot_check) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("[PCIe 3->4] No CUDA GPU detected.\n");
        return false;
    }
    const int src_dev = 0;
    const int dst_dev = (ndev >= 2) ? 1 : 0;
    cudaDeviceProp p0{}, p1{};
    if (cudaGetDeviceProperties(&p0, src_dev) != cudaSuccess ||
        cudaGetDeviceProperties(&p1, dst_dev) != cudaSuccess) {
        return false;
    }
    std::printf("[PCIe 3->4] GPU %d (%s sm_%d%d) -> GPU %d (%s sm_%d%d)\n",
                src_dev, p0.name, p0.major, p0.minor,
                dst_dev, p1.name, p1.major, p1.minor);

    // Adversarial host wrapper checks: nullptr, zero count, size_t overflow
    if (hakua::compat::launch_pcie34_pack_bf16(nullptr, nullptr, 100, nullptr) != cudaErrorInvalidValue) return false;
    if (hakua::compat::launch_pcie34_unpack_bf16(nullptr, nullptr, 100, nullptr) != cudaErrorInvalidValue) return false;
    if (hakua::compat::launch_pcie34_pack_q8(nullptr, nullptr, 100, nullptr) != cudaErrorInvalidValue) return false;
    if (hakua::compat::launch_pcie34_unpack_q8(nullptr, nullptr, 100, nullptr) != cudaErrorInvalidValue) return false;
    if (hakua::compat::launch_pcie34_pack_bf16(nullptr, nullptr, 0, nullptr) != cudaSuccess) return false;

    // Adversarial GPU test: unaligned pointers (offset +1), odd count (37), NaN/+Inf/-Inf sanitization
    {
        constexpr size_t M = 64;
        std::vector<float> adv_in(M, 1.25f);
        adv_in[1] = std::numeric_limits<float>::quiet_NaN();
        adv_in[2] = std::numeric_limits<float>::infinity();
        adv_in[3] = -std::numeric_limits<float>::infinity();
        adv_in[4] = 1e20f;
        ScopedCudaStream s_adv(src_dev);
        ScopedDeviceBuf<float> d_in(src_dev, M), d_out(src_dev, M);
        ScopedDeviceBuf<uint16_t> d_bf(src_dev, M);
        ScopedDeviceBuf<hakua::compat::HakuaQ8WireBlock> d_q8(src_dev, 4);
        if (!s_adv.st || !d_in.ptr || !d_out.ptr || !d_bf.ptr || !d_q8.ptr) return false;
        cudaSetDevice(src_dev);
        cudaMemcpy(d_in.ptr, adv_in.data(), M * sizeof(float), cudaMemcpyHostToDevice);
        // Deliberately unaligned pointers (+1 element = +4B / +2B) and odd length 37!
        if (hakua::compat::launch_pcie34_pack_bf16(d_in.ptr + 1, d_bf.ptr + 1, 37, s_adv.st) != cudaSuccess) return false;
        if (hakua::compat::launch_pcie34_unpack_bf16(d_bf.ptr + 1, d_out.ptr + 1, 37, s_adv.st) != cudaSuccess) return false;
        if (hakua::compat::launch_pcie34_pack_q8(d_in.ptr + 1, d_q8.ptr, 37, s_adv.st) != cudaSuccess) return false;
        if (hakua::compat::launch_pcie34_unpack_q8(d_q8.ptr, d_out.ptr + 1, 37, s_adv.st) != cudaSuccess) return false;
        if (cudaStreamSynchronize(s_adv.st) != cudaSuccess) return false;
        std::vector<float> adv_out(M, 0.0f);
        cudaMemcpy(adv_out.data(), d_out.ptr, M * sizeof(float), cudaMemcpyDeviceToHost);
        for (size_t i = 1; i < 38; ++i) {
            if (!std::isfinite(adv_out[i])) {
                std::printf("[PCIe 3->4] FAIL: non-finite output after Q8 sanitization at idx=%zu\n", i);
                return false;
            }
        }
        std::printf("[PCIe 3->4] Adversarial unaligned(+1)/odd(37)/NaN/Inf test: PASS\n");
    }

    const size_t N = boot_check ? (1u << 18) : (4u << 20);  // 1 MiB on boot check, 16 MiB full bench
    const size_t logical_bytes = N * sizeof(float);
    const size_t bf16_bytes = N * sizeof(uint16_t);
    const size_t q8_blocks = (N + 31u) / 32u;
    const size_t q8_bytes = q8_blocks * sizeof(hakua::compat::HakuaQ8WireBlock);

    std::vector<float> h_in(N), h_out_bf16(N), h_out_q8(N);
    for (size_t i = 0; i < N; ++i) h_in[i] = std::sin(static_cast<float>(i) * 0.0013f) * 2.5f;

    ScopedPinnedBuf h_pinned(logical_bytes);
    ScopedCudaStream s0(src_dev), s1(dst_dev);
    ScopedDeviceBuf<float> d0_fp32(src_dev, N), d1_fp32(dst_dev, N);
    ScopedDeviceBuf<uint16_t> d0_bf16(src_dev, N), d1_bf16(dst_dev, N);
    ScopedDeviceBuf<hakua::compat::HakuaQ8WireBlock> d0_q8(src_dev, q8_blocks), d1_q8(dst_dev, q8_blocks);
    if (!h_pinned.ptr || !s0.st || !s1.st || !d0_fp32.ptr || !d1_fp32.ptr ||
        !d0_bf16.ptr || !d1_bf16.ptr || !d0_q8.ptr || !d1_q8.ptr) {
        return false;
    }

    cudaSetDevice(src_dev);
    if (cudaMemcpy(d0_fp32.ptr, h_in.data(), logical_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;

    const int kIters = boot_check ? 2 : 10;
    auto bench_raw = [&]() -> double {
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            cudaSetDevice(src_dev);
            cudaMemcpyAsync(h_pinned.ptr, d0_fp32.ptr, logical_bytes, cudaMemcpyDeviceToHost, s0.st);
            cudaStreamSynchronize(s0.st);
            cudaSetDevice(dst_dev);
            cudaMemcpyAsync(d1_fp32.ptr, h_pinned.ptr, logical_bytes, cudaMemcpyHostToDevice, s1.st);
            cudaStreamSynchronize(s1.st);
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return (static_cast<double>(logical_bytes) * kIters / 1e9) / sec;
    };
    auto bench_bf16 = [&]() -> double {
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            cudaSetDevice(src_dev);
            hakua::compat::launch_pcie34_pack_bf16(d0_fp32.ptr, d0_bf16.ptr, N, s0.st);
            cudaMemcpyAsync(h_pinned.ptr, d0_bf16.ptr, bf16_bytes, cudaMemcpyDeviceToHost, s0.st);
            cudaStreamSynchronize(s0.st);
            cudaSetDevice(dst_dev);
            cudaMemcpyAsync(d1_bf16.ptr, h_pinned.ptr, bf16_bytes, cudaMemcpyHostToDevice, s1.st);
            hakua::compat::launch_pcie34_unpack_bf16(d1_bf16.ptr, d1_fp32.ptr, N, s1.st);
            cudaStreamSynchronize(s1.st);
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return (static_cast<double>(logical_bytes) * kIters / 1e9) / sec;
    };
    auto bench_q8 = [&]() -> double {
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            cudaSetDevice(src_dev);
            hakua::compat::launch_pcie34_pack_q8(d0_fp32.ptr, d0_q8.ptr, N, s0.st);
            cudaMemcpyAsync(h_pinned.ptr, d0_q8.ptr, q8_bytes, cudaMemcpyDeviceToHost, s0.st);
            cudaStreamSynchronize(s0.st);
            cudaSetDevice(dst_dev);
            cudaMemcpyAsync(d1_q8.ptr, h_pinned.ptr, q8_bytes, cudaMemcpyHostToDevice, s1.st);
            hakua::compat::launch_pcie34_unpack_q8(d1_q8.ptr, d1_fp32.ptr, N, s1.st);
            cudaStreamSynchronize(s1.st);
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return (static_cast<double>(logical_bytes) * kIters / 1e9) / sec;
    };

    (void) bench_raw();
    const double gbps_raw = bench_raw();
    const double gbps_bf16 = bench_bf16();
    cudaSetDevice(dst_dev);
    cudaMemcpy(h_out_bf16.data(), d1_fp32.ptr, logical_bytes, cudaMemcpyDeviceToHost);

    const double gbps_q8 = bench_q8();
    cudaSetDevice(dst_dev);
    cudaMemcpy(h_out_q8.data(), d1_fp32.ptr, logical_bytes, cudaMemcpyDeviceToHost);

    double err_bf16 = 0.0, err_q8 = 0.0;
    for (size_t i = 0; i < N; ++i) {
        err_bf16 = std::fmax(err_bf16, std::fabs(static_cast<double>(h_out_bf16[i] - h_in[i])));
        err_q8 = std::fmax(err_q8, std::fabs(static_cast<double>(h_out_q8[i] - h_in[i])));
    }
    std::printf("[PCIe 3->4] Raw=%.2f GB/s | BF16=%.2f GB/s (%.2fx, err=%.4f) | Q8_0=%.2f GB/s (%.2fx, err=%.4f)\n",
                gbps_raw, gbps_bf16, gbps_bf16 / gbps_raw, err_bf16, gbps_q8, gbps_q8 / gbps_raw, err_q8);

    // N-GPU Ring test across ALL visible GPUs (GPU 0 -> GPU 1 -> ... -> GPU N-1 -> GPU 0)
    if (ndev >= 2) {
        constexpr size_t RN = 65536u;
        std::vector<float> ring_in(RN), ring_out(RN, 0.0f);
        for (size_t i = 0; i < RN; ++i) ring_in[i] = std::cos(static_cast<float>(i) * 0.002f);
        std::vector<std::unique_ptr<ScopedDeviceBuf<float>>> ring_bufs;
        ring_bufs.reserve(static_cast<size_t>(ndev));
        for (int g = 0; g < ndev; ++g) ring_bufs.push_back(std::make_unique<ScopedDeviceBuf<float>>(g, RN));
        bool ring_ok = true;
        for (int g = 0; g < ndev; ++g) {
            if (!ring_bufs[static_cast<size_t>(g)]->ptr) ring_ok = false;
        }
        if (ring_ok) {
            cudaSetDevice(0);
            cudaMemcpy(ring_bufs[0]->ptr, ring_in.data(), RN * sizeof(float), cudaMemcpyHostToDevice);
            for (int g = 0; g < ndev; ++g) {
                const int nxt = (g + 1) % ndev;
                bool p2p = false;
                if (hakua::compat::transfer_ngpu_wire_sync(
                        g, nxt, ring_bufs[static_cast<size_t>(g)]->ptr, ring_bufs[static_cast<size_t>(nxt)]->ptr,
                        RN, hakua::compat::WireMode::BF16_2x, &p2p) != cudaSuccess) {
                    ring_ok = false;
                    break;
                }
            }
            if (ring_ok) {
                cudaSetDevice(0);
                cudaMemcpy(ring_out.data(), ring_bufs[0]->ptr, RN * sizeof(float), cudaMemcpyDeviceToHost);
                double ring_err = 0.0;
                for (size_t i = 0; i < RN; ++i) {
                    ring_err = std::fmax(ring_err, std::fabs(static_cast<double>(ring_out[i] - ring_in[i])));
                }
                ring_ok = (ring_err < 0.02);
                std::printf("[PCIe 3->4] %d-GPU Ring (0->...->%d->0, BF16 2x wire): max_abs_err=%.4f (%s)\n",
                            ndev, ndev - 1, ring_err, ring_ok ? "PASS" : "FAIL");
            }
        }
        if (!ring_ok) return false;
    }
    return (err_bf16 < 0.05) && (err_q8 < 0.05);
}

}  // namespace

int main(int argc, char** argv) {
    bool boot_check = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--boot-check") == 0) boot_check = true;
    }
    const bool ok_simd = test_simd_bridge_and_security();
    const bool ok_pcie = test_pcie34_gpu_and_security(boot_check);
    std::printf("HAKUA_HW_BRIDGE_VERIFY: simd=%s pcie34=%s\n", ok_simd ? "PASS" : "FAIL", ok_pcie ? "PASS" : "FAIL");
    return (ok_simd && ok_pcie) ? 0 : 1;
}
