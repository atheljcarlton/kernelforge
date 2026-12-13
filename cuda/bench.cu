#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_OK(x)                                                                 \
    do {                                                                           \
        cudaError_t e = (x);                                                       \
        if (e != cudaSuccess)                                                      \
            throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e)); \
    } while (0)

#define CUBLAS_OK(x)                                                               \
    do {                                                                           \
        cublasStatus_t e = (x);                                                    \
        if (e != CUBLAS_STATUS_SUCCESS)                                            \
            throw std::runtime_error(std::string(#x) + ": cuBLAS error " + std::to_string((int)e)); \
    } while (0)

// ---------------------------------------------------------------------------
// Baseline kernels: naive and fixed 16x16 shared-memory tiled SGEMM
// ---------------------------------------------------------------------------
__global__ void naive_mm(const float* __restrict__ A, const float* __restrict__ B,
                         float* __restrict__ C, int n) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n || c >= n) return;
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) sum = fmaf(A[r * n + k], B[k * n + c], sum);
    C[r * n + c] = sum;
}

template <int TILE>
__global__ void tiled_mm(const float* __restrict__ A, const float* __restrict__ B,
                         float* __restrict__ C, int n) {
    __shared__ float a[TILE][TILE], b[TILE][TILE];
    int r = blockIdx.y * TILE + threadIdx.y;
    int c = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;
    for (int base = 0; base < n; base += TILE) {
        int ak = base + threadIdx.x;
        int bk = base + threadIdx.y;
        a[threadIdx.y][threadIdx.x] = (r < n && ak < n) ? A[r * n + ak] : 0.0f;
        b[threadIdx.y][threadIdx.x] = (bk < n && c < n) ? B[bk * n + c] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) sum = fmaf(a[threadIdx.y][k], b[k][threadIdx.x], sum);
        __syncthreads();
    }
    if (r < n && c < n) C[r * n + c] = sum;
}

// ---------------------------------------------------------------------------
// Family 1 ("shared"): 18 compile-time-specialized 1x1 shared-tile variants
// ---------------------------------------------------------------------------
template <int TILE, int BK, bool UNROLL>
__global__ void search_mm(const float* __restrict__ A, const float* __restrict__ B,
                          float* __restrict__ C, int n) {
    __shared__ float a[TILE][BK], b[BK][TILE];
    const int r = blockIdx.y * TILE + threadIdx.y;
    const int c = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;
    for (int base = 0; base < n; base += BK) {
        for (int t = threadIdx.x; t < BK; t += TILE) {
            int k = base + t;
            a[threadIdx.y][t] = (r < n && k < n) ? A[r * n + k] : 0.0f;
        }
        for (int t = threadIdx.y; t < BK; t += TILE) {
            int k = base + t;
            b[t][threadIdx.x] = (k < n && c < n) ? B[k * n + c] : 0.0f;
        }
        __syncthreads();
        if constexpr (UNROLL) {
            #pragma unroll
            for (int k = 0; k < BK; ++k) acc = fmaf(a[threadIdx.y][k], b[k][threadIdx.x], acc);
        } else {
            #pragma unroll 1
            for (int k = 0; k < BK; ++k) acc = fmaf(a[threadIdx.y][k], b[k][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (r < n && c < n) C[r * n + c] = acc;
}

// ---------------------------------------------------------------------------
// Family 2 ("regtile"): 32 compile-time-specialized 2D register-blocked SGEMM
// variants with transposed bank-conflict-padded As, strided conflict-free
// LDS.128 register loads, optional float4 LDG/STG, and optional double buffering.
// ---------------------------------------------------------------------------
template <int BM, int BN, int BK, int TM, int TN, bool VEC4, bool DBUF>
__global__ void regtile_mm(const float* __restrict__ A, const float* __restrict__ B,
                           float* __restrict__ C, int n) {
    constexpr int BX = BN / TN;         // 16
    constexpr int BY = BM / TM;         // 16
    constexpr int NUM_THREADS = BX * BY; // 256
    constexpr int RM = TM / 4;          // 1 or 2
    constexpr int RN = TN / 4;          // 1 or 2
    constexpr int PAD_A = 4;            // keeps 16-byte alignment + avoids 32-bank transpose conflicts
    constexpr int PAD_B = 4;
    constexpr int STAGES = DBUF ? 2 : 1;

    __shared__ alignas(16) float As[STAGES][BK][BM + PAD_A];
    __shared__ alignas(16) float Bs[STAGES][BK][BN + PAD_B];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BX + tx;
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;

    const bool aligned_n = ((n & 3) == 0);
    const bool full_m = (block_row + BM <= n);
    const bool full_n = (block_col + BN <= n);

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    }

    auto load_tile = [&](int stage, int k_base) {
        if constexpr (VEC4) {
            if (aligned_n && full_m && full_n && (k_base + BK <= n)) {
                constexpr int A_V4 = (BM * BK) / 4;
                constexpr int BK4 = BK / 4;
                #pragma unroll
                for (int idx = tid; idx < A_V4; idx += NUM_THREADS) {
                    int a_row = idx / BK4;
                    int a_col = (idx % BK4) * 4;
                    float4 v = reinterpret_cast<const float4*>(&A[(block_row + a_row) * n + (k_base + a_col)])[0];
                    As[stage][a_col + 0][a_row] = v.x;
                    As[stage][a_col + 1][a_row] = v.y;
                    As[stage][a_col + 2][a_row] = v.z;
                    As[stage][a_col + 3][a_row] = v.w;
                }
                constexpr int B_V4 = (BK * BN) / 4;
                constexpr int BN4 = BN / 4;
                #pragma unroll
                for (int idx = tid; idx < B_V4; idx += NUM_THREADS) {
                    int b_row = idx / BN4;
                    int b_col = (idx % BN4) * 4;
                    float4 v = reinterpret_cast<const float4*>(&B[(k_base + b_row) * n + (block_col + b_col)])[0];
                    reinterpret_cast<float4*>(&Bs[stage][b_row][b_col])[0] = v;
                }
                return;
            }
        }
        // Boundary-safe scalar fallback (handles odd/non-multiple-of-4 shapes and edge blocks)
        for (int idx = tid; idx < BM * BK; idx += NUM_THREADS) {
            int a_row = idx / BK;
            int a_col = idx % BK;
            int gr = block_row + a_row;
            int gk = k_base + a_col;
            As[stage][a_col][a_row] = (gr < n && gk < n) ? A[gr * n + gk] : 0.0f;
        }
        for (int idx = tid; idx < BK * BN; idx += NUM_THREADS) {
            int b_row = idx / BN;
            int b_col = idx % BN;
            int gk = k_base + b_row;
            int gc = block_col + b_col;
            Bs[stage][b_row][b_col] = (gk < n && gc < n) ? B[gk * n + gc] : 0.0f;
        }
    };

    auto compute_stage = [&](int stage) {
        float regA[TM];
        float regB[TN];
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                int r = im * (BY * 4) + ty * 4;
                float4 va = reinterpret_cast<const float4*>(&As[stage][k][r])[0];
                regA[im * 4 + 0] = va.x;
                regA[im * 4 + 1] = va.y;
                regA[im * 4 + 2] = va.z;
                regA[im * 4 + 3] = va.w;
            }
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                int c = in * (BX * 4) + tx * 4;
                float4 vb = reinterpret_cast<const float4*>(&Bs[stage][k][c])[0];
                regB[in * 4 + 0] = vb.x;
                regB[in * 4 + 1] = vb.y;
                regB[in * 4 + 2] = vb.z;
                regB[in * 4 + 3] = vb.w;
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = fmaf(regA[i], regB[j], acc[i][j]);
                }
            }
        }
    };

    if constexpr (DBUF) {
        int stage = 0;
        if (n > 0) {
            load_tile(0, 0);
            __syncthreads();
        }
        for (int base = 0; base < n; base += BK) {
            int next_base = base + BK;
            if (next_base < n) {
                load_tile(stage ^ 1, next_base);
            }
            compute_stage(stage);
            __syncthreads();
            stage ^= 1;
        }
    } else {
        for (int base = 0; base < n; base += BK) {
            load_tile(0, base);
            __syncthreads();
            compute_stage(0);
            __syncthreads();
        }
    }

    // Epilogue: coalesced float4 global stores when aligned, scalar fallback on edges
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        int r0 = block_row + im * (BY * 4) + ty * 4;
        #pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            int gr = r0 + ii;
            if (gr >= n) continue;
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                int gc0 = block_col + in * (BX * 4) + tx * 4;
                if constexpr (VEC4) {
                    if (aligned_n && gc0 + 3 < n) {
                        float4 out{acc[im * 4 + ii][in * 4 + 0], acc[im * 4 + ii][in * 4 + 1],
                                   acc[im * 4 + ii][in * 4 + 2], acc[im * 4 + ii][in * 4 + 3]};
                        reinterpret_cast<float4*>(&C[gr * n + gc0])[0] = out;
                        continue;
                    }
                }
                #pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    if (gc0 + jj < n) C[gr * n + gc0 + jj] = acc[im * 4 + ii][in * 4 + jj];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel resource metadata & dispatch helpers
// ---------------------------------------------------------------------------
struct KernelMeta {
    int num_regs = 0;
    size_t shared_bytes = 0;
    int block_threads = 0;
    int max_active_blocks_per_sm = 0;
    double theoretical_occupancy = 0.0;
};

template <typename Fn>
KernelMeta inspect_kernel(Fn fn, int block_threads, int max_threads_per_sm) {
    KernelMeta m;
    m.block_threads = block_threads;
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(fn)) == cudaSuccess) {
        m.num_regs = attr.numRegs;
        m.shared_bytes = attr.sharedSizeBytes;
    }
    int active_blocks = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, fn, block_threads, 0) == cudaSuccess) {
        m.max_active_blocks_per_sm = active_blocks;
        if (max_threads_per_sm > 0) {
            m.theoretical_occupancy = std::min(1.0, double(active_blocks * block_threads) / double(max_threads_per_sm));
        }
    }
    return m;
}

// Shared-family dispatch (18 variants)
template <int TILE, int BK>
KernelMeta launch_search_k(const float* A, const float* B, float* C, int n, bool unroll,
                           int max_threads_per_sm, bool meta_only) {
    dim3 threads(TILE, TILE), grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    if (unroll) {
        if (!meta_only) search_mm<TILE, BK, true><<<grid, threads>>>(A, B, C, n);
        return inspect_kernel(search_mm<TILE, BK, true>, TILE * TILE, max_threads_per_sm);
    } else {
        if (!meta_only) search_mm<TILE, BK, false><<<grid, threads>>>(A, B, C, n);
        return inspect_kernel(search_mm<TILE, BK, false>, TILE * TILE, max_threads_per_sm);
    }
}

template <int TILE>
KernelMeta launch_search_tile(const float* A, const float* B, float* C, int n, int bk, bool unroll,
                              int max_threads_per_sm, bool meta_only) {
    switch (bk) {
        case 8:  return launch_search_k<TILE, 8>(A, B, C, n, unroll, max_threads_per_sm, meta_only);
        case 16: return launch_search_k<TILE, 16>(A, B, C, n, unroll, max_threads_per_sm, meta_only);
        case 32: return launch_search_k<TILE, 32>(A, B, C, n, unroll, max_threads_per_sm, meta_only);
        default: throw std::runtime_error("Unsupported K tile");
    }
}

KernelMeta launch_shared(const float* A, const float* B, float* C, int n, int tile, int bk, bool unroll,
                         int max_threads_per_sm, bool meta_only) {
    switch (tile) {
        case 8:  return launch_search_tile<8>(A, B, C, n, bk, unroll, max_threads_per_sm, meta_only);
        case 16: return launch_search_tile<16>(A, B, C, n, bk, unroll, max_threads_per_sm, meta_only);
        case 32: return launch_search_tile<32>(A, B, C, n, bk, unroll, max_threads_per_sm, meta_only);
        default: throw std::runtime_error("Unsupported tile");
    }
}

// Regtile-family dispatch (32 variants: BM in {64,128} x BN in {64,128} x BK in {8,16} x VEC4 x DBUF)
template <int BM, int BN, int BK, bool VEC4, bool DBUF>
KernelMeta launch_regtile_impl(const float* A, const float* B, float* C, int n,
                               int max_threads_per_sm, bool meta_only) {
    constexpr int TM = BM / 16;
    constexpr int TN = BN / 16;
    dim3 threads(16, 16), grid((n + BN - 1) / BN, (n + BM - 1) / BM);
    auto fn = regtile_mm<BM, BN, BK, TM, TN, VEC4, DBUF>;
    if (!meta_only) fn<<<grid, threads>>>(A, B, C, n);
    return inspect_kernel(fn, 256, max_threads_per_sm);
}

template <int BM, int BN, int BK>
KernelMeta launch_regtile_flags(const float* A, const float* B, float* C, int n, bool vec4, bool dbuf,
                                int max_threads_per_sm, bool meta_only) {
    if (vec4 && dbuf)  return launch_regtile_impl<BM, BN, BK, true, true>(A, B, C, n, max_threads_per_sm, meta_only);
    if (vec4 && !dbuf) return launch_regtile_impl<BM, BN, BK, true, false>(A, B, C, n, max_threads_per_sm, meta_only);
    if (!vec4 && dbuf) return launch_regtile_impl<BM, BN, BK, false, true>(A, B, C, n, max_threads_per_sm, meta_only);
    return launch_regtile_impl<BM, BN, BK, false, false>(A, B, C, n, max_threads_per_sm, meta_only);
}

template <int BM, int BN>
KernelMeta launch_regtile_bk(const float* A, const float* B, float* C, int n, int bk, bool vec4, bool dbuf,
                             int max_threads_per_sm, bool meta_only) {
    switch (bk) {
        case 8:  return launch_regtile_flags<BM, BN, 8>(A, B, C, n, vec4, dbuf, max_threads_per_sm, meta_only);
        case 16: return launch_regtile_flags<BM, BN, 16>(A, B, C, n, vec4, dbuf, max_threads_per_sm, meta_only);
        default: throw std::runtime_error("Unsupported regtile BK (must be 8 or 16)");
    }
}

KernelMeta launch_regtile(const float* A, const float* B, float* C, int n, int bm, int bn, int bk,
                          bool vec4, bool dbuf, int max_threads_per_sm, bool meta_only) {
    if (bm == 64 && bn == 64)   return launch_regtile_bk<64, 64>(A, B, C, n, bk, vec4, dbuf, max_threads_per_sm, meta_only);
    if (bm == 64 && bn == 128)  return launch_regtile_bk<64, 128>(A, B, C, n, bk, vec4, dbuf, max_threads_per_sm, meta_only);
    if (bm == 128 && bn == 64)  return launch_regtile_bk<128, 64>(A, B, C, n, bk, vec4, dbuf, max_threads_per_sm, meta_only);
    if (bm == 128 && bn == 128) return launch_regtile_bk<128, 128>(A, B, C, n, bk, vec4, dbuf, max_threads_per_sm, meta_only);
    throw std::runtime_error("Unsupported regtile (bm, bn); must be 64 or 128");
}

// ---------------------------------------------------------------------------
// RAII CUDA helpers & JSON serialization
// ---------------------------------------------------------------------------
struct DeviceBuffer {
    float* ptr = nullptr;
    explicit DeviceBuffer(size_t bytes) {
        if (bytes > 0) CUDA_OK(cudaMalloc(&ptr, bytes));
    }
    ~DeviceBuffer() {
        if (ptr) cudaFree(ptr);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct Events {
    cudaEvent_t start{}, stop{};
    Events() {
        CUDA_OK(cudaEventCreate(&start));
        CUDA_OK(cudaEventCreate(&stop));
    }
    ~Events() {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
};

static void json_string(const std::string& s) {
    std::cout << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') std::cout << '\\' << c;
        else if (c < ' ') std::printf("\\u%04x", int(c));
        else std::cout << c;
    }
    std::cout << '"';
}

// Fill inputs according to selected distribution
static void fill_inputs(std::vector<float>& A, std::vector<float>& B, int n,
                        const std::string& dist, uint32_t seed) {
    const size_t cells = size_t(n) * size_t(n);
    if (dist == "deterministic") {
        for (size_t i = 0; i < cells; ++i) {
            A[i] = float(int(i % 31) - 15) / 31.0f;
            B[i] = float(int((i * 7) % 29) - 14) / 29.0f;
        }
    } else if (dist == "uniform") {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (size_t i = 0; i < cells; ++i) {
            A[i] = u(rng);
            B[i] = u(rng);
        }
    } else if (dist == "normal") {
        std::mt19937 rng(seed);
        std::normal_distribution<float> g(0.0f, 0.5f);
        for (size_t i = 0; i < cells; ++i) {
            A[i] = g(rng);
            B[i] = g(rng);
        }
    } else if (dist == "adversarial") {
        // Mixed wide dynamic range + structured sign alternation to stress FMA accumulation
        std::mt19937 rng(seed ^ 0x9e3779b9u);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (size_t i = 0; i < cells; ++i) {
            float scale = ((i & 7) == 0) ? 4.0f : (((i & 3) == 0) ? 0.05f : 1.0f);
            float sign = ((i + (i / size_t(n))) & 1) ? -1.0f : 1.0f;
            A[i] = sign * scale * (0.25f + 0.75f * std::abs(u(rng)));
            B[i] = scale * u(rng);
        }
    } else {
        throw std::runtime_error("Unknown distribution: " + dist);
    }
}

// Build stratified independent CPU FP64 check coordinates (corners, tile edges, interior)
static std::vector<std::pair<int, int>> build_cpu_check_coords(int n, int max_samples, uint32_t seed) {
    std::vector<std::pair<int, int>> coords;
    auto push_unique = [&](int r, int c) {
        if (r < 0 || r >= n || c < 0 || c >= n) return;
        for (const auto& p : coords)
            if (p.first == r && p.second == c) return;
        coords.emplace_back(r, c);
    };
    const int anchors[] = {0, 1, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, n - 1, n - 2, n / 2};
    for (int r : anchors) {
        for (int c : anchors) {
            if ((int)coords.size() < std::min(max_samples / 2, 128)) push_unique(r, c);
        }
    }
    std::mt19937 rng(seed ^ 0x517cc1b7u);
    std::uniform_int_distribution<int> d(0, n - 1);
    while ((int)coords.size() < std::min(max_samples, n * n)) {
        push_unique(d(rng), d(rng));
        if ((int)coords.size() >= n * n) break;
    }
    return coords;
}

struct ValidationStats {
    double max_abs_err = 0.0;
    double max_scaled_err = 0.0;
    double cpu_fp64_max_abs_err = 0.0;
    double cpu_fp64_max_rel_err = 0.0;
    int cpu_fp64_samples = 0;
    bool has_nonfinite = false;
    bool correct = false;
};

static ValidationStats validate_output(const std::vector<float>& C,
                                       const std::vector<float>& cublas_ref,
                                       const std::vector<std::pair<int, int>>& cpu_coords,
                                       const std::vector<double>& cpu_ref,
                                       int n) {
    ValidationStats st;
    const size_t cells = size_t(n) * size_t(n);
    for (size_t j = 0; j < cells; ++j) {
        if (!std::isfinite(C[j]) || !std::isfinite(cublas_ref[j])) {
            st.has_nonfinite = true;
            continue;
        }
        double err = std::abs(double(C[j]) - double(cublas_ref[j]));
        st.max_abs_err = std::max(st.max_abs_err, err);
        st.max_scaled_err = std::max(st.max_scaled_err, err / (1e-3 + std::abs(double(cublas_ref[j]))));
    }
    st.cpu_fp64_samples = (int)cpu_coords.size();
    for (size_t idx = 0; idx < cpu_coords.size(); ++idx) {
        int r = cpu_coords[idx].first;
        int c = cpu_coords[idx].second;
        float got = C[size_t(r) * size_t(n) + size_t(c)];
        if (!std::isfinite(got)) {
            st.has_nonfinite = true;
            continue;
        }
        double err = std::abs(double(got) - cpu_ref[idx]);
        st.cpu_fp64_max_abs_err = std::max(st.cpu_fp64_max_abs_err, err);
        st.cpu_fp64_max_rel_err = std::max(st.cpu_fp64_max_rel_err, err / (1e-3 + std::abs(cpu_ref[idx])));
    }
    // Scale-aware FP32 tolerance: accounts for O(sqrt(N)) accumulation rounding on wide inputs
    // while keeping strict bounds on small deterministic inputs (<= 0.02 abs, <= 0.05 scaled).
    // For large wide-range inputs, relative/scaled error <= 1e-3 vs both cuBLAS and CPU FP64.
    const bool cublas_ok = (st.max_abs_err <= 0.02 && st.max_scaled_err <= 0.05) || (st.max_scaled_err <= 1e-3);
    const bool cpu_ok = (st.cpu_fp64_max_abs_err <= 0.02 && st.cpu_fp64_max_rel_err <= 0.05) || (st.cpu_fp64_max_rel_err <= 1e-3);
    st.correct = !st.has_nonfinite && cublas_ok && cpu_ok;
    return st;
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t mid = v.size() / 2;
    return (v.size() % 2 == 1) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
}

int main(int argc, char** argv) {
    try {
        int n = 256, iterations = 30, warmups = 5;
        int tile = 16, bk = 16, unroll = 1;
        int bm = 128, bn = 128, vec4 = 1, dbuf = 1;
        int interleaved = 0;
        int cpu_check_samples = 256;
        uint32_t seed = 42;
        bool candidate_only = false;
        bool flush_l2 = false;
        std::string family = "shared";
        std::string dist = "deterministic";

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--candidate-only") { candidate_only = true; continue; }
            if (a == "--flush-l2") { flush_l2 = true; continue; }
            if (i + 1 >= argc)
                throw std::runtime_error("Missing value for option: " + a);
            std::string v = argv[++i];
            if (a == "--family") { family = v; continue; }
            if (a == "--dist") { dist = v; continue; }
            size_t consumed = 0;
            long long x = std::stoll(v, &consumed);
            if (consumed != v.size()) throw std::runtime_error("Non-integer option for " + a);
            if (a == "--size") n = int(x);
            else if (a == "--iterations") iterations = int(x);
            else if (a == "--warmups") warmups = int(x);
            else if (a == "--tile") tile = int(x);
            else if (a == "--bk") bk = int(x);
            else if (a == "--unroll") unroll = int(x);
            else if (a == "--bm") bm = int(x);
            else if (a == "--bn") bn = int(x);
            else if (a == "--vec4") vec4 = int(x);
            else if (a == "--dbuf") dbuf = int(x);
            else if (a == "--interleaved") interleaved = int(x);
            else if (a == "--cpu-check-samples") cpu_check_samples = int(x);
            else if (a == "--seed") seed = uint32_t(x);
            else throw std::runtime_error("Unknown flag: " + a);
        }

        if (family != "shared" && family != "regtile")
            throw std::runtime_error("Unsupported family (must be shared or regtile)");
        if (family == "shared") {
            if ((tile != 8 && tile != 16 && tile != 32) || (bk != 8 && bk != 16 && bk != 32) || (unroll != 0 && unroll != 1))
                throw std::runtime_error("Shared candidate argument outside supported range");
        } else {
            if ((bm != 64 && bm != 128) || (bn != 64 && bn != 128) || (bk != 8 && bk != 16) ||
                (vec4 != 0 && vec4 != 1) || (dbuf != 0 && dbuf != 1))
                throw std::runtime_error("Regtile candidate argument outside supported range");
        }
        if (n < 16 || n > 4096 || iterations < 1 || iterations > 1000 || warmups < 0 || warmups > 100 ||
            interleaved < 0 || interleaved > 50 || cpu_check_samples < 0 || cpu_check_samples > 2048)
            throw std::runtime_error("Argument outside supported range");

        int count = 0;
        CUDA_OK(cudaGetDeviceCount(&count));
        if (count < 1) throw std::runtime_error("No CUDA GPU available");

        cudaDeviceProp gpu{};
        CUDA_OK(cudaGetDeviceProperties(&gpu, 0));
        int mem_clock_khz = 0, mem_bus_bits = 0, core_clock_khz = 0;
        cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0);
        cudaDeviceGetAttribute(&mem_bus_bits, cudaDevAttrGlobalMemoryBusWidth, 0);
        cudaDeviceGetAttribute(&core_clock_khz, cudaDevAttrClockRate, 0);
        // DDR memory bandwidth in GB/s: 2 * clock(Hz) * bus(bytes) / 1e9
        double peak_bw_gbs = 2.0 * double(mem_clock_khz) * 1e3 * (double(mem_bus_bits) / 8.0) / 1e9;

        const size_t cells = size_t(n) * size_t(n);
        const size_t bytes = cells * sizeof(float);
        std::vector<float> A(cells), B(cells), C(cells), reference(cells);
        fill_inputs(A, B, n, dist, seed);

        // Compute independent CPU FP64 spot-check reference BEFORE GPU timing
        auto cpu_coords = build_cpu_check_coords(n, cpu_check_samples, seed);
        std::vector<double> cpu_ref(cpu_coords.size(), 0.0);
        for (size_t idx = 0; idx < cpu_coords.size(); ++idx) {
            int r = cpu_coords[idx].first;
            int c = cpu_coords[idx].second;
            double sum = 0.0;
            for (int k = 0; k < n; ++k) {
                sum += double(A[size_t(r) * size_t(n) + size_t(k)]) * double(B[size_t(k) * size_t(n) + size_t(c)]);
            }
            cpu_ref[idx] = sum;
        }

        DeviceBuffer dA(bytes), dB(bytes), dC(bytes);
        size_t l2_flush_bytes = flush_l2 ? std::max<size_t>(size_t(gpu.l2CacheSize) * 2, 32ull * 1024 * 1024) : 0;
        DeviceBuffer dFlush(l2_flush_bytes);

        CUDA_OK(cudaMemcpy(dA.ptr, A.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dB.ptr, B.data(), bytes, cudaMemcpyHostToDevice));

        cublasHandle_t blas;
        CUBLAS_OK(cublasCreate(&blas));
        // Enforce standard FP32 SIMT math on cuBLAS for apples-to-apples IEEE FP32 comparison
        CUBLAS_OK(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH));
        float alpha = 1.0f, beta = 0.0f;
        // Poison output before reference run as well
        CUDA_OK(cudaMemset(dC.ptr, 0xFF, bytes));
        CUBLAS_OK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, dB.ptr, n, dA.ptr, n, &beta, dC.ptr, n));
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaMemcpy(reference.data(), dC.ptr, bytes, cudaMemcpyDeviceToHost));

        dim3 block16(16, 16), grid16((n + 15) / 16, (n + 15) / 16);

        auto launch = [&](int id) {
            if (id == 0) {
                naive_mm<<<grid16, block16>>>(dA.ptr, dB.ptr, dC.ptr, n);
            } else if (id == 1) {
                tiled_mm<16><<<grid16, block16>>>(dA.ptr, dB.ptr, dC.ptr, n);
            } else if (id == 2) {
                CUBLAS_OK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, dB.ptr, n, dA.ptr, n, &beta, dC.ptr, n));
            } else {
                if (family == "shared")
                    launch_shared(dA.ptr, dB.ptr, dC.ptr, n, tile, bk, unroll != 0, gpu.maxThreadsPerMultiProcessor, false);
                else
                    launch_regtile(dA.ptr, dB.ptr, dC.ptr, n, bm, bn, bk, vec4 != 0, dbuf != 0, gpu.maxThreadsPerMultiProcessor, false);
            }
            CUDA_OK(cudaGetLastError());
        };

        auto get_meta = [&](int id) -> KernelMeta {
            if (id == 0) return inspect_kernel(naive_mm, 256, gpu.maxThreadsPerMultiProcessor);
            if (id == 1) return inspect_kernel(tiled_mm<16>, 256, gpu.maxThreadsPerMultiProcessor);
            if (id == 2) return KernelMeta{};
            if (family == "shared")
                return launch_shared(dA.ptr, dB.ptr, dC.ptr, n, tile, bk, unroll != 0, gpu.maxThreadsPerMultiProcessor, true);
            return launch_regtile(dA.ptr, dB.ptr, dC.ptr, n, bm, bn, bk, vec4 != 0, dbuf != 0, gpu.maxThreadsPerMultiProcessor, true);
        };

        auto poison_output = [&]() {
            CUDA_OK(cudaMemset(dC.ptr, 0xFF, bytes));
        };

        auto maybe_flush_l2 = [&]() {
            if (flush_l2 && dFlush.ptr) {
                CUDA_OK(cudaMemset(dFlush.ptr, 0, l2_flush_bytes));
            }
        };

        // Determine which kernel IDs to evaluate
        // 0=naive, 1=tiled, 2=cublas, 3=candidate
        std::vector<int> ids;
        if (interleaved > 0) {
            if (candidate_only) ids = {1, 2, 3}; // paired tiled vs cublas vs candidate
            else ids = {0, 1, 2};
        } else {
            if (candidate_only) ids = {3};
            else ids = {0, 1, 2};
        }

        const char* names[] = {"naive", "tiled", "cublas", "candidate"};

        // Storage indexed by kernel id (0..3)
        std::vector<double> samples[4];
        ValidationStats vstats[4];
        KernelMeta metas[4];
        for (int id : ids) metas[id] = get_meta(id);

        if (interleaved > 0) {
            // 1. Validate every kernel cleanly once with NaN-poisoned dC before timing
            for (int id : ids) {
                poison_output();
                launch(id);
                CUDA_OK(cudaDeviceSynchronize());
                CUDA_OK(cudaMemcpy(C.data(), dC.ptr, bytes, cudaMemcpyDeviceToHost));
                vstats[id] = validate_output(C, reference, cpu_coords, cpu_ref, n);
            }
            // 2. Warmup all kernels
            for (int id : ids) {
                for (int k = 0; k < warmups; ++k) launch(id);
            }
            CUDA_OK(cudaDeviceSynchronize());

            // 3. Run R randomized-order paired blocks
            std::mt19937 rng(seed);
            Events ev;
            for (int blk = 0; blk < interleaved; ++blk) {
                std::vector<int> order = ids;
                std::shuffle(order.begin(), order.end(), rng);
                for (int id : order) {
                    maybe_flush_l2();
                    CUDA_OK(cudaDeviceSynchronize());
                    CUDA_OK(cudaEventRecord(ev.start));
                    for (int k = 0; k < iterations; ++k) launch(id);
                    CUDA_OK(cudaEventRecord(ev.stop));
                    CUDA_OK(cudaEventSynchronize(ev.stop));
                    float elapsed = 0.0f;
                    CUDA_OK(cudaEventElapsedTime(&elapsed, ev.start, ev.stop));
                    samples[id].push_back(double(elapsed) / double(iterations));
                }
            }
        } else {
            Events ev;
            for (int id : ids) {
                // Poison dC and validate on a clean single run first
                poison_output();
                launch(id);
                CUDA_OK(cudaDeviceSynchronize());
                CUDA_OK(cudaMemcpy(C.data(), dC.ptr, bytes, cudaMemcpyDeviceToHost));
                vstats[id] = validate_output(C, reference, cpu_coords, cpu_ref, n);

                for (int k = 0; k < warmups; ++k) launch(id);
                maybe_flush_l2();
                CUDA_OK(cudaDeviceSynchronize());
                CUDA_OK(cudaEventRecord(ev.start));
                for (int k = 0; k < iterations; ++k) launch(id);
                CUDA_OK(cudaEventRecord(ev.stop));
                CUDA_OK(cudaEventSynchronize(ev.stop));
                float elapsed = 0.0f;
                CUDA_OK(cudaEventElapsedTime(&elapsed, ev.start, ev.stop));
                samples[id].push_back(double(elapsed) / double(iterations));
            }
        }

        // Emit structured JSON
        std::cout << std::fixed << std::setprecision(6);
        std::cout << "{\"schema_version\":2,\"gpu\":";
        json_string(gpu.name);
        std::cout << ",\"compute_capability\":";
        json_string(std::to_string(gpu.major) + "." + std::to_string(gpu.minor));
        std::cout << ",\"device_props\":{\"sm_count\":" << gpu.multiProcessorCount
                  << ",\"l2_cache_bytes\":" << gpu.l2CacheSize
                  << ",\"shared_mem_per_block\":" << gpu.sharedMemPerBlock
                  << ",\"max_threads_per_sm\":" << gpu.maxThreadsPerMultiProcessor
                  << ",\"core_clock_khz\":" << core_clock_khz
                  << ",\"memory_clock_khz\":" << mem_clock_khz
                  << ",\"memory_bus_width_bits\":" << mem_bus_bits
                  << ",\"peak_bandwidth_gb_s\":" << peak_bw_gbs << "}";
        std::cout << ",\"size\":" << n
                  << ",\"iterations\":" << iterations
                  << ",\"warmups\":" << warmups
                  << ",\"dist\":";
        json_string(dist);
        std::cout << ",\"seed\":" << seed
                  << ",\"interleaved_blocks\":" << interleaved
                  << ",\"l2_flushed\":" << (flush_l2 ? "true" : "false")
                  << ",\"results\":[";

        for (size_t idx = 0; idx < ids.size(); ++idx) {
            int id = ids[idx];
            const auto& s = samples[id];
            double med = median_of(s);
            double min_v = *std::min_element(s.begin(), s.end());
            double max_v = *std::max_element(s.begin(), s.end());
            double gflops = (2.0 * double(n) * double(n) * double(n)) / (med * 1e6);
            const auto& vs = vstats[id];
            const auto& km = metas[id];

            if (idx > 0) std::cout << ',';
            std::cout << "{\"kernel\":";
            json_string(names[id]);
            if (id == 3) {
                std::cout << ",\"family\":";
                json_string(family);
                if (family == "shared") {
                    std::cout << ",\"tile\":" << tile
                              << ",\"bk\":" << bk
                              << ",\"unroll\":" << (unroll ? "true" : "false");
                } else {
                    std::cout << ",\"bm\":" << bm
                              << ",\"bn\":" << bn
                              << ",\"bk\":" << bk
                              << ",\"tm\":" << (bm / 16)
                              << ",\"tn\":" << (bn / 16)
                              << ",\"vec4\":" << (vec4 ? "true" : "false")
                              << ",\"dbuf\":" << (dbuf ? "true" : "false");
                }
            }
            std::cout << ",\"ms\":" << med
                      << ",\"median_ms\":" << med
                      << ",\"min_ms\":" << min_v
                      << ",\"max_ms\":" << max_v
                      << ",\"samples_ms\":[";
            for (size_t j = 0; j < s.size(); ++j) {
                if (j > 0) std::cout << ',';
                std::cout << s[j];
            }
            std::cout << "],\"gflops\":" << gflops
                      << ",\"max_abs_error\":" << vs.max_abs_err
                      << ",\"max_scaled_error\":" << vs.max_scaled_err
                      << ",\"cpu_fp64_max_abs_error\":" << vs.cpu_fp64_max_abs_err
                      << ",\"cpu_fp64_max_rel_error\":" << vs.cpu_fp64_max_rel_err
                      << ",\"cpu_fp64_samples\":" << vs.cpu_fp64_samples
                      << ",\"has_nonfinite\":" << (vs.has_nonfinite ? "true" : "false")
                      << ",\"correct\":" << (vs.correct ? "true" : "false");
            if (id != 2) {
                std::cout << ",\"num_regs\":" << km.num_regs
                          << ",\"shared_bytes\":" << km.shared_bytes
                          << ",\"block_threads\":" << km.block_threads
                          << ",\"max_active_blocks_per_sm\":" << km.max_active_blocks_per_sm
                          << ",\"theoretical_occupancy\":" << km.theoretical_occupancy;
            }
            std::cout << '}';
        }
        std::cout << "]}\n";
        cublasDestroy(blas);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "kernelbench: " << e.what() << '\n';
        return 1;
    }
}
