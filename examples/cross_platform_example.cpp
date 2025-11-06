/***************************************************************************
 * Cross-Platform SIMD Example using Architecture Abstraction Layer
 *
 * This example demonstrates how to write SIMD code that works efficiently
 * across different architectures (AVX, ARM NEON, etc.) using the new
 * architecture abstraction layer.
 *
 * The code will automatically use:
 * - AVX instructions on x86_64 systems with AVX support
 * - Optimized ARM NEON instructions on ARM systems (ARM8.1+ gets vaddvq, etc.)
 * - Fallback implementations on older systems
 ****************************************************************************/

#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <xsimd/xsimd.hpp>

// Include the new architecture abstraction headers
#include "../include/xsimd/arch/xsimd_arch_abstraction.hpp"
#include "../include/xsimd/arch/xsimd_neon_optimized.hpp"

/**
 * Example 1: Computing vector dot product using architecture abstraction
 *
 * This function works identically on AVX and ARM, but uses optimal
 * instructions for each platform.
 */
template <class T, class Arch = xsimd::default_arch>
T dot_product(std::vector<T> const& a, std::vector<T> const& b)
{
    using batch_type = xsimd::batch<T, Arch>;
    using ops = xsimd::arch_operations<T, Arch>;

    constexpr size_t simd_size = batch_type::size;
    size_t vec_size = a.size();
    size_t align_size = vec_size - (vec_size % simd_size);

    // Accumulator for vectorized part
    batch_type acc = batch_type(T(0));

    // Vectorized loop
    for (size_t i = 0; i < align_size; i += simd_size)
    {
        batch_type va = ops::load_unaligned(&a[i]);
        batch_type vb = ops::load_unaligned(&b[i]);
        acc = acc + va * vb;
    }

    // Horizontal reduction - uses optimal implementation per architecture:
    // - AVX: Recursive decomposition to SSE
    // - ARM8.1+: Single vaddvq instruction
    // - Older ARM: Pairwise reduction
    T result = ops::reduce_add(acc);

    // Handle remaining elements
    for (size_t i = align_size; i < vec_size; ++i)
    {
        result += a[i] * b[i];
    }

    return result;
}

/**
 * Example 2: Vector normalization using horizontal operations
 *
 * Demonstrates use of horizontal_add convenience function
 */
template <class T, class Arch = xsimd::default_arch>
void normalize_vectors(std::vector<T>& data, size_t vec_dim)
{
    using batch_type = xsimd::batch<T, Arch>;
    using ops = xsimd::arch_operations<T, Arch>;

    size_t num_vectors = data.size() / vec_dim;
    constexpr size_t simd_size = batch_type::size;

    for (size_t v = 0; v < num_vectors; ++v)
    {
        size_t base = v * vec_dim;
        size_t align_size = vec_dim - (vec_dim % simd_size);

        // Compute squared norm using SIMD
        batch_type norm_sq = batch_type(T(0));
        for (size_t i = 0; i < align_size; i += simd_size)
        {
            batch_type val = ops::load_unaligned(&data[base + i]);
            norm_sq = norm_sq + val * val;
        }

        T norm_sq_scalar = ops::reduce_add(norm_sq);

        // Handle remainder
        for (size_t i = align_size; i < vec_dim; ++i)
        {
            norm_sq_scalar += data[base + i] * data[base + i];
        }

        T norm = std::sqrt(norm_sq_scalar);
        T inv_norm = T(1) / norm;

        // Normalize using SIMD
        batch_type inv_norm_vec = batch_type(inv_norm);
        for (size_t i = 0; i < align_size; i += simd_size)
        {
            batch_type val = ops::load_unaligned(&data[base + i]);
            val = val * inv_norm_vec;
            ops::store_unaligned(&data[base + i], val);
        }

        // Handle remainder
        for (size_t i = align_size; i < vec_dim; ++i)
        {
            data[base + i] *= inv_norm;
        }
    }
}

/**
 * Example 3: Demonstrating swizzle/permutation operations
 *
 * Shows how to use compile-time constant masks for efficient permutation
 */
template <class Arch = xsimd::default_arch>
void demonstrate_swizzle()
{
    using batch_type = xsimd::batch<float, Arch>;
    using ops = xsimd::arch_operations<float, Arch>;

    std::cout << "\n=== Swizzle/Permutation Example ===\n";

    // Create a test vector [1.0, 2.0, 3.0, 4.0, ...]
    alignas(32) float data[8];
    for (int i = 0; i < 8; ++i)
    {
        data[i] = static_cast<float>(i + 1);
    }

    batch_type vec = ops::load_aligned(data);

    std::cout << "Original vector: ";
    for (size_t i = 0; i < batch_type::size; ++i)
    {
        std::cout << vec.get(i) << " ";
    }
    std::cout << "\n";

    // Reverse the vector
    batch_type reversed = ops::reverse(vec);
    std::cout << "Reversed vector: ";
    for (size_t i = 0; i < batch_type::size; ++i)
    {
        std::cout << reversed.get(i) << " ";
    }
    std::cout << "\n";

    std::cout << "Note: Uses optimal permutation instructions per architecture\n";
    std::cout << "  - AVX: Uses _mm256_permutevar8x32_ps or similar\n";
    std::cout << "  - ARM8: Uses vqtbl1q_u8 (extended table lookup)\n";
    std::cout << "  - Older ARM: Optimized fallback with vtbl1_u8\n";
}

/**
 * Example 4: Finding min/max using horizontal operations
 */
template <class T, class Arch = xsimd::default_arch>
void find_min_max(std::vector<T> const& data, T& min_val, T& max_val)
{
    using batch_type = xsimd::batch<T, Arch>;
    using ops = xsimd::arch_operations<T, Arch>;

    constexpr size_t simd_size = batch_type::size;
    size_t vec_size = data.size();
    size_t align_size = vec_size - (vec_size % simd_size);

    if (vec_size == 0) return;

    // Initialize with first batch
    batch_type vec_min = ops::load_unaligned(&data[0]);
    batch_type vec_max = vec_min;

    // Process remaining batches
    for (size_t i = simd_size; i < align_size; i += simd_size)
    {
        batch_type val = ops::load_unaligned(&data[i]);
        vec_min = xsimd::min(vec_min, val);
        vec_max = xsimd::max(vec_max, val);
    }

    // Horizontal reduction - uses optimal implementation:
    // - AVX: Recursive decomposition
    // - ARM8.1+: Single vminvq/vmaxvq instruction
    // - Older ARM: Pairwise min/max
    min_val = ops::reduce_min(vec_min);
    max_val = ops::reduce_max(vec_max);

    // Handle remainder
    for (size_t i = align_size; i < vec_size; ++i)
    {
        min_val = (std::min)(min_val, data[i]);
        max_val = (std::max)(max_val, data[i]);
    }
}

/**
 * Benchmark helper
 */
template <class Func>
double benchmark(Func&& func, int iterations = 1000)
{
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; ++i)
    {
        func();
    }
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double, std::milli> duration = end - start;
    return duration.count() / iterations;
}

int main()
{
    std::cout << "=== Cross-Platform SIMD Examples ===\n\n";

    // Detect architecture
    std::cout << "Architecture information:\n";
#if defined(__AVX__)
    std::cout << "  Detected: AVX\n";
    std::cout << "  Vector width: 256 bits\n";
#elif defined(__ARM_NEON)
    std::cout << "  Detected: ARM NEON\n";
    std::cout << "  Vector width: 128 bits\n";
    #if defined(__aarch64__) || defined(__ARM_FEATURE_NUMERIC_MAXMIN)
    std::cout << "  Optimized reduce operations: Available (ARM8.1+)\n";
    #else
    std::cout << "  Optimized reduce operations: Using fallback\n";
    #endif
#else
    std::cout << "  Detected: Generic scalar fallback\n";
#endif

    // Example 1: Dot product
    std::cout << "\n=== Example 1: Dot Product ===\n";
    const size_t N = 1024;
    std::vector<float> a(N), b(N);
    for (size_t i = 0; i < N; ++i)
    {
        a[i] = static_cast<float>(i);
        b[i] = 1.0f;
    }

    float result = dot_product<float>(a, b);
    std::cout << "Dot product result: " << result << "\n";

    // Benchmark
    double time = benchmark([&]() { dot_product<float>(a, b); });
    std::cout << "Average time: " << time << " ms\n";

    // Example 2: Vector normalization
    std::cout << "\n=== Example 2: Vector Normalization ===\n";
    const size_t vec_dim = 128;
    const size_t num_vecs = 100;
    std::vector<float> vectors(vec_dim * num_vecs);
    for (auto& v : vectors)
    {
        v = static_cast<float>(rand()) / RAND_MAX;
    }

    normalize_vectors<float>(vectors, vec_dim);
    std::cout << "Normalized " << num_vecs << " vectors of dimension " << vec_dim << "\n";

    // Verify first vector is normalized
    float norm_check = 0.0f;
    for (size_t i = 0; i < vec_dim; ++i)
    {
        norm_check += vectors[i] * vectors[i];
    }
    std::cout << "First vector norm (should be ~1.0): " << std::sqrt(norm_check) << "\n";

    // Example 3: Swizzle demonstration
    demonstrate_swizzle<>();

    // Example 4: Min/Max finding
    std::cout << "\n=== Example 4: Finding Min/Max ===\n";
    std::vector<float> data(1000);
    for (size_t i = 0; i < data.size(); ++i)
    {
        data[i] = std::sin(static_cast<float>(i) * 0.1f);
    }

    float min_val, max_val;
    find_min_max<float>(data, min_val, max_val);
    std::cout << "Min value: " << min_val << "\n";
    std::cout << "Max value: " << max_val << "\n";

    std::cout << "\n=== Performance Notes ===\n";
    std::cout << "All operations use architecture-optimal implementations:\n";
    std::cout << "  - AVX: 256-bit vectors, recursive reductions, fast permutes\n";
    std::cout << "  - ARM8.1+: 128-bit vectors, single-instruction reductions\n";
    std::cout << "  - Older ARM: 128-bit vectors, pairwise reductions\n";
    std::cout << "\nExpected performance:\n";
    std::cout << "  - Reduce operations: ~30-50% faster on ARM8.1+ vs older ARM\n";
    std::cout << "  - Swizzle operations: Similar performance with compile-time masks\n";
    std::cout << "  - Overall: Near-parity between AVX and optimized ARM NEON\n";

    return 0;
}
