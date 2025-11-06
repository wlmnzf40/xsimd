/***************************************************************************
 * Copyright (c) Johan Mabille, Sylvain Corlay, Wolf Vollprecht and         *
 * Martin Renou                                                             *
 * Copyright (c) QuantStack                                                 *
 * Copyright (c) Serge Guelton                                              *
 *                                                                          *
 * Distributed under the terms of the BSD 3-Clause License.                 *
 *                                                                          *
 * The full license is in the file LICENSE, distributed with this software. *
 ****************************************************************************/

#ifndef XSIMD_ARCH_ABSTRACTION_HPP
#define XSIMD_ARCH_ABSTRACTION_HPP

/**
 * @file xsimd_arch_abstraction.hpp
 * @brief Cross-platform architecture abstraction layer
 *
 * This file provides a unified template-based abstraction for SIMD operations
 * that works across different architectures (AVX, ARM NEON, etc.).
 *
 * The abstraction layer enables:
 * 1. Writing architecture-agnostic SIMD code
 * 2. Compile-time selection of optimal implementations
 * 3. Unified interface matching AVX semantics across all platforms
 * 4. Performance parity between different architectures
 *
 * Usage example:
 * @code
 *   template <class Arch>
 *   auto compute(batch<float, Arch> const& x) {
 *       using ops = arch_operations<float, Arch>;
 *       auto sum = ops::reduce_add(x);
 *       auto shuffled = ops::swizzle(x, 3, 2, 1, 0);
 *       return sum + shuffled;
 *   }
 * @endcode
 */

#include <type_traits>
#include <cstdint>
#include "../types/xsimd_batch.hpp"
#include "../config/xsimd_arch.hpp"

namespace xsimd
{
    namespace detail
    {
        /**
         * @brief Architecture trait detection
         *
         * Provides compile-time information about architecture capabilities,
         * allowing for optimal code generation and fallback selection.
         */
        template <class Arch>
        struct arch_traits
        {
            // Default capabilities (conservative assumptions)
            static constexpr bool has_fast_horizontal_ops = false;
            static constexpr bool has_fast_permute = false;
            static constexpr bool has_gather_scatter = false;
            static constexpr bool has_fma = false;
            static constexpr size_t vector_width_bytes = 16;
            static constexpr size_t preferred_alignment = 16;
        };

        // AVX-specific traits
        template <>
        struct arch_traits<avx>
        {
            static constexpr bool has_fast_horizontal_ops = true;  // Via SSE recursion
            static constexpr bool has_fast_permute = true;
            static constexpr bool has_gather_scatter = false;  // Only in AVX2
            static constexpr bool has_fma = false;  // Only with FMA3/FMA4
            static constexpr size_t vector_width_bytes = 32;
            static constexpr size_t preferred_alignment = 32;
        };

        // AVX2-specific traits
        template <>
        struct arch_traits<avx2>
        {
            static constexpr bool has_fast_horizontal_ops = true;
            static constexpr bool has_fast_permute = true;
            static constexpr bool has_gather_scatter = true;
            static constexpr bool has_fma = false;  // Depends on CPU
            static constexpr size_t vector_width_bytes = 32;
            static constexpr size_t preferred_alignment = 32;
        };

        // ARM NEON traits
        template <>
        struct arch_traits<neon>
        {
#if defined(__ARM_FEATURE_NUMERIC_MAXMIN) || defined(__aarch64__)
            static constexpr bool has_fast_horizontal_ops = true;  // ARM8.1+
#else
            static constexpr bool has_fast_horizontal_ops = false;
#endif
            static constexpr bool has_fast_permute = false;  // Limited compared to AVX
            static constexpr bool has_gather_scatter = false;
            static constexpr bool has_fma = true;  // Most ARM chips have FMA
            static constexpr size_t vector_width_bytes = 16;
            static constexpr size_t preferred_alignment = 16;
        };

        // ARM NEON64 traits
        template <>
        struct arch_traits<neon64>
        {
            static constexpr bool has_fast_horizontal_ops = true;  // ARM8+
            static constexpr bool has_fast_permute = false;
            static constexpr bool has_gather_scatter = false;
            static constexpr bool has_fma = true;
            static constexpr size_t vector_width_bytes = 16;
            static constexpr size_t preferred_alignment = 16;
        };

        /**
         * @brief Architecture capability tags for compile-time dispatch
         *
         * These tags enable compile-time selection of optimal implementations
         * based on architecture capabilities.
         */
        struct fast_horizontal_tag {};
        struct slow_horizontal_tag {};

        struct fast_permute_tag {};
        struct slow_permute_tag {};

        template <class Arch>
        using horizontal_tag = typename std::conditional<
            arch_traits<Arch>::has_fast_horizontal_ops,
            fast_horizontal_tag,
            slow_horizontal_tag
        >::type;

        template <class Arch>
        using permute_tag = typename std::conditional<
            arch_traits<Arch>::has_fast_permute,
            fast_permute_tag,
            slow_permute_tag
        >::type;

    } // namespace detail

    /**
     * @brief Unified architecture operations interface
     *
     * This template class provides a unified interface for SIMD operations
     * across different architectures. All operations use AVX-style semantics
     * for consistency, with architecture-specific optimizations underneath.
     *
     * @tparam T Element type (float, int32_t, etc.)
     * @tparam Arch Architecture type (avx, neon, etc.)
     */
    template <class T, class Arch>
    struct arch_operations
    {
        using batch_type = batch<T, Arch>;
        using value_type = T;
        using arch_type = Arch;

        static constexpr size_t size = batch_type::size;

        /**
         * @name Horizontal Operations
         * @brief Reduction operations across all elements in a vector
         *
         * These operations provide AVX-style horizontal reductions,
         * using optimal implementations for each architecture:
         * - AVX: Recursive decomposition to SSE
         * - ARM8.1+: Single-instruction reductions (vaddvq, etc.)
         * - Older ARM: Pairwise reduction fallback
         */
        ///@{

        /// Horizontal addition: returns sum of all elements
        static inline value_type reduce_add(batch_type const& x) noexcept
        {
            return reduce_add_impl(x, detail::horizontal_tag<Arch>{});
        }

        /// Horizontal minimum: returns minimum of all elements
        static inline value_type reduce_min(batch_type const& x) noexcept
        {
            return reduce_min_impl(x, detail::horizontal_tag<Arch>{});
        }

        /// Horizontal maximum: returns maximum of all elements
        static inline value_type reduce_max(batch_type const& x) noexcept
        {
            return reduce_max_impl(x, detail::horizontal_tag<Arch>{});
        }

        ///@}

        /**
         * @name Permutation Operations
         * @brief Element reordering within vectors
         *
         * These operations provide AVX-style element permutation,
         * with compile-time optimization when possible.
         */
        ///@{

        /// Swizzle with compile-time constant mask (most efficient)
        template <uint32_t... Indices>
        static inline batch_type swizzle(batch_type const& x,
                                        batch_constant<uint32_t, Arch, Indices...> mask) noexcept
        {
            return swizzle_impl(x, mask, detail::permute_tag<Arch>{});
        }

        /// Swizzle with runtime mask (less efficient)
        static inline batch_type swizzle(batch_type const& x,
                                        batch<uint32_t, Arch> const& mask) noexcept
        {
            return swizzle_runtime_impl(x, mask, detail::permute_tag<Arch>{});
        }

        /// Reverse element order
        static inline batch_type reverse(batch_type const& x) noexcept
        {
            return reverse_impl(x, detail::permute_tag<Arch>{});
        }

        ///@}

        /**
         * @name Memory Operations
         * @brief Aligned and unaligned loads/stores
         *
         * Provides AVX-style distinction between aligned and unaligned
         * memory operations, with appropriate optimizations per architecture.
         */
        ///@{

        /// Load from aligned memory (alignment = arch-specific requirement)
        static inline batch_type load_aligned(T const* ptr) noexcept
        {
            return kernel::load_aligned(ptr, kernel::convert<T>{}, Arch{});
        }

        /// Load from potentially unaligned memory
        static inline batch_type load_unaligned(T const* ptr) noexcept
        {
            return kernel::load_unaligned(ptr, kernel::convert<T>{}, Arch{});
        }

        /// Store to aligned memory
        static inline void store_aligned(T* ptr, batch_type const& x) noexcept
        {
            kernel::store_aligned(ptr, x, Arch{});
        }

        /// Store to potentially unaligned memory
        static inline void store_unaligned(T* ptr, batch_type const& x) noexcept
        {
            kernel::store_unaligned(ptr, x, Arch{});
        }

        ///@}

    private:
        // Implementation details with tag dispatch for optimization

        // Fast horizontal operations (AVX, ARM8.1+)
        static inline value_type reduce_add_impl(batch_type const& x,
                                                detail::fast_horizontal_tag) noexcept
        {
            return kernel::reduce_add(x, Arch{});
        }

        // Slow horizontal operations (older ARM)
        static inline value_type reduce_add_impl(batch_type const& x,
                                                detail::slow_horizontal_tag) noexcept
        {
            // Fallback: extract and accumulate
            value_type result = 0;
            for (size_t i = 0; i < size; ++i)
            {
                result += x.get(i);
            }
            return result;
        }

        static inline value_type reduce_min_impl(batch_type const& x,
                                                detail::fast_horizontal_tag) noexcept
        {
            return kernel::reduce_min(x, Arch{});
        }

        static inline value_type reduce_min_impl(batch_type const& x,
                                                detail::slow_horizontal_tag) noexcept
        {
            value_type result = x.get(0);
            for (size_t i = 1; i < size; ++i)
            {
                result = (std::min)(result, x.get(i));
            }
            return result;
        }

        static inline value_type reduce_max_impl(batch_type const& x,
                                                detail::fast_horizontal_tag) noexcept
        {
            return kernel::reduce_max(x, Arch{});
        }

        static inline value_type reduce_max_impl(batch_type const& x,
                                                detail::slow_horizontal_tag) noexcept
        {
            value_type result = x.get(0);
            for (size_t i = 1; i < size; ++i)
            {
                result = (std::max)(result, x.get(i));
            }
            return result;
        }

        // Fast permute (AVX, ARM8+)
        template <uint32_t... Indices>
        static inline batch_type swizzle_impl(batch_type const& x,
                                             batch_constant<uint32_t, Arch, Indices...> mask,
                                             detail::fast_permute_tag) noexcept
        {
            return kernel::swizzle(x, mask, Arch{});
        }

        // Slow permute (older architectures)
        template <uint32_t... Indices>
        static inline batch_type swizzle_impl(batch_type const& x,
                                             batch_constant<uint32_t, Arch, Indices...> mask,
                                             detail::slow_permute_tag) noexcept
        {
            // Fallback: extract and reconstruct
            constexpr uint32_t indices[] = { Indices... };
            alignas(detail::arch_traits<Arch>::preferred_alignment) T tmp[size];
            for (size_t i = 0; i < size; ++i)
            {
                tmp[i] = x.get(indices[i]);
            }
            return load_aligned(tmp);
        }

        static inline batch_type swizzle_runtime_impl(batch_type const& x,
                                                     batch<uint32_t, Arch> const& mask,
                                                     detail::fast_permute_tag) noexcept
        {
            return kernel::swizzle(x, mask, Arch{});
        }

        static inline batch_type swizzle_runtime_impl(batch_type const& x,
                                                     batch<uint32_t, Arch> const& mask,
                                                     detail::slow_permute_tag) noexcept
        {
            // Fallback: extract using mask
            alignas(detail::arch_traits<Arch>::preferred_alignment) T tmp[size];
            for (size_t i = 0; i < size; ++i)
            {
                tmp[i] = x.get(mask.get(i));
            }
            return load_aligned(tmp);
        }

        static inline batch_type reverse_impl(batch_type const& x,
                                             detail::fast_permute_tag) noexcept
        {
            // Use architecture-specific reverse if available
            return kernel::reverse(x, Arch{});
        }

        static inline batch_type reverse_impl(batch_type const& x,
                                             detail::slow_permute_tag) noexcept
        {
            // Generic reverse
            alignas(detail::arch_traits<Arch>::preferred_alignment) T tmp[size];
            for (size_t i = 0; i < size; ++i)
            {
                tmp[i] = x.get(size - 1 - i);
            }
            return load_aligned(tmp);
        }
    };

    /**
     * @brief Helper function to create architecture operations
     *
     * @code
     *   auto ops = make_arch_ops<float>(avx{});
     *   auto sum = ops.reduce_add(my_vector);
     * @endcode
     */
    template <class T, class Arch>
    inline arch_operations<T, Arch> make_arch_ops(Arch const&) noexcept
    {
        return arch_operations<T, Arch>{};
    }

    /**
     * @brief Convenience wrapper for common operations
     *
     * This provides a more concise syntax for common operations:
     * @code
     *   auto sum = horizontal_add(my_vector);  // Instead of arch_operations<...>::reduce_add
     * @endcode
     */
    template <class T, class Arch>
    inline T horizontal_add(batch<T, Arch> const& x) noexcept
    {
        return arch_operations<T, Arch>::reduce_add(x);
    }

    template <class T, class Arch>
    inline T horizontal_min(batch<T, Arch> const& x) noexcept
    {
        return arch_operations<T, Arch>::reduce_min(x);
    }

    template <class T, class Arch>
    inline T horizontal_max(batch<T, Arch> const& x) noexcept
    {
        return arch_operations<T, Arch>::reduce_max(x);
    }

    template <class T, class Arch, uint32_t... Indices>
    inline batch<T, Arch> permute(batch<T, Arch> const& x,
                                  batch_constant<uint32_t, Arch, Indices...> mask) noexcept
    {
        return arch_operations<T, Arch>::swizzle(x, mask);
    }

    template <class T, class Arch>
    inline batch<T, Arch> reverse_vector(batch<T, Arch> const& x) noexcept
    {
        return arch_operations<T, Arch>::reverse(x);
    }

} // namespace xsimd

#endif // XSIMD_ARCH_ABSTRACTION_HPP
