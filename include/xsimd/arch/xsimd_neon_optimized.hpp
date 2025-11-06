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

#ifndef XSIMD_NEON_OPTIMIZED_HPP
#define XSIMD_NEON_OPTIMIZED_HPP

/**
 * @file xsimd_neon_optimized.hpp
 * @brief Optimized ARM NEON implementations for operations available in AVX
 *
 * This file provides optimized ARM NEON implementations that match the
 * functionality available in AVX, using advanced ARM instructions when available
 * (ARM8.1+) and efficient fallback implementations for older ARM versions.
 *
 * Key optimizations:
 * - Reduce operations using vaddvq when available (ARM8.1+)
 * - Improved swizzle operations using tbl instructions
 * - Template abstractions for cross-platform compatibility
 */

#include <arm_neon.h>
#include <type_traits>
#include "../types/xsimd_neon_register.hpp"

namespace xsimd
{
    namespace kernel
    {
        using namespace types;

        namespace detail
        {
            /**
             * @brief Template abstraction for horizontal reduction operations
             *
             * This provides a unified interface for reduce operations across
             * different architectures, enabling AVX-style O(log n) reductions
             * on ARM where possible.
             */
            template <class T>
            struct reduce_ops
            {
                // Generic implementation using pairwise addition
                template <class A>
                static inline T add(batch<T, A> const& arg) noexcept;

                template <class A>
                static inline T min(batch<T, A> const& arg) noexcept;

                template <class A>
                static inline T max(batch<T, A> const& arg) noexcept;
            };

#if defined(__ARM_FEATURE_NUMERIC_MAXMIN) || defined(__aarch64__)
            /**
             * @brief Optimized reduce_add using ARM8.1+ vector reduce instructions
             *
             * These instructions provide O(1) horizontal reduction similar to AVX,
             * significantly improving performance over the traditional pairwise approach.
             */

            // Specialization for float32 using vaddvq_f32
            template <>
            template <class A>
            inline float reduce_ops<float>::add(batch<float, A> const& arg) noexcept
            {
                return vaddvq_f32(arg);
            }

            // Specialization for uint8_t using vaddvq_u8
            template <>
            template <class A>
            inline uint8_t reduce_ops<uint8_t>::add(batch<uint8_t, A> const& arg) noexcept
            {
                return vaddvq_u8(arg);
            }

            // Specialization for int8_t using vaddvq_s8
            template <>
            template <class A>
            inline int8_t reduce_ops<int8_t>::add(batch<int8_t, A> const& arg) noexcept
            {
                return vaddvq_s8(arg);
            }

            // Specialization for uint16_t using vaddvq_u16
            template <>
            template <class A>
            inline uint16_t reduce_ops<uint16_t>::add(batch<uint16_t, A> const& arg) noexcept
            {
                return vaddvq_u16(arg);
            }

            // Specialization for int16_t using vaddvq_s16
            template <>
            template <class A>
            inline int16_t reduce_ops<int16_t>::add(batch<int16_t, A> const& arg) noexcept
            {
                return vaddvq_s16(arg);
            }

            // Specialization for uint32_t using vaddvq_u32
            template <>
            template <class A>
            inline uint32_t reduce_ops<uint32_t>::add(batch<uint32_t, A> const& arg) noexcept
            {
                return vaddvq_u32(arg);
            }

            // Specialization for int32_t using vaddvq_s32
            template <>
            template <class A>
            inline int32_t reduce_ops<int32_t>::add(batch<int32_t, A> const& arg) noexcept
            {
                return vaddvq_s32(arg);
            }

            // Min/Max operations using ARM8.1+ instructions
            template <>
            template <class A>
            inline float reduce_ops<float>::min(batch<float, A> const& arg) noexcept
            {
                return vminvq_f32(arg);
            }

            template <>
            template <class A>
            inline float reduce_ops<float>::max(batch<float, A> const& arg) noexcept
            {
                return vmaxvq_f32(arg);
            }

            template <>
            template <class A>
            inline uint8_t reduce_ops<uint8_t>::min(batch<uint8_t, A> const& arg) noexcept
            {
                return vminvq_u8(arg);
            }

            template <>
            template <class A>
            inline uint8_t reduce_ops<uint8_t>::max(batch<uint8_t, A> const& arg) noexcept
            {
                return vmaxvq_u8(arg);
            }

            template <>
            template <class A>
            inline int8_t reduce_ops<int8_t>::min(batch<int8_t, A> const& arg) noexcept
            {
                return vminvq_s8(arg);
            }

            template <>
            template <class A>
            inline int8_t reduce_ops<int8_t>::max(batch<int8_t, A> const& arg) noexcept
            {
                return vmaxvq_s8(arg);
            }

            template <>
            template <class A>
            inline uint16_t reduce_ops<uint16_t>::min(batch<uint16_t, A> const& arg) noexcept
            {
                return vminvq_u16(arg);
            }

            template <>
            template <class A>
            inline uint16_t reduce_ops<uint16_t>::max(batch<uint16_t, A> const& arg) noexcept
            {
                return vmaxvq_u16(arg);
            }

            template <>
            template <class A>
            inline int16_t reduce_ops<int16_t>::min(batch<int16_t, A> const& arg) noexcept
            {
                return vminvq_s16(arg);
            }

            template <>
            template <class A>
            inline int16_t reduce_ops<int16_t>::max(batch<int16_t, A> const& arg) noexcept
            {
                return vmaxvq_s16(arg);
            }

            template <>
            template <class A>
            inline uint32_t reduce_ops<uint32_t>::min(batch<uint32_t, A> const& arg) noexcept
            {
                return vminvq_u32(arg);
            }

            template <>
            template <class A>
            inline uint32_t reduce_ops<uint32_t>::max(batch<uint32_t, A> const& arg) noexcept
            {
                return vmaxvq_u32(arg);
            }

            template <>
            template <class A>
            inline int32_t reduce_ops<int32_t>::min(batch<int32_t, A> const& arg) noexcept
            {
                return vminvq_s32(arg);
            }

            template <>
            template <class A>
            inline int32_t reduce_ops<int32_t>::max(batch<int32_t, A> const& arg) noexcept
            {
                return vmaxvq_s32(arg);
            }

#endif // __ARM_FEATURE_NUMERIC_MAXMIN || __aarch64__

            /**
             * @brief Optimized swizzle operations using ARM tbl instructions
             *
             * These provide efficient element permutation within vectors,
             * matching the functionality of AVX's permute instructions.
             */

            // Helper to create swizzle masks at compile time
            template <uint32_t... Indices>
            struct swizzle_mask
            {
                static constexpr size_t size = sizeof...(Indices);
                static constexpr uint32_t indices[size] = { Indices... };
            };

            /**
             * @brief Template abstraction for swizzle operations
             *
             * Provides compile-time optimization for common swizzle patterns
             * (identity, broadcast, reverse, etc.) matching AVX behavior.
             */
            template <uint32_t V0, uint32_t V1, uint32_t V2, uint32_t V3>
            struct swizzle_traits
            {
                static constexpr bool is_identity = (V0 == 0) && (V1 == 1) && (V2 == 2) && (V3 == 3);
                static constexpr bool is_broadcast = (V0 == V1) && (V1 == V2) && (V2 == V3);
                static constexpr bool is_reverse = (V0 == 3) && (V1 == 2) && (V2 == 1) && (V3 == 0);
                static constexpr bool is_dup_lo = (V0 < 2) && (V1 < 2) && (V2 == V0) && (V3 == V1);
                static constexpr bool is_dup_hi = (V0 >= 2) && (V1 >= 2) && (V2 == V0) && (V3 == V1);
                static constexpr bool all_lo = (V0 < 2) && (V1 < 2) && (V2 < 2) && (V3 < 2);
                static constexpr bool all_hi = (V0 >= 2) && (V1 >= 2) && (V2 >= 2) && (V3 >= 2);
            };

#if defined(__ARM_FEATURE_QRDMX) || defined(__aarch64__)
            /**
             * @brief Optimized swizzle using ARM8 extended table lookup
             *
             * Uses qTBL instructions for efficient element permutation
             * across the entire 128-bit register.
             */
            template <uint32_t V0, uint32_t V1, uint32_t V2, uint32_t V3>
            inline uint32x4_t swizzle_optimized(uint32x4_t self) noexcept
            {
                using traits = swizzle_traits<V0, V1, V2, V3>;

                if constexpr (traits::is_identity)
                {
                    return self;
                }
                else if constexpr (traits::is_broadcast)
                {
                    return vdupq_n_u32(vgetq_lane_u32(self, V0));
                }
                else if constexpr (traits::is_reverse)
                {
                    // Use vrev64 and swap halves
                    uint32x4_t rev = vrev64q_u32(self);
                    return vextq_u32(rev, rev, 2);
                }
                else
                {
                    // Use qTBL for general permutation
                    const uint8x16_t tbl = vreinterpretq_u8_u32(self);
                    constexpr uint8_t idx[16] = {
                        static_cast<uint8_t>(V0 * 4 + 0), static_cast<uint8_t>(V0 * 4 + 1),
                        static_cast<uint8_t>(V0 * 4 + 2), static_cast<uint8_t>(V0 * 4 + 3),
                        static_cast<uint8_t>(V1 * 4 + 0), static_cast<uint8_t>(V1 * 4 + 1),
                        static_cast<uint8_t>(V1 * 4 + 2), static_cast<uint8_t>(V1 * 4 + 3),
                        static_cast<uint8_t>(V2 * 4 + 0), static_cast<uint8_t>(V2 * 4 + 1),
                        static_cast<uint8_t>(V2 * 4 + 2), static_cast<uint8_t>(V2 * 4 + 3),
                        static_cast<uint8_t>(V3 * 4 + 0), static_cast<uint8_t>(V3 * 4 + 1),
                        static_cast<uint8_t>(V3 * 4 + 2), static_cast<uint8_t>(V3 * 4 + 3)
                    };
                    const uint8x16_t mask = vld1q_u8(idx);
                    return vreinterpretq_u32_u8(vqtbl1q_u8(tbl, mask));
                }
            }
#endif // __ARM_FEATURE_QRDMX || __aarch64__

            /**
             * @brief Template abstraction for load/store operations
             *
             * Provides unified interface for aligned and unaligned memory
             * operations, matching AVX's load_aligned/load_unaligned distinction.
             */
            template <class T>
            struct mem_ops
            {
                // Aligned load (requires 16-byte alignment for NEON)
                template <class A>
                static inline batch<T, A> load_aligned(T const* mem) noexcept
                {
                    using register_type = typename batch<T, A>::register_type;
                    return *reinterpret_cast<register_type const*>(
                        __builtin_assume_aligned(mem, 16));
                }

                // Unaligned load (ARM handles unaligned access efficiently)
                template <class A>
                static inline batch<T, A> load_unaligned(T const* mem) noexcept
                {
                    using register_type = typename batch<T, A>::register_type;
                    return *reinterpret_cast<register_type const*>(mem);
                }

                // Aligned store (requires 16-byte alignment for NEON)
                template <class A>
                static inline void store_aligned(T* mem, batch<T, A> const& val) noexcept
                {
                    using register_type = typename batch<T, A>::register_type;
                    *reinterpret_cast<register_type*>(
                        __builtin_assume_aligned(mem, 16)) = val;
                }

                // Unaligned store
                template <class A>
                static inline void store_unaligned(T* mem, batch<T, A> const& val) noexcept
                {
                    using register_type = typename batch<T, A>::register_type;
                    *reinterpret_cast<register_type*>(mem) = val;
                }
            };

            /**
             * @brief Template abstraction for arithmetic operations
             *
             * Provides unified interface for basic arithmetic operations
             * that work consistently across AVX and ARM architectures.
             */
            template <class T, class Op>
            struct binary_op_dispatcher
            {
                template <class A>
                static inline batch<T, A> apply(batch<T, A> const& lhs,
                                               batch<T, A> const& rhs) noexcept
                {
                    return Op::template apply<A>(lhs, rhs);
                }
            };

        } // namespace detail

#ifdef XSIMD_ENABLE_NEON_OPTIMIZATIONS
        /**
         * @brief Optimized reduce_add for ARM using new instructions when available
         *
         * This replaces the traditional pairwise reduction with ARM8.1+ instructions
         * that provide single-instruction horizontal reduction, matching AVX performance.
         */

        // Optimized reduce_add for float using vaddvq_f32 (ARM8.1+)
        template <class A>
        XSIMD_INLINE float reduce_add(batch<float, A> const& self, requires_arch<neon>) noexcept
        {
#if defined(__ARM_FEATURE_NUMERIC_MAXMIN) || defined(__aarch64__)
            return detail::reduce_ops<float>::add(self);
#else
            // Fallback to existing implementation
            float32x2_t tmp = vpadd_f32(vget_low_f32(self), vget_high_f32(self));
            tmp = vpadd_f32(tmp, tmp);
            return vget_lane_f32(tmp, 0);
#endif
        }

        // Optimized reduce_add for uint32_t
        template <class A, class T, detail::enable_sized_unsigned_t<T, 4> = 0>
        XSIMD_INLINE typename batch<T, A>::value_type reduce_add(batch<T, A> const& arg,
                                                                  requires_arch<neon>) noexcept
        {
#if defined(__ARM_FEATURE_NUMERIC_MAXMIN) || defined(__aarch64__)
            return detail::reduce_ops<T>::add(arg);
#else
            // Fallback to existing implementation
            uint32x2_t tmp = vpadd_u32(vget_low_u32(arg), vget_high_u32(arg));
            tmp = vpadd_u32(tmp, tmp);
            return vget_lane_u32(tmp, 0);
#endif
        }

        // Optimized reduce_add for int32_t
        template <class A, class T, detail::enable_sized_signed_t<T, 4> = 0>
        XSIMD_INLINE typename batch<T, A>::value_type reduce_add(batch<T, A> const& arg,
                                                                  requires_arch<neon>) noexcept
        {
#if defined(__ARM_FEATURE_NUMERIC_MAXMIN) || defined(__aarch64__)
            return detail::reduce_ops<T>::add(arg);
#else
            // Fallback to existing implementation
            int32x2_t tmp = vpadd_s32(vget_low_s32(arg), vget_high_s32(arg));
            tmp = vpadd_s32(tmp, tmp);
            return vget_lane_s32(tmp, 0);
#endif
        }

        /**
         * @brief Optimized reduce_min/max for ARM using vminvq/vmaxvq
         *
         * Provides single-instruction horizontal min/max operations
         * matching AVX functionality.
         */

        template <class A>
        XSIMD_INLINE float reduce_min(batch<float, A> const& self, requires_arch<neon>) noexcept
        {
#if defined(__ARM_FEATURE_NUMERIC_MAXMIN) || defined(__aarch64__)
            return detail::reduce_ops<float>::min(self);
#else
            // Fallback implementation
            float32x2_t tmp = vpmin_f32(vget_low_f32(self), vget_high_f32(self));
            tmp = vpmin_f32(tmp, tmp);
            return vget_lane_f32(tmp, 0);
#endif
        }

        template <class A>
        XSIMD_INLINE float reduce_max(batch<float, A> const& self, requires_arch<neon>) noexcept
        {
#if defined(__ARM_FEATURE_NUMERIC_MAXMIN) || defined(__aarch64__)
            return detail::reduce_ops<float>::max(self);
#else
            // Fallback implementation
            float32x2_t tmp = vpmax_f32(vget_low_f32(self), vget_high_f32(self));
            tmp = vpmax_f32(tmp, tmp);
            return vget_lane_f32(tmp, 0);
#endif
        }

        /**
         * @brief Optimized swizzle using compile-time optimization and qTBL
         *
         * Matches AVX's constant-mask swizzle performance by using compile-time
         * specialization and ARM8's extended table lookup instructions.
         */

        template <class A, uint32_t V0, uint32_t V1, uint32_t V2, uint32_t V3>
        XSIMD_INLINE batch<uint32_t, A> swizzle(batch<uint32_t, A> const& self,
                                                batch_constant<uint32_t, A, V0, V1, V2, V3> mask,
                                                requires_arch<neon>) noexcept
        {
#if defined(__ARM_FEATURE_QRDMX) || defined(__aarch64__)
            return detail::swizzle_optimized<V0, V1, V2, V3>(self);
#else
            // Fallback to existing implementation
            return swizzle(self, mask, neon{});
#endif
        }

#endif // XSIMD_ENABLE_NEON_OPTIMIZATIONS

    } // namespace kernel
} // namespace xsimd

#endif // XSIMD_NEON_OPTIMIZED_HPP
