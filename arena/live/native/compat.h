// GCC spellings this engine uses, for MSVC.
#pragma once
#include <intrin.h>
#include <immintrin.h>
#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>
#include <__msvc_int128.hpp>
#define __extension__
#define __int128 std::_Signed128
#define __attribute__(x)
#define __restrict__ __restrict
static __forceinline int __builtin_popcount(unsigned v) { return (int)__popcnt(v); }
static __forceinline int __builtin_popcountll(unsigned long long v) { return (int)__popcnt64(v); }
static __forceinline int __builtin_ctz(unsigned v) { unsigned long i; _BitScanForward(&i, v); return (int)i; }
static __forceinline int __builtin_ctzll(unsigned long long v) { unsigned long i; _BitScanForward64(&i, v); return (int)i; }
static __forceinline int __builtin_clz(unsigned v) { unsigned long i; _BitScanReverse(&i, v); return 31 - (int)i; }
static __forceinline int __builtin_clzll(unsigned long long v) { unsigned long i; _BitScanReverse64(&i, v); return 63 - (int)i; }
#define __builtin_ia32_pause _mm_pause
#define __builtin_cpu_supports(x) 1
#define __builtin_expect(x, y) (x)
#define __builtin_unreachable() __assume(0)
