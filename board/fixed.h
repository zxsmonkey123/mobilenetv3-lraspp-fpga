#ifndef MOBILENET_FIXED_H
#define MOBILENET_FIXED_H
#include <stdint.h>

static inline int32_t round_shift_even(int64_t value, unsigned shift) {
    const uint64_t magnitude = value < 0 ? (uint64_t)(-value) : (uint64_t)value;
    if (!shift) return (int32_t)value;
    const uint64_t half = (uint64_t)1 << (shift - 1);
    const uint64_t quotient = magnitude >> shift;
    const uint64_t rem = magnitude & ((half << 1) - 1);
    const int32_t rounded = (int32_t)(quotient + (rem > half || (rem == half && (quotient & 1))));
    return value < 0 ? -rounded : rounded;
}

static inline uint8_t requant_u8(int32_t value, int32_t multiplier,
                                 unsigned shift, unsigned zp, unsigned minimum) {
    int32_t q = round_shift_even((int64_t)value * multiplier, shift) + (int32_t)zp;
    if (q < (int32_t)minimum) q = minimum;
    if (q > 255) q = 255;
    return (uint8_t)q;
}
#endif
