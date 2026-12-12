// What the shaders need of floating point that a device may not give them: shared by the
// shaders that write a weight, through #include, so there is one copy of each.
//
// A weight is the Python decoder's to the bit only if every operation in it rounds as x86's
// does. Sums, differences and products in single precision do, on every conforming device, as
// long as nothing is contracted into a fused multiply-add (`precise`). Division and the
// conversion to float16 do not, so both are made here out of what does. Measured on the AMD
// Radeon 8060S under RADV and on llvmpipe, in tests/test_shader.py:
//
//   division          RADV's own is one float32 ULP out in two cases out of five; llvmpipe's is exact
//   fused multiply-add  RADV's is not fused, so nothing can be built on one
//   float32 to float16  RADV's packHalf2x16 truncates: every value it rounds is rounded down
//   float16 to float32  both are exact, subnormals included; done by hand here all the same

// ---------------------------------------------------------------------------
// Exact products, and a quotient out of them
// ---------------------------------------------------------------------------

// The product of a and b as two floats, exactly: Dekker's, by Veltkamp's split. Every sum and
// product here is single precision and rounded once.
void two_product(precise float a, precise float b, out precise float high, out precise float low) {
    precise float p = a * b;
    const precise float SPLITTER = 4097.0;  // 2^12 + 1: the 24 bits of a mantissa into 12 and 12
    precise float t = SPLITTER * a;
    precise float a_high = t - (t - a);
    precise float a_low = a - a_high;
    t = SPLITTER * b;
    precise float b_high = t - (t - b);
    precise float b_low = b - b_high;
    low = ((a_high * b_high - p) + a_high * b_low + a_low * b_high) + a_low * b_low;
    high = p;
}

// a - q * b, exactly, for q near a / b.
precise float residual_of(precise float q, precise float b, precise float a) {
    precise float p;
    precise float p_low;
    two_product(q, b, p, p_low);
    return (a - p) - p_low;
}

// a / b, rounded to nearest even as IEEE division rounds it, on any device. a and b are finite,
// of a size that overflows nothing here, and b is normal: a knot gap, a secant, a slope.
//
// The quotient starts as a times the device's reciprocal of b, corrected by the second float of
// that reciprocal (the residual of the first, over b). What settles it is the exact residual
// a - q * b against b times half the width of q's rounding interval, which is exact too, a
// power of two times b: as long as the residual is not smaller, q steps one float towards the
// quotient, and on the edge of the interval the even of the two floats takes a tie.
precise float exact_div(precise float a, precise float b) {
    precise float r = 1.0 / b;
    precise float p;
    precise float p_low;
    two_product(r, b, p, p_low);
    precise float r_low = ((1.0 - p) - p_low) / b;
    two_product(a, r, p, p_low);
    precise float q = p + a * r_low;
    for (int i = 0; i < 3; i++) {
        precise float residual = residual_of(q, b, a);
        if (residual == 0.0) break;
        // the quotient is above q when the residual and b have one sign
        bool above = (residual > 0.0) == (b > 0.0);
        uint qb = floatBitsToUint(q);
        bool power_of_two = (qb & 0x007FFFFFu) == 0u;
        // half the distance between q and the next float away from zero
        precise float gap_half = uintBitsToFloat((qb & 0x7F800000u) - 0x0C000000u);
        // q a power of two: the floats towards zero are half as far
        bool outward = (q > 0.0) == above;
        precise float distance = power_of_two && !outward ? gap_half : 2.0 * gap_half;
        precise float reach = abs(b) * distance * 0.5;
        if (abs(residual) < reach) break;
        if (abs(residual) == reach && (qb & 1u) == 0u) break;
        q = above ? q + distance : q - distance;
    }
    return q;
}

// ---------------------------------------------------------------------------
// float16, as bits
// ---------------------------------------------------------------------------

// float32 to float16, as its bits, rounded to nearest even: as NumPy and PyTorch convert.
uint f32_to_f16_bits(float value) {
    uint x = floatBitsToUint(value);
    uint sign = (x >> 16) & 0x8000u;
    uint exponent = (x >> 23) & 0xFFu;
    uint mantissa = x & 0x7FFFFFu;
    if (exponent == 0xFFu) return sign | (mantissa == 0u ? 0x7C00u : 0x7E00u);  // infinity, or a NaN made quiet
    int e = int(exponent) - 112;  // the exponent float16 would give it, biased
    if (e >= 31) return sign | 0x7C00u;  // too large for float16: infinity
    if (e <= 0) {
        // a float16 subnormal: the implicit bit joins the mantissa, and 14 - e places go
        if (e < -10) return sign;  // less than half the least of them
        uint all = mantissa | 0x800000u;
        uint shift = uint(14 - e);
        uint kept = all >> shift;
        uint lost = all & ((1u << shift) - 1u);
        uint halfway = 1u << (shift - 1u);
        if (lost > halfway || (lost == halfway && (kept & 1u) != 0u)) kept += 1u;
        return sign | kept;
    }
    uint kept = (uint(e) << 10) | (mantissa >> 13);
    uint lost = mantissa & 0x1FFFu;
    if (lost > 0x1000u || (lost == 0x1000u && ((mantissa >> 13) & 1u) != 0u)) kept += 1u;
    return sign | kept;
}

// float16 bits to float32, exactly, subnormals included.
float f16_bits_to_f32(uint h) {
    uint sign = (h & 0x8000u) << 16;
    uint exponent = (h >> 10) & 0x1Fu;
    uint mantissa = h & 0x3FFu;
    if (exponent == 0u) {
        if (mantissa == 0u) return uintBitsToFloat(sign);
        // the value is mantissa * 2^-24, which is (mantissa << 3) * 2^-27; the significand is
        // shifted up until its leading bit is the implicit one, 23 places above its last
        int e = -27;
        uint m = mantissa << 3;
        while ((m & 0x800000u) == 0u) {
            m <<= 1;
            e -= 1;
        }
        return uintBitsToFloat(sign | (uint(e + 23 + 127) << 23) | (m & 0x7FFFFFu));
    }
    if (exponent == 31u) return uintBitsToFloat(sign | 0x7F800000u | (mantissa << 13));
    return uintBitsToFloat(sign | ((exponent + 112u) << 23) | (mantissa << 13));
}

// The float16 at `which` (0 or 1) of a word the archive holds two to.
float half_of(uint word, uint which) {
    return f16_bits_to_f32(word >> (16u * which));
}
