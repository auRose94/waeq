// The pages of a page-coded tensor as a matrix kernel reads them. A shader that reads them
// defines PAGES and includes this after its own bindings and push constants: linear.comp and
// embed.comp, in the residency `pages` of waeq.shader.
//
// A weight is its page's level at its coordinate. The coordinates are `bits` bits each in one
// stream through the tensor's weights in order, bound where the float16 of a matrix would be
// (binding 2, the first weight's at the byte `idx_at`). The levels are float16 two to a word,
// `1 << bits` a page, made once at load by the page decoders in their mode `levels_only`
// (binding 6, the first page's at the byte `levels_at`). A page is `1 << page_shift` weights, a
// power of two, so the page of a weight is the top bits of its place in the tensor.
//
// A lane takes eight coordinates at a time as two words of the stream, and a pair of weights is
// two halves of a level word, in the page of the pair's first weight: no matrix is odd wide (the
// runtime refuses one), so a pair begins at an even weight, and a page holds an even number of
// weights, so the two are of one page. The word a pair
// makes is the word a float16 matrix holds, so what multiplies it is what multiplied it before,
// to the bit.

// The stream of a tensor's coordinates, `bits` bits a weight, the first weight's at the byte `idx_at`.
layout(std430, binding = 2) readonly buffer Coordinates { uint words[]; } coords;
// A page's levels, float16 two to a word, `1 << bits` a page, the first page's at the byte `levels_at`.
layout(std430, binding = 6) readonly buffer Levels { uint words[]; } levels;

uint p_bits;    // bits a coordinate
uint p_mask;    // the low bits a coordinate holds
uint p_shift;   // log2 of the weights a page holds
uint p_base;    // the word the first coordinate lies in
uint p_last;    // the word the last coordinate lies in: no word past it is read
uint p_levels;  // the word the first page's levels begin at

// Which pages are read: their width, their size as a power of two, the bytes their coordinates and
// their levels begin at (each on a word, in what is bound), and the weights the tensor holds.
void set_pages(uint bits, uint page_shift, uint idx_at, uint levels_at, uint numel) {
    p_bits = bits;
    p_mask = (1u << bits) - 1u;
    p_shift = page_shift;
    p_base = idx_at >> 2u;
    p_levels = levels_at >> 2u;
    // the word the last coordinate lies in, found without the product of the two overflowing
    uint tail = (numel & 31u) * p_bits;
    uint words = (numel >> 5u) * p_bits + (tail >> 5u);
    p_last = p_base + words - uint((tail & 31u) == 0u);
}

// The eight coordinates from the `f`-th weight's, as two words of the stream from the word the
// first lies in: the bits past the eighth are whatever follows them and are never taken. The
// words after the first are read as the last's where they hold none of the eight, because what a
// read past the end of a buffer returns is each device's own to answer. The last word is read
// whole, so the buffer holds it whole: a word cut by the end of its buffer comes back as nothing
// on some devices (llvmpipe), and a page codec pads its stream to a byte and no further.
uvec2 stream(uint f) {
    uint word = p_base + (f >> 5u) * p_bits + (((f & 31u) * p_bits) >> 5u);
    uint shift = ((f & 31u) * p_bits) & 31u;
    uint first = coords.words[word];
    uint second = coords.words[min(word + 1u, p_last)];
    uint third = coords.words[min(word + 2u, p_last)];
    // A window that begins on a word is the two words as they are; inside one, the top bits of a
    // word are followed by the bottom of the next. The shift by a whole word is kept out of the
    // arm that is not taken, since GLSL leaves a shift by thirty-two undefined; each word is
    // masked to the arm it belongs to.
    uint over = (32u - shift) & 31u;
    uint whole = uint(shift == 0u);  // 1 where the window begins on a word
    uint within = whole - 1u;        // all ones where it begins inside one
    uint moved = (second >> shift) | (third << over);
    return uvec2((first >> shift) | ((second << over) & within), (second & (0u - whole)) | (moved & within));
}

// The next of eight coordinates, from the front of two words, which are moved on by it.
uint take(inout uvec2 held) {
    uint c = held.x & p_mask;
    held = uvec2((held.x >> p_bits) | (held.y << (32u - p_bits)), held.y >> p_bits);
    return c;
}

// A page's level `c`, as a half in the low sixteen bits of a word.
uint level_half(uint page, uint c) {
    return (levels.words[p_levels + (page << (p_bits - 1u)) + (c >> 1u)] >> (16u * (c & 1u))) & 0xFFFFu;
}

// The word of a pair of weights, the halves of their levels. `page` is the one the first lies in.
uint pair_word(uint page, uint c0, uint c1) {
    return level_half(page, c0) | (level_half(page, c1) << 16u);
}
