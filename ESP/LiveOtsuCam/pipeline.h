#pragma once
#include <stdint.h>
#include <string.h>

namespace otsu {
enum { width = 160, height = 120, pixels = width * height, initial = 40 };

inline void prepare(uint8_t *gray) {
    for (int i = 0; i < pixels; ++i)
        if (gray[i] == 255) gray[i] = 254;
}

// The window ends at (x,y). Every position, including the border, enters the histogram.
inline void sobelHistogram(const uint8_t *gray, uint8_t *mag, uint32_t hist[256]) {
    memset(hist, 0, 256 * sizeof(*hist));
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int i = y * width + x;
            int value = 0;
            if (x >= 2 && y >= 2) {
                const uint8_t *a = gray + i - 2 * width - 2;
                const uint8_t *b = a + width;
                const uint8_t *c = b + width;
                int gx = a[2] + 2*b[2] + c[2] - a[0] - 2*b[0] - c[0];
                int gy = c[0] + 2*c[1] + c[2] - a[0] - 2*a[1] - a[2];
                value = ((gx < 0 ? -gx : gx) + (gy < 0 ? -gy : gy)) >> 1;
                if (value > 255) value = 255;
            }
            mag[i] = (uint8_t)value;
            ++hist[value];
        }
    }
}

inline uint8_t nextThreshold(const uint32_t hist[256], uint8_t previous) {
    uint32_t moment = 0;
    for (unsigned k = 1; k < 256; ++k) moment += k * hist[k];
    uint32_t w0 = 0, sum0 = 0;
    uint64_t bestScore = 0;
    uint8_t best = previous;
    for (unsigned k = 0; k < 255; ++k) {
        w0 += hist[k];
        sum0 += k * hist[k];
        uint32_t w1 = pixels - w0;
        if (!w0 || !w1) continue;
        uint32_t diff = (4 * (moment - sum0)) / w1 - (4 * sum0) / w0;
        // The Live_Project RTL drops the low eight bits of the class-weight product.
        uint64_t weights = (w0 * w1) >> 8;
        uint64_t score = weights * diff * diff;
        if (score > bestScore) {
            bestScore = score;
            best = (uint8_t)k;
        }
    }
    return best;
}

inline void classify(const uint8_t *mag, uint8_t *edges, uint8_t used) {
    for (int i = 0; i < pixels; ++i) edges[i] = mag[i] > used ? 255 : 0;
}
}  // namespace otsu
