#include "../q36_gpu.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>

int main(void) {
    enum { HEADS = 3, TOKENS = 4, DIM = 256, COUNT = HEADS * TOKENS * DIM };
    const uint32_t positions[TOKENS * 3] = {
        0, 0, 0, 5, 7, 9, 2048, 1024, 77, 49151, 22001, 173
    };
    float input[COUNT], output[COUNT], expected[COUNT];
    for (int i = 0; i < COUNT; i++) {
        input[i] = expected[i] = ((i % 79) - 39) / 37.0f;
    }
    /* Scalar reference matches vulkan/rope_qwen_mrope.comp. */
    const float scale = powf(10000000.0f, -2.0f / 64.0f);
    for (int token = 0; token < TOKENS; token++) {
        for (int head = 0; head < HEADS; head++) {
            int base = (token * HEADS + head) * DIM;
            for (int pair = 0; pair < 32; pair++) {
                int axis = pair % 3;
                float theta = axis == 2 && pair >= 30 ? 0 : (float)positions[token * 3 + axis];
                for (int i = 0; i < pair; i++) theta *= scale;
                float c = cosf(theta), s = sinf(theta);
                float a = input[base + pair], b = input[base + pair + 32];
                expected[base + pair] = a * c - b * s;
                expected[base + pair + 32] = a * s + b * c;
            }
        }
    }
    if (!q36_gpu_init()) {
        fprintf(stderr, "Metal unavailable\n");
        return 2;
    }
    q36_gpu_tensor *x = q36_gpu_tensor_alloc(sizeof(input));
    if (!x || !q36_gpu_tensor_write(x, 0, input, sizeof(input)) ||
        q36_gpu_rope_qwen_mrope_rows_tensor(x, HEADS, NULL, TOKENS) ||
        q36_gpu_rope_qwen_mrope_rows_tensor(x, HEADS, positions, 0) ||
        q36_gpu_rope_qwen_mrope_rows_tensor(x, 0, positions, TOKENS) ||
        q36_gpu_rope_qwen_mrope_rows_tensor(x, UINT32_MAX, positions, TOKENS) ||
        q36_gpu_rope_qwen_mrope_rows_tensor(x, HEADS, positions, TOKENS + 1) ||
        !q36_gpu_rope_qwen_mrope_rows_tensor(x, HEADS, positions, TOKENS) ||
        !q36_gpu_tensor_read(x, 0, output, sizeof(output))) {
        fprintf(stderr, "Metal call failed\n");
        q36_gpu_tensor_free(x);
        q36_gpu_cleanup();
        return 3;
    }
    float max_error = 0;
    for (int i = 0; i < COUNT; i++) {
        float error = fabsf(output[i] - expected[i]);
        if (error > max_error) max_error = error;
        if (!isfinite(output[i]) || error > 0.001f) {
            fprintf(stderr, "mismatch at %d: %.9g vs %.9g (error %.9g)\n",
                    i, output[i], expected[i], error);
            q36_gpu_tensor_free(x);
            q36_gpu_cleanup();
            return 4;
        }
    }
    q36_gpu_tensor_free(x);
    q36_gpu_cleanup();
    printf("Metal mRoPE PASS; %d tokens, %d heads, max absolute error %.9g\n",
           TOKENS, HEADS, max_error);
    return 0;
}
