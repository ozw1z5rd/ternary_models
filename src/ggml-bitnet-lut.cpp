#include <vector>
#include <type_traits>

#include <string.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __x86_64__
#include <immintrin.h>
#endif

#include "ggml-bitnet.h"
#include "ggml-quants.h"
#include "ggml-cpu-impl.h"

#if defined(GGML_BITNET_ARM_TL1) || defined(GGML_BITNET_X86_TL2)
#include "bitnet-lut-kernels.h"
#endif

#if defined(GGML_BITNET_ARM_TL1)

void ggml_bitnet_init(void) {
    if (initialized) {
        return;
    }
    initialized = true;

    if (bitnet_tensor_extras == nullptr) {
        bitnet_tensor_extras = new bitnet_tensor_extra[GGML_BITNET_MAX_NODES];
    }
    bitnet_tensor_extras_index = 0;
}

void ggml_bitnet_free(void) {
    if (!initialized) {
        return;
    }
    initialized = false;

    delete[] bitnet_tensor_extras;
    bitnet_tensor_extras = nullptr;
}

static bool do_permutate(enum ggml_type type) {
    if (type == GGML_TYPE_TL1) {
        return false;
    } else {
        return true;
    }
}

bool ggml_bitnet_can_mul_mat(const struct ggml_tensor * src0, const struct ggml_tensor * src1, const struct ggml_tensor * dst) {
    if ((is_type_supported(src0->type)) &&
        src1->type == GGML_TYPE_F32 &&
        dst->type == GGML_TYPE_F32 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src0->ne[0] == src1->ne[0]) {
        // TL1 kernel is single-activation at a time; ggml_bitnet_mul_mat loops
        // over batch columns (ne11) so prompt processing works too.
        return true;
    }
    return false;
}

size_t ggml_bitnet_mul_mat_get_wsize(const struct ggml_tensor * src0, const struct ggml_tensor * src1, const struct ggml_tensor * dst) {
    const size_t ne10 = src1->ne[0];

    // qlut: one activation row -> 16 bytes per input element (see lut_ctor in generated header)
    // plus lut scale (and optional fp16 activation buffer).
    size_t wsize = ne10 * 16 * sizeof(int8_t) + 2 * sizeof(bitnet_float_type);
    wsize = ((wsize + 63) / 64) * 64;
    return wsize;
}

int ggml_bitnet_get_type_bits(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_TL1:
            return 2;
        case GGML_TYPE_Q4_0:
            return 4;
        default:
            return 0;
    }
}

void ggml_bitnet_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];

    const int ith = params->ith;
    const int nth = params->nth;

    if (ith == 0 && src0->extra == nullptr) {
        ggml_bitnet_transform_tensor((struct ggml_tensor *) src0);
    }
    if (nth > 1) {
        ggml_barrier(params->threadpool);
    }

    struct bitnet_tensor_extra * wt = (struct bitnet_tensor_extra *) src0->extra;
    GGML_ASSERT(wt != nullptr);

    // On ARM NEON bitnet_float_type is float32_t (4 bytes); no fp16 buffer needed.
    char * wdata = (char *) params->wdata;
    int8_t * qlut = (int8_t *) wdata;
    bitnet_float_type * lut_scales = (bitnet_float_type *) (qlut + ne10 * 16);

    const int n_tile_num = wt->n_tile_num;
    GGML_ASSERT(n_tile_num > 0 && ne01 % n_tile_num == 0);
    const int w_tile_size = (int) (ne00 * ne01 / 4 / n_tile_num);
    const int c_tile_size = (int) (ne01 / n_tile_num);
    const int th_tile_num = (n_tile_num + nth - 1) / nth;
    const int th_tile_beg = ith * th_tile_num;
    const int th_tile_end = ((ith + 1) * th_tile_num < n_tile_num) ? (ith + 1) * th_tile_num : n_tile_num;

    for (int64_t col = 0; col < ne11; ++col) {
        if (ith == 0) {
            const void * act_input = (const void *) ((const char *) src1->data + col * src1->nb[1]);
            ggml_preprocessor((int) ne01, (int) ne10, (void *) act_input, (void *) lut_scales, (void *) qlut);
        }
        if (nth > 1) {
            ggml_barrier(params->threadpool);
        }

        float * out_col = (float *) ((char *) dst->data + col * dst->nb[1]);
        for (int i_tile = th_tile_beg; i_tile < th_tile_end; ++i_tile) {
            const int w_offset = i_tile * w_tile_size;
            const int dst_offset = i_tile * c_tile_size;
            ggml_qgemm_lut((int) ne01, (int) ne00,
                           (uint8_t *) wt->qweights + w_offset,
                           qlut,
                           wt->scales,
                           lut_scales,
                           (void *) (out_col + dst_offset));
        }

        if (col + 1 < ne11 && nth > 1) {
            ggml_barrier(params->threadpool);
        }
    }
}

#endif
#if defined(GGML_BITNET_X86_TL2)
void ggml_bitnet_init(void) {
    if (initialized) {
        return;
    }
    initialized = true;

    if (bitnet_tensor_extras == nullptr) {
        bitnet_tensor_extras = new bitnet_tensor_extra[GGML_BITNET_MAX_NODES];
    }
    bitnet_tensor_extras_index = 0;
}

void ggml_bitnet_free(void) {
    if (!initialized) {
        return;
    }
    initialized = false;

    delete[] bitnet_tensor_extras;
    bitnet_tensor_extras = nullptr;
}

bool ggml_bitnet_can_mul_mat(const struct ggml_tensor * src0, const struct ggml_tensor * src1, const struct ggml_tensor * dst) {
    if ((is_type_supported(src0->type)) &&
        src1->type == GGML_TYPE_F32 &&
        dst->type == GGML_TYPE_F32) {
        return true;
    }
    return false;
}

size_t ggml_bitnet_mul_mat_get_wsize(const struct ggml_tensor * src0, const struct ggml_tensor * src1, const struct ggml_tensor * dst) {
    const size_t ne01 = src0->ne[1];
    const size_t ne10 = src1->ne[0];
    const size_t ne11 = src1->ne[1];

    size_t wsize = ne10 * ne11 * 11 * sizeof(int8_t) + 2 * ne11 * 2 * sizeof(bitnet_float_type);
    if (sizeof(bitnet_float_type) == 2) {
        wsize += std::max(ne10, ne01) * ne11 * sizeof(bitnet_float_type);
    }
    wsize = ((wsize - 1) / 64 + 1) * 64;
    return wsize;
}

int ggml_bitnet_get_type_bits(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_TL2:
            return 2;
        case GGML_TYPE_Q4_0:
            return 4;
        default:
            return 0;
    }
}

#endif
