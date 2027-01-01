comma := ,
CC ?= cc
CXX ?= c++
GLSLC ?= ./glslc
.DEFAULT_GOAL := all
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
# Release-safe Apple Silicon baseline. Local-only builds may override this with
# NATIVE_CPU_FLAG=-mcpu=native, but published binaries must remain M1-capable.
NATIVE_CPU_FLAG ?= -mcpu=apple-m1
MACOSX_DEPLOYMENT_TARGET ?= 11.0
DARWIN_MIN_FLAG := -mmacosx-version-min=$(MACOSX_DEPLOYMENT_TARGET)
else
NATIVE_CPU_FLAG ?= -march=native
DARWIN_MIN_FLAG :=
endif

# Only the optional Chat Completions client in q36-agent needs libcurl.
# Leave local inference buildable on machines without its development files.
ifeq ($(UNAME_S),Darwin)
AGENT_CURL_LIBS ?= -lcurl
else
AGENT_CURL_LIBS ?= $(shell pkg-config --libs libcurl 2>/dev/null)
AGENT_CURL_CFLAGS ?= $(shell pkg-config --cflags libcurl 2>/dev/null)
endif
ifneq ($(strip $(AGENT_CURL_LIBS)),)
AGENT_API_FLAGS := -DQ36_AGENT_CURL $(AGENT_CURL_CFLAGS)
endif

CFLAGS ?= -O3 -ffast-math $(NATIVE_CPU_FLAG) -Wall -Wextra -std=c99
LLAMA_CPP_DIR ?= llama.cpp
LLAMA_BUILD_DIR ?= $(LLAMA_CPP_DIR)/build
REFERENCE_MODEL ?= gguf/Qwen3.6-35B-A3B-Q8_0.gguf
MUSE_MODEL ?= gguf/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf
NEMOCHONK_MODEL ?= gguf/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
INKLING_MODEL ?= gguf/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
INKLING_DSPARK ?= gguf/Inkling-2-Mini-DSpark-333M.gguf
QWEN4_MODEL ?= gguf/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
QWEN27B_MODEL ?= gguf/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf
QWEN27B_PROMPT ?= tests/long_context_story_prompt.txt
QWEN27B_GEN ?= 128
QWEN27B_GATE_GEN ?= 32
QWEN27B_LLAMA_PROMPT ?= 64
QWEN27B_LLAMA_BENCH ?= $(LLAMA_CPP_DIR)/build-vulkan/bin/llama-bench
SAMPLING_TEST := tests/test_sampling
OPENROUTER_MODEL ?= qwen/qwen3.6-35b-a3b
OPENROUTER_OUT ?= gguf-tools/quality-testing/local/openrouter
OPENROUTER_COUNT ?= 100
LLAMA_INCLUDE := -I"$(LLAMA_CPP_DIR)/include" -I"$(LLAMA_CPP_DIR)/ggml/include"
LLAMA_LIBS := \
	"$(LLAMA_BUILD_DIR)/src/libllama.a" \
	"$(LLAMA_BUILD_DIR)/ggml/src/libggml.a" \
	"$(LLAMA_BUILD_DIR)/ggml/src/libggml-cpu.a" \
	"$(LLAMA_BUILD_DIR)/ggml/src/libggml-base.a"
LLAMA_LDLIBS := -lstdc++ -fopenmp
CPU_CFLAGS := $(filter-out -ffast-math,$(CFLAGS)) $(DARWIN_MIN_FLAG) -D_GNU_SOURCE -fno-finite-math-only -DQ36_NO_GPU
GPU_CFLAGS := $(CFLAGS) $(DARWIN_MIN_FLAG) -D_GNU_SOURCE -fno-finite-math-only
VULKAN_CFLAGS ?=
LDLIBS ?= -lm -pthread
GPU_LDLIBS := $(LDLIBS) -ldl -lvulkan
METAL_LDLIBS := $(LDLIBS) -framework Foundation -framework Metal
METAL_LDFLAGS := $(LDFLAGS) $(DARWIN_MIN_FLAG)
METAL_SRCS := $(wildcard metal/*.metal)
VULKAN_SHADERS := \
	vulkan/flash_silu_q8.spv \
	vulkan/flash_copy.spv \
	vulkan/flash_quantize_compact.spv \
	vulkan/flash_bf16_batch.spv \
	vulkan/flash_bf16_pair.spv \
	vulkan/flash_hc_down_pair.spv \
	vulkan/flash_hc_down.spv \
	vulkan/flash_delta.spv vulkan/qwen4_delta.spv vulkan/qwen4_delta_verify.spv \
	vulkan/flash_bf16_r4.spv \
	vulkan/qwen4_ops64.spv vulkan/qwen4_ops_fma.spv vulkan/qwen4_span128.spv vulkan/qwen4_norm64.spv \
	vulkan/qwen4_router.spv vulkan/qwen4_router_fma.spv vulkan/qwen4_router_proj.spv \
	vulkan/flash_matvec_batch.spv \
	vulkan/qwen4_hc_quant.spv vulkan/qwen4_hc_up.spv vulkan/qwen4_iq_tile.spv vulkan/qwen4_expert_pack.spv vulkan/qwen4_k_pair.spv vulkan/qwen4_k_pair_i16.spv vulkan/qwen4_k_tile_i16.spv vulkan/qwen4_k_tile_q4.spv vulkan/qwen4_k_tile_q6.spv vulkan/qwen4_q8.spv vulkan/qwen4_q8_wide.spv vulkan/qwen4_q8_packed_batch.spv vulkan/qwen4_q8_packed_wide.spv vulkan/qwen4_q8_packed_decode64.spv vulkan/qwen4_q8_packed_decode256.spv vulkan/q8_residual_quant.spv vulkan/qwen4_q8_pair.spv vulkan/qwen4_q8_packed_pair.spv vulkan/qwen4_shared_q8.spv vulkan/qwen4_shared_q8_pair.spv vulkan/qwen4_q8_decode64.spv vulkan/qwen4_q8_decode256.spv vulkan/qwen4_gate_up.spv \
	vulkan/qwen4_hc_precise_quant.spv vulkan/qwen4_hc_precise_up.spv vulkan/hc_batch_quant.spv vulkan/hc_batch_projection.spv \
	vulkan/qwen4_hc_q8_quant.spv vulkan/qwen4_hc_q8_up.spv \
	vulkan/qwen4_hc_q8_decode64.spv vulkan/qwen4_hc_q8_decode256.spv \
	vulkan/flash_q8_batch.spv \
	vulkan/flash_quantize.spv \
	vulkan/flash_iq2.spv \
	vulkan/flash_iq2_s.spv vulkan/qwen4_iq2_down.spv vulkan/qwen4_iq3_down.spv \
	vulkan/flash_q2.spv \
	vulkan/flash_iq4_nl_tile.spv \
	vulkan/stream_q8_dot_tile.spv \
	vulkan/flash_iq4_nl.spv \
	vulkan/stream_q8_dot.spv \
	vulkan/stream_q2_0.spv \
	vulkan/stream_bf16.spv \
	vulkan/stream_bf16_split.spv \
	vulkan/muse.spv vulkan/muse_gqa.spv vulkan/muse_decode.spv vulkan/muse_verify.spv vulkan/muse_dflash.spv \
	vulkan/nemochonk.spv vulkan/nemochonk_select.spv vulkan/nemochonk_route.spv vulkan/nemochonk_read_pair.spv \
	vulkan/muse_q4k_verify.spv vulkan/muse_iq2_s_verify.spv vulkan/muse_iq3_s_verify.spv \
	vulkan/tensor_ops.spv vulkan/inkling_dspark.spv vulkan/q8_matmul_verify.spv vulkan/quant_matvec.spv vulkan/quant_matvec_dot.spv vulkan/quant_matmul_tile.spv \
	vulkan/quant_matvec_fma.spv vulkan/qwen4_k_routed_tile.spv vulkan/quant_matvec_qwen4_routed_pair.spv vulkan/quant_matvec_iq.spv vulkan/quant_matmul_tile_fma.spv vulkan/quant_matmul_tile_half.spv vulkan/tensor_ops_fma.spv \
	vulkan/quant_matmul_tile_min.spv vulkan/quant_matvec_i16_tile.spv vulkan/inkling_situ_i16.spv vulkan/inkling_expert_verify.spv \
	vulkan/stream_matvec.spv \
	vulkan/qwen4_ops.spv \
	vulkan/gdn_front.spv \
	vulkan/gdn_front_bf16.spv \
	vulkan/gdn_front_batch.spv \
	vulkan/gdn_front_batch_bf16.spv \
	vulkan/matmul_f16.spv \
	vulkan/matmul_bf16.spv \
	vulkan/matmul_bf16_fast.spv \
	vulkan/vision_matmul_f16.spv \
	vulkan/vision_attention.spv vulkan/muse_vision_mm.spv vulkan/muse_vision_attn.spv \
	vulkan/matmul_f32.spv \
	vulkan/matmul_f32_fast.spv \
	vulkan/add.spv \
	vulkan/directional_steering.spv \
	vulkan/add_rms_norm.spv \
	vulkan/add_rms_norm_q8_k.spv \
	vulkan/rms_norm.spv \
	vulkan/rms_norm_partial.spv \
	vulkan/add_rms_norm_partial.spv \
	vulkan/rms_norm_finish.spv \
	vulkan/rms_norm_finish_q8_k.spv \
	vulkan/swiglu.spv \
	vulkan/swiglu_q8_k.spv \
	vulkan/rope_qwen.spv \
	vulkan/rope_qwen_mrope.spv \
	vulkan/rms_norm_rope_qwen.spv \
	vulkan/rms_norm_rope_kv_qwen.spv \
	vulkan/copy_rows.spv \
	vulkan/recur_window.spv \
	vulkan/conv_silu.spv \
	vulkan/recur_conv_silu_decode.spv \
	vulkan/recur_norm_gate.spv \
	vulkan/recur_norm_gate_q8_k.spv \
	vulkan/delta_qk.spv \
	vulkan/delta_qkv.spv \
	vulkan/delta_gates.spv \
	vulkan/quantize_q8_0.spv \
	vulkan/quantize_q8_k.spv vulkan/nemochonk_act_q8.spv vulkan/nemochonk_mm.spv vulkan/nemochonk_pair.spv vulkan/nemochonk_expert.spv \
	vulkan/predequant_b16.spv vulkan/predequant_pairs.spv \
	vulkan/dense_pack_q4k_bm64_mmq.spv vulkan/dense_pack_q4k_bm96_mmq.spv \
	vulkan/dense_pack_q4k_kv_mmq.spv vulkan/dense_pack_iq3_xxs_bm64_mmq.spv \
	vulkan/dense_pack_iq3_s_bm64_mmq.spv vulkan/dense_pack_iq3_s_bm96_mmq.spv vulkan/dense_pack_iq2_s_bm96_mmq.spv \
	vulkan/dense_q4k_decode_r2.spv vulkan/dense_iq3_s_decode_packed.spv \
	vulkan/preexpand_i16.spv \
	vulkan/matmul_q8_0.spv \
	vulkan/matmul_q8_0_q36.spv \
	vulkan/matmul_q8_0_f32b.spv \
	vulkan/matmul_q8_0_f32b_pair.spv \
	vulkan/shared_gate_up_decode.spv \
	vulkan/shared_gate_up_verify.spv \
	vulkan/shared_down_verify.spv \
	vulkan/shared_down_tail_decode.spv \
	vulkan/matmul_q8_0_mm.spv \
	vulkan/matmul_q8_0_mm_small.spv \
	vulkan/matmul_q8_0_mm_f16.spv \
	vulkan/matmul_q8_0_mm_f16_wide.spv \
	vulkan/matmul_q8_0_mm_f16_wide128.spv \
	vulkan/matmul_f32_batch.spv \
	vulkan/matmul_q8_0_mm_f16_out32.spv \
	vulkan/matmul_q8_0_f32b_nx.spv \
	vulkan/matmul_q8_0_prefill_exact.spv \
	vulkan/matmul_q8_0_verify.spv \
	vulkan/matmul_q8_0_verify_wave64.spv \
	vulkan/matmul_q8_0_decode.spv \
	vulkan/matmul_q8_0_decode_q36.spv \
	vulkan/matmul_q8_0_decode_b64.spv \
	vulkan/matmul_kquant.spv \
	vulkan/matmul_kquant_mmq.spv \
	vulkan/matmul_q5k_mmq.spv \
	vulkan/matmul_q6k_mmq.spv \
	vulkan/matmul_q5k_mmq_fast.spv \
	vulkan/matmul_q6k_mmq_fast.spv \
	vulkan/delta_net.spv \
	vulkan/delta_net_fast.spv \
	vulkan/delta_net_cols.spv \
	vulkan/delta_net_cols_f16.spv \
	vulkan/delta_net_decode.spv \
	vulkan/delta_net_decode_reg.spv \
	vulkan/delta_net_decode_reg_f16.spv \
	vulkan/delta_net_verify_reg_f16.spv \
	vulkan/delta_net_verify_from.spv \
	vulkan/delta_net_verify_from_f16.spv \
	vulkan/attn_scores.spv \
	vulkan/attn_post.spv \
	vulkan/attn_reduce.spv \
	vulkan/attn_decode_fused.spv \
	vulkan/attn_decode_split.spv \
	vulkan/attn_decode_gqa6.spv \
	vulkan/attn_decode_gqa8.spv \
	vulkan/attn_decode_gqa8_q4.spv \
	vulkan/attn_decode_gqa6_q4.spv \
	vulkan/attn_prefill_qtile.spv \
	vulkan/attn_prefill_qtile2.spv \
	vulkan/attn_prefill_qtile1_gqa6.spv \
	vulkan/attn_prefill_qtile1_gqa8.spv \
	vulkan/attn_prefill_qtile1_gqa6_q4.spv \
	vulkan/attn_prefill_qtile2_gqa6.spv \
	vulkan/attn_combine.spv \
	vulkan/moe_gate_up.spv \
	vulkan/moe_gate_up_iq4_xs.spv \
	vulkan/router_topk.spv \
	vulkan/router_topk_fast.spv \
	vulkan/moe_tiles.spv \
	vulkan/kv_store.spv \
	vulkan/kv_store_quant.spv vulkan/muse_q4_1.spv vulkan/qwen4_nvfp4.spv \
	vulkan/kv_store_q4_key.spv \
	vulkan/kv_store_qwen4.spv \
	vulkan/rms_norm_rope_kv_qwen_quant.spv \
	vulkan/rms_norm_rope_kv_qwen_shuffle.spv \
	vulkan/top2.spv \
	vulkan/mtp_head_mask.spv \
	vulkan/mtp_head_q8.spv \
	vulkan/mtp_head_q5k.spv \
	vulkan/mtp_head_iq4_xs.spv \
	vulkan/mtp_head_q5k_dot.spv \
	vulkan/moe_gate_up_f32b.spv \
	vulkan/moe_gate_up_decode.spv \
	vulkan/moe_down_q2k_f32b.spv \
	vulkan/moe_down_q2k_sum_decode.spv \
	vulkan/moe_down_q2k_decode_rows.spv \
	vulkan/moe_gate_up_q4k_f32b.spv \
	vulkan/moe_down_q4k_sum_decode.spv \
	vulkan/moe_gate_up_gemm.spv \
	vulkan/moe_down_gemm.spv \
	vulkan/moe_gate_up_gemm_bm128.spv \
	vulkan/moe_down_gemm_bm128.spv \
	vulkan/moe_matvec.spv \
	vulkan/moe_iq4_xs_single.spv \
	vulkan/moe_q4_k_single.spv \
	vulkan/moe_matvec_fast.spv \
	vulkan/dense_iq3_xxs_decode.spv \
	vulkan/dense_iq3_xxs_verify.spv \
	vulkan/dense_iq3_xxs_verify_signs.spv \
	vulkan/dense_iq3_xxs_decode_r4.spv \
	vulkan/dense_iq3_xxs_mmq.spv \
	vulkan/dense_iq3_xxs_pair_mmq.spv \
	vulkan/dense_iq3_xxs_bm96_mmq.spv \
	vulkan/dense_iq3_xxs_bm96_pair_mmq.spv \
	vulkan/dense_iq3_xxs_mmq_n2.spv \
	vulkan/dense_iq3_xxs_mmq_n4.spv \
	vulkan/dense_iq3_xxs_mmq_n8.spv \
	vulkan/dense_iq3_xxs_bm64_mmq.spv \
	vulkan/dense_iq3_xxs_bm64_pair_mmq.spv \
	vulkan/dense_iq3_s_decode.spv \
	vulkan/dense_iq3_s_decode_full.spv \
	vulkan/dense_iq3_s_decode_r4.spv \
	vulkan/dense_iq3_s_decode_r8.spv \
	vulkan/dense_iq3_s_verify.spv \
	vulkan/dense_iq3_s_verify_full.spv \
	vulkan/dense_iq3_s_verify_i16.spv \
	vulkan/dense_iq3_s_decode_r1.spv \
	vulkan/dense_iq3_s_mmq.spv \
	vulkan/dense_iq3_s_pair_mmq.spv \
	vulkan/dense_iq3_s_bm96_mmq.spv \
	vulkan/dense_iq3_s_bm96_pair_mmq.spv \
	vulkan/dense_iq3_s_mmq_n2.spv \
	vulkan/dense_iq3_s_mmq_n4.spv \
	vulkan/dense_iq3_s_mmq_n8.spv \
	vulkan/dense_iq3_s_bm64_mmq.spv \
	vulkan/dense_iq3_s_bm64_pair_mmq.spv \
	vulkan/dense_iq3_s_mmq_r4.spv \
	vulkan/dense_iq4_xs.spv \
	vulkan/dense_iq4_xs_decode.spv \
	vulkan/dense_iq4_xs_verify.spv \
	vulkan/dense_iq4_xs_verify_i16.spv \
	vulkan/dense_iq4_xs_decode_r2.spv \
	vulkan/dense_iq4_xs_mmq.spv \
	vulkan/dense_iq4_xs_bm64_mmq.spv \
	vulkan/dense_iq4_xs_bm96_mmq.spv \
	vulkan/dense_iq4_xs_bm96_k2_mmq.spv \
	vulkan/dense_iq4_xs_mmq_n2.spv \
	vulkan/dense_iq4_xs_mmq_n4.spv \
	vulkan/dense_iq4_xs_mmq_n8.spv \
	vulkan/dense_iq1_m.spv \
	vulkan/dense_iq2_xxs_packed_decode.spv \
	vulkan/dense_iq2_xxs_packed_verify.spv \
	vulkan/dense_iq2_xs_packed_decode.spv \
	vulkan/dense_iq2_xs_packed_verify.spv \
	vulkan/dense_iq1_s_packed_decode.spv \
	vulkan/dense_iq2_s_packed_decode.spv \
	vulkan/dense_iq2_s_packed_verify.spv \
	vulkan/dense_extra_decode.spv \
	vulkan/dense_extra_decode_float.spv \
	vulkan/dense_iq2_xxs_verify.spv \
	vulkan/dense_iq2_xs_verify.spv \
	vulkan/dense_iq2_s_verify.spv \
	vulkan/dense_extra_verify.spv \
	vulkan/dense_iq4_nl_decode.spv \
	vulkan/dense_iq2_s_decode.spv \
	vulkan/dense_iq2_s_decode_float.spv \
	vulkan/dense_extra_mmq.spv \
	vulkan/dense_iq1_m_mmq.spv \
	vulkan/dense_iq1_m_bm64_mmq.spv \
	vulkan/dense_extra_bm64_mmq.spv \
	vulkan/dense_extra_bm96_mmq.spv \
	vulkan/dense_extra_mmq_n2.spv \
	vulkan/dense_extra_mmq_n4.spv \
	vulkan/dense_extra_mmq_n8.spv \
	vulkan/dense_kquant_mmq.spv \
	vulkan/dense_kquant_bm64_mmq.spv \
	vulkan/dense_kquant_mmq_n2.spv \
	vulkan/dense_kquant_mmq_n4.spv \
	vulkan/dense_kquant_mmq_n8.spv \
	vulkan/dense_kquant_decode.spv \
	vulkan/dense_q2k_decode.spv \
	vulkan/dense_q2k_verify.spv \
	vulkan/dense_q3k_verify.spv \
	vulkan/dense_q4k_verify.spv \
	vulkan/dense_q5k_verify.spv \
	vulkan/dense_q6k_verify.spv \
	vulkan/inkling_draft_q4k.spv vulkan/inkling_draft_q5k.spv vulkan/inkling_draft_q6k.spv \
	vulkan/dense_q5k_prefill.spv \
	vulkan/dense_q4k_prefill.spv \
	vulkan/dense_q6k_prefill.spv \
	vulkan/dense_iq4_nl_prefill.spv \
	vulkan/dense_kquant_decode_r2.spv \
	vulkan/dense_q6k_decode_dot.spv \
	vulkan/dense_q5k_decode_r1.spv \
	vulkan/dense_q4k_decode_r1.spv \
	vulkan/dense_q3k_decode.spv \
	vulkan/dense_q3k_decode_dot.spv \
	vulkan/dense_q4k_decode.spv \
	vulkan/dense_q4k_decode_dot.spv \
	vulkan/dense_q5k_decode.spv \
	vulkan/dense_q5k_decode_dot.spv \
	vulkan/moe_reduce.spv \
	vulkan/ffn_tail.spv

vulkan/moe_iq4_xs_single.spv: vulkan/moe_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_SINGLE_PAIR=1 -DQ36_TYPE=23 -o $@ $<

vulkan/moe_q4_k_single.spv: vulkan/moe_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_SINGLE_PAIR=1 -DQ36_TYPE=12 -o $@ $<

vulkan/moe_matvec_fast.spv: vulkan/moe_matvec_fast.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/top2.spv: vulkan/top2.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/recur_norm_gate.spv: vulkan/recur_norm_gate.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/recur_norm_gate_q8_k.spv: vulkan/recur_norm_gate_q8_k.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/swiglu_q8_k.spv: vulkan/swiglu_q8_k.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq3_xxs_decode.spv: vulkan/dense_iq3_xxs_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq3_xxs_decode_r4.spv: vulkan/dense_iq3_xxs_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=1 -DQ36_WAVES=4 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_iq3_xxs_bm96_pair_mmq.spv: vulkan/dense_iq3_xxs_mmq.comp vulkan/dense_token_pairs.glsl Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=96 -DQ36_TOKEN_PAIRS=1 -DQ36_ROW_LANES=16 -DQ36_K_CHUNK=8 -o $@ $<

vulkan/dense_iq3_xxs_bm96_mmq.spv: vulkan/dense_iq3_xxs_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=96 -o $@ $<

vulkan/dense_iq3_xxs_pair_mmq.spv: vulkan/dense_iq3_xxs_mmq.comp vulkan/dense_token_pairs.glsl Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=32 -DQ36_TOKEN_PAIRS=1 -o $@ $<

vulkan/dense_iq3_xxs_mmq.spv: vulkan/dense_iq3_xxs_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq3_xxs_mmq_n%.spv: vulkan/dense_iq3_xxs_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BN=$* -o $@ $<

vulkan/dense_iq3_xxs_bm64_pair_mmq.spv: vulkan/dense_iq3_xxs_mmq.comp vulkan/dense_token_pairs.glsl Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=64 -DQ36_TOKEN_PAIRS=1 -o $@ $<

vulkan/dense_iq3_xxs_bm64_mmq.spv: vulkan/dense_iq3_xxs_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=64 -o $@ $<

vulkan/dense_iq3_s_decode.spv: vulkan/dense_iq3_s_decode.comp q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq3_s_decode_full.spv: vulkan/dense_iq3_s_decode.comp q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_iq3_xxs_verify.spv: vulkan/dense_iq3_xxs_decode.comp Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_BOUNDS=0 $< -o $@

vulkan/dense_iq3_xxs_verify_signs.spv: vulkan/dense_iq3_xxs_decode.comp Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_BOUNDS=0 -DQ36_VERIFY_SIGNS $< -o $@

vulkan/dense_iq4_xs_verify_i16.spv: vulkan/dense_iq4_xs_decode.comp Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_I16=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_iq4_xs_verify.spv: vulkan/dense_iq4_xs_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 $< -o $@

vulkan/dense_extra_verify.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 $< -o $@

vulkan/dense_q%k_verify.spv: vulkan/dense_kquant_decode.comp Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_BOUNDS=0 -DQ36_Q$*K_ONLY=1 $< -o $@

vulkan/inkling_draft_q%k.spv: vulkan/dense_kquant_decode.comp Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_BOUNDS=0 -DQ36_VOCAB_MAP=1 -DQ36_Q$*K_ONLY=1 $< -o $@

vulkan/mtp_head_q5k.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q5K_ONLY=1 -DQ36_HEAD_MASK=1 $< -o $@

vulkan/mtp_head_mask.spv: vulkan/mtp_head_mask.comp
	$(GLSLC) -O --target-env=vulkan1.1 $< -o $@

vulkan/router_topk_fast.spv: vulkan/router_topk.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_SUBGROUPS=1 $< -o $@

vulkan/attn_prefill_qtile1_gqa8.spv: vulkan/attn_prefill_qtile2.comp Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QT=1 -DQ36_GQA_HEADS=4 -DQ36_HEAD_GROUPS=2 $< -o $@

vulkan/attn_decode_gqa8.spv: vulkan/attn_decode_gqa6.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_GQA8=1 $< -o $@

vulkan/attn_decode_gqa8_q4.spv: vulkan/attn_decode_gqa6.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_GQA8=1 -DQ36_K_Q4=1 $< -o $@

vulkan/shared_gate_up_verify.spv: vulkan/shared_ffn_verify.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_GATE_UP=1 $< -o $@

vulkan/shared_down_verify.spv: vulkan/shared_ffn_verify.comp
	$(GLSLC) -O --target-env=vulkan1.1 $< -o $@

vulkan/mtp_head_q8.spv: vulkan/matmul_q8_0_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_HEAD_MASK=1 $< -o $@

vulkan/dense_iq2_s_verify.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_TYPE=22 $< -o $@

vulkan/dense_iq2_xs_verify.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_TYPE=17 $< -o $@

vulkan/dense_iq2_xxs_verify.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_TYPE=16 $< -o $@

vulkan/muse_q4k_verify.spv: vulkan/dense_kquant_decode.comp vulkan/dense_q4k_scales.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_BOUNDS=0 -DQ36_I16 -DQ36_Q4K_ONLY -DQ36_INT_DOT $< -o $@

vulkan/muse_iq2_s_verify.spv: vulkan/dense_iq_packed_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TYPE=22 -DQ36_VERIFY -DQ36_I16 $< -o $@

vulkan/muse_iq3_s_verify.spv: vulkan/dense_iq3_s_decode.comp q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_BOUNDS=0 -DQ36_PACKED16 $< -o $@

vulkan/dense_iq3_s_verify.spv: vulkan/dense_iq3_s_decode.comp q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 $< -o $@

vulkan/dense_iq3_s_verify_full.spv: vulkan/dense_iq3_s_decode.comp q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_TOKENS=8 -DQ36_BOUNDS=0 $< -o $@

vulkan/dense_iq3_s_verify_i16.spv: vulkan/dense_iq3_s_decode.comp q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=8 -DQ36_TOKENS=8 -DQ36_BOUNDS=0 -DQ36_I16 $< -o $@

vulkan/dense_iq3_s_decode_r4.spv: vulkan/dense_iq3_s_decode.comp q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_iq3_s_decode_r8.spv: vulkan/dense_iq3_s_decode.comp q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=8 -o $@ $<

vulkan/dense_iq3_s_decode_r1.spv: vulkan/dense_iq3_s_decode.comp q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_iq3_s_bm96_pair_mmq.spv: vulkan/dense_iq3_s_mmq.comp q36_iq3s_grid_values.inc vulkan/dense_token_pairs.glsl Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=96 -DQ36_TOKEN_PAIRS=1 -DQ36_ROW_LANES=16 -DQ36_K_CHUNK=8 -o $@ $<

vulkan/dense_iq3_s_bm96_mmq.spv: vulkan/dense_iq3_s_mmq.comp q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=96 -o $@ $<

vulkan/dense_iq3_s_pair_mmq.spv: vulkan/dense_iq3_s_mmq.comp q36_iq3s_grid_values.inc vulkan/dense_token_pairs.glsl Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=32 -DQ36_TOKEN_PAIRS=1 -o $@ $<

vulkan/dense_iq3_s_mmq.spv: vulkan/dense_iq3_s_mmq.comp q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq3_s_mmq_n%.spv: vulkan/dense_iq3_s_mmq.comp q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BN=$* -o $@ $<

vulkan/dense_iq3_s_bm64_pair_mmq.spv: vulkan/dense_iq3_s_mmq.comp q36_iq3s_grid_values.inc vulkan/dense_token_pairs.glsl Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=64 -DQ36_TOKEN_PAIRS=1 -o $@ $<

vulkan/dense_iq3_s_bm64_mmq.spv: vulkan/dense_iq3_s_mmq.comp q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=64 -o $@ $<

vulkan/dense_iq3_s_mmq_r4.spv: vulkan/dense_iq3_s_mmq.comp q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=4 -DQ36_BK=64 -o $@ $<

vulkan/dense_iq4_xs.spv: vulkan/dense_iq4_xs.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq4_xs_decode_r2.spv: vulkan/dense_iq4_xs_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BOUNDS=0 -DQ36_ROWS=2 -o $@ $<

vulkan/dense_iq4_xs_decode.spv: vulkan/dense_iq4_xs_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_iq4_xs_bm64_mmq.spv: vulkan/dense_iq4_xs_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=64 -o $@ $<

vulkan/dense_iq4_xs_bm96_k2_mmq.spv: vulkan/dense_iq4_xs_mmq.comp Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=96 -DQ36_K_CHUNK=2 -o $@ $<

vulkan/dense_iq4_xs_bm96_mmq.spv: vulkan/dense_iq4_xs_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=96 -o $@ $<

vulkan/dense_iq4_xs_mmq.spv: vulkan/dense_iq4_xs_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq4_xs_mmq_n%.spv: vulkan/dense_iq4_xs_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BN=$* -o $@ $<

vulkan/dense_iq1_m.spv: vulkan/dense_iq1_m.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq2_s_decode.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TYPE=22 -DQ36_INT_DOT=1 -o $@ $<

vulkan/dense_iq2_s_decode_float.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TYPE=22 -o $@ $<

vulkan/dense_iq4_nl_decode.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TYPE=20 -DQ36_ROWS=1 -o $@ $<

vulkan/dense_iq2_xxs_packed_decode.spv vulkan/dense_iq2_xxs_packed_verify.spv: IQ_TYPE = 16
vulkan/dense_iq2_xs_packed_decode.spv vulkan/dense_iq2_xs_packed_verify.spv: IQ_TYPE = 17
vulkan/dense_iq1_s_packed_decode.spv: IQ_TYPE = 19
vulkan/dense_iq2_s_packed_decode.spv vulkan/dense_iq2_s_packed_verify.spv: IQ_TYPE = 22
vulkan/dense_iq2_xxs_packed_verify.spv vulkan/dense_iq2_xs_packed_verify.spv vulkan/dense_iq2_s_packed_verify.spv: vulkan/dense_iq_packed_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TYPE=$(IQ_TYPE) -DQ36_VERIFY $< -o $@

vulkan/dense_iq2_xxs_packed_decode.spv vulkan/dense_iq2_xs_packed_decode.spv vulkan/dense_iq1_s_packed_decode.spv vulkan/dense_iq2_s_packed_decode.spv: vulkan/dense_iq_packed_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TYPE=$(IQ_TYPE) -o $@ $<

vulkan/dense_extra_decode.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_INT_DOT=1 -o $@ $<

vulkan/dense_extra_decode_float.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_extra_mmq_n%.spv: vulkan/dense_extra_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BN=$* -o $@ $<

vulkan/dense_extra_bm64_mmq.spv: vulkan/dense_extra_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=64 -o $@ $<

vulkan/dense_extra_bm96_mmq.spv: vulkan/dense_extra_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=96 -o $@ $<

vulkan/dense_extra_mmq.spv: vulkan/dense_extra_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_iq1_m_mmq.spv: vulkan/dense_extra_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_F32_ACCUM=1 -o $@ $<

vulkan/dense_iq1_m_bm64_mmq.spv: vulkan/dense_extra_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_F32_ACCUM=1 -DQ36_BM=64 -o $@ $<

vulkan/preexpand_i16.spv: vulkan/preexpand_i16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/predequant_pairs.spv: vulkan/predequant_b16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TOKEN_PAIRS -o $@ $<

vulkan/dense_iq3_s_decode_packed.spv: vulkan/dense_iq3_s_decode.comp q36_iq3s_grid_values.inc
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=4 -DQ36_BOUNDS=0 -DQ36_PACKED16 -o $@ $<

vulkan/dense_q4k_decode_r2.spv: vulkan/dense_kquant_decode.comp vulkan/dense_q4k_scales.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=2 -DQ36_BOUNDS=0 -DQ36_INT_DOT -DQ36_Q4K_ONLY -o $@ $<

vulkan/dense_pack_q4k_kv_mmq.spv: vulkan/dense_iq3_s_mmq.comp vulkan/dense_token_pairs.glsl vulkan/dense_q4k_scales.glsl Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q4K_ONLY -DQ36_BM=16 -DQ36_BN=32 -DQ36_TOKEN_PAIRS -DQ36_ROW_LANES=8 -DQ36_K_CHUNK=16 -DQ36_PAIR_LOAD=1 -o $@ $<

vulkan/dense_pack_iq3_xxs_bm64_mmq.spv: vulkan/dense_iq3_xxs_mmq.comp vulkan/dense_token_pairs.glsl Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=64 -DQ36_TOKEN_PAIRS -DQ36_ROW_LANES=16 -DQ36_K_CHUNK=4 -DQ36_PAIR_LOAD=1 -o $@ $<

vulkan/dense_pack_iq2_s_bm96_mmq.spv: PACK_TYPE = -DQ36_IQ2_S
vulkan/dense_pack_q4k_bm64_mmq.spv vulkan/dense_pack_q4k_bm96_mmq.spv: PACK_TYPE = -DQ36_Q4K_ONLY
vulkan/dense_pack_%_bm64_mmq.spv: vulkan/dense_iq3_s_mmq.comp vulkan/dense_token_pairs.glsl vulkan/dense_q4k_scales.glsl q36_iq3s_grid_values.inc Makefile
	$(GLSLC) -O --target-env=vulkan1.1 $(PACK_TYPE) -DQ36_BM=64 -DQ36_TOKEN_PAIRS -DQ36_ROW_LANES=16 -DQ36_K_CHUNK=4 -DQ36_PAIR_LOAD=1 -o $@ $<

vulkan/dense_pack_%_bm96_mmq.spv: vulkan/dense_iq3_s_mmq.comp vulkan/dense_token_pairs.glsl vulkan/dense_q4k_scales.glsl q36_iq3s_grid_values.inc Makefile
	$(GLSLC) -O --target-env=vulkan1.1 $(PACK_TYPE) -DQ36_BM=96 -DQ36_TOKEN_PAIRS -DQ36_ROW_LANES=16 -DQ36_K_CHUNK=8 -DQ36_PAIR_LOAD=4 -o $@ $<

vulkan/predequant_b16.spv: vulkan/predequant_b16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_kquant_mmq_n%.spv: vulkan/dense_kquant_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BN=$* -o $@ $<

vulkan/dense_kquant_bm64_mmq.spv: vulkan/dense_kquant_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=64 -o $@ $<

vulkan/dense_kquant_mmq.spv: vulkan/dense_kquant_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q8_0_prefill_exact.spv: vulkan/matmul_q8_0_verify.comp Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_PREFILL=1 -o $@ $<

vulkan/dense_q3k_decode.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q3K_ONLY -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_q4k_decode_r1.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q4K_ONLY -DQ36_BOUNDS=0 -DQ36_ROWS=1 -o $@ $<

vulkan/dense_q5k_decode_r1.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q5K_ONLY -DQ36_BOUNDS=0 -DQ36_ROWS=1 -o $@ $<

vulkan/dense_kquant_decode_r2.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=2 -o $@ $<

vulkan/dense_kquant_decode.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/dense_q4k_decode.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q4K_ONLY=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_q5k_decode.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q5K_ONLY=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_q3k_decode_dot.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_INT_DOT=1 -DQ36_Q3K_ONLY=1 -DQ36_ROWS=2 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_q4k_decode_dot.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_INT_DOT=1 -DQ36_Q4K_ONLY=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_q5k_decode_dot.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_INT_DOT=1 -DQ36_Q5K_ONLY=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_q6k_decode_dot.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_INT_DOT=1 -DQ36_Q6K_ONLY=1 -DQ36_ROWS=2 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_q5k_prefill.spv: vulkan/dense_kquant_decode.comp Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TOKENS=16 -DQ36_Q5K_ONLY=1 -DQ36_ROWS=4 -DQ36_PREFILL=1 -DQ36_I16=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_q4k_prefill.spv: vulkan/dense_kquant_decode.comp Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TOKENS=8 -DQ36_Q4K_ONLY=1 -DQ36_ROWS=4 -DQ36_PREFILL=1 -DQ36_I16=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_q6k_prefill.spv: vulkan/dense_kquant_decode.comp Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TOKENS=8 -DQ36_Q6K_ONLY=1 -DQ36_ROWS=4 -DQ36_PREFILL=1 -DQ36_I16=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/dense_iq4_nl_prefill.spv: vulkan/dense_iq4_xs_decode.comp Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_TOKENS=8 -DQ36_ROWS=4 -DQ36_PREFILL=1 -DQ36_I16=1 -DQ36_IQ4_NL=1 -DQ36_BOUNDS=0 -o $@ $<

vulkan/gdn_front_batch.spv: vulkan/gdn_front.comp vulkan/reference_math.glsl Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BATCH=1 -o $@ $<

vulkan/gdn_front_batch_bf16.spv: vulkan/gdn_front.comp vulkan/reference_math.glsl Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BATCH=1 -DQ36_BF16=1 -o $@ $<

vulkan/mtp_head_q5k_dot.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_INT_DOT=1 -DQ36_Q5K_ONLY=1 -DQ36_HEAD_MASK=1 -o $@ $<

vulkan/mtp_head_iq4_xs.spv: vulkan/dense_iq4_xs_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_HEAD_MASK=1 -DQ36_ROWS=2 -o $@ $<

vulkan/dense_q2k_decode.spv: vulkan/dense_kquant_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q2K_ONLY=1 -o $@ $<

vulkan/matmul_q8_0_f32b.spv: vulkan/matmul_q8_0_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q8_0_f32b_pair.spv: vulkan/matmul_q8_0_f32b_pair.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/shared_gate_up_decode.spv: vulkan/shared_gate_up_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/shared_down_tail_decode.spv: vulkan/shared_down_tail_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q8_0_mm_small.spv: vulkan/matmul_q8_0_mm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_SMALL=1 -o $@ $<

vulkan/matmul_q8_0_mm.spv: vulkan/matmul_q8_0_mm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q8_0_mm_f16.spv: vulkan/matmul_q8_0_mm_f16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q8_0_mm_f16_wide.spv: vulkan/matmul_q8_0_mm_f16_wide.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_f32_batch.spv: vulkan/matmul_f32_batch.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q8_0_mm_f16_wide128.spv: vulkan/matmul_q8_0_mm_f16_wide.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=128 -o $@ $<

vulkan/matmul_q8_0_mm_f16_out32.spv: vulkan/matmul_q8_0_mm_f16_out32.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q8_0_f32b_nx.spv: vulkan/matmul_q8_0_f32b_nx.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q8_0_verify_wave64.spv: vulkan/matmul_q8_0_verify.comp Makefile
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_WAVE64 $< -o $@

vulkan/matmul_q8_0_verify.spv: vulkan/matmul_q8_0_verify.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/moe_gate_up_f32b.spv: vulkan/moe_gate_up_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/moe_gate_up_decode.spv: vulkan/moe_gate_up_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/moe_down_q2k_f32b.spv: vulkan/moe_down_q2k_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/moe_down_q2k_decode_rows.spv: vulkan/moe_down_q2k_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_EXPERT_ROWS=1 -o $@ $<

vulkan/moe_down_q2k_sum_decode.spv: vulkan/moe_down_q2k_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/moe_gate_up_q4k_f32b.spv: vulkan/moe_gate_up_q4k_f32b.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/moe_down_q4k_sum_decode.spv: vulkan/moe_down_q4k_sum_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/moe_gate_up_gemm.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/moe_gate_up_gemm_bm128.spv: vulkan/moe_gate_up_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=128 -o $@ $<

vulkan/moe_down_gemm.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/moe_down_gemm_bm128.spv: vulkan/moe_down_gemm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BM=128 -o $@ $<

vulkan/delta_net_cols.spv: vulkan/delta_net_cols.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/delta_net_cols_f16.spv: vulkan/delta_net_cols.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STATE_F16=1 -o $@ $<

vulkan/delta_net_decode_reg.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/delta_net_decode_reg_f16.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STATE_F16=1 -o $@ $<

vulkan/delta_net_verify_reg_f16.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STATE_F16=1 -DQ36_MTP_VERIFY=1 -o $@ $<

vulkan/delta_net_verify_from.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STATE_SOURCE=1 -o $@ $<

vulkan/delta_net_verify_from_f16.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STATE_SOURCE=1 -DQ36_STATE_F16=1 -DQ36_MTP_VERIFY=1 -o $@ $<

vulkan/attn_decode_fused.spv: vulkan/attn_decode_fused.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/attn_decode_split.spv: vulkan/attn_decode_split.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/attn_decode_gqa6.spv: vulkan/attn_decode_gqa6.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/attn_decode_gqa6_q4.spv: vulkan/attn_decode_gqa6.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_K_Q4=1 -o $@ $<

vulkan/kv_store.spv vulkan/rms_norm_rope_kv_qwen.spv: vulkan/reference_math.glsl

vulkan/rms_norm_rope_kv_qwen_quant.spv: vulkan/kv_q4.glsl
vulkan/rms_norm_rope_kv_qwen_shuffle.spv: vulkan/rms_norm_rope_kv_qwen_quant.comp vulkan/kv_q4.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q4_SHUFFLE=1 -o $@ $<

vulkan/kv_store_q4_key.spv: vulkan/kv_store_quant.comp vulkan/kv_q4.glsl vulkan/kv_q4_search.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_KEYS=1 -o $@ $<

vulkan/kv_store_qwen4.spv: vulkan/kv_store_quant.comp vulkan/kv_store_q4_key.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_KEYS=1 -DQ36_QWEN4_KV=1 -o $@ $< || cp vulkan/kv_store_q4_key.spv $@

vulkan/attn_prefill_qtile.spv: vulkan/attn_prefill_qtile.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/attn_prefill_qtile1_gqa6.spv: vulkan/attn_prefill_qtile2.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QT=1 -DQ36_GQA_HEADS=6 -o $@ $<

vulkan/attn_prefill_qtile1_gqa6_q4.spv: vulkan/attn_prefill_qtile2.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QT=1 -DQ36_GQA_HEADS=6 -DQ36_K_Q4=1 -o $@ $<

vulkan/muse_q4_1.spv: vulkan/reference_math.glsl
vulkan/muse.spv vulkan/muse_gqa.spv vulkan/muse_decode.spv vulkan/muse_verify.spv: vulkan/muse_affine.glsl

vulkan/muse_verify.spv: vulkan/muse_decode.comp vulkan/muse_kv.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_MUSE_WAVES=4 -o $@ $<

vulkan/muse_gqa.spv vulkan/muse_decode.spv: vulkan/%.spv: vulkan/%.comp vulkan/muse_kv.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/attn_prefill_qtile2.spv: vulkan/attn_prefill_qtile2.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/attn_prefill_qtile2_gqa6.spv: vulkan/attn_prefill_qtile2.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_GQA_HEADS=6 -o $@ $<

# Vulkan is the default backend. CORE_OBJS holds the GPU engine; CPU_CORE_OBJS
# is the -DQ36_NO_GPU reference build selected by `make cpu`.
CORE_OBJS := q36_distributed.o q36_gpu_core.o q36_vulkan.o q36_image.o
METAL_CORE_OBJS := q36_distributed.o q36_gpu_core_metal.o q36_metal.o q36_image.o
CPU_CORE_OBJS := q36_distributed.o q36_cpu.o q36_image.o

.PHONY: test-quality all help cpu gpu vulkan vulkan-generic vulkan-bc250 metal q36-quality-score test test-metal test-metal-model test-qwen27b-metal-parity test-qwen27b-vulkan-parity test-qwen27b-llama-parity test-quick test-all test-unit test-vulkan test-streaming test-mtp test-model test-session-batch test-server-live test-server-live-metal test-server-live-metal-ssd test-server-batching test-server-batching-metal test-server-batching-metal-ssd test-release release-build-check release-build-check-metal benchmark-gate benchmark-session-batch benchmark-qwen27b benchmark-qwen27b-gate benchmark-qwen27b-metal-gate benchmark-qwen27b-vulkan benchmark-qwen27b-metal benchmark-qwen27b-llama test-reference test-reference-local test-vectors-local reference-openrouter test-llama test-llama-long test-llama-batch test-llama-all clean

all: q36 q36-server q36-bench q36-agent q36-eval q36_test

help:
	@echo "Q36 build targets:"
	@echo "  make              Build generic Vulkan with automatic BC-250 fast-path selection (default)"
	@echo "  make vulkan-generic  Build generic Vulkan for runtime capability detection"
	@echo "  make vulkan-bc250    Build Vulkan and require an AMD BC-250 at runtime"
	@echo "  make metal        Build the same binaries with the Metal backend (macOS)"
	@echo "  make test-metal   Build Metal and run its model-independent unit and kernel tests"
	@echo "  make test-metal-model  Run Metal model, parity, streaming, and state tests"
	@echo "  make test-qwen27b-metal-parity  Run short CPU/Metal parity for the GSQ-RCO 27B model"
	@echo "  make test-qwen27b-vulkan-parity  Run short CPU/Vulkan parity for the GSQ-RCO 27B model"
	@echo "  make test-qwen27b-llama-parity  Run short llama.cpp/CPU parity for the GSQ-RCO 27B model"
	@echo "  make cpu          Build CPU-only ./q36, ./q36-server, ./q36-bench, ./q36-agent, ./q36-eval, and ./q36_test"
	@echo "  make q36-quality-score  Build the OpenRouter/Q36 local scorer"
	@echo "  make test         Build and run tests"
	@echo "  make test-steering  Test per-session steering and activation captures on the 27B model"
	@echo "  make test-qwen4-steering  Test Qwen4 steering, injection, fade and MTP"
	@echo "  make test-muse-steering  Test Muse steering and activation captures"
	@echo "  make test-inkling-steering  Test steering and activation captures on Inkling 2 Mini"
	@echo "  make test-steering-agent  Test agent tools and cache isolation with the trained 27B direction"
	@echo "  make test-steering-security  Test a local SQL-injection audit, repair, and regression test"
	@echo "  make test-steering-server  Test HTTP, streaming, tools, and steering disk-cache separation"
	@echo "  make steering-probe  Build the refusal-vector probability and KL validator"
	@echo "  make test-release Run the complete model, Vulkan, reference, streaming, benchmark, and build gates"
	@echo "  make benchmark-session-batch  Benchmark old, 1/2/4/8-slot, and ordered-fallback server decode"
	@echo "  make speed-bench/session_concurrency_bench  Build the session concurrency benchmark"
	@echo "  make benchmark-qwen27b  Benchmark q36 at 128, 2048, and 4096 prompt tokens, then llama.cpp at its fitting context"
	@echo "  make benchmark-qwen27b-gate  Quick 128/2048 comparison gate with 32 decode tokens"
	@echo "  make benchmark-qwen27b-metal-gate  Quick Metal 128/2048 gate with 32 decode tokens"
	@echo "  make test-reference       Compare Q36 CPU against tracked llama.cpp results"
	@echo "  make test-reference-local Compare Q36 CPU against ignored local results"
	@echo "  make test-vectors-local   Capture ignored local llama.cpp results"
	@echo "  make reference-openrouter Capture ignored official API results"
	@echo "  make test-llama           Build optional live CPU-vs-llama.cpp tests"
	@echo "  make clean        Remove build outputs"

gpu: vulkan-generic

vulkan: vulkan-generic

vulkan-generic:
	$(MAKE) -B all VULKAN_CFLAGS=

vulkan-bc250:
	$(MAKE) -B all VULKAN_CFLAGS=-DQ36_VULKAN_REQUIRE_BC250

metal: q36_cli_metal.o q36_server.o q36_bench.o q36_agent.o q36_eval.o q36_eval_cases.o q36_help.o q36_kvstore.o q36_ssd.o q36_prompt_prefix.o q36_web.o linenoise.o rax.o q36_test_metal.o q36_gpu_core_metal_test.o $(METAL_CORE_OBJS)
	$(CC) $(METAL_LDFLAGS) -o q36 q36_cli_metal.o q36_ssd.o q36_prompt_prefix.o linenoise.o $(METAL_CORE_OBJS) $(METAL_LDLIBS)
	$(CC) $(METAL_LDFLAGS) -o q36-server q36_server.o rax.o q36_ssd.o q36_prompt_prefix.o $(METAL_CORE_OBJS) $(METAL_LDLIBS)
	$(CC) $(METAL_LDFLAGS) -o q36-bench q36_bench.o q36_ssd.o q36_prompt_prefix.o $(METAL_CORE_OBJS) $(METAL_LDLIBS)
	$(CC) $(METAL_LDFLAGS) -o q36-agent q36_agent.o q36_help.o q36_kvstore.o q36_ssd.o q36_prompt_prefix.o q36_web.o linenoise.o $(METAL_CORE_OBJS) $(METAL_LDLIBS) $(AGENT_CURL_LIBS)
	$(CC) $(METAL_LDFLAGS) -o q36-eval q36_eval.o q36_eval_cases.o q36_help.o q36_ssd.o q36_prompt_prefix.o $(METAL_CORE_OBJS) $(METAL_LDLIBS)
	$(CC) $(METAL_LDFLAGS) -o q36_test q36_test_metal.o rax.o q36_ssd.o q36_prompt_prefix.o q36_image.o q36_gpu_core_metal_test.o q36_metal.o $(METAL_LDLIBS)

q36: q36_cli.o q36_ssd.o q36_prompt_prefix.o linenoise.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ q36_cli.o q36_ssd.o q36_prompt_prefix.o linenoise.o $(CORE_OBJS) $(GPU_LDLIBS)

q36-server: q36_server.o rax.o q36_ssd.o q36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ q36_server.o rax.o q36_ssd.o q36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

q36-bench: q36_bench.o q36_ssd.o q36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ q36_bench.o q36_ssd.o q36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

speed-bench/session_concurrency_bench: speed-bench/session_concurrency_bench.c q36.h q36_gpu.h q36_ssd.o q36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -I. -o $@ $< q36_ssd.o q36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

q36-agent: q36_agent.o q36_help.o q36_kvstore.o q36_ssd.o q36_prompt_prefix.o q36_web.o linenoise.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ q36_agent.o q36_help.o q36_kvstore.o q36_ssd.o q36_prompt_prefix.o q36_web.o linenoise.o $(CORE_OBJS) $(GPU_LDLIBS) $(AGENT_CURL_LIBS)

q36-eval: q36_eval.o q36_eval_cases.o q36_help.o q36_ssd.o q36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ q36_eval.o q36_eval_cases.o q36_help.o q36_ssd.o q36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

q36_test: q36_test.o rax.o q36_ssd.o q36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ q36_test.o rax.o q36_ssd.o q36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

q36-quality-score: gguf-tools/quality-testing/score_openrouter

gguf-tools/quality-testing/score_openrouter: gguf-tools/quality-testing/score_openrouter.o q36_ssd.o q36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -I. -o $@ gguf-tools/quality-testing/score_openrouter.o q36_ssd.o q36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

# `make cpu` rebuilds the same binary names from the -DQ36_NO_GPU objects.
cpu: q36_cli_cpu.o linenoise_cpu.o q36_server_cpu.o rax_cpu.o q36_bench_cpu.o q36_agent_cpu.o q36_eval_cpu.o q36_eval_cases.o q36_help_cpu.o q36_kvstore_cpu.o q36_ssd_cpu.o q36_prompt_prefix.o q36_web_cpu.o q36_test_cpu.o $(CPU_CORE_OBJS)
	$(CC) $(CPU_CFLAGS) -o q36 q36_cli_cpu.o q36_ssd_cpu.o q36_prompt_prefix.o linenoise_cpu.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CPU_CFLAGS) -o q36-server q36_server_cpu.o rax_cpu.o q36_ssd_cpu.o q36_prompt_prefix.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CPU_CFLAGS) -o q36-bench q36_bench_cpu.o q36_ssd_cpu.o q36_prompt_prefix.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CPU_CFLAGS) -o q36-agent q36_agent_cpu.o q36_help_cpu.o q36_kvstore_cpu.o q36_ssd_cpu.o q36_prompt_prefix.o q36_web_cpu.o linenoise_cpu.o $(CPU_CORE_OBJS) $(LDLIBS) $(AGENT_CURL_LIBS)
	$(CC) $(CPU_CFLAGS) -o q36-eval q36_eval_cpu.o q36_eval_cases.o q36_help_cpu.o q36_ssd_cpu.o q36_prompt_prefix.o $(CPU_CORE_OBJS) $(LDLIBS)
	$(CC) $(CPU_CFLAGS) -o q36_test q36_test_cpu.o rax_cpu.o q36_ssd_cpu.o q36_prompt_prefix.o $(CPU_CORE_OBJS) $(LDLIBS)

# --- GPU (default) objects ---
# q36.c also contains the CPU oracle; preserve its rounding in GPU builds.
q36_gpu_core.o q36_gpu_core_metal.o q36_gpu_core_metal_test.o q36_cpu.o: \
	q36_inkling_model.inc q36_inkling.inc q36_inkling_gpu.inc q36_inkling_dspark.inc q36_bpe_unicode.inc

q36_gpu_core.o: q36.c q36.h q36_mtp.h q36_image.h q36_gpu.h q36_quant.h q36_ssd.h q36_iq_tables.h q36_iq3s_grid_values.inc q36_streaming_hotlist.inc
	$(CC) $(filter-out -ffast-math,$(GPU_CFLAGS)) -c -o $@ q36.c

q36_gpu_core_metal.o: q36.c q36.h q36_mtp.h q36_image.h q36_gpu.h q36_quant.h q36_ssd.h q36_iq_tables.h q36_iq3s_grid_values.inc q36_streaming_hotlist.inc
	$(CC) $(filter-out -ffast-math,$(GPU_CFLAGS)) -DQ36_METAL -c -o $@ q36.c

q36_gpu_core_metal_test.o: q36.c q36.h q36_mtp.h q36_gpu.h q36_quant.h q36_ssd.h q36_iq_tables.h q36_iq3s_grid_values.inc q36_streaming_hotlist.inc
	$(CC) $(filter-out -ffast-math,$(GPU_CFLAGS)) -DQ36_METAL -DQ36_METAL_TEST_COMPAT -c -o $@ q36.c

q36_cli_metal.o: q36_prompt_prefix.h q36_cli.c q36.h q36_ssd.h linenoise.h
	$(CC) $(GPU_CFLAGS) -DQ36_METAL -c -o $@ q36_cli.c

q36_vulkan.o: q36_vulkan.c q36_gpu.h q36_quant.h q36_iq2_tables_vulkan.inc q36_iq_tables.h q36_iq3s_grid_values.inc $(VULKAN_SHADERS)
	$(CC) $(GPU_CFLAGS) $(VULKAN_CFLAGS) -c -o $@ q36_vulkan.c

q36_metal.o: q36_metal.m q36_gpu.h q36_quant.h q36_ssd.h $(METAL_SRCS)
	$(CC) $(GPU_CFLAGS) -fobjc-arc -c -o $@ q36_metal.m

q36_cli.o: q36_prompt_prefix.h q36_cli.c q36.h q36_ssd.h linenoise.h
	$(CC) $(GPU_CFLAGS) -c -o $@ q36_cli.c

q36_server.o: q36_server.c q36.h q36_kvstore.h rax.h q36_tool_text.h q36_tool_json.h
	$(CC) $(GPU_CFLAGS) -c -o $@ q36_server.c

q36_bench.o: q36_bench.c q36.h
	$(CC) $(GPU_CFLAGS) -c -o $@ q36_bench.c

q36_agent.o: q36_prompt_prefix.h q36_agent.c q36.h q36_help.h q36_kvstore.h q36_ssd.h q36_web.h linenoise.h q36_tool_text.h q36_tool_json.h q36_agent_api.h q36_image.h
	$(CC) $(GPU_CFLAGS) $(AGENT_API_FLAGS) -c -o $@ q36_agent.c

q36_eval.o: q36_eval_cases.h q36_eval.c q36.h q36_help.h q36_ssd.h
	$(CC) $(GPU_CFLAGS) -c -o $@ q36_eval.c

q36_help.o: q36_help.c q36_help.h q36.h
	$(CC) $(GPU_CFLAGS) -c -o $@ q36_help.c

q36_kvstore.o: q36_kvstore.c q36_kvstore.h q36.h
	$(CC) $(GPU_CFLAGS) -c -o $@ q36_kvstore.c

q36_ssd.o: q36_ssd.c q36_ssd.h
	$(CC) $(GPU_CFLAGS) -c -o $@ q36_ssd.c

q36_web.o: q36_web.c q36_web.h
	$(CC) $(GPU_CFLAGS) -c -o $@ q36_web.c

q36_test.o: tests/q36_test.c q36_server.c q36.h q36_kvstore.h q36_image.h q36_mtp.h rax.h q36_gpu.h q36_tool_text.h q36_tool_json.h
	$(CC) $(GPU_CFLAGS) -Wno-unused-function -c -o $@ tests/q36_test.c

q36_test_metal.o: tests/q36_test.c q36_server.c q36.h q36_kvstore.h q36_image.h q36_mtp.h rax.h q36_gpu.h q36_tool_text.h q36_tool_json.h
	$(CC) $(GPU_CFLAGS) -DQ36_METAL -Wno-unused-function -c -o $@ tests/q36_test.c

gguf-tools/quality-testing/score_openrouter.o: gguf-tools/quality-testing/score_openrouter.c q36.h q36_ssd.h q36_prompt_prefix.h
	$(CC) $(GPU_CFLAGS) -I. -c -o $@ gguf-tools/quality-testing/score_openrouter.c

linenoise.o: linenoise.c linenoise.h
	$(CC) $(GPU_CFLAGS) -c -o $@ linenoise.c

rax.o: rax.c rax.h rax_malloc.h
	$(CC) $(GPU_CFLAGS) -c -o $@ rax.c

vulkan/quant_matvec.spv vulkan/quant_matvec_dot.spv vulkan/quant_matmul_tile.spv vulkan/tensor_ops.spv: vulkan/expf.glsl
vulkan/tensor_ops.spv: vulkan/reference_math.glsl vulkan/kv_q4_search.glsl
# Older SPIR-V tools can use the equivalent multiply-add shader.
vulkan/tensor_ops_fma.spv: vulkan/tensor_ops.comp vulkan/expf.glsl vulkan/reference_math.glsl vulkan/tensor_ops.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_FMA=1 -o $@ $< || cp vulkan/tensor_ops.spv $@
vulkan/inkling_situ_i16.spv: vulkan/tensor_ops.comp vulkan/expf.glsl vulkan/reference_math.glsl vulkan/tensor_ops_fma.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_FMA=1 -DINK_SITU_I16=1 -o $@ $< || cp vulkan/tensor_ops_fma.spv $@
vulkan/quant_matvec_fma.spv: vulkan/quant_matvec.comp vulkan/quant_matvec_dot.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -o $@ $< || cp vulkan/quant_matvec_dot.spv $@
vulkan/qwen4_k_routed_tile.spv: vulkan/quant_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DQ36_QWEN4_ROUTED_TILE=1 -o $@ $<

vulkan/quant_matvec_qwen4_routed_pair.spv: vulkan/quant_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DQ36_QWEN4_ROUTED_PAIR=1 -o $@ $<
vulkan/quant_matvec_iq.spv: vulkan/quant_matvec.comp vulkan/quant_matvec_dot.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DINK_IQ_DECODE=1 -o $@ $< || cp vulkan/quant_matvec_dot.spv $@
vulkan/inkling_expert_verify.spv: vulkan/quant_matvec.comp vulkan/quant_matvec_iq.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DINK_IQ_DECODE=1 -DINK_EXPERT_PAIRS=1 -o $@ $< || cp vulkan/quant_matvec_iq.spv $@
vulkan/quant_matmul_tile_fma.spv: vulkan/quant_matvec.comp vulkan/quant_matmul_tile.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_TILE=1 -DINK_FMA=1 -o $@ $< || cp vulkan/quant_matmul_tile.spv $@
vulkan/quant_matmul_tile_half.spv: vulkan/quant_matvec.comp vulkan/quant_matmul_tile_fma.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_TILE=1 -DINK_FMA=1 -DINK_HALF_WEIGHT=1 -o $@ $< || cp vulkan/quant_matmul_tile_fma.spv $@
vulkan/quant_matmul_tile_min.spv: vulkan/quant_matvec.comp vulkan/quant_matmul_tile_fma.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_TILE=1 -DINK_FMA=1 -DINK_MIN_TILE=1 -o $@ $< || cp vulkan/quant_matmul_tile_fma.spv $@
vulkan/quant_matvec_i16_tile.spv: vulkan/quant_matvec.comp vulkan/quant_matmul_tile_fma.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_TILE=1 -DINK_FMA=1 -DINK_IQ_TILE_I16=1 -o $@ $< || cp vulkan/quant_matmul_tile_fma.spv $@
vulkan/quant_matmul_tile.spv: vulkan/quant_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_TILE=1 -o $@ $<
vulkan/quant_matvec_dot.spv: vulkan/quant_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -o $@ $<

vulkan/nemochonk.spv vulkan/nemochonk_select.spv: vulkan/%.spv: vulkan/%.comp vulkan/reference_math.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/nemochonk_route.spv: vulkan/nemochonk_route.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/nemochonk_mm.spv: vulkan/nemochonk_mm.comp vulkan/quant_matvec_dot.spv
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $< || cp vulkan/quant_matvec_dot.spv $@

vulkan/nemochonk_pair.spv: vulkan/nemochonk_pair.comp vulkan/nemochonk_mm.spv
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $< || cp vulkan/nemochonk_mm.spv $@

vulkan/nemochonk_act_q8.spv: vulkan/quantize_q8_k.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_NC_ACT=1 -o $@ $<

vulkan/nemochonk_expert.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_INT_DOT=1 -DQ36_NC -o $@ $<

vulkan/%.spv: vulkan/%.comp
	$(GLSLC) -O -o $@ $<

vulkan/inkling_dspark.spv vulkan/muse_dflash.spv: vulkan/%.spv: vulkan/%.comp vulkan/draft_attention.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/q8_matmul_verify.spv: vulkan/q8_matmul.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_FMA=1 -o $@ $< || $(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/stream_bf16.spv: vulkan/stream_bf16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/stream_q2_0.spv: vulkan/stream_q2_0.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/stream_q8_dot.spv: vulkan/stream_q8_dot.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/add_rms_norm_q8_k.spv: vulkan/add_rms_norm.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_Q8=1 -o $@ $<

vulkan/add_rms_norm_partial.spv: vulkan/rms_norm_partial.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ADD=1 -o $@ $<

vulkan/rms_norm_finish.spv: vulkan/rms_norm_finish.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/rms_norm_finish_q8_k.spv: vulkan/rms_norm_finish_q8_k.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/gdn_front.spv: vulkan/gdn_front.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/gdn_front_bf16.spv: vulkan/gdn_front.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BF16=1 -o $@ $<

vulkan/matmul_f32_fast.spv: vulkan/matmul_f32_fast.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_bf16.spv: vulkan/matmul_f16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BF16=1 -o $@ $<

vulkan/matmul_bf16_fast.spv: vulkan/matmul_f32_fast.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BF16=1 -o $@ $<

vulkan/matmul_q8_0.spv: vulkan/matmul_q8_0.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q5k_mmq_fast.spv: vulkan/matmul_q5k_mmq_fast.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q6k_mmq_fast.spv: vulkan/matmul_q6k_mmq_fast.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q5k_mmq.spv: vulkan/matmul_q5k_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/matmul_q6k_mmq.spv: vulkan/matmul_q6k_mmq.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

# --- CPU-only objects (-DQ36_NO_GPU) ---
q36_cpu.o: q36.c q36.h q36_mtp.h q36_image.h q36_gpu.h q36_quant.h q36_ssd.h q36_iq_tables.h q36_iq3s_grid_values.inc q36_streaming_hotlist.inc
	$(CC) $(CPU_CFLAGS) -c -o $@ q36.c

q36_image.o: q36_image.c q36_image.h third_party/iris/jpeg.h third_party/iris/png.h
	$(CC) $(GPU_CFLAGS) -c -o $@ q36_image.c

q36_cli_cpu.o: q36_prompt_prefix.h q36_cli.c q36.h q36_ssd.h linenoise.h
	$(CC) $(CPU_CFLAGS) -c -o $@ q36_cli.c

q36_server_cpu.o: q36_server.c q36.h q36_kvstore.h rax.h q36_tool_text.h q36_tool_json.h
	$(CC) $(CPU_CFLAGS) -c -o $@ q36_server.c

q36_bench_cpu.o: q36_bench.c q36.h
	$(CC) $(CPU_CFLAGS) -c -o $@ q36_bench.c

q36_agent_cpu.o: q36_prompt_prefix.h q36_agent.c q36.h q36_help.h q36_kvstore.h q36_ssd.h q36_web.h linenoise.h q36_tool_text.h q36_tool_json.h q36_agent_api.h q36_image.h
	$(CC) $(CPU_CFLAGS) $(AGENT_API_FLAGS) -c -o $@ q36_agent.c

q36_eval_cpu.o: q36_eval_cases.h q36_eval.c q36.h q36_help.h q36_ssd.h
	$(CC) $(CPU_CFLAGS) -c -o $@ q36_eval.c

q36_help_cpu.o: q36_help.c q36_help.h q36.h
	$(CC) $(CPU_CFLAGS) -c -o $@ q36_help.c

q36_kvstore_cpu.o: q36_kvstore.c q36_kvstore.h q36.h
	$(CC) $(CPU_CFLAGS) -c -o $@ q36_kvstore.c

q36_ssd_cpu.o: q36_ssd.c q36_ssd.h
	$(CC) $(CPU_CFLAGS) -c -o $@ q36_ssd.c

q36_web_cpu.o: q36_web.c q36_web.h
	$(CC) $(CPU_CFLAGS) -c -o $@ q36_web.c

q36_test_cpu.o: tests/q36_test.c q36_server.c q36.h q36_kvstore.h q36_image.h q36_mtp.h rax.h q36_tool_text.h q36_tool_json.h
	$(CC) $(CPU_CFLAGS) -Wno-unused-function -c -o $@ tests/q36_test.c

q36_sampling_test_core.o: q36.c q36.h q36_mtp.h q36_gpu.h q36_quant.h q36_ssd.h q36_iq_tables.h q36_iq3s_grid_values.inc q36_streaming_hotlist.inc
	$(CC) $(CPU_CFLAGS) -Wno-unused-function -DQ36_TEST_HOOKS -c -o $@ q36.c

tests/test_sampling.o: tests/test_sampling.c q36.h
	$(CC) $(CPU_CFLAGS) -DQ36_TEST_HOOKS -I. -c -o $@ $<

$(SAMPLING_TEST): tests/test_sampling.o q36_sampling_test_core.o q36_ssd_cpu.o q36_prompt_prefix.o q36_image.o q36_distributed.o
	$(CC) $(LDFLAGS) $(DARWIN_MIN_FLAG) -o $@ $^ $(LDLIBS)

linenoise_cpu.o: linenoise.c linenoise.h
	$(CC) $(CPU_CFLAGS) -c -o $@ linenoise.c

rax_cpu.o: rax.c rax.h rax_malloc.h
	$(CC) $(CPU_CFLAGS) -c -o $@ rax.c

# Some glslang versions return success even when --spirv-val reports an
# invalid specialization expression. Validate the shared prefill shaders directly.
.PHONY: test-tensor-ops
test-tensor-ops: vulkan/muse_vision_mm.spv vulkan/muse_vision_attn.spv vulkan/tensor_ops.spv vulkan/tensor_ops_fma.spv vulkan/inkling_situ_i16.spv vulkan/nemochonk.spv vulkan/nemochonk_select.spv vulkan/nemochonk_route.spv vulkan/nemochonk_act_q8.spv vulkan/nemochonk_mm.spv vulkan/nemochonk_pair.spv vulkan/nemochonk_expert.spv
	@if command -v spirv-val >/dev/null; then \
		for shader in $^; do echo "Validating $$shader"; spirv-val --target-env vulkan1.1 "$$shader" || exit 1; done; \
	else echo "test-tensor-ops: SKIP (spirv-val not installed)"; fi

test: all q36_agent_test $(SAMPLING_TEST) test-quality test-distributed test-qwen4 test-nemochonk test-ssd-prefetch test-download test-tensor-ops
	$(MAKE) -C gguf-tools test
	./q36-eval --self-test-extractors
	./q36_agent_test
	python3 tests/test_agent_password.py ./q36_agent_test
	python3 tests/test_agent_terminal.py ./q36_agent_test
	./tests/test_sampling
	./q36_test --mtp-lookup --quant-primitives --jpeg --muse-image --routed-q4-quants --ssd-cache-shrink --qwen-tool-call-format --vector-fixtures --server

.PHONY: test-agent-api
test-agent-api: q36-agent
	python3 tests/test_agent_api.py

.PHONY: test-download
test-download:
	sh -n download_model.sh
	python3 tests/test_download_model.py

test-quick: test

.PHONY: test-steering
test-steering: all
	./q36_test --steering-sessions --model $(QWEN27B_MODEL)
	python3 tests/test_directional_steering.py --model $(QWEN27B_MODEL)

.PHONY: test-qwen4-steering
test-qwen4-steering: q36 q36_test
	./q36_test --steering-sessions --model "$(QWEN4_MODEL)"
	python3 tests/test_qwen4_steering.py "$(QWEN4_MODEL)"

.PHONY: test-muse-steering
test-muse-steering: q36 q36_test
	./q36_test --steering-sessions --model "$(MUSE_MODEL)"
	python3 tests/test_directional_steering.py --backend vulkan --profile muse-glimmer-1.5 --model "$(MUSE_MODEL)"

.PHONY: test-inkling-steering
test-inkling-steering: q36 q36_test
	./q36_test --steering-sessions --model "$(INKLING_MODEL)"
	python3 tests/test_directional_steering.py --backend vulkan --profile inkling-2-mini --model "$(INKLING_MODEL)"

.PHONY: test-steering-agent
test-steering-agent: all
	python3 tests/test_agent_steering.py --model $(QWEN27B_MODEL) --include-aggressive

.PHONY: test-steering-security
test-steering-security: all
	python3 tests/test_agent_security.py --model $(QWEN27B_MODEL)

.PHONY: test-steering-server
test-steering-server: all
	python3 tests/test_server_steering.py --model $(QWEN27B_MODEL)

ifeq ($(UNAME_S),Darwin)
STEERING_CORE = $(METAL_CORE_OBJS)
STEERING_LIBS = $(METAL_LDLIBS)
else
STEERING_CORE = $(CORE_OBJS)
STEERING_LIBS = $(GPU_LDLIBS)
endif

.PHONY: steering-probe
steering-probe: dir-steering/tools/probe

dir-steering/tools/probe: dir-steering/tools/probe.c q36.h q36_ssd.o q36_prompt_prefix.o $(STEERING_CORE)
	$(CC) $(filter-out -ffast-math,$(GPU_CFLAGS)) -o $@ dir-steering/tools/probe.c q36_ssd.o q36_prompt_prefix.o $(STEERING_CORE) $(STEERING_LIBS)

test-unit: test

test-metal: metal q36_agent_test_metal $(SAMPLING_TEST)
	./q36-eval --self-test-extractors
	./q36_agent_test_metal
	python3 tests/test_agent_password.py ./q36_agent_test_metal
	./tests/test_sampling
	./q36_test --quant-primitives --ssd-cache-shrink --qwen-tool-call-format --vector-fixtures --server
	./q36_test --vulkan-kernels

test-metal-model: metal
	@echo "=== Metal model-dependent tests (requires q36moe.gguf) ==="
	./q36_test --tool-call-quality --qwen-tool-call-quality --thinking-generation --kv-cache-save-restore --session-sync-resume --gpu-cpu-parity --vulkan-fusion-parity --ssd-streaming-parity --mtp-verifier

.PHONY: test-nemochonk-llama-parity
test-nemochonk-llama-parity: q36_llama_test
	@test -r "$(NEMOCHONK_MODEL)"
	Q36_TEST_REQUIRE_BACKEND=1 Q36_TEST_THREADS=12 ./q36_llama_test --llama-parity-seq --model "$(NEMOCHONK_MODEL)" --case nemochonk_,short

.PHONY: test-muse-llama-parity test-muse-vulkan-parity
test-muse-llama-parity: q36_llama_test
	@test -r "$(MUSE_MODEL)"
	Q36_TEST_REQUIRE_BACKEND=1 Q36_TEST_THREADS=16 ./q36_llama_test --llama-parity-seq --model "$(MUSE_MODEL)" --case short,muse_

test-muse-vulkan-parity: q36_test
	@test -r "$(MUSE_MODEL)"
	Q36_TEST_VK_CACHE_TYPE_K=$${Q36_TEST_VK_CACHE_TYPE_K:-f16} Q36_TEST_VK_CACHE_TYPE_V=$${Q36_TEST_VK_CACHE_TYPE_V:-f16} \
	Q36_TEST_REQUIRE_BACKEND=1 Q36_TEST_THREADS=16 ./q36_test --vulkan-cpu-parity --model "$(MUSE_MODEL)" --case short,muse_

.PHONY: test-inkling-llama-parity test-inkling-vulkan-parity test-inkling-kv-parity
test-inkling-llama-parity: q36_llama_test
	@test -r "$(INKLING_MODEL)"
	Q36_TEST_REQUIRE_BACKEND=1 Q36_TEST_THREADS=16 ./q36_llama_test --llama-parity-seq --model "$(INKLING_MODEL)" --case short

test-inkling-vulkan-parity: q36_test
	@test -r "$(INKLING_MODEL)"
	Q36_TEST_VK_CACHE_TYPE_K=$${Q36_TEST_VK_CACHE_TYPE_K:-f16} Q36_TEST_VK_CACHE_TYPE_V=$${Q36_TEST_VK_CACHE_TYPE_V:-f16} \
	Q36_TEST_REQUIRE_BACKEND=1 Q36_TEST_THREADS=16 ./q36_test --vulkan-cpu-parity --model "$(INKLING_MODEL)" --case short

.PHONY: test-inkling-dspark
test-inkling-dspark: q36_test
	@test -r "$(INKLING_MODEL)" && test -r "$(INKLING_DSPARK)"
	Q36_TEST_MTP="$(INKLING_DSPARK)" Q36_TEST_MTP_DRAFT=8 Q36_TEST_MTP_TOKENS=32 \
	Q36_TEST_MTP_COMPACT=1 Q36_TEST_THREADS=16 ./q36_test --model "$(INKLING_MODEL)" --mtp-verifier --mtp-opportunistic

test-inkling-kv-parity: test-inkling-vulkan-parity
	@set -e; for pair in q8_0/q8_0 q8_0/q4_0 q4_0/q4_0; do \
		k=$${pair%/*}; v=$${pair#*/}; \
		echo "Inkling CPU/Vulkan KV $$pair"; \
		Q36_TEST_REF_CACHE_TYPE_K=$$k Q36_TEST_REF_CACHE_TYPE_V=$$v \
		Q36_TEST_VK_CACHE_TYPE_K=$$k Q36_TEST_VK_CACHE_TYPE_V=$$v \
		$(MAKE) test-inkling-vulkan-parity; \
	done

test-qwen27b-metal-parity: metal
	./q36_test --dense-quant-model-rows --gpu-cpu-parity --model $(QWEN27B_MODEL) --case short

test-qwen27b-vulkan-parity: q36_test
	Q36_TEST_THREADS=16 ./q36_test --vulkan-cpu-parity --model $(QWEN27B_MODEL) --case short

.PHONY: test-qwen4-vulkan-parity test-qwen4-kv-parity test-qwen4-llama-parity
test-qwen4-vulkan-parity: q36_test
	Q36_TEST_REF_CACHE_TYPE_K=f16 Q36_TEST_REF_CACHE_TYPE_V=f16 \
	Q36_TEST_VK_CACHE_TYPE_K=$${Q36_TEST_VK_CACHE_TYPE_K:-f16} Q36_TEST_VK_CACHE_TYPE_V=$${Q36_TEST_VK_CACHE_TYPE_V:-f16} \
	Q36_TEST_REQUIRE_BACKEND=1 Q36_TEST_THREADS=16 ./q36_test --vulkan-cpu-parity --model "$(QWEN4_MODEL)" --case short

test-qwen4-kv-parity: q36_test
	@rc=0; for pair in f16/f16 q8_0/q8_0 q8_0/q4_0 q4_0/q4_0; do \
		echo "Qwen4 CPU f16/f16 vs Vulkan $$pair"; \
		Q36_TEST_VK_CACHE_TYPE_K=$${pair%/*} Q36_TEST_VK_CACHE_TYPE_V=$${pair#*/} \
		$(MAKE) test-qwen4-vulkan-parity || rc=1; \
	done; exit $$rc

test-qwen4-llama-parity: q36_llama_test
	@test -f "$(QWEN4_MODEL)"
	Q36_TEST_REQUIRE_BACKEND=1 Q36_TEST_THREADS=16 ./q36_llama_test --llama-parity-seq --model "$(QWEN4_MODEL)" --case short

test-qwen27b-llama-parity: q36_llama_test
	Q36_TEST_THREADS=16 ./q36_llama_test --llama-parity-seq --model $(QWEN27B_MODEL) --case short

test-vulkan: q36_test test-tensor-ops
	./q36_test --vulkan-kernels

test-streaming: q36_test
	./q36_test --ssd-streaming-parity

test-mtp: q36_test
	./q36_test --mtp-verifier

test-all: test test-vulkan

test-model: q36_test
	@echo "=== Model-dependent tests (requires q36moe.gguf) ==="
	./q36_test --tool-call-quality --qwen-tool-call-quality --thinking-generation --kv-cache-save-restore --session-sync-resume --gpu-cpu-parity --vulkan-fusion-parity --vulkan-queue-parity --mtp-verifier

test-session-batch: q36_test
	./q36_test --vulkan-session-batch
	Q36_TEST_BATCH_KV=f16 ./q36_test --vulkan-session-batch
	Q36_TEST_BATCH_KV=ssd ./q36_test --vulkan-session-batch

test-server-live: q36-server
	./tests/server_live_smoke.sh

test-server-live-metal: metal
	./tests/server_live_smoke.sh --metal

test-server-live-metal-ssd: metal
	./tests/server_live_smoke.sh --metal --ssd-streaming

test-server-batching: q36-server
	./tests/server_batching.sh

test-server-batching-metal: metal
	./tests/server_batching.sh --metal

test-server-batching-metal-ssd: metal
	./tests/server_batching.sh --metal --ssd-streaming

benchmark-session-batch: q36-server
	./tests/benchmark_server_batching.sh

benchmark-gate: q36-bench
	./tests/release_bench_gate.sh

benchmark-qwen27b: benchmark-qwen27b-vulkan benchmark-qwen27b-llama

benchmark-qwen27b-gate: q36-bench
	./q36-bench --vulkan -m $(QWEN27B_MODEL) --prompt-file $(QWEN27B_PROMPT) --ctx-start 128 --ctx-max 128 --ctx-alloc 512 --prefill-chunk 128 --gen-tokens $(QWEN27B_GATE_GEN)
	./q36-bench --vulkan -m $(QWEN27B_MODEL) --prompt-file $(QWEN27B_PROMPT) --ctx-start 2048 --ctx-max 2048 --ctx-alloc 2304 --gen-tokens $(QWEN27B_GATE_GEN)

benchmark-qwen27b-metal-gate: metal
	./q36-bench --metal -m $(QWEN27B_MODEL) --prompt-file $(QWEN27B_PROMPT) --ctx-start 128 --ctx-max 128 --ctx-alloc 512 --prefill-chunk 128 --gen-tokens $(QWEN27B_GATE_GEN)
	./q36-bench --metal -m $(QWEN27B_MODEL) --prompt-file $(QWEN27B_PROMPT) --ctx-start 2048 --ctx-max 2048 --ctx-alloc 2304 --gen-tokens $(QWEN27B_GATE_GEN)

benchmark-qwen27b-vulkan: q36-bench
	./q36-bench --vulkan -m $(QWEN27B_MODEL) --prompt-file $(QWEN27B_PROMPT) --ctx-start 128 --ctx-max 128 --ctx-alloc 512 --prefill-chunk 128 --gen-tokens $(QWEN27B_GEN)
	./q36-bench --vulkan -m $(QWEN27B_MODEL) --prompt-file $(QWEN27B_PROMPT) --ctx-start 2048 --ctx-max 2048 --ctx-alloc 2304 --gen-tokens $(QWEN27B_GEN)
	./q36-bench --vulkan -m $(QWEN27B_MODEL) --prompt-file $(QWEN27B_PROMPT) --ctx-start 4096 --ctx-max 4096 --ctx-alloc 4352 --gen-tokens $(QWEN27B_GEN)

benchmark-qwen27b-metal: metal
	./q36-bench --metal -m $(QWEN27B_MODEL) --prompt-file $(QWEN27B_PROMPT) --ctx-start 128 --ctx-max 128 --ctx-alloc 512 --prefill-chunk 128 --gen-tokens $(QWEN27B_GEN)
	./q36-bench --metal -m $(QWEN27B_MODEL) --prompt-file $(QWEN27B_PROMPT) --ctx-start 2048 --ctx-max 2048 --ctx-alloc 2304 --gen-tokens $(QWEN27B_GEN)
	./q36-bench --metal -m $(QWEN27B_MODEL) --prompt-file $(QWEN27B_PROMPT) --ctx-start 4096 --ctx-max 4096 --ctx-alloc 4352 --gen-tokens $(QWEN27B_GEN)

benchmark-qwen27b-llama:
	$(QWEN27B_LLAMA_BENCH) -m $(QWEN27B_MODEL) -p $(QWEN27B_LLAMA_PROMPT) -n 0 -r 1 -b $(QWEN27B_LLAMA_PROMPT) -ub $(QWEN27B_LLAMA_PROMPT) -fa off --no-warmup

release-build-check:
	$(MAKE) -B CFLAGS='$(CFLAGS) -Werror' VULKAN_CFLAGS= all
	$(MAKE) -B CFLAGS='$(CFLAGS) -Werror' VULKAN_CFLAGS=-DQ36_VULKAN_REQUIRE_BC250 all
	$(MAKE) -B CFLAGS='$(filter-out -ffast-math,$(CFLAGS)) -Werror' cpu
	$(MAKE) -B CFLAGS='$(CFLAGS) -Werror' VULKAN_CFLAGS= all

release-build-check-metal:
	$(MAKE) -B CFLAGS='$(CFLAGS) -Werror' metal

test-release:
	$(MAKE) test
	$(MAKE) test-vulkan
	$(MAKE) test-model
	$(MAKE) test-server-live
	$(MAKE) test-reference
	$(MAKE) test-streaming
	$(MAKE) benchmark-gate
	$(MAKE) release-build-check

test-kv-cache: q36_test
	./q36_test --kv-cache-save-restore

test-thinking: q36_test
	./q36_test --thinking-generation

test-qwen-tool: q36_test
	./q36_test --qwen-tool-call-quality --qwen-tool-call-format

test-tool: q36_test
	./q36_test --tool-call-quality --qwen-tool-call-quality

test-reference: q36_reference_test
	./q36_reference_test --vector-fixtures --logprob-vectors

test-reference-local: q36_reference_test
	@test -f tests/test-vectors/local/llama.vec || { echo "missing tests/test-vectors/local/llama.vec; run make test-vectors-local"; exit 2; }
	Q36_TEST_VECTOR_FILE=tests/test-vectors/local/llama.vec ./q36_reference_test --logprob-vectors

test-vectors-refresh: .opencode-tmp/llama_qwen_logprobs_capture
	python3 tests/test-vectors/fetch_llama_vectors.py --model $(REFERENCE_MODEL) --threads 8 --capture-bin .opencode-tmp/llama_qwen_logprobs_capture

test-vectors-local: .opencode-tmp/llama_qwen_logprobs_capture
	python3 tests/test-vectors/fetch_llama_vectors.py --out tests/test-vectors/local --model $(REFERENCE_MODEL) --threads 8 --capture-bin .opencode-tmp/llama_qwen_logprobs_capture

reference-openrouter:
	python3 gguf-tools/quality-testing/collect_openrouter.py --model $(OPENROUTER_MODEL) --out $(OPENROUTER_OUT) --count $(OPENROUTER_COUNT) --max-tokens 24 --top-logprobs 20 --provider-order parasail/fp8 --require-parameters --reasoning-effort none

test-llama: q36_llama_test
	./q36_llama_test --llama-parity-seq

test-llama-long: q36_llama_test
	./q36_llama_test --llama-parity-seq-long

test-llama-batch: q36_llama_test
	./q36_llama_test --llama-parity-batch-loose

test-llama-all: q36_llama_test
	./q36_llama_test --llama-parity-seq --llama-parity-seq-long

test-server: q36_test
	./q36_test --server

test-long: q36_test
	./q36_test --long-context

.opencode-tmp/llama_qwen_logprobs_capture: tests/test-vectors/llama_qwen_logprobs_capture.c
	@mkdir -p .opencode-tmp
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) $(LLAMA_INCLUDE) \
		-o $@ tests/test-vectors/llama_qwen_logprobs_capture.c \
		$(LLAMA_LIBS) $(LDLIBS) $(LLAMA_LDLIBS)

q36_llama_test.o: $(LLAMA_CPP_DIR)/include/llama.h tests/q36_test.c q36_server.c q36.h q36_kvstore.h q36_image.h q36_mtp.h rax.h q36_gpu.h q36_tool_text.h q36_tool_json.h
	$(CC) $(CPU_CFLAGS) $(LLAMA_INCLUDE) -DQ36_WITH_LLAMA -Wno-unused-function -c -o $@ tests/q36_test.c

q36_llama_test: q36_llama_test.o rax_cpu.o q36_ssd_cpu.o q36_prompt_prefix.o $(CPU_CORE_OBJS)
	$(CC) $(CPU_CFLAGS) -o $@ q36_llama_test.o rax_cpu.o q36_ssd_cpu.o q36_prompt_prefix.o $(CPU_CORE_OBJS) $(LLAMA_LIBS) $(LDLIBS) $(LLAMA_LDLIBS)

q36_reference_test: q36_test_cpu.o rax_cpu.o q36_ssd_cpu.o q36_prompt_prefix.o $(CPU_CORE_OBJS)
	$(CC) $(CPU_CFLAGS) -o $@ q36_test_cpu.o rax_cpu.o q36_ssd_cpu.o q36_prompt_prefix.o $(CPU_CORE_OBJS) $(LDLIBS)

q36_agent_test.o: q36_prompt_prefix.h tests/q36_agent_test.c q36_agent.c q36.h q36_help.h q36_kvstore.h q36_ssd.h q36_web.h linenoise.h q36_tool_text.h q36_tool_json.h q36_agent_api.h q36_image.h
	$(CC) $(GPU_CFLAGS) $(AGENT_API_FLAGS) -Wno-unused-function -c -o $@ tests/q36_agent_test.c

q36_agent_test: q36_agent_test.o q36_help.o q36_kvstore.o q36_ssd.o q36_prompt_prefix.o q36_web.o linenoise.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -o $@ q36_agent_test.o q36_help.o q36_kvstore.o q36_ssd.o q36_prompt_prefix.o q36_web.o linenoise.o $(CORE_OBJS) $(GPU_LDLIBS) $(AGENT_CURL_LIBS)

q36_agent_test_metal.o: q36_prompt_prefix.h tests/q36_agent_test.c q36_agent.c q36.h q36_help.h q36_kvstore.h q36_ssd.h q36_web.h linenoise.h q36_tool_text.h q36_tool_json.h q36_agent_api.h q36_image.h
	$(CC) $(GPU_CFLAGS) -DQ36_METAL $(AGENT_API_FLAGS) -Wno-unused-function -c -o $@ tests/q36_agent_test.c

q36_agent_test_metal: q36_agent_test_metal.o q36_help.o q36_kvstore.o q36_ssd.o q36_prompt_prefix.o q36_web.o linenoise.o $(METAL_CORE_OBJS)
	$(CC) $(METAL_LDFLAGS) -o $@ q36_agent_test_metal.o q36_help.o q36_kvstore.o q36_ssd.o q36_prompt_prefix.o q36_web.o linenoise.o $(METAL_CORE_OBJS) $(METAL_LDLIBS) $(AGENT_CURL_LIBS)

clean:
	rm -f tests/test_perplexity
	rm -f speed-bench/session_concurrency_bench
	rm -f q36 q36-server q36-bench q36-agent q36-eval q36_test q36_reference_test q36_llama_test q36_agent_test q36_agent_test_metal $(SAMPLING_TEST) tests/test_sampling.o tests/test_prompt_prefix tests/test_quality_api tests/test_distributed tests/test_distributed_model tests/test_distributed_mtp tests/test_qwen4 tests/test_nemochonk tests/test_nemochonk_vk tests/nemochonk_mtp tests/qwen4_kernels tests/test_mtp tests/test_autotomy tests/test_ssd_prefetch dir-steering/tools/probe gguf-tools/quality-testing/score_openrouter gguf-tools/quality-testing/score_openrouter.o *.o $(VULKAN_SHADERS)

q36_prompt_prefix.o: q36_prompt_prefix.c q36_prompt_prefix.h q36.h
	$(CC) $(CPU_CFLAGS) -c -o $@ q36_prompt_prefix.c

tests/test_prompt_prefix: tests/test_prompt_prefix.c q36_prompt_prefix.o
	$(CC) $(CPU_CFLAGS) -I. -o $@ $^ $(LDLIBS)

tests/test_quality_api: tests/test_quality_api.c gguf-tools/quality-testing/score_openrouter.c q36.h
	$(CC) $(CPU_CFLAGS) -ffunction-sections -fdata-sections -I. $(if $(filter Darwin,$(shell uname -s)),-Wl$(comma)-dead_strip,-Wl$(comma)--gc-sections) -o $@ $< $(LDLIBS)

tests/test_perplexity: tests/test_perplexity.c q36_cli.c q36.h q36_distributed.h q36_prompt_prefix.h linenoise.h q36_sampling_test_core.o q36_ssd_cpu.o q36_prompt_prefix.o q36_image.o q36_distributed.o linenoise_cpu.o
	$(CC) $(CPU_CFLAGS) -o $@ $< $(filter %.o,$^) $(LDLIBS)

test-quality: tests/test_prompt_prefix tests/test_quality_api tests/test_perplexity
	./tests/test_prompt_prefix
	./tests/test_quality_api
	python3 -m unittest discover -s gguf-tools/quality-testing/tests

q36_eval_cases.o: q36_eval_cases.c q36_eval_cases.h
	$(CC) $(CPU_CFLAGS) -c -o $@ q36_eval_cases.c

q36_distributed.o: q36_distributed.c q36_distributed.h q36.h
	$(CC) $(CPU_CFLAGS) -c -o $@ $<

tests/test_distributed: tests/test_distributed.c q36_distributed.c q36_distributed.h q36.h
	$(CC) $(CPU_CFLAGS) -I. -o $@ $< $(LDLIBS)

.PHONY: test-distributed
test-distributed: tests/test_distributed
	./tests/test_distributed
	python3 tests/test_pipeline_worker.py

q36_gpu_core.o q36_cpu.o q36_gpu_core_metal.o q36_gpu_core_metal_test.o q36_sampling_test_core.o q36_cli.o q36_cli_cpu.o q36_cli_metal.o q36_server.o q36_server_cpu.o q36_agent.o q36_agent_cpu.o q36_bench.o q36_bench_cpu.o q36_eval.o q36_eval_cpu.o: q36_distributed.h

tests/test_distributed_model: tests/test_distributed_model.c q36_distributed.h q36_ssd.o q36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -I. -o $@ $< q36_ssd.o q36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

tests/test_distributed_mtp: tests/test_distributed_mtp.c q36_distributed.h q36_ssd.o q36_prompt_prefix.o $(CORE_OBJS)
	$(CC) $(GPU_CFLAGS) -I. -o $@ $< q36_ssd.o q36_prompt_prefix.o $(CORE_OBJS) $(GPU_LDLIBS)

MODEL_INCLUDES := q36_autotomy.inc q36_nemochonk_model.inc q36_nemochonk_vision.inc q36_nemochonk.inc q36_nemochonk_gpu.inc q36_nemochonk_mtp.inc q36_nemochonk_ssd.inc q36_nemochonk_state.inc q36_pipeline_state.inc q36_dot_avx2.inc q36_muse_model.inc q36_muse.inc q36_muse_gpu.inc q36_muse_dflash.inc q36_muse_chat.inc q36_vision_stream.inc q36_muse_vision.inc q36_inkling_dspark.inc q36_inkling.inc q36_inkling_gpu.inc q36_inkling_model.inc q36_bpe_unicode.inc \
                  q36_qwen4.inc q36_qwen4_model.inc q36_qwen4_gpu.inc q36_qwen4_batch.inc q36_ssd_route.inc

q36_cpu.o q36_gpu_core.o q36_gpu_core_metal.o q36_gpu_core_metal_test.o q36_sampling_test_core.o: $(MODEL_INCLUDES)

.PHONY: test-nemochonk test-nemochonk-session
test-nemochonk: tests/test_nemochonk
	./tests/test_nemochonk

test-nemochonk-session: tests/test_nemochonk
	./tests/test_nemochonk "$(NEMOCHONK_MODEL)"

.PHONY: test-nemochonk-vulkan
test-nemochonk-vulkan: tests/test_nemochonk_vk
	./tests/test_nemochonk_vk "$(NEMOCHONK_MODEL)"

tests/nemochonk_mtp: tests/nemochonk_mtp.c q36.c $(MODEL_INCLUDES) q36_distributed.o q36_image.o q36_ssd.o q36_prompt_prefix.o q36_vulkan.o
	$(CC) $(filter-out -ffast-math,$(GPU_CFLAGS)) -I. -o $@ $< q36_distributed.o q36_image.o q36_ssd.o q36_prompt_prefix.o q36_vulkan.o $(GPU_LDLIBS)

tests/test_nemochonk_vk: tests/test_nemochonk.c q36.c $(MODEL_INCLUDES) q36_distributed.o q36_image.o q36_ssd.o q36_prompt_prefix.o q36_vulkan.o
	$(CC) $(filter-out -ffast-math,$(GPU_CFLAGS)) -I. -o $@ $< q36_distributed.o q36_image.o q36_ssd.o q36_prompt_prefix.o q36_vulkan.o $(GPU_LDLIBS)

tests/test_nemochonk: tests/test_nemochonk.c q36.c $(MODEL_INCLUDES) q36_distributed.o q36_image.o q36_ssd_cpu.o q36_prompt_prefix.o
	$(CC) $(CPU_CFLAGS) -I. -o $@ $< q36_distributed.o q36_image.o q36_ssd_cpu.o q36_prompt_prefix.o $(LDLIBS)

tests/test_qwen4: tests/test_qwen4.c q36.c $(MODEL_INCLUDES) q36_distributed.o q36_image.o q36_ssd_cpu.o q36_prompt_prefix.o
	$(CC) $(CPU_CFLAGS) -I. -o $@ $< q36_distributed.o q36_image.o q36_ssd_cpu.o q36_prompt_prefix.o $(LDLIBS)

.PHONY: test-qwen4
test-qwen4: tests/test_qwen4
	./tests/test_qwen4

tests/qwen4_kernels tests/test_mtp tests/test_autotomy: tests/%: tests/%.c q36.c $(MODEL_INCLUDES) q36_distributed.o q36_image.o q36_vulkan.o q36_ssd.o q36_prompt_prefix.o
	$(CC) $(filter-out -ffast-math,$(GPU_CFLAGS)) -I. -o $@ $< q36_distributed.o q36_image.o q36_vulkan.o q36_ssd.o q36_prompt_prefix.o $(GPU_LDLIBS)

vulkan/qwen4_ops.spv: vulkan/reference_math.glsl vulkan/expf.glsl

vulkan/delta_gates.spv vulkan/gdn_front.spv vulkan/gdn_front_bf16.spv: vulkan/reference_math.glsl

vulkan/qwen4_ops_fma.spv: vulkan/qwen4_ops.comp vulkan/reference_math.glsl vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QWEN4_FMA=1 -o $@ $<

vulkan/qwen4_span128.spv: vulkan/qwen4_ops.comp vulkan/reference_math.glsl vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QWEN4_FMA=1 -DQ36_LOCAL_SIZE=128 -o $@ $<

vulkan/qwen4_norm64.spv: vulkan/qwen4_ops.comp vulkan/reference_math.glsl vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QWEN4_FMA=1 -DQ36_LOCAL_SIZE=64 -DQ36_QWEN4_NORM64=1 -o $@ $<

vulkan/qwen4_ops64.spv: vulkan/qwen4_ops.comp vulkan/reference_math.glsl vulkan/expf.glsl
	$(GLSLC) -O -DQ36_LOCAL_SIZE=64 -o $@ $<

vulkan/qwen4_router_proj.spv: vulkan/stream_bf16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BATCH=1 -DQ36_QWEN4_FMA=1 -o $@ $<

vulkan/qwen4_router.spv: vulkan/qwen4_ops.comp vulkan/reference_math.glsl vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROUTER_SUBGROUP=1 -o $@ $<

vulkan/qwen4_router_fma.spv: vulkan/qwen4_ops.comp vulkan/reference_math.glsl vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QWEN4_FMA=1 -DQ36_ROUTER_SUBGROUP=1 -o $@ $<

vulkan/qwen4_delta.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STRIDED=1 -DQ36_QWEN4_FMA=1 -o $@ $<

vulkan/qwen4_delta_verify.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STRIDED=1 -DQ36_QWEN4_FMA=1 -DQ36_QWEN4_VERIFY=1 -o $@ $<

vulkan/flash_delta.spv: vulkan/delta_net_decode_reg.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STRIDED=1 -o $@ $<

vulkan/flash_bf16_r4.spv: vulkan/stream_bf16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BF16_ROWS=4 -o $@ $<

tests/test_ssd_prefetch: tests/test_ssd_prefetch.c q36_ssd.c q36_ssd.h
	$(CC) $(CPU_CFLAGS) -I. -o $@ $< $(LDLIBS)

.PHONY: test-ssd-prefetch
test-ssd-prefetch: tests/test_ssd_prefetch
	./tests/test_ssd_prefetch

vulkan/stream_bf16_split.spv: vulkan/stream_bf16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BF16_SPLIT=1 -o $@ $<

vulkan/flash_hc_down.spv: vulkan/stream_bf16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_HC=1 -o $@ $<

vulkan/flash_bf16_pair.spv: vulkan/stream_bf16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BF16_PAIR=1 -o $@ $<

vulkan/flash_hc_down_pair.spv: vulkan/stream_bf16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BF16_PAIR=1 -DQ36_HC=1 -o $@ $<

vulkan/flash_iq2.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROUTED=1 -DQ36_INT_DOT=1 -o $@ $<

vulkan/flash_iq2_s.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROUTED=1 -DQ36_TYPE=22 -DQ36_INT_DOT=1 -o $@ $<

vulkan/qwen4_gate_up.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROUTED=1 -DQ36_PAIRED=1 -DQ36_INT_DOT=1 -o $@ $<

vulkan/qwen4_iq2_down.spv: vulkan/dense_extra_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROUTED=1 -DQ36_ROUTED_DOWN=1 -DQ36_INT_DOT=1 -o $@ $<

vulkan/qwen4_iq3_down.spv: vulkan/dense_iq3_xxs_decode.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROUTED_DOWN=1 -DQ36_ROWS=4 -o $@ $<

vulkan/flash_q2.spv: vulkan/stream_q2_0.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROUTED=1 -o $@ $<

vulkan/flash_quantize.spv: vulkan/quantize_q8_k.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_STRIDED=1 -o $@ $<

vulkan/flash_iq4_nl.spv: vulkan/stream_q8_dot.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROUTED=1 -o $@ $<

vulkan/flash_iq4_nl_tile.spv: vulkan/stream_q8_dot.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROUTED=1 -DQ36_ROWS=16 -DQ36_BLOCK_LANES=20 -DQ36_MAX_BLOCKS=20 -o $@ $<

vulkan/stream_q8_dot_tile.spv: vulkan/stream_q8_dot.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_ROWS=16 -DQ36_BLOCK_LANES=20 -DQ36_MAX_BLOCKS=20 -o $@ $<

vulkan/flash_bf16_batch.spv: vulkan/stream_bf16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BATCH=1 -o $@ $<

vulkan/flash_matvec_batch.spv: vulkan/stream_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BATCH=1 -o $@ $<

vulkan/qwen4_hc_quant.spv: vulkan/quantize_q8_k.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QWEN4_FMA=1 -DQ36_QWEN4_HC=1 -o $@ $<

vulkan/qwen4_hc_up.spv: vulkan/quant_matvec.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DQ36_QWEN4_FMA=1 -DQ36_QWEN4_HC_UP=1 -o $@ $<

vulkan/qwen4_hc_precise_quant.spv: vulkan/quantize_q8_k.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QWEN4_FMA=1 -DQ36_QWEN4_HC=1 -DQ36_QWEN4_HC_PRECISE=1 -o $@ $<

vulkan/qwen4_hc_precise_up.spv: vulkan/quant_matvec.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DQ36_QWEN4_FMA=1 -DQ36_QWEN4_HC_UP=1 -DQ36_QWEN4_HC_PRECISE=1 -o $@ $<

vulkan/qwen4_hc_q8_quant.spv: vulkan/quantize_q8_k.comp vulkan/expf.glsl vulkan/reference_math.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_QWEN4_FMA=1 -DQ36_QWEN4_HC=1 -DQ36_QWEN4_HC_Q8=1 -o $@ $<

vulkan/qwen4_hc_q8_up.spv: vulkan/quant_matvec.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DQ36_QWEN4_FMA=1 -DQ36_QWEN4_HC_UP=1 -DQ36_QWEN4_HC_Q8=1 -o $@ $<

vulkan/hc_batch_quant.spv vulkan/hc_batch_projection.spv: vulkan/%.spv: vulkan/%.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/qwen4_iq_tile.spv: vulkan/quant_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DINK_IQ_TILE_I16=1 -DQ36_QWEN4_IQ_TILE=1 -o $@ $<

vulkan/qwen4_k_pair.spv: vulkan/quant_matvec.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DQ36_QWEN4_K_PAIR=1 -o $@ $<

vulkan/qwen4_k_pair_i16.spv: vulkan/quant_matvec.comp vulkan/qwen4_k_pair.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_FMA=1 -DINK_IQ_TILE_I16=1 -DQ36_QWEN4_K_PAIR=1 -o $@ $< || cp vulkan/qwen4_k_pair.spv $@

vulkan/qwen4_k_tile_i16.spv: vulkan/quant_matvec.comp vulkan/quant_matmul_tile_fma.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_TILE=1 -DINK_FMA=1 -DINK_IQ_TILE_I16=1 -DQ36_QWEN4_K_TILE=0 -o $@ $< || cp vulkan/quant_matmul_tile_fma.spv $@

vulkan/qwen4_k_tile_q4.spv: vulkan/quant_matvec.comp vulkan/quant_matmul_tile_fma.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_TILE=1 -DINK_FMA=1 -DINK_IQ_TILE_I16=1 -DQ36_QWEN4_K_TILE=12 -o $@ $< || cp vulkan/quant_matmul_tile_fma.spv $@

vulkan/qwen4_k_tile_q6.spv: vulkan/quant_matvec.comp vulkan/quant_matmul_tile_fma.spv
	$(GLSLC) -O --target-env=vulkan1.1 -DINK_DOT=1 -DINK_TILE=1 -DINK_FMA=1 -DINK_IQ_TILE_I16=1 -DQ36_QWEN4_K_TILE=14 -o $@ $< || cp vulkan/quant_matmul_tile_fma.spv $@

vulkan/qwen4_q8_decode%.spv: vulkan/q8_matmul.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DINK_FMA=1 -DQ36_Q8_DECODE=1 -DQ36_Q8_GROUP=$* -o $@ $<

vulkan/qwen4_shared_q8.spv: vulkan/q8_matmul.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DQ36_QWEN4_FMA=1 -DQ36_SHARED_PAIR=1 -DQ36_Q8_GROUP=256 -o $@ $<

vulkan/qwen4_shared_q8_pair.spv: vulkan/q8_matmul.comp vulkan/expf.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DQ36_QWEN4_FMA=1 -DQ36_SHARED_PAIR=1 -DQ36_Q8_VERIFY_PAIR=1 -DQ36_Q8_GROUP=32 -o $@ $<

vulkan/q8_residual_quant.spv: vulkan/q8_residual_quant.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

vulkan/qwen4_q8_wide.spv: vulkan/q8_matmul.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DINK_FMA=1 -DQ36_Q8_GROUP=256 -DQ36_Q8_WIDE=1 -o $@ $<

vulkan/qwen4_q8_packed_batch.spv: vulkan/q8_matmul.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DINK_FMA=1 -DQ36_Q8_GROUP=256 -DQ36_Q8_PACKED_WEIGHTS=1 -o $@ $<

vulkan/qwen4_q8_packed_wide.spv: vulkan/q8_matmul.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DINK_FMA=1 -DQ36_Q8_GROUP=256 -DQ36_Q8_WIDE=1 -DQ36_Q8_PACKED_WEIGHTS=1 -o $@ $<

vulkan/qwen4_q8_packed_decode%.spv: vulkan/q8_matmul.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DINK_FMA=1 -DQ36_Q8_DECODE=1 -DQ36_Q8_GROUP=$* -DQ36_Q8_PACKED_WEIGHTS=1 -o $@ $<

vulkan/qwen4_hc_q8_decode%.spv: vulkan/q8_matmul.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DINK_FMA=1 -DQ36_Q8_DECODE=1 -DQ36_Q8_GROUP=$* -DQ36_Q8_RESIDUAL=1 -o $@ $<

vulkan/qwen4_q8.spv: vulkan/q8_matmul.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DINK_FMA=1 -DQ36_Q8_GROUP=256 -o $@ $<

vulkan/qwen4_q8_packed_pair.spv: vulkan/q8_matmul.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DINK_FMA=1 -DQ36_Q8_VERIFY_PAIR=1 -DQ36_Q8_PACKED_WEIGHTS=1 -o $@ $<

vulkan/qwen4_q8_pair.spv: vulkan/q8_matmul.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_RAW_Q8=1 -DINK_FMA=1 -DQ36_Q8_VERIFY_PAIR=1 -o $@ $<

vulkan/flash_q8_batch.spv: vulkan/stream_q8_dot.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_BATCH=1 -o $@ $<

vulkan/flash_quantize_compact.spv: vulkan/quantize_q8_k.comp
	$(GLSLC) -O --target-env=vulkan1.1 -DQ36_INPUT_STRIDED=1 -o $@ $<

vulkan/flash_silu_q8.spv: vulkan/flash_silu_q8.comp vulkan/reference_math.glsl
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<
