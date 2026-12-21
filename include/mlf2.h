/* SPDX-License-Identifier: GPL-3.0-or-later — Copyright (C) 2026 Zachary Blauser */
/*
 * mlf2.h — on-disk format for the hakm engine (MLF v2).
 *
 * MLF2 is the hako-native weight container. It is produced offline by
 * tools/gguf2mlf.py from a GGUF file and consumed at runtime by the engine.
 * No llama.cpp, no ggml, no torch at runtime — we own loader, kernels, and
 * tokenizer end to end.
 *
 * Design notes
 * ------------
 *  - Quant blocks are copied VERBATIM from GGUF (k-quant layout is good and
 *    keeps the brand-promise file size). We re-implement only the dequant math,
 *    so the runtime depends on nobody else's code. Tensor `type` values below
 *    intentionally mirror ggml's enum so the converter is a pure byte copy.
 *  - All weights are mmap'd read-only; process RSS = activations + KV cache.
 *  - Little-endian. All offsets are absolute file offsets unless noted.
 *
 * File layout
 * -----------
 *   [0]                 mlf2_header           (fixed 128 bytes)
 *   [hdr.tensors_off]   mlf2_tensor[n_tensors]  directory (name-sorted not required)
 *   [hdr.tokenizer_off] tokenizer blob        (see mlf2_tok_* below)
 *   [hdr.data_off]      tensor data           (32-byte aligned; quant blocks)
 */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MLF2_MAGIC     "MLF2"
#define MLF2_VERSION   2u
#define MLF2_ALIGN     32u
#define MLF2_MAX_NAME  48u   /* tensor names fit Qwen ("blk.35.ffn_down.weight") */

/* Architecture id: a label, not a code path. The forward pass is one shape
 * (RMSNorm → GQA attention → RoPE → SwiGLU) and every difference between
 * models is a feature of the FILE: q/k/v bias and per-head q/k norm are used
 * when their tensors exist, the attention width is n_heads * head_dim (need not
 * equal d_model), and the RoPE pairing is MLF2_FLAG_ROPE_NORM. A model of our
 * own is arch "hako" plus whichever features it uses.
 *   qwen2  neox rope (i, i+d/2), q/k/v bias
 *   llama  norm rope (2i, 2i+1), no bias — also mistral, smollm, tinyllama
 *   qwen3  neox rope, no bias, q/k norm, head_dim 128 at every size
 *   qwen35 Qwen3.5: three Gated DeltaNet layers to one attention layer (GDN),
 *          the attention output gated (ATTN_GATE), rope on a quarter of each
 *          head (ROPE_PART), q/k norm
 * Files written before ROPE_NORM existed say llama by arch id alone; the engine
 * still reads them that way. */
enum mlf2_arch {
	MLF2_ARCH_QWEN2 = 0,
	MLF2_ARCH_LLAMA = 1,
	MLF2_ARCH_QWEN3 = 2,
	MLF2_ARCH_HAKO  = 3,
	MLF2_ARCH_QWEN35 = 4,
	MLF2_ARCH_COUNT
};

static inline const char *mlf2_arch_name(uint32_t a) {
	static const char *const n[MLF2_ARCH_COUNT] = { "qwen2", "llama", "qwen3", "hako", "qwen35" };
	return a < MLF2_ARCH_COUNT ? n[a] : "?";
}

/* header.tools: the tool-call dialect the model's chat template teaches, so the
 * agent writes its prompt to match (the arch cannot say: Qwen3-Coder is qwen3
 * and calls tools as Qwen3.5 does). qwen-json: <tool_call>{"name": ...,
 * "arguments": {...}}</tool_call> (Qwen2.5, Qwen3). qwen-xml: <tool_call>
 * <function=NAME><parameter=KEY>value</parameter></function></tool_call>
 * (Qwen3-Coder, Qwen3.5). unset: the file does not say (written before the
 * field, or a template without tools); the agent keeps its own default */
enum { MLF2_TOOLS_UNSET = 0, MLF2_TOOLS_QWEN_JSON = 1, MLF2_TOOLS_QWEN_XML = 2, MLF2_TOOLS_COUNT };
static inline const char *mlf2_tools_name(uint32_t t) {
	static const char *const n[MLF2_TOOLS_COUNT] = { "unset", "qwen-json", "qwen-xml" };
	return t < MLF2_TOOLS_COUNT ? n[t] : "unknown";
}

/* Tensor element types — values MUST match ggml_type so the converter copies
 * blocks without transcoding. We only implement the subset Qwen Q4_K_M uses. */
enum mlf2_type {
	MLF2_TYPE_F32  = 0,
	MLF2_TYPE_F16  = 1,
	MLF2_TYPE_Q8_0 = 8,
	MLF2_TYPE_Q4_K = 12,
	MLF2_TYPE_Q6_K = 14,
	MLF2_TYPE_BF16 = 30,   /* what Hugging Face safetensors usually hold */
};

static inline const char *mlf2_type_name(uint32_t t) {
	switch (t) {
	case MLF2_TYPE_F32:  return "f32";
	case MLF2_TYPE_F16:  return "f16";
	case MLF2_TYPE_BF16: return "bf16";
	case MLF2_TYPE_Q8_0: return "q8_0";
	case MLF2_TYPE_Q4_K: return "q4_k";
	case MLF2_TYPE_Q6_K: return "q6_k";
	default:             return "?";
	}
}

/* header.flags bits */
#define MLF2_FLAG_QKV_BIAS    (1u << 0)  /* attn q/k/v have bias vectors */
#define MLF2_FLAG_TIED_EMBED  (1u << 1)  /* lm_head == token_embd (no output.weight) */
#define MLF2_FLAG_ROPE_NORM   (1u << 2)  /* rope pairs (2i, 2i+1); clear = neox (i, i+d/2) */
/* routed experts: header n_experts / n_experts_used, per layer a router
 * blk.L.ffn_gate_inp.weight [E x d_model] (f32) and blk.L.ffn_{gate,up,down}.E.weight.
 * the plain blk.L.ffn_* tensors, when present, are a shared expert every token runs.
 * a flag (not a version bump) so an older engine refuses the file by the rule below */
#define MLF2_FLAG_MOE         (1u << 3)
/* Gated DeltaNet layers (linear attention with a recurrent state, Qwen3.5): a
 * layer with blk.L.ssm_out.weight is one, every other layer is attention. Its
 * tensors: ssm_qkv [d_model x (2*k_heads*k_dim + v_heads*v_dim)], ssm_z
 * [d_model x v_heads*v_dim], ssm_beta and ssm_alpha [d_model x v_heads],
 * ssm_conv [conv x the qkv width] (f32, a causal depthwise conv, oldest tap
 * first), ssm_dt.bias [v_heads], ssm_a [v_heads] (= -exp(A_log), f32),
 * ssm_norm.weight [v_dim] (plain, not zero-centered) and ssm_out [v_heads*v_dim
 * x d_model]. The sizes are the header's ssm_* fields */
#define MLF2_FLAG_GDN         (1u << 4)
/* attention output gated per element: out *= sigmoid(x · blk.L.attn_gate.weight)
 * before attn_output, the gate as wide as the attention (n_heads * head_dim) */
#define MLF2_FLAG_ATTN_GATE   (1u << 5)
/* rope turns only the first header.rope_dim of each head (the rest pass
 * through), its angles by rope_dim: Qwen3.5's partial_rotary_factor */
#define MLF2_FLAG_ROPE_PART   (1u << 6)
/* A bit outside this mask is a feature this engine does not implement: the file
 * is refused rather than run without it, which would give wrong logits. */
#define MLF2_FLAGS_KNOWN      (MLF2_FLAG_QKV_BIAS | MLF2_FLAG_TIED_EMBED | MLF2_FLAG_ROPE_NORM | MLF2_FLAG_MOE | \
                               MLF2_FLAG_GDN | MLF2_FLAG_ATTN_GATE | MLF2_FLAG_ROPE_PART)

typedef struct __attribute__((packed)) {
	char     magic[4];        /* "MLF2" */
	uint32_t version;         /* = MLF2_VERSION */
	uint32_t arch;            /* enum mlf2_arch */
	uint32_t n_layers;        /* block_count */
	uint32_t d_model;         /* embedding_length */
	uint32_t n_heads;         /* attention.head_count */
	uint32_t n_kv_heads;      /* attention.head_count_kv (GQA) */
	uint32_t head_dim;        /* attention.key_length, else d_model / n_heads */
	uint32_t ffn_dim;         /* feed_forward_length */
	uint32_t ctx;             /* context_length (max) */
	uint32_t vocab;           /* token count */
	float    rope_theta;      /* rope.freq_base (1e6 for Qwen2.5) */
	float    rms_eps;         /* attention.layer_norm_rms_epsilon */
	uint32_t flags;           /* MLF2_FLAG_* */
	uint32_t n_tensors;
	uint64_t tensors_off;     /* offset of tensor directory */
	uint64_t tokenizer_off;   /* offset of tokenizer blob */
	uint64_t data_off;        /* offset of tensor data (MLF2_ALIGN-aligned) */
	uint32_t bos_id;
	uint32_t eos_id;
	uint32_t n_experts;       /* routed experts per layer; 0 = dense (MLF2_FLAG_MOE) */
	uint32_t n_experts_used;  /* experts each token runs, top-k of the router */
	uint32_t rope_dim;        /* MLF2_FLAG_ROPE_PART: the dims of a head rope turns */
	uint32_t ssm_k_heads;     /* MLF2_FLAG_GDN: query/key heads of a GDN layer */
	uint32_t ssm_v_heads;     /* its value heads, a multiple of ssm_k_heads */
	uint32_t ssm_k_dim;       /* query/key head width */
	uint32_t ssm_v_dim;       /* value head width */
	uint32_t ssm_conv;        /* causal conv taps */
	uint8_t  tools;           /* MLF2_TOOLS_*: how the chat template has the model call a tool */
	uint8_t  reserved[3];
} mlf2_header;
#ifdef __cplusplus
static_assert(sizeof(mlf2_header) == 128, "mlf2_header is 128 bytes on disk");
#else
_Static_assert(sizeof(mlf2_header) == 128, "mlf2_header is 128 bytes on disk");
#endif

/* One entry in the tensor directory. `data_off` is relative to header.data_off. */
typedef struct __attribute__((packed)) {
	char     name[MLF2_MAX_NAME];  /* null-padded */
	uint32_t type;                 /* enum mlf2_type */
	uint32_t n_dims;
	uint64_t dims[4];              /* ggml order: dims[0] = fastest (cols) */
	uint64_t data_off;            /* from header.data_off */
	uint64_t nbytes;              /* size of this tensor's data */
} mlf2_tensor;

/*
 * Tokenizer blob (at header.tokenizer_off):
 *   uint32_t  n_tokens
 *   uint32_t  n_merges
 *   then n_tokens records:  uint8_t type; uint32_t len; char bytes[len]
 *       (bytes are the GGUF token strings, GPT2 byte-encoded)
 *   then n_merges records:  uint32_t len; char bytes[len]   ("A B" form)
 * Special token ids live in the header (bos_id/eos_id).
 */
#define MLF2_TOKTYPE_NORMAL   1
#define MLF2_TOKTYPE_UNKNOWN  2
#define MLF2_TOKTYPE_CONTROL  3
#define MLF2_TOKTYPE_USER     4
#define MLF2_TOKTYPE_BYTE     6

#ifdef __cplusplus
}
#endif
