# hakm engine — GPLv3 local inference. From-scratch C; no ggml/llama.cpp, no torch.
CC      ?= cc
# ARCH: native tuning by default. For cross / universal builds, override e.g.
#   make ARCH="-arch arm64 -arch x86_64"   (macOS universal2)
#   make ARCH=""                           (portable generic, no -march)
# -march=native and -arch are mutually exclusive — don't pass both.
#
# EXCEPT on 32-bit x86, which in practice means iSh: there the "CPU" is an
# emulator that ADVERTISES features it does not implement, so -march=native
# happily emits AVX/FMA and the engine dies with SIGILL the first time it
# executes one. (That is signal 4 partway through a prefill — it looks like a
# crash in the model code and is not.) A conservative baseline there; every
# other target keeps native tuning.
# Ask the COMPILER what it targets, not uname: uname under an emulator reports
# whatever the emulator feels like, and this decision must not depend on that.
# __i386__ means 32-bit x86, which in practice means iSh.
# iSh's x87 has no fsincos (signal 4 at the first RoPE, v0.0.10), and gcc
# merges RoPE's cosf and sinf into one when -ffast-math allows unsafe math;
# with -march=i586 (Alpine x86) the FPU is assumed, so -mno-fancy-math-387 is
# ignored. Without unsafe math gcc calls libm's sinf/cosf instead; the rest of
# -ffast-math stays.
ARCH_DEFAULT := -march=native
I386_CFLAGS :=
ifneq (,$(shell $(CC) -dM -E - </dev/null 2>/dev/null | grep -c '__i386__' | grep -v '^0$$'))
  ARCH_DEFAULT :=
  I386_CFLAGS := -fno-unsafe-math-optimizations
endif
ARCH    ?= $(ARCH_DEFAULT)
# -std=c11 hides everything that is not ISO C, and on musl (Alpine / iSh) that
# means madvise/MADV_*, popen/pclose and usleep all vanish — the engine simply
# does not compile there. glibc is lax enough to let them through, so this only
# ever showed up on the phone. _DEFAULT_SOURCE asks for the usual POSIX+BSD
# surface on both libcs; it is the standard companion to a strict -std=.
CFLAGS  ?= -O3 -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -ffast-math -pthread $(ARCH)
CFLAGS  += $(I386_CFLAGS)
LDLIBS  := -lm -lpthread
# Windows (MinGW, as MSYS2 ships it): one static hakm.exe, 64-bit file offsets so
# stat() sees a 4 GB model whole, and C99 printf. Asked of the compiler, as above.
# The few calls Windows spells differently live in src/plat.h.
PLAT_CFLAGS :=
ifneq (,$(shell $(CC) -dM -E - </dev/null 2>/dev/null | grep -cw '_WIN32' | grep -v '^0$$'))
  PLAT_CFLAGS := -D_FILE_OFFSET_BITS=64 -D__USE_MINGW_ANSI_STDIO=1
  CFLAGS += $(PLAT_CFLAGS)
  LDLIBS += -static
endif

# hakm_api.c is the session and the serve loop: hakm --serve runs on it, and
# so does an app that links libhakm.a (iOS, where nothing may spawn hakm)
SRC := src/loader.c src/quant.c src/nn.c src/model.c src/bpe.c src/sample.c src/kvcache.c src/models.c src/quantize.c src/hakm_api.c
# GPU=1: the matmuls on a GPU through OpenCL, loaded at run time (src/gpu.h).
# Off by default while it is a spike; the release builds do not change.
DL := $(if $(filter Linux,$(shell uname -s)),-ldl,)
ifeq ($(GPU),1)
  SRC += src/gpu.c
  CFLAGS += -DHAKM_GPU
  LDLIBS += $(DL)
endif
# the library: the engine plus src/hakm_api.h. On a desktop the hako agent
# spawns `hakm --serve`; an iOS app links this and calls hakm_serve itself.
LIB := $(SRC)
OBJ := $(SRC:.c=.o)

# libhakm.a: the same objects, with the engine's own kernel flags
LIBA      := libhakm.a
EMBED_OBJ := $(LIB:.c=.o)

all: hakm

# the trainer: its own binary, so hakm stays the size it is. No -ffast-math:
# the loop checks the loss for NaN, and fast-math may assume there is none.
# GPU=1 puts a training run's products on the GPU too (tr_use_gpu in train.h).
TRAIN_SRC := src/train.c src/iloss.c src/nn.c src/quant.c src/loader.c src/bpe.c
TRAIN_GPU := $(if $(filter 1,$(GPU)),src/gpu.c -DHAKM_GPU,)
train: hakm-train
hakm-train: cli/train.c $(TRAIN_SRC) $(wildcard src/*.h include/*.h)
	$(CC) -O3 -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -ffp-contract=fast -pthread $(PLAT_CFLAGS) $(ARCH) -o $@ cli/train.c $(TRAIN_SRC) $(TRAIN_GPU) $(LDLIBS)

hakm: cli/main.c $(SRC) src/hakm_api.h
	@echo "hakm: ARCH=$(if $(ARCH),$(ARCH),none (portable baseline))"
	$(CC) $(CFLAGS) -o $@ cli/main.c $(SRC) $(LDLIBS)

$(LIBA): $(EMBED_OBJ)
	ar rcs $@ $(EMBED_OBJ)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

# Test binaries build into build/, out of the way of the source. `make test_attn`
# and friends still work: each name is an alias for build/<name>.
B := build
TESTS := test_attn test_arch test_train test_iloss test_quantize test_kvc test_q8 test_load test_tok test_sample test_serve test_threads test_quant test_kdot test_api
TCFLAGS = -O1 -g -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -pthread $(SAN) $(PLAT_CFLAGS)

$(B):
	@mkdir -p $(B)

# Attention scores are indexed by position, not by a model dimension. Run under
# ASan — that is what makes the bounds check real. $(ARCH) and -ffast-math so
# the kernels and vector exp are built as the release builds build them, and
# batch attention is held to decode's bits under the same flags.
$(B)/test_attn: tests/test_attn.c src/model.c src/loader.c src/quant.c src/nn.c $(wildcard src/*.h include/*.h) | $(B)
	$(CC) $(TCFLAGS) $(ARCH) -ffast-math -o $@ tests/test_attn.c src/loader.c src/quant.c src/nn.c -lm -lpthread

# the forward pass vs a plain reference on a tiny model with q_dim != d_model
# and per-head q/k norm (the Qwen3 shape). ASan, like test_attn. $(ARCH) so
# x86 runs the f16 KV cache the release builds (and every arm64 build) use.
$(B)/test_arch: tests/test_arch.c src/model.c src/loader.c src/quant.c src/nn.c $(wildcard src/*.h include/*.h) | $(B)
	$(CC) $(TCFLAGS) $(ARCH) -o $@ tests/test_arch.c src/model.c src/loader.c src/quant.c src/nn.c -lm -lpthread

# Gated DeltaNet layers (Qwen3.5) vs a plain reference: decode, batch, scoring,
# going back to a checkpoint, the gate and the partial rope, the files refused
$(B)/test_gdn: tests/test_gdn.c src/model.c src/loader.c src/quant.c src/nn.c $(wildcard src/*.h include/*.h) | $(B)
	$(CC) $(TCFLAGS) $(ARCH) -o $@ tests/test_gdn.c src/model.c src/loader.c src/quant.c src/nn.c -lm -lpthread

# the trainer: gradients vs finite differences, the engine scoring its file,
# the BPE through the engine's encoder, checkpoints. ASan.
$(B)/test_train: tests/test_train.c $(TRAIN_SRC) src/model.c $(wildcard src/*.h include/*.h) | $(B)
	$(CC) $(TCFLAGS) $(ARCH) -o $@ tests/test_train.c $(TRAIN_SRC) src/model.c -lm -lpthread

# the integer loss: pinned integers, split windows, close to the float pass,
# absurd weights scored without an overflow. ASan + UBSan, and $(ARCH) with
# -ffp-contract=fast, the trainer's flags, under which the pins must still hold.
$(B)/test_iloss: tests/test_iloss.c $(TRAIN_SRC) $(wildcard src/*.h include/*.h) | $(B)
	$(CC) $(TCFLAGS) $(ARCH) -ffp-contract=fast -o $@ tests/test_iloss.c $(TRAIN_SRC) -lm -lpthread

# the quantizer against the dequant that defines each block layout. ASan.
$(B)/test_quantize: tests/test_quantize.c src/quantize.c src/quant.c src/loader.c $(wildcard src/*.h include/*.h) | $(B)
	$(CC) $(TCFLAGS) -o $@ tests/test_quantize.c src/quantize.c src/quant.c src/loader.c -lm -lpthread

# On-disk KV prefix: round-trip into a synthetic context, refuse a corrupted
# header, a truncated body and a foreign model; a hybrid's GDN states go back
# through model.c's checkpoints. ASan, like test_attn.
$(B)/test_kvc: tests/test_kvc.c src/kvcache.c src/model.c src/nn.c src/quant.c src/loader.c $(wildcard src/*.h include/*.h) | $(B)
	$(CC) $(TCFLAGS) $(ARCH) -o $@ tests/test_kvc.c src/kvcache.c src/model.c src/nn.c src/quant.c src/loader.c -lm -lpthread

# Q8_0 fused dot vs float reference, per block and whole row. ASan + the real
# SIMD path (-march=native), because the kernel is what is under test.
# the serve loop guard: pure token arrays, no model
$(B)/test_sample: tests/test_sample.c src/sample.c src/nn.c src/quant.c src/loader.c $(wildcard src/*.h include/*.h) | $(B)
	$(CC) $(TCFLAGS) $(ARCH) -o $@ tests/test_sample.c src/sample.c src/nn.c src/quant.c src/loader.c -lm -lpthread
$(B)/test_threads: tests/test_threads.c src/nn.c src/quant.c src/loader.c $(wildcard src/*.h include/*.h) | $(B)
	$(CC) $(TCFLAGS) $(ARCH) -o $@ tests/test_threads.c src/nn.c src/quant.c src/loader.c -lm -lpthread

# the serve loop as a library: hakm_serve on two streams and hakm_chat, on a
# tiny model the trainer writes. ASan; $(ARCH) for the release KV cache type.
$(B)/test_serve: tests/test_serve.c $(LIB) src/train.c src/iloss.c $(wildcard src/*.h include/*.h) | $(B)
	$(CC) $(TCFLAGS) $(ARCH) -o $@ tests/test_serve.c $(LIB) src/train.c src/iloss.c -lm -lpthread

$(B)/test_q8: tests/test_q8.c src/quant.c $(wildcard src/*.h include/*.h) | $(B)
	$(CC) $(TCFLAGS) $(ARCH) -o $@ tests/test_q8.c src/quant.c -lm -lpthread

# A truncated or hostile model file must be refused, not mapped and trusted.
$(B)/test_load: tests/test_load.c src/loader.c src/bpe.c $(wildcard src/*.h include/*.h) | $(B)
	$(CC) $(TCFLAGS) -o $@ tests/test_load.c src/loader.c src/bpe.c -lm -lpthread

# Text into pieces as Hugging Face cuts it under each Qwen rule (its rows
# written from tokenizers 0.21), the tags in text, no byte lost, the
# trainer's own cut kept. ASan.
$(B)/test_tok: tests/test_tok.c src/loader.c src/bpe.c $(wildcard src/*.h include/*.h) | $(B)
	$(CC) $(TCFLAGS) -o $@ tests/test_tok.c src/loader.c src/bpe.c -lm -lpthread

# Need real weights, so not part of `make test`:
# dequant a tensor for tests/q_ref.py to check bit-exact
$(B)/test_quant: tests/test_quant.c src/loader.c src/quant.c | $(B)
	$(CC) $(CFLAGS) -o $@ tests/test_quant.c src/loader.c src/quant.c $(LDLIBS)

# the fused Q4_K int8 dot (SIMD + Σx hoist) vs a scalar reference
$(B)/test_kdot: tests/test_kdot.c src/loader.c src/quant.c | $(B)
	$(CC) $(CFLAGS) -o $@ tests/test_kdot.c src/loader.c src/quant.c $(LDLIBS)

# smoke the optional in-process embed API (hakm_chat), not the agent's path
$(B)/test_api: tests/test_api.c $(LIB) | $(B)
	$(CC) $(CFLAGS) -o $@ tests/test_api.c $(LIB) $(LDLIBS)

# the GPU kernels vs dequant and a float dot, every type, batch sizes across the
# launch split. Skips (passes) on a machine with no OpenCL GPU. Not ASan: the
# driver's own allocations trip it.
$(B)/test_gpu: tests/test_gpu.c src/gpu.c src/quantize.c $(TRAIN_SRC) $(wildcard src/*.h include/*.h) | $(B)
	$(CC) -O1 -g -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -pthread -DHAKM_GPU -o $@ tests/test_gpu.c src/gpu.c src/quantize.c $(TRAIN_SRC) -lm -lpthread $(DL)
test-gpu: $(B)/test_gpu
	@$(B)/test_gpu

$(TESTS): %: $(B)/%

# The tests run under ASan+UBSan wherever the compiler can link them. musl
# (Alpine, iSh) ships neither, and forcing them made `make test` fail there.
SAN := $(shell printf 'int main(void){return 0;}\n' | $(CC) -fsanitize=address,undefined -x c - -o /dev/null 2>/dev/null && echo -fsanitize=address,undefined)

# The ASan gates, one command. Built as files, RUN every time: with the run
# inside the build rule, a second `make test` said "nothing to be done" and
# tested nothing.
test: $(B)/test_attn $(B)/test_arch $(B)/test_gdn $(B)/test_train $(B)/test_iloss $(B)/test_quantize $(B)/test_kvc $(B)/test_q8 $(B)/test_load $(B)/test_tok $(B)/test_sample $(B)/test_serve $(B)/test_threads $(B)/hakm-wire werror-check wire-check
	@[ -n "$(SAN)" ] || echo "test: this compiler has no ASan/UBSan — running the tests without them"
	@$(B)/test_attn && HAKM_THREADS=6 $(B)/test_attn && $(B)/test_arch && $(B)/test_gdn && HAKM_THREADS=3 $(B)/test_gdn && $(B)/test_train && $(B)/test_iloss && $(B)/test_quantize && $(B)/test_kvc && $(B)/test_q8 && $(B)/test_load && $(B)/test_tok && $(B)/test_sample && HAKM_BIN=$(B)/hakm-wire $(B)/test_serve
	@d=$$(HAKM_THREADS=1 $(B)/test_threads) && for t in 2 3 4 6; do [ "$$(HAKM_THREADS=$$t $(B)/test_threads)" = "$$d" ] || \
		{ echo "test_threads: $$t threads give other bits than 1"; exit 1; }; done && \
	echo "test_threads: a matmul gives the same bits at 1, 2, 3, 4 and 6 threads"

# Qwen3.5 end to end without a download: a tiny checkpoint laid out as Hugging
# Face ships one, through tools/hf2mlf.py and the engine, against a numpy
# reference from transformers' code (skips without numpy). Not in `make test`:
# it builds ./hakm, and release.yml's `make ARCH=` after `make test` would ship
# that native binary. Gitflow's check.sh runs it
$(B)/logits: tests/logits.c src/model.c src/loader.c src/quant.c src/nn.c $(wildcard src/*.h include/*.h) | $(B)
	$(CC) $(CFLAGS) -o $@ tests/logits.c src/model.c src/loader.c src/quant.c src/nn.c $(LDLIBS)
qwen35-check: $(B)/logits hakm
	@python3 tests/qwen35_ref.py $(B)/logits ./hakm

# hako reads the serve wire's version from `hakm --version`: the number there
# must be the one hakm_api.h defines (HAKM_WIRE), so a bump reaches the agent.
# Its own binary in build/, never ./hakm: the release workflow runs make test,
# then make ARCH=<release flag>, and a ./hakm left by the test would have been
# taken as up to date and shipped built for the runner's CPU
$(B)/hakm-wire: cli/main.c $(SRC) $(wildcard src/*.h include/*.h) | $(B)
	$(CC) $(CFLAGS) -o $@ cli/main.c $(SRC) $(LDLIBS)
wire-check: $(B)/hakm-wire
	@w=$$(sed -n 's/^#define HAKM_WIRE \([0-9][0-9]*\).*/\1/p' src/hakm_api.h); \
	[ -n "$$w" ] || { echo "wire-check: no HAKM_WIRE in src/hakm_api.h"; exit 1; }; \
	$(B)/hakm-wire --version | grep -q "^hakm v[0-9.]* wire $$w " || { echo "wire-check: hakm --version does not say wire $$w: $$($(B)/hakm-wire --version)"; exit 1; }; \
	echo "wire-check: hakm --version says wire $$w"

# hakm's own sources with the release flags and warnings as errors. the tests
# build without -ffast-math, so they never saw clang call quantize.c's
# INFINITY undefined under it (the fallback it guarded could be folded away)
werror-check:
	@for f in cli/main.c $(SRC); do $(CC) $(CFLAGS) -Werror -c $$f -o /dev/null || exit 1; done
	@for f in cli/train.c src/train.c src/iloss.c; do $(CC) -O3 -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Werror $(PLAT_CFLAGS) $(if $(filter 1,$(GPU)),-DHAKM_GPU,) -c $$f -o /dev/null || exit 1; done
	@echo "werror-check: hakm and hakm-train compile clean with the release flags"

# convert an ollama/HF gguf into our native format
%.mlf2:
	@echo "run: python3 tools/gguf2mlf.py <model.gguf> $@"

clean:
	rm -rf hakm hakm-train $(B) $(LIBA) libhakm-ios.a $(EMBED_OBJ) $(OBJ)
	rm -rf test_quant test_kdot test_api test_kvc test_attn test_arch test_iloss test_quantize test_q8 test_load test_tok test_sample test_serve *.dSYM

# The NEON paths, compiled for arm64 with warnings as errors. x86 builds never see that
# code, and v0.0.4's first tag failed on both ARM builders for a missing include.
# Needs a clang that can target arm64 (Apple's can); elsewhere it says so and passes.
# arm-check: the NEON dots RUN on this host through a scalar model of the
# intrinsics (tests/neon/arm_neon.h) and must print plain C's bits, then every
# file compiles for arm64 with and without sdot (needs a compiler that can
# target arm64; skipped otherwise)
NEON_CC = $(CC) -O2 -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -Iinclude -Isrc -U__ARM_NEON -U__ARM_FEATURE_DOTPROD
arm-check: | $(B)
	@$(NEON_CC) -o $(B)/neon_plain tests/test_neon.c src/quant.c -lm && \
	$(NEON_CC) -D__ARM_NEON -Itests/neon -o $(B)/neon_emu tests/test_neon.c src/quant.c -lm && \
	$(NEON_CC) -D__ARM_NEON -D__ARM_FEATURE_DOTPROD -Itests/neon -o $(B)/neon_emu_dot tests/test_neon.c src/quant.c -lm && \
	$(B)/neon_plain > $(B)/neon_plain.txt && $(B)/neon_emu > $(B)/neon_emu.txt && $(B)/neon_emu_dot > $(B)/neon_emu_dot.txt && \
	cmp -s $(B)/neon_plain.txt $(B)/neon_emu.txt && cmp -s $(B)/neon_plain.txt $(B)/neon_emu_dot.txt || \
		{ echo "arm-check: the NEON dots (modelled) differ from plain C"; exit 1; }; \
	echo "arm-check: the NEON dots, run through the model, give plain C's bits (with and without sdot)"
	@$(NEON_CC) -pthread $(SAN) -DHAKM_NEON_MODEL -D__ARM_NEON -Itests/neon -o $(B)/attn_neon tests/test_attn.c src/loader.c src/quant.c src/nn.c -lm -lpthread && \
	$(B)/attn_neon > $(B)/attn_neon.txt || { cat $(B)/attn_neon.txt; echo "arm-check: test_attn fails on the arm64 path (modelled)"; exit 1; }; \
	echo "arm-check: test_attn passes on the arm64 path (modelled): a batch gives decode's bits there too"
	@if printf 'int x;' | $(CC) -mavx2 -mfma -mf16c -x c -c - -o /dev/null 2>/dev/null; then \
	$(NEON_CC) -pthread -mavx2 -mfma -mf16c -o $(B)/xarch_x86 tests/test_xarch.c src/loader.c src/quant.c src/nn.c -lm -lpthread && \
	$(NEON_CC) -pthread -DHAKM_NEON_MODEL -D__ARM_NEON -D__ARM_FEATURE_DOTPROD -Itests/neon -o $(B)/xarch_neon tests/test_xarch.c src/loader.c src/quant.c src/nn.c -lm -lpthread && \
	$(B)/xarch_x86 > $(B)/xarch_x86.txt && $(B)/xarch_neon > $(B)/xarch_neon.txt && cmp -s $(B)/xarch_x86.txt $(B)/xarch_neon.txt || \
		{ echo "arm-check: attention or the eight-row packs differ between x86 and arm64 (modelled)"; exit 1; }; \
	echo "arm-check: attention, softmax, SwiGLU and the eight-row packs give the same bits on x86 and arm64 (modelled)"; fi
	@if ! printf 'int x;' | $(CC) -target arm64-apple-macos11 -x c -c - -o /dev/null 2>/dev/null; then \
		echo "arm-check: this compiler cannot target arm64, skipped"; exit 0; fi; \
	for m in armv8-a armv8.2-a+dotprod; do for f in src/*.c cli/*.c tests/*.c; do \
		$(CC) -target arm64-apple-macos11 -march=$$m -std=c11 -D_DEFAULT_SOURCE -O2 -Wall -Wextra -Werror \
			-Iinclude -Isrc -c $$f -o /dev/null || exit 1; done; done; \
	echo "arm-check: every NEON path compiles for arm64 (armv8-a and +dotprod)"

# iOS runs no other program, so an app there links the engine and calls
# hakm_serve itself (src/hakm_api.h). `make ios` builds libhakm-ios.a for an
# iPhone; IOS_CPU=apple-a13 adds the int8 dot (sdot) of an iPhone 11 or
# later, which the default leaves out so it runs on any 64-bit iPhone.
# ios-check: the library compiles both ways with warnings as errors (skipped
# without Xcode's iPhone SDK).
IOS_MIN ?= 16.0
IOS_CPU ?=
IOS_CC = xcrun -sdk iphoneos clang -target arm64-apple-ios$(IOS_MIN)
IOS_CFLAGS = -O3 -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -ffast-math -pthread $(if $(IOS_CPU),-mcpu=$(IOS_CPU),)
ios: | $(B)
	@mkdir -p $(B)/ios
	@for f in $(LIB); do $(IOS_CC) $(IOS_CFLAGS) -c $$f -o $(B)/ios/$$(basename $$f .c).o || exit 1; done
	xcrun -sdk iphoneos libtool -static -o libhakm-ios.a $(patsubst src/%.c,$(B)/ios/%.o,$(LIB))
ios-check:
	@if ! xcrun -sdk iphoneos --show-sdk-path >/dev/null 2>&1; then echo "ios-check: no iPhone SDK, skipped"; exit 0; fi; \
	for c in "" -mcpu=apple-a13; do for f in $(LIB); do \
		$(IOS_CC) $(IOS_CFLAGS) $$c -Werror -c $$f -o /dev/null || exit 1; done; done; \
	echo "ios-check: the library compiles for iPhone (arm64, with and without sdot)"

# wasi-check: Spelaeum's page trains in a browser tab on the trainer's files
# built for wasm32-wasip1 with wasi-sdk (its Makefile's WASMFLAGS, mirrored
# here), so they must compile there too, warnings as errors. Skipped without
# wasi-sdk where hako-studio's make toolchain puts it.
WASI_VER ?= 33.0
WASI_DIR ?= $(HOME)/.hako/toolchains/wasi-sdk-$(WASI_VER)-$(shell uname -m)-macos
WASI_CFLAGS = --target=wasm32-wasip1 --sysroot=$(WASI_DIR)/share/wasi-sysroot -O3 -msimd128 -std=c11 \
	-D_DEFAULT_SOURCE -D_WASI_EMULATED_MMAN -D_WASI_EMULATED_GETPID -Isrc -Iinclude -Wall -Wextra
WASI_SRC = src/train.c src/iloss.c src/nn.c src/quant.c src/loader.c src/bpe.c
wasi-check:
	@if [ ! -x "$(WASI_DIR)/bin/clang" ]; then echo "wasi-check: no wasi-sdk at $(WASI_DIR), skipped"; exit 0; fi; \
	for f in $(WASI_SRC); do $(WASI_DIR)/bin/clang $(WASI_CFLAGS) -Werror -c $$f -o /dev/null || exit 1; done; \
	echo "wasi-check: the trainer's files compile for wasm32-wasip1 (Spelaeum's page)"

.PHONY: wire-check all clean lib ios ios-check wasi-check test train arm-check werror-check qwen35-check $(TESTS)
lib: $(LIBA)
