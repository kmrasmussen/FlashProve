# FlashProve / KV-Prove Project 2 (P2-M3)
# Build libkvprove_greenctx.so (CUDA 12.4+ Green Context runtime)
#
# Examples:
#   make                      # Default sm_89 (NVIDIA L4 / RTX 4090)
#   make CUDA_ARCH=sm_90a     # NVIDIA H100 SXM5
#   make CUDA_ARCH=sm_120     # NVIDIA RTX 5090

NVCC      ?= nvcc
CUDA_ARCH ?= sm_89
TARGET    := libkvprove_greenctx.so
SRC       := green_ctx_runtime.cu

NVCCFLAGS := -O3 -std=c++17 -arch=$(CUDA_ARCH) -Xcompiler -fPIC -shared
LDFLAGS   := -lcuda

.PHONY: all clean info

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -f $(TARGET)

info:
	@echo "NVCC=$(NVCC) CUDA_ARCH=$(CUDA_ARCH) TARGET=$(TARGET)"
