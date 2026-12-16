CXX ?= g++
NVCC ?= nvcc
CUDA_ARCH ?= native
HOST = main.cpp cpu.cpp selector.cpp benchmark.cpp
DEVICE = gpu.cu matrix.cu convolution.cu

.PHONY: all cpu gpu test clean
all: gpu

gpu:
	$(NVCC) -std=c++17 -O3 -arch=$(CUDA_ARCH) -DUSE_CUDA -DARCH_NAME=$(CUDA_ARCH) -Xcompiler=-fopenmp $(HOST) $(DEVICE) -o adaptive

cpu:
	$(CXX) -std=c++17 -O3 -fopenmp -Wall -Wextra $(HOST) -o adaptive

test: cpu
	./adaptive test

clean:
ifeq ($(OS),Windows_NT)
	if exist adaptive.exe del /q adaptive.exe
else
	$(RM) adaptive
endif
