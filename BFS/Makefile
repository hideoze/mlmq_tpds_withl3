CC ?= nvcc
ARCH ?= sm_80
COMPUTE := $(subst sm_,compute_,$(ARCH))
EXTRA_FLAGS ?=

NVCC_FLAGS := -O3 -m64 -gencode=arch=$(COMPUTE),code=$(ARCH) -rdc=true \
              -Xptxas -v -w $(EXTRA_FLAGS)

all: mlmq_bfs

mlmq_bfs: bfs.cu ../SSSP/csr_graph.cu ../SSSP/csr_graph.h ../SSSP/benchmark.h
	$(CC) bfs.cu ../SSSP/csr_graph.cu -o $@ $(NVCC_FLAGS) -I../core/include -I../SSSP -lcuda -lcudart

clean:
	rm -f mlmq_bfs

.PHONY: all clean
