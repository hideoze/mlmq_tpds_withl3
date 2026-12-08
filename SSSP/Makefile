CC ?= nvcc
ARCH ?= sm_80
COMPUTE := $(subst sm_,compute_,$(ARCH))

INCLUDE_DIR := ../core/include
LFLAGS := -lcuda -lcudart
EXTRA_FLAGS ?=

# Default clean timing build (WORK_COUNT=false, no L3, zero Boost dependency)
NVCC_FLAGS := -O3 -m64 -gencode=arch=$(COMPUTE),code=$(ARCH) -rdc=true \
              -Xptxas -v -w $(EXTRA_FLAGS)

TARGET ?= mlmq_sssp

all: $(TARGET)

$(TARGET): main.cu csr_graph.cu sssp_run.cu sssp.cuh paras.h benchmark.h \
           $(INCLUDE_DIR)/common.h $(INCLUDE_DIR)/ml_queue.cuh \
           $(INCLUDE_DIR)/l1_queue.cuh $(INCLUDE_DIR)/l2_queue.cuh \
           $(INCLUDE_DIR)/graph_info.h $(INCLUDE_DIR)/adaptive.h
	$(CC) main.cu csr_graph.cu sssp_run.cu -o $@ $(NVCC_FLAGS) -I$(INCLUDE_DIR) $(LFLAGS)

# Convenience targets for HPDC ablation & profiling builds
unified:
	$(MAKE) TARGET=mlmq_unified EXTRA_FLAGS="-DUNIFIED_PERSISTENT_KERNEL=true $(EXTRA_FLAGS)"

rcd:
	$(MAKE) TARGET=mlmq_rcd EXTRA_FLAGS="-DRCD_DIAG=true -DWORK_COUNT=true $(EXTRA_FLAGS)"

cycles:
	$(MAKE) TARGET=mlmq_cycles EXTRA_FLAGS="-DUNIFIED_PERSISTENT_KERNEL=true -DCYCLE_BREAKDOWN=true $(EXTRA_FLAGS)"

clean:
	rm -f mlmq_sssp mlmq_unified mlmq_rcd mlmq_cycles main

.PHONY: all unified rcd cycles clean