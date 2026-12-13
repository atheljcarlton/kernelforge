NVCC ?= nvcc
NVCCFLAGS ?= -O3 -std=c++17 -lineinfo -gencode arch=compute_120,code=sm_120
BIN := build/kernelbench

.PHONY: build serve test audit clean optimize verify
build: $(BIN)
$(BIN): cuda/bench.cu
	mkdir -p build
	$(NVCC) $(NVCCFLAGS) -o $@ $< -lcublas
serve:
	python3 -m backend.server
benchmark: build
	python3 -m backend.cli --sizes 128,256,512 --iterations 30
test:
	python3 -m unittest discover -s tests -v
audit:
	python3 -m backend.cli --audit
clean:
	rm -rf build

optimize: build
	python3 -m optimizer.cli --size 512 --budget 12
verify:
	bash scripts/verify.sh
