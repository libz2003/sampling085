CXX ?= c++
PYTHON ?= python3
CPPFLAGS += -Iinclude -Isrc -Ibuild
CXXFLAGS ?= -O3 -DNDEBUG
CXXFLAGS += -std=c++17 -Wall -Wextra
OS := $(shell uname -s)
ifeq ($(OS),Darwin)
  LIB := build/libsampling085.dylib
  SHARED := -dynamiclib -Wl,-install_name,@rpath/libsampling085.dylib
  RPATH := -Wl,-rpath,@loader_path
  MLP_FLAGS := -DS85_ACCELERATE -framework Accelerate
else
  LIB := build/libsampling085.so
  SHARED := -shared
  DL_FLAGS := -ldl
  RPATH := -Wl,-rpath,'$$ORIGIN'
  ifeq ($(shell pkg-config --exists openblas 2>/dev/null && echo yes),yes)
    MLP_FLAGS := -DS85_OPENBLAS $(shell pkg-config --cflags --libs openblas)
  endif
endif
.PHONY: all test certify certify-phase certify-intermediate certify-small certify-gap bench bench-sampler clean
all: $(LIB) build/benchmark
build:
	mkdir -p build
build/tables.inc: reference/strategies.json reference/small_budget_upper.json reference/phase_small_tables.json tools/compile_tables.py | build
	$(PYTHON) tools/compile_tables.py $< $@
$(LIB): src/sampling085.cpp src/certified_worker.hpp src/rank_lattice.hpp src/random.hpp include/sampling085.h build/tables.inc
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC $(SHARED) $< $(DL_FLAGS) -o $@
build/benchmark: bench/benchmark.cpp src/random.hpp include/sampling085.h $(LIB)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -Lbuild -lsampling085 $(RPATH) $(MLP_FLAGS) -o $@
build/benchmark_sampler: bench/sampler.cpp src/random.hpp include/sampling085.h | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(DL_FLAGS) -o $@
bench-sampler: $(LIB) build/benchmark_sampler
	./build/benchmark_sampler --library ./$(LIB)
test: $(LIB)
	$(PYTHON) -m unittest discover -s tests -v
certify: certify-gap certify-phase
	$(PYTHON) reference/verify_bounds.py 2 3 4 5
	$(PYTHON) reference/verify_bounds.py --max-scaled 17/20 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20
certify-gap:
	$(PYTHON) reference/verify_gap.py
certify-small:
	$(PYTHON) reference/small_budget_lower.py
	CXX="$(CXX)" $(PYTHON) reference/small_budget_lower_5.py
	$(PYTHON) reference/verify_bounds.py --tables reference/small_budget_upper.json --max-scaled 0.84954176
certify-intermediate:
	$(PYTHON) reference/phase_chain.py
	$(PYTHON) reference/verify_bounds.py --tables reference/phase_small_tables.json --max-scaled 17/20
certify-phase:
	$(PYTHON) reference/phase_grid.py
bench: all
	VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ./build/benchmark
clean:
	rm -rf build
