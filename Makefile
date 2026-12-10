CXX ?= c++
PYTHON ?= python3
CPPFLAGS += -Iinclude -Isrc -Idata
CXXFLAGS ?= -O3 -DNDEBUG
CXXFLAGS += -std=c++17 -Wall -Wextra
OS := $(shell uname -s)
ifeq ($(OS),Darwin)
  LIB := build/libsampling085.dylib
  SHARED := -dynamiclib -Wl,-install_name,@rpath/libsampling085.dylib
  BENCH_SHARED := -dynamiclib
  RPATH := -Wl,-rpath,@loader_path
  MLP_FLAGS := -DS85_ACCELERATE -framework Accelerate
else
  LIB := build/libsampling085.so
  SHARED := -shared
  BENCH_SHARED := -shared
  DL_FLAGS := -ldl
  RPATH := -Wl,-rpath,'$$ORIGIN'
  ifeq ($(shell pkg-config --exists openblas 2>/dev/null && echo yes),yes)
    MLP_FLAGS := -DS85_OPENBLAS $(shell pkg-config --cflags --libs openblas)
  endif
endif
.PHONY: all test test-native certify certify-phase certify-intermediate certify-small certify-gap bench bench-sampler clean
all: $(LIB) build/benchmark
build:
	mkdir -p build
NATIVE_HEADERS := $(wildcard src/certified*.hpp) src/rank_lattice.hpp src/random.hpp include/sampling085.h third_party/wide-integer/uintwide_t.h
build/coefficients.o: src/coefficient_data.S data/finite.s85 data/grids.s85 | build
	$(CXX) -fPIC -c $< -o $@
$(LIB): src/sampling085.cpp src/certified_sampler.cpp $(NATIVE_HEADERS) data/small_tables.inc build/coefficients.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC $(SHARED) src/sampling085.cpp src/certified_sampler.cpp build/coefficients.o -o $@
.PHONY: regenerate-tables
regenerate-tables:
	$(PYTHON) tools/compile_tables.py reference/strategies.json data/small_tables.inc
	$(PYTHON) tools/pack_native.py
build/benchmark: bench/benchmark.cpp src/random.hpp include/sampling085.h $(LIB)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -Lbuild -lsampling085 $(RPATH) $(MLP_FLAGS) -o $@
build/benchmark_sampler: bench/sampler.cpp src/random.hpp include/sampling085.h | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(DL_FLAGS) -o $@
bench-sampler: $(LIB) build/benchmark_sampler
	./build/benchmark_sampler --library ./$(LIB)
.PHONY: bench-step-timer
bench-step-timer: $(LIB) build/step_timer$(suffix $(LIB))
build/step_timer$(suffix $(LIB)): bench/step_timer.cpp include/sampling085.h | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC $(BENCH_SHARED) $< -o $@
build/test_native: tests/native_standalone.cpp include/sampling085.h $(LIB)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -Lbuild -lsampling085 $(RPATH) -o $@
test-native: build/test_native
	PATH=/no-executables ./build/test_native
test: test-native
	$(PYTHON) -m unittest discover -s tests -v
certify: certify-gap certify-phase check-native-data
	$(PYTHON) reference/verify_bounds.py 2 3 4 5
	$(PYTHON) reference/verify_bounds.py --max-scaled 17/20 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20
.PHONY: check-native-data
check-native-data: | build
	$(PYTHON) tools/compile_tables.py reference/strategies.json build/checked_tables.inc
	cmp data/small_tables.inc build/checked_tables.inc
	$(PYTHON) tools/pack_native.py --check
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
