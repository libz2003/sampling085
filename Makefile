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
  RPATH := -Wl,-rpath,'$$ORIGIN'
  ifeq ($(shell pkg-config --exists openblas 2>/dev/null && echo yes),yes)
    MLP_FLAGS := -DS85_OPENBLAS $(shell pkg-config --cflags --libs openblas)
  endif
endif
.PHONY: all test certify bench clean
all: $(LIB) build/benchmark
build:
	mkdir -p build
build/tables.inc: reference/strategies.json tools/compile_tables.py | build
	$(PYTHON) tools/compile_tables.py $< $@
$(LIB): src/sampling085.cpp src/rank_lattice.hpp src/random.hpp include/sampling085.h build/tables.inc
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC $(SHARED) $< -o $@
build/benchmark: bench/benchmark.cpp src/random.hpp include/sampling085.h $(LIB)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -Lbuild -lsampling085 $(RPATH) $(MLP_FLAGS) -o $@
test: $(LIB)
	$(PYTHON) -m unittest discover -s tests -v
certify:
	$(PYTHON) reference/verify_bounds.py
bench: all
	VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ./build/benchmark
clean:
	rm -rf build
