CXX ?= g++
CPPFLAGS += -isystem build/include
CXXFLAGS += -Wall -Wextra -O3 -g -std=c++20
LDLIBS += -ldl -pthread
LDFLAGS += -static-libstdc++ -static-libgcc
HEADERS_REV := f2053071ea93137255b6dcf42e9b4c9e0965a44e
TINY_REV := da503a186923e659eaa1e1ecb6da55a34e47888a
AOM_REV := d772e334cc724105040382a977ebb10dfd393293
PYTHON ?= python3
PROGRAMS = caps measure av1 tile
.PHONY: all tinygrad
all: $(PROGRAMS:%=build/%) build/libmotion.so build/libresident.so

build/include/ffnvcodec/dynlink_loader.h:
	mkdir -p build
	git clone --no-checkout https://github.com/FFmpeg/nv-codec-headers.git build/headers
	git -C build/headers checkout $(HEADERS_REV)
	cp -R build/headers/include build/

tinygrad: build/tinygrad/tinygrad/runtime/ops_nv.py
build/tinygrad/tinygrad/runtime/ops_nv.py:
	mkdir -p build
	git clone --filter=blob:none --sparse https://github.com/tinygrad/tinygrad.git build/tinygrad
	git -C build/tinygrad sparse-checkout set tinygrad extra/hevc
	git -C build/tinygrad checkout $(TINY_REV)

build/%: src/%.cpp src/gpu.hpp build/include/ffnvcodec/dynlink_loader.h
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(LDFLAGS) $(LDLIBS)

build/measure: src/motion.hpp
build/av1 build/tile: src/av1.hpp

build/libmotion.so: src/operator.cpp src/motion.hpp src/gpu.hpp build/include/ffnvcodec/dynlink_loader.h
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC -shared $< -o $@ $(LDFLAGS) $(LDLIBS)
build/libresident.so: src/resident.cpp src/motion.hpp src/av1.hpp src/gpu.hpp build/include/ffnvcodec/dynlink_loader.h
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC -shared $< -o $@ $(LDFLAGS) $(LDLIBS)
build/layout.ptx: src/layout.cu
	nvcc --ptx -O3 -arch=compute_89 $< -o $@

.PHONY: test data test-mnist demo offline stage gpu-test replay hevc-test smoke templates browser tile-test trace books heldout package weights pages
weights:
	$(PYTHON) tools/fetch_weights.py
pages:
	$(PYTHON) tools/pages.py
test:
	OPENBLAS_NUM_THREADS=1 $(PYTHON) -m unittest discover -s tests -v
data:
	$(PYTHON) tools/stage.py data
books:
	$(PYTHON) tools/prepare_books.py
heldout:
	$(PYTHON) tools/heldout.py
package: test
	$(PYTHON) tools/package.py
test-mnist: data
	$(MAKE) test
offline:
	$(PYTHON) tools/demo.py --reference
demo:
	$(PYTHON) tools/demo.py
stage:
	$(PYTHON) tools/stage.py full
smoke:
	$(PYTHON) tools/demo.py --smoke
browser:
	node tests/browser.cjs
gpu-test:
	$(PYTHON) tools/replay.py gpu
replay:
	$(PYTHON) tools/replay.py all
hevc-test:
	$(PYTHON) tools/replay.py hevc
tile-test: build/tile
	$(PYTHON) tools/check_tile.py
trace: build/aom-build/aomenc
	$(PYTHON) tools/trace_tile.py

build/aom-build/aomenc: tools/force_wiener.patch
	mkdir -p build/aom
	git -C build/aom init -q
	git -C build/aom fetch --depth 1 https://aomedia.googlesource.com/aom $(AOM_REV)
	git -C build/aom checkout --detach $(AOM_REV)
	git -C build/aom restore -- av1/encoder/encoder.c
	git -C build/aom apply ../../tools/force_wiener.patch
	cmake -S build/aom -B build/aom-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DAOM_TARGET_CPU=generic -DENABLE_TESTS=0 -DENABLE_DOCS=0 -DENABLE_EXAMPLES=1 -DENABLE_TOOLS=1
	cmake --build build/aom-build -j 8 --target aomenc

templates: build/aom-build/aomenc
	mkdir -p build/generated
	$(PYTHON) tools/templates.py --bits 8 --out build/generated
	$(PYTHON) tools/templates.py --bits 10 --out build/generated
	$(PYTHON) tools/templates.py --arithmetic --out build/generated
	$(PYTHON) tools/export_filter.py --out build/generated/learned-256-8.ivf
	$(PYTHON) tools/hevc_templates.py --out build/generated
