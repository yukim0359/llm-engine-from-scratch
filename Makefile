SHELL := /bin/bash

.PHONY: build test format

build:
	cmake --build build -j

test: build
	./build/tests/engine_tests $(if $(FILTER),--gtest_filter='$(FILTER)')

format:
	find include src examples tests benchmarks -type f \
	  \( -name '*.hpp' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.cu' \) \
	  -print0 | xargs -0 clang-format -i
