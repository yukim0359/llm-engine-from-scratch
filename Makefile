SHELL := /bin/bash

.PHONY: build test format

build:
	cmake --build build -j

test: build
	./build/tests/engine_tests $(if $(FILTER),--gtest_filter='$(FILTER)')

format:
	clang-format -i include/*.{hpp,cuh} src/*.{cu,cpp} src/ops/*.cu examples/*.cpp tests/*.{cpp,hpp}
