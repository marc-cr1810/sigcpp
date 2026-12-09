BUILD_DIR ?= build
JOBS      ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
CMAKE     ?= cmake
CTEST     ?= ctest
PREFIX    ?= /usr/local

.PHONY: all release debug test bench format install clean

all: release

release:
	$(CMAKE) -B $(BUILD_DIR)/release -S . -G Ninja -DCMAKE_BUILD_TYPE=Release $(CMAKE_ARGS)
	$(CMAKE) --build $(BUILD_DIR)/release --parallel $(JOBS)

debug:
	$(CMAKE) -B $(BUILD_DIR)/debug -S . -G Ninja -DCMAKE_BUILD_TYPE=Debug $(CMAKE_ARGS)
	$(CMAKE) --build $(BUILD_DIR)/debug --parallel $(JOBS)

test: release
	$(CTEST) --test-dir $(BUILD_DIR)/release --output-on-failure -j $(JOBS)

bench: release
	./$(BUILD_DIR)/release/sigcpp-bench

install: release
	$(CMAKE) --install $(BUILD_DIR)/release --prefix $(PREFIX)

format:
	@if command -v clang-format >/dev/null 2>&1; then \
	  find include src tests tools -type f \( -name '*.hpp' -o -name '*.cpp' \) -exec clang-format -i {} +; \
	  echo "Formatted sources with clang-format."; \
	else \
	  echo "clang-format not found; skipping."; \
	fi

clean:
	rm -rf $(BUILD_DIR)
