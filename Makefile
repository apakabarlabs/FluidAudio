JOBS = $(shell echo $$(( $$(sysctl -n hw.ncpu) / 2 )))
FILES ?= Sources Tests

.PHONY: build test-build test test-run format lint

build:
	swift build -j $(JOBS)

test-build:
	swift build --build-tests -j $(JOBS)

test:
	time-limit 560 $(MAKE) test-run

test-run:
	swift test -j $(JOBS) $(if $(TEST),--filter '$(TEST)')

format:
	swift format --in-place --recursive --configuration .swift-format $(FILES)

lint:
	swift format lint --strict --recursive --configuration .swift-format $(FILES)
