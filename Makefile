# Porous-electrode current-split platform
#
# numpy may live in user site-packages on locked-down hosts; export SITE so
# `make test` works without installing into the system interpreter.
SITE := $(shell python3 -c 'import site;print(site.getusersitepackages())' 2>/dev/null)
export PYTHONPATH := src:$(SITE)

.PHONY: test test-slo bench demo compile clean

test:           ## fast functional suite (small control volumes)
	python3 -m unittest discover -s tests

test-slo:       ## full 200k-CV memory/latency SLO tests
	SLOW=1 python3 -m unittest tests.test_slo

bench:          ## print the scale SLO benchmark report
	python3 -m benchmarks.bench_scale

demo:           ## end-to-end physics behavior demonstration
	python3 -m benchmarks.demo_split

compile:
	python3 -m py_compile src/porous_electrode/*.py benchmarks/*.py tests/*.py

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
