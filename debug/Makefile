# vortice debug / oracle tasks. Run from debug/.
#
#   make test                       the oracle tooling's own tests
#   make scenarios                  list validation scenarios
#   make capture S=cs120_day J=8    the prototype reference store -> stores/ref/cs120_day
#   make determinism S=cs120_day    capture the prototype twice (1 worker, J workers) and diff
#   make compare S=cs120_day        stores/ref/S vs stores/cand/S, report in reports/S.md
#   make show S=cs120_day P=2025-01-15T12:00 [STAGE=flux_l3]
#   make bench [REBUILD=1]          cs120_month from TOA5 on 1 and 8 workers -> bench.log

REF ?= ../../vortice-prototype
VPY ?= ../.venv/bin/python
# The reference's interpreter when it is there (it runs the captures), else vortice's.
PY ?= $(if $(wildcard $(REF)/.venv/bin/python),$(REF)/.venv/bin/python,$(VPY))
J ?= 4
S ?= cs120_day

.PHONY: test scenarios capture determinism cand compare outputs show bench clean-stores

test:
	$(PY) -m pytest -q -p no:cacheprovider -o addopts="" tests

scenarios:
	$(PY) -m oracle.scenario list

capture:
	$(PY) -m oracle.scenario capture $(S) -j $(J) --replace

determinism:
	$(PY) -m oracle.scenario capture $(S) -j 1 --out stores/det/$(S).seq --replace
	$(PY) -m oracle.scenario capture $(S) -j $(J) --out stores/det/$(S).par --replace
	$(PY) -m oracle.compare stores/det/$(S).seq stores/det/$(S).par

cand:  ## vortice candidate store for S (translate + capture)
	$(VPY) -m oracle.translate scenarios/generated/$(S).toml scenarios/generated/v/$(S)
	$(VPY) -m oracle.cand_capture $(S) $(if $(START),--start $(START)) $(if $(END),--end $(END))

compare:
	@mkdir -p reports
	$(PY) -m oracle.compare stores/ref/$(S) stores/cand/$(S) --report reports/$(S).md

outputs:  ## the reference's final table against vortice's tables (VAL-12)
	$(PY) -m oracle.compare_outputs stores/ref/$(S) stores/cand/$(S)

show:
	$(PY) -m oracle.show stores/ref/$(S) --period $(P) $(if $(STAGE),--stage $(STAGE)) \
		$(if $(wildcard stores/cand/$(S)),--other stores/cand/$(S))

bench:  ## the month benchmark (TST-9): timings appended to bench.log
	$(VPY) -m oracle.bench $(if $(REBUILD),--rebuild)

clean-stores:
	rm -rf stores/det
