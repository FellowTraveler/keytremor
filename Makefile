PY ?= python3
VENV := .venv
VPY := $(VENV)/bin/python
SWIFTC ?= swiftc
HELPERS := $(patsubst swift/%.swift,bin/%,$(wildcard swift/*.swift))

.PHONY: venv lock test helpers clean

venv: $(VENV)/.ok

$(VENV)/.ok: requirements.lock pyproject.toml
	$(PY) -m venv $(VENV)
	$(VPY) -m pip install -q --upgrade pip
	$(VPY) -m pip install -q -r requirements.lock
	$(VPY) -m pip install -q --no-deps -e .
	touch $@

# Re-pin: install from requirements.in into a fresh venv, then freeze.
lock:
	rm -rf $(VENV)
	$(PY) -m venv $(VENV)
	$(VPY) -m pip install -q --upgrade pip
	$(VPY) -m pip install -q -r requirements.in
	$(VPY) -m pip freeze --exclude-editable > requirements.lock

test: venv
	$(VPY) -m pytest -q

helpers: $(HELPERS)

bin/%: swift/%.swift
	$(SWIFTC) -O -o $@ $<

clean:
	rm -rf $(VENV) build *.egg-info
	find bin -type f ! -name .gitkeep -delete
