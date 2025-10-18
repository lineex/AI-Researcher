# Load environment variables from .env if present
ifneq (,$(wildcard .env))
include .env
export
endif

.PHONY: run-gui run-smoke

run-gui:
	python3 web_ai_researcher.py

run-smoke:
	python3 scripts/smoke_llm.py
