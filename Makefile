IMAGE_NAME = call-me-maybe-image
CONTAINER_NAME = call-me-maybe-dev
SHELL := /bin/bash

HF_CACHE := $(HOME)/.cache/huggingface
UV_CACHE := $(HOME)/.cache/uv

# Extra args: make run ARGS="--visualize"
ARGS ?=

DOCKER_RUN = docker run --rm -it \
	--user 0:0 \
	-e PYTHONDONTWRITEBYTECODE=1 \
	-v "$$(pwd):/app:z" \
	-v "$(HF_CACHE):/home/appuser/.cache/huggingface:z" \
	--name $(CONTAINER_NAME) \
	$(IMAGE_NAME)

DOCKER_RUN_GUI = docker run --rm -it \
	--user 0:0 \
	-e PYTHONDONTWRITEBYTECODE=1 \
	-p 8000:8000 \
	-v "$$(pwd):/app:z" \
	-v "$(HF_CACHE):/home/appuser/.cache/huggingface:z" \
	--name $(CONTAINER_NAME) \
	$(IMAGE_NAME)

.PHONY: help install run gui run-math run-strings run-regex run-basic run-extended run-hard run-models run-models-parallel debug lint lint-strict test shell clean fclean

# -----------------------------------------------------------------------------
# All rules are containerized (Docker)
# -----------------------------------------------------------------------------

help:
	@echo "Call Me Maybe - comandos disponibles"
	@echo ""
	@echo "  make install            Construye la imagen Docker (dependencias)"
	@echo "  make run                Ejecuta en Docker + dashboard (http://localhost:8000)"
	@echo "  make gui                Alias de make run"
	@echo "  make run-basic          Run con prompts/defs por defecto (basic)"
	@echo "  make run-math           Run con tests/defs de matemáticas"
	@echo "  make run-strings        Run con tests/defs de strings"
	@echo "  make run-regex          Run con tests/defs de regex"
	@echo "  make run-extended       Run con tests/defs extendidos"
	@echo "  make run-hard           Run con pruebas duras (hard JSON)"
	@echo "  make run-models         Prueba varios modelos en paralelo (MODELS=\"m1,m2\")"
	@echo "  make run-models-parallel Igual que run-models (explícito paralelo)"
	@echo "  make debug              Ejecuta en modo debug (pdb) en Docker"
	@echo "  make lint               flake8 + mypy en Docker"
	@echo "  make lint-strict        flake8 + mypy --strict en Docker"
	@echo "  make test               pytest en Docker"
	@echo "  make shell              Shell dentro del contenedor"
	@echo "  make clean              Limpia caches/local + Docker"
	@echo "  make fclean             clean + borra caches de modelos/uv"
	@echo ""
	@echo "Ejemplos:"
	@echo "  make run ARGS=\"--model Qwen/Qwen3-0.6B\""
	@echo "  make run ARGS=\"--input data/input/function_calling_tests_hard.json --functions_definition data/input/functions_definition_hard.json\""
	@echo "  make run-models MODELS=\"Qwen/Qwen3-0.6B,Qwen/Qwen2.5-0.5B-Instruct\""
	@echo "  make run ARGS=\"--models Qwen/Qwen3-0.6B,Qwen/Qwen2.5-0.5B-Instruct --sequential\"" 

install:
	@mkdir -p $(HF_CACHE)
	@docker build -t $(IMAGE_NAME) .
	@echo -e "\e[1;32mDocker image built (dependencies baked in)\e[0m"

run:
	@mkdir -p $(HF_CACHE)
	@echo -e "\e[1;36mDashboard: http://localhost:8000\e[0m"
	@bash ./open_dashboard.sh 8000 &
	@$(DOCKER_RUN_GUI) bash -c "chown -R 0:0 /app /home/appuser/.cache/huggingface && python -m src --gui --port 8000 $(ARGS)"

# Alias retained for convenience; same behaviour as make run.
gui: run

run-basic:
	@$(MAKE) run ARGS="--input data/input/function_calling_tests_basic.json"

run-math:
	@$(MAKE) run ARGS="--input data/input/function_calling_tests_math.json --functions_definition data/input/functions_definition_math.json"

run-strings:
	@$(MAKE) run ARGS="--input data/input/function_calling_tests_strings.json --functions_definition data/input/functions_definition_text.json"

run-regex:
	@$(MAKE) run ARGS="--input data/input/function_calling_tests_regex.json --functions_definition data/input/functions_definition_text.json"

run-extended:
	@$(MAKE) run ARGS="--input data/input/function_calling_tests_extended.json --functions_definition data/input/functions_definition_extended.json"

run-hard:
	@$(MAKE) run ARGS="--input data/input/function_calling_tests_hard.json --functions_definition data/input/functions_definition_hard.json"

# Example multi-model test (edita MODELS=... según lo que tengas disponible)
MODELS ?= Qwen/Qwen3-0.6B
run-models:
	@$(MAKE) run ARGS="--input data/input/function_calling_tests_basic.json --models $(MODELS) --parallel"

run-models-parallel:
	@$(MAKE) run ARGS="--input data/input/function_calling_tests_basic.json --models $(MODELS) --parallel"


debug:
	@mkdir -p $(HF_CACHE)
	@$(DOCKER_RUN) bash -c "chown -R 0:0 /app /home/appuser/.cache/huggingface && python -m pdb -m src $(ARGS)"

lint:
	@mkdir -p $(HF_CACHE)
	@docker run --rm --user 0:0 -e PYTHONDONTWRITEBYTECODE=1 \
		-v "$$(pwd):/app:z" $(IMAGE_NAME) \
		bash -c "flake8 . --extend-exclude=llm_sdk && mypy . --exclude=llm_sdk --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs"

lint-strict:
	@mkdir -p $(HF_CACHE)
	@docker run --rm --user 0:0 -e PYTHONDONTWRITEBYTECODE=1 \
		-v "$$(pwd):/app:z" $(IMAGE_NAME) \
		bash -c "flake8 . --extend-exclude=llm_sdk && mypy . --exclude=llm_sdk --strict"

test:
	@mkdir -p $(HF_CACHE)
	@docker run --rm --user 0:0 -e PYTHONDONTWRITEBYTECODE=1 \
		-v "$$(pwd):/app:z" $(IMAGE_NAME) \
		bash -c "python -m pytest -q"

shell:
	@mkdir -p $(HF_CACHE)
	@$(DOCKER_RUN) /bin/bash

clean:
	@echo "Cleaning local caches and generated outputs..."
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@rm -rf .mypy_cache .pytest_cache .ruff_cache build dist
	@rm -f data/output/*.json
	@echo "Cleaning Docker environment..."
	@docker rm -f $(CONTAINER_NAME) 2>/dev/null || true
	@docker rmi -f $(IMAGE_NAME) 2>/dev/null || true
	@docker image prune -f 2>/dev/null || true
	@docker builder prune -f 2>/dev/null || true
	@echo -e "\e[1;32mDocker and local residues cleaned\e[0m"

fclean: clean
	@echo "Removing model weights and uv package cache..."
	@rm -rf $(HF_CACHE) $(UV_CACHE)
	@echo -e "\e[1;32mAll caches removed\e[0m"
