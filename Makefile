# Commandes courantes. « make help » pour la liste.
PY ?= python3
.DEFAULT_GOAL := help

help: ## Affiche cette aide
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

install: ## Installe les dépendances de développement
	$(PY) -m pip install -r requirements-dev.txt

lint: ## Analyse statique du code (ruff)
	$(PY) -m ruff check .

test: ## Lance les 117 tests (sans réseau)
	$(PY) -m pytest -q

security: ## Analyse de sécurité du code (bandit), mêmes seuils que la CI
	$(PY) -m bandit -c pyproject.toml -r agents core dashboard evaluation features ingestion models scripts simulation -lll -ii

check: lint test security ## Tous les contrôles locaux

docker-build: ## Construit l'image
	docker build -t sports-forecasting-lab:local .

docker-up: ## Lance le tableau de bord en conteneur (http://localhost:8517)
	LOCAL_UID=$$(id -u) LOCAL_GID=$$(id -g) docker compose up -d --build

docker-down: ## Arrête le conteneur
	docker compose down

timers: ## Installe et active les tâches planifiées systemd
	scripts/install_timers.sh

tf-check: ## Vérifie le code Terraform (format et validité)
	cd infra/terraform && terraform fmt -check -recursive && terraform init -backend=false -input=false && terraform validate

.PHONY: help install lint test security check docker-build docker-up docker-down timers tf-check
