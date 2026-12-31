variable "region" {
  description = "Région AWS (Paris par défaut)."
  type        = string
  default     = "eu-west-3"
}

variable "project" {
  description = "Nom du projet, utilisé pour nommer les ressources."
  type        = string
  default     = "sports-forecasting-lab"
}

variable "github_repository" {
  description = "Dépôt GitHub autorisé à publier des images, au format propriétaire/nom."
  type        = string
  default     = "ninon2/sports-forecasting-lab"

  validation {
    condition     = can(regex("^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", var.github_repository))
    error_message = "Format attendu : propriétaire/nom."
  }
}

variable "create_github_oidc_provider" {
  description = "Créer le fournisseur d'identité GitHub (un seul par compte AWS : false s'il existe déjà)."
  type        = bool
  default     = true
}
