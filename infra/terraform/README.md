# Infrastructure AWS (Terraform)

Socle pour faire tourner le projet sur AWS. **Rien n'est créé tant que personne ne lance `terraform apply`.**

| Ressource | Rôle | Sécurité |
|---|---|---|
| Clé KMS | Chiffrement des données et des images | Rotation annuelle automatique |
| Bucket S3 | Données brutes et résultats | Privé, chiffré, versionné, accès refusé sans TLS, anciennes versions purgées à 90 jours |
| Registre ECR | Images Docker | Tags immuables, scan à chaque envoi, 20 images conservées |
| Rôle IAM + OIDC GitHub | Publication d'images par la CI | Aucune clé permanente ; seule la branche `main` du dépôt peut l'obtenir ; droits limités à ce registre |

## Utilisation

```bash
cd infra/terraform
terraform init
terraform plan          # lire attentivement ce qui sera créé
terraform apply         # crée les ressources (facturées)
terraform destroy       # supprime tout (le bucket doit être vide)
```

**Coût indicatif :** environ 1 $ par mois pour la clé KMS, plus quelques centimes de stockage. À vérifier avec le
calculateur AWS avant de lancer `apply`.

## Étape suivante (non incluse)

Exécuter les tâches planifiées avec EventBridge Scheduler et ECS Fargate, à partir de l'image publiée dans ECR,
avec un rôle par tâche et les clés d'API dans Secrets Manager.
