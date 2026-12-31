# Sécurité

## Signaler une faille

Utilisez l'onglet **Security › Report a vulnerability** de ce dépôt (signalement privé). Merci de ne pas ouvrir de ticket public.

## Contrôles en place

| Risque | Contrôle | Où |
|---|---|---|
| Secret publié | Gitleaks sur tout l'historique à chaque push et pull request | `.github/workflows/ci.yml` |
| Faille dans le code | Bandit (bloquant à gravité haute, rapport complet informatif) | CI, `make security` |
| Dépendance vulnérable | Trivy sur `requirements.txt` (bloquant à gravité haute) ; versions figées ; Dependabot chaque semaine ; analyse relancée chaque lundi | CI, `.github/dependabot.yml` |
| Mauvaise configuration | Trivy sur Terraform et le Dockerfile | CI |
| Image vulnérable | Trivy sur l'image (bloquant si critique et corrigeable) ; SBOM CycloneDX conservé 30 jours | CI |
| Chaîne de livraison | Actions tierces figées par empreinte de commit ; jeton CI en lecture seule ; identifiants non conservés après le checkout | CI |
| Fuite de clé d'API | Clés hors du dépôt (`~/.config/sports-ai-lab/`, droits 600, ou `$SPORTS_AI_LAB_SECRETS`) ; test qui échoue si un fichier `.key` apparaît dans le dépôt | `core/config.py`, `tests/test_secrets.py` |
| Conteneur compromis | Image minimale figée, utilisateur non root, système de fichiers en lecture seule, aucune capacité Linux, port lié à 127.0.0.1 | `Dockerfile`, `compose.yaml` |
| Données externes piégées | Téléchargements rejetés si leur format est inattendu ; écriture atomique ; dernière copie valide conservée | modules de collecte |
| Accès cloud | Rôle IAM obtenu par OIDC (aucune clé permanente), limité à la branche `main` et au registre du projet ; données chiffrées par KMS | `infra/terraform/` |

## Exceptions acceptées

| Identifiant | Composant | Raison | Responsable | Fin |
|---|---|---|---|---|
| CVE-2026-92786 (GHSA-fhjh-xqqj-cjf5) | lightgbm ≤ 4.7.0 | Aucune version corrigée. La faille se déclenche à la lecture d'un modèle texte malveillant ; le projet ne charge jamais de modèle depuis un fichier. | Mainteneuse du dépôt | 30/06/2027 ou dès qu'un correctif paraît |

Une exception expirée fait de nouveau échouer la CI (`exp:` dans `.trivyignore`).

## Réglages GitHub à activer (hors code)

- Protection de la branche `main` : pull request et CI verte obligatoires, pas de push forcé.
- Secret scanning et push protection (Settings › Code security).
- Dependabot alerts et security updates.
