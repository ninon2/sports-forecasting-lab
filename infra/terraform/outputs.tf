output "data_bucket" {
  description = "Bucket S3 des données (privé, chiffré, versionné)."
  value       = aws_s3_bucket.data.bucket
}

output "ecr_repository_url" {
  description = "Adresse du registre d'images."
  value       = aws_ecr_repository.app.repository_url
}

output "github_push_role_arn" {
  description = "Rôle à indiquer dans la CI (aws-actions/configure-aws-credentials, role-to-assume)."
  value       = aws_iam_role.github_push.arn
}
