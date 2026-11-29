# The Bedrock quota chat runs into, read so every plan shows its current value.
#
# Opus 4.6 (chat, and the judge by default) is allowed 5 requests a minute on
# this account, against an AWS default of 10,000 (checked 2026-11-29): one
# conversation's turn is up to 5 calls (4 tool rounds and a final reply), so a
# single user can be refused mid-turn, and eval-curation paces itself to
# REQUESTS_PER_MINUTE (llm/client.RequestPacer) to avoid being refused.
#
# The 5 is a limit AWS set on this account, below the default, and Terraform
# cannot raise it: RequestServiceQuotaIncrease only accepts a value above the
# default (the 2026-11-28 apply was refused for asking 50). An increase is a
# support case, infra/README.md step 6. When AWS grants one, this output shows
# it: raise REQUESTS_PER_MINUTE to match.
#
# Chat runs on the global inference profile, so the global quota is the one
# that counts, not the cross-region (geographic) one of the same name.

locals {
  # Must name chat_model_id's quota exactly: the data source looks it up by name.
  chat_requests_quota_name = "Global cross-region model inference requests per minute for Anthropic Claude Opus 4.6 V1"
}

data "aws_servicequotas_service_quota" "chat_requests_per_minute" {
  service_code = "bedrock"
  quota_name   = local.chat_requests_quota_name
}

output "chat_requests_per_minute" {
  description = "Requests a minute AWS applies to chat_model_id on this account. Keep REQUESTS_PER_MINUTE at this value."
  value       = data.aws_servicequotas_service_quota.chat_requests_per_minute.value
}
