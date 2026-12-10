---
paths:
  - "infra/**"
  - ".github/workflows/terraform.yml"
---

# Terraform (AGENTS.md § 9)

- Re-run the Smoke workflow after any change to the model IDs or the Bedrock policy. It calls each model through the `smoke` environment's OIDC role, which carries the app's Bedrock policy, so it is what proves the least-privilege scope in `bedrock.tf` is sufficient. A local `cli smoke` runs on broader developer credentials and proves nothing about IAM.
- `pricing.yaml`, the Terraform model IDs and the Smoke matrix must agree: `tests/test_config.py` checks them, and a mismatch otherwise surfaces only as an IAM denial at runtime.
- Opus 4.6's 5 requests a minute is a limit AWS set on this account, below the 10,000 default, and Terraform cannot raise it: `RequestServiceQuotaIncrease` only takes a value above the default. An increase is a support case (`infra/README.md` step 6). `quotas.tf` only reads the quota; `terraform output chat_requests_per_minute` shows the applied value.
- Sonnet 4.6 and Cohere Embed v4 are sold through Marketplace, so they are in `bedrock_agreement_model_ids`; Titan needs no agreement.

History of the applies: `docs/phases/p0.md` and `docs/phases/p3.md` (PR 32).
