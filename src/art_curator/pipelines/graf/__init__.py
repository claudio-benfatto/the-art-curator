"""The GRAF pipeline (ADR 0004): GRAF's venues and live events, the venues' own sites, and what
extraction reads off them, kept in the `graf` schema and loaded into the core as three batches
(`batch.py`). Every rule GRAF's and the venue sites' prose needs lives here, with the code that
reads it (CLAUDE.md § 1): `api.scrub`, the 7-day page TTL and purge, summaries guarded by
`extract.longest_shared_run`, polite crawling, the `content_hash` skip and `seeds.yaml`.
"""

# The timezone GRAF's venues are in, and so every local day and time this pipeline's batches
# carry (`contract.py`: a batch's dates are local to the tenant). GRAF lists Catalunya only, so
# it is the Catalunya tenant's (`tenants/catalunya.yaml`); a pipeline does not read the tenant.
TIMEZONE = "Europe/Madrid"
