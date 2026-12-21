"""Evaluation of the curator: scored over scripted conversations (P3), and the embedding
candidates scored on labelled queries (P3).

`curation.py` and `retrieval.py` are the scorers and do no I/O beyond reading their gold files.
`curation_runner.py` runs each scenario through the curator over the live database and checks what
its replies name in SQL; `retrieval_runner.py` embeds the pool and the queries.

Extraction and discovery are scored with the GRAF pipeline that does them
(`pipelines/graf/eval_extraction.py`).
"""
