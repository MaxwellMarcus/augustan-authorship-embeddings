# Anonymous elegiac comparison supplement

Open report.html for graphs, counts, editorial decisions, and links.
This directory is an additive corpus supplement. The parent corpus and training
pool are untouched. Catalepton was already archived: these nine records enrich
its metrical metadata, not nine new discoveries. Use source_document_id to avoid
duplicating it if merging with the base corpus. Priapea and inscriptions are new.
All records are comparison-only, never supervised author-training labels.

Reproduce from the project root:
`work/venv/bin/python outputs/anonymous-elegy-comparison/build_and_compare.py --reuse`
Omit --reuse to re-encode using the frozen baseline. Sources are archived locally;
MQDQ text was available through indexed search results while its live site served
a service notice. Those manually transcribed adopted readings and the exact URLs
are in documents.jsonl and the script. No reconstructed Latin was generated.

Primary: unit-normalized mean of unit couplet embeddings. Secondary: equal poem
weights. Short subsets use complete poems of 4–10 lines. They do not exactly match
Sulpicia's distribution of lengths or collection size. Results are descriptive.
