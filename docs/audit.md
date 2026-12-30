# Phase 0 audit evidence

Audit date: 2026-10-11. Team credits: **Irfan Çela, Bianca Christiana Savoiu Marinas, Mario Cela**. Work tree: `/home/icela/dev/hackapizza2025`, branch `portfolio/security-audit`, HEAD `96ce03125fdb4d705a1b6255766efd733d2414e0`. This audit reads notebook source and corpus evidence without executing notebooks, provider requests, scoring or index deserialization. Security cleanup is documented separately in [security.md](security.md). [The plan](plan.md) stops at the human approval gate.

## Inventory and coverage

[Inventory](../artifacts/audit/inventory.json) records SHA-256, byte size and coverage for all **53** notebook/corpus/index/submission files, totalling **78,920,040 bytes** at this snapshot. It separates the parse observations from the files' fingerprints. All five notebook sources (101 cells, 90 code cells) were read. All 32 PDFs were extracted offline with temporary **pypdf 6.1.1**, yielding **236 pages and 592,847 extracted text characters**. These are parser dimensions, not token counts or successful structured extraction counts. The temporary parser is an audit tool, not a selected project dependency.

Direct parsing of `output/menus.csv` finds **30 matching headerless CSV records** for the 30 menu PDFs, correcting the scout's claim of 29. An inferred header could explain a one-row undercount, but the scout's actual method is unestablished. The saved filename set matches the menu PDF set exactly, with no duplicate or missing filename. Saved text totals **550,218 characters**. This proves file-level coverage only; it does not prove identical content, correct dish boundaries, metadata order or source completeness. `Datapizza.pdf` is the largest PDF at **58,361,994 bytes**, six pages with **18,418 extracted text characters**; file size is a poor proxy for model input cost. Its restaurant name is L'Infinito Sapore, also described as a Datapizza startup. It is an actual fictional menu with named Pizza dishes, narrative preparations, education certifications, LTK IX and dish-level dietary-order icons, rather than a challenge presentation. Filename-derived restaurant identity is unsafe.

Source handling and observations:

| Source | Inspection | Finding / limit |
| --- | --- | --- |
| All 30 menu PDFs | Offline text extraction, per-file identity/structure inspection; ingredient/technique lists and narrative forms examined | Some menus have lists, others only prose; repeated titles, descriptions and preparation multiplicity need evidence-aware extraction |
| Manuale di Cucina.pdf | All 20 pages text-extracted; licence/order definitions and preparation families inspected | Roman/Arabic grades, VI+ and named family membership need explicit representations; technique description is distinct from licence requirement |
| Codice Galattico.pdf and .docx | 12-page PDF text extraction; DOCX `word/document.xml` parsed as XML from ZIP | PDF has ligature/glyph artifacts; DOCX runs fragment words. Quantity rules distinguish mass and volume and include stricter thresholds; code text itself has inconsistent numeric wording |
| Both blog HTML files | Complete stdlib HTML text inspection | Supplies percentages absent from menus; restaurant reviews are separate assertions, not universal evidence that all dishes have known quantities |
| Distanze.csv | All cells parsed | 10-by-10 numeric matrix, symmetric, nonnegative, diagonal zero; use declared units and inclusive radius; “Montressosr” differs from map spelling |
| dish_mapping.json | All entries parsed | 287 unique integer IDs, 0–286; apostrophes, aliases and near-duplicate names require controlled normalization |
| domande.csv | All 100 prompts manually reviewed | Nonexclusive counts and ambiguity decisions in [question-taxonomy.md](question-taxonomy.md) |
| output/menus.csv | All records parsed; filenames/text structures inspected | No header; positional joins to metadata are unsafe without filename/hash linkage |
| pizzaverse.png | Visually inspected | Illustrative labelled map, no numerical distance scale; do not infer coordinates or distances from artwork |
| menus_metadata.pkl and six index files | Bytes hashed only | No pickle or FAISS loading; internal rows, document/model linkage and trust remain unknown |
| submission.csv | Hash and CSV schema/row IDs checked | Original 100 rows retained; no answer-key comparison or score |

pypdf emitted repair warnings for invalid object pointers. Every PDF yielded text, but this does not validate reading order, tables, figures, embedded instructions, or semantic completeness. `Eco di Pandora.pdf` page 10 yielded zero text: direct page-object inspection found an empty decompressed content stream, no annotations, no fonts or XObjects, and zero page images. It is structurally blank, rather than an unresolved image-only text page. All other pages yielded text. Document/page extracted-text hashes are recorded with UTF-8/joining semantics in the inventory. No OCR service was called. Extracted text/render scratch files remain in `/tmp`; corpus copies are not added to the repository. Visual and semantic fidelity of all PDF pages remains a Phase 1 manual validation task; narrative excerpts are not proof of complete field extraction.

Datapizza includes a legend for dietary-order icons attached to selected dishes; preserve explicit order markers as evidence rather than deriving every membership solely from vague prose.

The cooking code defaults P/G/e+/Mx to zero and LTK to I, lists held/required licence distinctions, and regulates ingredients with units and coefficient thresholds. It includes a “third (II)” inconsistency for a technique's LTK requirement and a spelling difference “Petalli di Eco”. Menus and manual have other spelling variants. These conflicts require an explicit unresolved state or a documented human interpretation, not silent repair. The two blog reviews give ingredient percentages for selected dishes and disagree with the notion that menus alone establish quantitative compliance.

## Notebook approaches and output evidence

Cell references below are zero-based JSON cell indexes in the cleaned working notebooks. They are source observations, not evidence of a successful rerun.

| Notebook | Observed approach | Artifact-writing / linkage evidence |
| --- | --- | --- |
| hackapizza2025.ipynb | LlamaParse cloud PDF text extraction, Watsonx Mistral metadata extraction with `ast.literal_eval`; an exception ends the loop | Cell 8 writes headerless `output/menus.csv`; cell 9 writes `data/menus_metadata.pkl` only if `OVERWRITE`; no submission writer |
| RAG.ipynb | Saved-menu DataFrame loader; 500/200 recursive splits; Watsonx semantic chunks/embeddings; vector k=5 plus TF-IDF k=5, weights .4/.6; Mistral generation | Cell 10 saves `semantic_index`; cell 18 generates submission with regex/list parsing and unbounded nearest Levenshtein name projection; cell 19 writes `submission.csv` |
| RAG_RRFRAG.ipynb | 1000/200 fixed splits; OpenAI FAISS construction and Watsonx local FAISS load; TF-IDF/vector ensemble; generated query variants and RRF k=60 | Cell 12 saves `faiss_index_100`; cell 20 conditionally saves `local_model_index`; cells 26 and 32 overwrite `submission.csv` using standard and RRF chains respectively. The later `retriever` is bound to the Watsonx local index; an earlier OpenAI index does not prove that both vector indices contribute to the final ensemble |
| trial.ipynb | Gemini setup then Watsonx metadata enrichment over menu chunks; 1000/200 splits | Cell 2 reads pickle and joins metadata to saved menus by positional index. Cell 11 accumulates extraction strings; no submission writer or durable output manifest |
| agentic.ipynb | Mixed LlamaIndex summary/vector tools, OpenAI Assistant, Hugging Face setup, LangChain AgentExecutor and CrewAI experiments | Cell 12 saves `faiss_index_100`; no submission writer. Tool use precedes its later import, settings are overwritten, and inconsistent prototype APIs prevent assuming a runnable end-to-end agent |

Both submission generators use unbounded Levenshtein projection: an unknown or fabricated name always gets a known ID; ties depend on mapping iteration order. Regex selection of the first bracketed list can fail, malformed output raises, duplicate IDs are not removed, and an empty generated list becomes literal `'1'` (a real dish ID), not an empty answer. These are source-level failure risks, not measured error rates. The retrieval loaders in these RAG paths use saved menus; the code, blogs and distances are not incorporated into those question chains. A notebook importing another source somewhere does not establish complete ingestion into the final answer path.

## Frozen original and provenance limits

[Baseline](../artifacts/audit/baseline.json) freezes the original `submission.csv` SHA-256:

`aa63a8010d008c9db9809f3ad6ab53ca9020239d0f982fac08c1b6740cab6973`

The most recent Git commit touching `submission.csv` is HEAD, `96ce03125fdb4d705a1b6255766efd733d2414e0`, dated `2025-01-19T10:09:15+01:00`, subject “Agent incomplete”. Other metadata includes “RRF RAG” (`844885e5fbb458669d4eedda9eb777cb8e225c1e`), “Sub II” (`2f3def64a2ece9a67cd3c5a595ce933104fcefad`) and “Sub I” (`9ec78109842c801210c8c4039f0345a8f50f8ec3`). Commit subjects and adjacent notebook edits do not prove which chain produced any particular submission. Multiple writers overwrite the same path, and there is no immutable execution manifest linking the CSV hash to corpus/index hash, prompt, model, parameters or responses. **Producer remains unknown.** No historical notebook contents were reread for provenance.

The proposed human-created tag is `hackathon-2025-01-19`, identifying the secret-sanitized rewritten counterpart of original HEAD `96ce03125fdb4d705a1b6255766efd733d2414e0`, with an old-to-new commit map and the unchanged original submission fingerprint. It must never identify a later post-hackathon implementation as the original state. No tag was created; creation remains deferred to the human security/history decision. Tagging or publishing the unsanitized original commit can retain exposed secrets. Preserve the original HEAD identifier and submission hash even if history is rewritten.

## External metadata and rights

Retrieved 2026-10-11: the [corramr/hackapizza README](https://github.com/corramr/hackapizza#readme) describes structured extraction and Neo4j querying, mapping through `data/Misc/dish_mapping.json`, and evaluation against `solution/ground_truth_mapped.csv`. This is a third-party description, not organizer certification or a reproduced result. No benchmark scores were copied, and neither that answer file nor any other ground-truth answer set was downloaded or read.

Only the [public mapping file](https://raw.githubusercontent.com/corramr/hackapizza/main/data/Misc/dish_mapping.json) was fetched into `/tmp` for comparison. [Comparison evidence](../artifacts/audit/external-mapping.json) records its SHA-256 and retrieval date. Both mappings contain 287 entries; 286 keys match exactly with identical IDs. The sole key difference at ID 93 is U+2019 versus U+0027 in the title's apostrophe. All 287 name-to-ID pairs agree after that explicit, collision-free normalization. Raw equality is **false**. This supports ID alignment but does not establish answer provenance, identical source corpus, question/split alignment, completeness or the correctness of the third-party answer set.

Official Kaggle authenticated competition status, split rules and download rights remain unconfirmed. A failed/inaccessible unauthenticated URL is not proof of a 404, deletion or privacy setting. Official score claims require the human to verify the current competition URL, organizer terms, Public/Private split identifiers and metric. The human has already authorized local development with external, attributed corramr labels of unverified provenance after Phase 1 approval; official verification does not block that local work. Keep labels outside the repository, tune on Public only, and isolate Private until the winner and requested baselines are frozen. No Private answers were accessed; no Public answers were accessed during this phase either.

The local MIT licence names Irfan Çela and governs the repository software; it does not establish the rights to redistribute challenge PDFs, illustrations or externally produced labels. The third-party repository advertises MIT, which likewise does not resolve organizer corpus or answer-key rights. Recommend separating code from downloaded/generated data with a hash manifest and explicit source/licence records after human confirmation. Redistribution/publication or deletion require the relevant human data decision; these decisions do not block authorized local code/scorer development. All current data and index artifacts remain retained; no deletion, vendoring, history rewrite or publication was performed.

## Challenge statement

The repository never held the organizers' statement. A [participant's README](https://github.com/apiraccini/hackapizza_gas#readme) (read 2026-12-30) reproduces it; it is a third-party copy, not an organizer source. It asks for an assistant that:

- answers natural-language requests with the list of dishes that satisfy them;
- handles combined preferences and dietary restrictions;
- uses menus, blog posts, galactic laws and the cooking manual;
- verifies that dishes comply with the regulations in force;
- uses generative AI techniques (RAG, agents) to process the documents.

It does not say how to compare a percentage without a stated basis with a limit by mass or volume. One of the two blog posts says that it reports the quantities of the ingredients regulated by the Code, so the blogs are the intended source for that check.

## Reproduction limits

Run `python3 scripts/audit.py --check` from the repository to verify snapshot source hashes, complete annotation coverage and stable measured counts offline with the standard library. It hashes opaque binaries and parses notebooks as JSON; it never executes them. It needs no PDF parser, provider SDK, secrets or network. PDF page/character statistics are a recorded extraction observation; `--check` verifies their coverage and source fingerprints, but does not rerun pypdf or independently prove parser fidelity. Hashes identify this cleaned snapshot, not a runnable benchmark. The zero answer-read counter is an audit declaration of this workflow, not a filesystem access monitor.
