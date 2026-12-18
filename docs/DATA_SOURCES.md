# Benchmark Data Sources and Licensing

## Overview

The benchmark corpora and reference questions are inherited from the
chunking_evaluation project by Brandon Smith.

Upstream repository:
https://github.com/brandonstarxel/chunking_evaluation

Upstream commit: e708410

Technical report:
Brandon Smith and Anton Troynikov.
Evaluating Chunking Strategies for Retrieval.
Chroma Technical Report, July 2024.

https://www.trychroma.com/research/evaluating-chunking

## Dataset Provenance

| Corpus | Original Source | Source License Information |
|---|---|---|
| state_of_the_union.md | White House, State of the Union Address 2024 | U.S. government work; verify the specific transcript |
| wikitexts.md | Salesforce WikiText | CC BY-SA 3.0 / GFDL |
| chatlogs.md | UltraChat 200k | MIT |
| finance.md | ConvFinQA | MIT repository license; underlying source rights may differ |
| pubmed.md | PMC Open Access Subset | Article-specific licenses |

## Original Sources

### State of the Union

The White House, State of the Union Address 2024.

U.S. copyright law concerning government works:
https://www.copyright.gov/title17/92chap1.html

### WikiText

https://huggingface.co/datasets/Salesforce/wikitext

License information:
https://creativecommons.org/licenses/by-sa/3.0/

https://www.gnu.org/licenses/fdl-1.3.html

### UltraChat 200k

https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k

### ConvFinQA

https://github.com/czyssrs/ConvFinQA

https://github.com/czyssrs/ConvFinQA/blob/main/LICENSE

Copyright (c) 2022 Zhiyu Chen.

### PMC Open Access Subset

The upstream technical report identifies the source dataset version
as 2023-06-17.commercial.

https://huggingface.co/datasets/pmc/open_access

https://pmc.ncbi.nlm.nih.gov/tools/openftlist/

Licensing conditions must be verified at the individual article level.

## Reference Questions and Embeddings

The benchmark reference questions, answer excerpts and precomputed
question embeddings originate from the upstream evaluation framework.

Reference answer excerpts may retain the licensing requirements of
their original source documents.

## Software License

The MIT license in the root LICENSE file applies to the software
under the terms stated in that license.

The software license does not automatically replace or override the
licenses attached to third-party datasets.

## Redistribution Review

The dataset provenance has been identified.

Verification of exact document attribution, article-level licenses,
and applicable redistribution conditions is still in progress.

