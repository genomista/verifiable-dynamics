# Data

`jacques2026_supp_table8_counts.json` holds 3x3 count tables (younger-cohort bin by older-cohort bin) for 13 human tissues,
transcribed from Supplementary Table 8 of

> Jacques, M. *et al.* (2026). Meta-analysis of DNA methylation aging signatures in 17 human tissues.
> *Nature Aging* 6: 1501-1515. https://doi.org/10.1038/s43587-026-01164-5  (CC BY 4.0)

**Attribution and licence.** The article is published under CC BY 4.0. The counts are reproduced from its supplementary information, which is assumed to carry the same licence (confirm before redistributing). Attribution is required.
Changes made: transcription into JSON; no values altered.

**Verification status.** Transcribed by hand and not yet machine-checked against the supplementary file (`source_file_sha256` and
`retrieved` are `null` on purpose). Rows reproduce the young-bin shares, mobility and rate asymmetry printed in the book's Table 11.3
to rounding, which is evidence of faithful transcription but not a substitute for comparison with the source. To close the gap, export
Supplementary Table 8 to a long CSV with columns `tissue,young,old,count` (bins `low`, `intermediate`, `high`), run

    python scripts/check_against_source.py path/to/export.csv

and then record the retrieval date and the SHA-256 of the supplementary file in the JSON.

**Open questions for the authors.** (1) Do the counts cover only differentially methylated positions or all profiled CpGs?
(2) Why 13 of the 17 tissues? The notebook and tests do not say, and the book's Table 11.3 lists 11.

**Reading the table.** Younger and older are age cohorts (<=30 and >=60 years), so each count pairs one CpG's state in two cohorts.
The source warns that apparent hypermethylation can reflect drift toward intermediate methylation when baseline methylation is mostly low.
