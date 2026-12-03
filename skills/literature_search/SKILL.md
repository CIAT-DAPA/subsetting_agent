# literature_search

Searches published scientific papers in [OpenAlex](https://openalex.org), the
genebank accessions those papers name, and the papers that name given
accessions. `topic` and `discover` only read the session; `accessions`
annotates the Candidate list. It works with or without a loaded list.

## Actions

| Action | The user wants... | Example |
|--------|-------------------|---------|
| `topic` (default) | papers about a subject | "papers on drought tolerance in common bean" |
| `discover` | the **accessions** named in papers about a subject | "bean accessions reported as anthracnose resistant", "germplasm used in heat-stress studies" |
| `accessions` | the **papers** that name their accessions (Candidate list or given numbers) | "are my accessions reported in publications?", "which of G2333, G19833 were studied for drought?" |

## Arguments

| Argument | Use |
|----------|-----|
| `query` (required) | Short **English** keywords, even when the user writes in another language. Prefer scientific names: `"Phaseolus vulgaris drought tolerance"`. |
| `action` | `topic` or `discover`. |
| `genus` | discover: genus of the accessions (`"Phaseolus"`). It decides which code families are searched and filters the Genesys check. When omitted it is read from the query (`"barley ..."` -> `Hordeum`), then from the loaded list (`genus_from` says which). Without any, every family is searched and codes may match other crops. |
| `deep` | discover: also read the full text of the most relevant **open-access** papers (the search is then restricted to open access, ordered by relevance). |
| `max_papers` | discover deep: full texts read (default 10, max 20). Each costs about $0.01 of the OpenAlex daily budget. |
| `from_year` / `to_year` | Only when the user asks for recent or dated work. |
| `open_access_only` | Free papers only (always on with `deep`). |
| `sort` | topic: `relevance` (default), `citations`, `recent`. discover always uses relevance. |
| `limit` | topic: default 10, max 25. |
| `use_list_context` | Default true: the dominant genus/species of the loaded list is added to the query when the query does not name it. |
| `export` | true when the user wants a file: papers (topic) or one row per accession and paper with the snippet (discover, accessions). |
| `accession_numbers` | accessions: numbers or accession DOIs (`10.18730/...`) to look for. Omitted: every accession of the Candidate list (up to 1000), with its `DOI` column. |
| `keep_only_reported` | accessions: also narrow the Candidate list to the reported accessions (default: annotate only). |
| `only_trait_evidence` | discover / accessions: keep only papers stating the accession is tolerant/resistant to the trait of the query (see Trait evidence). Default: on for discover when the query asks for resistance/tolerance, off otherwise. |

For `accessions`, `query` is optional: when given, the papers must also contain
those words (`"drought"`). `deep=true` also searches the OpenAlex full-text
index, one request per accession not found in abstracts (up to 30).

## Trait evidence (discover, accessions)

Each paper naming an accession gets an `evidence` label for what its sentences
say about it (rules, no language model; the strongest label of the paper wins):

| `evidence` | Example sentence |
|------------|------------------|
| `stated tolerant/resistant` | "G 2333 was resistant to all races of *C. lindemuthianum*", "the least affected genotype" |
| `stated susceptible` | "G 122 was used as susceptible check", "PI 207262 is not resistant to race 73" |
| `tolerant/resistant, other trait` | "G 2333 showed tolerance to drought" in an anthracnose request |
| `mentioned only` | "Seeds of G 2333 were obtained from CIAT", "lines were screened for resistance" |
| `not classified (no text)` | Matches of the OpenAlex full-text index (the text is not returned) |

1. The sentence naming the accession is cut out (`et al.`, `cv.`, `P. vulgaris`
   do not end a sentence) and split into clauses at `;`, `whereas`, `while`,
   `but`, `however`... The cue nearest to the accession in its clause decides.
2. "Screened / evaluated / tested for resistance" is a test, not a statement.
   Negations are read: "not resistant" is susceptible, "less susceptible" is
   resistant.
3. Trait words come from the query, with synonyms (`drought` also matches
   `water deficit`; `anthracnose` also `Colletotrichum`). The sentence, then
   the sentence before it, then the title decide whether the claim is about
   the trait asked or another one. Without trait words any trait counts.
4. `only_trait_evidence=true` keeps only `stated tolerant/resistant` papers
   (and the accessions with at least one). discover turns it on when the query
   asks for resistance or tolerance; accessions leaves it off unless asked.
   `trait_evidence` in the result gives the traits, the counts per label
   before filtering and what was dropped.
5. Abstracts rarely state traits for single accessions: `deep=true` (full
   texts) finds more. Results tables (`G 2333 | 1.2 | R`) are not interpreted.
6. A stated claim is the paper's claim, not a verified phenotype: the answer
   quotes `evidence_sentence`.

## How accessions works

1. Each number is searched in every spelling (`G2333`, `G 2333`) with its crop:
   `("G 2333" OR "G2333" OR "PI 207262") AND (Phaseolus OR bean)`, 25
   accessions per request (about $0.001 each). Batches never mix genera and
   are halved when their matches do not fit one page of 200.
2. Titles and abstracts returned are checked locally, so each paper is
   attributed to the accessions it really names (with a snippet). Papers that
   number their entries `G1, G2, G3...` do not count for short G-numbers.
3. Numbers without letters or with fewer than 3 digits (`G12`, `12345`) are not
   searched: papers use such codes as entry labels.
4. With `deep=true`, matches from the full-text index cannot be checked locally
   and are labelled `full text (OpenAlex index, not verified)`.
5. Accession DOIs (the `DOI` column of the list, or DOIs given in
   `accession_numbers`) are searched in the OpenAlex full-text index, where
   papers cite them (materials, data availability): 25 per request, batches
   with matches are halved until each match belongs to one DOI. Those papers
   are labelled `DOI in full text (OpenAlex index)`.
6. Only publications are searched (articles, reviews, preprints, books,
   chapters, theses, letters): OpenAlex also indexes the ITPGRFA registry
   records of the DOIs themselves and ENA datasets, which are not papers.
7. The Candidate list gets `cluster_research` (1 reported, 0 not found, empty
   not searched), `criteria_research` (up to 3 papers: title, year, link) and
   `research_papers` (count). `export=true` attaches one row per accession and
   paper with the snippet.

## How discover works

1. The 200 most relevant papers matching the query (titles and abstracts) are
   retrieved in one request, and their abstracts are scanned for genebank codes.
2. With `deep=true`, the most relevant open-access papers are read in full:
   OpenAlex parsed full text first, then the OpenAlex PDF, then the publisher
   PDF. Bibliographies are skipped.
3. Codes are recognised for CIAT (`G 2333`, `MCOL 1505`, `CIAT 26110`), USDA
   (`PI 207262`, `Ames 1234`, `W6 10164`, `CIho 4196`, `CItr`, `CIav`), IPK
   (`HOR 1234`), IRRI (`IRGC 117268`), IITA (`TVu-1234`), ICRISAT (`ICP`,
   `ICC`, `ICG`, `IS`), ICARDA (`IG`, `ILC`, `ILL`) and CIP. CIAT bean breeding
   lines (`SER`, `SEL`, `BAT`, `SAB`, `DOR`...) are reported separately.
   Crop-specific families are only searched for their genus: `G 2333` is a
   CIAT bean accession, but in a barley paper `G123, G214` are genotype labels
   and are ignored (`PI`, `Ames`, `W6`, `CIAT`, `IG` apply to every crop).
   Papers that number their entries `G1, G2, G13...` are recognised and their
   short labels ignored. Accession DOIs (`10.18730/K0ZA~`, with or without the
   check symbol, also inside `https://doi.org/` links) are detected for every
   crop and resolved in Genesys by DOI; when the same accession is also named
   by its number, both become one entry.
4. Every code is looked up in Genesys (exact number, all spellings, genus filter).

## Result (discover)

```json
{
  "status": "ok",
  "action": "discover",
  "query_used": "common bean anthracnose resistance",
  "genus_used_for_validation": "Phaseolus",
  "papers_scanned": 200, "total_matches": 322,
  "deep": true, "fulltexts_read": 6, "fulltext_sources": {"OpenAlex full text": 6},
  "codes_found": 24, "accessions_in_genesys": 16, "codes_not_in_genesys": 0, "genus_from": "query",
  "breeding_lines": ["BAT 93", "SEL 1308"],
  "accessions": [
    {
      "code": "G2333", "holder": "CIAT (COL003)", "kind": "genebank", "in_genesys": true,
      "genesys": [{"accession_number": "G2333", "institute": "COL003", "doi": "10.18730/K0ZA~",
                   "name": "COLORADO, ALIYA, UMUBANO (RWA)", "taxon": "Phaseolus vulgaris", "origin": "Mexico"}],
      "papers_count": 21, "papers_stating_trait": 4,
      "papers": [{"title": "...", "year": 2019, "link": "https://doi.org/...",
                  "found_in": "abstract", "snippet": "...germ plasm accession G 2333 (Colorado de Teopisca)...",
                  "evidence": "stated tolerant/resistant",
                  "evidence_sentence": "G 2333 was resistant to all races tested."}]
    }
  ],
  "trait_evidence": {"traits": ["anthracnose"], "only_trait_evidence": true, "only_trait_evidence_from": "query",
                     "pairs_by_evidence": {"stated tolerant/resistant": 9, "mentioned only": 40},
                     "papers_dropped": 40, "codes_dropped": 15},
  "load_with_list_accessions": {"source": "genesys", "from_literature": true, "accession_numbers_count": 16},
  "download_full_list_with": {"tool": "export_list", "which": "literature", "codes": 24},
  "openalex_budget_remaining_usd": 0.86
}
```

## How to answer

- topic: list the papers (title, year, first authors, journal, link).
- discover: list ONLY `accessions` (confirmed in Genesys: number, name,
  institute, number of papers, one paper and its snippet), then
  `unconfirmed_codes` separately (not in Genesys; often genotype labels, never
  presented as accessions) and the breeding lines. When `accessions` is empty,
  say that no accession was confirmed.
- Say what each paper states with its `evidence` label: quote
  `evidence_sentence` for stated tolerant/resistant (or susceptible)
  accessions; a `mentioned only` accession is not proof of a trait. Without
  `only_trait_evidence`, offer it to keep only stated tolerant/resistant ones.
- Offer to load the Genesys accessions as the Candidate list. The accession
  numbers and genus are kept in the session (tool results do not reach the
  next turn), so the load is always `list_accessions(source="genesys",
  from_literature=true)` with no other criterion, never a text search.
- Offer the full list too: `export_list(which="literature")` downloads one row
  per code found (in Genesys or not, breeding lines included) with its papers,
  links and first snippet. It works without a loaded list.
- Mention `deep=true` when the abstract-only run found few accessions.
- Cite ONLY papers and accessions returned by this tool.
- When a CSV is attached (`output_files`), say it is attached; do not paste it.
