# SubsettingAgent

AI agent that helps genebank users build subsets of accessions (seed samples)
combining **passport data**, **traits**, **climate indicators** and **research
papers**. Accessions come from an uploaded Excel/CSV file (local mode) or from
[Genesys PGR](https://www.genesys-pgr.org/) (Genesys mode).

## Architecture

```
app.py                  Gradio chat interface (multimodal: text + files)
agent/
  subsetting_agent.py   LLM tool-calling loop (LiteLLM) that dispatches skills
  prompts.py            System prompt template
  skill_registry.py     Auto-discovery of skills under skills/
skills/
  base.py               Skill contract (name, description, parameters, run)
  <skill_name>/         One folder per skill: SKILL.md + skill.py
  list_accessions/      Load the first list (local Excel/CSV, or Genesys PGR with structured criteria)
  passport_filter/      Filter / describe / reset the Candidate list by passport columns
  climate_analysis/     list_indicators / filter / cluster by climate indicators (Subsetting API)
  traits_analysis/      detect / fetch (Genesys datasets) / group by trait data -> cluster_traits
  literature_search/    Papers in OpenAlex: topic / discover (accessions named in papers) /
                        accessions (papers naming the list's accessions) -> cluster_research
  export_list/          Export Candidate, Original or literature list as CSV (attached to the chat)
  arguments.py          Tolerant parsing of tool arguments (lists, ints, bools, JSON text)
core/
  config.py             Settings loaded from .env (pydantic-settings)
  session.py            tmp/<session>/inputs|outputs folders
  state.py              SessionState: Original list, Candidate list, mode, log
  formatter.py          Activity summary + 15-row preview + CSV exports
  logger.py             Logging setup
sdks/
  genesys/              Genesys PGR client (accession listing, crops, datasets/descriptors/observations) - see sdks/genesys/README.md
  subsetting/           Subsetting API client (indicators, indicator data, clusters, cellid) - see sdks/subsetting/README.md
  openalex/             OpenAlex client (works search, full texts, PDF text extraction) - see sdks/openalex/README.md
scripts/
  genesys_smoke.py      Manual check of the Genesys SDK against the real API
  genesys_traits_smoke.py  Manual check of the Genesys trait/dataset endpoints (prints raw rows)
  subsetting_smoke.py   Manual check of the Subsetting SDK against the real API
  openalex_smoke.py     Manual check of OpenAlex and literature_search (search, full text, discover, accessions)
tests/                  pytest suite
```

## Requirements

* Python 3.10
* [uv](https://docs.astral.sh/uv/)
* An LLM reachable through LiteLLM (Ollama with `llama3.1:8b` by default). Very
  small models (e.g. `llama3.2` 3B) call the tools less reliably; prefer 7-8B
  models with good tool calling (`llama3.1:8b`, `qwen2.5:7b`) or a hosted model.
* An [OpenAlex](https://openalex.org) API key for the literature
  search (`OPENALEX_API_KEY`). The free daily budget is $1.

## Setup

```bash
uv sync                      # creates .venv and installs dependencies
cp .env.example .env         # then edit the values you need
```

## Run

```bash
uv run app.py
```

Open `http://localhost:7860` (or the host/port set in `.env`).

## Configuration

All settings are read from `.env` (see `.env.example` for the full list and
comments). Settings for the literature search:

| Variable | Use |
|----------|-----|
| `OPENALEX_API_URL` | Works endpoint (`https://api.openalex.org/works`). |
| `OPENALEX_API_KEY` | API key, sent as `Authorization: Bearer <key>` (never in the URL, never to publisher sites). |
| `OPENALEX_CONTENT_URL` | Full-text endpoint (`https://content.openalex.org/works`), used by deep discovery. |
| `OPENALEX_MAILTO` | Optional contact email sent to OpenAlex. |
| `OPENALEX_TIMEOUT` | Request timeout in seconds (default 30). |

## Test

```bash
uv run --group dev pytest
```

## Business rules in short

* **Original list**: first list of accessions loaded in the session; never changes.
* **Candidate list**: working list returned to the user; every skill narrows or
  annotates it (not cumulative). It carries the columns `criteria_passport`,
  `criteria_traits`, `criteria_research`, `criteria_climate`, `cluster_traits`,
  `cluster_research` and `cluster_climate`.
* Every answer contains a summary of the activities performed and a preview of
  the first 15 rows of the Candidate list. Full CSV exports are generated on request.

## Literature search

`literature_search` works with or without a loaded list (details in
`skills/literature_search/SKILL.md`):

| Action | Question | Result |
|--------|----------|--------|
| `topic` | "papers on drought tolerance in common bean" | Papers (title, year, authors, journal, link). |
| `discover` | "bean accessions reported as resistant to anthracnose" | Accession codes (`G 2333`, `PI 207262`...) and accession DOIs (`10.18730/...`) named in the abstracts of the 200 most relevant papers; with `deep`, also in the full text of the most relevant open-access papers. Codes are checked in Genesys; the confirmed ones can be loaded as the list (`list_accessions` with `from_literature`), and the full list of codes found can be downloaded (`export_list` with `which="literature"`). |
| `accessions` | "are my accessions reported in publications?" | Papers naming each accession of the Candidate list (numbers and DOIs) or of the given numbers. Fills `cluster_research` (1 reported / 0 not found), `criteria_research` (the papers) and `research_papers` (count); `keep_only_reported` narrows the list. |

* Only publications are searched (articles, reviews, preprints, books,
  chapters, theses, letters).
* Code families are tied to their crops (`G` numbers are CIAT beans, `IRGC`
  rice...), and the genus is read from the request when the model does not give
  it. Codes not confirmed in Genesys are reported apart, since papers often use
  such codes to label their genotypes.
* Trait evidence: each paper gets a label for what its sentence says about the
  accession (`stated tolerant/resistant`, `stated susceptible`,
  `tolerant/resistant, other trait`, `mentioned only`, `not classified`), read
  by rules from the trait of the query. `only_trait_evidence=true` reports only
  papers stating the accession tolerant/resistant to that trait (on by default
  in `discover` when the query asks for resistance/tolerance). A stated claim
  is still the paper's claim: the answer quotes the sentence.
