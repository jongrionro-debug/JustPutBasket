# JustPutBasket

JustPutBasket explores a human-controlled alternative to one-shot, free-form
image prompting. A prompt can state an intention, but it does not preserve which
references a person selected, how those references were grouped, or which visual
signals the person deliberately kept or removed. The intended product makes
those decisions explicit and inspectable before generation.

> **Current status:** this repository contains tested tagging, retrieval,
> ranking, preprocessing, and provider-adapter experiments inherited from the
> earlier Switch Query work. It does **not** yet contain a JustPutBasket UI, API,
> Design Basket store, Basket Graph, graph-pruning interaction, end-to-end
> basket-conditioned generation pipeline, or verified deployment.

## Intended workflow

```text
Original Query
    -> Reference Feed
    -> Design Baskets
    -> Basket Graph
    -> Graph Node Pruning
    -> Generation Run
```

The design principle is simple: evidence first, explicit human choices second,
generation last. A user should be able to see the reference evidence, organize
it into separate design directions, and remove unwanted graph signals rather
than relying on an opaque prompt rewrite.

## Implementation status

| Area | Status | Evidence in this repository |
| --- | --- | --- |
| Tag inventory, sampling, normalization, and evaluation | **Implemented and unit-tested** | `switch_query/tagging/` and preprocessing tests |
| Image-module domain models, in-memory stores, ranking pipeline, OpenAI baseline adapter | **Implemented and unit-tested in isolation** | `switch_query/image_module/`; tests use local fakes/in-memory data and do not prove a live service |
| V1 multimodal retrieval and generation adapter | **Implemented as an experiment** | `switch_query/v1/`; provider calls require credentials and were not exercised during repository verification |
| V2 document construction, query parsing, tag ranking, index storage, CSV/HTML reports | **Implemented and unit-tested** | `switch_query/v2/` and the preview below |
| V3 item extraction, query validation, symbolic/dense retrieval, ranking, storage, and CLI helpers | **Implemented and unit-tested except for the Fashionpedia resource blocker below** | `switch_query/v3/` |
| Fashionpedia conversion | **Partial / currently blocked** | converter and tests exist, but two required mapping JSON resources are not tracked |
| Original Query -> Reference Feed product flow | **Partial foundation only** | legacy query/retrieval CLIs exist; no JustPutBasket application/session contract exists |
| Design Baskets, Basket Graph, graph-node pruning | **Planned** | no tracked implementation |
| Basket-conditioned Generation Run | **Planned** | generation adapters exist, but they are not connected to baskets or a pruned graph snapshot |
| UI, API, deployment | **Planned** | no tracked application entry point or verified deployment URL |

### Verified retrieval artifact

The image below is an optimized capture of the implemented V2 HTML report. It
demonstrates ranked archive results and score explanations; it is not a
JustPutBasket product UI or a hosted demo.

![V2 retrieval preview showing ranked fashion archive results](docs/assets/v2-retrieval-preview.jpg)

## Architecture grounded in the code

```text
Local image archive
    -> tagging/preprocessing
       (inventory, sampling, raw tags, canonical tags)
    -> V1 / V2 / V3 index builders
    -> local JSON or in-memory index stores
    -> query parser + symbolic and/or dense candidate retrieval
    -> ranker + provenance/explanations
    -> CSV / JSON / local HTML artifacts

Optional external adapters
    -> OpenAI tagging/baseline modules
    -> Luxia query parsing, item extraction, and image-generation adapters
```

This is currently a set of Python research modules and CLIs, not a running
multi-service system. V3 accepts a user-uploaded image path in its input model,
but the pipeline metadata explicitly reports that the uploaded image is not used
in scoring.

## Repository structure

```text
switch_query/
  image_module/   Image models, stores, ranking pipeline, and baseline adapters
  tagging/        Dataset inventory, tagging, normalization, and evaluation
  v1/             Early multimodal retrieval and generation experiment
  v2/             Document-based retrieval and explainable tag ranking
  v3/             Item-aware parsing, retrieval, ranking, storage, and CLIs
tests/            Unit and CLI tests, primarily with fakes and temporary data
docs/assets/      Small, reviewable documentation assets
```

There is intentionally no `switch_query/justputbasket/` package in the current
tree. Creating that application layer is future work.

## Setup

Requirements: Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/jongrionro-debug/JustPutBasket.git
cd JustPutBasket
uv sync --dev
```

The base installation includes `requests`, which is imported by the V1-V3
provider adapters. Optional model/provider dependencies are installed only when
needed:

```bash
uv sync --dev --extra baseline   # OpenAI Python client
uv sync --dev --extra v1         # Pillow, PyTorch, Transformers
uv sync --dev --extra local_vlm  # MLX-VLM plus local model dependencies
```

`OPENAI_API_KEY` and `LUXIA_API_KEY` are read only by their corresponding
provider-backed paths. Do not commit `.env` files. The local unit tests do not
require real credentials.

## Runnable commands

These help commands exercise tracked CLI entry points without downloading a
dataset or calling a paid provider:

```bash
uv run python -m switch_query.tagging.preprocessing_cli --help
uv run python -m switch_query.v1.cli --help
uv run python -m switch_query.v2.cli --help
uv run python -m switch_query.v3.cli --help
```

The retrieval commands themselves require a locally prepared archive/index.
Datasets and generated outputs are intentionally not committed as runtime
dependencies.

## Tests and current result

```bash
uv run pytest -q
```

Verification on 2026-07-29 with Python 3.13 produced:

```text
2 failed, 178 passed, 1 skipped
```

The two failures are
`tests/test_v3_fashionpedia.py::test_convert_fashionpedia_to_v3_documents_writes_expected_documents_and_manifest`
and
`tests/test_v3_fashionpedia.py::test_convert_fashionpedia_output_builds_v3_index`.
Both fail because `switch_query/v3/data/fashionpedia_category_map.json` (and the
companion attribute map expected by the converter) are absent from the tracked
repository. The skipped image-resize test requires the optional Pillow
dependency; install `--extra v1` to run it. These results are reported rather
than hidden because the default checkout is not yet fully green.

No lint or type-check configuration is currently committed. For visibility, an
ad hoc check with
`uv run --with mypy mypy switch_query --ignore-missing-imports` reports 138
errors across 18 files. It is not presented as a passing project gate.

## Limitations

- No JustPutBasket application state or user-facing workflow is implemented.
- Most tests verify deterministic logic with fakes; they do not validate paid
  provider availability, output quality, rate limits, or current model support.
- Real retrieval needs a local image archive and generated indexes that are not
  distributed in this repository.
- Dense/model-backed paths can require large optional downloads and compatible
  hardware.
- The Fashionpedia conversion path is incomplete until its mapping resources are
  reviewed and committed as package data.
- The repository has no verified runnable deployment or demo URL.

## Relationship to `switch-query-study`

[switch-query-study](https://github.com/jongrionro-debug/switch-query-study) is
the archived predecessor containing the completed paper-based study. This active
repository preserves its retrieval experiments as implementation evidence while
shifting the product direction toward human-authored Reference Baskets. The old
repository is not the deployment or application layer for this one.

## Next milestone

First, restore and package the reviewed Fashionpedia mapping resources so the
default test suite is green. Then define the smallest JustPutBasket application
slice: an Original Query session that exposes retrieved Reference Feed items and
lets a user create named Design Baskets with explicit source-image provenance.
Basket Graph construction, pruning, and generation should remain out of scope
until that human-controlled evidence path is working and testable.
