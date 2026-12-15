# Notice

This project evaluates a chatbot built over the Playwright documentation.

- Source: https://github.com/microsoft/playwright, folder `docs/src`
- Pinned commit: `2b9f878491699cbf85272fa8a36959174c2b4911`
- Copyright (c) Microsoft Corporation. Licensed under the Apache License, Version 2.0
  (https://www.apache.org/licenses/LICENSE-2.0).

The documentation is not stored in this repository. `make fetch-docs` downloads it.

Changes made to it at run time (see `src/rag_eval/corpus.py`): front matter kept, content for languages
other than JavaScript/TypeScript removed, reference links turned into plain code text. Short excerpts of the
documentation appear in `data/golden_set.csv` and `data/answers_labeled.csv` as test evidence.
