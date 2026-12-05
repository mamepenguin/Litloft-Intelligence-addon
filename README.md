# Intelligence

A [Litloft](https://github.com/mamepenguin/Litloft) addon for meaning-based search, Ask (question answering over your files, with citations), transcripts, summaries, tag and chapter candidates, and image descriptions. Features that need an LLM stay off until you configure a provider; a local LLM is supported.

It runs as its own container next to the Litloft backend and does not work on its own.

## Documentation

Installation, configuration (`search-config.yml`), LLM profiles and per-drive policy, the API, and troubleshooting are in the Litloft repository:

- [intelligence addon](https://github.com/mamepenguin/Litloft/blob/develop/docs/addons/intelligence.md)
- [Addon overview](https://github.com/mamepenguin/Litloft/blob/develop/docs/addons/overview.md)
- [Addon development](https://github.com/mamepenguin/Litloft/blob/develop/docs/ADDON-DEVELOPMENT.md)

Evaluation harnesses live in this repository under [`evals/`](evals/README.md).

## License

[AGPL-3.0](LICENSE)
