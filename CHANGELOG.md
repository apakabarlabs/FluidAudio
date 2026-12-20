# ApakabarLabs FluidAudio releases

## 0.18.7-apakabar.4

- Parakeet accepts several spellings of the same phrase with `ExpectedPhrase(texts:bonus:topK:)`. Each spelling follows the accepted tokens independently.
- If the decoder's first choice continues any spelling, it keeps that choice. Otherwise the eligible continuation with the highest original logit wins. Equal scores favor the earlier spelling.
- The existing single-phrase initializer and `text` property remain available.
