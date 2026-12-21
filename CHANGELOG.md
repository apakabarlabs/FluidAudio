# ApakabarLabs FluidAudio releases

## 0.18.7-apakabar.5

- `ExpectedPhrase(texts:masks:bonus:topK:)` accepts one mask per spelling. Use one ASCII bit per Unicode scalar after NFKC normalization. For example, `"I am 34"` takes `"0000011"` to leave the age to the recognizer.
- Tokens overlapping a 1 receive no bonus. When they win naturally, the hint continues after them. Existing initializers keep all tokens eligible.

## 0.18.7-apakabar.4

- Parakeet accepts several spellings of the same phrase with `ExpectedPhrase(texts:bonus:topK:)`. Each spelling follows the accepted tokens independently.
- If the decoder's first choice continues any spelling, it keeps that choice. Otherwise the eligible continuation with the highest original logit wins. Equal scores favor the earlier spelling.
- The existing single-phrase initializer and `text` property remain available.
