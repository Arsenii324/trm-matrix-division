# R64: source material for the one-page 64-step summary

- [One-page summary source, in Russian](summary.ru.md): the 18-row «Итог по 64 шагам» table.
- [Long companion report](detail.ru.md), with private locators omitted.
- [XOR budget counts](xor-budget.csv) and [chain-length counts](xor-chain-length.csv) retain measured counts and denominators; fit slots replace internal identifiers.
- [Compact XOR source](source/xor-core/r64.py) and [grader](source/xor-core/cold-native.py); [Horn grader](source/horn/one-pair211/cold_pair211.py); [binary class check](source/binary-class/portable_class64.py) and [physical binary CRAM source](source/binary-cram/source.py).

Only fixed noiseless XOR, definite Horn, and strict binary clauses are represented. The Markdown is the content source of the one-page summary; this directory does not claim to include its historical PDF layout builder. Native reference scripts need the original frozen weights/inputs absent from this public checkout. This packet and the [E11 64/128 plot source](../e11-steps/README.md) are distinct reports.
