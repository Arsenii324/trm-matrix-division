# Chook-derived 3R3X, n = m = 12: fixed unpinned reference

This is a new synthetic benchmark-methodology replication, not original competition records. The [pinned Apache-2.0 Chook generator](https://github.com/dilinanp/chook/tree/7f124bdfac44f1a6c26a21f00059bff12d52c22e) supplied regular triples and RHS before Ising/QUBO. Both arms have 12 active bit sites, 12 distinct ternary equations, full rank, no observed active bits, and physical state width 81. The nonregular control draws its incidence independently; matching does not isolate a pure variable-degree effect. There are 512 training geometries and 128 development geometries per arm.

Graph STRM and Pair EBR use the project's source-derived graph operators, independently trained from scratch at seed 29. The arms within each architecture share the initialization, optimizer schedule, sampled batch indices and depths. B=8, G=8, training K16–22; evaluation is one continued physical trajectory per case. Pair training and evaluation use the prespecified native scale and fixed readout scale 32 and 48 respectively. The table reports exact whole literal-valid boards after the last of 1,280 optimizer updates. TRAIN is a fixed 128-board training panel, and DEV comprises all 128 development boards per arm. No held data or external accelerator result is included.

| Actor | Geometry | TRAIN K20 | DEV K20 | TRAIN K128 | DEV K128 |
| --- | --- | ---: | ---: | ---: | ---: |
| Graph STRM | regular | 0/128 | 0/128 | 0/128 | 0/128 |
| Graph STRM | nonregular | 0/128 | 0/128 | 0/128 | 0/128 |
| Pair EBR | regular | 1/128 | 2/128 | 1/128 | 3/128 |
| Pair EBR | nonregular | 0/128 | 1/128 | 4/128 | 3/128 |

These Graph STRM fits ran the full optimizer schedule yet never emitted a valid whole board at any of the four recorded ages or fourteen inference cuts. After 1,280 updates, both Graph STRM arms emitted all ones at K16, K20, and K22 on both roles. On nonregular DEV, late recurrence changed most words but reduced clause satisfaction. Pair EBR emitted a few valid unpinned solutions, but both arms reached only 3/128 DEV at K128. These are one-seed development results, not evidence that the domains are equivalent or an architecture ranking.

The count-only [CSV](train-dev-counts.csv) has every recorded recurrence, age and role. Its counts were independently cold-recomputed from packed output words using the literal equations. The 57,344 scored returns reuse boards across inference depths and checkpoint ages; they are not 57,344 independent examples. No private IDs, raw arrays, weights, credentials, or runner paths are included.
