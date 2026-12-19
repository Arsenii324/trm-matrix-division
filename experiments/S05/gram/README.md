# TRM reference modules

Source [ahn-ml/gram-release at f2e32b9](https://github.com/ahn-ml/gram-release/tree/f2e32b9b11737890bfd4f39ead4cbea90835f91b/models), MIT license in this folder.

The files are upstream `models/recursive_reasoning/trm.py` and its dependencies `models/{layers,common,sparse_embedding}.py`. Local changes flatten the directory, use relative imports to avoid conflicts with EBR, replace two axis permutations from einops with torch transposes, and make the output contiguous before reshaping. The two-state recurrence is unchanged.

The compact GRAM-panel adapter in `ebrbench/models.py` supplies the same adjacency-row inputs as the SAPFIR models. It uses smaller settings than the original GRAM paper.
