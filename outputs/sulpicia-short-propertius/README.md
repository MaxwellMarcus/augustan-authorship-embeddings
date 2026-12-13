# Sulpicia and short Propertius poems

Reuse frozen LatinBERT unit couplet embeddings. Equal-couplet: normalize their group mean. Equal-poem: normalize each poem mean, then normalize the mean of these unit poem vectors. Float64 aggregation. No training or new encoding.

The short Propertius group has only three poems (26 lines), versus six Sulpicia poems (40 lines). Topics and text quantity remain unmatched. Cosine is not an authorship probability. The remaining Propertius reference excludes the three short poems.

| Comparison | Equal couplet | Equal poem |
|---|---:|---:|
| Sulpicia vs Short Propertius | 0.972280 | 0.972729 |
| Sulpicia vs Remaining Propertius | 0.981581 | 0.981506 |
| Short Propertius vs Remaining Propertius | 0.984375 | 0.984572 |
| Sulpicia vs Garland | 0.979286 | 0.978355 |
| Short Propertius vs Garland | 0.972692 | 0.973479 |

![Cosine comparison](comparison.png)

Exact inputs and vectors are in ../sulpicia-group-averages/. Group membership, counts, and provenance are in results.json.
