# Response2Pep evaluation

Small, dependency-free Python tools for independent checks of paired differences and retrieval metrics. The CSV files contain fictional examples. This repository covers evaluation of supplied measurements and ranks. Model training, inference and study data are outside its scope.

## Run the examples

Use Python 3.10 or newer from the directory containing the scripts.

```console
python evaluate.py paired example_pairs.csv --seed 2027 --draws 10000
python evaluate.py retrieval example_ranks.csv
python -m unittest discover -v
```

The two commands print JSON. Both expect UTF-8 CSV files with a header. Empty data, duplicate observations, missing fields and extra columns are rejected.

## Paired comparisons

Use the columns `family,contrast,unit,estimate,reference`. Each row represents one independent paired unit in one comparison. Average repeated observations within a unit before preparing the CSV. Choose families in advance and include every comparison in each family.

* The reported difference is estimate minus reference. Positive values indicate a larger estimate, which may be undesirable for an error metric.
* The 95% interval uses percentiles of bootstrap means. Resampling is over paired units with replacement. Sorting units by identifier makes results independent of input row order.
* The two-sided exact Wilcoxon signed-rank test drops zero differences, assigns midranks to tied magnitudes and counts equally likely sign assignments. It assumes independent, symmetric differences under the null. An all-zero sample returns a p-value of one. This implementation is intended for small groups.
* Benjamini–Hochberg adjustment is applied separately within each family. The output includes the number of comparisons used for each adjusted value.

## Retrieval

Use the columns `group,query,first,last`. Supply one row per query in each group. The two rank bounds are one-based and inclusive. Set them equal for an untied item.

For a tied item the evaluator averages over all positions in the tie. An item tied for places 2 through 4 receives two-thirds credit at rank 3. Its reciprocal-rank contribution is the mean of 1/2, 1/3 and 1/4. The program averages top-1, top-3, top-5 and reciprocal-rank contributions across queries with equal weight.

## License

Distributed under the [MIT License](LICENSE).
