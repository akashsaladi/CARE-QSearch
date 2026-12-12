# Data

The benchmark uses two public datasets from the UCI Machine Learning Repository. Both are
licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode),
which allows redistribution with attribution. The files the code reads are committed in the
folders the loader expects ([`src/data_loader.py`](../src/data_loader.py)); the rest of each UCI
archive is not.

| Dataset | Committed files | Records used | DOI | UCI page |
|---|---|---:|---|---|
| Heart Disease (Cleveland subset) | `heart+disease/processed.cleveland.data`, `heart+disease/heart-disease.names` | 303 | [10.24432/C52P4X](https://doi.org/10.24432/C52P4X) | https://archive.ics.uci.edu/dataset/45/heart+disease |
| Statlog (Heart) | `statlog+heart/heart.dat`, `statlog+heart/heart.doc` | 270 | [10.24432/C57303](https://doi.org/10.24432/C57303) | https://archive.ics.uci.edu/dataset/145/statlog+heart |

The `.names` and `.doc` files are the original UCI descriptions of the attributes and coding.

## Checksums

SHA-256 of the data files as distributed by UCI (LF line endings):

| File | SHA-256 |
|---|---|
| `heart+disease/processed.cleveland.data` | `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8` |
| `statlog+heart/heart.dat` | `f5f3b4204c285bafadd85cb735f38b47689f2be7047feb172dcbeab648110bf9` |

Check them, and download the files again if they are missing or altered:

```bash
python scripts/fetch_data.py
```

The script downloads `https://archive.ics.uci.edu/static/public/45/heart+disease.zip` and
`https://archive.ics.uci.edu/static/public/145/statlog+heart.zip`, extracts only the four files
above and refuses to write a data file whose checksum does not match. On Windows, Git may convert
the files to CRLF line endings on checkout (`core.autocrlf=true`); the script accepts a file that
matches after CRLF is turned back into LF, and the loader reads both forms the same way.

## Attribution

- Janosi, A., Steinbrunn, W., Pfisterer, M., and Detrano, R. (1989). Heart Disease [Dataset].
  UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X.
  The Cleveland records were collected at the Cleveland Clinic Foundation (principal investigator
  Robert Detrano, M.D., Ph.D.).
- Statlog (Heart) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C57303.

No changes were made to the committed files. Six Cleveland records have a missing value (`?`)
in `ca` or `thal`; the loader reads these as missing, and under the default (strict) missing-value policy a record with a missing value never
satisfies a predicate on that attribute.
