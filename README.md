# HouseXAI · BT0144

Galgotias University B.Tech Computer Science capstone. The project evaluates house price accuracy, SHAP explanations, uncertainty and robustness on historical Ames sales. See [requirements](PRD.md), [research protocol](RESEARCH_PROTOCOL.md), [architecture](ARCHITECTURE.md), [implementation plan](IMPLEMENTATION_PLAN.md) and [phase status](PROJECT_STATUS.md).

## Windows setup

From the project directory in PowerShell, use Python 3.13.2, the interpreter verified for this setup.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/acquire_ames.py
```

## Dataset

Dean De Cock (2011), *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project*, Journal of Statistics Education. [Paper](https://doi.org/10.1080/10691898.2011.11889627)

The original files were acquired from the journal on 2026-12-03. The [raw TSV](https://jse.amstat.org/v19n3/decock/AmesHousing.txt) contains 2,930 Ames, Iowa, sales and 82 columns. SalePrice contains nominal USD. Neighborhood contains 28 groups. Yr Sold spans 2006–2010. Order and PID identify rows and parcels. Gr Liv Area and Lot Area are numeric measurements. MS SubClass, Neighborhood and House Style are categorical despite the numeric codes in MS SubClass. The original [data dictionary](https://jse.amstat.org/v19n3/decock/DataDocumentation.txt) accompanies the file.

The TSV contains 490 blank Lot Frontage cells. Literal NA values indicate structural absence where documented, such as no alley, pool, basement or garage. Keep the raw representation and apply column-specific rules during cleaning. The [provenance manifest](data/raw/provenance.json) holds both SHA-256 checksums and field-level counts.

The journal makes the dataset publicly available for teaching. A dataset-specific redistribution license was not confirmed. Cite the original publication. Results concern recorded historical sales in Ames and have limited applicability to present-day prices or other cities.

If automatic download fails, save both journal links under their original filenames in data/raw/ and rerun the acquisition script. An existing provenance manifest lets the script verify the files against the recorded hashes.

## Reproduce Phase 2

Run these commands from the repository root after Phase 1 setup.

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare
.\.venv\Scripts\python.exe -m pytest -q
```

Join manifests to the raw table on Order read as a string. The validation_fold column is populated for training rows only. Use the estimator returned by src.preparation.preprocessing inside a model Pipeline before cross-validation. The fitted pipeline accepts a property mapping with normalized field names. The feature schema records primary training ranges and categories.

## Reproduce Phase 3

Run the following from the repository root after preparing the split manifests.

```powershell
.\.venv\Scripts\python.exe -u -m scripts.train
.\.venv\Scripts\python.exe -m pytest -q
```

The trainer resumes completed candidates and verifies saved fitted pipelines. Inputs and code fingerprints protect search checkpoints. Each split and family has a results/experiments/phase3 subdirectory containing candidate fold scores, timing, fitted model parameters and training metrics. comparison.csv summarizes the selected configurations. selection.json records six winners and points to the deployment pipeline under artifacts/phase3. Load trusted local pipelines with joblib from the project root so Python can import src.preparation. Supply normalized property keys and interpret predictions as historical USD.
