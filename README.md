# Bulldozer Sale Price Prediction (Blue Book for Bulldozers)

## Business Problem
Heavy equipment auction prices fluctuate significantly depending on machine type, age, attachments, and macroeconomic conditions. The objective of this project is to predict the auction `SalePrice` of heavy machinery using historical sales records (`TrainAndValid.csv`) and evaluate model performance using **Root Mean Squared Log Error (RMSLE)** on a strictly chronological future hold-out period.

## Data
- **Source:** Blue Book for Bulldozers historical auction dataset (`412,698` sales records across `53` features, spanning `1989` through April `2012`).
- **Target Variable:** `SalePrice` (auction sale price in USD, transformed via `log1p(SalePrice)` during modeling so squared error aligns directly with RMSLE).
- **ID Columns & Leakage Safeguards:**
  - `SalesID` and `MachineID` are dropped prior to modeling (`MachineID` appears in **`63,890` repeat sales (`15.5%` of the dataset)** of the same machine across time; keeping raw IDs would let tree models memorize individual machines rather than learn generalizable equipment pricing, so if used later, it must only be converted into strictly historical lag features).
  - **Meter Assumption:** `MachineHoursCurrentMeter` and `UsageBand` are assumed to be recorded at pre-auction inspection, before the sale takes place, so they do not represent post-sale target leakage.
  - **Primary Leakage Risk:** Apart from `SalePrice` itself, features are recorded at or before auction; therefore, the main leakage risks in this project are **process-based** (imputing missing values before splitting, leaking future time periods via random splits, keeping raw IDs, or tuning hyperparameters on the test set).

## Key Findings (Part A: Exploratory Data Analysis)

### 1. Macroeconomic Cycles & Market Shifts (`2008–2009` Crash)
- **Median prices clearly reflect the 2008–2009 financial crisis:** Median auction price falls from **$26,000** prior to the crash down to **$22,000** in **2009**, before recovering to **$27,000** by **2012**.
- **Modeling Implication:** Because market conditions shift across economic cycles, a random split would leak future price regimes into training. A strictly chronological split is required to test the model on an unseen market period.

### 2. Post-2006 Volume Surge & Partial `2012` Test Window
- **Sales volume grows sharply after 2006:** Annual auction volume rises to roughly **40,000 sales per year** by **2008–2009**, meaning the majority of training observations reflect recent market years.
- **2012 is a partial year (January–April only):** The 2012 period contains **`11,573` sales** covering only the first four months of the year. This serves as genuine future test data, though it is relatively small and covers only Q1/early Q2 rather than a full seasonal cycle.

### 3. Structural & Disguised Missing Values (`YearMade`, `MachineHours`, Attachments)
- **Placeholder `YearMade == 1000` values:** Exactly **`39,391` rows (`9.54%`)** record `YearMade` as `1000` (a placeholder for unknown manufacture year). Treated as missing/invalid during preprocessing so machine age calculations aren't distorted.
- **Structural attachment missingness (`93.70%`):** Seven equipment-specific columns (such as `Blade_Width`, `Pushblock`, and `Engine_Horsepower`) are missing in the **exact same `93.70%` of rows**, indicating *"this machine category does not have that part"* rather than random data loss.
- **Machine hours missingness & disguised zeros (~82% unusable readings):** `MachineHoursCurrentMeter` is missing in **64.3%** of rows (`265,194` missing; `147,504` present), and among non-null entries, **`73,834` rows (`50.1%`) are recorded as exactly `0`**. Combined, **missing values plus exact zeros account for `339,028` sales (`82.1%`) without a real meter reading**, explaining its weak raw correlation with price (`r = 0.0161`).

### 4. Target Distribution (`SalePrice` vs. `log1p(SalePrice)`)
- **Log transformation normalizes heavy right skew:** Raw `SalePrice` is strongly right-skewed (concentrated between `$10,000` and `$40,000` with a long tail above `$140,000`). Applying `log1p(SalePrice)` produces a symmetric, well-behaved distribution and ensures standard RMSE loss optimizes directly for **RMSLE**.

### 5. Top Price Drivers (Numeric & Categorical)
- **Numeric Features (`log1p(SalePrice)` correlation):** Because the dataset has only two true non-ID numeric predictors, **`YearMade`** (`r = 0.2123`, after filtering out placeholder `1000` values) is the strongest numeric driver—newer equipment commands higher auction prices—while **`MachineHoursCurrentMeter`** (`r = 0.0161`) shows weak raw linear correlation due to `82.1%` missing or zero values.
- **Categorical Median Price Differences:**
  - **`ProductGroup`:** Separates major machinery classes with up to a **4x gap** in median price—Motor Graders (`MG`, median **$40,000**, `n = 26,258`) and Wheel Loaders (`WL`, **$32,000**, `n = 73,216`) sell for far more than Skid Steer Loaders (`SSL`, **$10,000**, `n = 45,011`).
  - **`ProductSize`:** Larger heavy-duty classes (`Large / Medium` at **$44,000**, `Medium` at **$41,000**, `Large` at **$34,000**) command more than **3x** the median price of `Compact` (**$15,000**) and `Mini` (**$13,500**) equipment (with `NaN` rows sitting at **$19,000**, `n = 216,605`).
  - **`Enclosure`:** Enclosed cabs with air conditioning (`EROPS w AC`, median **$47,000**, `n = 92,601`) sell for more than **2.6x** the median price of standard enclosed cabs (`EROPS`, **$23,000**, `n = 141,769`) and open canopies (`OROPS`, **$18,000**, `n = 177,971`).

## Part B & C: Time-Based Split, Baselines & Model Selection

### Chronological Data Split
To mirror real-world forecasting without future leakage, the dataset was sorted by `saledate` and split chronologically:

| Split | Date Range | Row Count | Share of Dataset | Role |
| :--- | :--- | :---: | :---: | :--- |
| **Train** | `<= 2010-12-31` | `365,928` | `88.7%` | Model fitting & historical median lookup |
| **Validation** | `2011-01-01` to `2011-12-31` | `35,197` | `8.5%` | Model selection & feature engineering evaluation |
| **Test** | `>= 2012-01-01` *(Jan–Apr 2012)* | `11,573` | `2.8%` | Final hold-out evaluation *(evaluated once in Part D)* |

### Feature Engineering & Preprocessing (`prepare_features`)
- **Calendar Features:** Extracted `saleYear`, `saleMonth`, `saleDayOfWeek`, and `saleDayOfYear` from `saledate`, then dropped raw `saledate`, `SalesID`, and `MachineID`.
- **Sentinel & Anomaly Cleaning:**
  - Replaced placeholder `YearMade == 1000` values with `NaN`.
  - Engineered `machine_age = saleYear - YearMade` and converted **15 invalid negative ages** (`13` in train+valid, `2` in test) to `NaN`.
  - Replaced disguised missing `MachineHoursCurrentMeter == 0` entries with `NaN`.
- **Leak-Proof Encoding Inside Pipelines:**
  - Used `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2)` fitted strictly on training data so unseen future models/categories encode safely as `-1` and missing structural categories encode as `-2`.
  - Passed low-cardinality categorical columns (`<= 255` unique values) to `HistGradientBoostingRegressor`'s native `categorical_features` splitter while keeping high-cardinality model descriptions (`> 255` categories) as ordinal-encoded numeric features.

## Part D: Final Model Results, Explainability & Error Analysis

### Complete Model Comparison Table (2011 Validation + 2012 Hold-Out Test)

| Model | Evaluation Set | RMSLE | MAE ($) | Within ±20% (%) |
| :--- | :--- | :---: | :---: | :---: |
| **`HistGradientBoostingRegressor` (Train + Valid)** *(Final)* | **2012 Test (`n = 11,573`)** | **`0.2600`** | **`$6,780.21`** | **`61.95%`** |
| **`HistGradientBoostingRegressor` (Train Only)** *(Winner)* | 2011 Valid (`n = 35,197`) | `0.2713` | `$7,065.98` | `59.03%` |
| **`RandomForestRegressor` (50k sample)** | 2011 Valid (`n = 35,197`) | `0.3002` | `$7,762.37` | `55.29%` |
| **Baseline 2: Median per `ProductGroup`** | 2011 Valid (`n = 35,197`) | `0.6001` | `$15,972.27` | `26.68%` |
| **Baseline 1: Overall Median** | 2011 Valid (`n = 35,197`) | `0.7188` | `$18,383.61` | `21.73%` |

- **Generalization Takeaway:** Retraining `HistGradientBoostingRegressor` on all `401,125` historical sales (`1989–2011`) and scoring once on the unseen `2012` test window improved performance across every metric—reaching **`0.2600` RMSLE**, **`$6,780.21` MAE**, and **`61.95%` accuracy within `±20%`** (a **56.7% RMSLE reduction** over the `ProductGroup` median baseline).

### Top 10 Features by Permutation Importance (`2012` Test Set)
Measuring the increase in `RMSLE` when each column is randomly shuffled (`5` repeats):

| Rank | Feature | RMSLE Increase (Mean ± Std) | Business Interpretation |
| :---: | :--- | :---: | :--- |
| **1** | `fiProductClassDesc` | `+0.5187 ± 0.0040` | Detailed equipment class & size/power tier is the primary price anchor. |
| **2** | `machine_age` | `+0.1887 ± 0.0020` | Engineered age (`saleYear - YearMade`) captures depreciation directly. |
| **3** | `fiSecondaryDesc` | `+0.1117 ± 0.0011` | Series/configuration sub-type separates standard vs. heavy-duty trims. |
| **4** | `YearMade` | `+0.0319 ± 0.0004` | Complements `machine_age` for model-year generation shifts. |
| **5** | `Enclosure` | `+0.0316 ± 0.0010` | Enclosed cabs with AC (`EROPS w AC`) vs. open canopies (`OROPS`) shift value. |
| **6** | `ModelID` | `+0.0195 ± 0.0006` | Internal model identifier *(candidate to drop in production to avoid ID reliance)*. |
| **7** | `fiModelDescriptor` | `+0.0184 ± 0.0004` | Additional model specification code. |
| **8** | `fiModelDesc` | `+0.0183 ± 0.0004` | Specific equipment model name. |
| **9** | `datasource` | `+0.0078 ± 0.0003` | Auction data provider source *(candidate to drop in production)*. |
| **10** | `fiBaseModel` | `+0.0064 ± 0.0002` | Base equipment model family. |

