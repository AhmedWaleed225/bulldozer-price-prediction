# Bulldozer Sale Price Prediction (Blue Book for Bulldozers)

**Headline Business Result:** For future auctions (`2012` hold-out test set), the model prices **62% of machines (`61.95%`) within ±20%** of their actual sale price (average miss **$6,780**), compared with only **27% (`26.68%`)** for a simple `ProductGroup` median rule of thumb.

## Business Problem
Heavy equipment auction prices fluctuate significantly depending on machine type, age, attachments, and macroeconomic conditions. The objective of this project is to predict the auction `SalePrice` of heavy machinery using historical sales records (`TrainAndValid.csv`) so auction staff and buyers can benchmark valuations accurately on unseen future sales.

## Data & Leakage Safeguards
- **Source:** Blue Book for Bulldozers historical auction dataset (`412,698` sales records across `53` features, spanning `1989` through April `2012`).
- **Target Variable:** `SalePrice` (auction sale price in USD, transformed via `log1p(SalePrice)` during modeling so squared error aligns directly with RMSLE).
- **ID Columns & Repeat Sales:**
  - `SalesID` and `MachineID` are dropped prior to modeling (`MachineID` appears in **`63,890` repeat sales (`15.5%` of the dataset)** of the same machine across time; keeping raw IDs would let tree models memorize individual machines rather than learn generalizable equipment pricing).
  - **Meter Assumption:** `MachineHoursCurrentMeter` and `UsageBand` are assumed to be recorded at pre-auction inspection, before the sale takes place, so they do not represent post-sale target leakage.
- **Process Leakage Safeguards (Row-Level Rules vs. Learned Steps):**
  - **Row-level rules (`prepare_features`):** Deterministic transformations that inspect only one row at a time (extracting `saleYear`/`saleMonth`, replacing `YearMade == 1000` and `MachineHoursCurrentMeter == 0` with `NaN`, computing `machine_age`) cannot leak across rows and are safely applied to each split independently.
  - **Learned steps (`ColumnTransformer` + `Pipeline`):** Stateful transformations that learn statistics or category mappings across rows (`OrdinalEncoder`, `SimpleImputer`, and model fitting) are encapsulated inside Scikit-Learn pipelines fitted **strictly on training data**, while the `2012` test set remains completely untouched until a single final evaluation.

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
- **Numeric Features (`log1p(SalePrice)` correlation):** **`YearMade`** (`r = 0.2123`, after filtering out placeholder `1000` values) is the strongest numeric driver—newer equipment commands higher auction prices—while **`MachineHoursCurrentMeter`** (`r = 0.0161`) shows weak raw linear correlation due to `82.1%` missing or zero values.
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

- **Generalization & Over-/Under-Pricing Check (`2012` Test Set):** Retraining on `Train + Validation (1989–2011)` improved test performance to **`0.2600` RMSLE**, **`$6,780.21` MAE**, and **`61.95%` within `±20%`**. Comparing overall price levels on `2012` shows a **median predicted price of `$24,965.05` against an actual median sale price of `$27,000.00`** (`-$2,034.95` / `-7.5%`)—confirming that tree-based models slightly under-price the 2012 market recovery because decision trees cannot extrapolate upward beyond historical training price ceilings.

### Top 10 Features by Permutation Importance (`2012` Test Set)
Measuring the increase in `RMSLE` when each column is randomly shuffled (`5` repeats):

| Rank | Feature | RMSLE Increase (Mean ± Std) | Business Interpretation |
| :---: | :--- | :---: | :--- |
| **1** | `fiProductClassDesc` | `+0.5187 ± 0.0040` | Detailed equipment class & size/power tier is the primary price anchor. |
| **2** | `machine_age` | `+0.1887 ± 0.0020` | Engineered age (`saleYear - YearMade`) captures depreciation directly. |
| **3** | `fiSecondaryDesc` | `+0.1117 ± 0.0011` | Series/configuration sub-type separates standard vs. heavy-duty trims. |

### Top 10 Features by Permutation Importance (2012 Test Set — for reporting only)
Measuring the increase in `RMSLE` when each column is randomly shuffled (`5` repeats):

| Rank | Feature | RMSLE Increase (Mean ± Std) | Business Interpretation |
| :---: | :--- | :---: | :--- |
| **1** | `fiProductClassDesc` | `+0.5187 ± 0.0040` | Detailed equipment class & size/power tier is the primary price anchor. |
| **2** | `machine_age` | `+0.1887 ± 0.0020` | Engineered age (`saleYear - YearMade`) captures depreciation directly. |
| **3** | `fiSecondaryDesc` | `+0.1117 ± 0.0011` | Series/configuration sub-type separates standard vs. heavy-duty trims. |
| **4** | `YearMade` | `+0.0319 ± 0.0004` | Complements `machine_age` for model-year generation shifts. |
| **5** | `Enclosure` | `+0.0316 ± 0.0010` | Enclosed cabs with AC (`EROPS w AC`) vs. open canopies (`OROPS`) shift value. |
| **6** | `ModelID` | `+0.0195 ± 0.0006` | Internal catalog model identifier. |
| **7** | `fiModelDescriptor` | `+0.0184 ± 0.0004` | Additional model specification code. |
| **8** | `fiModelDesc` | `+0.0183 ± 0.0004` | Specific equipment model name. |
| **9** | `datasource` | `+0.0078 ± 0.0003` | Auction data provider source. |
| **10** | `fiBaseModel` | `+0.0064 ± 0.0002` | Base equipment model family. |

### Error Analysis Findings (2012 Test Set)
- **Unknown manufacturing year is the weakest segment:** Machines with missing manufacture year (`YearMade == 1000`, `n = 1,208`) land only **47% (`46.77%`) within `±20%`** (`0.3598` RMSLE), compared with **66% (`66.11%`) for 4–7-year-old machines** (`0.2316` RMSLE)—showing that recording `YearMade` accurately at intake is the clearest data-quality win for the client.
- **Expensive machines (`Over $50,000`) are hardest to price:** High-value machinery over `$50,000` (`n = 2,671`) hits only **55% (`55.00%`) within `±20%`**, with an **average miss of `$15,450`** (`0.2975` RMSLE), compared with **65%** accuracy in the `$15k–$50k` brackets (`0.2288–0.2480` RMSLE).
- **Compact loaders are most accurate; heavy earthmovers are least:** **Backhoe loaders (`BL`, `70%`)** and **skid steer loaders (`SSL`, `67%`)** achieve the highest accuracy within `±20%` (`0.2118–0.2206` RMSLE), while **track-type tractors (`TTT`, `57%`)** and **motor graders (`MG`, `60%`)** show wider error spread (`0.2812–0.2846` RMSLE).
- **Small sample caveat on `0–3 yr` machines:** Only **`90` machines aged `0–3` years** were sold in early `2012` (`60.00%` within `±20%`), so treat that row's numbers with caution compared to the larger `4–20+` year groups (`1,387–3,514` machines each).
