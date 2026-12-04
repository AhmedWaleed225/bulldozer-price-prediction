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
- **Placeholder `YearMade == 1000` values:** Exactly **`39,391` rows (`9.54%`)** record `YearMade` as `1000` (a placeholder for unknown manufacture year). Part C must treat `1000` as missing/invalid rather than a real year so machine age calculations aren't distorted.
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

## Part B: Time-Based Split & Non-ML Baselines

### Chronological Data Split
To mirror real-world forecasting without future leakage, the dataset was sorted by `saledate` and split chronologically:

| Split | Date Range | Row Count | Share of Dataset | Role |
| :--- | :--- | :---: | :---: | :--- |
| **Train** | `<= 2010-12-31` | `365,928` | `88.7%` | Model fitting & historical median lookup |
| **Validation** | `2011-01-01` to `2011-12-31` | `35,197` | `8.5%` | Model selection & feature engineering evaluation |
| **Test** | `>= 2012-01-01` *(Jan–Apr 2012)* | `11,573` | `2.8%` | Final hold-out evaluation *(locked until Part D)* |

### 2011 Validation Set Baseline Results
Two non-ML baselines were fitted strictly on the `1989–2010` training set and evaluated on the `35,197` sales in `2011`:

| Baseline | RMSLE | MAE ($) | Within ±20% (%) |
| :--- | :---: | :---: | :---: |
| **Overall Median** | `0.7188` | `$18,383.61` | `21.73%` |
| **Median per `ProductGroup`** | **`0.6001`** | **`$15,972.27`** | **`26.68%`** |

- **Baseline Takeaway:** Grouping by `ProductGroup` alone cuts **RMSLE by `0.1187`** (`0.7188` → `0.6001`), reduces average dollar error by **`$2,411.34`**, and lifts predictions within `±20%` of actual sale price from **`21.73%` to `26.68%`**. Any machine learning model built in **Part C** must improve substantially beyond `0.6001` RMSLE to justify its complexity.
