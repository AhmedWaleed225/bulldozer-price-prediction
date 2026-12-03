# Bulldozer Sale Price Prediction (Blue Book for Bulldozers)

## Business Problem
Heavy equipment auction prices fluctuate significantly depending on machine type, age, attachments, and macroeconomic conditions. The objective of this project is to predict the auction `SalePrice` of heavy machinery using historical sales records (`TrainAndValid.csv`) and evaluate model performance using **Root Mean Squared Log Error (RMSLE)** on a strictly chronological future hold-out period.

## Data
- **Source:** Blue Book for Bulldozers historical auction dataset (`412,698` sales records across `53` features, spanning `1989` through April `2012`).
- **Target Variable:** `SalePrice` (auction sale price in USD, transformed via `log1p(SalePrice)` during modeling so squared error aligns directly with RMSLE).
- **ID Columns & Leakage Safeguards:**
  - `SalesID` and `MachineID` are dropped prior to modeling (`MachineID` identifies individual machines across repeat sales; if used in future iterations, it must only be converted into strictly historical lag features such as prior sale count or prior sale price).
  - **Meter Assumption:** `MachineHoursCurrentMeter` and `UsageBand` are assumed to be recorded at pre-auction inspection, before the sale takes place, so they do not represent post-sale target leakage.
  - **Primary Leakage Risk:** Apart from `SalePrice` itself, features are recorded at or before auction; therefore, the main leakage risks in this project are **process-based** (imputing missing values before splitting, leaking future time periods via random splits, keeping raw IDs, or tuning hyperparameters on the test set).

## Key Findings (Part A: Exploratory Data Analysis)

### 1. Macroeconomic Cycles & Market Shifts (`2008–2009` Crash)
- **Median prices clearly reflect the 2008–2009 financial crisis:** Median auction price falls from **$26,000** prior to the crash down to **$22,000** in **2009**, before recovering to **$27,000** by **2012**.
- **Modeling Implication:** Because market conditions shift across economic cycles, a random split would leak future price regimes into training. A strictly chronological split is required to test the model on an unseen market period.

### 2. Post-2006 Volume Surge & Partial `2012` Test Window
- **Sales volume grows sharply after 2006:** Annual auction volume rises to roughly **40,000 sales per year** by **2008–2009**, meaning the majority of training observations reflect recent market years.
- **2012 is a partial year (January–April only):** The 2012 period contains roughly **11,500 sales** covering only the first four months of the year. This serves as genuine future test data, though it is relatively small and covers only Q1/early Q2 rather than a full seasonal cycle.

### 3. Structural & Disguised Missing Values
- **Structural attachment missingness (`93.70%`):** Seven equipment-specific columns (such as `Blade_Width`, `Pushblock`, and `Engine_Horsepower`) are missing in the **exact same `93.70%` of rows**, indicating *"this machine category does not have that part"* rather than random data loss.
- **Machine hours missingness & disguised zeros:** `MachineHoursCurrentMeter` is missing in **64.3%** of rows (`265,194` missing; `147,504` present). Among the non-null entries, **`73,834` rows (`50.1%`) are recorded as exactly `0`**, which likely represents disguised missing/unknown meter readings alongside genuinely unused machines (and explains why its raw linear correlation with `log1p(SalePrice)` is near zero at `r = 0.0161`).

### 4. Target Distribution (`SalePrice` vs. `log1p(SalePrice)`)
- **Log transformation normalizes heavy right skew:** Raw `SalePrice` is strongly right-skewed (concentrated between `$10,000` and `$40,000` with a long tail above `$140,000`). Applying `log1p(SalePrice)` produces a symmetric, well-behaved distribution and ensures standard RMSE loss optimizes directly for **RMSLE**.

### 5. Top Price Drivers (Numeric & Categorical)
- **Numeric Features (`log1p(SalePrice)` correlation):** Because the dataset has only two true non-ID numeric predictors, **`YearMade`** (`r = 0.2123`, after filtering out placeholder `1000` values) is the strongest numeric driver—newer equipment commands higher auction prices—while **`MachineHoursCurrentMeter`** (`r = 0.0161`) shows weak raw linear correlation due to heavy missingness and disguised `0` values.
- **Categorical Median Price Differences:**
  - **`ProductGroup`:** Separates major machinery classes with up to a **4x gap** in median price—Motor Graders (`MG`, median **$40,000**, `n = 26,258`) and Wheel Loaders (`WL`, **$32,000**, `n = 73,216`) sell for far more than Skid Steer Loaders (`SSL`, **$10,000**, `n = 45,011`).
  - **`ProductSize`:** Larger heavy-duty classes (`Large / Medium` at **$44,000**, `Medium` at **$41,000**, `Large` at **$34,000**) command more than **3x** the median price of `Compact` (**$15,000**) and `Mini` (**$13,500**) equipment (with `NaN` rows sitting at **$19,000**, `n = 216,605`).
  - **`Enclosure`:** Enclosed cabs with air conditioning (`EROPS w AC`, median **$47,000**, `n = 92,601`) sell for more than **2.6x** the median price of standard enclosed cabs (`EROPS`, **$23,000**, `n = 141,769`) and open canopies (`OROPS`, **$18,000**, `n = 177,971`).
