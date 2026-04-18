import pandas as pd
from pathlib import Path

# Dynamically find the project root (Cholera-Climate-ML) 
# This works regardless of what folder your terminal is currently in!
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 1. Load the merged dataset we just built
input_path = PROJECT_ROOT / "data" / "processed_data" / "final" / "cholera_modeling_dataset.csv"
df = pd.read_csv(input_path)

# 2. Handle the Poverty columns exactly as the ML script expects
df['poverty_rate_model'] = df['poverty_rate']
df['poverty_rate_missing_flag'] = df['poverty_rate'].isna().astype(int)

# 3. Create the Future Targets (t_plus_1)
# We sort chronologically, then shift the outbreak columns UP by 1 row within each state
df = df.sort_values(['state', 'year', 'month'])
df['outbreak_binary_t_plus_1'] = df.groupby('state')['outbreak_binary'].shift(-1)
df['cholera_cases_t_plus_1'] = df.groupby('state')['cholera_cases'].shift(-1)

# 4. Drop the very last month for each state (because we don't know its "future" yet)
df = df.dropna(subset=['outbreak_binary_t_plus_1'])

# 5. Save out the final file exactly where the ML script is looking for it!
output_path = PROJECT_ROOT / "data" / "processed_data" / "final" / "cholera_modeling_dataset_primary_2021_2025_forecast_ready.csv"
df.to_csv(output_path, index=False)

print(f"Successfully generated forecast-ready dataset: {output_path}")