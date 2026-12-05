import pandas as pd
df = pd.read_parquet("data/processed/tracts_clean_ms2.parquet")
geoid = df["GEOID"].astype("string").str.zfill(11)
df["county_fip"] = geoid.str[:5]

features = [
    'lapop1share', 'lapop10share',
    'lahunv1share', 'lahunv10share',
]

outcomes = ['depression', 'mental_distress']

acs_controls = [
    'acs_poverty_rate',
    'acs_median_hh_income', 'acs_pct_bachelors_plus',
    'acs_unemployment_rate', 'acs_pct_no_vehicle'
]


print(acs_controls)