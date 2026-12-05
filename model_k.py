import pandas as pd
import statsmodels.formula.api as smf

df = pd.read_parquet("data/processed/tracts_clean_ms2.parquet")

geoid = df["GEOID"].astype("string").str.zfill(11)

df["county_fips"] = geoid.str[:5]

access_vars = [
    'lapop1share', 'lapop10share',
    'lahunv1share', 'lahunv10share',
]
outcomes = ['depression', 'mental_distress']
acs_controls = [
    'acs_poverty_rate',
    'acs_median_hh_income', 'acs_pct_bachelors_plus',
    'acs_unemployment_rate', 'acs_pct_no_vehicle'
]

features = access_vars + acs_controls
columns = outcomes + ["state_fips", "county_fips"] + features
model_data = df[columns].dropna().copy()

predictor_terms = " + ".join(features)
results = {}

for outcome in outcomes: 
    formula = f"{outcome} ~ {predictor_terms}"

    model = smf.mixedlm(
        formula,
        data=model_data,
        groups="state_fips",
        re_formula="1",
        vc_formula={"county": "0 + C(county_fips)"},
        use_sparse=True
    )

    result = model.fit(reml=True)
    results[outcome] = result

    print(f"\nConverged: {result.converged}")
    print(result.summary())