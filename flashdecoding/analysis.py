"""Shared measurement eligibility policy."""
def truth(series):
    return series.astype(str).str.lower().isin(['true','1'])


def eligible_measurements(raw):
    """Numerical validity and permission to include a timing are separate."""
    checked=truth(raw.valid)
    if 'numerical_checks' not in raw or 'measurement_eligible' not in raw:return checked
    return checked | ((raw.numerical_checks=='disabled') & truth(raw.measurement_eligible))
