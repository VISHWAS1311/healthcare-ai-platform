def generate_summary(
    risk,
    age,
    ejection_fraction,
    serum_creatinine
):

    if risk == "HIGH":

        return f"""
Patient is classified as HIGH RISK.

Key Factors:
- Age: {age}
- Ejection Fraction: {ejection_fraction}
- Serum Creatinine: {serum_creatinine}

Recommendation:
Immediate clinical review and continuous monitoring.
"""

    elif risk == "MEDIUM":

        return f"""
Patient is classified as MEDIUM RISK.

Key Factors:
- Age: {age}
- Ejection Fraction: {ejection_fraction}
- Serum Creatinine: {serum_creatinine}

Recommendation:
Increase monitoring frequency and assess patient condition.
"""

    return f"""
Patient is classified as LOW RISK.

Recommendation:
Continue standard monitoring.
"""