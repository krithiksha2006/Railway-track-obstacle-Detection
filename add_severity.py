import pandas as pd

# CSV load pண்ணுங்க
df = pd.read_csv("outputs/features.csv")

# Severity decide pண்ண function
def get_severity(row):
    if row['num_objects'] == 0:
        return "Normal"
    elif row['num_objects'] == 1 and row['bbox_area'] < 5000:
        return "Low"
    elif row['num_objects'] == 1 and row['bbox_area'] >= 5000:
        return "Medium"
    elif row['num_objects'] >= 2:
        return "High"
    else:
        return "Medium"

# Puthu column add pண்ணுங்க
df['severity'] = df.apply(get_severity, axis=1)

# Puthu file ah save pண்ணுங்க
df.to_csv("outputs/features_labeled.csv", index=False)

print("Done! Saved to outputs/features_labeled.csv")
print(df['severity'].value_counts())