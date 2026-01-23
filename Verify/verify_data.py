"""
Quick script to verify your emergency_calls.csv data
Run this to see what's in your data before training
"""

import pandas as pd
import numpy as np

print("="*60)
print("EMERGENCY CALLS DATA VERIFICATION")
print("="*60)

# Load the data
df = pd.read_csv('data/raw/emergency_calls.csv')

print(f"\n📊 Dataset Overview")
print(f"  Total calls: {len(df):,}")
print(f"  Total columns: {len(df.columns)}")

# Check severity distribution
print(f"\n🔢 Severity Distribution")
severity_counts = df['severity'].value_counts().sort_index()
for severity, count in severity_counts.items():
    percentage = (count / len(df)) * 100
    print(f"  Severity {severity}: {count:,} ({percentage:.1f}%)")

# Check criticality distribution
print(f"\n⚠️  Criticality Distribution")
if 'criticality' in df.columns:
    criticality_counts = df['criticality'].value_counts()
    for crit, count in criticality_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {crit}: {count:,} ({percentage:.1f}%)")

# Check survival outcomes
print(f"\n💚 Survival Outcomes")
if 'survival_outcome' in df.columns:
    survival_counts = df['survival_outcome'].value_counts()
    for outcome, count in survival_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {outcome}: {count:,} ({percentage:.1f}%)")

# Check dispatch status
print(f"\n🚑 Dispatch Status")
if 'dispatch_status' in df.columns:
    dispatch_counts = df['dispatch_status'].value_counts()
    for status, count in dispatch_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {status}: {count:,} ({percentage:.1f}%)")

# Check hospital usage
print(f"\n🏥 Hospital Usage")
if 'nearest_hospital' in df.columns:
    hospital_counts = df['nearest_hospital'].value_counts()
    print(f"  Unique hospitals: {len(hospital_counts)}")
    print(f"  Most used hospital: {hospital_counts.index[0]} ({hospital_counts.iloc[0]} calls)")
    print(f"  Least used hospital: {hospital_counts.index[-1]} ({hospital_counts.iloc[-1]} calls)")

# Check distance and response time
print(f"\n📏 Distance and Response Time")
if 'distance_to_hospital_km' in df.columns:
    print(f"  Avg distance to hospital: {df['distance_to_hospital_km'].mean():.2f} km")
    print(f"  Min distance: {df['distance_to_hospital_km'].min():.2f} km")
    print(f"  Max distance: {df['distance_to_hospital_km'].max():.2f} km")

if 'ambulance_travel_time_minutes' in df.columns:
    print(f"  Avg travel time: {df['ambulance_travel_time_minutes'].mean():.2f} minutes")
    print(f"  Min travel time: {df['ambulance_travel_time_minutes'].min():.2f} minutes")
    print(f"  Max travel time: {df['ambulance_travel_time_minutes'].max():.2f} minutes")

# Check symptoms
print(f"\n🩺 Top 10 Symptoms")
if 'symptom' in df.columns:
    symptom_counts = df['symptom'].value_counts().head(10)
    for symptom, count in symptom_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {symptom}: {count:,} ({percentage:.1f}%)")

# Data quality checks
print(f"\n✅ Data Quality Checks")
print(f"  Missing values:")
for col in df.columns:
    missing = df[col].isna().sum()
    if missing > 0:
        print(f"    {col}: {missing} ({missing/len(df)*100:.1f}%)")

if df.isna().sum().sum() == 0:
    print(f"    ✅ No missing values!")

# Severity vs Survival correlation
print(f"\n📊 Severity vs Survival")
if 'severity' in df.columns and 'survival_outcome' in df.columns:
    for severity in sorted(df['severity'].unique()):
        subset = df[df['severity'] == severity]
        survived = (subset['survival_outcome'] == 'survived').sum()
        total = len(subset)
        survival_rate = (survived / total) * 100 if total > 0 else 0
        print(f"  Severity {severity}: {survival_rate:.1f}% survived")

# Response time vs Survival
print(f"\n⏱️  Response Time vs Survival (Life-Threatening Cases)")
if all(col in df.columns for col in ['criticality', 'response_time_label', 'survival_outcome']):
    life_threatening = df[df['criticality'] == 'life_threatening']
    if len(life_threatening) > 0:
        for response in ['fast', 'medium', 'slow']:
            subset = life_threatening[life_threatening['response_time_label'] == response]
            if len(subset) > 0:
                survived = (subset['survival_outcome'] == 'survived').sum()
                total = len(subset)
                survival_rate = (survived / total) * 100
                print(f"  {response.capitalize()} response: {survival_rate:.1f}% survived ({total} cases)")

print("\n" + "="*60)
print("DATA VERIFICATION COMPLETE")
print("="*60)

# Critical issues check
print("\n🔍 Checking for Critical Issues...")
issues = []

# Issue 1: Severity range
unique_severities = df['severity'].unique()
if min(unique_severities) < 1 or max(unique_severities) > 5:
    issues.append(f"⚠️  Severity values outside expected range (1-5): {sorted(unique_severities)}")

# Issue 2: Unrealistic survival rates
if 'criticality' in df.columns and 'survival_outcome' in df.columns:
    life_threatening = df[df['criticality'] == 'life_threatening']
    if len(life_threatening) > 0:
        survival_rate = (life_threatening['survival_outcome'] == 'survived').sum() / len(life_threatening)
        if survival_rate > 0.95:
            issues.append(f"⚠️  Life-threatening survival rate seems too high: {survival_rate:.1%}")
        elif survival_rate < 0.20:
            issues.append(f"⚠️  Life-threatening survival rate seems too low: {survival_rate:.1%}")

# Issue 3: Missing hospitals
if 'nearest_hospital' in df.columns:
    missing_hospitals = df['nearest_hospital'].isna().sum()
    if missing_hospitals > 0:
        issues.append(f"⚠️  {missing_hospitals} calls without nearest hospital assigned")

if issues:
    print("\n⚠️  Issues Found:")
    for issue in issues:
        print(f"  {issue}")
else:
    print("\n✅ No critical issues found!")

print("\n" + "="*60)
print("READY FOR MODEL TRAINING")
print("="*60)
print(f"\nYour data has:")
print(f"  ✅ {len(df):,} emergency calls")
print(f"  ✅ {len(df['severity'].unique())} severity levels: {sorted(df['severity'].unique())}")
print(f"  ✅ {len(df.columns)} features")
print(f"\nNOTE: XGBoost expects classes [0, 1, 2, 3]")
print(f"      Your data has: {sorted(df['severity'].unique())}")
print(f"      The training script will remap these automatically!")
print("="*60)
