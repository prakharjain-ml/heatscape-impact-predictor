"""
Data generation script for HeatScape Impact Predictor.
Generates synthetic but realistic construction worker safety data.
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

def generate_worker_data(n_records=12000, seed=42):
    """
    Generate synthetic construction worker data for HeatScape impact analysis.
    
    Args:
        n_records (int): Number of worker records to generate
        seed (int): Random seed for reproducibility
    
    Returns:
        pd.DataFrame: Generated worker dataset
    """
    np.random.seed(seed)
    
    # Define Indian construction regions with different climate characteristics
    regions = {
        'Rajasthan': {'temp_base': 38, 'temp_var': 7, 'safety_base': 2.5},
        'Gujarat': {'temp_base': 35, 'temp_var': 6, 'safety_base': 3.0},
        'Maharashtra': {'temp_base': 32, 'temp_var': 5, 'safety_base': 3.5},
        'Karnataka': {'temp_base': 30, 'temp_var': 4, 'safety_base': 3.8},
        'Andhra Pradesh': {'temp_base': 33, 'temp_var': 5, 'safety_base': 3.2},
        'Tamil Nadu': {'temp_base': 31, 'temp_var': 4, 'safety_base': 3.6},
        'Uttar Pradesh': {'temp_base': 29, 'temp_var': 6, 'safety_base': 2.8},
        'Bihar': {'temp_base': 28, 'temp_var': 5, 'safety_base': 2.6}
    }
    
    # Generate base features
    data = []
    
    for i in range(n_records):
        # Select random region
        region = np.random.choice(list(regions.keys()))
        region_info = regions[region]
        
        # Worker demographics
        worker_age = np.random.normal(35, 8)
        worker_age = np.clip(worker_age, 18, 60)
        
        # Work conditions based on region
        site_temperature = np.random.normal(region_info['temp_base'], region_info['temp_var'])
        site_temperature = np.clip(site_temperature, 25, 45)
        
        hours_worked = np.random.normal(9, 1.5)
        hours_worked = np.clip(hours_worked, 6, 12)
        
        # Site safety rating influenced by region
        site_safety_rating = np.random.normal(region_info['safety_base'], 0.8)
        site_safety_rating = np.clip(site_safety_rating, 1, 5)
        
        # Cap usage (higher probability for sites with better safety ratings)
        cap_usage_prob = 0.3 + (site_safety_rating - 1) * 0.15
        cap_usage = np.random.random() < cap_usage_prob
        
        # Experience factor (older workers tend to be more experienced)
        experience_years = max(0, np.random.normal((worker_age - 18) * 0.6, 3))
        
        # Calculate incidents based on realistic relationships
        # Base injury rate influenced by temperature, hours, and safety rating
        base_injury_rate = (
            0.5 + 
            (site_temperature - 25) * 0.02 +  # Higher temp = more injuries
            (hours_worked - 8) * 0.1 +        # Longer hours = more injuries
            (5 - site_safety_rating) * 0.3     # Lower safety = more injuries
        )
        
        # Cap usage reduces injuries by 40-60%
        injury_reduction_factor = 0.5 if cap_usage else 1.0
        injury_incidents = np.random.poisson(base_injury_rate * injury_reduction_factor)
        injury_incidents = min(injury_incidents, 5)  # Cap at 5
        
        # Heat stress incidents
        base_heat_stress = (
            0.1 + 
            max(0, (site_temperature - 30) * 0.03) +  # Much higher impact of temperature
            max(0, (hours_worked - 8) * 0.05)
        )
        
        # Caps are very effective against heat stress (70% reduction)
        heat_reduction_factor = 0.3 if cap_usage else 1.0
        heat_stress_rate = max(0.01, base_heat_stress * heat_reduction_factor)  # Ensure positive
        heat_stress_incidents = np.random.poisson(heat_stress_rate)
        heat_stress_incidents = min(heat_stress_incidents, 3)  # Cap at 3
        
        # Site type
        site_types = ['Residential', 'Commercial', 'Infrastructure', 'Industrial']
        site_type = np.random.choice(site_types)
        
        # Company size
        company_sizes = ['Small (<50)', 'Medium (50-200)', 'Large (200+)']
        company_size = np.random.choice(company_sizes)
        
        data.append({
            'worker_id': f'W{i+1:05d}',
            'worker_age': round(worker_age, 1),
            'region': region,
            'site_temperature': round(site_temperature, 1),
            'hours_worked_daily': round(hours_worked, 1),
            'cap_usage': cap_usage,
            'experience_years': round(experience_years, 1),
            'site_safety_rating': round(site_safety_rating, 1),
            'site_type': site_type,
            'company_size': company_size,
            'injury_incidents_monthly': injury_incidents,
            'heat_stress_incidents_monthly': heat_stress_incidents,
            'data_collection_date': (datetime.now() - timedelta(days=np.random.randint(0, 365))).strftime('%Y-%m-%d')
        })
    
    df = pd.DataFrame(data)
    
    # Add derived features
    df['temperature_risk_category'] = pd.cut(df['site_temperature'], 
                                           bins=[0, 30, 35, 40, 50], 
                                           labels=['Low', 'Medium', 'High', 'Extreme'])
    
    df['high_risk_site'] = ((df['site_safety_rating'] < 3) | 
                           (df['injury_incidents_monthly'] > 2) | 
                           (df['heat_stress_incidents_monthly'] > 1))
    
    # Calculate injury reduction percentage for cap users
    df['injury_reduction_pct'] = 0
    cap_users = df[df['cap_usage'] == True]
    non_cap_users = df[df['cap_usage'] == False]
    
    # Simulate injury reduction based on conditions
    for idx, row in cap_users.iterrows():
        base_injury_expected = (
            0.5 + 
            (row['site_temperature'] - 25) * 0.02 +
            (row['hours_worked_daily'] - 8) * 0.1 +
            (5 - row['site_safety_rating']) * 0.3
        )
        
        actual_injury_rate = row['injury_incidents_monthly']
        reduction_pct = max(0, (base_injury_expected - actual_injury_rate) / base_injury_expected * 100)
        df.at[idx, 'injury_reduction_pct'] = round(min(reduction_pct, 80), 1)  # Cap at 80%
    
    return df

def main():
    """Generate and save the worker dataset."""
    print("Generating HeatScape worker safety dataset...")
    
    # Generate the dataset
    df = generate_worker_data(12000)
    
    # Create data directory if it doesn't exist
    os.makedirs('../data', exist_ok=True)
    
    # Save to CSV
    output_path = '../data/worker_data.csv'
    df.to_csv(output_path, index=False)
    
    print(f"Dataset generated successfully!")
    print(f"Records: {len(df)}")
    print(f"Features: {len(df.columns)}")
    print(f"Saved to: {output_path}")
    
    # Print summary statistics
    print("\nDataset Summary:")
    print("=" * 50)
    print(f"Cap usage rate: {df['cap_usage'].mean():.1%}")
    print(f"Average injury reduction (cap users): {df[df['cap_usage']]['injury_reduction_pct'].mean():.1f}%")
    print(f"Average temperature: {df['site_temperature'].mean():.1f}°C")
    print(f"High-risk sites: {df['high_risk_site'].mean():.1%}")
    print(f"Regions covered: {df['region'].nunique()}")
    
    print("\nRegional breakdown:")
    print(df['region'].value_counts())

if __name__ == "__main__":
    main()