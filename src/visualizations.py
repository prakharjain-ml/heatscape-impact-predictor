"""
Visualization utilities for HeatScape Impact Predictor.
Creates comprehensive plots for EDA and model performance analysis.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix
from data_processing import HeatScapeDataProcessor
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class HeatScapeVisualizer:
    """
    Visualization suite for HeatScape data analysis and model evaluation.
    """
    
    def __init__(self, data_processor=None):
        """
        Initialize visualizer.
        
        Args:
            data_processor: HeatScapeDataProcessor instance
        """
        self.data_processor = data_processor or HeatScapeDataProcessor()
        self.data = None
        
        # Load data if not already loaded
        if self.data_processor.data is None:
            self.data_processor.load_data()
            self.data_processor.clean_data()
            self.data_processor.engineer_features()
        
        self.data = self.data_processor.data
    
    def create_eda_plots(self, save_plots=True, plot_dir='../assets'):
        """
        Create comprehensive exploratory data analysis plots.
        
        Args:
            save_plots (bool): Whether to save plots to disk
            plot_dir (str): Directory to save plots
        """
        if save_plots:
            import os
            os.makedirs(plot_dir, exist_ok=True)
        
        # 1. Worker Demographics
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('HeatScape Worker Demographics Analysis', fontsize=16, fontweight='bold')
        
        # Age distribution
        axes[0, 0].hist(self.data['worker_age'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].set_title('Worker Age Distribution')
        axes[0, 0].set_xlabel('Age (years)')
        axes[0, 0].set_ylabel('Frequency')
        
        # Experience years
        axes[0, 1].hist(self.data['experience_years'], bins=25, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[0, 1].set_title('Work Experience Distribution')
        axes[0, 1].set_xlabel('Experience (years)')
        axes[0, 1].set_ylabel('Frequency')
        
        # Regional distribution
        region_counts = self.data['region'].value_counts()
        axes[1, 0].bar(region_counts.index, region_counts.values, color='coral', alpha=0.7)
        axes[1, 0].set_title('Workers by Region')
        axes[1, 0].set_xlabel('Region')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Cap usage by region
        cap_usage_by_region = self.data.groupby('region')['cap_usage'].mean().sort_values(ascending=False)
        axes[1, 1].bar(cap_usage_by_region.index, cap_usage_by_region.values, color='gold', alpha=0.7)
        axes[1, 1].set_title('Cap Usage Rate by Region')
        axes[1, 1].set_xlabel('Region')
        axes[1, 1].set_ylabel('Cap Usage Rate')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        if save_plots:
            plt.savefig(f'{plot_dir}/worker_demographics.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. Environmental Conditions
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Environmental Conditions & Work Intensity', fontsize=16, fontweight='bold')
        
        # Temperature distribution
        axes[0, 0].hist(self.data['site_temperature'], bins=30, alpha=0.7, color='orange', edgecolor='black')
        axes[0, 0].set_title('Site Temperature Distribution')
        axes[0, 0].set_xlabel('Temperature (°C)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].axvline(self.data['site_temperature'].mean(), color='red', linestyle='--', 
                          label=f'Mean: {self.data["site_temperature"].mean():.1f}°C')
        axes[0, 0].legend()
        
        # Hours worked
        axes[0, 1].hist(self.data['hours_worked_daily'], bins=20, alpha=0.7, color='purple', edgecolor='black')
        axes[0, 1].set_title('Daily Hours Worked Distribution')
        axes[0, 1].set_xlabel('Hours per Day')
        axes[0, 1].set_ylabel('Frequency')
        
        # Temperature vs Hours scatter
        scatter = axes[1, 0].scatter(self.data['site_temperature'], self.data['hours_worked_daily'], 
                                   c=self.data['cap_usage'], cmap='RdYlBu', alpha=0.6)
        axes[1, 0].set_title('Temperature vs Hours Worked (Colored by Cap Usage)')
        axes[1, 0].set_xlabel('Site Temperature (°C)')
        axes[1, 0].set_ylabel('Hours Worked Daily')
        plt.colorbar(scatter, ax=axes[1, 0], label='Cap Usage')
        
        # Safety rating distribution
        axes[1, 1].hist(self.data['site_safety_rating'], bins=15, alpha=0.7, color='green', edgecolor='black')
        axes[1, 1].set_title('Site Safety Rating Distribution')
        axes[1, 1].set_xlabel('Safety Rating (1-5)')
        axes[1, 1].set_ylabel('Frequency')
        
        plt.tight_layout()
        if save_plots:
            plt.savefig(f'{plot_dir}/environmental_conditions.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 3. Safety Outcomes Analysis
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('HeatScape Safety Impact Analysis', fontsize=16, fontweight='bold')
        
        # Injury incidents by cap usage
        injury_by_cap = self.data.groupby('cap_usage')['injury_incidents_monthly'].mean()
        axes[0, 0].bar(['No Cap', 'With Cap'], injury_by_cap.values, color=['red', 'green'], alpha=0.7)
        axes[0, 0].set_title('Average Monthly Injuries by Cap Usage')
        axes[0, 0].set_ylabel('Average Injuries per Month')
        
        # Add value labels on bars
        for i, v in enumerate(injury_by_cap.values):
            axes[0, 0].text(i, v + 0.05, f'{v:.2f}', ha='center', fontweight='bold')
        
        # Heat stress incidents
        heat_by_cap = self.data.groupby('cap_usage')['heat_stress_incidents_monthly'].mean()
        axes[0, 1].bar(['No Cap', 'With Cap'], heat_by_cap.values, color=['orange', 'blue'], alpha=0.7)
        axes[0, 1].set_title('Average Heat Stress Incidents by Cap Usage')
        axes[0, 1].set_ylabel('Average Heat Stress per Month')
        
        for i, v in enumerate(heat_by_cap.values):
            axes[0, 1].text(i, v + 0.02, f'{v:.2f}', ha='center', fontweight='bold')
        
        # Injury reduction distribution (cap users only)
        cap_users = self.data[self.data['cap_usage'] == True]
        axes[1, 0].hist(cap_users['injury_reduction_pct'], bins=30, alpha=0.7, color='teal', edgecolor='black')
        axes[1, 0].set_title('Injury Reduction Distribution (Cap Users)')
        axes[1, 0].set_xlabel('Injury Reduction (%)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].axvline(cap_users['injury_reduction_pct'].mean(), color='red', linestyle='--',
                          label=f'Mean: {cap_users["injury_reduction_pct"].mean():.1f}%')
        axes[1, 0].legend()
        
        # High-risk site analysis
        risk_by_cap = pd.crosstab(self.data['cap_usage'], self.data['high_risk_site'], normalize='index')
        risk_by_cap.plot(kind='bar', ax=axes[1, 1], color=['green', 'red'], alpha=0.7)
        axes[1, 1].set_title('Site Risk Level by Cap Usage')
        axes[1, 1].set_xlabel('Cap Usage')
        axes[1, 1].set_ylabel('Proportion')
        axes[1, 1].legend(['Safe Site', 'High Risk Site'])
        axes[1, 1].tick_params(axis='x', rotation=0)
        
        plt.tight_layout()
        if save_plots:
            plt.savefig(f'{plot_dir}/safety_impact_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 4. Correlation Heatmap
        plt.figure(figsize=(12, 8))
        
        # Select numeric columns for correlation
        numeric_cols = ['worker_age', 'site_temperature', 'hours_worked_daily', 'experience_years',
                       'site_safety_rating', 'injury_incidents_monthly', 'heat_stress_incidents_monthly',
                       'injury_reduction_pct', 'work_intensity', 'composite_risk_score']
        
        correlation_matrix = self.data[numeric_cols].corr()
        
        # Create heatmap
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                    square=True, linewidths=0.5, cbar_kws={"shrink": .8})
        plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_plots:
            plt.savefig(f'{plot_dir}/correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_model_performance(self, model_metrics, save_plots=True, plot_dir='../assets'):
        """
        Create model performance visualization plots.
        
        Args:
            model_metrics (dict): Dictionary containing model performance metrics
            save_plots (bool): Whether to save plots
            plot_dir (str): Directory to save plots
        """
        if save_plots:
            import os
            os.makedirs(plot_dir, exist_ok=True)
        
        # Model comparison
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('HeatScape Model Performance Summary', fontsize=16, fontweight='bold')
        
        # Regression metrics
        if 'regression' in model_metrics:
            reg_metrics = model_metrics['regression']
            metrics_names = ['Train R²', 'Test R²', 'CV R²']
            metrics_values = [reg_metrics['train_r2'], reg_metrics['test_r2'], 
                            1 - (reg_metrics['cv_rmse'] / self.data['injury_reduction_pct'].std())**2]
            
            bars1 = axes[0].bar(metrics_names, metrics_values, color=['lightblue', 'blue', 'navy'], alpha=0.7)
            axes[0].set_title('Regression Model Performance')
            axes[0].set_ylabel('R² Score')
            axes[0].set_ylim(0, 1)
            
            # Add value labels
            for bar, value in zip(bars1, metrics_values):
                axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', fontweight='bold')
        
        # Classification metrics
        if 'classification' in model_metrics:
            clf_metrics = model_metrics['classification']
            metrics_names = ['Train Acc', 'Test Acc', 'Train F1', 'Test F1', 'CV F1']
            metrics_values = [clf_metrics['train_accuracy'], clf_metrics['test_accuracy'],
                            clf_metrics['train_f1'], clf_metrics['test_f1'], clf_metrics['cv_f1']]
            
            bars2 = axes[1].bar(metrics_names, metrics_values, color=['lightgreen', 'green', 'lightcoral', 'red', 'orange'], alpha=0.7)
            axes[1].set_title('Classification Model Performance')
            axes[1].set_ylabel('Score')
            axes[1].set_ylim(0, 1)
            
            # Add value labels
            for bar, value in zip(bars2, metrics_values):
                axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', fontweight='bold')
        
        plt.tight_layout()
        if save_plots:
            plt.savefig(f'{plot_dir}/model_performance.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_business_impact_plots(self, save_plots=True, plot_dir='../assets'):
        """
        Create business impact visualization showing HeatScape's effectiveness.
        
        Args:
            save_plots (bool): Whether to save plots
            plot_dir (str): Directory to save plots
        """
        if save_plots:
            import os
            os.makedirs(plot_dir, exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('HeatScape Business Impact Analysis', fontsize=18, fontweight='bold')
        
        # 1. Regional Impact Analysis
        regional_impact = self.data.groupby('region').agg({
            'injury_incidents_monthly': 'mean',
            'heat_stress_incidents_monthly': 'mean',
            'cap_usage': 'mean',
            'injury_reduction_pct': lambda x: x[x > 0].mean()
        }).round(2)
        
        # Sort by cap usage rate
        regional_impact = regional_impact.sort_values('cap_usage', ascending=False)
        
        x = np.arange(len(regional_impact.index))
        width = 0.35
        
        bars1 = axes[0, 0].bar(x - width/2, regional_impact['injury_incidents_monthly'], width, 
                              label='Avg Injuries', color='red', alpha=0.7)
        bars2 = axes[0, 0].bar(x + width/2, regional_impact['heat_stress_incidents_monthly'], width,
                              label='Avg Heat Stress', color='orange', alpha=0.7)
        
        axes[0, 0].set_title('Average Incidents by Region')
        axes[0, 0].set_xlabel('Region')
        axes[0, 0].set_ylabel('Monthly Incidents')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(regional_impact.index, rotation=45)
        axes[0, 0].legend()
        
        # 2. Temperature Impact Analysis
        temp_bins = pd.cut(self.data['site_temperature'], bins=4, labels=['Cool', 'Warm', 'Hot', 'Extreme'])
        temp_analysis = self.data.groupby([temp_bins, 'cap_usage']).agg({
            'injury_incidents_monthly': 'mean',
            'heat_stress_incidents_monthly': 'mean'
        }).unstack()
        
        temp_analysis.plot(kind='bar', ax=axes[0, 1], color=['red', 'green', 'orange', 'blue'], alpha=0.7)
        axes[0, 1].set_title('Incident Rates by Temperature and Cap Usage')
        axes[0, 1].set_xlabel('Temperature Category')
        axes[0, 1].set_ylabel('Average Monthly Incidents')
        axes[0, 1].tick_params(axis='x', rotation=0)
        axes[0, 1].legend(title='Cap Usage | Incident Type', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 3. ROI Analysis (Projected)
        # Calculate potential savings
        avg_injury_cost = 15000  # Average cost per injury in INR (estimated)
        avg_heat_stress_cost = 5000  # Average cost per heat stress incident
        cap_cost = 500  # Cost per cap
        
        cap_users = self.data[self.data['cap_usage'] == True]
        non_cap_users = self.data[self.data['cap_usage'] == False]
        
        monthly_savings_injury = (non_cap_users['injury_incidents_monthly'].mean() - 
                                cap_users['injury_incidents_monthly'].mean()) * avg_injury_cost
        monthly_savings_heat = (non_cap_users['heat_stress_incidents_monthly'].mean() - 
                              cap_users['heat_stress_incidents_monthly'].mean()) * avg_heat_stress_cost
        
        total_monthly_savings = monthly_savings_injury + monthly_savings_heat
        annual_savings = total_monthly_savings * 12
        roi_months = cap_cost / total_monthly_savings
        
        savings_data = ['Initial Investment', 'Monthly Savings', 'Annual Savings', 'Break-even (months)']
        savings_values = [cap_cost, total_monthly_savings, annual_savings, roi_months]
        colors = ['red', 'green', 'blue', 'orange']
        
        bars = axes[1, 0].bar(savings_data, savings_values, color=colors, alpha=0.7)
        axes[1, 0].set_title('Economic Impact per Worker (INR)')
        axes[1, 0].set_ylabel('Amount (INR)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, value in zip(bars, savings_values):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                           f'₹{value:,.0f}' if value > 100 else f'{value:.1f} mo',
                           ha='center', fontweight='bold')
        
        # 4. Effectiveness by Work Conditions
        conditions = ['Low Risk', 'Medium Risk', 'High Risk']
        
        # Create risk categories based on composite score
        self.data['risk_category'] = pd.cut(self.data['composite_risk_score'], 
                                          bins=3, labels=conditions)
        
        effectiveness = self.data[self.data['cap_usage'] == True].groupby('risk_category').agg({
            'injury_reduction_pct': 'mean',
            'injury_incidents_monthly': 'mean'
        })
        
        x_pos = np.arange(len(conditions))
        bars = axes[1, 1].bar(x_pos, effectiveness['injury_reduction_pct'], 
                             color=['green', 'yellow', 'red'], alpha=0.7)
        axes[1, 1].set_title('Cap Effectiveness by Risk Level')
        axes[1, 1].set_xlabel('Risk Category')
        axes[1, 1].set_ylabel('Average Injury Reduction (%)')
        axes[1, 1].set_xticks(x_pos)
        axes[1, 1].set_xticklabels(conditions)
        
        # Add value labels
        for bar, value in zip(bars, effectiveness['injury_reduction_pct']):
            axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                           f'{value:.1f}%', ha='center', fontweight='bold')
        
        plt.tight_layout()
        if save_plots:
            plt.savefig(f'{plot_dir}/business_impact_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print summary statistics
        print("\n" + "="*60)
        print("HEATSCAPE IMPACT SUMMARY")
        print("="*60)
        print(f"Total Workers Analyzed: {len(self.data):,}")
        print(f"Cap Usage Rate: {self.data['cap_usage'].mean():.1%}")
        print(f"Average Injury Reduction (Cap Users): {cap_users['injury_reduction_pct'].mean():.1f}%")
        print(f"Monthly Savings per Worker: ₹{total_monthly_savings:,.0f}")
        print(f"Break-even Period: {roi_months:.1f} months")
        print(f"Projected Annual Savings: ₹{annual_savings:,.0f}")
        print("="*60)

def main():
    """Create all visualizations for the HeatScape project."""
    print("Creating HeatScape Impact Predictor Visualizations...")
    
    # Initialize visualizer
    visualizer = HeatScapeVisualizer()
    
    # Create EDA plots
    print("1. Generating Exploratory Data Analysis plots...")
    visualizer.create_eda_plots()
    
    # Create business impact plots
    print("2. Generating Business Impact Analysis plots...")
    visualizer.create_business_impact_plots()
    
    # Load model metrics if available
    import os
    import json
    
    if os.path.exists('../models/model_metrics.json'):
        with open('../models/model_metrics.json', 'r') as f:
            model_metrics = json.load(f)
        
        print("3. Generating Model Performance plots...")
        visualizer.plot_model_performance(model_metrics)
    else:
        print("3. Model metrics not found. Train models first to generate performance plots.")
    
    print("\nAll visualizations created successfully!")

if __name__ == "__main__":
    main()