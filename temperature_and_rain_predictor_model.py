
"""
================================================================================
COMPLETE WEATHER PREDICTION SYSTEM
================================================================================
Predicts both Apparent Temperature and Precipitation Type with ZERO data leakage.

Features:
- ✅ NO temperature-derived features for temperature prediction
- ✅ Rolling statistics use ONLY past data (shift(1))
- ✅ Chronological train/test split
- ✅ TimeSeries Cross-Validation
- ✅ Multiple model comparison
- ✅ Interactive user input for predictions
- ✅ Dual prediction capability (Temperature + Precipitation)
- ✅ Comprehensive visualizations

Author: Your Name
Date: 2024
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, classification_report, confusion_matrix
from datetime import datetime
import warnings
import os
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
sns.set_context("notebook", font_scale=1.2)

print("✅ All libraries imported successfully!")


# =================================================================================
# COMPLETE WEATHER PREDICTOR CLASS
# =================================================================================

class CompleteWeatherPredictor:
    """
    COMPLETE Weather Prediction System - NO LEAKAGE
    Predicts both Apparent Temperature and Precipitation Type
    """
    
    def __init__(self):
        self.df = None
        self.models = {}
        self.scaler_temp = StandardScaler()
        self.scaler_precip = StandardScaler()
        self.label_encoders = {}
        self.feature_names_temp = None
        self.feature_names_precip = None
        self.model_metrics = {}
        self.y_test = {}
        self.y_pred = {}
        self.feature_importance = {}
        self.train_dates = None
        self.test_dates = None
        self.best_temp_model = None
        self.best_precip_model = None
        
    def load_and_preprocess_data(self, filepath='weatherHistory.csv'):
        """Load and preprocess the weather data"""
        print("📊 Loading and preprocessing weather data...")
        
        if not os.path.exists(filepath):
            print(f"❌ File '{filepath}' not found!")
            return False
            
        self.df = pd.read_csv(filepath)
        
        # Handle date
        self.df['Formatted Date'] = pd.to_datetime(self.df['Formatted Date'], utc=True, errors='coerce')
        self.df['Date'] = self.df['Formatted Date'].dt.date
        
        # Sort by time
        self.df = self.df.sort_values('Formatted Date').reset_index(drop=True)
        
        # Basic datetime features
        self.df['Year'] = self.df['Formatted Date'].dt.year
        self.df['Month'] = self.df['Formatted Date'].dt.month
        self.df['Day'] = self.df['Formatted Date'].dt.day
        self.df['Hour'] = self.df['Formatted Date'].dt.hour
        self.df['DayOfWeek'] = self.df['Formatted Date'].dt.dayofweek
        self.df['IsWeekend'] = self.df['DayOfWeek'].isin([5, 6]).astype(int)
        
        # Cyclical time features
        self.df['Hour_Sin'] = np.sin(2 * np.pi * self.df['Hour'] / 24)
        self.df['Hour_Cos'] = np.cos(2 * np.pi * self.df['Hour'] / 24)
        self.df['DayOfYear'] = self.df['Formatted Date'].dt.dayofyear
        self.df['DayOfYear_Sin'] = np.sin(2 * np.pi * self.df['DayOfYear'] / 365.25)
        self.df['DayOfYear_Cos'] = np.cos(2 * np.pi * self.df['DayOfYear'] / 365.25)
        self.df['Month_Sin'] = np.sin(2 * np.pi * self.df['Month'] / 12)
        self.df['Month_Cos'] = np.cos(2 * np.pi * self.df['Month'] / 12)
        
        # Season
        self.df['Season'] = self.df['Month'].apply(self._get_season_encoded)
        
        # Drop unnecessary columns
        columns_to_drop = ['Formatted Date', 'Daily Summary', 'Loud Cover']
        self.df.drop([col for col in columns_to_drop if col in self.df.columns], axis=1, inplace=True)
        
        # Handle missing values
        if 'Precip Type' in self.df.columns:
            self.df['Precip Type'] = self.df['Precip Type'].fillna(self.df['Precip Type'].mode()[0])
        
        print("\n📊 Creating features (NO TEMPERATURE LEAKAGE):")
        
        window = 24  # 24-hour window
        
        # Rolling features (using ONLY past data with shift(1))
        self.df['Humidity_roll_mean'] = self.df['Humidity'].shift(1).rolling(window=window).mean()
        self.df['Humidity_roll_std'] = self.df['Humidity'].shift(1).rolling(window=window).std()
        self.df['Humidity_trend'] = self.df['Humidity'] - self.df['Humidity_roll_mean']
        
        self.df['Wind_roll_mean'] = self.df['Wind Speed (km/h)'].shift(1).rolling(window=window).mean()
        self.df['Wind_trend'] = self.df['Wind Speed (km/h)'] - self.df['Wind_roll_mean']
        
        self.df['Pressure_roll_mean'] = self.df['Pressure (millibars)'].shift(1).rolling(window=window).mean()
        self.df['Pressure_trend'] = self.df['Pressure (millibars)'] - self.df['Pressure_roll_mean']
        
        self.df['Visibility_roll_mean'] = self.df['Visibility (km)'].shift(1).rolling(window=window).mean()
        self.df['Visibility_trend'] = self.df['Visibility (km)'] - self.df['Visibility_roll_mean']
        
        # Interaction features
        self.df['Humidity_Wind'] = self.df['Humidity'] * self.df['Wind Speed (km/h)']
        self.df['Pressure_Humidity'] = self.df['Pressure (millibars)'] * self.df['Humidity']
        self.df['Wind_Visibility'] = self.df['Wind Speed (km/h)'] * self.df['Visibility (km)']
        self.df['Humidity_Visibility'] = self.df['Humidity'] * self.df['Visibility (km)']
        self.df['Wind_Pressure'] = self.df['Wind Speed (km/h)'] * self.df['Pressure (millibars)']
        
        # Lag features
        self.df['Humidity_lag1'] = self.df['Humidity'].shift(1)
        self.df['Humidity_lag2'] = self.df['Humidity'].shift(2)
        self.df['Wind_lag1'] = self.df['Wind Speed (km/h)'].shift(1)
        self.df['Pressure_lag1'] = self.df['Pressure (millibars)'].shift(1)
        self.df['Visibility_lag1'] = self.df['Visibility (km)'].shift(1)
        
        # Drop rows with NaN
        self.df = self.df.dropna()
        
        print(f"   ✅ Created rolling features (using ONLY past data with shift(1))")
        print(f"   ✅ No temperature-derived features included")
        print(f"   ✅ Final dataset: {len(self.df):,} records")
        
        # One-hot encode categorical features for temperature model
        summary_dummies = pd.get_dummies(self.df['Summary'], prefix='summary')
        self.df = pd.concat([self.df, summary_dummies], axis=1)
        
        # For precipitation model, we need to encode the target
        season_dummies = pd.get_dummies(self.df['Season'], prefix='season')
        self.df = pd.concat([self.df, season_dummies], axis=1)
        
        # Drop original categorical columns (keep Precip Type for now)
        self.df.drop(['Summary', 'Season'], axis=1, inplace=True)
        
        # Encode Precipitation Type
        self.label_encoders['precip'] = LabelEncoder()
        self.df['Precip_Type_Encoded'] = self.label_encoders['precip'].fit_transform(self.df['Precip Type'])
        
        print(f"\n✅ Final features: {len(self.df.columns)}")
        print(f"   Precipitation types: {self.label_encoders['precip'].classes_}")
        
        return True
    
    def _get_season_encoded(self, month):
        """Get season as encoded number"""
        if month in [12, 1, 2]:
            return 0  # Winter
        elif month in [3, 4, 5]:
            return 1  # Spring
        elif month in [6, 7, 8]:
            return 2  # Summer
        else:
            return 3  # Fall
    
    def train_temperature_model(self, target='Apparent Temperature (C)'):
        """Train temperature prediction model WITHOUT LEAKAGE"""
        print("\n" + "="*60)
        print("🌡️ Training Temperature Prediction Model (NO LEAKAGE)")
        print("="*60)
        
        # Exclude temperature features
        exclude_cols = [target, 'Temperature (C)', 'Date', 'Precip Type', 'Precip_Type_Encoded']
        for col in self.df.columns:
            if 'Temp' in col and col not in exclude_cols:
                exclude_cols.append(col)
        
        self.feature_names_temp = [col for col in self.df.columns if col not in exclude_cols]
        
        print(f"\n📌 Target: {target}")
        print(f"📌 Features used: {len(self.feature_names_temp)}")
        print(f"   (Excluded: {exclude_cols})")
        
        X = self.df[self.feature_names_temp].copy()
        y = self.df[target]
        
        # Time-based split
        split_idx = int(len(X) * 0.8)
        self.train_dates = self.df['Date'].iloc[:split_idx]
        self.test_dates = self.df['Date'].iloc[split_idx:]
        
        X_train = X.iloc[:split_idx]
        X_test = X.iloc[split_idx:]
        y_train = y.iloc[:split_idx]
        y_test = y.iloc[split_idx:]
        
        print(f"\n📊 Train/Test split (chronological):")
        print(f"   Training: {len(X_train):,} records ({split_idx/len(X)*100:.1f}%)")
        print(f"   Testing: {len(X_test):,} records ({(len(X)-split_idx)/len(X)*100:.1f}%)")
        
        # Scale features
        X_train_scaled = self.scaler_temp.fit_transform(X_train)
        X_test_scaled = self.scaler_temp.transform(X_test)
        
        # Time Series Cross-Validation
        print("\n🔄 Performing Time Series Cross-Validation...")
        tscv = TimeSeriesSplit(n_splits=3)
        
        models_to_test = {
            'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
            'HistGradientBoosting': HistGradientBoostingRegressor(max_depth=10, random_state=42)
        }
        
        best_model = None
        best_cv_score = -np.inf
        
        for model_name, model in models_to_test.items():
            cv_scores = []
            for train_idx, val_idx in tscv.split(X_train_scaled):
                X_cv_train, X_cv_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
                y_cv_train, y_cv_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                cv_model = model.__class__(**model.get_params())
                cv_model.fit(X_cv_train, y_cv_train)
                y_cv_pred = cv_model.predict(X_cv_val)
                cv_scores.append(r2_score(y_cv_val, y_cv_pred))
            
            mean_cv = np.mean(cv_scores)
            std_cv = np.std(cv_scores)
            print(f"   {model_name}: CV R² = {mean_cv:.4f} (±{std_cv:.4f})")
            
            if mean_cv > best_cv_score:
                best_cv_score = mean_cv
                best_model = model_name
        
        print(f"\n🏆 Best model based on CV: {best_model}")
        self.best_temp_model = best_model
        
        # Train final model
        print("\n🚀 Training final temperature model...")
        
        if best_model == 'RandomForest':
            model = RandomForestRegressor(
                n_estimators=200,
                max_depth=12,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        else:
            model = HistGradientBoostingRegressor(
                max_depth=12,
                min_samples_leaf=5,
                learning_rate=0.1,
                random_state=42
            )
        
        model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test_scaled)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        self.models['temperature'] = model
        self.model_metrics['temperature'] = {
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'CV_Mean': best_cv_score,
            'Best_Model': best_model,
            'Test Size': len(X_test),
            'Train Size': len(X_train)
        }
        self.y_test['temperature'] = y_test
        self.y_pred['temperature'] = y_pred
        
        # Feature importance
        self._calculate_feature_importance('temperature', model, X_test_scaled, y_test)
        
        print(f"\n✅ Temperature Model Performance (CLEAN - NO LEAKAGE):")
        print(f"   MAE: {mae:.2f}°C")
        print(f"   RMSE: {rmse:.2f}°C")
        print(f"   R²: {r2:.4f}")
        print(f"   CV R²: {best_cv_score:.4f}")
        print(f"   Best Model: {best_model}")
        
        return model
    
    def train_precipitation_model(self):
        """Train precipitation type prediction model"""
        print("\n" + "="*60)
        print("☔ Training Precipitation Type Prediction Model")
        print("="*60)
        
        # Features for precipitation prediction (including temperature is fine here)
        features = [
            'Temperature (C)', 'Humidity', 'Wind Speed (km/h)',
            'Wind Bearing (degrees)', 'Visibility (km)', 'Pressure (millibars)',
            'Hour', 'Month', 'Day', 'DayOfWeek', 'IsWeekend',
            'Hour_Sin', 'Hour_Cos', 'DayOfYear_Sin', 'DayOfYear_Cos',
            'Month_Sin', 'Month_Cos',
            'Humidity_roll_mean', 'Humidity_roll_std', 'Humidity_trend',
            'Wind_roll_mean', 'Wind_trend',
            'Pressure_roll_mean', 'Pressure_trend',
            'Visibility_roll_mean', 'Visibility_trend',
            'Humidity_Wind', 'Pressure_Humidity', 'Wind_Visibility',
            'Humidity_Visibility', 'Wind_Pressure',
            'Humidity_lag1', 'Humidity_lag2', 'Wind_lag1',
            'Pressure_lag1', 'Visibility_lag1'
        ]
        
        # Add season dummies
        season_cols = [col for col in self.df.columns if col.startswith('season_')]
        features.extend(season_cols)
        
        # Add summary features (these help with precipitation prediction)
        summary_cols = [col for col in self.df.columns if col.startswith('summary_')]
        features.extend(summary_cols)
        
        self.feature_names_precip = [col for col in features if col in self.df.columns]
        
        print(f"\n📌 Target: Precipitation Type")
        print(f"📌 Features used: {len(self.feature_names_precip)}")
        
        X = self.df[self.feature_names_precip].copy()
        y = self.df['Precip_Type_Encoded']
        
        # Time-based split
        split_idx = int(len(X) * 0.8)
        X_train = X.iloc[:split_idx]
        X_test = X.iloc[split_idx:]
        y_train = y.iloc[:split_idx]
        y_test = y.iloc[split_idx:]
        
        print(f"\n📊 Train/Test split (chronological):")
        print(f"   Training: {len(X_train):,} records ({split_idx/len(X)*100:.1f}%)")
        print(f"   Testing: {len(X_test):,} records ({(len(X)-split_idx)/len(X)*100:.1f}%)")
        
        # Scale features
        X_train_scaled = self.scaler_precip.fit_transform(X_train)
        X_test_scaled = self.scaler_precip.transform(X_test)
        
        # Time Series Cross-Validation
        print("\n🔄 Performing Time Series Cross-Validation...")
        tscv = TimeSeriesSplit(n_splits=3)
        
        models_to_test = {
            'RandomForest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
            'HistGradientBoosting': HistGradientBoostingClassifier(max_depth=10, random_state=42)
        }
        
        best_model = None
        best_cv_score = -np.inf
        
        for model_name, model in models_to_test.items():
            cv_scores = []
            for train_idx, val_idx in tscv.split(X_train_scaled):
                X_cv_train, X_cv_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
                y_cv_train, y_cv_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                cv_model = model.__class__(**model.get_params())
                cv_model.fit(X_cv_train, y_cv_train)
                y_cv_pred = cv_model.predict(X_cv_val)
                cv_scores.append(accuracy_score(y_cv_val, y_cv_pred))
            
            mean_cv = np.mean(cv_scores)
            std_cv = np.std(cv_scores)
            print(f"   {model_name}: CV Accuracy = {mean_cv:.4f} (±{std_cv:.4f})")
            
            if mean_cv > best_cv_score:
                best_cv_score = mean_cv
                best_model = model_name
        
        print(f"\n🏆 Best model based on CV: {best_model}")
        self.best_precip_model = best_model
        
        # Train final model
        print("\n🚀 Training final precipitation model...")
        
        if best_model == 'RandomForest':
            model = RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        else:
            model = HistGradientBoostingClassifier(
                max_depth=12,
                min_samples_leaf=5,
                learning_rate=0.1,
                random_state=42
            )
        
        model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        self.models['precipitation'] = model
        self.model_metrics['precipitation'] = {
            'Accuracy': accuracy,
            'CV_Mean': best_cv_score,
            'Best_Model': best_model,
            'Test Size': len(X_test),
            'Train Size': len(X_train)
        }
        self.y_test['precipitation'] = y_test
        self.y_pred['precipitation'] = y_pred
        
        # Feature importance
        self._calculate_feature_importance('precipitation', model, X_test_scaled, y_test)
        
        print(f"\n✅ Precipitation Model Performance:")
        print(f"   Accuracy: {accuracy:.2%}")
        print(f"   CV Accuracy: {best_cv_score:.4f}")
        print(f"   Best Model: {best_model}")
        
        # Classification report
        print("\n📊 Classification Report:")
        target_names = self.label_encoders['precip'].classes_
        print(classification_report(y_test, y_pred, target_names=target_names))
        
        return model
    
    def _calculate_feature_importance(self, model_name, model, X_test, y_test):
        """Calculate feature importance for any model type"""
        print(f"\n📊 Calculating Feature Importance for {model_name}...")
        
        try:
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                print("   Using model.feature_importances_")
            else:
                print("   Using permutation_importance (this may take a moment)...")
                result = permutation_importance(
                    model, X_test, y_test,
                    n_repeats=10, random_state=42, n_jobs=-1
                )
                importances = result.importances_mean
            
            feature_names = self.feature_names_temp if model_name == 'temperature' else self.feature_names_precip
            self.feature_importance[model_name] = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importances
            }).sort_values('Importance', ascending=False)
            
            print(f"\n📊 Top 10 Features for {model_name}:")
            for i, row in self.feature_importance[model_name].head(10).iterrows():
                print(f"   {row['Feature']}: {row['Importance']:.4f}")
                
        except Exception as e:
            print(f"   ⚠️ Feature importance calculation failed: {e}")
    
    def visualize_all_performance(self):
        """Create comprehensive visualizations for both models"""
        print("\n" + "="*60)
        print("📈 Creating Comprehensive Performance Visualizations")
        print("="*60)
        
        fig = plt.figure(figsize=(20, 14))
        
        # Temperature Model Visualizations
        # 1. Actual vs Predicted
        ax1 = plt.subplot(2, 3, 1)
        ax1.scatter(self.y_test['temperature'], self.y_pred['temperature'], alpha=0.3, s=1)
        ax1.plot([self.y_test['temperature'].min(), self.y_test['temperature'].max()], 
                [self.y_test['temperature'].min(), self.y_test['temperature'].max()], 
                'r--', linewidth=2)
        ax1.set_xlabel('Actual (°C)')
        ax1.set_ylabel('Predicted (°C)')
        ax1.set_title(f'Temperature: Actual vs Predicted\nR² = {self.model_metrics["temperature"]["R2"]:.4f}')
        
        # 2. Residual Plot
        ax2 = plt.subplot(2, 3, 2)
        residuals = self.y_test['temperature'] - self.y_pred['temperature']
        ax2.scatter(self.y_pred['temperature'], residuals, alpha=0.3, s=1)
        ax2.axhline(y=0, color='r', linestyle='--', linewidth=2)
        ax2.set_xlabel('Predicted (°C)')
        ax2.set_ylabel('Residuals (°C)')
        ax2.set_title(f'Temperature: Residual Plot\nMAE = {self.model_metrics["temperature"]["MAE"]:.2f}°C')
        
        # 3. Temperature Feature Importance
        ax3 = plt.subplot(2, 3, 3)
        top_features = self.feature_importance['temperature'].head(10)
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_features)))[::-1]
        ax3.barh(top_features['Feature'], top_features['Importance'], color=colors)
        ax3.set_xlabel('Feature Importance')
        ax3.set_title('Temperature Model: Top 10 Features')
        
        # Precipitation Model Visualizations
        # 4. Confusion Matrix
        ax4 = plt.subplot(2, 3, 4)
        target_names = self.label_encoders['precip'].classes_
        cm = confusion_matrix(self.y_test['precipitation'], self.y_pred['precipitation'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=target_names, yticklabels=target_names, ax=ax4)
        ax4.set_title(f'Precipitation: Confusion Matrix\nAccuracy = {self.model_metrics["precipitation"]["Accuracy"]:.2%}')
        ax4.set_xlabel('Predicted')
        ax4.set_ylabel('Actual')
        
        # 5. Precipitation Feature Importance
        ax5 = plt.subplot(2, 3, 5)
        top_features = self.feature_importance['precipitation'].head(10)
        colors = plt.cm.plasma(np.linspace(0.3, 0.9, len(top_features)))[::-1]
        ax5.barh(top_features['Feature'], top_features['Importance'], color=colors)
        ax5.set_xlabel('Feature Importance')
        ax5.set_title('Precipitation Model: Top 10 Features')
        
        # 6. Summary Metrics
        ax6 = plt.subplot(2, 3, 6)
        ax6.axis('off')
        summary_text = f"""
        📊 MODEL PERFORMANCE SUMMARY
        
        TEMPERATURE MODEL:
        • MAE:  {self.model_metrics["temperature"]["MAE"]:.2f}°C
        • RMSE: {self.model_metrics["temperature"]["RMSE"]:.2f}°C
        • R²:   {self.model_metrics["temperature"]["R2"]:.4f}
        • CV R²: {self.model_metrics["temperature"]["CV_Mean"]:.4f}
        • Best: {self.model_metrics["temperature"]["Best_Model"]}
        
        PRECIPITATION MODEL:
        • Accuracy: {self.model_metrics["precipitation"]["Accuracy"]:.2%}
        • CV Acc:   {self.model_metrics["precipitation"]["CV_Mean"]:.4f}
        • Best:     {self.model_metrics["precipitation"]["Best_Model"]}
        
        Precipitation Types:
        {', '.join(target_names)}
        
        Key Principle:
        ✅ NO leakage in temperature model
        ✅ Chronological split
        ✅ TimeSeries CV
        """
        ax6.text(0.1, 0.5, summary_text, transform=ax6.transAxes,
                fontsize=10, verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
        plt.suptitle('Complete Weather Prediction System Performance', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('complete_weather_performance.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✅ Performance visualization saved as 'complete_weather_performance.png'")
    
    def predict_complete_weather(self, user_input):
        """Make both temperature and precipitation predictions"""
        print("\n" + "="*60)
        print("🌤️ COMPLETE WEATHER PREDICTION")
        print("="*60)
        
        try:
            # User inputs
            temp = float(user_input.get('temperature', 15))
            humidity = float(user_input.get('humidity', 0.7))
            wind_speed = float(user_input.get('wind_speed', 10))
            wind_bearing = float(user_input.get('wind_bearing', 180))
            visibility = float(user_input.get('visibility', 15))
            pressure = float(user_input.get('pressure', 1015))
            hour = int(user_input.get('hour', datetime.now().hour))
            month = int(user_input.get('month', datetime.now().month))
            day = int(user_input.get('day', datetime.now().day))
            day_of_week = int(user_input.get('day_of_week', datetime.now().weekday()))
            
            # Calculate derived features
            season = self._get_season_encoded(month)
            is_weekend = 1 if day_of_week in [5, 6] else 0
            year = datetime.now().year
            day_of_year = datetime(year, month, day).timetuple().tm_yday
            
            # Create feature vector for temperature
            temp_data = self._create_temp_features(
                temp, humidity, wind_speed, wind_bearing,
                visibility, pressure, hour, month, day,
                day_of_week, day_of_year, season, is_weekend, year
            )
            
            # Create feature vector for precipitation
            precip_data = self._create_precip_features(
                temp, humidity, wind_speed, wind_bearing,
                visibility, pressure, hour, month, day,
                day_of_week, day_of_year, season, is_weekend, year
            )
            
            # Scale and predict
            temp_scaled = self.scaler_temp.transform(pd.DataFrame([temp_data])[self.feature_names_temp])
            temp_pred = self.models['temperature'].predict(temp_scaled)[0]
            
            precip_scaled = self.scaler_precip.transform(pd.DataFrame([precip_data])[self.feature_names_precip])
            precip_pred_encoded = self.models['precipitation'].predict(precip_scaled)[0]
            precip_type = self.label_encoders['precip'].inverse_transform([precip_pred_encoded])[0]
            
            # Display results
            self._display_weather_report(temp, humidity, wind_speed, wind_bearing,
                                       visibility, pressure, temp_pred, precip_type,
                                       hour, month, day, year)
            
            return {
                'apparent_temperature': temp_pred,
                'precipitation_type': precip_type
            }
            
        except Exception as e:
            print(f"❌ Error: {e}")
            return None
    
    def _create_temp_features(self, temp, humidity, wind_speed, wind_bearing,
                             visibility, pressure, hour, month, day,
                             day_of_week, day_of_year, season, is_weekend, year):
        """Create temperature feature vector"""
        data = {
            'Year': year,
            'Month': month,
            'Day': day,
            'Hour': hour,
            'DayOfWeek': day_of_week,
            'IsWeekend': is_weekend,
            'DayOfYear': day_of_year,
            'Hour_Sin': np.sin(2 * np.pi * hour / 24),
            'Hour_Cos': np.cos(2 * np.pi * hour / 24),
            'DayOfYear_Sin': np.sin(2 * np.pi * day_of_year / 365.25),
            'DayOfYear_Cos': np.cos(2 * np.pi * day_of_year / 365.25),
            'Month_Sin': np.sin(2 * np.pi * month / 12),
            'Month_Cos': np.cos(2 * np.pi * month / 12),
            'Humidity': humidity,
            'Wind Speed (km/h)': wind_speed,
            'Wind Bearing (degrees)': wind_bearing,
            'Visibility (km)': visibility,
            'Pressure (millibars)': pressure,
            'Humidity_Wind': humidity * wind_speed,
            'Pressure_Humidity': pressure * humidity,
            'Wind_Visibility': wind_speed * visibility,
            'Humidity_Visibility': humidity * visibility,
            'Wind_Pressure': wind_speed * pressure,
            'Humidity_lag1': humidity,
            'Humidity_lag2': humidity,
            'Wind_lag1': wind_speed,
            'Pressure_lag1': pressure,
            'Visibility_lag1': visibility,
            'Humidity_roll_mean': humidity,
            'Humidity_roll_std': 0.1,
            'Wind_roll_mean': wind_speed,
            'Pressure_roll_mean': pressure,
            'Visibility_roll_mean': visibility,
            'Humidity_trend': 0,
            'Wind_trend': 0,
            'Pressure_trend': 0,
            'Visibility_trend': 0
        }
        
        # Add categorical encoded features
        for col in self.feature_names_temp:
            if col.startswith('summary_'):
                data[col] = 0
            elif col.startswith('season_'):
                data[col] = 0
        
        # Set season
        data[f'season_{season}'] = 1
        
        # Estimate summary
        if humidity > 0.85:
            data['summary_Overcast'] = 1
        elif humidity < 0.5 and visibility > 15:
            data['summary_Clear'] = 1
        else:
            data['summary_Partly Cloudy'] = 1
        
        return data
    
    def _create_precip_features(self, temp, humidity, wind_speed, wind_bearing,
                               visibility, pressure, hour, month, day,
                               day_of_week, day_of_year, season, is_weekend, year):
        """Create precipitation feature vector"""
        data = {
            'Temperature (C)': temp,
            'Humidity': humidity,
            'Wind Speed (km/h)': wind_speed,
            'Wind Bearing (degrees)': wind_bearing,
            'Visibility (km)': visibility,
            'Pressure (millibars)': pressure,
            'Hour': hour,
            'Month': month,
            'Day': day,
            'DayOfWeek': day_of_week,
            'IsWeekend': is_weekend,
            'Hour_Sin': np.sin(2 * np.pi * hour / 24),
            'Hour_Cos': np.cos(2 * np.pi * hour / 24),
            'DayOfYear_Sin': np.sin(2 * np.pi * day_of_year / 365.25),
            'DayOfYear_Cos': np.cos(2 * np.pi * day_of_year / 365.25),
            'Month_Sin': np.sin(2 * np.pi * month / 12),
            'Month_Cos': np.cos(2 * np.pi * month / 12),
            'Humidity_roll_mean': humidity,
            'Humidity_roll_std': 0.1,
            'Humidity_trend': 0,
            'Wind_roll_mean': wind_speed,
            'Wind_trend': 0,
            'Pressure_roll_mean': pressure,
            'Pressure_trend': 0,
            'Visibility_roll_mean': visibility,
            'Visibility_trend': 0,
            'Humidity_Wind': humidity * wind_speed,
            'Pressure_Humidity': pressure * humidity,
            'Wind_Visibility': wind_speed * visibility,
            'Humidity_Visibility': humidity * visibility,
            'Wind_Pressure': wind_speed * pressure,
            'Humidity_lag1': humidity,
            'Humidity_lag2': humidity,
            'Wind_lag1': wind_speed,
            'Pressure_lag1': pressure,
            'Visibility_lag1': visibility
        }
        
        # Add categorical features
        for col in self.feature_names_precip:
            if col.startswith('summary_'):
                data[col] = 0
            elif col.startswith('season_'):
                data[col] = 0
        
        # Set season
        data[f'season_{season}'] = 1
        
        # Estimate summary
        if humidity > 0.85:
            data['summary_Overcast'] = 1
        elif humidity < 0.5 and visibility > 15:
            data['summary_Clear'] = 1
        else:
            data['summary_Partly Cloudy'] = 1
        
        return data
    
    def _display_weather_report(self, temp, humidity, wind_speed, wind_bearing,
                               visibility, pressure, temp_pred, precip_type,
                               hour, month, day, year):
        """Display complete weather report"""
        print("\n📍 INPUT CONDITIONS:")
        print(f"   🌡️  Temperature: {temp:.1f}°C (Reference only)")
        print(f"   💧 Humidity: {humidity:.1%}")
        print(f"   💨 Wind Speed: {wind_speed:.1f} km/h")
        print(f"   🧭 Wind Direction: {wind_bearing:.0f}°")
        print(f"   👁️  Visibility: {visibility:.1f} km")
        print(f"   📊 Pressure: {pressure:.1f} mb")
        print(f"   🕐 Time: {hour:02d}:00")
        print(f"   📅 Date: {month}/{day}/{year}")
        
        print("\n🌤️ PREDICTED WEATHER:")
        print(f"   🌡️  Apparent Temperature: {temp_pred:.1f}°C")
        print(f"   ☔ Precipitation Type: {precip_type}")
        
        # Weather advice
        print("\n📋 WEATHER ADVICE:")
        self._give_weather_advice(temp_pred, precip_type, humidity, wind_speed)
    
    def _give_weather_advice(self, temp, precip_type, humidity, wind_speed):
        """Give practical weather advice"""
        # Temperature advice
        if temp < 0:
            print("   ❄️ Below freezing - dress warmly, watch for ice!")
        elif temp < 10:
            print("   🥶 Cold - wear a jacket")
        elif temp < 20:
            print("   🌤️ Cool - comfortable")
        elif temp < 30:
            print("   ☀️ Warm - pleasant")
        else:
            print("   🔥 Hot - stay hydrated, seek shade")
        
        # Precipitation advice
        if precip_type == 'rain':
            print("   ☔ Rain expected - bring umbrella!")
        elif precip_type == 'snow':
            print("   ❄️ Snow expected - be careful on roads!")
        elif precip_type == 'fog':
            print("   🌫️ Foggy - drive with caution!")
        else:
            print("   ☀️ Clear skies - enjoy the weather!")
        
        # Humidity advice
        if humidity > 0.8:
            print("   💧 High humidity - feels muggy")
        elif humidity < 0.3:
            print("   🏜️ Low humidity - dry air, stay hydrated")
        
        # Wind advice
        if wind_speed > 30:
            print("   💨 Strong winds - be cautious")
        elif wind_speed > 20:
            print("   🌬️ Windy - secure loose items")


# =================================================================================
# MAIN EXECUTION
# =================================================================================

def main():
    """Main function to run the complete weather prediction system"""
    
    print("="*60)
    print("🌤️ COMPLETE WEATHER PREDICTION SYSTEM")
    print("="*60)
    print("\nThis system provides TWO predictions:")
    print("1. 🌡️ Apparent Temperature (NO temperature leakage)")
    print("2. ☔ Precipitation Type")
    print("\nFeatures:")
    print("✅ NO temperature-derived features for temperature model")
    print("✅ Rolling features use shift(1) to prevent leakage")
    print("✅ Chronological train/test split")
    print("✅ TimeSeries Cross-Validation")
    print("✅ Multiple model comparison\n")
    
    # Initialize predictor
    predictor = CompleteWeatherPredictor()
    
    # Load data
    if not predictor.load_and_preprocess_data():
        print("\n❌ Could not load data. Please check the file path.")
        return
    
    # Train both models
    predictor.train_temperature_model()
    predictor.train_precipitation_model()
    
    # Visualize performance
    predictor.visualize_all_performance()
    
    # Interactive user input
    print("\n" + "="*60)
    print("📝 Enter Current Weather Conditions")
    print("="*60)
    print("(Press Enter to use default values)\n")
    
    try:
        now = datetime.now()
        
        temp_input = input("🌡️  Temperature (°C) [default: 15]: ")
        temp = float(temp_input) if temp_input.strip() else 15
        
        humidity_input = input("💧 Humidity (0-1) [default: 0.7]: ")
        humidity = float(humidity_input) if humidity_input.strip() else 0.7
        
        wind_input = input("💨 Wind Speed (km/h) [default: 10]: ")
        wind_speed = float(wind_input) if wind_input.strip() else 10
        
        bearing_input = input("🧭 Wind Direction (0-360°) [default: 180]: ")
        wind_bearing = float(bearing_input) if bearing_input.strip() else 180
        
        vis_input = input("👁️  Visibility (km) [default: 15]: ")
        visibility = float(vis_input) if vis_input.strip() else 15
        
        pressure_input = input("📊 Atmospheric Pressure (mb) [default: 1015]: ")
        pressure = float(pressure_input) if pressure_input.strip() else 1015
        
        hour_input = input(f"🕐 Hour (0-23) [default: {now.hour}]: ")
        hour = int(hour_input) if hour_input.strip() else now.hour
        
        month_input = input(f"📅 Month (1-12) [default: {now.month}]: ")
        month = int(month_input) if month_input.strip() else now.month
        
        day_input = input(f"📅 Day (1-31) [default: {now.day}]: ")
        day = int(day_input) if day_input.strip() else now.day
        
        user_input = {
            'temperature': temp,
            'humidity': humidity,
            'wind_speed': wind_speed,
            'wind_bearing': wind_bearing,
            'visibility': visibility,
            'pressure': pressure,
            'hour': hour,
            'month': month,
            'day': day,
            'day_of_week': datetime(2024, month, day).weekday()
        }
        
        results = predictor.predict_complete_weather(user_input)
        
        if results:
            print("\n✅ Prediction Complete!")
            print(f"   🌡️  Apparent Temperature: {results['apparent_temperature']:.1f}°C")
            print(f"   ☔ Precipitation Type: {results['precipitation_type']}")
            
    except ValueError as e:
        print(f"\n❌ Error: Please enter valid numbers. {e}")
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")


# =================================================================================
# QUICK TEST
# =================================================================================

def quick_test():
    """Run a quick test with predefined inputs"""
    print("\n" + "="*60)
    print("🧪 QUICK TEST - Complete Prediction")
    print("="*60)
    
    # Create a test scenario
    test_input = {
        'temperature': 24,
        'humidity': 0.7,
        'wind_speed': 10,
        'wind_bearing': 180,
        'visibility': 15,
        'pressure': 1015,
        'hour': 14,
        'month': 7,
        'day': 15,
        'day_of_week': 3
    }
    
    print("\nTesting with input:")
    for key, value in test_input.items():
        print(f"   {key}: {value}")
    
    # Quick test without interactive input
    predictor = CompleteWeatherPredictor()
    predictor.load_and_preprocess_data()
    predictor.train_temperature_model()
    predictor.train_precipitation_model()
    results = predictor.predict_complete_weather(test_input)
    
    if results:
        print(f"\n✅ Test complete!")
        print(f"   Apparent Temperature: {results['apparent_temperature']:.1f}°C")
        print(f"   Precipitation Type: {results['precipitation_type']}")


# =================================================================================
# RUN
# =================================================================================

if __name__ == "__main__":
    # Uncomment the one you want to run:
    
    # 1. Run the full interactive system
    main()
    
    # 2. Or run the quick test
    quick_test()
