"""
Train Model with Kaggle Dataset
Uses real posture data from Kaggle instead of synthetic data
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
from pathlib import Path

class KaggleModelTrainer:
    def __init__(self):
        """Initialize the trainer"""
        self.data_dir = Path("kaggle_data")
        self.model_dir = Path("models")
        self.model_dir.mkdir(exist_ok=True)
        
        # Initialize components
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.model = None
        
        self.feature_names = [
            'head_forward_ratio', 'shoulder_angle', 'head_tilt', 'torso_angle',
            'head_height_ratio', 'shoulder_width_ratio', 'torso_length_ratio', 'head_shoulder_ratio'
        ]
    
    def load_kaggle_data(self, data_file="kaggle_posture_data.csv"):
        """Load processed Kaggle data"""
        data_path = self.data_dir / data_file
        
        if not data_path.exists():
            print(f"❌ Data file not found: {data_path}")
            print("📥 Please download and process Kaggle data first:")
            print("   1. Run: python kaggle_data_loader.py")
            print("   2. Follow the download instructions")
            return None, None
        
        print(f"📊 Loading data from: {data_path}")
        df = pd.read_csv(data_path)
        
        # Separate features and labels
        features = df[self.feature_names].values
        labels = df['label'].values
        
        print(f"✅ Loaded {len(features)} samples with {len(self.feature_names)} features")
        print(f"📈 Class distribution:")
        print(df['label'].value_counts())
        
        return features, labels
    
    def train_model(self, features, labels, test_size=0.2, random_state=42):
        """Train the posture classification model"""
        print("\n🔧 Training Model...")
        print("=" * 40)
        
        # Encode labels
        labels_encoded = self.label_encoder.fit_transform(labels)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels_encoded, test_size=test_size, 
            random_state=random_state, stratify=labels_encoded
        )
        
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Initialize and train model
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1
        )
        
        # Train
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n📊 Model Performance:")
        print(f"Accuracy: {accuracy:.4f}")
        
        # Classification report
        class_names = self.label_encoder.classes_
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=class_names))
        
        # Confusion matrix
        print(f"\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        
        return {
            'accuracy': accuracy,
            'test_predictions': y_pred,
            'test_labels': y_test,
            'class_names': class_names
        }
    
    def get_feature_importance(self):
        """Get feature importance scores"""
        if self.model is None:
            return None
        
        importance = self.model.feature_importances_
        feature_importance = dict(zip(self.feature_names, importance))
        
        # Sort by importance
        sorted_importance = sorted(feature_importance.items(), 
                                 key=lambda x: x[1], reverse=True)
        
        return sorted_importance
    
    def save_model(self, filepath="models/kaggle_slouch_classifier.pkl"):
        """Save the trained model"""
        if self.model is None:
            print("❌ No model to save")
            return
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_names': self.feature_names,
            'is_trained': True
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"✅ Model saved to: {filepath}")
    
    def create_visualizations(self, features, labels, results):
        """Create training visualizations"""
        print("\n🎨 Creating Visualizations...")
        
        plots_dir = Path("data/plots")
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
        # 1. Feature distributions by class
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        fig.suptitle('Feature Distributions by Posture Class (Kaggle Data)', fontsize=16, fontweight='bold')
        
        df = pd.DataFrame(features, columns=self.feature_names)
        df['label'] = labels
        
        for i, (ax, name) in enumerate(zip(axes.flat, self.feature_names)):
            for label in df['label'].unique():
                data = df[df['label'] == label][name]
                ax.hist(data, alpha=0.7, label=label, bins=20)
            ax.set_title(name)
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(plots_dir / 'kaggle_feature_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Feature importance
        feature_importance = self.get_feature_importance()
        if feature_importance:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            features_list, importance_list = zip(*feature_importance)
            
            bars = ax.barh(range(len(features_list)), importance_list)
            ax.set_yticks(range(len(features_list)))
            ax.set_yticklabels(features_list)
            ax.set_xlabel('Feature Importance')
            ax.set_title('Feature Importance Analysis (Kaggle Data)', fontsize=14, fontweight='bold')
            
            # Add value labels
            for i, bar in enumerate(bars):
                width = bar.get_width()
                ax.text(width + 0.001, bar.get_y() + bar.get_height()/2, 
                       f'{width:.3f}', ha='left', va='center')
            
            plt.tight_layout()
            plt.savefig(plots_dir / 'kaggle_feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 3. Confusion matrix
        fig, ax = plt.subplots(figsize=(8, 6))
        
        cm = confusion_matrix(results['test_labels'], results['test_predictions'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=results['class_names'],
                    yticklabels=results['class_names'])
        ax.set_title('Confusion Matrix (Kaggle Data)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig(plots_dir / 'kaggle_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Visualizations saved to: {plots_dir}")

def main():
    """Main training function"""
    print("🎯 Training Model with Kaggle Data")
    print("=" * 50)
    
    # Initialize trainer
    trainer = KaggleModelTrainer()
    
    # Load data
    features, labels = trainer.load_kaggle_data()
    
    if features is None:
        print("\n📋 To use Kaggle data:")
        print("1. Download dataset: kaggle datasets download -d priyanshusethi/posture-detection-dataset")
        print("2. Process images: python process_kaggle_images.py")
        print("3. Run this script again")
        return
    
    # Train model
    results = trainer.train_model(features, labels)
    
    # Get feature importance
    feature_importance = trainer.get_feature_importance()
    if feature_importance:
        print("\n📊 Feature Importance:")
        for feature, importance in feature_importance:
            print(f"  {feature}: {importance:.4f}")
    
    # Save model
    trainer.save_model()
    
    # Create visualizations
    trainer.create_visualizations(features, labels, results)
    
    print("\n✅ Training Complete!")
    print("📁 Model saved as: models/kaggle_slouch_classifier.pkl")
    print("📊 Visualizations saved in: data/plots/")

if __name__ == "__main__":
    main()
