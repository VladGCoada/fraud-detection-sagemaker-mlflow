import pandas as pd
import numpy as np
import json
import mlflow
import logging
from datetime import datetime
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from scipy import stats
import os

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class ModelMonitor:
    """Monitor model performance and data drift"""
    
    def __init__(self, baseline_data_path="data/processed/train.csv"):
        self.baseline_data = pd.read_csv(baseline_data_path)
        self.baseline_stats = self._compute_stats(self.baseline_data)
        logger.info("Model monitor initialized with baseline data")
    
    def _compute_stats(self, df):
        """Compute statistical properties of features"""
        X = df.drop("Class", axis=1, errors='ignore')
        stats_dict = {}
        for col in X.columns:
            stats_dict[col] = {
                'mean': X[col].mean(),
                'std': X[col].std(),
                'min': X[col].min(),
                'max': X[col].max(),
                'q25': X[col].quantile(0.25),
                'q50': X[col].quantile(0.50),
                'q75': X[col].quantile(0.75)
            }
        return stats_dict
    
    def detect_data_drift(self, new_data, threshold=0.05):
        """
        Detect data drift using Kolmogorov-Smirnov test
        Returns dict with drift status for each feature
        """
        X_baseline = self.baseline_data.drop("Class", axis=1, errors='ignore')
        X_new = new_data.drop("Class", axis=1, errors='ignore')
        
        drift_results = {}
        drifted_features = []
        
        for col in X_baseline.columns:
            if col in X_new.columns:
                # KS test
                statistic, p_value = stats.ks_2samp(
                    X_baseline[col], 
                    X_new[col]
                )
                
                drift_detected = p_value < threshold
                drift_results[col] = {
                    'p_value': float(p_value),
                    'drift_detected': bool(drift_detected),
                    'ks_statistic': float(statistic)
                }
                
                if drift_detected:
                    drifted_features.append(col)
        
        drift_summary = {
            'total_features': len(drift_results),
            'drifted_features_count': len(drifted_features),
            'drift_percentage': len(drifted_features) / len(drift_results) * 100,
            'drifted_features': drifted_features,
            'details': drift_results
        }
        
        return drift_summary
    
    def compute_performance_metrics(self, y_true, y_pred, y_proba):
        """Compute comprehensive performance metrics"""
        return {
            'auc': roc_auc_score(y_true, y_proba),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1': f1_score(y_true, y_pred),
            'fraud_rate': y_true.mean(),
            'predicted_fraud_rate': y_pred.mean()
        }
    
    def monitor_predictions(self, predictions_df, output_path="artifacts/monitoring"):
        """
        Monitor a batch of predictions
        predictions_df should have columns: features + 'true_label' (if available)
        """
        os.makedirs(output_path, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        report = {
            'timestamp': timestamp,
            'num_predictions': len(predictions_df),
        }
        
        # Data drift detection
        logger.info("Checking for data drift...")
        drift_report = self.detect_data_drift(predictions_df)
        report['drift_analysis'] = drift_report
        
        if drift_report['drift_percentage'] > 20:
            logger.warning(f"⚠️ Significant drift detected: {drift_report['drift_percentage']:.1f}% of features")
            logger.warning(f"Drifted features: {drift_report['drifted_features']}")
        else:
            logger.info(f"✔ Drift check passed: {drift_report['drift_percentage']:.1f}% drift")
        
        # Performance metrics (if true labels available)
        if 'Class' in predictions_df.columns and 'predicted_class' in predictions_df.columns:
            logger.info("Computing performance metrics...")
            metrics = self.compute_performance_metrics(
                predictions_df['Class'],
                predictions_df['predicted_class'],
                predictions_df.get('predicted_proba', predictions_df['predicted_class'])
            )
            report['performance_metrics'] = metrics
            logger.info(f"AUC: {metrics['auc']:.4f}, Precision: {metrics['precision']:.4f}, Recall: {metrics['recall']:.4f}")
        
        # Distribution comparison
        new_stats = self._compute_stats(predictions_df)
        report['feature_statistics'] = new_stats
        
        # Save report
        report_file = os.path.join(output_path, f"monitoring_report_{timestamp}.json")
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=4)
        logger.info(f"Monitoring report saved to {report_file}")
        
        # Log to MLflow
        try:
            mlflow.set_experiment("fraud_detection_monitoring")
            with mlflow.start_run(run_name=f"monitoring_{timestamp}"):
                mlflow.log_metric("drift_percentage", drift_report['drift_percentage'])
                mlflow.log_metric("num_predictions", len(predictions_df))
                
                if 'performance_metrics' in report:
                    for metric, value in report['performance_metrics'].items():
                        mlflow.log_metric(metric, value)
                
                mlflow.log_artifact(report_file)
            logger.info("Metrics logged to MLflow")
        except Exception as e:
            logger.warning(f"Could not log to MLflow: {e}")
        
        return report

def main():
    """Example usage"""
    logger.info("Starting model monitoring...")
    
    # Initialize monitor
    monitor = ModelMonitor()
    
    # Load recent predictions (replace with your actual prediction data)
    predictions_df = pd.read_csv("artifacts/predictions.csv")
    
    # Run monitoring
    report = monitor.monitor_predictions(predictions_df)
    
    # Check for alerts
    if report['drift_analysis']['drift_percentage'] > 20:
        logger.error("🚨 ALERT: Model retraining recommended due to data drift")
    
    if 'performance_metrics' in report:
        if report['performance_metrics']['auc'] < 0.85:
            logger.error("🚨 ALERT: Model performance degradation detected")
    
    logger.info("Monitoring complete ✔")

if __name__ == "__main__":
    main()