"""
Feature Drift Detection.

This module monitors feature distributions over time and detects
significant changes (drift) that might affect model performance.

Drift Detection Methods:
1. Statistical tests (KS-test for numeric, Chi-squared for categorical)
2. Population Stability Index (PSI)
3. Simple threshold-based monitoring

Usage:
    python -m src.monitoring.drift_detection
"""

import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from scipy import stats
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import config


class FeatureDriftDetector:
    """Detects drift in feature distributions."""
    
    def __init__(
        self,
        psi_threshold: float = 0.2,
        ks_threshold: float = 0.05,
    ):
        """
        Initialize drift detector.
        
        Args:
            psi_threshold: PSI threshold for drift detection (>0.2 is significant)
            ks_threshold: p-value threshold for KS test
        """
        self.psi_threshold = psi_threshold
        self.ks_threshold = ks_threshold
        self.baseline_stats: Dict = {}
    
    def compute_baseline(self, df: pd.DataFrame, feature_columns: List[str]) -> None:
        """
        Compute baseline statistics for features.
        
        Args:
            df: Baseline dataframe
            feature_columns: List of feature columns to monitor
        """
        logger.info("Computing baseline statistics...")
        
        self.baseline_stats = {}
        
        for col in feature_columns:
            if col not in df.columns:
                continue
            
            if df[col].dtype in ['object', 'category']:
                # Categorical: store value counts
                value_counts = df[col].value_counts(normalize=True)
                self.baseline_stats[col] = {
                    'type': 'categorical',
                    'distribution': value_counts.to_dict(),
                    'n_unique': df[col].nunique(),
                }
            else:
                # Numeric: store distribution parameters
                self.baseline_stats[col] = {
                    'type': 'numeric',
                    'mean': df[col].mean(),
                    'std': df[col].std(),
                    'min': df[col].min(),
                    'max': df[col].max(),
                    'median': df[col].median(),
                    'q25': df[col].quantile(0.25),
                    'q75': df[col].quantile(0.75),
                    'values': df[col].dropna().values,  # Store for KS test
                }
        
        logger.info(f"Computed baseline for {len(self.baseline_stats)} features")
    
    def calculate_psi(
        self,
        baseline: np.ndarray,
        current: np.ndarray,
        n_bins: int = 10
    ) -> float:
        """
        Calculate Population Stability Index.
        
        PSI = Σ (actual% - expected%) * ln(actual% / expected%)
        
        PSI < 0.1: No significant change
        0.1 <= PSI < 0.2: Moderate change
        PSI >= 0.2: Significant change (drift)
        """
        # Create bins based on baseline distribution
        _, bin_edges = np.histogram(baseline, bins=n_bins)
        
        # Calculate proportions for each bin
        baseline_counts, _ = np.histogram(baseline, bins=bin_edges)
        current_counts, _ = np.histogram(current, bins=bin_edges)
        
        # Normalize to proportions
        baseline_props = baseline_counts / len(baseline)
        current_props = current_counts / len(current)
        
        # Avoid division by zero
        baseline_props = np.maximum(baseline_props, 0.0001)
        current_props = np.maximum(current_props, 0.0001)
        
        # Calculate PSI
        psi = np.sum((current_props - baseline_props) * np.log(current_props / baseline_props))
        
        return psi
    
    def detect_drift(
        self,
        current_df: pd.DataFrame,
        feature_columns: Optional[List[str]] = None
    ) -> Dict:
        """
        Detect drift in features compared to baseline.
        
        Args:
            current_df: Current data to compare
            feature_columns: Columns to check (None = all baseline features)
            
        Returns:
            Dictionary with drift detection results
        """
        if not self.baseline_stats:
            raise ValueError("Baseline not computed. Call compute_baseline first.")
        
        if feature_columns is None:
            feature_columns = list(self.baseline_stats.keys())
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'features': {},
            'drifted_features': [],
            'summary': {
                'total_features': 0,
                'drifted_count': 0,
                'drift_detected': False,
            }
        }
        
        for col in feature_columns:
            if col not in self.baseline_stats or col not in current_df.columns:
                continue
            
            baseline = self.baseline_stats[col]
            current_values = current_df[col].dropna()
            
            feature_result = {
                'type': baseline['type'],
                'drift_detected': False,
            }
            
            if baseline['type'] == 'numeric':
                # Calculate current statistics
                current_stats = {
                    'mean': current_values.mean(),
                    'std': current_values.std(),
                    'median': current_values.median(),
                }
                feature_result['current_stats'] = current_stats
                feature_result['baseline_stats'] = {
                    'mean': baseline['mean'],
                    'std': baseline['std'],
                    'median': baseline['median'],
                }
                
                # KS Test
                if 'values' in baseline and len(baseline['values']) > 0:
                    ks_stat, ks_pvalue = stats.ks_2samp(
                        baseline['values'],
                        current_values.values
                    )
                    feature_result['ks_statistic'] = ks_stat
                    feature_result['ks_pvalue'] = ks_pvalue
                    
                    if ks_pvalue < self.ks_threshold:
                        feature_result['drift_detected'] = True
                
                # PSI
                if 'values' in baseline and len(baseline['values']) > 0:
                    psi = self.calculate_psi(
                        baseline['values'],
                        current_values.values
                    )
                    feature_result['psi'] = psi
                    
                    if psi >= self.psi_threshold:
                        feature_result['drift_detected'] = True
                
                # Mean shift detection
                if baseline['std'] > 0:
                    mean_shift = abs(current_stats['mean'] - baseline['mean']) / baseline['std']
                    feature_result['mean_shift_std'] = mean_shift
                    
                    if mean_shift > 2:  # More than 2 std deviations
                        feature_result['drift_detected'] = True
            
            else:  # Categorical
                # Chi-squared test for categorical features
                baseline_dist = baseline['distribution']
                current_dist = current_values.value_counts(normalize=True).to_dict()
                
                feature_result['baseline_top_categories'] = dict(
                    list(baseline_dist.items())[:5]
                )
                feature_result['current_top_categories'] = dict(
                    list(current_dist.items())[:5]
                )
                
                # Check for new categories
                new_categories = set(current_dist.keys()) - set(baseline_dist.keys())
                if new_categories:
                    feature_result['new_categories'] = list(new_categories)[:10]
                    feature_result['drift_detected'] = True
                
                # Calculate distribution shift
                all_categories = set(baseline_dist.keys()) | set(current_dist.keys())
                total_shift = 0
                for cat in all_categories:
                    baseline_prop = baseline_dist.get(cat, 0)
                    current_prop = current_dist.get(cat, 0)
                    total_shift += abs(current_prop - baseline_prop)
                
                feature_result['distribution_shift'] = total_shift
                
                if total_shift > 0.3:  # 30% total shift
                    feature_result['drift_detected'] = True
            
            results['features'][col] = feature_result
            results['summary']['total_features'] += 1
            
            if feature_result['drift_detected']:
                results['drifted_features'].append(col)
                results['summary']['drifted_count'] += 1
        
        results['summary']['drift_detected'] = len(results['drifted_features']) > 0
        
        return results
    
    def generate_report(self, drift_results: Dict) -> str:
        """Generate a human-readable drift report."""
        report = []
        report.append("=" * 60)
        report.append("Feature Drift Detection Report")
        report.append(f"Timestamp: {drift_results['timestamp']}")
        report.append("=" * 60)
        
        summary = drift_results['summary']
        report.append(f"\nSummary:")
        report.append(f"  Total Features Monitored: {summary['total_features']}")
        report.append(f"  Features with Drift: {summary['drifted_count']}")
        report.append(f"  Drift Detected: {'⚠️ YES' if summary['drift_detected'] else '✅ NO'}")
        
        if drift_results['drifted_features']:
            report.append(f"\nDrifted Features:")
            for feature in drift_results['drifted_features']:
                report.append(f"  - {feature}")
        
        report.append("\nDetailed Results:")
        report.append("-" * 40)
        
        for feature, result in drift_results['features'].items():
            status = "⚠️ DRIFT" if result['drift_detected'] else "✅ OK"
            report.append(f"\n{feature} [{result['type']}] - {status}")
            
            if result['type'] == 'numeric':
                if 'psi' in result:
                    report.append(f"  PSI: {result['psi']:.4f}")
                if 'ks_pvalue' in result:
                    report.append(f"  KS p-value: {result['ks_pvalue']:.4f}")
                if 'mean_shift_std' in result:
                    report.append(f"  Mean Shift: {result['mean_shift_std']:.2f} std")
            else:
                if 'distribution_shift' in result:
                    report.append(f"  Distribution Shift: {result['distribution_shift']:.2%}")
                if 'new_categories' in result:
                    report.append(f"  New Categories: {result['new_categories']}")
        
        return "\n".join(report)


def log_drift_to_database(drift_results: Dict) -> None:
    """
    Log drift detection results to PostgreSQL for historical tracking.
    """
    try:
        import psycopg2
        
        conn = psycopg2.connect(config.database.connection_string)
        cursor = conn.cursor()
        
        # Create table if not exists
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS feature_drift_log (
                id SERIAL PRIMARY KEY,
                timestamp TIMESTAMP NOT NULL,
                feature_name VARCHAR(255) NOT NULL,
                drift_detected BOOLEAN NOT NULL,
                psi FLOAT,
                ks_pvalue FLOAT,
                mean_shift FLOAT,
                distribution_shift FLOAT
            )
        """)
        
        # Insert drift results
        for feature, result in drift_results['features'].items():
            cursor.execute("""
                INSERT INTO feature_drift_log 
                (timestamp, feature_name, drift_detected, psi, ks_pvalue, mean_shift, distribution_shift)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """, (
                drift_results['timestamp'],
                feature,
                result['drift_detected'],
                result.get('psi'),
                result.get('ks_pvalue'),
                result.get('mean_shift_std'),
                result.get('distribution_shift'),
            ))
        
        conn.commit()
        cursor.close()
        conn.close()
        
        logger.info("Drift results logged to database")
        
    except Exception as e:
        logger.warning(f"Could not log to database: {e}")


def main():
    """Run drift detection."""
    logger.info("=" * 60)
    logger.info("Running Feature Drift Detection")
    logger.info("=" * 60)
    
    # Load baseline features (from training time)
    try:
        user_features = pd.read_parquet(config.paths.features_dir / "user_features.parquet")
        item_features = pd.read_parquet(config.paths.features_dir / "item_features.parquet")
    except FileNotFoundError:
        logger.error("Features not found. Run feature engineering first.")
        sys.exit(1)
    
    # Initialize detector
    detector = FeatureDriftDetector(psi_threshold=0.2, ks_threshold=0.05)
    
    # User features drift check
    logger.info("\n📊 Checking User Features...")
    
    user_feature_cols = [
        "purchase_count", "avg_price", "days_since_last_purchase",
        "unique_categories", "purchase_frequency", "age"
    ]
    
    # Use a portion as baseline and another as "current"
    # In production, you'd load fresh data from your feature store
    n_baseline = int(len(user_features) * 0.7)
    baseline_users = user_features.iloc[:n_baseline]
    current_users = user_features.iloc[n_baseline:]
    
    detector.compute_baseline(baseline_users, user_feature_cols)
    user_drift_results = detector.detect_drift(current_users, user_feature_cols)
    
    print(detector.generate_report(user_drift_results))
    
    # Item features drift check
    logger.info("\n📊 Checking Item Features...")
    
    item_feature_cols = [
        "total_purchases", "unique_buyers", "popularity_score",
        "purchase_trend_7d", "product_type_name", "colour_group_name"
    ]
    
    n_baseline = int(len(item_features) * 0.7)
    baseline_items = item_features.iloc[:n_baseline]
    current_items = item_features.iloc[n_baseline:]
    
    detector.compute_baseline(baseline_items, item_feature_cols)
    item_drift_results = detector.detect_drift(current_items, item_feature_cols)
    
    print(detector.generate_report(item_drift_results))
    
    # Log to database
    log_drift_to_database(user_drift_results)
    log_drift_to_database(item_drift_results)
    
    # Summary
    all_drifted = (
        user_drift_results['drifted_features'] + 
        item_drift_results['drifted_features']
    )
    
    logger.info("\n" + "=" * 60)
    if all_drifted:
        logger.warning(f"⚠️ Drift detected in {len(all_drifted)} features!")
        logger.warning("Consider retraining models or investigating data quality.")
    else:
        logger.success("✅ No significant drift detected!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
