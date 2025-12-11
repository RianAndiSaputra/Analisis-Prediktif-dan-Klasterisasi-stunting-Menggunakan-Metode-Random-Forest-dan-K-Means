"""
models/kmeans_clustering.py
Model K-Means untuk klastering data balita
"""

import numpy as np
import pandas as pd
import joblib
import os

class KMeansClustering:
    def __init__(self, n_clusters=3, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        
    def process_clustering(self, k_value=None):
        """Proses klastering dengan K tertentu"""
        if k_value:
            self.n_clusters = k_value
        
        # Generate sample data untuk demo
        data = self.generate_sample_data(100)
        
        # Simulasi clustering sederhana
        np.random.seed(self.random_state)
        clusters = np.random.randint(0, self.n_clusters, len(data))
        
        # Map cluster ke risiko
        risk_mapping = {0: 'Tinggi', 1: 'Sedang', 2: 'Rendah'}
        if self.n_clusters > 3:
            for i in range(3, self.n_clusters):
                risk_mapping[i] = 'Sedang'
        
        # Hitung summary
        summary = {}
        for cluster_num in range(self.n_clusters):
            cluster_indices = np.where(clusters == cluster_num)[0]
            cluster_data = data.iloc[cluster_indices]
            risk_level = risk_mapping.get(cluster_num, 'Tidak diketahui')
            
            summary[cluster_num] = {
                'count': len(cluster_data),
                'risk_level': risk_level,
                'avg_age': float(cluster_data['usia'].mean()),
                'avg_weight': float(cluster_data['berat_badan'].mean()),
                'avg_height': float(cluster_data['tinggi_badan'].mean()),
                'avg_imt': float(cluster_data['imt'].mean())
            }
        
        # Prepare chart data
        chart_data = []
        for idx, row in data.iterrows():
            chart_data.append({
                'x': float(row['berat_badan']),
                'y': float(row['tinggi_badan']),
                'cluster': int(clusters[idx]),
                'imt': float(row['imt'])
            })
        
        return {
            'clusters': clusters.tolist(),
            'summary': summary,
            'chart_data': chart_data[:50],  # Batasi untuk performa
            'data_sample': data.head(10).to_dict('records')
        }
    
    def generate_sample_data(self, n_samples=100):
        """Generate data sintetis untuk demo"""
        np.random.seed(self.random_state)
        
        # Data untuk risiko tinggi
        high_risk = pd.DataFrame({
            'usia': np.random.randint(6, 36, n_samples // 3),
            'berat_badan': np.random.uniform(7.0, 10.5, n_samples // 3),
            'tinggi_badan': np.random.uniform(65.0, 80.0, n_samples // 3),
        })
        high_risk['imt'] = high_risk['berat_badan'] / ((high_risk['tinggi_badan']/100) ** 2)
        
        # Data untuk risiko sedang
        medium_risk = pd.DataFrame({
            'usia': np.random.randint(12, 48, n_samples // 3),
            'berat_badan': np.random.uniform(9.5, 12.0, n_samples // 3),
            'tinggi_badan': np.random.uniform(75.0, 85.0, n_samples // 3),
        })
        medium_risk['imt'] = medium_risk['berat_badan'] / ((medium_risk['tinggi_badan']/100) ** 2)
        
        # Data untuk risiko rendah
        low_risk = pd.DataFrame({
            'usia': np.random.randint(24, 60, n_samples // 3),
            'berat_badan': np.random.uniform(11.0, 15.0, n_samples // 3),
            'tinggi_badan': np.random.uniform(85.0, 95.0, n_samples // 3),
        })
        low_risk['imt'] = low_risk['berat_badan'] / ((low_risk['tinggi_badan']/100) ** 2)
        
        # Gabungkan semua data
        data = pd.concat([high_risk, medium_risk, low_risk], ignore_index=True)
        
        return data