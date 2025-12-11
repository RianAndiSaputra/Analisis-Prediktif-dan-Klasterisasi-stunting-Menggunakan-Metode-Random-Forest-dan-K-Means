"""
models/random_forest.py
Model Random Forest untuk prediksi risiko stunting
"""

import numpy as np
import pandas as pd

class RandomForestPredictor:
    def __init__(self):
        pass
    
    def predict(self, input_data, status_gizi):
        """Prediksi risiko berdasarkan input"""
        # Simulasi prediksi sederhana
        usia, berat_badan, tinggi_badan, imt = input_data[0]
        
        # Encode status gizi
        gizi_score = {'Baik': 0, 'Kurang': 1, 'Buruk': 2}.get(status_gizi, 1)
        
        # Skor risiko sederhana
        risk_score = (
            (max(0, 24 - usia) / 24) * 0.3 +  # Usia muda -> risiko tinggi
            (max(0, 10 - berat_badan) / 10) * 0.3 +  # Berat rendah -> risiko tinggi
            gizi_score * 0.4  # Status gizi buruk -> risiko tinggi
        )
        
        # Tentukan level risiko
        if risk_score > 0.7:
            risk_level = 'Tinggi'
            confidence = 85 + np.random.uniform(0, 10)
        elif risk_score > 0.4:
            risk_level = 'Sedang'
            confidence = 75 + np.random.uniform(0, 15)
        else:
            risk_level = 'Rendah'
            confidence = 90 + np.random.uniform(0, 8)
        
        # Rekomendasi berdasarkan risiko
        recommendations = self.get_recommendations(risk_level)
        
        return {
            'risk_level': risk_level,
            'confidence': round(confidence, 2),
            'probability': self.get_probabilities(risk_level),
            'recommendations': recommendations
        }
    
    def get_recommendations(self, risk_level):
        """Dapatkan rekomendasi berdasarkan level risiko"""
        recommendations = {
            'Tinggi': [
                'Konsultasi segera dengan dokter spesialis anak',
                'Program intervensi gizi intensif',
                'Pemantauan berat dan tinggi badan mingguan',
                'Suplementasi gizi sesuai resep dokter',
                'Edukasi orang tua tentang pola makan sehat'
            ],
            'Sedang': [
                'Peningkatan asupan protein dan kalsium',
                'Pemantauan perkembangan bulanan',
                'Konsultasi dengan ahli gizi',
                'Edukasi pola makan seimbang',
                'Pantau jadwal imunisasi'
            ],
            'Rendah': [
                'Pertahankan pola makan bergizi seimbang',
                'Pemantauan rutin setiap 3 bulan',
                'Lanjutkan imunisasi sesuai jadwal',
                'Aktivitas fisik sesuai usia',
                'Pantau perkembangan sesuai milestone'
            ]
        }
        
        return recommendations.get(risk_level, [])
    
    def get_probabilities(self, risk_level):
        """Dapatkan probabilities simulasi"""
        if risk_level == 'Tinggi':
            return [0.7, 0.2, 0.1]  # [Tinggi, Sedang, Rendah]
        elif risk_level == 'Sedang':
            return [0.2, 0.6, 0.2]
        else:
            return [0.1, 0.2, 0.7]