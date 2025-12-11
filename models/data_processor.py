"""
models/data_processor.py
Processor untuk data balita
"""

import pandas as pd
import numpy as np
import os

class DataProcessor:
    def __init__(self):
        self.required_columns = [
            'nama', 'usia', 'berat_badan', 'tinggi_badan', 
            'jenis_kelamin', 'status_gizi'
        ]
    
    def process_uploaded_file(self, filepath):
        """Proses file yang diupload"""
        try:
            # Cek ekstensi file
            ext = os.path.splitext(filepath)[1].lower()
            
            if ext == '.csv':
                df = pd.read_csv(filepath, encoding='utf-8')
            elif ext in ['.xlsx', '.xls']:
                df = pd.read_excel(filepath)
            else:
                raise ValueError(f"Format file tidak didukung: {ext}")
            
            # Validasi kolom
            missing_cols = [col for col in self.required_columns if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Kolom yang diperlukan tidak ditemukan: {missing_cols}")
            
            # Bersihkan data
            df = self.clean_data(df)
            
            # Tambahkan kolom IMT
            df['imt'] = df['berat_badan'] / ((df['tinggi_badan']/100) ** 2)
            
            return df
            
        except Exception as e:
            raise Exception(f"Error processing file: {str(e)}")
    
    def clean_data(self, df):
        """Bersihkan data dari nilai yang tidak valid"""
        df_clean = df.copy()
        
        # Hapus baris dengan nilai NaN
        df_clean = df_clean.dropna(subset=self.required_columns)
        
        # Validasi nilai numerik
        numeric_cols = ['usia', 'berat_badan', 'tinggi_badan']
        for col in numeric_cols:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
            df_clean = df_clean[df_clean[col].notna()]
            
            # Filter range yang masuk akal
            if col == 'usia':
                df_clean = df_clean[(df_clean[col] >= 0) & (df_clean[col] <= 60)]
            elif col == 'berat_badan':
                df_clean = df_clean[(df_clean[col] >= 3) & (df_clean[col] <= 30)]
            elif col == 'tinggi_badan':
                df_clean = df_clean[(df_clean[col] >= 40) & (df_clean[col] <= 120)]
        
        return df_clean.reset_index(drop=True)