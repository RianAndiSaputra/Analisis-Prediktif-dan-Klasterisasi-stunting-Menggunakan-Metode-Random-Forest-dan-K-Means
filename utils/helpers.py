"""
utils/helpers.py
Fungsi bantuan untuk aplikasi
"""

import os
import json
from datetime import datetime
from werkzeug.utils import secure_filename

def allowed_file(filename, allowed_extensions=None):
    """Cek apakah ekstensi file diizinkan"""
    if allowed_extensions is None:
        allowed_extensions = {'csv', 'xlsx', 'xls'}
    
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in allowed_extensions

def save_uploaded_file(file, upload_folder):
    """Simpan file yang diupload"""
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(upload_folder, filename)
        file.save(filepath)
        return filepath
    return None

def format_number(number):
    """Format angka dengan pemisah ribuan"""
    return f"{number:,}"

def calculate_imt(berat_badan, tinggi_badan):
    """Hitung Indeks Massa Tubuh"""
    if tinggi_badan > 0:
        return berat_badan / ((tinggi_badan/100) ** 2)
    return 0

def get_risk_category(imt, usia, status_gizi):
    """Tentukan kategori risiko berdasarkan parameter"""
    risk_score = 0
    
    # Usia di bawah 24 bulan = risiko lebih tinggi
    if usia < 24:
        risk_score += 1
    
    # IMT rendah = risiko tinggi
    if imt < 14:
        risk_score += 2
    elif imt < 16:
        risk_score += 1
    
    # Status gizi
    if status_gizi == 'Buruk':
        risk_score += 2
    elif status_gizi == 'Kurang':
        risk_score += 1
    
    # Tentukan kategori
    if risk_score >= 3:
        return 'Tinggi'
    elif risk_score >= 2:
        return 'Sedang'
    else:
        return 'Rendah'

def generate_sample_data(n=10):
    """Generate data contoh untuk demo"""
    import random
    from datetime import datetime, timedelta
    
    data = []
    names = ['Ahmad', 'Siti', 'Budi', 'Rina', 'Doni', 'Maya', 'Rizky', 'Sinta', 'Fajar', 'Linda']
    
    for i in range(n):
        usia = random.randint(6, 60)
        berat_badan = round(random.uniform(7.0, 15.0), 1)
        tinggi_badan = round(random.uniform(65.0, 95.0), 1)
        imt = calculate_imt(berat_badan, tinggi_badan)
        status_gizi = random.choice(['Baik', 'Kurang', 'Buruk'])
        risiko = get_risk_category(imt, usia, status_gizi)
        
        data.append({
            'id': i + 1,
            'nama': f"{names[i % len(names)]} {random.choice(['Putra', 'Putri', 'Junior', 'Santoso'])}",
            'usia': usia,
            'berat_badan': berat_badan,
            'tinggi_badan': tinggi_badan,
            'imt': round(imt, 2),
            'status_gizi': status_gizi,
            'risiko': risiko
        })
    
    return data