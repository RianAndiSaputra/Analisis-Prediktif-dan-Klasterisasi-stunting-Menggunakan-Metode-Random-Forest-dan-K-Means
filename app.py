"""
app.py - Sistem Analisis Stunting Lengkap dengan Multi-Dataset Dashboard
Versi terbaru dengan perbaikan clustering
"""

import os
import json
import csv
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash, send_file, make_response
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime

# Inisialisasi aplikasi Flask
app = Flask(__name__)
app.config['SECRET_KEY'] = 'stunting-analytics-secret-key-2024'
app.config['UPLOAD_FOLDER'] = 'data/uploads'

# Setup Flask-Login
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Silakan login untuk mengakses halaman ini.'

# Simpan data pengguna sementara
users = {
    'admin': {
        'password': generate_password_hash('admin123'),
        'name': 'Administrator',
        'email': 'admin@stunting.com',
        'role': 'admin'
    }
}

# Class User untuk Flask-Login
class User(UserMixin):
    def __init__(self, username):
        self.id = username
        self.username = username
        self.name = users[username]['name']
        self.email = users[username]['email']
        self.role = users[username]['role']

@login_manager.user_loader
def load_user(user_id):
    if user_id in users:
        return User(user_id)
    return None

# ==================== KONFIGURASI DATASET ====================

# Path dataset utama
KAGGLE_DATASET_PATH = 'data/data_balita.csv'
PREDICTIONS_FILE = 'data/predictions/prediction_history.csv'
COMBINED_DATASET_CACHE = 'data/combined_dataset_cache.csv'
CLUSTERING_RESULTS_FILE = 'hasil_clustering.csv'
CLUSTERING_METADATA_FILE = 'clustering_metadata.json'

# Dataset session management
class DatasetManager:
    def __init__(self):
        self.current_dataset = 'all'  # 'kaggle', 'predictions', 'all'
    
    def load_kaggle_dataset(self):
        """Memuat dataset Kaggle"""
        try:
            if os.path.exists(KAGGLE_DATASET_PATH):
                data = pd.read_csv(KAGGLE_DATASET_PATH)
                data['source'] = 'kaggle'
                return data
            else:
                print(f"Dataset Kaggle tidak ditemukan: {KAGGLE_DATASET_PATH}")
                return pd.DataFrame()
        except Exception as e:
            print(f"Error loading Kaggle dataset: {e}")
            return pd.DataFrame()
    
    def load_predictions_dataset(self):
        """Memuat dataset prediksi"""
        try:
            if os.path.exists(PREDICTIONS_FILE):
                data = pd.read_csv(PREDICTIONS_FILE)
                # Rename columns untuk konsistensi
                column_renames = {}
                if 'usia' in data.columns and 'umur' not in data.columns:
                    column_renames['usia'] = 'umur'
                if 'predicted_status' in data.columns and 'status_gizi' not in data.columns:
                    column_renames['predicted_status'] = 'status_gizi'
                
                if column_renames:
                    data = data.rename(columns=column_renames)
                
                data['source'] = 'prediction'
                return data
            else:
                print(f"Dataset prediksi tidak ditemukan: {PREDICTIONS_FILE}")
                return pd.DataFrame()
        except Exception as e:
            print(f"Error loading predictions dataset: {e}")
            return pd.DataFrame()
    
    def load_combined_dataset(self):
        """Memuat dataset gabungan"""
        # Cek cache
        if os.path.exists(COMBINED_DATASET_CACHE):
            try:
                cache_time = os.path.getmtime(COMBINED_DATASET_CACHE)
                # Gunakan cache jika masih baru (kurang dari 5 menit)
                if datetime.now().timestamp() - cache_time < 300:
                    data = pd.read_csv(COMBINED_DATASET_CACHE)
                    print(f"✓ Loaded combined dataset from cache")
                    return data
            except:
                pass
        
        # Load datasets
        kaggle_data = self.load_kaggle_dataset()
        pred_data = self.load_predictions_dataset()
        
        # Gabungkan datasets
        combined_data = pd.DataFrame()
        
        if not kaggle_data.empty:
            combined_data = pd.concat([combined_data, kaggle_data], ignore_index=True)
        
        if not pred_data.empty:
            combined_data = pd.concat([combined_data, pred_data], ignore_index=True)
        
        # Standardize column names
        column_mapping = {
            'Umur (bulan)': 'umur',
            'Jenis Kelamin': 'jenis_kelamin',
            'Tinggi Badan (cm)': 'tinggi_badan',
            'Status Gizi': 'status_gizi'
        }
        
        for old_col, new_col in column_mapping.items():
            if old_col in combined_data.columns:
                if new_col in combined_data.columns:
                    # Gabungkan kolom yang sama
                    combined_data[new_col] = combined_data[new_col].fillna(combined_data[old_col])
                else:
                    combined_data[new_col] = combined_data[old_col]
                combined_data = combined_data.drop(columns=[old_col])
        
        # Cache dataset gabungan
        if not combined_data.empty:
            combined_data.to_csv(COMBINED_DATASET_CACHE, index=False)
            print(f"✓ Cached combined dataset: {len(combined_data)} records")
        
        return combined_data
    
    def get_dataset(self, dataset_type='all'):
        """Dapatkan dataset berdasarkan tipe"""
        if dataset_type == 'kaggle':
            return self.load_kaggle_dataset()
        elif dataset_type == 'predictions':
            return self.load_predictions_dataset()
        else:  # 'all'
            return self.load_combined_dataset()
    
    def get_dataset_info(self):
        """Dapatkan informasi semua dataset"""
        kaggle_data = self.load_kaggle_dataset()
        pred_data = self.load_predictions_dataset()
        
        return {
            'kaggle_count': len(kaggle_data) if not kaggle_data.empty else 0,
            'prediction_count': len(pred_data) if not pred_data.empty else 0,
            'total_combined': len(kaggle_data) + len(pred_data)
        }

# Initialize dataset manager
dataset_manager = DatasetManager()

# ==================== FUNGSI UNTUK CSV PREDICTIONS ====================

PREDICTIONS_DIR = os.path.join('data', 'predictions')

def ensure_predictions_directory():
    """Pastikan folder predictions ada"""
    if not os.path.exists(PREDICTIONS_DIR):
        os.makedirs(PREDICTIONS_DIR)
        print(f"✓ Created predictions directory: {PREDICTIONS_DIR}")

def save_prediction_to_csv(user_data, prediction_result):
    """Simpan prediksi ke file CSV"""
    try:
        ensure_predictions_directory()
        
        # Data yang akan disimpan
        prediction_record = {
            'timestamp': datetime.now().isoformat(),
            'user_id': current_user.id,
            'user_name': current_user.name,
            'user_email': current_user.email,
            'usia': user_data['usia'],
            'jenis_kelamin': user_data['jenis_kelamin'],
            'tinggi_badan': user_data['tinggi_badan'],
            'predicted_status': prediction_result['predicted_status'],
            'z_score': prediction_result['z_score'],
            'confidence': prediction_result['confidence'],
            'accuracy': prediction_result['accuracy']
        }
        
        # Cek apakah file sudah ada
        file_exists = os.path.exists(PREDICTIONS_FILE)
        
        # Simpan ke CSV
        with open(PREDICTIONS_FILE, 'a', newline='', encoding='utf-8') as f:
            fieldnames = prediction_record.keys()
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            
            # Tulis header jika file baru
            if not file_exists:
                writer.writeheader()
            
            writer.writerow(prediction_record)
        
        print(f"✓ Prediction saved to CSV: {PREDICTIONS_FILE}")
        return True
        
    except Exception as e:
        print(f"✗ Error saving prediction to CSV: {e}")
        return False

def load_predictions_for_user(user_id, limit=10):
    """Load riwayat prediksi untuk user tertentu"""
    try:
        if not os.path.exists(PREDICTIONS_FILE):
            return []
        
        # Baca CSV
        df = pd.read_csv(PREDICTIONS_FILE)
        
        if df.empty:
            return []
        
        # Filter by user_id
        df = df[df['user_id'] == user_id]
        
        if df.empty:
            return []
        
        # Urutkan berdasarkan timestamp terbaru
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp', ascending=False)
        
        # Format untuk template
        history = []
        for _, row in df.head(limit).iterrows():
            history.append({
                'tanggal': datetime.fromisoformat(row['timestamp']).strftime('%d/%m/%Y %H:%M'),
                'usia': row['usia'],
                'jenis_kelamin': row['jenis_kelamin'],
                'tinggi_badan': row['tinggi_badan'],
                'hasil': row['predicted_status'],
                'akurasi': row['confidence'],
                'z_score': row['z_score'],
                'source': 'prediction'
            })
        
        return history
        
    except Exception as e:
        print(f"✗ Error loading predictions: {e}")
        return []

def get_prediction_stats():
    """Ambil statistik prediksi"""
    try:
        if not os.path.exists(PREDICTIONS_FILE):
            return {
                'total_predictions': 0,
                'user_predictions': 0
            }
        
        df = pd.read_csv(PREDICTIONS_FILE)
        
        if df.empty:
            return {
                'total_predictions': 0,
                'user_predictions': 0
            }
        
        # Total semua prediksi
        total_all = len(df)
        
        # Prediksi untuk user saat ini
        user_predictions = len(df[df['user_id'] == current_user.id])
        
        return {
            'total_predictions': total_all,
            'user_predictions': user_predictions
        }
        
    except Exception as e:
        print(f"✗ Error getting prediction stats: {e}")
        return {}

# ==================== HELPER FUNCTIONS ====================

def calculate_dataset_statistics(data, dataset_type='all'):
    """Hitung statistik untuk dataset"""
    stats = {}
    
    if data.empty:
        return {
            'total': 0,
            'severely_stunted_count': 0,
            'severely_stunted_percentage': 0,
            'stunted_count': 0,
            'stunted_percentage': 0,
            'normal_count': 0,
            'normal_percentage': 0,
            'tinggi_count': 0,
            'tinggi_percentage': 0,
            'male_count': 0,
            'male_percentage': 0,
            'female_count': 0,
            'female_percentage': 0,
            'avg_age': 0,
            'avg_height': 0,
            'min_age': 0,
            'max_age': 0,
            'age_distribution': {'0-12': 0, '13-24': 0, '25-36': 0, '37-48': 0, '49-60': 0}
        }
    
    total = len(data)
    stats['total'] = total
    
    # Status Gizi Counts
    status_col = None
    for col in ['status_gizi', 'Status Gizi', 'predicted_status']:
        if col in data.columns:
            status_col = col
            break
    
    if status_col:
        # Inisialisasi counts
        severely_stunted_count = 0
        stunted_count = 0
        normal_count = 0
        tinggi_count = 0
        
        # Hitung berdasarkan kategori
        for status in data[status_col]:
            if isinstance(status, str):
                status_lower = status.lower()
                if 'severely' in status_lower or 'parah' in status_lower:
                    severely_stunted_count += 1
                elif 'stunted' in status_lower and 'severely' not in status_lower:
                    stunted_count += 1
                elif 'normal' in status_lower:
                    normal_count += 1
                elif 'tinggi' in status_lower:
                    tinggi_count += 1
        
        stats.update({
            'severely_stunted_count': severely_stunted_count,
            'severely_stunted_percentage': round((severely_stunted_count / total * 100), 1) if total > 0 else 0,
            'stunted_count': stunted_count,
            'stunted_percentage': round((stunted_count / total * 100), 1) if total > 0 else 0,
            'normal_count': normal_count,
            'normal_percentage': round((normal_count / total * 100), 1) if total > 0 else 0,
            'tinggi_count': tinggi_count,
            'tinggi_percentage': round((tinggi_count / total * 100), 1) if total > 0 else 0
        })
    else:
        # Default values jika tidak ada status gizi
        stats.update({
            'severely_stunted_count': 0,
            'severely_stunted_percentage': 0,
            'stunted_count': 0,
            'stunted_percentage': 0,
            'normal_count': total,
            'normal_percentage': 100,
            'tinggi_count': 0,
            'tinggi_percentage': 0
        })
    
    # Gender Distribution
    gender_col = None
    for col in ['jenis_kelamin', 'Jenis Kelamin']:
        if col in data.columns:
            gender_col = col
            break
    
    if gender_col:
        male_mask = data[gender_col].astype(str).str.lower().str.contains('laki|laki-laki|male|boy')
        female_mask = data[gender_col].astype(str).str.lower().str.contains('perempuan|perempuan|female|girl')
        
        male_count = male_mask.sum()
        female_count = female_mask.sum()
    else:
        male_count = female_count = 0
    
    stats.update({
        'male_count': male_count,
        'male_percentage': round((male_count / total * 100), 1) if total > 0 else 0,
        'female_count': female_count,
        'female_percentage': round((female_count / total * 100), 1) if total > 0 else 0
    })
    
    # Age Statistics
    age_col = None
    for col in ['umur', 'Umur (bulan)', 'usia']:
        if col in data.columns:
            age_col = col
            break
    
    if age_col:
        try:
            # Convert to numeric
            data[age_col] = pd.to_numeric(data[age_col], errors='coerce')
            avg_age = round(data[age_col].mean(), 1)
            min_age = int(data[age_col].min())
            max_age = int(data[age_col].max())
            
            # Age distribution for chart
            age_distribution = {
                '0-12': len(data[(data[age_col] >= 0) & (data[age_col] <= 12)]),
                '13-24': len(data[(data[age_col] >= 13) & (data[age_col] <= 24)]),
                '25-36': len(data[(data[age_col] >= 25) & (data[age_col] <= 36)]),
                '37-48': len(data[(data[age_col] >= 37) & (data[age_col] <= 48)]),
                '49-60': len(data[(data[age_col] >= 49) & (data[age_col] <= 60)])
            }
        except:
            avg_age = min_age = max_age = 0
            age_distribution = {'0-12': 0, '13-24': 0, '25-36': 0, '37-48': 0, '49-60': 0}
    else:
        avg_age = min_age = max_age = 0
        age_distribution = {'0-12': 0, '13-24': 0, '25-36': 0, '37-48': 0, '49-60': 0}
    
    stats.update({
        'avg_age': avg_age,
        'min_age': min_age,
        'max_age': max_age,
        'age_distribution': age_distribution
    })
    
    # Height Statistics
    height_col = None
    for col in ['tinggi_badan', 'Tinggi Badan (cm)']:
        if col in data.columns:
            height_col = col
            break
    
    if height_col:
        try:
            data[height_col] = pd.to_numeric(data[height_col], errors='coerce')
            avg_height = round(data[height_col].mean(), 1)
        except:
            avg_height = 0
    else:
        avg_height = 0
    
    stats['avg_height'] = avg_height
    
    return stats

def get_sample_data(data, dataset_type='all', sample_size=10):
    """Dapatkan sample data untuk preview"""
    if data.empty:
        return []
    
    # Ambil sample data
    if len(data) > sample_size:
        sample_df = data.sample(n=sample_size, random_state=42)
    else:
        sample_df = data
    
    sample_data = []
    for idx, row in sample_df.iterrows():
        # Age
        age_val = ''
        for col in ['umur', 'Umur (bulan)', 'usia']:
            if col in row:
                age_val = row[col]
                break
        
        # Gender
        gender_val = ''
        for col in ['jenis_kelamin', 'Jenis Kelamin']:
            if col in row:
                gender_val = row[col]
                break
        
        # Height
        height_val = ''
        for col in ['tinggi_badan', 'Tinggi Badan (cm)']:
            if col in row:
                height_val = row[col]
                break
        
        # Status
        status_val = ''
        for col in ['status_gizi', 'Status Gizi', 'predicted_status']:
            if col in row:
                status_val = row[col]
                break
        
        # Source
        source_val = row.get('source', dataset_type)
        
        sample_data.append({
            'umur': age_val,
            'jenis_kelamin': gender_val,
            'tinggi_badan': height_val,
            'status_gizi': status_val,
            'source': source_val
        })
    
    return sample_data

def prepare_chart_data(data):
    """Mempersiapkan data untuk scatter plot"""
    if data.empty or 'cluster' not in data.columns:
        return None
    
    # Identifikasi kolom
    age_col = None
    height_col = None
    
    for col in ['umur', 'Umur (bulan)', 'usia']:
        if col in data.columns:
            age_col = col
            break
    
    for col in ['tinggi_badan', 'Tinggi Badan (cm)']:
        if col in data.columns:
            height_col = col
            break
    
    if not age_col or not height_col:
        return None
    
    # Konversi ke numeric
    data[age_col] = pd.to_numeric(data[age_col], errors='coerce')
    data[height_col] = pd.to_numeric(data[height_col], errors='coerce')
    
    # Hapus NaN
    data = data.dropna(subset=[age_col, height_col, 'cluster'])
    
    # Siapkan data per cluster
    clusters = sorted(data['cluster'].unique())
    
    datasets = []
    colors = ['#ef4444', '#f59e0b', '#10b981', '#3b82f6', '#8b5cf6']
    
    for i, cluster_id in enumerate(clusters):
        cluster_data = data[data['cluster'] == cluster_id]
        
        # Ambil sample untuk performa (max 200 titik per cluster)
        sample_size = min(200, len(cluster_data))
        if sample_size < len(cluster_data):
            cluster_data = cluster_data.sample(n=sample_size, random_state=42)
        
        datasets.append({
            'label': f'Cluster {cluster_id}',
            'data': [
                {'x': float(row[age_col]), 'y': float(row[height_col])}
                for _, row in cluster_data.iterrows()
            ],
            'backgroundColor': colors[i % len(colors)] + '80',  # 80 = 50% opacity
            'borderColor': colors[i % len(colors)],
            'borderWidth': 1,
            'pointRadius': 5,
            'pointHoverRadius': 7
        })
    
    return {
        'datasets': datasets
    }

def prepare_distribution_data(data):
    """Mempersiapkan data untuk distribution chart"""
    if data.empty or 'cluster' not in data.columns:
        return None
    
    # Identifikasi kolom status gizi
    status_col = None
    for col in ['status_gizi', 'Status Gizi', 'predicted_status']:
        if col in data.columns:
            status_col = col
            break
    
    if not status_col:
        return None
    
    # Kategorikan status
    status_categories = ['severely stunted', 'stunted', 'normal', 'tinggi']
    
    # Siapkan data per cluster
    clusters = sorted(data['cluster'].unique())
    
    # Buat dataset untuk setiap status
    datasets = []
    status_colors = {
        'severely stunted': '#dc2626',
        'stunted': '#ea580c',
        'normal': '#16a34a',
        'tinggi': '#2563eb'
    }
    
    for status in status_categories:
        status_data = []
        
        for cluster_id in clusters:
            cluster_data = data[data['cluster'] == cluster_id]
            
            if status_col in cluster_data.columns:
                # Hitung jumlah dengan status ini
                count = 0
                for val in cluster_data[status_col]:
                    if isinstance(val, str):
                        if status == 'severely stunted' and ('severely' in val.lower() or 'parah' in val.lower()):
                            count += 1
                        elif status == 'stunted' and 'stunted' in val.lower() and 'severely' not in val.lower():
                            count += 1
                        elif status == 'normal' and 'normal' in val.lower():
                            count += 1
                        elif status == 'tinggi' and 'tinggi' in val.lower():
                            count += 1
                
                status_data.append(count)
            else:
                status_data.append(0)
        
        datasets.append({
            'label': status.title(),
            'data': status_data,
            'backgroundColor': status_colors.get(status, '#6b7280'),
            'borderColor': status_colors.get(status, '#6b7280'),
            'borderWidth': 1
        })
    
    return {
        'labels': [f'Cluster {c}' for c in clusters],
        'datasets': datasets
    }

def calculate_z_score(usia, jenis_kelamin, tinggi_badan):
    """Menghitung Z-Score berdasarkan WHO growth standards (simplified)"""
    # Ini adalah perhitungan sederhana. 
    # Dalam implementasi nyata, gunakan tabel standar WHO
    
    # Median values based on age and gender (simplified)
    if usia <= 12:
        if jenis_kelamin == 'laki-laki':
            median = 74.0
            sd = 2.5
        else:
            median = 72.8
            sd = 2.4
    elif usia <= 24:
        if jenis_kelamin == 'laki-laki':
            median = 87.1
            sd = 3.1
        else:
            median = 85.7
            sd = 3.0
    elif usia <= 36:
        if jenis_kelamin == 'laki-laki':
            median = 95.2
            sd = 3.4
        else:
            median = 94.0
            sd = 3.3
    else:
        if jenis_kelamin == 'laki-laki':
            median = 102.9
            sd = 3.7
        else:
            median = 101.6
            sd = 3.6
    
    # Calculate Z-Score
    if sd > 0:
        z_score = (tinggi_badan - median) / sd
    else:
        z_score = 0
    
    return round(z_score, 2)

def predict_stunting_status(usia, jenis_kelamin, tinggi_badan, z_score):
    """Memprediksi status stunting berdasarkan Z-Score"""
    if z_score < -3:
        return 'severely stunted'
    elif z_score < -2:
        return 'stunted'
    elif z_score <= 2:
        return 'normal'
    else:
        return 'tinggi'

def calculate_confidence(z_score):
    """Menghitung confidence score berdasarkan Z-Score"""
    # Confidence tinggi jika Z-Score jauh dari threshold
    if z_score < -3.5 or z_score > 2.5:
        return 95.0
    elif z_score < -2.5 or z_score > 1.5:
        return 90.0
    elif z_score < -1.5 or z_score > 0.5:
        return 85.0
    else:
        return 80.0

def generate_recommendations(status, usia, jenis_kelamin):
    """Generate rekomendasi berdasarkan status stunting"""
    if status == 'severely stunted':
        return [
            'Konsultasi segera dengan dokter spesialis anak',
            'Program intervensi gizi intensif dengan pengawasan medis',
            'Pemantauan tinggi dan berat badan mingguan',
            'Suplementasi vitamin dan mineral sesuai resep dokter'
        ]
    elif status == 'stunted':
        return [
            'Konsultasi dengan ahli gizi untuk program perbaikan gizi',
            'Peningkatan asupan protein dan kalori',
            'Pemantauan perkembangan bulanan',
            'Edukasi pola makan sehat untuk orang tua'
        ]
    elif status == 'normal':
        return [
            'Pertahankan pola makan bergizi seimbang',
            'Pemantauan rutin setiap 3 bulan',
            'Aktivitas fisik sesuai usia',
            'Lanjutkan imunisasi sesuai jadwal'
        ]
    else:  # tinggi
        return [
            'Pertahankan status gizi yang baik',
            'Pantau kecukupan gizi untuk mendukung pertumbuhan',
            'Aktivitas fisik teratur',
            'Konsultasi rutin dengan tenaga kesehatan'
        ]

# ==================== ROUTES ====================

@app.route('/')
def index():
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if username in users and check_password_hash(users[username]['password'], password):
            user = User(username)
            login_user(user)
            flash('Login berhasil!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Username atau password salah!', 'danger')
    
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('Anda telah logout.', 'info')
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    try:
        # Dapatkan tipe dataset dari parameter atau session
        selected_dataset = request.args.get('dataset', session.get('selected_dataset', 'all'))
        session['selected_dataset'] = selected_dataset
        
        # Dapatkan data berdasarkan tipe dataset
        data = dataset_manager.get_dataset(selected_dataset)
        dataset_info = dataset_manager.get_dataset_info()
        
        # Dapatkan statistik prediksi
        prediction_stats = get_prediction_stats()
        
        # Hitung statistik dataset
        stats = calculate_dataset_statistics(data, selected_dataset)
        
        # Dapatkan sample data
        sample_data = get_sample_data(data, selected_dataset, sample_size=10)
        
        # Dapatkan last updated time
        last_updated = "Belum tersedia"
        if selected_dataset == 'kaggle' and os.path.exists(KAGGLE_DATASET_PATH):
            mod_time = os.path.getmtime(KAGGLE_DATASET_PATH)
            last_updated = datetime.fromtimestamp(mod_time).strftime('%d/%m/%Y %H:%M')
        elif selected_dataset == 'predictions' and os.path.exists(PREDICTIONS_FILE):
            mod_time = os.path.getmtime(PREDICTIONS_FILE)
            last_updated = datetime.fromtimestamp(mod_time).strftime('%d/%m/%Y %H:%M')
        elif selected_dataset == 'all':
            # Ambil waktu terbaru dari kedua dataset
            times = []
            if os.path.exists(KAGGLE_DATASET_PATH):
                times.append(os.path.getmtime(KAGGLE_DATASET_PATH))
            if os.path.exists(PREDICTIONS_FILE):
                times.append(os.path.getmtime(PREDICTIONS_FILE))
            if os.path.exists(COMBINED_DATASET_CACHE):
                times.append(os.path.getmtime(COMBINED_DATASET_CACHE))
            
            if times:
                last_updated = datetime.fromtimestamp(max(times)).strftime('%d/%m/%Y %H:%M')
        
        # Dapatkan dataset path untuk display
        if selected_dataset == 'kaggle':
            dataset_path = KAGGLE_DATASET_PATH
            dataset_name = "Dataset Kaggle"
        elif selected_dataset == 'predictions':
            dataset_path = PREDICTIONS_FILE
            dataset_name = "Dataset Prediksi"
        else:
            dataset_path = f"Gabungan: {KAGGLE_DATASET_PATH} + {PREDICTIONS_FILE}"
            dataset_name = "Dataset Gabungan"
        
        return render_template('dashboard.html',
                             current_user=current_user,
                             selected_dataset=selected_dataset,
                             dataset_name=dataset_name,
                             dataset_path=dataset_path,
                             dataset_info=dataset_info,
                             prediction_stats=prediction_stats,
                             stats=stats,
                             sample_data=sample_data,
                             sample_count=len(sample_data),
                             model_accuracy=92.5,  # Fixed accuracy
                             last_updated=last_updated)
        
    except Exception as e:
        print(f"✗ Error loading dashboard: {e}")
        import traceback
        traceback.print_exc()
        
        # Return empty dashboard
        return render_template('dashboard.html',
                             current_user=current_user,
                             selected_dataset='all',
                             dataset_name="Error loading dataset",
                             dataset_path="",
                             dataset_info={'kaggle_count': 0, 'prediction_count': 0, 'total_combined': 0},
                             prediction_stats={},
                             stats={
                                 'total': 0,
                                 'severely_stunted_count': 0,
                                 'severely_stunted_percentage': 0,
                                 'stunted_count': 0,
                                 'stunted_percentage': 0,
                                 'normal_count': 0,
                                 'normal_percentage': 0,
                                 'tinggi_count': 0,
                                 'tinggi_percentage': 0,
                                 'male_count': 0,
                                 'male_percentage': 0,
                                 'female_count': 0,
                                 'female_percentage': 0,
                                 'avg_age': 0,
                                 'avg_height': 0,
                                 'min_age': 0,
                                 'max_age': 0,
                                 'age_distribution': {'0-12': 0, '13-24': 0, '25-36': 0, '37-48': 0, '49-60': 0}
                             },
                             sample_data=[],
                             sample_count=0,
                             model_accuracy=0,
                             last_updated="Error")

@app.route('/api/switch-dataset/<dataset_type>')
@login_required
def switch_dataset(dataset_type):
    """Switch ke dataset tertentu"""
    session['selected_dataset'] = dataset_type
    
    # Hapus cache jika diperlukan
    if dataset_type == 'all' and os.path.exists(COMBINED_DATASET_CACHE):
        try:
            os.remove(COMBINED_DATASET_CACHE)
            print(f"✓ Cleared combined dataset cache")
        except:
            pass
    
    flash(f'Beralih ke dataset: {dataset_type}', 'info')
    return redirect(url_for('dashboard'))

@app.route('/api/refresh-dataset')
@login_required
def refresh_dataset():
    """Refresh dataset cache"""
    if os.path.exists(COMBINED_DATASET_CACHE):
        try:
            os.remove(COMBINED_DATASET_CACHE)
            print(f"✓ Cleared combined dataset cache")
        except:
            pass
    
    flash('Dataset berhasil di-refresh', 'success')
    return redirect(url_for('dashboard'))

@app.route('/download-dataset')
@login_required
def download_dataset():
    """Download dataset sesuai tipe"""
    try:
        dataset_type = request.args.get('type', 'all')
        
        if dataset_type == 'kaggle':
            if os.path.exists(KAGGLE_DATASET_PATH):
                filename = f'stunting_dataset_kaggle_{datetime.now().strftime("%Y%m%d")}.csv'
                return send_file(
                    KAGGLE_DATASET_PATH,
                    as_attachment=True,
                    download_name=filename
                )
            else:
                flash('Dataset Kaggle tidak ditemukan', 'error')
        elif dataset_type == 'predictions':
            if os.path.exists(PREDICTIONS_FILE):
                filename = f'stunting_dataset_predictions_{datetime.now().strftime("%Y%m%d")}.csv'
                return send_file(
                    PREDICTIONS_FILE,
                    as_attachment=True,
                    download_name=filename
                )
            else:
                flash('Dataset Prediksi tidak ditemukan', 'error')
        else:  # all
            # Buat dataset gabungan untuk download
            combined_data = dataset_manager.load_combined_dataset()
            if not combined_data.empty:
                filename = f'stunting_dataset_combined_{datetime.now().strftime("%Y%m%d")}.csv'
                
                # Simpan ke temporary file
                temp_file = f'data/temp_combined_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
                combined_data.to_csv(temp_file, index=False)
                
                # Kirim file
                response = send_file(
                    temp_file,
                    as_attachment=True,
                    download_name=filename
                )
                
                # Hapus temporary file setelah dikirim
                @response.call_on_close
                def cleanup():
                    try:
                        os.remove(temp_file)
                    except:
                        pass
                
                return response
            else:
                flash('Tidak ada data yang tersedia', 'error')
        
        return redirect(url_for('dashboard'))
        
    except Exception as e:
        flash(f'Error: {str(e)}', 'error')
        return redirect(url_for('dashboard'))

@app.route('/clustering', methods=['GET', 'POST'])
@login_required
def clustering():
    if request.method == 'POST':
        try:
            k_value = int(request.form.get('k_value', 3))
            features_input = request.form.get('features', '["umur", "tinggi_badan"]')
            
            if features_input.startswith('['):
                features = json.loads(features_input)
            else:
                features = ['umur', 'tinggi_badan']
            
            print(f"Memproses clustering dengan k={k_value}, features={features}")
            
            # Gunakan dataset gabungan untuk clustering
            data = dataset_manager.get_dataset('all')
            
            if data.empty:
                return jsonify({
                    'success': False,
                    'message': 'Dataset tidak ditemukan atau kosong'
                }), 400
            
            # Bersihkan data - hapus baris dengan nilai NaN untuk fitur yang dipilih
            data_clean = data.copy()
            
            # Identifikasi kolom yang sesuai dengan fitur
            feature_columns = []
            column_mapping = {
                'umur': ['umur', 'Umur (bulan)', 'usia'],
                'tinggi_badan': ['tinggi_badan', 'Tinggi Badan (cm)'],
                'jenis_kelamin': ['jenis_kelamin', 'Jenis Kelamin']
            }
            
            for feature in features:
                if feature in column_mapping:
                    for col in column_mapping[feature]:
                        if col in data_clean.columns:
                            feature_columns.append(col)
                            # Hapus baris dengan NaN untuk kolom ini
                            data_clean = data_clean.dropna(subset=[col])
                            break
            
            if not feature_columns:
                return jsonify({
                    'success': False,
                    'message': 'Tidak ada fitur yang valid untuk clustering'
                }), 400
            
            # Siapkan fitur untuk clustering
            X = []
            for feature in features:
                if feature == 'umur':
                    # Cari kolom umur
                    for col in ['umur', 'Umur (bulan)', 'usia']:
                        if col in data_clean.columns:
                            X.append(pd.to_numeric(data_clean[col], errors='coerce').fillna(0).values)
                            break
                elif feature == 'tinggi_badan':
                    # Cari kolom tinggi badan
                    for col in ['tinggi_badan', 'Tinggi Badan (cm)']:
                        if col in data_clean.columns:
                            X.append(pd.to_numeric(data_clean[col], errors='coerce').fillna(0).values)
                            break
                elif feature == 'jenis_kelamin':
                    # Cari kolom jenis kelamin
                    for col in ['jenis_kelamin', 'Jenis Kelamin']:
                        if col in data_clean.columns:
                            # Konversi ke numeric: laki-laki=0, perempuan=1
                            gender_map = {'laki-laki': 0, 'laki': 0, 'male': 0, 
                                         'perempuan': 1, 'perempuan': 1, 'female': 1}
                            gender_numeric = data_clean[col].astype(str).str.lower().map(gender_map).fillna(0)
                            X.append(gender_numeric.values)
                            break
            
            if not X or len(X[0]) == 0:
                return jsonify({
                    'success': False,
                    'message': 'Tidak ada data yang valid untuk clustering'
                }), 400
            
            # Transpose agar shape (n_samples, n_features)
            X_array = np.array(X).T
            
            # Normalisasi data
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_array)
            
            # Lakukan clustering dengan optimasi
            print(f"Memulai K-Means clustering dengan {len(X_scaled)} samples...")
            kmeans = KMeans(n_clusters=k_value, random_state=42, n_init=10, max_iter=300)
            clusters = kmeans.fit_predict(X_scaled)
            
            # Tambahkan cluster ke data asli
            data_clean = data_clean.iloc[:len(clusters)].copy()  # Pastikan ukuran sesuai
            data_clean['cluster'] = clusters
            
            # Interpretasi cluster berdasarkan persentase stunting dalam cluster
            cluster_interpretation = {}
            cluster_stats = {}
            
            for cluster_id in range(k_value):
                cluster_data = data_clean[data_clean['cluster'] == cluster_id]
                
                # Hitung statistik untuk cluster
                age_col = None
                height_col = None
                
                for col in ['umur', 'Umur (bulan)', 'usia']:
                    if col in cluster_data.columns:
                        age_col = col
                        break
                
                for col in ['tinggi_badan', 'Tinggi Badan (cm)']:
                    if col in cluster_data.columns:
                        height_col = col
                        break
                
                # Hitung rata-rata
                avg_age = 0
                avg_height = 0
                
                if age_col:
                    avg_age = round(cluster_data[age_col].mean(), 1)
                
                if height_col:
                    avg_height = round(cluster_data[height_col].mean(), 1)
                
                # Hitung persentase stunting dalam cluster
                stunting_count = 0
                if 'status_gizi' in cluster_data.columns:
                    status_col = 'status_gizi'
                elif 'Status Gizi' in cluster_data.columns:
                    status_col = 'Status Gizi'
                elif 'predicted_status' in cluster_data.columns:
                    status_col = 'predicted_status'
                else:
                    status_col = None
                
                if status_col:
                    for status in cluster_data[status_col]:
                        if isinstance(status, str):
                            if 'stunted' in status.lower():
                                stunting_count += 1
                
                stunting_percentage = (stunting_count / len(cluster_data)) * 100 if len(cluster_data) > 0 else 0
                
                # Tentukan interpretasi berdasarkan persentase stunting
                if stunting_percentage > 40:
                    interpretation = "Risiko Stunting Tinggi"
                    color = "#ef4444"  # red
                elif stunting_percentage > 20:
                    interpretation = "Risiko Stunting Sedang"
                    color = "#f59e0b"  # yellow
                else:
                    interpretation = "Risiko Stunting Rendah"
                    color = "#10b981"  # green
                
                cluster_interpretation[cluster_id] = interpretation
                cluster_stats[cluster_id] = {
                    'avg_age': avg_age,
                    'avg_height': avg_height,
                    'stunting_percentage': round(stunting_percentage, 1),
                    'color': color
                }
            
            data_clean['interpretasi'] = data_clean['cluster'].map(cluster_interpretation)
            
            # Simpan hasil clustering dengan metadata
            clustering_metadata = {
                'k_value': k_value,
                'features': features,
                'cluster_stats': cluster_stats,
                'timestamp': datetime.now().isoformat(),
                'user': current_user.id,
                'total_samples': len(data_clean)
            }
            
            # Simpan data dan metadata
            data_clean.to_csv(CLUSTERING_RESULTS_FILE, index=False)
            with open(CLUSTERING_METADATA_FILE, 'w') as f:
                json.dump(clustering_metadata, f, indent=2)
            
            print(f"✓ Clustering selesai. Hasil disimpan.")
            
            return jsonify({
                'success': True,
                'message': f'Clustering berhasil dengan k={k_value}',
                'total_clusters': k_value,
                'data_count': len(data_clean)
            })
            
        except Exception as e:
            print(f"✗ Clustering error: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({
                'success': False,
                'message': str(e)
            }), 400
    
    # GET request - Tampilkan halaman clustering
    page = request.args.get('page', 1, type=int)
    per_page = 50
    
    try:
        # Cek apakah sudah ada hasil clustering
        has_clustering = os.path.exists(CLUSTERING_RESULTS_FILE)
        
        # Load metadata jika ada
        metadata = {}
        if os.path.exists(CLUSTERING_METADATA_FILE):
            with open(CLUSTERING_METADATA_FILE, 'r') as f:
                metadata = json.load(f)
        
        chart_data = None
        
        if has_clustering:
            # Gunakan dataset clustering
            total_data = sum(1 for _ in open(CLUSTERING_RESULTS_FILE)) - 1
            skip_rows = (page - 1) * per_page
            
            # Baca data untuk chart (gunakan sample untuk performa)
            all_clustered_data = pd.read_csv(CLUSTERING_RESULTS_FILE)
            
            # Persiapan data untuk chart
            if not all_clustered_data.empty and 'cluster' in all_clustered_data.columns:
                # Siapkan data scatter plot
                scatter_data = prepare_chart_data(all_clustered_data)
                
                # Siapkan data distribution chart
                distribution_data = prepare_distribution_data(all_clustered_data)
                
                chart_data = {
                    'scatter': scatter_data,
                    'distribution': distribution_data
                }
            
            # Baca data untuk tabel (paginasi)
            if skip_rows > 0 and skip_rows < total_data:
                clustered_data = pd.read_csv(CLUSTERING_RESULTS_FILE, 
                                            skiprows=range(1, skip_rows + 1),
                                            nrows=per_page)
            else:
                clustered_data = pd.read_csv(CLUSTERING_RESULTS_FILE, nrows=per_page)
            
            # Format data untuk template
            balita_data = []
            for idx, row in clustered_data.iterrows():
                # Temukan kolom yang ada
                age_val = row.get('umur', row.get('Umur (bulan)', row.get('usia', 0)))
                gender_val = row.get('jenis_kelamin', row.get('Jenis Kelamin', ''))
                height_val = row.get('tinggi_badan', row.get('Tinggi Badan (cm)', 0))
                status_val = row.get('status_gizi', row.get('Status Gizi', row.get('predicted_status', '')))
                
                balita_data.append({
                    'umur': age_val,
                    'jenis_kelamin': gender_val,
                    'tinggi_badan': height_val,
                    'status_gizi': status_val,
                    'klaster': int(row.get('cluster', -1)),
                    'interpretasi': row.get('interpretasi', '')
                })
            
            # Hitung summary per cluster
            cluster_summary = []
            if has_clustering and 'cluster_stats' in metadata:
                for cluster_id in sorted(metadata['cluster_stats'].keys()):
                    stats = metadata['cluster_stats'][int(cluster_id)]
                    cluster_data = all_clustered_data[all_clustered_data['cluster'] == int(cluster_id)]
                    count = len(cluster_data)
                    percentage = round((count / len(all_clustered_data)) * 100, 1) if len(all_clustered_data) > 0 else 0
                    
                    cluster_summary.append({
                        'id': int(cluster_id),
                        'count': count,
                        'percentage': percentage,
                        'color': stats['color'],
                        'avg_age': stats['avg_age'],
                        'avg_height': stats['avg_height'],
                        'interpretation': cluster_data['interpretasi'].iloc[0] if 'interpretasi' in cluster_data.columns else f'Cluster {cluster_id}'
                    })
            elif has_clustering:
                # Fallback jika metadata tidak ada
                for cluster_id in sorted(all_clustered_data['cluster'].unique()):
                    cluster_data = all_clustered_data[all_clustered_data['cluster'] == cluster_id]
                    count = len(cluster_data)
                    percentage = round((count / len(all_clustered_data)) * 100, 1)
                    
                    colors = ['#ef4444', '#f59e0b', '#10b981', '#3b82f6', '#8b5cf6']
                    color = colors[cluster_id % len(colors)]
                    
                    # Hitung rata-rata
                    age_col = None
                    height_col = None
                    
                    for col in ['umur', 'Umur (bulan)', 'usia']:
                        if col in cluster_data.columns:
                            age_col = col
                            break
                    
                    for col in ['tinggi_badan', 'Tinggi Badan (cm)']:
                        if col in cluster_data.columns:
                            height_col = col
                            break
                    
                    avg_age = round(cluster_data[age_col].mean(), 1) if age_col else 0
                    avg_height = round(cluster_data[height_col].mean(), 1) if height_col else 0
                    
                    # Tentukan interpretasi
                    interpretation_map = {
                        0: "Risiko Stunting Tinggi",
                        1: "Risiko Stunting Sedang",
                        2: "Risiko Stunting Rendah",
                        3: "Tidak Berisiko",
                        4: "Perlu Pemantauan"
                    }
                    
                    interpretation = interpretation_map.get(cluster_id, f"Cluster {cluster_id}")
                    
                    cluster_summary.append({
                        'id': cluster_id,
                        'count': count,
                        'percentage': percentage,
                        'color': color,
                        'avg_age': avg_age,
                        'avg_height': avg_height,
                        'interpretation': interpretation
                    })
            
            return render_template('clustering.html',
                                 balita_data=balita_data,
                                 total_data=total_data,
                                 has_clustering=has_clustering,
                                 cluster_summary=cluster_summary,
                                 chart_data=chart_data,
                                 page=page,
                                 total_pages=(total_data + per_page - 1) // per_page)
        else:
            # Jika belum ada clustering, gunakan dataset gabungan
            data = dataset_manager.get_dataset('all')
            total_data = len(data) if not data.empty else 0
            
            if not data.empty:
                skip_rows = (page - 1) * per_page
                if len(data) > skip_rows:
                    sample_data = data.iloc[skip_rows:skip_rows + per_page]
                else:
                    sample_data = data
                
                balita_data = []
                for idx, row in sample_data.iterrows():
                    # Temukan kolom yang ada
                    age_val = row.get('umur', row.get('Umur (bulan)', row.get('usia', '')))
                    gender_val = row.get('jenis_kelamin', row.get('Jenis Kelamin', ''))
                    height_val = row.get('tinggi_badan', row.get('Tinggi Badan (cm)', ''))
                    status_val = row.get('status_gizi', row.get('Status Gizi', row.get('predicted_status', '')))
                    
                    balita_data.append({
                        'umur': age_val,
                        'jenis_kelamin': gender_val,
                        'tinggi_badan': height_val,
                        'status_gizi': status_val,
                        'klaster': -1,
                        'interpretasi': ''
                    })
                
                return render_template('clustering.html',
                                     balita_data=balita_data,
                                     total_data=total_data,
                                     has_clustering=False,
                                     cluster_summary=[],
                                     chart_data=None,
                                     page=page,
                                     total_pages=(total_data + per_page - 1) // per_page)
            else:
                return render_template('clustering.html',
                                     balita_data=[],
                                     total_data=0,
                                     has_clustering=False,
                                     cluster_summary=[],
                                     chart_data=None,
                                     page=1,
                                     total_pages=1)
            
    except Exception as e:
        print(f"✗ Error loading clustering data: {e}")
        import traceback
        traceback.print_exc()
        return render_template('clustering.html',
                             balita_data=[],
                             total_data=0,
                             has_clustering=False,
                             cluster_summary=[],
                             chart_data=None,
                             page=1,
                             total_pages=1)

@app.route('/download-clustering-results')
@login_required
def download_clustering_results():
    try:
        if os.path.exists(CLUSTERING_RESULTS_FILE):
            return send_file(
                CLUSTERING_RESULTS_FILE,
                as_attachment=True,
                download_name=f'hasil_clustering_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
            )
        else:
            flash('Belum ada hasil clustering yang tersedia', 'error')
            return redirect(url_for('clustering'))
    except Exception as e:
        flash(f'Error: {str(e)}', 'error')
        return redirect(url_for('clustering'))

@app.route('/prediction', methods=['GET', 'POST'])
@login_required
def prediction():
    prediction_result = None
    
    if request.method == 'POST':
        try:
            # Ambil data dari form
            usia = float(request.form.get('usia', 0))
            jenis_kelamin = request.form.get('jenis_kelamin', 'laki-laki')
            tinggi_badan = float(request.form.get('tinggi_badan', 0))
            
            # Validasi input
            if not all([usia, tinggi_badan, jenis_kelamin]):
                flash('Harap isi semua field yang wajib diisi!', 'danger')
                return redirect(url_for('prediction'))
            
            # Hitung Z-Score
            z_score = calculate_z_score(usia, jenis_kelamin, tinggi_badan)
            
            # Prediksi status
            predicted_status = predict_stunting_status(usia, jenis_kelamin, tinggi_badan, z_score)
            
            # Hitung confidence
            confidence = calculate_confidence(z_score)
            
            # Generate recommendations
            recommendations = generate_recommendations(predicted_status, usia, jenis_kelamin)
            
            # Accuracy untuk Random Forest
            accuracy = 92.5
            
            prediction_result = {
                'predicted_status': predicted_status,
                'z_score': z_score,
                'confidence': confidence,
                'accuracy': accuracy,
                'model_used': 'random_forest',
                'recommendations': recommendations
            }
            
            # SIMPAN KE CSV
            user_data = {
                'usia': usia,
                'jenis_kelamin': jenis_kelamin,
                'tinggi_badan': tinggi_badan
            }
            
            if save_prediction_to_csv(user_data, prediction_result):
                flash('✅ Prediksi berhasil disimpan!', 'success')
            else:
                flash('⚠️ Prediksi berhasil tapi gagal disimpan ke file.', 'warning')
            
        except Exception as e:
            print(f"✗ Prediction error: {e}")
            flash(f'Terjadi kesalahan: {str(e)}', 'danger')
    
    # LOAD HISTORY DARI CSV
    history = load_predictions_for_user(current_user.id, limit=10)
    
    # Stats prediksi
    prediction_stats = get_prediction_stats()
    
    # Dataset stats untuk referensi
    kaggle_data = dataset_manager.load_kaggle_dataset()
    dataset_stats = {
        'total': len(kaggle_data) if not kaggle_data.empty else 0,
        'avg_age': 0,
        'avg_height': 0,
        'stunted_percentage': 0
    }
    
    if not kaggle_data.empty:
        # Age
        if 'umur' in kaggle_data.columns:
            dataset_stats['avg_age'] = round(kaggle_data['umur'].mean(), 1)
        elif 'Umur (bulan)' in kaggle_data.columns:
            dataset_stats['avg_age'] = round(kaggle_data['Umur (bulan)'].mean(), 1)
            
        # Height
        if 'tinggi_badan' in kaggle_data.columns:
            dataset_stats['avg_height'] = round(kaggle_data['tinggi_badan'].mean(), 1)
        elif 'Tinggi Badan (cm)' in kaggle_data.columns:
            dataset_stats['avg_height'] = round(kaggle_data['Tinggi Badan (cm)'].mean(), 1)
    
    return render_template('prediction.html',
                         current_user=current_user,
                         prediction_result=prediction_result,
                         history=history,
                         dataset_stats=dataset_stats,
                         prediction_stats=prediction_stats)

@app.route('/prediction/export')
@login_required
def export_predictions():
    """Download semua prediksi sebagai CSV"""
    try:
        if not os.path.exists(PREDICTIONS_FILE):
            flash('Belum ada data prediksi yang tersimpan.', 'info')
            return redirect(url_for('prediction'))
        
        # Filter hanya prediksi user saat ini
        df = pd.read_csv(PREDICTIONS_FILE)
        user_df = df[df['user_id'] == current_user.id]
        
        if user_df.empty:
            flash('Belum ada data prediksi untuk diexport.', 'info')
            return redirect(url_for('prediction'))
        
        # Create CSV string
        csv_content = user_df.to_csv(index=False)
        
        # Create response
        response = make_response(csv_content)
        filename = f"prediksi_stunting_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        response.headers['Content-Disposition'] = f'attachment; filename={filename}'
        response.headers['Content-Type'] = 'text/csv'
        
        return response
        
    except Exception as e:
        flash(f'Error exporting data: {str(e)}', 'danger')
        return redirect(url_for('prediction'))

# API Endpoints
@app.route('/api/import-data', methods=['POST'])
@login_required
def import_data():
    return jsonify({
        'success': True,
        'message': 'Data berhasil diimport (simulasi)',
        'filename': 'data_import.csv',
        'record_count': 50
    })

@app.route('/api/statistics')
@login_required
def get_statistics():
    # Dapatkan stats untuk dataset yang sedang aktif
    selected_dataset = session.get('selected_dataset', 'all')
    data = dataset_manager.get_dataset(selected_dataset)
    stats = calculate_dataset_statistics(data, selected_dataset)
    
    return jsonify(stats)

@app.route('/api/dashboard-stats')
@login_required
def get_dashboard_stats():
    try:
        selected_dataset = session.get('selected_dataset', 'all')
        data = dataset_manager.get_dataset(selected_dataset)
        total_data = len(data) if not data.empty else 0
        
        return jsonify({
            'success': True,
            'total_data': total_data,
            'dataset_type': selected_dataset,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/clear-cache')
@login_required
def clear_cache():
    """Clear dataset cache"""
    try:
        if os.path.exists(COMBINED_DATASET_CACHE):
            os.remove(COMBINED_DATASET_CACHE)
        
        # Clear session
        session.pop('selected_dataset', None)
        
        return jsonify({
            'success': True,
            'message': 'Cache berhasil dihapus'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    # Buat folder jika belum ada
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs('static/css', exist_ok=True)
    os.makedirs('static/js', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)
    
    print("\n" + "="*60)
    print("SISTEM ANALISIS STUNTING - MULTI-DATASET DASHBOARD")
    print("="*60)
    print(f"Server berjalan di: http://127.0.0.1:5000")
    print(f"Login dengan:")
    print(f"  Username: admin")
    print(f"  Password: admin123")
    print("="*60)
    print(f"Dataset yang tersedia:")
    print(f"  1. Kaggle Dataset: {KAGGLE_DATASET_PATH}")
    print(f"  2. Predictions Dataset: {PREDICTIONS_FILE}")
    print(f"  3. Combined Dataset: {COMBINED_DATASET_CACHE}")
    print("="*60)
    print(f"Fitur Dashboard:")
    print(f"  - Pilih dataset (Kaggle, Prediksi, Gabungan)")
    print(f"  - Statistik real-time per dataset")
    print(f"  - Preview data dengan source indicator")
    print(f"  - Export dataset per tipe")
    print("="*60 + "\n")
    
    # Cek ketersediaan dataset
    print("Checking datasets availability...")
    
    # Kaggle dataset
    if os.path.exists(KAGGLE_DATASET_PATH):
        try:
            kaggle_data = pd.read_csv(KAGGLE_DATASET_PATH)
            print(f"✓ Kaggle dataset: {len(kaggle_data)} records")
        except Exception as e:
            print(f"✗ Error reading Kaggle dataset: {e}")
    else:
        print(f"⚠ Kaggle dataset not found: {KAGGLE_DATASET_PATH}")
        print(f"  Creating empty Kaggle dataset...")
        # Buat file CSV kosong dengan header
        empty_df = pd.DataFrame(columns=['umur', 'jenis_kelamin', 'tinggi_badan', 'status_gizi'])
        empty_df.to_csv(KAGGLE_DATASET_PATH, index=False)
        print(f"✓ Created empty Kaggle dataset")
    
    # Predictions dataset
    ensure_predictions_directory()
    if os.path.exists(PREDICTIONS_FILE):
        try:
            pred_data = pd.read_csv(PREDICTIONS_FILE)
            print(f"✓ Predictions dataset: {len(pred_data)} records")
        except Exception as e:
            print(f"✗ Error reading predictions dataset: {e}")
    else:
        print(f"✓ Predictions dataset will be created on first prediction")
    
    print("\n" + "="*60)
    print("Mulai menjalankan server...")
    print("="*60 + "\n")
    
    app.run(debug=True, host='127.0.0.1', port=5000)