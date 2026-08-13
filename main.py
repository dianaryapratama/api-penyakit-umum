from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

print("Memuat model dan data...")
try:
    # 1. Load Model AI
    with open('model_penyakit_all.pkl', 'rb') as f:
        model = pickle.load(f)
    
    # 2. Load Daftar Kolom Gejala (Untuk mapping input React ke urutan model)
    with open('kolom_gejala.pkl', 'rb') as f:
        daftar_gejala = pickle.load(f)
        
    # 3. Load Database Obat & Penanganan
    df_obat = pd.read_csv('Master_Obat_Penyakit.csv')
    print("✅ Semua file sistem pakar berhasil dimuat!")
except Exception as e:
    print(f"❌ Error saat memuat file: {e}")

@app.route('/predict-disease', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Menerima input array gejala dari React (misal: ["gatal", "demam"])
        gejala_input = data.get('symptoms', [])
        
        if not gejala_input:
            return jsonify({'error': 'Tidak ada gejala yang dipilih.'}), 400

        # Membersihkan teks input agar formatnya cocok dengan model (huruf kecil & garis bawah)
        gejala_input = [str(sym).strip().lower().replace(' ', '_') for sym in gejala_input]

        # Membuat array kosong (berisi angka 0) sepanjang total gejala yang ada di database
        input_model = np.zeros(len(daftar_gejala))

        # Mengubah angka 0 menjadi 1 pada posisi gejala yang dialami pengguna
        for sym in gejala_input:
            if sym in daftar_gejala:
                index_gejala = daftar_gejala.index(sym)
                input_model[index_gejala] = 1

        # Lakukan Prediksi Penyakit
        prediksi_penyakit = model.predict([input_model])[0]

        # Cari solusi pengobatannya di CSV
        baris_obat = df_obat[df_obat['Disease'].str.lower() == prediksi_penyakit.lower()]
        
        solusi = []
        if not baris_obat.empty:
            # Ambil data dari kolom Precaution_1 sampai Precaution_4 jika ada
            for i in range(1, 5):
                nama_kolom = f'Precaution_{i}'
                if nama_kolom in baris_obat.columns and pd.notna(baris_obat.iloc[0][nama_kolom]):
                    teks_solusi = str(baris_obat.iloc[0][nama_kolom]).strip().capitalize()
                    if teks_solusi:
                        solusi.append(teks_solusi)

        if not solusi:
            solusi.append("Segera konsultasikan dengan dokter atau fasilitas kesehatan terdekat untuk penanganan lebih lanjut.")

        return jsonify({
            'status': 'success',
            'hasil_penyakit': prediksi_penyakit,
            'rekomendasi_penanganan': solusi
        }), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/ping', methods=['GET'])
def ping():
    return jsonify({'status': 'API Penyakit Umum Alive!'}), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)