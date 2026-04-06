from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)

# Konfigurasi Matplotlib agar berjalan di background thread
plt.switch_backend('Agg') 

# Load data & latih model di awal (global)
# Pastikan file CSV berada di folder yang sama
try:
    df = pd.read_csv('simplelinearregression.csv')
    X = df[['Age']]
    y = df['Premium']
    model = LinearRegression()
    model.fit(X, y)
except FileNotFoundError:
    print("Error: File simplelinearregression.csv tidak ditemukan!")
    exit()

def generate_compact_plot(predict_age=None, predict_val=None):
    # Ukuran plot lebih kecil (compact)
    plt.figure(figsize=(6, 4), dpi=100)
    plt.style.use('seaborn-v0_8-whitegrid') # Style lebih modern

    # Plot data asli
    plt.scatter(X, y, color='#4e73df', alpha=0.6, s=30, label='Data Historis')
    
    # Plot garis regresi
    plt.plot(X, model.predict(X), color='#1cc88a', linewidth=2, label='Tren Model')
    
    # Tandai titik prediksi jika ada input
    if predict_age is not None:
        plt.scatter(predict_age, predict_val, color='#e74a3b', s=80, edgecolors='white', zorder=5, label='Prediksi Anda')
        # Annotate sederhana
        plt.annotate(f"{int(predict_val)}k", (predict_age, predict_val), textcoords="offset points", xytext=(0,8), ha='center', fontsize=9, fontweight='bold')

    plt.title('Hubungan Usia vs Premi', fontsize=12)
    plt.xlabel('Usia (Tahun)', fontsize=10)
    plt.ylabel('Premi Bulanan (k IDR)', fontsize=10)
    plt.legend(fontsize=9, loc='upper left')
    plt.tight_layout() # Memastikan tidak ada bagian yang terpotong
    
    # Konversi ke Base64
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode('utf8')
    plt.close()
    return plot_url

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    age = None
    plot_url = generate_compact_plot() # Plot default

    if request.method == 'POST':
        try:
            age_raw = request.form.get('age')
            if age_raw:
                age = float(age_raw)
                # Hitung Prediksi
                pred_raw = model.predict([[age]])[0]
                prediction = max(0, pred_raw) # Memastikan tidak negatif
                # Regenerate plot dengan titik prediksi
                plot_url = generate_compact_plot(age, prediction)
        except ValueError:
            pass # Handle input bukan angka jika perlu

    return render_template('index.html', prediction=prediction, age=age, plot_url=plot_url)

if __name__ == '__main__':
    # Jalankan server
    app.run(debug=True, port=5000)