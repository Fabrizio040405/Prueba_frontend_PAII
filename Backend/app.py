from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from PIL import Image
import numpy as np
import io

app = Flask(__name__)
CORS(app) # Esto permite que el frontend hable con el backend sin errores de seguridad

print("Cargando modelo de IA... (esto puede tardar unos segundos)")
model = tf.keras.models.load_model('modelo_cancer_cervical.h5')
print("¡Modelo cargado con éxito!")

# Estas son las 5 categorías del dataset SIPAKMED
CLASES = ['Disqueratósicas', 'Koilocitóticas', 'Metaplásicas', 'Parabasales', 'Superficiales/Intermedias']

@app.route('/analizar', methods=['POST'])
def analizar_imagen():
    # Verificamos si el frontend envió una imagen
    if 'imagen' not in request.files:
        return jsonify({'error': 'No se recibió ninguna imagen'}), 400
    
    archivo = request.files['imagen']
    
    try:
        # Abrimos la imagen, la convertimos a colores RGB y la redimensionamos a 224x224
        img = Image.open(io.BytesIO(archivo.read())).convert('RGB')
        img = img.resize((224, 224))
        
        # Convertimos la imagen a una matriz matemática para TensorFlow
        img_array = tf.keras.utils.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0) # Simulamos que es un "lote" de 1 imagen
        
        # ¡La IA hace la predicción!
        predicciones = model.predict(img_array)
        
        # Obtenemos el índice del número más alto (la clase ganadora)
        indice_ganador = np.argmax(predicciones[0])
        porcentaje_confianza = float(predicciones[0][indice_ganador]) * 100
        
        return jsonify({
            'diagnostico': CLASES[indice_ganador],
            'confianza': round(porcentaje_confianza, 2)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # El servidor correrá en http://localhost:5000
    app.run(port=5000, debug=True)