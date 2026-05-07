from flask import Flask, render_template, request, redirect, url_for, send_file
import os
import traceback
from datetime import datetime
from werkzeug.utils import secure_filename
import time

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'tif'}

def allowed_file(filename):
    """Vérifie si le fichier a une extension autorisée"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def cleanup_old_files(folder, hours=24):
    """Nettoie les fichiers anciens pour libérer de l'espace"""
    try:
        now = datetime.now()
        for filename in os.listdir(folder):
            filepath = os.path.join(folder, filename)
            if os.path.isfile(filepath):
                file_time = datetime.fromtimestamp(os.path.getmtime(filepath))
                age_hours = (now - file_time).total_seconds() / 3600
                if age_hours > hours:
                    os.remove(filepath)
                    print(f"Fichier supprimé: {filepath}")
    except Exception as e:
        print(f"Erreur lors du nettoyage: {e}")

# Importer les fonctions de traitement
try:
    from processing import count_objects, export_csv, export_json, plot_distribution
except ImportError:
    # Fonctions de secours si processing.py n'est pas trouvé
    def count_objects(image_path, output_path, ground_truth=None):
        """Fonction de secours pour le comptage d'objets"""
        import cv2
        import numpy as np
        
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Image non trouvée : {image_path}")
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        white_ratio = np.sum(thresh == 255) / thresh.size
        if white_ratio > 0.5:
            thresh = cv2.bitwise_not(thresh)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
        clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        areas = [cv2.contourArea(c) for c in contours if cv2.contourArea(c) > 1]
        
        if len(areas) == 0:
            cv2.imwrite(output_path, img)
            return 0, [], {"mean":0,"min":0,"max":0}, None, []
        
        min_area = 0.1 * np.mean(areas) if areas else 10
        output = img.copy()
        object_data = []
        count = 0
        
        for c in contours:
            area = cv2.contourArea(c)
            if area >= min_area:
                count += 1
                x, y, w, h = cv2.boundingRect(c)
                cv2.rectangle(output, (x,y), (x+w, y+h), (0,255,0), 2)
                cv2.putText(output, str(count), (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                object_data.append({"id": count, "area": float(area)})
        
        cv2.imwrite(output_path, output)
        
        areas_valid = [d["area"] for d in object_data]
        stats = {
            "mean": float(np.mean(areas_valid)) if areas_valid else 0,
            "min": float(np.min(areas_valid)) if areas_valid else 0,
            "max": float(np.max(areas_valid)) if areas_valid else 0
        }
        
        precision = None
        if ground_truth is not None and ground_truth > 0:
            precision = max(0, 100 - abs(count - ground_truth)/ground_truth*100)
            precision = round(precision, 2)
        
        distribution = []
        if areas_valid:
            min_area, max_area = min(areas_valid), max(areas_valid)
            bins = 5
            bin_edges = np.linspace(min_area, max_area, bins+1)
            hist, _ = np.histogram(areas_valid, bins=bin_edges)
            
            for i in range(len(hist)):
                distribution.append({
                    "interval": f"{int(bin_edges[i])}-{int(bin_edges[i+1])}",
                    "count": int(hist[i])
                })
        
        return count, object_data, stats, precision, distribution
    
    def export_csv(object_data, csv_path):
        """Export CSV de secours"""
        import csv
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["id","area"])
            writer.writeheader()
            for obj in object_data:
                writer.writerow(obj)
    
    def export_json(object_data, json_path):
        """Export JSON de secours"""
        import json
        with open(json_path, "w") as f:
            json.dump(object_data, f, indent=4)
    
    def plot_distribution(distribution, output_path):
        """Histogramme de secours"""
        import matplotlib.pyplot as plt
        if not distribution:
            plt.figure(figsize=(6,4))
            plt.text(0.5, 0.5, "Aucun objet détecté", 
                    horizontalalignment='center', verticalalignment='center')
            plt.axis('off')
        else:
            intervals = [d["interval"] for d in distribution]
            counts = [d["count"] for d in distribution]
            
            plt.figure(figsize=(6,4))
            plt.bar(intervals, counts, color='skyblue')
            plt.xlabel("Taille des objets")
            plt.ylabel("Nombre d'objets")
            plt.title("Distribution des tailles")
            plt.tight_layout()
        
        plt.savefig(output_path)
        plt.close()

@app.route("/", methods=["GET", "POST"])
def index():
    """Page principale avec formulaire d'upload"""
    # Nettoyage périodique des fichiers anciens
    cleanup_old_files(app.config['UPLOAD_FOLDER'])
    cleanup_old_files(app.config['RESULT_FOLDER'])
    
    result_image = None
    count = None
    stats = None
    csv_path = None
    json_path = None
    precision = None
    distribution = None
    histogram_path = None
    error_message = None
    processing_time = None

    if request.method == "POST":
        try:
            # Vérifier si un fichier a été envoyé
            if 'image' not in request.files:
                error_message = "Aucun fichier sélectionné"
                return render_template("index.html", error_message=error_message)
            
            file = request.files['image']
            
            # Vérifier si un fichier a été sélectionné
            if file.filename == '':
                error_message = "Aucun fichier sélectionné"
                return render_template("index.html", error_message=error_message)
            
            # Vérifier l'extension du fichier
            if not allowed_file(file.filename):
                error_message = "Type de fichier non autorisé. Utilisez PNG, JPG, JPEG, BMP, TIFF"
                return render_template("index.html", error_message=error_message)
            
            # Sécuriser le nom du fichier
            filename = secure_filename(file.filename)
            base_name, ext = os.path.splitext(filename)
            
            # Ajouter un timestamp pour éviter les conflits
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            unique_filename = f"{base_name}_{timestamp}{ext}"
            
            # Chemins de fichiers
            input_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            output_filename = f"result_{unique_filename}"
            output_path = os.path.join(app.config['RESULT_FOLDER'], output_filename)
            
            # Sauvegarder le fichier
            file.save(input_path)
            
            # Récupérer la vérité terrain si fournie
            ground_truth = request.form.get("ground_truth")
            gt_value = None
            if ground_truth and ground_truth.strip():
                try:
                    gt_value = int(ground_truth)
                except ValueError:
                    error_message = "La vérité terrain doit être un nombre entier"
                    return render_template("index.html", error_message=error_message)
            
            start_time = time.time()
            
            # Utiliser le traitement
            count, object_data, stats, precision, distribution = count_objects(
                input_path, output_path, ground_truth=gt_value
            )
            
            processing_time = round(time.time() - start_time, 2)
            result_image = f"/{output_path}"
            
            # Générer les exports
            csv_path = os.path.join(app.config['RESULT_FOLDER'], f"data_{unique_filename}.csv")
            json_path = os.path.join(app.config['RESULT_FOLDER'], f"report_{unique_filename}.json")
            export_csv(object_data, csv_path)
            export_json(object_data, json_path)
            
            # Générer l'histogramme
            histogram_path = os.path.join(app.config['RESULT_FOLDER'], f"hist_{unique_filename}.png")
            plot_distribution(distribution, histogram_path)
            
        except Exception as e:
            error_message = f"Erreur lors du traitement de l'image: {str(e)}"
            print(f"Erreur: {traceback.format_exc()}")
    
    return render_template(
        "index.html",
        result_image=result_image,
        count=count,
        stats=stats,
        csv_path=f"/{csv_path}" if csv_path else None,
        json_path=f"/{json_path}" if json_path else None,
        precision=precision,
        distribution=distribution,
        histogram_path=f"/{histogram_path}" if histogram_path else None,
        error_message=error_message,
        processing_time=processing_time
    )

@app.route("/batch", methods=["GET", "POST"])
def batch_processing():
    """Traitement par lot de plusieurs images"""
    error_message = None
    success_message = None
    batch_results = None
    summary = None
    
    if request.method == "POST":
        try:
            # Vérifier si des fichiers ont été envoyés
            if 'images' not in request.files:
                error_message = "Aucun fichier sélectionné"
                return render_template("batch.html", error_message=error_message)
            
            files = request.files.getlist('images')
            
            # Filtrer les fichiers valides
            valid_files = []
            for file in files:
                if file and file.filename != '' and allowed_file(file.filename):
                    filename = secure_filename(file.filename)
                    valid_files.append((file, filename))
            
            if not valid_files:
                error_message = "Aucun fichier image valide trouvé"
                return render_template("batch.html", error_message=error_message)
            
            batch_results = []
            
            for file, filename in valid_files:
                try:
                    # Préparer les chemins
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    base_name, ext = os.path.splitext(filename)
                    input_filename = f"{base_name}_{timestamp}{ext}"
                    input_path = os.path.join(app.config['UPLOAD_FOLDER'], input_filename)
                    output_path = os.path.join(app.config['RESULT_FOLDER'], f"batch_result_{input_filename}")
                    
                    # Sauvegarder le fichier
                    file.save(input_path)
                    
                    # Traiter l'image
                    count, object_data, stats, precision, distribution = count_objects(
                        input_path, output_path
                    )
                    
                    batch_results.append({
                        "filename": filename,
                        "count": count,
                        "stats": stats,
                        "precision": precision,
                    })
                    
                except Exception as e:
                    print(f"Erreur sur l'image {filename}: {e}")
                    batch_results.append({
                        "filename": filename,
                        "count": 0,
                        "stats": {"mean": 0, "min": 0, "max": 0},
                        "precision": 0,
                        "error": str(e)
                    })
            
            success_message = f"{len(batch_results)} images traitées avec succès"
            
            # Générer un résumé
            if batch_results:
                total_objects = sum(r["count"] for r in batch_results)
                avg_objects = total_objects / len(batch_results) if batch_results else 0
                successful = len([r for r in batch_results if r["count"] > 0])
                
                summary = {
                    "total_images": len(batch_results),
                    "total_objects": total_objects,
                    "average_objects": round(avg_objects, 2),
                    "success_rate": round(100 * successful / len(batch_results), 1) if batch_results else 0
                }
            
        except Exception as e:
            error_message = f"Erreur lors du traitement par lot: {str(e)}"
            print(f"Erreur batch: {traceback.format_exc()}")
    
    return render_template(
        "batch.html",
        batch_results=batch_results,
        summary=summary,
        error_message=error_message,
        success_message=success_message
    )

@app.route("/stats")
def statistics():
    """Page de statistiques du système"""
    try:
        # Calculer quelques statistiques
        upload_files = [f for f in os.listdir(app.config['UPLOAD_FOLDER']) 
                       if os.path.isfile(os.path.join(app.config['UPLOAD_FOLDER'], f))]
        result_files = [f for f in os.listdir(app.config['RESULT_FOLDER']) 
                       if os.path.isfile(os.path.join(app.config['RESULT_FOLDER'], f))]
        
        upload_count = len(upload_files)
        result_count = len(result_files)
        
        # Calculer l'espace utilisé
        def get_folder_size(folder):
            total = 0
            for dirpath, dirnames, filenames in os.walk(folder):
                for f in filenames:
                    fp = os.path.join(dirpath, f)
                    total += os.path.getsize(fp)
            return total
        
        upload_size = get_folder_size(app.config['UPLOAD_FOLDER']) / (1024 * 1024)  # MB
        result_size = get_folder_size(app.config['RESULT_FOLDER']) / (1024 * 1024)   # MB
        
        return render_template(
            "stats.html",
            upload_count=upload_count,
            result_count=result_count,
            upload_size=round(upload_size, 2),
            result_size=round(result_size, 2),
            total_size=round(upload_size + result_size, 2)
        )
        
    except Exception as e:
        return render_template("500.html", error=str(e)), 500

@app.route("/clear", methods=["POST"])
def clear_files():
    """Efface les fichiers temporaires"""
    try:
        # Garder seulement les derniers fichiers
        for folder in [app.config['UPLOAD_FOLDER'], app.config['RESULT_FOLDER']]:
            cleanup_old_files(folder, hours=1)
        
        return redirect("/stats")
        
    except Exception as e:
        return f"Erreur lors du nettoyage: {str(e)}", 500

@app.route("/download/<path:filename>")
def download_file(filename):
    """Télécharger un fichier"""
    return send_file(filename, as_attachment=True)

@app.errorhandler(413)
def too_large(e):
    """Gestion des fichiers trop volumineux"""
    return "Le fichier est trop volumineux (max 16MB)", 413

@app.errorhandler(404)
def not_found(e):
    """Page 404 personnalisée"""
    return render_template("404.html"), 404

@app.errorhandler(500)
def server_error(e):
    """Gestion des erreurs serveur"""
    return render_template("500.html", error=str(e)), 500

if __name__ == "__main__":
    # Démarrage du serveur
    print("=" * 60)
    print("Démarrage du serveur de comptage d'objets")
    print(f"Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"Result folder: {app.config['RESULT_FOLDER']}")
    print("Accédez à l'application sur: http://127.0.0.1:5000")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)