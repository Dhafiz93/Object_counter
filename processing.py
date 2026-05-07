import cv2
import numpy as np
import os
import csv
import json
import matplotlib.pyplot as plt
import datetime
import warnings
warnings.filterwarnings('ignore')

def count_objects(image_path, output_path, ground_truth=None):
    """
    Compte les objets, calcule stats, distribution, précision, et sauvegarde l'image annotée.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Image non trouvée : {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)

    # Seuillage Otsu
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Inversion si nécessaire
    white_ratio = np.sum(thresh == 255) / thresh.size
    if white_ratio > 0.5:
        thresh = cv2.bitwise_not(thresh)

    # Morphologie
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Contours
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = [cv2.contourArea(c) for c in contours if cv2.contourArea(c) > 1]

    if len(areas) == 0:
        cv2.imwrite(output_path, img)
        return 0, [], {"mean":0,"min":0,"max":0}, None, []

    min_area = 0.1 * np.mean(areas)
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

    # Statistiques
    areas_valid = [d["area"] for d in object_data]
    stats = {
        "mean": float(np.mean(areas_valid)),
        "min": float(np.min(areas_valid)),
        "max": float(np.max(areas_valid))
    }

    # Précision
    precision = None
    if ground_truth is not None and ground_truth > 0:
        precision = max(0, 100 - abs(count - ground_truth)/ground_truth*100)
        precision = round(precision, 2)

    # Distribution tailles
    distribution = size_distribution(object_data, bins=5)

    return count, object_data, stats, precision, distribution

# Distribution par taille
def size_distribution(object_data, bins=5):
    """Version simplifiée pour compatibilité"""
    areas = [d["area"] for d in object_data]
    if not areas:
        return []

    min_area, max_area = min(areas), max(areas)
    bin_edges = np.linspace(min_area, max_area, bins+1)
    hist, _ = np.histogram(areas, bins=bin_edges)

    distribution = []
    for i in range(len(hist)):
        distribution.append({
            "interval": f"{int(bin_edges[i])}-{int(bin_edges[i+1])}",
            "count": int(hist[i])
        })
    return distribution

# Histogramme graphique
def plot_distribution(distribution, output_path):
    """Version simplifiée pour compatibilité"""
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

# Export CSV
def export_csv(object_data, csv_path):
    """Version simplifiée pour compatibilité"""
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id","area"])
        writer.writeheader()
        for obj in object_data:
            writer.writerow(obj)

# Export JSON
def export_json(object_data, json_path):
    """Version simplifiée pour compatibilité"""
    with open(json_path, "w") as f:
        json.dump(object_data, f, indent=4)

# Fonction pour générer un rapport complet
def generate_report(count, stats, precision, output_folder, filename_base):
    """Génère un rapport texte"""
    report = f"""RAPPORT D'ANALYSE D'IMAGE
{'='*50}

Nombre d'objets détectés: {count}

Statistiques:
- Surface moyenne: {stats.get('mean', 0):.2f} px²
- Surface minimale: {stats.get('min', 0):.2f} px²
- Surface maximale: {stats.get('max', 0):.2f} px²
{f"- Précision: {precision}%" if precision else ""}

Généré le: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    report_path = os.path.join(output_folder, f"report_{filename_base}.txt")
    with open(report_path, "w", encoding='utf-8') as f:
        f.write(report)
    
    return report_path