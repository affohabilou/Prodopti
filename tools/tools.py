import pandas as pd
from pypdf2 import PdfReader

def analyser_donnees_csv(fichier_csv, query):
    """
    Analyse un CSV de production avec Pandas.
    Ex: query = "stats" pour descriptives, "anomalies" pour détections basiques.
    """
    try:
        df = pd.read_csv(fichier_csv)
        if "stats" in query.lower():
            return df.describe().to_string()
        elif "anomalies" in query.lower():
            # Détection simple : temps d'arrêt > 1.5 * moyenne
            anomalies = df[df['temps_arret'] > df['temps_arret'].mean() * 1.5]
            return anomalies.to_string() if not anomalies.empty else "Aucune anomalie détectée."
        else:
            return "Query non supportée. Essayez 'stats' ou 'anomalies'."
    except Exception as e:
        return f"Erreur d'analyse : {str(e)}"

def resumer_pdf(fichier_pdf):
    """
    Extrait et retourne un résumé brut du PDF (limité pour LLM).
    """
    try:
        reader = PdfReader(fichier_pdf)
        texte = ''.join([page.extract_text() for page in reader.pages if page.extract_text()])
        return texte[:4000]  # Limite pour éviter surcharge mémoire
    except Exception as e:
        return f"Erreur de lecture PDF : {str(e)}"

def optimiser_processus(description_probleme):
    """
    Suggestions basiques d'optimisation basées sur règles.
    """
    suggestions = []
    if "arret" in description_probleme.lower() or "panne" in description_probleme.lower():
        suggestions.append("Vérifier la maintenance préventive. Priorité : Haute.")
    if "rendement bas" in description_probleme.lower():
        suggestions.append("Optimiser le flux de production (ex: lean methods).")
    return "\n".join(suggestions) or "Aucune suggestion spécifique. Fournissez plus de détails."