# tools/csv_analyzer.py
import pandas as pd
import os

def analyze_production_csv(csv_path: str) -> str:
    """
    Analyse un fichier CSV de production et retourne un rapport structuré.
    """
    print(f"[LOG] Début analyse CSV : {csv_path}")
    
    if not os.path.exists(csv_path):
        return f"Erreur : fichier {csv_path} introuvable"

    try:
        df = pd.read_csv(csv_path)
        print(f"[LOG] CSV chargé - {len(df)} lignes, colonnes : {list(df.columns)}")
        
        # Calculs globaux
        total_planned = df['planned_minutes'].sum()
        total_downtime = df['downtime_minutes'].sum()
        total_pieces = df['pieces_produced'].sum()
        total_ok = df['pieces_ok'].sum()
        quality_rate = (total_ok / total_pieces * 100) if total_pieces > 0 else 0
        
        # OEE simplifié par ligne (suppose cycle théorique constant par machine)
        df['availability'] = (df['planned_minutes'] - df['downtime_minutes']) / df['planned_minutes']
        df['performance'] = (df['pieces_produced'] * df['cycle_time_theorique_sec'] / 60) / (df['planned_minutes'] - df['downtime_minutes'])
        df['quality'] = df['pieces_ok'] / df['pieces_produced']
        df['oee'] = df['availability'] * df['performance'] * df['quality'] * 100
        
        avg_oee = df['oee'].mean()
        worst_oee_row = df.loc[df['oee'].idxmin()]
        
        # Rapport texte
        report = f"""
=== Rapport d'analyse production ===
Fichier : {os.path.basename(csv_path)}
Lignes analysées : {len(df)}

Métriques globales :
- Temps planifié total     : {total_planned} min
- Arrêts imprévus totaux   : {total_downtime} min
- Pièces lancées           : {total_pieces}
- Pièces OK                : {total_ok} ({quality_rate:.1f}%)
- OEE moyen                : {avg_oee:.1f}%

Machine la plus faible :
- Shift : {worst_oee_row['timestamp']} - {worst_oee_row['shift']}
- OEE   : {worst_oee_row['oee']:.1f}%
- Disponibilité : {worst_oee_row['availability']*100:.1f}%
- Performance   : {worst_oee_row['performance']*100:.1f}%
- Qualité       : {worst_oee_row['quality']*100:.1f}%

Détail par shift (OEE) :
""" + df[['timestamp', 'machine_id', 'shift', 'oee']].to_string(index=False)
        
        print("[LOG] Analyse terminée avec succès")
        return report
    
    except Exception as e:
        print(f"[ERREUR] Problème lors de l'analyse : {str(e)}")
        return f"Erreur pendant l'analyse : {str(e)}"