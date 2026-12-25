import os

import numpy as np
import pandas as pd

from comune import TAB
from features import colonne_feature, costruisci_panel

PESI_DEFAULT = {"D": 0.35, "C": 0.15, "T": 0.10, "K": 0.30, "G": 0.10}
EPS = 0.5          # evita divisioni per zero nella copertura
K_MAX = 3.0        # oltre 3 mesi di copertura lo stock è considerato "abbondante"
G_MAX = 180.0      # età dello stock oltre 180 giorni trattata come 180
# Mesi. Un ordine deve bastare fino all'arrivo del successivo: 1 mese tra due ordini + 27 giorni di consegna media
COPERTURA_MIN, COPERTURA_MAX = 1.9, 2.5


def min_max(s: pd.Series) -> pd.Series:
    """Normalizzazione min-max; se tutti i valori sono uguali restituisce 0.5."""
    lo, hi = s.min(), s.max()
    if np.isclose(hi, lo):
        return pd.Series(0.5, index=s.index)
    return (s - lo) / (hi - lo)


def calcola_score(righe_mese: pd.DataFrame, domanda_prevista: pd.Series, pesi=None) -> pd.DataFrame:
    """
    righe_mese: righe del panel relative a un solo mese t (una per modello)
    domanda_prevista: domanda attesa in t+1, stesso indice di righe_mese
    """
    pesi = pesi or PESI_DEFAULT
    assert np.isclose(sum(pesi.values()), 1.0), "i pesi devono sommare a 1"

    r = pd.DataFrame(index=righe_mese.index)
    r["chiave_modello"] = righe_mese["chiave_modello"]
    r["D"] = domanda_prevista
    r["C"] = righe_mese["tasso_conv_3m"]
    r["T"] = righe_mese["trend_config"]
    r["stock"] = righe_mese["stock_fine_mese"]
    r["K"] = (r["stock"] / np.maximum(r["D"], EPS)).clip(upper=K_MAX)
    r["G"] = righe_mese["eta_media_stock"].clip(upper=G_MAX)

    r["score"] = (pesi["D"] * min_max(r["D"]) + pesi["C"] * min_max(r["C"])
                  + pesi["T"] * min_max(r["T"]) + pesi["K"] * (1 - min_max(r["K"]))
                  + pesi["G"] * (1 - min_max(r["G"])))

    def regola(riga):
        if riga["K"] < COPERTURA_MIN:
            return "Riassortire"
        if riga["K"] >= COPERTURA_MAX:
            return "Non acquistare"
        return "Monitorare"

    r["suggerimento"] = r.apply(regola, axis=1)
    return r.sort_values("score", ascending=False)


def main():
    panel = costruisci_panel()
    feat = colonne_feature(panel)
    ultimo = panel[panel["indice_t"] == panel["indice_t"].max()].dropna(subset=feat)

    classifica = calcola_score(ultimo, ultimo["domanda_corretta"])
    mese_suggerito = pd.Period(ultimo["mese"].iloc[0], "M") + 1
    out = classifica[["chiave_modello", "D", "stock", "K", "G", "score", "suggerimento"]].round(2)
    out.insert(0, "posizione", range(1, len(out) + 1))
    out.to_csv(TAB / "classifica_riassortimento.csv", index=False)
    out.to_latex(TAB / "classifica_riassortimento.tex", index=False, float_format="%.2f")
    if os.environ.get("AUTOFLOW_RISULTATI"):      # tabella letta dal backend di AutoFlow
        from sqlalchemy import create_engine
        dati = out.rename(columns={"chiave_modello": "modello", "D": "domanda", "K": "copertura",
                                   "G": "eta_media", "score": "punteggio"}).assign(mese=str(mese_suggerito))
        dati.to_sql("suggerimenti", create_engine(os.environ["AUTOFLOW_RISULTATI"]), index=False,
                    if_exists="replace")
    print(f"Suggerimenti di riassortimento per {mese_suggerito}:")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()