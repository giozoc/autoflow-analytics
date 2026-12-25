"""
Ciclo chiuso: gli ordini mensili seguono i suggerimenti dello scoring invece della regola del gestore.
Per ogni modello classificato Riassortire si ordina fino a COPERTURA_MIN mesi di domanda corretta,
contando nella posizione anche i veicoli in arrivo. Confronto con il gestore sugli stessi semi.

Uso, dalla radice del progetto:  PYTHONPATH=src python src/ciclo_chiuso.py [--primo-seme 201] [--senza-errore]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta

import pandas as pd
import yaml
from scipy.stats import wilcoxon

import features
from comune import TAB
from genera_dataset import Generatore, chiave_mese, mese_successivo
from scoring import COPERTURA_MIN, EPS

AVVIO = date(2025, 9, 1)                  # il primo anno serve a raccogliere lo storico
DA, A = date(2025, 10, 1), date(2026, 9, 1)   # periodo misurato: 11 mesi, dopo i primi arrivi
METRICHE = ["vendite_perse", "vendite", "stock_medio", "capitale_medio"]


class GeneratoreGuidato(Generatore):
    """Come il simulatore, ma da AVVIO in poi gli ordini sono decisi dal sistema."""

    def domanda_corretta(self) -> list:
        nomi = ["veicoli", "configurazioni", "proposte", "fatture", "storico_stati"]
        t = {n: pd.DataFrame(getattr(self, n)) for n in nomi}
        v = t["veicoli"]
        v["chiave_modello"] = v["marca"] + " " + v["modello"].astype(str) + " " + v["alimentazione"]
        for nome, col in [("veicoli", "data_inserimento"), ("configurazioni", "data_creazione"),
                          ("proposte", "data_creazione"), ("fatture", "data_emissione")]:
            t[nome][col] = pd.to_datetime(t[nome][col])
        panel = features.costruisci_panel(t)
        ultimo = panel[panel["indice_t"] == panel["indice_t"].max()].set_index("chiave_modello")
        return [ultimo.loc[f"{m['marca']} {m['modello']} {m['alimentazione']}", "domanda_corretta"]
                for m in self.catalogo]

    def evento_inizio_mese(self, giorno: date):
        if giorno < AVVIO:
            return super().evento_inizio_mese(giorno)
        r = self.cfg["riassortimento"]
        giorni_mese = (mese_successivo(giorno) - giorno).days
        for m, domanda in enumerate(self.domanda_corretta()):
            non_visibili = sum(1 for v in self.veicoli if v["_m"] == m and v["stato"] == "NON_VISIBILE")
            posizione = len(self.disponibili[m]) + non_visibili + self.in_transito[m]
            qta = 0
            if posizione / max(domanda, EPS) < COPERTURA_MIN:                      # Riassortire
                qta = max(0, round(COPERTURA_MIN * domanda - posizione))
            for _ in range(qta):
                lt = int(self.rng.integers(r["lead_time_min_giorni"], r["lead_time_max_giorni"] + 1))
                self.in_transito[m] += 1
                self.pianifica(giorno + timedelta(days=lt), self.ARRIVO, m=m)
            n = int(self.rng.poisson(self.lambda_config(m, giorno)))
            self.gt[(m, chiave_mese(giorno))]["tentativi_config"] += n
            for _ in range(n):
                self.pianifica(giorno + timedelta(days=int(self.rng.integers(0, giorni_mese))),
                               self.TENTATIVO_CONFIG, m=m)
        self.pianifica(mese_successivo(giorno), self.INIZIO_MESE)


def misura(prova: tuple) -> dict:
    seme, politica, senza_errore = prova
    with open("config/parametri.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["seed"] = seme
    if senza_errore:                          # il gestore ordina la quantità esatta, come il sistema
        cfg["riassortimento"]["rumore_ordine_sigma"] = 0.0
    g = (GeneratoreGuidato if politica == "sistema" else Generatore)(cfg)
    g.esegui()

    mesi = {str(m) for m in pd.period_range(DA, A - timedelta(days=1), freq="M")}
    venduto = {g.configurazioni[g.proposte[f["proposta_id"] - 1]["configurazione_id"] - 1]["veicolo_id"]:
               date.fromisoformat(f["data_emissione"]) for f in g.fatture}
    unita = valore = 0
    for v in g.veicoli:
        entrata = max(date.fromisoformat(v["data_inserimento"][:10]), DA)
        giorni = max(0, (min(venduto.get(v["id"], A), A) - entrata).days)
        unita += giorni
        valore += giorni * v["prezzo_base"]
    durata = (A - DA).days
    return {"seme": seme, "politica": politica,
            "vendite_perse": sum(int(d["vendite_perse"]) for (_, m), d in g.gt.items() if m in mesi),
            "vendite": sum(f["data_emissione"][:7] in mesi for f in g.fatture),
            "stock_medio": unita / durata, "capitale_medio": valore / durata}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--primo-seme", type=int, default=0, help="0 = i 30 semi della tesi")
    parser.add_argument("--senza-errore", action="store_true",
                        help="azzera l'errore casuale sulle quantità ordinate dal gestore")
    arg = parser.parse_args()
    primo = arg.primo_seme
    semi = list(range(primo, primo + 30)) if primo else sorted({42, *range(1, 30)})
    with ProcessPoolExecutor() as pool:
        df = pd.DataFrame(pool.map(misura, [(s, p, arg.senza_errore) for s in semi for p in ("gestore", "sistema")]))
    suffisso = (f"_{primo}" if primo else "") + ("_senza_errore" if arg.senza_errore else "")
    df.to_csv(TAB / f"ciclo_chiuso{suffisso}.csv", index=False)

    righe = []
    for c in METRICHE:
        w = df.pivot(index="seme", columns="politica", values=c)
        diff = (w["sistema"] - w["gestore"]).round(9)
        righe.append({"metrica": c, "gestore": w["gestore"].mean(), "sd_gestore": w["gestore"].std(),
                      "sistema": w["sistema"].mean(), "sd_sistema": w["sistema"].std(),
                      "variazione_%": 100 * diff.mean() / w["gestore"].mean(),
                      "p": wilcoxon(diff).pvalue, "semi_in_calo": int((diff < 0).sum())})
    sintesi = pd.DataFrame(righe)
    p = sintesi["p"].sort_values()
    sintesi["p_holm"] = (p * range(len(p), 0, -1)).cummax().clip(upper=1)
    sintesi.to_csv(TAB / f"ciclo_chiuso_sintesi{suffisso}.csv", index=False)
    print(sintesi.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
