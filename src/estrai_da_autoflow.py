"""
Estrazione in sola lettura dal database di AutoFlow verso i CSV usati dalla pipeline.

Uso, dalla radice del progetto:
  AUTOFLOW_DB="mysql+pymysql://analytics:PASSWORD@localhost:3306/autoflow" PYTHONPATH=src \
      python src/estrai_da_autoflow.py
Poi eseguire la pipeline con AUTOFLOW_DATI=data/autoflow.
"""
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

OUT = Path("data/autoflow")
QUERY = {
    "clienti": "SELECT id FROM clienti",
    "addetti_vendite": "SELECT id, nome, cognome, matricola FROM addetti_vendite",
    "veicoli": "SELECT id, marca, modello, alimentazione, prezzo_base, stato, visibile_al_pubblico, "
               "data_inserimento FROM veicoli",
    "optional_accessori": "SELECT id, codice, nome, prezzo FROM optional",
    "configurazioni": "SELECT id, cliente_id, veicolo_id, prezzo_base, prezzo_totale, data_creazione "
                      "FROM configurazioni",
    "configurazioni_optional": "SELECT configurazione_id, optional_id FROM configurazioni_optional",
    "proposte": "SELECT id, cliente_id, addetto_vendite_id AS addetto_id, configurazione_id, prezzo_proposta, "
                "stato, data_creazione, data_scadenza FROM proposte",
    "fatture": "SELECT id, numero_fattura, data_emissione, cliente_id, proposta_id, importo_totale, "
               "data_pagamento FROM fatture",
    # una riga per veicolo e giorno: vale l'ultimo stato della giornata
    "storico_stati": "SELECT veicolo_id, stato, data FROM storico_stati_veicolo ORDER BY veicolo_id, data",
}


def main():
    engine = create_engine(os.environ["AUTOFLOW_DB"])
    OUT.mkdir(parents=True, exist_ok=True)
    with engine.connect() as c:
        for nome, sql in QUERY.items():
            df = pd.read_sql(text(sql), c)
            if nome == "storico_stati":
                df["data"] = pd.to_datetime(df["data"]).dt.strftime("%Y-%m-%d")
            df.to_csv(OUT / f"{nome}.csv", index=False)
            print(f"  {nome:<25} {len(df):>6} righe")


if __name__ == "__main__":
    main()
