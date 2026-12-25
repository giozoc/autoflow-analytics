"""
Robustezza rispetto al seme casuale: ripete simulazione, previsione e valutazione dello scoring
con più seed e riassume i risultati (media, deviazione standard, test di Wilcoxon appaiato con correzione di Holm).

Uso, dalla radice del progetto:  PYTHONPATH=src python src/multi_seed.py [--seeds 30] [--primo-seme 201]
Ogni seed lavora in una cartella temporanea: i dati e gli output del progetto non vengono toccati,
tranne output/tabelle/multi_seed*.csv.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml
from scipy.stats import wilcoxon

RADICE = Path(__file__).resolve().parent.parent
SCORE, ABL_RF, ABL_MA3 = "Score completo", "Ablazione (D = RF)", "Ablazione (D = MA3)"
B1, B2 = "B1: vendite ultimi 3 mesi", "B2: stock più basso"


def esegui_seed(seed: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copytree(RADICE / "src", tmp / "src", ignore=shutil.ignore_patterns("__pycache__"))
        cfg = yaml.safe_load((RADICE / "config/parametri.yaml").read_text(encoding="utf-8"))
        cfg["seed"] = seed
        (tmp / "config").mkdir()
        (tmp / "config/parametri.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        for script in ("genera_dataset.py", "modelli.py", "valutazione.py"):
            subprocess.run([sys.executable, f"src/{script}"], cwd=tmp, check=True, capture_output=True,
                           env={**os.environ, "PYTHONPATH": "src"})

        riga = {"seed": seed}
        m = pd.read_csv(tmp / "output/tabelle/metriche_previsione.csv").set_index("modello")
        riga.update({f"{mod} {col}": m.loc[mod, col] for mod in m.index for col in m.columns})
        v = pd.read_csv(tmp / "output/tabelle/valutazione_scoring.csv").set_index("strategia")
        riga.update({f"{s} {col}": v.loc[s, col] for s in v.index for col in v.columns})
        p = pd.read_csv(tmp / "data/processed/predizioni_test.csv")
        # quota di modelli con fabbisogno positivo = Precision@3 attesa da una scelta casuale
        riga["quota_rilevanti"] = (p["gt_domanda_t1"] > p["stock_fine_mese"]).mean()
        return riga


def test_appaiato(df: pd.DataFrame, a: str, b: str) -> dict:
    # nove decimali: toglie solo il rumore numerico, che darebbe ranghi diversi a differenze uguali
    diff = (df[a] - df[b]).round(9)
    return {"primo": a, "secondo": b, "differenza_media": diff.mean(), "p": wilcoxon(diff).pvalue}


def holm(p: pd.Series) -> pd.Series:
    """Correzione di Holm: p ordinati per (n - rango), resi non decrescenti e limitati a 1."""
    ordinati = p.sort_values()
    corretti = (ordinati * range(len(p), 0, -1)).cummax().clip(upper=1)
    return corretti.reindex(p.index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--primo-seme", type=int, default=0, help="0 = i 30 semi della tesi")
    arg = parser.parse_args()
    n, primo = arg.seeds, arg.primo_seme
    seeds = list(range(primo, primo + n)) if primo else sorted({42, *range(1, n)})
    suffisso = f"_{primo}" if primo else ""
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        df = pd.DataFrame(pool.map(esegui_seed, seeds)).set_index("seed")

    tab = RADICE / "output/tabelle"
    df.to_csv(tab / f"multi_seed{suffisso}.csv")
    sintesi = df.agg(["mean", "std", "min", "max"]).T.round(3)
    sintesi.to_csv(tab / f"multi_seed_sintesi{suffisso}.csv")
    print(sintesi.to_string())

    confronti = [(f"{a} {m}", f"{b} {m}") for m in ("MAE_vendite", "MAE_domanda_reale")
                 for a, b in (("RandomForest", "Baseline_MA3"), ("Ridge", "Baseline_MA3"), ("RandomForest", "Ridge"))]
    confronti += [(f"DomandaCorretta MAE_domanda_reale", f"{b} MAE_domanda_reale") for b in ("RandomForest", "Baseline_MA3")]
    confronti += [(f"{SCORE} {m}", f"{b} {m}") for b in (ABL_RF, ABL_MA3, B1, B2) for m in ("spearman", "precision_at_3")]
    test = pd.DataFrame([test_appaiato(df, a, b) for a, b in confronti])
    test["p_holm"] = holm(test["p"])
    test.to_csv(tab / f"multi_seed_confronti{suffisso}.csv", index=False)
    print("\nTest di Wilcoxon appaiato sui seed, con correzione di Holm:")
    print(test.to_string(index=False, float_format="%.4f"))

    # Confronto aggiuntivo, fuori dalla famiglia corretta con Holm
    a, caso = f"{SCORE} precision_at_3", "quota_rilevanti"
    t = test_appaiato(df, a, caso)
    print(f"\n{a} - scelta casuale: {t['differenza_media']:+.3f} (p = {t['p']:.2g}); "
          f"superiore in {int((df[a] > df[caso]).sum())} dataset su {len(df)}")


if __name__ == "__main__":
    main()
