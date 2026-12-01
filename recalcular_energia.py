"""Recalcula apenas energia e ApJ dos registros da Campanha 3.

Fonte: Tran et al., INFOCOM 2019, Eq. (8) e legenda da Fig. 1,
DOI 10.1109/INFOCOM.2019.8737464: alpha=2e-28; coeficiente efetivo=alpha/2.
f=1.5 GHz é uma hipótese homogênea do presente estudo.
Os CSVs originais são preservados; não há nova execução do treinamento.
"""
import csv
import math
from pathlib import Path

ALPHA_CMOS = 2e-28
FREQ_HZ = 1.5e9
POWER_W = (ALPHA_CMOS / 2) * FREQ_HZ**3
BASE = Path(__file__).resolve().parent


def recalculate(source, destination):
    with source.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    extra = ["apj_per_kj", "alpha_cmos", "frequency_hz", "power_per_miner_w"]
    total = 0.0
    for row in rows:
        duration, miners = float(row["time"]), int(row["miners"])
        if not math.isfinite(duration) or duration <= 0 or miners <= 0:
            raise ValueError("Tempo e número de mineradores devem ser positivos")
        energy = POWER_W * duration * miners
        total += energy
        row.update(energy_round=energy, energy_accumulated=total,
                   apj_per_kj=1000 * float(row["accuracy"]) / total,
                   alpha_cmos=ALPHA_CMOS, frequency_hz=FREQ_HZ,
                   power_per_miner_w=POWER_W)
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields + extra)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{destination.name}: {len(rows)} rodadas, {total:.8f} J, "
          f"ApJ final={float(rows[-1]['apj_per_kj']):.8f} kJ^-1")


if __name__ == "__main__":
    for protocol in ("pow", "pofl"):
        recalculate(BASE / f"metrics_{protocol}_energy.csv",
                    BASE / f"metrics_{protocol}_energy_tran2019.csv")
