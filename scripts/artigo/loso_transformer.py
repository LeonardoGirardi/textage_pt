"""
scripts/artigo/loso_transformer.py

Leave-one-source-out (LOSO) no transformer, com o mesmo protocolo do LOSO
dos modelos clássicos (scripts/artigo/avaliar_dataset_oficial.py): para cada
fonte, treina sem ela e mede o acerto na validação dessa fonte.

Treino: mesmos hiperparâmetros de src/modeling/train_transformer_local.py,
com 1 época por rodada. No treino completo na v2 (27/09/2026) a melhor
época na validação foi a 1ª (F1 macro 0,893 / 0,891 / 0,890 nas épocas
1–3, com o loss de validação subindo de 0,256 para 0,402).

O resultado de cada fonte é gravado assim que ela termina; se o script
parar no meio, basta rodar de novo que ele pula as fontes já feitas.

Uso (da raiz do projeto; no desktop, pelo Python do Windows com ROCm):
    python scripts/artigo/loso_transformer.py
    python scripts/artigo/loso_transformer.py --fontes PEUL-1980 "Discurso & Gramática"
    python scripts/artigo/loso_transformer.py --texto normalizado   # mesma entrada dos modelos clássicos

Gera: outputs/results/transformer_<modelo>[_normalizado]/loso.{csv,txt}
      acerto = acerto na validação da fonte que saiu (mesma métrica dos clássicos);
      acerto_balanceado = média do acerto em cada classe (só nas fontes com as duas classes)
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import src.modeling.train_transformer_local as ttl  # noqa: E402  (aplica o ajuste de torch.distributed do ROCm)
from src.fontes import FONTES_V1, TODAS_FONTES  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments  # noqa: E402

EPOCAS = 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fontes", nargs="+", default=TODAS_FONTES)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--texto", choices=["original", "normalizado"], default="original")
    a = ap.parse_args()

    t0 = time.perf_counter()
    slug = ttl.MODEL_NAME.split("/")[-1] + ("_normalizado" if a.texto == "normalizado" else "")
    out_dir = Path(f"outputs/results/transformer_{slug}")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / "loso.csv"
    feitos = pd.read_csv(csv) if csv.exists() else pd.DataFrame(columns=["fonte"])

    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    tokenizer = AutoTokenizer.from_pretrained(ttl.MODEL_NAME)

    for fonte in a.fontes:
        if fonte in set(feitos["fonte"]):
            print(f"⏭️  {fonte}: já feito", flush=True)
            continue
        tr = train[train["source"] != fonte].reset_index(drop=True)
        va = val[val["source"] == fonte].reset_index(drop=True)
        print(f"\n▶ {fonte}: treino {len(tr):,} linhas (sem a fonte), avaliação em {len(va):,} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)

        model = AutoModelForSequenceClassification.from_pretrained(ttl.MODEL_NAME, num_labels=2)
        args = TrainingArguments(
            output_dir=f"outputs/checkpoints/{slug}_loso",
            per_device_train_batch_size=a.batch,
            per_device_eval_batch_size=a.batch,
            gradient_accumulation_steps=a.grad_accum,
            learning_rate=ttl.LEARNING_RATE,
            num_train_epochs=EPOCAS,
            eval_strategy="no",
            save_strategy="no",
            fp16=ttl.torch.cuda.is_available(),
            logging_steps=50,
            report_to="none",
        )
        trainer = Trainer(model=model, args=args,
                          train_dataset=ttl.TextAgeDataset(ttl.texto_entrada(tr, a.texto), tr["underage"], tokenizer, ttl.MAX_LENGTH))
        trainer.train()

        pred = trainer.predict(ttl.TextAgeDataset(ttl.texto_entrada(va, a.texto), va["underage"], tokenizer, ttl.MAX_LENGTH))
        y_pred = pred.predictions.argmax(-1)
        y = va["underage"].astype(int).to_numpy()
        linha = {"fonte": fonte, "n_val": len(va), "pct_menor_val": y.mean(),
                 "acerto": float((y_pred == y).mean()), "pct_previsto_menor": float(y_pred.mean()),
                 "acerto_balanceado": float(balanced_accuracy_score(y, y_pred)) if 0 < y.mean() < 1 else None}
        feitos = pd.concat([feitos, pd.DataFrame([linha])], ignore_index=True)
        feitos.to_csv(csv, index=False)
        print(f"  ✅ {fonte}: LOSO = {linha['acerto']:.3f} ({time.perf_counter() - t0:.0f}s)", flush=True)
        del trainer, model
        ttl.torch.cuda.empty_cache()

    res = feitos.set_index("fonte").reindex([f for f in TODAS_FONTES if f in set(feitos["fonte"])])
    res = res.apply(pd.to_numeric)  # acerto_balanceado vazio nas fontes de uma classe só deixa a coluna como object
    originais = [f for f in FONTES_V1 if f in res.index]
    rel = [f"LOSO no transformer ({ttl.MODEL_NAME}, texto {a.texto}), {EPOCAS} época por rodada; acerto na validação da fonte "
           "que saiu do treino (mesmo protocolo de scripts/artigo/avaliar_dataset_oficial.py)", "",
           res.to_string(float_format="%.3f"), "",
           f"média nas {len(res)} fontes: {res['acerto'].mean():.3f}",
           f"média nas {len(originais)} fontes da v1: {res.loc[originais, 'acerto'].mean():.3f}"]
    (out_dir / "loso.txt").write_text("\n".join(rel), encoding="utf-8")
    print("\n" + "\n".join(rel))
    print(f"\n⏱️  Tempo total: {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
