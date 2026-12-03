"""
src/modeling/train_transformer_local.py

Fine-tuning de transformer (BERTimbau ou mDeBERTa) rodando LOCAL, pra
quando tem GPU NVIDIA disponível (CUDA nativo, sem a dor de cabeça de
compatibilidade que tivemos tentando ROCm/AMD — ver notebooks/
finetune_transformer_colab.ipynb pro relato disso). Pensado pro notebook
com RTX 3050 4GB — por isso o batch por GPU é pequeno (8) com gradient
accumulation (4 passos) pra manter o batch EFETIVO em 32, igual ao
configs/config.yaml. Ajuste BATCH_SIZE/GRAD_ACCUM se sua GPU aguentar
mais ou menos.

Roda igual ao src/modeling/train_baseline.py em espírito: script
isolado, não mexe no resto do pipeline, fácil de rodar de novo ou
descartar.

Pré-requisitos:
    pip install torch              # build padrão já traz CUDA
    pip install transformers accelerate

Uso:
    python scripts/exploratorio/check_gpu.py                 # confirma que a GPU aparece antes
    python src/modeling/train_transformer_local.py                          # smoke test
    python src/modeling/train_transformer_local.py --completo               # treino completo
    python src/modeling/train_transformer_local.py --completo --batch 16 --grad-accum 2   # GPU de 8 GB

Lê: data/final/textage_pt_{train,val,test}.csv (rodar da raiz do projeto)
Gera: outputs/results/transformer_<modelo>/relatorio[_smoke].txt,
      historico_treino[_smoke].json e predicoes_teste[_smoke].csv (fonte, rótulo, previsão e probabilidade de menor)
"""

import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset

# O PyTorch ROCm do Windows (RX 7600) vem sem torch.distributed, mas o Trainer
# e o accelerate importam torch.distributed.tensor.DTensor só pra checar se o
# modelo tem parâmetros distribuídos. Sem distributed não existe DTensor, então
# um módulo vazio no lugar faz a checagem dar "não" e o treino segue normal.
if not torch.distributed.is_available():
    _stub = types.ModuleType("torch.distributed.tensor")
    _stub.DTensor = type("DTensor", (), {})
    sys.modules["torch.distributed.tensor"] = sys.modules["torch.distributed._tensor"] = _stub
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

# ==== CONFIG — mude aqui pra trocar de modelo ou de escala ====
MODEL_NAME = "neuralmind/bert-base-portuguese-cased"  # BERTimbau. mDeBERTa: "microsoft/mdeberta-v3-base"
MAX_LENGTH = 128
BATCH_SIZE = 8            # por GPU — pequeno de propósito pra caber em 4GB VRAM
GRAD_ACCUM_STEPS = 4      # 8 x 4 = 32, batch efetivo igual ao config.yaml
LEARNING_RATE = 2e-5
EPOCHS = 3                # só com --epocas-fixas; o padrão é early stopping
MAX_EPOCHS = 10           # early stopping: teto de épocas
PATIENCE = 2              # para se o F1 macro da validação não melhorar por 2 épocas seguidas

SMOKE_TEST = True          # True = valida o pipeline rápido antes do treino completo
SMOKE_TRAIN_N = 2000
SMOKE_VAL_N = 500
SMOKE_EPOCHS = 1


def texto_entrada(df: pd.DataFrame, texto: str) -> pd.Series:
    """
    "original": coluna "text" (com pontuação e maiúsculas).
    "normalizado": a mesma entrada dos modelos clássicos — "text_model" (sem pontuação) em minúsculas, como o
    TfidfVectorizer faz por padrão. Tira a convenção de transcrição de cada fonte (ex.: PEUL transcrito com
    maiúsculas e pontuação, C-ORAL e SP2010 sem nenhuma), que é uma pista da fonte e não da idade.
    """
    return df["text"] if texto == "original" else df["text_model"].astype(str).str.lower()


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


class TextAgeDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.encodings = tokenizer(
            list(texts.astype(str)), truncation=True, padding="max_length", max_length=max_length
        )
        self.labels = list(labels.astype(int))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "f1_menor": f1_score(labels, preds, pos_label=1),
    }


def main():
    global SMOKE_TEST, BATCH_SIZE, GRAD_ACCUM_STEPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--completo", action="store_true", help="treino completo (desliga o SMOKE_TEST)")
    ap.add_argument("--batch", type=int, default=BATCH_SIZE)
    ap.add_argument("--grad-accum", type=int, default=GRAD_ACCUM_STEPS)
    ap.add_argument("--texto", choices=["original", "normalizado"], default="original",
                    help="normalizado = text_model em minúsculas (mesma entrada dos modelos clássicos)")
    ap.add_argument("--epocas-fixas", type=int, default=None,
                    help="número fixo de épocas, sem early stopping (ex.: 3, como até 27/09/2026)")
    a = ap.parse_args()
    SMOKE_TEST = SMOKE_TEST and not a.completo
    BATCH_SIZE, GRAD_ACCUM_STEPS = a.batch, a.grad_accum
    t0 = time.perf_counter()

    print(f"GPU disponível: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Dispositivo: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️  Nenhuma GPU detectada — isso vai ser MUITO lento em CPU. Rode")
        print("   scripts/exploratorio/check_gpu.py primeiro pra diagnosticar antes de continuar.")

    print("\n📂 Carregando splits...")
    train = pd.read_csv("data/final/textage_pt_train.csv", low_memory=False)
    val = pd.read_csv("data/final/textage_pt_val.csv", low_memory=False)
    test = pd.read_csv("data/final/textage_pt_test.csv", low_memory=False)

    if SMOKE_TEST:
        train = train.sample(min(SMOKE_TRAIN_N, len(train)), random_state=42).reset_index(drop=True)
        val = val.sample(min(SMOKE_VAL_N, len(val)), random_state=42).reset_index(drop=True)
        epochs_rodar = SMOKE_EPOCHS
        print(f"⚡ SMOKE_TEST ativo — treino reduzido a {len(train):,} linhas, val a {len(val):,}, {epochs_rodar} época")
    else:
        epochs_rodar = a.epocas_fixas or MAX_EPOCHS

    print(f"train: {len(train):,} | val: {len(val):,} | test: {len(test):,}")

    print(f"\n🔤 Tokenizando com {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Usa a coluna "text" (natural, com pontuação) — não "text_model" (só
    # tokens, usada no baseline TF-IDF). Decisão de arquitetura já tomada:
    # transformers têm tokenizador próprio e funcionam melhor sem essa
    # limpeza extra.
    train_ds = TextAgeDataset(texto_entrada(train, a.texto), train["underage"], tokenizer, MAX_LENGTH)
    val_ds = TextAgeDataset(texto_entrada(val, a.texto), val["underage"], tokenizer, MAX_LENGTH)
    test_ds = TextAgeDataset(texto_entrada(test, a.texto), test["underage"], tokenizer, MAX_LENGTH)

    print("\n🧠 Carregando modelo...")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    model_slug = MODEL_NAME.split("/")[-1] + ("_normalizado" if a.texto == "normalizado" else "")
    run_name = f"{model_slug}{'_smoke' if SMOKE_TEST else ''}"

    args = TrainingArguments(
        output_dir=f"outputs/checkpoints/{run_name}",
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=LEARNING_RATE,
        num_train_epochs=epochs_rodar,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        fp16=torch.cuda.is_available(),
        logging_steps=10,  # denso o bastante p/ curva de loss (scripts/exploratorio/gerar_graficos.py)
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        # Número de épocas escolhido pela validação: para quando o F1 macro não
        # melhora por PATIENCE épocas e volta para a melhor (load_best_model_at_end).
        callbacks=[] if (SMOKE_TEST or a.epocas_fixas) else [EarlyStoppingCallback(early_stopping_patience=PATIENCE)],
    )

    print("\n🚀 Treinando...")
    trainer.train()
    # histórico de loss/métricas por passo (curva em scripts/exploratorio/gerar_graficos.py), antes da avaliação final — o
    # checkpoint guardado é o da melhor época, e o trainer_state dele não tem as épocas seguintes
    historico = [h for h in trainer.state.log_history if "loss" in h or "eval_loss" in h]

    print("\n📊 Avaliando...")
    val_metrics = trainer.evaluate(val_ds)
    pred_teste = trainer.predict(test_ds, metric_key_prefix="test")
    test_metrics = pred_teste.metrics
    logits = pred_teste.predictions
    prob_menor = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1)[:, 1].numpy()
    preds_df = pd.DataFrame({"source": test["source"], "underage": test["underage"].astype(int),
                             "pred": logits.argmax(-1), "prob_menor": prob_menor})
    por_fonte = (preds_df["pred"] == preds_df["underage"]).groupby(preds_df["source"]).mean()

    val_por_epoca = [(h["epoch"], h["eval_f1_macro"]) for h in trainer.state.log_history if "eval_f1_macro" in h]
    melhor_epoca = max(val_por_epoca, key=lambda x: x[1])[0] if val_por_epoca else None
    parada = ("épocas fixas" if (SMOKE_TEST or a.epocas_fixas)
              else f"early stopping (máx. {MAX_EPOCHS}, paciência {PATIENCE})")
    report = [
        f"Fine-tuning: {MODEL_NAME}" + (" (SMOKE TEST — subconjunto pequeno, só validação de pipeline)" if SMOKE_TEST else ""),
        f"max_length={MAX_LENGTH}, batch_size={BATCH_SIZE} x grad_accum={GRAD_ACCUM_STEPS} (efetivo {BATCH_SIZE * GRAD_ACCUM_STEPS}), lr={LEARNING_RATE}, epochs={epochs_rodar}",
        f"train: {len(train):,} | val: {len(val):,} | test: {len(test):,}",
        "",
        f"épocas: {parada}; treinadas: {trainer.state.epoch:g}; melhor época (modelo usado): {melhor_epoca:g}",
        "F1 macro na validação por época: " + ", ".join(f"{e:g}: {f:.4f}" for e, f in val_por_epoca),
        "",
        "=== VALIDAÇÃO ===",
        str(val_metrics),
        "",
        "=== TESTE ===",
        str(test_metrics),
        "",
        "=== ACERTO NO TESTE POR FONTE ===",
        por_fonte.to_string(float_format="%.3f"),
    ]
    report_text = "\n".join(report)
    print(report_text)

    # Uma pasta por modelo (não por run) — smoke test e treino completo do
    # mesmo modelo ficam juntos, diferenciados só pelo sufixo do arquivo.
    out_path = Path(f"outputs/results/transformer_{model_slug}/relatorio{'_smoke' if SMOKE_TEST else ''}.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report_text, encoding="utf-8")
    preds_df.to_csv(out_path.with_name(f"predicoes_teste{'_smoke' if SMOKE_TEST else ''}.csv"), index=False)
    out_path.with_name(f"historico_treino{'_smoke' if SMOKE_TEST else ''}.json").write_text(
        json.dumps(historico, indent=1), encoding="utf-8")
    print(f"\n💾 Salvo em '{out_path}' (+ predicoes_teste)")

    print(f"\n⏱️  Tempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
