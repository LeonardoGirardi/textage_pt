"""
scripts/exploratorio/check_gpu.py

Teste rápido (não faz parte do pipeline) pra confirmar se a GPU fica
visível pro PyTorch antes de montar o script de fine-tuning de verdade.
Genérico — funciona pra checar tanto GPU AMD (build ROCm do torch) quanto
NVIDIA (build CUDA padrão do torch), em qualquer máquina/WSL.

Histórico: no desktop principal (RX 7600 via ROCm), confirmado em
08/09/2026 que a placa NÃO é suportada ainda pelo ROCm nem via WSL nem
nativo no Windows (checado nas duas tabelas oficiais de compatibilidade
da AMD — RX 7600/gfx1102 fica de fora das duas). Pra esse caso, ver
notebooks/finetune_transformer_colab.ipynb (roda no Google Colab, GPU
T4 grátis).

Num notebook separado com GPU NVIDIA (RTX 3050 4GB, W11+WSL), o caminho é
bem mais simples — NVIDIA tem suporte CUDA nativo maduro no PyTorch e no
WSL2, sem esse tipo de problema de compatibilidade.

Pré-requisito:
    pip install torch          # build padrão já inclui CUDA, nada extra
                                # a configurar pra GPU NVIDIA

Uso:
    python scripts/exploratorio/check_gpu.py
"""

import torch

print(f"Versão do PyTorch: {torch.__version__}")
print(f"Build com suporte a ROCm/HIP: {torch.version.hip is not None}")
print(f"GPU disponível (torch.cuda.is_available()): {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"Nome do dispositivo: {torch.cuda.get_device_name(0)}")
    x = torch.rand(1000, 1000, device="cuda")
    y = x @ x
    print(f"Teste de multiplicação de matriz na GPU: OK (resultado shape {y.shape})")
else:
    print("\n⚠️  GPU não detectada. Possíveis causas:")
    print("   1. PyTorch instalado é o build CPU/CUDA, não o build ROCm.")
    print("   2. Problema conhecido de passagem de dispositivo RDNA3 no WSL2")
    print("      (ver github.com/ROCm/ROCm/issues/6119) — pode não ter solução")
    print("      fácil ainda, dependendo da versão do ROCm/kernel.")
    print("   3. ROCm não está instalado no lado Linux da WSL.")
