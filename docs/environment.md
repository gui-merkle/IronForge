# Ambiente, dependencias e reproducibilidade

## Python

Alvo requerido: **CPython 3.14.4 de 64 bits para Windows** (instalador oficial
https://www.python.org/downloads/release/python-3144/).
O script `instalar_windows.bat` encerra se o patch for diferente.

## Bibliotecas

- `numpy >=2.2,<3`: geometria e matrizes.
- `opencv-contrib-python >=4.11,<5`: abrir, amostrar e escrever video.
- `onnxruntime ==1.31.0`: CPU/ONNX, com wheels para 3.14 na geracao atual.
- `rtmlib ==0.0.16`: deteccao e decodificacao RTMPose ONNX.
- `PyYAML >=6,<7`: parametros.
- `streamlit >=1.45,<2`: UI local.
- `pytest`, `ruff`: testes e lint.

As faixas sao limites de instalacao, nao uma matriz travada validada para o alvo.
Para congelar o ambiente depois de instalado: `.venv\Scripts\python -m pip freeze
> requirements-lock.txt` (arquivo local). A matriz PyTorch/MMCV/MMEngine/MMDetection
nao foi validada para 3.14.4; esses pacotes nao fazem parte da instalacao padrao.

## CPU

No Windows: clique duas vezes em `instalar_windows.bat`; depois clique em
`iniciar_interface.bat`. Ou:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
ironforge doctor
ironforge analyze --video "C:\videos\squat.mp4" --exercise squat
```

## GPU CUDA (NVIDIA RTX 3050 — instalacao disponivel, validacao local pendente)

Depois de `instalar_windows.bat`, feche o Streamlit e execute
`instalar_gpu_windows.bat`. Ele remove o ONNX Runtime CPU antes de instalar
`onnxruntime-gpu[cuda,cudnn]==1.31.0`, que oferece wheel Windows 64-bit
para CPython 3.14 e, por padrao, exige bibliotecas CUDA 13 e cuDNN 9.
Os pacotes NVIDIA podem demandar centenas de MB e driver NVIDIA atualizado.
Para CUDA 13.x a NVIDIA indica driver da familia **R580 ou superior**;
confirme usando `nvidia-smi` antes da instalacao GPU.

Em seguida:

```bat
.venv\Scripts\python.exe -m ironforge.cli doctor --device cuda
.venv\Scripts\python.exe -c "import onnxruntime as o; print(o.get_available_providers())"
```

A presenca de `CUDAExecutionProvider` na lista indica disponibilidade do
provedor, **nao** comprova que ele consegue executar kernels. O adaptador
verifica os provedores das sessoes reais do detector e do RTMPose e recusa
fallback silencioso; valide com um video autorizado.

**Limitacao de empacotamento do rtmlib 0.0.16:** ele declara dependencia no
pacote chamado `onnxruntime` mesmo que `onnxruntime-gpu` forneca o mesmo modulo.
O instalador GPU remove a distribuicao CPU para impedir sobreposicao de arquivos.
`pip check` podera reclamar da metadata do rtmlib apesar de `import onnxruntime`
funcionar. Nao reexecute `pip install -e '.[dev]'` depois de habilitar GPU:
poderia reinstalar a distribuicao CPU. Nesse caso, repita a instalacao GPU.

Se CUDA falhar, selecione CPU no Streamlit ou execute
`instalar_windows.bat` para restaurar o ONNX Runtime de CPU.

Fontes oficiais:
- https://pypi.org/project/onnxruntime-gpu/1.31.0/
- https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html
- https://github.com/Tau-J/rtmlib

## Verificacao

```powershell
python --version
ironforge doctor
python -m pytest -q
python -m ruff check .
```

A validacao real de fim a fim deve ser feita com videos autorizados de ambos os
exercicios, inspect-video, download de modelos, processamento e inspecao visual.
Nao se considera aprovado sem esse teste.
