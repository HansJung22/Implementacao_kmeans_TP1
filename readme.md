# Projeto 01 — Implementação Paralela do Algoritmo K-means (Sequencial, OpenMP e CUDA)

**Disciplina:** Computação Paralela — ICEI / PUC Minas  
**Linguagens / Tecnologias:** C (C99), OpenMP (CPU Multicore), CUDA (GPU NVIDIA), Python 3 (Validação com `scikit-learn`)

---

## 1. Visão Geral do Projeto

Este repositório contém a implementação do algoritmo de agrupamento (*clustering*) **K-means** em linguagem C e suas respectivas paralelizações voltadas para duas arquiteturas distintas:

1. **Versão Sequencial (`kmeans_sequencial/kmeans_seq.c`):** Implementação de referência (*ground truth*) utilizada para validação de corretude e linha de base ($T_{\text{seq}}$) para o cálculo de *speedup*.
2. **Versão OpenMP (`kmeans_OMP/kmeans_omp.c`):** Paralelização para arquiteturas *multicore* de memória compartilhada (CPU), avaliada com escalonamento de $1, 2, 4, 8, 16$ e $32$ threads.
3. **Versão CUDA (`kmeans_cuda/kmeans_cuda.cu`):** Paralelização massiva para arquiteturas heterogêneas com GPU NVIDIA (modelo *Host/Device*), avaliada com $1, 2, 4, 8, 16$ e $32$ threads por bloco.

### Funcionamento do Algoritmo e Padrões Paralelos

Dado um conjunto de $N$ pontos em um espaço de $D$ dimensões, o algoritmo particiona os dados em $K$ clusters repetindo duas etapas até atingir convergência exata (`mudancas == 0`, nenhum ponto muda de grupo) ou o limite máximo de iterações (`max_iter`):

* **Etapa 1 — Atribuição (*Assignment* — Padrão *Map*):** Calcula a distância euclidiana ao quadrado de cada ponto $p_i$ até os $K$ centróides, associando-o ao mais próximo. Como cada ponto é independente, a etapa é massivamente paralelizável.
* **Etapa 2 — Atualização (*Update* — Padrão *Reduce*):** Recalcula cada centróide como a média aritmética das coordenadas dos pontos atribuídos ao seu grupo. Em OpenMP, utiliza acumuladores privados por thread em `double` com *padding* contra *false sharing* (sem locks). Em CUDA, executa um pipeline de kernels no *device* (contagem com `atomicAdd`, cálculo de *offsets*, agrupamento ordenado de índices por cluster e soma/normalização paralela por coordenada).

---

## 2. Estrutura do Repositório

```text
CoPa_TP1/
├── Base_de_dados/
│   ├── .gitkeep                  # Mantém o diretório no Git (datasets ignorados via .gitignore)
│   ├── YearPredictionMSD.txt     # Dataset real principal (N=515345, D=90) — download separado
│   └── teste_5k.txt              # Subconjunto leve para testes rápidos de validação (N=5000, D=90)
├── kmeans_sequencial/
│   ├── kmeans_seq.c              # Implementação sequencial de referência
│   ├── executar.sh               # Script auxiliar para execução local na pasta
│   ├── test_run.sh               # Teste rápido comparando kmeans_seq com scikit-learn
│   └── validar_sklearn.py        # Validação de referência em Python (scikit-learn)
├── kmeans_OMP/
│   ├── kmeans_omp.c              # Implementação paralela CPU com OpenMP (1 a 32 threads)
│   └── benchmark_oficial.sh      # Benchmark dedicado Sequencial vs OpenMP (Tempo, Speedup, Eficiência)
├── kmeans_cuda/
│   └── kmeans_cuda.cu            # Implementação paralela GPU com CUDA (1 a 32 threads/bloco)
├── executar.sh                   # Script principal (raiz): compila, executa e valida Seq, OpenMP e CUDA
├── executar_teste_5k.sh          # Script de teste rápido na raiz usando Base_de_dados/teste_5k.txt
├── execution_times.csv           # Tempos de execução registrados no benchmark completo (907 iterações)
├── readme.md                     # Documentação geral do projeto
└── readme.txt                    # Guia prático em texto puro de compilação e execução
```

---

## 3. Bases de Dados Utilizadas

### 3.1 Base Oficial de Benchmark: *YearPredictionMSD* (UCI ML Repository)

* **Origem:** *Million Song Dataset* ([UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/203/yearpredictionmsd))
* **Dimensões:** $N = 515.345$ instâncias $\times$ $D = 90$ atributos contínuos de timbre de áudio (`float`).
* **Formato:** Arquivo texto separado por vírgulas (`.txt`), sem cabeçalho. A coluna $0$ contém o ano da música e é descartada automaticamente na leitura (`skip_col0 = 1`). Os executáveis também suportam arquivos pré-convertidos em formato binário (`.bin`).
* **Calibragem:** Com $K = 64$ clusters e `max_iter` $= 1000$ (padrão de `executar.sh`), todas as versões convergem exatamente em **$907$ iterações** (`mudancas == 0`).
* **Nota sobre versionamento:** Os arquivos de dados em `Base_de_dados/` são ignorados pelo `.gitignore` devido ao tamanho (~448 MB). Baixe `YearPredictionMSD.txt` e coloque-o na pasta `Base_de_dados/`.

### 3.2 Base Rápida para Testes de Desenvolvimento

Para gerar o subconjunto de $5.000$ pontos e validar alterações rapidamente sem aguardar a execução completa:

```bash
head -n 5000 Base_de_dados/YearPredictionMSD.txt > Base_de_dados/teste_5k.txt
```

---

## 4. Requisitos de Ambiente

* **Compilador C com suporte a OpenMP:** `gcc` (ou `gcc-8` no servidor PARCODE)
* **Toolkit NVIDIA CUDA (para versão GPU):** `nvcc` e GPU NVIDIA compatível (o script `executar.sh` compila com `-arch=sm_80`; ajuste a flag `-arch` conforme a arquitetura da GPU utilizada)
* **Sistema Operacional:** Linux (Ubuntu / ambiente ICEI / PARCODE / WSL)
* **Python 3 (opcional — validação):** `numpy` e `scikit-learn` (apenas para `kmeans_sequencial/validar_sklearn.py`)

Verifique o suporte no terminal antes de compilar:

```bash
gcc --version
echo | cpp -fopenmp -dM | grep -i openmp
nvcc --version
```

> **Nota (Windows / WSL):** Caso os scripts `.sh` contenham quebras de linha CRLF, normalize antes de executar:
> ```bash
> sed -i 's/\r$//' executar.sh executar_teste_5k.sh
> ```

---

## 5. Compilação e Execução

Para um passo a passo detalhado em texto puro de cada programa e script auxiliar, consulte também [`readme.txt`](readme.txt).

### 5.1 Execução Automatizada (Scripts na Raiz)

#### Benchmark Completo (`executar.sh`)

A partir da raiz do repositório, conceda permissão de execução e rode o script:

```bash
chmod +x executar.sh

# Benchmark completo padrão (YearPredictionMSD: N=515345, D=90, K=64, max_iter=1000, skip_col0=1)
./executar.sh

# Ou especificando parâmetros manualmente:
./executar.sh Base_de_dados/YearPredictionMSD.txt 515345 90 64 1000 1
```

O script compila e executa `kmeans_seq.c`, `kmeans_omp.c` ($32, 16, 8, 4, 2$ e $1$ threads) e `kmeans_cuda.cu` ($32, 16, 8, 4, 2$ e $1$ threads por bloco), validando a equivalência de todas as saídas contra `kmeans_sequencial/centroides_seq.txt` via `diff`.

#### Teste Rápido com 5.000 Pontos (`executar_teste_5k.sh`)

```bash
chmod +x executar_teste_5k.sh

# Execução padrão (teste_5k.txt: N=5000, D=90, K=64, max_iter=50, skip_col0=1)
./executar_teste_5k.sh

# Com os mesmos parâmetros de validar_sklearn.py (K=8, max_iter=20):
./executar_teste_5k.sh Base_de_dados/teste_5k.txt 5000 90 8 20 1
```

#### Scripts Auxiliares

* **Benchmark Sequencial vs OpenMP (`kmeans_OMP/benchmark_oficial.sh`):** Compila e executa `kmeans_seq` e `kmeans_omp` ($1$ a $32$ threads) e imprime uma tabela consolidada de Tempo, *Speedup* e Eficiência (executar a partir de `kmeans_OMP/`).
* **Validação com `scikit-learn` (`kmeans_sequencial/test_run.sh` e `validar_sklearn.py`):** Compara os centróides e o SSE gerados por `kmeans_seq` em `teste_5k.txt` ($K=8$, `max_iter=20`) contra o algoritmo de Lloyd do `scikit-learn` (`tol=0.0`, inicialização idêntica).

### 5.2 Compilação e Execução Manual

Executando a partir da raiz do projeto:

#### Versão Sequencial
```bash
gcc -O3 -std=c99 -Wall -Wextra kmeans_sequencial/kmeans_seq.c -o kmeans_sequencial/kmeans_seq
./kmeans_sequencial/kmeans_seq Base_de_dados/YearPredictionMSD.txt 515345 90 64 1000 1 kmeans_sequencial/centroides_seq.txt
```

#### Versão OpenMP (CPU Multicore)
```bash
gcc -O3 -std=c99 -Wall -Wextra -fopenmp kmeans_OMP/kmeans_omp.c -o kmeans_OMP/kmeans_omp

# Definindo threads via variável de ambiente OMP_NUM_THREADS:
OMP_NUM_THREADS=8 ./kmeans_OMP/kmeans_omp Base_de_dados/YearPredictionMSD.txt 515345 90 64 1000 1 kmeans_OMP/centroides_omp_8.txt

# Ou informando o número de threads diretamente como 8º argumento opcional:
./kmeans_OMP/kmeans_omp Base_de_dados/YearPredictionMSD.txt 515345 90 64 1000 1 kmeans_OMP/centroides_omp_8.txt 8
```

#### Versão CUDA (GPU)
```bash
nvcc -O3 kmeans_cuda/kmeans_cuda.cu -o kmeans_cuda/kmeans_cuda -arch=sm_80

# Exemplo rodando com 16 threads por bloco:
./kmeans_cuda/kmeans_cuda Base_de_dados/YearPredictionMSD.txt 515345 90 64 1000 1 16 kmeans_cuda/centroides_cuda_16.txt
```

### 5.3 Assinatura de Linha de Comando

```text
# Sequencial:
./kmeans_seq  <arquivo_entrada> <N> <D> <K> <max_iter> <skip_col0> [saida.txt]

# OpenMP:
./kmeans_omp  <arquivo_entrada> <N> <D> <K> <max_iter> <skip_col0> [saida.txt] [num_threads]

# CUDA:
./kmeans_cuda <arquivo_entrada> <N> <D> <K> <max_iter> <skip_col0> <num_threads_block> [saida.txt]
```

| Parâmetro | Descrição |
| :--- | :--- |
| `<arquivo_entrada>` | Caminho para a base de dados (`.txt`/`.csv` ou binário `.bin`) |
| `<N>` | Quantidade de pontos (linhas) a ler da base |
| `<D>` | Quantidade de dimensões (atributos numéricos) por ponto |
| `<K>` | Número de clusters (centróides) |
| `<max_iter>` | Limite máximo de iterações caso não haja convergência antecipada |
| `<skip_col0>` | `1` para ignorar a primeira coluna (ex.: ano em `YearPredictionMSD.txt`); `0` para usar todas |
| `<num_threads_block>` | *(CUDA — obrigatório)* Número de threads por bloco na GPU (`1`, `2`, `4`, `8`, `16`, `32`, ...) |
| `[saida.txt]` | *(Opcional)* Caminho do arquivo de saída com os centróides finais |
| `[num_threads]` | *(OpenMP — opcional)* Quantidade de threads OpenMP (alternativa a `OMP_NUM_THREADS`) |

---

## 6. Decisões de Arquitetura e Otimização

### Base Comum (Sequencial, OpenMP e CUDA)
* **Layout de Memória Contíguo (1D):** As matrizes (`pontos[N * D]`, `centroides[K * D]`) são alocadas como vetores lineares contíguos em `float` (32 bits), maximizando localidade de cache na CPU e permitindo transferência única (`cudaMemcpyHostToDevice`) na GPU antes do laço iterativo.
* **Remoção de Raiz Quadrada (`sqrtf`):** Como $f(x) = \sqrt{x}$ é estritamente crescente para $x \ge 0$, compara-se diretamente a distância euclidiana ao quadrado ($\sum (p_d - c_d)^2$), eliminando instruções dispendiosas no laço interno.
* **Inicialização Determinística:** Os primeiros $K$ pontos do dataset são escolhidos como centróides iniciais em todas as versões, garantindo trajetória de convergência idêntica.
* **Isolamento de E/S na Cronometria:** O tempo de leitura de disco (`Tempo de I/O`), o cálculo do SSE e a escrita de centróides são medidos/executados fora da janela cronometrada do algoritmo (`Tempo K-means`).
* **Precisão Numérica na Acumulação (CPU):** As versões sequencial e OpenMP acumulam as somas das coordenadas em precisão dupla (`double`), evitando perda de precisão e divergências causadas pela não-associatividade da soma em ponto flutuante paralelo.

### Otimizações OpenMP (`kmeans_omp.c`)
* **Região Paralela Persistente:** Uma única região `#pragma omp parallel default(none)` envolve todo o laço iterativo, eliminando o *overhead* de criação/destruição de threads (*fork-join*) a cada iteração.
* **Fusão de Etapas (*Map* + *Reduce* Local):** No mesmo laço `#pragma omp for schedule(static) reduction(+:mudancas)`, cada thread atribui o ponto ao cluster e imediatamente acumula suas coordenadas em buffers privados, lendo `pontos[]` da RAM apenas uma vez por iteração.
* **Redução Sem Locks e Proteção contra *False Sharing*:** Os buffers privados (`somas_locais` e `contagens_locais`) são pré-alocados uma única vez com *padding* alinhado a linhas de cache de 64 bytes (`8 doubles` / `16 ints`), eliminando `critical`/`atomic` no laço de $N$ pontos e evitando *false sharing* entre threads.
* **Redução Global Paralela e Controle Exato de Threads:** A agregação final e normalização são paralelizadas por cluster (`c = 0..K-1`), e `omp_set_dynamic(0)` garante a criação exata da quantidade de threads solicitada nos testes de escalabilidade.

### Otimizações CUDA (`kmeans_cuda.cu`)
* **Transferência Mínima Host $\leftrightarrow$ Device:** Os vetores de pontos, centróides e associações são copiados para a GPU antes do laço iterativo e retornam ao host somente após o término das iterações.
* **Atribuição com Redução em Memória Compartilhada:** O kernel `etapa_atribuicao_mudancas` (1 thread por ponto) reduz o contador de mudanças por bloco em `__shared__` antes de um único `atomicAdd` por bloco, utilizando intrínsecos IEEE-754 (`__fsub_rn`, `__fmul_rn`, `__fadd_rn`) para fidelidade numérica.
* **Pipeline de Atualização no Device:** A atualização de centróides ocorre integralmente na GPU em quatro etapas encadeadas — contagem por cluster (`etapa_atualizacao_par_contagens`), cálculo de *offsets* (`etapa_atualizacao_par_offsets`), agrupamento ordenado de índices por cluster (`etapa_atualizacao_par_indices`) para reproduzir a ordem sequencial de soma em `float` e normalização paralela por coordenada (`etapa_atualizacao_par_normalizacao`).

---

## 7. Resultados Experimentais e Análise de Escalabilidade

Os resultados abaixo foram obtidos a partir da execução completa registrada em [`execution_times.csv`](execution_times.csv):

* **Base de Dados:** `YearPredictionMSD.txt` ($N = 515.345$, $D = 90$, $K = 64$, `max_iter` $= 1000$)
* **Convergência:** Todas as configurações convergiram exatamente em **$907$ iterações** (`mudancas == 0`).

| Implementação / Configuração | Iterações | Tempo I/O (s) | Tempo K-means (s) | Speedup ($S = T_{\text{seq}} / T_p$) | Eficiência ($S / p$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sequencial (`kmeans_seq`)** | `907` | `26.876079` | `1507.934926` | `1.00x` | `100.0%` |
| **OpenMP — 1 thread** | `907` | `14.625981` | `1503.118776` | `1.00x` | `100.3%` |
| **OpenMP — 2 threads** | `907` | `15.056699` | `858.295353` | `1.76x` | `87.8%` |
| **OpenMP — 4 threads** | `907` | `15.376657` | `494.335728` | `3.05x` | `76.3%` |
| **OpenMP — 8 threads** | `907` | `15.184799` | `301.445540` | **`5.00x`** | `62.5%` |
| **OpenMP — 16 threads** | `907` | `27.804182` | `308.019922` | `4.90x` | `30.6%` |
| **OpenMP — 32 threads** | `907` | `47.586353` | `318.161971` | `4.74x` | `14.8%` |
| **CUDA — 1 thread/bloco** | `907` | `15.493065` | `249.109178` | `6.05x` | — |
| **CUDA — 2 threads/bloco** | `907` | `20.674276` | `146.924276` | `10.26x` | — |
| **CUDA — 4 threads/bloco** | `907` | `19.949513` | `89.917230` | `16.77x` | — |
| **CUDA — 8 threads/bloco** | `907` | `21.520593` | `65.273316` | `23.10x` | — |
| **CUDA — 16 threads/bloco** | `907` | `19.758995` | `60.536497` | **`24.91x`** | — |
| **CUDA — 32 threads/bloco** | `907` | `21.957775` | `95.462393` | `15.80x` | — |

### Observações sobre Desempenho

1. **Consistência de Convergência:** Todas as 13 configurações atingiram convergência exata em $907$ iterações, validando o alinhamento entre a implementação sequencial e as versões paralelas em OpenMP e CUDA.
2. **Escalabilidade em CPU (OpenMP):**
   * Com $1$ thread, o OpenMP alcançou tempo ligeiramente menor que o sequencial (`1503.12 s` vs. `1507.93 s`, eficiência de `100.3%`) devido à fusão das etapas de atribuição e acumulação local, que reduz as leituras de `pontos[]` à metade por iteração.
   * O pico de desempenho ocorreu com **8 threads** (`301.45 s`, *speedup* de **`5.00x`** e eficiência de `62.5%`).
   * Em $16$ e $32$ threads, o ganho estabiliza e recua ligeiramente (`4.90x` e `4.74x`), reflexo de saturação dos núcleos físicos, contenção de memória e *oversubscription*.
3. **Aceleração em GPU (CUDA):**
   * A cópia única da matriz de pontos ($N \times D$) para a VRAM antes do laço principal amortiza o custo do barramento PCIe ao longo das $907$ iterações.
   * O desempenho escalou consistentemente de $1$ até **16 threads por bloco**, atingindo o melhor tempo geral de **`60.54 s`** (**`24.91x`** mais rápido que a versão sequencial e quase **`5x`** mais rápido que o melhor resultado em OpenMP).
   * Com $32$ threads por bloco, o tempo subiu para `95.46 s` (`15.80x`), indicando maior custo de sincronização/redução por bloco e menor eficiência de ocupação para essa configuração.

---

## 8. Contribuidores

* **Felipe Pereira**
* **Mateus Ottoni**
* **Rikerson Silva**
