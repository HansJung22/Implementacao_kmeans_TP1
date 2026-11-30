# Material de Estudo em Espiral para Sabatina Técnica — Projeto K-means Paralelo (`CoPa_TP1`)

> [!NOTE]
> **Como este material está estruturado (*Spiral Learning + Scaffolding*):**
> Em vez de despejar toda a teoria avançada logo no início, este guia percorre o projeto inteiro em **8 ciclos progressivos**. Cada ciclo revisita os mesmos programas — `kmeans_seq.c`, `kmeans_omp.c`, `kmeans_cuda.cu`, `validar_sklearn.py` e os scripts Bash — adicionando uma nova camada de rigor técnico somente depois que os fundamentos necessários já foram construídos.

---

# Ciclo 1 — Visão Geral e Compreensão Intuitiva

*Objetivo desta etapa: compreender com clareza o propósito do projeto e conseguir explicá-lo de forma simples, sem precisar olhar para o código.*

## 1.1 Qual problema o projeto resolve?

Imagine que você tem uma coleção enorme com **515.345 músicas**, e cada música é descrita por **90 características numéricas de áudio** (relacionadas ao timbre do som). Você quer agrupar automaticamente músicas parecidas em **64 grupos (*clusters*)**, sem que ninguém tenha rotulado previamente quais músicas pertencem a qual grupo.

Esse é um problema clássico de **agrupamento não supervisionado (*clustering*)**, resolvido pelo algoritmo **K-means** (especificamente a versão clássica chamada **algoritmo de Lloyd**).

O problema computacional por trás disso é o **custo**: para descobrir o grupo mais próximo de cada uma das 515.345 músicas, precisamos comparar cada música com os 64 representantes de grupo (*centróides*), considerando todas as 90 características, e repetir isso até 50 vezes. Isso gera bilhões de operações matemáticas. Executado de forma sequencial em um único núcleo de processador, esse cálculo leva **cerca de 70 segundos** na máquina de referência registrada no projeto.

## 1.2 Objetivo principal do projeto

O objetivo do projeto `CoPa_TP1` (disciplina de **Computação Paralela**) não é apenas implementar o K-means, mas **acelerá-lo em diferentes arquiteturas de hardware** preservando a corretude matemática do resultado:

1. Construir uma **versão sequencial de referência** em C (`kmeans_seq.c`), que serve como padrão de verdade e linha de base de tempo.
2. Construir uma **versão paralela para CPU com múltiplos núcleos** usando **OpenMP** (`kmeans_omp.c`), avaliando como o tempo cai ao usar 1, 2, 4, 8, 16 e 32 linhas de execução (*threads*).
3. Construir uma **versão paralela para placa de vídeo (GPU NVIDIA)** usando **CUDA** (`kmeans_cuda.cu`), distribuindo o trabalho para milhares de threads simultâneas.
4. **Validar a corretude** dos resultados comparando a versão em C contra uma biblioteca consolidada de Ciência de Dados em Python (`validar_sklearn.py`) e comparando as versões paralelas contra a versão sequencial.

## 1.3 Entradas e saídas do sistema

De forma intuitiva, os programas principais (C e CUDA) funcionam como uma caixa de processamento com o seguinte contrato:

- **Entradas:**
  - Um arquivo de dados contendo $N$ pontos (linhas), cada um com $D$ números reais (colunas). No projeto há duas bases: `YearPredictionMSD.txt` (515.345 músicas, 90 atributos + 1 coluna inicial com o ano que é descartada) e `teste_5k.txt` (5.000 linhas para testes rápidos). Os programas também aceitam um formato binário `.bin`.
  - Parâmetros de controle via linha de comando: quantos pontos ler (`N`), quantas dimensões cada ponto tem (`D`), quantos grupos criar (`K`), limite máximo de rodadas (`max_iter`), se deve pular a primeira coluna (`skip_col0`) e, nas versões paralelas, quantas threads usar.
- **Saídas:**
  - **No terminal:** um resumo estruturado informando quantas iterações foram executadas, o tempo gasto apenas na leitura do arquivo (**Tempo de I/O**), o tempo gasto exclusivamente no cálculo do K-means (**Tempo K-means**), a qualidade matemática do agrupamento (**SSE final** — quanto menor, mais coesos os grupos) e o caminho do arquivo salvo.
  - **Em disco:** um arquivo `.txt` listando cada um dos $K$ grupos encontrados, quantos pontos caíram em cada grupo e as $D$ coordenadas do seu centróide final (com 4 casas decimais).

## 1.4 Como o K-means funciona (com analogia)

> **Analogia (não é o mecanismo real do hardware, apenas um modelo mental):**
> Imagine um bibliotecário tentando organizar **515 mil livros** em **64 mesas temáticas** dentro de um galpão, onde cada livro tem uma ficha com 90 notas descrevendo seu estilo.
>
> 1. **Escolha inicial:** Para começar de um jeito reproduzível, o bibliotecário pega os **64 primeiros livros** da pilha e coloca um em cada mesa como o "livro-modelo" (centróide) daquela mesa.
> 2. **Rodada — Fase 1 (Classificação):** O bibliotecário pega cada um dos 515 mil livros, compara sua ficha com os 64 livros-modelo e anota qual mesa é a mais parecida com ele. Ele também conta quantos livros trocaram de mesa em relação à rodada anterior.
> 3. **Rodada — Fase 2 (Atualização dos modelos):** Depois de classificar todos os livros, o bibliotecário calcula a "ficha média" de todos os livros que ficaram em cada mesa. Essa ficha média vira o novo modelo daquela mesa.
> 4. **Parada:** Se **nenhum livro mudou de mesa** nessa rodada (o agrupamento estabilizou) ou se já foram feitas **50 rodadas**, o trabalho termina.

Agora estendendo a **mesma analogia** para entender a diferença entre os três programas principais:

- **Sequencial (`kmeans_seq.c`):** **1 único bibliotecário** faz todo o trabalho sozinho, livro por livro, mesa por mesa.
- **OpenMP (`kmeans_omp.c`):** **Uma equipe pequena e experiente (2, 4, 8, 16 ou 32 bibliotecários)** divide as prateleiras entre si na mesma biblioteca. Para não brigarem tentando escrever no mesmo caderno de somas ao mesmo tempo, cada bibliotecário usa seu **próprio bloco de rascunho**; no fim da rodada, eles somam os rascunhos de todos para atualizar as 64 mesas.
- **CUDA (`kmeans_cuda.cu`):** Em vez de poucos bibliotecários experientes, o bibliotecário-chefe (CPU) **envia uma cópia das fichas para um estádio com centenas de milhares de ajudantes simples (GPU)**. Cada ajudante cuida de **apenas 1 livro** simultaneamente. No fim, o estádio envia apenas o resumo das 64 mesas de volta para o chefe.

## 1.5 Principais componentes e como se relacionam

O ecossistema do repositório é composto por cinco blocos complementares:

1. **Bases de dados (`Base_de_dados/`):** fornecem os dados brutos de entrada para todos os programas.
2. **Núcleo Sequencial (`kmeans_seq.c`):** estabelece a lógica exata do algoritmo e o tempo de referência.
3. **Núcleos Paralelos (`kmeans_omp.c` e `kmeans_cuda.cu`):** reimplementam exatamente o mesmo algoritmo explorando paralelismo de CPU e GPU.
4. **Oráculo de Validação (`validar_sklearn.py`):** executa o K-means da biblioteca profissional `scikit-learn` nos mesmos dados de teste para confirmar que o código em C está matematicamente correto.
5. **Scripts de Automação (`benchmark_oficial.sh`, `executar.sh`, `test_run.sh`):** compilam os códigos, executam baterias de testes, verificam diferenças (`diff`) e calculam métricas de aceleração automaticamente.

---

# Ciclo 2 — Arquitetura e Organização

*Objetivo desta etapa: retomar os componentes vistos intuitivamente no Ciclo 1 e compreender sua organização exata em arquivos, módulos, estruturas de dados, dependências e interfaces de comunicação.*

## 2.1 Organização de diretórios e arquivos

```text
CoPa_TP1/
├── Base_de_dados/
│   ├── YearPredictionMSD.txt      # Base oficial (515.345 linhas, 91 colunas: ano + 90 atributos)
│   └── teste_5k.txt               # Subconjunto reduzido (5.000 linhas, 91 colunas)
├── kmeans_sequencial/
│   ├── kmeans_seq.c               # Implementação sequencial de referência em C99
│   ├── executar.sh                # Script automatizado geral (sequencial + opcionais)
│   ├── test_run.sh                # Teste rápido comparando kmeans_seq vs scikit-learn
│   └── validar_sklearn.py         # Oráculo matemático em Python (numpy + scikit-learn)
├── kmeans_OMP/
│   ├── kmeans_omp.c               # Implementação paralela CPU com OpenMP em C99
│   └── benchmark_oficial.sh       # Benchmark automatizado Sequencial vs OpenMP (1..32 threads)
├── kmeans_cuda/
│   └── kmeans_cuda.cu             # Implementação paralela GPU NVIDIA com CUDA
├── readme.md                      # Documentação técnica em Markdown
└── readme.txt                     # Guia de compilação e execução em texto simples
```

*(Nota factual: além dos arquivos-fonte acima, o diretório também contém binários compilados e arquivos `centroides_*.txt` gerados em execuções anteriores, bem como um ambiente virtual Python `.venv/`.)*

## 2.2 Responsabilidade de cada arquivo e seus módulos internos

Os três programas em C/CUDA seguem uma **arquitetura procedural modular em arquivo único** (sem cabeçalhos `.h` externos próprios), compartilhando deliberadamente a mesma nomenclatura de funções e a mesma convenção de linha de comando. Todas as funções auxiliares são declaradas `static` (visíveis apenas dentro da unidade de compilação), mantendo o escopo encapsulado.

### A. [kmeans_seq.c](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c) — Núcleo Sequencial
- **Estrutura de dados central:** `struct KMeansData` ([L39-L48](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L39-L48)), que centraliza dimensões (`N`, `D`, `K`) e cinco ponteiros de vetores 1D (`pontos`, `centroides`, `somas`, `cluster_assoc`, `contagens`).
- **Camada de infraestrutura:** `tempo_atual_seg` (cronômetro POSIX), `alocar_kmeans` e `liberar_kmeans` (gestão de *heap*).
- **Camada de entrada de dados:** `termina_com`, `carregar_binario`, `carregar_csv` e despachante `carregar_dados`.
- **Camada algorítmica:** `inicializar_centroides`, `etapa_atribuicao` (Map) e `etapa_atualizacao` (Reduce + normalização).
- **Camada de validação e saída:** `calcular_sse` e `salvar_centroides`.
- **Orquestrador:** `main`.

### B. [kmeans_omp.c](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c) — Núcleo Paralelo CPU (OpenMP)
- Reaproveita intactas a `struct KMeansData` e todas as camadas de infraestrutura, entrada de dados, inicialização e validação do sequencial.
- **Mudança arquitetural chave:** substitui o cronômetro POSIX por `omp_get_wtime()`, adiciona o alinhamento de cache `CACHE_LINE_ELEMS` ([L50](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L50)) e **incorpora as antigas funções `etapa_atribuicao` e `etapa_atualizacao` diretamente dentro de uma única região `#pragma omp parallel` em `main`** ([L327-L454](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L327-L454)). Essa decisão arquitetural existe para permitir uma região paralela persistente e a fusão dos laços de atribuição e acumulação local.

### C. [kmeans_cuda.cu](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu) — Núcleo Paralelo GPU (CUDA)
- Estende `struct KMeansData` ([L50-L66](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L50-L66)) com **seis ponteiros espelhados na VRAM da GPU** (`d_pontos`, `d_centroides`, `d_somas`, `d_cluster_assoc`, `d_contagens`, `d_mudancas`).
- Adiciona camada de **gestão CUDA**: `verificar_cuda` (verificação de erros), `copiar_kmeans_para_device` (Host $\rightarrow$ Device) e `copiar_resultados_para_host` (Device $\rightarrow$ Host).
- Divide o algoritmo em **3 kernels `__global__`** (executados na GPU) encapsulados por **2 funções *wrapper* no Host**:
  - `etapa_atribuicao` (Host) $\rightarrow$ lança `etapa_atribuicao_mudancas` (Kernel 1).
  - `etapa_atualizacao` (Host) $\rightarrow$ lança `etapa_atualizacao_par_acumulacao` (Kernel 2) e `etapa_atualizacao_par_normalizacao` (Kernel 3).

### D. [validar_sklearn.py](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/validar_sklearn.py) — Oráculo Externo
- Script Python linear (33 linhas) dependente de `numpy` e `scikit-learn`. Não importa nem chama os binários em C diretamente; ele lê o mesmo arquivo de entrada (`../Base_de_dados/teste_5k.txt`) e imprime resultados no mesmo formato para conferência cruzada.

### E. Scripts Bash de Orquestração
- [benchmark_oficial.sh](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/benchmark_oficial.sh): vive em `kmeans_OMP/`, mas comunica-se com `../kmeans_sequencial/kmeans_seq.c` e `../Base_de_dados/`. Compila e executa Sequencial + OpenMP (1..32 threads), faz `diff` e calcula Speedup/Eficiência com `awk`.
- [executar.sh](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/executar.sh): vive em `kmeans_sequencial/`, pensado para detectar automaticamente `kmeans_seq.c`, `kmeans_omp.c` e `kmeans_cuda.cu` quando colocados juntos no mesmo diretório.
- [test_run.sh](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/test_run.sh): cola `kmeans_seq` + `validar_sklearn.py` + `cut` para validação visual rápida.

## 2.3 Dependências e interfaces de comunicação entre componentes

Os componentes não se comunicam por chamadas de função entre si (não há uma biblioteca compartilhada); a comunicação ocorre por **três interfaces explícitas**:

1. **Interface de Linha de Comando (CLI):**
   - `kmeans_seq`: `<entrada> <N> <D> <K> <max_iter> <skip_col0> [saida.txt]`
   - `kmeans_omp`: `<entrada> <N> <D> <K> <max_iter> <skip_col0> [saida.txt] [num_threads]` (além da variável de ambiente `OMP_NUM_THREADS`)
   - `kmeans_cuda`: `<entrada> <N> <D> <K> <max_iter> <skip_col0> <num_threads_block> [saida.txt]` *(note o 7º parâmetro obrigatório antes da saída!)*
2. **Interface de Arquivos em Disco:** arquivos de entrada (`.txt` CSV ou `.bin`) e arquivos de saída padronizados (`Cluster %3d (n=%7d): %.4f ...`), permitindo comparação textual automática com `diff -q`.
3. **Interface de Saída Padrão (`stdout`):** todos os executáveis imprimem a linha exatamente no formato `"Tempo K-means    : %.6f s\n"`, contrato do qual o `benchmark_oficial.sh` depende para extrair os tempos com `awk '/Tempo K-means/ {print $4}'`.

```mermaid
flowchart TB
    subgraph Dados["Base_de_dados/"]
        MSD["YearPredictionMSD.txt"]
        T5K["teste_5k.txt"]
    end

    subgraph Scripts["Camada de Orquestração (Bash)"]
        Bench["benchmark_oficial.sh"]
        Exec["executar.sh"]
        Test["test_run.sh"]
    end

    subgraph Programas["Implementações do K-means"]
        Seq["kmeans_seq.c (C99 / POSIX)"]
        OMP["kmeans_omp.c (C99 / OpenMP)"]
        CUDA["kmeans_cuda.cu (C / CUDA Runtime)"]
        Py["validar_sklearn.py (Python / NumPy / scikit-learn)"]
    end

    subgraph Saidas["Artefatos de Validação"]
        Stdout["stdout: Tempo K-means e SSE"]
        Txt["centroides_*.txt"]
    end

    MSD --> Seq & OMP & CUDA
    T5K --> Seq & OMP & CUDA & Py
    Bench -->|compila e executa| Seq & OMP
    Exec -->|compila e executa| Seq
    Test -->|executa| Seq & Py
    Seq & OMP & CUDA --> Stdout & Txt
    Stdout -->|parse via awk| Bench
    Txt -->|comparação via diff| Bench & Exec
```

---

# Ciclo 3 — Fluxo de Execução

*Objetivo desta etapa: reconstruir mentalmente o que acontece passo a passo desde o instante em que o comando é digitado no terminal até o encerramento do processo, entendendo decisões, repetições e o caminho dos dados.*

## 3.1 Exemplo concreto de entrada para acompanhar o rastreio

Para tornar o fluxo concreto, vamos acompanhar dois cenários reais do repositório:
- **Cenário de teste rápido:** `./kmeans_seq ../Base_de_dados/teste_5k.txt 5000 90 8 20 1 centroides_seq.txt`
- **Cenário oficial de benchmark:** `N=515345`, `D=90`, `K=64`, `max_iter=50`, `skip_col0=1`.

## 3.2 Fluxo passo a passo — Versão Sequencial (`kmeans_seq.c`)

1. **Validação inicial em `main` ([L324-L342](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L324-L342)):**
   - Verifica `argc < 7`. Se faltarem argumentos obrigatórios, imprime a instrução de uso em `stderr` e encerra com código `1`.
   - Converte os argumentos textuais (`argv[2..6]`) com `atoi()`. Define `arquivo_saida` como `argv[7]` ou o padrão `"centroides_seq.txt"`.
   - Valida a invariante `N > 0`, `D > 0`, `K > 0`, `K <= N` e `max_iter > 0`. (Sem `K <= N`, a inicialização dos primeiros `K` pontos leria fora da memória!)
2. **Alocação (`alocar_kmeans`):** Reserva os 5 vetores na RAM. Para o cenário oficial, `pontos` ocupa ~185,5 MB, `centroides` e `somas` ocupam ~22,5 KB cada, `cluster_assoc` ocupa ~2,06 MB e `contagens` ocupa 256 bytes.
3. **Leitura fora da cronometria (`carregar_dados`):**
   - Mede `t_io_ini`.
   - Verifica se o nome termina com `.bin`. Como `YearPredictionMSD.txt` não termina, chama `carregar_csv`.
   - Para cada linha `i` de `0` a `N-1`: como `skip_col0 == 1`, consome o ano (coluna 0) e o descarta; lê os 90 floats seguintes gravando-os sequencialmente em `pontos[i*90 + 0 .. i*90 + 89]`.
   - Mede `t_io_fim`.
4. **Inicialização (`inicializar_centroides`):**
   - Copia os primeiros $K$ pontos (`pontos[0 .. K*D - 1]`) para `centroides` via `memcpy`.
   - Preenche todo `cluster_assoc[0 .. N-1]` com `-1`.
5. **Laço iterativo cronometrado (`t_ini` até `t_fim`, [L364-L377](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L364-L377)):**
   - **Iteração `iter = 0`:**
     - `etapa_atribuicao` compara cada ponto `i` contra os `K` centróides iniciais. Como `cluster_assoc[i]` valia `-1` e `melhor_c` está em `[0, K-1]`, **todos os `N` pontos mudam** (`mudancas == N`, ex.: `515345`).
     - `etapa_atualizacao` zera `somas` e `contagens`, soma as coordenadas de cada ponto em seu cluster `c` e calcula a média de cada cluster não vazio, substituindo `centroides`.
     - Testa `if (mudancas == 0)`: falso (`515345 != 0`), continua para `iter = 1`.
   - **Iterações `iter = 1, 2, ...`:**
     - Conforme os centróides se movem para o centro de massa dos grupos, `mudancas` tende a diminuir a cada iteração.
     - **Condição de parada A (convergência exata):** se em alguma iteração `mudancas == 0`, o código executa `iter++` (para contabilizar essa iteração concluída) e `break`.
     - **Condição de parada B (limite de iterações):** se alcançar `iter == max_iter`, o `for` termina naturalmente.
6. **Pós-processamento e encerramento:**
   - Chama `calcular_sse` (lendo `pontos`, `cluster_assoc` e `centroides` finais em `double`).
   - Chama `salvar_centroides` gravando `Cluster   0 (n=  ...): ...` linha por linha.
   - Imprime o relatório no `stdout` e libera toda a memória com `liberar_kmeans`.

## 3.3 Fluxo passo a passo — Como o OpenMP (`kmeans_omp.c`) transforma esse percurso

O início (validação, leitura de arquivo, inicialização) e o fim (SSE, escrita em disco) permanecem sequenciais e idênticos ao `kmeans_seq.c`. O que muda radicalmente é o **miolo**:

1. **Preparação antes do relógio:**
   - `omp_set_dynamic(0)` fixa o número de threads. Se `argv[8]` foi passado, chama `omp_set_num_threads`.
   - Aloca `somas_locais` e `contagens_locais` dimensionados para `max_threads` com *stride* alinhado a 64 bytes.
2. **Entrada na região paralela persistente ([L327](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L327)):**
   - As $P$ threads são ativadas **uma única vez**. Cada thread descobre seu `tid` (`0..P-1`) e calcula seus ponteiros exclusivos `minha_soma` e `minha_cont`.
   - **Dentro de cada iteração `iter` (executada por TODAS as $P$ threads juntas):**
     1. Cada thread zera seu próprio `minha_soma` e `minha_cont` simultaneamente.
     2. **Sincronização 1 (`#pragma omp single`):** Apenas 1 thread zera `mudancas = 0`; todas as outras aguardam na **barreira implícita** do `single`.
     3. **Fase Map + Reduce Local (`#pragma omp for schedule(static) reduction(+:mudancas)`):** Os $N$ pontos são fatiados em $P$ blocos contíguos. Cada thread classifica sua fatia de pontos e **na mesma hora** soma `p[0..D-1]` em `minha_soma[melhor_c]` e incrementa `minha_cont[melhor_c]`. Ao terminar o laço, a **barreira implícita** do `omp for` conclui a redução de `mudancas`.
     4. **Captura segura da convergência:** Cada thread lê `mudancas` (agora consistente) e guarda `int convergiu = (mudancas == 0);` em sua pilha local.
     5. **Fase Reduce Global + Normalização (`#pragma omp for schedule(static)` sobre `c = 0..K-1`):** Os $K$ clusters são divididos entre as threads. Para cada cluster `c` sob sua responsabilidade, a thread soma `somas_locais` e `contagens_locais` vindos de todas as threads `t = 0..P-1` e divide pela contagem total, atualizando `centroides[c]`. A **barreira implícita** garante que todos os centróides novos estejam prontos.
     6. **Decisão coletiva:** Se `convergiu` for verdadeiro, **todas as $P$ threads** executam `iter++; break;` simultaneamente, saindo do laço em sincronia.
3. **Saída da região paralela:** Uma única thread (`single nowait`) grava `iter_executadas = iter`, ocorre o *join* e `t_fim = omp_get_wtime()`.

## 3.4 Fluxo passo a passo — Como o CUDA (`kmeans_cuda.cu`) orquestra CPU e GPU

No CUDA, o fluxo passa a ser uma coreografia entre **dois processadores com memórias distintas**:

```mermaid
sequenceDiagram
    participant Host as CPU (Host / RAM)
    participant PCIe as Barramento PCIe
    participant Dev as GPU (Device / VRAM)

    Host->>Host: Lê arquivo (.txt/.bin) -> RAM (pontos)
    Host->>Host: Inicializa centroides (primeiros K) e cluster_assoc (-1)
    Host->>Dev: alocar_kmeans() -> cudaMalloc dos 6 buffers na VRAM
    Host->>PCIe: copiar_kmeans_para_device() (pontos ~185MB + centroides + assoc)
    PCIe->>Dev: Dados gravados na VRAM
    Note over Host: t_ini = tempo_atual_seg()

    loop iter = 0 até max_iter - 1
        Host->>Dev: cudaMemset(d_mudancas, 0)
        Host->>Dev: Lança Kernel 1: etapa_atribuicao_mudancas<<<n_blocks, T, T*4B>>>
        Note over Dev: Cada thread classifica 1 ponto -> Redução em Shared Memory -> 1 atomicAdd/bloco
        Dev->>PCIe: cudaMemcpy(&mudancas, d_mudancas, 4 bytes, D2H) [BLOQUEANTE]
        PCIe->>Host: Host recebe inteiro mudancas
        Host->>Dev: cudaMemset(d_somas, 0) e cudaMemset(d_contagens, 0)
        Host->>Dev: Lança Kernel 2: etapa_atualizacao_par_acumulacao<<<n_blocks_N, T>>>
        Note over Dev: Cada thread soma 1 ponto via atomicAdd global em d_somas e d_contagens
        Host->>Dev: Lança Kernel 3: etapa_atualizacao_par_normalizacao<<<n_blocks_KD, T>>>
        Note over Dev: K*D threads dividem d_somas[idx] / d_contagens[c] -> d_centroides[idx]
        Host->>Host: Se mudancas == 0 -> iter++ e break
    end

    Note over Host: t_fim = tempo_atual_seg()
    Dev->>PCIe: copiar_resultados_para_host() (centroides, cluster_assoc, contagens)
    PCIe->>Host: Resultados de volta na RAM
    Host->>Host: calcular_sse() + salvar_centroides() + liberar_kmeans()
```

Note dois detalhes críticos que ficam visíveis ao traçar esse fluxo:
1. A CPU só precisa receber **4 bytes por iteração** (`mudancas`) para decidir se continua o laço! Os 185,5 MB de `pontos` nunca voltam para a CPU nem são reenviados.
2. O `cudaMemcpy` no final de `etapa_atribuicao` é síncrono (bloqueia a CPU até o Kernel 1 terminar), mas os Kernels 2 e 3 em `etapa_atualizacao` são lançados assincronamente no stream padrão (executam em ordem na GPU, mas a CPU já avança para a verificação do `if` e, na última iteração, para `t_fim`).

## 3.5 Fluxo dos scripts de validação e benchmark

- **`test_run.sh` + `validar_sklearn.py`:** O shell roda `./kmeans_seq` em `teste_5k.txt` (`N=5000, D=90, K=8, max_iter=20, skip_col0=1`), depois roda `python3 validar_sklearn.py` (que carrega o mesmo arquivo em `float32`, remove a coluna 0, fixa os mesmos 8 centróides iniciais e roda Lloyd com `tol=0.0`) e, por fim, imprime as primeiras colunas de `centroides_seq.txt` via `cut` para comparação direta com a saída do Python.
- **`benchmark_oficial.sh`:** Valida arquivos $\rightarrow$ compila `kmeans_seq` e `kmeans_omp` com as mesmas flags `-O3` $\rightarrow$ executa `kmeans_seq` e extrai `T_SEQ` via `awk` $\rightarrow$ repete `kmeans_omp` para `T` em `{1, 2, 4, 8, 16, 32}`, validando `T=1` via `diff -q` $\rightarrow$ calcula Speedup e Eficiência via `awk` e imprime a tabela comparativa.

---

# Ciclo 4 — Aprofundamento da Implementação

*Objetivo desta etapa: mergulhar no código-fonte real, explicando a lógica das funções, estruturas de dados, APIs, instruções críticas, tratamento de erros e complexidade computacional, sempre justificando o **porquê** de cada construção.*

## 4.1 Estrutura de dados comum e endereçamento 1D contíguo

Em [kmeans_seq.c (L39-L48)](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L39-L48) e [kmeans_omp.c (L53-L62)](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L53-L62):

```c
typedef struct {
    int N;               /* Número de pontos */
    int D;               /* Número de dimensões por ponto */
    int K;               /* Número de clusters (centróides) */
    float *pontos;       /* Vetor 1D [N * D]: pontos[i * D + d] */
    float *centroides;   /* Vetor 1D [K * D]: centroides[c * D + d] */
    float *somas;        /* Vetor 1D [K * D]: somatório auxiliar da atualização */
    int   *cluster_assoc;/* Vetor 1D [N]: índice do cluster de cada ponto */
    int   *contagens;    /* Vetor 1D [K]: quantidade de pontos por cluster */
} KMeansData;
```

**Por que foi feito assim?**
- Agrupar tudo em uma `struct` evita passar 8 parâmetros soltos em toda função e facilita a extensão no CUDA ([kmeans_cuda.cu:L59-L65](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L59-L65)), onde basta acrescentar os ponteiros `d_*`.
- Todas as indexações usam *cast* explícito: `&pontos[(size_t)i * (size_t)D]`. Se `i` e `D` forem multiplicados como `int` (32 bits com sinal), o resultado pode estourar $2^{31}-1$ em datasets maiores, virando um número negativo e causando falha de segmentação. Converter para `size_t` (64 bits sem sinal) antes da multiplicação elimina esse risco.

## 4.2 Leitura de dados (`.bin` vs CSV) e tratamento de erros de E/S

Nos três programas em C/CUDA, `carregar_dados` despacha via `termina_com(caminho, ".bin")`:

- **Modo CSV ([kmeans_seq.c:L132-L171](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L132-L171)):**
  ```c
  if (skip_col0) {
      (void)strtof(ptr, &fim);
      ptr = (*fim == ',' || *fim == ';' || *fim == '\t') ? fim + 1 : fim;
  }
  float *destino = &km->pontos[(size_t)i * (size_t)km->D];
  for (int d = 0; d < km->D; d++) {
      destino[d] = strtof(ptr, &fim);
      if (fim == ptr) { /* erro de parsing */ ... return -1; }
      ptr = (*fim == ',' || *fim == ';' || *fim == '\t') ? fim + 1 : fim;
  }
  ```
  **Por que usar `fgets` + `strtof` em vez de `fscanf`?** Porque `fgets` lê uma linha inteira para memória e `strtof` faz a conversão diretamente no buffer sem reprocessar *format strings*, além de detectar falhas de conversão imediatamente quando `fim == ptr` (nenhum caractere numérico consumido) e aceitar múltiplos separadores (`,`, `;`, `\t`). O `(void)` antes de `strtof` no `skip_col0` suprime alertas de valor de retorno ignorado sob `-Wall -Wextra`.
- **Modo Binário ([kmeans_seq.c:L99-L130](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L99-L130)):** Lê um cabeçalho de dois inteiros (`n_arq`, `d_arq`), valida `n_arq >= km->N && d_arq == km->D` e carrega toda a matriz com um único `fread`, sendo ordens de grandeza mais rápido que *parsing* ASCII.

## 4.3 Núcleo algorítmico do `kmeans_seq.c`

### Cronometria POSIX ([L30](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L30), [L53-L57](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L53-L57))
```c
#define _POSIX_C_SOURCE 200809L
static double tempo_atual_seg(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
```
A macro `_POSIX_C_SOURCE 200809L` é obrigatória porque o código é compilado com `-std=c99` estrito, que oculta símbolos POSIX como `clock_gettime` e `CLOCK_MONOTONIC`.

### Etapa 1 — Atribuição ([L197-L235](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L197-L235))
- **Lógica:** Laço triplo aninhado `i (0..N-1)` $\rightarrow$ `c (0..K-1)` $\rightarrow$ `d (0..D-1)`.
- **Detalhes importantes:**
  - `menor_dist = FLT_MAX` (de `<float.h>`): garante que a primeira distância calculada (finita) sempre seja menor ou substituída.
  - Distância ao quadrado sem `sqrtf`: preserva exatamente o $\arg\min$.
  - Comparação estrita `if (dist_sq < menor_dist)`: em caso de empate exato entre dois centróides, vence deterministicamente o de menor índice `c`.
  - **Complexidade temporal:** $\Theta(N \cdot K \cdot D)$ por iteração. Para o dataset oficial: $515.345 \times 64 \times 90 \approx 2,97 \times 10^9$ iterações do laço interno (aprox. 8,9 bilhões de operações de ponto flutuante — subtração, multiplicação e soma — **por iteração**!).

### Etapa 2 — Atualização ([L241-L280](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L241-L280))
- Zera `somas` e `contagens` com `memset(..., 0, ...)`. (Válido em C para `float` sob IEEE-754 porque a sequência de 32 bits zeros representa exatamente `+0.0f`).
- Acumula `soma_c[d] += p[d]` em $\Theta(N \cdot D)$.
- Normaliza em $\Theta(K \cdot D)$ usando **redução de força (*strength reduction*)**:
  ```c
  if (contagens[c] > 0) {
      float inv_count = 1.0f / (float)contagens[c];
      for (int d = 0; d < D; d++) cent[d] = soma_c[d] * inv_count;
  }
  ```
  Faz **1 divisão + 90 multiplicações** por cluster em vez de 90 divisões, e o `if (contagens[c] > 0)` protege contra divisão por zero (`NaN`) se um cluster esvaziar.

### Validação em Dupla Precisão ([`calcular_sse`, L285-L300](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L285-L300))
Converte explicitamente `(double)p[d] - (double)cent[d]` e acumula `sse` em `double`, evitando perda de precisão numérica ao somar 515 mil distâncias quadráticas grandes.

## 4.4 Núcleo paralelo do `kmeans_omp.c`

Aqui estão os trechos mais importantes e por que cada um existe:

### 1. Controle determinístico de threads e *padding* de cache ([L269-L299](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L269-L299))
```c
omp_set_dynamic(0);
if (num_threads_arg > 0) omp_set_num_threads(num_threads_arg);
int max_threads = omp_get_max_threads();

size_t elems_soma   = (size_t)K * (size_t)D;
size_t stride_somas = ((elems_soma + CACHE_LINE_ELEMS - 1) / CACHE_LINE_ELEMS) * CACHE_LINE_ELEMS;
size_t stride_cont  = (((size_t)K + CACHE_LINE_ELEMS - 1) / CACHE_LINE_ELEMS) * CACHE_LINE_ELEMS;
```
- `omp_set_dynamic(0)`: impede que o runtime reduza 16 ou 32 threads para o número de núcleos físicos, garantindo testes fidedignos de escalabilidade e *oversubscription*.
- `CACHE_LINE_ELEMS = 16`: como `sizeof(float) == sizeof(int) == 4` bytes, 16 elementos equivalem a **64 bytes** (tamanho padrão da linha de cache em x86-64). Para `K=64, D=90`, `elems_soma = 5760` (já é múltiplo de 16); para `K=8, D=90`, `elems_soma = 720` (múltiplo de 16), mas `K=8` arredonda `stride_cont` de 8 para **16 ints (64 bytes)**, evitando que `contagens_locais` de duas threads vizinhas compartilhem a mesma linha de cache!
- Os buffers são pré-alocados uma única vez fora do laço, e se a alocação falhar, o código libera todos os buffers já alocados antes de retornar `1` (sem *memory leak*).

### 2. Região paralela persistente, `default(none)` e `restrict` ([L327-L343](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L327-L343))
```c
#pragma omp parallel default(none) \
    shared(km, max_iter, somas_locais, contagens_locais, \
           stride_somas, stride_cont, mudancas, iter_executadas, threads_efetivas)
{
    const int tid = omp_get_thread_num();
    const float *restrict pontos  = km.pontos;
    float *restrict minha_soma = &somas_locais[(size_t)tid * stride_somas];
    int   *restrict minha_cont = &contagens_locais[(size_t)tid * stride_cont];
```
- `default(none)` transforma qualquer esquecimento de classificação de escopo em **erro de compilação**, sendo uma prática defensiva excelente contra *data races*.
- `restrict` permite ao compilador `-O3` gerar instruções vetoriais SIMD (SSE/AVX) nos laços internos sobre `d = 0..D-1`, pois garante ausência de sobreposição de ponteiros.

### 3. Fusão de laços (Map + Reduce Local) ([L370-L403](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L370-L403))
```c
#pragma omp for schedule(static) reduction(+:mudancas)
for (int i = 0; i < n_pts; i++) {
    // 1. Encontra melhor_c e atualiza cluster_assoc[i] e mudancas
    ...
    // 2. Acumula imediatamente no buffer privado da thread!
    minha_cont[melhor_c]++;
    float *restrict soma_local_c = &minha_soma[(size_t)melhor_c * (size_t)n_dims];
    for (int d = 0; d < n_dims; d++) {
        soma_local_c[d] += p[d];
    }
}
```
**Por que fundir a acumulação aqui?** Porque o vetor `p` (90 floats = 360 bytes) acabou de ser lido da RAM e está quente na cache L1. Acumulá-lo imediatamente evita ter que reler os **185,5 MB** de `pontos` uma segunda vez da RAM na Etapa 2!

### 4. Captura de convergência e Redução Global Paralela ([L409-L447](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L409-L447))
- `int convergiu = (mudancas == 0);` lê a variável compartilhada logo após a barreira implícita do primeiro `omp for`, antes de qualquer risco de sobrescrita na iteração seguinte.
- O segundo `#pragma omp for schedule(static)` paraleliza o laço externo `for (int c = 0; c < n_clust; c++)`. Cada cluster `c` é somado a partir de todas as threads `t = 0..nthreads-1` (pulando threads com `count_t == 0` para economizar trabalho!) e já normalizado em `centroides[c]`.
- **Complexidade temporal (por iteração, com $P$ threads):**
  $$T_{\text{OMP}}(P) = O\!\left(\frac{N \cdot K \cdot D}{P} + \frac{N \cdot D}{P} + \frac{K \cdot D \cdot P}{P}\right) = O\!\left(\frac{N \cdot K \cdot D}{P} + K \cdot D\right)$$
  (Assumindo $P \le K$; se $P > K$, o termo da Etapa 2b fica limitado por $O(D \cdot P)$ pois cada thread faz ao menos 1 cluster ou fica ociosa).
- **Complexidade espacial extra:** $O(P \cdot K \cdot D)$ para `somas_locais` (~737 KB para $P=32, K=64, D=90$).

## 4.5 Núcleo paralelo do `kmeans_cuda.cu`

### 1. Gestão de erros e memória na GPU ([L83-L142](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L83-L142))
Toda chamada da CUDA Runtime API (`cudaMalloc`, `cudaMemcpy`, `cudaMemset`, `cudaGetLastError`) passa por `verificar_cuda`. Em `main`, `KMeansData km = {0};` inicializa todos os ponteiros como `NULL`, garantindo limpeza segura em `liberar_kmeans` (`if (km->d_...) cudaFree(...)`) mesmo se uma alocação falhar parcialmente.

### 2. Kernel 1 — Atribuição + Redução em Árvore na *Shared Memory* ([L281-L335](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L281-L335))
```cuda
__global__ void etapa_atribuicao_mudancas(int N, int D, int K,
    const float *pontos, const float *centroides, int *cluster_assoc, int *total_mudancas) {
    int indice = blockIdx.x * blockDim.x + threadIdx.x;
    extern __shared__ int mudancas_bloco[];
    int mudou = 0;

    if (indice < N) {
        // ... calcula menor distância para c = 0..K-1 ...
        if (cluster_assoc[indice] != melhor_c) {
            cluster_assoc[indice] = melhor_c;
            mudou = 1;
        }
    }

    mudancas_bloco[threadIdx.x] = mudou;
    __syncthreads();

    for (int passo = 1; passo < blockDim.x; passo *= 2) {
        int indice = 2 * passo * threadIdx.x;
        if (indice + passo < blockDim.x) {
            mudancas_bloco[indice] += mudancas_bloco[indice + passo];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && mudancas_bloco[0] > 0) {
        atomicAdd(total_mudancas, mudancas_bloco[0]);
    }
}
```
- **Lançamento ([L345](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L345)):** `<<<n_blocks, num_threads, (size_t)num_threads * sizeof(int)>>>`. O 3º parâmetro informa ao runtime quantos bytes de memória compartilhada dinâmica alocar por bloco para `mudancas_bloco[]`.
- **Por que `mudou` começa em `0` fora do `if (indice < N)`?** Porque todas as threads do bloco precisam executar `mudancas_bloco[threadIdx.x] = mudou;` e atingir os `__syncthreads()`. Threads excedentes do último bloco contribuem com `0` sem causar *deadlock*.
- **Como a redução em árvore funciona:**
  - Com `blockDim.x = 4`:
    - `passo = 1`: `tid=0` faz `m[0] += m[1]`; `tid=1` faz `m[2] += m[3]`.
    - `passo = 2`: `tid=0` faz `m[0] += m[2]`.
  - Mesmo para tamanhos que **não são potência de 2** (ex.: `blockDim.x = 6`), a guarda `if (indice + passo < blockDim.x)` preserva os elementos sem par até uma potência de 2 superior agregá-los em `m[0]`.
  - A condição `&& mudancas_bloco[0] > 0` evita até mesmo a instrução `atomicAdd` quando nenhum ponto do bloco mudou de cluster (comum nas iterações finais próximas à convergência!).

### 3. Kernel 2 — Acumulação Global Atômica ([L361-L372](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L361-L372))
```cuda
__global__ void etapa_atualizacao_par_acumulacao(int N, int D, const float *pontos,
    const int *cluster_assoc, float *somas, int *contagens) {
    size_t indice = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (indice < N) {
        int c = cluster_assoc[indice];
        const float *p = &pontos[(size_t)indice * (size_t)D];
        atomicAdd(&contagens[c], 1);
        for (int d = 0; d < D; d++) {
            atomicAdd(&somas[(size_t)c * (size_t)D + (size_t)d], p[d]);
        }
    }
}
```
Como múltiplas threads de blocos diferentes podem mapear pontos para o mesmo cluster `c` ao mesmo tempo, somar diretamente com `somas[...] += p[d]` causaria perda de atualizações (*lost updates* / *data race*). O `atomicAdd` em `float` (suportado em hardware desde CUDA Compute Capability 2.0) garante integridade funcional ao preço de serializar acessos simultâneos ao mesmo endereço.

### 4. Kernel 3 — Normalização Coalescida sobre $K \times D$ Threads ([L375-L386](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L375-L386))
```cuda
__global__ void etapa_atualizacao_par_normalizacao(int D, int K,
    const float *somas, float *centroides, const int *contagens) {
    size_t indice = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_coordenadas = (size_t)K * (size_t)D;
    if (indice < total_coordenadas) {
        int c = (int)(indice / (size_t)D);
        if (contagens[c] > 0) {
            centroides[indice] = somas[indice] / (float)contagens[c];
        }
    }
}
```
Achatar os dois índices `(c, d)` em um único índice linear `indice = c * D + d` permite recuperar o cluster via `indice / D` e lançar $64 \times 90 = 5.760$ threads em paralelo, cada uma responsável por 1 única divisão independente.

## 4.6 Validador Python e Scripts Bash

- **[validar_sklearn.py (L10-L21)](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/validar_sklearn.py#L10-L21):**
  `dados = np.loadtxt(ARQUIVO, delimiter=",", dtype=np.float32)[:, 1:]` replica exatamente o tipo `float` e `skip_col0=1`. O construtor `KMeans(n_clusters=K, init=dados[:K].copy(), n_init=1, max_iter=MAX_ITER, tol=0.0, algorithm="lloyd")` desativa `k-means++`, múltiplas inicializações, parada antecipada por tolerância e o algoritmo de Elkan, alinhando a matemática ao código em C.
- **[benchmark_oficial.sh](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/benchmark_oficial.sh):** Usa `set -e`, fallback `gcc` $\rightarrow$ `gcc-8` (compatibilidade com o servidor PARCODE), captura de `stdout` em variáveis, array associativo `declare -A TEMPOS_OMP` (Bash 4+), `diff -q` apenas para 1 thread e `awk` para aritmética decimal (Speedup e Eficiência).
- **[executar.sh](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/executar.sh):** Expande o padrão acima tentando compilar e validar `kmeans_seq.c`, `kmeans_omp.c` e `kmeans_cuda.cu` se presentes na mesma pasta.
- **[test_run.sh](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/test_run.sh):** Executa `./kmeans_seq` em `teste_5k.txt`, `python3 validar_sklearn.py` e `cut -d' ' -f1-10 centroides_seq.txt`.

---

# Ciclo 5 — Fundamentação Teórica e Decisões Técnicas

*Objetivo desta etapa: retomar as decisões de código analisadas no Ciclo 4 e aprofundar a base teórica de Arquitetura de Computadores e Computação Paralela que as sustenta, distinguindo claramente **o que está implementado** das **alternativas possíveis**.*

---

## 5.1 Padrões Paralelos *Map* e *Reduce*

- **Definição:** *Map* aplica uma mesma função independente a cada elemento de uma coleção; *Reduce* combina múltiplos elementos em um ou mais valores agregados por meio de um operador associativo (como soma).
- **Funcionamento:** Operações *Map* são embaraçosamente paralelas (*embarrassingly parallel*) porque não há dependência de dados entre iterações. Já operações *Reduce* criam dependência de escrita em um acumulador compartilhado, exigindo estratégias de sincronização (privatização, árvore de redução ou atômicos).
- **Como aparece no código:**
  - *Map:* cálculo do `melhor_c` para cada ponto `i` (`etapa_atribuicao` no sequencial, primeiro `#pragma omp for` em `kmeans_omp.c` e Kernel 1 em `kmeans_cuda.cu`).
  - *Reduce:* soma de `mudancas` e soma das coordenadas `somas[c * D + d]` e `contagens[c]`.
- **Por que é relevante:** Todo o projeto se estrutura em torno de paralelizar o *Map* sem atrito e minimizar o custo de sincronização do *Reduce*.
- **Alternativas vs Implementado:**
  - *Implementado:* OpenMP usa privatização + redução em duas fases; CUDA usa redução em árvore na *shared memory* para `mudancas` e `atomicAdd` global para `somas`/`contagens`.
  - *Alternativa:* Na GPU, seria possível aplicar privatização em *shared memory* ou redução segmentada após ordenação (*radix sort*) na Etapa 2.

---

## 5.2 Hierarquia de Memória, Localidade de Cache e Layout 1D (*Row-Major* vs *SoA*)

- **Definição:** Processadores modernos acessam a RAM através de caches hierárquicas pequenas e ultrarrápidas (L1 ~32–64 KB, L2 ~256 KB–1 MB, L3 ~4–32 MB) organizadas em blocos fixos chamados **linhas de cache** (normalmente **64 bytes** em CPUs x86-64). **Localidade espacial** significa acessar endereços consecutivos; **localidade temporal** significa reutilizar o mesmo dado em curto intervalo.
- **Funcionamento:** Quando a CPU lê `pontos[i*D + 0]`, o hardware traz automaticamente uma linha inteira de 64 bytes (16 floats). Se o código acessa `d = 0, 1, ..., 89` sequencialmente, aproveita 100% da linha trazida.
- **Como aparece no código:**
  - **Implementado nas 3 versões:** Vetores 1D contíguos em *row-major* (`pontos[i * D + d]`). Na CPU (`kmeans_seq.c` e `kmeans_omp.c`), o laço interno sobre `d` percorre memória perfeitamente contígua, e `centroides` (22,5 KB) cabe integralmente na cache L1! Além disso, `kmeans_omp.c` funde a acumulação local no mesmo laço para aproveitar `p[0..89]` ainda quente na L1 (localidade temporal).
- **Por que é relevante:** Como `pontos` ocupa **185,5 MB**, ele não cabe na cache L3. Minimizar releituras da RAM e manter acesso sequencial determina o desempenho real.
- **Alternativas e comparação:**
  - *Matriz de ponteiros (`float **`):* pior em CPU e GPU (alocações fragmentadas, *pointer chasing*, impossível copiar com um único `cudaMemcpy`).
  - *Layout **SoA** (*Structure of Arrays*): `pontos_T[d * N + i]`:*
    - Na **CPU**, *row-major* (`[N * D]`) costuma ser melhor ou equivalente para vetorizar em `d` quando `D = 90`.
    - Na **GPU (CUDA)**, o layout *row-major* faz com que threads adjacentes de um warp (`tid` e `tid+1`) acessem endereços distantes por `90 * 4 = 360 bytes` (**acesso não coalescido**). Transpor para **SoA** (`[D * N]`) na VRAM faria threads adjacentes lerem endereços adjacentes (4 bytes de distância = **coalescência perfeita**). *(Isso NÃO está implementado no código atual — é uma alternativa de otimização importante para citar na sabatina!)*

---

## 5.3 Concorrência em Memória Compartilhada: *Data Race*, *False Sharing* e Coerência de Cache

- **Definição:**
  - ***Data Race*:** acesso concorrente ao mesmo endereço por $\ge 2$ threads, sendo pelo menos um escrita, sem sincronização.
  - ***False Sharing*:** duas threads escrevem em variáveis **diferentes** que residem na **mesma linha física de cache (64 bytes)**.
- **Funcionamento:** CPUs multicore mantêm caches L1/L2 privadas coerentes usando protocolos de hardware como **MESI** (*Modified, Exclusive, Shared, Invalid*). Quando o núcleo 0 escreve em uma linha de cache, ele invalida a cópia dessa linha no núcleo 1. Se ambos escrevem repetidamente em posições adjacentes da mesma linha de 64 bytes, a linha fica "quicando" entre núcleos (*cache-line ping-pong*), degradando severamente o desempenho mesmo sem existir erro lógico.
- **Como aparece no código:** Em [kmeans_omp.c (L50, L286-L291)](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L286-L291), `CACHE_LINE_ELEMS = 16` arredonda `stride_somas` e `stride_cont` para múltiplos de 64 bytes, isolando os acumuladores privados de threads vizinhas. E `default(none)` + `convergiu` privado previnem *data races*.
- **Por que é relevante:** Em testes com `K = 8` (como `teste_5k.txt`), `contagens_locais` de uma thread ocuparia apenas 32 bytes (8 ints); sem *padding*, duas threads dividiriam exatamente a mesma linha de cache em cada um dos 5.000 pontos!
- **Alternativas e comparação:**
  - *Implementado:* Buffers privados com `stride` múltiplo de 16 elementos alocados via `malloc`.
  - *Alternativa 1 (`#pragma omp critical` / `atomic`):* zero memória extra, mas desempenho catastrófico por contenção.
  - *Alternativa 2 (`aligned_alloc(64, ...)` ou `posix_memalign`):* garante também que o **endereço base** comece alinhado a 64 bytes (o `malloc` padrão só garante 16 bytes).
  - *Alternativa 3 (`reduction(+:somas[:K*D])` do OpenMP 4.5+):* código mais conciso, mas delega o layout interno ao compilador e não garante persistência entre iterações.

---

## 5.4 Auto-vetorização SIMD e o Qualificador `restrict`

- **Definição:** **SIMD** (*Single Instruction, Multiple Data*) permite que um único núcleo de CPU execute a mesma operação aritmética em 4, 8 ou 16 `float`s simultaneamente (registradores SSE 128 bits, AVX/AVX2 256 bits, AVX-512 512 bits). O qualificador C99 `restrict` promete ao compilador que dois ponteiros não se sobrepõem na memória (*no aliasing*).
- **Funcionamento:** Para transformar `for (d = 0; d < 90; d++) soma_local_c[d] += p[d];` em instruções vetoriais AVX, o compilador precisa ter certeza de que escrever em `soma_local_c[d]` não altera nenhum `p[d+k]`. Sem essa garantia, o compilador gera código escalar (1 float por vez) ou insere checagens em tempo de execução.
- **Como aparece no código:** Em [kmeans_omp.c (L337-L343, L372, L377, L399, L418, L425, L436)](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L337-L343), todos os ponteiros críticos internos levam `restrict`, potencializando o paralelismo intra-núcleo (SIMD) combinado ao paralelismo inter-núcleos (OpenMP) sob `-O3`.
- **Alternativas:** Intrínsecos explícitos (`<immintrin.h>`, `_mm256_fmadd_ps`) ou `#pragma omp simd` ofereceriam controle manual, mas reduziriam a portabilidade entre arquiteturas x86 e ARM.

---

## 5.5 Aritmética de Ponto Flutuante (IEEE-754) e Não Associatividade

- **Definição:** Números `float` (32 bits) possuem 1 bit de sinal, 8 de expoente e 23 de mantissa (~7 dígitos decimais). Devido ao arredondamento a cada operação, a soma em ponto flutuante **não é associativa**: $(a + b) + c \ne a + (b + c)$ em geral.
- **Como aparece no código:**
  - **`kmeans_seq.c` vs `kmeans_omp.c` (1 thread):** somam exatamente na ordem `i = 0, 1, ..., N-1` $\rightarrow$ resultado bit-a-bit idêntico (`diff -q` OK).
  - **`kmeans_omp.c` ($P > 1$ threads):** soma primeiro em blocos locais por thread e depois combina entre threads $\rightarrow$ ordem diferente, mas determinística para um mesmo $P$.
  - **`kmeans_cuda.cu`:** `atomicAdd` global soma na ordem aleatória em que warps/blocos chegam ao controlador de memória $\rightarrow$ resultado **não determinístico** entre execuções, com pequenas variações na casa de $10^{-4}$ (sem prejuízo à qualidade global do SSE).
  - **`calcular_sse`:** promove explicitamente para `double` (64 bits, 52 bits de mantissa $\approx$ 15–17 dígitos) para evitar perda de significância na soma global.
- **Alternativas:** Acumular `somas` em `double` na CPU (ou `atomicAdd` em `double` na GPU, suportado a partir de Compute Capability 6.0 — Pascal) reduziria drasticamente o erro de arredondamento e divergências entre versões, com custo baixo na CPU e custo moderado/alto em GPUs *consumer* com poucas unidades FP64 (como a GT 1030).

---

## 5.6 Lei de Amdahl, Speedup, Eficiência, *Oversubscription* e *First-Touch* NUMA

- **Definição e fórmulas:**
  $$\text{Speedup: } S(p) = \frac{T_{\text{seq}}}{T_p} \qquad \text{Eficiência: } E(p) = \frac{S(p)}{p} \times 100\% \qquad \text{Lei de Amdahl: } S(p) \le \frac{1}{(1-f) + \frac{f}{p}}$$
- **Como aparece nos dados reais do projeto ([kmeans_omp.c:L8-L14](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L8-L14)):**
  - Com 1 thread: $T = 70,43\text{ s}$ vs $T_{\text{seq}} = 70,22\text{ s}$ ($E = 99,7\%$) — comprova que o *overhead* estrutural do OpenMP é praticamente nulo (~0,3%).
  - Com 2 threads: $S = 1,85\times$, $E = 92,3\%$ — escalabilidade excelente.
  - Com 4 threads: $S = 3,00\times$, $E = 75,1\%$ — começo de contenção de banda de memória / turbo boost menor com todos os núcleos ativos.
  - Com 8 threads: $S = 4,74\times$, $E = 59,3\%$.
  - Com 16 e 32 threads: $S = 4,69\times$ ($E = 29,3\%$) e $S = 5,13\times$ ($E = 16,0\%$) — platô clássico causado por **saturação de núcleos físicos, *oversubscription* e gargalo de largura de banda da RAM**.
- **Política *First-Touch* (NUMA):** Em Linux, páginas de memória só são alocadas fisicamente quando tocadas pela primeira vez. Os buffers `somas_locais` e `contagens_locais` só recebem `memset` dentro da região paralela (pela própria thread dona), respeitando *first-touch*; já `pontos` é preenchido na thread master durante `carregar_dados`.

---

## 5.7 Arquitetura GPU CUDA: SIMT, Warps, Memória Compartilhada, *Bank Conflicts* e Streams

- **Definição e funcionamento:**
  - **SIMT e Warps:** GPUs NVIDIA executam threads em grupos de **32 threads (warps)** que executam a mesma instrução simultaneamente. Blocos com menos de 32 threads desperdiçam *lanes* do warp.
  - **Ocupação (*Occupancy*):** Razão entre warps ativos por SM e o máximo suportado pelo hardware. GPUs não têm caches gigantes como CPUs; elas escondem latência de VRAM alternando instantaneamente entre dezenas de warps prontos.
  - **Memória Compartilhada e Bancos (*Banks*):** A `__shared__` memory é dividida em 32 bancos de 4 bytes. Se várias threads de um mesmo warp acessarem endereços diferentes que caem no **mesmo banco**, os acessos são serializados (*bank conflict*).
  - **Execução Assíncrona e Streams:** Lançamentos de kernels (`<<<...>>>`) são assíncronos em relação à CPU, mas enfileirados em ordem FIFO dentro do mesmo *stream* (stream padrão 0). `cudaMemcpy` síncrono bloqueia a CPU até todos os comandos anteriores no stream terminarem.
- **Como aparece no código ([kmeans_cuda.cu](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu)):**
  - **Implementado:** Transferência única H2D antes do laço; redução em árvore na `__shared__` memory na Etapa 1; `atomicAdd` global na Etapa 2; normalização coalescida com $K \times D$ threads.
  - **Alternativas de maior desempenho (não implementadas):**
    1. Redução em *shared memory* com endereçamento sequencial (`for (passo = blockDim.x/2; passo > 0; passo >>= 1)`) ou *warp shuffle* (`__shfl_down_sync`) para eliminar *bank conflicts* da linha 323 (`2 * passo * threadIdx.x`).
    2. Privatização da Etapa 2 em *shared memory* (viável para $K=64, D=90$ pois ocupa 22,5 KB < 48 KB).
    3. Alocação de `centroides` em `__constant__` ou `__shared__` memory (já que todas as threads leem os mesmos 22,5 KB).
    4. Layout SoA `[D * N]` para `d_pontos` garantindo leitura global 100% coalescida.
    5. `cudaEvent_t` ou `cudaDeviceSynchronize()` para cronometria exata na GPU.

---

# Ciclo 6 — Análise Crítica e Situações Hipotéticas

*Objetivo desta etapa: avaliar criticamente todo o código com honestidade técnica, distinguindo **fatos observáveis**, **inferências** e **sugestões**, e prever com rigor como o sistema se comporta em casos extremos e situações hipotéticas.*

## 6.1 Inventário Crítico (Fatos Observáveis vs Inferências vs Sugestões)

| Severidade | Local | Fato Observável no Código | Impacto / Inferência | Sugestão de Correção / Melhoria |
| :--- | :--- | :--- | :--- | :--- |
| **Bug Real** | [executar.sh:L93](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/executar.sh#L93) | Chama `./kmeans_cuda ... "$SKIP_COL0" centroides_cuda.txt` sem passar `<num_threads_block>`. | `kmeans_cuda` exige `argc >= 8` e lê `num_threads_block = atoi(argv[7])`. `atoi("centroides_cuda.txt")` retorna `0`, disparando `"Erro: parâmetros inválidos"` e abortando (`set -e`). | Passar o tamanho de bloco (ex.: `256` ou um laço de blocos) antes de `centroides_cuda.txt`. |
| **Bug de Cronometria** | [kmeans_cuda.cu:L515](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L515) | `t_fim = tempo_atual_seg()` é chamado logo após sair do `for`, sem `cudaDeviceSynchronize()`. | Os 2 kernels assíncronos de `etapa_atualizacao` da **última iteração** ainda podem estar rodando na GPU quando `t_fim` é gravado, subestimando ligeiramente o tempo (em especial para `max_iter` pequeno). | Chamar `cudaDeviceSynchronize()` imediatamente antes de `t_fim` (ou usar `cudaEventRecord`). |
| **Gargalo Crítico** | [kmeans_cuda.cu:L367-L370](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L367-L370) | `etapa_atualizacao_par_acumulacao` faz `1 + D` (91) `atomicAdd` diretamente na memória global por ponto. | ~46,9 milhões de atômicos globais por iteração geram forte contenção em clusters populosos, podendo tornar a Etapa 2 mais lenta do que o esperado na GPU. | Privatizar acumuladores por bloco em `__shared__` memory (quando $K \cdot D$ couber) e reduzir para global ao final do bloco. |
| **Gargalo de Memória** | [kmeans_cuda.cu:L290, L365](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L290) | `d_pontos` usa layout `[N * D]` (*row-major*) com 1 thread por ponto. | Threads adjacentes de um warp leem com *stride* de $90 \times 4 = 360$ bytes (acesso não coalescido), desperdiçando largura de banda da VRAM. | Transpor `d_pontos` para layout SoA `[D * N]` na GPU e colocar `d_centroides` em `__shared__`/`__constant__`. |
| **Bug Potencial** | [validar_sklearn.py:L24, L33](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/validar_sklearn.py#L24) | Usa `_, contagens = np.unique(kmeans.labels_, return_counts=True)` e depois indexa `contagens[c]` para `c in range(K)`. | Se qualquer cluster ficar vazio, `len(contagens) < K`, causando `IndexError` ou associação errada de contagens aos índices. | Substituir por `contagens = np.bincount(kmeans.labels_, minlength=K)`. |
| **Limitação de Robustez** | [kmeans_seq.c:L139](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L139) (e OMP/CUDA) | Buffer fixo `char linha[16384];` na leitura CSV e conversão via `atoi()`. | Linhas maiores que 16.383 bytes (ex.: $D > 1500$) são partidas em duas chamadas `fgets`, corrompendo o *parsing*. `atoi()` ignora silenciosamente lixo textual em `skip_col0`. | Usar `getline()` (POSIX) e `strtol()` com checagem de `endptr` e `errno`. |
| **Trabalho Redundante** | [kmeans_seq.c:L368-L374](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L368-L374) (e OMP/CUDA) | Executa `etapa_atualizacao` mesmo quando `mudancas == 0`. | Na iteração exata de convergência, os centróides não mudam, então a última atualização é redundante (embora pequena frente à atribuição). | Testar `if (mudancas == 0) { iter++; break; }` antes da atualização (respeitando que `contagens` já está válido desde a iteração anterior). |
| **Alinhamento Parcial** | [kmeans_omp.c:L290-L291](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L290-L291) | Usa `malloc()` para buffers com *padding* de 64 bytes. | `malloc` garante alinhamento de 16 bytes, não 64; logo, o início do bloco de cada thread pode cair desalinhado em até 48 bytes da fronteira física de cache. | Usar `aligned_alloc(64, ...)` ou `posix_memalign(&ptr, 64, ...)`. |
| **Inconsistência Menor** | [kmeans_cuda.cu:L26](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L26) e [readme.md:L31](file:///c:/Users/RAFS/Desktop/CoPa_TP1/readme.md#L31) | Comentários mencionam `N=5001` para `teste_5k.txt`. | Verificado no arquivo real: `teste_5k.txt` tem **5.000 linhas**. Passar `5001` dispara `"Erro: arquivo contém apenas 5000 registros (esperado 5001)."`. | Atualizar documentação/comentário para `5000`. |
| **Rigor de Benchmark** | [benchmark_oficial.sh](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/benchmark_oficial.sh) | Executa apenas 1 vez cada configuração. | Ruído transitório do SO (processos em segundo plano, escalonamento de frequência) pode distorcer uma única medição. | Repetir 3 a 5 vezes e reportar mediana + desvio padrão. |

---

## 6.2 Análise de Situações Hipotéticas ("O que aconteceria se...?")

### Hipótese 1: E se removêssemos `int convergiu = (mudancas == 0);` em `kmeans_omp.c` ([L409](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L409)) e testássemos `if (mudancas == 0)` na linha 444?
- **Análise baseada no código:** Na linha 444, **ainda há** uma barreira implícita logo antes (ao final do segundo `#pragma omp for`, linha 441). Portanto, naquele exato ponto, todas as threads entrariam juntas no `if (mudancas == 0)`. **PORÉM**, se o `if` falhar (`mudancas != 0`), uma thread mais rápida pode dar a volta no `for (iter++)`, zerar seus buffers locais rapidamente e entrar no `#pragma omp single { mudancas = 0; }` ([L358-L361](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L358-L361)) **enquanto outra thread ainda está avaliando `if (mudancas == 0)` na linha 444**! Essa thread atrasada leria `mudancas == 0`, executaria `break` e sairia do laço antes das demais — levando a **deadlock** na próxima barreira (`single` ou `omp for`), pois o restante do time estaria esperando por ela!
- **Conclusão:** A variável privada `convergiu` antes do segundo `omp for` (que impõe uma barreira antes de qualquer thread voltar ao início do laço) é **estruturalmente indispensável** para eliminar esse *data race* entre iterações!

### Hipótese 2: E se substituíssemos `if (indice < N) { ... }` por `if (indice >= N) return;` na linha 289 de `kmeans_cuda.cu`?
- **Análise baseada no código:** Sempre que `N` não for múltiplo exato de `num_threads_block` (ex.: `N = 515345` e `num_threads_block = 32` $\rightarrow$ resto `1`, logo 31 threads excedentes no último bloco), essas 31 threads dariam `return` antes de chegar ao `__syncthreads()` ([L319, L327](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L319)).
- **Comportamento:** Em CUDA, comportamento indefinido (*undefined behavior*) — tipicamente **travamento (deadlock)** do último bloco ou resultados corrompidos em `mudancas_bloco[]` (pois posições não escritas manteriam lixo de memória compartilhada). *(Nota de precisão: em arquiteturas Volta+ com Independent Thread Scheduling o hardware pode evitar deadlock em alguns casos, mas o lixo de `mudancas_bloco[threadIdx.x]` ainda corromperia a soma de mudanças e a especificação CUDA proíbe expressamente `__syncthreads()` em código divergente).*

### Hipótese 3: E se executássemos `kmeans_cuda` com `num_threads_block = 2048` ou `num_threads_block = 1`?
- **Com `num_threads_block = 2048`:** `main` aceita (`2048 > 0`), mas todas as GPUs NVIDIA atuais têm limite máximo de **1024 threads por bloco**. Ao lançar `etapa_atribuicao_mudancas`, o kernel não executa, `cudaGetLastError()` retorna `cudaErrorInvalidConfiguration` (`invalid configuration argument`), `verificar_cuda` imprime o erro em `stderr`, libera a memória e encerra com código `1`.
- **Com `num_threads_block = 1`:** O programa executa corretamente (`n_blocks = 515345`), mas cada bloco ocupa 1 warp inteiro de 32 *lanes* com **31 *lanes* desperdiçadas** (eficiência máxima de 3,1% por warp!), além de realizar até 515.345 `atomicAdd` globais em `d_mudancas` (a redução em *shared memory* não reduz nada quando `blockDim.x == 1`). O tempo de execução tende a degradar drasticamente. *(O valor exato em segundos depende do modelo específico de GPU, não podendo ser determinado apenas pelo código).*

### Hipótese 4: E se passássemos uma base com $N = 10.000.000$ pontos e $D = 90$?
- **Memória:** `pontos` precisaria de $10^7 \times 90 \times 4\text{ bytes} = 3,6\text{ GB}$ na RAM (e mais 3,6 GB na VRAM no CUDA).
  - Em uma GPU com 2 GB de VRAM (como a **NVIDIA GT 1030** mencionada no `readme.md`), `cudaMalloc` de `d_pontos` falharia imediatamente com `cudaErrorMemoryAllocation` (*out of memory*), capturado limpo por `verificar_cuda`.
  - Na CPU (com RAM suficiente), os cálculos de índice `(size_t)i * (size_t)D` suportam até $9 \times 10^8$ sem *overflow* de `int` (pois o cast é `size_t`), **mas** `int N` e `int i` continuam limitados a $2.147.483.647$ ($2^{31}-1$).

### Hipótese 5: E se um arquivo CSV tiver uma linha corrompida com texto (`"abc"`) no meio dos dados ou tiver menos que `N` linhas?
- **Texto inválido (`"abc"`):** `strtof(ptr, &fim)` não consegue ler nenhum número e devolve `fim == ptr`. O `if (fim == ptr)` ([kmeans_seq.c:L155](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L155)) detecta imediatamente, imprime `"Erro de parsing na linha X, coluna Y."`, fecha o arquivo, libera memória e encerra com código `1`.
- **Menos que `N` linhas:** O `while` termina com `i < km->N`, dispara `"Erro: arquivo contém apenas %d registros (esperado %d)."` ([L166-L169](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L166-L169)) e encerra limpo.
- **Mais que `N` linhas:** O `while (i < km->N && ...)` simplesmente lê apenas os primeiros `N` registros e ignora o restante — comportamento útil para testar subconjuntos sem precisar criar novos arquivos!

### Hipótese 6: E se um cluster ficar vazio em todas as versões?
- **`kmeans_seq.c`, `kmeans_omp.c` e `kmeans_cuda.cu`:** Todos protegem a normalização com `if (contagens[c] > 0)` (ou `if (total_c > 0)`), preservando intactas as coordenadas anteriores daquele centróide e evitando `NaN`.
- **`validar_sklearn.py`:** O `KMeans` do `scikit-learn` trata clusters vazios internamente (realocando o centróide para o ponto mais distante), mas se mesmo assim ao final algum rótulo não aparecer em `kmeans.labels_`, a linha 24 (`np.unique`) encurtará `contagens` e causará `IndexError` na linha 33.

### Hipótese 7: E se aumentarmos `D` para 5.000 em um arquivo CSV?
- Cada linha teria facilmente mais de 40.000 caracteres, ultrapassando `char linha[16384]`. A primeira chamada `fgets` leria apenas os primeiros 16.383 bytes; o laço `for (int d = 0; d < km->D; d++)` chegaria ao `'\0'` no meio da linha, `strtof` retornaria `fim == ptr` e o programa abortaria com erro de *parsing* na linha 1.

---

# Ciclo 7 — Preparação para a Sabatina

*Objetivo desta etapa: treinar respostas estruturadas, técnicas e defensáveis. Para cada pergunta abaixo, estude não só a resposta, mas o **raciocínio**, a **ancoragem no código** e as **perguntas complementares** que um avaliador experiente costuma encadear.*

---

## Nível Básico

### B1. Qual problema o seu projeto resolve e por que vocês implementaram três versões diferentes do mesmo algoritmo?
- **Resposta:** O projeto implementa o algoritmo de agrupamento não supervisionado **K-means (Lloyd)** sobre bases reais de grande porte (`YearPredictionMSD`, 515.345 pontos × 90 dimensões, 64 clusters, 50 iterações). As três versões existem para comparar paradigmas de execução: `kmeans_seq.c` serve como linha de base (*baseline*) de desempenho ($T_{\text{seq}}$) e referência de corretude; `kmeans_omp.c` explora paralelismo de memória compartilhada em CPU multicore (1 a 32 threads); e `kmeans_cuda.cu` explora paralelismo massivo em GPU NVIDIA (modelo heterogêneo Host/Device).
- **Raciocínio:** Na disciplina de Computação Paralela, não basta paralelizar — é obrigatório medir *speedup* contra um sequencial bem escrito e validar que o paralelismo não quebrou a corretude matemática.
- **Relação com o código:** [kmeans_seq.c](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c), [kmeans_omp.c](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c), [kmeans_cuda.cu](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu) e [validar_sklearn.py](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/validar_sklearn.py).
- **Perguntas complementares possíveis:** *"Por que vocês escolheram o dataset YearPredictionMSD e esses parâmetros ($K=64, 50$ iterações)?"* (Resposta: porque com esses parâmetros o sequencial demanda dezenas de segundos — ~70 s — superando com folga o mínimo de 10 s para amortizar ruídos de medição).

### B2. Como o K-means decide quando parar e como vocês garantem que todas as versões partem exatamente do mesmo estado inicial?
- **Resposta:** O algoritmo para quando ocorre **convergência exata** (nenhum ponto troca de cluster na iteração, isto é, `mudancas == 0`) ou ao atingir o limite `max_iter`. Para garantir o mesmo ponto de partida e trajetória comparável em todas as versões (inclusive no `scikit-learn`), adotamos **inicialização determinística**: os primeiros $K$ pontos da base de dados são copiados diretamente como os $K$ centróides iniciais, e `cluster_assoc` é preenchido com `-1`.
- **Raciocínio:** Se usássemos inicialização aleatória (`rand()`), cada execução convergiria para um ótimo local diferente, tornando impossível validar via `diff` e distorcendo a comparação justa de tempo (pois diferentes sementes exigem números diferentes de iterações).
- **Relação com o código:** `inicializar_centroides` em [kmeans_seq.c:L183-L190](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L183-L190), [kmeans_omp.c:L193-L200](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L193-L200), [kmeans_cuda.cu:L238-L245](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L238-L245) e `init=dados[:K].copy()` em [validar_sklearn.py:L15](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/validar_sklearn.py#L15).
- **Perguntas complementares possíveis:** *"Na prática de Machine Learning, escolher os primeiros $K$ pontos é a melhor inicialização?"* (Resposta: não — se os dados estiverem ordenados, os $K$ primeiros pontos podem estar muito próximos entre si; em produção usa-se *K-means++*, mas aqui o determinismo foi priorizado para benchmark e validação).

### B3. Por que o tempo de leitura do arquivo não entra no `Tempo K-means`?
- **Resposta:** Porque a leitura de disco e o *parsing* de texto CSV são operações limitadas por I/O (e sequenciais neste projeto), não fazendo parte do núcleo computacional paralelizado. Medimos `Tempo de I/O` e `Tempo K-means` separadamente para isolar o desempenho real das estratégias de paralelização.
- **Raciocínio:** Pela Lei de Amdahl, incluir segundos de leitura sequencial de disco mascararia o real *speedup* do algoritmo paralelo em memória.
- **Relação com o código:** `t_io_ini`/`t_io_fim` vs `t_ini`/`t_fim` em [kmeans_seq.c:L351-L377](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L351-L377), [kmeans_omp.c:L302-L456](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L302-L456) e [kmeans_cuda.cu:L482-L515](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L482-L515).
- **Perguntas complementares possíveis:** *"E quanto às transferências CPU $\leftrightarrow$ GPU no CUDA? Elas entram no `Tempo K-means`?"* (Resposta: no código atual, `copiar_kmeans_para_device` está antes de `t_ini` e `copiar_resultados_para_host` está depois de `t_fim`, medindo apenas o laço na GPU + os 4 bytes de `d_mudancas` por iteração; para avaliação ponta-a-ponta, é importante reportar também o custo PCIe).

---

## Nível Intermediário

### I1. Por que o algoritmo usa vetores 1D contíguos (`pontos[i * D + d]`) e dispensa `sqrtf` no cálculo de distância?
- **Resposta:** O layout 1D contíguo elimina indireção dupla de ponteiros (`float **`), maximiza a localidade espacial nas caches L1/L2/L3 da CPU e permite transferir toda a matriz para a GPU em um único `cudaMemcpy`. Já a remoção de `sqrtf` baseia-se no fato de que a raiz quadrada é estritamente monotônica crescente em $[0, \infty)$: minimizar $\|p - \mu\|_2^2$ escolhe exatamente o mesmo centróide que minimizar $\|p - \mu\|_2$, economizando $N \cdot K$ raízes quadradas caras por iteração.
- **Raciocínio:** Ambas são otimizações algorítmicas e de memória que beneficiam já a versão sequencial — fundamental para não inflar artificialmente o *speedup* com um sequencial propositalmente lento.
- **Relação com o código:** `alocar_kmeans` ([kmeans_seq.c:L67-L71](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L67-L71)) e cálculo de `dist_sq` ([kmeans_seq.c:L217-L220](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L217-L220)).
- **Perguntas complementares possíveis:** *"Na Etapa 2 do sequencial e do OpenMP, por que vocês calculam `inv_count = 1.0f / contagens[c]` antes do laço em `d`?"* (Resposta: *strength reduction* — troca $D$ divisões por 1 divisão + $D$ multiplicações, que têm latência muito menor).

### I2. Explique como o `kmeans_omp.c` evita condições de corrida na Etapa 2 sem usar `critical` nem `atomic`, e por que fundiu a Etapa 1 com a acumulação da Etapa 2.
- **Resposta:** Antes do laço principal, pré-alocamos dois buffers privados por thread (`somas_locais` e `contagens_locais`) separados por múltiplos de 64 bytes (`CACHE_LINE_ELEMS = 16`). Durante o primeiro `#pragma omp for schedule(static) reduction(+:mudancas)`, cada thread encontra o `melhor_c` do ponto `i` e acumula `p[0..D-1]` diretamente na sua fatia exclusiva (`minha_soma` e `minha_cont`) — zero contenção e zero *data race*. Fundir a acumulação nesse mesmo laço faz com que `p` seja lido da RAM apenas **1 vez por iteração** em vez de 2 (pois `pontos` tem ~185,5 MB e não cabe na L3). Depois, um segundo `#pragma omp for` paraleliza por cluster (`c = 0..K-1`) a redução dos buffers privados de todas as threads e a normalização.
- **Raciocínio:** Combina eliminação de contenção (privatização), proteção de hardware (*padding* contra *false sharing*) e redução de tráfego de memória (*loop fusion*).
- **Relação com o código:** [kmeans_omp.c:L286-L299](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L286-L299) e [L370-L441](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L370-L441).
- **Perguntas complementares possíveis:** *"O que aconteceria se vocês usassem `schedule(dynamic)` em vez de `schedule(static)`?"* (Resposta: adicionaria *overhead* de fila de tarefas sem ganho de balanceamento, pois todos os pontos têm carga idêntica de $K \cdot D$ operações, além de piorar a localidade de cache).

### I3. Em `kmeans_cuda.cu`, como funciona a contagem de mudanças (`mudancas`) na Etapa 1 e por que não chamamos `atomicAdd` diretamente para cada ponto?
- **Resposta:** Chamar `atomicAdd` na memória global para cada ponto que muda geraria até $515.345$ operações atômicas competindo pelo mesmo endereço `d_mudancas` na iteração 0. Em vez disso, o kernel `etapa_atribuicao_mudancas` usa um vetor em memória compartilhada dinâmica (`extern __shared__ int mudancas_bloco[]`) de tamanho `blockDim.x`: cada thread grava `0` ou `1`, todas sincronizam com `__syncthreads()`, e uma redução em árvore de $\lceil \log_2(\text{blockDim.x}) \rceil$ passos soma tudo em `mudancas_bloco[0]`. Por fim, apenas `threadIdx.x == 0` (se `mudancas_bloco[0] > 0`) faz 1 único `atomicAdd` global por bloco.
- **Raciocínio:** Explora a memória *on-chip* rápida do SM para reduzir em até `blockDim.x` vezes a contenção na VRAM global.
- **Relação com o código:** [kmeans_cuda.cu:L285-L335](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L285-L335) e lançamento na [L345](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L345).
- **Perguntas complementares possíveis:** *"Por que o kernel não faz `if (indice >= N) return;` antes do cálculo?"* (Resposta: porque todas as threads do bloco devem alcançar os `__syncthreads()` da redução para evitar *deadlock* e inicializar `mudancas_bloco[threadIdx.x] = 0`).

### I4. Como vocês validaram que o algoritmo em C está matematicamente correto, e por que o `validar_sklearn.py` precisa de tantos parâmetros específicos?
- **Resposta:** Criamos um oráculo independente em Python usando `sklearn.cluster.KMeans` sobre `teste_5k.txt` ($N=5000, D=90, K=8, \text{max\_iter}=20$). Para que o `scikit-learn` execute exatamente o mesmo algoritmo que o código em C, fixamos `dtype=np.float32`, fatiamos `[:, 1:]` (pular coluna 0), passamos `init=dados[:K].copy()` com `n_init=1`, `tol=0.0` (sem parada precoce por tolerância) e `algorithm="lloyd"`. Comparamos então iterações, `inertia_` (SSE), contagem por cluster e coordenadas dos centróides.
- **Raciocínio:** Validar OpenMP/CUDA apenas contra `kmeans_seq.c` provaria consistência interna, mas não garantiria que o próprio `kmeans_seq.c` estivesse livre de erros conceituais. O `scikit-learn` fecha esse elo com validação externa.
- **Relação com o código:** [validar_sklearn.py:L10-L33](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/validar_sklearn.py#L10-L33) e [test_run.sh:L1-L8](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/test_run.sh#L1-L8).
- **Perguntas complementares possíveis:** *"Por que o `benchmark_oficial.sh` só roda `diff -q` para `T = 1` thread?"* (Resposta: por causa da não associatividade da soma em `float` IEEE-754 quando $P > 1$, que pode gerar diferença de 1 dígito na 4ª casa decimal sem indicar erro).

---

## Nível Avançado

### A1. Em `kmeans_omp.c`, o que aconteceria se removêssemos a linha `int convergiu = (mudancas == 0);` ([L409](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L409)) e testássemos `if (mudancas == 0)` diretamente na linha 444?
- **Resposta:** Criaria uma condição de corrida sutil entre iterações consecutivas que poderia provocar **deadlock**. Mesmo havendo uma barreira implícita ao fim do segundo `omp for` (L441), se `mudancas != 0`, uma thread mais rápida pode avançar para a iteração `iter + 1`, zerar seus buffers locais e executar `#pragma omp single { mudancas = 0; }` (L358) enquanto uma thread atrasada ainda está lendo `mudancas` na linha 444. A thread atrasada leria `0`, sairia do laço com `break`, e o restante das threads travaria eternamente na barreira seguinte.
- **Raciocínio:** Dentro de uma região paralela persistente que engloba um `for`, qualquer variável compartilhada modificada no início da iteração seguinte precisa ser lida e isolada em variável privada **antes** de uma barreira que impeça qualquer thread de iniciar a próxima iteração.
- **Relação com o código:** [kmeans_omp.c:L358-L361](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L358-L361), [L409](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L409) e [L444-L447](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L444-L447).
- **Perguntas complementares possíveis:** *"Haveria outra forma de evitar esse problema sem a variável `convergiu`?"* (Resposta: sim — colocar uma barreira explícita `#pragma omp barrier` após o `if (mudancas == 0) break;` antes de voltar ao topo do `for`, mas salvar em `convergiu` antes do segundo `omp for` reaproveita a barreira já existente sem adicionar nenhuma barreira extra!).

### A2. Analisando os resultados oficiais no cabeçalho do `kmeans_omp.c`, por que o speedup sobe até 4,74x com 8 threads e estagna em 4,69x (16 threads) e 5,13x (32 threads)?
- **Resposta:** A estagnação decorre da combinação de três gargalos clássicos de arquitetura multicore:
  1. **Saturação de núcleos físicos e *oversubscription*:** uma vez ocupados todos os núcleos físicos (e eventual SMT/Hyper-Threading), threads adicionais não adicionam unidades de execução; elas disputam o escalonador do SO gerando trocas de contexto e poluição de cache.
  2. **Saturação da largura de banda de memória:** cada iteração transmite 185,5 MB de `pontos` da RAM. Com muitos núcleos lendo em paralelo, o barramento de memória principal torna-se o limitante (*memory-bound*).
  3. **Aumento do overhead paralelo:** a redução global (`for t = 0..nthreads-1`), as barreiras de sincronização e o tamanho total dos buffers privados (`32 × 23 KB ≈ 737 KB`) crescem proporcionalmente a $P$.
- **Raciocínio:** Isso explica por que a eficiência cai de 92,3% (2 threads) para 16,0% (32 threads) — comportamento esperado e previsto pela Lei de Amdahl combinada aos limites físicos de memória e núcleos.
- **Relação com o código:** Tabela de resultados em [kmeans_omp.c:L8-L14](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L8-L14) e `omp_set_dynamic(0)` na [L269](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L269).
- **Perguntas complementares possíveis:** *"Por que `omp_set_dynamic(0)` foi importante para esse experimento?"* (Resposta: sem ele, o OpenMP poderia reduzir silenciosamente 32 threads para o número de núcleos da máquina, mascarando o *oversubscription*).

### A3. Se você tivesse que otimizar ainda mais o `kmeans_cuda.cu` para dobrar ou triplicar o desempenho na GPU, quais modificações concretas faria e por quê?
- **Resposta:** Eu priorizaria cinco mudanças técnicas em ordem de impacto:
  1. **Privatização da Etapa 2 em *shared memory*:** eliminar os ~46,9 milhões de `atomicAdd` globais por iteração em `etapa_atualizacao_par_acumulacao` ([L367-L370](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L367-L370)), acumulando primeiro em `__shared__` por bloco (como $64 \times 90 \times 4 = 22,5\text{ KB} < 48\text{ KB}$, cabe no SM!) e fazendo apenas 1 `atomicAdd` global por bloco ao final.
  2. **Transposição de `d_pontos` para layout SoA (`[D * N]`):** eliminar o *stride* de 360 bytes entre threads adjacentes de um warp, garantindo leitura global 100% coalescida.
  3. **Cachear `d_centroides` (22,5 KB) em `__shared__` ou `__constant__` memory:** como todas as threads leem os mesmos centróides na Etapa 1, isso elimina releituras repetidas na VRAM.
  4. **Usar blocos múltiplos de 32 (128 ou 256) e redução sem *bank conflicts*:** evitar subutilização de warps (< 32 threads) e trocar `2 * passo * threadIdx.x` ([L323](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L323)) por redução sequencial ou *warp shuffle* (`__shfl_down_sync`).
  5. **Corrigir a cronometria:** inserir `cudaDeviceSynchronize()` antes de `t_fim` ([L515](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L515)) ou migrar para `cudaEventRecord` / `cudaEventElapsedTime`.
- **Raciocínio:** Ataca diretamente os três grandes vilões de performance em CUDA: contenção atômica global, falta de coalescência de memória e baixa ocupação/desperdício de warps.
- **Relação com o código:** [kmeans_cuda.cu:L281-L386](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L281-L386) e [L501-L516](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L501-L516).
- **Perguntas complementares possíveis:** *"O que aconteceria com a otimização #1 (privatização em *shared memory*) se $K = 512$ e $D = 90$?"* (Resposta: $512 \times 90 \times 4 = 180\text{ KB}$, que excede a *shared memory* do SM; nesse caso seria preciso dividir o cálculo em *tiles* de clusters ou recorrer à ordenação por cluster + redução segmentada).

### A4. Como você modificaria o programa para atender a uma nova exigência: parar o K-means quando o deslocamento máximo dos centróides for menor que uma tolerância $\epsilon = 10^{-4}$ (em vez de exigir `mudancas == 0`)?
- **Resposta:** Na fase de normalização (onde calculamos cada nova coordenada `novo_val = soma / count`), calcularíamos a diferença quadrática `(novo_val - cent_antigo)^2` antes de sobrescrever `centroides[c * D + d]`, acumulando o deslocamento quadrático de cada cluster (`desloc_c`) e reduzindo o máximo (ou soma global, norma de Frobenius ao quadrado) entre todos os clusters.
  - Em **OpenMP**, basta usar `reduction(max:max_desloc)` (ou `reduction(+:soma_desloc)`) no segundo `#pragma omp for` sobre `c = 0..K-1`, e parar se `max_desloc < eps * eps`.
  - Em **CUDA**, o kernel `etapa_atualizacao_par_normalizacao` calcularia `(novo - antigo)^2`, faria redução em *shared memory* por bloco e 1 `atomicAdd` em `d_desloc_total`, copiando esse único `float` (4 bytes) para a CPU testar `desloc_total < eps * eps`. (Poderia até eliminar a necessidade de transferir `d_mudancas`!).
- **Raciocínio:** Evita desperdiçar dezenas de iterações quando apenas 2 ou 3 pontos ruidosos ficam alternando entre dois clusters vizinhos sem mover perceptivelmente os centróides — exatamente como o parâmetro `tol` do `scikit-learn`.
- **Relação com o código:** `etapa_atualizacao` ([kmeans_seq.c:L269-L279](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L269-L279)), Etapa 2b ([kmeans_omp.c:L434-L440](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L434-L440)) e Kernel 3 ([kmeans_cuda.cu:L375-L386](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L375-L386)).

### A5. O que o código atual faz se encontrarmos um bug de execução assíncrona dentro de um kernel CUDA (por exemplo, um acesso ilegal à memória)? `cudaGetLastError()` logo após o lançamento captura esse erro?
- **Resposta:** Não imediatamente! `cudaGetLastError()` logo após `kernel<<<...>>>(...)` captura apenas **erros síncronos de configuração de lançamento** (como `blockDim.x > 1024` ou excesso de *shared memory*). Erros assíncronos ocorridos *durante* a execução do kernel na GPU (como acesso fora dos limites da VRAM) só são reportados na próxima chamada CUDA sincronizadora (como `cudaMemcpy` ou `cudaDeviceSynchronize()`).
- **Raciocínio:** Como o lançamento de kernels é assíncrono, a CPU já executou `cudaGetLastError()` antes mesmo de a GPU terminar de rodar o kernel.
- **Relação com o código:** [kmeans_cuda.cu:L347-L349](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L347-L349) e [L399-L408](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L399-L408) — na Etapa 1 o `cudaMemcpy` na L348 sincroniza e pegaria um erro do Kernel 1; na Etapa 2, um erro assíncrono dos Kernels 2 ou 3 só apareceria na iteração seguinte ou em `copiar_resultados_para_host`.

---

# Ciclo 8 — Revisão Integradora

*Objetivo desta etapa: consolidar todo o sistema em uma visão de alta densidade técnica e treinar uma apresentação oral estruturada para abrir bem a sabatina.*

## 8.1 Visão técnica integrada do sistema completo

O projeto `CoPa_TP1` implementa o algoritmo de Lloyd para K-means ($O(I \cdot N \cdot K \cdot D)$) sobre uma representação unificada em vetores lineares contíguos (`KMeansData`, `float` 32 bits, indexação segura em `size_t`) com inicialização determinística pelos primeiros $K$ pontos e isolamento rigoroso de E/S na medição de tempo.

A progressão entre as três implementações ilustra a adaptação do mesmo par de padrões paralelos (**Map** na atribuição e **Reduce** na atualização) às restrições físicas de cada hardware:
- **Sequencial (`kmeans_seq.c`):** estabelece a linha de base otimizada (sem `sqrtf`, *strength reduction* na normalização, SSE em `double`, relógio `CLOCK_MONOTONIC`), validada externamente contra `scikit-learn` (`validar_sklearn.py`).
- **OpenMP (`kmeans_omp.c`):** elimina o gargalo de sincronização no *Reduce* por meio de **privatização alinhada a linhas de cache de 64 bytes** (evitando *false sharing*), elimina *fork-join* repetido com **região paralela persistente**, corta pela metade a leitura da matriz `pontos` (~185,5 MB) via **fusão de laços (Map + Reduce local)**, habilita auto-vetorização com `restrict` e previne *data race* inter-iterações via variável privada `convergiu` — atingindo até **5,13× de speedup** (de 70,22 s para 13,68 s) antes de saturar por limites de núcleos físicos e largura de banda.
- **CUDA (`kmeans_cuda.cu`):** transfere `pontos` uma única vez pelo PCIe antes do laço iterativo (reduzindo a comunicação por iteração a 4 bytes de `mudancas`), aplica **redução em árvore em *shared memory*** na Etapa 1 para abater atômicos globais, utiliza `atomicAdd` global na acumulação da Etapa 2 e **paralelismo coalescido sobre $K \times D$ coordenadas** na normalização (Kernel 3).

## 8.2 Resumo consolidado de responsabilidades

| Arquivo | Papel Principal | Entrada / Saída Chave |
| :--- | :--- | :--- |
| [kmeans_seq.c](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c) | Referência sequencial ($T_{\text{seq}}$ e *ground truth*) | CSV/`.bin` $\rightarrow$ `centroides_seq.txt` + métricas |
| [kmeans_omp.c](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c) | Paralelização CPU multicore (1..32 threads) | CSV/`.bin` + `OMP_NUM_THREADS`/`argv[8]` $\rightarrow$ `centroides_omp_*.txt` |
| [kmeans_cuda.cu](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu) | Paralelização GPU NVIDIA (Host + 3 Kernels) | CSV/`.bin` + `<num_threads_block>` $\rightarrow$ `centroides_par_c.txt` |
| [validar_sklearn.py](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/validar_sklearn.py) | Oráculo matemático independente (`scikit-learn`) | `teste_5k.txt` $\rightarrow$ SSE e centróides no `stdout` |
| [benchmark_oficial.sh](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/benchmark_oficial.sh) | Benchmark oficial Sequencial vs OpenMP (1..32) | Compila, valida `T=1` (`diff`), calcula tabela via `awk` |
| [executar.sh](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/executar.sh) | Automação geral em diretório unificado | Detecta e executa versões *(atenção ao bug na L93 para CUDA)* |
| [test_run.sh](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/test_run.sh) | Validação rápida C vs Python | Roda `kmeans_seq`, `validar_sklearn.py` e `cut` |

## 8.3 Conceitos teóricos indispensáveis (Checklist Mental)

- **Algoritmo:** Lloyd, SSE, invariância monotônica de $\sqrt{x}$, *strength reduction*, complexidade $\Theta(I \cdot N \cdot K \cdot D)$.
- **Sistemas e C:** `-std=c99` + `_POSIX_C_SOURCE`, `CLOCK_MONOTONIC`, layout 1D *row-major*, *cast* `size_t`, `restrict` + SIMD, não associatividade IEEE-754.
- **OpenMP:** Modelo *fork-join*, região persistente, barreiras implícitas (`single`, `omp for`), `default(none)`, `schedule(static)`, `reduction`, privatização, *false sharing* (64 B / MESI), `omp_set_dynamic(0)`, Lei de Amdahl, *oversubscription*.
- **CUDA:** Host/Device, PCIe, Grid/Block/Warp (32 threads SIMT), `__global__`, `__shared__` dinâmica, `__syncthreads()`, redução em árvore, *bank conflicts*, coalescência de memória (*row-major* vs SoA), `atomicAdd` global, execução assíncrona em streams e `cudaDeviceSynchronize()`.

## 8.4 Pontos de maior atenção durante a sabatina

1. **Memorize as duas dimensões físicas-chave da base oficial:** `pontos` $\approx \mathbf{185,5\text{ MB}}$ (estoura L3 $\rightarrow$ justifica *loop fusion* no OpenMP e transferência única PCIe no CUDA) e `centroides` $\approx \mathbf{22,5\text{ KB}}$ (cabe na L1 da CPU e na *shared/constant memory* da GPU).
2. **Saiba explicar a linha 409 (`int convergiu = (mudancas == 0);`) no OpenMP** e **a ausência de `return` antecipado em `if (indice < N)` no CUDA** — são os dois pontos mais ricos de sincronização do projeto.
3. **Mostre maturidade crítica:** não esconda as limitações do `kmeans_cuda.cu` (contenção de `atomicAdd` global na Etapa 2, acesso não coalescido a `d_pontos`, falta de `cudaDeviceSynchronize()` antes de `t_fim`, desperdício de warps para blocos < 32) nem o bug de argumentos na linha 93 do `executar.sh`. Saber apontar o limite e propor a correção exata conquista pontos extras em qualquer banca.

---

## 8.5 Simulação de Apresentação Oral (Roteiro de 3 a 4 minutos)

> *"Neste trabalho, implementamos e paralelizamos o algoritmo de agrupamento K-means (algoritmo de Lloyd) em três arquiteturas: uma versão sequencial de referência em C99, uma versão paralela para CPU multicore com OpenMP e uma versão paralela para GPU NVIDIA com CUDA, todas avaliadas sobre a base real YearPredictionMSD, com 515.345 pontos em 90 dimensões, 64 clusters e até 50 iterações.*
>
> *Começamos projetando a versão sequencial (`kmeans_seq.c`) já bem estruturada para servir de linha de base justa e referência de corretude. Todas as matrizes foram alocadas como vetores 1D contíguos em `float` para favorecer localidade de cache e compatibilidade direta com a GPU, usamos distância euclidiana ao quadrado eliminando `sqrtf` sem alterar o resultado matemático, adotamos inicialização determinística pelos primeiros $K$ pontos e isolamos a leitura de disco da medição de tempo. Validamos a corretude matemática dessa base contra o `scikit-learn` em `validar_sklearn.py`, espelhando precisão `float32`, inicialização, algoritmo de Lloyd e `tol=0.0`.*
>
> *A partir dessa base, identificamos os dois padrões paralelos do K-means: a Etapa 1 (atribuição) é um **Map** de custo $O(N \cdot K \cdot D)$ com carga uniforme, e a Etapa 2 (atualização) é um **Reduce** de custo $O(N \cdot D)$ sujeito a condições de corrida. Na versão OpenMP (`kmeans_omp.c`), aplicamos quatro otimizações principais: primeiro, uma região paralela persistente envolvendo todo o laço iterativo com `default(none)`, evitando *overhead* repetido de fork-join; segundo, pré-alocação de acumuladores privados por thread com *padding* de 64 bytes (`CACHE_LINE_ELEMS = 16`) para eliminar locks e evitar *false sharing*; terceiro, fusão de laços entre a atribuição e a acumulação local — como a matriz de pontos ocupa cerca de 185 MB e não cabe na L3, isso corta pela metade as leituras da RAM por iteração; e quarto, uso de `restrict` para favorecer auto-vetorização SIMD e uma variável privada `convergiu` antes da segunda barreira para evitar corrida entre iterações. Nos testes oficiais, reduzimos o tempo de 70,22 s no sequencial para 13,68 s em OpenMP (speedup de até 5,13×), observando claramente a queda de eficiência em 16 e 32 threads por saturação de núcleos, largura de banda e oversubscription.*
>
> *Na versão CUDA (`kmeans_cuda.cu`), adotamos o modelo heterogêneo copiando a matriz de pontos de 185 MB uma única vez para a VRAM antes do laço principal, reduzindo a comunicação GPU-CPU durante as iterações a apenas 4 bytes do contador de mudanças. Estruturamos a GPU em três kernels: na Etapa 1 (`etapa_atribuicao_mudancas`), cada thread classifica um ponto e o bloco faz uma redução em árvore em memória compartilhada dinâmica, reduzindo drasticamente os `atomicAdd` globais; na Etapa 2, dividimos entre acumulação (`etapa_atualizacao_par_acumulacao`, usando `atomicAdd` global) e normalização (`etapa_atualizacao_par_normalizacao`) paralelizada sobre todas as $K \times D = 5.760$ coordenadas com acessos coalescidos.*
>
> *Como análise crítica para evoluções futuras, destacamos que, embora o CUDA esteja funcionalmente correto e escalável em memória para qualquer $K$ e $D$, o principal gargalo está na contenção dos `atomicAdd` globais na Etapa 2 e no acesso com stride de 360 bytes em `d_pontos` — otimizáveis respectivamente com privatização em memória compartilhada (já que os centróides ocupam apenas 22,5 KB) e transposição para layout SoA, além de incluir `cudaDeviceSynchronize()` antes da marcação final de tempo e utilizar blocos múltiplos de 32 threads para plena ocupação dos warps."*
