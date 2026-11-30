# Guia de Estudo para Sabatina Técnica — Implementação Paralela do K-means (Sequencial, OpenMP e CUDA)

> [!TIP]
> **Como usar este material:** Cada programa do repositório está documentado de forma independente seguindo exatamente 7 eixos técnicos + uma bateria de **perguntas e respostas de sabatina** (básicas, intermediárias e avançadas). Ao final, há uma **síntese comparativa** para revisão rápida antes da arguição.

---

## 0. Visão Geral do Projeto e Fundamentos Comuns

O projeto implementa o algoritmo clássico de agrupamento não supervisionado **K-means (algoritmo de Lloyd)** em três arquiteturas distintas — **Sequencial em CPU**, **Paralelo em CPU Multicore (OpenMP)** e **Paralelo em GPU NVIDIA (CUDA)** — além de um script de validação externa em **Python (`scikit-learn`)** e scripts Bash para automação e *benchmark*.

### Formulação Matemática do Problema

Dado um conjunto de $N$ pontos $X = \{p_0, p_1, \dots, p_{N-1}\}$ em $\mathbb{R}^D$ e um número inteiro $K$ de grupos (*clusters*), o K-means busca particionar os pontos em $K$ conjuntos $S_0, S_1, \dots, S_{K-1}$ com centróides $\mu_0, \mu_1, \dots, \mu_{K-1} \in \mathbb{R}^D$ minimizando a **Soma dos Erros Quadráticos** (*Sum of Squared Errors* — **SSE**):

$$\text{SSE} = \sum_{c=0}^{K-1} \sum_{p_i \in S_c} \|p_i - \mu_c\|_2^2 = \sum_{i=0}^{N-1} \sum_{d=0}^{D-1} (p_{i,d} - \mu_{c(i), d})^2$$

O algoritmo repete iterativamente duas etapas até que nenhum ponto mude de grupo (convergência exata) ou até atingir `max_iter`:

1. **Etapa 1 — Atribuição (*Assignment*, padrão paralelo *Map*):** Para cada ponto $p_i$, encontra-se o centróide mais próximo pela distância euclidiana ao quadrado:
   $$c(i) = \arg\min_{0 \le c < K} \sum_{d=0}^{D-1} (p_{i,d} - \mu_{c,d})^2$$
2. **Etapa 2 — Atualização (*Update*, padrão paralelo *Reduce*):** Recalcula-se cada centróide não vazio como a média aritmética dos pontos atribuídos a ele:
   $$\mu_{c,d} = \frac{1}{|S_c|} \sum_{p_i \in S_c} p_{i,d}$$

### Complexidade e Volume de Dados

- **Complexidade temporal:** $O(I \cdot N \cdot K \cdot D)$, onde $I$ é o número de iterações executadas. A Etapa 1 domina amplamente o tempo ($O(N \cdot K \cdot D)$ por iteração) frente à Etapa 2 ($O(N \cdot D + K \cdot D)$).
- **Base oficial (`YearPredictionMSD.txt`):** $N = 515.345$, $D = 90$ (`skip_col0 = 1`, pois a coluna 0 é o ano da música), $K = 64$, `max_iter = 50`.
  - Memória ocupada por `pontos`: $515.345 \times 90 \times 4\text{ bytes} \approx 185,5\text{ MB}$ (muito maior que caches L1/L2/L3 de CPUs comuns).
  - Memória ocupada por `centroides`: $64 \times 90 \times 4\text{ bytes} = 23.040\text{ bytes} \approx 22,5\text{ KB}$ (cabe inteiramente na cache L1 de CPUs modernas!).
- **Base de teste rápido (`teste_5k.txt`):** $N = 5.000$ linhas, $D = 90$ atributos (usada com $K = 8$, `max_iter = 20`, `skip_col0 = 1`).

```mermaid
flowchart LR
    Data["Base de Dados (.txt / .bin)"] --> Seq["kmeans_seq.c (CPU 1 Thread - Referência)"]
    Data --> OMP["kmeans_omp.c (CPU Multicore - OpenMP)"]
    Data --> CUDA["kmeans_cuda.cu (GPU NVIDIA - CUDA)"]
    Data --> Py["validar_sklearn.py (Oráculo scikit-learn)"]
    Seq --> Val["Validação de Corretude (SSE + diff de centróides)"]
    OMP --> Val
    CUDA --> Val
    Py --> Val
```

---

## 1. Programa 1 — Versão Sequencial (`kmeans_sequencial/kmeans_seq.c`)

Arquivo principal: [kmeans_seq.c](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c)

### 1.1 Objetivo e Funcionamento Geral

O programa [kmeans_seq.c](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c) é a **implementação sequencial de referência (*ground truth* e *baseline*)** do K-means em linguagem C (padrão C99). Ele cumpre dois papéis centrais no projeto:

1. **Linha de base de desempenho ($T_{\text{seq}}$):** fornece o tempo de execução puramente sequencial (sem *overhead* de paralelismo) utilizado como numerador no cálculo do *speedup* ($S = T_{\text{seq}} / T_p$) das versões OpenMP e CUDA.
2. **Referência de corretude:** gera o arquivo `centroides_seq.txt` e o valor de `SSE final`, que servem de comparação direta contra as saídas paralelas (via `diff`) e contra o `scikit-learn`.

Em linhas gerais, o programa lê os parâmetros da linha de comando, aloca dinamicamente todas as estruturas em vetores contíguos, carrega os dados (CSV/TXT ou binário `.bin`) fora da região cronometrada, inicializa os $K$ centróides de forma determinística com os primeiros $K$ pontos do dataset, executa o laço principal do K-means (cronometrando apenas a computação) e, ao final, calcula o SSE em dupla precisão e exporta os centróides finais.

---

### 1.2 Estrutura do Código

O arquivo é autocontido (396 linhas), organizado de forma modular com funções auxiliares marcadas como `static` (ligação interna ao arquivo):

| Componente | Localização | Responsabilidade |
| :--- | :--- | :--- |
| `#define _POSIX_C_SOURCE 200809L` | [L30](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L30) | Expõe `clock_gettime` e `CLOCK_MONOTONIC` sob compilação estrita `-std=c99`. |
| `struct KMeansData` | [L39-L48](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L39-L48) | Agrupa dimensões (`N`, `D`, `K`) e os 5 vetores lineares contíguos (`pontos`, `centroides`, `somas`, `cluster_assoc`, `contagens`). |
| [`tempo_atual_seg`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L53-L57) | L53–L57 | Retorna o tempo monotônico atual em segundos (`double`, precisão de nanossegundos). |
| [`alocar_kmeans`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L62-L79) / [`liberar_kmeans`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L81-L87) | L62–L87 | Aloca no *heap* os 5 vetores 1D e realiza a desalocação segura. |
| [`termina_com`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L92-L97) | L92–L97 | Verifica se o caminho do arquivo termina com determinado sufixo (ex.: `".bin"`). |
| [`carregar_binario`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L99-L130) | L99–L130 | Lê cabeçalho `(N, D)` e bloco contínuo de `float`s de arquivos `.bin`. |
| [`carregar_csv`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L132-L171) | L132–L171 | Faz *parsing* textual linha a linha com `fgets` e `strtof`, suportando `,`, `;` e `\t`, com opção `skip_col0`. |
| [`carregar_dados`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L173-L178) | L173–L178 | Despacha automaticamente entre `carregar_binario` e `carregar_csv`. |
| [`inicializar_centroides`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L183-L190) | L183–L190 | Copia os primeiros `K` pontos para `centroides` via `memcpy` e marca `cluster_assoc[i] = -1`. |
| [`etapa_atribuicao`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L197-L235) | L197–L235 | Implementa o passo **Map**: associa cada ponto ao centróide mais próximo e retorna `mudancas`. |
| [`etapa_atualizacao`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L241-L280) | L241–L280 | Implementa o passo **Reduce** + normalização: soma pontos por cluster e recalcula a média. |
| [`calcular_sse`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L285-L300) | L285–L300 | Calcula o SSE final em `double` fora da cronometria. |
| [`salvar_centroides`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L302-L318) | L302–L318 | Exporta cada cluster (contagem e coordenadas com 4 casas decimais) para arquivo texto. |
| [`main`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L323-L396) | L323–L396 | Valida argumentos CLI, orquestra E/S, inicialização, laço cronometrado, validação e relatório. |

---

### 1.3 Explicação Detalhada da Implementação

1. **Alocação de Memória Contígua ([`alocar_kmeans`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L62-L79)):**
   As matrizes lógicas $N \times D$ (`pontos`) e $K \times D$ (`centroides` e `somas`) são alocadas como vetores unidimensionais de `float` usando conversão explícita para `size_t` antes da multiplicação: `(size_t)N * (size_t)D * sizeof(float)`. O ponto $i$, dimensão $d$, é acessado via `pontos[(size_t)i * (size_t)D + d]`. O *cast* para `size_t` (64 bits em arquiteturas x86-64) previne *overflow* de inteiro com sinal de 32 bits (`int`) caso $N \times D$ ultrapasse $2^{31} - 1$.

2. **Leitura de Dados ([`carregar_csv`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L132-L171) e [`carregar_binario`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L99-L130)):**
   - Em `carregar_csv`, um buffer de pilha `char linha[16384]` lê cada linha com `fgets`. Se `skip_col0 != 0`, uma chamada inicial a `strtof(ptr, &fim)` consome e descarta a primeira coluna (o ano da música no *YearPredictionMSD*) e avança `ptr` sobre o delimitador (`,`, `;` ou `\t`). Em seguida, um laço `for (int d = 0; d < km->D; d++)` converte cada atributo para `float` verificando erro de *parsing* (`fim == ptr`). Ao final, verifica-se se o arquivo possuía pelo menos `N` linhas (`i < km->N`).
   - Em `carregar_binario`, lê-se um cabeçalho de dois inteiros (`n_arq`, `d_arq`), aceitando `n_arq >= km->N` (permite carregar apenas um prefixo de `N` registros de um arquivo maior) e exigindo `d_arq == km->D`, seguido de um único `fread` de todos os `N * D` floats.

3. **Inicialização Determinística ([`inicializar_centroides`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L183-L190)):**
   Como os pontos estão armazenados em ordem contígua *row-major*, os primeiros $K$ pontos ocupam exatamente os primeiros `K * D * sizeof(float)` bytes de `pontos`. Um único `memcpy` copia esses bytes para `centroides`. Todos os elementos de `cluster_assoc` recebem `-1` para garantir que, na iteração 0, todos os $N$ pontos contabilizem mudança (`cluster_assoc[i] != melhor_c`), impedindo parada prematura.

4. **Etapa 1 — Atribuição ([`etapa_atribuicao`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L197-L235)):**
   Para cada ponto `i` de `0` a `N - 1`:
   - Inicializa `menor_dist = FLT_MAX` (maior valor finito representável em `float`, $\approx 3,4 \times 10^{38}$) e `melhor_c = 0`.
   - Percorre todos os `K` centróides, calculando `dist_sq += diff * diff` ao longo das `D` dimensões (sem raiz quadrada).
   - Compara estritamente com `<` (`if (dist_sq < menor_dist)`), garantindo critério determinístico de desempate: em caso de distâncias idênticas, vence o centróide de menor índice `c`.
   - Se `cluster_assoc[i] != melhor_c`, atualiza a associação e incrementa `mudancas`.

5. **Etapa 2 — Atualização ([`etapa_atualizacao`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L241-L280)):**
   - Zera `somas` e `contagens` com `memset` (em IEEE-754, todos os bits 0 representam exatamente `0.0f`).
   - Percorre todos os `N` pontos: lê o cluster `c = cluster_assoc[i]`, incrementa `contagens[c]` e acumula `soma_c[d] += p[d]`.
   - Na normalização (`c = 0..K-1`), protege contra divisão por zero com `if (contagens[c] > 0)`: se um cluster ficar vazio, mantém-se o centróide da iteração anterior. Caso contrário, calcula `inv_count = 1.0f / (float)contagens[c]` **uma única vez por cluster** e multiplica `soma_c[d] * inv_count` nas `D` dimensões (*strength reduction*).

6. **Validação Pós-Execução ([`calcular_sse`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L285-L300) e [`salvar_centroides`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L302-L318)):**
   Executadas **após** `t_fim`. `calcular_sse` converte cada coordenada para `double` antes de subtrair e somar, evitando perda de precisão ou saturação ao acumular centenas de milhares de distâncias quadráticas grandes.

---

### 1.4 Fluxo de Execução

```mermaid
flowchart TD
    A["main(): valida argc >= 7 e N, D, K, max_iter > 0"] --> B["alocar_kmeans(): malloc dos 5 vetores 1D"]
    B --> C["Mede t_io_ini -> carregar_dados() (.bin ou CSV) -> t_io_fim"]
    C --> D["inicializar_centroides(): memcpy primeiros K pontos e assoc = -1"]
    D --> E["INÍCIO CRONOMETRIA: t_ini = tempo_atual_seg()"]
    E --> F{"iter < max_iter?"}
    F -- Sim --> G["mudancas = etapa_atribuicao() (Map: O(N*K*D))"]
    G --> H["etapa_atualizacao() (Reduce + Média: O(N*D + K*D))"]
    H --> I{"mudancas == 0?"}
    I -- Sim --> J["iter++ e break (Convergiu)"]
    I -- Não --> K["iter++"]
    K --> F
    F -- Não --> L["FIM CRONOMETRIA: t_fim = tempo_atual_seg()"]
    J --> L
    L --> M["calcular_sse() em double + salvar_centroides()"]
    M --> N["Imprime métricas e chama liberar_kmeans()"]
```

---

### 1.5 Conceitos Técnicos Envolvidos

- **`_POSIX_C_SOURCE 200809L` e `-std=c99`:** Ao compilar com `-std=c99`, o GCC ativa o modo estrito da norma ISO C99, ocultando funções POSIX que não pertencem à biblioteca padrão ISO C (como `clock_gettime`). A macro `_POSIX_C_SOURCE 200809L` instrui a `glibc` a expor a interface POSIX.1-2008.
- **`CLOCK_MONOTONIC` vs `CLOCK_REALTIME` vs `clock()`:**
  - `CLOCK_MONOTONIC` mede tempo real (*wall-clock*) a partir de um ponto arbitrário e **nunca recua** (imune a ajustes de horário do sistema/NTP).
  - `CLOCK_REALTIME` pode sofrer saltos para trás ou para frente em sincronizações de relógio.
  - `clock()` mede tempo de CPU somado de todas as threads (não serve como *wall-clock* para comparar com códigos paralelos).
- **Layout 1D Contíguo (*Row-Major*) vs Matriz de Ponteiros (`float **`):** Um vetor único `[N * D]` tem localidade espacial contínua na RAM, reduz falhas de cache (*cache misses*) e *TLB misses*, evita indireção dupla de ponteiros e permite cópias em bloco (`memcpy` / `cudaMemcpy`).
- **Invariância Monotônica da Raiz Quadrada:** Como $f(x) = \sqrt{x}$ é estritamente crescente para $x \ge 0$, temos $a < b \iff \sqrt{a} < \sqrt{b}$. Comparar distâncias ao quadrado produz exatamente a mesma partição eliminando $N \cdot K$ chamadas custosas de `sqrtf` por iteração.
- **Redução de Força (*Strength Reduction*):** Substituir `D` divisões em ponto flutuante (`somas[d] / count`) por 1 divisão (`inv = 1.0f / count`) + `D` multiplicações (`somas[d] * inv`), pois a instrução de divisão tem latência e *throughput* muito piores que a multiplicação na ALU/FPU.
- **Precisão Simples (`float`, 32 bits) vs Dupla (`double`, 64 bits):** `float` (IEEE-754 *binary32*) possui 24 bits de mantissa (~7 dígitos decimais significativos) e consome metade da memória e largura de banda de `double` (64 bits, ~15–17 dígitos), dobrando a densidade na cache e o número de elementos por registrador SIMD (ex.: 8 floats por registrador AVX de 256 bits).

---

### 1.6 Decisões de Implementação e Alternativas

| Decisão no Código | Justificativa Técnica | Alternativas Possíveis e Diferenças |
| :--- | :--- | :--- |
| **Vetor 1D em `float`** | Metade do tráfego de memória vs `double`, compatibilidade direta com `cudaMemcpy` e melhor uso de cache. | `double` aumentaria precisão numérica, mas dobraria `pontos` para ~371 MB e reduziria desempenho em CPU e GPU (especialmente GPUs *consumer* como GT 1030, onde FP64 é 1/32 da taxa FP32). |
| **Inicialização pelos primeiros $K$ pontos** | 100% determinística e idêntica nas 3 versões + Python, permitindo validação exata de convergência e `diff`. | *K-means++* ou aleatória (`rand()`) gera clusters melhores na prática, mas introduziria variações se não houvesse controle estrito de semente/gerador entre C, CUDA e Python. |
| **Isolamento de E/S na cronometria** | Avalia estritamente o ganho computacional do algoritmo paralelo, conforme boas práticas de HPC e Lei de Amdahl. | Medir o tempo total incluiria leitura de CSV em disco (sequencial), mascarando o real *speedup* da paralelização. |
| **Preservar centróide em cluster vazio** | Evita `0.0f / 0.0f = NaN` que corromperia todas as iterações subsequentes. | Reinicializar o centróide vazio com o ponto de maior erro quadrático (mais robusto estatisticamente, mas mais complexo para sincronizar em paralelo). |

---

### 1.7 Possíveis Limitações e Problemas

1. **Chamada redundante de `etapa_atualizacao` na iteração de convergência ([L368-L374](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L368-L374)):** Quando `mudancas == 0`, nenhum ponto mudou de cluster, logo os centróides já estão estabilizados. Mesmo assim, o código chama `etapa_atualizacao(&km)` antes do `if (mudancas == 0) break;`, executando uma passagem de atualização desnecessária (embora de custo baixo frente à atribuição).
2. **Buffer de linha fixo de 16 KB ([L139](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L139)):** `char linha[16384]` funciona com folga para $D=90$ (~1 KB/linha), mas truncaria linhas em datasets de altíssima dimensionalidade (ex.: $D > 1500$).
3. **Validação parcial de argumentos numéricos ([L332-L336](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L332-L336)):** `atoi()` não reporta erros de conversão (retorna `0` para texto inválido, que acaba pego pelo `if (N <= 0 ...)` apenas para parâmetros positivos, mas `skip_col0` aceita qualquer texto silenciosamente como `0`). `strtol` seria mais rigoroso.
4. **Acúmulo de `somas` em `float` (32 bits):** Para clusters muito grandes (dezenas de milhares de pontos), somar continuamente em `float` pode introduzir erro de arredondamento acumulado (*rounding drift*), ainda que pequeno para `YearPredictionMSD`. Usar `double` em `somas` eliminaria esse desvio com impacto mínimo de memória ($K \times D \times 8 \approx 45\text{ KB}$).
5. **Ausência de critério de tolerância ($\epsilon$):** O algoritmo só para antecipadamente se **zero** pontos mudarem (`mudancas == 0`). Em datasets grandes e ruidosos, poucos pontos na fronteira podem oscilar por muitas iterações, fazendo o programa quase sempre consumir todas as `max_iter` iterações.

---

### 1.8 Preparação para a Sabatina — `kmeans_seq.c`

#### Perguntas Básicas

1. **Por que o código não calcula a raiz quadrada (`sqrtf`) na distância euclidiana?**
   > Porque a função raiz quadrada é estritamente crescente para valores não negativos. Logo, o centróide que minimiza $\sqrt{\sum (p_d - c_d)^2}$ é exatamente o mesmo que minimiza $\sum (p_d - c_d)^2$. Remover `sqrtf` economiza $N \cdot K$ operações caras por iteração sem alterar em nada o resultado matemático do agrupamento.

2. **Por que o vetor `cluster_assoc` é inicializado com `-1` antes do laço principal?**
   > Porque os índices válidos de clusters variam de `0` a `K - 1`. Inicializar com `-1` garante que, na primeira iteração (`iter == 0`), a condição `cluster_assoc[i] != melhor_c` seja verdadeira para todos os $N$ pontos (`mudancas == N`), evitando que o critério de parada (`mudancas == 0`) encerre o algoritmo antes de calcular os clusters reais.

3. **Por que o tempo de leitura do arquivo (`Tempo de I/O`) é medido separadamente do `Tempo K-means`?**
   > Porque a leitura de disco é uma operação limitada por I/O (sequencial por natureza neste projeto) e não faz parte do núcleo computacional paralelizado. Isolar o tempo do K-means permite avaliar com precisão o *speedup* real obtido pelo paralelismo em CPU (OpenMP) e GPU (CUDA).

#### Perguntas Intermediárias

4. **Qual a vantagem de usar vetores 1D contíguos (`pontos[i * D + d]`) em vez de uma matriz 2D alocada como `float **pontos`?**
   > Uma matriz `float **` exige $N + 1$ alocações separadas no *heap* e espalha as linhas pela memória, aumentando *cache misses*, *TLB misses* e *overhead* de indireção de ponteiros. O vetor 1D contíguo garante localidade espacial contínua (o *prefetcher* da CPU antecipa as próximas linhas de cache), permite cópia direta via `memcpy` ou `cudaMemcpy` em uma única chamada e simplifica a liberação de memória.

5. **Por que `calcular_sse` usa `double`, enquanto o resto do K-means usa `float`?**
   > Durante o K-means, `float` reduz pela metade o tráfego de memória e maximiza o uso de cache e registradores vetoriais. Já no cálculo do SSE, somamos centenas de milhares de distâncias quadráticas (um valor da ordem de $10^{10}$ ou mais); acumular tantos termos em `float` (apenas ~7 dígitos significativos) faria termos pequenos serem descartados por perda de precisão (*swamping*). Como `calcular_sse` roda apenas uma vez fora da cronometria, usar `double` (~15 dígitos) garante uma métrica confiável de validação sem afetar o tempo de benchmark.

6. **O que acontece no código se um cluster ficar sem nenhum ponto associado em uma iteração?**
   > Na função [`etapa_atualizacao`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/kmeans_seq.c#L270), há a verificação `if (contagens[c] > 0)`. Se `contagens[c] == 0`, o bloco de normalização é pulado e o centróide mantém as coordenadas da iteração anterior, evitando uma divisão por zero que geraria `NaN` (*Not a Number*).

#### Perguntas Avançadas

7. **Por que o código usa `(size_t)i * (size_t)D` nas indexações e `#define _POSIX_C_SOURCE 200809L` no topo do arquivo?**
   > O *cast* para `size_t` evita *overflow* de aritmética de inteiros de 32 bits (`int`) quando o produto `i * D` ultrapassa $2.147.483.647$, o que causaria índice negativo e *segmentation fault* em bases massivas. Já `_POSIX_C_SOURCE 200809L` é necessário porque compilamos com `-std=c99` estrito, o que desabilita extensões POSIX na `glibc`; sem essa macro, `clock_gettime` e `CLOCK_MONOTONIC` não seriam declarados em `<time.h>`.

8. **Analisando o laço principal em `main`, existe alguma ineficiência na iteração em que o algoritmo converge (`mudancas == 0`)?**
   > Sim. O código executa `etapa_atualizacao(&km)` antes de testar `if (mudancas == 0) break;`. Quando `mudancas == 0`, nenhum ponto trocou de cluster em relação à iteração anterior, portanto os centróides já estão corretos e recalculá-los é redundante (uma passada extra de $O(N \cdot D)$). Mover o `if (mudancas == 0) { iter++; break; }` para logo após `etapa_atribuicao` eliminaria essa atualização extra — com o cuidado de lembrar que `contagens` já estaria atualizado desde a iteração anterior (pois na iteração 0 `mudancas` nunca é 0 devido a `cluster_assoc = -1`).

---

## 2. Programa 2 — Versão Paralela CPU com OpenMP (`kmeans_OMP/kmeans_omp.c`)

Arquivo principal: [kmeans_omp.c](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c)

### 2.1 Objetivo e Funcionamento Geral

O programa [kmeans_omp.c](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c) paraleliza o algoritmo K-means para **CPUs multicore com memória compartilhada** utilizando a API **OpenMP**. Ele mantém rigorosamente a mesma interface de entrada, estrutura de dados 1D e inicialização determinística da versão sequencial, permitindo medir escalabilidade forte (*strong scaling*) com $1, 2, 4, 8, 16$ e $32$ threads.

Os resultados oficiais já registrados no cabeçalho do arquivo ([L8-L14](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L8-L14)) para `YearPredictionMSD.txt` ($N=515.345, D=90, K=64, \text{max\_iter}=50$) mostram:

| Configuração | Tempo K-means (s) | Speedup ($T_{\text{seq}}/T_p$) | Eficiência ($S/p$) |
| :--- | :---: | :---: | :---: |
| **Sequencial** | `70.224606` | `1.00x` | `100.0%` |
| **OpenMP 1 thread** | `70.429005` | `1.00x` | `99.7%` |
| **OpenMP 2 threads** | `38.026863` | `1.85x` | `92.3%` |
| **OpenMP 4 threads** | `23.382385` | `3.00x` | `75.1%` |
| **OpenMP 8 threads** | `14.802912` | `4.74x` | `59.3%` |
| **OpenMP 16 threads** | `14.966107` | `4.69x` | `29.3%` |
| **OpenMP 32 threads** | `13.683512` | `5.13x` | `16.0%` |

---

### 2.2 Estrutura do Código

A base estrutural (`KMeansData`, leitura `.bin`/CSV, `inicializar_centroides`, `calcular_sse`, `salvar_centroides`) é idêntica à de `kmeans_seq.c`. As **diferenças arquiteturais** concentram-se na função [`main`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L243-L477), pois as etapas de atribuição e atualização foram **incorporadas e fundidas dentro de uma única região paralela persistente** (`#pragma omp parallel`):

| Componente Exclusivo do OpenMP | Localização | Papel |
| :--- | :--- | :--- |
| `#include <omp.h>` | [L47](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L47) | Biblioteca de runtime OpenMP (`omp_get_wtime`, `omp_set_dynamic`, `omp_get_thread_num`, etc.). |
| `#define CACHE_LINE_ELEMS 16` | [L50](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L50) | Define 16 elementos de 4 bytes = 64 bytes (tamanho de uma linha de cache L1 típica). |
| Controle de threads | [L269-L273](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L269-L273) | `omp_set_dynamic(0)` + suporte a `OMP_NUM_THREADS` ou 8º argumento CLI (`argv[8]`). |
| Acumuladores privados com *padding* | [L286-L299](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L286-L299) | Pré-aloca `somas_locais` e `contagens_locais` com `stride` múltiplo de 16 elementos por thread. |
| Região paralela persistente | [L327-L454](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L327-L454) | Envolve todo o laço `for (iter = 0; iter < max_iter; iter++)` com `default(none)`. |
| Etapa 1 + Etapa 2a fundidas | [L370-L403](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L370-L403) | `#pragma omp for schedule(static) reduction(+:mudancas)` + acumulação nos buffers locais da thread. |
| Variável privada `convergiu` | [L409](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L409) | Captura `(mudancas == 0)` antes da próxima barreira para evitar condição de corrida entre iterações. |
| Etapa 2b (Reduce global + Média) | [L415-L441](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L415-L441) | `#pragma omp for schedule(static)` sobre `c = 0..K-1`, combinando os buffers de todas as threads. |

---

### 2.3 Explicação Detalhada da Implementação

O código documenta e implementa **6 otimizações centrais de paralelização**:

1. **Controle Determinístico de Threads ([L269-L273](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L269-L273)):**
   `omp_set_dynamic(0)` impede que o runtime OpenMP reduza automaticamente o número de threads quando o usuário solicita mais threads do que o número de núcleos físicos (ex.: 16 ou 32 threads em uma CPU de 4 ou 8 núcleos). Isso é essencial para observar e medir experimentalmente o fenômeno de *oversubscription*.

2. **Pré-alocação de Buffers Privados com Proteção contra *False Sharing* ([L286-L299](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L286-L299)):**
   ```c
   size_t elems_soma   = (size_t)K * (size_t)D;
   size_t stride_somas = ((elems_soma + CACHE_LINE_ELEMS - 1) / CACHE_LINE_ELEMS) * CACHE_LINE_ELEMS;
   size_t stride_cont  = (((size_t)K + CACHE_LINE_ELEMS - 1) / CACHE_LINE_ELEMS) * CACHE_LINE_ELEMS;
   ```
   A fórmula `((x + 15) / 16) * 16` arredonda o tamanho da fatia de cada thread para o próximo múltiplo de 16 elementos (64 bytes). Cada thread `tid` escreve exclusivamente em `&somas_locais[tid * stride_somas]` e `&contagens_locais[tid * stride_cont]`. Isso elimina completamente o uso de `#pragma omp critical` ou `#pragma omp atomic` no laço de $N$ pontos e evita que threads adjacentes invalidem mutuamente a mesma linha de cache (*false sharing*). Além disso, o `malloc` ocorre **uma única vez** fora da região cronometrada.

3. **Região Paralela Persistente e `default(none)` ([L327-L330](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L327-L330)):**
   Em vez de abrir e fechar um `#pragma omp parallel for` a cada etapa de cada iteração (o que geraria $2 \times 50 = 100$ ciclos *fork-join*), o código abre **uma única** região `#pragma omp parallel` envolvendo todo o laço `iter = 0..max_iter-1`. A cláusula `default(none)` obriga o programador a declarar explicitamente quais variáveis externas são `shared(...)`, enquanto variáveis declaradas dentro do bloco (`tid`, `minha_soma`, `iter`, `convergiu`) são automaticamente privadas por thread (na pilha de cada thread). Isso previne *data races* acidentais em tempo de compilação.

4. **Uso do Qualificador `restrict` ([L337-L343](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L337-L343)):**
   Os ponteiros locais (`pontos`, `centroides`, `cluster_assoc`, `minha_soma`, `minha_cont`, `p`, `cent`, `soma_local_c`) são declarados com `restrict` (C99). Essa promessa diz ao compilador que nenhuma dessas regiões de memória se sobrepõe (*no pointer aliasing*), permitindo que `-O3` aplique **auto-vetorização SIMD** (SSE/AVX) no laço interno de `D = 90` dimensões!

5. **Fusão de Laços (*Loop Fusion*): Map + Reduce Local ([L370-L403](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L370-L403)):**
   ```c
   #pragma omp for schedule(static) reduction(+:mudancas)
   for (int i = 0; i < n_pts; i++) {
       // ... encontra melhor_c ...
       minha_cont[melhor_c]++;
       for (int d = 0; d < n_dims; d++) soma_local_c[d] += p[d];
   }
   ```
   - `schedule(static)` divide os $N$ pontos em blocos contíguos de $\approx N/P$ elementos. Como todo ponto executa exatamente $K \times D$ operações aritméticas, a carga é perfeitamente balanceada, maximizando localidade de cache e evitando *overhead* de escalonamento dinâmico.
   - `reduction(+:mudancas)` cria uma cópia local de `mudancas` inicializada em `0` para cada thread e soma todas elas na variável compartilhada `mudancas` na barreira implícita ao final do `omp for`.
   - **Fusão de leitura:** como `pontos` tem ~185,5 MB (não cabe na cache L3), acumular `p[d]` em `soma_local_c[d]` imediatamente após achar `melhor_c` aproveita que o vetor `p[0..89]` acabou de ser lido e está quente na cache L1! Isso corta pela metade o tráfego de leitura na RAM por iteração (1 passada sobre 185 MB em vez de 2).

6. **Sincronização Segura de Convergência e Redução Global Paralela ([L409-L447](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L409-L447)):**
   - Após a barreira implícita do primeiro `omp for`, todas as threads veem o valor reduzido final de `mudancas` e salvam `int convergiu = (mudancas == 0);` em sua pilha privada. Isso evita qualquer corrida com o `#pragma omp single { mudancas = 0; }` da iteração seguinte.
   - No segundo `#pragma omp for schedule(static)` ([L415-L441](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L415-L441)), cada thread assume um subconjunto de clusters `c`, soma as contribuições de `t = 0..nthreads-1` em ordem fixa, grava `km.contagens[c]` e já normaliza `centroides[c]`.
   - A barreira implícita no fim do segundo `omp for` garante que os novos centróides estejam completamente prontos antes de qualquer thread iniciar a próxima iteração.
   - Por fim, se `convergiu` for verdadeiro, todas as threads executam `iter++; break;` em uníssono, e um `#pragma omp single nowait` salva `iter_executadas = iter`.

---

### 2.4 Fluxo de Execução

```mermaid
flowchart TD
    A["main(): omp_set_dynamic(0), malloc km + somas_locais/contagens_locais (com padding)"] --> B["carregar_dados() sequencial + inicializar_centroides()"]
    B --> C["t_ini = omp_get_wtime()"]
    C --> D["#pragma omp parallel (Região Persistente - P threads criadas 1 vez)"]
    D --> E["Cada thread pega ponteiros exclusivos minha_soma e minha_cont"]
    E --> F{"iter < max_iter?"}
    F -- Sim --> G["Cada thread zera minha_soma e minha_cont em paralelo"]
    G --> H["#pragma omp single: 1 thread faz mudancas = 0 (BARREIRA IMPLÍCITA)"]
    H --> I["#pragma omp for schedule(static) reduction(+:mudancas): Map + Reduce local (BARREIRA IMPLÍCITA)"]
    I --> J["Cada thread lê convergiu = (mudancas == 0)"]
    J --> K["#pragma omp for schedule(static) sobre c=0..K-1: Reduce global + Normalização (BARREIRA IMPLÍCITA)"]
    K --> L{"convergiu?"}
    L -- Sim --> M["Todas as threads fazem iter++ e break"]
    L -- Não --> N["iter++"]
    N --> F
    F -- Não --> O["#pragma omp single nowait: iter_executadas = iter -> FIM Região Paralela"]
    M --> O
    O --> P["t_fim = omp_get_wtime() -> calcular_sse() -> salvar_centroides() -> free()"]
```

---

### 2.5 Conceitos Técnicos Envolvidos

- **Modelo Fork-Join:** No OpenMP, a execução começa com 1 thread (*master*). Ao entrar em `#pragma omp parallel`, ocorre o *fork* (ativação de um time de $P$ threads); ao sair, ocorre o *join* (sincronização e retorno a 1 thread).
- **Barreiras Implícitas em OpenMP:** As diretivas `#pragma omp single` e `#pragma omp for` possuem uma **barreira implícita** ao seu final (a menos que se especifique `nowait`). É essa barreira que garante a consistência de memória entre as fases sem precisar inserir `#pragma omp barrier` manualmente.
- **Condição de Corrida (*Data Race*):** Ocorre quando duas ou mais threads acessam o mesmo endereço de memória concorrentemente, pelo menos uma operação é escrita e não há sincronização. É eliminada aqui por privatização (`minha_soma`, `minha_cont`), `reduction(+:mudancas)` e particionamento disjunto (`cluster_assoc[i]` e `centroides[c]`).
- ***False Sharing* (Falso Compartilhamento):** Mesmo quando duas threads escrevem em variáveis **logicamente distintas** (ex.: `contagens_locais[t0]` e `contagens_locais[t1]`), se ambas residirem na mesma **linha de cache física (64 bytes)**, o protocolo de coerência de cache (ex.: MESI/MOESI) fica invalidando e transferindo essa linha entre os núcleos a cada escrita (*cache line ping-pong*), destruindo o desempenho. O *padding* (`CACHE_LINE_ELEMS = 16`) resolve isso.
- **Escalonamento (`static` vs `dynamic` vs `guided`):**
  - `static`: divide iterações em blocos fixos antes do laço — menor *overhead* e melhor localidade de cache; ideal para carga uniforme.
  - `dynamic`: distribui blocos sob demanda em uma fila — útil quando iterações têm custos irregulares, mas tem *overhead* de sincronização.
  - `guided`: começa com blocos grandes e diminui exponencialmente.
- **Política *First-Touch* (NUMA):** Em sistemas Linux, `malloc` apenas reserva espaço virtual; as páginas físicas de RAM só são mapeadas no nó NUMA da thread que **escreve** nelas pela primeira vez. Como cada thread chama `memset(minha_soma, 0, ...)` dentro da região paralela, os buffers privados ficam fisicamente alocados próximos ao núcleo de cada thread.
- **Speedup, Eficiência, Lei de Amdahl e *Oversubscription*:**
  - $\text{Speedup: } S(p) = \frac{T_{\text{seq}}}{T_p}$; $\text{Eficiência: } E(p) = \frac{S(p)}{p}$.
  - **Lei de Amdahl:** $S(p) \le \frac{1}{(1 - f) + \frac{f}{p}}$, onde $f$ é a fração paralelizável.
  - ***Oversubscription*:** Criar mais threads de software do que núcleos físicos (ex.: 16 ou 32 threads em uma CPU com 4–8 núcleos físicos) gera contenção de cache, disputas na largura de banda de memória e trocas de contexto do escalonador do SO, fazendo o *speedup* estagnar e a eficiência cair drasticamente (de 92,3% com 2 threads para 16,0% com 32 threads).

---

### 2.6 Decisões de Implementação e Alternativas

| Decisão no Código | Por que foi escolhida? | Alternativas e Trade-offs |
| :--- | :--- | :--- |
| **Privatização manual (`somas_locais`)** | Zero contenção no laço de $N$ pontos, compatível com OpenMP antigo (2.0/3.0+) e controle explícito de *padding*. | `#pragma omp atomic` / `critical`: causaria serialização severa (515 mil × 90 atômicos). `reduction(+:somas[:K*D])` (OpenMP 4.5+): código mais curto, mas sem controle direto de *padding* ou pré-alocação persistente entre iterações. |
| **Região `#pragma omp parallel` persistente** | Evita custo repetido de *fork-join* e reaproveita registradores/ponteiros locais durante todas as 50 iterações. | Colocar `#pragma omp parallel for` separadamente em cada etapa: mais simples de ler, porém com maior *overhead* de sincronização/barreira e sem fusão limpa. |
| **Fusão Map + Reduce local** | Evita ler a matriz `pontos` (185,5 MB) duas vezes da RAM por iteração. | Dois laços separados (como no sequencial): dobraria o tráfego de leitura de `pontos` na memória principal, agravando o gargalo de banda (*memory-bound*). |
| **`omp_get_wtime()`** | Portável em qualquer compilador OpenMP (Linux/Windows/macOS) e mede *wall-clock* de alta resolução. | `clock_gettime(CLOCK_MONOTONIC)`: equivalente no Linux, mas não compila nativamente no Windows/MSVC. |

---

### 2.7 Possíveis Limitações e Problemas

1. **Alinhamento do endereço base do `malloc` ([L290-L291](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L290-L291)):** O cálculo de `stride_somas` e `stride_cont` garante que a *distância* entre threads seja múltipla de 64 bytes, mas `malloc` em x86-64 só garante alinhamento base de 16 bytes. Se o ponteiro base cair no meio de uma linha de 64 bytes, a fronteira entre a thread `t` e `t+1` ainda pode cruzar uma única linha de cache (embora o impacto prático seja mínimo, pois os últimos 15 floats de `t` raramente são tocados ao mesmo tempo que o primeiro de `t+1`). A correção estrita seria usar `aligned_alloc(64, ...)` (C11) ou `posix_memalign(&ptr, 64, ...)`.
2. **Não associatividade de ponto flutuante para $P > 1$:** Em aritmética IEEE-754, $(a + b) + c \ne a + (b + c)$. Com $P = 1$ thread, a ordem de soma é idêntica à do sequencial (`diff` 100% idêntico). Com $P > 1$, cada thread soma sua fatia localmente e depois as somas parciais são combinadas; isso pode gerar diferenças minúsculas na última casa decimal (ULP), que raramente podem mudar o desempate de um ponto de fronteira.
3. **Subutilização e custo linear na Etapa 2b quando $P$ é grande ([L416-L431](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L416-L431)):** Se $P > K$ (ex.: $K = 8$ e $P = 32$), $24$ threads ficam ociosas na Etapa 2b. Além disso, o custo da redução global é $O(K \cdot D \cdot P)$ e a memória dos buffers privados cresce linearmente com $P$ ($O(P \cdot K \cdot D)$ — cerca de 737 KB para $P=32, K=64, D=90$, mas seria pesado se $K$ e $D$ fossem muito maiores).
4. **Saturação de Largura de Banda e SMT (Hyper-Threading):** Nos resultados medidos, o *speedup* passa de 3,00x (4 threads) para 4,74x (8 threads) e praticamente estaciona em 4,69x (16 threads) e 5,13x (32 threads). Isso ocorre porque, após ocupar todos os núcleos físicos da CPU, threads extras competem pelas mesmas unidades de execução FP/SIMD e pela mesma largura de banda da RAM.
5. **Leitura sequencial de `pontos` em ambientes NUMA:** Como `carregar_dados` roda na thread principal, toda a matriz `pontos` (185,5 MB) fica alocada no nó NUMA 0. Em servidores multi-socket, threads de outros sockets acessam `pontos` com maior latência.

---

### 2.8 Preparação para a Sabatina — `kmeans_omp.c`

#### Perguntas Básicas

1. **Por que você não usou `#pragma omp atomic` ou `#pragma omp critical` para atualizar `somas` e `contagens`?**
   > Porque a atualização ocorre para cada um dos $515.345$ pontos em todas as $90$ dimensões (~46,4 milhões de atualizações por iteração). Usar `critical` serializaria completamente o código, tornando-o até mais lento que o sequencial; e `atomic` geraria altíssima contenção de cache entre threads. A solução com acumuladores privados (`somas_locais` e `contagens_locais`) elimina 100% da contenção durante o laço principal.

2. **Qual a função da cláusula `reduction(+:mudancas)` na linha 370?**
   > Ela cria automaticamente uma cópia privada da variável `mudancas` (inicializada com o elemento neutro da soma, `0`) para cada thread. Durante o laço, cada thread incrementa apenas sua cópia local sem conflito. Ao final do `#pragma omp for`, o OpenMP combina todas as cópias privadas somando-as na variável compartilhada `mudancas`.

3. **Por que você escolheu `schedule(static)` em vez de `schedule(dynamic)`?**
   > Porque no K-means a carga computacional de cada iteração `i` do laço de atribuição é perfeitamente uniforme: todo ponto calcula a distância para exatamente os mesmos $K$ centróides em $D$ dimensões. Com carga uniforme, `schedule(static)` oferece o menor *overhead* possível e divide a matriz `pontos` em fatias contíguas por thread, maximizando os acertos na cache (*spatial locality*).

#### Perguntas Intermediárias

4. **O que é *false sharing* e como seu código o evita?**
   > *False sharing* acontece quando duas threads modificam variáveis independentes que estão próximas o suficiente na memória para cair na mesma linha de cache (64 bytes). Toda escrita de uma thread invalida a linha de cache no núcleo da outra thread, causando tráfego intenso de coerência de cache. No código, definimos `CACHE_LINE_ELEMS 16` ($16 \times 4\text{ bytes} = 64\text{ bytes}$) e arredondamos `stride_somas` e `stride_cont` para múltiplos de 16 elementos, separando os acumuladores privados de threads vizinhas em linhas de cache distintas.

5. **Por que a região `#pragma omp parallel` engloba o `for (iter = 0; iter < max_iter; iter++)` inteiro, em vez de usar `#pragma omp parallel for` dentro de cada iteração?**
   > Para criar uma **região paralela persistente**. Isso evita o custo de *fork-join* (ativação e sincronização de threads) a cada etapa de cada iteração, mantendo as threads ativas e seus ponteiros locais em registradores ao longo de toda a execução do algoritmo.

6. **Explique o porquê da linha `int convergiu = (mudancas == 0);` ([L409](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/kmeans_omp.c#L409)). O que poderia dar errado sem ela?**
   > A variável `mudancas` é compartilhada entre todas as threads e zerada no início de cada iteração por `#pragma omp single { mudancas = 0; }`. Se as threads testassem `if (mudancas == 0)` diretamente após a atualização, uma thread mais rápida poderia avançar para a próxima iteração e zerar `mudancas` (caso não houvesse barreira antes do `single`), fazendo threads atrasadas lerem `mudancas == 0` falsamente e saírem do laço antes da hora (*data race*). Capturar `(mudancas == 0)` em uma variável privada logo após a barreira do primeiro `omp for` garante que todas as threads tomem exatamente a mesma decisão de parada.

#### Perguntas Avançadas

7. **Por que os seus resultados mostram speedup de 4,74x com 8 threads e apenas 4,69x com 16 threads e 5,13x com 32 threads (eficiência caindo para 16%)?**
   > Há três fatores principais atuando juntos: (1) **Saturação de núcleos físicos e *oversubscription*:** ao ultrapassar a quantidade de núcleos físicos (ou threads de hardware/SMT) da CPU, threads extras não adicionam poder computacional, apenas competem por tempo de CPU e aumentam trocas de contexto; (2) **Gargalo de banda de memória (*memory bandwidth*):** `pontos` ocupa ~185,5 MB e precisa ser transmitido da RAM a cada iteração; múltiplos núcleos rapidamente saturam os canais de memória; (3) **Crescimento do overhead paralelo:** a redução global (`for t = 0..nthreads-1`) e as barreiras de sincronização crescem com o número de threads, além do consumo maior de cache pelos buffers privados (`32 × 23 KB ≈ 737 KB`).

8. **Por que o script de benchmark valida com `diff` estrito apenas a execução de 1 thread contra o sequencial, e não necessariamente espera `diff` bit-a-bit idêntico para 8 ou 32 threads?**
   > Porque a adição em ponto flutuante IEEE-754 **não é associativa**: $(a + b) + c$ pode diferir de $a + (b + c)$ no último bit de mantissa. Com 1 thread, a ordem de acumulação é exatamente `i = 0, 1, ..., N-1`, idêntica ao `kmeans_seq.c`. Com múltiplas threads, os pontos são somados em blocos parciais por thread e depois reduzidos entre threads, alterando a ordem das somas. Embora o agrupamento e o SSE sejam matematicamente equivalentes, o arredondamento na 4ª casa decimal (`%.4f`) pode ocasionalmente diferir em `0.0001`.

9. **Para que serve a palavra-chave `restrict` nos ponteiros dentro da região paralela?**
   > Em C99, `restrict` informa ao compilador que aquele ponteiro é a única referência usada para acessar aquela região de memória naquele escopo (*no aliasing*). Sem `restrict`, o compilador pode ficar receoso de que `soma_local_c` e `p` se sobreponham na memória e desistir de **auto-vetorizar** (gerar instruções SIMD SSE/AVX) os laços internos sobre `d = 0..D-1`.

---

## 3. Programa 3 — Versão Paralela GPU com CUDA (`kmeans_cuda/kmeans_cuda.cu`)

Arquivo principal: [kmeans_cuda.cu](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu)

### 3.1 Objetivo e Funcionamento Geral

O programa [kmeans_cuda.cu](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu) implementa o K-means para **arquiteturas heterogêneas (Host CPU + Device GPU NVIDIA)** usando **CUDA**. Diferentemente da CPU (poucos núcleos complexos), a GPU explora **paralelismo massivo de dados (SIMT)**, lançando centenas de milhares de threads leves para processar os $N$ pontos simultaneamente na Etapa 1 e na Etapa 2, e $K \times D$ threads para normalizar todas as coordenadas dos centróides em paralelo.

A assinatura de linha de comando exige um 7º argumento obrigatório (`<num_threads_block>`), permitindo testar diferentes tamanhos de bloco (ex.: 1, 2, 4, 8, 16, 32, 128, 256 threads por bloco) diretamente pela linha de comando sem recompilar o código.

---

### 3.2 Estrutura do Código

O arquivo (538 linhas) combina código **Host** (executado na CPU) e **Kernels `__global__`** (lançados pela CPU e executados na GPU):

| Componente | Tipo | Localização | Responsabilidade |
| :--- | :--- | :--- | :--- |
| `struct KMeansData` | Host | [L50-L66](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L50-L66) | Mantém ponteiros espelhados no Host (`pontos`, `centroides`, ...) e no Device (`d_pontos`, `d_centroides`, `d_somas`, `d_cluster_assoc`, `d_contagens`, `d_mudancas`). |
| [`verificar_cuda`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L83-L89) | Host | L83–L89 | Verifica `cudaError_t` retornado por chamadas CUDA e imprime mensagem descritiva via `cudaGetErrorString`. |
| [`alocar_kmeans`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L91-L126) / [`liberar_kmeans`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L128-L142) | Host | L91–L142 | Aloca/libera memória na RAM (`malloc`/`free`) e na VRAM (`cudaMalloc`/`cudaFree`). |
| [`copiar_kmeans_para_device`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L248-L259) | Host | L248–L259 | Copia `pontos`, `centroides` iniciais e `cluster_assoc` da RAM para a VRAM **uma única vez** antes do laço. |
| [`copiar_resultados_para_host`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L262-L273) | Host | L262–L273 | Copia `centroides`, `cluster_assoc` e `contagens` finais da VRAM de volta para a RAM após o laço. |
| [`etapa_atribuicao_mudancas`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L281-L335) | **Kernel `__global__`** | L281–L335 | 1 thread por ponto: calcula centróide mais próximo + redução em árvore na *shared memory* para contar mudanças do bloco + 1 `atomicAdd` global por bloco. |
| [`etapa_atribuicao`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L337-L353) | Host Wrapper | L337–L353 | Zera `d_mudancas`, calcula `n_blocks`, lança `etapa_atribuicao_mudancas` com *shared memory* dinâmica e copia `mudancas` (4 bytes) para a CPU. |
| [`etapa_atualizacao_par_acumulacao`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L361-L372) | **Kernel `__global__`** | L361–L372 | 1 thread por ponto: acumula `contagens[c]` e `somas[c*D + d]` na memória global via `atomicAdd`. |
| [`etapa_atualizacao_par_normalizacao`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L375-L386) | **Kernel `__global__`** | L375–L386 | 1 thread por coordenada ($K \times D$ threads): divide `somas[indice]` por `contagens[c]` se `contagens[c] > 0`. |
| [`etapa_atualizacao`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L388-L409) | Host Wrapper | L388–L409 | Zera `d_somas` e `d_contagens` via `cudaMemset` e lança em sequência os kernels de acumulação e normalização. |
| [`main`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L453-L538) | Host | L453–L538 | Valida `argc >= 8`, lê dados na CPU, transfere para GPU, executa laço iterativo cronometrado, busca resultados, calcula SSE na CPU e salva arquivo. |

---

### 3.3 Explicação Detalhada da Implementação

1. **Alocação e Transferência Única de Dados ([L91-L126](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L91-L126), [L248-L259](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L248-L259)):**
   Em `main`, `KMeansData km = {0};` zera todos os ponteiros antes da alocação, garantindo que `liberar_kmeans` possa verificar `if (km->d_...) cudaFree(...)` com segurança caso qualquer `cudaMalloc` falhe no meio.
   Antes de entrar no laço do K-means, `copiar_kmeans_para_device` transfere os ~185,5 MB de `pontos` **uma única vez** pelo barramento PCIe. Durante todas as 50 iterações, os dados permanecem residentes na VRAM da GPU — o único tráfego GPU $\rightarrow$ CPU por iteração são os **4 bytes** do inteiro `mudancas`!

2. **Kernel 1 — Atribuição + Redução de Mudanças em *Shared Memory* ([`etapa_atribuicao_mudancas`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L281-L335)):**
   - **Mapeamento thread $\rightarrow$ ponto:** `int indice = blockIdx.x * blockDim.x + threadIdx.x;`. O número de blocos é calculado pela divisão inteira com arredondamento para cima (*ceiling*): `n_blocks = (km->N + num_threads - 1) / num_threads;`.
   - **Guarda de fronteira:** `if (indice < N)` impede acessos inválidos nas threads excedentes do último bloco (quando `N` não é múltiplo de `num_threads`). Importante: threads com `indice >= N` **não** retornam prematuramente! Elas definem `mudou = 0`, gravam em `mudancas_bloco[threadIdx.x] = 0` e participam das barreiras `__syncthreads()` para evitar *deadlock* no bloco!
   - **Memória Compartilhada Dinâmica:** Declarada com `extern __shared__ int mudancas_bloco[];`, cujo tamanho em bytes (`num_threads * sizeof(int)`) é especificado no 3º parâmetro de configuração de lançamento:
     `etapa_atribuicao_mudancas<<<n_blocks, num_threads, (size_t)num_threads * sizeof(int)>>>(...)`.
   - **Redução em Árvore no Bloco ([L322-L328](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L322-L328)):**
     ```cuda
     for (int passo = 1; passo < blockDim.x; passo *= 2) {
         int indice = 2 * passo * threadIdx.x;
         if (indice + passo < blockDim.x) {
             mudancas_bloco[indice] += mudancas_bloco[indice + passo];
         }
         __syncthreads();
     }
     ```
     Em $\lceil \log_2(\text{blockDim.x}) \rceil$ passos, a soma local do bloco converge para `mudancas_bloco[0]`. Note que, por causa da condição `indice + passo < blockDim.x`, essa redução em árvore *bottom-up* funciona matematicamente até mesmo quando `blockDim.x` não é potência de 2!
   - **Soma Global com 1 Atômico por Bloco ([L331-L334](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L331-L334)):** Apenas `threadIdx.x == 0` (e somente se `mudancas_bloco[0] > 0`) chama `atomicAdd(total_mudancas, mudancas_bloco[0])`, reduzindo em até `num_threads` vezes o número de operações atômicas globais.

3. **Kernel 2 — Acumulação na Atualização ([`etapa_atualizacao_par_acumulacao`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L361-L372)):**
   Após zerar `d_somas` e `d_contagens` na GPU via `cudaMemset`, lança-se 1 thread por ponto (`N` threads no total). Cada thread lê o cluster `c = cluster_assoc[indice]` e executa `atomicAdd(&contagens[c], 1)` seguido de `D` chamadas `atomicAdd(&somas[c * D + d], p[d])` diretamente na memória global.

4. **Kernel 3 — Normalização por Coordenada ([`etapa_atualizacao_par_normalizacao`](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L375-L386)):**
   Em vez de lançar apenas `K` threads (o que seria muito pouco paralelismo para uma GPU — apenas 64 threads = 2 warps!), o kernel é lançado sobre `total_coordenadas = K * D` ($64 \times 90 = 5.760$ threads). Cada thread recupera seu cluster via divisão inteira `int c = (int)(indice / (size_t)D);` e atualiza independentemente uma única coordenada `centroides[indice] = somas[indice] / (float)contagens[c]`, com acessos perfeitamente coalescidos!

5. **Finalização e Validação na CPU:**
   Ao fim do laço, `copiar_resultados_para_host` traz apenas `centroides`, `cluster_assoc` e `contagens` para a CPU. Como `pontos` já estava na RAM desde o carregamento, `calcular_sse` e `salvar_centroides` rodam diretamente no Host com exatamente a mesma lógica das outras versões.

---

### 3.4 Fluxo de Execução

```mermaid
sequenceDiagram
    participant CPU as Host (CPU / RAM)
    participant GPU as Device (GPU / VRAM)

    CPU->>CPU: alocar_kmeans() (malloc RAM) + carregar_dados() + inicializar_centroides()
    CPU->>GPU: cudaMalloc (d_pontos, d_centroides, d_somas, d_cluster_assoc, d_contagens, d_mudancas)
    CPU->>GPU: copiar_kmeans_para_device() (H2D único: ~185.5 MB)
    Note over CPU: t_ini = tempo_atual_seg()

    loop iter = 0 .. max_iter - 1
        CPU->>GPU: cudaMemset(d_mudancas, 0)
        CPU->>GPU: Lança etapa_atribuicao_mudancas (Assíncrono)
        GPU-->>GPU: Calcula distâncias + Redução em Shared Memory + atomicAdd por bloco
        GPU->>CPU: cudaMemcpy(mudancas, d_mudancas, 4B, D2H) [SÍNCRONO: espera kernel terminar]
        CPU->>GPU: cudaMemset(d_somas, 0) e cudaMemset(d_contagens, 0)
        CPU->>GPU: Lança etapa_atualizacao_par_acumulacao (Assíncrono - Stream padrão)
        CPU->>GPU: Lança etapa_atualizacao_par_normalizacao (Assíncrono - Stream padrão)
        Note over CPU: Se mudancas == 0: iter++ e break
    end

    Note over CPU: t_fim = tempo_atual_seg() (atenção: sem cudaDeviceSynchronize explícito!)
    GPU->>CPU: copiar_resultados_para_host() (D2H: centroides, assoc, contagens) [SÍNCRONO]
    CPU->>CPU: calcular_sse() + salvar_centroides() + liberar_kmeans()
```

---

### 3.5 Conceitos Técnicos Envolvidos

- **Modelo Heterogêneo Host / Device:** CPU (*Host*) controla o fluxo, E/S e orquestração; GPU (*Device*) executa funções massivamente paralelas chamadas **kernels** (`__global__`). Host e Device possuem espaços de memória fisicamente separados (RAM vs VRAM) conectados pelo barramento **PCIe**.
- **Hierarquia de Execução CUDA (Grid $\rightarrow$ Blocks $\rightarrow$ Warps $\rightarrow$ Threads):**
  - Um kernel é lançado como um **Grid** de `n_blocks` blocos, cada um com `num_threads` threads.
  - O hardware da GPU (os *Streaming Multiprocessors* — **SMs**) escalona e executa threads em grupos indivisíveis de **32 threads chamados *Warps*** sob o modelo **SIMT** (*Single Instruction, Multiple Threads*).
  - **Divergência de Warp:** Quando threads do mesmo warp seguem caminhos diferentes em um `if/else`, o hardware executa ambos os caminhos serialmente mascarando as threads inativas.
- **Hierarquia de Memória CUDA:**
  - **Registradores:** privados por thread, latência ~1 ciclo (mais rápida).
  - **Memória Compartilhada (`__shared__`):** memória *on-chip* (SRAM) compartilhada pelas threads de um mesmo bloco, latência ~20–30 ciclos (muito mais rápida que a Global). Dividida em **32 bancos (*banks*)** de 4 bytes.
  - **Memória Global (`cudaMalloc`):** VRAM da GPU, grande capacidade (GBs), porém alta latência (~400–800 ciclos).
  - **Memória Constante (`__constant__`):** 64 KB *read-only* com cache dedicada otimizada para *broadcast* (quando todas as threads leem o mesmo endereço simultaneamente).
- **Barreira de Bloco (`__syncthreads()`):** Sincroniza todas as threads **dentro do mesmo bloco** (nunca entre blocos diferentes!). Todas as threads do bloco precisam alcançar o `__syncthreads()` ou ocorre *deadlock*.
- **Operações Atômicas (`atomicAdd`):** Realizam leitura-modificação-escrita (*read-modify-write*) de forma indivisível na memória, evitando *data races*, mas serializando acessos concorrentes ao mesmo endereço.
- **Coalescência de Memória (*Memory Coalescing*):** O controlador de memória da GPU agrupa acessos de threads consecutivas de um warp em poucas transações de 32/128 bytes se elas acessarem **endereços adjacentes**. Acessos com salto (*strided*) desperdiçam largura de banda de memória.
- **Execução Assíncrona e Stream Padrão:** Lançamentos de kernels (`<<<...>>>`) retornam imediatamente à CPU sem esperar a GPU terminar. Entretanto, comandos colocados no mesmo *stream* (aqui, o stream padrão `0`) executam em ordem FIFO na GPU — por isso `etapa_atualizacao_par_normalizacao` só começa depois que `etapa_atualizacao_par_acumulacao` termina. Chamadas `cudaMemcpy` (sem sufixo `Async`) são bloqueantes e sincronizam CPU com GPU.

---

### 3.6 Decisões de Implementação e Alternativas

| Decisão no Código | Justificativa Técnica | Alternativas Possíveis e Diferenças |
| :--- | :--- | :--- |
| **Cópia única de `pontos` antes do laço** | O barramento PCIe é muito mais lento que a VRAM. Amortizar os ~185,5 MB ao longo das 50 iterações é essencial para obter ganho na GPU. | Copiar a cada iteração destruiria qualquer ganho da GPU. |
| **Redução em *shared memory* na Etapa 1** | Reduz até $N=515.345$ `atomicAdd` globais em `d_mudancas` para no máximo `n_blocks` atômicos. | `atomicAdd` direto por thread causaria contenção extrema em uma única variável global. Alternativa ainda melhor: usar primitiva *warp shuffle* (`__shfl_down_sync`) para reduzir dentro de cada warp sem *shared memory*. |
| **Normalização sobre $K \times D$ threads** | Expõe $5.760$ threads paralelas em vez de apenas $64$ e garante acessos 100% coalescidos em `somas` e `centroides`. | Lançar apenas $K$ threads (cada uma com um `for d=0..D-1`) deixaria quase todos os SMs da GPU ociosos e faria acessos com *stride* $D$. |
| **`atomicAdd` global na Etapa 2** | Implementação direta, simples de manter correta e funcional para qualquer valor de $K$ e $D$ (mesmo quando $K \times D$ excede o limite de 48 KB de *shared memory*). | Privatização em *shared memory* por bloco (viável aqui porque $64 \times 90 \times 4 = 22,5\text{ KB} < 48\text{ KB}$!) reduziria drasticamente a contenção global, mas limitaria a ocupação ou falharia para $K \times D$ maiores. Outra alternativa: ordenação por cluster (*radix sort* + redução segmentada). |

---

### 3.7 Possíveis Limitações e Problemas

> [!IMPORTANT]
> Conhecer honestamente as limitações técnicas abaixo — e saber explicar como corrigi-las — costuma ser o diferencial máximo em sabatinas de Computação Paralela!

1. **Contenção massiva de `atomicAdd` global em `etapa_atualizacao_par_acumulacao` ([L367-L370](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L367-L370)):**
   Cada ponto realiza $1 + D = 91$ operações `atomicAdd` diretamente na memória global ($\approx 46,9$ milhões de atômicos por iteração!). Como muitas threads concorrentes pertencem aos mesmos clusters, a memória global serializa essas atualizações, tornando a Etapa 2 um gargalo severo.
   *Melhoria:* acumular primeiro em um buffer `__shared__` por bloco (já que $K \times D \times 4 = 22,5\text{ KB}$ cabe nos 48 KB típicos por SM) e só ao final do bloco fazer `atomicAdd` para a memória global.

2. **Falta de `cudaDeviceSynchronize()` antes de `t_fim` ([L515](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L515)):**
   Os kernels de `etapa_atualizacao` são assíncronos. Nas iterações $0 \dots \text{max\_iter}-2$, a iteração seguinte faz `cudaMemcpy` de `d_mudancas`, forçando sincronização. Porém, na **última iteração**, a CPU sai do `for` e registra `t_fim = tempo_atual_seg()` **antes** que os kernels finais de atualização tenham terminado na GPU! (Eles só sincronizam de fato depois, em `copiar_resultados_para_host`).
   *Correção:* chamar `cudaDeviceSynchronize()` imediatamente antes de `double t_fim = tempo_atual_seg();` (ou usar `cudaEventRecord`/`cudaEventElapsedTime`).

3. **Transferências PCIe fora da cronometria ([L491-L499](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L491-L499) e [L521](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L521)):**
   `copiar_kmeans_para_device` acontece antes de `t_ini` e `copiar_resultados_para_host` acontece depois de `t_fim`. Isso mede o tempo puro de computação na GPU, mas em análises rigorosas de *speedup* CPU vs GPU, avaliadores costumam perguntar qual o impacto do custo de transferência PCIe (~185,5 MB) no tempo total ponta a ponta.

4. **Acesso não coalescido à matriz `pontos` (Layout AoS/Row-Major vs SoA):**
   Na Etapa 1 e na Etapa 2, threads adjacentes `tid` e `tid+1` acessam `pontos[tid * 90 + d]` e `pontos[(tid+1) * 90 + d]` — um salto (*stride*) de **360 bytes** entre threads consecutivas de um warp! Isso quebra a coalescência de memória global.
   *Melhoria:* transpor `pontos` na GPU para o layout **SoA (*Structure of Arrays*)** `pontos_T[d * N + i]`, onde threads consecutivas de um warp leem floats consecutivos (4 bytes de distância = coalescência perfeita!). Além disso, `centroides` (~22,5 KB) poderia ser colocado em **`__shared__` ou `__constant__` memory**, evitando releituras redundantes da VRAM.

5. ***Bank Conflicts* na redução em *shared memory* ([L322-L328](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L322-L328)):**
   O endereçamento `int indice = 2 * passo * threadIdx.x;` usa salto crescente (`2, 4, 8, ...`), causando **conflitos de banco** na *shared memory* (que possui 32 bancos) e divergência/inatividade esparsa. A redução clássica com endereçamento sequencial (`for (int passo = blockDim.x / 2; passo > 0; passo >>= 1)` somando `tid` com `tid + passo`) elimina conflitos de banco (para `blockDim.x` potência de 2).

6. **Subutilização grave de warps quando `num_threads_block` < 32:**
   Os comentários no cabeçalho sugerem testar `1, 2, 4, 8, 16, 32` threads/bloco. Como um warp tem sempre 32 threads, blocos com 1, 2, 4, 8 ou 16 threads desperdiçam de 50% a 96,9% das unidades de execução de cada warp! Em GPUs NVIDIA, tamanhos de bloco ideais são múltiplos de 32 (tipicamente **128, 256 ou 512**).

7. **Não determinismo de `atomicAdd` em `float`:**
   Como a ordem de escalonamento dos blocos e warps na GPU não é determinística, a ordem das somas em `float` em `d_somas` varia entre execuções, podendo provocar mínimas diferenças de arredondamento em relação ao sequencial e até entre duas execuções seguidas do próprio `kmeans_cuda`.

8. **Detalhes menores de engenharia:**
   - `#include <omp.h>` ([L46](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L46)) é residual de um teste comentado para Windows ([L75](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L75)) e não é utilizado no Linux.
   - `main` não valida limite máximo de `num_threads_block` (ex.: `> 1024`), deixando o erro estourar no lançamento do kernel (`cudaGetLastError`).
   - Sombreamento de variável (*variable shadowing*): `int indice` na linha 323 sombreia `int indice` da linha 282 (inofensivo, mas má prática de legibilidade).
   - No comentário do cabeçalho ([L26](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L26)), o exemplo de `teste_5k.txt` menciona `5001`, embora o arquivo real possua `5000` linhas.

---

### 3.8 Preparação para a Sabatina — `kmeans_cuda.cu`

#### Perguntas Básicas

1. **Por que a `struct KMeansData` tem ponteiros duplicados (ex.: `pontos` e `d_pontos`)?**
   > Porque em CUDA a CPU (*Host*) e a GPU (*Device*) têm memórias físicas separadas (RAM e VRAM). `pontos` aponta para a RAM (onde lemos o arquivo do disco e calculamos o SSE final), enquanto `d_pontos` aponta para a VRAM (alocada via `cudaMalloc`), única memória acessível diretamente pelos kernels da GPU.

2. **Como é calculado o número de blocos (`n_blocks`) e o índice global de cada thread?**
   > O número de blocos é `(N + num_threads - 1) / num_threads` (divisão inteira arredondada para cima, garantindo pelo menos `N` threads). Cada thread calcula seu índice único com `blockIdx.x * blockDim.x + threadIdx.x`. Como o último bloco pode ter threads além de `N - 1`, usamos a proteção `if (indice < N)` para evitar acesso fora dos limites do vetor.

3. **Por que transferimos `pontos` para a GPU antes do laço principal, em vez de transferir em cada iteração?**
   > Porque a matriz `pontos` não muda durante o algoritmo e ocupa ~185,5 MB. Transferi-la pelo barramento PCIe a cada iteração seria extremamente lento. Copiando uma única vez antes do laço, durante as 50 iterações só transferimos os 4 bytes do inteiro `mudancas` da GPU para a CPU.

#### Perguntas Intermediárias

4. **Por que as threads com `indice >= N` no kernel `etapa_atribuicao_mudancas` NÃO podem dar `return;` logo no início da função?**
   > Porque o kernel chama `__syncthreads()` mais adiante para a redução em memória compartilhada. Em CUDA, `__syncthreads()` é uma barreira para **todas** as threads do bloco; se algumas threads saírem com `return`, as demais ficam esperando indefinidamente, causando *deadlock* no bloco. Por isso, threads excedentes apenas mantêm `mudou = 0`, escrevem `0` em `mudancas_bloco[threadIdx.x]` e participam normalmente das barreiras.

5. **Qual o papel da memória compartilhada (`extern __shared__ int mudancas_bloco[]`) no kernel de atribuição?**
   > Ela serve para fazer uma **redução em árvore** da contagem de mudanças localmente dentro de cada bloco, em memória *on-chip* muito mais rápida que a global. Assim, em vez de todas as `N` threads competirem por um único `atomicAdd` global em `d_mudancas`, apenas `threadIdx.x == 0` de cada bloco faz um único `atomicAdd` global com a soma parcial do bloco.

6. **Por que o kernel `etapa_atualizacao_par_normalizacao` lança `K * D` threads em vez de apenas `K` threads?**
   > Porque $K = 64$ é um número muito pequeno para saturar uma GPU (são apenas 2 warps!). Lançando $K \times D = 5.760$ threads, aumentamos o grau de paralelismo em 90 vezes e ainda garantimos acessos perfeitamente coalescidos (threads vizinhas leem `somas[indice]` e escrevem `centroides[indice]` em posições contíguas).

#### Perguntas Avançadas

7. **Qual é o maior gargalo de desempenho atual do `kmeans_cuda.cu` e como você o otimizaria?**
   > Há dois gargalos principais:
   > 1. **Contenção atômica global na Etapa 2 (`etapa_atualizacao_par_acumulacao`):** são ~46,9 milhões de `atomicAdd` globais por iteração. A otimização imediata é usar **privatização em *shared memory*** por bloco (como $K \times D \times 4 = 22,5\text{ KB}$, cabe nos 48 KB de *shared memory* de cada SM), acumulando localmente no bloco e realizando apenas 1 `atomicAdd` global por bloco ao final.
   > 2. **Acesso não coalescido a `pontos` e releitura de `centroides` na Etapa 1:** como `pontos` está em *row-major* `[N * D]`, threads de um mesmo warp acessam com *stride* de 360 bytes. Transpor `pontos` para layout **SoA (`[D * N]`)** tornaria a leitura 100% coalescida, e colocar `centroides` (22,5 KB) em **`__constant__` ou `__shared__` memory** reduziria drasticamente o tráfego na VRAM.

8. **Existe algum problema sutil na forma como o tempo `Tempo K-means` está sendo medido no `kmeans_cuda.cu`?**
   > Sim, dois pontos dignos de nota: primeiro, `etapa_atualizacao` lança kernels de forma assíncrona e o laço termina sem chamar `cudaDeviceSynchronize()` antes de `t_fim = tempo_atual_seg()`, o que significa que o tempo dos dois kernels da **última iteração** pode não estar totalmente contabilizado em `t_fim - t_ini`. Segundo, as transferências `copiar_kmeans_para_device` (H2D) e `copiar_resultados_para_host` (D2H) estão fora da janela cronometrada; se quisermos medir o *speedup* fim-a-fim incluindo o custo de PCIe, devemos medi-las separadamente ou incluí-las na análise.

9. **Por que usar 1, 2, 4, 8 ou 16 threads por bloco em CUDA degrada fortemente a performance, ao contrário do OpenMP onde 4 ou 8 threads são excelentes?**
   > Em CPUs (OpenMP), cada thread mapeia para um núcleo físico potente (ou *hardware thread*). Em GPUs NVIDIA (CUDA), o escalonamento mínimo de hardware é um **warp de 32 threads** executando em lockstep (SIMT). Um bloco com 4 threads ocupa um warp inteiro de 32 *lanes*, deixando 28 *lanes* (87,5%) ociosas! Além disso, GPUs dependem de alta **ocupação** (muitos warps ativos por SM) para esconder a alta latência da memória global (~500 ciclos). Portanto, blocos em CUDA devem ser múltiplos de 32 (como 128 ou 256).

---

## 4. Programa 4 — Validação de Referência em Python (`kmeans_sequencial/validar_sklearn.py`)

Arquivo principal: [validar_sklearn.py](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/validar_sklearn.py)

### 4.1 Objetivo e Funcionamento Geral

O script [validar_sklearn.py](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/validar_sklearn.py) atua como um **oráculo externo e independente** para validar a corretude matemática da implementação em C (`kmeans_seq.c`) usando a biblioteca consolidada `scikit-learn`. Ele executa o K-means sobre o subconjunto leve `teste_5k.txt` ($N = 5.000, D = 90$) com parâmetros espelhados aos do programa em C ($K = 8$, `max_iter = 20`, precisão `float32` e inicialização com os $K$ primeiros pontos) e imprime iterações, SSE final (`inertia_`), contagem por cluster e as 5 primeiras coordenadas de cada centróide.

### 4.2 Estrutura do Código

Script linear e conciso de 33 linhas:
- **Importações ([L1-L2](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/validar_sklearn.py#L1-L2)):** `numpy` (leitura e manipulação de matrizes) e `sklearn.cluster.KMeans`.
- **Constantes de configuração ([L5-L7](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/validar_sklearn.py#L5-L7)):** `ARQUIVO`, `K = 8`, `MAX_ITER = 20`.
- **Carga e pré-processamento ([L10](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/validar_sklearn.py#L10)):** `np.loadtxt(..., dtype=np.float32)[:, 1:]`.
- **Instanciação e treino do modelo ([L13-L21](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/validar_sklearn.py#L13-L21)):** `KMeans(...)` e `kmeans.fit(dados)`.
- **Sumarização e impressão ([L24-L33](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/validar_sklearn.py#L24-L33)):** `np.unique`, `kmeans.inertia_` e formatação `%.4f`.

### 4.3 Explicação Detalhada da Implementação

Cada hiperparâmetro do `KMeans` em [L13-L20](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/validar_sklearn.py#L13-L20) foi cuidadosamente escolhido para reproduzir exatamente o algoritmo escrito em C:
- `dtype=np.float32`: garante aritmética de precisão simples (32 bits), compatível com `float` em C.
- `[:, 1:]`: descarta a coluna 0 (equivalente a `skip_col0 = 1`).
- `init=dados[:K].copy()`: força os centróides iniciais a serem exatamente os $K$ primeiros pontos (evitando o padrão `k-means++`). O `.copy()` protege a matriz original contra modificações internas.
- `n_init=1`: impede que o `scikit-learn` rode múltiplas reinicializações (padrão histórico era 10).
- `max_iter=MAX_ITER`: limita a 20 iterações.
- `tol=0.0`: desativa o critério padrão de parada precoce baseado na norma de Frobenius do deslocamento dos centróides (`1e-4`), fazendo o algoritmo parar apenas quando houver convergência exata (ou `max_iter`), assim como `mudancas == 0` em C.
- `algorithm="lloyd"`: usa o algoritmo clássico de Lloyd (força bruta sobre todos os $K$ centróides), igual ao nosso código C.

### 4.4 Fluxo de Execução

1. Carrega todas as 5.000 linhas de `../Base_de_dados/teste_5k.txt` separadas por vírgula como `float32` e remove a coluna 0.
2. Copia os 8 primeiros pontos como centróides iniciais e executa `kmeans.fit(dados)`.
3. Extrai o número de pontos por cluster via `np.unique(kmeans.labels_, return_counts=True)`.
4. Exibe dimensões, número de iterações (`kmeans.n_iter_`), SSE (`kmeans.inertia_`) e, para cada cluster `c`, a contagem e as 5 primeiras coordenadas formatadas com 4 casas decimais.

### 4.5 Conceitos Técnicos Envolvidos

- **Oráculo de Teste (*Test Oracle*):** Referência independente e confiável usada para verificar se uma implementação própria produz saídas matematicamente corretas.
- **`inertia_` no `scikit-learn`:** É exatamente o **SSE** (soma das distâncias euclidianas ao quadrado de cada amostra ao seu centróide mais próximo).
- **Algoritmo de Lloyd vs Elkan:** Lloyd calcula todas as $N \cdot K$ distâncias por iteração (simples e ideal para paralelização regular em CPU/GPU); Elkan usa a desigualdade triangular para podar cálculos redundantes de distância (mais rápido em alguns casos sequenciais, porém irregular e com maior consumo de memória).

### 4.6 Decisões de Implementação e Alternativas

- **Usar `teste_5k.txt` em vez de `YearPredictionMSD.txt`:** `np.loadtxt` em Python é lento para arquivos de centenas de MB; validar em 5.000 pontos leva menos de 1 segundo e já valida toda a lógica matemática de atribuição, atualização, critério de parada e cálculo de SSE.
- **Alternativa mais completa:** Escrever um validador que leia automaticamente `centroides_seq.txt` e verifique numericamente `np.allclose(cent_c, cent_sklearn, atol=1e-3)` em vez de exigir comparação visual no terminal.

### 4.7 Possíveis Limitações e Problemas

1. **Bug potencial se houver cluster vazio ([L24](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/validar_sklearn.py#L24) e [L33](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/validar_sklearn.py#L33)):** `np.unique(kmeans.labels_, return_counts=True)` retorna apenas os clusters que possuem ao menos 1 ponto. Se algum cluster ficar vazio, `len(contagens) < K` e `contagens[c]` lançará `IndexError` (além de desalinhar os índices dos clusters seguintes). A correção segura seria `contagens = np.bincount(kmeans.labels_, minlength=K)`.
2. **Parâmetros *hardcoded*:** Caminho, `K` e `MAX_ITER` estão fixos no código e o caminho relativo exige execução a partir de `kmeans_sequencial/`.
3. **Diferenças sutis de arredondamento internas do `scikit-learn`:** O `scikit-learn` centraliza os dados pela média antes de rodar o K-means internamente (para estabilidade numérica) e desfaz a translação ao final, usando rotinas Cython/BLAS. Por isso, diferenças na ordem de $10^{-4}$ nos centróides ou mínimas variações no SSE são esperadas e aceitáveis.

### 4.8 Preparação para a Sabatina — `validar_sklearn.py`

1. **(Básica) Por que você precisou configurar `init=dados[:K].copy()`, `n_init=1`, `tol=0.0` e `algorithm="lloyd"`?**
   > Porque, por padrão, o `scikit-learn` usa inicialização aleatória `k-means++` e tolerância de parada `tol=1e-4`. Sem fixar esses quatro parâmetros e o `dtype=np.float32`, o `scikit-learn` partiria de centróides diferentes ou pararia antes, impossibilitando a comparação direta com a nossa implementação em C.

2. **(Intermediária) O que representa o atributo `kmeans.inertia_` impresso pelo script?**
   > Representa exatamente o **SSE (Sum of Squared Errors)** — a soma das distâncias euclidianas ao quadrado de cada ponto até o centróide do seu respectivo cluster. Comparar `kmeans.inertia_` com o `SSE final` do código C valida globalmente se a partição obtida é equivalente.

3. **(Avançada) Há alguma armadilha no uso de `np.unique(kmeans.labels_, return_counts=True)` na linha 24?**
   > Sim. Se algum cluster terminar sem pontos (cluster vazio), `np.unique` não inclui esse rótulo no vetor retornado, encurtando `contagens` e causando desalinhamento de índices ou `IndexError` no `for c in range(K)`. Usar `np.bincount(kmeans.labels_, minlength=K)` garante sempre um vetor de tamanho `K` indexado exatamente pelo ID do cluster.

---

## 5. Programas 5 — Scripts de Automação e Benchmark (`benchmark_oficial.sh`, `executar.sh`, `test_run.sh`)

Arquivos: [benchmark_oficial.sh](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/benchmark_oficial.sh), [executar.sh](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/executar.sh) e [test_run.sh](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/test_run.sh).

### 5.1 Objetivo e Funcionamento Geral

Os três scripts Bash automatizam tarefas repetitivas de compilação, execução, validação e coleta de métricas:
- **[benchmark_oficial.sh](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/benchmark_oficial.sh) (91 linhas):** Orquestra o benchmark oficial comparando `kmeans_seq` e `kmeans_omp` para $1, 2, 4, 8, 16$ e $32$ threads, validando a execução de 1 thread com `diff` e gerando automaticamente a tabela formatada de Tempo, Speedup e Eficiência pronta para documentação.
- **[executar.sh](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/executar.sh) (108 linhas):** Script unificado projetado para compilar e executar automaticamente `kmeans_seq.c` e, caso estejam na mesma pasta (ex.: no empacotamento final), também `kmeans_omp.c` e `kmeans_cuda.cu`, executando `diff -q` contra `centroides_seq.txt`.
- **[test_run.sh](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/test_run.sh) (8 linhas):** Atalho de teste rápido que roda `kmeans_seq` em `teste_5k.txt`, executa `validar_sklearn.py` e recorta as primeiras colunas de `centroides_seq.txt` com `cut` para conferência visual imediata.

### 5.2 Estrutura dos Scripts

- **`benchmark_oficial.sh`:** Parâmetros posicionais com valores padrão (`${1:-...}`) $\rightarrow$ detecção de compilador (`gcc` ou `gcc-8`) $\rightarrow$ validação de existência de arquivos $\rightarrow$ compilação dupla $\rightarrow$ execução sequencial com extração via `awk` $\rightarrow$ loop `for T in 1 2 4 8 16 32` salvando tempos em array associativo `TEMPOS_OMP` + `diff` para `T=1` $\rightarrow$ cálculo e impressão da tabela final via `awk`.
- **`executar.sh`:** Parâmetros com valores padrão $\rightarrow$ detecção `gcc`/`gcc-8` $\rightarrow$ etapa `[1/3]` Sequencial (obrigatória) $\rightarrow$ etapa `[2/3]` OpenMP (condicional a `[ -f "kmeans_omp.c" ]`) $\rightarrow$ etapa `[3/3]` CUDA (condicional a `[ -f "kmeans_cuda.cu" ]` e `command -v nvcc`).
- **`test_run.sh`:** 3 comandos sequenciais simples (`./kmeans_seq ...`, `python3 validar_sklearn.py`, `cut -d' ' -f1-10 centroides_seq.txt`).

### 5.3 Explicação Detalhada da Implementação

- **`set -e` ([benchmark_oficial.sh:L9](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/benchmark_oficial.sh#L9), [executar.sh:L10](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/executar.sh#L10)):** Faz o shell abortar imediatamente se qualquer comando retornar código de saída diferente de zero (evita continuar um benchmark após falha de compilação ou leitura).
- **Fallback `gcc` $\rightarrow$ `gcc-8`:** Pensado especificamente para o servidor acadêmico **PARCODE**, onde por vezes o compilador disponível é `gcc-8`.
- **Expansão de parâmetros com padrão (`${2:-515345}`):** Se o argumento posicional não for passado ou for vazio, assume o padrão do `YearPredictionMSD.txt`.
- **Extração de tempo e aritmética decimal com `awk` ([benchmark_oficial.sh:L50](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/benchmark_oficial.sh#L50), [L85-L89](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/benchmark_oficial.sh#L85-L89)):**
  - `awk '/Tempo K-means/ {print $4}'`: busca a linha `"Tempo K-means    : 70.224606 s"` e extrai o 4º campo separado por espaços (`$1=Tempo`, `$2=K-means`, `$3=:`, `$4=70.224606`).
  - Como o Bash não possui aritmética nativa em ponto flutuante, `awk` calcula `speedup = tseq / tp` e `efic = (speedup / t) * 100.0`.
- **Validação seletiva em `benchmark_oficial.sh` ([L66-L72](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_OMP/benchmark_oficial.sh#L66-L72)):** Executa `diff -q` apenas quando `T == 1`, justamente porque apenas para 1 thread a ordem de soma em `float` é garantidamente idêntica à do sequencial.

### 5.4 Fluxo de Execução (`benchmark_oficial.sh`)

```mermaid
flowchart LR
    A["Valida arquivos e escolhe gcc/gcc-8"] --> B["Compila kmeans_seq e kmeans_omp (-O3)"]
    B --> C["Executa kmeans_seq e extrai T_SEQ via awk"]
    C --> D["Loop T em (1, 2, 4, 8, 16, 32): roda OMP_NUM_THREADS=T ./kmeans_omp"]
    D --> E["Se T==1: diff -q contra centroides_seq.txt"]
    E --> F["Armazena TEMPOS_OMP[T]"]
    F --> G["awk calcula Speedup e Eficiência e imprime tabela"]
```

### 5.5 Conceitos Técnicos Envolvidos

- **Shebang (`#!/usr/bin/env bash`):** Localiza o interpretador `bash` no `PATH` do ambiente de forma mais portável do que `#!/bin/bash`.
- **Arrays Associativos em Bash (`declare -A`):** Dicionários chave-valor disponíveis a partir do Bash 4.0.
- **Códigos de Saída e `diff -q`:** A flag `-q` (*brief*) suprime o conteúdo das diferenças e retorna código `0` se arquivos forem idênticos ou `1` se diferirem, ideal para condicionais `if diff -q ...`.

### 5.6 Decisões de Implementação e Alternativas

- **Reprodutibilidade:** Encapsular as flags de compilação (`-O3 -std=c99 -Wall -Wextra`) garante que todas as versões sejam comparadas sob o mesmo nível de otimização.
- **Alternativa superior:** Utilizar um `Makefile` (para gerenciar dependências de compilação) e executar cada configuração $M$ vezes (ex.: 3 a 5 execuções) reportando a mediana e o desvio padrão para reduzir ruído do sistema operacional.

### 5.7 Possíveis Limitações e Problemas

> [!WARNING]
> **Incompatibilidade real identificada em [`executar.sh` (L93)](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_sequencial/executar.sh#L93):**
> O script chama:
> ```bash
> ./kmeans_cuda "$ARQUIVO_DADOS" "$N" "$D" "$K" "$MAX_ITER" "$SKIP_COL0" centroides_cuda.txt
> ```
> Porém, [`kmeans_cuda.cu` (L454-L468)](file:///c:/Users/RAFS/Desktop/CoPa_TP1/kmeans_cuda/kmeans_cuda.cu#L454-L468) exige `<num_threads_block>` como 7º argumento obrigatório (`argv[7]`) e `[saida.txt]` como 8º (`argv[8]`). Nessa chamada, `"centroides_cuda.txt"` cai em `argv[7]`, `atoi("centroides_cuda.txt")` retorna `0`, e o `kmeans_cuda` falha com `"Erro: parâmetros inválidos"`. Para corrigir, basta passar um valor de threads por bloco (ou iterar sobre `1 2 4 8 16 32` / `128 256`) antes de `centroides_cuda.txt`.

Outras limitações menores:
- **`benchmark_oficial.sh`:** Executa apenas 1 medição por configuração (sem média/mediana) e não testa a versão CUDA.
- **`test_run.sh`:** Não possui *shebang*, assume que `kmeans_seq` já foi compilado e usa `cut -d' ' -f1-10`, que conta espaços individuais — como `Cluster %3d (n=%7d):` tem largura variável de espaços de alinhamento, o número de coordenadas exibidas pode variar ligeiramente por linha.

### 5.8 Preparação para a Sabatina — Scripts Shell

1. **(Básica) Por que os scripts usam `set -e` no início e `awk` para calcular speedup?**
   > `set -e` interrompe o script imediatamente diante de qualquer erro de compilação ou execução, evitando coletar métricas inválidas. O `awk` é usado porque o Bash faz apenas aritmética inteira; o `awk` realiza divisões em ponto flutuante e formatação tabular com `printf`.

2. **(Intermediária) Por que `benchmark_oficial.sh` faz `diff -q` apenas para `T = 1` thread?**
   > Porque, com 1 thread, a ordem de soma dos pontos em `float` é idêntica à do sequencial, exigindo igualdade textual exata. Com múltiplas threads, pequenas diferenças de arredondamento da soma em ponto flutuante podem alterar a última casa decimal em `%.4f` sem indicar erro de lógica.

3. **(Avançada) Você notou alguma incompatibilidade se rodar `executar.sh` junto com `kmeans_cuda.cu`?**
   > Sim. Na linha 93 do `executar.sh`, o `kmeans_cuda` é chamado sem o argumento obrigatório `<num_threads_block>` antes do arquivo de saída, o que faz `atoi("centroides_cuda.txt")` retornar `0` e abortar por parâmetro inválido. A correção é incluir `<num_threads_block>` (ex.: `256` ou um laço de tamanhos de bloco) como 7º argumento na chamada.

---

## 6. Síntese Comparativa Final (Revisão Rápida para Sabatina)

| Aspecto | `kmeans_seq.c` (Sequencial) | `kmeans_omp.c` (OpenMP CPU) | `kmeans_cuda.cu` (CUDA GPU) |
| :--- | :--- | :--- | :--- |
| **Arquitetura alvo** | CPU (1 núcleo) | CPU Multicore (memória compartilhada) | GPU NVIDIA (Host + Device) |
| **Compilação** | `gcc -O3 -std=c99 ...` | `gcc -O3 -std=c99 -fopenmp ...` | `nvcc -O3 ...` |
| **Etapa 1 (Map)** | Laço sequencial `i = 0..N-1` | `#pragma omp for schedule(static) reduction(+:mudancas)` | Kernel `etapa_atribuicao_mudancas` (1 thread/ponto + redução *shared memory*) |
| **Etapa 2 (Reduce)** | Laço sequencial `i = 0..N-1` + normalização `c = 0..K-1` | **Fundida** na Etapa 1 em buffers privados com *padding* 64B + redução global paralela `c = 0..K-1` | Kernel `etapa_atualizacao_par_acumulacao` (`atomicAdd` global) + Kernel `etapa_atualizacao_par_normalizacao` ($K \times D$ threads) |
| **Sincronização** | Nenhuma | Barreiras implícitas (`single`, `omp for`) + `reduction` | `__syncthreads()` (bloco), `atomicAdd` (global), `cudaMemcpy` (Host-Device) |
| **Cronometria** | `clock_gettime(CLOCK_MONOTONIC)` | `omp_get_wtime()` | `clock_gettime(CLOCK_MONOTONIC)` (sem `cudaDeviceSynchronize` final) |
| **Determinismo** | 100% determinístico | Determinístico para $P$ fixo (idêntico ao seq. para $P=1$) | Não determinístico em `float` (ordem de `atomicAdd` global) |
| **Principal ponto forte** | Simplicidade, *baseline* limpo e layout 1D otimizado | Sem *locks*, fusão de leitura (1 passada/iteração), proteção contra *false sharing*, região persistente | Cópia única H2D de `pontos`, redução em *shared memory* na Etapa 1, normalização $K \times D$ coalescida |
| **Principal oportunidade de melhoria** | Pular `etapa_atualizacao` quando `mudancas == 0`; somar em `double` | Alinhar base a 64B (`aligned_alloc`); observar banda de memória | Privatizar Etapa 2 em *shared memory*; layout SoA em `pontos`; `centroides` em *constant/shared memory*; `cudaDeviceSynchronize()` antes de `t_fim`; blocos múltiplos de 32 |

### Checklist Rápido para Defender Bem na Sabatina

- **Saiba explicar os números:** `YearPredictionMSD` tem $515.345 \times 90 \times 4\text{ B} \approx 185,5\text{ MB}$ (`pontos`) e $64 \times 90 \times 4\text{ B} \approx 22,5\text{ KB}$ (`centroides`). Saber esses dois tamanhos de cabeça explica quase todas as decisões de cache, *loop fusion*, *shared memory* e PCIe!
- **Distinga corretude de igualdade bit-a-bit:** Sempre mencione a **não associatividade de ponto flutuante (IEEE-754)** quando explicar pequenas variações entre sequencial, OpenMP ($P > 1$) e CUDA.
- **Mostre senso crítico:** Reconhecer proativamente limitações (como `atomicAdd` global e ausência de `cudaDeviceSynchronize()` no fim do CUDA, ou o gargalo de banda/oversubscription em 16–32 threads no OpenMP) demonstra domínio profundo do código e da teoria de Computação Paralela.
