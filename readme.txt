================================================================================
GUIA DE COMPILAÇÃO E EXECUÇÃO
PROJETO 01 — IMPLEMENTAÇÃO PARALELA DO ALGORITMO K-MEANS (SEQ, OPENMP E CUDA)
================================================================================

Disciplina    : Computação Paralela — ICEI / PUC Minas
Contribuidores: Felipe Pereira, Mateus Ottoni e Rikerson Silva

Este arquivo apresenta instruções completas de como preparar o ambiente,
compilar e executar todas as versões do algoritmo K-means (Sequencial, OpenMP
e CUDA) e os scripts auxiliares presentes neste repositório.

--------------------------------------------------------------------------------
1. ESTRUTURA DO REPOSITÓRIO
--------------------------------------------------------------------------------

CoPa_TP1/
|-- Base_de_dados/
|   |-- .gitkeep                   (Mantém a pasta no Git)
|   |-- YearPredictionMSD.txt      (Base principal: N=515345, D=90, skip_col0=1)
|   |-- teste_5k.txt               (Base reduzida para testes: N=5000, D=90)
|-- kmeans_sequencial/
|   |-- kmeans_seq.c               (Implementação sequencial de referência em C)
|   |-- executar.sh                (Script auxiliar para execução isolada)
|   |-- test_run.sh                (Teste rápido comparando C com scikit-learn)
|   |-- validar_sklearn.py         (Validação de referência em Python)
|-- kmeans_OMP/
|   |-- kmeans_omp.c               (Implementação paralela CPU com OpenMP)
|   |-- benchmark_oficial.sh       (Benchmark dedicado: Sequencial vs OpenMP)
|-- kmeans_cuda/
|   |-- kmeans_cuda.cu             (Implementação paralela GPU com CUDA)
|-- executar.sh                    (Script principal: compila e executa tudo)
|-- executar_teste_5k.sh           (Script de teste rápido na base de 5k pontos)
|-- execution_times.csv            (Tempos registrados no benchmark completo)
|-- readme.md                      (Documentação geral do projeto em Markdown)
|-- readme.txt                     (Este guia de compilação e execução)

--------------------------------------------------------------------------------
2. PRÉ-REQUISITOS E PREPARAÇÃO DA BASE DE DADOS
--------------------------------------------------------------------------------

2.1. Ferramentas necessárias:
- Sistema operacional: Linux (Ubuntu / servidor PARCODE / WSL)
- Compilador C com suporte a OpenMP: gcc (ou gcc-8)
- Toolkit NVIDIA CUDA (para a versão GPU): nvcc e placa NVIDIA compatível
- Python 3 com numpy e scikit-learn (opcional, apenas para validar_sklearn.py)

Para verificar se as ferramentas estão instaladas no terminal:
  gcc --version
  echo | cpp -fopenmp -dM | grep -i openmp
  nvcc --version
  python3 --version

2.2. Base de dados:
Os arquivos da pasta Base_de_dados/ não são versionados no Git devido ao tamanho
(~448 MB). Antes de executar:
  1) Baixe a base YearPredictionMSD (UCI Machine Learning Repository) e salve
     o arquivo em:
       Base_de_dados/YearPredictionMSD.txt

  2) Para gerar a base reduzida de testes rápidos (5.000 linhas), execute a
     partir da raiz do repositório:
       head -n 5000 Base_de_dados/YearPredictionMSD.txt > Base_de_dados/teste_5k.txt

2.3. Nota para Windows / WSL (quebras de linha CRLF):
Caso algum script .sh apresente erro ao executar no Linux/WSL por quebra de
linha no formato Windows, execute na raiz do projeto:
  sed -i 's/\r$//' executar.sh executar_teste_5k.sh

--------------------------------------------------------------------------------
3. PARÂMETROS DE LINHA DE COMANDO
--------------------------------------------------------------------------------

Assinatura de cada executável:

  Sequencial:
    ./kmeans_seq  <arquivo_entrada> <N> <D> <K> <max_iter> <skip_col0> [saida.txt]

  OpenMP:
    ./kmeans_omp  <arquivo_entrada> <N> <D> <K> <max_iter> <skip_col0> [saida.txt] [num_threads]

  CUDA:
    ./kmeans_cuda <arquivo_entrada> <N> <D> <K> <max_iter> <skip_col0> <num_threads_block> [saida.txt]

Significado dos parâmetros:
  <arquivo_entrada>    Caminho para a base (.txt/.csv ou binário .bin)
  <N>                  Número de pontos (linhas) a ler da base
  <D>                  Número de dimensões (colunas numéricas) por ponto
  <K>                  Número de clusters (centróides)
  <max_iter>           Limite máximo de iterações (para antes se mudancas == 0)
  <skip_col0>          1 para descartar a primeira coluna (ex.: ano em
                       YearPredictionMSD.txt); 0 para usar todas as colunas
  <num_threads_block>  (Obrigatório em CUDA) Quantidade de threads por bloco na
                       GPU (ex.: 1, 2, 4, 8, 16, 32)
  [saida.txt]          (Opcional) Arquivo onde os centróides finais serão salvos
  [num_threads]        (Opcional em OpenMP) Quantidade de threads OpenMP; também
                       pode ser definida pela variável OMP_NUM_THREADS

--------------------------------------------------------------------------------
4. EXECUÇÃO AUTOMATIZADA (SCRIPTS NA RAIZ DO PROJETO)
--------------------------------------------------------------------------------

Todos os comandos desta seção devem ser executados na raiz do repositório
(pasta CoPa_TP1/).

================================================================================
4.1. BENCHMARK COMPLETO — TODAS AS VERSÕES (executar.sh)
================================================================================

Compila e executa automaticamente:
  1) kmeans_sequencial/kmeans_seq.c (referência)
  2) kmeans_OMP/kmeans_omp.c (com 32, 16, 8, 4, 2 e 1 threads)
  3) kmeans_cuda/kmeans_cuda.cu (com 32, 16, 8, 4, 2 e 1 threads por bloco)

Ao final de cada execução paralela, compara os centróides com a versão
sequencial usando diff.

Passos:
  1) Conceda permissão de execução (apenas na primeira vez):
       chmod +x executar.sh

  2) Execute com os parâmetros padrão (YearPredictionMSD: N=515345, D=90,
     K=64, max_iter=1000, skip_col0=1):
       ./executar.sh

  3) Ou informe os parâmetros manualmente:
       ./executar.sh Base_de_dados/YearPredictionMSD.txt 515345 90 64 1000 1

Observação CUDA: o script compila kmeans_cuda.cu com "-arch=sm_80". Caso a GPU
do ambiente utilize outra arquitetura (ex.: sm_61 para GT 1030, sm_75 para
Turing, sm_86 para RTX série 30), ajuste a flag -arch na linha 101 de
executar.sh ou compile manualmente (seção 5.3).

================================================================================
4.2. TESTE RÁPIDO COM 5.000 PONTOS (executar_teste_5k.sh)
================================================================================

Compila e executa as versões Sequencial, OpenMP (1 a 32 threads) e CUDA
(1 a 32 threads/bloco) na base reduzida Base_de_dados/teste_5k.txt, validando
as saídas com diff.

Passos:
  1) Conceda permissão de execução (apenas na primeira vez):
       chmod +x executar_teste_5k.sh

  2) Execute com os parâmetros padrão (N=5000, D=90, K=64, max_iter=50,
     skip_col0=1):
       ./executar_teste_5k.sh

  3) Ou execute com os parâmetros usados na validação em Python (K=8,
     max_iter=20):
       ./executar_teste_5k.sh Base_de_dados/teste_5k.txt 5000 90 8 20 1

--------------------------------------------------------------------------------
5. COMPILAÇÃO E EXECUÇÃO MANUAL DE CADA VERSÃO
--------------------------------------------------------------------------------

Os comandos abaixo consideram que o terminal está na raiz do repositório
(CoPa_TP1/).

================================================================================
5.1. VERSÃO SEQUENCIAL (kmeans_sequencial/kmeans_seq.c)
================================================================================

1) Compilação:
     gcc -O3 -std=c99 -Wall -Wextra kmeans_sequencial/kmeans_seq.c -o kmeans_sequencial/kmeans_seq

2) Execução na base completa (YearPredictionMSD):
     ./kmeans_sequencial/kmeans_seq Base_de_dados/YearPredictionMSD.txt 515345 90 64 1000 1 kmeans_sequencial/centroides_seq.txt

3) Execução na base de teste rápida (teste_5k):
     ./kmeans_sequencial/kmeans_seq Base_de_dados/teste_5k.txt 5000 90 64 50 1 kmeans_sequencial/centroides_seq_5k.txt

Observação: Se [saida.txt] for omitido, o arquivo padrão salvo é
"centroides_seq.txt" no diretório atual.

================================================================================
5.2. VERSÃO PARALELA OPENMP — CPU (kmeans_OMP/kmeans_omp.c)
================================================================================

1) Compilação (obrigatória a flag -fopenmp):
     gcc -O3 -std=c99 -Wall -Wextra -fopenmp kmeans_OMP/kmeans_omp.c -o kmeans_OMP/kmeans_omp

2) Execução na base completa definindo threads via OMP_NUM_THREADS (ex.: 8):
     OMP_NUM_THREADS=8 ./kmeans_OMP/kmeans_omp Base_de_dados/YearPredictionMSD.txt 515345 90 64 1000 1 kmeans_OMP/centroides_omp_8.txt

3) Execução na base completa passando o número de threads como 8º argumento:
     ./kmeans_OMP/kmeans_omp Base_de_dados/YearPredictionMSD.txt 515345 90 64 1000 1 kmeans_OMP/centroides_omp_8.txt 8

4) Execução na base de teste rápida (4 threads):
     OMP_NUM_THREADS=4 ./kmeans_OMP/kmeans_omp Base_de_dados/teste_5k.txt 5000 90 64 50 1 kmeans_OMP/centroides_omp_5k_4.txt

Observação: Se [saida.txt] for omitido, o arquivo padrão salvo é
"centroides_omp.txt" no diretório atual. Para testar escalabilidade, varie o
número de threads entre 1, 2, 4, 8, 16 e 32.

================================================================================
5.3. VERSÃO PARALELA CUDA — GPU (kmeans_cuda/kmeans_cuda.cu)
================================================================================

1) Compilação com nvcc:
     nvcc -O3 kmeans_cuda/kmeans_cuda.cu -o kmeans_cuda/kmeans_cuda -arch=sm_80

   (Dica: remova "-arch=sm_80" ou substitua pela arquitetura Compute Capability
   da GPU disponível no ambiente caso necessário.)

2) Execução na base completa (ex.: 16 threads por bloco):
     ./kmeans_cuda/kmeans_cuda Base_de_dados/YearPredictionMSD.txt 515345 90 64 1000 1 16 kmeans_cuda/centroides_cuda_16.txt

3) Execução na base de teste rápida (ex.: 16 threads por bloco):
     ./kmeans_cuda/kmeans_cuda Base_de_dados/teste_5k.txt 5000 90 64 50 1 16 kmeans_cuda/centroides_cuda_5k_16.txt

Observação: Se [saida.txt] for omitido, o arquivo padrão salvo é
"centroides_par_c.txt" no diretório atual. Para avaliar o desempenho em GPU,
varie <num_threads_block> entre 1, 2, 4, 8, 16 e 32.

--------------------------------------------------------------------------------
6. SCRIPTS AUXILIARES E VALIDAÇÃO DE CORRETUDE
--------------------------------------------------------------------------------

================================================================================
6.1. BENCHMARK SEQUENCIAL vs OPENMP (kmeans_OMP/benchmark_oficial.sh)
================================================================================

Compila e executa kmeans_seq e kmeans_omp (1, 2, 4, 8, 16 e 32 threads),
valida 1 thread contra o sequencial via diff e imprime tabela de Tempo,
Speedup e Eficiência.

  cd kmeans_OMP
  chmod +x benchmark_oficial.sh

  # Base completa (padrão do script: max_iter=50)
  ./benchmark_oficial.sh

  # Base completa até convergência (max_iter=1000)
  ./benchmark_oficial.sh ../Base_de_dados/YearPredictionMSD.txt 515345 90 64 1000 1

  # Base reduzida (teste_5k)
  ./benchmark_oficial.sh ../Base_de_dados/teste_5k.txt 5000 90 8 20 1

================================================================================
6.2. VALIDAÇÃO COM SCIKIT-LEARN (kmeans_sequencial/validar_sklearn.py)
================================================================================

Executa o K-means da biblioteca scikit-learn (algoritmo de Lloyd, tol=0.0,
inicialização determinística com os primeiros K pontos) em teste_5k.txt
(K=8, max_iter=20) para validar a corretude da implementação em C.

  cd kmeans_sequencial
  source ../.venv/bin/activate   # opcional, se utilizar o ambiente virtual
  python3 validar_sklearn.py

Para executar kmeans_seq, validar_sklearn.py e visualizar as primeiras colunas
dos centróides em sequência (com kmeans_seq já compilado):
  cd kmeans_sequencial
  chmod +x test_run.sh
  ./test_run.sh

================================================================================
6.3. VALIDAÇÃO ENTRE AS VERSÕES VIA DIFF
================================================================================

A partir da raiz do projeto, compare os centróides salvos pelas versões
paralelas contra a referência sequencial:

  diff -q kmeans_sequencial/centroides_seq.txt kmeans_OMP/centroides_omp_8.txt
  diff -q kmeans_sequencial/centroides_seq.txt kmeans_cuda/centroides_cuda_16.txt

Se o comando não produzir saída no terminal, os arquivos são idênticos.
Eventuais diferenças na última casa decimal em CUDA podem ocorrer devido ao
arredondamento em ponto flutuante de 32 bits (float) frente à acumulação em
double na CPU.
