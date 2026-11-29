================================================================================
GUIA DE COMPILACAO E EXECUCAO - PROJETO 01: K-MEANS (SEQUENCIAL, OPENMP E CUDA)
================================================================================

Este arquivo apresenta um guia pratico, em portugues do Brasil, para compilar e
executar cada programa e script presente neste repositorio.

--------------------------------------------------------------------------------
1. ESTRUTURA DO PROJETO
--------------------------------------------------------------------------------

CoPa_TP1/
|-- Base_de_dados/
|   |-- YearPredictionMSD.txt      (Base principal: N=515345, D=90, skip_col0=1)
|   |-- teste_5k.txt               (Base reduzida para testes rapidos: N=5000, D=90)
|-- kmeans_sequencial/
|   |-- kmeans_seq.c               (Implementacao sequencial em C)
|   |-- executar.sh                (Script automatizado de compilacao/execucao)
|   |-- test_run.sh                (Teste rapido comparando C com scikit-learn)
|   |-- validar_sklearn.py         (Validacao de referencia em Python)
|-- kmeans_OMP/
|   |-- kmeans_omp.c               (Implementacao paralela em CPU com OpenMP)
|   |-- benchmark_oficial.sh       (Benchmark completo: Sequencial vs OpenMP)
|-- kmeans_cuda/
|   |-- kmeans_cuda.cu             (Implementacao paralela em GPU com CUDA)
|-- readme.md                      (Documentacao geral do projeto)
|-- readme.txt                     (Este guia de execucao)

--------------------------------------------------------------------------------
2. PRE-REQUISITOS
--------------------------------------------------------------------------------

- Sistema operacional: Linux (ambiente recomendado, ex.: Ubuntu / servidor PARCODE)
- Compilador C com suporte a OpenMP: gcc (ou gcc-8)
- Toolkit NVIDIA CUDA (para a versao GPU): nvcc e placa NVIDIA compativel
- Python 3 com numpy e scikit-learn (apenas para o script validar_sklearn.py)

Para verificar se as ferramentas estao disponiveis no terminal:
  gcc --version
  nvcc --version
  python3 --version

--------------------------------------------------------------------------------
3. SIGNIFICADO DOS PARAMETROS DE LINHA DE COMANDO
--------------------------------------------------------------------------------

Todos os programas em C/CUDA recebem os seguintes parametros basicos:

  <arquivo_entrada>   Caminho para a base de dados (.txt/.csv ou binario .bin)
  <N>                 Numero de pontos (linhas) a serem lidos da base
  <D>                 Numero de dimensoes (colunas numericas) por ponto
  <K>                 Numero de clusters (centroides)
  <max_iter>          Numero maximo de iteracoes do K-means
  <skip_col0>         1 para ignorar a primeira coluna (ex.: ano em
                      YearPredictionMSD.txt); 0 para usar todas as colunas
  [saida.txt]         (Opcional) Nome do arquivo onde os centroides finais serao
                      salvos

Parametros especificos:
  [num_threads]        (Opcional em kmeans_omp) Quantidade de threads OpenMP.
                       Tambem pode ser definida via OMP_NUM_THREADS.
  <num_threads_block>  (Obrigatorio em kmeans_cuda) Quantidade de threads por
                       bloco na GPU (ex.: 1, 2, 4, 8, 16, 32, 128, 256).

--------------------------------------------------------------------------------
4. COMO EXECUTAR CADA PROGRAMA
--------------------------------------------------------------------------------

================================================================================
4.1. VERSAO SEQUENCIAL (kmeans_sequencial/kmeans_seq.c)
================================================================================

1) Entre na pasta do programa:
   cd kmeans_sequencial

2) Compile o codigo:
   gcc -O3 -std=c99 -Wall -Wextra kmeans_seq.c -o kmeans_seq

3) Execute o programa:
   Sintaxe:
     ./kmeans_seq <arquivo_entrada> <N> <D> <K> <max_iter> <skip_col0> [saida.txt]

   Exemplo com a base completa (YearPredictionMSD):
     ./kmeans_seq ../Base_de_dados/YearPredictionMSD.txt 515345 90 64 50 1 centroides_seq.txt

   Exemplo com a base de teste rapida (teste_5k):
     ./kmeans_seq ../Base_de_dados/teste_5k.txt 5000 90 8 20 1 centroides_seq.txt

   Observacao: Se [saida.txt] for omitido, o arquivo padrao salvo e
   "centroides_seq.txt".

================================================================================
4.2. VERSAO PARALELA OPENMP - CPU (kmeans_OMP/kmeans_omp.c)
================================================================================

1) Entre na pasta do programa:
   cd kmeans_OMP

2) Compile o codigo (com a flag -fopenmp):
   gcc -O3 -std=c99 -Wall -Wextra -fopenmp kmeans_omp.c -o kmeans_omp

3) Execute o programa:
   Sintaxe:
     OMP_NUM_THREADS=<T> ./kmeans_omp <arquivo_entrada> <N> <D> <K> <max_iter> <skip_col0> [saida.txt] [num_threads]

   Exemplo com 4 threads na base completa (usando variavel de ambiente):
     OMP_NUM_THREADS=4 ./kmeans_omp ../Base_de_dados/YearPredictionMSD.txt 515345 90 64 50 1 centroides_omp_4.txt

   Exemplo com 8 threads na base completa (passando o numero de threads como argumento):
     ./kmeans_omp ../Base_de_dados/YearPredictionMSD.txt 515345 90 64 50 1 centroides_omp_8.txt 8

   Exemplo com a base de teste rapida (4 threads):
     OMP_NUM_THREADS=4 ./kmeans_omp ../Base_de_dados/teste_5k.txt 5000 90 8 20 1 centroides_omp_4.txt

   Observacao: Se [saida.txt] for omitido, o arquivo padrao salvo e
   "centroides_omp.txt".

================================================================================
4.3. VERSAO PARALELA CUDA - GPU (kmeans_cuda/kmeans_cuda.cu)
================================================================================

1) Entre na pasta do programa:
   cd kmeans_cuda

2) Compile o codigo com nvcc:
   nvcc -O3 kmeans_cuda.cu -o kmeans_cuda

3) Execute o programa:
   Sintaxe:
     ./kmeans_cuda <arquivo_entrada> <N> <D> <K> <max_iter> <skip_col0> <num_threads_block> [saida.txt]

   Exemplo com a base completa (32 threads por bloco):
     ./kmeans_cuda ../Base_de_dados/YearPredictionMSD.txt 515345 90 64 50 1 32 centroides_cuda.txt

   Exemplo com a base de teste rapida (2 threads por bloco):
     ./kmeans_cuda ../Base_de_dados/teste_5k.txt 5000 90 8 20 1 2 centroides_cuda.txt

   Observacao: Se [saida.txt] for omitido, o arquivo padrao salvo e
   "centroides_par_c.txt".

================================================================================
4.4. VALIDACAO COM SCIKIT-LEARN (kmeans_sequencial/validar_sklearn.py)
================================================================================

Este script executa o K-means da biblioteca scikit-learn na base teste_5k.txt
(K=8, max_iter=20) com inicializacao identica (primeiros K pontos) para validar
os resultados gerados pelas implementacoes em C.

1) Entre na pasta:
   cd kmeans_sequencial

2) (Opcional) Ative o ambiente virtual, se existir:
   source ../.venv/bin/activate

3) Execute o script:
   python3 validar_sklearn.py

--------------------------------------------------------------------------------
5. SCRIPTS AUXILIARES DE AUTOMACAO E BENCHMARK
--------------------------------------------------------------------------------

================================================================================
5.1. BENCHMARK OFICIAL SEQUENCIAL vs OPENMP (kmeans_OMP/benchmark_oficial.sh)
================================================================================

Compila e executa automaticamente a versao sequencial e a versao OpenMP com
1, 2, 4, 8, 16 e 32 threads, valida a saida de 1 thread contra o sequencial via
diff e imprime a tabela final de Tempo, Speedup e Eficiencia.

1) Entre na pasta kmeans_OMP:
   cd kmeans_OMP

2) Conceda permissao de execucao (apenas na primeira vez):
   chmod +x benchmark_oficial.sh

3) Execute o benchmark completo (usa YearPredictionMSD.txt por padrao):
   ./benchmark_oficial.sh

   Ou execute na base reduzida de teste:
   ./benchmark_oficial.sh ../Base_de_dados/teste_5k.txt 5000 90 8 20 1

================================================================================
5.2. SCRIPT DE TESTE RAPIDO E VALIDACAO (kmeans_sequencial/test_run.sh)
================================================================================

Executa kmeans_seq na base teste_5k.txt, roda validar_sklearn.py e exibe as
primeiras colunas dos centroides salvos para comparacao visual.

1) Certifique-se de ja ter compilado kmeans_seq (secao 4.1).

2) Entre na pasta kmeans_sequencial e execute:
   cd kmeans_sequencial
   chmod +x test_run.sh
   ./test_run.sh

================================================================================
5.3. SCRIPT AUTOMATIZADO GERAL (kmeans_sequencial/executar.sh)
================================================================================

Compila e executa kmeans_seq.c (e tambem kmeans_omp.c / kmeans_cuda.cu caso
os arquivos-fonte estejam na mesma pasta).

1) Entre na pasta kmeans_sequencial:
   cd kmeans_sequencial

2) Conceda permissao de execucao:
   chmod +x executar.sh

3) Execute passando o caminho da base de dados:
   Base completa:
     ./executar.sh ../Base_de_dados/YearPredictionMSD.txt

   Base reduzida:
     ./executar.sh ../Base_de_dados/teste_5k.txt 5000 90 8 20 1

   Nota: Caso queira executar a versao CUDA, utilize o comando manual descrito
   na secao 4.3, pois kmeans_cuda exige o parametro <num_threads_block>.

--------------------------------------------------------------------------------
6. VALIDACAO ENTRE AS VERSOES (DIFF)
--------------------------------------------------------------------------------

Para verificar se os centroides gerados pelas versoes paralelas coincidem com a
versao sequencial, utilize o comando diff no terminal (a partir da raiz do
projeto):

  diff -q kmeans_sequencial/centroides_seq.txt kmeans_OMP/centroides_omp_4.txt
  diff -q kmeans_sequencial/centroides_seq.txt kmeans_cuda/centroides_cuda.txt

Se nao houver saida no terminal, os arquivos sao identicos. Pequenas variacoes
na ultima casa decimal podem ocorrer em execucoes paralelas devido a ordem de
soma em ponto flutuante (float 32 bits).
