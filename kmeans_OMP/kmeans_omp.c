/*
 * TEMPOS DE EXECUÇÃO (Base Completa - Execução Oficial):
 *   Hardware : [Preencher com lscpu - ex: Intel/AMD X cores / Y threads]
 *   Dataset  : YearPredictionMSD.txt (N=515345, D=90, K=64, max_iter=50)
 *
 *   Versão / Threads | Tempo K-means (s) | Speedup (T_seq / T_p) | Eficiência
 *   -----------------+-------------------+-----------------------+-----------
 *   Sequencial       | 70.224606         | 1.00x                 | 100.0%
 *   OpenMP  1 thread | 70.429005         | 1.00x                 |  99.7%
 *   OpenMP  2 threads| 38.026863         | 1.85x                 |  92.3%
 *   OpenMP  4 threads| 23.382385         | 3.00x                 |  75.1%
 *   OpenMP  8 threads| 14.802912         | 4.74x                 |  59.3%
 *   OpenMP 16 threads| 14.966107         | 4.69x                 |  29.3%
 *   OpenMP 32 threads| 13.683512         | 5.13x                 |  16.0%
 *
 *
 * RESUMO DAS MODIFICAÇÕES PARA PARALELIZAÇÃO (OpenMP):
 *   1. Região paralela persistente (#pragma omp parallel) envolvendo todo o
 *      laço de iterações, eliminando o overhead de fork-join a cada iteração.
 *   2. Padrão MAP (#pragma omp for schedule(static) reduction(+:mudancas))
 *      para distribuição uniforme dos N pontos entre as threads.
 *   3. Padrão REDUCE sem locks (sem critical/atomic): cada thread acumula em
 *      buffers privados (somas_locais e contagens_locais) durante a própria
 *      passada de atribuição (lendo pontos[] da RAM apenas 1 vez por iteração).
 *   4. Proteção contra False Sharing: cada bloco privado de thread recebe
 *      padding alinhado a 64 bytes (múltiplo de 8 doubles / 16 ints).
 *   5. Acumuladores de soma em precisão dupla (double) para evitar divergência
 *      numérica pela não-associatividade da soma paralela em float.
 *   6. Redução global e normalização paralelizadas por cluster (c = 0..K-1).
 *   7. omp_set_dynamic(0) garantindo criação exata de 1..32 threads nos testes.
 *
 * COMPILAÇÃO:
 *   gcc -O3 -std=c99 -Wall -Wextra -fopenmp kmeans_omp.c -o kmeans_omp
 *
 * EXECUÇÃO (controlando threads via variável de ambiente ou 8º argumento):
 *   OMP_NUM_THREADS=4 ./kmeans_omp <arquivo> <N> <D> <K> <max_iter> <skip_col0> [saida.txt] [threads]
 *
 * EXEMPLO (YearPredictionMSD):
 *   OMP_NUM_THREADS=4 ./kmeans_omp ../Base_de_dados/YearPredictionMSD.txt 515345 90 64 50 1 centroides_omp_4.txt
 * ============================================================================
 */

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <omp.h>

/* Alinhamento para linha de cache de 64 bytes (8 doubles ou 16 ints) */
#define CACHE_LINE_DOUBLES 8
#define CACHE_LINE_INTS    16

/* Estrutura idêntica à versão sequencial (layout 1D contíguo) */
typedef struct {
    int N;                /* Número de pontos */
    int D;                /* Número de dimensões por ponto */
    int K;                /* Número de clusters (centróides) */
    float *pontos;        /* Vetor 1D [N * D]: pontos[i * D + d] */
    float *centroides;    /* Vetor 1D [K * D]: centroides[c * D + d] */
    double *somas;        /* Vetor 1D [K * D]: somatório global em double por cluster */
    int   *cluster_assoc; /* Vetor 1D [N]: cluster atribuído a cada ponto */
    int   *contagens;     /* Vetor 1D [K]: contagem global de pontos por cluster */
} KMeansData;

/* ----------------------------------------------------------------------------
 * Alocação e liberação dos vetores 1D contíguos
 * ---------------------------------------------------------------------------- */
static int alocar_kmeans(KMeansData *km, int N, int D, int K) {
    km->N = N;
    km->D = D;
    km->K = K;
    km->pontos = NULL;
    km->centroides = NULL;
    km->somas = NULL;
    km->cluster_assoc = NULL;
    km->contagens = NULL;

    km->pontos        = (float *)malloc((size_t)N * (size_t)D * sizeof(float));
    km->centroides    = (float *)malloc((size_t)K * (size_t)D * sizeof(float));
    km->somas         = (double *)malloc((size_t)K * (size_t)D * sizeof(double));
    km->cluster_assoc = (int *)malloc((size_t)N * sizeof(int));
    km->contagens     = (int *)malloc((size_t)K * sizeof(int));

    if (!km->pontos || !km->centroides || !km->somas ||
        !km->cluster_assoc || !km->contagens) {
        fprintf(stderr, "Erro: falha ao alocar memória para N=%d, D=%d, K=%d.\n", N, D, K);
        return -1;
    }
    return 0;
}

static void liberar_kmeans(KMeansData *km) {
    free(km->pontos);
    free(km->centroides);
    free(km->somas);
    free(km->cluster_assoc);
    free(km->contagens);
}

/* ----------------------------------------------------------------------------
 * Leitura da base de dados (suporta CSV numérico e formato binário .bin)
 * Executada sequencialmente e FORA da medição de tempo do K-means.
 * ---------------------------------------------------------------------------- */
static int termina_com(const char *str, const char *sufixo) {
    size_t len_str = strlen(str);
    size_t len_suf = strlen(sufixo);
    if (len_suf > len_str) return 0;
    return strcmp(str + len_str - len_suf, sufixo) == 0;
}

static int carregar_binario(const char *caminho, KMeansData *km) {
    FILE *fp = fopen(caminho, "rb");
    if (!fp) {
        perror("Erro ao abrir arquivo binário");
        return -1;
    }

    int n_arq = 0, d_arq = 0;
    if (fread(&n_arq, sizeof(int), 1, fp) != 1 ||
        fread(&d_arq, sizeof(int), 1, fp) != 1) {
        fprintf(stderr, "Erro ao ler cabeçalho (N, D) do arquivo binário.\n");
        fclose(fp);
        return -1;
    }

    if (n_arq < km->N || d_arq != km->D) {
        fprintf(stderr, "Erro: dimensões do binário (%d x %d) incompatíveis com (%d x %d).\n",
                n_arq, d_arq, km->N, km->D);
        fclose(fp);
        return -1;
    }

    size_t total_floats = (size_t)km->N * (size_t)km->D;
    size_t lidos = fread(km->pontos, sizeof(float), total_floats, fp);
    fclose(fp);

    if (lidos != total_floats) {
        fprintf(stderr, "Erro: leitura incompleta (%zu de %zu floats).\n", lidos, total_floats);
        return -1;
    }
    return 0;
}

static int carregar_csv(const char *caminho, KMeansData *km, int skip_col0) {
    FILE *fp = fopen(caminho, "r");
    if (!fp) {
        perror("Erro ao abrir arquivo CSV");
        return -1;
    }

    char linha[16384];
    int i = 0;

    while (i < km->N && fgets(linha, sizeof(linha), fp)) {
        char *ptr = linha;
        char *fim = NULL;

        if (skip_col0) {
            (void)strtof(ptr, &fim);
            ptr = (*fim == ',' || *fim == ';' || *fim == '\t') ? fim + 1 : fim;
        }

        float *destino = &km->pontos[(size_t)i * (size_t)km->D];
        for (int d = 0; d < km->D; d++) {
            destino[d] = strtof(ptr, &fim);
            if (fim == ptr) {
                fprintf(stderr, "Erro de parsing na linha %d, coluna %d.\n", i + 1, d);
                fclose(fp);
                return -1;
            }
            ptr = (*fim == ',' || *fim == ';' || *fim == '\t') ? fim + 1 : fim;
        }
        i++;
    }

    fclose(fp);
    if (i < km->N) {
        fprintf(stderr, "Erro: arquivo contém apenas %d registros (esperado %d).\n", i, km->N);
        return -1;
    }
    return 0;
}

static int carregar_dados(const char *caminho, KMeansData *km, int skip_col0) {
    if (termina_com(caminho, ".bin")) {
        return carregar_binario(caminho, km);
    }
    return carregar_csv(caminho, km, skip_col0);
}

/* ----------------------------------------------------------------------------
 * Inicialização determinística idêntica ao sequencial (primeiros K pontos)
 * ---------------------------------------------------------------------------- */
static void inicializar_centroides(KMeansData *km) {
    size_t bytes_centroides = (size_t)km->K * (size_t)km->D * sizeof(float);
    memcpy(km->centroides, km->pontos, bytes_centroides);

    for (int i = 0; i < km->N; i++) {
        km->cluster_assoc[i] = -1;
    }
}

/* ----------------------------------------------------------------------------
 * Validação pós-execução (FORA da cronometria): SSE e exportação de centróides
 * ---------------------------------------------------------------------------- */
static double calcular_sse(const KMeansData *km) {
    double sse = 0.0;
    for (int i = 0; i < km->N; i++) {
        int c = km->cluster_assoc[i];
        const float *p = &km->pontos[(size_t)i * (size_t)km->D];
        const float *cent = &km->centroides[(size_t)c * (size_t)km->D];
        double dist_sq = 0.0;

        for (int d = 0; d < km->D; d++) {
            double diff = (double)p[d] - (double)cent[d];
            dist_sq += diff * diff;
        }
        sse += dist_sq;
    }
    return sse;
}

static void salvar_centroides(const char *caminho, const KMeansData *km) {
    FILE *fp = fopen(caminho, "w");
    if (!fp) {
        perror("Aviso: não foi possível salvar arquivo de centróides");
        return;
    }

    for (int c = 0; c < km->K; c++) {
        fprintf(fp, "Cluster %3d (n=%7d):", c, km->contagens[c]);
        const float *cent = &km->centroides[(size_t)c * (size_t)km->D];
        for (int d = 0; d < km->D; d++) {
            fprintf(fp, " %.4f", cent[d]);
        }
        fprintf(fp, "\n");
    }
    fclose(fp);
}

/* ----------------------------------------------------------------------------
 * Função Principal
 * ---------------------------------------------------------------------------- */
int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr,
                "Uso: %s <arquivo_entrada> <N> <D> <K> <max_iter> <skip_col0> [saida.txt] [num_threads]\n",
                argv[0]);
        return 1;
    }

    const char *arquivo_entrada = argv[1];
    int N         = atoi(argv[2]);
    int D         = atoi(argv[3]);
    int K         = atoi(argv[4]);
    int max_iter  = atoi(argv[5]);
    int skip_col0 = atoi(argv[6]);
    const char *arquivo_saida = (argc >= 8) ? argv[7] : "centroides_omp.txt";
    int num_threads_arg       = (argc >= 9) ? atoi(argv[8]) : 0;

    if (N <= 0 || D <= 0 || K <= 0 || K > N || max_iter <= 0) {
        fprintf(stderr, "Erro: parâmetros inválidos (verifique N, D, K <= N e max_iter).\n");
        return 1;
    }

    /* MUDANÇA OPENMP #1: Controle determinístico da quantidade de threads.
     * Desabilitar o ajuste dinâmico garante que testes com 16 ou 32 threads
     * realmente instanciem esse número de threads (essencial para medir
     * escalabilidade e oversubscription em CPUs com menos núcleos físicos). */
    omp_set_dynamic(0);
    if (num_threads_arg > 0) {
        omp_set_num_threads(num_threads_arg);
    }
    int max_threads = omp_get_max_threads();

    KMeansData km;
    if (alocar_kmeans(&km, N, D, K) != 0) {
        liberar_kmeans(&km);
        return 1;
    }

    /* MUDANÇA OPENMP #2: Pré-alocação de acumuladores privados por thread
     * com padding de 64 bytes (8 doubles para somas, 16 ints para contagens).
     * - Evita o uso de #pragma omp critical / atomic dentro do laço de N pontos.
     * - Elimina False Sharing entre linhas de cache de threads adjacentes.
     * - Usa double nas somas para eliminar divergências de arredondamento.
     * - Alocado 1 única vez fora do laço iterativo (sem malloc/free por iteração). */
    size_t elems_soma   = (size_t)K * (size_t)D;
    size_t stride_somas = ((elems_soma + CACHE_LINE_DOUBLES - 1) / CACHE_LINE_DOUBLES) * CACHE_LINE_DOUBLES;
    size_t stride_cont  = (((size_t)K + CACHE_LINE_INTS - 1) / CACHE_LINE_INTS) * CACHE_LINE_INTS;

    double *somas_locais     = (double *)malloc((size_t)max_threads * stride_somas * sizeof(double));
    int    *contagens_locais = (int *)malloc((size_t)max_threads * stride_cont * sizeof(int));

    if (!somas_locais || !contagens_locais) {
        fprintf(stderr, "Erro: falha ao alocar buffers privados OpenMP para %d threads.\n", max_threads);
        free(somas_locais);
        free(contagens_locais);
        liberar_kmeans(&km);
        return 1;
    }

    /* Leitura de disco isolada da medição de desempenho do K-means */
    double t_io_ini = omp_get_wtime();
    if (carregar_dados(arquivo_entrada, &km, skip_col0) != 0) {
        free(somas_locais);
        free(contagens_locais);
        liberar_kmeans(&km);
        return 1;
    }
    double t_io_fim = omp_get_wtime();

    /* Inicialização determinística antes da região cronometrada */
    inicializar_centroides(&km);

    /* ========================================================================
     * INÍCIO DA REGIÃO CRONOMETRADA (COMPUTAÇÃO PARALELA K-MEANS)
     * ======================================================================== */
    int mudancas = 0;
    int iter_executadas = 0;
    int threads_efetivas = 1;

    double t_ini = omp_get_wtime();

    /* MUDANÇA OPENMP #3: Região paralela persistente envolvendo todo o laço
     * de iterações. Evita o custo repetido de criação/destruição de threads
     * (fork-join) a cada iteração do K-means. default(none) força declaração
     * explícita de escopo, prevenindo compartilhamentos acidentais. */
    #pragma omp parallel default(none) \
        shared(km, max_iter, somas_locais, contagens_locais, \
               stride_somas, stride_cont, mudancas, iter_executadas, threads_efetivas)
    {
        const int tid      = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const int n_pts    = km.N;
        const int n_dims   = km.D;
        const int n_clust  = km.K;

        const float *restrict pontos  = km.pontos;
        float *restrict centroides    = km.centroides;
        int   *restrict cluster_assoc = km.cluster_assoc;

        /* Ponteiros exclusivos desta thread nos buffers com padding */
        double *restrict minha_soma = &somas_locais[(size_t)tid * stride_somas];
        int    *restrict minha_cont = &contagens_locais[(size_t)tid * stride_cont];

        #pragma omp single nowait
        {
            threads_efetivas = nthreads;
        }

        int iter;
        for (iter = 0; iter < max_iter; iter++) {
            /* Cada thread zera seu próprio acumulador em paralelo (sem contenção) */
            memset(minha_soma, 0, (size_t)n_clust * (size_t)n_dims * sizeof(double));
            memset(minha_cont, 0, (size_t)n_clust * sizeof(int));

            /* Apenas uma thread zera o contador global de mudanças;
             * a barreira implícita do 'single' garante mudancas == 0 antes do 'for'. */
            #pragma omp single
            {
                mudancas = 0;
            }

            /* MUDANÇA OPENMP #4: ETAPA 1 (Padrão MAP) + ETAPA 2a (REDUCE LOCAL)
             * - schedule(static): divisão em blocos contíguos de tamanho ~N/P.
             *   Ideal pois cada ponto executa exatamente K*D operações (carga uniforme),
             *   evitando overhead dinâmico e maximizando acertos na cache L1/L2.
             * - reduction(+:mudancas): soma privada por thread combinada ao final.
             * - Fusão de leitura: acumular em minha_soma logo após encontrar melhor_c
             *   evita ler a matriz pontos[] (~185 MB) duas vezes da RAM por iteração. */
            #pragma omp for schedule(static) reduction(+:mudancas)
            for (int i = 0; i < n_pts; i++) {
                const float *restrict p = &pontos[(size_t)i * (size_t)n_dims];
                float menor_dist = FLT_MAX;
                int melhor_c = 0;

                for (int c = 0; c < n_clust; c++) {
                    const float *restrict cent = &centroides[(size_t)c * (size_t)n_dims];
                    float dist_sq = 0.0f;

                    /* Distância euclidiana ao quadrado (sem sqrtf) */
                    for (int d = 0; d < n_dims; d++) {
                        float diff = p[d] - cent[d];
                        dist_sq += diff * diff;
                    }

                    if (dist_sq < menor_dist) {
                        menor_dist = dist_sq;
                        melhor_c = c;
                    }
                }

                if (cluster_assoc[i] != melhor_c) {
                    cluster_assoc[i] = melhor_c;
                    mudancas++;
                }

                /* Acumulação local exclusiva desta thread em double (zero data race) */
                minha_cont[melhor_c]++;
                double *restrict soma_local_c = &minha_soma[(size_t)melhor_c * (size_t)n_dims];
                for (int d = 0; d < n_dims; d++) {
                    soma_local_c[d] += (double)p[d];
                }
            }
            /* Barreira implícita do 'omp for': 'mudancas' e todos os buffers locais
             * estão completos e consistentes para todas as threads. */

            /* Salva critério de parada em variável privada ANTES da próxima barreira,
             * impedindo corrida com o reset 'mudancas = 0' da iteração seguinte. */
            int convergiu = (mudancas == 0);

            /* MUDANÇA OPENMP #5: ETAPA 2b (REDUCE GLOBAL + NORMALIZAÇÃO)
             * Cada cluster 'c' é reduzido de forma independente em paralelo:
             * soma-se as contribuições de todas as threads [0..nthreads-1] e
             * atualiza-se imediatamente centroides[c]. */
            #pragma omp for schedule(static)
            for (int c = 0; c < n_clust; c++) {
                int total_c = 0;
                double *restrict soma_global_c = &km.somas[(size_t)c * (size_t)n_dims];
                memset(soma_global_c, 0, (size_t)n_dims * sizeof(double));

                for (int t = 0; t < nthreads; t++) {
                    int count_t = contagens_locais[(size_t)t * stride_cont + (size_t)c];
                    if (count_t > 0) {
                        total_c += count_t;
                        const double *restrict soma_t =
                            &somas_locais[(size_t)t * stride_somas + (size_t)c * (size_t)n_dims];
                        for (int d = 0; d < n_dims; d++) {
                            soma_global_c[d] += soma_t[d];
                        }
                    }
                }

                km.contagens[c] = total_c;
                if (total_c > 0) {
                    double inv_count = 1.0 / (double)total_c;
                    float *restrict cent = &centroides[(size_t)c * (size_t)n_dims];
                    for (int d = 0; d < n_dims; d++) {
                        cent[d] = (float)(soma_global_c[d] * inv_count);
                    }
                }
            }
            /* Barreira implícita do 'omp for': novos centróides visíveis a todas as threads */

            if (convergiu) {
                iter++;
                break;
            }
        }

        #pragma omp single nowait
        {
            iter_executadas = iter;
        }
    }

    double t_fim = omp_get_wtime();
    /* ========================================================================
     * FIM DA REGIÃO CRONOMETRADA
     * ======================================================================== */

    /* Métricas de desempenho e validação (FORA da cronometria) */
    double sse = calcular_sse(&km);
    salvar_centroides(arquivo_saida, &km);

    printf("=== K-means OpenMP (%d thread(s)) ===\n", threads_efetivas);
    printf("Entrada          : %s (N=%d, D=%d, K=%d)\n", arquivo_entrada, N, D, K);
    printf("Iteracoes        : %d / %d\n", iter_executadas, max_iter);
    printf("Tempo de I/O     : %.6f s\n", t_io_fim - t_io_ini);
    printf("Tempo K-means    : %.6f s\n", t_fim - t_ini);
    printf("SSE final        : %.4e\n", sse);
    printf("Centroides salvos: %s\n", arquivo_saida);

    free(somas_locais);
    free(contagens_locais);
    liberar_kmeans(&km);
    return 0;
}