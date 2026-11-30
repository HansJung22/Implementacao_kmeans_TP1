#!/usr/bin/env bash
# ==============================================================================
# Script: benchmark_oficial.sh (executar de dentro de CoPa_TP1/kmeans_OMP)
# Descrição: Compila e executa kmeans_seq (em ../kmeans_sequencial) e
#            kmeans_omp (na pasta atual) na base completa para 1..32 threads,
#            exibindo a tabela final de Tempo, Speedup e Eficiência.
# ==============================================================================

set -e

# Caminhos relativos a partir de kmeans_OMP/
DIR_SEQ="../kmeans_sequencial"
DIR_DADOS="../Base_de_dados"

# Parâmetros padrão (YearPredictionMSD completa)
ARQUIVO_DADOS="${1:-$DIR_DADOS/YearPredictionMSD.txt}"
N="${2:-515345}"
D="${3:-90}"
K="${4:-64}"
MAX_ITER="${5:-50}"
SKIP_COL0="${6:-1}"

CC="gcc"
if ! command -v gcc >/dev/null 2>&1 && command -v gcc-8 >/dev/null 2>&1; then
    CC="gcc-8"
fi
CFLAGS="-O3 -std=c99 -Wall -Wextra"

# Checagens iniciais
for arq in "$ARQUIVO_DADOS" "$DIR_SEQ/kmeans_seq.c" "./kmeans_omp.c"; do
    if [ ! -f "$arq" ]; then
        echo "ERRO: Arquivo não encontrado: $arq"
        exit 1
    fi
done

echo "=================================================================="
echo " COMPILANDO VERSÕES (Sequencial e OpenMP)"
echo "=================================================================="
$CC $CFLAGS "$DIR_SEQ/kmeans_seq.c" -o "$DIR_SEQ/kmeans_seq"
$CC $CFLAGS -fopenmp ./kmeans_omp.c -o ./kmeans_omp
echo "Compilação concluída."

echo ""
echo "=================================================================="
echo " [1/2] EXECUTANDO SEQUENCIAL (N=$N, D=$D, K=$K, iter=$MAX_ITER)"
echo "=================================================================="
SAIDA_SEQ=$("$DIR_SEQ/kmeans_seq" "$ARQUIVO_DADOS" "$N" "$D" "$K" "$MAX_ITER" "$SKIP_COL0" "$DIR_SEQ/centroides_seq.txt")
echo "$SAIDA_SEQ"
T_SEQ=$(echo "$SAIDA_SEQ" | awk '/Tempo K-means/ {print $4}')

echo ""
echo "=================================================================="
echo " [2/2] EXECUTANDO OPENMP (1, 2, 4, 8, 16 e 32 threads)"
echo "=================================================================="

declare -A TEMPOS_OMP

for T in 1 2 4 8 16 32; do
    echo ""
    echo "--- OpenMP: $T thread(s) ---"
    SAIDA_OMP=$(OMP_NUM_THREADS=$T ./kmeans_omp "$ARQUIVO_DADOS" "$N" "$D" "$K" "$MAX_ITER" "$SKIP_COL0" "centroides_omp_${T}.txt")
    echo "$SAIDA_OMP"
    TEMPOS_OMP[$T]=$(echo "$SAIDA_OMP" | awk '/Tempo K-means/ {print $4}')

    if [ "$T" -eq 1 ]; then
        if diff -q "$DIR_SEQ/centroides_seq.txt" "centroides_omp_1.txt" >/dev/null; then
            echo "Validação (diff 1 thread vs seq): OK (idêntico)"
        else
            echo "Validação (diff 1 thread vs seq): AVISO - diferenças detectadas"
        fi
    fi
done

echo ""
echo "=================================================================="
echo " TABELA DE RESULTADOS (Pronta para o cabeçalho do kmeans_omp.c)"
echo "=================================================================="
printf " %-16s | %-17s | %-21s | %-10s\n" "Versão / Threads" "Tempo K-means (s)" "Speedup (T_seq / T_p)" "Eficiência"
echo "------------------+-------------------+-----------------------+-----------"
printf " %-16s | %-17s | %-21s | %-10s\n" "Sequencial" "$T_SEQ" "1.00x" "100.0%"

for T in 1 2 4 8 16 32; do
    TP="${TEMPOS_OMP[$T]}"
    awk -v t="$T" -v tseq="$T_SEQ" -v tp="$TP" 'BEGIN {
        speedup = tseq / tp;
        efic = (speedup / t) * 100.0;
        printf " OpenMP %2d thread | %-17s | %5.2fx                | %5.1f%%\n", t, tp, speedup, efic;
    }'
done
echo "=================================================================="