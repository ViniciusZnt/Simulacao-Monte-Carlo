"""
Simulação de Monte Carlo - Problema do Colecionador (Álbum Copa 2026)
=======================================================================
Álbum: 980 figurinhas únicas
Pacote: 7 figurinhas distintas (sem repetidas dentro do envelope)
Preço: R$ 7,00 por pacotinho

Gera os dados/gráficos para os slides 5, 8 e 9 da apresentação:
- Slide 5: contexto histórico (gráfico de barras simples, dado real do mercado)
- Slide 8: Distribuição de custos (histograma + curva de Gauss), 1.000 e 10.000 sims
- Slide 9: Curva de coleta acumulada + impacto das trocas em grupo
"""

import random
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# ----------------------------------------------------------------------
# PARÂMETROS DO PROBLEMA
# ----------------------------------------------------------------------
ALBUM_SIZE = 980       # espaços únicos no álbum
PACK_SIZE = 7           # figurinhas distintas por pacote (sem repetidas no envelope)
PRECO_PACOTE = 7.00     # R$ por pacotinho

random.seed(42)
np.random.seed(42)


def simular_album_individual(album_size=ALBUM_SIZE, pack_size=PACK_SIZE):
    """
    Simula um colecionador comprando pacotes até completar o álbum.
    Cada pacote contém `pack_size` figurinhas distintas, sorteadas
    uniformemente entre os `album_size` tipos possíveis (sem repetidas
    DENTRO do pacote, mas podendo repetir figurinhas que o colecionador
    já tem de pacotes anteriores).
    Retorna o número de pacotes necessários para completar o álbum.
    """
    meu_album = set()
    pacotes_comprados = 0
    universo = range(album_size)

    while len(meu_album) < album_size:
        pacote = random.sample(universo, pack_size)
        meu_album.update(pacote)
        pacotes_comprados += 1

    return pacotes_comprados


def simular_album_individual_com_curva(album_size=ALBUM_SIZE, pack_size=PACK_SIZE):
    """
    Igual à função acima, mas também retorna o histórico de progresso
    (% do álbum completo após cada pacote comprado), usado para
    construir a "Curva de Coleta" do slide 9.
    """
    meu_album = set()
    pacotes_comprados = 0
    universo = range(album_size)
    progresso = []  # lista de (pacotes_comprados, % completo)

    while len(meu_album) < album_size:
        pacote = random.sample(universo, pack_size)
        meu_album.update(pacote)
        pacotes_comprados += 1
        progresso.append((pacotes_comprados, 100 * len(meu_album) / album_size))

    return pacotes_comprados, progresso


def simular_album_grupo(n_pessoas, album_size=ALBUM_SIZE, pack_size=PACK_SIZE):
    """
    Simula um GRUPO de n_pessoas comprando pacotes de forma independente
    (cada uma abre os próprios envelopes), mas trocando TODAS as figurinhas
    entre si — ou seja, o álbum do grupo é a UNIÃO de tudo que qualquer
    membro já abriu.

    Cada "rodada" representa todos os n_pessoas comprando 1 pacote cada
    (já que costumam comprar no mesmo ritmo). O álbum do grupo está
    completo quando essa união cobre o álbum inteiro.

    Retorna o TOTAL de pacotes comprados somando todos os membros do grupo
    (não o número de rodadas).
    """
    album_grupo = set()
    pacotes_totais = 0
    universo = range(album_size)

    while len(album_grupo) < album_size:
        for _ in range(n_pessoas):
            pacote = random.sample(universo, pack_size)
            album_grupo.update(pacote)
            pacotes_totais += 1
            if len(album_grupo) >= album_size:
                break

    return pacotes_totais


# ========================================================================
# PARTE 1 — SLIDE 8: Distribuição de custos (1.000 e 10.000 simulações)
# ========================================================================

def rodar_simulacoes_individuais(n_simulacoes):
    """Roda N simulações independentes do colecionador individual."""
    resultados = [simular_album_individual() for _ in range(n_simulacoes)]
    return np.array(resultados)


print("=" * 70)
print("PARTE 1: SIMULAÇÕES INDIVIDUAIS (Slide 8)")
print("=" * 70)

print("\nRodando 1.000 simulações...")
resultados_1k = rodar_simulacoes_individuais(1_000)
print(f"[1.000 simulações]  Média: {resultados_1k.mean():.1f}  |  "
      f"Desvio padrão: {resultados_1k.std():.1f}")

print("\nRodando 10.000 simulações (pode levar ~40s)...")
resultados_10k = rodar_simulacoes_individuais(10_000)
print(f"[10.000 simulações] Média: {resultados_10k.mean():.1f}  |  "
      f"Desvio padrão: {resultados_10k.std():.1f}")

np.save("Graficos/resultados_1k.npy", resultados_1k)
np.save("Graficos/resultados_10k.npy", resultados_10k)

# Percentil 5% e 95% (faixa "onde 90% dos colecionadores caem")
p5_10k, p95_10k = np.percentile(resultados_10k, [5, 95])
print(f"\nFaixa dos 90% centrais (10k sims): {p5_10k:.0f} a {p95_10k:.0f} pacotes")


# ========================================================================
# GRÁFICO — SLIDE 8: Histograma + Curva de Gauss (usando 10.000 simulações)
# ========================================================================

def plotar_distribuicao(resultados, titulo_sufixo, nome_arquivo):
    media = resultados.mean()
    desvio = resultados.std()
    p5, p95 = np.percentile(resultados, [5, 95])

    fig, ax = plt.subplots(figsize=(10, 6))

    # Histograma (frequência) para comparar com a curva normal
    n_bins = 40
    counts, bins, patches = ax.hist(
        resultados, bins=n_bins, density=False,
        color="#A8D5BA", edgecolor="#1B2A41", alpha=0.85,
        label="Simulações (frequência)"
    )

    # Curva de Gauss escalada para a mesma escala de frequência do histograma
    bin_width = bins[1] - bins[0]
    x = np.linspace(resultados.min() - 50, resultados.max() + 50, 500)
    y = norm.pdf(x, media, desvio) * len(resultados) * bin_width
    ax.plot(x, y, color="#1B2A41", linewidth=2.2, label="Curva normal (Gauss) ajustada")

    # Linha vertical da média
    ax.axvline(media, color="#C8960C", linestyle=":", linewidth=2.5)

    ax.set_xlabel("Número de pacotinhos (~700 a ~1.500)", fontsize=11, labelpad=28)
    ax.set_ylabel("Frequência", fontsize=11)
    ax.set_title(f"Resultados: Distribuição de Custos nas {titulo_sufixo}",
                 fontsize=14, fontweight="bold", color="#1B2A41")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    # Selo com a média, posicionado abaixo do eixo X (coordenadas da figura)
    ax.annotate(f"{media:.0f}", xy=(media, 0), xycoords=("data", "axes fraction"),
                xytext=(0, -38), textcoords="offset points",
                ha="center", va="top", fontsize=12, fontweight="bold",
                color="white",
                bbox=dict(boxstyle="circle,pad=0.45", facecolor="#C8960C", edgecolor="none"),
                annotation_clip=False)

    fig.savefig(f"Graficos/{nome_arquivo}", dpi=150)
    plt.close(fig)

    print(f"\n--- Estatísticas ({titulo_sufixo}) ---")
    print(f"Média de pacotes necessários: {media:.0f}")
    print(f"Desvio padrão: {desvio:.0f}")
    print(f"Faixa onde 90% dos colecionadores caem: {p5:.0f} a {p95:.0f}")


plotar_distribuicao(resultados_1k, "1.000 Simulações", "slide8_distribuicao_1000.png")
plotar_distribuicao(resultados_10k, "10.000 Simulações", "slide8_distribuicao_10000.png")


# ========================================================================
# PARTE 2 — SLIDE 9: Curva de Coleta + Impacto das Trocas (grupo)
# ========================================================================

print("\n" + "=" * 70)
print("PARTE 2: CURVA DE COLETA E IMPACTO DAS TROCAS (Slide 9)")
print("=" * 70)

# --- Curva de coleta: média de pacotes necessários para atingir cada % do álbum ---
print("\nGerando curva de coleta (100 simulações com histórico completo)...")
N_CURVAS = 100
checkpoints_pct = np.arange(1, 101)  # 1% a 100%
matriz_pacotes_por_pct = np.full((N_CURVAS, 100), np.nan)

for sim_idx in range(N_CURVAS):
    total_pacotes, progresso = simular_album_individual_com_curva()
    progresso = np.array(progresso)  # colunas: [pacotes, pct]
    for i, pct_alvo in enumerate(checkpoints_pct):
        # primeiro ponto em que o progresso atingiu esse percentual
        idx = np.searchsorted(progresso[:, 1], pct_alvo)
        if idx < len(progresso):
            matriz_pacotes_por_pct[sim_idx, i] = progresso[idx, 0]
        else:
            matriz_pacotes_por_pct[sim_idx, i] = progresso[-1, 0]

curva_media_pacotes = np.nanmean(matriz_pacotes_por_pct, axis=0)

# --- Impacto das trocas: simular grupos de 1, 2, 5, 10 pessoas ---
print("Simulando impacto das trocas em grupo (200 simulações por tamanho de grupo)...")
N_SIMS_GRUPO = 200
tamanhos_grupo = [1, 2, 5, 10]
medias_grupo_total = {}      # total de pacotes comprados pelo GRUPO INTEIRO
medias_grupo_por_pessoa = {}  # pacotes que CADA PESSOA precisa comprar, em média

for n_pessoas in tamanhos_grupo:
    resultados_grupo = [simular_album_grupo(n_pessoas) for _ in range(N_SIMS_GRUPO)]
    total_medio = np.mean(resultados_grupo)
    medias_grupo_total[n_pessoas] = total_medio
    medias_grupo_por_pessoa[n_pessoas] = total_medio / n_pessoas
    print(f"  Grupo de {n_pessoas}: total do grupo = {total_medio:.0f} pacotes  |  "
          f"por pessoa = {medias_grupo_por_pessoa[n_pessoas]:.0f} pacotes")

print("\nNOTA MATEMÁTICA: o total de pacotes para o GRUPO fechar o álbum é quase "
      "constante (~1042), pois cada pacote é um sorteio independente da mesma "
      "distribuição — não importa 'quem' compra. O que cai drasticamente é o "
      "número de pacotes (e custo) que CADA PESSOA precisa bancar individualmente, "
      "já que o esforço de coletar é dividido entre os membros do grupo.")

np.save("Graficos/curva_media_pacotes.npy", curva_media_pacotes)

# ========================================================================
# GRÁFICO — SLIDE 9: Curva de Coleta (esquerda) + Rendimento da Colaboração (direita)
# ========================================================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# --- Painel 1: Curva de Coleta ---
ax1.plot(checkpoints_pct, curva_media_pacotes, color="#1B2A41", linewidth=2.5)
ax1.axvspan(90, 100, color="#E8746B", alpha=0.35, label="Últimos 10% (mais caros)")
ax1.set_xlabel("Figurinhas Coletadas (%)", fontsize=11)
ax1.set_ylabel("Pacotes Necessários (Acumulado)", fontsize=11)
ax1.set_title("A Curva de Coleta", fontsize=13, fontweight="bold", color="#1B2A41")
ax1.legend(loc="upper left", fontsize=9)
ax1.grid(alpha=0.3)

# Anotação com custo dos últimos 10%
pacotes_90 = curva_media_pacotes[89]   # índice 89 = 90%
pacotes_100 = curva_media_pacotes[99]  # índice 99 = 100%
pacotes_50 = curva_media_pacotes[49]   # índice 49 = 50%
custo_ultimos_10 = (pacotes_100 - pacotes_90) * PRECO_PACOTE
custo_primeiros_50 = pacotes_50 * PRECO_PACOTE
print(f"\nPacotes para chegar a 50%: {pacotes_50:.0f}  (custo: R$ {custo_primeiros_50:,.0f})")
print(f"Pacotes para chegar a 90%: {pacotes_90:.0f}")
print(f"Pacotes para chegar a 100%: {pacotes_100:.0f}")
print(f"Custo SÓ dos últimos 10%: R$ {custo_ultimos_10:,.0f}")

# --- Painel 2: Rendimento da Colaboração (barras horizontais) ---
# Mostra PACOTES POR PESSOA (esforço/custo individual dentro do grupo),
# que é o que de fato diminui com a colaboração.
labels_grupo = ["Individual", "Dupla", "Grupo de 5", "Grupo de 10"]
valores_grupo = [medias_grupo_por_pessoa[1], medias_grupo_por_pessoa[2],
                  medias_grupo_por_pessoa[5], medias_grupo_por_pessoa[10]]
cores_barras = ["#1B2A41"] * 4

bars = ax2.barh(labels_grupo, valores_grupo, color=cores_barras, edgecolor="#C8960C", linewidth=1.2)
ax2.set_xlabel("Pacotes Médios Necessários (por pessoa)", fontsize=11)
ax2.set_title("O Rendimento da Colaboração", fontsize=13, fontweight="bold", color="#1B2A41")
ax2.invert_yaxis()  # Individual no topo, como no slide original
ax2.grid(axis="x", alpha=0.3)

for bar, valor in zip(bars, valores_grupo):
    ax2.text(valor - max(valores_grupo) * 0.03, bar.get_y() + bar.get_height() / 2,
              f"{valor:.0f}", va="center", ha="right", color="#C8960C",
              fontsize=12, fontweight="bold")

fig.suptitle("Curva de Coleta e o Impacto das Trocas", fontsize=15, fontweight="bold", color="#1B2A41")
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig("Graficos/slide9_curva_e_trocas.png", dpi=150)
plt.close(fig)


# ========================================================================
# GRÁFICO — SLIDE 5: Contexto Histórico de Preço (dado real de mercado, não-MC)
# ========================================================================
# Este gráfico não é fruto de simulação (é dado histórico real de preço),
# mas é incluído aqui para fechar o conjunto visual da apresentação.

anos = ["2002", "2006", "2010", "2014", "2018", "2022", "2026"]
precos_brl = [0.50, 0.60, 0.75, 1.00, 2.00, 4.00, 7.00]
cores = ["#1B2A41"] * (len(anos) - 1) + ["#C8960C"]
 
 
fig, ax = plt.subplots(figsize=(12, 7))
bars = ax.bar(anos, precos_brl, color=cores, edgecolor="#0E1622", linewidth=1)
 
# Rótulo de valor acima de cada barra. Offset proporcional ao maior valor,
# em vez de fixo (+0.03), pra não ficar minúsculo/colado numa escala maior.
y_max = max(precos_brl)
offset = y_max * 0.02
for bar, preco in zip(bars, precos_brl):
    ax.text(bar.get_x() + bar.get_width() / 2, preco + offset, f"US$ {preco:.2f}",
            ha="center", fontsize=12, fontweight="bold", color="#1B2A41")
 
# Seta de variação % entre os DOIS ÚLTIMOS anos da lista (não mais hardcoded).
variacao = (precos_brl[-1] / precos_brl[-2] - 1) * 100
x_seta = len(anos) - 1 + 0.42
y_seta_topo = precos_brl[-1]   # antes era fixo em 1.50
y_seta_base = precos_brl[-2]   # antes era fixo em 1.08
 
ax.annotate(
    "", xy=(x_seta, y_seta_topo), xytext=(x_seta, y_seta_base),
    arrowprops=dict(arrowstyle="<->", color="#C8960C", linewidth=2.2, mutation_scale=18)
)
# Texto com caixa (bbox) ancorando visualmente na seta, em vez de ficar solto
ax.text(x_seta + 0.15, (y_seta_topo + y_seta_base) / 2, f"+{variacao:.0f}%",
        color="#C8960C", fontsize=14, fontweight="bold", va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                  edgecolor="#C8960C", linewidth=1))
 
# +1.4 (em vez de +0.9) dá espaço extra à direita pra seta e texto não cortarem
ax.set_xlim(-0.6, len(anos) - 1 + 1.4)
 
ax.set_ylabel("Price in US$", fontsize=11)
ax.set_title("O Contexto Histórico: Preço dos Pacotinhos", fontsize=14, fontweight="bold", color="#1B2A41")
ax.set_ylim(0, y_max * 1.25)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("Graficos/slide5_preco_historico.png", dpi=150)
plt.close(fig)
 


print("\n" + "=" * 70)
print("CONCLUÍDO! Arquivos gerados em Graficos/:")
print("  - slide5_preco_historico.png")
print("  - slide8_distribuicao_1000.png")
print("  - slide8_distribuicao_10000.png")
print("  - slide9_curva_e_trocas.png")
print("=" * 70)
