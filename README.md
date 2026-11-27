# DivPayout-Analyzer
erramenta interativa em Python que calcula, visualiza e interpreta o Dividend Payout de ações da B3 e globais via yfinance. Gera gráficos anuais, média histórica e análise automática em linguagem simples, com alertas de sustentabilidade, volatilidade e prejuízo. Ideal para investidores que buscam renda passiva.
# =============================================================================
# SCRIPT INTERATIVO: Dividend Payout + Gráficos
# Uso: python payout_interativo.py
# Autor: Engenheiro de Dados / Analista Quantitativo
# =============================================================================

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from datetime import datetime
import os
import warnings
import platform
import subprocess

warnings.filterwarnings("ignore", category=FutureWarning)

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# -----------------------------------------------------------------------------
# 1. COLETA DE DADOS
# -----------------------------------------------------------------------------
def fetch_dividends(ticker: str, start_year: int, end_year: int) -> pd.Series:
    """Retorna dividendos anuais por ação."""
    try:
        t = yf.Ticker(ticker)
        divs = t.dividends
        if divs is None or divs.empty:
            return pd.Series(dtype=float)
        divs = divs[(divs.index.year >= start_year) & (divs.index.year <= end_year)]
        anual = divs.groupby(divs.index.year).sum()
        anual.name = "DPA"
        return anual
    except Exception as e:
        print(f"[ERRO] Dividendos {ticker}: {e}")
        return pd.Series(dtype=float)


def fetch_net_income(ticker: str, start_year: int, end_year: int) -> pd.Series:
    """Retorna lucro líquido anual."""
    try:
        t = yf.Ticker(ticker)
        stmt = t.income_stmt
        if stmt is None or stmt.empty or "Net Income" not in stmt.index:
            return pd.Series(dtype=float)
        lucro = stmt.loc["Net Income"].dropna()
        lucro.index = pd.to_datetime(lucro.index).year
        lucro = lucro[(lucro.index >= start_year) & (lucro.index <= end_year)].sort_index()
        lucro.name = "Lucro_Liquido"
        return lucro
    except Exception as e:
        print(f"[ERRO] Lucro {ticker}: {e}")
        return pd.Series(dtype=float)


def fetch_shares_outstanding(ticker: str) -> float:
    """Retorna o nº de ações em circulação (para calcular LPA real)."""
    try:
        info = yf.Ticker(ticker).info
        shares = info.get("sharesOutstanding") or info.get("impliedSharesOutstanding")
        return float(shares) if shares else np.nan
    except Exception:
        return np.nan


# -----------------------------------------------------------------------------
# 2. CÁLCULO DO PAYOUT
# -----------------------------------------------------------------------------
def calculate_payout(ticker: str, start_year: int, end_year: int) -> pd.DataFrame:
    """
    Calcula payout anual usando DPA / LPA (unidades corretas).
    Se sharesOutstanding não estiver disponível, cai no método Lucro Total
    e sinaliza com 'aprox.'.
    """
    divs = fetch_dividends(ticker, start_year, end_year)
    lucro = fetch_net_income(ticker, start_year, end_year)
    shares = fetch_shares_outstanding(ticker)

    if divs.empty or lucro.empty:
        return pd.DataFrame()

    df = pd.concat([divs, lucro], axis=1).sort_index()
    df.columns = ["DPA", "Lucro_Liquido"]
    df = df.fillna(0)

    # LPA por ano (Lucro / nº de ações). Fallback se shares indisponível.
    metodo = "DPA/LPA" if not np.isnan(shares) and shares > 0 else "DPA/Lucro (aprox.)"
    if metodo == "DPA/LPA":
        df["LPA"] = df["Lucro_Liquido"] / shares
    else:
        df["LPA"] = df["Lucro_Liquido"]

    payouts, status = [], []
    for ano, row in df.iterrows():
        if row["Lucro_Liquido"] <= 0:
            payouts.append(np.nan); status.append("Prejuízo")
        elif row["LPA"] <= 0:
            payouts.append(np.nan); status.append("LPA ≤ 0")
        elif row["DPA"] == 0:
            payouts.append(0.0); status.append("Sem provento")
        else:
            payouts.append(round((row["DPA"] / row["LPA"]) * 100, 2))
            status.append("OK")

    df["Payout_%"] = payouts
    df["Status"] = status
    df["Metodo"] = metodo
    return df.reset_index().rename(columns={"index": "Ano"})


# -----------------------------------------------------------------------------
# 3. GRÁFICOS
# -----------------------------------------------------------------------------
def plot_payout(df: pd.DataFrame, ticker: str, media: float, path: str):
    """Barras do payout + linha da média histórica."""
    fig, ax = plt.subplots(figsize=(10, 5))
    anos = df["Ano"].astype(str)
    valores = pd.to_numeric(df["Payout_%"], errors="coerce")

    cores = ["#2e86de" if not np.isnan(v) else "#cccccc" for v in valores]
    barras = ax.bar(anos, valores, color=cores, edgecolor="black")

    for b, v, st in zip(barras, valores, df["Status"]):
        if np.isnan(v):
            ax.text(b.get_x() + b.get_width()/2, 2, st, ha="center",
                    fontsize=8, color="darkred", rotation=90)
        else:
            ax.text(b.get_x() + b.get_width()/2, v + 0.5, f"{v:.1f}%",
                    ha="center", fontsize=8)

    if not np.isnan(media):
        ax.axhline(media, color="red", linestyle="--", linewidth=1.2,
                   label=f"Média histórica: {media:.1f}%")

    ax.set_title(f"{ticker} — Dividend Payout por Ano ({df['Metodo'].iloc[0]})",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Ano"); ax.set_ylabel("Payout (%)")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.grid(axis="y", alpha=0.3); ax.legend()
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def plot_div_vs_lucro(df: pd.DataFrame, ticker: str, path: str):
    """Eixo duplo: barras de dividendos + linha de lucro."""
    fig, ax1 = plt.subplots(figsize=(10, 5))
    anos = df["Ano"].astype(str)

    ax1.bar(anos, df["DPA"], color="#27ae60", alpha=0.75, label="DPA (R$/ação)")
    ax1.set_xlabel("Ano"); ax1.set_ylabel("Dividendos por ação", color="#27ae60")
    ax1.tick_params(axis="y", labelcolor="#27ae60")

    ax2 = ax1.twinx()
    ax2.plot(anos, df["Lucro_Liquido"], color="#e74c3c", marker="o", linewidth=2,
             label="Lucro líquido")
    ax2.set_ylabel("Lucro líquido", color="#e74c3c")
    ax2.tick_params(axis="y", labelcolor="#e74c3c")
    ax2.axhline(0, color="gray", linewidth=0.8, linestyle=":")

    ax1.set_title(f"{ticker} — Dividendos vs. Lucro Líquido", fontsize=13, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.95))
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def plot_dividendos_acumulados(df: pd.DataFrame, ticker: str, path: str):
    """Curva de dividendos acumulados (efeito bola de neve)."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    acumulado = df["DPA"].cumsum()
    ax.plot(df["Ano"].astype(str), acumulado, marker="o", color="#8e44ad",
            linewidth=2, markersize=6)
    ax.fill_between(range(len(acumulado)), acumulado, alpha=0.2, color="#8e44ad")
    ax.set_title(f"{ticker} — Dividendos Acumulados por Ação", fontsize=13, fontweight="bold")
    ax.set_xlabel("Ano"); ax.set_ylabel("R$ acumulado por ação")
    ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def abrir_arquivo(path: str):
    """Abre o arquivo com o visualizador padrão do SO."""
    try:
        if platform.system() == "Windows":
            os.startfile(path)
        elif platform.system() == "Darwin":
            subprocess.run(["open", path], check=False)
        else:
            subprocess.run(["xdg-open", path], check=False)
    except Exception:
        pass  # falha silenciosa: o arquivo continua salvo em disco


# -----------------------------------------------------------------------------
# 4. EXIBIÇÃO NO TERMINAL
# -----------------------------------------------------------------------------
def imprimir_resumo(ticker: str, df: pd.DataFrame, media: float):
    print("\n" + "=" * 70)
    print(f"📊 RESUMO — {ticker}")
    print("=" * 70)
    print(df[["Ano", "DPA", "LPA", "Payout_%", "Status"]].to_string(index=False))
    print("-" * 70)
    validos = pd.to_numeric(df["Payout_%"], errors="coerce").dropna()
    print(f"📈 Média histórica do payout : {media:.2f}%" if not np.isnan(media) else "📈 Média indisponível")
    print(f"📅 Anos válidos para média   : {len(validos)}")
    if len(validos):
        print(f"🔺 Máximo                     : {validos.max():.2f}%  ({df.loc[validos.idxmax(),'Ano']})")
        print(f"🔻 Mínimo                     : {validos.min():.2f}%  ({df.loc[validos.idxmin(),'Ano']})")
    print(f"🧮 Método de cálculo          : {df['Metodo'].iloc[0]}")
    print("=" * 70)


# -----------------------------------------------------------------------------
# 5. PIPELINE POR TICKER (chamado pelo loop interativo)
# -----------------------------------------------------------------------------
def processar_ticker(ticker: str, inicio: int, fim: int):
    print(f"\n⏳ Consultando {ticker} ({inicio}–{fim})...")
    df = calculate_payout(ticker, inicio, fim)

    if df.empty:
        print(f"❌ Sem dados suficientes para {ticker}. Verifique o ticker (ações da B3 exigem sufixo .SA).")
        return None

    validos = pd.to_numeric(df["Payout_%"], errors="coerce").dropna()
    media = round(validos.mean(), 2) if not validos.empty else np.nan

    imprimir_resumo(ticker, df, media)

    # Exporta CSV
    csv_path = os.path.join(OUTPUT_DIR, f"{ticker.replace('.','_')}_payout.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # Gera gráficos
    base = ticker.replace(".", "_")
    p1 = os.path.join(OUTPUT_DIR, f"{base}_1_payout.png")
    p2 = os.path.join(OUTPUT_DIR, f"{base}_2_div_vs_lucro.png")
    p3 = os.path.join(OUTPUT_DIR, f"{base}_3_acumulado.png")

    plot_payout(df, ticker, media, p1)
    plot_div_vs_lucro(df, ticker, p2)
    plot_dividendos_acumulados(df, ticker, p3)

    print(f"💾 CSV           : {csv_path}")
    print(f"🖼️  Gráficos      : {p1}\n                  {p2}\n                  {p3}")

    # Abre os gráficos automaticamente
    for p in (p1, p2, p3):
        abrir_arquivo(p)

    return {"ticker": ticker, "media": media, "anos": len(df)}


# -----------------------------------------------------------------------------
# 6. LOOP INTERATIVO
# -----------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("💰 ANALISADOR DE DIVIDEND PAYOUT — B3 e Globais")
    print("=" * 70)
    print("Digite o ticker (ex.: PETR4.SA, VALE3.SA, AAPL)")
    print("Comandos especiais: 'sair' / 'exit' para encerrar.\n")

    # Intervalo de anos (padrão 2018–ano atual)
    try:
        inicio = int(input("Ano inicial [2018]: ") or 2018)
        fim = int(input(f"Ano final [{datetime.now().year}]: ") or datetime.now().year)
    except ValueError:
        inicio, fim = 2018, datetime.now().year

    resultados = []
    while True:
        try:
            entrada = input("\n🔎 Ticker (ou 'sair'): ").strip()
            if not entrada:
                continue
            if entrada.lower() in {"sair", "exit", "quit", "q"}:
                break
            # Normalização: usuário pode digitar "petr4" ou "PETR4.SA"
            ticker = entrada.upper()
            if ".SA" not in ticker and "." not in ticker:
                if any(c.isdigit() for c in ticker):
                    ticker += ".SA"  # pistas de B3 (ex.: PETR4, VALE3)
                    print(f"   → Ajustado para {ticker}")
            r = processar_ticker(ticker, inicio, fim)
            if r:
                resultados.append(r)
        except KeyboardInterrupt:
            print("\n⚠️  Interrompido pelo usuário.")
            break
        except Exception as e:
            print(f"❌ Erro ao processar '{entrada}': {e}")

    # Resumo final consolidado
    if resultados:
        print("\n" + "=" * 70)
        print("📋 SESSÃO ENCERRADA — RESUMO")
        print("=" * 70)
        for r in resultados:
            m = f"{r['media']:.2f}%" if not np.isnan(r["media"]) else "N/A"
            print(f"  • {r['ticker']:<12} | Payout médio: {m:>8} | {r['anos']} anos")
        print(f"\n📁 Arquivos em: {os.path.abspath(OUTPUT_DIR)}/")


if __name__ == "__main__":
    main()
