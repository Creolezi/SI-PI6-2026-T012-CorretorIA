"""
Backtest da expectativa futura (projeção 2027-2035) do CorretorIA.

Ideia: fingir que estamos em 2022, projetar 2023-2026 com cada método
e comparar com o que de fato aconteceu no dataset. Assim dá para medir
MSE, RMSE, MAE e MAPE da projeção (hoje o repositório não mede isso).

Métodos comparados (por estado, sobre o preço médio do m² por ano):
  1. tendencia_linear  -> LinearRegression(ano -> preco_m2), igual ao model_benchmark.py
  2. taxa_fixa_5_5     -> (1 + 0.055) ** anos, igual ao pricing_model.py
  3. cagr_historico    -> taxa média de crescimento ajustada no log (log-linear)

Uso (na raiz do repositório):
    python ml/backtest_projecao.py
Gera:
    ml/backtest_projecao_results.json
    static/backtest_projecao.png   (gráfico usado no site e nos slides)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "dataset_sp_imoveis.csv"
OUT_JSON = ROOT / "ml" / "backtest_projecao_results.json"
OUT_PNG = ROOT / "static" / "backtest_projecao.png"  # na pasta static para o site exibir

COL_ESTADO = "estado"        # ajuste se a coluna tiver outro nome
COL_ANO = "ano_transacao"
COL_ALVO = "preco_m2"
ANO_CORTE = 2022             # treina até aqui, testa nos anos seguintes
TAXA_FIXA = 0.055


def metricas(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mse": round(float(mse), 2),
        "rmse": round(float(np.sqrt(mse)), 2),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "mape_pct": round(float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100), 2),
    }


def projetar(anos_treino, y_treino, anos_teste):
    X = np.asarray(anos_treino).reshape(-1, 1)
    Xt = np.asarray(anos_teste).reshape(-1, 1)
    ultimo_ano, ultimo_valor = anos_treino[-1], y_treino[-1]
    passos = np.asarray(anos_teste) - ultimo_ano

    linear = LinearRegression().fit(X, y_treino).predict(Xt)
    taxa_fixa = ultimo_valor * (1 + TAXA_FIXA) ** passos
    log_fit = LinearRegression().fit(X, np.log(y_treino))
    cagr = float(np.exp(log_fit.coef_[0]) - 1)
    cagr_pred = ultimo_valor * (1 + cagr) ** passos

    return {
        "tendencia_linear": linear,
        "taxa_fixa_5_5": taxa_fixa,
        "cagr_historico": cagr_pred,
    }, cagr


def main():
    df = pd.read_csv(DATASET)
    resultados = {"ano_corte": ANO_CORTE, "alvo": COL_ALVO, "estados": {}, "geral": {}}
    acumulado = {}  # metodo -> (y_true, y_pred) de todos os estados

    for estado, grupo in df.groupby(COL_ESTADO):
        serie = grupo.groupby(COL_ANO)[COL_ALVO].mean().sort_index()
        treino = serie[serie.index <= ANO_CORTE]
        teste = serie[serie.index > ANO_CORTE]
        if len(treino) < 3 or teste.empty:
            continue

        preds, cagr = projetar(treino.index.values, treino.values, teste.index.values)
        resultados["estados"][estado] = {
            "anos_teste": teste.index.tolist(),
            "real": teste.round(2).tolist(),
            "cagr_estimado_pct": round(cagr * 100, 2),
            "metodos": {},
        }
        for nome, pred in preds.items():
            resultados["estados"][estado]["metodos"][nome] = {
                "previsto": np.round(pred, 2).tolist(),
                **metricas(teste.values, pred),
            }
            yt, yp = acumulado.setdefault(nome, ([], []))
            yt.extend(teste.values)
            yp.extend(pred)

    for nome, (yt, yp) in acumulado.items():
        resultados["geral"][nome] = metricas(yt, yp)
    resultados["melhor_metodo"] = min(resultados["geral"], key=lambda m: resultados["geral"][m]["rmse"])

    OUT_JSON.write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resultados["geral"], indent=2, ensure_ascii=False))
    print("Melhor método (menor RMSE):", resultados["melhor_metodo"])

    try:
        import matplotlib.pyplot as plt
        estados = list(resultados["estados"])
        fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
        for ax, estado in zip(axes.flat, estados):
            serie = df[df[COL_ESTADO] == estado].groupby(COL_ANO)[COL_ALVO].mean()
            ax.plot(serie.index, serie.values, "k-o", ms=3, label="real")
            info = resultados["estados"][estado]
            for nome, m in info["metodos"].items():
                ax.plot(info["anos_teste"], m["previsto"], "--", label=f"{nome} (RMSE {m['rmse']:.0f})")
            ax.axvline(ANO_CORTE + 0.5, color="gray", lw=0.8)
            ax.set_title(estado)
            ax.legend(fontsize=7)
        fig.suptitle(f"Backtest da projeção: treino até {ANO_CORTE}, teste depois (R$/m²)")
        fig.tight_layout()
        fig.savefig(OUT_PNG, dpi=150)
        print("Gráfico salvo em", OUT_PNG)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
