from __future__ import annotations
import argparse
import json
import logging
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Dict, Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from dateutil.relativedelta import relativedelta
from requests.adapters import HTTPAdapter, Retry

OLINDA_URL = (
    "https://olinda.bcb.gov.br/olinda/servico/PTAX/versao/v1/odata/"
    "CotacaoDolarPeriodo(dataInicial=@dataInicial,dataFinalCotacao=@dataFinalCotacao)"
)

DEFAULT_MONTHS = 9
TIMEOUT_S = 20
MAX_RETRIES = 3

@dataclass(frozen=True)
class RunConfig:
    start: Optional[date]
    end: date
    months: int
    show: bool
    outdir: Path
    ma30: bool
    ma60: bool
    dpi: int = 170

def _make_session() -> requests.Session:
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry as URetry

    s = requests.Session()
    retries = URetry(
        total=MAX_RETRIES,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=["GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retries, pool_connections=4, pool_maxsize=4)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s

def _parse_cli() -> RunConfig:
    p = argparse.ArgumentParser(description="Baixa USD/BRL (PTAX), calcula métricas e gera saídas para LinkedIn.")
    p.add_argument("--start", type=str, help="Início (YYYY-MM-DD)")
    p.add_argument("--end", type=str, help="Fim (YYYY-MM-DD)")
    p.add_argument("--months", type=int, default=DEFAULT_MONTHS, help="Janela até hoje (meses)")
    p.add_argument("--show", action="store_true", help="Abre janela com o gráfico")
    p.add_argument("--outdir", type=str, default=str(Path(__file__).resolve().parents[1] / "outputs"))
    p.add_argument("--ma30", action="store_true", help="Plota média móvel de 30 dias")
    p.add_argument("--ma60", action="store_true", help="Plota média móvel de 60 dias")
    p.add_argument("--log", type=str, default="INFO", help="Nível de log (DEBUG, INFO, WARNING)")
    p.add_argument("--dpi", type=int, default=170, help="DPI do PNG (padrão=170)")
    args = p.parse_args()

    level = getattr(logging, args.log.upper(), logging.INFO)
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")

    end_date = datetime.strptime(args.end, "%Y-%m-%d").date() if args.end else date.today()
    start_date = datetime.strptime(args.start, "%Y-%m-%d").date() if args.start else None
    outdir = Path(args.outdir)

    return RunConfig(
        start=start_date,
        end=end_date,
        months=max(1, int(args.months)),
        show=bool(args.show),
        outdir=outdir,
        ma30=bool(args.ma30),
        ma60=bool(args.ma60),
        dpi=int(args.dpi),
    )

def fetch_ptax(session: requests.Session, start: date, end: date) -> pd.DataFrame:
    fmt = "%m-%d-%Y"
    params = {
        "@dataInicial": f"'{start.strftime(fmt)}'",
        "@dataFinalCotacao": f"'{end.strftime(fmt)}'",
        "$format": "json",
        "$select": "cotacaoCompra,cotacaoVenda,dataHoraCotacao",
        "$top": "2000",
    }
    r = session.get(OLINDA_URL, params=params, timeout=TIMEOUT_S)
    if r.status_code != 200:
        raise RuntimeError(f"BCB/Olinda HTTP {r.status_code} – verifique intervalo: {r.url}")
    payload = r.json()
    values = payload.get("value") or []
    if not values:
        raise RuntimeError("BCB/Olinda retornou vazio para o período informado.")

    df = pd.DataFrame(values)
    dtime = pd.to_datetime(df["dataHoraCotacao"], errors="coerce")
    df = pd.DataFrame(
        {
            "data": dtime.dt.normalize().dt.date,
            "compra": pd.to_numeric(df["cotacaoCompra"], errors="coerce"),
            "venda": pd.to_numeric(df["cotacaoVenda"], errors="coerce"),
        }
    ).dropna()
    df = df.sort_values("data").drop_duplicates("data", keep="last")
    df["ptax_media"] = (df["compra"].values + df["venda"].values) * 0.5
    return df.reset_index(drop=True)

def compute_metrics(df: pd.DataFrame) -> Dict[str, float | int | str]:
    if df.empty:
        return {
            "start_date": "",
            "end_date": "",
            "start_value": 0.0,
            "end_value": 0.0,
            "abs_change": 0.0,
            "pct_change": 0.0,
            "mean_value": 0.0,
            "annualized_vol": 0.0,
            "n_obs": 0,
        }
    y = df["ptax_media"].to_numpy(dtype=float)
    start_val = float(y[0])
    end_val = float(y[-1])
    change = end_val - start_val
    change_pct = (change / start_val) * 100.0
    mean_val = float(np.nanmean(y))
    ret = np.diff(y) / y[:-1] if y.size > 1 else np.array([], dtype=float)
    vol_ann = float(np.nanstd(ret, ddof=1) * np.sqrt(252)) if ret.size > 1 else 0.0
    return {
        "start_date": str(df["data"].iloc[0]),
        "end_date": str(df["data"].iloc[-1]),
        "start_value": round(start_val, 4),
        "end_value": round(end_val, 4),
        "abs_change": round(change, 4),
        "pct_change": round(change_pct, 2),
        "mean_value": round(mean_val, 4),
        "annualized_vol": round(vol_ann, 3),
        "n_obs": int(df.shape[0]),
    }

def plot_chart(df: pd.DataFrame, out_path: Path, dpi: int = 170, ma30: bool = False, ma60: bool = False) -> plt.Figure:
    if df.empty:
        raise RuntimeError("Sem dados para plotar. Verifique o período.")
    idx = pd.to_datetime(df["data"]).to_numpy()  
    y = df["ptax_media"].to_numpy(dtype=float)

    fig = plt.figure(figsize=(9.2, 5.2))
    ax = fig.add_subplot(111)
    ax.plot(idx, y, marker="o", linewidth=1.4, markersize=3)

    if ma30 and y.size >= 20:  
        ma_30 = pd.Series(y).rolling(30, min_periods=10).mean().to_numpy()
        ax.plot(idx, ma_30, linewidth=1.2, alpha=0.9, label="MM30")
    if ma60 and y.size >= 40:
        ma_60 = pd.Series(y).rolling(60, min_periods=20).mean().to_numpy()
        ax.plot(idx, ma_60, linewidth=1.2, alpha=0.9, label="MM60")

    ax.set_title("USD/BRL – PTAX média (últimos meses)\nFonte: BCB/Olinda – compra/venda")
    ax.set_xlabel("Data")
    ax.set_ylabel("R$ por US$ (PTAX média diária)")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
    if (ma30 and y.size >= 20) or (ma60 and y.size >= 40):
        ax.legend(loc="best", frameon=False)

    try:
        ax.annotate(f"{y[-1]:.3f}", xy=(idx[-1], y[-1]), xytext=(idx[-1], y[-1] + 0.15), arrowprops=dict(arrowstyle="->"))
    except Exception as e:
        logging.warning("Falha ao anotar último ponto: %s", e)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    return fig

def make_linkedin_post(metrics: Dict[str, float | int | str], out_path: Path) -> None:
    if not metrics.get("start_date"):
        out_path.write_text("Sem dados para o período solicitado.", encoding="utf-8")
        return
    start_d = datetime.fromisoformat(metrics["start_date"]).strftime("%d/%m/%Y")
    end_d = datetime.fromisoformat(metrics["end_date"]).strftime("%d/%m/%Y")
    texto = f"""**Dólar x Real: trajetória recente e impactos no Brasil**

Período: **{start_d} a {end_d}**  
PTAX média saiu de **R${metrics['start_value']:.2f}** para **R${metrics['end_value']:.2f}** (**{metrics['pct_change']:+.2f}%**).  
Média do período: **R${metrics['mean_value']:.2f}** • Volatilidade anualizada (aprox.): **{metrics['annualized_vol']:.3f}** • Observações: **{metrics['n_obs']}**.

"""
    out_path.write_text(texto, encoding="utf-8")

def main() -> None:
    cfg = _parse_cli()
    start = cfg.start or (cfg.end - relativedelta(months=cfg.months))
    if start >= cfg.end:
        raise SystemExit("Intervalo inválido: 'start' precisa ser anterior a 'end'.")

    cfg.outdir.mkdir(parents=True, exist_ok=True)
    logging.info("Período: %s -> %s | out=%s", start, cfg.end, cfg.outdir)

    session = _make_session()
    df = fetch_ptax(session, start, cfg.end)
    logging.info("Observações: %d (de %s a %s)", df.shape[0], df['data'].iloc[0], df['data'].iloc[-1])

    csv_path = cfg.outdir / "usdbrl_daily.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    metrics = compute_metrics(df)
    (cfg.outdir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    fig = plot_chart(df, cfg.outdir / "usdbrl_chart.png", dpi=cfg.dpi, ma30=cfg.ma30, ma60=cfg.ma60)
    make_linkedin_post(metrics, cfg.outdir / "LinkedIn_post.md")

    if cfg.show:
        plt.show()
    else:
        plt.close(fig)
    logging.info("Concluído. Arquivos em: %s", cfg.outdir)

if __name__ == "__main__":
    main()
