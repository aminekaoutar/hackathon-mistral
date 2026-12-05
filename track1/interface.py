"""Interface web de demonstration : python -m track1.interface  puis http://127.0.0.1:8000"""

from __future__ import annotations

import html
import os
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("TRACK1_SOURCE", "clickhouse")
os.environ.setdefault("TRACK1_MODEL", "timestral-209M")

from track1.agents import critic, pipeline, tools  # noqa: E402

COUPLES = [
    "HOBBIES_1_354:CA_1", "HOBBIES_1_354:TX_2", "HOBBIES_1_158:TX_3", "HOBBIES_1_354:TX_3",
    "FOODS_1_096:TX_3", "FOODS_1_096:WI_2", "FOODS_3_134:WI_2", "FOODS_3_120:CA_3",
    "FOODS_3_090:CA_3", "FOODS_3_120:CA_1",
]

CSS = """
:root{--fond:#faf9f6;--encre:#22201d;--gris:#8a847b;--trait:#e6e1d8;--beige:#f2eee6;--accent:#a65d3f;--vert:#5f7561}
*{box-sizing:border-box}body{margin:0;background:var(--fond);color:var(--encre);-webkit-font-smoothing:antialiased;
font:300 15px/1.65 -apple-system,BlinkMacSystemFont,"Helvetica Neue",Segoe UI,sans-serif}
.w{max-width:960px;margin:0 auto;padding:0 32px}
header{padding-top:64px}
h1,h2{font-family:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;font-weight:400;margin:0}
h1{font-size:44px;letter-spacing:-.02em;line-height:1.15}h2{font-size:21px}
.sub{color:var(--gris);font-size:17px;margin-top:8px}
.steps{display:grid;grid-template-columns:repeat(6,1fr);margin:40px 0 0;padding:0;list-style:none;border-block:1px solid var(--trait)}
.steps li{padding:14px 12px 14px 0;font-size:12px;line-height:1.45;color:var(--gris)}
.steps b{display:block;font-weight:500;color:var(--encre)}
main.w{padding-top:40px;padding-bottom:80px}
form{display:flex;gap:12px}
select,button{font:inherit;height:46px;border-radius:6px}
select{flex:1;min-width:0;padding:0 14px;background:transparent;border:1px solid var(--trait);color:var(--encre)}
button{padding:0 30px;background:var(--encre);color:var(--fond);border:1px solid var(--encre);font-weight:400;cursor:pointer}
button:hover{background:#3a3631}select:focus-visible,button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
section{margin-top:48px;border-top:1px solid var(--trait);padding-top:22px}
.grid{display:grid;grid-template-columns:repeat(4,1fr);margin-top:48px;border-block:1px solid var(--trait)}
.chiffre{padding:22px 20px;border-left:1px solid var(--trait)}.chiffre:first-child{border-left:0;background:var(--beige)}
.k{font-size:40px;font-weight:200;letter-spacing:-.03em;line-height:1.2;font-variant-numeric:tabular-nums}
.l{color:var(--gris);font-size:12px;margin-top:4px}
p{max-width:68ch;margin:12px 0}
.statut{display:flex;align-items:center;gap:10px;color:var(--gris);font-size:13px;margin-top:18px}
.statut::before{content:"";width:6px;height:6px;border-radius:50%;background:var(--vert)}
.refus h2{color:var(--accent)}
.vide{color:var(--gris)}
svg{width:100%;height:auto;margin-top:12px;font-family:inherit}
@media(max-width:720px){h1{font-size:34px}.steps{grid-template-columns:repeat(2,1fr)}form{flex-direction:column}
select{flex:none;width:100%}button{min-height:46px}.grid{grid-template-columns:1fr 1fr}.chiffre:nth-child(3){border-left:0}.chiffre:nth-child(n+3){border-top:1px solid var(--trait)}}
"""


def libelle(couple: str) -> str:
    """'FOODS_3_090:CA_3' -> 'Alimentation, rayon 3, article 090 - Californie, magasin 3'."""
    item, magasin = couple.split(":")
    categorie, rayon, article = item.split("_")
    etat, numero = magasin.split("_")
    categories = {"FOODS": "Alimentation", "HOBBIES": "Loisirs", "HOUSEHOLD": "Maison"}
    etats = {"CA": "Californie", "TX": "Texas", "WI": "Wisconsin"}
    return (f"{categories.get(categorie, categorie)}, rayon {rayon}, article {article}"
            f" - {etats.get(etat, etat)}, magasin {numero}")


def graphique(ventes: list[dict], horizon: list[dict]) -> str:
    n = len(ventes) + len(horizon)
    haut = max([v["sales"] for v in ventes] + [j["q90"] for j in horizon] + [1])
    x = lambda i: 40 + i * 860 / max(n - 1, 1)
    y = lambda v: 230 - v * 200 / haut
    pts = lambda serie: " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in serie)
    d = len(ventes)
    bande = pts([(d + i, j["q90"]) for i, j in enumerate(horizon)]
                + [(d + i, j["q10"]) for i, j in reversed(list(enumerate(horizon)))])
    return f"""<svg viewBox="0 0 920 260">
<g stroke="#e6e1d8" stroke-width="1"><line x1="40" y1="230" x2="900" y2="230"/>
<line x1="40" y1="130" x2="900" y2="130"/><line x1="40" y1="30" x2="900" y2="30"/></g>
<line x1="{x(d):.1f}" y1="20" x2="{x(d):.1f}" y2="230" stroke="#cfc8bc" stroke-dasharray="2 4"/>
<text x="4" y="34" font-size="11" fill="#8a847b">{haut:.0f}</text><text x="22" y="234" font-size="11" fill="#8a847b">0</text>
<polygon points="{bande}" fill="#a65d3f" opacity=".1"/>
<polyline points="{pts([(i, v['sales']) for i, v in enumerate(ventes)])}" fill="none" stroke="#22201d" stroke-width="1.2"/>
<polyline points="{pts([(d + i, j['median']) for i, j in enumerate(horizon)])}" fill="none" stroke="#a65d3f" stroke-width="1.4"/>
<text x="40" y="254" font-size="11" fill="#22201d">Ventes reelles (56 jours)</text>
<text x="900" y="254" font-size="11" fill="#a65d3f" text-anchor="end">Prevision 28 jours (mediane, bande q10-q90)</text></svg>"""


def carte(valeur: str, libelle: str) -> str:
    return f'<div class="chiffre"><div class="k">{valeur}</div><div class="l">{libelle}</div></div>'


def analyser(couple: str) -> str:
    item, magasin = couple.split(":")
    ventes = tools.get_sales(item, magasin)
    prevision = tools.get_forecast(item, magasin)
    horizon = prevision["horizon"]
    erreur = tools.get_backtest_error(item, magasin, prevision.get("model"))
    if not horizon:
        return '<section class="refus"><h2>Aucune prevision pour ce produit.</h2></section>'
    verdict = critic.critiquer(horizon, erreur)
    mae = "-" if erreur["mae"] is None else f"{erreur['mae']:.2f}"
    page = f'<section><h2>Ventes et prevision</h2>{graphique(ventes, horizon)}</section>'
    if not verdict.ok:
        motifs = html.escape(" ; ".join(verdict.motifs))
        return page + (f'<section class="refus"><h2>Refus de l\'agent Critique : aucune commande proposee.</h2>'
                       f"<p>{motifs}</p></section>")
    dec = pipeline.executer(item, magasin, run_id=uuid.uuid4().hex[:8])
    mistral = dec.trace[-1]["sortie"] == "mistral"
    q90 = sum(j["q90"] for j in horizon)
    page += '<div class="grid">' + "".join([
        carte(str(dec.recommended_order), "unites a commander"),
        carte(f"{q90:.0f}", "demande haute (q90, 28 j)"),
        carte(f"{dec.stock_assumed:.0f}", "stock suppose"),
        carte(mae, "erreur du backtest (MAE)"),
    ]) + "</div>"
    page += (f'<section><h2>Justification {"redigee par Mistral" if mistral else "automatique"}</h2>'
             f"<p>{html.escape(dec.reasoning)}</p>"
             '<div class="statut">Critique : accepte. En attente de validation humaine.</div></section>')
    return page


class Page(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        if url.path != "/":
            self.send_error(404)
            return
        choix = parse_qs(url.query).get("c", [""])[0]
        corps = ""
        if choix in COUPLES:
            try:
                corps = analyser(choix)
            except Exception as e:  # affiche l'erreur pendant la demo
                corps = f'<section class="refus"><h2>Erreur</h2><p>{html.escape(str(e)[:300])}</p></section>'
        options = "".join(
            f'<option value="{c}"{" selected" if c == choix else ""}>{libelle(c)}</option>'
            for c in COUPLES)
        if not corps:
            corps = '<section class="vide">Choisissez un produit et un magasin, puis cliquez sur Analyser.</section>'
        etapes = "".join(f"<li><b>{outil}</b>{role}</li>" for outil, role in (
            ("ClickHouse", "ventes"), ("Timestral", "prevision"), ("Critique", "controle"),
            ("Python", "quantite"), ("Mistral", "explication"), ("Humain", "validation")))
        page = (f'<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
                f"<title>Inventory desk</title><style>{CSS}</style>"
                '<header><div class="w"><h1>Inventory desk</h1>'
                '<div class="sub">Combien commander, et pourquoi ?</div>'
                f'<ol class="steps">{etapes}</ol></div></header><main class="w">'
                f'<form onsubmit="this.lastElementChild.textContent=\'Analyse...\'"><select name="c">{options}</select>'
                f"<button>Analyser</button></form>{corps}</main>")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(page.encode("utf-8"))


if __name__ == "__main__":
    serveur = ThreadingHTTPServer(("127.0.0.1", 8000), Page)
    print("Interface : http://127.0.0.1:8000  (Ctrl+C pour arreter)")
    webbrowser.open("http://127.0.0.1:8000")
    serveur.serve_forever()
