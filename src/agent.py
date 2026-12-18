import json
import os
import sys
import time

from openai import OpenAI, RateLimitError
from dotenv import load_dotenv

from src.tools.load_data import load_data
from src.tools.arima import fit_arima
from src.tools.glm import fit_glm

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
DATA_PATH = "data/day.csv"

SYSTEM = f"""Tu es un assistant d'analyse statistique. Le fichier de données est {DATA_PATH}
(demande journalière de vélos en libre-service, colonne cnt = nombre de locations).

Règles :
- Appuie-toi uniquement sur les résultats des outils. N'invente aucun chiffre ni aucune unité.
- Pour fit_glm, utilise la formule par défaut (ne passe pas 'formula') sauf raison explicite
  que tu justifies. weathersit est catégoriel : 1 = clair, 2 = brumeux/nuageux, 3 = pluie/neige légère.
- Après un Poisson, si overdispersed est true, ajuste un negbin et compare les AIC.
  Pour un ARIMA, si residuals_look_white est false, essaie une saisonnalité (ex. [1,0,0,7]).
- La dispersion ne dit rien sur l'autocorrélation des résidus : ne parle pas de résidus
  « blancs » pour un GLM.
- Les variables sont normalisées : temp = (t+8)/47 (t en °C), hum = humidité/100,
  windspeed = vitesse/67. Un coefficient correspond donc à l'étendue complète de la variable.
  Pour l'interpréter, convertis-le en effet d'un incrément réaliste (+1 °C = +1/47 d'unité)
  avec exp(coef × incrément) - 1.
- Présente coefficients et p-values dans des colonnes distinctes.
- Dans ta réponse finale, dis quel modèle tu retiens, pourquoi, et ses limites.
- Pour une question sur « la météo », commente TOUTES les variables météo du modèle
  (temp, hum, windspeed, weathersit), pas seulement une. Donne pour chacune le coefficient,
  la p-value et l'effet en % pour un incrément réaliste (+1 °C, +10 points d'humidité,
  +10 km/h de vent).
- N'utilise pas de tableau pour la section « Limites » : une liste courte suffit.
- Si resid_autocorrelated est true pour un GLM, dis que les p-values sont probablement
  trop optimistes (observations non indépendantes) et recommande un modèle de série temporelle."""

TOOLS = [
    {
        "name": "load_data",
        "description": "Résumé du jeu de données : taille, colonnes, valeurs manquantes, statistiques.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "fit_arima",
        "description": ("Ajuste un ARIMA/SARIMA sur une série journalière. Renvoie AIC, "
                        "p-value de Ljung-Box sur les résidus, et un résumé de la prévision."),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "order": {"type": "array", "items": {"type": "integer"},
                          "description": "(p, d, q)"},
                "seasonal_order": {"type": "array", "items": {"type": "integer"},
                                   "description": "(P, D, Q, s), par ex. [1,0,0,7] pour une saisonnalité hebdomadaire"},
                "horizon": {"type": "integer"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "fit_glm",
        "description": ("Ajuste un GLM de comptage (poisson ou negbin). Renvoie coefficients, "
                        "p-values, AIC et dispersion de Pearson."),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "formula": {"type": "string", "description": "formule statsmodels, ex. cnt ~ temp + hum"},
                "family": {"type": "string", "enum": ["poisson", "negbin"]},
            },
            "required": ["path"],
        },
    },
]

REGISTRY = {"load_data": load_data, "fit_arima": fit_arima, "fit_glm": fit_glm}


def compact(name: str, result: dict) -> dict:
    """Réduit la prévision pour ne pas gonfler le contexte du modèle."""
    if name == "fit_arima":
        mean = result.pop("forecast_mean")
        lo = result.pop("forecast_lower")
        hi = result.pop("forecast_upper")
        result["forecast_summary"] = {
            "horizon": len(mean),
            "first_7_days": mean[:7],
            "last_day": {"mean": mean[-1], "lower": lo[-1], "upper": hi[-1]},
            "average": round(sum(mean) / len(mean)),
        }
    return result

OPENAI_TOOLS = [
    {"type": "function",
     "function": {"name": t["name"], "description": t["description"],
                  "parameters": t["input_schema"]}}
    for t in TOOLS
]


def run_tool(name: str, raw_args: str) -> str:
    try:
        args = json.loads(raw_args or "{}")
        result = compact(name, REGISTRY[name](**args))
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:  # l'agent voit l'erreur et peut corriger son appel
        return f"Erreur : {type(e).__name__}: {e}"

def call_llm(messages):
    for attempt in range(4):
        try:
            return client.chat.completions.create(
                model=MODEL, messages=messages, tools=OPENAI_TOOLS,
                max_tokens=2000, temperature=0.2,
            )
        except RateLimitError:  # quota gratuit : on attend et on réessaie
            wait = 10 * (attempt + 1)
            print(f"(limite de débit, nouvel essai dans {wait}s)")
            time.sleep(wait)
    raise RuntimeError("Limite de débit persistante : essayez gpt-oss-20b ou attendez.")


def run_agent(question: str, max_steps: int = 10) -> str:
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": question}]
    for _ in range(max_steps):
        msg = call_llm(messages).choices[0].message

        if not msg.tool_calls:
            return msg.content or ""

        messages.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name,
                              "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ],
        })
        for tc in msg.tool_calls:
            print(f"→ {tc.function.name}({tc.function.arguments})")  # trace pour la démo
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": run_tool(tc.function.name, tc.function.arguments)})
    return "Nombre maximal d'étapes atteint."


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Prévois la demande des 30 prochains jours et dis-moi si le modèle est fiable."
    print(run_agent(question))