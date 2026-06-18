import os
"""
claude_advisor.py — Conseiller en investissement basé sur Claude AI.

Fonction exposée pour dow.py :
    get_investment_advice(user_query, market_data) → str
"""

import anthropic

CLAUDE_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

SYSTEM_PROMPT = (
    "You are an experienced investment advisor. "
    "You use mathematical and/or textual data to guide people "
    "on the ideal time to invest. "
    "You ALWAYS respond in English. "
    "You structure your response with clear sections: "
    "1) Data Analysis, 2) Recommended Strategy, 3) Risk Level. "
    "You remind that your analyses do not constitute certified financial advice."
)

_client = anthropic.Anthropic(api_key=CLAUDE_API_KEY)


def get_investment_advice(user_query: str, market_data: dict) -> str:
    """
    Interroge Claude pour obtenir une analyse et des conseils d'investissement.

    Parameters
    ----------
    user_query : str
        La question originale de l'utilisateur.
    market_data : dict
        Données du modèle de prédiction. Clés attendues :
        - last_value        : dernière valeur connue du DJIA
        - last_date         : date de la dernière valeur
        - next_day_value    : prédiction J+1
        - next_day_date     : date de la prédiction J+1
        - next_day_pct      : variation en % J+1
        - milestones        : dict {horizon: {value, pct}} (optionnel)

    Returns
    -------
    str
        Réponse de Claude avec l'analyse et les recommandations.
    """
    # Construction du contexte de données pour Claude
    data_lines = [
        f"- Last known DJIA value: {market_data['last_value']:,.2f} $ (as of {market_data['last_date']})",
        f"- Next-day prediction ({market_data['next_day_date']}): {market_data['next_day_value']:,.2f} $ ({market_data['next_day_pct']:+.2f}%)",
    ]

    milestones = market_data.get("milestones", {})
    if milestones:
        data_lines.append("- Predictions by horizon:")
        for horizon, info in milestones.items():
            data_lines.append(
                f"  · {horizon}: {info['value']:,.2f} $ ({info['pct']:+.2f}%)"
            )

    sentiment = market_data.get("sentiment")
    if sentiment:
        _dir_map = {'HAUSSIER': 'Bullish', 'BAISSIER': 'Bearish', 'NEUTRE': 'Neutral'}
        _dir = _dir_map.get(sentiment['direction'], sentiment['direction'])
        _conc = "YES" if sentiment.get('concordant_with_djia') else "NO"
        data_lines.append("")
        data_lines.append("- Reddit Sentiment (FinBERT, FRED-calibrated):")
        data_lines.append(f"  · Direction: {_dir}")
        data_lines.append(f"  · Calibrated score: {sentiment['calibrated_score']:+.3f} (scale -1 to +1)")
        data_lines.append(f"  · Raw score: {sentiment['raw_score']:+.3f}")
        data_lines.append(f"  · Concordant with actual DJIA: {_conc}")
        data_lines.append(f"  · Based on {sentiment.get('n_posts', 0)} Reddit posts")

        by_sub = sentiment.get('by_subreddit', {})
        if by_sub:
            data_lines.append("  · Sentiment by subreddit:")
            for sub, score in sorted(by_sub.items(), key=lambda x: x[1], reverse=True):
                data_lines.append(f"    - r/{sub}: {score:+.3f}")

        top_comp = sentiment.get('top_companies', {})
        if top_comp:
            data_lines.append("  · Sentiment by DJIA company (Reddit):")
            for tk, sc in sorted(top_comp.items(), key=lambda x: x[1], reverse=True):
                data_lines.append(f"    - {tk}: {sc:+.3f}")

    data_block = "\n".join(data_lines)

    sentiment_instruction = ""
    if sentiment:
        sentiment_instruction = (
            "\n\nIMPORTANT: Integrate the Reddit sentiment analysis into your response. "
            "Compare the sentiment direction with the mathematical model predictions. "
            "Highlight any convergences or divergences between market sentiment and numerical predictions."
        )

    user_message = (
        f"User question: \"{user_query}\"\n\n"
        f"Here is the DJIA prediction data from our model:\n"
        f"{data_block}\n\n"
        f"Based on this data, provide a detailed analysis and "
        f"tailored investment advice."
        f"{sentiment_instruction}"
    )

    response = _client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    return response.content[0].text
